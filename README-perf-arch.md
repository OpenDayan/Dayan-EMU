# Dayan 性能仿真架构

编译、配置和运行见 [README.md](README.md)。下文的代码路径以源码仓库为基准。

## 执行路径

`PERF_SIM=1` 将 `perf/` 链入内嵌模拟器并启用 `DAYAN_PERF_SIM` 钩子。QEMU 的 C 接口声明在 `deps/QEMU/include/hw/riscv/dayan-perf.h`，符号由 cmodel 提供。纯功能构建仍可使用同一 QEMU 提交。性能路径支持内嵌 Host Runtime 和裸机 ELF，独立进程与 FUSE 走功能路径。

```mermaid
flowchart LR
    QEMU["QEMU TCG helper"] -->|"hart、icount、指令字、操作数"| Runtime["perf runtime"]
    Runtime --> Model["各 hart 的代价模型"]
    Model -->|"command_t"| Scheduler["集群 Scheduler"]
    Scheduler -->|"完成目标"| Gate["单元 worker 门控"]
    QEMU -->|"原指令包"| Queue["QEMU 队列与 cmodel 分发"]
    Queue --> Gate
    Gate --> Execution["功能执行与原有同步"]
    Scheduler --> PCU["PCU 快照"]
```

`integration/qemu/tensor.cpp` 在内嵌运行时创建集群性能实例，在停止 worker 前唤醒等待者。QEMU helper 同步提交性能预算，再发布原指令包。功能执行仍由 `core_context_t` 和各单元 worker 完成。Scheduler 预算到期后，worker 才执行对应的功能数据操作，随后按原有队列语义发布完成和同步。

### QEMU 时间与同步入口

`target/riscv/insn_trans/trans_rvi.c.inc` 和 `trans_rvt64.c.inc` 将 Dayan helper 放在 TCG Translation Block 末尾。内嵌性能版使用单线程 TCG 和 `-icount shift=0,sleep=off`。QEMU 的 `icount_get_raw()` 提供全局 guest 指令计数，包含标量和张量指令。模拟时间为 `floor(icount × cpi_x1000 / 1000) + stall_cycles`。

| 入口 | 当前行为 |
| --- | --- |
| `dayan_perf_submit` | 先推进已发射预算到该周期，再更新影子寄存器或提交新预算。返回周期填入功能指令包的 `timestamp`。同周期提交按 QEMU 调用顺序处理。 |
| `dayan_perf_guest_cycle` | 推进到当前计数对应的模拟周期。QEMU 的默认周期计数器读取路径用它返回 `rdcycle`。 |
| `dayan_perf_instruction_budget` | 在每个 TCG 执行片前同步指令计数。规划时钟取最早一个预算已完成但功能 worker 尚未确认退休的周期。QEMU 最多超前 `clock_lead_cycles`，到达上限后阻塞，worker 确认退休后唤醒。 |
| `dayan_perf_before_read` | 读式单元 Barrier 与单元 TCSR 读推进到该 hart 相应单元最后一个完成目标，并将推进量计入 `stall_cycles`。QEMU 仍走原有的读响应路径。全局 `SB_GET` 只轮询。 |
| `dayan_perf_idle` | 所有 vCPU 空闲时，允许推进已提交的 LSU、MAT、VEC、Macro 预算。 |
| `dayan_perf_pcu_read/write` | 读锁存的 PCU 值，或推进到当前可见指令计数并锁存快照。 |

这些入口由 `perf/perf.cpp` 内的集群实例串行处理。异步 scoreboard token 和 Resource Produce 沿功能路径发布，时间取决于对应 worker 何时通过完成门控。Resource Wait 依赖由功能侧 Resource Scheduler 和固件管理。性能 Scheduler 接收 QEMU 已发射的工作。

规划时钟跟踪 LSU、MAT、VEC 和 Macro 的功能退休。尚无已完成预算等候功能退休时，QEMU 可以继续执行，Scheduler 随已发射指令推进。Barrier 与空闲快进同样遵守已完成预算的超前上限。Host PCU 快照读取已推进的时间，等待功能退休的宿主耗时不会加进 `stall_cycles`。

## 预算与调度

`perf/perf.hpp` 定义模型和 Scheduler 之间的接口。

| 结构 | 字段与含义 |
| --- | --- |
| `command_t` | `unit`、有序的 `blocks`、`startup_cycles`、`tail_cycles` |
| `block_t` | `cycles` 是拿足申请带宽时的主阶段周期，至少为 1。`uram_n` 按 32 B/cycle 计，`dram_read_bw_x100` 和 `dram_write_bw_x100` 按 0.01 B/cycle 计。对应申请为 0 时不占该带宽池。 |
| `delta_t` | `event`、`value`、`when`，定义块内 PCU 事件的计数方式。 |

每个 `(hart, unit)` 有启动、主段、尾段三个 FIFO 流水级。每级一次执行一条命令，命令可以在级间排队。命令发射并等到启动级空闲后进入启动级，启动结束并等到主段空闲后依次推进各预算块，最后一块结束并等到尾段空闲后进入尾段。不同流水级可并行，因此前一条的尾段可以和后一条的启动或主段重叠。同一流水级的延迟逐条累计。启动级和尾段不申请带宽，尾段结束时发布完成。

URAM、外存读、外存写各有一个集群共享带宽池。每个池汇总所有活跃队首块的申请，超额时按申请比例分配。一个块使用多个带宽池时，进度速率为所有参与资源中最小的 `min(1, 容量 / 总申请)`。Scheduler 在启动就绪、块完成、尾延迟到期和外部时间请求等边界推进，块内部分进度用固定点保留。

`scheduler_t::submit` 返回当前命令最后一个块的完成序号。`runtime_t::submit_work` 按 hart 和单元保存这些序号。`emu/core_context.cpp` 为 worker 绑定 hart，worker 调用 `perf::await_work(unit)` 消费对应目标。性能版使用独立于门控的宿主入口队列，QEMU 可继续发射指令和推进时间。

## 当前各单元的模型

| 单元和入口 | 主阶段和 PCU | 主要近似 |
| --- | --- | --- |
| LSU，`perf/model/lsu.cpp` | 每条 DMA 生成一个传输块。按 Tensor Context 把逻辑组映射到物理 TCSR 组，按输入行、padding 和转置后的输出行估算 64 B 外存 beat。D2U、U2D、D2D 分别申请读、写、双向带宽，双向传输周期取读写较大值。U2U 按片上读写字节数和 URAM 共享带宽生成预算，启动、尾延迟由 Scheduler 处理。外存 beat 随传输进度计入 PCU。 | 以指令方向判断外存访问。MMU 重定向、请求对齐、DRAM bank/row 和标量内存流量尚未纳入。 |
| MAT，`perf/model/mat.cpp` | 按 16 位 `MAT_DATATYPE` 解码计算类别，按实际输出 tile 和 K 分块计费，卷积再乘输出高度和滤波器位置数。相位代价按参考区域换算，累加和 cohort 开销计入主阶段。`MAT_EXEC` 按有效计算拍累计。无效 DataType 只提交一个周期的完成目标，由功能侧报错。 | MAT 影子 TCSR 按 Tensor Context 映射到物理组。URAM 流量以操作数各自的存储位宽和输出量估算，逐 bank 仲裁和重读暂未建模。 |
| VEC，`perf/model/vec.cpp` | 指令字先缓存，有效 `vfork` 才提交。按物理 VEC bank 的 TCSR 维度和循环段展开动态发射数，整个 fork 生成一个主阶段块，周期为 `ceil(动态发射数 × vec_cpi_x1000 / 1000)`，`VEC_ISSUE(0)` 随块进度累计。 | 静态循环按配置展开。动态 fork 按每个外层坐标执行一遍估算，实际分支方向和回跳次数取决于寄存器数据。URAM 流量按指令类别估算。 |
| Macro，`perf/model/macro.cpp` | 逐元素、转换、SFU、归约各生成一个主阶段块。周期为固定发射周期加元素数除以对应吞吐后向上取整，并申请输入、输出所需 URAM 带宽。 | TCSR 按 Tensor Context 映射到物理组。Macro 预算按指令顺序执行，固定发射开销计入主阶段。当前未接入 Macro PCU 事件。 |

普通 TCSR 和 scoreboard 指令随 QEMU 指令时钟计费。TCSR 写更新影子状态，scoreboard 由原功能队列处理。MAT `setptr` 提交一个周期的 MAT 预算，功能侧直接更新 scale 指针。

### 功能门控位置

- LSU 在 `emu/lsu.cpp` 的 DMA 数据操作之前。
- MAT 在 `emu/mat.cpp` 的计算路径，`setptr` 分支之后。
- VEC 在 `emu/vec.cpp` 的 `handle_vfork()`，通过长度检查后、交给 executor 前。同步结果仍由 block retirement 发布。
- Macro 在 `rvt64/rvt64.cpp` 的宏指令执行路径，处理完 TCSR 与同步包之后。

### Resource token 周期探针

在性能构建中设置 `RVT_PERF_TOKEN_TRACE=/path/to/tokens.csv`，模拟器正常退出时会写出 CSV。按 `(hart,id)` 关联 `budget_done`（触发该 token 的 Produce 所对应的最后一条预算完成）、`token_enqueued`（进入 scoreboard）和 `sb_read`（`SB_GET` 成功读取）。`produce_issue` 是该 Produce 的 QEMU 提交周期。`sb_read_request` 保留原始请求周期，`sb_read` 取请求与入队周期的较大值。由 Wait 注册或 scoreboard 出队触发、未关联 Produce 的记录会留空 `budget_done`，未读出的 token 会留空 `sb_read`。

## PCU 快照

`perf/pcu.cpp` 保存活动值和锁存值。块开始和结束分别处理 `begin`、`end` 事件。`progress` 按累计工作量对应的整数增量更新，块结束时补齐预算。`elapsed` 按实际经历的模拟周期累计。

MMIO 基地址为 `0x30000`，每核步长 `0x2000`。事件槽位为核基址加 `8 × event`，周期使用槽位 1022。向 `0x30000 + cores × 0x2000 - 8` 写 bit 0 后锁存全部核的计数和周期，后续读取同一快照。

当前覆盖 MAT_EXEC、LSU 外存读写 beat、VEC group 0 issue，以及单核下用全局 `icount` 增量近似的 scalar commit。逐 bank URAM、第二个 VEC group 和多核逐 hart scalar commit 尚未建模，未接入的槽位保持为 0。

## 新增或修改代价模型

1. 从实际发射的指令字、`rd/rs1/rs2` 和影子 TCSR 定义输入。涉及线程切换时，先核对功能侧的 Tensor Context 映射以及配置写和指令发射的顺序。
2. 在 `perf/model/` 对应单元中产生 `command_t`。将启动级和尾段延迟放在命令层，将需要申请带宽的主段放入 `blocks`。用正周期和明确的带宽单位描述每块，按硬件事件口径填入 PCU 增量。
3. 新参数接入 `perf/perf.cpp` 的 profile 加载器，并同步更新 `perf/profiles/profile.schema.json`、适用的硬件 profile 和配置参考。
4. 若新增功能门控，核对 `runtime_t::submit` 和功能 worker 对指令类型、忽略条件及顺序是否一致。每个有效工作单元对应一个完成目标，VEC 以 fork 为单位。通过编译期开关接入通用 `perf::await_work`，继续用原队列发布 Barrier、Scoreboard 和 Resource 完成。
5. 用 `make PERF_SIM=1 perf-test` 核对块进度、争用、尾延迟和 PCU 增量。标定时先比较独立单元的周期和计数，再用相同固件、算子二进制、输入与计时窗口复测 RTL 和 cmodel。
