# Dayan-emu

Dayan-emu 是 Dayan 的功能级模拟器。它与仓库内定制的
`QEMU` 配合运行：QEMU 负责 RISC-V 标量核、固件启动、SoC 外设和 Host
接口，Dayan-emu 负责张量指令的取指、分发与 LSU/MAT/VEC/MACRO 功能执行。

当前版本支持 1～8 个计算 Core、每 Core 独立 URAM、Core 间 URAM 访问、共享
DRAM、Tensor Context、Scoreboard 和张量异常/中断上报。

## 一键启动

解压 CI 生成的 `dayan-sim-*-linux-*.tar.gz`，在包内运行 `./dayan-sim`。交互终端默认打开
TUI，`--cli` 使用纯文本 Shell，`--run` 持续运行并输出日志，适合 CI。三个模式都会直接运行
QEMU、引导固件和启动 `dayan_server`。显示 `Dayan ready` 后即可从另一个终端运行 Host 算子。
默认创建单核（1c），每核 URAM 为 768 KiB（`0x0c0000`）。TUI 沿用终端的前景和背景色，
标题下方显示当前核数和 DRAM 容量。
长日志按终端宽度换行，可用 Page Up 和 Page Down 翻页。

```sh
./dayan-sim --run -c 4 --socket /tmp/cmodel-a.sock
DAYAN_SERVER_SOCKET=/tmp/cmodel-a.sock /path/to/host_operator
```

默认启动内嵌模式。QEMU、张量执行线程和 `dayan_server` 同进程，并通过 Runtime socket 向外部
Host 进程提供 DRAM 映射。此模式无需 FUSE，支持 1～4 核，默认 1 核。
`--fuse` 只启动模拟设备。启动外部 `dayan_server` 时传入 `--uram-size 0xc0000`，
并以 `--cores-per-cluster` 指定模拟器的核数。

默认 Runtime socket 是 `/tmp/dayan-server.sock`。并行启动时为每个实例指定不同的 `--socket`；
启动器为每次运行分配独立目录。`--fuse` 模式的默认 XDMA 挂载点是
`/tmp/dy-sim-*/xdma`，具体路径见启动日志，也可以用 `--mount-point` 指定空目录。
启动日志保存在当前目录下的 `logs/dy-sim-*.log`。启动器需要 Linux、与构建机兼容
的 glibc 和 Python 3（含 `curses`）。`--fuse` 还需要 FUSE 3（`/dev/fuse`、`fusermount3` 和挂载权限）。

| 参数 | 环境变量 | 用途 |
| --- | --- | --- |
| `--socket PATH` | `DAYAN_SERVER_SOCKET` | Host Runtime socket |
| `--mount-point PATH` | `SIM_MOUNT_POINT` | `--fuse` 的 QEMU XDMA 设备目录 |
| `--firmware PATH` | `SIM_DAYAN_FIRMWARE` | BL1 ELF |
| `--api-elf PATH` | `SIM_DAYAN_API_ELF` | Device API ELF |
| `--core-mask MASK` | `SIM_DAYAN_CORE_MASK` | server 可用核，默认启用本次创建的全部核 |
| `--timeout-ms N` | `SIM_DAYAN_TIMEOUT_MS` | 启动和固件操作超时，默认 900000 毫秒 |
| `-c N` / `--cores N` | `NPU_CMODEL_HARTS` | 本次创建的核数，包内 server 支持 1～4 核，`--fuse` 支持 1～8 核，默认 1 |
| `--memory-mib N` | `DAYAN_EMU_MEMORY_MIB` | cmodel、QEMU 和 server 共用的 DRAM 容量，默认 4096 MiB |
| `--shm-dir PATH` | `DAYAN_EMU_SHM_DIR` | DRAM/URAM 映射文件的父目录，默认 `/tmp` |
| `--bootrom PATH` | `DAYAN_BOOTROM` | QEMU 启动的 BL0 ELF |

命令行优先于环境变量和默认值。固件默认从程序旁的 `firmware/` 读取。`--help` 和
`--version` 直接打印信息并退出。现有 `dayan-emu` 命令仍可直接运行裸机内核和自定义 QEMU。

### 运行裸机 ELF

`dayan-sim --elf PATH` 将静态链接的 RV64 裸机 ELF 加载到内嵌 QEMU，所有选中的核从 ELF
入口开始执行。此模式跳过 BL0 和 `dayan_server`，无需 FUSE，默认 1 核，可用 `-c` 选择
1～4 核。TUI 和 `--cli` 都可以用 `gdb` 或 `gdb --tui` 加载当前 ELF 的符号。

```sh
make -C deps/dayan-base/device_tests URAM_SIZE=0xc0000 smoke_test
./build/release/package/dayan-sim --elf deps/dayan-base/build/device_tests/smoke_test/smoke_test.elf
```

已编译的 ELF 可以直接运行。Dayan-base 的 `DAYAN_TEST` 程序通过共享内存报告控制台输出
和测试结果。TUI 和 CLI 在测试完成后保留会话供检查，输入 `q` 退出。`--run` 在收到测试
结果后自动退出，通过返回 0，失败返回 1。

### Device 回归

```sh
make device-tests
make device-tests DEVICE_TESTS="smoke_test VEC/vec_vv_int32_add_single_test"
```

从 Dayan-emu 仓库运行，默认编译并执行 Dayan-base 的全部 `device_tests`。测试使用 1 核
裸机模式，以 ELF 内的检查和完成邮箱判断成败。每个用例的输出保存在
`build/release/device-test-runs/`。可用 `DEVICE_TEST_JOBS` 调整运行并发数，
`DEVICE_TEST_TIMEOUT` 覆盖单个用例在 `meta.json` 中的秒数。

### 性能估算

默认关闭。用 `dayan-sim --perf` 或设置 `RVT_PERF_ENABLE=1` 启用，退出时在模拟器
日志中查看每核摘要。直接运行 `dayan-emu` 时也可用该环境变量。需要逐条发射记录时加
`RVT_PERF_TRACE=1`，需要周期性摘要时可设 `RVT_PERF_DUMP_INTERVAL`。

`cycles` 沿用上游 matmul 标定口径，默认取最忙执行单元的累计占用再加固定启动项。
按地址回绕省略 MAT 供数 DMA 的估算只在 `RVT_PERF_MAT_DMA_DEDUP=1` 时启用。
`scheduled_cycles` 是模型考虑队列和同步后的预测完成时刻。统计从模拟器启动起按核累计。
模型在发射路径上旁路计费，不记录 RTL 实际 retire、跨核带宽争用或标量 DRAM 写入，
也不改变模拟器的执行和数值结果。

### 在 TUI 或 CLI 中调试

固件或裸机 ELF 就绪后输入 `gdb`，内置 GDB 会加载当前 ELF 的符号并连接到本次 QEMU 的私有 Unix socket。
连接会暂停标量核。之后输入原生 GDB 命令，例如 `info threads`、`break`、`c`、`n` 或 `si`。
`Ctrl-C` 中断 GDB 中的执行，`:detach` 退出 GDB 并继续运行模拟器，`:quit` 退出整个模拟器。
`--gdb PATH` 可选择其他支持 RISC-V 的 GDB。发布包附带固件源码，可用 `list` 查看。

需要 GDB 原生源码或汇编窗口时，在模拟器提示符输入 `gdb --tui`。已进入普通 GDB
会话时，先输入 `:detach`。GDB 暂时接管当前终端，支持 `layout src`、`layout split`、
`c` 和 `n` 等原生命令，输入 `quit` 返回模拟器。此模式需要交互终端。

算子用 `-g` 编译时，内置 GDB 会按实际 Device 地址自动导入调试信息。首次装载得到
`k0_` 前缀，后续新装载依次为 `k1_`、`k2_`。例如，算子加载前可输入 `break k0_my_kernel`，
再执行 `c` 并从 Host 发起任务。加载时调试器会短暂停下完成符号导入，再恢复运行。
同一次 Device 加载的缓存命中复用原来的编号。算子源文件由编译时的 DWARF 路径定位，
需要时在 GDB 里用 `set substitute-path` 指向本地源码。

### 构建发布包

在与 `npu-cluster` CI 相同的工具链环境中运行 `make sim` 或 `./CI/build-sim.sh`。脚本构建
cmodel、两种 QEMU 可执行文件、`dayan_server`、BL0/BL1 和 Device API ELF，运行单元测试，然后
将模拟器、固件、GDB、Runtime 库和所需的原生动态库打包。可直接运行
`build/release/package/dayan-sim`，归档及 SHA-256 校验文件位于 `build/dist/`。本地构建可通过
`DAYAN_BASE_DIR` 指定已有的 Dayan-base 源码树，或用 `JOBS` 调整并行度。
构建直接使用 `deps/` 下锁定的 QEMU 和 Dayan-base 提交。QEMU 提供内嵌入口和设备对接，
Dayan-base 提供固件、Server 和算子调试导出。
设置 `DAYAN_SIM_SMOKE=1` 可在打包前构建并运行一个裸机用例，同时验证内嵌启动、多实例运行和 GDB。

GitLab CI 将构建归档和 SHA-256 文件保存为 30 天的流水线产物。推送版本标签（如 `v0.1.0`）后，
CI 会将同一份归档和校验文件上传到当前项目的 Package Registry，并把下载链接添加到该标签的
Release 页面。发布使用内置的 `CI_JOB_TOKEN`。`rvnpu/software/QEMU` 和 `rvnpu/software/dayan-base` 须在各自的
Job token permissions 中将 `rvnpu/software/dayan-emu` 加入允许列表，供构建任务拉取子模块。
如果 `npu-env` 的容器镜像访问受限，也需要在 `npu-env` 项目中授权该构建项目拉取镜像。

## 架构

### QEMU 与 Dayan-emu 分离

QEMU 没有链接进 Dayan-emu。`bin/dayan-emu` 同时承担张量后端和进程启动器的
职责：它先创建共享内存，再 `fork/exec` 一个独立的 QEMU 子进程，随后建立 IPC
通道并运行各个张量执行单元。

```mermaid
flowchart LR
    Host[Host Runtime / Device API]

    subgraph QEMU[QEMU 子进程：标量前端]
        CPU[RISC-V 标量核与固件]
        SoC[dayan-v0 SoC / MMIO / CLINT]
        IQ[每 Core 张量指令与提交队列]
        FUSE[FUSE XDMA 接口]
        CPU --> IQ
        CPU <--> SoC
        FUSE <--> SoC
    end

    subgraph DAYAN_EMU[Dayan-emu 主进程：张量后端]
        Fetch[IPC 取指与提交]
        Dispatch[Core Context / 指令分发]
        Units[LSU · MAT · VEC · RVT64/MACRO]
        Context[Tensor Context / Scoreboard / Interrupt]
        Fetch --> Dispatch --> Units
        Dispatch <--> Context
        Units <--> Context
    end

    Host <--> |/tmp/virtual_npu| FUSE
    IQ --> |张量指令、操作数、Core ID| Fetch
    Fetch --> |寄存器提交、外部中断电平| IQ
    QEMU <--> |POSIX 共享 DRAM / URAM| DAYAN_EMU
```

在源码和 IPC 接口中，QEMU 被称为 **frontend**，Dayan-emu 被称为
**backend**。一次张量指令的大致流程是：

1. 固件在 QEMU 中执行。QEMU 遇到 Dayan 张量指令后，将指令、`rd/rs1/rs2`
   寄存器值和 Core ID 放入对应 Core 的队列。
2. Dayan-emu 轮询各 Core，通过 IPC 取走指令并交给 `core_context_t`。
3. 指令被分发到 LSU、MAT、VEC 或 RVT64/MACRO；每个执行单元有独立执行线程，
   Tensor Context、Scoreboard 和中断控制器属于对应 Core。
4. 需要回写标量寄存器的结果通过消息通道提交回 QEMU；张量异常会更新对应
   RISC-V Hart 的外部中断电平。
5. DRAM 和 URAM 数据直接通过共享内存访问，不经过逐字节 IPC 拷贝。

### 进程间接口

| 资源 | 方向 | 用途 |
| --- | --- | --- |
| `/tmp/card0_dayan_inst_req` | Dayan-emu → QEMU | 请求指定 Core 的下一条张量指令 |
| `/tmp/card0_dayan_inst_rsp` | QEMU → Dayan-emu | 返回有效标志、指令、操作数和时间戳 |
| `/tmp/card0_dayan_msg` | 主要为 Dayan-emu → QEMU | 寄存器提交、中断电平更新；协议也保留内存读写消息 |
| `/dram_shm_0` | 双方共享 | 4 GiB DRAM，Guest 基地址为 `0x8000_0000` |
| `/uram_shm_<core>` | 双方共享 | 每 Core 768 KiB URAM；Guest 基地址为 `0x0080_0000 + core × 0x0020_0000` |

ClusterMMU 只翻译 ≥ `0x8000_0000`（DRAM 通路）的地址；低 2GiB（URAM 与控制空间）
恒为直通，页表/FixMap 重映射对其不生效。

IPC Socket 和共享内存名称目前固定为 `card0`/上述名称，因此同一主机命名空间内
只能可靠运行一个模拟器实例。

### QEMU 侧平台

子模块中的 `dayan-v0` Machine 提供 RISC-V Hart、Boot ROM、Mailbox、
Dayan-to-Host Interrupt Handler、Dayan CLINT、Atomic Cache 窗口、每 Core URAM
和共享 DRAM。QEMU 还会在 `/tmp/virtual_npu/` 挂载 FUSE 文件系统，向 Host
Runtime 暴露：

- `xdma0_user`
- `xdma0_h2c_0`
- `xdma0_c2h_0`
- `xdma0_events_0`

### 目录结构

| 路径 | 内容 |
| --- | --- |
| `main/` | 命令行解析、共享内存创建、QEMU 子进程和多 Core 主循环 |
| `emu/` | Core Context、LSU、MAT、VEC 实现 |
| `rvt64/` | RVT64/MACRO 执行单元 |
| `include/` | 指令解码、IPC、Tensor Context、中断和执行单元接口 |
| `utils/` | 通用执行与中断实现 |
| `tests/` | LSU、MAT、VEC、Context 和中断单元测试 |
| `deps/QEMU/` | 固定版本的定制 QEMU 子模块 |

## 环境要求

- Linux；需要 POSIX Shared Memory 和 FUSE 3。
- 支持 C++20 的 GCC/G++、GNU Make、Git、Python 3、Ninja 和 `pkg-config`。
- `/dev/shm` 至少能容纳 4 GiB DRAM、所有 URAM 及系统余量。项目运行时提示推荐
  配置为 32 GiB；Docker 默认的 64 MiB 不够。
- 当前用户需要能够访问 `/dev/fuse`，并能在 `/tmp/virtual_npu` 上挂载 FUSE。

本仓库不包含 Boot ROM、Runtime 或测试 Kernel。运行完整软件栈时，可使用
`dayan-base` 提供的 Boot ROM 与 Runtime，以及单独编译的 Kernel ELF；下文使用
相对路径和占位符说明如何传入这些文件。

Ubuntu/Debian 可先安装一组基础依赖：

```bash
sudo apt-get update
sudo apt-get install -y \
  build-essential git python3 python3-venv ninja-build pkg-config \
  fuse3 libfuse3-dev libglib2.0-dev libpixman-1-dev zlib1g-dev
```

在容器中运行时，需要为容器配置足够的共享内存，并允许使用 FUSE，例如启动容器
时加入 `--shm-size=32g --device=/dev/fuse --cap-add=SYS_ADMIN`。具体权限策略应按
运行环境收紧。

运行前确保挂载点存在：

```bash
mkdir -p /tmp/virtual_npu
```

如果宿主机的 `/dev/shm` 容量不足，可调整挂载大小：

```bash
sudo mount -o remount,size=32G /dev/shm
```

## 构建

首次拉取后初始化 QEMU 子模块：

```bash
make deps
```

构建 QEMU 和 Dayan-emu：

```bash
make
```

产物为：

- `bin/dayan-emu`
- `deps/QEMU/build/dl-riscv64`

根目录 `make` 会自动配置并增量构建 QEMU。也可以只构建 QEMU：

```bash
make qemu
```

常用构建参数：

```bash
# Dayan-emu Debug 构建：-O0、调试信息和 AddressSanitizer
make clean
make BUILD_TYPE=Debug

# 使用其他兼容的 QEMU 源码目录或已有可执行文件
make clean
make QEMU_DIR=/path/to/QEMU

make clean
make QEMU_BIN=/path/to/compatible-qemu
```

`QEMU_BIN` 的绝对路径会在编译 Dayan-emu 时写入默认启动配置。更换该变量后应
先执行 `make clean`，再重新构建 `bin/dayan-emu`。QEMU 子构建不会继承 Dayan-emu 的 sanitizer、
`-march` 或 C/C++ 语言标准选项。

## 运行

命令格式：

```text
./bin/dayan-emu [-c N|--cores N] [QEMU 可执行文件及参数...]
```

- Core 数量范围为 1～8，默认为 1。
- `-c/--cores` 必须放在自定义 QEMU 命令之前。
- Dayan-emu 总会向 QEMU 传递与 Core 数一致的 `-smp N`。如果同时指定 `-c` 和
  QEMU `-smp`，以 `-c` 为准；只指定 `-smp` 时，Dayan-emu 会采用该值。
- 自定义前端必须实现本仓库的共享内存和三路 Socket 协议。普通的上游 QEMU
  不能直接替代定制 `dl-riscv64`。

查看启动器帮助：

```bash
./bin/dayan-emu --help
```

### 默认调试模式

不提供 QEMU 命令时，启动器使用构建时写入的 QEMU 路径，并等价执行：

```text
deps/QEMU/build/dl-riscv64 \
  -monitor null \
  -bios ../dayan-base/device/bl0/bootrom.elf \
  -machine dayan-v0 \
  -nographic \
  -m 4096 \
  -smp <Core 数> \
  -S -s
```

默认 Boot ROM 路径相对于启动时的当前工作目录解析；从本仓库根目录启动时，
默认使用同级 `dayan-base` 仓库中 `device/bl0/bootrom.elf` 的 Boot ROM。默认模式会暂停 CPU、在 TCP 1234
端口等待 GDB：

```bash
./bin/dayan-emu          # 1 Core
./bin/dayan-emu -c 4     # 4 Core
```

可使用 RISC-V GDB 连接：

```gdb
target remote :1234
continue
```

### 自定义固件路径

固件不在默认位置，或不希望等待 GDB 时，将完整 QEMU 命令传给启动器：

```bash
./bin/dayan-emu -c 4 \
  ./deps/QEMU/build/dl-riscv64 \
  -monitor null \
  -bios /path/to/dayan-base/device/bl0/bootrom.elf \
  -machine dayan-v0 \
  -nographic \
  -m 4096
```

启动器会在命令末尾自动加入 `-smp 4`。

### 裸机 Kernel 示例

不使用完整 Runtime、直接由 Boot ROM 加载裸机 Kernel 时，可使用：

```bash
./bin/dayan-emu \
  ./deps/QEMU/build/dl-riscv64 \
  -monitor null \
  -bios /path/to/standalone-bootrom.elf \
  -kernel /path/to/kernels_pack.elf \
  -machine dayan-v0 \
  -nographic \
  -m 4096 \
  -serial none \
  -monitor stdio \
  -S -s
```

该命令同样会等待 GDB。去掉 `-S -s` 可直接运行。

### QEMU 日志

设置 `DAYAN_QEMU_LOG` 可将 QEMU 子进程的标准输出和标准错误写入指定文件；
Dayan-emu 自身仍输出到当前终端：

```bash
DAYAN_QEMU_LOG=/tmp/dayan-qemu.log ./bin/dayan-emu -c 4
```

通常应通过 `dayan-emu` 启动 QEMU，而不是单独运行 `dl-riscv64`：后者依赖由
Dayan-emu 预先创建的共享内存和 IPC 对端。Dayan-emu 退出时会通过 parent-death signal
终止仍存活的 QEMU 子进程，避免遗留孤儿进程。

## 测试与清理

构建并运行当前单元测试：

```bash
make test
```

清理 Dayan-emu 产物：

```bash
make clean
```

`make clean` 不会删除 `deps/QEMU/build/`，因此下次构建仍会复用 QEMU 的
增量产物。

## 常见问题

### 启动时出现 `SIGBUS`

最常见原因是 `/dev/shm` 容量不足。检查 `df -h /dev/shm`，将其扩容后重新运行。
在 Docker 中应在创建容器时设置足够大的 `--shm-size`。

### 默认启动找不到 Boot ROM

默认路径是 `../dayan-base/device/bl0/bootrom.elf`。如果目录布局不同，请使用
“自定义固件路径”中的完整 QEMU 命令。

### FUSE 挂载失败

确认 `/tmp/virtual_npu` 已创建、当前用户能访问 `/dev/fuse`，且没有旧挂载占用该
目录。必要时在确认没有模拟器运行后执行：

```bash
fusermount3 -u /tmp/virtual_npu
```

### IPC 初始化反复重试或连接中断

这通常表示 QEMU 在建立 Socket 前已经退出。检查终端或 `DAYAN_QEMU_LOG`，重点
排查 Boot ROM、`dayan-v0` Machine、FUSE 权限和共享内存配置。固定 Socket 名称
也意味着不能并发启动两个实例。

### 使用文件映射替代 POSIX 共享内存

默认仍使用 `/dev/shm` 下的 POSIX 共享内存。设置 `DAYAN_EMU_SHM_DIR` 后，模拟器
和 QEMU 改为在该目录下用普通文件共享 DRAM 和 URAM，可避开 `/dev/shm` 的容量
限制。该目录由启动脚本或用户自行创建，模拟器与所选 QEMU 必须包含文件映射支持
并使用相同的 `DAYAN_EMU_SHM_DIR`；退出时由创建方清理目录。文件使用稀疏分配，
运行前应检查该目录所在文件系统的剩余空间；空间耗尽仍可能引起 SIGBUS。可通过
`DAYAN_EMU_IPC_DIR` 为模拟器与 QEMU 指定相同的私有 IPC socket 目录；未设置时
仍使用 `/tmp` 下的固定名称。不同实例还需各自独立的设备挂载目录和 server
socket。

### 清除上次运行留下的共享内存

共享内存对象不会在正常主循环中主动删除。确认没有模拟器进程正在使用它们后，
可以清除旧数据：

```bash
rm -f /dev/shm/dram_shm_0 \
  /dev/shm/uram_shm_0 /dev/shm/uram_shm_1 \
  /dev/shm/uram_shm_2 /dev/shm/uram_shm_3 \
  /dev/shm/uram_shm_4 /dev/shm/uram_shm_5 \
  /dev/shm/uram_shm_6 /dev/shm/uram_shm_7
```
