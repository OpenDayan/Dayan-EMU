# dayan-emu 性能模型（perf model）使用说明

> 本文件面向**三类读者**：只想跑模型的人、要标定/改参数的人、要改模型的人。
> 版本：**v1.0 六层重标定收尾版（2026-12-02）**；基线 CP：sm152 = 643,384 / sm128 = 158,434。

## 1. 这是什么 / 不是什么

**是**：一个**默认关闭**的周期估算模型，挂在 dayan-emu 的指令流上，按 6 层（LSU/DMA、VEC、MAT、同步/TCSR、启动 S+T、标量 CPI）给每次 kernel 运行算一个 `cycles`。

**不是**：不是周期精确仿真器，也不替代 RTL；它是**标定过的估算器**，在「中大型 shape」上与 1c-2t RTL 的偏差 ≤ 4.7%（见 §7 适用区）。

**零影响保证**：不设任何 `RVT_PERF_*` 时，模型完全静默、行为与无模型完全一致。

## 2. Quick start（一条命令）

```bash
# 1c-2t 平台：用内置 profile 跑一个现成 demo
RVT_PERF_ENABLE=1 RVT_PERF_PROFILE=perf-profiles/small-1c2t-v077.ini \
RVT_PERF_MAT_V2_PHASE_X100=1600 \
  ./scripts/run.sh --binary demos/matmul_bf16_1c 512 384 256
```

输出末尾会看到：

```
[PROFILE] sha256=<sha>  <path>
[perf-cp][core 0] critical_path=<CP> events=<n>
[perf][core 0] inst=<n> cycles=<CP + fixed_startup> unissued=0 multi_issued=0
```

> `cycles = CP + fixed_startup`（默认 12,682）。只看 `cycles` 即可。

## 3. profile 用法

- profile 是 **ini 文件**，由 `RVT_PERF_PROFILE=<path>` 加载；优先级 **env > profile > 代码默认**（env 设了就不被 profile 覆盖）。
- 内置：`perf-profiles/small-1c2t-v077.ini`（1c-2t，L1–L5 已按实测回填）。
- 校验：启动时打印 `[PROFILE] sha256=…`，与 `perf-profiles/README.md` 里登记的值比对即可。
- 写自己的 profile：照抄一份、只改要动的键；**未知键会报错退出**，「未测」值会被跳过并告警。

## 4. env 速查（按 6 层分组）

| 层 | 主要 env | 说明 |
|---|---|---|
| **L1 LSU/DMA** | `RVT_PERF_LSU_CONT_D2U_BW_X100`、`..._CONT_U2D_BW_X100`、`..._D2U_STARTUP`、`..._U2D_STARTUP`、`..._ALT_FACTOR`、`..._CHAIN_FACTOR`、`..._QUEUED_NO_STARTUP`、`RVT_PERF_MAT_DMA_DEDUP` | 1c-2t 实测：D2U **3023**、U2D **2753**、启动 354 / 121 |
| | `RVT_PERF_RECAL_PER_CHUNK` + `RVT_PERF_PER_CHUNK_LIST` | tier 11 档（**默认关**，见 §7）|
| **L2 VEC** | `RVT_PERF_VEC_FORK_PRICING` | 纯单价在代码里是常量（`vec_segment_price_units()`），profile 里只做「与常量一致」校验 |
| **L3 MAT** | `RVT_PERF_MAT_V2_PHASE_X100`、`RVT_PERF_MAT_V2_BASE` | 1c-2t **1600**、4c **400**；base 保持 0 |
| **L4 同步/TCSR** | `RVT_PERF_TCSR_READ_LATENCY`、`..._TCSR_WRITE_LATENCY` | 实测 **15** / **6**（1c=4c）|
| **L5 启动 S+T** | `RVT_PERF_FIXED_STARTUP` | 全局 12,682（matmul 族）|
| | `RVT_PERF_RECAL_FIXED_STARTUP_BY_FAMILY` | 按族（softmax 5,820 / vec 3,054），**默认关** |
| **L6 标量 CPI** | —（阻塞）| 见 §7「E」 |
| 通用 | `RVT_PERF_ENABLE`、`RVT_PERF_CRITICAL_PATH`、`RVT_PERF_TRACE`、`RVT_PERF_CP_TRACE` | `TRACE=1` 打印逐条 `[perf-trace]`（只读）|

## 5. 6 层结构与计费入口

| 层 | 计费入口（文件:符号） |
|---|---|
| L1 | `emu/perf_model.cpp`：`account_issue()` 中 `bucket == lsu_dma` 分支 / `lsu_*` 成员 |
| L2 | `emu/perf_model.cpp`：`vec_segment_price_units()`、`vec_fork_cost_units()` |
| L3 | `emu/perf_model.cpp`：`mat_mm` 分支 + `mat_v2_*` 参数（`cohorts = ⌈M/32⌉·⌈N/16⌉·⌈K/Km⌉`）|
| L4 | `emu/perf_model.cpp`：`base_tcsr` / `scoreboard` 分支（`tcsr_*_latency`）|
| L5 | `emu/perf_model.cpp`：`print_summary()` 里 `total_cycles = tensor_max + fixed_startup` |
| L6 | 标量成本来自 `scalar_write_cycles` / `cflush_write_cycles`（当前无独立标量 CPI 项）|

> 行号会漂，以当前分支为准；用 `rg "RVT_PERF_" emu/perf_model.cpp` 可快速定位。

## 6. 怎么标定（探针清单）

模型参数全部来自**独立探针 + RTL 实测**，不是拟合出来的：

| 层 | 探针 / 方法 | 取数脚本 |
|---|---|---|
| L1 | `lsu_sc_probe*`（D2U/U2D 带宽、启动、tier 分档）| 工程仓 `perf-evidence/` |
| L2 | `vec_sc_probe`（8 项纯单价，`tasks=1/dist=15`）| 同上 |
| L3 | `mat_sc_probe`（n-sweep，`cohorts` 线性）| 同上 |
| L4 | `tcsr_sc_probe`（读/写 × N{sweep}，**DESC 必须声明 `lsu/mat/vec tcsr=1`**）| 同上 |
| L5 | dyperf trace 的 `S` / `T`（§12.2 定义）| `spt.py`（S/T）、`tot.py`（总周期）|
| L6 | `scalar_sc_probe`（4 模式稳态吞吐）| 同上 |

**复现方式**：每条 RTL 证据都在 `perf-evidence/<batch>/`（json + log），脚本与路径见工程仓 `docs/`。标定文档本身**不进 dayan-emu 主树**，只在本 README 给「怎么用」。

## 7. 已知边界（**重要：先看这节再判断模型好坏**）

**A. 适用区（中大型 shape）**
- 开封验证：中大型 shape **|误差| ≤ 4.7%**（H4 −0.7%、B3 −0.3%、B4 +2.8%、B2 −4.7%）；
- 校准集 15 点：**11/15 在 ±10% 内**（平均 11.0%）。

**B. 极小 shape 会偏**
- **极小 matmul 低估**：`64×192×128` **−25.8%**、`96×256×192` **−18.3%**（与 `128×384×256` 的 −15.0% 同向，M×N 越小越低估）；
- **窄宽 softmax 高估**：`64×200` **+28.3%**、`96×160` **+14.0%**（与大 softmax 的 −11% 方向相反）；
- **`add_fp32_vec` 高估 +114.9%**（其 RTL 总量仅 3,339、S+T 占 84%，模型仍按 DMA/VEC 计价）。

**C. `k_lsu_bandwidth`：RTL `-19` 不可跑**
- 该点**不计入精度分母**；模型对它的数字仅作参考。

**D. L1 tier（`RVT_PERF_RECAL_PER_CHUNK`）默认关的原因**
- 开启会显著改变 softmax / vec 两族（sm152 **−7.84%**、s52 **−20.86%**、addvec **−24.15%**），方向不利；
- 因此**保持默认关**，只在诊断时按需打开。

**E. L6 标量 D 接口阻塞**
- 当前 `[p2-scal]` 计数对 Dayan 密集 kernel 失效（sm152 出现负差值），**没有可靠的净标量指令数通道**；
- 因此本轮只有**稳态吞吐**（0.50 / 0.75 / 0.92 cy/inst），**没有**把标量 CPI 接入模型；
- 见工程仓 `docs/layer6-scalar-rtl-20261202.md`。

## 7.1 本 MR 与个人归档仓的范围差异

- 本仓（上游）的 perf model 只含**可观测性增强**（`RVT_PERF_PROFILE` 加载器 + `[CENSUS]`/`[RWDEP]` 只读插桩 + `[SCALAR]` 打印）；
- **P1 关键路径（`RVT_PERF_CRITICAL_PATH`）与 VEC-fork 计价**目前只在个人归档分支
  （`zhanghaoyang/rvtng-cmodel:perf-6layer-20261202`）上，**未进上游**；
- `[SBDIV]`（scoreboard 严格/回退计数）也**未随本 MR 提交**——它依赖 CP 那套「严格 scoreboard」计数，上游没有该字段，硬塞会造成误导；
- 因此个人仓与本 MR 的 diff 范围**可以不一致**：个人仓是「完整本地能力归档」，本 MR 只收「默认关、只打印、零计价」的部分。

## 8. 证据与验证

- **基线回归口令**（不设任何新开关，应逐位不变）：
  ```bash
  RVT_PERF_ENABLE=1 RVT_PERF_CRITICAL_PATH=1 RVT_PERF_FIXED_STARTUP=12682 \
  RVT_PERF_MAT_DMA_DEDUP=0 RVT_PERF_LSU_ALT_FACTOR=100 RVT_PERF_LSU_CHAIN_FACTOR=100 \
  RVT_PERF_LSU_CONT_U2D_BW_X100=2918 RVT_PERF_LSU_QUEUED_NO_STARTUP=1 RVT_PERF_VEC_FORK_PRICING=1 \
    ./scripts/run.sh --binary demos/softmax_ci 152 200   # 期望 CP=643,384 cycles=656,066
  ```
- **完整证据**（逐层报告、15 点/8 点对账、开封报告）在性能工程仓：
  `02-性能建模工程/docs/`（`l1-l5-snapshot`、`gate-16pt-eval`、`final-unseal-report` …），
  原始 trace 在 `perf-evidence/<batch>/`。
- **本仓只保留**：模型代码 + `perf-profiles/` + 本 README。

## 9. 常见问题

| 现象 | 原因 / 处理 |
|---|---|
| 没有任何 `[perf]` 输出 | 没设 `RVT_PERF_ENABLE=1`（默认关）|
| `[PROFILE] applied 0 key(s)` | profile 里全是「未测」或路径不对 |
| profile 报「未知键」退出 | 键名拼错，或该键属于「延迟键」（如 VEC 单价，只做一致性校验）|
| `cycles` 与别人差 0.5% | 大 shape（m1536/m2048）在 emu 里有 ±0.5% 双峰，取多次中位 |
| 想改默认值 | **不要**改代码默认；用 profile 或 env（仓库约定：默认值保持保守）|
