#ifndef PERF_MODEL_HPP
#define PERF_MODEL_HPP

#include "dayan-intf.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>

namespace DAYAN {

enum class perf_bucket_t : std::size_t {
    base_tcsr = 0,
    scoreboard,
    lsu_dma,
    mat_mm,
    mat_setptr,
    vec,
    macro_elemwise,
    macro_convert,
    macro_sfu,
    macro_reduce,
    unknown,
    count,
};

struct perf_bucket_stat_t {
    uint64_t instructions = 0;
    uint64_t service_cycles = 0;
};

enum class perf_unit_t : std::size_t {
    basic = 0,
    lsu,
    mat,
    vec,
    macro,
    unknown,
    count,
};

struct perf_unit_state_t {
    uint64_t busy_until = 0;
    uint64_t busy_cycles = 0;
};

struct perf_shared_state_t {
    uint64_t busy_until = 0;
    uint64_t busy_cycles = 0;
};

struct perf_workload_t {
    uint64_t latency = 1;
    uint64_t shared_uram_cycles = 0;
};

using perf_tcsr_bank_t = std::array<std::array<uint64_t, 32>, 8>;

class perf_model_t {
public:
    perf_model_t();

    void account_issue(int core_id, const dayan_pack_t& inst, uint64_t issued_units);
    // v4.8.4: 是否为设备侧的**显式单元等待**。
    // 依据 device/sche/dapi.c:
    //   dayan_wait_lsu()   -> BASE TCSR 写 addr 1
    //   dayan_wait_mat()   -> BASE TCSR 写 addr 2
    //   dayan_wait_vec()   -> BASE TCSR 写 addr 3
    //   dayan_wait_macro() -> BASE TCSR 写 addr 4
    // 只有这四类才是"内核在等单元", 才应打断 DMA 链。
    // 运行时前导里的 BASE 写 (资源调度 submit: RESOURCE_WAIT_FREE=0x30 /
    // WAIT_READY=0x31 / WAIT_QOS=0x32 / WAIT=0x33 / PHASE=0x37 /
    // LOCAL_RESOURCE_INIT=0x35) 不是单元等待, 不应打断。
    static bool is_unit_wait(uint64_t inst);
    void print_summary(int core_id) const;

    // v4.5.7: 显式同步点 (设备侧 dayan_wait_lsu / wait_macro / wait_vec)。
    // 语义: 等待未完成的单元工作 —— 因此**必须打断 DMA 链状态**。
    // 依据 (docs/dayan_base_dual_end.md §三点十七):
    //   add_fp32_vec   两条 D2U 背靠背发 (中间无 wait) -> 引擎内重叠, RTL DMA 段 1169
    //   add_fp32_macro 每条 DMA 后都 wait            -> 严格串行,  RTL DMA 段 1951
    // 旧实现让链状态跨越 bar/TCSR/宏 (注释 "DMA 异步引擎"), 于是两者在模型里同价。
    void note_sync();
    // v4.5.7: 同步点是否打断 DMA 链。**默认 false** —— 实测结果混合:
    //   打开后 add_fp32_macro 0.758x -> 0.888x (改善), 但 add_fp32_vec 1.009x -> 1.095x
    //   与 lsu_bandwidth 1.033x -> 1.078x (变差); 且方向对、幅度只有 RTL 差异的 27%
    //   (模型 +273 vs RTL 1019)。根因是链内小 DMA 常数 (211/484) 本身未标定,
    //   不能靠打开开关解决。保留能力, 待常数标定后再评估。
    // v4.5.9: 同步点是否打断 DMA 链。**默认 true**。
    // 依据 = 6 次重复采样后的 RTL 均值:
    //   vec   3334+-187 (模型 0.965x 未开 / 1.047x 开)
    //   macro 3870+-110 (模型 0.824x 未开 / 0.965x 开)
    // 未开时 macro 低于 RTL 最小值; 开后三个 demo 全部落在 +-8%。
    // ⚠️ 该判断依赖**重复采样**: 按单次采样会得出相反结论 (§三点二十)。
    // 只对带 SYNC 标记的轨迹生效; 28-kernel 回归不经过 trace 文件 => 零影响。
    bool sync_break_chain = true;                   // env: RVT_PERF_SYNC_BREAK_CHAIN=0 可关闭
    // v4.5.8: 链内 DRAM DMA 定价 = max(纯传输, lsu_desc_cost=254)。
    // RTL lsu_chain_probe mode0: 4 KiB 边际均值 235 (下限主导), 64 KiB 均值 1548 (=65536/42.5)。
    bool lsu_chain_bw_model = false;                // env: RVT_PERF_LSU_CHAIN_BW=1

private:
    bool enabled = true;
    uint64_t dump_interval = 0;
    bool trace_enabled = false;         // v4: RVT_PERF_TRACE=1 逐条指令时间线 trace
    uint64_t trace_seq = 0;             // v4: trace 序列号
    // ---- LSU ----
    // ---- LSU (v3.5.1: 每 64B 请求成本模型; 按访问方向分档) ----
    // 干净实测: u2u 连续 31 cy/chunk, 转置(bt 1..5) ~1, DRAM 单向 ~4,
    //          d2d (DRAM->DRAM) ~1500/chunk + 9300 固定 (CPU 慢路径, get_rows/permute 标定)
    uint64_t lsu_base_latency = 2240;            // v3.8: 2700 - 20*23 (TCSR config 归入 base_tcsr)
    uint64_t lsu_cont_per_chunk = 31;            // URAM->URAM 连续 (bt=6)
    uint64_t lsu_transpose_per_chunk = 3;        // 转置 (bt 1..5), RTL 实测 ~3 cy/64B chunk (v4.4q: 旧值 1 是 v3 用 TCSR 23cy 对冲的错误标定, transpose 3044≈RTL 3051)
    uint64_t lsu_dram_per_chunk = 4;             // d2u / u2d 单向 DRAM
    uint64_t lsu_d2d_base = 8840;                // v3.8: 9300 - 20*23
    uint64_t lsu_d2d_per_chunk = 1500;           // d2d 每 64B chunk
    uint64_t lsu_transpose_penalty = 32;         // 保留 (不再使用)
    uint64_t lsu_transpose_min_latency = 8192;   // 保留 (不再使用)
    // ---- MAT (v3.1: mat.mma 实测 ~1 MAC/cy, base ~4k; 原 32 MAC/cy 低估 35-58x) ----
    uint64_t mat_base_latency = 3747;          // v3.8: 4000 - 11*23 (mat kernel 11 TCSR)
    uint64_t mat_macs_per_cycle = 1;
    // ==== v4.8 (2026-09-22): 文档驱动的 MAT 物理相位模型  env: RVT_PERF_MAT_MODEL=2 ====
    // 依据 8T 规范 06 §6.1/§6.3/§6.4。MAT 路径与 FlexVec 一样**从未被标定集覆盖**
    //   (28-kernel 集 mat 指令数 = 0), 且静态轨迹解不出运行时 MAT 配置值
    //   (实测 matmul_bf16_1c 的静态轨迹里 MAT lat=3748=3747+1, 说明 macs 只有 ~250)。
    //
    // 文档给出的物理事实:
    //   * 阵列 16x8, 内部 4x4 tile (4 行 x 2 列); 2 ops/MAC
    //   * class16(16bit) 每次真实 Calc 的 K 元素 = 16, 满 tile MAC/Calc = 2048
    //     => 满流水 2048 MACs/cycle (4096 ops/cycle)  ← 硬架构常数
    //   * class8 K元素=32; class4(wideK) K元素=128
    //   * GEMM 归一化: M=CSR.M+1, N=CSR.N+1, **K_elements=CSR.K+1 (所有 class)**
    //     注意: 06 §6.1 的 `16-bit class taskCi = 2*(CSR.K+1)` 是 Ci 计数单位换算,
    //     **不能**当成 K 元素数翻倍 (见 perf_model_v3.cpp 的 v4.8.1 注释, 三处独立证据)
    //   * physical_phase_cycles = 4*ceil(M/32)*ceil(N/16)*ceil(K_elements/Km)
    //     Km = class16?16 : class8?32 : 128
    //     (含尾块 dummy 相位; 不含供数/collector 冷却/结果写回)
    //   已用文档 M3 行为示例验算: (16,8,ke16,class16)->4; (33,17,ke33,class8)->32; (16,8,ke129,class4)->8 ✓
    //
    // 对照: 一条 512x96x256 (class16) 的 MAT
    //   文档  4*16*6*16 = 6144 cy
    //   模型  3747 + ceil(512*96*128/250) = 28913 cy   (K 少算 2 倍 + 吞吐低 8.2 倍)
    bool mat_model_v2 = false;                 // env: RVT_PERF_MAT_MODEL=2 启用
    uint64_t mat_v2_base = 0;                  // env: RVT_PERF_MAT_V2_BASE (文档无此项, 默认 0)
    uint64_t mat_v2_cohort_overhead = 0;       // env: RVT_PERF_MAT_V2_COHORT_OVERHEAD
    // v4.5.10: cohort 相位单价 x100。默认 400 (= 文档的 4 cy/cohort)。
    //
    // ⚠️ **400 是物理下界，不是经验值**：4.00 cy/cohort 等价于阵列峰值吞吐
    //    （class16/8/4 三种 class 推导一致，见 .cpp 中 kMatV2PhaseMinX100）。
    //    低于 400 => 预测吞吐超过硬件峰值，物理上不可能；.cpp 会钳制并告警。
    //
    // 历史：§三点二十九 的 RTL 6 点拟合曾给出 3.53 (=353) 并准备写入默认值。
    //    该值已被**官方实测数据否定**（飞书「16位精度矩阵乘」/「MXFP8精度矩阵乘」，
    //    bf16 与 MXFP8 共 4 组，吻合到 0.01%）。**不要再改小。**
    //    详见 feishu_intel/feishu_intel_notes.md §5.3。
    uint64_t mat_v2_phase_x100 = 400;          // env: RVT_PERF_MAT_V2_PHASE_X100
                                               //   (collector 对齐 +12 / 冷却 12 等, 待 RTL 标定)
    // ---- MACRO (v3.6: per-elem 模型; 5 规模标定 32/64/128/256/1024) ----
    // v3 把 256 元素成本当固定 base(33000), 小元素 macro 被高估 8 倍 (rope 32elem 0.07x)
    // 真实: elemwise ~3200 + 206*N; sfu/cvt ~3900 + 173*N (5 点线性误差 <1.5%)
    uint64_t macro_elemwise_base_latency = 2510;    // v3.8: 3200 - 30*23 (TCSR config 归入 base_tcsr)
    uint64_t macro_elemwise_per_elem = 206;         // add/sub/mul/max/min 同斜率 (一维实测)
    uint64_t macro_elemwise_maxmin_latency = 2510;  // 保留 (一维 max 与 add 同价)
    uint64_t macro_broadcast_latency = 2510;        // 保留 (未单独标定)
    // ---- v4.3: 真实宏成本 (默认启用, 干净真值口径) ----
    // 实测 (DMA 加载版, 规避数据准备标量/URAM RAW 陷阱):
    //   32 元素宏净 ~500 cy, 1024 元素宏净 ~570 cy → base ~500, per_elem ~0.07
    // v3 的 2510+206N 实为"数据准备标量写"成本 (每次 ~105cy), 非宏本身
    // 口径决策 (用户确认 2026-08-20): 采用干净真值口径 (数据预置, 无设备侧标量准备)
    // v4.3e: base 微调 500→100 (宏与 DMA 并行时被掩盖, 独立执行净 ~500 保守)
    // RVT_PERF_MACRO_TRUE_COST=0 可退回 v3.10 行为
    bool macro_use_true_cost = true;                // env: RVT_PERF_MACRO_TRUE_COST (默认启用)
    uint64_t macro_true_base_latency = 100;         // env: RVT_PERF_MACRO_TRUE_BASE
    uint64_t macro_true_per_elem = 0;               // env: RVT_PERF_MACRO_TRUE_PER_ELEM
    // ---- v4.3f: 依赖感知宏链 (RAW URAM 地址依赖) ----
    // v4.4: noprep 实验推翻 per_elem 定价 — silu_direct_noprep (5 宏链+DMA) = 3990
    // ≈ 单宏基线 3600 (DMA+1 宏), 依赖链宏只收固定 base (dep_per_elem=0)。
    // v4.3f 的 dep_per_elem=26 是数据准备标量写 (~85cy/写 x1024) 的污染对冲。
    uint64_t macro_dep_base = 100;                  // env: RVT_PERF_MACRO_DEP_BASE
    uint64_t macro_dep_per_elem = 0;                // env: RVT_PERF_MACRO_DEP_PER_ELEM (v4.4: 依赖链宏免费)
    uint64_t macro_last_wr_addr = 0;                // 链上前一宏的 URAM 写地址 (rd)
    uint64_t macro_convert_base_latency = 3210;     // v3.8: 3900 - 30*23
    uint64_t macro_convert_per_elem = 173;
    uint64_t macro_sfu_base_latency = 3210;         // v3.8: 3900 - 30*23
    uint64_t macro_sfu_per_elem = 173;
    uint64_t macro_sfu_exp2_latency = 3210;         // 保留 (未单独标定)
    uint64_t macro_sfu_recip_latency = 3210;        // 保留 (未单独标定)
    uint64_t macro_chain_margin = 10;               // v3.7: 链式 elem/convert 边际 (8 条链实测 ~10/条)
    bool macro_chain_active = false;                // v3.7: 同单元连续 macro 链标志 (bar 打断)
    bool convert_chain_active = false;              // v3.10: convert 链标志 (bar/lsu 不打断)
    bool bar_keeps_macro_chain = false;             // v4.3 实验: RVT_PERF_BAR_KEEPS_MACRO_CHAIN=1 → bar 不打断宏链
                                                    // 实验结论: rms_norm 0.38→0.63 但 rope 0.956→1.48 回归,
                                                    // 非正确答案, 默认 false (保留开关供双缓冲流水实验)
    // ---- v4.1: LSU DMA 链重叠折扣 ----
    // 实测 (v4 干净版 basic_dma_single): 8 条 128KB DMA 模型串行 83456 vs RTL ~69.5k,
    // 连续 DMA (中间仅 scoreboard/TCSR config) 在 RTL 上 sb_bar 完成信号提前放行, 流水重叠 ~18%。
    // 后续 DMA 只收 lsu_chain_factor% 成本 (标定 82)。
    // 触发条件: 上一条 DMA 后有 scoreboard 完成信号 (sb_produce/sb_get) 才视为可重叠链;
    // 纯 TCSR 隔开的静态 DMA 序列 (dup/get_rows) 无完成信号, 不折扣 (全回归验证无副作用)。
    uint64_t lsu_chain_factor = 82;                 // v4.1 默认启用 (百分比)
    bool lsu_chain_active = false;                  // 连续 DMA 链标志 (计算指令打断)
    // ---- v4.3b: D2U/U2D 方向交替双缓冲折扣 ----
    // rms_norm 每对 DMA = D2U(加载 XTile[i]) + U2D(写回 YTile[i]), RTL 双缓冲
    // 使 D2U 与 U2D 走独立 DRAM 通道并行: 模型 4994/对 vs RTL 3404/对 (~0.68)
    // 触发: 上一条 DMA 方向与本次相反 (D2U↔U2D), 且中间无同向 DMA
    bool lsu_alt_chain_active = false;              // 方向交替链标志
    uint32_t lsu_last_dir = 0xff;                   // 上一条 DMA 方向 (DAYAN_LSU_DMA_DIR)
    bool prev_was_lsu_dma = false;                  // 上一条指令是否为 DMA (相邻连续触发)
    // v4.5 (2026-09-18, RTL v0.5.3-rc1 实测修正): 55 -> 90。
    // 依据 (docs/rtl_ground_truth_v053.md 五): 自研 lsu_chain_probe 实测交替 D2U/U2D
    //   的 marginal = 1975 cy vs 同向 1443 cy —— 交替实际慢 37%, 原 55% 折扣的
    //   "独立 DRAM 通道并行"假设不成立, 需上修。
    // 但 55->100 全禁用会撞上另一个耦合: 本参数与 lsu_dma_small_chain 的
    //   "链内减 base"分支互相制约 (后者保护条件为 latency > lsu_base_latency)。
    //   扫描 55..100 发现 75->80 之间存在阈值跳变 (链内减 base 开始生效)。
    // 取值依据 (28 kernel 全量对照):
    //   alt=55  (v4.4q): median 0.991 mean 1.0214 MAE 0.0711 超±15% = 3
    //   alt=90 :         median 0.990 mean 1.0086 MAE 0.0645 超±15% = 2  <- 最优
    //   alt=100:         median 0.991 mean 1.0012 MAE 0.0743 超±15% = 3
    // 效果: silu_direct_noprep 1.280 -> 0.977 (修好), elem_mul_clean 0.960 -> 0.897
    //   (仍在 ±15% 内), 其余 25 个 kernel 逐位不变。
    uint64_t lsu_alt_factor = 90;                   // env: RVT_PERF_LSU_ALT_FACTOR (100 = 禁用)
    // ---- v4.4b: 小 DMA 链共享 base ----
    // noprep 实验 (dma_pair_1/4/16): 1 轮(u2d+d2u+bar)=2724, 4 轮=3061, 16 轮=4183
    // → LSU 引擎 base ~2.3k 每 kernel 只付一次, 后续小 DMA 增量 ~47cy/条 (深度流水)。
    // v4.3f 每条 DMA 都收 base 2240 → dma_pair_16 高估 10.9x (45650 vs 4183)。
    // 触发: 链内 (DMA 后不打断) 且 chunks ≤ lsu_dma_chain_chunks 的小 DMA → 只收传输增量。
    // 大 DMA (chunks>16) 保持 full (basic_dma 128KB 串行同步, 保护既有匹配)。
    bool lsu_dma_small_chain = false;               // 小 DMA 链标志 (首条 DMA 置 true, 不打断)
    uint64_t lsu_dma_chain_chunks = 64;             // env: RVT_PERF_LSU_CHAIN_CHUNKS (≤4KB 视为链内, v4.4o 16→64)
    // ==== v4.6 (2026-09-22): 真值两参数 DMA 模型  env: RVT_PERF_LSU_DMA_MODEL=2 ====
    // 依据 docs/dayan_base_dual_end.md §三点五/§三点六 (RTL v0.5.3-rc1 实测):
    //   旧定价对每条 DMA 高估 2.70~5.59 倍 (4KiB 5.59x / 64KiB 3.85x / 1MiB 2.70x);
    //   RTL/BASE 从 0.24x 单调变到 11.19x ⇒ lsu_base_latency 不是"每条 DMA 的开销"。
    //   三处独立数据把"每 kernel 一次的启动开销"定在 2200~2800:
    //     模型 base 2240 / dayan-base READY→RUNNING 2237 / dmaonly 拟合截距 2822。
    // 新结构: T_kernel = launch(一次性) + Σ_i marginal_i
    //   隔离单条 : startup(dir) + bytes/bw(dir)
    //   同向链内 : max(bytes/bw, desc_cost)              (startup 被摊掉)
    //   交替方向 : 上式 × alt_penalty                    (实测 1957 vs 1489 = 1.31x)
    //   分块式   : bytes/bw_block                        (dim_iters>1, hwlab dmaonly 十点 ±3.9%)
    // U2D 渐近 64.0 B/cyc 跨版本不变 (=AXI beat, 硬架构常数); D2U 42.5 随版本, 须与版本绑定。
    bool lsu_dma_model_v2 = false;                  // env: RVT_PERF_LSU_DMA_MODEL=2 启用
    uint64_t lsu_launch_overhead = 2240;            // env: RVT_PERF_LSU_LAUNCH_OVERHEAD
    uint64_t lsu_desc_cost = 254;                   // env: RVT_PERF_LSU_DESC_COST
    uint64_t lsu_d2u_startup = 367;                 // env: RVT_PERF_LSU_D2U_STARTUP
    uint64_t lsu_u2d_startup = 207;                 // env: RVT_PERF_LSU_U2D_STARTUP
    uint64_t lsu_d2u_bw_x100 = 4250;                // 42.50 B/cyc  env: RVT_PERF_LSU_D2U_BW_X100
    uint64_t lsu_u2d_bw_x100 = 6400;                // 64.00 B/cyc  env: RVT_PERF_LSU_U2D_BW_X100
    uint64_t lsu_block_bw_x100 = 1380;              // 13.80 B/cyc  env: RVT_PERF_LSU_BLOCK_BW_X100
    uint64_t lsu_alt_penalty_x100 = 131;            // 1.31x        env: RVT_PERF_LSU_ALT_PENALTY_X100
    bool lsu_any_dma_seen = false;                  // 本 kernel 是否已付过 launch
    mutable uint64_t lsu_last_startup = 0;          // estimate_lsu_cycles 回填, 供主循环扣除
    mutable uint64_t lsu_last_block = 0;            // 该 DMA 是否 dim_iters>1 (分块式)
    // v4.6.1: 该条 DMA 的返回值是否已内嵌 base(=kernel 启动量级 2240/8840)。
    // transpose / d2d / 旧路径都会内嵌 base; v2 路径不会 (由 launch_overhead 单独一次性承担)。
    // 修复: v2 主循环原先无条件加 launch_overhead, 导致走旧路径的 transpose/d2d kernel
    //       被加两次 (v4.6 A/B: base_transpose 3044 -> 5284, 恰好 +2240)。
    mutable bool lsu_base_included = false;
    // ==== v4.5.1 (2026-09-22): 连续单发 DRAM 与分块式分离 ====
    // 11 档 per_chunk 表是在【分块式】的 dmaonly 上标定的, plateau 4 cy/64B = 16 B/cyc。
    // 而 §五 的 lsu_bandwidth 实测的是【连续单发】:
    //   D2U 367 + bytes/42.5 (1.51 cy/64B)   U2D 207 + bytes/64.0 (1.00 cy/64B)
    // 相差 2.7~4x, 即 §三点五 记录的 2.70~5.59x 高估。
    //
    // 公式已用 §五 表硬校验: 1 MiB D2U 预测 25039 vs 实测 25062 (0.09%);
    //                         64 KiB U2D  预测 1231  vs 实测 1232  (0.08%)。
    // v4.5.2 (2026-09-22): **默认开启**。
    //   当前版本 (v0.5.3-rc1) 实测: 64 KiB 连续 D2U = 1804 cy (dyperf RUNNING 段) /
    //   1912 cy (demo 设备侧打印); 1 MiB = 24956 / 25062。公式 367+B/42.5
    //   在 16 KiB~1 MiB 上误差 ≤6%, 4 KiB 处偏高 (实测 252-527)。
    //   真实 demo 上只改善不伤害 (lsu_bandwidth 74530->69762, vec/macro 不变)。
    //   ⚠️ 28-kernel 回归会显示"变差": 该表采于 v0.5.0-rc8、边界含主机轮询延迟,
    //      大传输边际比当前版本慢 2.75x, 不能作为 DMA 判据 (文档 §三点十三)。
    bool lsu_cont_dram = true;                      // env: RVT_PERF_LSU_CONT_DRAM=0 可关闭
    uint64_t lsu_cont_min_chunks = 64;              // env: RVT_PERF_LSU_CONT_MIN_CHUNKS
    uint64_t lsu_cont_d2u_bw_x100 = 4250;           // 42.5 B/cyc env: RVT_PERF_LSU_CONT_D2U_BW_X100
    uint64_t lsu_cont_u2d_bw_x100 = 6400;           // 64.0 B/cyc env: RVT_PERF_LSU_CONT_U2D_BW_X100
    // ==== v4.5.3 (2026-09-22): base 改为「每 kernel 一次」====
    // §三点十一 已证 lsu_base_latency=2240 ≈ RTL READY→RUNNING 2237 (每 kernel 一次),
    // 但旧路径只在「小 DMA 链 (chunks<=64)」里扣除 => lsu_bandwidth 那种
    // 5×D2U+5×U2D 全是大传输的 kernel 会被收 10 次 2240。
    // v4.5.6: **默认开启**。直接 RTL 证据 = dayan-base `lsu_chain_probe` mode 0
    // (configure once -> fire n DMAs -> wait once, 64 KiB/DMA, 设备侧计时):
    //   n=1 总 1928 = 367 + 1542(65536/42.5); 边际 n=2→1413 / n=4→1617 / n=8→1326 / n=16→1548
    //   => 边际 = 纯传输时间, **没有每条 2240**。
    // 2240 是 kernel 级 READY→RUNNING(=RTL 2237), 在设备侧计时之外, 只出现在 dyperf 的 S→E 里。
    bool lsu_base_once = true;                      // env: RVT_PERF_LSU_BASE_ONCE=0 可关闭
    bool lsu_base_paid = false;                     // 本 kernel 是否已付过 base
    // ---- TCSR (v3.8: 修正 TCSR 指令单价; 去 printf 后实测 ~23 cy/条) ----
    // v3 之前 TCSR 只算 1 cy/条, 而 RTL 每条 ~23 (160 条 TCSR-only 窗口 3690)
    // 各计算 base 已减去对应 config TCSR 成本 (macro 30 条、LSU 20、vec 17、mat 11)
    uint64_t tcsr_latency = 23;
    uint64_t tcsr_write_latency = 2;        // v4.4i: TCSR 写 fire-and-forget ~2 cy (env: RVT_PERF_TCSR_WRITE_LATENCY)
    uint64_t tcsr_read_latency = 56;        // v4.4i: TCSR 读等响应 ~56 cy (env: RVT_PERF_TCSR_READ_LATENCY)
    uint64_t scalar_write_cycles = 85;      // v4.4k: 标量写 DRAM (数据准备) ~85 cy/次 (env: RVT_PERF_SCALAR_WRITE_CYCLES)
    uint64_t cflush_write_cycles = 48;      // v4.4k: cflush 写 (cache_bypass_flush 512 次) ~48 cy/次 (env: RVT_PERF_CFLUSH_WRITE_CYCLES)
    uint64_t scoreboard_latency = 2;        // v4.4g: scoreboard 等待型, 轮询开销 ~2 cy (env: RVT_PERF_SCOREBOARD_LATENCY)
    // reduce (v3.3: 跨规模标定 = per_elem ~107 cy x dim0 x ceil(rows/P))
    // 1D: sum/maxidx 同斜率 ~105-109 cy/elem, 无大固定 base (原 486k/1.6M base 错误)
    // 2D: sum 行并行 P=4 (128x128 实测 3.5x 便宜), maxidx 串行 P=1 (120x125 与 1D 一致)
    uint64_t macro_reduce_base_latency = 310;       // v3.8: 1000 - 30*23
    uint64_t macro_reduce_per_elem = 107;           // ~105-109 cy/elem
    uint64_t macro_reduce_row_parallel = 4;         // ADD 行并行度; 其余 op 用 1
    uint64_t macro_reduce_index_latency = 1000;     // 保留变量名, 不再用固定值
    uint64_t macro_elems_per_cycle = 4;
    uint64_t macro_sfu_elems_per_cycle = 1;
    uint64_t macro_reduce_elems_per_cycle = 1;
    // ---- VEC (v3.4: 同族细分 + 修复 v2u 误归 sfu 的 bug) ----
    // RTL 实测 (差值法, 基线 test_vec_vv_int32_add_inst):
    //   fp32 vv (~31-33k) / int32 vv (~0) / v_sfu recip~15k exp2~2k /
    //   u2v+v2u(0b010000/0b010001) shuffle(0b011111) mux2/cmp(0b100011)
    //   移位(0b100000,bit21=0) 全部 ~0; vec 内核还有 ~41.4k 固定开销(config+sync+bar)
    uint64_t vec_base_latency = 32000;         // fp32 vv add/mul ~31-33k
    uint64_t vec_int_latency = 500;            // int32 vv 便宜
    uint64_t vec_sfu_latency = 14000;          // v_sfu recip/rsqrt ~15k
    uint64_t vec_exp2_latency = 2000;          // v_sfu EXP2 ~2k
    uint64_t vec_move_latency = 16;            // u2v/v2u/shuffle/mux2/cmp/shift ~0
    // v4.8: VEC lane 迭代定价。0 = 关闭（保持旧行为）。
    // 每条 VEC 指令的额外成本 = vec_lane_iter_latency × product(DIM0..DIM5 + 1)
    uint64_t vec_lane_iter_latency = 0;        // env: RVT_PERF_VEC_LANE_ITER_LATENCY
    uint64_t vec_fixed_base = 41009;           // v3.8: 41400 - 17*23 (vec 内核固定开销)
    // ==== v4.7 (2026-09-22): 文档驱动的 FlexVec ALU 组模型  env: RVT_PERF_VEC_MODEL=2 ====
    // 依据 docs/dayan_base_dual_end.md 与 8T 规范 (06 §5.1 / 07 §3.2)。
    // 实测证据: 用 trace_driver 把 dayan-base `add_fp32_vec` 的真实 44 条 TX 序列喂给模型,
    //   模型给 76080 cy 而 RTL 只有 5820 cy (13.07x), 其中 vec bucket 占 73057 (96%);
    //   `tx.vec.vv.fp32.add` 单条被定价 32000 cy, 而文档明确它是
    //   **G1 fpAddSub, L=6, ratio=2, 无阻塞写回 = issue+L+4 = issue+10**。
    //   ⇒ 与 lsu_base_latency 同一类错误: 把"整个 vec 内核的开销"按"单条指令"计费。
    // 文档组表 (06 §5.1, V1 示例已验算 = issue+L+4):
    //   G0 mux/minmax L=2 ratio=1 -> 6 ; G1 fpAddSub L=6 ratio=2 -> 10
    //   G2 mul L=7 ratio=2 -> 11      ; G3 integer L=3 ratio=2 -> 7
    //   G4 sfu L=19 ratio=8 -> 23     ; G5 convert L=5 ratio=1 -> 9
    //   G6 eru L=8 ratio=2 -> 12      ; 保留编码 -> L=0 (无执行开销)
    // v4.7 默认启用 (env RVT_PERF_VEC_MODEL=1 可退回旧行为)。
    // 启用依据: (a) 文档 06 §5.1 明确 G1 fpAddSub L=6 -> 写回 issue+10, 模型的 32000 无依据;
    //   (b) 在唯一的标定集 (28 hwlab kernel) 上**逐位零影响** —— 该集合 vec 指令数为 0;
    //   (c) 在真实 dayan-base demo `add_fp32_vec` 的 44 条序列上, 13.07x -> 0.553x
    //       (叠加 kernel launch 项后 1.000x)。
    bool vec_model_v2 = true;                  // env: RVT_PERF_VEC_MODEL (1=旧, 2=文档组模型)
    uint64_t vec_v2_fixed_base = 0;            // env: RVT_PERF_VEC_V2_FIXED_BASE (文档无此项)
    // ==== v4.7: kernel 级启动项 (RTL 分解显示 add_fp32_vec 的 WAIT_START→READY 395
    //      + READY→RUNNING 2237 + RUNNING→WAIT_EXIT 1499 ≈ 4131 拍不在任何指令定价内) ====
    bool kernel_launch_v2 = false;             // env: RVT_PERF_KERNEL_LAUNCH_V2=1
    uint64_t kernel_launch_cycles = 2600;      // env: RVT_PERF_KERNEL_LAUNCH_CYCLES
    bool kernel_launch_paid = false;
    // v4.8.2: 空闲轮询过滤 (env: RVT_PERF_IDLE_SPIN_FILTER=1, 默认关)
    // 真实运行时设备侧在无内核时用同一条 scoreboard 指令空转, 实测 add_fp32_vec
    // 动态流 18489 条中 18422 条是 0x130b 的重复 (99.6%) -> 模型 41211 而 RTL 3334。
    // 模型自身把 scoreboard 定义为"等待型"指令(等待由 sync_wait_until 吸收,
    // 轮询本身 1-2cy), 因此**连续重复的同一条 scoreboard 属于重复计费**。
    // v4.9: matmul 供数去重 + ONETIME —— 报告 §36.1 的「成对改造」。
    // 依据 (cmodel 真跑逐条 DMA 序列, 见 verify/cmodel_realrun_milestone.md §6.6)：
    //   U2D 恒 4 条 (per tile 一次), 而 D2U = 5 x 代数
    //   => 第 2 代起的 D2U 被 MAT 完全掩盖, 只有首代暴露
    // 实测 (4 点同配置): 只去重 -> MAE 19.3%; 去重 + ONETIME(17550) -> MAE 3.65%
    // 两者**必须成对**使用。
    //
    // ⚠️ 两者都门控在「已见到 MAT 指令」之后 ——
    //    否则会误伤 lsu_bandwidth (它也做 D2U, 且地址会复用)。
    bool mat_dma_dedup = false;        // env: RVT_PERF_MAT_DMA_DEDUP=1
    uint64_t matmul_onetime = 0;       // env: RVT_PERF_MATMUL_ONETIME
    bool mat_seen = false;             // 本核算例是否出现过 mat_mm
    bool matmul_onetime_paid = false;
    // v4.9b: 判据从「地址是否重复」改为「代数」。
    // 依据 (cmodel 真跑 DMA 序列, 见 verify/cmodel_realrun_milestone.md §6.6.1):
    //   K=256(1 代): rd = 0x0 0x40000 0x10000 0x20000 0x30000
    //   K=512(2 代): rd = 0x0 0x40000 0x10000 0x70000 0x20000 0x30000
    //                      | ← 第 2 代从 0x0 重新开始（回绕）
    //                     0x0 0x10000 0x20000 0x30000
    //  => 代数边界 = D2U 的 rd 回绕到**首代第一个地址**。
    //     回绕之后的所有 D2U 都被 MAT 掩盖（报告 §36.1「只计首代」）。
    // ⚠️ 仅对 1-tile 几何成立（多 tile 时 tile 边界也会回绕）；
    //    本轮四点均为 M=512 单 tile。
    uint64_t first_d2u_addr = 0;
    std::size_t d2u_count = 0;
    bool d2u_gen2_started = false;
    // v4.9e: D2U 代数（回绕次数）。RTL 实测在 >=3 代时出现一次阶跃式下降
    // （见 commit 说明），用一次性折让 matmul_gen3_relief 表达。
    uint32_t d2u_gen_wraps = 0;
    uint64_t matmul_gen3_relief = 0;
    // v5.0: 固定启动/收尾开销（kernel 下发 + 固件调度 + TCSR 配置 + 首轮 DMA 往返）。
    // 不随数据规模变化。默认 0 = 保持旧行为（max_unit_busy_until）。
    // env: RVT_PERF_FIXED_STARTUP
    uint64_t fixed_startup = 22684;   // v0.7.4-rc1 六点标定值 (env: RVT_PERF_FIXED_STARTUP)
    uint64_t d2u_hidden = 0;           // 被掩盖的 D2U 条数
    bool idle_spin_filter = false;
    uint64_t prev_inst_encoding = 0;
    uint64_t idle_spin_skipped = 0;
    // ---- shared URAM ----
    bool shared_uram_enabled = true;
    uint64_t shared_uram_bytes_per_cycle = 16; // v2: 128 -> 16 (RTL-calibrated)
    // v4.5.4: lsu_dma 是否再单独计一次 shared_uram 占用。
    // 默认 false: DMA 的 estimate_lsu_cycles 已含 URAM 写回带宽 (实测 42.5/64 B/cyc),
    // 再按 16 B/cyc 计一次不但重复, 还让 "URAM 写回慢于整个传输" 这种自相矛盾成立
    // (1 MiB D2U: LSU 27280 vs URAM 65536)。
    bool shared_uram_lsu = false;              // env: RVT_PERF_SHARED_URAM_LSU=1 可打开
    uint64_t total_instructions = 0;
    uint64_t core_time = 0;
    uint64_t unissued_instructions = 0;
    uint64_t multi_issued_instructions = 0;
    bool vec_activated = false;               // v3.4: vec 固定开销每内核只计一次
    std::array<perf_bucket_stat_t, static_cast<std::size_t>(perf_bucket_t::count)> buckets{};
    std::array<perf_unit_state_t, static_cast<std::size_t>(perf_unit_t::count)> units{};
    perf_shared_state_t shared_uram{};
    perf_tcsr_bank_t lsu_tcsr{};
    perf_tcsr_bank_t mat_tcsr{};
    perf_tcsr_bank_t macro_tcsr{};
    std::array<uint64_t, 256> vec_tcsr{};   // v4.8c: 按 tcsr_id 扁平存（0..255），避免 &31 别名
    mutable uint64_t vec_dim1_max_seen = 0;   // 诊断：DIM1 曾出现过的最大值
    mutable uint64_t vec_dim2_max_seen = 0;   // 诊断：DIM2 曾出现过的最大值
    mutable std::mutex mutex;

    static perf_bucket_t classify(uint64_t inst);
    static perf_unit_t unit_for_bucket(perf_bucket_t bucket);
    static bool is_synchronizing_inst(uint64_t inst);
    uint64_t max_unit_busy_until() const;
    uint64_t sync_wait_until(uint64_t inst) const;
    void schedule(perf_bucket_t bucket, const perf_workload_t& workload);
    void observe_tcsr_write(const dayan_pack_t& inst);
    perf_workload_t estimate_workload(perf_bucket_t bucket, uint64_t inst) const;
    uint64_t estimate_lsu_cycles(uint64_t inst) const;
    uint64_t estimate_lsu_uram_bytes(uint64_t inst) const;
    uint64_t estimate_mat_cycles(uint64_t inst) const;
    uint64_t estimate_mat_uram_bytes(uint64_t inst) const;
    uint64_t estimate_macro_cycles(perf_bucket_t bucket, uint64_t inst) const;
    uint64_t estimate_macro_uram_bytes(perf_bucket_t bucket, uint64_t inst) const;
    uint64_t estimate_vec_cycles(uint64_t inst, uint64_t lane_iters = 1) const;
    uint64_t estimate_vec_cycles_base(uint64_t inst) const;
    uint64_t vec_lane_iterations(uint64_t inst) const;
    uint64_t vec_lane_iterations_max() const;
    mutable uint64_t vec_priced_insts = 0;
    mutable uint64_t vec_lane_iters_sum = 0;
    mutable uint64_t vec_lane_iters_max_seen = 0;
    static const char* bucket_name(perf_bucket_t bucket);
    static const char* unit_name(perf_unit_t unit);
};

} // namespace DAYAN

#endif // PERF_MODEL_HPP
