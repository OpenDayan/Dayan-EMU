#ifndef DAYAN_PERF_LEGACY_HPP
#define DAYAN_PERF_LEGACY_HPP

#include "dayan-intf.h"
#include "perf.hpp"
#include "tensor_context.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <optional>

namespace DAYAN {

const char* legacy_setting(const char* key);

inline uint64_t max_u64(uint64_t a, uint64_t b) {
    return a > b ? a : b;
}

inline uint64_t min_nonzero(uint64_t value) {
    return value == 0 ? 1 : value;
}

inline uint64_t ceil_div(uint64_t numerator, uint64_t denominator) {
    denominator = min_nonzero(denominator);
    return numerator / denominator + (numerator % denominator != 0);
}

inline uint64_t product4(uint64_t a, uint64_t b, uint64_t c, uint64_t d) {
    return a * b * c * d;
}

// 读环境变量判断开关。变量未设置时返回 fallback。
// 默认值必须显式传：不要依赖「未设置=开启」，否则合并主干后
// 所有使用者的日志都会被逐指令 trace 刷爆。
inline bool env_is_enabled(const char* value, bool fallback = true) {
    if (value == nullptr) {
        return fallback;
    }
    return std::strcmp(value, "0") != 0 &&
           std::strcmp(value, "false") != 0 &&
           std::strcmp(value, "off") != 0;
}

inline uint64_t env_to_u64(const char* value, uint64_t fallback) {
    if (value == nullptr || *value == '\0') {
        return fallback;
    }
    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(value, &end, 10);
    if (end == value) {
        return fallback;
    }
    return static_cast<uint64_t>(parsed);
}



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

enum class perf_unit_t : std::size_t {
    basic = 0,
    lsu,
    mat,
    vec,
    macro,
    unknown,
    count,
};

struct perf_workload_t {
    uint64_t latency = 1;
};

using perf_tcsr_bank_t = std::array<std::array<uint64_t, 32>, 8>;

struct mat_geometry_t {
    uint32_t tile_m = 16;
    uint32_t tile_n = 8;
    uint32_t tile_k_16bit = 16;
    uint32_t tile_k_8bit = 32;
    uint32_t tile_k_4bit = 128;
    uint32_t cohort_tiles_m = 2;
    uint32_t cohort_tiles_n = 2;
    uint32_t phase_reference_m = 32;
    uint32_t phase_reference_n = 16;

    uint64_t reduction_tile(uint64_t klass) const;
    uint64_t reference_tiles() const;
};

struct pipeline_config_t {
    uint32_t lsu_uram_startup_latency = 0;
    uint32_t lsu_uram_tail_latency = 0;
    std::optional<uint32_t> mat_startup_latency;
    uint32_t mat_tail_latency = 0;
    uint32_t vec_startup_latency = 0;
    uint32_t vec_tail_latency = 0;
    uint32_t vec_cpi_x1000 = 0;
};

class perf_model_t {
public:
    perf_model_t(mat_geometry_t geometry, perf::memory_config_t memory,
                 pipeline_config_t pipeline = {});

    perf::command_t quote(const dayan_pack_t& inst);
    perf::command_t quote_vec_fork(std::deque<dayan_pack_t>& words, uint64_t count, uint64_t control);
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

private:
    void note_sync();
    perf::memory_config_t memory;
    pipeline_config_t pipeline;
    bool sync_break_chain = true;
    uint64_t lsu_base_latency = 2240;
    uint64_t lsu_cont_per_chunk = 31;
    uint64_t lsu_transpose_per_chunk = 3;
    // ---- MAT (v3.1: mat.mma 实测 ~1 MAC/cy, base ~4k; 原 32 MAC/cy 低估 35-58x) ----
    uint64_t mat_base_latency = 3747;          // v3.8: 4000 - 11*23 (mat kernel 11 TCSR)
    uint64_t mat_macs_per_cycle = 1;
    bool mat_model_v2 = true;
    uint64_t mat_v2_base = 0;
    uint64_t mat_v2_cohort_overhead = 0;
    mat_geometry_t mat_geometry;
    uint64_t mat_v2_phase_x100 = 400; // Cycles ×100 for the reference region.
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
    uint32_t lsu_last_dir = 0xff;
    bool prev_was_lsu_dma = false;
    uint64_t lsu_alt_factor = 90;
    bool lsu_dma_small_chain = false;
    uint64_t lsu_dma_chain_chunks = 64;
    bool lsu_dma_model_v2 = false;
    uint64_t lsu_launch_overhead = 2240;
    bool lsu_any_dma_seen = false;
    bool lsu_base_once = true;
    bool lsu_base_paid = false;
    // ---- TCSR (v3.8: 修正 TCSR 指令单价; 去 printf 后实测 ~23 cy/条) ----
    // v3 之前 TCSR 只算 1 cy/条, 而 RTL 每条 ~23 (160 条 TCSR-only 窗口 3690)
    // 各计算 base 已减去对应 config TCSR 成本 (macro 30 条、LSU 20、vec 17、mat 11)
    uint64_t tcsr_write_latency = 2;        // v4.4i: TCSR 写 fire-and-forget ~2 cy (env: RVT_PERF_TCSR_WRITE_LATENCY)
    uint64_t tcsr_read_latency = 56;        // v4.4i: TCSR 读等响应 ~56 cy (env: RVT_PERF_TCSR_READ_LATENCY)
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
    bool idle_spin_filter = false;
    uint64_t prev_inst_encoding = 0;
    bool vec_activated = false;               // v3.4: vec 固定开销每内核只计一次
    tensor_context_snapshot_t context = tensor_context_snapshot_t::defaults();
    std::array<std::array<uint64_t, 32>, 16> lsu_tcsr{};
    perf_tcsr_bank_t mat_tcsr{};
    perf_tcsr_bank_t macro_tcsr{};
    std::array<std::array<uint64_t, 6>, 4> vec_dims{};

    static perf_bucket_t classify(uint64_t inst);
    static perf_unit_t unit_for_bucket(perf_bucket_t bucket);
    static perf::block_t make_block(uint64_t cycles, uint64_t uram_bytes);
    perf::command_t quote_lsu(uint64_t inst, uint64_t extra_cycles);
    const std::array<uint64_t, 32>& lsu_registers(uint64_t inst) const;
    uint64_t estimate_lsu_uram_cycles(uint64_t inst, uint64_t extra_cycles);
    perf::command_t quote_mat(uint64_t inst, uint64_t extra_cycles) const;
    perf::block_t quote_vec(uint64_t inst, uint64_t cycles) const;
    perf::block_t quote_vec_cpi(const std::deque<dayan_pack_t>& words, uint64_t count,
                                uint64_t control) const;
    std::array<uint64_t, 6>& current_vec_dims() {
        return vec_dims[context.vec_tmap.base % vec_dims.size()];
    }
    const std::array<uint64_t, 6>& current_vec_dims() const {
        return vec_dims[context.vec_tmap.base % vec_dims.size()];
    }
    perf::block_t quote_macro(perf_bucket_t bucket, uint64_t inst, uint64_t cycles) const;
    void observe_tcsr_write(const dayan_pack_t& inst);
    perf_workload_t estimate_workload(perf_bucket_t bucket, uint64_t inst) const;
    uint64_t estimate_lsu_uram_bytes(uint64_t inst) const;
    uint64_t mat_active_phases(uint64_t inst) const;
    uint64_t estimate_mat_uram_bytes(uint64_t inst) const;
    uint64_t estimate_macro_cycles(perf_bucket_t bucket, uint64_t inst) const;
    uint64_t estimate_macro_uram_bytes(perf_bucket_t bucket, uint64_t inst) const;
    uint64_t estimate_vec_cycles(uint64_t inst, uint64_t lane_iters = 1) const;
    uint64_t estimate_vec_cycles_base(uint64_t inst) const;
    uint64_t vec_lane_iterations(uint64_t inst) const;
    static bool macro_small_block_cost(uint64_t elements, uint64_t& out);
    static bool macro_big_block_cost(uint64_t elements, uint64_t& out);
    std::pair<uint64_t, uint64_t> estimate_lsu_dram_beats(uint64_t inst) const;
};

} // namespace DAYAN

#endif // DAYAN_PERF_LEGACY_HPP
