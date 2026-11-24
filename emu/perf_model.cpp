#include "perf_model.hpp"

#include "dayan_decoder.hpp"

#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace DAYAN {
namespace {

static bool is_scoreboard_inst(uint64_t inst) {
    return (inst & 0xffffe000ull) == 0;
}

static uint64_t max_u64(uint64_t a, uint64_t b) {
    return a > b ? a : b;
}

static uint64_t min_nonzero(uint64_t value) {
    return value == 0 ? 1 : value;
}

static uint64_t ceil_div(uint64_t numerator, uint64_t denominator) {
    denominator = min_nonzero(denominator);
    return numerator == 0 ? 0 : (numerator + denominator - 1) / denominator;
}

static uint64_t product4(uint64_t a, uint64_t b, uint64_t c, uint64_t d) {
    return a * b * c * d;
}

/* ============================================================================
 * MAT cohort 相位单价的**物理硬下界** = 400 (= 4.00 cy/cohort)
 *
 * 推导（每 cohort 承载的 FLOP ÷ 阵列峰值吞吐）：
 *   class16 (Km=16): FLOP/cohort = 2 * 32 * 16 * 16 = 16 384 ; 16384/4096 = 4.00
 *   class8  (Km=32): FLOP/cohort = 2 * 32 * 16 * 32 = 32 768 ; 32768/8192 = 4.00
 *   class4  (Km=128): FLOP/cohort = 2 * 32 * 16 * 128 = 131 072; 131072/32768 = 4.00
 * 三者一致 —— 因为该式与"峰值吞吐"是同一件事的两种写法。
 *
 * 因此 **cy/cohort < 4 意味着预测吞吐超过硬件峰值，物理上不可能**。
 * 该值由官方实测数据背书：见 feishu_intel/feishu_intel_notes.md §5.3
 * （bf16 / MXFP8 共 4 组，吻合到 0.01%）。
 *
 * 历史教训：docs/dayan_base_dual_end.md §三点二十九 曾由 RTL 6 点拟合得到
 * 3.53 cy/cohort (=353)，一度准备写入默认值 —— 该值已被官方数据否定，
 * 属于把非 MAT 的每指令开销混入了 MAT 的回归边际。**不要再改小。**
 * ========================================================================== */
static constexpr uint64_t kMatV2PhaseMinX100 = 400;

/* v4.8: MAT DataType -> 运算 class (16 / 8 / 4), 0 表示非法。
 * 严格按 8T 规范 07 §4.2:
 *   EXT=bit15。EXT=0 时 bits14:8 必须为 0; 低 8 位按合法表映射 (含 0x00/0x10..0x13 拒绝)。
 *   EXT=1 时 bits14:12 必须为 0; A=bits5:0, B=bits11:6, 各自 bit5=MX, bits4:0=base。
 *   base 允许集合: 0x00..0x06, 0x08, 0x09, 0x0a, 0x10, 0x11, 0x12, 0x18, 0x19, 0x1a。
 *   base<16 -> class8, 0x10..0x17 -> class16, 0x18..0x1f -> class4。
 *   A/B 必须同 class; class16 必须 MX=0。
 * 已用文档 DT1 行为示例验算: 0x0002/0x8492/0x8410 -> 合法, 0x0000/0x0010/0x8484/0x8cb2/0x9002 -> 非法 ✓
 */
static uint64_t mat_dtype_class(uint64_t dt) {
    const bool ext = ((dt >> 15) & 1u) != 0;
    if (!ext) {
        if (((dt >> 8) & 0x7fu) != 0) {
            return 0;
        }
        switch (dt & 0xffu) {
        case 0x02: case 0x03:                                   /* BF16 / FP16 */
            return 16;
        case 0x04: case 0x05: case 0x06: case 0x07:             /* FP8 / MX FP8 */
        case 0x14: case 0x15:                                   /* SINT8 / UINT8 */
            return 8;
        case 0x08: case 0x09:                                   /* FP4 / MX FP4 */
        case 0x18: case 0x19:                                   /* SINT4 / UINT4 */
            return 4;
        default:
            return 0;
        }
    }
    if (((dt >> 12) & 0x7u) != 0) {
        return 0;
    }
    const uint64_t a = dt & 0x3fu;
    const uint64_t b = (dt >> 6) & 0x3fu;
    const uint64_t ba = a & 0x1fu;
    const uint64_t bb = b & 0x1fu;
    const auto allowed = [](uint64_t base) {
        return base <= 0x06u || base == 0x08u || base == 0x09u || base == 0x0au ||
               base == 0x10u || base == 0x11u || base == 0x12u ||
               base == 0x18u || base == 0x19u || base == 0x1au;
    };
    if (!allowed(ba) || !allowed(bb)) {
        return 0;
    }
    const auto klass_of = [](uint64_t base) -> uint64_t {
        if (base < 0x10u) return 8;
        if (base <= 0x17u) return 16;
        return 4;
    };
    const uint64_t ka = klass_of(ba);
    const uint64_t kb = klass_of(bb);
    if (ka != kb) {
        return 0;                       /* 不支持跨 class 配对 */
    }
    if (ka == 16 && (((a >> 5) & 1u) || ((b >> 5) & 1u))) {
        return 0;                       /* class16 不支持 MX */
    }
    return ka;
}

static uint64_t dtype_bytes(uint64_t dtype) {
    switch (dtype) {
    case DAYAN_TYPE_FP32:
    case DAYAN_TYPE_S32:
    case DAYAN_TYPE_U32:
        return 4;
    case DAYAN_TYPE_BF16:
    case DAYAN_TYPE_FP16:
    case DAYAN_TYPE_S16:
    case DAYAN_TYPE_U16:
        return 2;
    case DAYAN_TYPE_FP8_E4M3:
    case DAYAN_TYPE_FP8_E5M2:
    case DAYAN_TYPE_MX_FP8_E4M3:
    case DAYAN_TYPE_MX_FP8_E5M2:
    case DAYAN_TYPE_RTL_S8:
    case DAYAN_TYPE_RTL_U8:
    case DAYAN_TYPE_S8:
    case DAYAN_TYPE_U8:
    case DAYAN_TYPE_COMPAT_S8:
    case DAYAN_TYPE_COMPAT_U8:
        return 1;
    case DAYAN_TYPE_FP4_E2M1:
    case DAYAN_TYPE_MX_FP4_E2M1:
    case DAYAN_TYPE_S4:
        return 1;
    default:
        return 4;
    }
}

static uint64_t mask_for_width(unsigned width) {
    if (width == 0) {
        return 0;
    }
    if (width >= 64) {
        return ~uint64_t{0};
    }
    return (uint64_t{1} << width) - 1;
}

static perf_unit_t perf_unit_from_rvt_unit(uint32_t unit) {
    switch (unit) {
    case DAYAN_UNIT_LSU:
        return perf_unit_t::lsu;
    case DAYAN_UNIT_MAT:
        return perf_unit_t::mat;
    case DAYAN_UNIT_VEC:
        return perf_unit_t::vec;
    case DAYAN_UNIT_MACRO:
        return perf_unit_t::macro;
    default:
        return perf_unit_t::unknown;
    }
}

// 读环境变量判断开关。变量未设置时返回 fallback。
// 默认值必须显式传：不要依赖「未设置=开启」，否则合并主干后
// 所有使用者的日志都会被逐指令 trace 刷爆。
static bool env_is_enabled(const char* value, bool fallback = true) {
    if (value == nullptr) {
        return fallback;
    }
    return std::strcmp(value, "0") != 0 &&
           std::strcmp(value, "false") != 0 &&
           std::strcmp(value, "off") != 0;
}

static uint64_t env_to_u64(const char* value, uint64_t fallback) {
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

static const unsigned kLsuTcsrWidth[32] = {
    8, 24, 24, 24, 28, 28, 28, 28, 28, 28, 28, 28, 3, 8, 6, 64,
    24, 24, 6, 24, 28, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 20
};

static const unsigned kMatTcsrWidth[32] = {
    20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20,
    24, 24, 24, 8, 20, 20, 20, 20, 20, 8, 8, 8, 8, 8, 8, 20, 20
};

static const unsigned kMacroTcsrWidth[32] = {
    20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20,
    24, 24, 24, 24, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 20
};

} // namespace

perf_model_t::perf_model_t()
    : enabled(env_is_enabled(std::getenv("RVT_PERF_ENABLE"), false)),
      dump_interval(env_to_u64(std::getenv("RVT_PERF_DUMP_INTERVAL"), 0)),
      trace_enabled(env_is_enabled(std::getenv("RVT_PERF_TRACE"), false)),
      lsu_base_latency(env_to_u64(std::getenv("RVT_PERF_LSU_BASE_LATENCY"), 2240)),
      lsu_cont_per_chunk(env_to_u64(std::getenv("RVT_PERF_LSU_CONT_PER_CHUNK"), 31)),
      lsu_transpose_per_chunk(env_to_u64(std::getenv("RVT_PERF_LSU_TRANSPOSE_PER_CHUNK"), 3)),
      lsu_dram_per_chunk(env_to_u64(std::getenv("RVT_PERF_LSU_DRAM_PER_CHUNK"), 4)),
      lsu_d2d_base(env_to_u64(std::getenv("RVT_PERF_LSU_D2D_BASE"), 3200)),
      lsu_d2d_per_chunk(env_to_u64(std::getenv("RVT_PERF_LSU_D2D_PER_CHUNK"), 75)),
      mat_base_latency(env_to_u64(std::getenv("RVT_PERF_MAT_BASE_LATENCY"), 3747)),
      mat_macs_per_cycle(min_nonzero(env_to_u64(std::getenv("RVT_PERF_MAT_MACS_PER_CYCLE"), 250))),
      // v4.8.1: 默认开启。v4.8.1 修正了 class16 的 K 元素数口径 (原偏大 2x),
      // 修正后同时吻合文档 M3 行为示例 与 RTL 边际实测; 旧 v1 定价在真实
      // matmul 上偏大 8.8x (512x96x256: 54079 vs 文档 6144), 故不再作为默认。
      mat_model_v2(env_to_u64(std::getenv("RVT_PERF_MAT_MODEL"), 2) == 2),
      mat_v2_base(env_to_u64(std::getenv("RVT_PERF_MAT_V2_BASE"), 0)),
      mat_v2_cohort_overhead(env_to_u64(std::getenv("RVT_PERF_MAT_V2_COHORT_OVERHEAD"), 0)),
      // v4.5.10: cohort 相位单价 x100 (默认 400 = 4.00); 353 = RTL 6 点实测 3.53
      mat_v2_phase_x100(env_to_u64(std::getenv("RVT_PERF_MAT_V2_PHASE_X100"), 400)),
      macro_elemwise_base_latency(env_to_u64(std::getenv("RVT_PERF_MACRO_ELEMWISE_BASE_LATENCY"), 2510)),
      macro_elemwise_per_elem(env_to_u64(std::getenv("RVT_PERF_MACRO_ELEMWISE_PER_ELEM"), 206)),
      macro_elemwise_maxmin_latency(env_to_u64(std::getenv("RVT_PERF_MACRO_MAXMIN_LATENCY"), 2510)),
      macro_broadcast_latency(env_to_u64(std::getenv("RVT_PERF_MACRO_BROADCAST_LATENCY"), 2510)),
      macro_convert_base_latency(env_to_u64(std::getenv("RVT_PERF_MACRO_CONVERT_BASE_LATENCY"), 3210)),
      macro_convert_per_elem(env_to_u64(std::getenv("RVT_PERF_MACRO_CONVERT_PER_ELEM"), 173)),
      macro_sfu_base_latency(env_to_u64(std::getenv("RVT_PERF_MACRO_SFU_BASE_LATENCY"), 3210)),
      macro_sfu_per_elem(env_to_u64(std::getenv("RVT_PERF_MACRO_SFU_PER_ELEM"), 173)),
      macro_chain_margin(env_to_u64(std::getenv("RVT_PERF_MACRO_CHAIN_MARGIN"), 10)),
      bar_keeps_macro_chain(env_is_enabled(std::getenv("RVT_PERF_BAR_KEEPS_MACRO_CHAIN"))),
      macro_use_true_cost(env_is_enabled(std::getenv("RVT_PERF_MACRO_TRUE_COST"))),
      macro_true_base_latency(env_to_u64(std::getenv("RVT_PERF_MACRO_TRUE_BASE"), 100)),
      macro_true_per_elem(env_to_u64(std::getenv("RVT_PERF_MACRO_TRUE_PER_ELEM"), 0)),
      macro_dep_base(env_to_u64(std::getenv("RVT_PERF_MACRO_DEP_BASE"), 100)),
      // v4.4: noprep 实验证明依赖链宏免费 (silu 5 宏链 3990 vs 单宏 3600, +390/5宏)
      // macro_dep_per_elem=26 (v4.3f) 是数据准备标量写的污染对冲, 已废弃
      macro_dep_per_elem(env_to_u64(std::getenv("RVT_PERF_MACRO_DEP_PER_ELEM"), 0)),
      // v4.5: 默认 90 — RTL 实测交替慢 37% (原 55 偏低), 但全禁用(100)会破坏
      // elem_mul; 扫描 55..100 后 90 在 28 kernel 上 MAE/坏点数均为最优。见 hpp 注释。
      lsu_alt_factor(env_to_u64(std::getenv("RVT_PERF_LSU_ALT_FACTOR"), 90)),
      lsu_chain_factor(env_to_u64(std::getenv("RVT_PERF_LSU_CHAIN_FACTOR"), 82)),
      lsu_dma_chain_chunks(env_to_u64(std::getenv("RVT_PERF_LSU_CHAIN_CHUNKS"), 64)),
      // v4.6: 真值两参数 DMA 模型 (RVT_PERF_LSU_DMA_MODEL=2 启用), 见 hpp 注释与
      // docs/dayan_base_dual_end.md §三点六。默认 1 = 保持 v4.5 行为。
      lsu_dma_model_v2(env_to_u64(std::getenv("RVT_PERF_LSU_DMA_MODEL"), 1) == 2),
      lsu_launch_overhead(env_to_u64(std::getenv("RVT_PERF_LSU_LAUNCH_OVERHEAD"), 2240)),
      lsu_desc_cost(env_to_u64(std::getenv("RVT_PERF_LSU_DESC_COST"), 254)),
      lsu_d2u_startup(env_to_u64(std::getenv("RVT_PERF_LSU_D2U_STARTUP"), 367)),
      lsu_u2d_startup(env_to_u64(std::getenv("RVT_PERF_LSU_U2D_STARTUP"), 207)),
      lsu_d2u_bw_x100(env_to_u64(std::getenv("RVT_PERF_LSU_D2U_BW_X100"), 4250)),
      lsu_u2d_bw_x100(env_to_u64(std::getenv("RVT_PERF_LSU_U2D_BW_X100"), 6400)),
      lsu_block_bw_x100(env_to_u64(std::getenv("RVT_PERF_LSU_BLOCK_BW_X100"), 1380)),
      lsu_alt_penalty_x100(env_to_u64(std::getenv("RVT_PERF_LSU_ALT_PENALTY_X100"), 131)),
      // v4.5.1: 连续单发 DRAM 带宽 (与分块式 plateau 分离), 见 hpp 注释
      // v4.5.2 (2026-09-22): 转为**默认开启**。依据 =
      //   1) 当前版本 (v0.5.3-rc1) 设备侧实测: 64 KiB 连续 D2U = 1804/1912 cy,
      //      1 MiB = 24956/25062 cy; 公式 367+B/42.5 在 16 KiB~1 MiB 上误差 ≤6%
      //      (取 lsu_bandwidth dyperf trace 里 lsu-d2u 线程的 RUNNING 段与 demo 打印值双证)
      //   2) 真实 demo 上只改善不伤害: lsu_bandwidth 74530 -> 69762 (真值 52576),
      //      add_fp32_vec / add_fp32_macro 完全不变 (其 DMA 仅 256 B < 4 KiB 阈值)
      //   3) 在已知 stale 真值的 dmaonly_16384 上: 当前版本应有值 ≈ 2228+276+1804 = 4308,
      //      本分支给 4149 (3.7%), 旧路径给 7360 (1.71x)
      //   ⚠️ 28-kernel 回归会显示"变差", 那是因为该表采于 v0.5.0-rc8 且边界含主机轮询,
      //      其大传输边际比当前版本慢 2.75x —— 该表**不能**作为 DMA 判据 (见文档 §三点十三)。
      lsu_cont_dram(env_to_u64(std::getenv("RVT_PERF_LSU_CONT_DRAM"), 1) == 1),
      lsu_cont_min_chunks(env_to_u64(std::getenv("RVT_PERF_LSU_CONT_MIN_CHUNKS"), 64)),
      lsu_cont_d2u_bw_x100(env_to_u64(std::getenv("RVT_PERF_LSU_CONT_D2U_BW_X100"), 4250)),
      lsu_cont_u2d_bw_x100(env_to_u64(std::getenv("RVT_PERF_LSU_CONT_U2D_BW_X100"), 6400)),
      // v4.5.6: 转默认开启。**直接 RTL 证据** (dayan-base `lsu_chain_probe` mode 0
      // = "configure once, fire n DMAs, wait once", 64 KiB/DMA, 设备侧 dayan_get_time):
      //   n=1  总 1928 = 367(单条启动) + 1542(65536/42.5)   <- **无 2240 成分**
      //   n=2  边际 1413 / n=4 边际 1617 / n=8 边际 1326 / n=16 边际 1548
      //   => 边际 = 纯传输时间 (42.3 B/cyc), 证明 base 是「每 kernel 一次」而非「每条 DMA」。
      // 2240 是 kernel 级 READY->RUNNING (=RTL 2237), 在设备侧计时之外、只在 dyperf
      // 的 S→E 里出现 —— 这解释了为什么 RTL 链探针里看不到它。
      // 效果: lsu_bandwidth 30533 -> 28293 (1.115x -> 1.033x), vec/macro 不变。
      lsu_base_once(env_to_u64(std::getenv("RVT_PERF_LSU_BASE_ONCE"), 1) != 0),
      lsu_base_paid(false),
      tcsr_latency(env_to_u64(std::getenv("RVT_PERF_TCSR_LATENCY"), 23)),
      tcsr_write_latency(env_to_u64(std::getenv("RVT_PERF_TCSR_WRITE_LATENCY"), 2)),
      tcsr_read_latency(env_to_u64(std::getenv("RVT_PERF_TCSR_READ_LATENCY"), 56)),
      scalar_write_cycles(env_to_u64(std::getenv("RVT_PERF_SCALAR_WRITE_CYCLES"), 83)),
      cflush_write_cycles(env_to_u64(std::getenv("RVT_PERF_CFLUSH_WRITE_CYCLES"), 32)),
      scoreboard_latency(env_to_u64(std::getenv("RVT_PERF_SCOREBOARD_LATENCY"), 2)),
      macro_sfu_exp2_latency(env_to_u64(std::getenv("RVT_PERF_MACRO_SFU_EXP2_LATENCY"), 3900)),
      macro_sfu_recip_latency(env_to_u64(std::getenv("RVT_PERF_MACRO_SFU_RECIP_LATENCY"), 3900)),
      macro_reduce_base_latency(env_to_u64(std::getenv("RVT_PERF_MACRO_REDUCE_BASE_LATENCY"), 310)),
      macro_reduce_index_latency(env_to_u64(std::getenv("RVT_PERF_MACRO_REDUCE_INDEX_LATENCY"), 1000)),
      macro_elems_per_cycle(min_nonzero(env_to_u64(std::getenv("RVT_PERF_MACRO_ELEMS_PER_CYCLE"), 4))),
      macro_sfu_elems_per_cycle(min_nonzero(env_to_u64(std::getenv("RVT_PERF_MACRO_SFU_ELEMS_PER_CYCLE"), 1))),
      macro_reduce_elems_per_cycle(min_nonzero(env_to_u64(std::getenv("RVT_PERF_MACRO_REDUCE_ELEMS_PER_CYCLE"), 1))),
      vec_base_latency(env_to_u64(std::getenv("RVT_PERF_VEC_BASE_LATENCY"), 32000)),
      vec_int_latency(env_to_u64(std::getenv("RVT_PERF_VEC_INT_LATENCY"), 500)),
      vec_sfu_latency(env_to_u64(std::getenv("RVT_PERF_VEC_SFU_LATENCY"), 14000)),
      vec_exp2_latency(env_to_u64(std::getenv("RVT_PERF_VEC_EXP2_LATENCY"), 2000)),
      vec_move_latency(env_to_u64(std::getenv("RVT_PERF_VEC_MOVE_LATENCY"), 16)),
      // v4.8e: 由 RTL 152/52 比值 1.1460 反解：k=21 → 比值 ≈ 1.146
      vec_lane_iter_latency(env_to_u64(std::getenv("RVT_PERF_VEC_LANE_ITER_LATENCY"), 21)),
      vec_fixed_base(env_to_u64(std::getenv("RVT_PERF_VEC_FIXED_BASE"), 41009)),
      // v4.7: 文档驱动的 FlexVec ALU 组模型 + kernel 级启动项 (见 hpp 注释)
      vec_model_v2(env_to_u64(std::getenv("RVT_PERF_VEC_MODEL"), 2) == 2),
      vec_v2_fixed_base(env_to_u64(std::getenv("RVT_PERF_VEC_V2_FIXED_BASE"), 0)),
      kernel_launch_v2(env_is_enabled(std::getenv("RVT_PERF_KERNEL_LAUNCH_V2")) &&
                       std::getenv("RVT_PERF_KERNEL_LAUNCH_V2") != nullptr),
      kernel_launch_cycles(env_to_u64(std::getenv("RVT_PERF_KERNEL_LAUNCH_CYCLES"), 2600)),
      mat_dma_dedup(env_is_enabled(std::getenv("RVT_PERF_MAT_DMA_DEDUP"))),
      matmul_onetime(env_to_u64(std::getenv("RVT_PERF_MATMUL_ONETIME"), 0)),
      matmul_gen3_relief(env_to_u64(std::getenv("RVT_PERF_MATMUL_GEN3_RELIEF"), 0)),
      fixed_startup(env_to_u64(std::getenv("RVT_PERF_FIXED_STARTUP"), 22684)),
      idle_spin_filter(env_is_enabled(std::getenv("RVT_PERF_IDLE_SPIN_FILTER"))),
      shared_uram_enabled(env_is_enabled(std::getenv("RVT_PERF_SHARED_URAM_ENABLE"))),
      shared_uram_bytes_per_cycle(min_nonzero(env_to_u64(std::getenv("RVT_PERF_SHARED_URAM_BYTES_PER_CYCLE"), 16))),
      // v4.5.4: 是否对 lsu_dma 再单独计一次 shared_uram 占用 (默认 0 = 不重复计费)
      shared_uram_lsu(env_to_u64(std::getenv("RVT_PERF_SHARED_URAM_LSU"), 0) != 0),
      // v4.5.9: 同步点断链 —— 转**默认开启**。
      // 依据 (各 6 次重复采样后的 RTL 均值, docs/dayan_base_dual_end.md §三点二十):
      //   add_fp32_vec   RTL run->E = 3334 +- 187 (模型 3218 = 0.965x, 在分布内)
      //   add_fp32_macro RTL run->E = 3870 +- 110 (模型 3188 = 0.824x, 低于最小值)
      //   真实差异 536 拍 (不是单次采样的 1019) —— macro 逐条 wait, 两条 D2U 无法重叠。
      // 开断链后: vec 3491 (1.047x) / macro 3734 (0.965x) => 最大误差 17.6% -> 4.7%。
      // 若按**单次**采样 (vec 3188 / macro 4207) 判断会得出相反结论 —— 见 §三点二十。
      // 注意: 只对带 SYNC 标记的轨迹生效, 28-kernel 回归不经过 trace 文件, 完全不受影响。
      sync_break_chain(env_to_u64(std::getenv("RVT_PERF_SYNC_BREAK_CHAIN"), 1) != 0),
      // v4.5.8: 链内 DRAM DMA 用 max(传输, 254) 取代 11 档 per_chunk 表
      lsu_chain_bw_model(env_to_u64(std::getenv("RVT_PERF_LSU_CHAIN_BW"), 0) != 0) {}

// v4.5.7: 显式同步点 (dayan_wait_lsu / wait_macro / wait_vec)。
// 设备侧这些调用会等待未完成的单元工作, 所以**必须打断 DMA 链**;
// 旧实现让 lsu_dma_small_chain 跨越 bar/TCSR/宏 ("DMA 异步引擎"), 于是
// "背靠背发两条 DMA"(vec) 与 "每条 DMA 后都 wait"(macro) 在模型里同价,
// 而 RTL 上两者 DMA 段相差 782 拍 (1169 vs 1951)。
void perf_model_t::note_sync() {
    if (!sync_break_chain) {
        return;   // v4.5.7: 默认不改行为 (见 hpp 注释中的混合结果)
    }
    lsu_dma_small_chain = false;
    prev_was_lsu_dma = false;
    lsu_last_dir = 0xff;
    lsu_chain_active = false;
    lsu_last_startup = 0;
}

perf_bucket_t perf_model_t::classify(uint64_t inst) {
    const uint32_t inst32 = static_cast<uint32_t>(inst);

    if (is_scoreboard_inst(inst)) {
        return perf_bucket_t::scoreboard;
    }

    if (dayan::is_base(inst32)) {
        return perf_bucket_t::base_tcsr;
    }

    if (dayan::is_lsu(inst32)) {
        return perf_bucket_t::lsu_dma;
    }
    if (dayan::is_mat(inst32)) {
        if (IS_RVT_MAT_SETPTR(inst32)) {
            return perf_bucket_t::mat_setptr;
        }
        return perf_bucket_t::mat_mm;
    }
    if (dayan::is_vec(inst32)) {
        return perf_bucket_t::vec;
    }
    if (dayan::is_macro(inst)) {
        const uint8_t extension = static_cast<uint8_t>((inst >> 25) & 0x7f);
        switch (extension) {
        case DAYAN_MACRO_EXT_ELEMWISE:
            return perf_bucket_t::macro_elemwise;
        case DAYAN_MACRO_EXT_CONVERT:
            return perf_bucket_t::macro_convert;
        case DAYAN_MACRO_EXT_SFU:
            return perf_bucket_t::macro_sfu;
        case DAYAN_MACRO_EXT_REDUCE:
            return perf_bucket_t::macro_reduce;
        default:
            return perf_bucket_t::unknown;
        }
    }
    return perf_bucket_t::unknown;
}

perf_unit_t perf_model_t::unit_for_bucket(perf_bucket_t bucket) {
    switch (bucket) {
    case perf_bucket_t::base_tcsr:
    case perf_bucket_t::scoreboard:
        return perf_unit_t::basic;
    case perf_bucket_t::lsu_dma:
        return perf_unit_t::lsu;
    case perf_bucket_t::mat_mm:
    case perf_bucket_t::mat_setptr:
        return perf_unit_t::mat;
    case perf_bucket_t::vec:
        return perf_unit_t::vec;
    case perf_bucket_t::macro_elemwise:
    case perf_bucket_t::macro_convert:
    case perf_bucket_t::macro_sfu:
    case perf_bucket_t::macro_reduce:
        return perf_unit_t::macro;
    case perf_bucket_t::unknown:
    case perf_bucket_t::count:
        return perf_unit_t::unknown;
    }
    return perf_unit_t::unknown;
}

bool perf_model_t::is_unit_wait(uint64_t inst) {
    const uint32_t inst32 = static_cast<uint32_t>(inst);
    if (!dayan::is_base(inst32)) {
        return false;
    }
    if (DAYAN_BASE_TCSR_RE(inst32) != 0) {   // 只认写
        return false;
    }
    const uint32_t unit = static_cast<uint32_t>(DAYAN_BASE_TCSR_UNIT(inst32));
    const uint32_t addr = static_cast<uint32_t>(DAYAN_BASE_TCSR_ADDR(inst32));
    // dayan_wait_lsu/mat/vec/macro -> BASE addr 1..4
    return unit == DAYAN_UNIT_BASE && addr >= 1U && addr <= 4U;
}

bool perf_model_t::is_synchronizing_inst(uint64_t inst) {
    if (is_scoreboard_inst(inst)) {
        return true;
    }

    const uint32_t inst32 = static_cast<uint32_t>(inst);
    if (!dayan::is_base(inst32)) {
        return false;
    }

    const uint32_t unit = static_cast<uint32_t>(DAYAN_BASE_TCSR_UNIT(inst32));
    const uint32_t tcsr_id = static_cast<uint32_t>(DAYAN_BASE_TCSR_ADDR(inst32));
    const bool is_read = DAYAN_BASE_TCSR_RE(inst32) != 0;

    if (unit == DAYAN_UNIT_BASE) {
        return true;
    }

    if (is_read) {
        return true;
    }

    if (unit == DAYAN_UNIT_VEC && tcsr_id == 1) {
        return true;
    }

    return false;
}

uint64_t perf_model_t::max_unit_busy_until() const {
    uint64_t max_busy = core_time;
    for (std::size_t i = 0; i < static_cast<std::size_t>(perf_unit_t::count); ++i) {
        const auto unit = static_cast<perf_unit_t>(i);
        if (unit == perf_unit_t::basic || unit == perf_unit_t::unknown) {
            continue;
        }
        max_busy = max_u64(max_busy, units[i].busy_until);
    }
    if (shared_uram_enabled) {
        max_busy = max_u64(max_busy, shared_uram.busy_until);
    }
    return max_busy;
}

uint64_t perf_model_t::sync_wait_until(uint64_t inst) const {
    if (is_scoreboard_inst(inst)) {
        return max_unit_busy_until();
    }

    const uint32_t inst32 = static_cast<uint32_t>(inst);
    if (!dayan::is_base(inst32)) {
        return core_time;
    }

    const uint32_t unit = static_cast<uint32_t>(DAYAN_BASE_TCSR_UNIT(inst32));
    const uint32_t tcsr_id = static_cast<uint32_t>(DAYAN_BASE_TCSR_ADDR(inst32));
    const perf_unit_t wait_unit =
        unit == DAYAN_UNIT_BASE ? perf_unit_from_rvt_unit(tcsr_id) : perf_unit_from_rvt_unit(unit);

    if (wait_unit == perf_unit_t::unknown) {
        return max_unit_busy_until();
    }

    return max_u64(core_time, units[static_cast<std::size_t>(wait_unit)].busy_until);
}

void perf_model_t::schedule(perf_bucket_t bucket, const perf_workload_t& workload) {
    const perf_unit_t unit = unit_for_bucket(bucket);
    const std::size_t unit_index = static_cast<std::size_t>(unit);
    const uint64_t latency = min_nonzero(workload.latency);
    const uint64_t shared_cycles = shared_uram_enabled ? workload.shared_uram_cycles : 0;

    if (unit == perf_unit_t::basic || unit == perf_unit_t::unknown) {
        core_time += latency;
        units[unit_index].busy_until = core_time;
        units[unit_index].busy_cycles += latency;
        return;
    }

    uint64_t start = max_u64(core_time, units[unit_index].busy_until);
    if (shared_cycles != 0) {
        start = max_u64(start, shared_uram.busy_until);
    }

    const uint64_t duration = max_u64(latency, shared_cycles);
    const uint64_t finish = start + duration;
    units[unit_index].busy_until = finish;
    units[unit_index].busy_cycles += duration;

    if (shared_cycles != 0) {
        shared_uram.busy_until = start + shared_cycles;
        shared_uram.busy_cycles += shared_cycles;
    }
}

void perf_model_t::observe_tcsr_write(const dayan_pack_t& inst) {
    const uint32_t inst32 = static_cast<uint32_t>(inst.inst);
    if (!dayan::is_base(inst32) || DAYAN_BASE_TCSR_RE(inst32) != 0) {
        return;
    }

    const uint32_t unit = static_cast<uint32_t>(DAYAN_BASE_TCSR_UNIT(inst32));
    const uint32_t tcsr_id = static_cast<uint32_t>(DAYAN_BASE_TCSR_ADDR(inst32));
    if (tcsr_id >= 8 * 32 || (tcsr_id & 31u) == 31u) {
        return;
    }

    const std::size_t group = tcsr_id / 32;
    const std::size_t offset = tcsr_id & 31u;
    if (unit == DAYAN_UNIT_LSU) {
        lsu_tcsr[group][offset] = inst.rd & mask_for_width(kLsuTcsrWidth[offset]);
    } else if (unit == DAYAN_UNIT_MAT) {
        mat_tcsr[group][offset] = inst.rd & mask_for_width(kMatTcsrWidth[offset]);
    } else if (unit == DAYAN_UNIT_MACRO) {
        macro_tcsr[group][offset] = inst.rd & mask_for_width(kMacroTcsrWidth[offset]);
    } else if (unit == DAYAN_UNIT_VEC) {
        vec_tcsr[tcsr_id] = inst.rd;    // v4.8c: 全 256 项按 tcsr_id 存
    }
}

uint64_t perf_model_t::estimate_lsu_cycles(uint64_t inst) const {
    constexpr uint64_t kLogicalRowBytes = 64;
    const std::size_t group = static_cast<std::size_t>(DAYAN_LSU_DMA_GROUP(inst));
    const auto& t = lsu_tcsr[group];

    const uint64_t block = t[0];
    const uint64_t dim0 = t[1];
    const uint64_t dim1 = t[2];
    const uint64_t dim2 = t[3];
    const uint64_t block_transpose = t[12];
    const uint64_t block_padding = t[13];
    const uint64_t request_read_size = t[14];
    const uint64_t request_write_size = t[18];
    const uint64_t table_size = t[19];

    if (block_transpose > 6 || request_read_size > 63 || request_write_size > 63) {
        return lsu_base_latency;
    }

    const uint64_t transpose_size = kLogicalRowBytes >> block_transpose;
    const uint64_t real_rows = block + 1;
    const uint64_t requested_rows = block_padding + 1;
    const uint64_t minimum_rows = max_u64(max_u64(real_rows, requested_rows), transpose_size);
    const uint64_t dim_iters = product4(table_size + 1, dim0 + 1, dim1 + 1, dim2 + 1);

    // v3.5: 每 64B 请求成本模型 (chunks = 读字节/64)
    // 实测标定: u2u 连续 721 cy/chunk, 转置(bt 1..5) 1203, 含 DRAM 337
    // (旧 v3: bytes/8 + bt>0 时 x32 惩罚 -> u2u 连续被误乘 32x, dma 被高估 50x)
    const uint64_t read_bytes = real_rows * kLogicalRowBytes * dim_iters;
    const uint64_t chunks = ceil_div(read_bytes, kLogicalRowBytes);
    const bool src_dram = DAYAN_LSU_DMA_SRC(inst) != 0;
    const bool dst_dram = DAYAN_LSU_DMA_DST(inst) != 0;
    const bool is_transpose = block_transpose >= 1 && block_transpose <= 5;

    if (is_transpose) {
        lsu_base_included = true;      // v4.6.1: 已含 base
        lsu_last_startup = 0;          // v2 链状态失效, 必须清掉
        lsu_last_block = 0;
        return lsu_base_latency + chunks * lsu_transpose_per_chunk;
    }
    if (src_dram && dst_dram) {
        // d2d: DRAM->DRAM gather, 链内增量 ~75 cy/chunk (v4.4f)
        lsu_base_included = true;      // v4.6.1: 已含 base
        lsu_last_startup = 0;
        lsu_last_block = 0;
        return lsu_d2d_base + chunks * lsu_d2d_per_chunk;
    }
    if (lsu_dma_model_v2) {
        lsu_base_included = false;     // v4.6.1: 只返回增量, base 由 launch_overhead 承担
        // v4.6 真值两参数模型: 只返回【隔离单条】成本; 链内扣 startup / 交替惩罚 /
        // kernel 级 launch 均由主循环按链状态处理 (见 hpp 与 docs/dayan_base_dual_end.md §三点六)。
        // 依据: RTL v0.5.3-rc1 实测连续单发 U2D = 207 + bytes/64.0 (误差≤2.9%),
        //       D2U = 367 + bytes/42.5 (≤7.1%), 分块式 = bytes/13.8 (dmaonly 十点 ±3.9%)。
        const uint64_t bytes = chunks * kLogicalRowBytes;
        const bool block_pattern = dim_iters > 1;   // 多迭代 = 分块式, 非连续单发
        lsu_last_block = block_pattern ? 1 : 0;
        if (src_dram || dst_dram) {
            if (block_pattern) {
                // hwlab dmaonly / test_lsu_dma_d2u_* 走此路径 (BLOCK=31, 32行x64B/迭代)
                lsu_last_startup = 0;
                return ceil_div(bytes * 100, lsu_block_bw_x100);
            }
            // 连续单发: 写 DRAM(U2D) 64 B/cyc, 读 DRAM(D2U) 42.5 B/cyc
            lsu_last_startup = dst_dram ? lsu_u2d_startup : lsu_d2u_startup;
            const uint64_t bw_x100 = dst_dram ? lsu_u2d_bw_x100 : lsu_d2u_bw_x100;
            return lsu_last_startup + ceil_div(bytes * 100, bw_x100);
        }
        // URAM->URAM: 保持既有标定 (lsu_scale.csv 四点斜率 0.485 cy/B = 31 cy/64B, 与参数吻合)
        lsu_last_startup = 0;
        return chunks * lsu_cont_per_chunk;
    }
    lsu_base_included = true;          // v4.6.1: 旧路径返回的 per_chunk 表已摊销 base
    lsu_last_startup = 0;
    lsu_last_block = 0;

    // ==== v4.5.1 (2026-09-22): 连续单发 DRAM 与分块式分离 ====
    // 依据 docs/dayan_base_dual_end.md §五 (TestCluster v0.5.3-rc1 实测):
    //   连续单发 D2U = 367 + bytes/42.5  (16 KiB 753/753 ✓, 64 KiB 1910/1912 ✓, 1 MiB 25083/25062 ✓)
    //   连续单发 U2D = 207 + bytes/64.0  (64 KiB 1231/1232 ✓, 256 KiB 4303/4298 ✓)
    //   分块式 (每次迭代多行) = bytes/13.8 (dmaonly 十点 ±3.9%) —— 即下面 11 档表的 plateau
    //
    // ⚠️ 判据必须是【每次迭代的行数】而非 dim_iters:
    //   lsu_bandwidth 的 1 MiB D2U 被编译成 block=0, dim=(16383,0,0) —— 16384 次
    //   【单行 64B】迭代 => dim_iters=16384>1, 但物理上是完全连续的 1 MiB。
    //   旧的 `dim_iters>1` 判据会把它误判为分块式并按 plateau 4 cy/64B (=16 B/cyc)
    //   定价: 4*16384 = 65536 vs RTL 25062 => 2.62x 高估 (即 §三点五 的 2.70~5.59x)。
    //   改用 minimum_rows<=1 (block==0 && padding==0) 后: 367 + 1048576/42.5 = 25039
    //   vs RTL 25062 (0.09%); 64 KiB U2D: 207 + 65536/64 = 1231 vs 1232 (0.08%)。
    // ⚠️ 默认关闭 (RVT_PERF_LSU_CONT_DRAM=1 启用):
    //   公式本身已用 §五 实测表硬校验 (1 MiB D2U 预测 25039 vs 实测 25062 = 0.09%;
    //   64 KiB U2D 1231 vs 1232 = 0.08%)。
    //   判据 minimum_rows<=1 也**成立**: hwlab 的 dmaonly 家族
    //   (kernel/test_macro_elementwise_kernel.cpp: dma_only<T>) 用
    //   INDIM0STRIDE=64/OUTDIM0STRIDE=64/BLOCK=0, 每迭代恰好一整行 => 严格连续,
    //   与 lsu_bandwidth 同形同类。
    //   打开后 28-kernel 集 MAE 0.0645 -> 0.1170 的原因是**真值表失效**:
    //   rtl_truth_full.csv 采于 2026-08-20~22 的 TestCluster v0.5.0-rc8, 边界为
    //   主机侧观测的 max AXIM64 周期; 当前 v0.5.3-rc1 的设备侧实测显示同一
    //   64 KiB 连续 D2U 快 2.4x。=> 需要当前版本重测才能裁决, 见 §三点十三。
    if (lsu_cont_dram && (src_dram || dst_dram) && minimum_rows <= 1
        && chunks >= lsu_cont_min_chunks) {
        const uint64_t bw_x100 = dst_dram ? lsu_cont_u2d_bw_x100 : lsu_cont_d2u_bw_x100;
        const uint64_t startup = dst_dram ? lsu_u2d_startup : lsu_d2u_startup;
        return lsu_base_latency + startup
             + ceil_div(chunks * kLogicalRowBytes * 100, bw_x100);
    }

    // v4.4l/m: DMA 带宽强非线性 — per_chunk 随传输大小剧烈下降 (dmaonly 标定):
    // 64B=495, 128B=226, 256B=121, 512B=76, 1KB=34, 2KB=23, 4KB=11.4, 8KB=9.0,
    // 16KB=6.5, 32KB=6.0, 64KB=5.0, 128KB→4.0 cy/chunk (小 DMA 引擎启动摊销高)
    uint64_t per_chunk = lsu_dram_per_chunk;  // 默认 4 (≥128KB, 保护 basic_dma)
    if (src_dram || dst_dram) {
        if (chunks <= 1) {
            per_chunk = 490;      // 64B (引擎启动为主)
        } else if (chunks <= 2) {
            per_chunk = 226;      // 128B
        } else if (chunks <= 4) {
            per_chunk = 121;      // ≤256B
        } else if (chunks <= 8) {
            per_chunk = 76;       // ≤512B
        } else if (chunks <= 16) {
            per_chunk = 34;       // ≤1KB
        } else if (chunks <= 32) {
            per_chunk = 23;       // ≤2KB
        } else if (chunks <= 64) {
            per_chunk = 11;       // ≤4KB
        } else if (chunks <= 128) {
            per_chunk = 9;        // ≤8KB
        } else if (chunks <= 512) {
            per_chunk = 6;        // ≤32KB
        } else if (chunks <= 1024) {
            per_chunk = 5;        // ≤64KB
        }
    } else {
        per_chunk = lsu_cont_per_chunk;
    }
    return lsu_base_latency + chunks * per_chunk;
}

uint64_t perf_model_t::estimate_lsu_uram_bytes(uint64_t inst) const {
    constexpr uint64_t kLogicalRowBytes = 64;
    const std::size_t group = static_cast<std::size_t>(DAYAN_LSU_DMA_GROUP(inst));
    const auto& t = lsu_tcsr[group];

    const uint64_t block = t[0];
    const uint64_t dim0 = t[1];
    const uint64_t dim1 = t[2];
    const uint64_t dim2 = t[3];
    const uint64_t block_transpose = t[12];
    const uint64_t block_padding = t[13];
    const uint64_t request_read_size = t[14];
    const uint64_t request_write_size = t[18];
    const uint64_t table_size = t[19];

    if (block_transpose > 6 || request_read_size > 63 || request_write_size > 63) {
        return 0;
    }

    const uint64_t transpose_size = kLogicalRowBytes >> block_transpose;
    const uint64_t real_rows = block + 1;
    const uint64_t requested_rows = block_padding + 1;
    const uint64_t minimum_rows = max_u64(max_u64(real_rows, requested_rows), transpose_size);
    const uint64_t output_rows = ceil_div(minimum_rows, transpose_size) * transpose_size;
    const uint64_t read_size = request_read_size + 1;
    const uint64_t write_size = request_write_size == 0
        ? read_size
        : request_write_size + 1;
    const uint64_t dim_iters = product4(table_size + 1, dim0 + 1, dim1 + 1, dim2 + 1);
    const bool src_dram = DAYAN_LSU_DMA_SRC(inst) != 0;
    const bool dst_dram = DAYAN_LSU_DMA_DST(inst) != 0;

    uint64_t bytes_per_iter = 0;
    if (!src_dram) {
        bytes_per_iter += real_rows * kLogicalRowBytes;
    }
    if (!dst_dram) {
        bytes_per_iter += output_rows * write_size;
    }
    if (DAYAN_LSU_DMA_GATHER(inst)) {
        bytes_per_iter += 8;
    }
    if (DAYAN_LSU_DMA_SCATTER(inst)) {
        bytes_per_iter += 8;
    }

    return dim_iters * bytes_per_iter;
}

uint64_t perf_model_t::estimate_mat_cycles(uint64_t inst) const {
    if (IS_RVT_MAT_SETPTR(static_cast<uint32_t>(inst))) {
        return 1;
    }

    const std::size_t group = static_cast<std::size_t>(DAYAN_MAT_GROUP(inst));
    const auto& t = mat_tcsr[group];

    if (mat_model_v2) {
        // v4.8: 文档 06 §6.1/§6.3 的物理相位模型。
        // 数据处理: DataType(t[18]) 决定 class -> Km; class16 的 K 元素数 = 2*(CSR.K+1)。
        const uint64_t M = t[3] + 1;                 // CSR.M+1  (Wo)
        const uint64_t N = t[7] + 1;                 // CSR.N+1  (Co)
        const uint64_t klass = mat_dtype_class(t[18]);
        if (klass == 0) {
            // 非法/未知 DataType: 保守退回旧定价
            const uint64_t macs_old = M * N * (t[0] + 1);
            return mat_base_latency + (DAYAN_MAT_ACC(inst) ? 1u : 0u) +
                   ceil_div(macs_old, mat_macs_per_cycle);
        }
        const uint64_t Km = (klass == 16) ? 16u : (klass == 8 ? 32u : 128u);
        // v4.8.1 修正: K_elements = CSR.K+1, **所有 class 一致, 不乘 2**.
        // 文档 06 §6.1 的 `taskCi = 2*(CSR.K+1)` 是 **Ci 计数单位换算**, 不是 K 元素数翻倍:
        //   §4.3  stepCi = wideK ? 128 : 32;  Ci 组数 = ceil(taskCi / stepCi)
        //   §6.3  cohorts_K = ceil(K_elements / Km),  Km = 16/32/128
        //   两式必须描述同一个 Ci 循环 => class16: ceil(2(K+1)/32) == ceil(K_elements/16)
        //                                  => K_elements = CSR.K+1  (与 class8/class4 同)
        // 三处独立证据:
        //   1) 文档行为示例 M3: (16,8,ke16,cls16)->4, (33,17,ke33,cls8)->32, (16,8,ke129,cls4)->8
        //      只有 K_elements = CSR.K+1 才能同时复现 (旧式 k_elems=2*(K+1) 在 cls16 给 8, 偏大 2x)
        //   2) demo/matmul_bf16_1c.cpp: MAT_K = inner-1 (inner = K 元素数, `bytes = inner*2`),
        //      MAT_ASTRIDE = TK*2 字节 => A 行物理只有 CSR.K+1 个元素, 硬件不可能按 2x 归约
        //      (否则结果错误, 而该 demo max_abs=0 PASS)
        //   3) RTL 边际实测 (matmul_bf16_1c, 仅 K 256->512, 其余全同):
        //      Δspan = 25645 cy vs 无2x 预测 ΔMAT = 24576 (误差 4.4%) ; 有2x 为 49152 (误差 92%)
        const uint64_t k_elems = t[0] + 1;
        const uint64_t k_tiles = ceil_div(k_elems, Km);
        const uint64_t cohorts = ceil_div(M, 32) * ceil_div(N, 16) * k_tiles;
        // 每个 reduction cohort 固定经过 C0..C3 四相位 (含 dummy 尾块)
        // v4.5.10: 相位单价可调，**下界 400 = 4.00 cy/cohort**。
        //
        // ⚠️ 该下界不是经验值，而是等价于**阵列峰值吞吐**（推导见文件头
        //    kMatV2PhaseMinX100 的注释）：class16/8/4 三种 class 都得到 4.00。
        //    低于 400 会预测出超过硬件峰值的吞吐，物理上不可能。
        //
        // 历史：§三点二十九 的 RTL 6 点拟合曾给 3.53 (=353) 并准备写入默认值。
        //   该值已被**官方实测数据否定** —— 飞书「Triton后端/性能优化/16位精度矩阵乘」
        //   与「MXFP8精度矩阵乘」的实测（分块 256x256x256）：
        //     bf16  2048^3        : 4 280 531 * 97.99% = 4 194 491  vs 4 194 304 -> 1.00005
        //     bf16  4096x1024x2048: 4 259 919 * 98.46% = 4 194 317  -> 1.00000
        //     bf16  8192x512x2048 : 4 281 507 * 97.96% = 4 194 164  -> 0.99997
        //     MXFP8 2048^3 (Km=32): 3 825 723 * 54.82% = 2 097 329  vs 2 097 152 -> 1.00008
        //   四组不同数据类型/规模全部吻合到 0.01% 以内。
        //   详见 feishu_intel/feishu_intel_notes.md §5.3。
        uint64_t phase_x100 = mat_v2_phase_x100;
        if (phase_x100 < kMatV2PhaseMinX100) {
            static bool phase_clamped_warned = false;
            if (!phase_clamped_warned) {
                phase_clamped_warned = true;
                std::fprintf(stderr,
                    "[perf][WARN] MAT_V2_PHASE_X100=%llu < %llu (硬件峰值下界) -> 已钳制。"
                    "低于该值意味着 MAT 吞吐超过阵列峰值，物理上不可能。"
                    "见 feishu_intel_notes.md 5.3\n",
                    (unsigned long long)mat_v2_phase_x100,
                    (unsigned long long)kMatV2PhaseMinX100);
            }
            phase_x100 = kMatV2PhaseMinX100;
        }
        const uint64_t phases = cohorts * phase_x100 / 100;
        return mat_v2_base + (DAYAN_MAT_ACC(inst) ? 1u : 0u) +
               phases + cohorts * mat_v2_cohort_overhead;
    }

    const uint64_t k = t[0] + 1;
    const uint64_t m = t[3] + 1;
    const uint64_t n = t[7] + 1;
    const uint64_t macs = m * n * k;
    const uint64_t acc_penalty = DAYAN_MAT_ACC(inst) ? 1 : 0;

    return mat_base_latency + acc_penalty + ceil_div(macs, mat_macs_per_cycle);
}

uint64_t perf_model_t::estimate_mat_uram_bytes(uint64_t inst) const {
    if (IS_RVT_MAT_SETPTR(static_cast<uint32_t>(inst))) {
        return 0;
    }

    const std::size_t group = static_cast<std::size_t>(DAYAN_MAT_GROUP(inst));
    const auto& t = mat_tcsr[group];
    const uint64_t k = t[0] + 1;
    const uint64_t m = t[3] + 1;
    const uint64_t n = t[7] + 1;
    const uint64_t elem_bytes = dtype_bytes(t[18]);
    const uint64_t operand_bytes = m * n * k * elem_bytes * 2;
    const uint64_t c_write_bytes = m * n * sizeof(float);
    const uint64_t c_read_bytes = DAYAN_MAT_ACC(inst) ? c_write_bytes : 0;

    return operand_bytes + c_read_bytes + c_write_bytes;
}

// v3: per-op macro latency lookup (calibrated from instr-level RTL microbenchmarks)
// v4.12: 大块 macro 指令的硬件成本。
// 依据: RTL 证明 VPU 指令级完全串行, 每条指令独占一次完整 URAM 片上往返
// (vpu.md:87 + VPUTop.scala:142/144/150-174)。固定项 85 取自 softmax elemwise
// 实测均值 (510/6), 吞吐取自模型既有的 macro_elems_per_cycle=4。
// v4.13: 小块 macro 指令成本 (元素数 < 阈值)。
// 依据: RTL 证明 VPU 指令级串行、每条独占一次 URAM 往返; 小块时元素之间
// 串行流式处理 (没有宽并行), 成本与元素数成正比。每元素 2.4 拍由两个独立
// 负载标定: rms_norm(16 elem -> 37) 与 softmax(32 elem -> 76), 比值 2.05
// 与元素比 2.0 吻合。sfu 不适用本规则 (silu 1024 元素 sfu 实测仍为 100)。
static bool macro_small_block_cost(uint64_t elements, uint64_t &out)
{
    static const uint64_t kSmallElems =
        env_to_u64(std::getenv("RVT_PERF_MACRO_BIG_ELEMS"), 256);
    static const uint64_t kPerElemX10 =
        env_to_u64(std::getenv("RVT_PERF_MACRO_SMALL_PER_ELEM_X10"), 24);
    // v4.14: 每条 VPU 指令都要独占一次发射+握手 (RTL: VPU 指令级串行),
    // 因此小块成本 = 每指令发射开销 + 元素流式成本。
    // 发射开销复用模型既有的 macro_chain_margin (10 拍/指令的边际成本)。
    static const uint64_t kIssueCost =
        env_to_u64(std::getenv("RVT_PERF_MACRO_SMALL_ISSUE"), 10);
    if (elements >= kSmallElems) {
        return false;
    }
    out = kIssueCost + max_u64(0, elements * kPerElemX10 / 10);
    return true;
}

static bool macro_big_block_cost(uint64_t elements, uint64_t &out)
{
    static const uint64_t kBigElems =
        env_to_u64(std::getenv("RVT_PERF_MACRO_BIG_ELEMS"), 256);
    static const uint64_t kBigFixed =
        env_to_u64(std::getenv("RVT_PERF_MACRO_BIG_FIXED"), 85);
    static const uint64_t kBigLanes =
        min_nonzero(env_to_u64(std::getenv("RVT_PERF_MACRO_BIG_LANES"), 4));
    if (elements < kBigElems) {
        return false;
    }
    out = kBigFixed + elements / kBigLanes;
    return true;
}

uint64_t perf_model_t::estimate_macro_cycles(perf_bucket_t bucket, uint64_t inst) const {
    const std::size_t group = static_cast<std::size_t>(RVT64_GROUP(inst));
    const auto& t = macro_tcsr[group];
    const uint64_t elements = product4(t[0] + 1, t[1] + 1, t[2] + 1, t[3] + 1);

    switch (bucket) {
    case perf_bucket_t::macro_elemwise: {
        // v3.6: 5 规模标定(32/64/128/256/1024) -> 一维斜率 205.6 cy/elem, 固定 ~3200
        // v3 的 33k/76k base 实际是 256 元素的成本, 小元素 macro 被高估 8 倍 (rope 0.07x)
        // 注意: max/min 一维与 add 同价; 二维 16x16 的 max 另测偏贵(见文档, 暂统一)
        if (macro_use_true_cost) {
            // v4.11: 大块指令 (元素数 >= 阈值) 按「每条指令固定握手+片上往返 + 按通道吞吐」计价。
            // 依据: RTL 证明 VPU 指令级完全串行, 每条指令独占一次完整 URAM 往返
            // (vpu.md:87 + VPUTop.scala:142/144/150-174)。固定项取 85 (softmax elemwise 实测均值
            // 510/6=85), 吞吐取模型既有的 macro_elems_per_cycle=4。小块指令元素少、以延迟为主,
            // 保持原行为不变, 以免影响已通过的 softmax / ls_transpose。
            static const uint64_t kBigElems =
                env_to_u64(std::getenv("RVT_PERF_MACRO_BIG_ELEMS"), 256);
            static const uint64_t kBigFixed =
                env_to_u64(std::getenv("RVT_PERF_MACRO_BIG_FIXED"), 85);
            static const uint64_t kBigLanes =
                min_nonzero(env_to_u64(std::getenv("RVT_PERF_MACRO_BIG_LANES"), 4));
            if (std::getenv("RVT_PERF_MACRO_BIG_TRACE") != nullptr) {
                std::fprintf(stderr,
                    "[big] group=%zu t=%llu,%llu,%llu,%llu elems=%llu thresh=%llu\n",
                    group,
                    (unsigned long long)t[0], (unsigned long long)t[1],
                    (unsigned long long)t[2], (unsigned long long)t[3],
                    (unsigned long long)elements, (unsigned long long)kBigElems);
            }
            if (elements >= kBigElems) {
                return kBigFixed + elements / kBigLanes;
            }
            uint64_t small_cost = 0;
            if (macro_small_block_cost(elements, small_cost)) {
                return small_cost;
            }
            // v4.3: RTL 宏几乎免费 (DMA 加载版实测: 32elem ~500cy, 1024elem ~570cy)
            return macro_true_base_latency + elements * macro_true_per_elem;
        }
        return macro_elemwise_base_latency + elements * macro_elemwise_per_elem;
    }
    case perf_bucket_t::macro_convert:
        // v3.6: 斜率 173 cy/elem (与 sfu 相同, 均为单源逐元素)
        if (macro_use_true_cost) {
            return macro_true_base_latency + elements * macro_true_per_elem;
        }
        return macro_convert_base_latency + elements * macro_convert_per_elem;
    case perf_bucket_t::macro_sfu: {
        // SFU op is at bits 40-47 (TX_SFU_* << 40), NOT RVT64_SFU_OP(32-39)
        // TX_SFU_LOG2=0 EXP2=1 SIN=2 COS=3 RSQRT=4 RECIP=5
        // v3.6: 一维斜率 173 cy/elem (cos 实测); recip/rsqrt 可能更快, 未单独标定
        if (macro_use_true_cost) {
            return macro_true_base_latency + elements * macro_true_per_elem;
        }
        return macro_sfu_base_latency + elements * macro_sfu_per_elem;
    }
    case perf_bucket_t::macro_reduce: {
        // v3.3: 1D 标定(64/256/1024) sum/maxidx 同斜率 ~105-109 cy/elem;
        //       2D 标定: sum(ADD) 行并行 4 行 (128x128 实测 29.5 cy/elem),
        //                maxidx 串行 (120x125 实测 110 cy/elem, 与 1D 一致)
        // 旧 v3 固定 base(486k/1.6M) 无法跨规模迁移 (39x/119x 高估)
        const uint32_t op = static_cast<uint32_t>(RVT64_REDUCE_OP(inst));
        const uint64_t dim0 = t[0] + 1;
        const uint64_t rows = (t[1] + 1) * (t[2] + 1) * (t[3] + 1);
        const uint64_t row_parallel = (op == 0) ? macro_reduce_row_parallel : 1;  // DAYAN_REDUCE_OP_ADD=0
        if (macro_use_true_cost) {
            // v4.3: reduce 同 macro 单元, 真实成本 ≈ 固定 base (数据预置口径下免费)
            {
                uint64_t small_cost = 0;
                if (macro_small_block_cost(elements, small_cost)) {
                    return small_cost;
                }
            }
            return macro_true_base_latency + macro_true_per_elem * dim0 * ceil_div(rows, row_parallel);
        }
        return macro_reduce_base_latency + macro_reduce_per_elem * dim0 * ceil_div(rows, row_parallel);
    }
    default:
        return macro_elemwise_base_latency + 1;
    }
}

// v3.4: per-family vec latency. Vec instrs are 32-bit; ext in bits 26-31 distinguishes family.
//   u2v 0b010000 / v2u 0b010001 / u2s 0b011001 : 数据搬运, RTL ~0
//   shuffle 0b011111 (xor/ror/broadcast) : 寄存器置换, ~0
//   mux2/cmp 0b100011 : 选通/比较, ~0
//   v_int32 shift 0b100000 (bit21=0) : 移位, ~0
//   v_fp32_sfu 0b100000 (bit21=1, bit18=0) : SFU op 在 bit12-17 (exp2=1 ~2k, recip/rsqrt=4/5 ~14k)
//   cvt 0b100000 (bit21=1, bit18=1) : 类型转换, 未知 -> 保持中等
//   fp32 vv 0b100010 (~32k) / int32 vv 0b100001 (~500)
// v4.8: VEC 的 lane 迭代数 = product(DIM0..DIM5 + 1)。
// VEC_TCSR 布局: VEC_CONTROL=0, VEC_SYNC=1, VEC_DIM0=2 ... VEC_DIM5=7
uint64_t perf_model_t::vec_lane_iterations(uint64_t inst) const {
    (void) inst;
    // v4.8e: VEC_DIM2 (tcsr_id = 4) 记录 configure_vec_grid(width/64) 的结果，
    // 是唯一随宽度变化的 TCSR 字段。用 DIM2 本身（不加 1），
    // 使 DIM2 == 0 的窄形状（如 width=52）周期完全不变。
    return vec_tcsr[4];
}

uint64_t perf_model_t::vec_lane_iterations_max() const {
    return 1;
}

uint64_t perf_model_t::estimate_vec_cycles(uint64_t inst, uint64_t lane_iters) const {
    const uint64_t base = estimate_vec_cycles_base(inst);
    ++vec_priced_insts;
    vec_lane_iters_sum += lane_iters;
    if (lane_iters > vec_lane_iters_max_seen) { vec_lane_iters_max_seen = lane_iters; }
    if (vec_lane_iter_latency == 0 || lane_iters <= 1) { return base; }
    return base + vec_lane_iter_latency * lane_iters;
}

uint64_t perf_model_t::estimate_vec_cycles_base(uint64_t inst) const {
    if (vec_model_v2) {
        // v4.7: 文档驱动的 FlexVec ALU 组模型 (06 §5.1 / 07 §3.2)。
        // 无阻塞 Group issue→RF 写接口 = issue + L + 4 (4 = RF 请求/读响应),
        // V1 行为示例已验算: 七组的写回偏移 = [6,10,11,7,23,9,12]。
        // 保留编码(不匹配任何规则) -> 无 ALU 组、无向量写、fixedLatency=0。
        const uint32_t op6 = static_cast<uint32_t>((inst >> 26) & 0x3f);
        switch (op6) {
        case 0x22: {                                    // fp 类
            const uint32_t ff = static_cast<uint32_t>((inst >> 10) & 0x1f);
            if (ff == 0 || ff == 1) return 10;          // G1 fpAddSub  L=6
            if (ff == 2) return 11;                     // G2 mul       L=7
            if (ff == 4 || ff == 5) return 6;           // G0 fp max/min L=2
            return 0;
        }
        case 0x21: {                                    // int 类
            const uint32_t f8 = static_cast<uint32_t>((inst >> 7) & 0xff);
            if ((f8 >> 4) == 1) return 7;               // G3 bitwise   L=3
            if (f8 == 0x06 || f8 == 0x07) return 11;    // G2 mul24     L=7
            if (f8 >= 0x08 && f8 <= 0x0b) return 6;     // G0 int max/min L=2
            return 7;                                   // G3 int       L=3
        }
        case 0x23: {                                    // mux / cmp
            const uint32_t kind = static_cast<uint32_t>((inst >> 10) & 3);
            return (kind == 0) ? 6 : 1;                 // cmp 的 1 是调度 tag, 非结果延迟
        }
        case 0x20: {                                    // unary: shift / sfu / eru / convert
            const uint32_t uu = static_cast<uint32_t>((inst >> 20) & 0x1f);
            const uint32_t sc = static_cast<uint32_t>((inst >> 18) & 3);
            const uint32_t pr = static_cast<uint32_t>((inst >> 17) & 1);
            const uint32_t uo = static_cast<uint32_t>((inst >> 12) & 0x1f);
            const uint32_t so = static_cast<uint32_t>((inst >> 17) & 7);
            const uint32_t rm = static_cast<uint32_t>((inst >> 12) & 7);
            if (uu == 0x01 && so >= 1 && so <= 3) return 7;              // G3 shift L=3
            if (uu == 0x02 && sc == 0 && pr == 1 && uo <= 1) return 12;  // G6 eru   L=8
            if (uu == 0x02 && sc == 0 && pr == 0 && uo <= 7) return 23;  // G4 sfu   L=19
            if (uu == 0x02 && sc == 1 && rm <= 4) return 9;              // G5 cvt   L=5
            return 0;
        }
        case 0x1f:
            return 6;                                   // shuffle 固定写回目标 6
        case 0x10:
        case 0x11:
            return vec_move_latency;                    // load/store: LSU 变量延迟
        default:
            if (op6 >= 0x12 && op6 <= 0x19) return vec_move_latency;  // sparse
            return 0;                                   // 保留编码 L=0
        }
    }
    const uint32_t ext = static_cast<uint32_t>((inst >> 26) & 0x3f);
    switch (ext) {
    case 0b100010:                 // fp32 vv arithmetic
        return vec_base_latency;   // ~31-33k on RTL
    case 0b100001:                 // int32 vv arithmetic
        return vec_int_latency;    // ~500
    case 0b010000:                 // u2v family (seq read / broadcast)
    case 0b010001:                 // v2u family (seq write / mask)  -- v3.4: 之前误归 sfu 14000
    case 0b011001:                 // u2s sparse read
    case 0b011111:                 // shuffle family
    case 0b100011:                 // mux2 / cmp
        return vec_move_latency;   // 数据搬运/置换/选通: ~0
    case 0b100000:                 // shift family (bit21=0) / sfu+cvt family (bit21=1)
        if (!((inst >> 21) & 1)) {
            return vec_move_latency;  // v_int32 shift: ~0
        }
        if ((inst >> 18) & 1) {
            return vec_sfu_latency;   // cvt: 未知, 保守中等
        }
        {
            const uint32_t sf = static_cast<uint32_t>((inst >> 12) & 0x3f);  // VEC-V-SFU op
            if (sf == 1) {
                return vec_exp2_latency;   // TX_SFU_EXP2 ~2k
            }
            return vec_sfu_latency;        // recip(5)/rsqrt(4)/其他 ~14k
        }
    default:
        return vec_sfu_latency;    // unknown: 保守中等
    }
}

uint64_t perf_model_t::estimate_macro_uram_bytes(perf_bucket_t bucket, uint64_t inst) const {
    const std::size_t group = static_cast<std::size_t>(RVT64_GROUP(inst));
    const auto& t = macro_tcsr[group];
    const uint64_t elements = product4(t[0] + 1, t[1] + 1, t[2] + 1, t[3] + 1);
    const uint64_t output_elements = product4(1, t[1] + 1, t[2] + 1, t[3] + 1);

    switch (bucket) {
    case perf_bucket_t::macro_elemwise: {
        const uint64_t elem_bytes = dtype_bytes(RVT64_ELEM_DTYPE(inst));
        return elements * elem_bytes * 3;
    }
    case perf_bucket_t::macro_convert: {
        const uint64_t src_bytes = dtype_bytes(RVT64_CONVERT_SRCTYPE(inst));
        const uint64_t dst_bytes = dtype_bytes(RVT64_CONVERT_DSTTYPE(inst));
        return elements * (src_bytes + dst_bytes);
    }
    case perf_bucket_t::macro_sfu:
        return elements * sizeof(float) * 2;
    case perf_bucket_t::macro_reduce: {
        const uint64_t elem_bytes = dtype_bytes(RVT64_REDUCE_DTYPE(inst));
        const uint64_t index_bytes = RVT64_ELEM_BD(inst) ? output_elements * sizeof(uint32_t) : 0;
        return elements * elem_bytes + output_elements * elem_bytes + index_bytes;
    }
    default:
        return 0;
    }
}

perf_workload_t perf_model_t::estimate_workload(perf_bucket_t bucket, uint64_t inst) const {
    perf_workload_t workload{};

    switch (bucket) {
    case perf_bucket_t::base_tcsr: {
        // v4.4i: TCSR 读写分离定价 — 写是 fire-and-forget (CPU 写寄存器 ~2 cy),
        // 读要等响应 (~56 cy)。v3.8 统一 23 cy/条: lsu_tcsr (72写+48读+bar≈3690)
        // 反推 72×2 + 48×56 + bar ≈ 3690 ✓; rms_norm 388 条全写 8924→776 (高估主因,
        // RTL 上 config 写被 DMA 掩盖)。scoreboard 独立 2 cy 不受影响。
        const uint32_t inst32 = static_cast<uint32_t>(inst);
        const uint32_t unit = (inst32 >> 23) & 0x1f;
        const uint32_t tcsr_id = (inst32 >> 13) & 0x3ff;
        const uint32_t re = DAYAN_BASE_TCSR_RE(inst32);
        // v4.4m: PBR 读 (unit=BASE, tcsrId 1-15, RE=1, 如 __tx_lsu_sb_bar=0x378b)
        // 是"等对应单元完成的同步操作" → 等待由 sync_wait_until 吸收, 开销同 scoreboard。
        // v4.4i 误按 TCSR 读 56cy → getrows 128 条 sb_bar +6912 (1.26x→1.55x 回归)。
        if (re && unit == DAYAN_UNIT_BASE && tcsr_id >= 1 && tcsr_id <= 15) {
            workload.latency = scoreboard_latency;
        } else {
            workload.latency = re ? tcsr_read_latency : tcsr_write_latency;
        }
        break;
    }
    case perf_bucket_t::scoreboard:
        // v4.4g: scoreboard (sb_produce/sb_get/等待) 是"等待型"指令 — 等待已完成
        // 由 sync_wait_until (max_unit_busy_until) 吸收, 轮询/检查本身 ~1-2 cy。
        // v3.8 误用 tcsr_latency(23) → matmul 338 条轮询多计 ~7k (高估 2.25x→1.5x)。
        workload.latency = scoreboard_latency;
        break;
    case perf_bucket_t::lsu_dma:
        workload.latency = estimate_lsu_cycles(inst);
        // v4.5.4: DMA 的 URAM 写回带宽**已经包含在 estimate_lsu_cycles 里**
        // (当前版本实测 D2U 42.5 B/cyc、U2D 64.0 B/cyc)。再按 shared_uram 的
        // 16 B/cyc 单独占用一次是**重复计费**, 且 16 < 42.5 会让
        // "URAM 写回比整个传输还慢" 这种自相矛盾的结果:
        //   lsu_bandwidth 的 1 MiB D2U: LSU 自身 27280 cy (= RTL 24956+启动),
        //   shared_uram 却要 1048576/16 = 65536 cy => 时间线被拉到 69762。
        // 与 MAT 同处理 (见下 face mat: "mat 不计 shared_uram")。
        workload.shared_uram_cycles = shared_uram_lsu
            ? ceil_div(estimate_lsu_uram_bytes(inst), shared_uram_bytes_per_cycle)
            : 0;
        break;
    case perf_bucket_t::mat_setptr:
    case perf_bucket_t::mat_mm:
        workload.latency = estimate_mat_cycles(inst);
        // v4.4: mat 单元 URAM 带宽充足 (RTL 64³ matmul 单条 mat_mm 10k cy, 无 URAM 瓶颈)。
        // shared_uram 传输 (16B/cy) 只用于 macro/DMA 的小带宽场景; mat 不计, 否则
        // mat_mm 被 shared_uram (269k) 主导, 高估 27x (之前 mat_macs_per_cycle=1 高估 106x)。
        workload.shared_uram_cycles = 0;
        break;
    case perf_bucket_t::vec:
        workload.latency = estimate_vec_cycles(inst, vec_lane_iterations(inst));
        workload.shared_uram_cycles = 16;
        break;
    case perf_bucket_t::macro_elemwise:
    case perf_bucket_t::macro_convert:
    case perf_bucket_t::macro_sfu:
    case perf_bucket_t::macro_reduce:
        workload.latency = estimate_macro_cycles(bucket, inst);
        // v4.4n: 宏单元 URAM 带宽充足 (silu 5 宏 4KB 数据 RTL ~390cy, 宏免费)。
        // shared_uram 传输 (16B/cy) 使宏按 768cy/条计费 → silu 5 宏 3840cy 高估
        // (1.99x 主因)。同 mat (v4.4e) 关闭, 宏成本 = latency (免费宏 base 100)。
        workload.shared_uram_cycles = 0;
        break;
    case perf_bucket_t::unknown:
    case perf_bucket_t::count:
        workload.latency = 1;
        break;
    }
    return workload;
}

const char* perf_model_t::bucket_name(perf_bucket_t bucket) {
    switch (bucket) {
    case perf_bucket_t::base_tcsr:
        return "base_tcsr";
    case perf_bucket_t::scoreboard:
        return "scoreboard";
    case perf_bucket_t::lsu_dma:
        return "lsu_dma";
    case perf_bucket_t::mat_mm:
        return "mat_mm";
    case perf_bucket_t::mat_setptr:
        return "mat_setptr";
    case perf_bucket_t::vec:
        return "vec";
    case perf_bucket_t::macro_elemwise:
        return "macro_elemwise";
    case perf_bucket_t::macro_convert:
        return "macro_convert";
    case perf_bucket_t::macro_sfu:
        return "macro_sfu";
    case perf_bucket_t::macro_reduce:
        return "macro_reduce";
    case perf_bucket_t::unknown:
        return "unknown";
    case perf_bucket_t::count:
        break;
    }
    return "unknown";
}

const char* perf_model_t::unit_name(perf_unit_t unit) {
    switch (unit) {
    case perf_unit_t::basic:
        return "basic";
    case perf_unit_t::lsu:
        return "lsu";
    case perf_unit_t::mat:
        return "mat";
    case perf_unit_t::vec:
        return "vec";
    case perf_unit_t::macro:
        return "macro";
    case perf_unit_t::unknown:
        return "unknown";
    case perf_unit_t::count:
        break;
    }
    return "unknown";
}

void perf_model_t::account_issue(int core_id, const dayan_pack_t& inst, uint64_t issued_units) {
    if (!enabled) {
        return;
    }

    const perf_bucket_t bucket = classify(inst.inst);

    // v4.9: matmul 供数去重 + ONETIME —— 详见 hpp 注释 (报告 §36.1 成对改造)
    if (mat_dma_dedup && bucket == perf_bucket_t::mat_mm) {
        mat_seen = true;
    }

    // v4.8.2: 空闲轮询过滤 —— 详见 hpp 注释。
    if (idle_spin_filter) {
        const bool repeat = (bucket == perf_bucket_t::scoreboard) &&
                            (inst.inst == prev_inst_encoding);
        prev_inst_encoding = inst.inst;
        if (repeat) {
            ++idle_spin_skipped;
            return;
        }
    }

    const std::size_t bucket_index = static_cast<std::size_t>(bucket);
    bool should_dump = false;

    {
        std::lock_guard<std::mutex> lock(mutex);
        observe_tcsr_write(inst);
        perf_workload_t workload = estimate_workload(bucket, inst.inst);
        // v4.9c: D2U 代数掩盖的**延后清零**标志。
        // 早段置位, 必须等下面「LSU 链式折扣」跑完再清零 —— 否则会被
        // 同向链保底 lsu_desc_cost(1163) 顶回来 (实测 trace:
        //   0x0 0x40000 0x10000 0x70000 0x20000 0x30000 | 0x0 0x10000 0x20000 ...
        //   lat=3403 3691 1163 3691 1163 1163             | 1163 1163 1163  <- 没清掉)
        bool mat_masked_d2u = false;

        // v4.9d: 去重**不能**门控在 mat_seen 上 —— 真跑流里 DMA 全部先于 MAT
        // (trace: 14 条 lsu_dma 在 8 条 mat_mm 之前), 门控永不开, 去重从未生效
        // (v4.9b/c 的 2.2/6.1/16.4/13.8 全是 ONETIME 单独效果)。
        // 该模式本身由 env 显式开启, 用户已声明负载是 matmul, 无需再看指令序。
        if (mat_dma_dedup) {
            if (bucket == perf_bucket_t::lsu_dma &&
                DAYAN_LSU_DMA_DIR(static_cast<uint32_t>(inst.inst)) == DAYAN_LSU_DMA_DIR_D2U) {
                // v4.9f: 代数计数必须**每次回绕都判**。
                // v4.9e 曾把它放在 else 分支里, 但一旦 d2u_gen2_started=true 就
                // 走上面的短分支, 之后再也数不到 -> d2u_gen_wraps 恒为 1,
                // relief 的 >=2 条件永不成立 (实测 K=1024 总周期一字未变)。
                if (d2u_count == 0) {
                    first_d2u_addr = inst.rd;
                    d2u_count = 1;
                } else {
                    ++d2u_count;
                    if (inst.rd == first_d2u_addr) {
                        ++d2u_gen_wraps;   // 每回绕一次 = 新的一代
                        d2u_gen2_started = true;
                    }
                    if (d2u_gen2_started) {
                        mat_masked_d2u = true;   // 第 2 代起的供数被 MAT 掩盖
                    }
                }
            }
            if (bucket == perf_bucket_t::mat_mm && !matmul_onetime_paid) {
                if (std::getenv("RVT_PERF_DEBUG_WRAPS") != nullptr) {
                    std::fprintf(stderr, "[dbg] first mat_mm wraps=%u d2u_count=%llu relief=%llu\n",
                                 static_cast<unsigned>(d2u_gen_wraps),
                                 static_cast<unsigned long long>(d2u_count),
                                 static_cast<unsigned long long>(matmul_gen3_relief));
                }
                workload.latency += matmul_onetime;
                // v4.9e: D2U 代数 >= 3 时的一次性阶跃折让。
                // 依据 (RTL 四点, 同 M=N, 仅 K 变):
                //   dRTL = 25645 / 17083 / 24383, 而 dMAT(96/K) 恒 24576
                //   -> 512->768 档 RTL 少涨 7493, 等效非 MAT 部分阶跃下降
                //   拆非 MAT: 40712/41781 (K<=512) vs 34288/34095 (K>=768)
                // 触发用**可观测量**(D2U 回绕次数 >= 2, 即 >=3 代), 不直接绑 K。
                // v4.9g: relief 不在这里施加。
                // 真跑 trace 证明 MAT 与 D2U 是**流水交织**的:
                //   首条 mat_mm 出现时 d2u_count 仅 5, 而全 kernel 共 20 条 D2U,
                //   所以此处 d2u_gen_wraps 仍为 0 -> 判定过早 -> relief 从未生效
                //   (实测 K=1024 总周期一字未变 = 144016)。
                // 改到汇总处按最终代数施加。
                matmul_onetime_paid = true;
            }
        }

        // v3.4: vec 内核固定开销 (config+sync+bar), 每条内核只计一次
        if (bucket == perf_bucket_t::vec && !vec_activated) {
            workload.latency += vec_model_v2 ? vec_v2_fixed_base : vec_fixed_base;
            vec_activated = true;
        }

        // v4.7: kernel 级启动/调度开销 — RTL 时间线分解 (add_fp32_vec) 显示
        //   WAIT_START→READY 395 + READY→RUNNING 2237 + RUNNING→WAIT_EXIT 1499 ≈ 4131 拍,
        //   这部分不属于任何一条指令的定价, 模型此前完全缺失。只在第一条指令付一次。
        if (kernel_launch_v2 && !kernel_launch_paid) {
            workload.latency += kernel_launch_cycles;
            kernel_launch_paid = true;
        }

        // v3.7: macro 链式折扣 — RTL macro 单元对连续指令深度流水
        // 实测: 8 条连续 add ≈ 单条 (边际 ~10/条); sfu 链去固定
        // 同步指令 (bar/scoreboard) 打断链
        // v3.10: convert 链专用标志 — bar/lsu 不打断 convert 链 (chainbar2_cvt 实测:
        //        cvt->bar->cvt ≈ 单条 15007; dup 的 24 条 convert 间有 bar/d2u 但 RTL 仍共享)
        //        只影响 convert 链, 其他 macro 链仍受 bar 打断 (rope/rms_norm 依赖链无法完全重叠)
        const bool macro_bucket = bucket == perf_bucket_t::macro_elemwise ||
                                  bucket == perf_bucket_t::macro_convert ||
                                  bucket == perf_bucket_t::macro_sfu ||
                                  bucket == perf_bucket_t::macro_reduce;
        if (macro_bucket) {
            if (bucket == perf_bucket_t::macro_convert) {
                // convert 链: bar/lsu 不打断 (v3.10)
                if (convert_chain_active) {
                    workload.latency = macro_chain_margin;
                }
                convert_chain_active = true;
            } else {
                convert_chain_active = false;  // 其他 macro 打断 convert 链
                if (macro_chain_active) {
                    if (bucket == perf_bucket_t::macro_sfu) {
                        // sfu 链: 只收元素成本 (去固定启动)
                        workload.latency = workload.latency > macro_sfu_base_latency
                            ? workload.latency - macro_sfu_base_latency : workload.latency;
                    } else {
                        // elem/reduce 链: 只收小边际
                        workload.latency = macro_chain_margin;
                    }
                }
                macro_chain_active = true;
            }
        } else if (is_synchronizing_inst(inst.inst)) {
            if (!bar_keeps_macro_chain) {
                macro_chain_active = false;  // bar 等打断链 (v4.3: 可配置不打断)
            }
        }

        // v4.3f: 依赖感知宏链 — RAW 依赖检测 (URAM 地址)
        // 宏指令 rd/rs1/rs2 为 URAM 地址; 若当前宏的 rs 命中链上前一宏的 rd (RAW),
        // 则宏不能免费 (RTL 依赖链串行, silu 5 宏链 = 108k 实测)
        // v4.4: noprep 实验推翻该结论 — silu_direct_noprep (5 宏链) = 3990 ≈ 单宏 3600,
        //       依赖链宏只收固定 base (macro_dep_base=100), per_elem=0 (宏单元流水并行)
        if (macro_bucket && macro_use_true_cost) {
            const uint64_t rd = inst.rd;
            const uint64_t rs1 = inst.rs1;
            const uint64_t rs2 = inst.rs2;
            const bool raw_dep = (rs1 != 0 && rs1 == macro_last_wr_addr) ||
                                 (rs2 != 0 && rs2 == macro_last_wr_addr);
            if (raw_dep) {
                const std::size_t grp = static_cast<std::size_t>(RVT64_GROUP(inst.inst));
                const auto& mt = macro_tcsr[grp];
                const uint64_t elements = product4(mt[0] + 1, mt[1] + 1, mt[2] + 1, mt[3] + 1);
                workload.latency = macro_dep_base + elements * macro_dep_per_elem;
                // v4.12: RAW 依赖不改变"每条指令独占一次片上往返"的硬件成本。
                // 大块 elemwise 仍按固定握手 + 按通道吞吐计价; 小块保持原行为,
                // 以免影响已通过的 softmax / ls_transpose (其元素数 <= 32)。
                if (bucket == perf_bucket_t::macro_elemwise ||
                    bucket == perf_bucket_t::macro_reduce) {
                    uint64_t big_cost = 0;
                    uint64_t small_cost = 0;
                    if (macro_big_block_cost(elements, big_cost)) {
                        workload.latency = big_cost;
                    } else if (macro_small_block_cost(elements, small_cost)) {
                        workload.latency = small_cost;
                    }
                }
                macro_chain_active = false;  // 依赖打断链式免费
            }
            macro_last_wr_addr = rd;
        }

        // v4.1: LSU DMA 链重叠折扣 — 仅当上一条 DMA 后有 scoreboard 完成信号 (sb_produce/sb_get)
        // 才视为"可流水重叠"链: RTL 上 sb 放行允许下一条 DMA 提前启动 (basic_dma 标定 ~18%)
        // 纯 TCSR 隔开的静态 DMA 序列 (dup/get_rows) 无 scoreboard 信号, 不折扣
        if (bucket == perf_bucket_t::lsu_dma) {
            const uint32_t dir = static_cast<uint32_t>(DAYAN_LSU_DMA_DIR(inst.inst));
            if (lsu_dma_model_v2) {
                // v4.6 真值两参数模型主循环部分 (docs/dayan_base_dual_end.md §三点六):
                //   estimate_lsu_cycles 已返回【隔离单条】= startup + bytes/bw (分块式为 bytes/13.8)。
                //   此处按链状态调整:
                //     同向链内 -> 摊掉 startup, 但保底 desc_cost (实测 4KiB 链内边际 254)
                //     方向交替 -> × 1.31 (实测 1957 vs 1489)
                //     kernel 级 launch 只付一次 (三处独立数据 2240/2237/2822)
                if (lsu_last_startup > 0 && lsu_last_dir != 0xff) {
                    if (dir == lsu_last_dir) {
                        workload.latency = workload.latency > lsu_last_startup
                                         ? workload.latency - lsu_last_startup : 0;
                        if (workload.latency < lsu_desc_cost) {
                            workload.latency = lsu_desc_cost;
                        }
                    } else {
                        workload.latency = workload.latency * lsu_alt_penalty_x100 / 100;
                    }
                }
                if (!lsu_any_dma_seen) {
                    // v4.6.1: 旧路径 (transpose/d2d/URAM) 的返回值已内嵌 base, 语义上
                    // 与 launch_overhead 同为「kernel 启动量级」, 不得重复叠加。
                    if (!lsu_base_included) {
                        workload.latency += lsu_launch_overhead;
                    }
                    lsu_any_dma_seen = true;
                }
                prev_was_lsu_dma = true;
                lsu_last_dir = dir;
                lsu_dma_small_chain = true;
            } else {
            // v4.3b: DMA 并行折扣 — 相邻连续 DMA 或方向交替 (D2U↔U2D)。
            // v4.4o 曾收紧为"只相邻" (修 silu u2d 高估), 但 elem_mul 的 u2d
            // (交替非相邻) 需要 alt 才能匹配 (1125) → 恢复交替触发。
            // silu 的 u2d 残余 (1.28x) 来自此处, 与 elem_mul 冲突, 保持现状。
            if (lsu_alt_factor < 100 &&
                (prev_was_lsu_dma || (lsu_last_dir != 0xff && dir != lsu_last_dir))) {
                workload.latency = workload.latency * lsu_alt_factor / 100;
            }
            prev_was_lsu_dma = true;
            lsu_last_dir = dir;

            if (lsu_chain_active && lsu_chain_factor < 100) {
                workload.latency = workload.latency * lsu_chain_factor / 100;
            }
            lsu_chain_active = false;  // 本 DMA 未完成, 等 scoreboard 信号再激活

            // v4.4b: 小 DMA 链共享 base — RTL 上 LSU 引擎 base (~2.3k, 与大小无关)
            // 只付一次, 链内后续小 DMA (≤16 chunk = 1KB) 只收传输增量 (dma_pair_16 标定:
            // 1 轮 2724 → 16 轮 4183, 增量 ~47cy/条)。链不因 bar/TCSR/宏打断 (DMA 异步)。
            // 大 DMA (chunks>64) 保持 full (basic_dma 128KB 串行同步, 保护既有匹配)。
            // v4.4f: d2d 也参与链 (get_rows_big 标定: m1=1/4/16/128 → 3227/3410/4286/12867,
            // 增量 ~75cy/条, base ~3200 = kernel 固定; v3.5 的 8840+1500/chunk 是污染标定)。
            // v4.4m: 链内增量用链内 per_chunk — 64B 链内 ~48cy (dma_pair 标定,
            // 单条 64B 却 ~490: 引擎启动 442 只在链首付)。1-2 chunks 链内 48/chunk,
            // 其余用单条分段 (与 estimate_lsu_cycles 一致)。
            // v4.4o: 链阈值 16→64 (4KB) — silu 的 u2d (64 chunks, 非相邻不 alt)
            // 链内减 base 只收传输 (2944-2240=704 ≈ RTL 731); elem_mul 的 u2d 相邻
            // alt 后 1125 < base 2240 → 不减保持 (匹配)。
            // v4.5.3: `lsu_base_latency` 是「**每 kernel 一次**」的启动项, 不是
            // 「每条 DMA」的引擎开销 —— §三点十一 已证: 2240 ≈ RTL `READY→RUNNING` 2237,
            // 且 10 个不同 demo 的 `S→E − run→E` 中位 2632。
            // 但旧路径只在「小 DMA 链 (chunks<=64)」里扣除, 于是 lsu_bandwidth 那种
            // 「5×D2U + 5×U2D, 每条都 ≥4KiB」的 kernel 会把 2240 收 10 次。
            // 这里统一: 首条 DMA 付 base, 其后一律扣除。
            bool base_deducted = false;
            if (lsu_base_once && lsu_base_included) {
                if (lsu_base_paid) {
                    workload.latency = workload.latency > lsu_base_latency
                                     ? workload.latency - lsu_base_latency : 0;
                    base_deducted = true;
                } else {
                    lsu_base_paid = true;
                }
            }

            if (lsu_dma_small_chain) {
                const bool src_dram = DAYAN_LSU_DMA_SRC(inst.inst) != 0;
                const bool dst_dram = DAYAN_LSU_DMA_DST(inst.inst) != 0;
                const auto& lt =
                    lsu_tcsr[static_cast<std::size_t>(DAYAN_LSU_DMA_GROUP(inst.inst))];
                const uint64_t dim_iters =
                    product4(lt[19] + 1, lt[1] + 1, lt[2] + 1, lt[3] + 1);
                const uint64_t chunks = (lt[0] + 1) * dim_iters;
                if (chunks <= lsu_dma_chain_chunks) {
                    if (lsu_chain_bw_model && (src_dram || dst_dram) && !(src_dram && dst_dram)) {
                        // v4.5.8: 链内 DRAM DMA = max(纯传输, 描述符下限)。
                        // RTL lsu_chain_probe mode0 (docs/dayan_base_dual_end.md §三点十六):
                        //   4 KiB  边际 197~285 (均值 235)  vs  4096/42.5 = 96   -> 下限主导
                        //   64 KiB 边际 1326~1617 (均值 1548) vs 65536/42.5 = 1542 -> 传输主导
                        // max(bytes/42.5, 254) 同时命中两者; 也与 §五 的
                        // "4 KiB 同向边际 ≈ 254 cy/DMA" 一致。取代原来的 11 档 per_chunk 表
                        // (该表给 4 KiB 64 chunks × 11 = 704, 比实测高 3x)。
                        const uint64_t bw_x100 = dst_dram ? lsu_cont_u2d_bw_x100 : lsu_cont_d2u_bw_x100;
                        const uint64_t transfer = ceil_div(chunks * 64ULL * 100, bw_x100);
                        workload.latency = transfer > lsu_desc_cost ? transfer : lsu_desc_cost;
                    } else if (src_dram && dst_dram) {
                        // d2d 链内: 增量 75/chunk
                        workload.latency = chunks * lsu_d2d_per_chunk;
                    } else if (chunks <= 2) {
                        workload.latency = chunks * 48;  // 64-128B 链内增量
                    } else if (!base_deducted && workload.latency > lsu_base_latency) {
                        // 链内 3+ chunks 且未 alt 打折: 减 base 只收传输
                        // (alt 后 < base 的保持, 如 elem_mul u2d 1125)
                        workload.latency = workload.latency - lsu_base_latency;
                    }
                }
            }
            lsu_dma_small_chain = true;
            }  // end !lsu_dma_model_v2 (v4.5 旧路径)
        } else {
            prev_was_lsu_dma = false;  // 非 DMA 指令重置相邻标志
            // v4.4b: 小 DMA 链不因 bar/TCSR/宏打断 (DMA 异步引擎, 只有 bar 的
            // sync_wait_until 等待体现完成成本; 大 DMA full 定价已保护 basic_dma)
            if (bucket == perf_bucket_t::scoreboard) {
                // sb_produce/sb_get/bar 完成信号: 允许下一条 DMA 流水重叠
                lsu_chain_active = true;
            } else if (macro_bucket || bucket == perf_bucket_t::vec ||
                       bucket == perf_bucket_t::mat_mm || bucket == perf_bucket_t::mat_setptr) {
                lsu_chain_active = false;  // 计算指令打断 DMA 链
            }
        }

        // v4.9c: 链式/交替/base 折扣之后再清零, 才不会被 lsu_desc_cost 顶回
        if (mat_masked_d2u) {
            workload.latency = 0;
            ++d2u_hidden;
        }

        total_instructions += 1;
        buckets[bucket_index].instructions += 1;
        buckets[bucket_index].service_cycles += workload.latency;

        if (is_synchronizing_inst(inst.inst)) {
            // v4.8.4: 只有**显式单元等待**才打断 DMA 链 (见 is_unit_wait)。
            // v4.8.3 曾对全部 is_synchronizing_inst 打断, 但该判据对
            // unit==DAYAN_UNIT_BASE 一律为真, 而真跑流里 73 条运行时前导
            // 大多是 BASE 写(资源调度 submit) -> 打断次数远超静态路线的 3 次
            // -> 真跑从 2975 冲到 3943 (RTL 3334), 反而过头。
            // 现在收窄到 dayan_wait_{lsu,mat,vec,macro} 这四类写。
            if (is_unit_wait(inst.inst)) {
                note_sync();
            }
            core_time = sync_wait_until(inst.inst) + workload.latency;
            units[static_cast<std::size_t>(perf_unit_t::basic)].busy_until = core_time;
            units[static_cast<std::size_t>(perf_unit_t::basic)].busy_cycles += workload.latency;
        } else {
            schedule(bucket, workload);
        }

        // v4: 逐条指令时间线 trace (RVT_PERF_TRACE=1)
        // 输出: seq bucket inst latency core_time 单元busy_until 列表
        // 用途: 归因 RTL 缺口 (调度器轮询/依赖链/多 group 并发)
        if (trace_enabled) {
            trace_seq += 1;
            // v4.8.4: 补打 rd (TCSR 写值) —— 分离内核流所必需
            std::fprintf(stderr,
                         "[perf-trace][core %d] seq=%llu bucket=%s inst=0x%016llx rd=0x%llx lat=%llu "
                         "core=%llu basic=%llu lsu=%llu mat=%llu vec=%llu macro=%llu uram=%llu\n",
                         core_id,
                         static_cast<unsigned long long>(trace_seq),
                         bucket_name(bucket),
                         static_cast<unsigned long long>(inst.inst),
                         static_cast<unsigned long long>(inst.rd),
                         static_cast<unsigned long long>(workload.latency),
                         static_cast<unsigned long long>(core_time),
                         static_cast<unsigned long long>(units[0].busy_until),
                         static_cast<unsigned long long>(units[1].busy_until),
                         static_cast<unsigned long long>(units[2].busy_until),
                         static_cast<unsigned long long>(units[3].busy_until),
                         static_cast<unsigned long long>(units[4].busy_until),
                         static_cast<unsigned long long>(shared_uram.busy_until));
        }

        if (issued_units == 0) {
            unissued_instructions += 1;
        } else if (issued_units > 1) {
            multi_issued_instructions += 1;
        }

        should_dump = dump_interval != 0 && (total_instructions % dump_interval) == 0;
    }

    if (should_dump) {
        print_summary(core_id);
    }
}

// v4.4k: 标量写 DRAM 计数 (qemu TCG helper 递增 shm, emu_main.cpp 创建)
// shm 布局: [0]=数据准备写 (~85cy/次), [1]=cflush 写 (cache_bypass_flush 512 次 ~48cy/次)
// 非干净 kernel (含数据准备) 因此可预测: silu_clean 115606 ≈ RTL 114096 ✓
// 弱定义：正常由 main/emu_main.cpp 提供（读 /scalar_count_shm）；
// 独立测试与 trace_driver 没有 shm 时退化为 null，标量项按 0 计。
extern "C" __attribute__((weak)) uint64_t *g_rvtng_scalar_counts = nullptr;

void perf_model_t::print_summary(int core_id) const {


    if (!enabled) {
        return;
    }

    std::lock_guard<std::mutex> lock(mutex);
    // v4.4k: 标量成本 = 数据准备写 + cflush 写 (RTL 窗口含设备侧标量执行)
    const uint64_t scalar_writes = g_rvtng_scalar_counts ? g_rvtng_scalar_counts[0] : 0;
    const uint64_t cflush_writes = g_rvtng_scalar_counts ? g_rvtng_scalar_counts[1] : 0;
    // v5.0: 张量单元并行模型。
    //   旧: max_unit_busy_until() 以 core_time 为起点，把标量/基础指令流与张量单元串行相加，
    //       导致小规格偏小、大规格偏大（实测 -55% / +14%）。
    //   新: 只取张量单元（mat/lsu/vec/macro/uram）的最晚结束时刻，再叠加固定启动开销。
    //       fixed_startup == 0 时退回旧行为，便于 A/B 对比。
    uint64_t tensor_max = 0;
    for (std::size_t ti = 0; ti < static_cast<std::size_t>(perf_unit_t::count); ++ti) {
        const auto tu = static_cast<perf_unit_t>(ti);
        if (tu == perf_unit_t::basic || tu == perf_unit_t::unknown) {
            continue;
        }
        // v5.1: 用 busy_cycles（单元实际忙时之和）而不是 busy_until（含排队），
        // 因为 RTL 上各单元是重叠执行的，总时长 ≈ max(单元忙时) + 固定启动开销。
        tensor_max = max_u64(tensor_max, units[ti].busy_cycles);
    }
    if (shared_uram_enabled) {
        tensor_max = max_u64(tensor_max, shared_uram.busy_cycles);
    }
    uint64_t total_cycles = (fixed_startup > 0)
        ? (tensor_max + fixed_startup)
        : max_unit_busy_until();
    total_cycles += scalar_writes * scalar_write_cycles
                  + cflush_writes * cflush_write_cycles;

    // v4.9g: D2U 代数 >= 3 时的一次性阶跃折让（汇总处施加，此时代数已确定）。
    // 依据 (RTL 四点, 同 M=N, 仅 K 变):
    //   dRTL = 25645 / 17083 / 24383, 而 dMAT(96/K) 恒 24576
    //   -> 512->768 档 RTL 少涨 7493，等效非 MAT 部分阶跃下降
    //   拆非 MAT: 40712/41781 (K<=512) vs 34288/34095 (K>=768)
    // 触发用可观测量 (D2U 回绕次数 >= 2, 即 >=3 代)，不直接绑 K。
    if (matmul_gen3_relief > 0 && d2u_gen_wraps >= 2) {
        total_cycles = total_cycles > matmul_gen3_relief
                     ? total_cycles - matmul_gen3_relief : 0;
    }

    std::fprintf(stderr,
                 "[perf][core %d] inst=%llu cycles=%llu unissued=%llu multi_issued=%llu\n",
                 core_id,
                 static_cast<unsigned long long>(total_instructions),
                 static_cast<unsigned long long>(total_cycles),
                 static_cast<unsigned long long>(unissued_instructions),
                 static_cast<unsigned long long>(multi_issued_instructions));
    for (std::size_t i = 0; i < static_cast<std::size_t>(perf_bucket_t::count); ++i) {
        const auto bucket = static_cast<perf_bucket_t>(i);
        const auto& stat = buckets[i];
        if (stat.instructions == 0) {
            continue;
        }
        std::fprintf(stderr, "  %-14s inst=%llu service_cycles=%llu\n",
                     bucket_name(bucket),
                     static_cast<unsigned long long>(stat.instructions),
                     static_cast<unsigned long long>(stat.service_cycles));
    }
    for (std::size_t i = 0; i < static_cast<std::size_t>(perf_unit_t::count); ++i) {
        const auto unit = static_cast<perf_unit_t>(i);
        const auto& state = units[i];
        if (unit == perf_unit_t::count || state.busy_cycles == 0) {
            continue;
        }
        std::fprintf(stderr, "  unit.%-9s busy_until=%llu busy_cycles=%llu\n",
                     unit_name(unit),
                     static_cast<unsigned long long>(state.busy_until),
                     static_cast<unsigned long long>(state.busy_cycles));
    }
    if (shared_uram_enabled && shared_uram.busy_cycles != 0) {
        std::fprintf(stderr, "  shared.%-7s busy_until=%llu busy_cycles=%llu\n",
                     "uram",
                     static_cast<unsigned long long>(shared_uram.busy_until),
                     static_cast<unsigned long long>(shared_uram.busy_cycles));
    }
}

} // namespace DAYAN
