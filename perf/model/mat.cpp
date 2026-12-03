#include "legacy.hpp"
#include "dayan_decoder.hpp"
#include <algorithm>
#include <stdexcept>

namespace DAYAN {

uint64_t mat_geometry_t::reference_tiles() const {
    if (!tile_m || !tile_n || phase_reference_m % tile_m || phase_reference_n % tile_n)
        throw std::invalid_argument("MAT phase reference dimensions must be multiples of their tiles");
    return uint64_t{phase_reference_m / tile_m} * (phase_reference_n / tile_n);
}

uint64_t mat_geometry_t::reduction_tile(uint64_t klass) const {
    return klass == 16 ? tile_k_16bit : klass == 8 ? tile_k_8bit : tile_k_4bit;
}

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

namespace {
struct mat_shape_t {
    uint64_t m, n, k, output_rows, filter_positions;
};

mat_shape_t shape(const std::array<uint64_t, 32>& t, uint64_t inst) {
    const bool convolution = IS_RVT_MAT_CONV2D(inst) || IS_RVT_MAT_CONV2DA(inst);
    return {t[3] + 1, t[7] + 1, t[0] + 1,
            convolution ? t[4] + 1 : 1,
            convolution ? (t[5] + 1) * (t[6] + 1) : 1};
}

} // namespace

uint64_t perf_model_t::mat_active_phases(uint64_t inst) const {
    const auto& t = mat_tcsr[DAYAN_MAT_GROUP(inst)];
    const uint64_t klass = mat_dtype_class(t[18]);
    if (!klass) return 0;
    const auto dims = shape(t, inst);
    return ceil_div(dims.m, mat_geometry.tile_m) * ceil_div(dims.n, mat_geometry.tile_n) *
        ceil_div(dims.k, mat_geometry.reduction_tile(klass)) * dims.output_rows * dims.filter_positions;
}

perf::command_t perf_model_t::quote_mat(uint64_t inst, uint64_t extra_cycles) const {
    using wide_t = unsigned __int128;
    const auto& t = mat_tcsr[DAYAN_MAT_GROUP(inst)];
    const auto dims = shape(t, inst);
    const uint64_t active = mat_active_phases(inst);
    const bool use_phases = mat_model_v2 && active;
    const uint64_t legacy_startup = use_phases ? mat_v2_base : mat_base_latency;
    const auto startup = pipeline.mat_startup_latency.value_or(
        static_cast<uint32_t>(std::min<uint64_t>(legacy_startup, UINT32_MAX)));
    wide_t cycles = wide_t{extra_cycles} + (DAYAN_MAT_ACC(inst) ? 1 : 0);

    if (use_phases) {
        // The phase price applies to a full reference region. Count only
        // the active output slots when pricing the instruction.
        const uint64_t full = mat_geometry.reference_tiles();
        const uint64_t cohorts = ceil_div(dims.m, uint64_t{mat_geometry.tile_m} * mat_geometry.cohort_tiles_m) *
            ceil_div(dims.n, uint64_t{mat_geometry.tile_n} * mat_geometry.cohort_tiles_n) *
            ceil_div(dims.k, mat_geometry.reduction_tile(mat_dtype_class(t[18]))) *
            dims.output_rows * dims.filter_positions;
        cycles += (wide_t{active} * mat_v2_phase_x100 + full * 100 - 1) / (full * 100);
        cycles += wide_t{cohorts} * mat_v2_cohort_overhead;
    } else {
        const auto macs = wide_t{dims.m} * dims.n * dims.k * dims.output_rows * dims.filter_positions;
        cycles += (macs + mat_macs_per_cycle - 1) / mat_macs_per_cycle;
    }

    auto block = make_block(std::min<wide_t>(cycles, UINT64_MAX), estimate_mat_uram_bytes(inst));
    block.deltas.push_back({NPU_PCU_MAT_EXEC, active});
    return {perf::unit_t::mat, {std::move(block)}, startup, pipeline.mat_tail_latency};
}

uint64_t perf_model_t::estimate_mat_uram_bytes(uint64_t inst) const {
    const auto& t = mat_tcsr[DAYAN_MAT_GROUP(inst)];
    const auto dims = shape(t, inst);
    const uint64_t bits = mat_dtype_class(t[18]);
    // Estimate unique operands instead of counting each internal MAC input
    // as a URAM fetch. Refetches and swizzle conflicts are unmodeled.
    const unsigned __int128 operand_bits =
        (dims.m + dims.n) * dims.k * bits *
        static_cast<unsigned __int128>(dims.output_rows) * dims.filter_positions;
    const unsigned __int128 output_bytes = dims.m * dims.n * dims.output_rows *
        sizeof(float) * (DAYAN_MAT_ACC(inst) ? 2 : 1);
    return std::min<unsigned __int128>((operand_bits + 7) / 8 + output_bytes, UINT64_MAX);
}

} // namespace DAYAN
