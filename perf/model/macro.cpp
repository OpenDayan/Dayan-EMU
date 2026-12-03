#include "model.hpp"
#include "dayan_decoder.hpp"
#include <algorithm>

namespace DAYAN {

static uint64_t dtype_bits(uint64_t dtype) {
    switch (dtype) {
    case DAYAN_TYPE_FP32:
    case DAYAN_TYPE_S32:
    case DAYAN_TYPE_U32:
        return 32;
    case DAYAN_TYPE_BF16:
    case DAYAN_TYPE_FP16:
    case DAYAN_TYPE_S16:
    case DAYAN_TYPE_U16:
        return 16;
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
        return 8;
    case DAYAN_TYPE_FP4_E2M1:
    case DAYAN_TYPE_MX_FP4_E2M1:
    case DAYAN_TYPE_S4:
    case DAYAN_TYPE_U4:
        return 4;
    default:
        return 32;
    }
}

perf::command_t perf_model_t::quote_macro(uint64_t inst) const {
    using wide_t = unsigned __int128;
    const auto bank = context.physical_group(tensor_unit_t::macro_unit, RVT64_GROUP(inst),
                                             macro_tcsr.size());
    if (!bank) return {perf::unit_t::macro, {make_block(1, 0)}};

    const auto& t = macro_tcsr[*bank];
    const auto rows = wide_t{t[1] + 1} * (t[2] + 1) * (t[3] + 1);
    const auto elements = rows * (t[0] + 1);
    uint32_t rate = macro_config.elements_per_cycle;
    wide_t bytes = 0;
    const auto packed_bytes = [](wide_t count, uint64_t bits) { return (count * bits + 7) / 8; };

    switch (RVT64_EXTENSION(inst)) {
    case DAYAN_MACRO_EXT_ELEMWISE:
        bytes = 3 * packed_bytes(elements, dtype_bits(RVT64_ELEM_DTYPE(inst)));
        break;
    case DAYAN_MACRO_EXT_CONVERT:
        bytes = packed_bytes(elements, dtype_bits(RVT64_CONVERT_SRCTYPE(inst))) +
                packed_bytes(elements, dtype_bits(RVT64_CONVERT_DSTTYPE(inst)));
        break;
    case DAYAN_MACRO_EXT_SFU:
        rate = macro_config.sfu_elements_per_cycle;
        bytes = elements * sizeof(float) * 2;
        break;
    case DAYAN_MACRO_EXT_REDUCE: {
        rate = macro_config.reduce_elements_per_cycle;
        const auto bits = dtype_bits(RVT64_REDUCE_DTYPE(inst));
        bytes = packed_bytes(elements, bits) + packed_bytes(rows, bits);
        if (RVT64_ELEM_BD(inst)) bytes += rows * sizeof(uint32_t);
        break;
    }
    default:
        return {perf::unit_t::macro, {make_block(1, 0)}};
    }

    const auto cycles = macro_config.issue_cycles + (elements + rate - 1) / rate;
    return {perf::unit_t::macro, {make_block(std::min<wide_t>(cycles, UINT64_MAX),
                                            std::min<wide_t>(bytes, UINT64_MAX))}};
}

} // namespace DAYAN
