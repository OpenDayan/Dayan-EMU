#ifndef DAYAN_PERF_MODEL_HPP
#define DAYAN_PERF_MODEL_HPP

#include "dayan-intf.h"
#include "perf.hpp"
#include "tensor_context.hpp"

#include <array>
#include <cstdint>
#include <deque>
#include <utility>

namespace DAYAN {

inline uint64_t ceil_div(uint64_t numerator, uint64_t denominator) {
    return numerator / denominator + (numerator % denominator != 0);
}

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
    uint32_t phase_cycles_x100 = 400;
    uint32_t cohort_cycles = 0;

    uint64_t reduction_tile(uint64_t klass) const;
    uint64_t reference_tiles() const;
};

struct pipeline_config_t {
    uint32_t lsu_uram_startup_latency = 0;
    uint32_t lsu_uram_tail_latency = 0;
    uint32_t mat_startup_latency = 0;
    uint32_t mat_tail_latency = 0;
    uint32_t vec_startup_latency = 0;
    uint32_t vec_tail_latency = 0;
    uint32_t vec_cpi_x1000 = 1000;
};

struct macro_config_t {
    uint32_t issue_cycles = 85;
    uint32_t elements_per_cycle = 4;
    uint32_t sfu_elements_per_cycle = 1;
    uint32_t reduce_elements_per_cycle = 1;
};

class perf_model_t {
public:
    perf_model_t(mat_geometry_t geometry, perf::memory_config_t memory,
                 pipeline_config_t pipeline = {}, macro_config_t macro = {});

    perf::command_t quote(const dayan_pack_t& inst);
    perf::command_t quote_vec_fork(std::deque<dayan_pack_t>& words, uint64_t count,
                                  uint64_t control) const;

private:
    perf::memory_config_t memory;
    pipeline_config_t pipeline;
    mat_geometry_t mat_geometry;
    macro_config_t macro_config;
    tensor_context_snapshot_t context = tensor_context_snapshot_t::defaults();
    using tcsr_bank_t = std::array<std::array<uint64_t, 32>, 16>;
    tcsr_bank_t lsu_tcsr{};
    tcsr_bank_t mat_tcsr{};
    tcsr_bank_t macro_tcsr{};
    std::array<std::array<uint64_t, 6>, 4> vec_dims{};

    static perf::block_t make_block(uint64_t cycles, uint64_t uram_bytes);
    void observe_tcsr_write(const dayan_pack_t& inst);
    perf::command_t quote_lsu(uint64_t inst) const;
    perf::command_t quote_mat(uint64_t inst) const;
    perf::command_t quote_macro(uint64_t inst) const;
    size_t vec_bank() const { return context.vec_tmap.base % vec_dims.size(); }
    const std::array<uint64_t, 32>& lsu_registers(uint64_t inst) const;
    uint64_t estimate_lsu_uram_bytes(uint64_t inst) const;
    std::pair<uint64_t, uint64_t> estimate_lsu_dram_beats(uint64_t inst) const;
};

} // namespace DAYAN

#endif // DAYAN_PERF_MODEL_HPP
