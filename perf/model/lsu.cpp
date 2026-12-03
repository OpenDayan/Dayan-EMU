#include "legacy.hpp"
#include "dayan_decoder.hpp"
#include "rvt64.hpp"

namespace DAYAN {

namespace {
bool linear_read(uint64_t inst, const std::array<uint64_t, 32>& t) {
    if (DAYAN_LSU_DMA_GATHER(inst) || DAYAN_LSU_DMA_SCATTER(inst) || t[19] || t[14] != 63)
        return false;
    uint64_t span = 64;
    for (unsigned dim = 0; dim < 4; ++dim) {
        if (t[dim] && t[dim + 4] != span) return false;
        span *= t[dim] + 1;
    }
    return true;
}
} // namespace

const std::array<uint64_t, 32>& perf_model_t::lsu_registers(uint64_t inst) const {
    static constexpr std::array<uint64_t, 32> empty{};
    const auto bank = context.physical_group(tensor_unit_t::lsu, DAYAN_LSU_DMA_GROUP(inst),
                                             lsu_tcsr.size());
    return bank ? lsu_tcsr[*bank] : empty;
}

uint64_t perf_model_t::estimate_lsu_uram_cycles(uint64_t inst, uint64_t extra_cycles) {
    const auto& t = lsu_registers(inst);
    if (t[12] > 6) return lsu_base_latency + extra_cycles;

    const uint64_t chunks = (t[0] + 1) * product4(t[19] + 1, t[1] + 1, t[2] + 1, t[3] + 1);
    const bool transpose = t[12] >= 1 && t[12] <= 5;
    uint64_t cycles = chunks * (transpose ? lsu_transpose_per_chunk : lsu_cont_per_chunk)
                    + extra_cycles;
    if (lsu_dma_model_v2) {
        if (transpose)
            cycles += lsu_base_latency;
        else if (!lsu_any_dma_seen)
            cycles += lsu_launch_overhead;
        return cycles;
    }

    cycles += lsu_base_latency;
    if (prev_was_lsu_dma || (lsu_last_dir != 0xff && lsu_last_dir != DAYAN_LSU_DMA_DIR_U2U))
        cycles = cycles * lsu_alt_factor / 100;
    if (lsu_chain_active)
        cycles = cycles * lsu_chain_factor / 100;

    bool base_deducted = false;
    if (lsu_base_once) {
        if (lsu_base_paid) {
            cycles = cycles > lsu_base_latency ? cycles - lsu_base_latency : 0;
            base_deducted = true;
        } else {
            lsu_base_paid = true;
        }
    }
    if (lsu_dma_small_chain && chunks <= lsu_dma_chain_chunks) {
        if (chunks <= 2)
            cycles = chunks * 48;
        else if (!base_deducted && cycles > lsu_base_latency)
            cycles -= lsu_base_latency;
    }
    return cycles;
}

uint64_t perf_model_t::estimate_lsu_uram_bytes(uint64_t inst) const {
    constexpr uint64_t kLogicalRowBytes = 64;
    const auto& t = lsu_registers(inst);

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

std::pair<uint64_t, uint64_t> perf_model_t::estimate_lsu_dram_beats(uint64_t inst) const {
    const auto& t = lsu_registers(inst);
    if (t[12] > 6 || t[14] > 63 || t[18] > 63) return {};
    const uint64_t rows = t[0] + 1;
    const uint64_t row_group = 64 >> t[12];
    const auto iterations = static_cast<unsigned __int128>(t[19] + 1) *
                            (t[1] + 1) * (t[2] + 1) * (t[3] + 1);
    const uint64_t output_rows = ceil_div(max_u64(max_u64(rows, t[13] + 1), row_group),
                                          row_group) * row_group;
    // One nominal 64-byte bus beat per row request.
    return {DAYAN_LSU_DMA_SRC(inst) ? std::min<unsigned __int128>(rows * iterations, UINT64_MAX) : 0,
            DAYAN_LSU_DMA_DST(inst) ? std::min<unsigned __int128>(output_rows * iterations, UINT64_MAX) : 0};
}

perf::command_t perf_model_t::quote_lsu(uint64_t inst, uint64_t extra_cycles) {
    const auto dir = DAYAN_LSU_DMA_DIR(inst);
    const auto uram_bytes = estimate_lsu_uram_bytes(inst);
    const auto uram_cycles = dir == DAYAN_LSU_DMA_DIR_U2U
        ? estimate_lsu_uram_cycles(inst, extra_cycles) : 0;
    prev_was_lsu_dma = true;
    lsu_last_dir = dir;
    lsu_chain_active = false;
    lsu_dma_small_chain = true;
    lsu_any_dma_seen = true;
    if (dir == DAYAN_LSU_DMA_DIR_U2U)
        return {perf::unit_t::lsu, {make_block(uram_cycles, uram_bytes)},
                pipeline.lsu_uram_startup_latency, pipeline.lsu_uram_tail_latency};

    using wide_t = unsigned __int128;
    constexpr uint64_t scaled_beat = 64 * 100;
    const auto [read, write] = estimate_lsu_dram_beats(inst);
    const auto& regs = lsu_registers(inst);
    const bool linear = read && regs[12] == 6 && linear_read(inst, regs);
    const bool strided = read && regs[12] == 6 && !linear &&
                         !DAYAN_LSU_DMA_GATHER(inst) && !DAYAN_LSU_DMA_SCATTER(inst);
    const uint32_t read_bw = linear && memory.dram_linear_read_bw_x100
        ? std::min(memory.dram_read_bw_x100, memory.dram_linear_read_bw_x100)
        : memory.dram_read_bw_x100;
    const auto read_latency = strided
        ? memory.dram_strided_read_latency.value_or(memory.dram_read_latency)
        : memory.dram_read_latency;
    const auto startup = std::max(read ? read_latency : 0,
                                  write ? memory.dram_write_latency : 0);
    const auto tail = std::max(read ? memory.dram_read_tail_latency : 0,
                               write ? memory.dram_write_tail_latency : 0);
    const auto transfer_cycles = [scaled_beat](uint64_t beats, uint32_t bandwidth) -> uint64_t {
        return std::min<wide_t>((wide_t{beats} * scaled_beat + bandwidth - 1) / bandwidth,
                                UINT32_MAX);
    };
    auto block = make_block(std::max(transfer_cycles(read, read_bw),
                                     transfer_cycles(write, memory.dram_write_bw_x100)),
                            uram_bytes);
    const auto demand = [&](uint64_t beats, uint32_t bandwidth) -> uint32_t {
        return std::min<wide_t>((wide_t{beats} * scaled_beat + block.cycles - 1) / block.cycles,
                                bandwidth);
    };
    block.dram_read_bw_x100 = demand(read, read_bw);
    block.dram_write_bw_x100 = demand(write, memory.dram_write_bw_x100);
    if (read) block.deltas.push_back({NPU_PCU_LSU_READ, read});
    if (write) block.deltas.push_back({NPU_PCU_LSU_WRITE, write});
    const uint32_t startup_cycles = startup + std::min<uint64_t>(extra_cycles, UINT32_MAX - startup);
    return {perf::unit_t::lsu, {std::move(block)}, startup_cycles, tail};
}

} // namespace DAYAN
