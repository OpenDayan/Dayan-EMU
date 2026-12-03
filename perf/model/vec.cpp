#include "model.hpp"
#include "dayan_decoder.hpp"

#include <algorithm>

namespace DAYAN {

namespace {

bool vec_branch(uint64_t inst) {
    return DAYAN_BITS(inst, 31, 26) == 0x3f;
}

uint64_t vec_uram_bytes(uint64_t inst) {
    const auto op = DAYAN_BITS(inst, 31, 26);
    return op >= 0x10 && op <= 0x19 ? 64 : 0;
}

} // namespace

perf::command_t perf_model_t::quote_vec_fork(std::deque<dayan_pack_t>& words, uint64_t count,
                                            uint64_t control) const {
    using wide_t = unsigned __int128;
    const auto& d = vec_dims[vec_bank()];
    const bool dynamic = control & dayan::vec_vfork_dynamic_mask;
    const wide_t outer = std::min<wide_t>(wide_t{d[2] + 1} * (d[3] + 1) *
                                        (d[4] + 1) * (d[5] + 1), UINT64_MAX);
    wide_t instructions = 0;
    wide_t bytes = 0;
    const auto add_segment = [&](uint64_t begin, uint64_t end, wide_t repeats) {
        for (auto pc = begin; pc < std::min(end, count); ++pc) {
            if (!dynamic && vec_branch(words[pc].inst)) continue;
            instructions += repeats;
            bytes += repeats * vec_uram_bytes(words[pc].inst);
        }
    };
    if (dynamic) {
        // Branch outcomes depend on VEC register values. Estimate one pass per outer coordinate.
        add_segment(0, count, outer);
    } else {
        const auto p0 = control & 0xff;
        const auto p1 = (control >> 8) & 0xff;
        const auto loop = (control >> 16) & 0xff;
        const auto e1 = (control >> 24) & 0xff;
        const auto e0 = (control >> 32) & 0xff;
        add_segment(0, p0, outer);
        add_segment(p0, p1, outer * (d[1] + 1));
        add_segment(p1, loop, outer * (d[1] + 1) * (d[0] + 1));
        add_segment(loop, e1, outer * (d[1] + 1));
        add_segment(e1, e0, outer);
    }
    const uint64_t issued = std::min<wide_t>(instructions, UINT64_MAX);
    const auto cycles = (wide_t{issued} * pipeline.vec_cpi_x1000 + 999) / 1000;
    auto block = make_block(std::min<wide_t>(cycles, UINT64_MAX),
                            std::min<wide_t>(bytes, UINT64_MAX));
    block.deltas.push_back({NPU_PCU_VEC_ISSUE(0), issued});
    words.erase(words.begin(), words.begin() + count);
    return {perf::unit_t::vec, {std::move(block)}, pipeline.vec_startup_latency, pipeline.vec_tail_latency};
}

} // namespace DAYAN
