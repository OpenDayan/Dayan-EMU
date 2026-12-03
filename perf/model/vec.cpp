#include "legacy.hpp"
#include "dayan_decoder.hpp"
#include "rvt64.hpp"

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

uint64_t perf_model_t::vec_lane_iterations(uint64_t inst) const {
    (void) inst;
    // v4.8e: VEC_DIM2 (tcsr_id = 4) 记录 configure_vec_grid(width/64) 的结果，
    // 是唯一随宽度变化的 TCSR 字段。用 DIM2 本身（不加 1），
    // 使 DIM2 == 0 的窄形状（如 width=52）周期完全不变。
    return current_vec_dims()[2];
}

uint64_t perf_model_t::estimate_vec_cycles(uint64_t inst, uint64_t lane_iters) const {
    const uint64_t base = estimate_vec_cycles_base(inst);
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

perf::block_t perf_model_t::quote_vec(uint64_t inst, uint64_t cycles) const {
    auto block = make_block(cycles, vec_uram_bytes(inst));
    block.deltas.push_back({NPU_PCU_VEC_ISSUE(0), 1, perf::count_at::begin});
    return block;
}

perf::block_t perf_model_t::quote_vec_cpi(const std::deque<dayan_pack_t>& words, uint64_t count,
                                        uint64_t control) const {
    using wide_t = unsigned __int128;
    const auto& d = current_vec_dims();
    const wide_t outer = std::min<wide_t>(wide_t{d[2] + 1} * (d[3] + 1) *
                                        (d[4] + 1) * (d[5] + 1), UINT64_MAX);
    wide_t instructions = 0;
    wide_t bytes = 0;
    const auto add_segment = [&](uint64_t begin, uint64_t end, wide_t repeats) {
        for (auto pc = begin; pc < std::min(end, count); ++pc) {
            if (vec_branch(words[pc].inst)) continue;
            instructions += repeats;
            bytes += repeats * vec_uram_bytes(words[pc].inst);
        }
    };
    if (control & dayan::vec_vfork_dynamic_mask) {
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
    return block;
}

perf::command_t perf_model_t::quote_vec_fork(std::deque<dayan_pack_t>& words, uint64_t count,
                                            uint64_t control) {
    perf::command_t fork{perf::unit_t::vec, {},
                         pipeline.vec_startup_latency, pipeline.vec_tail_latency};
    const auto end = words.begin() + count;
    if (pipeline.vec_cpi_x1000 &&
        (!(control & dayan::vec_vfork_dynamic_mask) ||
         std::none_of(words.begin(), end, [](const auto& word) { return vec_branch(word.inst); }))) {
        fork.blocks.push_back(quote_vec_cpi(words, count, control));
        words.erase(words.begin(), end);
        return fork;
    }
    fork.blocks.reserve(count);
    for (uint64_t i = 0; i < count; ++i) {
        auto word = quote(words.front());
        words.pop_front();
        fork.blocks.push_back(std::move(word.blocks.front()));
    }
    return fork;
}

} // namespace DAYAN
