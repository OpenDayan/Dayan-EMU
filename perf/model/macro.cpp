#include "legacy.hpp"
#include "dayan_decoder.hpp"
#include "rvt64.hpp"
#include <cstdio>

namespace DAYAN {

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

bool perf_model_t::macro_small_block_cost(uint64_t elements, uint64_t &out)
{
    static const uint64_t kSmallElems =
        env_to_u64(legacy_setting("RVT_PERF_MACRO_BIG_ELEMS"), 256);
    static const uint64_t kPerElemX10 =
        env_to_u64(legacy_setting("RVT_PERF_MACRO_SMALL_PER_ELEM_X10"), 24);
    // v4.14: 每条 VPU 指令都要独占一次发射+握手 (RTL: VPU 指令级串行),
    // 因此小块成本 = 每指令发射开销 + 元素流式成本。
    // 发射开销复用模型既有的 macro_chain_margin (10 拍/指令的边际成本)。
    static const uint64_t kIssueCost =
        env_to_u64(legacy_setting("RVT_PERF_MACRO_SMALL_ISSUE"), 10);
    if (elements >= kSmallElems) {
        return false;
    }
    out = kIssueCost + max_u64(0, elements * kPerElemX10 / 10);
    return true;
}

bool perf_model_t::macro_big_block_cost(uint64_t elements, uint64_t &out)
{
    static const uint64_t kBigElems =
        env_to_u64(legacy_setting("RVT_PERF_MACRO_BIG_ELEMS"), 256);
    static const uint64_t kBigFixed =
        env_to_u64(legacy_setting("RVT_PERF_MACRO_BIG_FIXED"), 85);
    static const uint64_t kBigLanes =
        min_nonzero(env_to_u64(legacy_setting("RVT_PERF_MACRO_BIG_LANES"), 4));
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
                env_to_u64(legacy_setting("RVT_PERF_MACRO_BIG_ELEMS"), 256);
            static const uint64_t kBigFixed =
                env_to_u64(legacy_setting("RVT_PERF_MACRO_BIG_FIXED"), 85);
            static const uint64_t kBigLanes =
                min_nonzero(env_to_u64(legacy_setting("RVT_PERF_MACRO_BIG_LANES"), 4));
            if (legacy_setting("RVT_PERF_MACRO_BIG_TRACE") != nullptr) {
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

perf::block_t perf_model_t::quote_macro(perf_bucket_t bucket, uint64_t inst,
                                       uint64_t cycles) const {
    return make_block(cycles, estimate_macro_uram_bytes(bucket, inst));
}

} // namespace DAYAN
