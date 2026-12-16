/***************************************************************************************
 * Copyright (c) 2026 Institute of Computing Technology, Chinese Academy of Sciences
 *
 * Dayan-emu is licensed under the Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *
 *     http://license.coscl.org.cn/MulanPSL2
 *
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 *
 * See the Mulan PSL v2 for more details.
***************************************************************************************/

#include "vec.hpp"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

constexpr uint32_t CUSTOM_32_OPCODE = 0x0b;
constexpr uint64_t INPUT_ADDR = 0x1000;
constexpr uint64_t OUTPUT_ADDR = 0x5000;

constexpr uint32_t regular_load_raw(uint8_t vb, uint8_t sel)
{
    return (0b010000u << 26) | (static_cast<uint32_t>(vb & 1) << 25)
        | (static_cast<uint32_t>(sel & 3) << 15) | CUSTOM_32_OPCODE;
}

constexpr uint32_t masked_load_raw(uint8_t vb, uint8_t vrs1, uint8_t s2)
{
    return (0b010000u << 26) | (static_cast<uint32_t>(vb & 1) << 25)
        | (1u << 20) | (static_cast<uint32_t>(vrs1 & 31) << 15)
        | (static_cast<uint32_t>(s2 & 7) << 12) | CUSTOM_32_OPCODE;
}

constexpr uint32_t regular_store_raw(uint8_t sel, uint8_t vrs1)
{
    return (0b010001u << 26) | (static_cast<uint32_t>(sel & 3) << 20)
        | (static_cast<uint32_t>(vrs1 & 31) << 15) | CUSTOM_32_OPCODE;
}

constexpr uint32_t masked_store_raw(uint8_t sel, uint8_t vrs1, uint8_t s2)
{
    return (0b010001u << 26) | (1u << 22)
        | (static_cast<uint32_t>(sel & 3) << 20)
        | (static_cast<uint32_t>(vrs1 & 31) << 15)
        | (static_cast<uint32_t>(s2 & 7) << 12) | CUSTOM_32_OPCODE;
}

constexpr uint32_t g2s_raw(uint8_t sd)
{
    return (0b010000u << 26) | (static_cast<uint32_t>(sd & 7) << 23)
        | (1u << 17) | CUSTOM_32_OPCODE;
}

bool check(bool condition, const char* message)
{
    if(!condition) {
        std::cerr << "vec_channel_stride_test failed: " << message << '\n';
    }
    return condition;
}

void write_word(std::vector<uint8_t>& uram, uint64_t address, uint32_t value)
{
    std::memcpy(uram.data() + address, &value, sizeof(value));
}

uint32_t read_word(const std::vector<uint8_t>& uram, uint64_t address)
{
    uint32_t value = 0;
    std::memcpy(&value, uram.data() + address, sizeof(value));
    return value;
}

void execute(std::vector<uint8_t>& uram,
             const std::vector<DAYAN::vec_inst_t>& instructions,
             const DAYAN::vec_tcsr_t& tcsr)
{
    using namespace DAYAN;

    std::array<vec_inst_t, VEC_INST_QUEUE_CAPACITY> inst_queue{};
    std::copy(instructions.begin(), instructions.end(), inst_queue.begin());
    MPMCQueue<vec_vfork_req_t, 16> vfork_queue;
    MPMCQueue<vec_resp_t, 16> resp_queue;
    vec_sparse_memory_t sparse_memory;
    interrupt_controller_t interrupts;
    vec_executer_t executer(
        &vfork_queue, &resp_queue, inst_queue.data(), uram.data(),
        &sparse_memory, 64, 1, 4, &interrupts);
    executer.start();

    vec_vfork_req_t req{};
    req.block_id = 0;
    req.inst_count = instructions.size();
    req.control.epilogue0_end = instructions.size();
    req.uram_range = tensor_context_snapshot_t::defaults().uram_range;
    req.tcsr_snapshot = tcsr;
    vfork_queue.enqueue(req);
    const vec_resp_t resp = resp_queue.dequeue();
    executer.stop();
    if(resp.block_id != 0 || resp.inst_count != instructions.size() || interrupts.count()) {
        throw std::runtime_error("unexpected vector retirement or URAM interrupt");
    }
}

bool check_tcsr_layout_and_defaults()
{
    DAYAN::vec_tcsr_t tcsr{};
    static_assert(offsetof(DAYAN::vec_tcsr_t, sSwizzleMBS) == 69 * sizeof(uint64_t));
    static_assert(offsetof(DAYAN::vec_tcsr_t, vSwizzleMBS) == 73 * sizeof(uint64_t));
    static_assert(offsetof(DAYAN::vec_tcsr_t, uramChannelStride) == 65 * sizeof(uint64_t));
    for(size_t selector = 0; selector < 4; ++selector) {
        if(!check(tcsr.uramChannelStride[selector] == 32,
                  "channel stride reset value and linear TCSR offset") ||
           !check(tcsr.sSwizzleMBS[selector] == 0 && tcsr.vSwizzleMBS[selector] == 0,
                  "iterator swizzle reset values")) {
            return false;
        }
    }
    return true;
}

bool check_strided_load()
{
    constexpr uint64_t stride = 96;
    std::vector<uint8_t> uram(DAYAN_V0_URAM_SIZE);
    std::array<uint32_t, 64> expected{};
    for(size_t channel = 0; channel < 8; ++channel) {
        for(size_t lane = 0; lane < 8; ++lane) {
            const size_t vector_lane = channel * 8 + lane;
            expected[vector_lane] = 0x10000000u + vector_lane;
            write_word(uram, INPUT_ADDR + channel * stride + lane * 4,
                       expected[vector_lane]);
        }
    }

    DAYAN::vec_tcsr_t tcsr{};
    tcsr.uramChannelStride[2] = stride;
    execute(uram, {
        {regular_load_raw(0, 2), INPUT_ADDR},
        {regular_store_raw(0, 0), OUTPUT_ADDR}
    }, tcsr);

    std::array<uint32_t, 64> output{};
    std::memcpy(output.data(), uram.data() + OUTPUT_ADDR, sizeof(output));
    return check(output == expected, "u2v selected channel stride and lane layout");
}

bool check_strided_store()
{
    constexpr uint64_t stride = 128;
    constexpr uint32_t sentinel = 0xdeadbeef;
    std::vector<uint8_t> uram(DAYAN_V0_URAM_SIZE);
    std::array<uint32_t, 64> input{};
    for(size_t lane = 0; lane < input.size(); ++lane) {
        input[lane] = 0x20000000u + lane;
    }
    std::memcpy(uram.data() + INPUT_ADDR, input.data(), sizeof(input));
    for(uint64_t offset = 0; offset < 8 * stride; offset += 4) {
        write_word(uram, OUTPUT_ADDR + offset, sentinel);
    }

    DAYAN::vec_tcsr_t tcsr{};
    tcsr.uramChannelStride[3] = stride;
    execute(uram, {
        {regular_load_raw(0, 0), INPUT_ADDR},
        {regular_store_raw(3, 0), OUTPUT_ADDR}
    }, tcsr);

    for(size_t channel = 0; channel < 8; ++channel) {
        for(size_t word = 0; word < stride / 4; ++word) {
            const uint32_t expected = word < 8
                ? input[channel * 8 + word] : sentinel;
            if(!check(read_word(uram, OUTPUT_ADDR + channel * stride + word * 4)
                          == expected,
                      "v2u channel blocks and gaps")) {
                return false;
            }
        }
    }
    return true;
}

// Reference the two test permutations directly, independently of swizzle.hpp.
uint64_t xor535(uint64_t addr) { return addr ^ ((addr >> 5) & 0xe0); }
uint64_t xor524(uint64_t addr) { return addr ^ ((addr >> 4) & 0x60); }

bool check_channel_sizes()
{
    constexpr uint64_t src = 0x7fc0; // straddles a 32 KiB boundary
    DAYAN::vec_tcsr_t tcsr{};
    tcsr.v[1].base = 0x440;
    tcsr.v[2].base = 0x220;
    tcsr.vSwizzleMBS[1] = 0x050305;
    tcsr.vSwizzleMBS[2] = 0x050204;
    for(unsigned size = 0; size < 4; ++size) {
        std::vector<uint8_t> uram(DAYAN_V0_URAM_SIZE);
        const unsigned cols = 8u << size;
        const unsigned rows = 64 / cols;
        const uint64_t dst = uram.size() - (rows - 1) * 384 - cols * 4;
        tcsr.uramChannelStride[1] = (size << 20) | (rows == 1 ? 0 : 512);
        tcsr.uramChannelStride[2] = (size << 20) | 384;
        for(unsigned i = 0; i < 64; ++i) {
            write_word(uram, xor535(src + i / cols * 512 + i % cols * 4), i + 1);
        }
        execute(uram, {
            {regular_load_raw(0, 1), src - tcsr.v[1].base},
            {regular_store_raw(2, 0), dst - tcsr.v[2].base}
        }, tcsr);
        for(unsigned i = 0; i < 64; ++i) {
            if(!check(read_word(uram, xor524(dst + i / cols * 384 + i % cols * 4)) == i + 1,
                      "channel shape, iterator addition and per-block swizzle")) {
                return false;
            }
        }
    }
    return true;
}

bool check_masked_accesses()
{
    std::vector<uint8_t> uram(DAYAN_V0_URAM_SIZE, 0xcc);
    constexpr uint64_t read_mask = 0xaaaaaaaaaaaaaaaaULL;
    constexpr uint64_t write_mask = 0x3333333333333333ULL;
    for(unsigned i = 0; i < 64; ++i) {
        write_word(uram, INPUT_ADDR + i * 4, 100 + i);
        write_word(uram, INPUT_ADDR + 256 + i * 4, 200 + i);
    }
    DAYAN::vec_tcsr_t tcsr{};
    // A masked load has no selector, even if v0 has a non-default layout.
    tcsr.v[0].base = 0x400;
    tcsr.uramChannelStride[0] = 128;
    tcsr.vSwizzleMBS[0] = 0x050204;
    tcsr.v[3].base = 0x400;
    tcsr.uramChannelStride[3] = (1 << 20) | 256;
    tcsr.vSwizzleMBS[3] = 0x050305;
    execute(uram, {
        {regular_load_raw(0, 2), INPUT_ADDR},
        {g2s_raw(0), read_mask},
        {masked_load_raw(0, 0, 0), INPUT_ADDR + 256},
        {g2s_raw(0), write_mask},
        {masked_store_raw(3, 0, 0), OUTPUT_ADDR}
    }, tcsr);
    for(unsigned i = 0; i < 64; ++i) {
        const uint64_t addr = OUTPUT_ADDR + 0x400 + i / 16 * 256 + i % 16 * 4;
        const uint32_t merged = ((read_mask >> i) & 1 ? 200 : 100) + i;
        const uint32_t expected = (write_mask >> i) & 1 ? merged : 0xcccccccc;
        if(!check(read_word(uram, xor535(addr)) == expected,
                  "contiguous masked load and selected masked store")) {
            return false;
        }
    }
    return true;
}

bool check_scalar_and_broadcast()
{
    std::vector<uint8_t> uram(DAYAN_V0_URAM_SIZE);
    DAYAN::vec_tcsr_t tcsr{};
    tcsr.s[1].base = 0xc08;
    tcsr.v[1].base = 0xc08;
    tcsr.sSwizzleMBS[1] = 0x050204;
    tcsr.vSwizzleMBS[1] = 0x050305;
    tcsr.uramChannelStride[1] = (2 << 20) | 512;
    const auto get = [](bool vector) {
        return (0b111110u << 26) | ((vector ? 3u : 2u) << 15) | (1u << 10) | CUSTOM_32_OPCODE;
    };
    const auto s2u = [](unsigned sel) { return regular_store_raw(sel, 0) | (2u << 12); };
    const auto input = xor535(INPUT_ADDR + tcsr.v[1].base);
    write_word(uram, input, 123);
    write_word(uram, input + 4, 456);
    execute(uram, {
        {get(false), 0}, {s2u(0), OUTPUT_ADDR},
        {get(true), 0}, {s2u(0), OUTPUT_ADDR + 8},
        {regular_load_raw(0, 1) | (6u << 12), INPUT_ADDR},
        {s2u(1), OUTPUT_ADDR},
        {regular_load_raw(0, 1) | (2u << 12), INPUT_ADDR + 4},
        {regular_store_raw(0, 0), OUTPUT_ADDR + 256}
    }, tcsr);
    const auto out = xor535(OUTPUT_ADDR + tcsr.v[1].base);
    for(unsigned i = 0; i < 64; ++i) {
        if(!check(read_word(uram, OUTPUT_ADDR + 256 + i * 4) == 456,
                  "broadcast retains the intra-block offset")) {
            return false;
        }
    }
    return check(read_word(uram, OUTPUT_ADDR) == xor524(tcsr.s[1].base) &&
                 read_word(uram, OUTPUT_ADDR + 8) == xor535(tcsr.v[1].base),
                 "gets/getv use independent swizzles") &&
           check(read_word(uram, out) == 123 && read_word(uram, out + 4) == 456,
                 "scalar URAM load and store use the selected vector iterator");
}

}

int main()
{
    if(!check_tcsr_layout_and_defaults() || !check_strided_load()
       || !check_strided_store() || !check_channel_sizes()
       || !check_masked_accesses() || !check_scalar_and_broadcast()) {
        return 1;
    }
    std::cout << "vec_channel_stride_test passed\n";
    return 0;
}
