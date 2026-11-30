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

#pragma once

#include "tensor_context.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string_view>

namespace DAYAN {

enum class interrupt_source_t : uint16_t {
    neomat_uram_a_read_range = 0,
    neomat_uram_a_read_align = 1,
    neomat_uram_b_read_range = 2,
    neomat_uram_b_read_align = 3,
    neomat_uram_scale_read_range = 4,
    neomat_uram_scale_read_align = 5,
    neomat_uram_c_read_range = 6,
    neomat_uram_c_read_align = 7,
    neomat_uram_c_write_range = 8,
    neomat_uram_c_write_align = 9,
    neomat_tcsr_access_error = 10,
    neomat_decode_error = 11,
    neodma_tcsr_access_error = 12,
    neodma_uram_table_range = 13,
    neodma_uram_table_align = 14,
    neodma_uram_read_range = 15,
    neodma_uram_read_align = 16,
    neodma_uram_write_range = 17,
    neodma_uram_write_align = 18,
    neodma_decode_error = 19,
    flexvec_decode_error = 20,
    flexvec_uram_group_0_range = 21,
    flexvec_uram_group_0_align = 22,
    flexvec_uram_group_1_range = 23,
    flexvec_uram_group_1_align = 24,
    neovec_uram_lda_range = 25,
    neovec_uram_lda_align = 26,
    neovec_uram_ldb_range = 27,
    neovec_uram_ldb_align = 28,
    neovec_uram_store_range = 29,
    neovec_uram_store_align = 30,
    neovec_tcsr_access_error = 31,
    neovec_decode_error = 32,
    instruction_decode_error = 33,
    neomat_datatype_error = 34,
    // 对齐默认 Dayan 顶层的源表；裁剪执行单元的 RTL 使用其生成的 interrupts.csv。
    resource_scheduler_error = 38,
};

constexpr uint8_t INTERRUPT_TCSR_UNIT = 5;
constexpr uint16_t INTERRUPT_TCSR_BASE = 0x100;
constexpr uint16_t INTERRUPT_TCSR_COUNT = 34;
constexpr size_t INTERRUPT_RECORD_COUNT = 16;

std::string_view interrupt_source_name(interrupt_source_t source);

class interrupt_controller_t {
public:
    using level_callback_t = std::function<void(bool)>;

    explicit interrupt_controller_t(level_callback_t callback = {});

    void set_level_callback(level_callback_t callback);
    void raise(interrupt_source_t source, uint32_t info);
    uint64_t read(uint16_t address) const;
    void write(uint16_t address, uint64_t value);
    bool pending() const;
    uint64_t count() const;

private:
    static uint64_t make_record(interrupt_source_t source, uint32_t info);

    mutable std::mutex mutex_;
    mutable std::mutex callback_mutex_;
    std::array<uint64_t, INTERRUPT_RECORD_COUNT> first_{};
    std::array<uint64_t, INTERRUPT_RECORD_COUNT> recent_{};
    uint8_t first_count_ = 0;
    uint8_t recent_count_ = 0;
    uint8_t recent_write_ptr_ = 0;
    bool pending_ = false;
    uint64_t interrupt_count_ = 0;
    level_callback_t level_callback_;
};

inline std::optional<uint16_t> interrupt_tcsr_offset(uint64_t inst)
{
    if((inst & 0x7f) != 0x0b || ((inst >> 27) & 0x1f) != 0) {
        return std::nullopt;
    }
    const uint8_t unit = (inst >> 23) & 0x0f;
    const uint16_t address = (inst >> 13) & 0x3ff;
    if(unit == 0 && address >= INTERRUPT_TCSR_BASE &&
       address < INTERRUPT_TCSR_BASE + INTERRUPT_TCSR_COUNT) {
        return address - INTERRUPT_TCSR_BASE;
    }
    // Older binaries used a dedicated unit with zero-based addresses.
    if(unit == INTERRUPT_TCSR_UNIT) {
        return address;
    }
    return std::nullopt;
}

} // namespace DAYAN
