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

#ifndef __LSU_H__
#define __LSU_H__

#include "exec_unit.hpp"
#include "mmu.hpp"
#include "thread_safe_queue.h"
#include "tensor_context.hpp"
#include "interrupt.hpp"
#include <cstddef>

namespace DAYAN {

// TODO: 适配大小端情况
struct lsu_tcsr_t {
    uint64_t block;
    uint64_t dim0;
    uint64_t dim1;
    uint64_t dim2;
    uint64_t inBlockStride;
    uint64_t inDim0Stride;
    uint64_t inDim1Stride;
    uint64_t inDim2Stride;
    uint64_t outBlockStride;
    uint64_t outDim0Stride;
    uint64_t outDim1Stride;
    uint64_t outDim2Stride;
    uint64_t blockTranspose;
    uint64_t blockPadding;
    union {
        uint64_t requestReadSize;
        uint64_t requestPadding; // Legacy name.
    };
    uint8_t  paddingValue[8];
    uint64_t uramWriteSwizzleMBS;
    uint64_t uramReadSwizzleMBS;
    uint64_t requestWriteSize;
    uint64_t tableSize;
    uint64_t tableStride;
    uint64_t pad[10];
    uint64_t checksum;
};
static_assert(sizeof(lsu_tcsr_t) == 32 * sizeof(uint64_t));
static_assert(offsetof(lsu_tcsr_t, requestWriteSize) == 18 * sizeof(uint64_t));
static_assert(offsetof(lsu_tcsr_t, tableSize) == 19 * sizeof(uint64_t));
static_assert(offsetof(lsu_tcsr_t, tableStride) == 20 * sizeof(uint64_t));

class lsu_t: exec_unit_t {
public:
    ulong issue(const dayan_pack_t* inst) override;
    lsu_t(exec_unit_t* parrent, uint8_t *uram, uint8_t *dram,
          uint8_t *const *cluster_urams = nullptr,
          size_t cluster_core_count = 0,
          tensor_context_t* context = nullptr,
          interrupt_controller_t* interrupts = nullptr,
          mmu_t* mmu = nullptr,
          size_t dram_size = 0,
          uint64_t dram_base = MMU_DRAM_BASE,
          uint8_t mmu_port = 0);
    ~lsu_t();
    void execute(void);  // 独占循环
    void stop() { inst_queue.stop(); }
    void enqueue_context(const dayan_pack_t& inst,
                         const tensor_context_snapshot_t& context);

protected:
    uint8_t* tensor_uram_address(uint64_t addr, uint64_t size) const;
    // 执行一条 DMA 指令，包括批量任务与地址表展开。
    void execute_dma(lsu_tcsr_t* tcsr, uint64_t src, uint64_t dst,
                     bool src_dram, bool dst_dram, bool gather, bool scatter);
    // 执行一个 DMA 子任务。
    bool execute_dma_once(lsu_tcsr_t* tcsr, uint64_t src, uint64_t dst, bool src_dram, bool dst_dram);
    bool check_uram_access(uint64_t address, size_t size,
                           interrupt_source_t range_source,
                           interrupt_source_t align_source,
                           size_t alignment = 32,
                           uint64_t swizzle = 0) const;
    // Translate a D-side DRAM address and validate that the resulting
    // physical range is representable by the shared DRAM image.  A faulting
    // translation still returns its redirect PA, matching ClusterMMU's
    // external fault semantics.  The address range must stay inside one
    // virtual page; copy_dram_data() splits page-straddling accesses.
    bool translate_dram_address(uint64_t address, mmu_access_type_t access,
                                size_t size, uint64_t* physical_address);
    // Copy between the D-side address space and a local staging buffer.
    // The range may straddle a page boundary; every page-granule segment is
    // translated independently, so non-contiguous physical pages and
    // per-page permission faults are modelled exactly.
    bool copy_dram_data(uint64_t address, uint8_t* buffer, size_t size,
                        mmu_access_type_t access);
    // 私有指令队列
    tensor_ingress_queue_t<128> inst_queue;
    // 私有 LSU buffer
    uint8_t* lsu_buffer;
    // 私有 TCSR
    lsu_tcsr_t tcsr[16];
    // TCSR 写入掩码
    const char tcsr_width[32] = {
        8, 24, 24, 24, 28, 28, 28, 28, 28, 28, 28, 28, 3, 8, 6, 64, 24, 24,
        6, 24, 28, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        20
    };
    // uram buffer
    uint8_t* uram;
    // dram
    uint8_t* dram;
    size_t dram_size;
    uint64_t dram_base;
    mmu_t* mmu;
    uint8_t mmu_port;
    // URAM windows exposed on the tensor/D-side address range.
    uint8_t *const *cluster_urams;
    size_t cluster_core_count;
    tensor_context_t* context;
    interrupt_controller_t* interrupts;
    tensor_context_snapshot_t active_context;
    // Generation-checked 4 KiB page translation cache for D-side DMA bursts.
    uint64_t xlate_cache_gen_ = 0;
    uint64_t xlate_cache_va_page_ = 0;
    uint64_t xlate_cache_pa_page_ = 0;
    mmu_access_type_t xlate_cache_access_ = mmu_access_type_t::read;
    bool xlate_cache_valid_ = false;
};

}

#endif
