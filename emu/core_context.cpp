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

#include "core_context.hpp"
#include "dayan_decoder.hpp"
#if DAYAN_PERF_SIM
#include "perf.hpp"
#endif

// Constructor: Initialize all core components
core_context_t::core_context_t(int id, int fdMsg, std::mutex& msgMutex,
                               uint8_t* dram, uint8_t* uram,
                               uint8_t *const *cluster_urams,
                               size_t cluster_core_count,
                               DAYAN::resource_cluster_t& resource_cluster,
                               size_t dram_size,
                               uint64_t dram_base)
    : core_context_t(id,
        [fdMsg, &msgMutex, id](const dayan_commit_t* pkg) {
            std::lock_guard lock(msgMutex);
            backend_instruction_commit(fdMsg, id, pkg);
        },
        [fdMsg, &msgMutex, id](bool level) {
            std::lock_guard lock(msgMutex);
            backend_interrupt_update(fdMsg, id, level);
        }, dram, uram, cluster_urams, cluster_core_count, resource_cluster,
        dram_size, dram_base) {}

core_context_t::core_context_t(int id, DAYAN::commit_call_back_f commit,
                               DAYAN::interrupt_controller_t::level_callback_t interrupt,
                               uint8_t* dram, uint8_t* uram, uint8_t *const *cluster_urams,
                               size_t cluster_core_count, DAYAN::resource_cluster_t& resource_cluster,
                               size_t dram_size, uint64_t dram_base)
    : core_id(id), uram(uram) {
    top = std::make_unique<DAYAN::exec_unit_t>();
    tensor_context = std::make_unique<DAYAN::tensor_context_t>();
    interrupts = std::make_unique<DAYAN::interrupt_controller_t>(std::move(interrupt));
    top->register_commit_callback(std::move(commit));

    // Create Scoreboard queue
    scoreboard = std::make_unique<
        DAYAN::MPMCQueue<DAYAN::scoreboard_entry_t, 32>>();
    top->register_scoreboard_callback([&sb = *scoreboard](const uint64_t entry) {
        sb.enqueue(DAYAN::scoreboard_entry_t{entry, 0});
    });
    resource_scheduler = std::make_unique<DAYAN::resource_scheduler_t>(
        resource_cluster, *scoreboard, interrupts.get(), id);
    top->register_resource_produce_callback(
        resource_scheduler.get(),
        &DAYAN::resource_scheduler_t::complete_produce);

    // Create one MMU/cache context per core.  The PTW reader observes the
    // shared DRAM image; reset defaults leave the full-range identity FixMap
    // enabled, preserving the pre-MMU Dayan-emu behaviour until software
    // programs the register image exposed by core_context_t::mmu.
    mmu = std::make_unique<DAYAN::mmu_t>(dram, dram_size, dram_base);

    // Create execution units (each core has its own URAM, but shares DRAM)
    lsu = std::make_unique<DAYAN::lsu_t>(top.get(), uram, dram,
                                        cluster_urams,
                                        cluster_core_count,
                                        tensor_context.get(), interrupts.get(),
                                        mmu.get(), dram_size, dram_base,
                                        static_cast<uint8_t>(4 + (id & 0x3)));
    mat = std::make_unique<DAYAN::mat_t>(top.get(), uram,
                                        tensor_context.get(), interrupts.get());
    vec = std::make_unique<DAYAN::vec_t>(top.get(), uram, 16,
                                        tensor_context.get(), interrupts.get());
    legacy = std::make_unique<DAYAN::rvt64_t>(top.get(), uram,
                                              tensor_context.get(), interrupts.get());

    // Register Scoreboard Issue callback
    top->register_issue_callback(
        [top_ptr = top.get(), &sb = *scoreboard, id,
         scheduler = resource_scheduler.get()](const dayan_pack_t* inst) {
        const uint32_t unit = (inst->inst >> 23) & 0x0f;
        const uint32_t address = (inst->inst >> 13) & 0x3ff;
        const bool is_sb = dayan::is_base(static_cast<uint32_t>(inst->inst)) &&
            unit == DAYAN_UNIT_BASE && address == DAYAN_UNIT_BASE;
        if(!is_sb) return 0ul;
        if(inst->inst & 0b1000000000000) {
            dayan_commit_t cmt_pack;
            cmt_pack.timestamp = inst->timestamp;
            cmt_pack.rd = (inst->inst >> 7) & 0x1f;
            auto p = sb.try_dequeue();
            if(p != std::nullopt) {
#if DAYAN_PERF_SIM
                DAYAN::perf::trace_token_read(id, p->trace_id, inst->timestamp);
#endif
                debugf("Scoreboard: empty:0 data:%lx!\n", p->token);
            }
            cmt_pack.data = p ? p->token : 0;
            top_ptr->commit(&cmt_pack);
            if(p) {
                scheduler->output_popped(*p);
            }
        } else {
            // sb.enqueue(entry);
            // DO NOTHING
            ;;
        }
        return 1ul;
    });

    // Start execution threads
#if DAYAN_PERF_SIM
    auto execute = [id](auto* unit) {
        DAYAN::perf::bind_worker(static_cast<unsigned>(id));
#else
    auto execute = [](auto* unit) {
#endif
        try {
            unit->execute();
        } catch (const DAYAN::queue_stopped_t&) {
        }
    };
    try {
        lsu_exec_thread = std::thread(execute, lsu.get());
        mat_exec_thread = std::thread(execute, mat.get());
        vec_exec_thread = std::thread(execute, vec.get());
        legacy_exec_thread = std::thread(execute, legacy.get());
    } catch (...) {
        stop();
        for (auto* thread : {&lsu_exec_thread, &mat_exec_thread, &vec_exec_thread, &legacy_exec_thread}) {
            if (thread->joinable()) thread->join();
        }
        throw;
    }
}

ulong core_context_t::issue_global(const dayan_pack_t* inst) {
    if(DAYAN::is_context_write(inst->inst)) {
        const uint16_t address = (inst->inst >> 13) & 0x3ff;
        if(!tensor_context->write(address, inst->rd)) {
            interrupts->raise(DAYAN::interrupt_source_t::resource_scheduler_error, address);
            return 1;
        }
        const auto context = tensor_context->snapshot();
        lsu->enqueue_context(*inst, context);
        mat->enqueue_context(*inst, context);
        vec->enqueue_context(*inst, context);
        legacy->enqueue_context(*inst, context);
        return 1;
    }

    if(DAYAN::is_context_read(inst->inst)) {
        const uint16_t address = (inst->inst >> 13) & 0x3ff;
        dayan_commit_t response{};
        response.rd = (inst->inst >> 7) & 0x1f;
        response.data = tensor_context->read(address);
        response.timestamp = inst->timestamp;
        top->commit(&response);
        return 1;
    }

    if(const auto address = DAYAN::interrupt_tcsr_offset(inst->inst)) {
        const bool read = ((inst->inst >> 12) & 1) != 0;
        if(read) {
            dayan_commit_t response{};
            response.rd = (inst->inst >> 7) & 0x1f;
            response.data = interrupts->read(*address);
            response.timestamp = inst->timestamp;
            top->commit(&response);
        } else {
            interrupts->write(*address, inst->rd);
        }
        return 1;
    }

    if(dayan::is_base(static_cast<uint32_t>(inst->inst)) &&
       ((inst->inst >> 23) & 0x0f) == DAYAN_UNIT_BASE) {
        const uint16_t address = (inst->inst >> 13) & 0x3ff;
        if(resource_scheduler->handles(address)) {
            const bool read = ((inst->inst >> 12) & 1) != 0;
            bool accepted = true;
            if(read) {
                dayan_commit_t response{};
                response.rd = (inst->inst >> 7) & 0x1f;
                response.data = resource_scheduler->read(address);
                response.timestamp = inst->timestamp;
                top->commit(&response);
            } else {
                uint64_t cause = 0;
#if DAYAN_PERF_SIM
                if(address >= DAYAN::RESOURCE_PRODUCE_BASE + DAYAN_UNIT_LSU &&
                   address <= DAYAN::RESOURCE_PRODUCE_BASE + DAYAN_UNIT_MACRO)
                    cause = DAYAN::perf::trace_resource_produce(
                        core_id, static_cast<uint8_t>(address - DAYAN::RESOURCE_PRODUCE_BASE));
#endif
                accepted = resource_scheduler->write(address, inst->rd,
                                                     tensor_context->snapshot(), cause);
            }
            const bool deferred_produce = accepted && !read &&
                address >= DAYAN::RESOURCE_PRODUCE_BASE &&
                address < DAYAN::RESOURCE_PRODUCE_BASE + 16;
            return deferred_produce ? 0 : 1;
        }
    }

    return 0;
}

void core_context_t::stop() {
    scoreboard->stop();
    lsu->stop();
    mat->stop();
    vec->stop();
    legacy->stop();
}

core_context_t::~core_context_t() {
    stop();
    if(lsu_exec_thread.joinable()) {
        lsu_exec_thread.join();
    }
    if(mat_exec_thread.joinable()) {
        mat_exec_thread.join();
    }
    if(vec_exec_thread.joinable()) {
        vec_exec_thread.join();
    }
    if(legacy_exec_thread.joinable()) {
        legacy_exec_thread.join();
    }
}

// Fetch one instruction for this core
void core_context_t::fetch_one(int fdInstReq, int fdInstRsp, std::mutex& fdInstMutex) {
    dayan_pack_t inst;
    int count;
    {
        std::lock_guard<std::mutex> lock(fdInstMutex);
        count = backend_instruction_fetch(fdInstReq, fdInstRsp, core_id, &inst);
    }
    if(count) {
        issue(inst);
    }
}

void core_context_t::issue(const dayan_pack_t& inst) {
    // A rejected Resource Produce must not complete an earlier request.
    ulong v = issue_global(&inst);
    if(v == 0) {
        v = top->issue(&inst);
    }
    if(v == 0) {
        interrupts->raise(DAYAN::interrupt_source_t::instruction_decode_error,
                          static_cast<uint32_t>(inst.inst));
    }
    if(v != 1) {
        debugf("Core %d: Warning: Inst %lx Issued %ld times.\n", core_id, inst.inst, v);
    }
}
