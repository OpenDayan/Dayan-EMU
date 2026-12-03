// SPDX-License-Identifier: MulanPSL-2.0
#include "core_context.hpp"
#include "hw/riscv/dayan-embedded.h"

#if DAYAN_PERF_SIM
#include "perf.hpp"
#endif

#include <memory>
#include <vector>

namespace {
struct tensor_threads {
    DAYAN::resource_cluster_t resources;
    std::vector<std::unique_ptr<core_context_t>> cores;
    std::vector<std::thread> dispatchers;

    ~tensor_threads() {
        for (auto& core : cores) core->stop();
        for (auto& dispatcher : dispatchers) dispatcher.join();
    }
};

std::unique_ptr<tensor_threads> tensor;
}

extern "C" bool dayan_tensor_start(const dayan_embedded_memory* memory,
                                   const dayan_tensor_callbacks* callbacks)
{
    try {
        // Prepare the execution units before spawning threads that wait on QEMU.
        auto instance = std::make_unique<tensor_threads>();
        for (unsigned i = 0; i < memory->cores; ++i) {
            instance->cores.push_back(std::make_unique<core_context_t>(
                i, [i, commit = callbacks->commit](const dayan_commit_t* result) {
                    commit(i, result);
                },
                [i, interrupt = callbacks->interrupt](bool level) {
                    interrupt(i, level);
                },
                memory->dram, memory->uram[i], memory->uram, memory->cores,
                instance->resources, memory->dram_size));
        }
#if DAYAN_PERF_SIM
        if (!DAYAN::perf::start(memory->cores)) return false;
#endif
        tensor = std::move(instance);
        for (auto& core : tensor->cores) {
            tensor->dispatchers.emplace_back([unit = core.get(), wait = callbacks->wait_instruction] {
                try {
                    dayan_pack_t packet;
                    while (wait(unit->core_id, &packet)) unit->issue(packet);
                } catch (const DAYAN::queue_stopped_t&) {
                }
            });
        }
        return true;
    } catch (const std::exception& error) {
        fprintf(stderr, "Dayan tensor startup failed: %s\n", error.what());
        // The caller closes the QEMU queues before destroying any dispatchers.
        return false;
    }
}

extern "C" void dayan_tensor_stop(void)
{
#if DAYAN_PERF_SIM
    DAYAN::perf::cancel_waits();
#endif
    tensor.reset();
#if DAYAN_PERF_SIM
    DAYAN::perf::stop();
#endif
}

extern "C" bool dayan_tensor_clear_resources(uint32_t mask)
{
    return tensor && tensor->resources.clear(mask);
}

extern "C" void dayan_tensor_mmu_write(uint16_t offset, uint32_t value)
{
    if (!tensor) return;
    for (auto& core : tensor->cores) core->mmu->write_register(offset, value);
}

extern "C" void dayan_tensor_mmu_flush(bool selective, uint8_t asid)
{
    if (!tensor) return;
    for (auto& core : tensor->cores) core->mmu->flush(selective, asid);
}
