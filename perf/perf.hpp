#ifndef DAYAN_PERF_HPP
#define DAYAN_PERF_HPP

#include "hw/riscv/dayan-perf.h"
#include "npu_pcu.h"

#include <array>
#include <cstdint>
#include <deque>
#include <optional>
#include <vector>

namespace DAYAN::perf {

enum class unit_t { basic, lsu, mat, vec, macro, unknown };

enum class count_at { progress, begin, end, elapsed };

struct delta_t {
    uint16_t event;
    uint64_t value;
    count_at when = count_at::progress;
};

struct block_t {
    uint32_t cycles = 1;
    uint32_t uram_n = 0;
    std::vector<delta_t> deltas;
    uint32_t dram_read_bw_x100 = 0;
    uint32_t dram_write_bw_x100 = 0;
};

struct memory_config_t {
    uint32_t uram_bw_n = 16;
    uint32_t dram_read_bw_x100 = 4250;
    uint32_t dram_write_bw_x100 = 6400;
    uint32_t dram_read_latency = 367;
    uint32_t dram_write_latency = 207;
    uint32_t dram_read_tail_latency = 0;
    uint32_t dram_write_tail_latency = 0;
    uint32_t dram_linear_read_bw_x100 = 0;
    std::optional<uint32_t> dram_strided_read_latency = std::nullopt;
};

struct command_t {
    unit_t unit = unit_t::unknown;
    std::vector<block_t> blocks;
    // Startup, main work, and tail each run in FIFO order on their own stage.
    uint32_t startup_cycles = 0;
    uint32_t tail_cycles = 0;
};

class pcu_t {
public:
    explicit pcu_t(unsigned cores);
    void add(unsigned hart, uint16_t event, uint64_t delta);
    void latch(uint64_t cycle);
    bool read(uint64_t offset, unsigned size, uint64_t& value) const;
    bool valid_access(uint64_t offset, unsigned size) const;
    bool requests_snapshot(uint64_t offset, uint64_t value) const;

private:
    static constexpr unsigned slots_per_core = DAYAN_PERF_PCU_CORE_STRIDE / sizeof(uint64_t);
    static constexpr unsigned cycle_slot = 1022;
    using counters_t = std::array<uint64_t, slots_per_core>;
    unsigned cores_;
    std::array<counters_t, NPU_PCU_MAX_CORES> live_{};
    std::array<counters_t, NPU_PCU_MAX_CORES> held_{};
};

/* The caller serializes submit, advance, and MMIO requests. */
class scheduler_t {
public:
    scheduler_t(unsigned cores, uint32_t uram_bw_n);
    scheduler_t(unsigned cores, const memory_config_t& memory, uint32_t clock_lead = 0,
                bool trace_completions = false);
    uint64_t submit(unsigned hart, uint64_t cycle, command_t command);
    void advance(uint64_t cycle);
    void finish(unsigned hart, unit_t unit, uint64_t target);
    uint64_t now() const { return now_; }
    uint64_t completed(unsigned hart, unit_t unit) const;
    void track_completion(unsigned hart, unit_t unit, uint64_t target);
    void acknowledge(unsigned hart, unit_t unit);
    uint64_t clock_limit() const;
    std::optional<uint64_t> completion_cycle(unsigned hart, unit_t unit, uint64_t target) const;
    pcu_t& pcu() { return pcu_; }

private:
    static constexpr uint64_t scale = UINT64_C(1) << 32;
    static constexpr unsigned units = static_cast<unsigned>(unit_t::unknown);
    struct queued_block_t {
        block_t budget;
        uint64_t ready_at;
        uint32_t tail_cycles;
    };
    struct retirement_t {
        uint64_t cycle;
        uint64_t target;
    };
    struct lane_t {
        std::deque<queued_block_t> queue;
        std::deque<retirement_t> retiring;
        uint64_t startup_available_at = 0;
        uint64_t progress = 0;
        uint64_t remainder = 0;
        uint64_t divisor = 1;
        uint64_t numerator = scale;
        uint64_t completed = 0;
        uint64_t executed = 0;
        std::deque<uint64_t> functional_targets;
        std::deque<uint64_t> unacknowledged_cycles;
        std::vector<std::pair<uint64_t, uint64_t>> completion_cycles;
    };

    void advance_until(uint64_t cycle, const lane_t* target, uint64_t completed);
    void start(unsigned hart, const block_t& block);
    void advance_lane(unsigned hart, lane_t& lane, uint64_t span);
    void mark_ready(lane_t& lane, uint64_t cycle);
    std::vector<std::array<lane_t, units>> lanes_;
    pcu_t pcu_;
    std::array<uint32_t, 3> capacities_;
    uint32_t clock_lead_;
    bool trace_completions_;
    uint64_t now_ = 0;
};

bool start(unsigned cores);
void stop();
void bind_worker(unsigned hart);
bool await_work(unit_t unit);
void acknowledge_work(unit_t unit);
void cancel_waits();
uint64_t trace_resource_produce(unsigned hart, uint8_t unit);
void trace_token_enqueue(unsigned hart, uint64_t id, uint64_t token, uint64_t cause);
void trace_token_read(unsigned hart, uint64_t id, uint64_t request_cycle);

class work_completion_t {
public:
    explicit work_completion_t(unit_t unit) : unit_(unit) {}
    ~work_completion_t() { acknowledge_work(unit_); }
    work_completion_t(const work_completion_t&) = delete;
    work_completion_t& operator=(const work_completion_t&) = delete;

private:
    unit_t unit_;
};

} // namespace DAYAN::perf

#endif
