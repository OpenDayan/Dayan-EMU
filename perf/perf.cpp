#include "perf.hpp"
#include "model/legacy.hpp"
#include "dayan_decoder.hpp"
#include "rvt64.hpp"

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <condition_variable>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>

namespace DAYAN::perf {
namespace {

using wide_t = unsigned __int128;

uint64_t event_progress(uint64_t total, uint64_t done, uint64_t duration) {
    return wide_t{total} * done / duration;
}

uint64_t time_to_finish(uint64_t remaining, uint64_t divisor, uint64_t remainder,
                        uint64_t numerator) {
    const wide_t amount = wide_t{remaining} * divisor - remainder;
    const wide_t cycles = (amount + numerator - 1) / numerator;
    return std::min<wide_t>(cycles, UINT64_MAX);
}

std::array<uint32_t, 3> bandwidth(const block_t& block) {
    return {block.uram_n, block.dram_read_bw_x100, block.dram_write_bw_x100};
}

uint64_t after_delay(uint64_t cycle, uint32_t delay) {
    return cycle + std::min<uint64_t>(delay, UINT64_MAX - cycle);
}

} // namespace

scheduler_t::scheduler_t(unsigned cores, uint32_t uram_bw_n)
    : scheduler_t(cores, memory_config_t{.uram_bw_n = uram_bw_n}) {}

scheduler_t::scheduler_t(unsigned cores, const memory_config_t& memory)
    : lanes_(cores), pcu_(cores),
      capacities_{memory.uram_bw_n, memory.dram_read_bw_x100, memory.dram_write_bw_x100} {
    if (std::ranges::find(capacities_, 0) != capacities_.end())
        throw std::invalid_argument("memory bandwidth must be positive");
}

void scheduler_t::start(unsigned hart, const block_t& block) {
    for (const auto& delta : block.deltas)
        if (delta.when == count_at::begin)
            pcu_.add(hart, delta.event, delta.value);
}

uint64_t scheduler_t::submit(unsigned hart, uint64_t cycle, command_t command) {
    if (cycle < now_ || hart >= lanes_.size())
        throw std::invalid_argument("out-of-order perf command");
    advance(cycle);
    if (command.unit >= unit_t::unknown || command.blocks.empty())
        return 0;
    auto& lane = lanes_[hart][static_cast<unsigned>(command.unit)];
    const bool idle = lane.queue.empty();
    for (const auto& block : command.blocks)
        if (block.cycles == 0)
            throw std::invalid_argument("perf budget blocks require at least one cycle");
    const auto ready_at = after_delay(cycle, command.startup_cycles);
    for (auto& block : command.blocks) {
        const auto tail = &block == &command.blocks.back() ? command.tail_cycles : 0;
        lane.queue.push_back({std::move(block), ready_at, tail});
    }
    if (idle && ready_at == cycle)
        start(hart, lane.queue.front().budget);
    return lane.executed + lane.queue.size();
}

void scheduler_t::advance_lane(unsigned hart, lane_t& lane, uint64_t span) {
    const auto& queued = lane.queue.front();
    const auto& block = queued.budget;
    const uint64_t duration = uint64_t{block.cycles} * scale;
    const wide_t service = wide_t{span} * lane.numerator + lane.remainder;
    const uint64_t before = lane.progress;
    lane.progress += std::min<wide_t>(service / lane.divisor, duration - lane.progress);
    lane.remainder = service % lane.divisor;

    const bool done = lane.progress == duration;
    for (const auto& delta : block.deltas) {
        if (delta.when == count_at::progress)
            pcu_.add(hart, delta.event,
                     event_progress(delta.value, lane.progress, duration) -
                     event_progress(delta.value, before, duration));
        else if (delta.when == count_at::elapsed)
            pcu_.add(hart, delta.event, delta.value * span);
        else if (done && delta.when == count_at::end)
            pcu_.add(hart, delta.event, delta.value);
    }
    if (done) {
        const auto end = now_ + span;
        auto retire_at = after_delay(end, queued.tail_cycles);
        // Keep completion ordered while the next command starts its main work.
        if (!lane.retiring.empty())
            retire_at = std::max(retire_at, lane.retiring.back().cycle);
        ++lane.executed;
        if (retire_at == end)
            lane.completed = lane.executed;
        else if (!lane.retiring.empty() && retire_at == lane.retiring.back().cycle)
            lane.retiring.back().target = lane.executed;
        else
            lane.retiring.push_back({retire_at, lane.executed});

        lane.queue.pop_front();
        lane.progress = 0;
        lane.remainder = 0;
        if (!lane.queue.empty() && lane.queue.front().ready_at <= end)
            start(hart, lane.queue.front().budget);
    }
}

void scheduler_t::advance(uint64_t cycle) {
    advance_until(cycle, nullptr, 0);
}

void scheduler_t::finish(unsigned hart, unit_t unit, uint64_t target) {
    const auto& lane = lanes_.at(hart).at(static_cast<unsigned>(unit));
    if (target > lane.executed + lane.queue.size())
        throw std::invalid_argument("unknown perf completion target");
    advance_until(UINT64_MAX, &lane, target);
}

void scheduler_t::advance_until(uint64_t cycle, const lane_t* target, uint64_t completed) {
    while (now_ < cycle && (!target || target->completed < completed)) {
        std::array<uint64_t, 3> demand{};
        uint64_t span = cycle - now_;
        for (const auto& core : lanes_) {
            for (const auto& lane : core) {
                if (!lane.retiring.empty())
                    span = std::min(span, lane.retiring.front().cycle - now_);
                if (lane.queue.empty()) continue;
                const auto& queued = lane.queue.front();
                if (queued.ready_at > now_) {
                    span = std::min(span, queued.ready_at - now_);
                    continue;
                }
                const auto requested = bandwidth(queued.budget);
                for (size_t i = 0; i < demand.size(); ++i)
                    demand[i] += requested[i];
            }
        }

        for (auto& core : lanes_) {
            for (auto& lane : core) {
                if (lane.queue.empty() || lane.queue.front().ready_at > now_) continue;
                const auto& block = lane.queue.front().budget;
                const auto requested = bandwidth(block);
                uint64_t numerator = 1;
                uint64_t divisor = 1;
                for (size_t i = 0; i < demand.size(); ++i) {
                    if (requested[i] &&
                        wide_t{capacities_[i]} * divisor < wide_t{numerator} * demand[i]) {
                        numerator = capacities_[i];
                        divisor = demand[i];
                    }
                }
                if (lane.divisor != divisor) {
                    lane.remainder = wide_t{lane.remainder} * divisor / lane.divisor;
                    lane.divisor = divisor;
                }
                lane.numerator = numerator * scale;
                const uint64_t remaining = uint64_t{block.cycles} * scale - lane.progress;
                span = std::min(span, time_to_finish(remaining, lane.divisor, lane.remainder,
                                                    lane.numerator));
            }
        }
        const auto end = now_ + span;
        for (unsigned hart = 0; hart < lanes_.size(); ++hart) {
            for (auto& lane : lanes_[hart]) {
                if (!lane.queue.empty()) {
                    const auto ready_at = lane.queue.front().ready_at;
                    if (ready_at <= now_)
                        advance_lane(hart, lane, span);
                    else if (ready_at == end)
                        start(hart, lane.queue.front().budget);
                }
                while (!lane.retiring.empty() && lane.retiring.front().cycle <= end) {
                    lane.completed = std::max(lane.completed, lane.retiring.front().target);
                    lane.retiring.pop_front();
                }
            }
        }
        now_ = end;
    }
}

uint64_t scheduler_t::completed(unsigned hart, unit_t unit) const {
    return lanes_.at(hart).at(static_cast<unsigned>(unit)).completed;
}

namespace {

struct config_t {
    uint32_t cpi_x1000 = 1000;
    memory_config_t memory;
    pipeline_config_t pipeline;
    std::map<std::string, std::string, std::less<>> legacy;
    std::optional<mat_geometry_t> geometry;
};

config_t config;
std::mutex mutex;
std::condition_variable work_ready;
thread_local std::optional<unsigned> worker_hart;

uint64_t parse_u64(std::string_view value) {
    if (value.empty())
        throw std::invalid_argument("expected a decimal unsigned integer");
    uint64_t result = 0;
    const auto end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data(), end, result);
    if (parsed.ec != std::errc{} || parsed.ptr != end)
        throw std::invalid_argument("expected a decimal unsigned integer");
    return result;
}

uint32_t parse_u32(std::string_view value, bool allow_zero = false) {
    const auto number = parse_u64(value);
    if ((!number && !allow_zero) || number > UINT32_MAX)
        throw std::invalid_argument(allow_zero ? "expected a 32-bit unsigned integer"
                                              : "expected a positive 32-bit integer");
    return number;
}

// Profile v1 only uses objects, unsigned integers and boolean switches.
class profile_json_t {
public:
    explicit profile_json_t(std::string_view input) : input_(input) {}

    template<typename ReadMember>
    void object(ReadMember read_member) {
        expect('{');
        if (consume('}')) return;
        std::set<std::string> keys;
        do {
            auto key = read_key();
            if (!keys.insert(key).second)
                throw std::invalid_argument("duplicate key " + key);
            expect(':');
            try {
                read_member(key);
            } catch (const std::invalid_argument& error) {
                throw std::invalid_argument(key + ": " + error.what());
            }
        } while (consume(','));
        expect('}');
    }

    std::string_view scalar() {
        skip_space();
        const auto value = input_.substr(0, input_.find_first_of(" \t\r\n,}"));
        input_.remove_prefix(value.size());
        if (value.size() > 1 && value.front() == '0')
            throw std::invalid_argument("JSON integers cannot have leading zeroes");
        return value;
    }

    void finish() {
        skip_space();
        if (!input_.empty()) throw std::invalid_argument("unexpected data after JSON object");
    }

private:
    void skip_space() {
        const auto first = input_.find_first_not_of(" \t\r\n");
        input_.remove_prefix(first == input_.npos ? input_.size() : first);
    }

    bool consume(char token) {
        skip_space();
        if (input_.empty() || input_.front() != token) return false;
        input_.remove_prefix(1);
        return true;
    }

    void expect(char token) {
        if (!consume(token))
            throw std::invalid_argument(std::string("expected '") + token + "'");
    }

    std::string read_key() {
        expect('"');
        std::string key;
        while (!input_.empty()) {
            const char ch = input_.front();
            input_.remove_prefix(1);
            if (ch == '"') return key;
            if (ch == '\\') {
                // Valid profile keys are ASCII identifiers, including their \uXXXX spellings.
                if (input_.size() < 5 || input_.front() != 'u')
                    throw std::invalid_argument("invalid key escape");
                const char* first = input_.data() + 1;
                unsigned decoded = 0;
                const auto result = std::from_chars(first, first + 4, decoded, 16);
                if (result.ec != std::errc{} || result.ptr != first + 4 ||
                    decoded < 0x20 || decoded >= 0x7f)
                    throw std::invalid_argument("invalid key escape");
                key += static_cast<char>(decoded);
                input_.remove_prefix(5);
            } else {
                if (static_cast<unsigned char>(ch) < 0x20)
                    throw std::invalid_argument("invalid key character");
                key += ch;
            }
        }
        throw std::invalid_argument("unterminated key");
    }

    std::string_view input_;
};

bool is_legacy_key(std::string_view key) {
    static constexpr std::string_view keys[] = {
        "RVT_PERF_BAR_KEEPS_MACRO_CHAIN",
        "RVT_PERF_IDLE_SPIN_FILTER",
        "RVT_PERF_KERNEL_LAUNCH_CYCLES",
        "RVT_PERF_KERNEL_LAUNCH_V2",
        "RVT_PERF_LSU_ALT_FACTOR",
        "RVT_PERF_LSU_ALT_PENALTY_X100",
        "RVT_PERF_LSU_BASE_LATENCY",
        "RVT_PERF_LSU_BASE_ONCE",
        "RVT_PERF_LSU_BLOCK_BW_X100",
        "RVT_PERF_LSU_CHAIN_BW",
        "RVT_PERF_LSU_CHAIN_CHUNKS",
        "RVT_PERF_LSU_CHAIN_FACTOR",
        "RVT_PERF_LSU_CONT_D2U_BW_X100",
        "RVT_PERF_LSU_CONT_DRAM",
        "RVT_PERF_LSU_CONT_MIN_CHUNKS",
        "RVT_PERF_LSU_CONT_PER_CHUNK",
        "RVT_PERF_LSU_CONT_U2D_BW_X100",
        "RVT_PERF_LSU_D2D_BASE",
        "RVT_PERF_LSU_D2D_PER_CHUNK",
        "RVT_PERF_LSU_D2U_BW_X100",
        "RVT_PERF_LSU_D2U_STARTUP",
        "RVT_PERF_LSU_DESC_COST",
        "RVT_PERF_LSU_DMA_MODEL",
        "RVT_PERF_LSU_DRAM_PER_CHUNK",
        "RVT_PERF_LSU_LAUNCH_OVERHEAD",
        "RVT_PERF_LSU_TRANSPOSE_PER_CHUNK",
        "RVT_PERF_LSU_U2D_BW_X100",
        "RVT_PERF_LSU_U2D_STARTUP",
        "RVT_PERF_MACRO_BIG_ELEMS",
        "RVT_PERF_MACRO_BIG_FIXED",
        "RVT_PERF_MACRO_BIG_LANES",
        "RVT_PERF_MACRO_BIG_TRACE",
        "RVT_PERF_MACRO_BROADCAST_LATENCY",
        "RVT_PERF_MACRO_CHAIN_MARGIN",
        "RVT_PERF_MACRO_CONVERT_BASE_LATENCY",
        "RVT_PERF_MACRO_CONVERT_PER_ELEM",
        "RVT_PERF_MACRO_DEP_BASE",
        "RVT_PERF_MACRO_DEP_PER_ELEM",
        "RVT_PERF_MACRO_ELEMS_PER_CYCLE",
        "RVT_PERF_MACRO_ELEMWISE_BASE_LATENCY",
        "RVT_PERF_MACRO_ELEMWISE_PER_ELEM",
        "RVT_PERF_MACRO_MAXMIN_LATENCY",
        "RVT_PERF_MACRO_REDUCE_BASE_LATENCY",
        "RVT_PERF_MACRO_REDUCE_ELEMS_PER_CYCLE",
        "RVT_PERF_MACRO_REDUCE_INDEX_LATENCY",
        "RVT_PERF_MACRO_SFU_BASE_LATENCY",
        "RVT_PERF_MACRO_SFU_ELEMS_PER_CYCLE",
        "RVT_PERF_MACRO_SFU_EXP2_LATENCY",
        "RVT_PERF_MACRO_SFU_PER_ELEM",
        "RVT_PERF_MACRO_SFU_RECIP_LATENCY",
        "RVT_PERF_MACRO_SMALL_ISSUE",
        "RVT_PERF_MACRO_SMALL_PER_ELEM_X10",
        "RVT_PERF_MACRO_TRUE_BASE",
        "RVT_PERF_MACRO_TRUE_COST",
        "RVT_PERF_MACRO_TRUE_PER_ELEM",
        "RVT_PERF_MAT_BASE_LATENCY",
        "RVT_PERF_MAT_MACS_PER_CYCLE",
        "RVT_PERF_MAT_MODEL",
        "RVT_PERF_MAT_TILE_M",
        "RVT_PERF_MAT_TILE_N",
        "RVT_PERF_MAT_V2_BASE",
        "RVT_PERF_MAT_V2_COHORT_OVERHEAD",
        "RVT_PERF_MAT_V2_PHASE_X100",
        "RVT_PERF_SCOREBOARD_LATENCY",
        "RVT_PERF_SYNC_BREAK_CHAIN",
        "RVT_PERF_TCSR_READ_LATENCY",
        "RVT_PERF_TCSR_WRITE_LATENCY",
        "RVT_PERF_VEC_BASE_LATENCY",
        "RVT_PERF_VEC_EXP2_LATENCY",
        "RVT_PERF_VEC_FIXED_BASE",
        "RVT_PERF_VEC_INT_LATENCY",
        "RVT_PERF_VEC_LANE_ITER_LATENCY",
        "RVT_PERF_VEC_MODEL",
        "RVT_PERF_VEC_MOVE_LATENCY",
        "RVT_PERF_VEC_SFU_LATENCY",
        "RVT_PERF_VEC_V2_FIXED_BASE",
    };
    return std::find(std::begin(keys), std::end(keys), key) != std::end(keys);
}

void read_scheduler(profile_json_t& json, config_t& config) {
    auto& memory = config.memory;
    auto& pipeline = config.pipeline;
    struct setting_t {
        std::string_view key;
        uint32_t& value;
        bool allow_zero = true;
    };
    const setting_t settings[] = {
        {"cpi_x1000", config.cpi_x1000, false},
        {"uram_bw_n", memory.uram_bw_n, false},
        {"dram_read_bw_x100", memory.dram_read_bw_x100, false},
        {"dram_write_bw_x100", memory.dram_write_bw_x100, false},
        {"dram_read_latency", memory.dram_read_latency},
        {"dram_write_latency", memory.dram_write_latency},
        {"dram_read_tail_latency", memory.dram_read_tail_latency},
        {"dram_write_tail_latency", memory.dram_write_tail_latency},
        {"dram_linear_read_bw_x100", memory.dram_linear_read_bw_x100},
        {"lsu_uram_startup_latency", pipeline.lsu_uram_startup_latency},
        {"lsu_uram_tail_latency", pipeline.lsu_uram_tail_latency},
        {"mat_tail_latency", pipeline.mat_tail_latency},
        {"vec_startup_latency", pipeline.vec_startup_latency},
        {"vec_tail_latency", pipeline.vec_tail_latency},
        {"vec_cpi_x1000", pipeline.vec_cpi_x1000},
    };
    json.object([&](std::string_view key) {
        if (key == "dram_strided_read_latency") {
            memory.dram_strided_read_latency = parse_u32(json.scalar(), true);
            return;
        }
        if (key == "mat_startup_latency") {
            pipeline.mat_startup_latency = parse_u32(json.scalar(), true);
            return;
        }
        const auto field = std::ranges::find(settings, key, &setting_t::key);
        if (field == std::end(settings)) throw std::invalid_argument("unknown key");
        field->value = parse_u32(json.scalar(), field->allow_zero);
    });
}

mat_geometry_t read_mat_geometry(profile_json_t& json) {
    using field_t = std::pair<std::string_view, uint32_t mat_geometry_t::*>;
    static constexpr field_t fields[] = {
        {"tile_m", &mat_geometry_t::tile_m},
        {"tile_n", &mat_geometry_t::tile_n},
        {"tile_k_16bit", &mat_geometry_t::tile_k_16bit},
        {"tile_k_8bit", &mat_geometry_t::tile_k_8bit},
        {"tile_k_4bit", &mat_geometry_t::tile_k_4bit},
        {"cohort_tiles_m", &mat_geometry_t::cohort_tiles_m},
        {"cohort_tiles_n", &mat_geometry_t::cohort_tiles_n},
        {"phase_reference_m", &mat_geometry_t::phase_reference_m},
        {"phase_reference_n", &mat_geometry_t::phase_reference_n},
    };
    std::array<bool, std::size(fields)> seen{};
    mat_geometry_t geometry;
    json.object([&](std::string_view key) {
        const auto field = std::ranges::find(fields, key, &field_t::first);
        if (field == std::end(fields)) throw std::invalid_argument("unknown key");
        const auto number = parse_u64(json.scalar());
        if (number == 0 || number > UINT16_MAX)
            throw std::invalid_argument("expected an integer in [1, 65535]");
        geometry.*(field->second) = number;
        seen[field - std::begin(fields)] = true;
    });
    for (std::size_t i = 0; i < seen.size(); ++i)
        if (!seen[i]) throw std::invalid_argument("missing key " + std::string(fields[i].first));
    geometry.reference_tiles();
    return geometry;
}

void read_legacy(profile_json_t& json, config_t& config) {
    static constexpr std::string_view switches[] = {
        "RVT_PERF_BAR_KEEPS_MACRO_CHAIN", "RVT_PERF_IDLE_SPIN_FILTER",
        "RVT_PERF_KERNEL_LAUNCH_V2", "RVT_PERF_MACRO_TRUE_COST",
    };
    json.object([&](std::string_view key) {
        if (!is_legacy_key(key)) throw std::invalid_argument("unknown key");
        const auto value = json.scalar();
        if (std::ranges::find(switches, key) == std::end(switches) ||
            (value != "true" && value != "false"))
            parse_u64(value);
        config.legacy.emplace(key, value);
    });
}

void read_profile(std::string_view text, config_t& config) {
    profile_json_t json(text);
    bool version_present = false;
    json.object([&](std::string_view key) {
        if (key == "schema_version") {
            if (parse_u64(json.scalar()) != 1)
                throw std::invalid_argument("unsupported version, expected 1");
            version_present = true;
        } else if (key == "scheduler") {
            read_scheduler(json, config);
        } else if (key == "mat") {
            config.geometry = read_mat_geometry(json);
        } else if (key == "legacy") {
            read_legacy(json, config);
        } else {
            throw std::invalid_argument("unknown key");
        }
    });
    if (!version_present) throw std::invalid_argument("missing schema_version");
    json.finish();
}

config_t load_config() {
    config_t result;
    if (const char* path = std::getenv("RVT_PERF_PROFILE"); path && *path) {
        std::ifstream file(path, std::ios::binary);
        if (!file)
            throw std::runtime_error(std::string("cannot open profile ") + path);
        try {
            const std::string text((std::istreambuf_iterator<char>(file)),
                                   std::istreambuf_iterator<char>());
            read_profile(text, result);
        } catch (const std::exception& error) {
            throw std::runtime_error(std::string(path) + ": " + error.what());
        }
    }
    if (const char* value = std::getenv("RVT_PERF_CPI_X1000"))
        result.cpi_x1000 = parse_u32(value);
    if (const char* value = std::getenv("RVT_PERF_URAM_BW_N"))
        result.memory.uram_bw_n = parse_u32(value);
    return result;
}

mat_geometry_t load_mat_geometry() {
    if (config.geometry) return *config.geometry;
    mat_geometry_t geometry;
    if (const char* value = legacy_setting("RVT_PERF_MAT_TILE_M"))
        geometry.tile_m = parse_u32(value);
    if (const char* value = legacy_setting("RVT_PERF_MAT_TILE_N"))
        geometry.tile_n = parse_u32(value);
    return geometry;
}

struct runtime_t {
    runtime_t(unsigned cores, mat_geometry_t geometry)
        : models(cores, perf_model_t(geometry, config.memory, config.pipeline)),
          scheduler(cores, config.memory),
          harts(cores) {}
    std::vector<perf_model_t> models;
    scheduler_t scheduler;
    uint64_t instruction_count = 0;
    uint64_t stall_cycles = 0;
    struct gate_t {
        uint64_t last = 0;
        std::deque<uint64_t> pending;
    };
    static constexpr std::array work_units{unit_t::lsu, unit_t::mat, unit_t::vec, unit_t::macro};
    struct hart_t {
        std::array<gate_t, static_cast<unsigned>(unit_t::unknown)> gates;
        std::deque<dayan_pack_t> vec_words;
    };
    std::vector<hart_t> harts;
    bool stopping = false;

    gate_t& gate(unsigned hart, unit_t unit) {
        return harts.at(hart).gates.at(static_cast<unsigned>(unit));
    }

    void submit_work(unsigned hart, uint64_t cycle, command_t command) {
        auto& completion = gate(hart, command.unit);
        if (const auto target = scheduler.submit(hart, cycle, std::move(command)))
            completion.last = target;
        completion.pending.push_back(completion.last);
    }

    void submit(unsigned hart, const dayan_pack_t& packet) {
        const auto inst = packet.inst;
        auto& model = models[hart];
        auto& words = harts[hart].vec_words;
        if (IS_RVT_TOP_VEC(inst)) {
            words.push_back(packet);
            return;
        }

        auto command = model.quote(packet);
        if (IS_RVT_LSU_DMA(inst) ||
            (IS_RVT_MAT_COMPUTE_FAMILY(inst) && !IS_RVT_MAT_SETPTR(inst))) {
            submit_work(hart, packet.timestamp, std::move(command));
            return;
        }
        if (IS_RVT_MACRO(inst)) {
            command.unit = unit_t::macro;
            submit_work(hart, packet.timestamp, std::move(command));
            return;
        }
        scheduler.submit(hart, packet.timestamp, std::move(command));

        if (!IS_RVT_BASE(inst) || DAYAN_BASE_TCSR_RE(inst) ||
            DAYAN_BASE_TCSR_UNIT(inst) != DAYAN_UNIT_VEC || DAYAN_BASE_TCSR_ADDR(inst) != 0)
            return;
        const auto count = dayan::vec_vfork_instruction_count(packet.rd, words.size());
        if (count == 0 || count > words.size()) return;
        submit_work(hart, packet.timestamp, model.quote_vec_fork(words, count, packet.rd));
    }

    uint64_t advance(uint64_t count) {
        if (count >= instruction_count) {
            const auto cycle = static_cast<uint64_t>(std::min<wide_t>(
                wide_t{count} * config.cpi_x1000 / 1000 + stall_cycles, UINT64_MAX));
            if (models.size() == 1)
                scheduler.pcu().add(0, NPU_PCU_SCALAR_COMMIT, count - instruction_count);
            instruction_count = count;
            if (cycle > scheduler.now()) {
                scheduler.advance(cycle);
                work_ready.notify_all();
            }
        }
        return scheduler.now();
    }

    void finish(unsigned hart, unit_t unit) {
        const uint64_t before = scheduler.now();
        scheduler.finish(hart, unit, gate(hart, unit).last);
        stall_cycles += scheduler.now() - before;
        if (scheduler.now() != before)
            work_ready.notify_all();
    }
};

std::unique_ptr<runtime_t> runtime;

unit_t read_unit(uint64_t inst) {
    auto unit = DAYAN_BASE_TCSR_UNIT(inst);
    if (unit == DAYAN_UNIT_BASE) unit = DAYAN_BASE_TCSR_ADDR(inst);
    switch (unit) {
    case DAYAN_UNIT_LSU: return unit_t::lsu;
    case DAYAN_UNIT_MAT: return unit_t::mat;
    case DAYAN_UNIT_VEC: return unit_t::vec;
    case DAYAN_UNIT_MACRO: return unit_t::macro;
    default: return unit_t::unknown;
    }
}

} // namespace

bool start(unsigned cores) {
    const std::lock_guard lock(mutex);
    try {
        config = load_config();
        const auto geometry = load_mat_geometry();
        runtime = std::make_unique<runtime_t>(cores, geometry);
        std::fprintf(stderr, "[perf] cores=%u cpi_x1000=%u uram_bw_n=%u\n",
                     cores, config.cpi_x1000, config.memory.uram_bw_n);
        return true;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "[perf] %s\n", error.what());
        return false;
    }
}

void stop() {
    const std::lock_guard lock(mutex);
    if (runtime) {
        std::fprintf(stderr, "[perf] cycle=%llu\n",
                     static_cast<unsigned long long>(runtime->scheduler.now()));
        runtime.reset();
        work_ready.notify_all();
    }
}

void cancel_waits() {
    const std::lock_guard lock(mutex);
    if (runtime) runtime->stopping = true;
    work_ready.notify_all();
}

void bind_worker(unsigned hart) {
    worker_hart = hart;
}

bool await_work(unit_t unit) {
    if (!worker_hart) return true;
    std::unique_lock lock(mutex);
    if (!runtime) return true;
    if (runtime->stopping) return false;
    const unsigned hart = *worker_hart;
    auto& pending = runtime->gate(hart, unit).pending;
    if (pending.empty())
        throw std::logic_error("tensor work is missing its perf completion target");
    const auto target = pending.front();
    pending.pop_front();
    work_ready.wait(lock, [&] {
        return !runtime || runtime->stopping ||
            runtime->scheduler.completed(hart, unit) >= target;
    });
    return runtime && !runtime->stopping;
}

const char* find_legacy_setting(const char* key) {
    if (const char* value = std::getenv(key))
        return value;
    const auto entry = config.legacy.find(key);
    return entry == config.legacy.end() ? nullptr : entry->second.c_str();
}

} // namespace DAYAN::perf

extern "C" uint64_t dayan_perf_submit(unsigned hart, uint64_t instruction_count,
                                      uint64_t inst, uint64_t rd, uint64_t rs1, uint64_t rs2) {
    using namespace DAYAN::perf;
    const std::lock_guard lock(mutex);
    if (!runtime || hart >= runtime->models.size())
        return 0;
    const auto cycle = runtime->advance(instruction_count);
    const dayan_pack_t packet{inst, rd, rs1, rs2, cycle};
    runtime->submit(hart, packet);
    return cycle;
}

extern "C" uint64_t dayan_perf_guest_cycle(uint64_t instruction_count) {
    using namespace DAYAN::perf;
    const std::lock_guard lock(mutex);
    return runtime ? runtime->advance(instruction_count) : 0;
}

extern "C" uint64_t dayan_perf_before_read(unsigned hart, uint64_t inst, uint64_t count) {
    using namespace DAYAN::perf;
    const std::lock_guard lock(mutex);
    if (!runtime || hart >= runtime->models.size()) return 0;
    runtime->advance(count);
    const auto unit = read_unit(inst);
    if (unit != unit_t::unknown)
        runtime->finish(hart, unit);
    return runtime->scheduler.now();
}

extern "C" void dayan_perf_idle(uint64_t count) {
    using namespace DAYAN::perf;
    const std::lock_guard lock(mutex);
    if (!runtime || runtime->stopping) return;
    runtime->advance(count);
    for (unsigned hart = 0; hart < runtime->models.size(); ++hart)
        for (const auto unit : runtime_t::work_units)
            runtime->finish(hart, unit);
}

extern "C" bool dayan_perf_pcu_read(uint64_t offset, unsigned size, uint64_t* value) {
    using namespace DAYAN::perf;
    const std::lock_guard lock(mutex);
    return runtime && value && runtime->scheduler.pcu().read(offset, size, *value);
}

extern "C" bool dayan_perf_pcu_write(uint64_t offset, unsigned size, uint64_t value,
                                      uint64_t instruction_count) {
    using namespace DAYAN::perf;
    const std::lock_guard lock(mutex);
    if (!runtime || !runtime->scheduler.pcu().valid_access(offset, size))
        return false;
    if (runtime->scheduler.pcu().requests_snapshot(offset, value))
        runtime->scheduler.pcu().latch(runtime->advance(instruction_count));
    return true;
}

namespace DAYAN {
const char* legacy_setting(const char* key) {
    return perf::find_legacy_setting(key);
}
namespace {
static bool is_scoreboard_inst(uint64_t inst) {
    return (inst & ~UINT64_C(0x1f80)) == DAYAN_BASE_TCSR_PATTERN;
}

static uint64_t mask_for_width(unsigned width) {
    if (width == 0) {
        return 0;
    }
    if (width >= 64) {
        return ~uint64_t{0};
    }
    return (uint64_t{1} << width) - 1;
}

static const unsigned kLsuTcsrWidth[32] = {
    8, 24, 24, 24, 28, 28, 28, 28, 28, 28, 28, 28, 3, 8, 6, 64,
    24, 24, 6, 24, 28, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 20
};

static const unsigned kMatTcsrWidth[32] = {
    20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20,
    24, 24, 24, 8, 20, 20, 20, 20, 20, 8, 8, 8, 8, 8, 8, 20, 20
};

static const unsigned kMacroTcsrWidth[32] = {
    20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20,
    24, 24, 24, 24, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 20
};


} // namespace

perf_model_t::perf_model_t(mat_geometry_t geometry, perf::memory_config_t memory,
                           pipeline_config_t pipeline)
    : memory(memory),
      pipeline(pipeline),
      sync_break_chain(env_to_u64(legacy_setting("RVT_PERF_SYNC_BREAK_CHAIN"), 1) != 0),
      lsu_base_latency(env_to_u64(legacy_setting("RVT_PERF_LSU_BASE_LATENCY"), 2240)),
      lsu_cont_per_chunk(env_to_u64(legacy_setting("RVT_PERF_LSU_CONT_PER_CHUNK"), 31)),
      lsu_transpose_per_chunk(env_to_u64(legacy_setting("RVT_PERF_LSU_TRANSPOSE_PER_CHUNK"), 3)),
      mat_base_latency(env_to_u64(legacy_setting("RVT_PERF_MAT_BASE_LATENCY"), 3747)),
      mat_macs_per_cycle(min_nonzero(env_to_u64(legacy_setting("RVT_PERF_MAT_MACS_PER_CYCLE"), 250))),
      // v4.8.1: 默认开启。v4.8.1 修正了 class16 的 K 元素数口径 (原偏大 2x),
      // 修正后同时吻合文档 M3 行为示例 与 RTL 边际实测; 旧 v1 定价在真实
      // matmul 上偏大 8.8x (512x96x256: 54079 vs 文档 6144), 故不再作为默认。
      mat_model_v2(env_to_u64(legacy_setting("RVT_PERF_MAT_MODEL"), 2) == 2),
      mat_v2_base(env_to_u64(legacy_setting("RVT_PERF_MAT_V2_BASE"), 0)),
      mat_v2_cohort_overhead(env_to_u64(legacy_setting("RVT_PERF_MAT_V2_COHORT_OVERHEAD"), 0)),
      mat_geometry(geometry),
      mat_v2_phase_x100(env_to_u64(legacy_setting("RVT_PERF_MAT_V2_PHASE_X100"), 400)),
      macro_elemwise_base_latency(env_to_u64(legacy_setting("RVT_PERF_MACRO_ELEMWISE_BASE_LATENCY"), 2510)),
      macro_elemwise_per_elem(env_to_u64(legacy_setting("RVT_PERF_MACRO_ELEMWISE_PER_ELEM"), 206)),
      macro_elemwise_maxmin_latency(env_to_u64(legacy_setting("RVT_PERF_MACRO_MAXMIN_LATENCY"), 2510)),
      macro_broadcast_latency(env_to_u64(legacy_setting("RVT_PERF_MACRO_BROADCAST_LATENCY"), 2510)),
      macro_use_true_cost(env_is_enabled(legacy_setting("RVT_PERF_MACRO_TRUE_COST"))),
      macro_true_base_latency(env_to_u64(legacy_setting("RVT_PERF_MACRO_TRUE_BASE"), 100)),
      macro_true_per_elem(env_to_u64(legacy_setting("RVT_PERF_MACRO_TRUE_PER_ELEM"), 0)),
      macro_dep_base(env_to_u64(legacy_setting("RVT_PERF_MACRO_DEP_BASE"), 100)),
      // v4.4: noprep 实验证明依赖链宏免费 (silu 5 宏链 3990 vs 单宏 3600, +390/5宏)
      // macro_dep_per_elem=26 (v4.3f) 是数据准备标量写的污染对冲, 已废弃
      macro_dep_per_elem(env_to_u64(legacy_setting("RVT_PERF_MACRO_DEP_PER_ELEM"), 0)),
      macro_convert_base_latency(env_to_u64(legacy_setting("RVT_PERF_MACRO_CONVERT_BASE_LATENCY"), 3210)),
      macro_convert_per_elem(env_to_u64(legacy_setting("RVT_PERF_MACRO_CONVERT_PER_ELEM"), 173)),
      macro_sfu_base_latency(env_to_u64(legacy_setting("RVT_PERF_MACRO_SFU_BASE_LATENCY"), 3210)),
      macro_sfu_per_elem(env_to_u64(legacy_setting("RVT_PERF_MACRO_SFU_PER_ELEM"), 173)),
      macro_sfu_exp2_latency(env_to_u64(legacy_setting("RVT_PERF_MACRO_SFU_EXP2_LATENCY"), 3900)),
      macro_sfu_recip_latency(env_to_u64(legacy_setting("RVT_PERF_MACRO_SFU_RECIP_LATENCY"), 3900)),
      macro_chain_margin(env_to_u64(legacy_setting("RVT_PERF_MACRO_CHAIN_MARGIN"), 10)),
      bar_keeps_macro_chain(env_is_enabled(legacy_setting("RVT_PERF_BAR_KEEPS_MACRO_CHAIN"))),
      lsu_chain_factor(env_to_u64(legacy_setting("RVT_PERF_LSU_CHAIN_FACTOR"), 82)),
      // v4.5: 默认 90 — RTL 实测交替慢 37% (原 55 偏低), 但全禁用(100)会破坏
      // elem_mul; 扫描 55..100 后 90 在 28 kernel 上 MAE/坏点数均为最优。见 hpp 注释。
      lsu_alt_factor(env_to_u64(legacy_setting("RVT_PERF_LSU_ALT_FACTOR"), 90)),
      lsu_dma_chain_chunks(env_to_u64(legacy_setting("RVT_PERF_LSU_CHAIN_CHUNKS"), 64)),
      // v4.6: 真值两参数 DMA 模型 (RVT_PERF_LSU_DMA_MODEL=2 启用), 见 hpp 注释与
      // docs/dayan_base_dual_end.md §三点六。默认 1 = 保持 v4.5 行为。
      lsu_dma_model_v2(env_to_u64(legacy_setting("RVT_PERF_LSU_DMA_MODEL"), 1) == 2),
      lsu_launch_overhead(env_to_u64(legacy_setting("RVT_PERF_LSU_LAUNCH_OVERHEAD"), 2240)),
      lsu_base_once(env_to_u64(legacy_setting("RVT_PERF_LSU_BASE_ONCE"), 1) != 0),
      lsu_base_paid(false),
      tcsr_write_latency(env_to_u64(legacy_setting("RVT_PERF_TCSR_WRITE_LATENCY"), 2)),
      tcsr_read_latency(env_to_u64(legacy_setting("RVT_PERF_TCSR_READ_LATENCY"), 56)),
      scoreboard_latency(env_to_u64(legacy_setting("RVT_PERF_SCOREBOARD_LATENCY"), 2)),
      macro_reduce_base_latency(env_to_u64(legacy_setting("RVT_PERF_MACRO_REDUCE_BASE_LATENCY"), 310)),
      macro_reduce_index_latency(env_to_u64(legacy_setting("RVT_PERF_MACRO_REDUCE_INDEX_LATENCY"), 1000)),
      macro_elems_per_cycle(min_nonzero(env_to_u64(legacy_setting("RVT_PERF_MACRO_ELEMS_PER_CYCLE"), 4))),
      macro_sfu_elems_per_cycle(min_nonzero(env_to_u64(legacy_setting("RVT_PERF_MACRO_SFU_ELEMS_PER_CYCLE"), 1))),
      macro_reduce_elems_per_cycle(min_nonzero(env_to_u64(legacy_setting("RVT_PERF_MACRO_REDUCE_ELEMS_PER_CYCLE"), 1))),
      vec_base_latency(env_to_u64(legacy_setting("RVT_PERF_VEC_BASE_LATENCY"), 32000)),
      vec_int_latency(env_to_u64(legacy_setting("RVT_PERF_VEC_INT_LATENCY"), 500)),
      vec_sfu_latency(env_to_u64(legacy_setting("RVT_PERF_VEC_SFU_LATENCY"), 14000)),
      vec_exp2_latency(env_to_u64(legacy_setting("RVT_PERF_VEC_EXP2_LATENCY"), 2000)),
      vec_move_latency(env_to_u64(legacy_setting("RVT_PERF_VEC_MOVE_LATENCY"), 16)),
      // v4.8e: 由 RTL 152/52 比值 1.1460 反解：k=21 → 比值 ≈ 1.146
      vec_lane_iter_latency(env_to_u64(legacy_setting("RVT_PERF_VEC_LANE_ITER_LATENCY"), 21)),
      vec_fixed_base(env_to_u64(legacy_setting("RVT_PERF_VEC_FIXED_BASE"), 41009)),
      // v4.7: 文档驱动的 FlexVec ALU 组模型 + kernel 级启动项 (见 hpp 注释)
      vec_model_v2(env_to_u64(legacy_setting("RVT_PERF_VEC_MODEL"), 2) == 2),
      vec_v2_fixed_base(env_to_u64(legacy_setting("RVT_PERF_VEC_V2_FIXED_BASE"), 0)),
      kernel_launch_v2(env_is_enabled(legacy_setting("RVT_PERF_KERNEL_LAUNCH_V2")) &&
                       legacy_setting("RVT_PERF_KERNEL_LAUNCH_V2") != nullptr),
      kernel_launch_cycles(env_to_u64(legacy_setting("RVT_PERF_KERNEL_LAUNCH_CYCLES"), 2600)),
      idle_spin_filter(env_is_enabled(legacy_setting("RVT_PERF_IDLE_SPIN_FILTER")))
{
    const uint64_t minimum = mat_geometry.reference_tiles() * 100;
    mat_v2_phase_x100 = std::max(mat_v2_phase_x100, minimum);
}

// Reset the legacy U2U chain at a unit wait.
void perf_model_t::note_sync() {
    if (!sync_break_chain) {
        return;   // v4.5.7: 默认不改行为 (见 hpp 注释中的混合结果)
    }
    lsu_dma_small_chain = false;
    prev_was_lsu_dma = false;
    lsu_last_dir = 0xff;
    lsu_chain_active = false;
}

perf_bucket_t perf_model_t::classify(uint64_t inst) {
    const uint32_t inst32 = static_cast<uint32_t>(inst);

    if (is_scoreboard_inst(inst)) {
        return perf_bucket_t::scoreboard;
    }

    if (dayan::is_base(inst32)) {
        return perf_bucket_t::base_tcsr;
    }

    if (dayan::is_lsu(inst32)) {
        return perf_bucket_t::lsu_dma;
    }
    if (IS_RVT_TOP_VEC(inst32)) {
        return perf_bucket_t::vec;
    }
    if (dayan::is_mat(inst32)) {
        if (IS_RVT_MAT_SETPTR(inst32)) {
            return perf_bucket_t::mat_setptr;
        }
        return perf_bucket_t::mat_mm;
    }
    if (dayan::is_macro(inst)) {
        const uint8_t extension = static_cast<uint8_t>((inst >> 25) & 0x7f);
        switch (extension) {
        case DAYAN_MACRO_EXT_ELEMWISE:
            return perf_bucket_t::macro_elemwise;
        case DAYAN_MACRO_EXT_CONVERT:
            return perf_bucket_t::macro_convert;
        case DAYAN_MACRO_EXT_SFU:
            return perf_bucket_t::macro_sfu;
        case DAYAN_MACRO_EXT_REDUCE:
            return perf_bucket_t::macro_reduce;
        default:
            return perf_bucket_t::unknown;
        }
    }
    return perf_bucket_t::unknown;
}

perf_unit_t perf_model_t::unit_for_bucket(perf_bucket_t bucket) {
    switch (bucket) {
    case perf_bucket_t::base_tcsr:
    case perf_bucket_t::scoreboard:
        return perf_unit_t::basic;
    case perf_bucket_t::lsu_dma:
        return perf_unit_t::lsu;
    case perf_bucket_t::mat_mm:
    case perf_bucket_t::mat_setptr:
        return perf_unit_t::mat;
    case perf_bucket_t::vec:
        return perf_unit_t::vec;
    case perf_bucket_t::macro_elemwise:
    case perf_bucket_t::macro_convert:
    case perf_bucket_t::macro_sfu:
    case perf_bucket_t::macro_reduce:
        return perf_unit_t::macro;
    case perf_bucket_t::unknown:
    case perf_bucket_t::count:
        return perf_unit_t::unknown;
    }
    return perf_unit_t::unknown;
}

bool perf_model_t::is_unit_wait(uint64_t inst) {
    const uint32_t inst32 = static_cast<uint32_t>(inst);
    if (!dayan::is_base(inst32)) {
        return false;
    }
    if (DAYAN_BASE_TCSR_RE(inst32) != 0) {   // 只认写
        return false;
    }
    const uint32_t unit = static_cast<uint32_t>(DAYAN_BASE_TCSR_UNIT(inst32));
    const uint32_t addr = static_cast<uint32_t>(DAYAN_BASE_TCSR_ADDR(inst32));
    // dayan_wait_lsu/mat/vec/macro -> BASE addr 1..4
    return unit == DAYAN_UNIT_BASE && addr >= 1U && addr <= 4U;
}

void perf_model_t::observe_tcsr_write(const dayan_pack_t& inst) {
    const uint32_t inst32 = static_cast<uint32_t>(inst.inst);
    if (is_context_write(inst.inst) &&
        DAYAN_BASE_TCSR_ADDR(inst32) == TENSOR_CONTEXT_ADDRESS) {
        context = tensor_context_snapshot_t::decode(inst.rd & TENSOR_CONTEXT_MASK);
        return;
    }
    if (!dayan::is_base(inst32) || DAYAN_BASE_TCSR_RE(inst32) != 0) {
        return;
    }

    const uint32_t unit = static_cast<uint32_t>(DAYAN_BASE_TCSR_UNIT(inst32));
    const uint32_t tcsr_id = static_cast<uint32_t>(DAYAN_BASE_TCSR_ADDR(inst32));
    if (tcsr_id >= 8 * 32 || (tcsr_id & 31u) == 31u) {
        return;
    }

    const std::size_t group = tcsr_id / 32;
    const std::size_t offset = tcsr_id & 31u;
    if (unit == DAYAN_UNIT_LSU) {
        const auto bank = context.physical_group(tensor_unit_t::lsu, group, lsu_tcsr.size());
        if (bank) lsu_tcsr[*bank][offset] = inst.rd & mask_for_width(kLsuTcsrWidth[offset]);
    } else if (unit == DAYAN_UNIT_MAT) {
        mat_tcsr[group][offset] = inst.rd & mask_for_width(kMatTcsrWidth[offset]);
    } else if (unit == DAYAN_UNIT_MACRO) {
        macro_tcsr[group][offset] = inst.rd & mask_for_width(kMacroTcsrWidth[offset]);
    } else if (unit == DAYAN_UNIT_VEC && tcsr_id >= 2 && tcsr_id <= 7) {
        current_vec_dims()[tcsr_id - 2] = inst.rd & mask_for_width(24);
    }
}

perf_workload_t perf_model_t::estimate_workload(perf_bucket_t bucket, uint64_t inst) const {
    perf_workload_t workload{};

    switch (bucket) {
    case perf_bucket_t::base_tcsr: {
        // v4.4i: TCSR 读写分离定价 — 写是 fire-and-forget (CPU 写寄存器 ~2 cy),
        // 读要等响应 (~56 cy)。v3.8 统一 23 cy/条: lsu_tcsr (72写+48读+bar≈3690)
        // 反推 72×2 + 48×56 + bar ≈ 3690 ✓; rms_norm 388 条全写 8924→776 (高估主因,
        // RTL 上 config 写被 DMA 掩盖)。scoreboard 独立 2 cy 不受影响。
        const uint32_t inst32 = static_cast<uint32_t>(inst);
        const uint32_t unit = (inst32 >> 23) & 0x1f;
        const uint32_t tcsr_id = (inst32 >> 13) & 0x3ff;
        const uint32_t re = DAYAN_BASE_TCSR_RE(inst32);
        // v4.4m: PBR 读 (unit=BASE, tcsrId 1-15, RE=1, 如 __tx_lsu_sb_bar=0x378b)
        // 是"等对应单元完成的同步操作" → 等待由 sync_wait_until 吸收, 开销同 scoreboard。
        // v4.4i 误按 TCSR 读 56cy → getrows 128 条 sb_bar +6912 (1.26x→1.55x 回归)。
        if (re && unit == DAYAN_UNIT_BASE && tcsr_id >= 1 && tcsr_id <= 15) {
            workload.latency = scoreboard_latency;
        } else {
            workload.latency = re ? tcsr_read_latency : tcsr_write_latency;
        }
        break;
    }
    case perf_bucket_t::scoreboard:
        // v4.4g: scoreboard (sb_produce/sb_get/等待) 是"等待型"指令 — 等待已完成
        // 由 sync_wait_until (max_unit_busy_until) 吸收, 轮询/检查本身 ~1-2 cy。
        // v3.8 误用 tcsr_latency(23) → matmul 338 条轮询多计 ~7k (高估 2.25x→1.5x)。
        workload.latency = scoreboard_latency;
        break;
    case perf_bucket_t::lsu_dma:
    case perf_bucket_t::mat_mm:
        workload.latency = 0;
        break;
    case perf_bucket_t::mat_setptr:
        workload.latency = 1;
        break;
    case perf_bucket_t::vec:
        workload.latency = estimate_vec_cycles(inst, vec_lane_iterations(inst));
        break;
    case perf_bucket_t::macro_elemwise:
    case perf_bucket_t::macro_convert:
    case perf_bucket_t::macro_sfu:
    case perf_bucket_t::macro_reduce:
        workload.latency = estimate_macro_cycles(bucket, inst);
        break;
    case perf_bucket_t::unknown:
    case perf_bucket_t::count:
        workload.latency = 1;
        break;
    }
    return workload;
}

perf::command_t perf_model_t::quote(const dayan_pack_t& inst) {
    const auto bucket = classify(inst.inst);
    if (idle_spin_filter && bucket == perf_bucket_t::scoreboard &&
        inst.inst == prev_inst_encoding) {
        return {};
    }
    prev_inst_encoding = inst.inst;
    observe_tcsr_write(inst);
    perf_workload_t workload = estimate_workload(bucket, inst.inst);
    // v3.4: vec 内核固定开销 (config+sync+bar), 每条内核只计一次
    if (bucket == perf_bucket_t::vec && !vec_activated) {
        workload.latency += vec_model_v2 ? vec_v2_fixed_base : vec_fixed_base;
        vec_activated = true;
    }

    // v4.7: kernel 级启动/调度开销 — RTL 时间线分解 (add_fp32_vec) 显示
    //   WAIT_START→READY 395 + READY→RUNNING 2237 + RUNNING→WAIT_EXIT 1499 ≈ 4131 拍,
    //   这部分不属于任何一条指令的定价, 模型此前完全缺失。只在第一条指令付一次。
    if (kernel_launch_v2 && !kernel_launch_paid) {
        workload.latency += kernel_launch_cycles;
        kernel_launch_paid = true;
    }

    // v3.7: macro 链式折扣 — RTL macro 单元对连续指令深度流水
    // 实测: 8 条连续 add ≈ 单条 (边际 ~10/条); sfu 链去固定
    // 同步指令 (bar/scoreboard) 打断链
    // v3.10: convert 链专用标志 — bar/lsu 不打断 convert 链 (chainbar2_cvt 实测:
    //        cvt->bar->cvt ≈ 单条 15007; dup 的 24 条 convert 间有 bar/d2u 但 RTL 仍共享)
    //        只影响 convert 链, 其他 macro 链仍受 bar 打断 (rope/rms_norm 依赖链无法完全重叠)
    const bool macro_bucket = bucket == perf_bucket_t::macro_elemwise ||
                              bucket == perf_bucket_t::macro_convert ||
                              bucket == perf_bucket_t::macro_sfu ||
                              bucket == perf_bucket_t::macro_reduce;
    if (macro_bucket) {
        if (bucket == perf_bucket_t::macro_convert) {
            // convert 链: bar/lsu 不打断 (v3.10)
            if (convert_chain_active) {
                workload.latency = macro_chain_margin;
            }
            convert_chain_active = true;
        } else {
            convert_chain_active = false;  // 其他 macro 打断 convert 链
            if (macro_chain_active) {
                if (bucket == perf_bucket_t::macro_sfu) {
                    // sfu 链: 只收元素成本 (去固定启动)
                    workload.latency = workload.latency > macro_sfu_base_latency
                        ? workload.latency - macro_sfu_base_latency : workload.latency;
                } else {
                    // elem/reduce 链: 只收小边际
                    workload.latency = macro_chain_margin;
                }
            }
            macro_chain_active = true;
        }
    } else if (is_unit_wait(inst.inst) || bucket == perf_bucket_t::scoreboard) {
        if (!bar_keeps_macro_chain) {
            macro_chain_active = false;  // bar 等打断链 (v4.3: 可配置不打断)
        }
    }

    // v4.3f: 依赖感知宏链 — RAW 依赖检测 (URAM 地址)
    // 宏指令 rd/rs1/rs2 为 URAM 地址; 若当前宏的 rs 命中链上前一宏的 rd (RAW),
    // 则宏不能免费 (RTL 依赖链串行, silu 5 宏链 = 108k 实测)
    // v4.4: noprep 实验推翻该结论 — silu_direct_noprep (5 宏链) = 3990 ≈ 单宏 3600,
    //       依赖链宏只收固定 base (macro_dep_base=100), per_elem=0 (宏单元流水并行)
    if (macro_bucket && macro_use_true_cost) {
        const uint64_t rd = inst.rd;
        const uint64_t rs1 = inst.rs1;
        const uint64_t rs2 = inst.rs2;
        const bool raw_dep = (rs1 != 0 && rs1 == macro_last_wr_addr) ||
                             (rs2 != 0 && rs2 == macro_last_wr_addr);
        if (raw_dep) {
            const std::size_t grp = static_cast<std::size_t>(RVT64_GROUP(inst.inst));
            const auto& mt = macro_tcsr[grp];
            const uint64_t elements = product4(mt[0] + 1, mt[1] + 1, mt[2] + 1, mt[3] + 1);
            workload.latency = macro_dep_base + elements * macro_dep_per_elem;
            // v4.12: RAW 依赖不改变"每条指令独占一次片上往返"的硬件成本。
            // 大块 elemwise 仍按固定握手 + 按通道吞吐计价; 小块保持原行为,
            // 以免影响已通过的 softmax / ls_transpose (其元素数 <= 32)。
            if (bucket == perf_bucket_t::macro_elemwise ||
                bucket == perf_bucket_t::macro_reduce) {
                uint64_t big_cost = 0;
                uint64_t small_cost = 0;
                if (macro_big_block_cost(elements, big_cost)) {
                    workload.latency = big_cost;
                } else if (macro_small_block_cost(elements, small_cost)) {
                    workload.latency = small_cost;
                }
            }
            macro_chain_active = false;  // 依赖打断链式免费
        }
        macro_last_wr_addr = rd;
    }

    if (bucket != perf_bucket_t::lsu_dma) {
        prev_was_lsu_dma = false;
        if (bucket == perf_bucket_t::scoreboard) {
            lsu_chain_active = true;
        } else if (macro_bucket || bucket == perf_bucket_t::vec ||
                   bucket == perf_bucket_t::mat_mm || bucket == perf_bucket_t::mat_setptr) {
            lsu_chain_active = false;
        }
    }

    if (is_unit_wait(inst.inst)) note_sync();
    const auto unit = unit_for_bucket(bucket);
    perf::command_t result{static_cast<perf::unit_t>(unit), {}};
    if (unit == perf_unit_t::unknown) return result;

    switch (bucket) {
    case perf_bucket_t::lsu_dma:
        return quote_lsu(inst.inst, workload.latency);
    case perf_bucket_t::mat_mm:
        return quote_mat(inst.inst, workload.latency);
    case perf_bucket_t::vec:
        result.blocks.push_back(quote_vec(inst.inst, workload.latency));
        break;
    case perf_bucket_t::macro_elemwise:
    case perf_bucket_t::macro_convert:
    case perf_bucket_t::macro_sfu:
    case perf_bucket_t::macro_reduce:
        result.blocks.push_back(quote_macro(bucket, inst.inst, workload.latency));
        break;
    default:
        result.blocks.push_back(make_block(workload.latency, 0));
        break;
    }
    return result;
}

perf::block_t perf_model_t::make_block(uint64_t cycles, uint64_t uram_bytes) {
    const auto duration = static_cast<uint32_t>(std::clamp<uint64_t>(cycles, 1, UINT32_MAX));
    const auto demand = static_cast<uint32_t>(
        std::min<uint64_t>(65535, ceil_div(ceil_div(uram_bytes, 32), duration)));
    return {duration, demand, {}};
}

} // namespace DAYAN
