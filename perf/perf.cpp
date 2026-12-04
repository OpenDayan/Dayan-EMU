#include "perf.hpp"
#include "model/model.hpp"
#include "dayan_decoder.hpp"
#include "resource_scheduler.hpp"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cassert>
#include <cstdio>
#include <condition_variable>
#include <cstdlib>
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

scheduler_t::scheduler_t(unsigned cores, const memory_config_t& memory,
                         uint32_t clock_lead, bool trace_completions)
    : lanes_(cores), pcu_(cores),
      capacities_{memory.uram_bw_n, memory.dram_read_bw_x100, memory.dram_write_bw_x100},
      clock_lead_(clock_lead), trace_completions_(trace_completions) {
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
    const auto startup_at = std::max(cycle, lane.startup_available_at);
    const auto ready_at = after_delay(startup_at, command.startup_cycles);
    for (auto& block : command.blocks) {
        const auto tail = &block == &command.blocks.back() ? command.tail_cycles : 0;
        lane.queue.push_back({std::move(block), ready_at, tail});
    }
    lane.startup_available_at = ready_at;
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
        // Main work can continue while the tail stage drains its FIFO.
        const auto tail_at = lane.retiring.empty() ? end : std::max(end, lane.retiring.back().cycle);
        const auto retire_at = after_delay(tail_at, queued.tail_cycles);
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
        const auto limit = std::min(cycle, clock_limit());
        if (now_ >= limit) break;
        uint64_t span = limit - now_;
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
                mark_ready(lane, end);
            }
        }
        now_ = end;
    }
}

uint64_t scheduler_t::completed(unsigned hart, unit_t unit) const {
    return lanes_.at(hart).at(static_cast<unsigned>(unit)).completed;
}

void scheduler_t::mark_ready(lane_t& lane, uint64_t cycle) {
    while (!lane.functional_targets.empty() && lane.functional_targets.front() <= lane.completed) {
        const auto target = lane.functional_targets.front();
        if (trace_completions_ && target &&
            (lane.completion_cycles.empty() || lane.completion_cycles.back().first != target))
            lane.completion_cycles.emplace_back(target, cycle);
        if (clock_lead_) lane.unacknowledged_cycles.push_back(cycle);
        lane.functional_targets.pop_front();
    }
}

void scheduler_t::track_completion(unsigned hart, unit_t unit, uint64_t target) {
    if (!clock_lead_ && !trace_completions_) return;
    auto& lane = lanes_.at(hart).at(static_cast<unsigned>(unit));
    lane.functional_targets.push_back(target);
    mark_ready(lane, now_);
}

std::optional<uint64_t> scheduler_t::completion_cycle(unsigned hart, unit_t unit, uint64_t target) const {
    const auto& cycles = lanes_.at(hart).at(static_cast<unsigned>(unit)).completion_cycles;
    const auto entry = std::ranges::lower_bound(cycles, target, {}, &std::pair<uint64_t, uint64_t>::first);
    if (entry == cycles.end() || entry->first != target) return std::nullopt;
    return entry->second;
}

void scheduler_t::acknowledge(unsigned hart, unit_t unit) {
    if (!clock_lead_) return;
    auto& ready = lanes_.at(hart).at(static_cast<unsigned>(unit)).unacknowledged_cycles;
    assert(!ready.empty());
    ready.pop_front();
}

uint64_t scheduler_t::clock_limit() const {
    uint64_t limit = UINT64_MAX;
    if (!clock_lead_) return limit;
    for (const auto& core : lanes_)
        for (const auto& lane : core)
            if (!lane.unacknowledged_cycles.empty())
                limit = std::min(limit, after_delay(lane.unacknowledged_cycles.front(), clock_lead_));
    return limit;
}

namespace {

struct config_t {
    uint32_t cpi_x1000 = 1000;
    uint32_t clock_lead_cycles = 30;
    memory_config_t memory;
    pipeline_config_t pipeline;
    mat_geometry_t geometry;
    macro_config_t macro;
};

config_t config;
std::mutex mutex;
std::condition_variable work_ready;
thread_local std::optional<unsigned> worker_hart;
std::atomic<bool> trace_tokens = false;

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

// Profiles use objects and unsigned integers.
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
        {"clock_lead_cycles", config.clock_lead_cycles},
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
        {"mat_startup_latency", pipeline.mat_startup_latency},
        {"mat_tail_latency", pipeline.mat_tail_latency},
        {"vec_startup_latency", pipeline.vec_startup_latency},
        {"vec_tail_latency", pipeline.vec_tail_latency},
        {"vec_cpi_x1000", pipeline.vec_cpi_x1000, false},
    };
    json.object([&](std::string_view key) {
        if (key == "dram_strided_read_latency") {
            memory.dram_strided_read_latency = parse_u32(json.scalar(), true);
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
        if (key == "phase_cycles_x100") {
            geometry.phase_cycles_x100 = parse_u32(json.scalar(), true);
            return;
        }
        if (key == "cohort_cycles") {
            geometry.cohort_cycles = parse_u32(json.scalar(), true);
            return;
        }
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

void read_macro(profile_json_t& json, macro_config_t& macro) {
    json.object([&](std::string_view key) {
        if (key == "issue_cycles")
            macro.issue_cycles = parse_u32(json.scalar(), true);
        else if (key == "elements_per_cycle")
            macro.elements_per_cycle = parse_u32(json.scalar());
        else if (key == "sfu_elements_per_cycle")
            macro.sfu_elements_per_cycle = parse_u32(json.scalar());
        else if (key == "reduce_elements_per_cycle")
            macro.reduce_elements_per_cycle = parse_u32(json.scalar());
        else
            throw std::invalid_argument("unknown key");
    });
}

void read_profile(std::string_view text, config_t& config) {
    profile_json_t json(text);
    bool version_present = false;
    json.object([&](std::string_view key) {
        if (key == "schema_version") {
            if (parse_u64(json.scalar()) != 2)
                throw std::invalid_argument("unsupported version, expected 2");
            version_present = true;
        } else if (key == "scheduler") {
            read_scheduler(json, config);
        } else if (key == "mat") {
            config.geometry = read_mat_geometry(json);
        } else if (key == "macro") {
            read_macro(json, config.macro);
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
    return result;
}

struct runtime_t {
    runtime_t(unsigned cores, const char* trace_path)
        : models(cores, perf_model_t(config.geometry, config.memory, config.pipeline, config.macro)),
          scheduler(cores, config.memory, config.clock_lead_cycles, trace_path != nullptr),
          harts(cores) {
        if (trace_path) {
            token_trace.open(trace_path);
            if (!token_trace)
                throw std::runtime_error(std::string("cannot open token trace ") + trace_path);
        }
    }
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
        std::array<std::deque<uint64_t>, static_cast<unsigned>(unit_t::unknown)> produce_probes;
        std::deque<dayan_pack_t> vec_words;
    };
    std::vector<hart_t> harts;
    bool stopping = false;
    struct produce_probe_t {
        unsigned hart;
        unit_t unit;
        uint64_t target;
        uint64_t issue_cycle;
    };
    struct token_probe_t {
        uint64_t token = 0;
        uint64_t cause = 0;
        uint64_t enqueue_cycle = 0;
        std::optional<uint64_t> request_cycle;
    };
    std::ofstream token_trace;
    std::vector<produce_probe_t> produce_probes;
    std::map<std::pair<unsigned, uint64_t>, token_probe_t> token_probes;

    void dump_token_trace() {
        if (!token_trace.is_open()) return;
        token_trace << "hart,id,token,producer_hart,unit,target,produce_issue,budget_done,token_enqueued,sb_read_request,sb_read\n";
        for (const auto& [key, entry] : token_probes) {
            token_trace << key.first << ',' << key.second << ',' << entry.token << ',';
            if (entry.cause) {
                const auto& cause = produce_probes.at(entry.cause - 1);
                token_trace << cause.hart << ',' << static_cast<unsigned>(cause.unit) << ','
                            << cause.target << ',' << cause.issue_cycle;
                if (const auto cycle = scheduler.completion_cycle(cause.hart, cause.unit, cause.target))
                    token_trace << ',' << *cycle;
                else
                    token_trace << ',';
            } else {
                token_trace << ",,,,";
            }
            token_trace << ',' << entry.enqueue_cycle << ',';
            if (entry.request_cycle)
                token_trace << *entry.request_cycle << ',' << std::max(*entry.request_cycle, entry.enqueue_cycle);
            else
                token_trace << ',';
            token_trace << '\n';
        }
        token_trace.close();
        if (!token_trace) std::fputs("[perf] failed to write token trace\n", stderr);
    }

    gate_t& gate(unsigned hart, unit_t unit) {
        return harts.at(hart).gates.at(static_cast<unsigned>(unit));
    }

    void submit_work(unsigned hart, uint64_t cycle, command_t command) {
        auto& completion = gate(hart, command.unit);
        const auto unit = command.unit;
        if (const auto target = scheduler.submit(hart, cycle, std::move(command)))
            completion.last = target;
        completion.pending.push_back(completion.last);
        scheduler.track_completion(hart, unit, completion.last);
    }

    void submit(unsigned hart, const dayan_pack_t& packet) {
        const auto inst = packet.inst;
        if (token_trace.is_open() && IS_RVT_BASE_TCSR_WRITE(inst) &&
            DAYAN_BASE_TCSR_UNIT(inst) == DAYAN_UNIT_BASE) {
            const auto addr = DAYAN_BASE_TCSR_ADDR(inst);
            if (addr >= RESOURCE_PRODUCE_BASE + DAYAN_UNIT_LSU &&
                addr <= RESOURCE_PRODUCE_BASE + DAYAN_UNIT_MACRO) {
                const auto unit = static_cast<unit_t>(addr - RESOURCE_PRODUCE_BASE);
                produce_probes.push_back({hart, unit, gate(hart, unit).last, packet.timestamp});
                harts[hart].produce_probes[static_cast<unsigned>(unit)].push_back(produce_probes.size());
            }
        }
        auto& model = models[hart];
        auto& words = harts[hart].vec_words;
        if (IS_RVT_TOP_VEC(inst)) {
            words.push_back(packet);
            return;
        }

        auto command = model.quote(packet);
        if (command.unit != unit_t::unknown) {
            if (IS_RVT_MAT_SETPTR(inst))
                scheduler.submit(hart, packet.timestamp, std::move(command));
            else
                submit_work(hart, packet.timestamp, std::move(command));
            return;
        }

        if (!IS_RVT_BASE(inst) || DAYAN_BASE_TCSR_RE(inst) ||
            DAYAN_BASE_TCSR_UNIT(inst) != DAYAN_UNIT_VEC || DAYAN_BASE_TCSR_ADDR(inst) != 0)
            return;
        const auto count = dayan::vec_vfork_instruction_count(packet.rd, words.size());
        if (count == 0 || count > words.size()) return;
        submit_work(hart, packet.timestamp, model.quote_vec_fork(words, count, packet.rd));
    }

    uint64_t advance(uint64_t count, std::unique_lock<std::mutex>& lock, bool wait = true) {
        if (count >= instruction_count && !stopping) {
            const auto cycle = cycle_at(count);
            while (cycle > scheduler.now()) {
                scheduler.advance(cycle);
                work_ready.notify_all();
                if (cycle <= scheduler.now()) break;
                if (!wait) return scheduler.now();
                wait_for_progress(lock);
                if (stopping) return scheduler.now();
            }
            if (models.size() == 1)
                scheduler.pcu().add(0, NPU_PCU_SCALAR_COMMIT, count - instruction_count);
            instruction_count = count;
        }
        return scheduler.now();
    }

    void finish(unsigned hart, unit_t unit, std::unique_lock<std::mutex>& lock) {
        const auto target = gate(hart, unit).last;
        while (!stopping && scheduler.completed(hart, unit) < target) {
            const auto before = scheduler.now();
            scheduler.finish(hart, unit, target);
            stall_cycles += scheduler.now() - before;
            work_ready.notify_all();
            if (scheduler.completed(hart, unit) < target)
                wait_for_progress(lock);
        }
    }

    uint64_t cycle_at(uint64_t count) const {
        return std::min<wide_t>(wide_t{count} * config.cpi_x1000 / 1000 + stall_cycles,
                                UINT64_MAX);
    }

    void wait_for_progress(std::unique_lock<std::mutex>& lock) {
        const auto limit = scheduler.clock_limit();
        work_ready.wait(lock, [&] { return stopping || scheduler.clock_limit() > limit; });
    }

    uint64_t instruction_budget(uint64_t count, std::unique_lock<std::mutex>& lock) {
        if (!config.clock_lead_cycles) return INT64_MAX;
        advance(count, lock);
        while (!stopping) {
            const auto limit = scheduler.clock_limit();
            const auto now = scheduler.now();
            const auto next = cycle_at(count + 1);
            if (next <= limit) {
                // With no ready worker, its earliest possible completion is now.
                // Recheck after at most a window of scalar instructions.
                const auto end = std::min(limit,
                    std::max(next, after_delay(now, config.clock_lead_cycles)));
                const wide_t max_count =
                    ((wide_t{end - stall_cycles} + 1) * 1000 - 1) / config.cpi_x1000;
                return std::min<wide_t>(max_count - count, INT64_MAX);
            }
            wait_for_progress(lock);
        }
        return INT64_MAX;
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
        const char* path = std::getenv("RVT_PERF_TOKEN_TRACE");
        if (path && !*path) path = nullptr;
        runtime = std::make_unique<runtime_t>(cores, path);
        trace_tokens.store(path != nullptr, std::memory_order_relaxed);
        std::fprintf(stderr, "[perf] cores=%u cpi_x1000=%u uram_bw_n=%u clock_lead_cycles=%u\n",
                     cores, config.cpi_x1000, config.memory.uram_bw_n, config.clock_lead_cycles);
        return true;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "[perf] %s\n", error.what());
        return false;
    }
}

void stop() {
    const std::lock_guard lock(mutex);
    if (runtime) {
        trace_tokens.store(false, std::memory_order_relaxed);
        runtime->stopping = true;
        runtime->dump_token_trace();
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

void acknowledge_work(unit_t unit) {
    if (!worker_hart) return;
    const std::lock_guard lock(mutex);
    if (!runtime || runtime->stopping) return;
    runtime->scheduler.acknowledge(*worker_hart, unit);
    work_ready.notify_all();
}

uint64_t trace_resource_produce(unsigned hart, uint8_t unit) {
    if (!trace_tokens.load(std::memory_order_relaxed) || unit < DAYAN_UNIT_LSU || unit > DAYAN_UNIT_MACRO)
        return 0;
    const std::lock_guard lock(mutex);
    auto& pending = runtime->harts.at(hart).produce_probes[unit];
    if (pending.empty()) return 0;
    const auto id = pending.front();
    pending.pop_front();
    return id;
}

void trace_token_enqueue(unsigned hart, uint64_t id, uint64_t token, uint64_t cause) {
    if (!trace_tokens.load(std::memory_order_relaxed)) return;
    const std::lock_guard lock(mutex);
    auto& entry = runtime->token_probes[{hart, id}];
    entry.token = token;
    entry.cause = cause;
    entry.enqueue_cycle = runtime->scheduler.now();
}

void trace_token_read(unsigned hart, uint64_t id, uint64_t request_cycle) {
    if (!id || !trace_tokens.load(std::memory_order_relaxed)) return;
    const std::lock_guard lock(mutex);
    runtime->token_probes[{hart, id}].request_cycle = request_cycle;
}

} // namespace DAYAN::perf

extern "C" uint64_t dayan_perf_submit(unsigned hart, uint64_t instruction_count,
                                      uint64_t inst, uint64_t rd, uint64_t rs1, uint64_t rs2) {
    using namespace DAYAN::perf;
    std::unique_lock lock(mutex);
    if (!runtime || runtime->stopping || hart >= runtime->models.size())
        return 0;
    const auto cycle = runtime->advance(instruction_count, lock);
    if (runtime->stopping) return cycle;
    const dayan_pack_t packet{inst, rd, rs1, rs2, cycle};
    runtime->submit(hart, packet);
    return cycle;
}

extern "C" uint64_t dayan_perf_guest_cycle(uint64_t instruction_count) {
    using namespace DAYAN::perf;
    std::unique_lock lock(mutex);
    return runtime ? runtime->advance(instruction_count, lock) : 0;
}

extern "C" uint64_t dayan_perf_instruction_budget(uint64_t instruction_count) {
    using namespace DAYAN::perf;
    std::unique_lock lock(mutex);
    return runtime ? runtime->instruction_budget(instruction_count, lock) : INT64_MAX;
}

extern "C" void dayan_perf_cancel(void) {
    DAYAN::perf::cancel_waits();
}

extern "C" uint64_t dayan_perf_before_read(unsigned hart, uint64_t inst, uint64_t count) {
    using namespace DAYAN::perf;
    std::unique_lock lock(mutex);
    if (!runtime || hart >= runtime->models.size()) return 0;
    runtime->advance(count, lock);
    const auto unit = read_unit(inst);
    if (unit != unit_t::unknown)
        runtime->finish(hart, unit, lock);
    return runtime->scheduler.now();
}

extern "C" void dayan_perf_idle(uint64_t count) {
    using namespace DAYAN::perf;
    std::unique_lock lock(mutex);
    if (!runtime || runtime->stopping) return;
    runtime->advance(count, lock);
    for (unsigned hart = 0; hart < runtime->models.size(); ++hart)
        for (const auto unit : runtime_t::work_units)
            runtime->finish(hart, unit, lock);
}

extern "C" bool dayan_perf_pcu_read(uint64_t offset, unsigned size, uint64_t* value) {
    using namespace DAYAN::perf;
    const std::lock_guard lock(mutex);
    return runtime && value && runtime->scheduler.pcu().read(offset, size, *value);
}

extern "C" bool dayan_perf_pcu_write(uint64_t offset, unsigned size, uint64_t value,
                                      uint64_t instruction_count) {
    using namespace DAYAN::perf;
    std::unique_lock lock(mutex);
    if (!runtime || !runtime->scheduler.pcu().valid_access(offset, size))
        return false;
    if (runtime->scheduler.pcu().requests_snapshot(offset, value))
        runtime->scheduler.pcu().latch(runtime->advance(instruction_count, lock, false));
    return true;
}

namespace DAYAN {
namespace {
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
    24, 24, 24, 16, // Swizzles and paired DataType.
    20, 20, 20, 20, 20, 8, 8, 8, 8, 8, 8, 20, 20
};

static const unsigned kMacroTcsrWidth[32] = {
    20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20,
    24, 24, 24, 24, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 20
};


} // namespace

perf_model_t::perf_model_t(mat_geometry_t geometry, perf::memory_config_t memory,
                           pipeline_config_t pipeline, macro_config_t macro)
    : memory(memory), pipeline(pipeline), mat_geometry(geometry), macro_config(macro) {
    mat_geometry.reference_tiles();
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
        const auto bank = context.physical_group(tensor_unit_t::mat, group, mat_tcsr.size());
        if (bank) mat_tcsr[*bank][offset] = inst.rd & mask_for_width(kMatTcsrWidth[offset]);
    } else if (unit == DAYAN_UNIT_MACRO) {
        const auto bank = context.physical_group(tensor_unit_t::macro_unit, group, macro_tcsr.size());
        if (bank) macro_tcsr[*bank][offset] = inst.rd & mask_for_width(kMacroTcsrWidth[offset]);
    } else if (unit == DAYAN_UNIT_VEC && tcsr_id >= 2 && tcsr_id <= 7) {
        vec_dims[vec_bank()][tcsr_id - 2] = inst.rd & mask_for_width(24);
    }
}

perf::command_t perf_model_t::quote(const dayan_pack_t& inst) {
    const auto word = inst.inst;
    if (IS_RVT_LSU_DMA(word)) return quote_lsu(word);
    if (IS_RVT_MAT_SETPTR(word)) return {perf::unit_t::mat, {make_block(1, 0)}};
    if (IS_RVT_MAT_COMPUTE_FAMILY(word)) return quote_mat(word);
    if (IS_RVT_MACRO(word)) return quote_macro(word);
    observe_tcsr_write(inst);
    return {};
}

perf::block_t perf_model_t::make_block(uint64_t cycles, uint64_t uram_bytes) {
    const auto duration = static_cast<uint32_t>(std::clamp<uint64_t>(cycles, 1, UINT32_MAX));
    const auto demand = static_cast<uint32_t>(
        std::min<uint64_t>(65535, ceil_div(ceil_div(uram_bytes, 32), duration)));
    return {duration, demand, {}};
}

} // namespace DAYAN
