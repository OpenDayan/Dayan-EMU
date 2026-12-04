#include "perf.hpp"
#include "model/model.hpp"
#include "dayan_decoder.hpp"

#include <cstdlib>
#include <fstream>
#include <future>
#include <iostream>
#include <string_view>
#include <unistd.h>

using namespace DAYAN::perf;

static void require(bool value, const char* label) {
    if (!value) {
        std::cerr << label << '\n';
        std::exit(1);
    }
}

static uint64_t read(pcu_t& pcu, unsigned hart, unsigned event) {
    uint64_t value = 0;
    require(pcu.read(hart * DAYAN_PERF_PCU_CORE_STRIDE + event * 8, 8, value),
            "counter read failed");
    return value;
}

static uint64_t barrier(unsigned unit) {
    return DAYAN_BASE_TCSR_PATTERN | (unit << 13) | (1 << 12);
}

static auto work(unit_t unit) {
    return std::async(std::launch::async, [unit] {
        bind_worker(0);
        return await_work(unit);
    });
}

int main() {
    scheduler_t paced(2, memory_config_t{}, 30);
    const auto first_ready = paced.submit(0, 0, {unit_t::lsu, {{5, 0, {}}}, 0, 5});
    const auto second_ready = paced.submit(1, 0, {unit_t::mat, {{80, 0, {}}}});
    paced.track_completion(0, unit_t::lsu, first_ready);
    paced.track_completion(1, unit_t::mat, second_ready);
    paced.finish(1, unit_t::mat, second_ready);
    require(paced.now() == 40 && paced.completed(1, unit_t::mat) == 0,
            "cross-hart barrier respects completion cycle plus 30");
    paced.acknowledge(0, unit_t::lsu);
    paced.advance(120);
    require(paced.now() == 110 && paced.completed(1, unit_t::mat) == second_ready,
            "next completion sets the planning clock");
    paced.acknowledge(1, unit_t::mat);
    paced.advance(120);
    require(paced.now() == 120, "all functional retirements release the clock");

    char profile[] = "/tmp/dayan-perf-pipeline-XXXXXX";
    const int fd = mkstemp(profile);
    require(fd >= 0, "create test profile");
    close(fd);
    setenv("RVT_PERF_PROFILE", profile, 1);
    const auto start_with_profile = [&](std::string_view contents) {
        std::ofstream(profile) << contents;
        return DAYAN::perf::start(1);
    };
    // Runtime cases that omit functional retirement acknowledgments disable pacing.
    constexpr std::string_view unpaced = R"({"schema_version": 2, "scheduler": {"clock_lead_cycles": 0}})";
    scheduler_t scheduler(2, 4);
    scheduler.submit(0, 0, {unit_t::lsu, {
        {8, 4, {{NPU_PCU_LSU_READ, 8}}},
        {1, 0, {{NPU_PCU_LSU_WRITE, 1, count_at::begin}}},
    }});
    scheduler.submit(1, 0, {unit_t::mat, {
        {4, 2, {{NPU_PCU_MAT_EXEC, 4}, {NPU_PCU_AXI_SLAVE_READ, 2, count_at::end}}},
    }});
    scheduler.advance(3);
    auto& pcu = scheduler.pcu();
    pcu.latch(scheduler.now());
    require(read(pcu, 0, NPU_PCU_LSU_READ) == 2, "partial LSU service");
    require(read(pcu, 1, NPU_PCU_MAT_EXEC) == 2, "partial MAT service");
    require(read(pcu, 1, 1022) == 3, "snapshot cycle");
    scheduler.advance(6);
    require(scheduler.completed(1, unit_t::mat) == 1, "MAT completes at cycle 6");
    require(scheduler.completed(0, unit_t::lsu) == 0, "LSU still running at cycle 6");
    require(read(pcu, 1, NPU_PCU_AXI_SLAVE_READ) == 0, "latched read stability");
    pcu.latch(scheduler.now());
    require(read(pcu, 1, NPU_PCU_AXI_SLAVE_READ) == 2, "end event");
    scheduler.advance(10);
    require(scheduler.completed(0, unit_t::lsu) == 1, "LSU completes first block at cycle 10");
    pcu.latch(scheduler.now());
    require(read(pcu, 0, NPU_PCU_LSU_READ) == 8, "no duplicate or lost increments");
    require(read(pcu, 0, NPU_PCU_LSU_WRITE) == 1, "next block starts at cycle 10");
    require(pcu.requests_snapshot(0x3ff8, 1), "2-core snapshot control address");

    scheduler_t memory(3, memory_config_t{
        .dram_read_bw_x100 = 6400, .dram_write_bw_x100 = 6400,
    });
    const block_t read_block{8, 0, {{NPU_PCU_LSU_READ, 8}}, 6400, 0};
    const block_t write_block{8, 0, {{NPU_PCU_LSU_WRITE, 8}}, 0, 6400};
    memory.submit(0, 0, {unit_t::lsu, {read_block}});
    memory.submit(1, 0, {unit_t::lsu, {read_block}});
    memory.submit(2, 0, {unit_t::lsu, {write_block}});
    memory.advance(8);
    memory.pcu().latch(memory.now());
    require(read(memory.pcu(), 0, NPU_PCU_LSU_READ) == 4 &&
            read(memory.pcu(), 1, NPU_PCU_LSU_READ) == 4, "external readers share capacity");
    require(memory.completed(2, unit_t::lsu) == 1 &&
            read(memory.pcu(), 2, NPU_PCU_LSU_WRITE) == 8, "external write has its own budget");
    memory.finish(0, unit_t::lsu, 1);
    require(memory.now() == 16 && memory.completed(1, unit_t::lsu) == 1,
            "both external reads take twice as long");

    const memory_config_t dma_config{
        .dram_read_bw_x100 = 6400, .dram_write_bw_x100 = 12800,
        .dram_read_latency = 5, .dram_write_latency = 9,
        .dram_read_tail_latency = 11, .dram_write_tail_latency = 4,
    };
    DAYAN::perf_model_t lsu_model({}, dma_config, {
        .lsu_uram_startup_latency = 5, .lsu_uram_tail_latency = 7,
        .mat_startup_latency = 5, .mat_tail_latency = 7,
        .vec_startup_latency = 5, .vec_tail_latency = 7,
    });
    constexpr uint64_t transpose = DAYAN_BASE_TCSR_PATTERN | (DAYAN_UNIT_LSU << 23) | (12 << 13);
    lsu_model.quote({transpose, 6, 0, 0, 0});
    lsu_model.quote({DAYAN_BASE_TCSR_PATTERN | (DAYAN_UNIT_LSU << 23), 3, 0, 0, 0});
    auto d2d = lsu_model.quote({DAYAN_LSU_DMA_PATTERN | (3 << 12), 0, 0, 0, 0});
    require(d2d.blocks.size() == 1 && d2d.startup_cycles == 9 && d2d.tail_cycles == 11,
            "D2D takes the longer startup and tail latency");
    const auto& transfer = d2d.blocks.back();
    require(transfer.cycles == 4 && transfer.dram_read_bw_x100 == 6400 &&
            transfer.dram_write_bw_x100 == 6400 && transfer.deltas.size() == 2,
            "D2D charges both directions and is bounded by the slower direction");
    const auto u2u = lsu_model.quote({DAYAN_LSU_DMA_PATTERN, 0, 0, 0, 0});
    require(u2u.blocks.size() == 1 && u2u.blocks.front().cycles == 1 &&
            u2u.blocks.front().uram_n == 9 &&
            u2u.blocks.front().dram_read_bw_x100 == 0 &&
            u2u.blocks.front().dram_write_bw_x100 == 0 &&
            u2u.startup_cycles == 5 && u2u.tail_cycles == 7 &&
            lsu_model.quote({DAYAN_LSU_DMA_PATTERN, 0, 0, 0, 0}).blocks.front().cycles == 1,
            "U2U uses the same read/write byte budget for consecutive commands");
    const auto macro_budget = lsu_model.quote({RVT_OPCODE_64, 0, 0, 0, 0});
    require(!macro_budget.blocks.empty() && !macro_budget.startup_cycles && !macro_budget.tail_cycles,
            "macro keeps its budget without pipelined delays");

    DAYAN::perf_model_t vec_cpi_model({}, {}, {.vec_cpi_x1000 = 1800});
    const auto write_vec = [&](unsigned csr, uint64_t value) {
        vec_cpi_model.quote({DAYAN_BASE_TCSR_PATTERN | (DAYAN_UNIT_VEC << 23) | (csr << 13),
                             value, 0, 0, 0});
    };
    write_vec(2, 1);
    write_vec(3, 2);
    write_vec(4, 3);
    constexpr uint64_t control = (UINT64_C(5) << 32) | (4 << 24) | (3 << 16) | (2 << 8) | 1;
    const dayan_pack_t vec_load{0x4000000b, 0, 0, 0, 0};
    std::deque<dayan_pack_t> vec_words(6, vec_load);
    const auto vec_cpi = vec_cpi_model.quote_vec_fork(vec_words, 5, control);
    require(vec_words.size() == 1 && vec_cpi.blocks.size() == 1 &&
            vec_cpi.blocks.front().cycles == 101 &&
            vec_cpi.blocks.front().deltas.front().value == 56,
            "VEC CPI and PCU use the expanded loop execution count");
    auto other_vec_context = DAYAN::tensor_context_snapshot_t::defaults();
    other_vec_context.vec_tmap = {1, 1};
    vec_cpi_model.quote({DAYAN_BASE_TCSR_PATTERN | (DAYAN::TENSOR_CONTEXT_ADDRESS << 13),
                         other_vec_context.encode(), 0, 0, 0});
    const auto other_vec = vec_cpi_model.quote_vec_fork(vec_words, 1, UINT64_C(1) << 32);
    require(other_vec.blocks.front().cycles == 2 && other_vec.blocks.front().deltas.front().value == 1,
            "VEC dimensions are isolated by physical TCSR bank");
    write_vec(4, 1);
    vec_words = {vec_load, {UINT64_C(0x3f) << 26, 0, 0, 0, 0}};
    const auto branch_fork = vec_cpi_model.quote_vec_fork(vec_words, 2, dayan::vec_vfork_dynamic_mask);
    require(vec_words.empty() && branch_fork.blocks.size() == 1 &&
            branch_fork.blocks.front().cycles == 8 && branch_fork.blocks.front().deltas.front().value == 4,
            "dynamic VEC with branches uses the same CPI budget");

    const auto select_lsu_bank = [&](uint8_t bank) {
        auto context = DAYAN::tensor_context_snapshot_t::defaults();
        context.lsu_tmap = {1, bank};
        lsu_model.quote({DAYAN_BASE_TCSR_PATTERN | (DAYAN::TENSOR_CONTEXT_ADDRESS << 13),
                         context.encode(), 0, 0, 0});
    };
    const auto write_lsu = [&](unsigned csr, uint64_t value) {
        lsu_model.quote({DAYAN_BASE_TCSR_PATTERN | (DAYAN_UNIT_LSU << 23) | (csr << 13),
                         value, 0, 0, 0});
    };
    // Two threads reuse logical group zero with different physical banks.
    select_lsu_bank(9);
    write_lsu(12, 6);
    write_lsu(2, 31);
    select_lsu_bank(12);
    write_lsu(12, 1);
    write_lsu(0, 31);
    write_lsu(2, 127);
    select_lsu_bank(9);
    write_lsu(1, 3);
    const auto strided = lsu_model.quote({DAYAN_LSU_DMA_PATTERN | (2 << 12), 0, 0, 0, 0});
    require(strided.blocks.front().cycles == 128 &&
            strided.blocks.front().deltas.front().value == 128,
            "resumed DMA uses the strided transfer shape in its own TCSR bank");
    select_lsu_bank(12);
    const auto transposed = lsu_model.quote({DAYAN_LSU_DMA_PATTERN | (2 << 12), 0, 0, 0, 0});
    require(transposed.blocks.front().cycles == 4096 &&
            transposed.blocks.front().deltas.front().value == 4096,
            "interleaved transpose DMA preserves its own TCSR bank");

    auto calibrated_config = dma_config;
    calibrated_config.dram_linear_read_bw_x100 = 3200;
    calibrated_config.dram_strided_read_latency = 3;
    DAYAN::perf_model_t calibrated({}, calibrated_config);
    const auto configure_read = [&](unsigned csr, uint64_t value) {
        calibrated.quote({DAYAN_BASE_TCSR_PATTERN | (DAYAN_UNIT_LSU << 23) | (csr << 13),
                          value, 0, 0, 0});
    };
    configure_read(12, 6);
    configure_read(14, 63);
    configure_read(2, 1);
    configure_read(6, 64);
    constexpr uint64_t read_dma = DAYAN_LSU_DMA_PATTERN | (2 << 12);
    const auto linear = calibrated.quote({read_dma, 0, 0, 0, 0});
    configure_read(6, 128);
    const auto strided_read = calibrated.quote({read_dma, 0, 0, 0, 0});
    require(linear.startup_cycles == 5 && linear.blocks.front().cycles == 4 &&
            strided_read.startup_cycles == 3 && strided_read.blocks.front().cycles == 2 &&
            linear.blocks.front().deltas.front().value == strided_read.blocks.front().deltas.front().value,
            "linear and strided transfer timings leave the DMA beat count unchanged");

    scheduler_t pipeline(1, dma_config);
    const auto first = pipeline.submit(0, 0, d2d);
    const auto second = pipeline.submit(0, 1, d2d);
    pipeline.advance(9);
    pipeline.pcu().latch(pipeline.now());
    require(read(pipeline.pcu(), 0, NPU_PCU_LSU_READ) == 0, "startup consumes no bandwidth");
    pipeline.advance(17);
    pipeline.pcu().latch(pipeline.now());
    require(read(pipeline.pcu(), 0, NPU_PCU_LSU_READ) == 4 &&
            read(pipeline.pcu(), 0, NPU_PCU_LSU_WRITE) == 4 &&
            pipeline.completed(0, unit_t::lsu) == 0, "second startup waits for the first startup");
    pipeline.advance(22);
    pipeline.pcu().latch(pipeline.now());
    require(read(pipeline.pcu(), 0, NPU_PCU_LSU_READ) == 8 &&
            read(pipeline.pcu(), 0, NPU_PCU_LSU_WRITE) == 8 &&
            pipeline.completed(0, unit_t::lsu) == 0, "second transfer overlaps the first tail");
    pipeline.finish(0, unit_t::lsu, first);
    require(pipeline.now() == 24 && pipeline.completed(0, unit_t::lsu) == first,
            "the first DMA finishes after its own tail");
    pipeline.finish(0, unit_t::lsu, second);
    require(pipeline.now() == 35, "both tails run in FIFO order on the tail stage");
    const auto after_barrier = pipeline.submit(0, pipeline.now(), d2d);
    pipeline.finish(0, unit_t::lsu, after_barrier);
    require(pipeline.now() == 59, "DMA issued after waiting pays all three phases");

    scheduler_t ordered(1, dma_config);
    const auto long_tail = ordered.submit(0, 0, d2d);
    d2d.tail_cycles = 1;
    const auto short_tail = ordered.submit(0, 7, d2d);
    ordered.advance(21);
    require(ordered.completed(0, unit_t::lsu) == 0, "a short tail cannot overtake an earlier DMA");
    ordered.finish(0, unit_t::lsu, long_tail);
    require(ordered.now() == 24 && ordered.completed(0, unit_t::lsu) == long_tail,
            "the second tail starts when the first tail releases the stage");
    ordered.finish(0, unit_t::lsu, short_tail);
    require(ordered.now() == 25 && ordered.completed(0, unit_t::lsu) == short_tail,
            "a short tail still takes its full duration");

    require(start_with_profile(unpaced), "runtime initialization");
    const uint64_t cycle = dayan_perf_submit(0, 4, 0x0800200b, 0, 0, 0);
    require(cycle > 0, "QEMU timestamp");
    require(dayan_perf_pcu_write(0x1ff8, 8, 1, 1024), "PCU control write");
    uint64_t held_cycle = 0;
    require(dayan_perf_pcu_read(0x1ff0, 8, &held_cycle) && held_cycle > cycle,
            "runtime snapshot and MMIO mapping");
    dayan_perf_guest_cycle(4000);
    uint64_t actual = 0;
    require(dayan_perf_pcu_read(0x1ff0, 8, &actual) && actual == held_cycle,
            "runtime snapshot remains stable");
    DAYAN::perf::stop();

    require(start_with_profile(R"({
      "schema_version": 2,
      "scheduler": {"clock_lead_cycles": 0},
      "mat": {
        "tile_m": 4, "tile_n": 8, "tile_k_16bit": 16, "tile_k_8bit": 32, "tile_k_4bit": 128,
        "cohort_tiles_m": 2, "cohort_tiles_n": 2, "phase_reference_m": 32, "phase_reference_n": 16,
        "phase_cycles_x100": 1600
      }
    })"), "MAT gate initialization");
    const auto configure_mat = [](unsigned csr, uint64_t value, uint64_t count = 5) {
        dayan_perf_submit(0, count, DAYAN_BASE_TCSR_PATTERN |
                          (DAYAN_UNIT_MAT << 23) | (csr << 13), value, 0, 0);
    };
    configure_mat(0, 255);
    configure_mat(3, 47);
    configure_mat(7, 383);
    configure_mat(18, 2);
    const uint64_t mat_issue = dayan_perf_submit(0, 5, DAYAN_MAT_COMPUTE_PATTERN, 0, 0, 0);
    auto worker = work(unit_t::mat);
    require(worker.wait_for(std::chrono::milliseconds(5)) == std::future_status::timeout,
            "MAT functional execution cannot start ahead of modeled completion");
    require(dayan_perf_pcu_write(0x1ff8, 8, 1, 5), "pre-completion snapshot");
    require(dayan_perf_pcu_read(0, 8, &actual) && actual == 0, "PCU does not drain the lane");
    const uint64_t finish = dayan_perf_before_read(0, barrier(DAYAN_UNIT_MAT), 5);
    require(finish - mat_issue == 9216, "48-row BF16 command charges 12 real M tiles");
    require(worker.wait_for(std::chrono::seconds(1)) == std::future_status::ready && worker.get(),
            "MAT barrier releases the functional worker");
    require(dayan_perf_pcu_write(0x1ff8, 8, 1, 5), "post-completion snapshot");
    require(dayan_perf_pcu_read(0, 8, &actual) && actual == 9216,
            "MAT_EXEC counts real DPA inputs");
    require(dayan_perf_guest_cycle(6) > finish, "scalar clock resumes past barrier time");
    dayan_perf_submit(0, 6, DAYAN_MAT_COMPUTE_PATTERN, 0, 0, 0);
    auto cancelled = work(unit_t::mat);
    cancel_waits();
    require(cancelled.wait_for(std::chrono::seconds(1)) == std::future_status::ready &&
            !cancelled.get(), "shutdown releases a parked MAT worker");
    DAYAN::perf::stop();

    require(start_with_profile(unpaced), "shared gate initialization");
    const uint64_t d2u = DAYAN_LSU_DMA_PATTERN | (1 << 13);
    const uint64_t lsu_issue = dayan_perf_submit(0, 2, d2u, 0, 0, 0);
    auto dma = work(unit_t::lsu);
    require(dayan_perf_before_read(0, barrier(DAYAN_UNIT_BASE), 2) == lsu_issue,
            "scoreboard get does not drain LSU");
    require(dma.wait_for(std::chrono::milliseconds(5)) == std::future_status::timeout,
            "LSU worker waits for DMA budget");
    require(dayan_perf_before_read(0, barrier(DAYAN_UNIT_LSU), 2) > lsu_issue && dma.get(),
            "LSU barrier advances and releases the DMA");
    require(dayan_perf_pcu_write(0x1ff8, 8, 1, 2) &&
            dayan_perf_pcu_read(8 * NPU_PCU_LSU_READ, 8, &actual) && actual == 1,
            "DMA completion accounts for the external read beat");

    const uint64_t vec_count = 3;
    const uint64_t vec_word = 0x4000000b;
    const uint64_t vfork = DAYAN_BASE_TCSR_PATTERN | (DAYAN_UNIT_VEC << 23);
    const auto vec_at = dayan_perf_submit(0, vec_count, vec_word, 0, 0, 0);
    dayan_perf_submit(0, vec_count, vfork, UINT64_C(2) << 32, 0, 0);
    require(dayan_perf_before_read(0, barrier(DAYAN_UNIT_VEC), vec_count) == vec_at,
            "an oversize fork leaves words unissued");
    require(dayan_perf_pcu_write(0x1ff8, 8, 1, vec_count) &&
            dayan_perf_pcu_read(8 * NPU_PCU_VEC_ISSUE(0), 8, &actual) && actual == 0,
            "unforked words do not increment VEC issue");
    dayan_perf_submit(0, vec_count, vfork, dayan::vec_vfork_dynamic_mask, 0, 0);
    auto vec = work(unit_t::vec);
    require(vec.wait_for(std::chrono::milliseconds(5)) == std::future_status::timeout,
            "VEC worker waits on the fork budget");
    require(dayan_perf_before_read(0, barrier(DAYAN_UNIT_VEC), vec_count) > vec_at && vec.get(),
            "VEC barrier releases the valid fork");
    require(dayan_perf_pcu_write(0x1ff8, 8, 1, vec_count) &&
            dayan_perf_pcu_read(8 * NPU_PCU_VEC_ISSUE(0), 8, &actual) && actual == 1,
            "fork increments VEC issue");

    constexpr uint64_t macro_add = RVT_OPCODE_64;
    const auto macro_at = dayan_perf_submit(0, 4, macro_add, 0, 0, 0);
    dayan_perf_submit(0, 4, macro_add | (UINT64_C(127) << 25), 0, 0, 0);
    auto macro = work(unit_t::macro);
    require(macro.wait_for(std::chrono::milliseconds(5)) == std::future_status::timeout,
            "macro worker waits on the compute budget");
    dayan_perf_idle(4);
    require(dayan_perf_guest_cycle(4) > macro_at && macro.get(), "idle releases macro work");
    require(work(unit_t::macro).get(), "unmodeled macro still consumes its FIFO completion");
    DAYAN::perf::stop();

    constexpr std::string_view profile_json = R"({
      "schema_version": 2,
      "scheduler": {
        "clock_lead_cycles": 0,
        "lsu_uram_startup_latency": 5,
        "lsu_uram_tail_latency": 7,
        "mat_startup_latency": 5,
        "mat_tail_latency": 7,
        "vec_startup_latency": 5,
        "vec_tail_latency": 7
      },
      "mat": {
        "tile_m": 4,
        "tile_n": 8,
        "tile_k_16bit": 8,
        "tile_k_8bit": 24,
        "tile_k_4bit": 64,
        "cohort_tiles_m": 3,
        "cohort_tiles_n": 4,
        "phase_reference_m": 32,
        "phase_reference_n": 16
      },
      "macro": {
        "issue_cycles": 3,
        "elements_per_cycle": 2,
        "sfu_elements_per_cycle": 1,
        "reduce_elements_per_cycle": 1
      }
    })";
    require(!start_with_profile("[scheduler]\ncpi_x1000 = 1000\n"), "INI is rejected");
    require(!start_with_profile(R"({"scheduler": {}})"), "profile version is required");
    require(!start_with_profile(R"({"schema_version": 1})"), "old profile version is rejected");
    require(!start_with_profile(R"({"schema_version": 2, "legacy": {}})"), "legacy object is rejected");
    require(!start_with_profile(R"({"schema_version": 2, "macro": {"elements_per_cycle": 0}})"),
            "macro throughput must be positive");
    require(!start_with_profile(R"({"schema_version": 2, "scheduler": {"vec_cpi_x1000": 0}})"),
            "VEC CPI must be positive");
    require(!start_with_profile(R"({"schema_version": 2, "schema_version": 2})"),
            "duplicate profile key is rejected");
    require(!start_with_profile(R"({"schema_version": 2, "scheduler": {"unknown": 5}})"),
            "unknown scheduler field is rejected");
    require(!start_with_profile(R"({"schema_version": 2, "scheduler": {"uram_bw_n": 0}})"),
            "bandwidth must be positive");
    require(!start_with_profile(R"({"schema_version": 2, "scheduler": {"mat_tail_latency": 01}})"),
            "malformed JSON integer is rejected");
    require(!start_with_profile(R"({"schema_version": 2, "mat": {"tile_m": 4}})"),
            "incomplete MAT geometry is rejected");
    std::string invalid_geometry(profile_json);
    constexpr std::string_view reference = R"("phase_reference_m": 32)";
    invalid_geometry.replace(invalid_geometry.find(reference), reference.size(),
                             R"("phase_reference_m": 31)");
    require(!start_with_profile(invalid_geometry), "MAT reference dimensions must fit whole tiles");
    const bool started = start_with_profile(profile_json);
    unlink(profile);
    unsetenv("RVT_PERF_PROFILE");
    require(started, "load pipeline profile");

    dayan_perf_submit(0, 0, vec_word, 0, 0, 0);
    dayan_perf_submit(0, 0, vec_word, 0, 0, 0);
    dayan_perf_submit(0, 0, vfork, UINT64_C(2) << 32, 0, 0);
    dayan_perf_pcu_write(0x1ff8, 8, 1, 4);
    require(dayan_perf_pcu_read(8 * NPU_PCU_VEC_ISSUE(0), 8, &actual) && actual == 0,
            "VEC issues no words during startup");
    dayan_perf_submit(0, 12, vec_word, 0, 0, 0);
    dayan_perf_submit(0, 12, vfork, dayan::vec_vfork_dynamic_mask, 0, 0);
    dayan_perf_pcu_write(0x1ff8, 8, 1, 16);
    require(dayan_perf_pcu_read(8 * NPU_PCU_VEC_ISSUE(0), 8, &actual) && actual == 2,
            "VEC charges startup once per fork");
    dayan_perf_pcu_write(0x1ff8, 8, 1, 18);
    require(dayan_perf_pcu_read(8 * NPU_PCU_VEC_ISSUE(0), 8, &actual) && actual == 3,
            "second fork startup overlaps first fork tail");
    require(dayan_perf_before_read(0, barrier(DAYAN_UNIT_VEC), 18) == 25,
            "second fork completes after its own tail");

    constexpr uint64_t macro_count = 40;
    dayan_perf_submit(0, macro_count, DAYAN_BASE_TCSR_PATTERN | (DAYAN_UNIT_MACRO << 23),
                      7, 0, 0);
    const auto macro_issue = dayan_perf_submit(0, macro_count, macro_add, 0, 0, 0);
    require(dayan_perf_before_read(0, barrier(DAYAN_UNIT_MACRO), macro_count) == macro_issue + 7,
            "macro profile sets the per-command issue cost and throughput");

    constexpr uint64_t mat_count = 100;
    configure_mat(0, 255, mat_count);
    configure_mat(3, 47, mat_count);
    configure_mat(7, 383, mat_count);
    configure_mat(18, DAYAN_MAT_PAIRED_DATATYPE(DAYAN_MAT_TYPE_TF32, DAYAN_MAT_TYPE_FP16),
                  mat_count);
    const auto first_mat = dayan_perf_submit(0, mat_count, DAYAN_MAT_COMPUTE_PATTERN, 0, 0, 0);
    dayan_perf_submit(0, mat_count + 6, DAYAN_MAT_COMPUTE_PATTERN, 0, 0, 0);
    const auto mat_done = dayan_perf_before_read(0, barrier(DAYAN_UNIT_MAT), mat_count + 6);
    require(mat_done - first_mat == 5 + 2 * 18432 + 7,
            "paired TF32/FP16 uses the configured MAT geometry and scheduler delays");
    require(dayan_perf_pcu_write(0x1ff8, 8, 1, mat_count + 6) &&
            dayan_perf_pcu_read(8 * NPU_PCU_MAT_EXEC, 8, &actual) && actual == 2 * 18432,
            "paired TF32/FP16 contributes to MAT_EXEC");
    configure_mat(18, 0, mat_count + 7);
    const auto invalid_mat = dayan_perf_submit(0, mat_count + 7, DAYAN_MAT_COMPUTE_PATTERN, 0, 0, 0);
    require(dayan_perf_before_read(0, barrier(DAYAN_UNIT_MAT), mat_count + 7) == invalid_mat + 1 &&
            dayan_perf_pcu_write(0x1ff8, 8, 1, mat_count + 7) &&
            dayan_perf_pcu_read(8 * NPU_PCU_MAT_EXEC, 8, &actual) && actual == 2 * 18432,
            "invalid MAT DataType retires without recording execution");
    DAYAN::perf::stop();
    require(start(1), "clock lead runtime initialization");
    dayan_perf_submit(0, 0, d2u, 0, 0, 0);
    auto pending_dma = work(unit_t::lsu);
    const auto modeled = dayan_perf_before_read(0, barrier(DAYAN_UNIT_LSU), 0);
    require(modeled > 0 && pending_dma.get(), "modeled completion releases the DMA worker");
    require(dayan_perf_instruction_budget(0) == 30, "QEMU receives a 30-instruction slice at CPI 1");
    auto budget = std::async(std::launch::async, [] { return dayan_perf_instruction_budget(30); });
    require(budget.wait_for(std::chrono::milliseconds(5)) == std::future_status::timeout,
            "QEMU waits at the end of its lead window");
    require(dayan_perf_pcu_write(0x1ff8, 8, 1, 1000) &&
            dayan_perf_pcu_read(0x1ff0, 8, &actual) && actual == modeled + 30,
            "host snapshot stays at the planning limit");
    bind_worker(0);
    acknowledge_work(unit_t::lsu);
    require(budget.wait_for(std::chrono::seconds(1)) == std::future_status::ready &&
            budget.get() == 30, "functional retirement wakes QEMU");
    DAYAN::perf::stop();
    std::cout << "perf scheduler and PCU: PASS\n";
}
