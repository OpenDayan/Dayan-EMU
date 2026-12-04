// SPDX-License-Identifier: MulanPSL-2.0

#include "dayan_decoder.hpp"
#include "rvt64.hpp"

#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <thread>
#include <vector>

int main()
{
    using namespace DAYAN;

    constexpr uint64_t input_address = 0x1000;
    constexpr uint64_t output_address = 0x2000;
    constexpr uint64_t completion_token = 0x1234;
    constexpr float input = 4.0f;
    constexpr std::array names = {"log2", "exp2", "sin", "cos", "rsqrt", "recip"};
    constexpr std::array expected = {2.0f, 16.0f, -0.7568025f, -0.6536436f, 0.5f, 0.25f};

    std::vector<uint8_t> uram(DAYAN_V0_URAM_SIZE);
    std::memcpy(uram.data() + input_address, &input, sizeof(input));
    exec_unit_t parent;
    interrupt_controller_t interrupts;
    rvt64_t unit(&parent, uram.data(), nullptr, &interrupts);
    MPMCQueue<uint64_t, 1> completions;
    parent.register_scoreboard_callback([&](uint64_t value) { completions.enqueue(value); });

    for (uint64_t operation = 0; operation < expected.size(); ++operation) {
        dayan_pack_t inst{};
        // Macro SFU encodes Operation at [39:32] and zeros the upper field.
        inst.inst = RVT_OPCODE_64 | (uint64_t{DAYAN_MACRO_EXT_SFU} << 25) | (operation << 32);
        inst.rs1 = input_address;
        inst.rd = output_address + operation * sizeof(float);
        if (parent.issue(&inst) != 1) {
            std::cerr << "Macro SFU instruction rejected: " << names[operation] << '\n';
            return 1;
        }
    }

    dayan_pack_t produce{};
    produce.inst = DAYAN_BASE_TCSR_PATTERN | (uint64_t{DAYAN_UNIT_MACRO} << 13);
    produce.rd = completion_token;
    if (parent.issue(&produce) != 1) {
        std::cerr << "Macro scoreboard produce rejected\n";
        return 1;
    }

    std::thread worker([&] {
        try {
            unit.execute();
        } catch (const queue_stopped_t&) {
        }
    });
    const auto completion = completions.try_dequeue_for(std::chrono::seconds(5));
    unit.stop();
    worker.join();
    if (completion != completion_token || interrupts.count() != 0) {
        std::cerr << "Macro SFU execution did not complete successfully\n";
        return 1;
    }

    for (size_t operation = 0; operation < expected.size(); ++operation) {
        float actual;
        std::memcpy(&actual, uram.data() + output_address + operation * sizeof(actual), sizeof(actual));
        if (!(std::abs(actual - expected[operation]) <= 1e-6f)) {
            std::cerr << "Macro SFU " << names[operation] << ": expected " << expected[operation]
                      << ", got " << actual << '\n';
            return 1;
        }
    }

    std::cout << "macro_sfu_execution_test passed\n";
}
