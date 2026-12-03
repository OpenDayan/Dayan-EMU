#include "perf.hpp"

#include <algorithm>
#include <stdexcept>

namespace DAYAN::perf {

pcu_t::pcu_t(unsigned cores) : cores_(cores) {
    if (cores == 0 || cores > NPU_PCU_MAX_CORES)
        throw std::invalid_argument("invalid PCU core count");
}

void pcu_t::add(unsigned hart, uint16_t event, uint64_t delta) {
    if (hart < cores_ && event < cycle_slot)
        live_[hart][event] += delta;
}

void pcu_t::latch(uint64_t cycle) {
    held_ = live_;
    for (unsigned hart = 0; hart < cores_; ++hart)
        held_[hart][cycle_slot] = cycle;
}

bool pcu_t::valid_access(uint64_t offset, unsigned size) const {
    return (size == 1 || size == 2 || size == 4 || size == 8) &&
           offset % size == 0 && offset < cores_ * DAYAN_PERF_PCU_CORE_STRIDE;
}

bool pcu_t::requests_snapshot(uint64_t offset, uint64_t value) const {
    return offset == cores_ * DAYAN_PERF_PCU_CORE_STRIDE - sizeof(uint64_t) &&
           (value & 1);
}

bool pcu_t::read(uint64_t offset, unsigned size, uint64_t& value) const {
    if (!valid_access(offset, size))
        return false;
    const auto hart = offset / DAYAN_PERF_PCU_CORE_STRIDE;
    const auto event = (offset % DAYAN_PERF_PCU_CORE_STRIDE) / sizeof(uint64_t);
    value = held_[hart][event] >> ((offset % sizeof(uint64_t)) * 8);
    if (size != sizeof(uint64_t))
        value &= (UINT64_C(1) << (size * 8)) - 1;
    return true;
}

} // namespace DAYAN::perf
