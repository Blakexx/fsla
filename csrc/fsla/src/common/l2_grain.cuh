// THE L2 FETCH GRAIN, the caller's opt-in: a device's `cudaLimitMaxL2FetchGranularity` read and set -- see docs/specs/interface/l2-fetch-grain.md
#pragma once

#include <cstdint>

namespace fsla {

int64_t l2_fetch_grain(int64_t device);
void set_l2_fetch_grain(int64_t bytes, int64_t device);

}  // namespace fsla
