// the extension's freshness fact -- see docs/specs/build/device-stamp.md
#pragma once

#include <cstdint>

namespace fsla {

int64_t csrc_build_stamp();                // the csrc content hash, read back off the device
double sm_clock_ghz(int64_t spin_cycles);  // the SM's effective clock under load, off the device

}  // namespace fsla
