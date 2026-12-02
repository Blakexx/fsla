// THE PREFILL'S READOUT'S STAMPS, the host's half: its site, its name and each warp's role in a record -- docs/specs/measurement/stamps.md
#pragma once

#include <cstdint>
#include <string>

#include "common/stamp_rows.cuh"

namespace fsla {
namespace readout {
namespace sites {

//: a warp's one phase, its stream of the CTA's tokens, begins at its site's stamp
enum Site : std::uint32_t { kStream = 1 };

//: every warp streams: one role
inline std::string role_of(std::int64_t) { return "warp"; }

inline void declare(warpline::host::Record& rec) { rec.name(kStream, "stream"); }

}  // namespace sites
}  // namespace readout
}  // namespace fsla
