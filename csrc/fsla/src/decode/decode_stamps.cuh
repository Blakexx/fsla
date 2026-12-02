// THE DECODE STEP'S STAMPS, the host's half: the sites a visit's stamps name, their names and each warp's role in a record
// (docs/specs/measurement/stamps.md, docs/specs/kernels/decode.md).
#pragma once

#include <cstdint>
#include <string>

#include "common/stamp_rows.cuh"

namespace fsla {
namespace decode {
namespace sites {

//: where a visit's prologue, walk and finish begin: the step's tracer's sites (decode_kernel.cuh `Phase`, held by decode.cu)
enum Site : std::uint32_t { kPrologue = 0, kWalk = 1, kFinish = 2 };

//: every warp runs every part of a visit: one role
inline std::string role_of(std::int64_t /*warp*/) { return "visit"; }

inline void declare(warpline::host::Record& rec) {
  rec.name(kPrologue, "prologue");
  rec.name(kWalk, "walk");
  rec.name(kFinish, "finish");
}

}  // namespace sites
}  // namespace decode
}  // namespace fsla
