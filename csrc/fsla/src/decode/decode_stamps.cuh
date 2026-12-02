// THE DECODE STEP'S STAMPS, the host's half: the sites its visit stamps name, their names and each warp's role in a record
// (docs/specs/measurement/stamps.md, docs/specs/kernels/decode.md). The kernel (decode.cu's `VisitStamps`) stamps a visit's
// prologue, walk and finish where each begins; a record reads it by these.
#pragma once

#include <cstdint>
#include <string>

#include "common/stamp_rows.cuh"

namespace fsla {
namespace decode {
namespace sites {

//: a visit's parts a warp stamps where each begins, the sites the step's tracer marks (decode_kernel.cuh's `Phase`: kPhaseStage,
//: kPhaseWalk, kPhaseFold; a static_assert in decode.cu holds them): its prologue (the stage, the lists, the terms), its walk and its finish
enum Site : std::uint32_t { kPrologue = 0, kWalk = 1, kFinish = 2 };

//: every warp of a CTA runs every part of a visit: one role, the visit's
inline std::string role_of(std::int64_t /*warp*/) { return "visit"; }

inline void declare(warpline::host::Record& rec) {
  rec.name(kPrologue, "prologue");
  rec.name(kWalk, "walk");
  rec.name(kFinish, "finish");
}

}  // namespace sites
}  // namespace decode
}  // namespace fsla
