// THE PRODUCER'S STAMPS, the host's half: the sites its phase stamps name, their names and each warp's role in a record
// (docs/specs/measurement/stamps.md, docs/specs/kernels/producer.md). The kernel (produce.cu) stamps; a record reads it by these.
#pragma once

#include <cstdint>
#include <string>

#include "common/stamp_rows.cuh"

namespace fsla {
namespace produce {
namespace sites {

enum Site : std::uint32_t { kLoad = 1, kWindow, kSolve, kEpilogue };

//: FIXED by produce.cuh's roles, no card's fact (a static_assert in produce.cu holds them): a warpgroup's warps, the math warpgroups
inline constexpr int kGroupWarps = 4;
//: FIXED by produce.cuh's roles, no card's fact (a static_assert in produce.cu holds it): the math warpgroups before the loader
inline constexpr int kMathGroups = 2;

inline std::string role_of(std::int64_t warp) {
  if (warp < kGroupWarps * kMathGroups) return "math " + std::to_string(warp / kGroupWarps);
  return "loader";
}

inline void declare(warpline::host::Record& rec) {
  rec.name(kLoad, "load");
  rec.name(kWindow, "window");
  rec.name(kSolve, "solve");
  rec.name(kEpilogue, "epilogue");
}

}  // namespace sites
}  // namespace produce
}  // namespace fsla
