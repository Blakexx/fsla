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

//: FIXED by produce.cuh's barriers (a static_assert in produce_arm.cuh): the ring's most stages, a stage's FULL its slot and its
//: EMPTY past them, then the CTA's two rendezvous and a math warpgroup's bias row's; a barrier's site its number past `kBarriers`
inline constexpr std::uint32_t kRingStages = 8;
inline constexpr std::uint32_t kStart = 2 * kRingStages, kExit = kStart + 1, kBias = kStart + 2;
inline constexpr std::uint32_t kBarriers = 16, kCopies = kBarriers + kBias + 2;
//: FIXED by the perf cells and the clock read, no card's fact: the stages a warp's row holds (`kStampCap`: their 20 with room),
//: and the cycles a rendezvous' end may precede its last begin's stamp (warpline's skew)
inline constexpr std::uint32_t kRowStages = 64, kSkew = 32;

//: FIXED by produce.cuh's roles, no card's fact (static_asserts in produce_arm.cuh): a warpgroup's warps, the math warpgroups
//: before the loader's, a CTA's warps
inline constexpr int kGroupWarps = 4, kMathGroups = 2;
inline constexpr int kWarps = kGroupWarps * (kMathGroups + 1);

inline std::string role_of(std::int64_t warp) {
  if (warp < kGroupWarps * kMathGroups) return "math " + std::to_string(warp / kGroupWarps);
  return "loader";
}

inline void declare(warpline::host::Record& rec) {
  rec.name(kLoad, "load");
  rec.name(kWindow, "window");
  rec.name(kSolve, "solve");
  rec.name(kEpilogue, "epilogue");
  //: a FULL released by its copies' landing (an operation), an EMPTY by every math warp
  for (std::uint32_t s = 0; s < kRingStages; ++s) {
    const std::string full = "full" + std::to_string(s), empty = "empty" + std::to_string(s);
    rec.name(kBarriers + s, full);
    rec.name(kBarriers + kRingStages + s, empty);
    rec.barrier(empty, kGroupWarps * kMathGroups);
    rec.operation("copy" + std::to_string(s), kCopies + s, full);
  }
  rec.name(kBarriers + kStart, "start");
  rec.rendezvous("start", kWarps, kSkew);
  rec.name(kBarriers + kExit, "exit");
  rec.rendezvous("exit", kWarps, kSkew);
  for (int g = 0; g < kMathGroups; ++g) {
    const std::string bias = "bias" + std::to_string(g);
    rec.name(kBarriers + kBias + static_cast<std::uint32_t>(g), bias);
    rec.rendezvous(bias, kGroupWarps, kSkew);
  }
}

}  // namespace sites
}  // namespace produce
}  // namespace fsla
