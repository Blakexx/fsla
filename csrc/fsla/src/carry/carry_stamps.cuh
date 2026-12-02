// THE CARRY'S STAMPS, the host's half: the sites its phase stamps name, their names, the row's capacity and each warp's role in a record
// (docs/specs/measurement/stamps.md, docs/specs/kernels/carry.md). The kernel (carry_kernel.cuh) stamps; a record reads it by these.
#pragma once

#include <cstdint>
#include <string>

#include "common/stamp_rows.cuh"

namespace fsla {
namespace carry {
namespace sites {

//: a warp's phase begins at its site's stamp, after the plan is read, and ends at the launch's end: the folds', the readout's, the supply's (the work
//: function's phases, measure/floors/carry_work.py)
enum Site : std::uint32_t { kFold = 1, kRead, kSupply };

//: FIXED by the CTA's layout (carry_entry.cuh's `kGroup`, a static_assert in carry_kernel.cuh holds them): a warpgroup's warps, the fold warpgroups before
//: the readout's
inline constexpr int kGroupWarps = 4;
inline constexpr int kFoldGroups = 2;

//: the role of a warp of the CTA, the work function's names
inline std::string role_of(std::int64_t warp) {
  if (warp < kGroupWarps * kFoldGroups) return "fold";
  return warp < kGroupWarps * (kFoldGroups + 1) ? "readout" : "supply";
}

inline void declare(warpline::host::Record& rec) {
  rec.name(kFold, "fold");
  rec.name(kRead, "read");
  rec.name(kSupply, "supply");
}

}  // namespace sites

}  // namespace carry
}  // namespace fsla
