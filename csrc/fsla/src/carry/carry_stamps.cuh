// THE CARRY'S STAMPS, the host's half: the sites its phase stamps name, their names and each warp's role in a record
// (docs/specs/measurement/stamps.md, docs/specs/kernels/carry.md). The kernel (carry_kernel.cuh) stamps; a record reads it by these.
#pragma once

#include <cstdint>
#include <string>

#include "common/stamp_rows.cuh"

namespace fsla {
namespace carry {
namespace sites {

//: a warp's phase begins at its site's stamp, after the plan is read, and ends at the launch's end
enum Site : std::uint32_t { kFold = 1, kRead, kSupply };

//: FIXED by the CTA's layout (a static_assert in carry_kernel.cuh holds it): a warpgroup's warps
inline constexpr int kGroupWarps = 4;
//: FIXED by the CTA's layout (a static_assert in carry_kernel.cuh holds it): the fold warpgroups, before the readout's and the supply's
inline constexpr int kFoldGroups = 2;

inline std::string role_of(std::int64_t warp) {
  if (warp < kGroupWarps * kFoldGroups) return "fold";
  if (warp < kGroupWarps * (kFoldGroups + 1)) return "readout";
  return "supply";
}

inline void declare(warpline::host::Record& rec) {
  rec.name(kFold, "fold");
  rec.name(kRead, "read");
  rec.name(kSupply, "supply");
}

}  // namespace sites
}  // namespace carry
}  // namespace fsla
