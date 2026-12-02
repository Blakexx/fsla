// THE INTRA'S STAMPS, the host's half: its sites, their names and each warp's role in a record -- docs/specs/measurement/stamps.md
#pragma once

#include <cstdint>
#include <string>

#include "common/stamp_rows.cuh"

namespace fsla {
namespace intra {
namespace sites {

//: a warp's phase begins at its site's stamp and ends at its next: the producer's load; a consumer's trips, then its adds
enum Site : std::uint32_t { kLoad = 1, kTrips, kAdds };

//: FIXED by intra_kernel.cuh's roles, no card's fact (intra_arm.cuh's static_assert): a warpgroup's warps
inline constexpr int kGroupWarps = 4;
//: FIXED by intra_kernel.cuh's roles, no card's fact: the consumer warpgroups before the producer
inline constexpr int kConsumerGroups = 2;

inline std::string role_of(std::int64_t warp) {
  if (warp < kGroupWarps * kConsumerGroups) return "consumer " + std::to_string(warp / kGroupWarps);
  return "producer";
}

inline void declare(warpline::host::Record& rec) {
  rec.name(kLoad, "load");
  rec.name(kTrips, "trips");
  rec.name(kAdds, "adds");
}

}  // namespace sites
}  // namespace intra
}  // namespace fsla
