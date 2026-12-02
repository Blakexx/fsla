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

//: the waits, the copies and the regions, each in intra_kernel.cuh's order (`Wait`, `Copy`, `Region`) from its first site
enum WaitSite : std::uint32_t {
  kFirstWait = 4,
  kReaders = kFirstWait,
  kFull,
  kEmpty,
  kTurn0,
  kTurn1,
  kSteps
};

enum CopySite : std::uint32_t { kFirstCopy = kSteps + 1, kReadersCopy = kFirstCopy, kPieceCopy };

enum RegionSite : std::uint32_t {
  kFirstRegion = kPieceCopy + 1,
  kTrip = kFirstRegion,
  kLevel,
  kValue,
  kFactors
};

//: a region's begin and end, warpline's user kinds
inline constexpr std::uint32_t kRegionBegin = warpline::kUser, kRegionEnd = warpline::kUser + 1;
//: FIXED by intra_kernel.cuh's ring: a slot's empty barrier completes on every consumer warp's release, a turn on both consumers' warps
inline constexpr std::uint32_t kConsumerWarps = 8;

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
  const char* const waits[] = {"readers", "full", "empty", "turn0", "turn1", "steps"};
  for (std::uint32_t w = kReaders; w <= kSteps; ++w) rec.name(w, waits[w - kFirstWait]);
  const char* const regions[] = {"trip", "level", "value", "factors"};
  for (std::uint32_t r = kTrip; r <= kFactors; ++r) {
    rec.name(warpline::id(kRegionBegin, r), std::string(regions[r - kFirstRegion]) + ".begin");
    rec.name(warpline::id(kRegionEnd, r), std::string(regions[r - kFirstRegion]) + ".end");
  }
  rec.operation("readers_copy", kReadersCopy, "readers");
  rec.operation("piece_copy", kPieceCopy, "full");
  rec.barrier("empty", kConsumerWarps);
  rec.barrier("turn0", kConsumerWarps);
  rec.barrier("turn1", kConsumerWarps);
  rec.barrier("steps", 0);
}

}  // namespace sites
}  // namespace intra
}  // namespace fsla
