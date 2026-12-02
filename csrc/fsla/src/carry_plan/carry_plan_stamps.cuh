// THE PLANNING LAUNCH'S STAMPS, the host's half: the sites its phase stamps name, their names and each CTA's role in a record
// (docs/specs/measurement/stamps.md, docs/specs/kernels/planning-launch.md). The kernel (carry_plan_kernel.cuh) stamps; a record
// reads it by these.
#pragma once

#include <cstdint>
#include <string>

#include "common/stamp_rows.cuh"

namespace fsla {
namespace carry_plan {
namespace sites {

//: a warp's phase begins at its site's stamp and ends at its next: the search's in its order, then a writer's
enum Site : std::uint32_t {
  kCell = 1,
  kKeys,
  kChunks,
  kEntries,
  kBoxes,
  kLeast,
  kStage,
  kWait,
  kWrite
};

//: the search's phases a warp stamps, the most a CTA's warp stamps (a writer's three)
inline constexpr std::uint32_t kSearchPhases = kLeast - kCell + 1;

//: CTA 0 the search, every other a writer
inline std::string role_of(std::int64_t cta) { return cta == 0 ? "search" : "writers"; }

inline void declare(warpline::host::Record& rec) {
  rec.name(kCell, "cell");
  rec.name(kKeys, "keys");
  rec.name(kChunks, "chunks");
  rec.name(kEntries, "entries");
  rec.name(kBoxes, "boxes");
  rec.name(kLeast, "least");
  rec.name(kStage, "stage");
  rec.name(kWait, "wait");
  rec.name(kWrite, "write");
}

}  // namespace sites
}  // namespace carry_plan
}  // namespace fsla
