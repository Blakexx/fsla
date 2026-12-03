// THE CARRY'S STAMPS: their sites, names, barriers and roles in a record, a row's capacity and the roles' probe
// (docs/specs/measurement/stamps.md, docs/specs/kernels/carry.md#the-stamps).
#pragma once

#include <cstdint>
#include <string>
#include <utility>

#include "common/stamp_rows.cuh"

namespace fsla {
namespace carry {
namespace sites {

//: FIXED by the CTA's layout (carry_form.cuh's `kRings`, `kReadRole`): a ring's barriers are named by its consumer, fold 0, fold 1, the readout
inline constexpr std::uint32_t kRings = 3;

//: a warp's phase, its regions, its named barriers and a ring's barriers (`+ ring`): docs/specs/kernels/carry.md#the-stamps
enum Site : std::uint32_t {
  kFold = 1,
  kRead,
  kSupply,
  kPrologue,
  kSetup,
  kEntry,
  kExit,
  kPublish,
  kSlot,
  kAdds,
  kClose,
  kImageReady,
  kImageRead,
  kFull,
  kEmpty = kFull + kRings,
  kCopies = kEmpty + kRings,
};

//: FIXED by the CTA's layout (a static_assert in carry_kernel.cuh holds it): a warpgroup's warps
inline constexpr int kGroupWarps = 4;
//: FIXED by the CTA's layout (a static_assert in carry_kernel.cuh holds it): the fold warpgroups, before the readout's and the supply's
inline constexpr int kFoldGroups = 2;
//: FIXED by warpline's kinds, no card's fact: a region's begin and its end, the first two kinds warpline leaves its user
inline constexpr std::uint32_t kRegionBegin = warpline::kUser, kRegionEnd = warpline::kUser + 1;

//: AN ENTRY'S ID by its kind and site
constexpr std::uint32_t begin(std::uint32_t site) { return warpline::id(kRegionBegin, site); }

constexpr std::uint32_t end(std::uint32_t site) { return warpline::id(kRegionEnd, site); }

constexpr std::uint32_t wait_begin(std::uint32_t site) {
  return warpline::id(warpline::kWaitBegin, site);
}

constexpr std::uint32_t wait_end(std::uint32_t site) {
  return warpline::id(warpline::kWaitEnd, site);
}

constexpr std::uint32_t arrive(std::uint32_t site) { return warpline::id(warpline::kArrive, site); }

//: FIXED by the stamps, no card's fact: the windows a call stamps the detail of, its middle ones (every window of the design's 64 is too heavy to store)
inline constexpr int kDetailWindows = 8;
//: FIXED by the stamps, no card's fact: a warp's row past warpline's head -- its edges and at most about 75 a detailed window
inline constexpr std::uint32_t kStampCap = 1024;

#if defined(__CUDACC__)
//: A WARP'S PROBE at its parked cursor's slot (carry_form.cuh's `stamp_at`): a call is a group, the cursor resumed, stamped and parked; none past
//: the row's room for a group and the launch's end (`kRoom`)
struct Probe {
  static constexpr std::uint32_t kRoom = 4 + 2;
  std::uint32_t slot;
  bool on = true;

  //: window `w` of the call's `windows`: whether its groups stamp (`kDetailWindows` of the middle ones)
  __device__ __forceinline__ void window(int w, int windows) {
    const int first = windows > kDetailWindows ? (windows - kDetailWindows) / 2 : 0;
    on = static_cast<unsigned>(w - first) < static_cast<unsigned>(kDetailWindows);
  }

  template <class... Id>
  __device__ __forceinline__ void at(Id... ids) const {
    static_assert(sizeof...(Id) + 2 <= kRoom, "a probe's group is at most its room's stamps");
    using Cursor = warpline::Cursor<kStampCap>;
    auto* const parked = reinterpret_cast<Cursor::Parked*>(__cvta_shared_to_generic(slot));
    Cursor cursor;
    cursor.resume(parked);
    if (on && cursor.n + kRoom <= kStampCap) (cursor.stamp(ids), ...);
    cursor.park(parked);
  }

  //: between a named barrier's wait and its end's stamp (warpline's stamping guide)
  __device__ __forceinline__ void after_barrier() const { warpline::after_wait(); }
};
#endif

//: a probe's call, the stamped variant's alone: in the shipped build even a call that does nothing moves ptxas's allocation
#if FSLA_STAMPED
#define FSLA_CARRY_STAMP(...) __VA_ARGS__
#else
#define FSLA_CARRY_STAMP(...) static_cast<void>(0)
#endif

inline std::string role_of(std::int64_t warp) {
  if (warp < kGroupWarps * kFoldGroups) return "fold";
  if (warp < kGroupWarps * (kFoldGroups + 1)) return "readout";
  return "supply";
}

inline void declare(warpline::host::Record& rec) {
  rec.name(kFold, "fold");
  rec.name(kRead, "read");
  rec.name(kSupply, "supply");
  const std::pair<Site, const char*> regions[] = {
      {kPrologue, "prologue"}, {kSetup, "setup"}, {kEntry, "entry"}, {kExit, "exit"},
      {kPublish, "publish"},   {kSlot, "slot"},   {kAdds, "adds"},   {kClose, "close"}};
  for (const auto& [site, name] : regions) {
    rec.name(begin(site), std::string(name) + ".begin");
    rec.name(end(site), std::string(name) + ".end");
  }
  constexpr std::uint32_t kImageWarps = kGroupWarps * (kFoldGroups + 1);
  rec.name(kImageReady, "image_ready");
  rec.name(kImageRead, "image_read");
  rec.barrier("image_ready", kImageWarps);
  rec.barrier("image_read", kImageWarps);
  const char* const rings[kRings] = {"fold0", "fold1", "read"};
  for (std::uint32_t r = 0; r < kRings; ++r) {
    const std::string ring = rings[r];
    rec.name(kFull + r, "full." + ring);
    rec.name(kEmpty + r, "empty." + ring);
    rec.name(kCopies + r, "copies." + ring);
    //: a full slot's hand-over stamped, its copies' landing not; an empty slot's four releases; the copies' landing alone
    rec.barrier("full." + ring, 2, 1);
    rec.barrier("empty." + ring, kGroupWarps);
    rec.barrier("copies." + ring, 0);
  }
}

}  // namespace sites
}  // namespace carry
}  // namespace fsla
