// csrc/fsla/src/common/stamp_rows.cuh -- WHAT THE STAMPED VARIANT KEEPS OF ITS OWN: the rows a stamped run binds and where a
// launch's warps find theirs. A kernel stamps with warpline's recorder itself (`warpline::Cursor`, `mark`, `stamp`): its
// launch edges, its regions, its asynchronous operations; it declares only its row's capacity. See docs/specs/measurement/stamps.md
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "warpline/entry.hpp"
#include "warpline/host.hpp"
#if defined(__CUDACC__)
#include "warpline/stamp.cuh"
#endif

#if !defined(FSLA_STAMPED)
#error \
    "FSLA_STAMPED is the build's switch (//csrc/fsla:trace_switch, from --//:stamped): every unit compiles with it"
#endif

namespace fsla {
namespace stamp_rows {

//: A WARP'S ROW IN ENTRIES: warpline's head and the `cap` entries its kernel declares (`kStampCap`)
constexpr int64_t stride(uint32_t cap) { return warpline::kHead + cap; }

//: ONE STAMPED LAUNCH: its kernel's name, its first row, its CTAs, its warps a CTA, its rows' capacity and its unit (the unit's
//: row base, one a unit, which a copy before the launch points at its rows)
struct Launch {
  std::string kernel;
  int64_t first, blocks, warps;
  uint32_t cap;
  const void* unit;
};

//: HOW A STAMPED LAUNCH'S HOST SITE IS REACHED: LIVE, its rows bound on its stream just before it; HOLDING, a held call's first
//: pass, its rows bound and it not launched; PLAYING, the held call's second pass, it launched on the rows its first pass bound
enum class Pass { kLive, kHolding, kPlaying };

//: THE BOUND ENTRIES: the device buffer a stamped run handed in, how many entries it holds, the next free one, the launches so
//: far; the pass a launch is reached in, the first launch of the held call and how many of its launches its second pass reached
struct Bound {
  warpline::Entry* entries = nullptr;
  int64_t capacity = 0, next = 0;
  std::vector<Launch> launches;
  Pass pass = Pass::kLive;
  std::size_t held = 0, played = 0;
};

inline Bound& bound() {
  static Bound b;
  return b;
}

//: A STAMPED LAUNCH'S ROWS: the next `blocks * warps` rows of `stride(cap)` entries, refused when no buffer is bound or it is full
inline warpline::Entry* take(const char* kernel, int64_t blocks, int64_t warps, uint32_t cap,
                             const void* unit) {
  Bound& b = bound();
  if (b.entries == nullptr)
    throw std::runtime_error(
        std::string("the stamped variant launched ") + kernel
        + " with no stamp rows bound: it is built for a stamped run alone (fsla_trace_bind first)");
  const int64_t need = blocks * warps * stride(cap);
  if (b.next + need > b.capacity)
    throw std::runtime_error("the bound stamp rows hold " + std::to_string(b.capacity)
                             + " entries; " + kernel + " needs " + std::to_string(need)
                             + " past the " + std::to_string(b.next) + " taken");
  b.launches.push_back(Launch{kernel, b.next, blocks, warps, cap, unit});
  warpline::Entry* const at = b.entries + b.next;
  b.next += need;
  return at;
}

//: THE RUN'S ENTRIES: `capacity` zeroed entries on the device; the launches before are forgotten, and a held call with them
inline void bind_rows(warpline::Entry* entries, int64_t capacity) {
  Bound& b = bound();
  b.entries = entries;
  b.capacity = capacity;
  b.next = 0;
  b.launches.clear();
  b.pass = Pass::kLive;
  b.held = b.played = 0;
}

//: WHAT A STAMPED LAUNCH'S HOST SITE DOES: copy `base` into its unit's row base on its stream (`copy`), then launch (`launch`)
struct Site {
  warpline::Entry* base;
  bool copy, launch;
};

//: A STAMPED LAUNCH REACHED (docs/specs/measurement/stamps.md#bound-before-the-first-launch): live, its rows taken and copied
//: before it; in a held call's first pass, taken and copied and the launch not made (a unit twice in one held call refused: its
//: row base is one constant, so its second copy would move the first launch's rows); in its second pass, launched on the rows
//: its first pass took, nothing copied, refused where it is not the launch the first pass reached at its place
inline Site reach(const char* kernel, int64_t blocks, int64_t warps, uint32_t cap,
                  const void* unit) {
  Bound& b = bound();
  if (b.pass == Pass::kPlaying) {
    if (b.held + b.played >= b.launches.size())
      throw std::runtime_error(std::string("the held call's second pass launched ") + kernel
                               + " past the " + std::to_string(b.launches.size() - b.held)
                               + " launches its first pass bound");
    const Launch& l = b.launches[b.held + b.played];
    if (l.kernel != kernel || l.blocks != blocks || l.warps != warps || l.cap != cap
        || l.unit != unit)
      throw std::runtime_error(std::string("the held call's second pass launched ") + kernel
                               + " where its first pass bound " + l.kernel
                               + ": the two passes are not one call's");
    ++b.played;
    return Site{b.entries + l.first, false, true};
  }
  if (b.pass == Pass::kHolding)
    for (std::size_t i = b.held; i < b.launches.size(); ++i)
      if (b.launches[i].unit == unit)
        throw std::runtime_error(std::string("a held call launches ") + kernel
                                 + "'s unit twice: its row base is one constant");
  return Site{take(kernel, blocks, warps, cap, unit), true, b.pass == Pass::kLive};
}

//: A HELD CALL'S FIRST PASS BEGUN: false where one is under way (the caller is one of its parts, and runs in its passes)
inline bool hold() {
  Bound& b = bound();
  if (b.pass != Pass::kLive) return false;
  b.pass = Pass::kHolding;
  b.held = b.launches.size();
  b.played = 0;
  return true;
}

//: THE HELD CALL'S SECOND PASS BEGUN, after its first
inline void play() {
  Bound& b = bound();
  if (b.pass != Pass::kHolding)
    throw std::runtime_error("a held call's second pass follows its first");
  b.pass = Pass::kPlaying;
}

//: THE HELD CALL DONE: every launch its first pass bound launched by its second, and launches live again
inline void done() {
  Bound& b = bound();
  if (b.pass != Pass::kPlaying || b.held + b.played != b.launches.size())
    throw std::runtime_error("a held call is done when its second pass has launched the "
                             + std::to_string(b.launches.size() - b.held)
                             + " launches its first bound, " + std::to_string(b.played)
                             + " launched");
  b.pass = Pass::kLive;
}

//: THE LAUNCHES SINCE THE BIND, one `kernel first blocks warps cap` line each (`first` in entries), in the order they ran
inline std::string launches() {
  std::string out;
  for (const Launch& l : bound().launches)
    out += l.kernel + " " + std::to_string(l.first) + " " + std::to_string(l.blocks) + " "
           + std::to_string(l.warps) + " " + std::to_string(l.cap) + "\n";
  return out;
}

//: THE ENTRIES A RUN OF THESE LAUNCHES NEEDS, from `launches()`'s `(blocks, warps, cap)` of each
constexpr int64_t entries_for(int64_t blocks, int64_t warps, uint32_t cap) {
  return blocks * warps * stride(cap);
}

//: ONE LAUNCH'S RECORD, written into the run `warpline run --stamps` started (false where none did): each warp's row from
//: `entries` (the bound buffer's host copy), a lane a warp `cta<b>/warp<w>` that stamped (a warp that left at its entry
//: stamps nothing, and a CTA none of whose warps stamped is refused), and its plain twin's time beside its own, in one unit.
//: `declare(rec, kernel)` names the kernel's regions, barriers and operations on the record (warpline's `rec.name`, `barrier`,
//: `operation`); a kernel that stamps its launch edges alone declares nothing. `role(kernel, cta, warp)` is a warp's lane's role
//: (its work function's, by warp or by CTA; `"warp"` for one role: docs/specs/measurement/stamps.md).
template <class Declare, class Role>
inline bool write_record(const warpline::Entry* entries, int64_t launch, const std::string& name,
                         double plain, double recorded, Declare declare, Role role) {
  const Bound& b = bound();
  if (launch < 0 || launch >= static_cast<int64_t>(b.launches.size()))
    throw std::runtime_error("launch " + std::to_string(launch) + " of the "
                             + std::to_string(b.launches.size()) + " since the bind");
  const Launch& l = b.launches[launch];
  warpline::host::Record rec;
  rec.variant("stamped");
  rec.twin(plain, recorded);
  rec.source("kernel", l.kernel);
  declare(rec, l.kernel);
  for (int64_t cta = 0; cta < l.blocks; ++cta) {
    bool stamped = false;
    for (int64_t warp = 0; warp < l.warps; ++warp) {
      const warpline::Entry* const row = entries + l.first + (cta * l.warps + warp) * stride(l.cap);
      if (row[0].word == 0) continue;  // a warp that closed no row stamped nothing
      stamped = true;
      rec.add_row("cta" + std::to_string(cta), "warp" + std::to_string(warp),
                  role(l.kernel, cta, warp), row, l.cap);
    }
    if (!stamped)
      throw std::runtime_error(l.kernel + "'s CTA " + std::to_string(cta)
                               + " has no stamped warp: the rows are not this launch's");
  }
  return rec.write_to_run(name);
}

#if defined(__CUDACC__)
namespace {

#if FSLA_STAMPED
//: THIS UNIT'S ROWS, the running launch's
__constant__ warpline::Entry* unit_rows;

//: THIS WARP'S CURSOR over its row of the running launch, `Cap` its kernel's declared capacity; the entry passes its
//: `blockIdx`, `gridDim`, `blockDim` and `threadIdx`
template <uint32_t Cap>
__device__ __forceinline__ warpline::Cursor<Cap> warp_cursor(uint3 block, dim3 grid, dim3 block_dim,
                                                             uint3 thread) {
  const uint32_t cta = block.x + grid.x * (block.y + grid.y * block.z);
  warpline::Cursor<Cap> c;
  c.bind(unit_rows, cta * ((block_dim.x + 31) / 32) + thread.x / 32);
  return c;
}

//: THE SAME CURSOR reading the indices itself: the carry's entry until its pass takes the indices as arguments
template <uint32_t Cap>
__device__ __forceinline__ warpline::Cursor<Cap> warp_cursor() {
  const uint32_t cta = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
  warpline::Cursor<Cap> c;
  c.bind(unit_rows, cta * ((blockDim.x + 31) / 32) + threadIdx.x / 32);
  return c;
}
#endif

//: THE LAUNCH'S ROWS, bound on its stream before it or before its held call's first launch (`reach`): whether its site launches
//: it now, always in the shipped build
[[nodiscard]] inline bool bind(cudaStream_t stream, const char* kernel, dim3 grid, int threads,
                               uint32_t cap) {
#if FSLA_STAMPED
  const Site site = reach(kernel, static_cast<int64_t>(grid.x) * grid.y * grid.z,
                          (threads + 31) / 32, cap, static_cast<const void*>(&unit_rows));
  if (site.copy) {
    const cudaError_t e = cudaMemcpyToSymbolAsync(unit_rows, &site.base, sizeof site.base, 0,
                                                  cudaMemcpyHostToDevice, stream);
    if (e != cudaSuccess)
      throw std::runtime_error(std::string("binding the stamp rows: ") + cudaGetErrorString(e));
  }
  return site.launch;
#else
  (void)stream, (void)kernel, (void)grid, (void)threads, (void)cap;
  return true;
#endif
}

}  // namespace
#endif  // __CUDACC__
}  // namespace stamp_rows
}  // namespace fsla
