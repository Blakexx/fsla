// csrc/fsla/src/common/stamp_rows.cuh -- WHAT THE STAMPED VARIANT KEEPS OF ITS OWN: the rows a stamped run binds and where a
// launch's warps find theirs. A kernel stamps with warpline's recorder itself (`warpline::Cursor`, `mark`, `stamp`): its
// launch edges, its regions, its asynchronous operations; it declares only its row's capacity. See docs/specs/measurement/stamps.md
#pragma once

#include <cuda_runtime.h>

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

//: ONE STAMPED LAUNCH: its kernel's name, its first row, its CTAs, its warps a CTA and its rows' capacity
struct Launch {
  std::string kernel;
  int64_t first, blocks, warps;
  uint32_t cap;
};

//: THE BOUND ENTRIES: the device buffer a stamped run handed in, how many entries it holds, the next free one, the launches so far
struct Bound {
  warpline::Entry* entries = nullptr;
  int64_t capacity = 0, next = 0;
  std::vector<Launch> launches;
};

inline Bound& bound() {
  static Bound b;
  return b;
}

//: A STAMPED LAUNCH'S ROWS: the next `blocks * warps` rows of `stride(cap)` entries, refused when no buffer is bound or it is full
inline warpline::Entry* take(const char* kernel, int64_t blocks, int64_t warps, uint32_t cap) {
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
  b.launches.push_back(Launch{kernel, b.next, blocks, warps, cap});
  warpline::Entry* const at = b.entries + b.next;
  b.next += need;
  return at;
}

//: THE RUN'S ENTRIES: `capacity` zeroed entries on the device; the launches before are forgotten
inline void bind_rows(warpline::Entry* entries, int64_t capacity) {
  Bound& b = bound();
  b.entries = entries;
  b.capacity = capacity;
  b.next = 0;
  b.launches.clear();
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
//: `operation`); a kernel that stamps its launch edges alone declares nothing. `role(kernel, warp)` is the role a warp's lane
//: carries in the record (the roles a kernel's work function names its phases by; `"warp"` for a kernel with one role).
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
      rec.add_row("cta" + std::to_string(cta), "warp" + std::to_string(warp), role(l.kernel, warp),
                  row, l.cap);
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

//: THIS WARP'S CURSOR over its row of the running launch, `Cap` its kernel's declared capacity
template <uint32_t Cap>
__device__ __forceinline__ warpline::Cursor<Cap> warp_cursor() {
  const uint32_t cta = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
  warpline::Cursor<Cap> c;
  c.bind(unit_rows, cta * ((blockDim.x + 31) / 32) + threadIdx.x / 32);
  return c;
}
#endif

//: THE LAUNCH'S ROWS, bound on its stream before it
inline void bind(cudaStream_t stream, const char* kernel, dim3 grid, int threads, uint32_t cap) {
#if FSLA_STAMPED
  warpline::Entry* const base =
      take(kernel, static_cast<int64_t>(grid.x) * grid.y * grid.z, (threads + 31) / 32, cap);
  const cudaError_t e =
      cudaMemcpyToSymbolAsync(unit_rows, &base, sizeof base, 0, cudaMemcpyHostToDevice, stream);
  if (e != cudaSuccess)
    throw std::runtime_error(std::string("binding the stamp rows: ") + cudaGetErrorString(e));
#else
  (void)stream, (void)kernel, (void)grid, (void)threads, (void)cap;
#endif
}

}  // namespace
#endif  // __CUDACC__
}  // namespace stamp_rows
}  // namespace fsla
