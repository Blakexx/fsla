// csrc/fsla/src/common/trace.h -- THE STAMPED VARIANT'S HOST HALF: the build's switch, the stamp rows a stamped run binds, each
// stamped launch's place in them, and a launch's record written by warpline's host writer. Plain C++17 (the registration unit
// and the kernels' units both read it); the device half is trace.cuh. See docs/internals/common/trace.md
#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "warpline/entry.hpp"
#include "warpline/host.hpp"

#if !defined(FSLA_STAMPED)
#error \
    "FSLA_STAMPED is the build's switch (//csrc/fsla:trace_switch, from --//:stamped): every unit compiles with it"
#endif

namespace fsla {
namespace trace {

//: THE BUILD'S SWITCH: the stamped variant (`--//:stamped`) or the shipped build -- see docs/internals/common/trace.md#switch
inline constexpr bool kStamped = FSLA_STAMPED != 0;

//: A WARP'S ROW: the launch's two edges, each a mark (a stamp and its tie), at fixed slots -- see docs/internals/common/trace.md#rows
inline constexpr uint32_t kCap = 4;

//: ONE STAMPED LAUNCH: its kernel's name, its first row, its CTAs and its warps a CTA
struct Launch {
  std::string kernel;
  int64_t first, blocks, warps;
};

//: THE BOUND ROWS: the device buffer a stamped run handed in, how many rows it holds, the next free one, the launches so far
struct Bound {
  warpline::Entry* rows = nullptr;
  int64_t capacity = 0, next = 0;
  std::vector<Launch> launches;
};

inline Bound& bound() {
  static Bound b;
  return b;
}

//: A STAMPED LAUNCH'S ROWS: the next `blocks * warps` rows, refused when no buffer is bound or it is full -- see docs/internals/common/trace.md#rows
inline warpline::Entry* take(const char* kernel, int64_t blocks, int64_t warps) {
  Bound& b = bound();
  if (b.rows == nullptr)
    throw std::runtime_error(
        std::string("the stamped variant launched ") + kernel
        + " with no stamp rows bound: it is built for a stamped run alone (fsla_trace_bind first)");
  if (b.next + blocks * warps > b.capacity)
    throw std::runtime_error("the bound stamp rows hold " + std::to_string(b.capacity) + "; "
                             + kernel + " needs " + std::to_string(blocks * warps) + " past the "
                             + std::to_string(b.next) + " taken");
  b.launches.push_back(Launch{kernel, b.next, blocks, warps});
  warpline::Entry* const at = b.rows + b.next * kCap;
  b.next += blocks * warps;
  return at;
}

//: THE RUN'S ROWS: `capacity` rows of `kCap` entries on the device, zeroed by the caller; the launches before are forgotten
inline void bind_rows(warpline::Entry* rows, int64_t capacity) {
  if (!kStamped)
    throw std::runtime_error("fsla_trace_bind is the stamped variant's (--//:stamped)");
  Bound& b = bound();
  b.rows = rows;
  b.capacity = capacity;
  b.next = 0;
  b.launches.clear();
}

//: THE LAUNCHES SINCE THE BIND, one `kernel first blocks warps` line each, in the order they ran
inline std::string launches() {
  std::string out;
  for (const Launch& l : bound().launches)
    out += l.kernel + " " + std::to_string(l.first) + " " + std::to_string(l.blocks) + " "
           + std::to_string(l.warps) + "\n";
  return out;
}

//: ONE LAUNCH'S RECORD, written into the run `warpline run --stamps` started (false where none did): its warps' rows from
//: `rows`, the bound buffer's host copy, a lane a warp `cta<b>/warp<w>` that stamped (a warp that left at its entry stamps
//: nothing, and a CTA none of whose warps stamped is refused), and its plain twin's time beside its own, in one unit
//: -- see docs/internals/common/trace.md#record
inline bool write_record(const warpline::Entry* rows, int64_t launch, const std::string& name,
                         double plain, double recorded) {
  const Bound& b = bound();
  if (launch < 0 || launch >= static_cast<int64_t>(b.launches.size()))
    throw std::runtime_error("launch " + std::to_string(launch) + " of the "
                             + std::to_string(b.launches.size()) + " since the bind");
  const Launch& l = b.launches[launch];
  warpline::host::Record rec;
  rec.variant("stamped");
  rec.twin(plain, recorded);
  rec.source("kernel", l.kernel);
  for (int64_t cta = 0; cta < l.blocks; ++cta) {
    bool stamped = false;
    for (int64_t warp = 0; warp < l.warps; ++warp) {
      const warpline::Entry* const row = rows + (l.first + cta * l.warps + warp) * kCap;
      uint32_t issued = 0;
      for (uint32_t i = 0; i < kCap; ++i)
        if (warpline::kind_of(row[i].event) != warpline::kNone) issued = i + 1;
      if (issued == 0) continue;
      stamped = true;
      rec.add_row("cta" + std::to_string(cta), "warp" + std::to_string(warp), "warp", row, issued,
                  kCap);
    }
    if (!stamped)
      throw std::runtime_error(l.kernel + "'s CTA " + std::to_string(cta)
                               + " has no stamped warp: the rows are not this launch's");
  }
  return rec.write_to_run(name);
}

}  // namespace trace
}  // namespace fsla
