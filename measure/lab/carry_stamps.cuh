// measure/lab/carry_stamps.cuh -- THE CARRY'S STAMPED CTA: the library's CTA (`carry_cta`) between every warp's launch entry and exit marks (the
// lab's warpline stamps), and its plain twin under `WarpSpan`. The carry's part harnesses (`carry_fold`, `carry_read`) time and trace their CTA
// through it, so each component's stamped row is one form. see docs/lab/carry_read.md#stamped
#pragma once

#include <string>
#include <vector>

#include "lab.cuh"
#include "carry/carry_kernel.cuh"

namespace carry_stamps {

namespace ce = fsla::carry::entry;

//: THE STAMPS' SITES (warpline's phase sites): a warp's launch entry and exit
constexpr uint32_t kSites = 0xc000u, kEntry = 0, kExit = 1;
//: the traced row's rows, a device symbol so no role holds its address across its loops
__device__ unsigned long long* g_rows;

//: A WARP'S ROW BOUND from an opaque thread index (`Trace::bind`'s, made here): the roles' own lane and warp facts are formed apart from it, so none
//: is held across the roles from the entry's mark (held, they spill the supply's 64)
template <bool TRACE>
__device__ __forceinline__ void bound(lab::Trace<TRACE>& tr, uint32_t after) {
  if constexpr (TRACE) {
    const int thread = ::denseref::ops::opaque(static_cast<int>(threadIdx.x));
    tr.row.to = reinterpret_cast<warpline::Entry*>(
        g_rows + static_cast<long long>(blockIdx.x * (ce::kThreads / 32) + thread / 32) * lab::Trace<true>::kRow + 32);
    tr.row.n = after;
    tr.row.mine = (thread & 31) == 0;
  }
}

//: THE STAMPED VARIANT'S CLOCK, `WarpSpan`'s words stored as read (`end` 0 the start, 1 the end) by an opaque thread index: a start held across the
//: roles spills the supply's 64 beside the stamps
__device__ __forceinline__ void clocked(long long* times, int end) {
  const long long t = clock64();
  const int thread = ::denseref::ops::opaque(static_cast<int>(threadIdx.x));
  if ((thread & 31) == 0) times[2 * (blockIdx.x * (ce::kThreads / 32) + thread / 32) + end] = t;
}

//: THE CTA, its stamped variant (`TRACE`) marking every warp's launch entry and exit -- each mark's row bound where it is made, so no register
//: crosses a role's body (a readout's mark a window, bound in its loop, spills the readout's 80) -- `tr` the CTA's own tracer
template <class Bt, bool TRACE, class Tr>
__device__ __forceinline__ void cta(const ce::CarryArgs& a, Tr& tr, long long* times) {
  {
    lab::Trace<TRACE> entry;
    bound(entry, 0);
    entry.mark(warpline::kPhaseBegin, kSites + kEntry);
  }
  if constexpr (TRACE) {
    clocked(times, 0);
    fsla::carry::detail::carry_cta<Bt, 2>(a, tr);
    clocked(times, 1);
  } else {
    lab::WarpSpan clock;
    clock.start();
    fsla::carry::detail::carry_cta<Bt, 2>(a, tr);
    clock.stop(times);
  }
  lab::Trace<TRACE> exit;
  bound(exit, lab::kMarkEntries);
  exit.mark(warpline::kPhaseBegin, kSites + kExit);
  exit.close(0);
}

//: THE TRACED ROW'S ROWS, a row a warp of every CTA an SM, zeroed and bound to `g_rows`
inline unsigned long long* rows(const lab::Bench& b) {
  unsigned long long* rows;
  const size_t words = static_cast<size_t>(b.sms) * (ce::kThreads / 32) * lab::Trace<true>::kRow;
  LAB_CHECK(cudaMalloc(&rows, words * 8));
  LAB_CHECK(cudaMemset(rows, 0, words * 8));
  LAB_CHECK(cudaMemcpyToSymbol(g_rows, &rows, sizeof(rows)));
  return rows;
}

//: THE TRACED ROW'S RECORD: the roles a warp (the folds' 8, the readout's 4, the supply's 4), CTA 0 and the middle one stamped
inline void trace(lab::Bench& b, const std::string& name, const unsigned long long* rows, int ctas) {
  std::vector<std::string> roles;
  for (int w = 0; w < ce::kThreads / 32; ++w) roles.push_back(w < 8 ? "fold" : w < 12 ? "readout" : "supply");
  const std::vector<std::pair<uint32_t, std::string>> legend = {{kSites + kEntry, "entry"}, {kSites + kExit, "exit"}};
  std::vector<int> stamped = {0};
  if (ctas > 1) stamped.push_back(ctas / 2);
  b.trace(name, rows, ce::kThreads / 32, stamped, roles, legend);
}

}  // namespace carry_stamps
