// THE PRODUCER'S ARM -- docs/specs/kernels/producer.md
// The arm family's header (csrc/fsla/src/produce/arms.bzl): the kernel at a compiled `LO` and its launch, one instantiation an arm, defined by the
// macro the generated unit calls under the arm's selection guard (docs/guides/build-graph.md#arms).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "common/select.cuh"
#include "common/stamp_rows.cuh"
#include "produce/produce.cuh"
#include "produce/produce_launch.cuh"
#include "produce/produce_stamps.cuh"

namespace fsla {
namespace produce {
namespace detail {

//: FIXED by the stamps: the entries a warp's row holds beyond warpline's head (docs/specs/measurement/stamps.md) -- the launch's
//: edges (4) and the CTA's two rendezvous' waits (4), then at most 8 a stage: a job's phases and its bias row's wait (5) and a
//: stage's wait and release, or the loader's wait and copies (3), a job at least one stage. `sites::kRowStages` stages a warp:
//: a launch of more drops each warp's newest entries, counted (`dropped`)
inline constexpr std::uint32_t kStampCap = 8 + 8 * sites::kRowStages;

static_assert(kGroupThreads / 32 == sites::kGroupWarps
                  && kMathThreads / kGroupThreads == sites::kMathGroups,
              "the record's roles are the kernel's warpgroups");
static_assert(kThreads / 32 == sites::kWarps, "the record's warps are the kernel's");
static_assert(static_cast<std::uint32_t>(kMaxStages) == sites::kRingStages
                  && static_cast<std::uint32_t>(kStartId) == sites::kStart
                  && static_cast<std::uint32_t>(kExitId) == sites::kExit
                  && static_cast<std::uint32_t>(kBiasId) == sites::kBias,
              "the record's barriers are the kernel's");

#if FSLA_STAMPED
//: THE STAMPED VARIANT'S TRACER: a stamp at each phase's begin (the load, a job's window, solve and epilogue), at each wait's
//: begin and end (a stage's FULL and EMPTY, the CTA's two rendezvous, a bias row's) and each arrival (a math warp's release of a
//: stage, the loader's copies of one), by the warp's cursor
template <class Cursor>
struct StampTrace {
  Cursor& cursor;
  StampSlot* slots;
  int warp;
  bool parked = false;

  using Parked = typename Cursor::Parked;
  static_assert(sizeof(Parked) == sizeof(StampSlot) && alignof(Parked) <= alignof(StampSlot),
                "the slot holds a parked cursor");

  __device__ __forceinline__ Parked* slot() { return reinterpret_cast<Parked*>(&slots[warp]); }

  //: a math warp's cursor to its slot in shared memory, and back (the whole warp, converged): between them a job's solve and
  //: epilogue hold none of it in registers, and each of their stamps is the cursor back, the stamp and the cursor to its slot
  //: again; its window holds it (`run_job`), a job's accumulators under the solve's peak
  __device__ __forceinline__ void park() {
    cursor.park(slot());
    parked = true;
  }

  __device__ __forceinline__ void resume() {
    cursor.resume(slot());
    parked = false;
  }

  //: a stamp where the cursor is: in its registers, or through its slot (the cursor back, the stamp, the cursor to its slot)
  __device__ __forceinline__ void at(std::uint32_t kind, std::uint32_t site) {
    if (parked) {
      cursor.resume(slot());
      cursor.stamp(warpline::id(kind, site));
      cursor.park(slot());
    } else {
      cursor.stamp(warpline::id(kind, site));
    }
  }

  __device__ __forceinline__ void phase(int site) {
    const std::uint32_t named = site == kSiteLoad       ? sites::kLoad
                                : site == kSiteWindow   ? sites::kWindow
                                : site == kSiteSolve    ? sites::kSolve
                                : site == kSiteEpilogue ? sites::kEpilogue
                                                        : 0u;
    if (named == 0u) return;
    at(warpline::kPhaseBegin, named);
  }

  __device__ __forceinline__ void wait_begin(int bar) {
    at(warpline::kWaitBegin, sites::kBarriers + static_cast<std::uint32_t>(bar));
  }

  //: a rendezvous' end read after its `bar.sync` completes (warpline's `after_wait`); an mbarrier's wait loop exits at its release
  __device__ __forceinline__ void wait_end(int bar) {
    if (bar >= kStartId) warpline::after_wait();
    at(warpline::kWaitEnd, sites::kBarriers + static_cast<std::uint32_t>(bar));
  }

  //: a FULL barrier's arrival is the loader's, with its stage's copies: their issue; an EMPTY one's a math warp's release
  __device__ __forceinline__ void arrive(int bar) {
    if (bar < kEmptyId)
      at(warpline::kIssue, sites::kCopies + static_cast<std::uint32_t>(bar));
    else
      at(warpline::kArrive, sites::kBarriers + static_cast<std::uint32_t>(bar));
  }
};
#endif

//: ONE CTA A CALL'S ITEM: the library's CTA at one CTA an SM, its launch's edges and its phases stamped behind the compile switch
template <class Bt, bool LO>
__global__ __launch_bounds__(kThreads, 1) void produce_kernel(const __grid_constant__ Plan p) {
#if FSLA_STAMPED
  auto stamps = stamp_rows::warp_cursor<kStampCap>(blockIdx, gridDim, blockDim, threadIdx);
  stamps.mark(warpline::id(warpline::kLaunchBegin, 0));
  StampTrace<decltype(stamps)> tr{stamps, Smem<Bt, 1>::template get<CursorSlots>(),
                                  static_cast<int>(threadIdx.x / 32)};
#else
  NoTrace tr;
#endif
  produce_cta<Bt, 1, LO>(p, static_cast<int>(blockIdx.x), static_cast<int>(gridDim.x),
                         static_cast<int>(threadIdx.x), tr);
#if FSLA_STAMPED
  stamps.mark(warpline::id(warpline::kLaunchEnd, 0));
  stamps.close();
#endif
}

}  // namespace detail

namespace host {

template <int LO>
cudaError_t launch_arm(const Card& card, const detail::Plan& p, int grid, cudaStream_t stream) {
  cudaError_t done = cudaErrorInvalidDeviceFunction;
  build_switch(card, [&](auto b) {
    constexpr ::fsla::arch::Build kB = decltype(b)::build;
    if constexpr (in_image(kB)) {
      using Bt = ::fsla::arch::BuildTag<kB>;
      constexpr int kBytes = detail::kReserved<Bt, 1>;
      constexpr bool kLo = LO != 0;
      const auto kernel = detail::produce_kernel<Bt, kLo>;
      done = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kBytes);
      if (done != cudaSuccess) return;
      if (!stamp_rows::bind(stream, "produce_kernel", dim3(static_cast<unsigned>(grid)),
                            detail::kThreads, detail::kStampCap))
        return;
      kernel<<<grid, detail::kThreads, kBytes, stream>>>(p);
      done = cudaGetLastError();
    }
  });
  return done;
}

}  // namespace host
}  // namespace produce
}  // namespace fsla

#define FSLA_PRODUCE_ARM_DEFINE(I, LO) \
  template cudaError_t fsla::produce::host::launch_arm<LO>( \
      const ::fsla::Card&, const ::fsla::produce::detail::Plan&, int, cudaStream_t);
