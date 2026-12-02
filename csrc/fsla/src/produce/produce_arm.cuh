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

//: FIXED by the stamps and the job count: the entries a warp's row holds beyond warpline's head (docs/specs/measurement/stamps.md)
inline constexpr std::uint32_t kStampCap = 4 + 3 * kMaxJobs;

static_assert(kGroupThreads / 32 == sites::kGroupWarps
                  && kMathThreads / kGroupThreads == sites::kMathGroups,
              "the record's roles are the kernel's warpgroups");

#if FSLA_STAMPED
//: THE STAMPED VARIANT'S TRACER: a stamp at each phase's begin (the load, a job's window, solve and epilogue), by the warp's cursor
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

  //: a math warp's cursor to its slot in shared memory, and back (the whole warp, converged): between them the jobs hold none
  //: of it in registers, and each of their stamps is the cursor back, the stamp and the cursor to its slot again
  __device__ __forceinline__ void park() {
    cursor.park(slot());
    parked = true;
  }

  __device__ __forceinline__ void resume() {
    cursor.resume(slot());
    parked = false;
  }

  __device__ __forceinline__ void phase(int site) {
    const std::uint32_t named = site == kSiteLoad       ? sites::kLoad
                                : site == kSiteWindow   ? sites::kWindow
                                : site == kSiteSolve    ? sites::kSolve
                                : site == kSiteEpilogue ? sites::kEpilogue
                                                        : 0u;
    if (named == 0u) return;
    if (parked) {
      cursor.resume(slot());
      cursor.stamp(warpline::id(warpline::kPhaseBegin, named));
      cursor.park(slot());
    } else {
      cursor.stamp(warpline::id(warpline::kPhaseBegin, named));
    }
  }

  __device__ __forceinline__ void wait_begin(int) {}

  __device__ __forceinline__ void wait_end(int) {}

  __device__ __forceinline__ void arrive(int) {}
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
