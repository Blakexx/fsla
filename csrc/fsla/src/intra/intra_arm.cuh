// THE INTRA'S ARM -- docs/specs/kernels/intra.md
// The arm family's header (csrc/fsla/src/intra/arms.bzl): the kernel at a compiled form and its launch, one instantiation an arm, defined by the
// macro the generated unit calls under the arm's selection guard (docs/guides/build-graph.md#arms).
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "common/select.cuh"
#include "common/stamp_rows.cuh"
#include "intra/intra_kernel.cuh"
#include "intra/intra_launch.cuh"
#include "intra/intra_stamps.cuh"

namespace fsla {
namespace intra {
namespace detail {

//: A CONSUMER WARP'S STAMPS A TRIP at the most levels and chunks (a consumer stamps more than the producer): the trip's region; a
//: level's region, its turn (arrival, wait), its chunks' full waits, its pass, its steps' wait and its chunks' releases; the value
//: region, its writer factors' full wait, its turn, its value chunks' full waits, its pass, its steps' wait and its releases
inline constexpr std::uint32_t kLevelStamps =
    2 + 3 + 2 * kMostLevelChunks + 1 + 2 + kMostLevelChunks;
inline constexpr std::uint32_t kValueStamps =
    2 + 2 + 3 + 2 * kMostValuePieces + 1 + 2 + kMostValuePieces;
inline constexpr std::uint32_t kTripStamps = 2 + kMaxLevels * kLevelStamps + kValueStamps;

//: FIXED by the stamps, no card's fact: the entries a warp's row holds beyond warpline's head at window `WINDOW` -- the launch's two marks
//: (two entries each), a consumer's phases (trips, adds), its readers' wait and its first pass, and its trips' stamps; the host sizes each
//: launch's rows from it (docs/specs/measurement/stamps.md)
template <int WINDOW>
inline constexpr std::uint32_t kStampCap = 4 + 2 + 2 + 1 + WINDOW / kTripTokens * kTripStamps;

static_assert(kGroupThreads / 32 == sites::kGroupWarps && kConsumers == sites::kConsumerGroups,
              "the record's roles are the kernel's warpgroups");
static_assert(sites::kFirstWait + std::uint32_t{kWaitSteps} == sites::kSteps
                  && sites::kFirstCopy + std::uint32_t{kCopyPiece} == sites::kPieceCopy
                  && sites::kFirstRegion + std::uint32_t{kRegionFactors} == sites::kFactors,
              "the record's waits, copies and regions are the kernel's, in its order");
static_assert(sites::kConsumerWarps == kConsumerThreads / 32,
              "a slot's releases and a turn's arrivals are every consumer warp's");

#if FSLA_STAMPED
//: THE STAMPED VARIANT'S TRACER, by the warp's cursor: a stamp at each phase's begin, each region's begin and end, each wait's begin and
//: end, each arrival and each copy issued, every site the record's (intra_stamps.cuh)
template <class Cursor>
struct StampTrace {
  Cursor& cursor;

  __device__ __forceinline__ void phase(int site) {
    const std::uint32_t named = site == kSiteLoad    ? sites::kLoad
                                : site == kSiteTrips ? sites::kTrips
                                                     : sites::kAdds;
    cursor.stamp(warpline::id(warpline::kPhaseBegin, named));
  }

  __device__ __forceinline__ void begin(int region) {
    cursor.stamp(warpline::id(sites::kRegionBegin, sites::kFirstRegion + region));
  }

  __device__ __forceinline__ void end(int region) {
    cursor.stamp(warpline::id(sites::kRegionEnd, sites::kFirstRegion + region));
  }

  __device__ __forceinline__ void wait_begin(int wait) {
    cursor.stamp(warpline::id(warpline::kWaitBegin, sites::kFirstWait + wait));
  }

  __device__ __forceinline__ void wait_end(int wait) {
    cursor.stamp(warpline::id(warpline::kWaitEnd, sites::kFirstWait + wait));
  }

  //: a wait at a named barrier ended, which a clock read does not wait for: the read is held behind it (warpline's `after_wait`)
  __device__ __forceinline__ void named_end(int wait) {
    warpline::after_wait();
    wait_end(wait);
  }

  __device__ __forceinline__ void arrive(int wait) {
    cursor.stamp(warpline::id(warpline::kArrive, sites::kFirstWait + wait));
  }

  __device__ __forceinline__ void issue(int copy) {
    cursor.stamp(warpline::id(warpline::kIssue, sites::kFirstCopy + copy));
  }
};
#endif

//: THE INTRA at form `(CHANNELS, WINDOW)`, one CTA an SM: its indices read here, the launch's edges and its phases stamped behind the compile
//: switch -- see docs/specs/kernels/intra.md
template <class Bt, int CHANNELS, int WINDOW>
__global__ __launch_bounds__(kThreads, 1) void intra_kernel(const __grid_constant__ Args a) {
  const Who who{static_cast<int>(threadIdx.x), static_cast<int>(blockIdx.x),
                static_cast<int>(blockIdx.y), static_cast<int>(blockIdx.z)};
#if FSLA_STAMPED
  auto stamps = stamp_rows::warp_cursor<kStampCap<WINDOW>>(blockIdx, gridDim, blockDim, threadIdx);
  stamps.mark(warpline::id(warpline::kLaunchBegin, 0));
  StampTrace<decltype(stamps)> tr{stamps};
#else
  NoTrace tr;
#endif
  intra_cta<Bt, 1, CHANNELS, WINDOW>(a, who, tr);
#if FSLA_STAMPED
  stamps.mark(warpline::id(warpline::kLaunchEnd, 0));
  stamps.close();
#endif
}

}  // namespace detail

namespace host {

template <int CHANNELS, int WINDOW>
cudaError_t launch_arm(const Card& card, const detail::Args& a, dim3 grid, cudaStream_t stream,
                       bool dependent) {
  cudaError_t done = cudaErrorInvalidDeviceFunction;
  build_switch(card, [&](auto b) {
    constexpr ::fsla::arch::Build kB = decltype(b)::build;
    if constexpr (in_image(kB)) {
      using Bt = ::fsla::arch::BuildTag<kB>;
      const auto kernel = detail::intra_kernel<Bt, CHANNELS, WINDOW>;
      constexpr int kBytes = detail::kReserved<Bt, 1>;
      static const cudaError_t kSet =
          cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kBytes);
      done = kSet;
      if (done != cudaSuccess) return;
      if (!stamp_rows::bind(stream, "intra_kernel", grid, detail::kThreads,
                            detail::kStampCap<WINDOW>))
        return;
      //: dependent, the intra reads nothing its primary writes (its sums are reductions into the planes beside the carry's): it
      //: waits on no grid, so it runs on whatever SMs the carry leaves from the moment every carry CTA has started
      cudaLaunchAttribute attribute{};
      attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
      attribute.val.programmaticStreamSerializationAllowed = dependent ? 1 : 0;
      //: the launch's grid, block, shared bytes, stream and its one attribute, in the config's order
      cudaLaunchConfig_t config{
          grid, dim3(detail::kThreads), static_cast<std::size_t>(kBytes), stream, &attribute, 1};
      done = cudaLaunchKernelEx(&config, kernel, a);
    }
  });
  return done;
}

}  // namespace host
}  // namespace intra
}  // namespace fsla

#define FSLA_INTRA_ARM_DEFINE(I, CHANNELS, WINDOW)                                    \
  template cudaError_t fsla::intra::host::launch_arm<CHANNELS, WINDOW>(                  \
      const ::fsla::Card&, const ::fsla::intra::detail::Args&, dim3, cudaStream_t, bool);
