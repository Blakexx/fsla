// THE PREFILL'S READOUT'S ARM -- docs/specs/kernels/intra.md#readout
// The arm family's header (csrc/fsla/src/readout/arms.bzl): the kernel at a compiled level count and its launch, one instantiation an arm,
// defined by the macro the generated unit calls under the arm's selection guard (docs/guides/build-graph.md#arms).
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "common/select.cuh"
#include "common/stamp_rows.cuh"
#include "readout/readout_kernel.cuh"
#include "readout/readout_launch.cuh"
#include "readout/readout_stamps.cuh"

namespace fsla {
namespace readout {
namespace detail {

//: FIXED by the stamps, no card's fact: the entries a warp's row holds beyond warpline's head -- the launch's two marks (two entries each)
//: and its one phase's stamp; the host sizes each launch's rows from it (docs/specs/measurement/stamps.md)
inline constexpr std::uint32_t kStampCap = 4 + 1;

#if FSLA_STAMPED
//: THE STAMPED VARIANT'S TRACER: a stamp at the phase's begin, by the warp's cursor
template <class Cursor>
struct StampTrace {
  Cursor& cursor;

  __device__ __forceinline__ void phase(int) {
    cursor.stamp(warpline::id(warpline::kPhaseBegin, sites::kStream));
  }
};
#endif

//: THE READOUT at `LEVELS` levels, a CTA a read head's tile of tokens: its indices read here, the launch's edges and its phase stamped behind
//: the compile switch -- see docs/specs/kernels/intra.md#readout
template <class Bt, int LEVELS>
__global__ __launch_bounds__(kThreads) void readout_kernel(const __grid_constant__ Args a) {
  const Who who{static_cast<int>(threadIdx.x), static_cast<int>(blockIdx.x),
                static_cast<int>(blockIdx.y)};
#if FSLA_STAMPED
  auto stamps = stamp_rows::warp_cursor<kStampCap>(blockIdx, gridDim, blockDim, threadIdx);
  stamps.mark(warpline::id(warpline::kLaunchBegin, 0));
  StampTrace<decltype(stamps)> tr{stamps};
#else
  NoTrace tr;
#endif
  readout_cta<LEVELS>(a, who, tr);
#if FSLA_STAMPED
  stamps.mark(warpline::id(warpline::kLaunchEnd, 0));
  stamps.close();
#endif
}

}  // namespace detail

namespace host {

template <int LEVELS>
cudaError_t launch_arm(const Card& card, const detail::Args& a, dim3 grid, cudaStream_t stream) {
  cudaError_t done = cudaErrorInvalidDeviceFunction;
  build_switch(card, [&](auto b) {
    constexpr ::fsla::arch::Build kB = decltype(b)::build;
    if constexpr (in_image(kB)) {
      using Bt = ::fsla::arch::BuildTag<kB>;
      const auto kernel = detail::readout_kernel<Bt, LEVELS>;
      //: a held call's first pass binds the rows and launches nothing: done
      done = cudaSuccess;
      if (!stamp_rows::bind(stream, "readout_kernel", grid, detail::kThreads, detail::kStampCap))
        return;
      //: after the stream's last launch, the intra, whose grid does not wait on the carry's: the planes are whole only once both are
      //: done, so the readout is launched plainly, in the stream's order (docs/specs/kernels/intra.md#readout)
      cudaLaunchConfig_t config{grid, dim3(detail::kThreads), 0, stream, nullptr, 0};
      done = cudaLaunchKernelEx(&config, kernel, a);
    }
  });
  return done;
}

}  // namespace host
}  // namespace readout
}  // namespace fsla

#define FSLA_READOUT_ARM_DEFINE(I, LEVELS)                                       \
  template cudaError_t fsla::readout::host::launch_arm<LEVELS>(                  \
      const ::fsla::Card&, const ::fsla::readout::detail::Args&, dim3, cudaStream_t);
