// THE CARRY'S ARM -- docs/specs/kernels/carry.md
// The arm family's header (csrc/fsla/src/carry/arms.bzl): the kernel at a compiled form and its launch, one instantiation an arm, defined by the macro
// the generated unit calls under the arm's selection guard (docs/guides/build-graph.md#arms).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "carry/carry_entry.cuh"
#include "carry/carry_form.cuh"
#include "carry/carry_kernel.cuh"
#include "carry/carry_launch.cuh"
#include "carry/carry_stamps.cuh"
#include "common/select.cuh"
#include "common/stamp_rows.cuh"

namespace fsla {
namespace carry {
namespace detail {

//: FIXED by the stamps, no card's fact: the entries a warp's row holds beyond warpline's head -- the launch's two marks (two entries each) and the one
//: phase stamp a warp makes; the host sizes each launch's rows from it (docs/specs/measurement/stamps.md)
inline constexpr std::uint32_t kStampCap = 4 + 1;

//: A WARP'S STAMPS: warpline's cursor over its row in the stamped variant, a cursor that stamps nothing in the shipped build (carry_kernel.cuh's)
#if FSLA_STAMPED
using Stamps = warpline::Cursor<kStampCap>;
#else
using Stamps = Unstamped;
#endif

//: THE CARRY at form `(LEVELS, SHARE, WINDOW, STATE)`: its indices read here, the launch's edges (the stamped variant's) around the CTA, and
//: at its entry the edge that lets the call's next launch (the intra, dependent on it) take the SMs the carry leaves -- see
//: docs/specs/kernels/carry.md and docs/specs/kernels/intra.md#own-kernel
template <class Bt, int LEVELS, int SHARE, int WINDOW, int STATE>
__global__ __launch_bounds__(ce::kThreads, 1) void carry_cta_kernel(
    const __grid_constant__ ce::CarryArgs a) {
  const ce::Who who = ce::who_of(a, static_cast<int>(threadIdx.x), static_cast<int>(blockIdx.x),
                                 static_cast<int>(blockIdx.y), static_cast<int>(blockIdx.z));
#if FSLA_STAMPED
  Stamps stamps = stamp_rows::warp_cursor<kStampCap>(blockIdx, gridDim, blockDim, threadIdx);
  stamps.mark(warpline::id(warpline::kLaunchBegin, 0));
#else
  Stamps stamps;
#endif
  ops::dependents_launch();
  uniform_switch<kDenForms>(who.slice == 0 ? 0 : 1, [&](auto k) __attribute__((always_inline)) {
    carry_cta<Bt, Form<LEVELS, SHARE, WINDOW, STATE>, decltype(k)::value == 0>(a, who, stamps);
  });
#if FSLA_STAMPED
  stamps.mark(warpline::id(warpline::kLaunchEnd, 0));
  stamps.close();
#endif
}

}  // namespace detail

namespace host {

template <int LEVELS, int SHARE, int WINDOW, int STATE>
cudaError_t launch_arm(const Card& card, const entry::CarryArgs& a, dim3 grid,
                       cudaStream_t stream) {
  cudaError_t done = cudaErrorInvalidDeviceFunction;
  build_switch(card, [&](auto b) {
    constexpr ::fsla::arch::Build kB = decltype(b)::build;
    if constexpr (in_image(kB)) {
      using Bt = ::fsla::arch::BuildTag<kB>;
      const auto kernel = detail::carry_cta_kernel<Bt, LEVELS, SHARE, WINDOW, STATE>;
      constexpr auto kSmem =
          detail::Layout<Bt, detail::Form<LEVELS, SHARE, WINDOW, STATE>>::Smem::kBytes;
      static const cudaError_t kReserved = cudaFuncSetAttribute(
          kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmem));
      done = kReserved;
      if (done != cudaSuccess) return;
      if (!stamp_rows::bind(stream, "carry_cta_kernel", grid, entry::kThreads, detail::kStampCap))
        return;
      done = entry::launch_dependent(kernel, grid, kSmem, stream, true, a);
    }
  });
  return done;
}

}  // namespace host
}  // namespace carry
}  // namespace fsla

#define FSLA_CARRY_ARM_DEFINE(I, LEVELS, SHARE, WINDOW, STATE)                                \
  template cudaError_t fsla::carry::host::launch_arm<LEVELS, SHARE, WINDOW, STATE>(           \
      const ::fsla::Card&, const ::fsla::carry::entry::CarryArgs&, dim3, cudaStream_t);
