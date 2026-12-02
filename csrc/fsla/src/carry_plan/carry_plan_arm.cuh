// THE PLANNING LAUNCH'S ARM -- docs/specs/kernels/planning-launch.md
// The arm family's header (csrc/fsla/src/carry_plan/arms.bzl): the kernel at a compiled level count and its launch, one instantiation an arm, defined
// by the macro the generated unit calls under the arm's selection guard (docs/guides/build-graph.md#arms).
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "carry_plan/carry_plan_kernel.cuh"
#include "carry_plan/carry_plan_launch.cuh"
#include "common/select.cuh"
#include "common/stamp_rows.cuh"

namespace fsla {
namespace carry_plan {
namespace host {

using detail::kThreads;

template <int LEVELS>
cudaError_t launch_arm(const Card& card, const detail::Args& a, const std::uint8_t* density,
                       std::uint8_t* workspace, cudaStream_t stream) {
  cudaError_t done = cudaErrorInvalidDeviceFunction;
  build_switch(card, [&](auto b) {
    constexpr ::fsla::arch::Build kB = decltype(b)::build;
    if constexpr (in_image(kB)) {
      using Bt = ::fsla::arch::BuildTag<kB>;
      const auto kernel = detail::carry_plan_kernel<Bt, LEVELS>;
      const int bytes = detail::reserved_bytes<Bt>();
      const cudaError_t set =
          cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
      done = set;
      if (done != cudaSuccess) return;
      if (!stamp_rows::bind(stream, "carry_plan_kernel", dim3(static_cast<unsigned>(1 + a.writers)),
                            detail::kThreads, detail::kStampCap))
        return;
      cudaLaunchAttribute attribute{};
      attribute.id = cudaLaunchAttributeCooperative;
      attribute.val.cooperative = 1;
      cudaLaunchConfig_t config{};
      config.gridDim = dim3(static_cast<unsigned>(1 + a.writers));
      config.blockDim = dim3(kThreads);
      config.dynamicSmemBytes = static_cast<std::size_t>(bytes);
      config.stream = stream;
      config.attrs = &attribute;
      config.numAttrs = 1;
      done = cudaLaunchKernelEx(&config, kernel, a, density, workspace);
    }
  });
  return done;
}

}  // namespace host
}  // namespace carry_plan
}  // namespace fsla

#define FSLA_CARRY_PLAN_ARM_DEFINE(I, LEVELS)                                                  \
  template cudaError_t fsla::carry_plan::host::launch_arm<LEVELS>(                             \
      const ::fsla::Card&, const ::fsla::carry_plan::detail::Args&, const std::uint8_t*,      \
      std::uint8_t*, cudaStream_t);
