// THE PLANNING LAUNCH, its launch on the host -- docs/internals/carry_plan/carry_plan_kernel.md#launch
// The shared bytes a CTA takes and the cooperative launch of the kernel compiled for the call's levels; apart from the device code, so a unit that runs the
// search alone (the lab's) compiles no launch's kernels.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "carry_plan/carry_plan_kernel.cuh"

namespace fsla {
namespace carry_plan {
namespace detail {

//: THE SHARED BYTES the search's part holds on the build `Bt` (the card's budget less the kernel's own tiles): the launch's facts lay the search out over them
template <class Bt>
constexpr int part_bytes() {
  return static_cast<int>(Smem<Bt>::template count<Part>);
}

//: THE LAUNCH: 1 + writers CTAs, cooperative (every CTA resident at once, so a writer's wait for the search's CTA cannot hold it out), the kernel compiled for
//: the build and the call's levels, the part reserved whole
template <class Bt, int LEVELS>
cudaError_t launch_levels(const Args& a, const std::uint8_t* density, std::uint8_t* workspace,
                          cudaStream_t stream) {
  const int bytes = static_cast<int>(Smem<Bt>::bytes);
  const cudaError_t set = cudaFuncSetAttribute(carry_plan_kernel<Bt, LEVELS>,
                                               cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
  if (set != cudaSuccess) return set;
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
  return cudaLaunchKernelEx(&config, carry_plan_kernel<Bt, LEVELS>, a, density, workspace);
}

template <class Bt>
cudaError_t launch(const Args& a, const std::uint8_t* density, std::uint8_t* workspace,
                   cudaStream_t stream) {
  switch (a.levels) {
    case 1:
      return launch_levels<Bt, 1>(a, density, workspace, stream);
    case 2:
      return launch_levels<Bt, 2>(a, density, workspace, stream);
    case 3:
      return launch_levels<Bt, 3>(a, density, workspace, stream);
    default:
      return launch_levels<Bt, 4>(a, density, workspace, stream);
  }
}

}  // namespace detail
}  // namespace carry_plan
}  // namespace fsla
