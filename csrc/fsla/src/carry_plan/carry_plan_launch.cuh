// THE PLANNING LAUNCH, its launch on the host -- docs/specs/kernels/planning-launch.md
// The shared bytes a CTA takes, and the cooperative launch of the kernel compiled for the call's levels, declared here and defined by each arm's unit
// (carry_plan_arm.cuh).
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "carry_plan/carry_plan_kernel.cuh"
#include "common/select.cuh"

namespace fsla {
namespace carry_plan {
namespace detail {

//: THE SHARED BYTES the search's table holds on the build `Bt` (the card's budget less the kernel's own tiles): the launch's facts lay the search out over them
template <class Bt>
constexpr int part_bytes() {
  return static_cast<int>(SearchSmem<Bt>::template kCount<Table>);
}

//: THE BYTES THE LAUNCH RESERVES on the build `Bt`: the larger role's part (both start at the same byte)
template <class Bt>
constexpr int reserved_bytes() {
  return static_cast<int>(SearchSmem<Bt>::kBytes > WriterSmem<Bt>::kBytes ? SearchSmem<Bt>::kBytes
                                                                          : WriterSmem<Bt>::kBytes);
}

}  // namespace detail

namespace host {

//: THE LAUNCH of the planning launch's arm `LEVELS` on `card`, defined by the arm's unit (carry_plan_arm.cuh): 1 + writers CTAs, cooperative
template <int LEVELS>
cudaError_t launch_arm(const Card& card, const detail::Args& a, const std::uint8_t* density,
                       std::uint8_t* workspace, cudaStream_t stream);

}  // namespace host
}  // namespace carry_plan
}  // namespace fsla
