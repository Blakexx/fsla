// THE CARRY'S ARM LAUNCH, declared: carry.cu calls it, each arm's unit defines it (carry_arm.cuh) -- docs/specs/kernels/carry.md
#pragma once

#include <cuda_runtime.h>

#include "carry/carry_entry.cuh"
#include "common/select.cuh"

namespace fsla {
namespace carry {
namespace host {

//: THE DEPENDENT LAUNCH of the arm `(LEVELS, SHARE, WINDOW, STATE)` on `card` after the planning launch on `stream`
template <int LEVELS, int SHARE, int WINDOW, int STATE>
cudaError_t launch_arm(const Card& card, const entry::CarryArgs& a, dim3 grid, cudaStream_t stream);

}  // namespace host
}  // namespace carry
}  // namespace fsla
