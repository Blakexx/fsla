// THE CARRY'S ARM LAUNCH, declared -- docs/specs/kernels/carry.md
// What the op's host half (carry.cu) calls through the arm switch; each arm's unit (carry_arm.cuh) defines it.
#pragma once

#include <cuda_runtime.h>

#include "carry/carry_entry.cuh"
#include "common/select.cuh"

namespace fsla {
namespace carry {
namespace host {

//: THE DEPENDENT LAUNCH of the carry's arm `(LEVELS, SHARE, WINDOW, STATE)` on `card` after the planning launch on `stream`: its kernel's shared bytes
//: reserved once, the stamped variant's rows bound -- see docs/specs/kernels/carry.md
template <int LEVELS, int SHARE, int WINDOW, int STATE>
cudaError_t launch_arm(const Card& card, const entry::CarryArgs& a, dim3 grid, cudaStream_t stream);

}  // namespace host
}  // namespace carry
}  // namespace fsla
