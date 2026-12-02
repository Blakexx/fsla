// THE INTRA'S ARM LAUNCH, declared, each arm's unit (intra_arm.cuh) defining it -- docs/specs/kernels/intra.md
#pragma once

#include <cuda_runtime.h>

#include "common/select.cuh"
#include "intra/intra_kernel.cuh"

namespace fsla {
namespace intra {
namespace host {

//: THE LAUNCH of the intra's arm `(CHANNELS, WINDOW)` on `card`, `dependent` on the stream's last launch (programmatic dependent launch: the
//: prefill's carry lets it take the SMs it leaves) or after it
template <int CHANNELS, int WINDOW>
cudaError_t launch_arm(const Card& card, const detail::Args& a, dim3 grid, cudaStream_t stream,
                       bool dependent);

}  // namespace host
}  // namespace intra
}  // namespace fsla
