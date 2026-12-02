// THE PREFILL'S READOUT'S ARM LAUNCH, declared, each arm's unit (readout_arm.cuh) defining it -- docs/specs/kernels/intra.md#readout
#pragma once

#include <cuda_runtime.h>

#include "common/select.cuh"
#include "readout/readout_kernel.cuh"

namespace fsla {
namespace readout {
namespace host {

//: THE LAUNCH of the readout's arm `LEVELS` on `card`, after the stream's last launch
template <int LEVELS>
cudaError_t launch_arm(const Card& card, const detail::Args& a, dim3 grid, cudaStream_t stream);

}  // namespace host
}  // namespace readout
}  // namespace fsla
