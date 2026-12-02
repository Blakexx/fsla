// THE PRODUCER'S LAUNCH, its arm launch declared and each arm's unit (produce_arm.cuh) defining it -- docs/specs/kernels/producer.md
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "common/select.cuh"
#include "produce/produce.cuh"

namespace fsla {
namespace produce {
namespace host {

//: THE LAUNCH of the producer's arm `LO` on `card`, defined by the arm's unit (produce_arm.cuh)
template <int LO>
cudaError_t launch_arm(const Card& card, const detail::Plan& p, int grid, cudaStream_t stream);

}  // namespace host
}  // namespace produce
}  // namespace fsla
