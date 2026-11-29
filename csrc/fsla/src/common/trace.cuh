// csrc/fsla/src/common/trace.cuh -- THE STAMPED VARIANT'S DEVICE HALF: each warp's launch edges and a launch's rows, compiled
// out of the shipped build. See docs/internals/common/trace.md
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#include "common/trace.h"
#include "warpline/stamp.cuh"

namespace fsla {
namespace trace {
namespace {

#if FSLA_STAMPED
//: THIS UNIT'S ROWS, the running launch's -- see docs/internals/common/trace.md#rows
__constant__ warpline::Entry* unit_rows;
#endif

//: A WARP'S EDGE OF THE LAUNCH: one mark by its first lane at its row's fixed slot -- see docs/internals/common/trace.md#edges
template <uint32_t Kind>
__device__ __forceinline__ void edge() {
  static_assert(Kind == warpline::kLaunchBegin || Kind == warpline::kLaunchEnd,
                "a library kernel stamps its launch's edges");
#if FSLA_STAMPED
  const uint32_t cta = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
  const uint32_t row = cta * ((blockDim.x + 31) / 32) + threadIdx.x / 32;
  warpline::mark_if(unit_rows + row * kCap + (Kind == warpline::kLaunchBegin ? 0 : 2),
                    warpline::id(Kind, 0), warpline::lane_id() == 0);
#endif
}

//: THE LAUNCH'S ROWS, bound on its stream before it -- see docs/internals/common/trace.md#rows
inline void bind(cudaStream_t stream, const char* kernel, dim3 grid, int threads) {
#if FSLA_STAMPED
  warpline::Entry* const base =
      take(kernel, static_cast<int64_t>(grid.x) * grid.y * grid.z, (threads + 31) / 32);
  const cudaError_t e =
      cudaMemcpyToSymbolAsync(unit_rows, &base, sizeof base, 0, cudaMemcpyHostToDevice, stream);
  if (e != cudaSuccess)
    throw std::runtime_error(std::string("binding the stamp rows: ") + cudaGetErrorString(e));
#else
  (void)stream, (void)kernel, (void)grid, (void)threads;
#endif
}

}  // namespace
}  // namespace trace
}  // namespace fsla
