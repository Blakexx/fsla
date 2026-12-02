// a fixture of tools/lint/device_discipline.py (warp_primitives): raw warp intrinsics and CUB warp primitives below the atoms
// (a comment naming __shfl_sync is text and does not fire)
#pragma once

__device__ float planted(float x, bool p) {
  const float a = __shfl_xor_sync(0xffffffffu, x, 1);
  const unsigned b = __ballot_sync(0xffffffffu, p);
  __syncwarp();
  using R = cub::WarpReduce<float>;
  return a + __reduce_add_sync(0xffffffffu, b);
}
