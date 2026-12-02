// a fixture of tools/lint/device_discipline.py (index_at_entry): index reads below a kernel's entry
#pragma once

//: a component that reads an index itself
__device__ int component(int x) {
  return x + threadIdx.x;
}

__global__ void entry(int* out) { out[blockIdx.x * blockDim.x + threadIdx.x] = component(1); }

__device__ int another() {
  return gridDim.x;
}

//: a host launch configuration's own members are writes to a struct, not reads of the builtins
inline void configure(cudaLaunchConfig_t& config, dim3 grid) {
  config.gridDim = grid;
  config.blockDim = dim3(128);
}
