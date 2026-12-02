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
