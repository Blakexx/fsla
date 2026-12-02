// a fixture of tools/lint/device_discipline.py (index_at_entry): indices read at the entry and passed down
#pragma once

__device__ int component(int x, int thread) { return x + thread; }  // a comment naming threadIdx.x is text

__global__ void entry(int* out) { out[blockIdx.x * blockDim.x + threadIdx.x] = component(1, threadIdx.x); }
