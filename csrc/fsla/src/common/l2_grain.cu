// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// THE L2 FETCH GRAIN: docs/specs/interface/l2-fetch-grain.md

#include "common/torch_seam.cuh"
#include <cuda_runtime.h>

#include "common/l2_grain.cuh"

namespace fsla {

namespace {

//: `fn` run with `device` current, the caller's device restored after it
template <class Fn>
void on_device(int64_t device, Fn fn) {
  int was = 0;
  FSLA_CUDA_CHECK(cudaGetDevice(&was));
  FSLA_CUDA_CHECK(cudaSetDevice(static_cast<int>(device)));
  fn();
  FSLA_CUDA_CHECK(cudaSetDevice(was));
}

}  // namespace

//: the grain in force on `device`, in bytes
int64_t l2_fetch_grain(int64_t device) {
  size_t grain = 0;
  on_device(device,
            [&] { FSLA_CUDA_CHECK(cudaDeviceGetLimit(&grain, cudaLimitMaxL2FetchGranularity)); });
  return static_cast<int64_t>(grain);
}

//: `device`'s grain set to `bytes`: 32, 64 or 128, any other refused
void set_l2_fetch_grain(int64_t bytes, int64_t device) {
  STD_TORCH_CHECK(bytes == 32 || bytes == 64 || bytes == 128,
                  "the L2 fetch grain is 32, 64 or 128 bytes, got ", bytes);
  on_device(device, [&] {
    FSLA_CUDA_CHECK(cudaDeviceSetLimit(cudaLimitMaxL2FetchGranularity, static_cast<size_t>(bytes)));
  });
}

}  // namespace fsla
