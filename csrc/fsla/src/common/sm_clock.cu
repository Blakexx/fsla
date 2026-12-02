// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// See docs/specs/measurement/stamps.md

#include "common/arch_runtime.cuh"
#include "common/atoms/clock.cuh"
#include "common/select.cuh"
#include "common/torch_seam.cuh"

namespace fsla {

//: NOT an anonymous namespace: nvcc mangles such a kernel with a build-path hash.
namespace clockdet {

//: FIXED by the measurement, not the card: four warps a CTA, enough to keep an SM's issue slots spinning; the bound and the launch's one number
constexpr int kClockThreads = 128;

//: THE SM'S EFFECTIVE CLOCK, read off the device under load: every SM spins a dependent
//: chain for a fixed count of its own cycles and CTA 0 reports its cycles against the
//: global timer. The driver's reported clock is not this number on this host.
__global__ __launch_bounds__(kClockThreads) void sm_clock_kernel(long long spin,
                                                                 unsigned long long* out) {
  const long long c0 = clock64();
  const unsigned long long t0 = ::fsla::ops::global_timer();
  float x = (float)threadIdx.x;
  long long c1;
  do {
    x = fmaf(x, 1.0000001f, 0.5f);
    c1 = clock64();
  } while (c1 - c0 < spin);
  const unsigned long long t1 = ::fsla::ops::global_timer();
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    out[0] = (unsigned long long)(c1 - c0);
    out[1] = t1 - t0;
  }
  if (x == -1.0f) out[2] = 1;  // keeps the chain live; never taken
}

}  // namespace clockdet

double sm_clock_ghz(int64_t spin_cycles) {
  check_arch_table();
  auto out = zeros_cuda({3}, Dtype::Long);
  const int sms = current_card().sms;
  clockdet::sm_clock_kernel<<<sms, clockdet::kClockThreads, 0, current_stream()>>>(
      (long long)spin_cycles,
      reinterpret_cast<unsigned long long*>(out.mutable_data_ptr<int64_t>()));
  FSLA_CUDA_LAUNCH_CHECK();
  const auto h = to_cpu(out);
  const double cycles = (double)h.const_data_ptr<int64_t>()[0],
               ns = (double)h.const_data_ptr<int64_t>()[1];
  return ns > 0 ? cycles / ns : 0.0;
}

}  // namespace fsla
