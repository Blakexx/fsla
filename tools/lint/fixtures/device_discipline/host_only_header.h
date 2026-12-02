// a fixture of tools/lint/device_discipline.py (device_files): a host-only header with no host/device mark, whose text
// holds the forms the device lints refuse; no device lint reads it
#pragma once

using SmemAddr = unsigned int;

inline void host_side(unsigned& x, float y, float* out) {
  asm volatile("mov.u32 %0, 1;" : "=r"(x));
  out[0] = __shfl_xor_sync(0xffffffffu, y, 1) + threadIdx.x;
  float* const image = reinterpret_cast<float*>(Smem::template get<Tenants>());
}
