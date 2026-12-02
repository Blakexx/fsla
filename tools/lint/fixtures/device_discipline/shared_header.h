// a fixture of tools/lint/device_discipline.py (device_files): a header the host and the device both compile, whose
// functions carry the host/device macro (defined in a sibling `.h`), so every device lint reads it
#pragma once

using SmemAddr = unsigned int;

FSLA_PLANTED_FN void planted(unsigned& x, float y, float* out) {
  asm volatile("mov.u32 %0, 1;" : "=r"(x));
  out[0] = __shfl_xor_sync(0xffffffffu, y, 1) + threadIdx.x;
  float* const image = reinterpret_cast<float*>(Smem::template get<Tenants>());
}

__global__ void unbounded(int* out) { out[0] = 2; }
