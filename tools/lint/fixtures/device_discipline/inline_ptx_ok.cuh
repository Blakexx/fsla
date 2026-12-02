// a fixture of tools/lint/device_discipline.py (inline_ptx): no inline PTX, a call to an atom
#pragma once

__device__ void call_site(unsigned& x) {
  x = lane_id();  // asm volatile("mov.u32 %0, 1;" : "=r"(x)) would be refused
}
