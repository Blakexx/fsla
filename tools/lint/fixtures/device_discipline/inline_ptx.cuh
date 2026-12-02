// a fixture of tools/lint/device_discipline.py (inline_ptx): planted inline PTX below a kernel's atoms
// (a comment naming asm volatile("") is text and does not fire)
#pragma once

__device__ void planted_one(unsigned& x) {
  asm volatile("mov.u32 %0, 1;" : "=r"(x));
}
__device__ void planted_two(float& x) {
  asm("abs.f32 %0, %0;" : "+f"(x));
}
__device__ void text_only() {
  const char* s = "asm volatile(nothing);";
  (void)s;
}
