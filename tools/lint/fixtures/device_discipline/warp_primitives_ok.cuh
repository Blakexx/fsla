// a fixture of tools/lint/device_discipline.py (warp_primitives): a warp exchange through an atom, and text
#pragma once

__device__ float through_atom(float x) {
  const char* s = "__shfl_sync(0, x, 1)";
  (void)s;
  return atoms::warp_xor(x, 1);
}
