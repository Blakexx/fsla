// a fixture of tools/lint/device_discipline.py (named_tiles): a tile for each role, each its own element type
#pragma once

using Smem = SmemLayout<Bt, 1, Fixed<Ring, std::uint64_t, 8>, Fixed<Image, float, 256>>;

__device__ void typed() {
  float* const image = Smem::template get<Image>();
  std::uint64_t* const ring = Smem::template get<Ring>();
  const int ring_at = 0;  // a local lower-case offset is not a hand-carved constant of the layout
}
