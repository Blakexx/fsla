// a fixture of tools/lint/device_discipline.py (named_tiles): a byte tile carved at hand offsets and reinterpreted per role
#pragma once

using Smem = SmemLayout<Bt, 1, Share<Tenants, std::uint8_t, 4096, 1>>;

constexpr int kRingAt = 0;
constexpr int kImageAt = kRingAt + 1024;

__device__ void carved() {
  float* const image = reinterpret_cast<float*>(Smem::template get<Tenants>() + kImageAt);
}

__device__ void bound() {
  unsigned char* const raw = Smem::template get<Tenants>();
  auto* words = reinterpret_cast<unsigned*>(raw + 64);
}

__device__ void typed() {
  float* const image = Other::template get<Image>();  // a tile of its own role is fine
}
