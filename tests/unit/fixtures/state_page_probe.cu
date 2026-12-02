// tests/unit/fixtures/state_page_probe.cu -- THE STATE PAGE'S ONE ACCESSOR AS DATA: `fsla::state_page::Geometry` (and
// `Layout<DV>`'s chunk counts) printed as JSON on the host, every offset at every stored width, so a CPU test holds each
// mirror of it (the Python codec, the work function's byte map) to it. Driven by tests/unit/test_state_page_layout.py;
// not part of the extension. Host code alone: it launches nothing.
#include <cstdint>
#include <cstdio>

#include "common/state_page.cuh"

namespace sp = fsla::state_page;

namespace {

template <int DV>
void chunks() {
  using L = sp::Layout<DV>;
  std::printf("\"chunks\": {\"atom\": %d, \"read\": %d, \"window\": %d, \"lo\": %d}",
              L::kAtomChunks, L::kReadChunks, L::kWindowChunks, L::kLoChunks);
}

void width(uint32_t dv) {
  const sp::Geometry g{dv};
  std::printf(
      "\"%u\": {\"record\": %u, \"records\": %u, \"atom\": %u, \"window_bytes\": %u, \"leaves\": [",
      dv, g.record(), g.records(), g.atom(), g.window_bytes());
  for (uint32_t r = 0; r < sp::kLeaves; ++r)
    std::printf(
        "%s{\"hi\": %u, \"tail\": %u, \"lo\": %u, \"window\": %u, \"window_hi\": %u, \"window_tail\": %u}",
        r ? ", " : "", g.hi(r), g.tail(r), g.lo(r), g.window(r), g.window_hi(r), g.window_tail(r));
  std::printf("], \"chunk_leaves\": [");
  for (uint32_t c = 0; c < g.records() / sp::kChunk; ++c)
    std::printf("%s%u", c ? ", " : "", g.chunk_leaves(c));
  std::printf("], ");
  if (dv == 32) chunks<32>();
  if (dv == 64) chunks<64>();
  if (dv == 96) chunks<96>();
  if (dv == 128) chunks<128>();
  std::printf("}");
}

}  // namespace

int main() {
  std::printf("{\"tail\": %u, \"mass_at\": %u, \"exp_at\": %u, \"widths\": {", sp::kTail,
              sp::kMassAt, sp::kExpAt);
  for (uint32_t dv = 32; dv <= 128; dv += 32) {
    if (dv > 32) std::printf(", ");
    width(dv);
  }
  std::printf("}}\n");
  return 0;
}
