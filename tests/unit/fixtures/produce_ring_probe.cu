// tests/unit/fixtures/produce_ring_probe.cu -- THE PRODUCER'S RING AS DATA: a stage's tenants (`x`, a job's weights in boxes
// of 64 or 16 rows, the gain's box) where the copies land them, and every 16-byte chunk of every row where the readers take
// it (produce/produce.cuh's `ring_chunk`), printed as JSON on the host, so tests/unit/test_produce_ring_layout.py holds them to
// the tensor map's 128-byte swizzle. Not part of the extension. Host code alone: it launches nothing.
#include <cstdio>

#include "produce/produce.cuh"

namespace pd = fsla::produce::detail;

int main() {
  constexpr int kRows = pd::kGainRow + pd::kNarrowBox, kChunks = pd::kLine / 16;
  std::printf("{\"line\": %d, \"atom\": %d, \"stage\": %d, \"x\": 0, \"x_rows\": %d, \"weights\": %d, \"weight_rows\": %d, ",
              pd::kLine, pd::kSwizzleAtom, static_cast<int>(sizeof(pd::Stage)), pd::kTileTokens, pd::kXBytes,
              pd::kMostColumns);
  std::printf("\"boxes\": [%d, %d], \"gain\": %d, \"gain_rows\": %d, \"chunks\": [", pd::kWideBox, pd::kNarrowBox,
              pd::kGainRow * pd::kLine, pd::kNarrowBox);
  for (int r = 0; r < kRows; ++r) {
    std::printf("%s[", r ? ", " : "");
    for (int c = 0; c < kChunks; ++c) std::printf("%s%u", c ? ", " : "", pd::ring_chunk(r, c));
    std::printf("]");
  }
  std::printf("]}\n");
  return 0;
}
