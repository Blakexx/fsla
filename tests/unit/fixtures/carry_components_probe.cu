// tests/unit/fixtures/carry_components_probe.cu -- the carry's components on a device, each launched alone at its real signature: the supply's listing
// (`listing_of`, `lay`), the fold's expansion (`expand`, its `FoldLanes`) and the image's place (`image_place`). Driven by
// tests/unit/test_carry_components_device.py, which writes each mode's cases on stdin and holds the host models; not part of the extension.
//
//   carry_components_probe listing   N, then a case: 32 hex words (a window's tokens a lane), its write head `g`
//   carry_components_probe expand    N, then a case: depth, fold, the tile's bits a level (4), the digits' unit's fp32 bits, the staged bytes (a
//                                    token's level bytes, its tile's digits in order, a token's scales' fp32 bits), the 64 tokens
//   carry_components_probe place     N, then a case: depth, the box's bits (4), the fold tile's (4), the read tile's (4)
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "carry/carry_fold.cuh"
#include "carry/carry_form.cuh"
#include "carry/carry_list.cuh"

namespace {

using namespace fsla::carry::detail;

constexpr int kLanes = 32, kMaxTokens = 1024, kStepsOfSlot = kSlotTokens / kStepK;
using Design = Form<2, 64, 1024, 0>;

//: THE LISTING of a window, laid as the supply lays it: a slot's 64 places at a time (`take` the room left or the tokens left), the tokens of each
//: span copied out where they were laid, in order
__global__ void listing_probe(const std::uint32_t* words, const int* heads, std::uint16_t* out,
                              int* totals) {
  __shared__ std::uint16_t list[kSlotTokens];
  const int lane = static_cast<int>(threadIdx.x), c = static_cast<int>(blockIdx.x);
  const Listing k = listing_of<ops::kBallotLanes>(words[c * kLanes + lane]);
  std::uint32_t rest = k.word;
  int rank = k.before, filled = 0, done = 0;
  const std::uint32_t high = static_cast<std::uint32_t>(heads[c]) << Design::kPlaceHeadShift;
  while (done < k.total) {
    const int take = min(kSlotTokens - filled, k.total - done);
    lay(rest, rank, done, done + take, filled, high, ops::smem_addr(list), lane);
    __syncwarp();
    for (int i = lane; i < take; i += kLanes) out[c * kMaxTokens + done + i] = list[filled + i];
    __syncwarp();
    done += take;
    filled += take;
    if (filled == kSlotTokens) filled = 0;
  }
  if (lane == 0) totals[c] = k.total;
}

//: A CASE OF THE EXPANSION: a fold warpgroup's threads each expand every step of a slot of 64 staged tokens, the staged rows written by the tile's own
//: stages (`Tiling::stage`) from the logical bytes `bytes[token][level][digit]` (256 a level) and the tokens' scales
struct ExpandCase {
  int depth, fold;
  int bits[kLevels];
  std::uint32_t unit;
  std::uint8_t bytes[kSlotTokens][kLevels][256];
  std::uint32_t scales[kSlotTokens][kLevels];
};

template <int kDepth, int kMB>
__global__ void expand_probe(const ExpandCase* cases, std::uint32_t* out) {
  using F = Form<kDepth, 64, 1024, 0>;
  __shared__ FoldSlot<F> slot;
  const ExpandCase& c = cases[blockIdx.x];
  const int thread = static_cast<int>(threadIdx.x);
  int box[kLevels], tile[kLevels];
  for (int l = 0; l < kLevels; ++l) {
    tile[l] = 1 << c.bits[l];
    box[l] = c.bits[l] + 1;
  }
  Place p{};
  p.fold = tiling_of(box, tile, kDepth);
  for (int i = thread; i < kSlotTokens * kStagedRow; i += blockDim.x) slot.staged[i] = 0;
  __syncthreads();
  for (int place = 0; place < kSlotTokens; ++place) {
    const int row = staged_row(place);
    for (int l = 0; l < kDepth; ++l) {
      for (int d = thread; d < tile[l]; d += blockDim.x) {
        slot.staged[row * kStagedRow + p.fold.stage[l] + d] = c.bytes[place][l][d];
      }
    }
    if (thread < kDepth) {
      std::memcpy(&slot.staged[row * kStagedRow + kStagedScalesField + 4 * thread],
                  &c.scales[place][thread], 4);
    }
  }
  __syncthreads();
  const FoldShare share = fold_share(p.fold, c.fold);
  const FoldLanes<F, kMB> f = fold_lanes<F, kMB>(p, share, thread);
  for (int step = 0; step < kStepsOfSlot; ++step) {
    for (int j = 0; j < kMB; ++j) {
      std::uint32_t a[4];
      expand(f, ops::smem_addr(&slot), step, j, __uint_as_float(c.unit), a);
      for (int i = 0; i < 4; ++i) {
        out[((static_cast<int>(blockIdx.x) * 128 + thread) * kStepsOfSlot * kMB + step * kMB + j)
                * 4
            + i] = a[i];
      }
    }
  }
}

//: THE IMAGE'S PLACE of every (fold tile, row) of a box
__global__ void place_probe(const int* cases, std::uint32_t* out, int stride) {
  const int* c = cases + blockIdx.x * 13;
  const int depth = c[0];
  int box[kLevels], fold[kLevels], read[kLevels];
  for (int l = 0; l < kLevels; ++l) {
    box[l] = c[1 + l];
    fold[l] = 1 << c[5 + l];
    read[l] = 1 << c[9 + l];
  }
  Place p{};
  p.fold = tiling_of(box, fold, depth);
  p.read = tiling_of(box, read, depth);
  const int rows = 1 << p.fold.leaf_bits, total = p.fold.tiles * rows;
  for (int i = static_cast<int>(threadIdx.x); i < total; i += blockDim.x) {
    out[blockIdx.x * stride + i] = image_place(p, i / rows, i % rows);
  }
}

template <class T>
T* managed(std::size_t n) {
  T* p = nullptr;
  cudaMallocManaged(&p, sizeof(T) * n);
  std::memset(p, 0, sizeof(T) * n);
  return p;
}

bool synced(const char* what) {
  const cudaError_t err = cudaDeviceSynchronize();
  if (err != cudaSuccess) std::printf("LAUNCH_ERROR %s %s\n", what, cudaGetErrorName(err));
  return err == cudaSuccess;
}

int run_listing() {
  int n = 0;
  if (std::scanf("%d", &n) != 1) return 3;
  auto* words = managed<std::uint32_t>(static_cast<std::size_t>(n) * kLanes);
  auto* heads = managed<int>(n);
  auto* out = managed<std::uint16_t>(static_cast<std::size_t>(n) * kMaxTokens);
  auto* totals = managed<int>(n);
  for (int c = 0; c < n; ++c) {
    for (int lane = 0; lane < kLanes; ++lane) std::scanf("%x", &words[c * kLanes + lane]);
    std::scanf("%d", &heads[c]);
  }
  listing_probe<<<n, kLanes>>>(words, heads, out, totals);
  if (!synced("listing")) return 2;
  for (int c = 0; c < n; ++c) {
    std::printf("%d", totals[c]);
    for (int i = 0; i < totals[c]; ++i)
      std::printf(" %u", static_cast<unsigned>(out[c * kMaxTokens + i]));
    std::printf("\n");
  }
  return 0;
}

int run_expand() {
  int n = 0;
  if (std::scanf("%d", &n) != 1) return 3;
  auto* cases = managed<ExpandCase>(n);
  for (int i = 0; i < n; ++i) {
    ExpandCase& c = cases[i];
    std::scanf("%d %d", &c.depth, &c.fold);
    for (int l = 0; l < kLevels; ++l) std::scanf("%d", &c.bits[l]);
    std::scanf("%x", &c.unit);
    for (int t = 0; t < kSlotTokens; ++t) {
      for (int l = 0; l < c.depth; ++l) {
        for (int d = 0; d < (1 << c.bits[l]); ++d) {
          unsigned b = 0;
          std::scanf("%u", &b);
          c.bytes[t][l][d] = static_cast<std::uint8_t>(b);
        }
      }
      for (int l = 0; l < c.depth; ++l) std::scanf("%x", &c.scales[t][l]);
    }
  }
  auto* out = managed<std::uint32_t>(static_cast<std::size_t>(n) * 128 * kStepsOfSlot * 2 * 4);
  for (int i = 0; i < n; ++i) {
    //: the case's own block, so each is the CTA alone; the grid's x is the case's
    const ExpandCase* one = cases + i;
    std::uint32_t* to = out + static_cast<std::size_t>(i) * 128 * kStepsOfSlot * 2 * 4;
    const int d = one->depth;
    //: the share's blocks: a tile of 8 bits holds four blocks, two a fold; fewer, one
    int leaf_bits = 0;
    for (int l = 0; l < kLevels; ++l) leaf_bits += one->bits[l];
    const bool two = leaf_bits >= 8;
    //: the kernel indexes its own case by the grid's x: launched on the case's pointer, so its block 0
    if (d == 1 && !two)
      expand_probe<1, 1><<<1, 128>>>(one, to);
    else if (d == 1)
      expand_probe<1, 2><<<1, 128>>>(one, to);
    else if (d == 2 && !two)
      expand_probe<2, 1><<<1, 128>>>(one, to);
    else if (d == 2)
      expand_probe<2, 2><<<1, 128>>>(one, to);
    else if (d == 3 && !two)
      expand_probe<3, 1><<<1, 128>>>(one, to);
    else if (d == 3)
      expand_probe<3, 2><<<1, 128>>>(one, to);
    else if (!two)
      expand_probe<4, 1><<<1, 128>>>(one, to);
    else
      expand_probe<4, 2><<<1, 128>>>(one, to);
    if (!synced("expand")) return 2;
  }
  for (int i = 0; i < n; ++i) {
    int leaf_bits = 0;
    for (int l = 0; l < kLevels; ++l) leaf_bits += cases[i].bits[l];
    const int mb = leaf_bits >= 8 ? 2 : 1;
    for (int thread = 0; thread < 128; ++thread) {
      for (int s = 0; s < kStepsOfSlot * mb; ++s) {
        const std::uint32_t* a = out
                                 + (static_cast<std::size_t>(i) * 128 * kStepsOfSlot * 2
                                    + static_cast<std::size_t>(thread) * kStepsOfSlot * mb + s)
                                       * 4;
        std::printf("%d %d %d %08x %08x %08x %08x\n", i, thread, s, a[0], a[1], a[2], a[3]);
      }
    }
  }
  return 0;
}

int run_place() {
  int n = 0;
  if (std::scanf("%d", &n) != 1) return 3;
  auto* cases = managed<int>(static_cast<std::size_t>(n) * 13);
  int stride = 0;
  for (int i = 0; i < n; ++i) {
    int bits = 0;
    for (int k = 0; k < 13; ++k) std::scanf("%d", &cases[i * 13 + k]);
    for (int l = 0; l < kLevels; ++l) bits += cases[i * 13 + 1 + l];
    stride = stride > (1 << bits) ? stride : (1 << bits);
  }
  auto* out = managed<std::uint32_t>(static_cast<std::size_t>(n) * stride);
  place_probe<<<n, 128>>>(cases, out, stride);
  if (!synced("place")) return 2;
  for (int i = 0; i < n; ++i) {
    int bits = 0;
    for (int l = 0; l < kLevels; ++l) bits += cases[i * 13 + 1 + l];
    for (int k = 0; k < (1 << bits); ++k)
      std::printf("%u ", out[static_cast<std::size_t>(i) * stride + k]);
    std::printf("\n");
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  const char* mode = argc > 1 ? argv[1] : "";
  if (std::strcmp(mode, "listing") == 0) return run_listing();
  if (std::strcmp(mode, "expand") == 0) return run_expand();
  if (std::strcmp(mode, "place") == 0) return run_place();
  std::fprintf(stderr, "usage: carry_components_probe listing|expand|place < cases\n");
  return 64;
}
