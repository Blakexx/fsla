// measure/lab/experiments/carry_roles.cu -- QUESTION: do the carry's four roles in the layout the desk model chose
// (measure/floors/carry_model/refine.py; docs/architecture/hopper-carry.md#the-cta: two fold warpgroups, the readout
// warpgroup, a light 4-warp supply; no drain) fit a 512-thread CTA's registers under
// setmaxnreg? The fold: register A (the tile's leaves on M) expanded from the staged routing bytes, the value lines B
// from shared memory by descriptor (channels on N, 64), the den a thread's sum of its A fragment's bf16-rounded
// coefficients a row, the box's half (256 leaves, 4 m64 blocks) held as accumulators; the tile 1, 2 or 4 blocks a step
// (64, 128, 256 leaves), fixed by the instantiation or a run-time count (the arm's form); the readout: register A (64
// readers on M) expanded from the staged bytes, the image B carrying the den state as its 65th channel (m64n72k16),
// two reader blocks of accumulators, its adds from registers by red.global; the supply: the schedule in its registers
// (the tiles' range words ANDed, the live tokens compacted), every copy into the consumers' ring slots.
// METHOD: one composed kernel a split, `__launch_bounds__(512, 1)` (128 a thread at entry), each role's whole body in
// its own branch with its setmaxnreg; the fold at 176 with the readout's 104 and the supply's 40 (and, at 64 leaves,
// with 96 and 32); each at both of the fold's row-to-leaf mappings (`line`: a warp's 16 rows along the tile's inner
// level; `square`: a 4 x 4 piece). A split that spills does not build (the toolkit's warning refuses it), so the
// splits here are the ones that fit. Every input is ones, so every accumulator and every output line is a count: the
// lists, the slots, the expansion and the steps are checked against the host's, the operands' layouts are NOT (an
// all-ones tile reads the same in any order).
// TIMELINE: the supply lists a tile-window's tokens from the range words (global, a lane a word) and issues each token's
// copies (cp.async 16 B: 8 a value line, 3 staged chunks a fold token, 4 a reader) into a ring slot of 64 tokens,
// arriving on the slot's full barrier when they land; a fold warpgroup waits a slot and runs its (step, block) issues:
// each the fence, one m64n64k16 (B the slot's value tile at the step), its commit, and the wait for all but one group,
// after which the next issue's staged words are loaded (ld.shared), expanded into the ring's buffer the issue two back
// read, and added into its rows' den; the slot is released after its last issue's wait. The readout the same over its
// reader slots, then its block's adds. Live registers: a fold thread the box's 4 x 32 accumulators and 4 x 2 den sums,
// one ring of 3 A buffers of 4, a token's words and the prefix floats; the readout 2 x 36, 3 x 4, its words; the supply
// the range words, its scan and the copy addresses.
// see docs/lab/carry_roles.md
#include "lab.cuh"

namespace carry_roles {

constexpr int kThreads = 512, kGroup = 128, kN = 72, kAcc = 36, kFoldAcc = 32, kBlocks = 4, kSlotTokens = 64, kSlots = 2;
constexpr int kWindow = 256, kSlotsAWindow = kWindow / kSlotTokens, kReadTiles = 4, kReadK = 8;  //: a read tile of 128 leaves
constexpr int kFoldStaged = 48, kReadStaged = 64;
//: a fold slot: the value tile MN-major (8 groups of 8 channels x 64 tokens x 16 B), the staged rows, the count
constexpr int kGroupBytes = kSlotTokens * 16, kValueBytes = 8 * kGroupBytes, kFoldSlot = kValueBytes + kSlotTokens * kFoldStaged + 128;
constexpr int kReadSlot = kSlotTokens * kReadStaged + kSlotTokens * 2 + 128;
constexpr int kImage = kReadK * kN * 16 * 2;
constexpr int kFoldAt = 0, kReadAt = kFoldAt + 2 * kSlots * kFoldSlot, kImageAt = kReadAt + kSlots * kReadSlot,
              kBarsAt = kImageAt + kImage, kSmem = kBarsAt + 3 * 2 * kSlots * 8;
constexpr int kSquare = 0, kLineMap = 1;
//: the fold tile's blocks a run-time count (the arm's form): MB of this value reads `Args::block_bits`
constexpr int kRunTime = 0;

struct Args {
  const uint4* values;   //: [T][128 B]
  const uint4* frows;    //: [T][48 B]: a level's chunk, a level's chunk, the scales'
  const uint4* rrows;    //: [T][64 B]
  const uint32_t* words; //: [2][T / 32] range words
  float* out;            //: [T][72] the readout's sums
  float* state;          //: [ctas][2 folds][128 threads][4 x (32 + 2)]: a tile's accumulators and its two rows' den
  int windows;
  int block_bits;        //: the run-time fold tile (kRunTime): its m64 blocks a step, as log2 (0, 1, 2)
};

__device__ __forceinline__ uint32_t bar(uint32_t base, int kind, int consumer, int slot) {
  return base + kBarsAt + 8 * ((kind * 3 + consumer) * kSlots + slot);
}

//: a value from a staged byte: (2^23 + byte) times the prefix less its bias (byte_expand's form)
__device__ __forceinline__ float value_of(uint32_t word, int at, float prefix, float bias) {
  return fmaf(__uint_as_float(__byte_perm(word, 0x4b000000u, 0x7650 | at)), prefix, -bias);
}

__device__ __forceinline__ float digit_of(uint32_t word, int at) {
  return __uint_as_float(__byte_perm(word, 0x4b000000u, 0x7650 | at)) - 8388608.0f;
}

//: a fold thread's A words for a step: tokens 2t, 2t+1, 2t+8, 2t+9 of the step's 16, rows g and g + 8 of its warp
//: block `blk` of the tile (its fourth of 64 leaves on M): the piece's level-0 word moves with it
template <int MAP>
__device__ __forceinline__ void fold_expand(uint32_t staged, int step, int blk, uint32_t (&a)[4]) {
  const int lane = lab::lane_id(), w = lab::warp_id() & 3, g = lane >> 2, t = lane & 3;
  float v[2][4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int token = 16 * step + 2 * t + (j & 1) + 8 * (j >> 1);
    const uint32_t row = staged + token * kFoldStaged;
    uint32_t w0, w1, w2;
    float scale;
    //: the row's level-0 and level-1 words this warp's piece needs, and the scale
    if constexpr (MAP == kLineMap) {
      asm volatile("ld.shared.b32 %0, [%1];" : "=r"(w0) : "r"(row + 4 * ((w + 4 * blk) >> 2)));
      asm volatile("ld.shared.b32 %0, [%1];" : "=r"(w1) : "r"(row + 16 + 4 * (g >> 2)));
      asm volatile("ld.shared.b32 %0, [%1];" : "=r"(w2) : "r"(row + 16 + 4 * ((g + 8) >> 2)));
    } else {
      asm volatile("ld.shared.b32 %0, [%1];" : "=r"(w0) : "r"(row + 4 * blk));
      asm volatile("ld.shared.b32 %0, [%1];" : "=r"(w1) : "r"(row + 16 + 4 * w));
      w2 = w1;
    }
    asm volatile("ld.shared.f32 %0, [%1];" : "=f"(scale) : "r"(row + 32));
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int m = g + 8 * r;
      //: the leaf's digits: line, level 0 the warp's, level 1 the row; square, a 4 x 4 piece a warp
      const int d0 = MAP == kLineMap ? w : m >> 2, d1 = MAP == kLineMap ? m : 4 * w + (m & 3);
      const float prefix = scale * digit_of(w0, d0 & 3);
      v[r][j] = value_of(r == 0 || MAP == kSquare ? w1 : w2, d1 & 3, prefix, 8388608.0f * prefix);
    }
  }
  a[0] = lab::bf16x2_round(v[0][0], v[0][1]);
  a[1] = lab::bf16x2_round(v[1][0], v[1][1]);
  a[2] = lab::bf16x2_round(v[0][2], v[0][3]);
  a[3] = lab::bf16x2_round(v[1][2], v[1][3]);
}

//: THE DEN (ruled 2026-11-29): a fold thread sums its A fragment's bf16-rounded coefficients a row (g and g + 8), the
//: words unpacked (a shift, a mask) and added; the row's four threads are reduced at the end
__device__ __forceinline__ void den_add(float (&den)[2], const uint32_t (&a)[4]) {
#pragma unroll
  for (int w = 0; w < 4; ++w) den[w & 1] += __uint_as_float(a[w] << 16) + __uint_as_float(a[w] & 0xffff0000u);
}

//: THE FOLD'S TILE is MB blocks of 64 leaves on M (a tile of 64 MB leaves, the cost model's choice): a step is MB
//: wgmmas sharing the step's B and token list, and ONE ring of three A buffers turns over every (step, block) issue --
//: issue i reads buffer i % 3; after its commit and the wait that retires issue i - 1, issue i + 1's fragment is
//: expanded into buffer (i + 1) % 3, which issue i - 2 read: 12 A registers whatever the tile
template <int MAP, int MB>
__device__ __forceinline__ void fold_role(const Args& p, uint32_t base, int fold) {
  constexpr int kTileCount = kBlocks / MB, kSteps = kSlotTokens / 16;
  float d[kBlocks][kFoldAcc] = {};
  float den[kBlocks][2] = {};
  const uint32_t ring = base + kFoldAt + fold * kSlots * kFoldSlot;
  uint32_t a[3][4];
  int fill = 0;
#pragma unroll 1
  for (int window = 0; window < p.windows; ++window) {
#pragma unroll
    for (int tile = 0; tile < kTileCount; ++tile) {
#pragma unroll 1
      for (int s = 0; s < kSlotsAWindow; ++s, ++fill) {
        const int slot = fill & 1;
        const uint32_t at = ring + slot * kFoldSlot;
        lab::mbar_wait(bar(base, 0, fold, slot), (fill >> 1) & 1);
        int count;
        asm volatile("ld.shared.b32 %0, [%1];" : "=r"(count) : "r"(at + kValueBytes + kSlotTokens * kFoldStaged));
        const uint64_t values = lab::wg_desc(at, 8, kGroupBytes / 16);
        fold_expand<MAP>(at + kValueBytes, 0, 0, a[0]);
        den_add(den[tile * MB], a[0]);
#pragma unroll
        for (int step = 0; step < kSteps; ++step) {
          if (16 * step < count) {
#pragma unroll
            for (int m = 0; m < MB; ++m) {
              constexpr int kRing = 3;
              const int i = step * MB + m;
              //: a fence an issue: its A was written since the last (one before the block, ptxas inserts its own on the
              //: divergent path and serializes, C7519 / C7520)
              lab::wg_fence();
              lab::wg_bf16_n64_rs_mn(d[tile * MB + m], a[i % kRing], values + static_cast<uint64_t>(step * 16));
              lab::wg_commit();
              //: issue i - 1 retired; issue i + 1's A expanded under issue i, into the buffer issue i - 2 read, after the
              //: wait closes the stage (written inside an open stage, ptxas serializes: C7513)
              lab::wg_wait<1>();
              const int next_step = m + 1 < MB ? step : step + 1, next_m = m + 1 < MB ? m + 1 : 0;
              if (next_step < kSteps) {
                fold_expand<MAP>(at + kValueBytes, next_step, next_m, a[(i + 1) % kRing]);
                den_add(den[tile * MB + next_m], a[(i + 1) % kRing]);
              }
            }
          }
        }
        lab::wg_wait<0>();
        lab::mbar_arrive(bar(base, 1, fold, slot));
      }
    }
  }
#pragma unroll
  for (int blk = 0; blk < kBlocks; ++blk) {
#pragma unroll
    for (int i = 0; i < kFoldAcc; ++i) lab::wg_hold(d[blk][i]);
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      den[blk][r] += __shfl_xor_sync(0xffffffffu, den[blk][r], 1);
      den[blk][r] += __shfl_xor_sync(0xffffffffu, den[blk][r], 2);
    }
  }
  float* mine = p.state + ((static_cast<long long>(blockIdx.x) * 2 + fold) * kGroup + (threadIdx.x & 127)) * kBlocks * (kFoldAcc + 2);
#pragma unroll
  for (int blk = 0; blk < kBlocks; ++blk) {
#pragma unroll
    for (int i = 0; i < kFoldAcc; ++i) mine[blk * (kFoldAcc + 2) + i] = d[blk][i];
    mine[blk * (kFoldAcc + 2) + kFoldAcc] = den[blk][0];
    mine[blk * (kFoldAcc + 2) + kFoldAcc + 1] = den[blk][1];
  }
}

//: one issue on block `blk` of the half box: the accumulators are selected by a uniform switch, so no register array is
//: indexed at run time; each case is the whole issue -- its fence, the wgmma and its commit -- one block (a fence
//: outside the case, ptxas inserts its own on the case's path and serializes, C7519)
__device__ __forceinline__ void issue_on(float (&d)[kBlocks][kFoldAcc], int blk, const uint32_t (&a)[4], uint64_t b) {
#define CARRY_ROLES_ISSUE(n)                \
  lab::wg_fence();                          \
  lab::wg_bf16_n64_rs_mn(d[n], a, b);       \
  lab::wg_commit();
  switch (blk) {
    case 0: CARRY_ROLES_ISSUE(0) break;
    case 1: CARRY_ROLES_ISSUE(1) break;
    case 2: CARRY_ROLES_ISSUE(2) break;
    default: CARRY_ROLES_ISSUE(3) break;
  }
#undef CARRY_ROLES_ISSUE
}

__device__ __forceinline__ void den_on(float (&den)[kBlocks][2], int blk, const uint32_t (&a)[4]) {
  switch (blk) {
    case 0: den_add(den[0], a); break;
    case 1: den_add(den[1], a); break;
    case 2: den_add(den[2], a); break;
    default: den_add(den[3], a); break;
  }
}

//: THE ARM'S FORM: the tile's m64 blocks a RUN-TIME count (`block_bits`), one instantiation. A slot's issues are one
//: run of (step, block) pairs, the issue loop unrolled by the ring's period (3) so issue i reads buffer i % 3 at a
//: static index, a run-time exit at the run's end; the next issue's A is expanded after the wait, into the buffer
//: the issue two back read
template <int MAP>
__device__ __forceinline__ void fold_role_rt(const Args& p, uint32_t base, int fold) {
  constexpr int kSteps = kSlotTokens / 16;
  float d[kBlocks][kFoldAcc] = {};
  float den[kBlocks][2] = {};
  const uint32_t ring = base + kFoldAt + fold * kSlots * kFoldSlot;
  const int bits = p.block_bits, mb = 1 << bits, tiles = kBlocks >> bits;
  uint32_t a[3][4];
  int fill = 0;
#pragma unroll 1
  for (int window = 0; window < p.windows; ++window) {
#pragma unroll 1
    for (int tile = 0; tile < tiles; ++tile) {
#pragma unroll 1
      for (int s = 0; s < kSlotsAWindow; ++s, ++fill) {
        const int slot = fill & 1;
        const uint32_t at = ring + slot * kFoldSlot;
        lab::mbar_wait(bar(base, 0, fold, slot), (fill >> 1) & 1);
        int count;
        asm volatile("ld.shared.b32 %0, [%1];" : "=r"(count) : "r"(at + kValueBytes + kSlotTokens * kFoldStaged));
        const uint64_t values = lab::wg_desc(at, 8, kGroupBytes / 16);
        const int steps = min(kSteps, (count + 15) >> 4), issues = steps << bits;
        fold_expand<MAP>(at + kValueBytes, 0, 0, a[0]);
        den_on(den, tile << bits, a[0]);
#pragma unroll 1
        for (int i = 0; i < issues; i += 3) {
#pragma unroll
          for (int r = 0; r < 3; ++r) {
            const int k = i + r;
            if (k >= issues) break;
            const int step = k >> bits, m = k & (mb - 1);
            issue_on(d, (tile << bits) + m, a[r], values + static_cast<uint64_t>(step * 16));
            lab::wg_wait<1>();
            if (k + 1 < issues) {
              const int next_step = (k + 1) >> bits, next_m = (k + 1) & (mb - 1);
              fold_expand<MAP>(at + kValueBytes, next_step, next_m, a[(r + 1) % 3]);
              den_on(den, (tile << bits) + next_m, a[(r + 1) % 3]);
            }
          }
        }
        lab::wg_wait<0>();
        lab::mbar_arrive(bar(base, 1, fold, slot));
      }
    }
  }
#pragma unroll
  for (int blk = 0; blk < kBlocks; ++blk) {
#pragma unroll
    for (int i = 0; i < kFoldAcc; ++i) lab::wg_hold(d[blk][i]);
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      den[blk][r] += __shfl_xor_sync(0xffffffffu, den[blk][r], 1);
      den[blk][r] += __shfl_xor_sync(0xffffffffu, den[blk][r], 2);
    }
  }
  float* mine = p.state + ((static_cast<long long>(blockIdx.x) * 2 + fold) * kGroup + (threadIdx.x & 127)) * kBlocks * (kFoldAcc + 2);
#pragma unroll
  for (int blk = 0; blk < kBlocks; ++blk) {
#pragma unroll
    for (int i = 0; i < kFoldAcc; ++i) mine[blk * (kFoldAcc + 2) + i] = d[blk][i];
    mine[blk * (kFoldAcc + 2) + kFoldAcc] = den[blk][0];
    mine[blk * (kFoldAcc + 2) + kFoldAcc + 1] = den[blk][1];
  }
}

//: a readout thread's A words for a k-step: readers g and g + 8 of its warp, leaves 2t, 2t+1, 2t+8, 2t+9 of the 16
__device__ __forceinline__ void read_expand(uint32_t staged, int k, uint32_t (&a)[4]) {
  const int lane = lab::lane_id(), w = lab::warp_id() & 3, g = lane >> 2, t = lane & 3;
  float v[2][4];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const uint32_t row = staged + (16 * w + g + 8 * r) * kReadStaged;
    uint32_t w0, w1;
    float scale;
    //: a read tile of 32 x 4 leaves, level 1 inner: a k-step's 16 leaves are 4 level-0 digits, all 4 of level 1
    asm volatile("ld.shared.b32 %0, [%1];" : "=r"(w0) : "r"(row + 4 * k));
    asm volatile("ld.shared.b32 %0, [%1];" : "=r"(w1) : "r"(row + 32));
    asm volatile("ld.shared.f32 %0, [%1];" : "=f"(scale) : "r"(row + 48));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int leaf = 2 * t + (j & 1) + 8 * (j >> 1);
      const float prefix = scale * digit_of(w0, leaf >> 2);
      v[r][j] = value_of(w1, leaf & 3, prefix, 8388608.0f * prefix);
    }
  }
  a[0] = lab::bf16x2_round(v[0][0], v[0][1]);
  a[1] = lab::bf16x2_round(v[1][0], v[1][1]);
  a[2] = lab::bf16x2_round(v[0][2], v[0][3]);
  a[3] = lab::bf16x2_round(v[1][2], v[1][3]);
}

__device__ __forceinline__ void read_adds(const Args& p, uint32_t indices, float (&d)[kAcc]) {
  const int lane = lab::lane_id(), w = lab::warp_id() & 3, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    uint32_t token;
    asm volatile("ld.shared.u16 %0, [%1];" : "=r"(token) : "r"(indices + 2 * (16 * w + g + 8 * r)));
    float* line = p.out + static_cast<long long>(token) * kN;
#pragma unroll
    for (int q = 0; q < kN / 8; ++q) {
      float* at = line + 8 * q + 2 * t;
      asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" ::"l"(at), "f"(d[4 * q + 2 * r]), "f"(d[4 * q + 2 * r + 1]) : "memory");
    }
  }
}

__device__ __forceinline__ void read_role(const Args& p, uint32_t base) {
  float d[2][kAcc];
  uint32_t a[3][4];
  const uint32_t ring = base + kReadAt;
  const uint64_t image = lab::held(lab::wg_desc(base + kImageAt, 8, 16));
  int fill = 0;
#pragma unroll 1
  for (int window = 0; window < p.windows; ++window) {
#pragma unroll 1
    for (int s = 0; s < kReadTiles * kSlotsAWindow; s += 2) {
#pragma unroll
      for (int blk = 0; blk < 2; ++blk, ++fill) {
        const int slot = fill & 1;
        const uint32_t at = ring + slot * kReadSlot;
        lab::mbar_wait(bar(base, 0, 2, slot), (fill >> 1) & 1);
        read_expand(at, 0, a[0]);
#pragma unroll
        for (int k = 0; k < kReadK; ++k) {
          lab::wg_fence();
          lab::wg_bf16_n72_rs(d[blk], a[k % 3], image + static_cast<uint64_t>(k * kN * 32 / 16), k != 0);
          lab::wg_commit();
          lab::wg_wait<1>();
          if (k + 1 < kReadK) read_expand(at, k + 1, a[(k + 1) % 3]);
        }
        lab::wg_wait<0>();
#pragma unroll
        for (int i = 0; i < kAcc; ++i) lab::wg_hold(d[blk][i]);
        //: the block's adds, from registers; the next block's steps issue behind them
        read_adds(p, at + kSlotTokens * kReadStaged, d[blk]);
        lab::mbar_arrive(bar(base, 1, 2, slot));
      }
    }
  }
}

//: the supply: warp c serves consumer c (the two folds, the readout); a slot is 64 tokens of a tile-window's list
template <int MB>
__device__ __forceinline__ void supply_role(const Args& p, uint32_t base) {
  const int c = lab::warp_id() & 3, lane = lab::lane_id();
  if (c == 3) return;
  const int per_window = c < 2 ? (MB == kRunTime ? kBlocks >> p.block_bits : kBlocks / MB) * kSlotsAWindow : kReadTiles * kSlotsAWindow;
  const uint32_t ring = c < 2 ? base + kFoldAt + c * kSlots * kFoldSlot : base + kReadAt;
  const int slot_bytes = c < 2 ? kFoldSlot : kReadSlot;
  int fill = 0;
#pragma unroll 1
  for (int window = 0; window < p.windows; ++window) {
    const int first = (blockIdx.x * p.windows + window) * kWindow;
#pragma unroll 1
    for (int s = 0; s < per_window; ++s, ++fill) {
      const int slot = fill & 1, part = s % kSlotsAWindow;
      const uint32_t at = ring + slot * slot_bytes;
      if (fill >= kSlots) lab::mbar_wait(bar(base, 1, c, slot), ((fill >> 1) - 1) & 1);
      //: the slot's 64 tokens: two words of 32, each the AND of the tile's two levels' range words
      int count = 0;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int word = (first + part * kSlotTokens) / 32 + h;
        const uint32_t live = __ldg(p.words + word) & __ldg(p.words + (gridDim.x * p.windows * kWindow / 32) + word);
        const bool mine = (live >> lane) & 1;
        const uint32_t ballot = __ballot_sync(0xffffffffu, mine);
        const int place = count + __popc(ballot & ((1u << lane) - 1));
        if (mine) {
          const int token = first + part * kSlotTokens + 32 * h + lane;
          if (c < 2) {
#pragma unroll
            for (int q = 0; q < 8; ++q) lab::cp_async16(at + q * kGroupBytes + place * 16, p.values + token * 8 + q);
#pragma unroll
            for (int q = 0; q < 3; ++q) lab::cp_async16(at + kValueBytes + place * kFoldStaged + 16 * q, p.frows + token * 3 + q);
          } else {
#pragma unroll
            for (int q = 0; q < 4; ++q) lab::cp_async16(at + place * kReadStaged + 16 * q, p.rrows + token * 4 + q);
            asm volatile("st.shared.u16 [%0], %1;" ::"r"(at + kSlotTokens * kReadStaged + 2 * place), "h"(static_cast<uint16_t>(token)));
          }
        }
        count += __popc(ballot);
      }
      if (lane == 0) {
        const uint32_t where = c < 2 ? at + kValueBytes + kSlotTokens * kFoldStaged : at + kSlotTokens * kReadStaged + 2 * kSlotTokens + 64;
        asm volatile("st.shared.b32 [%0], %1;" ::"r"(where), "r"(count));
      }
      lab::bulk_fence();
      lab::mbar_arrive_when_landed(bar(base, 0, c, slot));
    }
  }
}

template <int MAP, int MB, int FOLD, int READ, int SUPPLY>
__global__ void __launch_bounds__(kThreads, 1) roles(Args p, long long* times) {
  extern __shared__ __align__(128) uint8_t smem[];
  const uint32_t base = lab::smem(smem);
  const int tid = threadIdx.x, role = tid >> 7;
  //: the den's ones column and every other value channel of the image: ones (an all-ones tile reads the same in any layout)
  for (int i = tid; i < kImage / 4; i += kThreads) reinterpret_cast<uint32_t*>(smem + kImageAt)[i] = 0x3f803f80u;
  if (tid < 3 * kSlots) {
    lab::mbar_init(bar(base, 0, tid / kSlots, tid % kSlots), 32);
    lab::mbar_init(bar(base, 1, tid / kSlots, tid % kSlots), kGroup);
  }
  lab::bulk_fence();
  __syncthreads();
  lab::WarpSpan clock;
  clock.start();
  if (role < 2) {
    lab::regs_up<FOLD>();
    if constexpr (MB == kRunTime) fold_role_rt<MAP>(p, base, role);
    else fold_role<MAP, MB>(p, base, role);
  } else if (role == 2) {
    lab::regs_down<READ>();
    read_role(p, base);
  } else {
    lab::regs_down<SUPPLY>();
    supply_role<MB>(p, base);
  }
  clock.stop(times);
}

}  // namespace carry_roles

template <int MAP, int MB, int FOLD, int READ, int SUPPLY>
void run(lab::Bench& b, carry_roles::Args p, int tokens) {
  using namespace carry_roles;
  const std::string name = std::string("a fold tile of ") + std::to_string(64 * (MB == kRunTime ? 1 << p.block_bits : MB))
                           + (MB == kRunTime ? " leaves (a run-time count), fold " : " leaves, fold ") + std::to_string(FOLD) + ", readout " + std::to_string(READ) + ", supply "
                           + std::to_string(SUPPLY) + (MAP == kSquare ? ", square" : ", line") + " mapping";
  auto k = roles<MAP, MB, FOLD, READ, SUPPLY>;
  LAB_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
  LAB_CHECK(cudaMemset(p.out, 0, sizeof(float) * tokens * kN));
  k<<<b.sms, kThreads, kSmem>>>(p, b.times);
  LAB_CHECK(cudaDeviceSynchronize());
  std::vector<float> state(static_cast<size_t>(b.sms) * 2 * kGroup * kBlocks * (kFoldAcc + 2)), out(static_cast<size_t>(tokens) * kN);
  LAB_CHECK(cudaMemcpy(state.data(), p.state, state.size() * sizeof(float), cudaMemcpyDeviceToHost));
  LAB_CHECK(cudaMemcpy(out.data(), p.out, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
  //: every token is live and every coefficient and value one: a fold accumulator is the tokens it folded, and so is a
  //: row's den (its 4 threads' sums of the coefficients, reduced); a reader's line is its read tiles' leaves
  const float folded = static_cast<float>(p.windows * kWindow), read = static_cast<float>(kReadTiles * kReadK * 16);
  long long wrong = 0;
  for (float v : state) wrong += v != folded;
  for (float v : out) wrong += v != read;
  b.check(name, wrong == 0, std::to_string(wrong) + " of " + std::to_string(state.size() + out.size())
                                + " accumulators and output sums differ from the host's counts");
  const lab::Samples cycles = b.variant([&] { k<<<b.sms, kThreads, kSmem>>>(p, b.times); },
                                        [&] { return b.span(kThreads / 32) / p.windows; });
  b.record(name, "cycles a window a CTA", cycles);
}

int main(int argc, char** argv) {
  using namespace carry_roles;
  lab::Bench b(argc, argv);
  //: the splits that compile without a spill, at fold tiles of 64, 128 and 256 leaves: the fold at 176 beside the
  //: readout's 104 and the supply's 40, and (the 64-leaf tile) beside 96 and 32 (the compile observations on the page: the
  //: fold spills at 168, and at 160 ptxas serializes its steps for want of registers, C7512; the readout at 88 with the
  //: supply at 24 spills -- such a form does not build)
  const int splits[5][4] = {{1, 176, 104, 40}, {1, 176, 96, 32}, {2, 176, 104, 40}, {4, 176, 104, 40}, {kRunTime, 176, 104, 40}};
  for (int map = 0; map < 2; ++map)
    for (const auto& s : splits) {
      const std::string k = lab::kernel("roles", {map, s[0], s[1], s[2], s[3]});
      b.expect(k, "HGMMA", ">=", 2);
      //: a step that may be absent (past a slot's valid count) sits under a forward branch behind its own fence, and
      //: the slots' barrier waits are loops: the form's branches
      b.expect(k, "BSSY", "<=", 40);
      //: the supply's list (a ballot a word) and the barrier waits' retries inside the role loops
      b.expect(k, "LOOP_CONVERGENCE", "<=", 22);
      //: THE FORM: the readout's adds go from its registers to global memory between its blocks' steps (no drain)
      b.expect(k, "STEP_GLOBAL", "<=", 40);
      b.exempt(k, "a register probe: the roles' steady loops at their counts, no kernel's budget");
    }
  if (b.expect_only) return 0;
  const int windows = 4, tokens = b.sms * windows * kWindow;
  Args p{};
  std::vector<uint16_t> ones(static_cast<size_t>(tokens) * 64, 0x3f80);
  std::vector<uint8_t> frows(static_cast<size_t>(tokens) * kFoldStaged, 1), rrows(static_cast<size_t>(tokens) * kReadStaged, 1);
  for (int t = 0; t < tokens; ++t) {
    const float one = 1.0f;
    std::memcpy(frows.data() + static_cast<size_t>(t) * kFoldStaged + 32, &one, 4);
    std::memcpy(rrows.data() + static_cast<size_t>(t) * kReadStaged + 48, &one, 4);
  }
  std::vector<uint32_t> words(2 * static_cast<size_t>(tokens) / 32, 0xffffffffu);
  void *values, *fr, *rr, *wd, *out, *state;
  LAB_CHECK(cudaMalloc(&values, ones.size() * 2));
  LAB_CHECK(cudaMalloc(&fr, frows.size()));
  LAB_CHECK(cudaMalloc(&rr, rrows.size()));
  LAB_CHECK(cudaMalloc(&wd, words.size() * 4));
  LAB_CHECK(cudaMalloc(&out, sizeof(float) * tokens * kN));
  LAB_CHECK(cudaMalloc(&state, sizeof(float) * b.sms * 2 * kGroup * kBlocks * (kFoldAcc + 2)));
  LAB_CHECK(cudaMemcpy(values, ones.data(), ones.size() * 2, cudaMemcpyHostToDevice));
  LAB_CHECK(cudaMemcpy(fr, frows.data(), frows.size(), cudaMemcpyHostToDevice));
  LAB_CHECK(cudaMemcpy(rr, rrows.data(), rrows.size(), cudaMemcpyHostToDevice));
  LAB_CHECK(cudaMemcpy(wd, words.data(), words.size() * 4, cudaMemcpyHostToDevice));
  p = {static_cast<const uint4*>(values), static_cast<const uint4*>(fr), static_cast<const uint4*>(rr),
       static_cast<const uint32_t*>(wd), static_cast<float*>(out), static_cast<float*>(state), windows, 0};
  run<kSquare, 1, 176, 104, 40>(b, p, tokens);
  run<kSquare, 1, 176, 96, 32>(b, p, tokens);
  run<kSquare, 2, 176, 104, 40>(b, p, tokens);
  run<kSquare, 4, 176, 104, 40>(b, p, tokens);
  run<kLineMap, 1, 176, 104, 40>(b, p, tokens);
  run<kLineMap, 1, 176, 96, 32>(b, p, tokens);
  run<kLineMap, 2, 176, 104, 40>(b, p, tokens);
  run<kLineMap, 4, 176, 104, 40>(b, p, tokens);
  //: THE ARM'S FORM, one instantiation at each of the run-time block counts
  for (int map = 0; map < 2; ++map)
    for (int bits = 0; bits <= 2; ++bits) {
      p.block_bits = bits;
      if (map == kSquare) run<kSquare, kRunTime, 176, 104, 40>(b, p, tokens);
      else run<kLineMap, kRunTime, 176, 104, 40>(b, p, tokens);
    }
  return 0;
}
