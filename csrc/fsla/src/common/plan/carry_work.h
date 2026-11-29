// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// THE CARRY'S WORK FUNCTION AND ITS CARVE (docs/internals/common/plan/carry_work.md): a side's execution tile priced by stream on the card's rates, the tile rule, the box
// search over every budget-filling shape, the call's floor with its wave tail. One text for the host and the device; the desk model it reproduces is measure/floors/carry_model.
#pragma once

#include <math.h>

#include <cstdint>

#include "plan/levels.h"

//: what the device's search calls is the host's too; a loop over the levels (or a chunk's terms, or a free tile's doublings) is unrolled where the CUDA compiler reads the
//: file, every choice in it a select, so no array is indexed at run time there (no stack frame) and no branch splits a warp -- see
//: docs/internals/common/plan/carry_work.md#register-shaped
#if defined(__CUDACC__)
#define FSLA_CARRY_FN __host__ __device__
#define FSLA_CARRY_UNROLL _Pragma("unroll")
#else
#define FSLA_CARRY_FN
#define FSLA_CARRY_UNROLL
#endif

namespace fsla::plan {

//: FIXED by the interface: a call has at most 4 levels, each at most 256 digits wide (8 bits); no card decides them
inline constexpr int kCarryMaxLevels = 4;
//: FIXED by the interface, as `kCarryMaxLevels`
inline constexpr int kCarryMaxWidthBits = 8;
//: FIXED by the rates' form: the L2's shared rows are four footprints (warpline's `l2.shared`)
inline constexpr int kCarryL2Rows = 4;
//: FIXED by the arms: a CTA's channel share, the step's N, is 8, 16, 32 or 64
inline constexpr int kCarryStepWidths = 4;
//: FIXED by the arms: a box holds at most the leaf budget at the narrowest channel share, 2 x 128 x 128 / 8 = 2^12 leaves, so a tile grows at most 12 doublings
inline constexpr int kCarryMaxLeafBits = 12;

//: THE CARD'S WINDOW, in tokens: the tree's one statement of it, the card's compute capability's (plan/levels.h `window_of_cc`)
inline constexpr int kCarryCardWindow = window_of_cc(kHopperCc);

//: THE CARD'S RATES the work function prices with -- see docs/internals/common/plan/carry_work.md#rates
struct CarryRates {
  double clock_ghz;
  int sms;
  int window;
  double step_cycles[kCarryStepWidths];
  double smem_bytes_a_cycle;
  double land_a_line;
  double ldg_sector;
  double ldg_line;
  double stmatrix;
  double issue;
  double drain_a_byte;
  double hbm_read;
  double hbm_read_clock_ghz;
  double l2_footprint[kCarryL2Rows];
  double l2_rate[kCarryL2Rows];
  double l2_clock_ghz[kCarryL2Rows];
};

//: THE ONE ACCESSOR of the rates: the H100 80GB HBM3's -- see docs/internals/common/plan/carry_work.md#rates
FSLA_CARRY_FN constexpr CarryRates carry_card_rates() {
  return CarryRates{2.04,
                    132,
                    kCarryCardWindow,
                    {18.0, 20.0, 24.0, 384.11148 / 12},
                    128.0,
                    0.50,
                    1.58 / 4,
                    1.0,
                    1.0,
                    3.18056,
                    19.2 / 256,
                    12.4152,
                    1.9634,
                    {131072, 1048576, 4194304, 16777216},
                    {62.2725, 48.268, 44.559, 50.536},
                    {1.9065, 1.9452, 1.9487, 1.9545}};
}

//: 1 / x for a positive normal x: on the device the approximation and two Newton steps, no slow path (no branch); on the host the division
FSLA_CARRY_FN inline double carry_rcp(double x) {
#if defined(__CUDA_ARCH__)
  double y;
  asm("rcp.approx.ftz.f64 %0, %1;" : "=d"(y) : "d"(x));
  y = fma(y, fma(-x, y, 1.0), y);
  return fma(y, fma(-x, y, 1.0), y);
#else
  return 1.0 / x;
#endif
}

//: sqrt(x) for a positive normal x: on the device the reciprocal root's approximation, two Newton steps and a correction, no slow path; on the host the library's
FSLA_CARRY_FN inline double carry_sqrt(double x) {
#if defined(__CUDA_ARCH__)
  double y;
  asm("rsqrt.approx.ftz.f64 %0, %1;" : "=d"(y) : "d"(x));
  const double h = 0.5 * x;
  y = fma(y, fma(-h * y, y, 0.5), y);
  y = fma(y, fma(-h * y, y, 0.5), y);
  const double s = x * y;
  return fma(fma(-s, s, x), 0.5 * y, s);
#else
  return sqrt(x);
#endif
}

//: the step's N a CTA's channel share: 8, 16, 32 or 64, its index in `step_cycles`; -1 for any other
FSLA_CARRY_FN constexpr int carry_step_index(int dv) {
  return dv == 8 ? 0 : dv == 16 ? 1 : dv == 32 ? 2 : dv == 64 ? 3 : -1;
}

//: THE LEAF BUDGET of a channel share: the two folds' accumulators (2 x 128 threads x 128 registers) over `dv`
FSLA_CARRY_FN constexpr int carry_leaf_budget(int dv) { return 2 * 128 * 128 / dv; }

//: A SIDE'S DENSITY on a level as a share of its digits: the byte `b` is `(b + 1) / 256`, a level-side with no mask whole
FSLA_CARRY_FN constexpr double carry_density(int masked, int level, int byte) {
  return (masked >> level & 1) != 0 ? (byte + 1) / 256.0 : 1.0;
}

//: A CELL: `levels` levels in the declared order and `inner` the state's storage-innermost of them, each side's density a level, `heads` read heads of one write head,
//: `tokens` tokens, the CTA's channel share `dv` and its leaf budget `budget`; every array whole (a level past `levels` read and ignored)
struct CarryCell {
  int levels;
  int inner;
  int width[kCarryMaxLevels];
  double write_p[kCarryMaxLevels];
  double read_p[kCarryMaxLevels];
  int heads;
  std::int64_t tokens;
  int dv;
  int budget;
};

//: THE SUPPLY'S FORM a tile is priced in -- see docs/internals/common/plan/carry_work.md#forms
enum class CarrySupply : int { kSelf = 0, kSelfLow = 1, kStaged = 2, kRefined = 3 };
enum class CarryMapping : int { kSquare = 0, kLine = 1 };
//: THE MASK'S FORM, OPEN: a per-level pass's range words the supply reads, or no pass and the producer's masks read by the supply -- see
//: docs/internals/common/plan/carry_work.md#masks
enum class CarryMask : int { kLevelPass = 0, kNoPass = 1 };

struct CarryForm {
  CarrySupply supply;
  CarryMapping mapping;
  CarryMask mask;
  int fold_cap;
};

//: THE RULED PARTS OF THE FORM: the light supply's staged layout, the square mapping, a fold tile within a fold warpgroup's half of the budget; the mask's form is the
//: caller's, the choice between a per-level pass and none OPEN
FSLA_CARRY_FN constexpr CarryForm carry_ruled_form(int budget, CarryMask mask) {
  return CarryForm{CarrySupply::kRefined, CarryMapping::kSquare, mask, budget / 2};
}

enum CarryStream : int {
  kCarryTensor = 0,
  kCarrySmem = 1,
  kCarryIssue = 2,
  kCarryDrain = 3,
  kCarryL2 = 4,
  kCarryStreams = 5
};

//: a (CTA, window)'s work: `cost[CarryStream]` in cycles (issue in warp instructions, L2 in bytes) and the counts beside them
struct CarryWork {
  double cost[kCarryStreams];
  double steps, lists, list_tokens, adds_lines, supply_issue;
  double kmax;
  bool f16;
};

FSLA_CARRY_FN inline CarryWork carry_add(const CarryWork& a, const CarryWork& b) {
  CarryWork out = a;
  FSLA_CARRY_UNROLL
  for (int s = 0; s < kCarryStreams; ++s) out.cost[s] = a.cost[s] + b.cost[s];
  out.steps = a.steps + b.steps;
  out.lists = a.lists + b.lists;
  out.list_tokens = a.list_tokens + b.list_tokens;
  out.adds_lines = a.adds_lines + b.adds_lines;
  out.supply_issue = a.supply_issue + b.supply_issue;
  return out;
}

FSLA_CARRY_FN inline std::int64_t carry_product(const int* t, int levels) {
  std::int64_t n = 1;
  FSLA_CARRY_UNROLL
  for (int l = 0; l < kCarryMaxLevels; ++l) n *= l < levels ? t[l] : 1;
  return n;
}

FSLA_CARRY_FN inline std::int64_t carry_leaves(const CarryCell& c) {
  return carry_product(c.width, c.levels);
}

FSLA_CARRY_FN inline std::int64_t carry_box_leaves(const CarryCell& c) {
  const std::int64_t n = carry_leaves(c);
  return n < c.budget ? n : c.budget;
}

//: a power of two's log2 (0 for 1): a width's, a tile's or a box's, at most 2^12; on the device the leading zeros' count
FSLA_CARRY_FN inline int carry_bits(std::int64_t extent) {
#if defined(__CUDA_ARCH__)
  return 31 - __clz(static_cast<int>(extent) | 1);
#else
  int bits = 0;
  for (int b = 1; b <= kCarryMaxLeafBits; ++b) bits += extent >= (std::int64_t{1} << b) ? 1 : 0;
  return bits;
#endif
}

//: A LEVEL-SIDE'S LIVE SHARE of `t` digits (a power of two at most 256): 1 - (1 - p)^t, the power by squaring
FSLA_CARRY_FN inline double carry_live_share(double p, int t) {
  double q = 1.0 - p;
  FSLA_CARRY_UNROLL
  for (int b = 1; b <= kCarryMaxWidthBits; ++b) {
    if (t >= (1 << b)) q *= q;
  }
  return 1.0 - q;
}

//: A TILE'S KEY: its dense levels' extents 1, its extents ascending in the levels' order among the levels of one density (a selection sort a density); every tile of a key
//: has the key's share bitwise, so a side prices a density product once -- see docs/internals/common/plan/carry_work.md#keys
FSLA_CARRY_FN inline void carry_key_tile(const double* p, const int* t, int levels, int* key) {
  FSLA_CARRY_UNROLL
  for (int l = 0; l < kCarryMaxLevels; ++l) key[l] = l < levels && p[l] < 1.0 ? t[l] : 1;
  FSLA_CARRY_UNROLL
  for (int i = 0; i < kCarryMaxLevels; ++i) {
    FSLA_CARRY_UNROLL
    for (int j = i + 1; j < kCarryMaxLevels; ++j) {
      const int a = key[i], b = key[j];
      const bool swap = j < levels && p[i] == p[j] && a > b;
      key[i] = swap ? b : a;
      key[j] = swap ? a : b;
    }
  }
}

//: the share of a window's tokens live on a tile: live on one of its digits on every level, the digits independent within a level; the product over its key's extents
FSLA_CARRY_FN inline double carry_p_tile(const double* p, const int* t, int levels) {
  int key[kCarryMaxLevels];
  carry_key_tile(p, t, levels, key);
  double out = 1.0;
  FSLA_CARRY_UNROLL
  for (int l = 0; l < kCarryMaxLevels; ++l)
    out *= l < levels ? carry_live_share(p[l], key[l]) : 1.0;
  return out;
}

//: the terms `lo .. hi` of a Binomial(n, p)'s sum: eight deviations a side and seven terms more above (a small mean's skew), never past the desk's twelve
FSLA_CARRY_FN inline void carry_e_ceil_span(std::int64_t n, double p, std::int64_t* lo,
                                            std::int64_t* hi) {
  const double mean = n * p, sd = carry_sqrt(n * p * (1 - p));
  const double up = 8 * sd + 7 < 12 * sd + 3 ? 8 * sd + 7 : 12 * sd + 3;
  const auto low = static_cast<std::int64_t>(mean - 8 * sd - 2);
  const auto high = static_cast<std::int64_t>(mean + up);
  *lo = low > 0 ? low : 0;
  *hi = high < n ? high : n;
}

//: FIXED by the sum's form: a CHUNK is 16 terms from a multiple of 16, so `ceil(x / k)` (k 16 or 64) is one value over it but at its first term
inline constexpr int kCarryChunk = 16;

//: a span's chunks
FSLA_CARRY_FN inline std::int64_t carry_span_chunks(std::int64_t lo, std::int64_t hi) {
  return hi / kCarryChunk - lo / kCarryChunk + 1;
}

//: a chunk's sum: `w` its weights relative to its first term's, `r` the next chunk's first weight relative to the same
struct CarryChunkSum {
  double w, r;
};

//: A CHUNK of a span: the terms `x0 .. x0 + 15` by a backward Horner of exact fractions (no division a term), a term's ratio to the next `(n - x) / (x + 1) * ratio`
//: (`ratio` = p / (1 - p)), 0 at `hi` and past it -- see docs/internals/common/plan/carry_work.md#binomial
FSLA_CARRY_FN inline CarryChunkSum carry_chunk(std::int64_t n, double ratio, std::int64_t hi,
                                               std::int64_t x0) {
  const double n1 = static_cast<double>(n + 1);
  const auto past = static_cast<int>(hi - x0);
  double d = static_cast<double>(x0 + kCarryChunk), wn = 0.0, b = 1.0, rn = 1.0;
  FSLA_CARRY_UNROLL
  for (int i = kCarryChunk - 1; i >= 0; --i) {
    const double nr = i < past ? (n1 - d) * ratio : 0.0;
    const double bd = d * b;
    wn = fma(nr, wn, bd);
    rn = nr * rn;
    b = bd;
    d -= 1.0;
  }
  const double inv = carry_rcp(b);
  return CarryChunkSum{wn * inv, rn * inv};
}

//: the chunks of a span joined from the top: the weights' sum and the sum of `ceil(x / k)` times the weights, both relative to the lowest joined chunk's first term
struct CarryJoin {
  double w, c;
};

//: E[ceil(X / k)] where X is n: its whole share's closed form, k = 2^kbits
FSLA_CARRY_FN inline double carry_e_ceil_whole(std::int64_t n, int kbits) {
  return static_cast<double>((n + (std::int64_t{1} << kbits) - 1) >> kbits);
}

//: A CHUNK'S VALUED SUM: `ceil(x / k)` times its weights (k = 2^kbits): its value `ceil((x0 + 1) / k)` over its terms, one less at its first where `x0` is a multiple of `k`
FSLA_CARRY_FN inline double carry_chunk_value(const CarryChunkSum& s, std::int64_t x0, int kbits) {
  const std::int64_t k = std::int64_t{1} << kbits;
  const double value = static_cast<double>((x0 + k) >> kbits),
               first = (x0 & (k - 1)) == 0 ? 1.0 : 0.0;
  return fma(value, s.w, -first);
}

//: A CHUNK JOINED below the chunks joined so far, its sum `s` and valued sum `c`; a chunk of no weight and ratio 1 joins as nothing
FSLA_CARRY_FN inline void carry_join(CarryJoin* j, const CarryChunkSum& s, double c) {
  j->w = fma(s.r, j->w, s.w);
  j->c = fma(s.r, j->c, c);
}

//: E[ceil(X / k)], X ~ Binomial(n, p), k a power of two: the span's chunks from the top, the sum over the span's own mass
FSLA_CARRY_FN inline double carry_e_ceil(std::int64_t n, double p, int k) {
  const int kbits = carry_bits(k);
  if (p >= 1.0) return carry_e_ceil_whole(n, kbits);
  if (p <= 0.0) return 0.0;
  std::int64_t lo = 0, hi = 0;
  carry_e_ceil_span(n, p, &lo, &hi);
  const double ratio = p * carry_rcp(1.0 - p);
  CarryJoin j{0.0, 0.0};
  for (std::int64_t x0 = hi / kCarryChunk * kCarryChunk; x0 >= lo / kCarryChunk * kCarryChunk;
       x0 -= kCarryChunk) {
    const CarryChunkSum sum = carry_chunk(n, ratio, hi, x0);
    carry_join(&j, sum, carry_chunk_value(sum, x0, kbits));
  }
  return j.c * carry_rcp(j.w);
}

FSLA_CARRY_FN inline double carry_sectors(const int* t, int levels) {
  double out = 0;
  FSLA_CARRY_UNROLL
  for (int l = 0; l < kCarryMaxLevels; ++l) out += l < levels ? (t[l] + 31) / 32 : 0;
  return out + 1;
}

FSLA_CARRY_FN inline double carry_chunks(const int* t, int levels) {
  double out = 0;
  FSLA_CARRY_UNROLL
  for (int l = 0; l < kCarryMaxLevels; ++l) out += l < levels ? (t[l] + 15) / 16 : 0;
  return out + 1;
}

//: the share of a 128-byte line's `m` tokens (a power of two) a listed token's line is not shared with
FSLA_CARRY_FN inline double carry_line_share(double p, int m) {
  const double share = carry_live_share(p, m) * carry_rcp(m * p);
  return p <= 0 || m <= 1 ? 1.0 : share;
}

FSLA_CARRY_FN inline double carry_row_lines(const int* t, int levels, double p) {
  double out = 0;
  FSLA_CARRY_UNROLL
  for (int l = 0; l < kCarryMaxLevels; ++l) {
    const double lines = t[l] / 128.0, shared = carry_line_share(p, 128 >> carry_bits(t[l]));
    const double one = t[l] >= 128 ? lines : shared;
    out += l < levels ? one : 0.0;
  }
  return out + carry_line_share(p, 8);
}

FSLA_CARRY_FN inline double carry_value_ops(int levels) { return 2.5 + 0.2 * (levels - 1); }

inline constexpr double kCarryDenOps = 2.0;
inline constexpr double kCarryF16Kmax = 150;

//: a fold warp's 16 rows of a tile, an extent a level: along the inner level (line), or as square as the tile allows (the level of the least extent with room doubled, the
//: higher on a tie); in bits, each choice a select
FSLA_CARRY_FN inline void carry_piece(const int* t, int levels, CarryMapping mapping, int* piece) {
  int tb[kCarryMaxLevels], pb[kCarryMaxLevels];
  int tile_bits = 0;
  FSLA_CARRY_UNROLL
  for (int l = 0; l < kCarryMaxLevels; ++l) {
    tb[l] = l < levels ? carry_bits(t[l]) : 0;
    tile_bits += tb[l];
    pb[l] = 0;
  }
  const int rows = tile_bits < 4 ? tile_bits : 4;
  int lb[kCarryMaxLevels], left = rows;
  FSLA_CARRY_UNROLL
  for (int l = kCarryMaxLevels - 1; l >= 0; --l) {
    lb[l] = tb[l] < left ? tb[l] : left;
    left -= lb[l];
  }
  FSLA_CARRY_UNROLL
  for (int step = 0; step < 4; ++step) {
    int pick = -1, least = 0;
    FSLA_CARRY_UNROLL
    for (int l = kCarryMaxLevels - 1; l >= 0; --l) {
      const bool better = (l < levels) & (pb[l] < tb[l]) & ((pick < 0) | (pb[l] < least));
      least = better ? pb[l] : least;
      pick = better ? l : pick;
    }
    FSLA_CARRY_UNROLL
    for (int l = 0; l < kCarryMaxLevels; ++l) pb[l] += (step < rows) & (l == pick) ? 1 : 0;
  }
  FSLA_CARRY_UNROLL
  for (int l = 0; l < kCarryMaxLevels; ++l) pb[l] = mapping == CarryMapping::kLine ? lb[l] : pb[l];
  FSLA_CARRY_UNROLL
  for (int l = 0; l < kCarryMaxLevels; ++l) piece[l] = 1 << pb[l];
}

//: the refined fold's instructions a value: the expansion's (a thread's two rows' prefixes, digits, FFMA and F2FP) and the den's
FSLA_CARRY_FN inline double carry_fold_ops(const int* t, int levels, CarryMapping mapping) {
  int piece[kCarryMaxLevels];
  carry_piece(t, levels, mapping, piece);
  bool share = false;
  FSLA_CARRY_UNROLL
  for (int l = 0; l < kCarryMaxLevels; ++l) share = share | ((l == levels - 1) & (piece[l] >= 16));
  const double prefixes = share ? 1 : 2, digits = share ? 2 : 1;
  const double ops = (prefixes * (3 + 2 * (levels - 2)) + digits + 2 + 1) / 2 + kCarryDenOps;
  return levels == 1 ? 2.5 + kCarryDenOps : ops;
}

FSLA_CARRY_FN inline CarryWork carry_zero() { return CarryWork{}; }

//: a side's mask reads a (tile, window) with no pass: the list's instructions more than the per-level pass's, the shared pipe's cycles, the L2 bytes
struct CarryMaskReads {
  int more;
  double smem, l2;
};

//: THE NO-PASS FORM'S READS of a side's masks (densities `p`) a (tile, window): a masked level's range in the producer's token-packed masks, a 16-byte load a lane along
//: the window's rows, ORed in a lane, across a token word's lanes and to its lane; a dense level-side priced as the per-level pass prices its word -- see
//: docs/internals/common/plan/carry_work.md#masks
FSLA_CARRY_FN inline CarryMaskReads carry_no_pass(const CarryCell& c, const CarryRates& r,
                                                  const int* t, const double* p) {
  const int words = r.window / 32, warp = 32;
  CarryMaskReads m{0, 0.0, 0.0};
  //: every choice below a product by a flag, so the loop is straight code on the device (no join)
  FSLA_CARRY_UNROLL
  for (int l = 0; l < kCarryMaxLevels; ++l) {
    const int x = t[l], w = c.width[l];
    const int loads = (words * x + 127) / 128, ors = loads * (x / 2 < 2 ? x / 2 : 2);
    const int lanes = x / 4 < warp ? x / 4 : warp, spans = x / (4 * warp) > 1 ? x / (4 * warp) : 1;
    const int one = spans == 1, wide = x >= 8, own = 4 * w >= 128;
    const int units = words + (loads - words) * one;
    const int across = wide * (units * 2 * (carry_bits(lanes) + 1) + words * (spans - 1));
    const int shared = words * 4 * w / 128;
    const int lines = shared + (words * ((4 * x + 127) / 128) - shared) * own;
    const int in = l < c.levels, masked = in & (p[l] < 1.0), dense = in & !masked;
    m.more += masked * (loads + ors + across - 1);
    m.smem += masked * (lines * r.ldg_line) + dense * (4 * r.ldg_sector);
    m.l2 += masked * (words * 32.0 * ((x + 7) / 8)) + dense * 128.0;
  }
  return m;
}

FSLA_CARRY_FN inline double carry_b_read(const CarryCell& c, const CarryRates& r) {
  return 16.0 * c.dv * 2 * carry_rcp(r.smem_bytes_a_cycle);
}

//: the step's cycles at the cell's channel share, chosen by a select
FSLA_CARRY_FN inline double carry_step(const CarryCell& c, const CarryRates& r) {
  const int at = carry_step_index(c.dv);
  return at == 0   ? r.step_cycles[0]
         : at == 1 ? r.step_cycles[1]
         : at == 2 ? r.step_cycles[2]
                   : r.step_cycles[3];
}

FSLA_CARRY_FN inline double carry_extent_sum(const int* t, int levels) {
  double out = 0;
  FSLA_CARRY_UNROLL
  for (int l = 0; l < kCarryMaxLevels; ++l) out += l < levels ? t[l] : 0;
  return out;
}

//: THE FOLD over the box in tiles of `t`, a (CTA, window), the tile's share `P` and `Ec` = E[ceil(live tokens / 16)] given; `kRefined` compiles the refined supply's
//: alone (a device's table, the ruled form) -- see docs/internals/common/plan/carry_work.md#fold
template <bool kRefined = false>
FSLA_CARRY_FN inline CarryWork carry_fold_at(const CarryCell& c, const CarryRates& r,
                                             const CarryForm& f, const int* t, double P,
                                             double Ec) {
  CarryWork w = carry_zero();
  const int D = c.levels;
  const std::int64_t tile = carry_product(t, D);
  const double L = static_cast<double>(tile);
  const double tiles = static_cast<double>(carry_box_leaves(c) >> carry_bits(tile));
  const double En = r.window * P;
  const double mb = tile / 64 > 1 ? static_cast<double>(tile / 64) : 1;
  const double steps = tiles * mb * Ec;
  w.steps = steps;
  w.cost[kCarryTensor] = steps * carry_step(c, r);
  w.lists = tiles;
  w.list_tokens = tiles * En;

  const double b_read = carry_b_read(c, r), land = r.land_a_line;
  const bool level = f.mask == CarryMask::kLevelPass;
  const CarryMaskReads m = carry_no_pass(c, r, t, c.write_p);
  const int more = level ? 0 : m.more;
  if (kRefined || f.supply == CarrySupply::kRefined) {
    const double line = 2.0 * c.dv, chunks = carry_chunks(t, D);
    const double masks = level ? tiles * D * r.ldg_sector * 4 : tiles * m.smem;
    w.cost[kCarrySmem] += steps * b_read + tiles * En * line / 128 * land
                          + tiles * En * 16 * chunks / 128 * land + tiles * En * (D + 1) + masks;
    const double supply = tiles * En * (line / 16 + 2 * line / 16) / 32
                          + tiles * En * chunks * 3 / 32 + tiles * (16 + 2 * D + more) + tiles * Ec
                          + tiles * En * 2 / 32;
    w.supply_issue = supply;
    w.cost[kCarryIssue] += tiles * En * L * carry_fold_ops(t, D, f.mapping) / 32
                           + tiles * En * (D + 1) + steps * 3 * 4 + Ec * tiles * 4 * 2 + supply;
    w.cost[kCarryL2] +=
        tiles * En * (line + 32 * carry_sectors(t, D)) + (level ? tiles * D * 128 : tiles * m.l2);
    return w;
  }

  w.cost[kCarrySmem] += steps * b_read + tiles * En * land;
  double loads = 0, supply_copy = 0;
  if (f.supply == CarrySupply::kStaged) {
    w.cost[kCarrySmem] +=
        tiles * En * ((carry_extent_sum(t, D) + 4 * (D + 1)) / 128 * land + (D + 1));
    loads = tiles * En * (D + 1);
    supply_copy = tiles * En * ((D + 1) / 32.0 + 0.25);
  } else {
    const bool high = f.supply == CarrySupply::kSelf;
    w.cost[kCarrySmem] += tiles * En * (high ? 4 : 1) * carry_row_lines(t, D, P) * r.ldg_line;
    loads = tiles * En * (high ? D + 1.0 : (D + 1) / 4.0 + L / 64);
  }
  const int words = D;
  w.cost[kCarrySmem] += level ? tiles * words * r.ldg_sector * 4 : tiles * m.smem;
  const double supply =
      tiles * En * 0.5 + tiles * (20 + 2 * words + more) + tiles * En * 2 / 32 + supply_copy;
  w.supply_issue = supply;
  w.cost[kCarryIssue] +=
      tiles * En * L * (carry_value_ops(D) + kCarryDenOps) / 32 + loads + steps * 3 * 4 + supply;
  w.cost[kCarryL2] +=
      tiles * En * (128 + 32 * carry_sectors(t, D)) + (level ? tiles * words * 128 : tiles * m.l2);
  return w;
}

//: THE READOUT over the box in tiles of `t`, the read heads' readers together on M, the tile's share `P` and `Em` = E[ceil(live readers / 64)] given -- see
//: docs/internals/common/plan/carry_work.md#read
template <bool kRefined = false>
FSLA_CARRY_FN inline CarryWork carry_read_at(const CarryCell& c, const CarryRates& r,
                                             const CarryForm& f, const int* t, double P,
                                             double Em) {
  CarryWork w = carry_zero();
  const int D = c.levels, G = c.heads;
  const std::int64_t tile = carry_product(t, D);
  const int tile_bits = carry_bits(tile);
  const double L = static_cast<double>(tile);
  const double tiles = static_cast<double>(carry_box_leaves(c) >> tile_bits);
  const std::int64_t n = static_cast<std::int64_t>(G) * r.window;
  const double ER = n * P;
  const double ks = tile / 16 > 1 ? static_cast<double>(tile / 16) : 1;
  const double steps = tiles * Em * ks;
  w.steps = steps;
  w.cost[kCarryTensor] = steps * carry_step(c, r);
  w.kmax = static_cast<double>(carry_leaves(c) >> tile_bits);
  w.f16 = w.kmax <= kCarryF16Kmax;
  const double line = w.f16 ? c.dv * 2 + 4 : c.dv * 4 + 4;
  w.cost[kCarryDrain] = tiles * ER * line * r.drain_a_byte;
  w.adds_lines = tiles * ER;
  w.lists = tiles * G;
  w.list_tokens = tiles * ER;

  const double b_read = carry_b_read(c, r), land = r.land_a_line;
  //: a read head's masks, as the fold's
  const bool level = f.mask == CarryMask::kLevelPass;
  const CarryMaskReads m = carry_no_pass(c, r, t, c.read_p);
  const int more = level ? 0 : m.more;
  if (kRefined || f.supply == CarrySupply::kRefined) {
    const double chunks = carry_chunks(t, D), staged = tiles * ER * ks * 1.5 / 8;
    const double masks = level ? tiles * G * D * r.ldg_sector * 4 : tiles * G * m.smem;
    w.cost[kCarrySmem] += steps * b_read + tiles * ER * 16 * chunks / 128 * land + staged * 2
                          + masks + tiles * ER * 2 / 128;
    const double supply = tiles * ER * chunks * 3 / 32 + tiles * G * (16 + 2 * D + more)
                          + tiles * ER * 3 / 32 + tiles * Em;
    w.supply_issue = supply;
    w.cost[kCarryIssue] += tiles * ER * L * carry_value_ops(D) / 32 + staged + steps * 3 * 4
                           + tiles * ER * (line / 8 / 32 + 1.0 / 16) + supply;
    w.cost[kCarryL2] += tiles * ER * (32 * carry_sectors(t, D) + line)
                        + (level ? tiles * G * D * 128 : tiles * G * m.l2);
    return w;
  }

  const int words = D;
  const bool staged = f.supply == CarrySupply::kStaged;
  w.cost[kCarrySmem] += steps * b_read;
  if (staged) {
    w.cost[kCarrySmem] +=
        tiles * ER * ((carry_extent_sum(t, D) + 4 * (D + 1)) / 128 * land + (D + 1) / 4.0);
    w.supply_issue = tiles * ER * ((D + 1) / 32.0 + 0.25) + tiles * G * (20 + 2 * words + more)
                     + tiles * ER * 2 / 32;
  } else {
    w.cost[kCarrySmem] += tiles * ER * carry_row_lines(t, D, P) * r.ldg_line;
    w.supply_issue = tiles * G * (20 + 2 * words + more) + tiles * ER * 2 / 32;
  }
  w.cost[kCarrySmem] += level ? tiles * G * words * r.ldg_sector * 4 : tiles * G * m.smem;
  w.cost[kCarryIssue] += tiles * ER * L * carry_value_ops(D) / 32 + tiles * ER * (D + 1) / 8
                         + steps * 3 * 4 + tiles * ER * (1 + 1.0 / 16)
                         + tiles * G * (20 + 2 * words + more) + tiles * ER * 2 / 32;
  if (staged) w.cost[kCarryIssue] += tiles * ER * ((D + 1) / 32.0 + 0.25);
  const double masks = level ? tiles * G * words * 128 : tiles * G * m.l2;
  w.cost[kCarryL2] += tiles * ER * 32 * carry_sectors(t, D) + masks + tiles * ER * line;
  return w;
}

enum CarrySide : int { kCarryFold = 0, kCarryRead = 1 };

//: a side's densities a level, each chosen by a select (no pointer into the cell chosen at run time)
FSLA_CARRY_FN inline void carry_side_p(const CarryCell& c, int side, double* p) {
  FSLA_CARRY_UNROLL
  for (int l = 0; l < kCarryMaxLevels; ++l) p[l] = side == kCarryFold ? c.write_p[l] : c.read_p[l];
}

//: a side's binomial's trials: a window's tokens (the fold), the read heads' readers (the readout)
FSLA_CARRY_FN inline std::int64_t carry_side_n(const CarryCell& c, const CarryRates& r, int side) {
  return side == kCarryFold ? std::int64_t{r.window} : std::int64_t{c.heads} * r.window;
}

//: a side's step granule on M: a fold step's 16 rows, a readout step's 64
FSLA_CARRY_FN inline int carry_side_k(int side) { return side == kCarryFold ? 16 : 64; }

FSLA_CARRY_FN inline int carry_side_k_bits(int side) { return side == kCarryFold ? 4 : 6; }

//: a side's tile cap: a fold tile within the form's fold cap, a readout tile within the box
FSLA_CARRY_FN inline std::int64_t carry_side_cap(const CarryCell& c, const CarryForm& f, int side) {
  return side == kCarryFold ? f.fold_cap : c.budget;
}

//: THE FOLD and THE READOUT priced whole: the tile's share and its binomial computed
FSLA_CARRY_FN inline CarryWork carry_fold(const CarryCell& c, const CarryRates& r,
                                          const CarryForm& f, const int* t) {
  const double P = carry_p_tile(c.write_p, t, c.levels);
  return carry_fold_at(c, r, f, t, P, carry_e_ceil(r.window, P, 16));
}

FSLA_CARRY_FN inline CarryWork carry_read(const CarryCell& c, const CarryRates& r,
                                          const CarryForm& f, const int* t) {
  const double P = carry_p_tile(c.read_p, t, c.levels);
  return carry_read_at(c, r, f, t, P, carry_e_ceil(carry_side_n(c, r, kCarryRead), P, 64));
}

//: THE IMAGE a window: the box's state as bf16 into shared memory by stmatrix
FSLA_CARRY_FN inline CarryWork carry_publish(const CarryCell& c, const CarryRates& r) {
  CarryWork w = carry_zero();
  const double leaves = static_cast<double>(carry_box_leaves(c));
  w.cost[kCarrySmem] = leaves * c.dv * 2 / 128 * r.stmatrix;
  w.cost[kCarryIssue] = leaves * c.dv / 2 / 32 + leaves * c.dv * 2 / 512;
  return w;
}

//: THE L2 ROW a cell's footprint prices its bytes at (its rate in bytes a cycle an SM): the last row whose footprint the cell's reaches, else the first
FSLA_CARRY_FN inline int carry_l2_row(const CarryCell& c, const CarryRates& r) {
  const double footprint =
      static_cast<double>(c.tokens) * (128 + c.levels * 32 * (1 + static_cast<double>(c.heads)));
  int row = 0;
  FSLA_CARRY_UNROLL
  for (int i = 0; i < kCarryL2Rows; ++i) row = footprint >= r.l2_footprint[i] ? i : row;
  return row;
}

FSLA_CARRY_FN inline double carry_l2_rate(const CarryCell& c, const CarryRates& r) {
  const int row = carry_l2_row(c, r);
  return row == 0 ? r.l2_rate[0] : row == 1 ? r.l2_rate[1] : row == 2 ? r.l2_rate[2] : r.l2_rate[3];
}

//: THE SCALES the binding reads two streams' costs at: issue's warp instructions over the issue rate, L2's bytes over the cell's row; the others are cycles
struct CarryScales {
  double issue, l2;
};

FSLA_CARRY_FN inline CarryScales carry_scales(const CarryCell& c, const CarryRates& r) {
  return CarryScales{1.0 / r.issue, 1.0 / carry_l2_rate(c, r)};
}

//: THE BINDING STREAM of a (CTA, window)'s work and its cycles: the largest, the first in `CarryStream`'s order on a tie
FSLA_CARRY_FN inline double carry_binding(const double* cost, const CarryScales& k, int* stream) {
  double best = cost[kCarryTensor];
  int at = kCarryTensor;
  FSLA_CARRY_UNROLL
  for (int s = kCarrySmem; s < kCarryStreams; ++s) {
    const double v = s == kCarryIssue ? cost[s] * k.issue
                     : s == kCarryL2  ? cost[s] * k.l2
                                      : cost[s];
    at = v > best ? s : at;
    best = v > best ? v : best;
  }
  if (stream != nullptr) *stream = at;
  return best;
}

//: WHETHER A WORK'S BINDING IS BELOW `cur`: every stream's cycles below it (the largest is), no maximum formed
FSLA_CARRY_FN inline bool carry_below(const double* cost, const CarryScales& k, double cur) {
  bool below = true;
  FSLA_CARRY_UNROLL
  for (int s = 0; s < kCarryStreams; ++s) {
    const double v = s == kCarryIssue ? cost[s] * k.issue
                     : s == kCarryL2  ? cost[s] * k.l2
                                      : cost[s];
    below = below & (v < cur);
  }
  return below;
}

//: A SIDE'S RANKS: a level's place in the side's density order, densest first, a tie the higher level first
FSLA_CARRY_FN inline void carry_density_ranks(const double* p, int levels, int* rank) {
  FSLA_CARRY_UNROLL
  for (int i = 0; i < kCarryMaxLevels; ++i) {
    int place = 0;
    FSLA_CARRY_UNROLL
    for (int m = 0; m < kCarryMaxLevels; ++m) {
      place += m < levels && (p[m] > p[i] || (p[m] == p[i] && m > i)) ? 1 : 0;
    }
    rank[i] = i < levels ? place : kCarryMaxLevels;
  }
}

//: THE CODES of a cell's shapes, a box's or a tile's: an extent's bits a level, level 0 the most significant, radix its width's bits and one
FSLA_CARRY_FN inline int carry_codes(const CarryCell& c) {
  int n = 1;
  FSLA_CARRY_UNROLL
  for (int l = 0; l < kCarryMaxLevels; ++l) n *= l < c.levels ? carry_bits(c.width[l]) + 1 : 1;
  return n;
}

//: a level's weight in a code: the radices of the levels after it
FSLA_CARRY_FN inline void carry_code_weights(const CarryCell& c, int* weight) {
  int w = 1;
  FSLA_CARRY_UNROLL
  for (int l = kCarryMaxLevels - 1; l >= 0; --l) {
    weight[l] = w;
    w *= l < c.levels ? carry_bits(c.width[l]) + 1 : 1;
  }
}

FSLA_CARRY_FN inline void carry_shape_of(const CarryCell& c, int code, int* t) {
  auto left = static_cast<unsigned>(code);
  FSLA_CARRY_UNROLL
  for (int l = kCarryMaxLevels - 1; l >= 0; --l) {
    const unsigned radix = l < c.levels ? static_cast<unsigned>(carry_bits(c.width[l])) + 1 : 1;
    t[l] = 1 << left % radix;
    left /= radix;
  }
}

FSLA_CARRY_FN inline int carry_code_of(const CarryCell& c, const int* t) {
  int code = 0;
  FSLA_CARRY_UNROLL
  for (int l = 0; l < kCarryMaxLevels; ++l) {
    code = l < c.levels ? code * (carry_bits(c.width[l]) + 1) + carry_bits(t[l]) : code;
  }
  return code;
}

//: A BOX OF THE SEARCH: its extents fill the box's leaves, and the storage-innermost level holds 16 digits or its whole width
FSLA_CARRY_FN inline bool carry_box_at(const CarryCell& c, int code, int* box) {
  carry_shape_of(c, code, box);
  bool inner = true;
  FSLA_CARRY_UNROLL
  for (int l = 0; l < kCarryMaxLevels; ++l) {
    const int least = c.width[l] < 16 ? c.width[l] : 16;
    inner = inner & ((l != c.inner) | (box[l] >= least));
  }
  return (carry_product(box, c.levels) == carry_box_leaves(c)) & inner;
}

//: THE FOLDS' HALF of a box: along its first write-sparse level of two digits or more, else its first level of two
FSLA_CARRY_FN inline void carry_fold_box(const CarryCell& c, const int* box, int* half) {
  int at = -1;
  FSLA_CARRY_UNROLL
  for (int l = kCarryMaxLevels - 1; l >= 0; --l) at = l < c.levels && box[l] >= 2 ? l : at;
  FSLA_CARRY_UNROLL
  for (int l = kCarryMaxLevels - 1; l >= 0; --l) {
    at = l < c.levels && box[l] >= 2 && c.write_p[l] < 1.0 ? l : at;
  }
  FSLA_CARRY_UNROLL
  for (int l = 0; l < kCarryMaxLevels; ++l)
    half[l] = l < c.levels ? box[l] >> (l == at ? 1 : 0) : 1;
}

//: THE PRICER a search reads a tile's work from (`code` the tile's code): the work function itself; `p` a tile's share
struct CarryDirect {
  const CarryCell* cell;
  const CarryRates* rates;
  const CarryForm* form;

  FSLA_CARRY_FN CarryWork operator()(int side, const int* t, int /*code*/) const {
    return side == kCarryFold ? carry_fold(*cell, *rates, *form, t)
                              : carry_read(*cell, *rates, *form, t);
  }

  FSLA_CARRY_FN double p(int side, const int* t, int /*code*/) const {
    double d[kCarryMaxLevels];
    carry_side_p(*cell, side, d);
    return carry_p_tile(d, t, cell->levels);
  }
};

//: THE TABLE: an entry a side's code, eight doubles -- the five streams, the tile's share, at a key's code its binomial, and a pad (64 bytes, so an
//: entry's streams are two 16-byte loads and one 8-byte from one address)
enum CarryRow : int { kCarryRowP = kCarryStreams, kCarryRowE = kCarryStreams + 1, kCarryEntry = 8 };

FSLA_CARRY_FN inline int carry_table_at(int codes, int side, int code, int row) {
  return (side * codes + code) * kCarryEntry + row;
}

//: THE PRICER of a device search: the table a call's threads fill (shared memory on the device), read by code
struct CarryTable {
  const double* rows;
  int codes;

  FSLA_CARRY_FN CarryWork operator()(int side, const int* /*t*/, int code) const {
    CarryWork w{};
    FSLA_CARRY_UNROLL
    for (int s = 0; s < kCarryStreams; ++s) w.cost[s] = rows[carry_table_at(codes, side, code, s)];
    return w;
  }

  FSLA_CARRY_FN double p(int side, const int* /*t*/, int code) const {
    return rows[carry_table_at(codes, side, code, kCarryRowP)];
  }
};

//: A SIDE'S FREE TILE in a box: from one digit a level, doubled along the first level in the side's order with room while the tile is within the step's granularity -- a
//: fold tile below 64 leaves (so at most 6 doublings), a readout tile below 16 or whose next doubling in the box still holds at most 64 readers (at most 12); the doublings'
//: sequence is the box's alone, in bits, and the test of each a select, so the readout's shares are read together -- see docs/internals/common/plan/carry_work.md#tile-rule
template <class Pricer>
FSLA_CARRY_FN void carry_free_tile(const CarryCell& c, const CarryRates& r, const CarryForm& f,
                                   const Pricer& price, int side, const int* box, const int* rank,
                                   const int* weight, int* out) {
  constexpr int kFoldFree = 6;
  const int D = c.levels, cap_bits = carry_bits(carry_side_cap(c, f, side));
  int seq[kCarryMaxLevels], bb[kCarryMaxLevels], ob[kCarryMaxLevels];
  int code = 0, leaves = 0;
  bool alive = true;
  FSLA_CARRY_UNROLL
  for (int l = 0; l < kCarryMaxLevels; ++l) {
    seq[l] = ob[l] = 0;
    bb[l] = l < D ? carry_bits(box[l]) : 0;
  }
  FSLA_CARRY_UNROLL
  for (int k = 0; k < kCarryMaxLeafBits; ++k) {
    if (side == kCarryFold && k >= kFoldFree) break;

    //: the doubling with room (the cap too), and the free test's (the box alone): each the first level in the side's order
    int grow = -1, grow_rank = kCarryMaxLevels, test = -1, test_rank = kCarryMaxLevels;
    FSLA_CARRY_UNROLL
    for (int l = 0; l < kCarryMaxLevels; ++l) {
      const bool inside = seq[l] < bb[l];
      const bool room = inside & (leaves < cap_bits);
      const bool grows = room & (rank[l] < grow_rank), tests = inside & (rank[l] < test_rank);
      grow = grows ? l : grow;
      grow_rank = grows ? rank[l] : grow_rank;
      test = tests ? l : test;
      test_rank = tests ? rank[l] : test_rank;
    }

    bool free = leaves < 6;
    if (side == kCarryRead) {
      int d[kCarryMaxLevels];
      int d_code = code;
      FSLA_CARRY_UNROLL
      for (int l = 0; l < kCarryMaxLevels; ++l) {
        d[l] = 1 << (seq[l] + (l == test ? 1 : 0));
        d_code += l == test ? weight[l] : 0;
      }
      const double readers = static_cast<double>(c.heads) * r.window * price.p(side, d, d_code);
      free = (leaves < 4) | ((test >= 0) & (readers <= 64));
    }

    alive = alive & free & (grow >= 0);
    FSLA_CARRY_UNROLL
    for (int l = 0; l < kCarryMaxLevels; ++l) {
      code += l == grow ? weight[l] : 0;
      seq[l] += l == grow ? 1 : 0;
      ob[l] = alive ? seq[l] : ob[l];
    }
    leaves += grow >= 0 ? 1 : 0;
  }
  FSLA_CARRY_UNROLL
  for (int l = 0; l < kCarryMaxLevels; ++l) out[l] = 1 << ob[l];
}

//: A BOX SOLVED: its folds' half, each side's tile, their work, the binding stream's cycles a (CTA, window), and the rounds it took
struct CarrySolve {
  int box[kCarryMaxLevels];
  int fold_box[kCarryMaxLevels];
  int fold_tile[kCarryMaxLevels];
  int read_tile[kCarryMaxLevels];
  CarryWork fold, read, publish, total;
  int stream;
  double cycles;
  int rounds;
};

//: THE TILE RULE OF A BOX, a round at a time: six grows, the readout's first (against the image alone), then the fold's, each against the image and the other side's latest
//: tile; a grow from its side's free tile takes, a round, the first doubling in the side's order that lowers the CTA's binding total (every candidate priced in the round,
//: the tile one at a time would take) and ends where none does; a grow whose input is the one its side's previous grow saw ends the solve (the grows after it repeat) -- see
//: docs/internals/common/plan/carry_work.md#tile-rule
struct CarrySolver {
  int box[kCarryMaxLevels], fold_box[kCarryMaxLevels];
  int fold_free[kCarryMaxLevels], read_free[kCarryMaxLevels];
  int fold_rank[kCarryMaxLevels], read_rank[kCarryMaxLevels];
  int weight[kCarryMaxLevels];
  int fold_tile[kCarryMaxLevels], read_tile[kCarryMaxLevels];
  int fold_input[kCarryMaxLevels], read_input[kCarryMaxLevels];
  int t[kCarryMaxLevels];
  int fold_free_code, read_free_code;
  int code, stage, rounds;
  bool fold_seen, read_seen, done;
  double other[kCarryStreams];
  double publish[kCarryStreams];
  CarryScales scales;
};

//: A BOX'S FREE TILE of a side: the side's box (the folds' half for the fold), its order and the codes' weights, then the tile
template <class Pricer>
FSLA_CARRY_FN void carry_box_free_tile(const CarryCell& c, const CarryRates& r, const CarryForm& f,
                                       const Pricer& price, int side, const int* box, int* out) {
  int extent[kCarryMaxLevels], rank[kCarryMaxLevels], weight[kCarryMaxLevels];
  double p[kCarryMaxLevels];
  carry_fold_box(c, box, extent);
  FSLA_CARRY_UNROLL
  for (int l = 0; l < kCarryMaxLevels; ++l)
    extent[l] = side == kCarryFold ? extent[l] : (l < c.levels ? box[l] : 1);
  carry_side_p(c, side, p);
  carry_density_ranks(p, c.levels, rank);
  carry_code_weights(c, weight);
  carry_free_tile(c, r, f, price, side, extent, rank, weight, out);
}

//: A SOLVE BEGUN from both sides' free tiles in the box: the readout's first grow
FSLA_CARRY_FN inline void carry_solver_start(CarrySolver* s, const CarryCell& c,
                                             const CarryRates& r, const int* box,
                                             const int* fold_free, const int* read_free) {
  FSLA_CARRY_UNROLL
  for (int l = 0; l < kCarryMaxLevels; ++l) {
    s->box[l] = l < c.levels ? box[l] : 1;
    s->fold_tile[l] = s->read_tile[l] = s->fold_input[l] = s->read_input[l] = 1;
    s->fold_free[l] = fold_free[l];
    s->read_free[l] = read_free[l];
  }
  carry_fold_box(c, s->box, s->fold_box);
  carry_density_ranks(c.write_p, c.levels, s->fold_rank);
  carry_density_ranks(c.read_p, c.levels, s->read_rank);
  carry_code_weights(c, s->weight);
  const CarryWork image = carry_publish(c, r);
  FSLA_CARRY_UNROLL
  for (int k = 0; k < kCarryStreams; ++k) s->publish[k] = s->other[k] = image.cost[k];
  s->scales = carry_scales(c, r);
  FSLA_CARRY_UNROLL
  for (int l = 0; l < kCarryMaxLevels; ++l) s->t[l] = s->read_free[l];
  s->fold_free_code = carry_code_of(c, s->fold_free);
  s->read_free_code = carry_code_of(c, s->read_free);
  s->code = s->read_free_code;
  s->stage = 0;
  s->rounds = 0;
  s->fold_seen = s->read_seen = false;
  s->done = false;
}

template <class Pricer>
FSLA_CARRY_FN void carry_solver_begin(CarrySolver* s, const CarryCell& c, const CarryRates& r,
                                      const CarryForm& f, const Pricer& price, const int* box) {
  int fold_free[kCarryMaxLevels], read_free[kCarryMaxLevels];
  carry_box_free_tile(c, r, f, price, kCarryFold, box, fold_free);
  carry_box_free_tile(c, r, f, price, kCarryRead, box, read_free);
  carry_solver_start(s, c, r, box, fold_free, read_free);
}

//: ONE ROUND of a solve: the stage's tile and each level's doubling priced against the image and the other side's latest, the first lower with room taken; where none is,
//: the grow ends and the next begins from its side's free tile, or the solve ends (the sixth grow, or a grow whose input is its side's previous). Straight code, each choice
//: a select; a round of a solve already done changes nothing
template <class Pricer>
FSLA_CARRY_FN void carry_solver_round(CarrySolver* s, const CarryCell& c, const CarryForm& f,
                                      const Pricer& price) {
  const bool fold = (s->stage & 1) != 0;
  const int side = fold ? kCarryFold : kCarryRead;
  const std::int64_t cap = carry_side_cap(c, f, side);
  const std::int64_t leaves = carry_product(s->t, c.levels);
  const CarryWork now = price(side, s->t, s->code);
  double here[kCarryStreams];
  FSLA_CARRY_UNROLL
  for (int k = 0; k < kCarryStreams; ++k) here[k] = now.cost[k] + s->other[k];

  const double cur = carry_binding(here, s->scales, nullptr);
  int take = -1, take_rank = kCarryMaxLevels;
  FSLA_CARRY_UNROLL
  for (int l = 0; l < kCarryMaxLevels; ++l) {
    const int extent = fold ? s->fold_box[l] : s->box[l],
              rank = fold ? s->fold_rank[l] : s->read_rank[l];
    const bool room = (l < c.levels) & (s->t[l] * 2 <= extent) & (leaves * 2 <= cap);
    int d[kCarryMaxLevels];
    FSLA_CARRY_UNROLL
    for (int m = 0; m < kCarryMaxLevels; ++m) d[m] = m == l ? s->t[m] * 2 : s->t[m];
    const CarryWork e = price(side, d, room ? s->code + s->weight[l] : s->code);
    double sum[kCarryStreams];
    FSLA_CARRY_UNROLL
    for (int k = 0; k < kCarryStreams; ++k) sum[k] = e.cost[k] + s->other[k];
    const bool better = room & carry_below(sum, s->scales, cur) & (rank < take_rank);
    take = better ? l : take;
    take_rank = better ? rank : take_rank;
  }

  const bool live = !s->done;
  const bool ends = live & (take < 0);
  s->rounds += live ? 1 : 0;
  FSLA_CARRY_UNROLL
  for (int l = 0; l < kCarryMaxLevels; ++l) {
    s->code += live && l == take ? s->weight[l] : 0;
    s->t[l] = live && l == take ? s->t[l] * 2 : s->t[l];
  }

  //: a grow ended: its tile is its side's; the next grow's input is that tile -- the solve ends at the sixth grow, or where the input is the next side's previous
  bool same = true;
  FSLA_CARRY_UNROLL
  for (int l = 0; l < kCarryMaxLevels; ++l) {
    s->fold_tile[l] = ends && fold ? s->t[l] : s->fold_tile[l];
    s->read_tile[l] = ends && !fold ? s->t[l] : s->read_tile[l];
    same = same && (fold ? s->read_input[l] : s->fold_input[l]) == s->t[l];
  }

  const bool seen = fold ? s->read_seen : s->fold_seen;
  const bool finished = ends && (s->stage == 5 || (seen && same));
  const bool next = ends && !finished;
  FSLA_CARRY_UNROLL
  for (int l = 0; l < kCarryMaxLevels; ++l) {
    s->fold_input[l] = next && !fold ? s->t[l] : s->fold_input[l];
    s->read_input[l] = next && fold ? s->t[l] : s->read_input[l];
    s->t[l] = next ? (fold ? s->read_free[l] : s->fold_free[l]) : s->t[l];
  }
  s->fold_seen = s->fold_seen || (next && !fold);
  s->read_seen = s->read_seen || (next && fold);
  FSLA_CARRY_UNROLL
  for (int k = 0; k < kCarryStreams; ++k)
    s->other[k] = next ? s->publish[k] + now.cost[k] : s->other[k];
  s->code = next ? (fold ? s->read_free_code : s->fold_free_code) : s->code;
  s->stage += next ? 1 : 0;
  s->done = s->done || finished;
}

template <class Pricer>
FSLA_CARRY_FN CarrySolve carry_solver_end(const CarrySolver& s, const CarryCell& c,
                                          const CarryRates& r, const Pricer& price) {
  CarrySolve out{};
  FSLA_CARRY_UNROLL
  for (int l = 0; l < kCarryMaxLevels; ++l) {
    out.box[l] = s.box[l];
    out.fold_box[l] = s.fold_box[l];
    out.fold_tile[l] = s.fold_tile[l];
    out.read_tile[l] = s.read_tile[l];
  }
  out.fold = price(kCarryFold, out.fold_tile, carry_code_of(c, out.fold_tile));
  out.read = price(kCarryRead, out.read_tile, carry_code_of(c, out.read_tile));
  out.publish = carry_publish(c, r);
  out.total = carry_add(carry_add(out.fold, out.read), out.publish);
  out.cycles = carry_binding(out.total.cost, s.scales, &out.stream);
  out.rounds = s.rounds;
  return out;
}

//: BOTH SIDES' TILES in a box, its rounds until the solve ends
template <class Pricer>
FSLA_CARRY_FN CarrySolve carry_solve(const CarryCell& c, const CarryRates& r, const CarryForm& f,
                                     const Pricer& price, const int* box) {
  CarrySolver s;
  carry_solver_begin(&s, c, r, f, price, box);
  while (!s.done) carry_solver_round(&s, c, f, price);
  return carry_solver_end(s, c, r, price);
}

//: THE CARVE: every box of the search solved, the least binding cycles taken, the first in code order on a tie; the boxes, and the most rounds a box took
template <class Pricer>
FSLA_CARRY_FN CarrySolve carry_search(const CarryCell& c, const CarryRates& r, const CarryForm& f,
                                      const Pricer& price, int* boxes, int* most_rounds) {
  CarrySolve best{};
  best.cycles = -1;
  int seen = 0, most = 0;
  for (int code = 0; code < carry_codes(c); ++code) {
    int box[kCarryMaxLevels];
    if (!carry_box_at(c, code, box)) continue;
    ++seen;
    const CarrySolve s = carry_solve(c, r, f, price, box);
    most = s.rounds > most ? s.rounds : most;
    if (best.cycles < 0 || s.cycles < best.cycles) best = s;
  }
  if (boxes != nullptr) *boxes = seen;
  if (most_rounds != nullptr) *most_rounds = most;
  return best;
}

//: A TABLE ITEM, a side's code: its tile, whether it is priced (within the side's cap), its key's code and its share (the key's)
struct CarryItem {
  int t[kCarryMaxLevels];
  bool priced;
  int key;
  double p;
};

FSLA_CARRY_FN inline CarryItem carry_item(const CarryCell& c, const CarryForm& f, int side,
                                          int code) {
  CarryItem it{};
  carry_shape_of(c, code, it.t);
  it.priced = carry_product(it.t, c.levels) <= carry_side_cap(c, f, side);
  double p[kCarryMaxLevels];
  int key[kCarryMaxLevels];
  carry_side_p(c, side, p);
  carry_key_tile(p, it.t, c.levels, key);
  it.key = carry_code_of(c, key);
  it.p = carry_p_tile(p, it.t, c.levels);
  return it;
}

//: A KEY'S SUM: its span's terms, a term's ratio's factor p / (1 - p), its chunks; no chunks where the key's share is whole (its binomial closed: ceil(n / k))
struct CarryKeySum {
  std::int64_t lo, hi;
  double ratio;
  int chunks;
};

FSLA_CARRY_FN inline CarryKeySum carry_key_sum(std::int64_t n, double P) {
  const bool whole = (P >= 1.0) | (P <= 0.0);
  const double q = whole ? 0.5 : P;
  CarryKeySum k{0, 0, 0.0, 0};
  carry_e_ceil_span(n, q, &k.lo, &k.hi);
  k.ratio = q * carry_rcp(1.0 - q);
  k.chunks = static_cast<int>(carry_span_chunks(k.lo, k.hi)) & -static_cast<int>(!whole);
  return k;
}

//: A TABLE'S ENTRY: an item's tile priced at its key's share and binomial
FSLA_CARRY_FN inline CarryWork carry_entry(const CarryCell& c, const CarryRates& r,
                                           const CarryForm& f, int side, const int* t, double P,
                                           double E) {
  return side == kCarryFold ? carry_fold_at(c, r, f, t, P, E) : carry_read_at(c, r, f, t, P, E);
}

//: THE CALL'S FLOOR with its wave tail -- see docs/internals/common/plan/carry_work.md#call
struct CarryFloor {
  double us;
  int row;
  double rows[kCarryStreams + 2];
  std::int64_t ctas;
  std::int64_t waves;
  std::int64_t windows;
};

FSLA_CARRY_FN inline CarryFloor carry_call_floor(const CarryCell& c, const CarryRates& r,
                                                 const CarryWork& total, int head_dv,
                                                 std::int64_t write_heads) {
  CarryFloor out{};
  out.windows = (c.tokens + r.window - 1) / r.window;
  const std::int64_t slices = (head_dv + c.dv - 1) / c.dv;
  out.ctas = carry_leaves(c) / carry_box_leaves(c) * slices * write_heads;
  out.waves = (out.ctas + r.sms - 1) / r.sms;
  for (int s = 0; s < kCarryL2; ++s) {
    const double cycles = s == kCarryIssue ? total.cost[s] / r.issue : total.cost[s];
    out.rows[s] = cycles * static_cast<double>(out.windows * out.waves) / r.clock_ghz / 1e3;
  }
  double widths = 0;
  for (int l = 0; l < c.levels; ++l) widths += c.width[l];
  const int row = carry_l2_row(c, r);
  out.rows[kCarryL2] = total.cost[kCarryL2] * static_cast<double>(out.ctas * out.windows)
                       / (r.l2_rate[row] * r.sms * r.l2_clock_ghz[row]) / 1e3;
  const double T = static_cast<double>(c.tokens), rows = widths + 4 * c.levels;
  out.rows[kCarryStreams] = static_cast<double>(write_heads)
                            * (T * (2 * head_dv + rows) + c.heads * T * rows)
                            / (r.hbm_read * r.sms * r.hbm_read_clock_ghz) / 1e3;
  out.row = 0;
  for (int i = 1; i < kCarryStreams + 1; ++i)
    out.row = out.rows[i] > out.rows[out.row] ? i : out.row;
  out.us = out.rows[out.row];
  return out;
}

}  // namespace fsla::plan
