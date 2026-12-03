// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// THE CARRY'S WORK FUNCTION AND ITS CARVE (docs/specs/kernels/carry-carve.md): a side's execution tile counted as usage of the card's resources and priced by
// warpline's pricing primitive, the tile rule, the box search over every budget-filling shape, the call's floor with its wave tail. One text for the host and
// the device.
#pragma once

#include <math.h>

#include <cstdint>

#include "plan/card.h"
#include "plan/levels.h"
#include "state_page.cuh"

#if defined(__CUDACC__)
#include "common/atoms/math.cuh"
#include "common/atoms/warp.cuh"
#endif

//: what the device's search calls is the host's too; a loop over the levels (or a chunk's terms, or a free tile's doublings) is unrolled where the CUDA compiler reads the
//: file, every choice in it a select, so no array is indexed at run time there (no stack frame) and no branch splits a warp -- see
//: docs/specs/kernels/carry-carve.md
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
//: FIXED by the interface: a write head has at most 8 read heads, a group's query heads
inline constexpr int kCarryMaxReadHeads = 8;

//: A LEVEL'S DIGITS AS ITS WIDTH BITS, -1 where they are no power of two from 2 to the widest
constexpr int carry_width_bits(std::int64_t width) {
  for (int bits = 1; bits <= kCarryMaxWidthBits; ++bits) {
    if (width == std::int64_t{1} << bits) return bits;
  }
  return -1;
}

//: FIXED by the rates' form: the L2's shared rows are four footprints (warpline's `l2.shared`)
inline constexpr int kCarryL2Rows = 4;
//: FIXED by the arms: a CTA's channel share, the step's N, is 8, 16, 32 or 64
inline constexpr int kCarryStepWidths = 4;
//: FIXED by the arms: a box holds at most the leaf budget at the narrowest channel share, 2 x 128 x 128 / 8 = 2^12 leaves, so a tile grows at most 12 doublings
inline constexpr int kCarryMaxLeafBits = 12;

//: THE CARD'S WINDOW, in tokens: the tree's one statement of it, the card's compute capability's (plan/levels.h `window_of_cc`)
inline constexpr int kCarryCardWindow = window_of_cc(kHopperCc);

//: FIXED by the card's shared pipe: a wavefront moves 128 bytes (a staged row's read is counted in them), the unit of the carve's line counts
inline constexpr double kCarryLine = 128;

//: THE CARD'S FACTS the carve reads, no rate: its SMs, the SM clock warpline's pricing is asked at (GHz: bazel/floor.bzl's `CLOCK_GHZ`) and the window -- the carve
//: counts usage and warpline prices it (docs/specs/kernels/carry-carve.md)
struct CarryCard {
  double clock_ghz;
  int sms;
  int window;
};

//: THE ONE ACCESSOR of the card's facts: warpline's generated facts header of the card the floors price with (plan/card.h) at the floors' clock
FSLA_CARRY_FN constexpr CarryCard carry_card() {
  return CarryCard{card::clock_ghz, card::facts.view().sms, kCarryCardWindow};
}

namespace pricing = ::warpline::pricing;

//: FIXED by the step's form: a warpgroup step is one MMA warp instruction on each of the warpgroup's 4 warps
inline constexpr int kCarryStepWarps = 4;

//: THE CARVE'S STREAMS, a (CTA, window)'s cost in cycles an SM on each stream warpline prices: the tensor pipe (the steps), the shared pipe's reads and writes (a
//: stream each: the card measures them apart), the issue (the warp instructions, the MMAs among them), the L2 its CTAs share (their reads, at the table's
//: footprint), the reduce drain (the output's fp32 reductions: warpline's `global.reduce` cost) and the shared port a load that hit the L2 holds (the copies'
//: landings: warpline's `shared.port` cost). The first stream is the first in a tie.
enum CarryStream : int {
  kCarryTensor = 0,
  kCarrySharedRead = 1,
  kCarrySharedWrite = 2,
  kCarryIssue = 3,
  kCarryL2Shared = 4,
  kCarryReduce = 5,
  kCarryPort = 6,
  kCarryStreams = 7
};

//: the carve's stream warpline's stream is, -1 where the carve has none (HBM: a call's, not a CTA's; the L2 an SM reads alone: no part of the carry reads it)
FSLA_CARRY_FN constexpr int carry_stream_of(int stream) {
  return stream == pricing::kTensor         ? kCarryTensor
         : stream == pricing::kSharedRead   ? kCarrySharedRead
         : stream == pricing::kSharedWrite  ? kCarrySharedWrite
         : stream == pricing::kIssue        ? kCarryIssue
         : stream == pricing::kL2Shared     ? kCarryL2Shared
         : stream == pricing::kGlobalReduce ? kCarryReduce
         : stream == pricing::kSharedPort   ? kCarryPort
                                            : -1;
}

//: WHAT ONE UNIT OF A USAGE COSTS on each stream, in cycles an SM: warpline's `price` of the usage of amount 1, its rows' cycles folded onto the carve's streams
//: by the row's stream. A price is linear in its amounts (a row's cycles are its usages' amounts over the row's speed, summed), so the cost of an amount is the
//: amount times the unit, and the planning launch's search, which prices thousands of tiles, reads the units, which the compiler priced once with warpline's
//: own function. `ok` is false where the card has no row that prices the usage or no point at its situation (warpline's refusals: a gap, never a rate).
struct CarryUnit {
  double cycles[kCarryStreams];
  bool ok;
};

FSLA_CARRY_FN constexpr CarryUnit carry_unit(const pricing::Usage& use) {
  const pricing::Card k = card::facts.view();
  double rows[card::facts.view().n_rows] = {};
  const pricing::Price p = pricing::price(k, &use, 1, k.sms, 1.0, card::clock_ghz, rows);
  CarryUnit out{};
  out.ok = p.refused < 0;
  for (int r = 0; r < k.n_rows; ++r) {
    const int s = carry_stream_of(k.rows[r].stream);
    if (s >= 0) out.cycles[s] += rows[r];
  }
  return out;
}

//: THE USAGES THE CARVE COUNTS, each priced once at the card's facts: a warpgroup step's MMA warp instruction at each channel share, in the situation the carve
//: prices a step in -- one warpgroup's dependent chain (the cost a step takes alone, which the tile rule sums over every step of the CTA) -- the shared pipe's
//: bytes read and written, a warp instruction issued, the output's fp32 reductions' bytes by the instruction that issues them (`red.global.add.v2.f32` for a
//: channel pair, `red.global.add.f32` for the den) into lines of the CTA's own or lines every CTA shares, the bytes a copy lands at the shared port by the copy
//: (`cp.async.cg`, 16 bytes a lane; `cp.async.ca`, a word or two), and the bytes of the L2 its CTAs share at each of the card's footprints and at none (the
//: usage below the smallest row's: warpline's pricing decides what a footprint the card did not measure costs)
struct CarryUnits {
  CarryUnit step[kCarryStepWidths];
  CarryUnit shared_read, shared_write, issue;
  CarryUnit reduce_v2[2], reduce_f32[2];
  CarryUnit port_cg, port_ca;
  CarryUnit l2_shared[kCarryL2Rows + 1];
  double l2_footprint[kCarryL2Rows + 1];
  bool ok;
};

FSLA_CARRY_FN constexpr CarryUnits carry_units() {
  using pricing::Usage;
  const pricing::Card k = card::facts.view();

  const char* const shape[kCarryStepWidths] = {"m64n8k16", "m64n16k16", "m64n32k16", "m64n64k16"};
  CarryUnits u{};
  u.ok = true;

  for (int i = 0; i < kCarryStepWidths; ++i) {
    u.step[i] = carry_unit(Usage{pricing::kUseTensor, shape[i], "bf16.f32", nullptr, 0, {1, 1}, 1});
    u.ok = u.ok && u.step[i].ok;
  }
  const auto any = [](int kind, double footprint, const char* op = nullptr,
                      const char* rows = nullptr) {
    return Usage{kind,
                 nullptr,
                 nullptr,
                 nullptr,
                 static_cast<long long>(footprint),
                 pricing::any_situation(),
                 1,
                 op,
                 rows};
  };
  u.shared_read = carry_unit(any(pricing::kUseSharedRead, 0));
  u.shared_write = carry_unit(any(pricing::kUseSharedWrite, 0));
  u.issue = carry_unit(any(pricing::kUseIssue, 0));

  const char* const rows[2] = {"own", "spread"};
  for (int i = 0; i < 2; ++i) {
    u.reduce_v2[i] =
        carry_unit(any(pricing::kUseGlobalReduce, 0, "red.global.add.v2.f32", rows[i]));
    u.reduce_f32[i] = carry_unit(any(pricing::kUseGlobalReduce, 0, "red.global.add.f32", rows[i]));
    u.ok = u.ok && u.reduce_v2[i].ok && u.reduce_f32[i].ok;
  }
  u.port_cg = carry_unit(any(pricing::kUseSharedPort, 0, "cp.async.cg"));
  u.port_ca = carry_unit(any(pricing::kUseSharedPort, 0, "cp.async.ca"));

  u.l2_shared[0] = carry_unit(any(pricing::kUseL2Shared, 0));
  u.ok = u.ok && u.l2_shared[0].ok;
  int found = 0;
  for (int r = 0; r < k.n_rows; ++r) {
    if (k.rows[r].stream != pricing::kL2Shared || found >= kCarryL2Rows) continue;
    ++found;
    u.l2_footprint[found] = static_cast<double>(k.rows[r].footprint);
    u.l2_shared[found] = carry_unit(any(pricing::kUseL2Shared, u.l2_footprint[found]));
    u.ok = u.ok && u.l2_shared[found].ok;
  }
  u.ok = u.ok && found == kCarryL2Rows && u.shared_read.ok && u.shared_write.ok && u.issue.ok
         && u.port_cg.ok && u.port_ca.ok;
  return u;
}

//: the units as a constant of the function that reads them (a device function reads no namespace-scope object of class type: the compiler prices them once and folds the selects)
static_assert(
    carry_units().ok,
    "warpline's pricing prices every usage the carve counts on the card's rows (a refusal is a row or a situation's point the card lacks)");

//: 1 / x for a positive normal x: on the device the approximation and two Newton steps, no slow path (no branch); on the host the division
FSLA_CARRY_FN inline double carry_rcp(double x) {
#if defined(__CUDA_ARCH__)
  double y = fsla::ops::rcp_approx_f64(x);
  y = fma(y, fma(-x, y, 1.0), y);
  return fma(y, fma(-x, y, 1.0), y);
#else
  return 1.0 / x;
#endif
}

//: sqrt(x) for a positive normal x: on the device the reciprocal root's approximation, two Newton steps and a correction, no slow path; on the host the library's
FSLA_CARRY_FN inline double carry_sqrt(double x) {
#if defined(__CUDA_ARCH__)
  double y = fsla::ops::rsqrt_approx_f64(x);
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

//: A SIDE'S DENSITY on a level as a share of its aligned digits: the byte `b` is `(b + 1) / 256`; a level-side with no mask carries its logical
//: over its aligned width in its byte (255 where the two are one), never a whole 1.0 assumed
FSLA_CARRY_FN constexpr double carry_density(int byte) { return (byte + 1) / 256.0; }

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

//: THE FOLD'S ROW MAPPING, a free axis (docs/specs/kernels/carry.md): a fold warp's rows square on its tile, or along its inner level
enum class CarryMapping : int { kSquare = 0, kLine = 1 };

//: THE FORM a tile is priced in, beside the light supply's staged layout (docs/specs/kernels/carry-supply.md) and the planning launch's per-level range
//: words (docs/specs/kernels/planning-launch.md): the fold's row mapping and its tile's cap -- see docs/specs/kernels/carry-carve.md
struct CarryForm {
  CarryMapping mapping;
  int fold_cap;
};

//: FIXED by the carry fold's compiled forms, no card's fact: THE LARGEST FOLD TILE THEY HOLD, in leaves (a share of at most two 64-leaf blocks a fold
//: warpgroup; carry_fold.cuh asserts it): the fold tile's cap, the one found (ruled 2026-11-30), never a formula of the budget -- see
//: docs/specs/kernels/carry-carve.md
inline constexpr int kCarryFoldTileMost = 256;

//: THE BUILT FORM: the square mapping, a fold tile within the fold's compiled forms' largest and the box's leaves `budget`
FSLA_CARRY_FN constexpr CarryForm carry_ruled_form(int budget) {
  return CarryForm{CarryMapping::kSquare,
                   budget < kCarryFoldTileMost ? budget : kCarryFoldTileMost};
}

//: A PART'S QUANTITIES a (CTA, window), a side's or the image's: what the design moves through each memory level and issues, the usage warpline prices
//: (`carry_priced`) and the floor gate declares (docs/specs/kernels/work-function.md). `steps` warpgroup steps of N the channel share; the shared bytes
//: the steps' B reads (`b_bytes`), the staged rows' reads in wavefronts (`staged_reads`), the supply's plain stores (`slot_bytes`) and the image's stores
//: (`image_bytes`); the bytes the cg and ca copies land at the shared port (`cg_bytes`, `ca_bytes`); the range words' lines (`range_lines`); the warp instructions
//: beside the steps (`issue`, `supply_issue`); the L2 bytes a head's CTAs share (`l2_bytes`); the output's payload bytes reduced by `red.global.add.v2.f32`
//: (`add_v2_bytes`: a reader's channels) and `red.global.add.f32` (`add_f32_bytes`: its den); the lists and their tokens
struct CarryCounts {
  double steps, b_bytes, staged_reads, cg_bytes, ca_bytes, slot_bytes, image_bytes, range_lines;
  double issue, supply_issue, l2_bytes, add_v2_bytes, add_f32_bytes, lists, list_tokens;
};

//: a (CTA, window)'s work: `cost[CarryStream]` in cycles an SM, as warpline prices it, and the quantities it is priced from
struct CarryWork {
  double cost[kCarryStreams];
  CarryCounts n;
};

FSLA_CARRY_FN inline CarryWork carry_add(const CarryWork& a, const CarryWork& b) {
  CarryWork out = a;
  FSLA_CARRY_UNROLL
  for (int s = 0; s < kCarryStreams; ++s) out.cost[s] = a.cost[s] + b.cost[s];
  const CarryCounts& x = b.n;
  CarryCounts& o = out.n;
  o.steps += x.steps;
  o.b_bytes += x.b_bytes;
  o.staged_reads += x.staged_reads;
  o.cg_bytes += x.cg_bytes;
  o.ca_bytes += x.ca_bytes;
  o.slot_bytes += x.slot_bytes;
  o.image_bytes += x.image_bytes;
  o.range_lines += x.range_lines;
  o.issue += x.issue;
  o.supply_issue += x.supply_issue;
  o.l2_bytes += x.l2_bytes;
  o.add_v2_bytes += x.add_v2_bytes;
  o.add_f32_bytes += x.add_f32_bytes;
  o.lists += x.lists;
  o.list_tokens += x.list_tokens;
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
//: has the key's share bitwise, so a side prices a density product once -- see docs/specs/kernels/carry-carve.md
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

//: FIXED by the interface's widths: a level-side's factors, one an extent 2^b, b 0..8
inline constexpr int kCarryFactors = kCarryMaxWidthBits + 1;

//: A SIDE'S FACTOR TABLE at extent 2^b: a level's live share `carry_live_share(p, 2^b)` at `[level * kCarryFactors + b]`, a level past the cell's 1 -- see
//: docs/specs/kernels/carry-carve.md
FSLA_CARRY_FN inline double carry_side_factor(const CarryCell& c, int side, int level, int b) {
  const double p = side == 0 ? c.write_p[level] : c.read_p[level];
  return level < c.levels ? carry_live_share(p, 1 << b) : 1.0;
}

FSLA_CARRY_FN inline void carry_side_factors(const CarryCell& c, int side, int b, double* table) {
  FSLA_CARRY_UNROLL
  for (int l = 0; l < kCarryMaxLevels; ++l)
    table[l * kCarryFactors + b] = carry_side_factor(c, side, l, b);
}

//: A KEY'S SHARE from its side's factor table: its levels' factors multiplied in the levels' order, `carry_p_tile`'s product bitwise
FSLA_CARRY_FN inline double carry_p_key(const double* factors, const int* key, int levels) {
  double out = 1.0;
  FSLA_CARRY_UNROLL
  for (int l = 0; l < kCarryMaxLevels; ++l)
    out *= l < levels ? factors[l * kCarryFactors + carry_bits(key[l])] : 1.0;
  return out;
}

//: the terms `lo .. hi` of a Binomial(n, p)'s sum: eight deviations a side and seven terms more above (a small mean's skew), never past twelve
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
//: (`ratio` = p / (1 - p)), 0 at `hi` and past it -- see docs/specs/kernels/carry-carve.md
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

//: the readout's expansion's instructions a value: a byte's select, the prefix's FFMA, half a pack, and a deeper level's prefix amortized (ESTIMATED from
//: the form, as `carry_fold_ops` is)
FSLA_CARRY_FN inline double carry_value_ops(int levels) { return 2.5 + 0.2 * (levels - 1); }

inline constexpr double kCarryDenOps = 2.0;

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

//: the unit of a usage on a stream at the cell's channel share (a step's MMA warp instruction), chosen by a select
FSLA_CARRY_FN inline double carry_step_unit(const CarryUnits& u, const CarryCell& c, int stream) {
  const int at = carry_step_index(c.dv);
  return at == 0   ? u.step[0].cycles[stream]
         : at == 1 ? u.step[1].cycles[stream]
         : at == 2 ? u.step[2].cycles[stream]
                   : u.step[3].cycles[stream];
}

//: THE L2 ROW a cell's footprint prices its shared bytes at, an index of `l2_shared`: the row of the card's largest footprint the cell's reaches, the usage
//: below the smallest row's (index 0) where it reaches none -- what that costs is warpline's pricing's to say
FSLA_CARRY_FN inline int carry_l2_row(const CarryUnits& u, const CarryCell& c);

FSLA_CARRY_FN inline double carry_l2_unit(const CarryUnits& u, const CarryCell& c, int stream) {
  const int row = carry_l2_row(u, c);
  return row == 0   ? u.l2_shared[0].cycles[stream]
         : row == 1 ? u.l2_shared[1].cycles[stream]
         : row == 2 ? u.l2_shared[2].cycles[stream]
         : row == 3 ? u.l2_shared[3].cycles[stream]
                    : u.l2_shared[4].cycles[stream];
}

//: WHETHER A BOX'S CTAS SHARE THEIR OUTPUT LINES: a call of more than one box has them reduce into the lines of the same readers (the card's `spread` rows),
//: one box's CTA into lines of its own
FSLA_CARRY_FN inline bool carry_reduce_spread(const CarryCell& c);

//: A PART'S USAGE PRICED by warpline's pricing (`carry_units`: its `price` of one of each usage, scaled by the amount): the steps' MMA warp instructions at the
//: step's shape in one warpgroup's chain; the shared pipe's bytes read (the steps' B, the staged rows' wavefronts of 128) and written (the supply's stores, the
//: image's); the bytes the copies land at the shared port; the warp instructions issued (the steps' MMAs are priced on the issue too); the output's
//: reductions' bytes at the reduce drain; the L2's bytes its CTAs share, at the cell's footprint
FSLA_CARRY_FN inline CarryWork carry_priced(const CarryCell& c, const CarryCounts& n) {
  constexpr CarryUnits u = carry_units();
  CarryWork w{};
  w.n = n;
  const double mma = n.steps * kCarryStepWarps;
  const double read = n.b_bytes + n.staged_reads * kCarryLine;
  const double write = n.slot_bytes + n.image_bytes;
  const double issue = n.issue + n.supply_issue;
  const bool spread = carry_reduce_spread(c);
  FSLA_CARRY_UNROLL
  for (int s = 0; s < kCarryStreams; ++s) {
    const double v2 = spread ? u.reduce_v2[1].cycles[s] : u.reduce_v2[0].cycles[s];
    const double f32 = spread ? u.reduce_f32[1].cycles[s] : u.reduce_f32[0].cycles[s];
    w.cost[s] = mma * carry_step_unit(u, c, s) + read * u.shared_read.cycles[s]
                + write * u.shared_write.cycles[s] + issue * u.issue.cycles[s] + n.add_v2_bytes * v2
                + n.add_f32_bytes * f32 + n.cg_bytes * u.port_cg.cycles[s]
                + n.ca_bytes * u.port_ca.cycles[s] + n.l2_bytes * carry_l2_unit(u, c, s);
  }
  return w;
}

//: A STAGED ROW'S LANDED BYTES a listed token: a level of 16 digits or more its 16-byte cg chunks (`cg`), a narrower one's word or two and each level's
//: scale by ca copies (`ca`) -- see docs/specs/kernels/carry-carve.md
FSLA_CARRY_FN inline void carry_staged_landing(const int* t, int levels, double* cg, double* ca) {
  double wide_bytes = 0, narrow_bytes = 4.0 * levels;
  FSLA_CARRY_UNROLL
  for (int l = 0; l < kCarryMaxLevels; ++l) {
    const bool in = l < levels, wide = t[l] >= 16;
    wide_bytes += in && wide ? 16 * ((t[l] + 15) / 16) : 0;
    narrow_bytes += in && !wide ? (t[l] <= 4 ? 4 : t[l]) : 0;
  }
  *cg = wide_bytes;
  *ca = narrow_bytes;
}

//: THE LIGHT SUPPLY'S ISSUE A (TILE, WINDOW), its SASS's price at the design cell (`E` its listed tokens of `heads` side heads, `P` a token's
//: share) -- see docs/specs/kernels/carry-carve.md
FSLA_CARRY_FN inline double carry_supply_tile(const int* t, int levels, int heads, double E,
                                              double P, bool fold) {
  //: no branch on the share (a search's lanes price different tiles)
  const double slots = fmax(1.0, E / 64 + 0.5), halves = E / 32 + 0.5;
  const double trips = 32 * P + 2.07 * carry_sqrt(32 * P * (1 - P) + 1e-300);
  const double copies =
      10 * slots * levels + halves * (7.5 * (carry_chunks(t, levels) - 1) + 7 * levels);
  const double fold_price = 146 + 79 * slots + 12 * trips + 40 * halves;
  const double read_price =
      133 + 64.0 * (heads - 1) + 41 * (slots + heads - 1) + 12 * trips * heads + 44 * slots;
  return (fold ? fold_price : read_price) + copies;
}

//: THE FOLD'S QUANTITIES over the box in tiles of `t`, a (CTA, window) of `window` tokens, the tile's share `P` and `Ec` = E[ceil(live tokens / 16)] given:
//: the steps and their B; the supply's value lines and staged rows landed and a range word a level a tile loaded; the staged rows' D + 1 wavefronts a token;
//: the expansion and the den a value, the staged loads, the steps' and a slot's wait and release -- see docs/specs/kernels/carry-carve.md
FSLA_CARRY_FN inline CarryCounts carry_fold_counts(const CarryCell& c, const CarryForm& f,
                                                   const int* t, int window, double P, double Ec) {
  CarryCounts n{};
  const int D = c.levels;
  const std::int64_t tile = carry_product(t, D);
  const double L = static_cast<double>(tile);
  const double tiles = static_cast<double>(carry_box_leaves(c) >> carry_bits(tile));
  const double En = window * P;
  const double mb = tile / 64 > 1 ? static_cast<double>(tile / 64) : 1;
  //: a token's value line: its bf16 channels of the share
  const double line = 2.0 * c.dv;
  double cg = 0, ca = 0;
  carry_staged_landing(t, D, &cg, &ca);
  n.steps = tiles * mb * Ec;
  n.b_bytes = n.steps * 16 * c.dv * 2;
  n.cg_bytes = tiles * En * (line + cg);
  n.ca_bytes = tiles * En * ca;
  n.staged_reads = tiles * En * (D + 1);
  n.range_lines = tiles * D;
  n.issue = tiles * En * L * carry_fold_ops(t, D, f.mapping) / 32 + tiles * En * (D + 1)
            + n.steps * 3 * 4 + Ec * tiles * 4 * 2;
  n.supply_issue = tiles * carry_supply_tile(t, D, 1, En, P, true);
  n.l2_bytes = tiles * En * (line + 32 * carry_sectors(t, D)) + tiles * D * kCarryLine;
  n.lists = tiles;
  n.list_tokens = tiles * En;
  return n;
}

//: THE READOUT'S QUANTITIES over the box in tiles of `t`, the read heads' readers of a `window`-token window together on M, the tile's share `P` and `Em` =
//: E[ceil(live readers / 64)] given: the steps and their B (the image); the staged rows landed, a range word a level a read head a tile loaded, a reader's
//: 2-byte index stored; the staged rows' reads (1.5 a thread a k-step, 2 readers, 16 a warp, two wavefronts each); a reader's line of fp32 adds and its
//: den -- see docs/specs/kernels/carry-carve.md
FSLA_CARRY_FN inline CarryCounts carry_read_counts(const CarryCell& c, const int* t, int window,
                                                   double P, double Em) {
  CarryCounts n{};
  const int D = c.levels, G = c.heads;
  const std::int64_t tile = carry_product(t, D);
  const double L = static_cast<double>(tile);
  const double tiles = static_cast<double>(carry_box_leaves(c) >> carry_bits(tile));
  const double ER = static_cast<double>(static_cast<std::int64_t>(G) * window) * P;
  const double ks = tile / 16 > 1 ? static_cast<double>(tile / 16) : 1;
  //: a reader's line of adds: its fp32 channels and its den (the output line is fp32, ruled 2026-11-30)
  const double line = c.dv * 4 + 4;
  const double staged = tiles * ER * ks * 1.5 / 8;
  double cg = 0, ca = 0;
  carry_staged_landing(t, D, &cg, &ca);
  n.steps = tiles * Em * ks;
  n.b_bytes = n.steps * 16 * c.dv * 2;
  n.cg_bytes = tiles * ER * cg;
  n.ca_bytes = tiles * ER * ca;
  n.slot_bytes = tiles * ER * 2;
  n.staged_reads = staged * 2;
  n.range_lines = tiles * G * D;
  n.issue = tiles * ER * L * carry_value_ops(D) / 32 + staged + n.steps * 3 * 4
            + tiles * ER * (line / 8 / 32 + 1.0 / 16);
  n.supply_issue = tiles * carry_supply_tile(t, D, G, ER, P, false);
  n.l2_bytes = tiles * ER * 32 * carry_sectors(t, D) + tiles * G * D * kCarryLine;
  n.add_v2_bytes = tiles * ER * c.dv * 4;
  n.add_f32_bytes = tiles * ER * 4;
  n.lists = tiles * G;
  n.list_tokens = tiles * ER;
  return n;
}

//: THE FOLD and THE READOUT priced over the box in tiles of `t`, the tile's share and its binomial given -- see docs/specs/kernels/carry-carve.md
FSLA_CARRY_FN inline CarryWork carry_fold_at(const CarryCell& c, const CarryCard& r,
                                             const CarryForm& f, const int* t, double P,
                                             double Ec) {
  return carry_priced(c, carry_fold_counts(c, f, t, r.window, P, Ec));
}

FSLA_CARRY_FN inline CarryWork carry_read_at(const CarryCell& c, const CarryCard& r, const int* t,
                                             double P, double Em) {
  return carry_priced(c, carry_read_counts(c, t, r.window, P, Em));
}

enum CarrySide : int { kCarryFold = 0, kCarryRead = 1 };

//: a side's densities a level, each chosen by a select (no pointer into the cell chosen at run time)
FSLA_CARRY_FN inline void carry_side_p(const CarryCell& c, int side, double* p) {
  FSLA_CARRY_UNROLL
  for (int l = 0; l < kCarryMaxLevels; ++l) p[l] = side == kCarryFold ? c.write_p[l] : c.read_p[l];
}

//: a side's binomial's trials: a window's tokens (the fold), the read heads' readers (the readout)
FSLA_CARRY_FN inline std::int64_t carry_side_n(const CarryCell& c, const CarryCard& r, int side) {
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
FSLA_CARRY_FN inline CarryWork carry_fold(const CarryCell& c, const CarryCard& r,
                                          const CarryForm& f, const int* t) {
  const double P = carry_p_tile(c.write_p, t, c.levels);
  return carry_fold_at(c, r, f, t, P, carry_e_ceil(r.window, P, 16));
}

FSLA_CARRY_FN inline CarryWork carry_read(const CarryCell& c, const CarryCard& r, const int* t) {
  const double P = carry_p_tile(c.read_p, t, c.levels);
  return carry_read_at(c, r, t, P, carry_e_ceil(carry_side_n(c, r, kCarryRead), P, 64));
}

//: THE IMAGE a window: the box's state as bf16 into shared memory by stmatrix, its stores' bytes and its packs' and stores' warp instructions
FSLA_CARRY_FN inline CarryCounts carry_publish_counts(const CarryCell& c) {
  CarryCounts n{};
  const double leaves = static_cast<double>(carry_box_leaves(c));
  n.image_bytes = leaves * c.dv * 2;
  n.issue = leaves * c.dv / 2 / 32 + leaves * c.dv * 2 / 512;
  return n;
}

FSLA_CARRY_FN inline CarryWork carry_publish(const CarryCell& c) {
  return carry_priced(c, carry_publish_counts(c));
}

//: THE L2'S TABLE a head's CTAs share, in bytes: a token's value line and a 32-byte sector of each level's bytes on each side
FSLA_CARRY_FN inline double carry_l2_footprint(const CarryCell& c) {
  return static_cast<double>(c.tokens)
         * (kCarryLine + c.levels * 32 * (1 + static_cast<double>(c.heads)));
}

FSLA_CARRY_FN inline int carry_l2_row(const CarryUnits& u, const CarryCell& c) {
  const double footprint = carry_l2_footprint(c);
  int row = 0;
  FSLA_CARRY_UNROLL
  for (int i = 1; i <= kCarryL2Rows; ++i) row = footprint >= u.l2_footprint[i] ? i : row;
  return row;
}

FSLA_CARRY_FN inline bool carry_reduce_spread(const CarryCell& c) {
  return carry_leaves(c) > carry_box_leaves(c);
}

//: THE BINDING STREAM of a (CTA, window)'s work and its cycles: the largest, the first in `CarryStream`'s order on a tie
FSLA_CARRY_FN inline double carry_binding(const double* cost, int* stream) {
  double best = cost[kCarryTensor];
  int at = kCarryTensor;
  FSLA_CARRY_UNROLL
  for (int s = 1; s < kCarryStreams; ++s) {
    at = cost[s] > best ? s : at;
    best = cost[s] > best ? cost[s] : best;
  }
  if (stream != nullptr) *stream = at;
  return best;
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

//: THE CODES of a cell's shapes, a box's or a tile's: an extent's bits a level, level 0 the most significant, a level's radix its width's bits and one. A
//: digit is taken by a multiply and a shift, no division: `magic` = ceil(2^16 / radix), exact below 2^16 / 8 for a radix at most 9 (a code is below 9^4,
//: a lattice's node below 3^4) -- see docs/specs/kernels/carry-carve.md
//: FIXED by the digits' range: a 16-bit magic takes every number below 2^13 to its digit, and a product stays within 32 bits
inline constexpr int kCarryMagicBits = 16;

struct CarryCodes {
  int count;
  int radix[kCarryMaxLevels];
  int weight[kCarryMaxLevels];
  unsigned magic[kCarryMaxLevels];
};

//: ceil(2^16 / radix) for a radix 1 to 9, or one more where the radix is a power of two: on the device the reciprocal's approximation, rounded up and
//: made opaque (held, not taken again a digit); on the host the integer division -- both exact for every digit (docs/specs/kernels/carry-carve.md)
FSLA_CARRY_FN inline unsigned carry_magic(int radix) {
#if defined(__CUDA_ARCH__)
  const float inverse = fsla::ops::rcp_approx(static_cast<float>(radix));
  const unsigned magic = __float2uint_ru(static_cast<float>(1 << kCarryMagicBits) * inverse);
  return static_cast<unsigned>(fsla::ops::opaque(static_cast<int>(magic)));
#else
  return ((1u << kCarryMagicBits) + static_cast<unsigned>(radix) - 1)
         / static_cast<unsigned>(radix);
#endif
}

//: a cell's codes: a level's radix, its weight (the radices of the levels after it; 0 past the cell's levels) and its magic, once a call
FSLA_CARRY_FN inline CarryCodes carry_codes_of(const CarryCell& c) {
  CarryCodes k{};
  int w = 1;
  FSLA_CARRY_UNROLL
  for (int l = kCarryMaxLevels - 1; l >= 0; --l) {
    const int radix = l < c.levels ? carry_bits(c.width[l]) + 1 : 1;
    k.radix[l] = radix;
    k.magic[l] = carry_magic(radix);
    k.weight[l] = l < c.levels ? w : 0;
    w *= radix;
  }
  k.count = w;
  return k;
}

//: A NUMBER'S DIGITS in mixed radices, the last level's the lowest, each by its radix's magic
FSLA_CARRY_FN inline void carry_digits(int number, const int* radix, const unsigned* magic,
                                       int* digit) {
  auto left = static_cast<unsigned>(number);
  FSLA_CARRY_UNROLL
  for (int l = kCarryMaxLevels - 1; l >= 0; --l) {
    const unsigned q = (left * magic[l]) >> kCarryMagicBits;
    digit[l] = static_cast<int>(left - q * static_cast<unsigned>(radix[l]));
    left = q;
  }
}

FSLA_CARRY_FN inline void carry_shape_of(const CarryCodes& k, int code, int* t) {
  int digit[kCarryMaxLevels];
  carry_digits(code, k.radix, k.magic, digit);
  FSLA_CARRY_UNROLL
  for (int l = 0; l < kCarryMaxLevels; ++l) t[l] = 1 << digit[l];
}

FSLA_CARRY_FN inline int carry_code_of(const CarryCodes& k, const int* t) {
  int code = 0;
  FSLA_CARRY_UNROLL
  for (int l = 0; l < kCarryMaxLevels; ++l) code += k.weight[l] * carry_bits(t[l]);
  return code;
}

//: A BOX OF THE SEARCH: its extents fill the box's leaves, and the storage-innermost level holds 16 digits or its whole width
FSLA_CARRY_FN inline bool carry_box_at(const CarryCell& c, const CarryCodes& k, int code,
                                       int* box) {
  carry_shape_of(k, code, box);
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
  const CarryCard* card;
  const CarryForm* form;

  FSLA_CARRY_FN CarryWork operator()(int side, const int* t, int /*code*/) const {
    return side == kCarryFold ? carry_fold(*cell, *card, *form, t) : carry_read(*cell, *card, t);
  }

  FSLA_CARRY_FN double p(int side, const int* t, int /*code*/) const {
    double d[kCarryMaxLevels];
    carry_side_p(*cell, side, d);
    return carry_p_tile(d, t, cell->levels);
  }
};

//: THE TABLE: an entry a side's code, one row a stream -- the tile's work at its key's share and binomial, written once -- laid out a row at a time over every
//: item (both sides' codes, the fold's first), so the items a warp stores at once are consecutive doubles. The share is no row (a key's share is the item's own,
//: and a tile's is its levels' factors multiplied, `carry_p_tile`) and the binomial of a key without a sum is its side's one value (`carry_e_ceil_whole`):
//: the entry is the seven streams alone -- see docs/specs/kernels/carry-carve.md
inline constexpr int kCarryEntry = kCarryStreams;

FSLA_CARRY_FN inline int carry_table_at(int codes, int side, int code, int row) {
  return row * 2 * codes + side * codes + code;
}

//: THE PRICER of a device search: the table a call's threads fill (shared memory on the device), read by code; a tile's share is computed from the cell's density
struct CarryTable {
  const double* rows;
  int codes;
  const CarryCell* cell;

  FSLA_CARRY_FN CarryWork operator()(int side, const int* /*t*/, int code) const {
    CarryWork w{};
    FSLA_CARRY_UNROLL
    for (int s = 0; s < kCarryStreams; ++s) w.cost[s] = rows[carry_table_at(codes, side, code, s)];
    return w;
  }

  FSLA_CARRY_FN double p(int side, const int* t, int /*code*/) const {
    double d[kCarryMaxLevels];
    carry_side_p(*cell, side, d);
    return carry_p_tile(d, t, cell->levels);
  }
};

//: FIXED by the step's granularity: a fold tile is free below 64 leaves; a readout tile below 16, or while its next doubling holds at most 64 readers
inline constexpr int kCarryFoldFreeBits = 6;
//: FIXED by the step's granularity, as `kCarryFoldFreeBits`: a readout step's 16 rows
inline constexpr int kCarryReadFreeBits = 4;
inline constexpr double kCarryFreeReaders = 64;

//: THE K-TH PREFIX of a side's doublings in its box (`bb` the extents' bits): the levels filled in the side's order (`rank`), each to its extent -- the tile
//: k doublings of the first level in the order with room make, in bits
FSLA_CARRY_FN inline void carry_prefix(const int* bb, const int* rank, int levels, int k,
                                       int* bits) {
  FSLA_CARRY_UNROLL
  for (int l = 0; l < kCarryMaxLevels; ++l) {
    int before = 0;
    FSLA_CARRY_UNROLL
    for (int m = 0; m < kCarryMaxLevels; ++m)
      before += (m < levels) & (rank[m] < rank[l]) ? bb[m] : 0;
    const int take = k - before;
    bits[l] = l < levels ? (take < 0 ? 0 : take > bb[l] ? bb[l] : take) : 0;
  }
}

//: WHETHER A READOUT'S K-TH PREFIX IS FREE: below 16 leaves, or its doubling (the k+1-th prefix) holds at most 64 readers; one prefix's test, the others
//: apart (the device's a lane each)
template <class Pricer>
FSLA_CARRY_FN bool carry_read_free_at(const CarryCell& c, const CarryCard& r,
                                      const CarryCodes& codes, const Pricer& price, const int* bb,
                                      const int* rank, int k) {
  int bits[kCarryMaxLevels], d[kCarryMaxLevels];
  carry_prefix(bb, rank, c.levels, k + 1, bits);
  int code = 0;
  FSLA_CARRY_UNROLL
  for (int l = 0; l < kCarryMaxLevels; ++l) {
    d[l] = 1 << bits[l];
    code += codes.weight[l] * bits[l];
  }
  const double readers = static_cast<double>(c.heads) * r.window * price.p(kCarryRead, d, code);
  return (k < kCarryReadFreeBits) | (readers <= kCarryFreeReaders);
}

//: A SIDE'S ROOM in its box: its extents' bits (`bb`, a level past the cell's 0) and the doublings it has, the extents' and the side's cap's
FSLA_CARRY_FN inline int carry_side_room(const CarryCell& c, const CarryForm& f, int side,
                                         const int* extent, int* bb) {
  int total = 0;
  FSLA_CARRY_UNROLL
  for (int l = 0; l < kCarryMaxLevels; ++l) {
    bb[l] = l < c.levels ? carry_bits(extent[l]) : 0;
    total += bb[l];
  }
  const int cap_bits = carry_bits(carry_side_cap(c, f, side));
  return total < cap_bits ? total : cap_bits;
}

//: A SIDE'S BOX AND ORDER: its extents (the folds' half for the fold, `carry_fold_box`), its levels' ranks and its extents' bits; returns its room
FSLA_CARRY_FN inline int carry_side_box(const CarryCell& c, const CarryForm& f, int side,
                                        const int* box, int* extent, int* rank, int* bb) {
  double p[kCarryMaxLevels];
  carry_fold_box(c, box, extent);
  FSLA_CARRY_UNROLL
  for (int l = 0; l < kCarryMaxLevels; ++l)
    extent[l] = side == kCarryFold ? extent[l] : (l < c.levels ? box[l] : 1);
  carry_side_p(c, side, p);
  carry_density_ranks(p, c.levels, rank);
  return carry_side_room(c, f, side, extent, bb);
}

//: A SIDE'S FREE TILE from its prefixes' tests (`tests`' bit k the readout's k-th prefix free; a fold's unread): the prefix of its first K doublings, K the
//: prefixes free from the first within its room (`most`) -- a fold's 6 at most -- see docs/specs/kernels/carry-carve.md
FSLA_CARRY_FN inline void carry_free_tile(const CarryCell& c, int side, const int* bb,
                                          const int* rank, int most, unsigned tests, int* out) {
  int bits[kCarryMaxLevels], read = 0;
  bool alive = true;
  FSLA_CARRY_UNROLL
  for (int k = 0; k < kCarryMaxLeafBits; ++k) {
    alive = alive & (k < most) & (((tests >> k) & 1u) != 0);
    read += alive ? 1 : 0;
  }
  const int fold = most < kCarryFoldFreeBits ? most : kCarryFoldFreeBits;
  carry_prefix(bb, rank, c.levels, side == kCarryFold ? fold : read, bits);
  FSLA_CARRY_UNROLL
  for (int l = 0; l < kCarryMaxLevels; ++l) out[l] = 1 << bits[l];
}

//: A BOX SOLVED: its folds' half, each side's tile, their work, the binding stream's cycles a (CTA, window), the grows it took and its lattices' most nodes
struct CarrySolve {
  int box[kCarryMaxLevels];
  int fold_box[kCarryMaxLevels];
  int fold_tile[kCarryMaxLevels];
  int read_tile[kCarryMaxLevels];
  CarryWork fold, read, publish, total;
  int stream;
  double cycles;
  int grows;
  int nodes;
};

//: FIXED by the tile rule: a readout's free tile holds 16 leaves where its box does and a fold's 64, so a grow doubles at most `kCarryMaxLeafBits` - 4 times
//: past its free tile, over at most 3^4 nodes (eight doublings over four levels); three jumps take a node 2^3 steps
inline constexpr int kCarryGrowDepth = kCarryMaxLeafBits - kCarryReadFreeBits;
//: FIXED by the tile rule, as `kCarryGrowDepth`: eight doublings over four levels make at most 3^4 nodes
inline constexpr int kCarryNodes = 81;
//: FIXED by the tile rule: three jumps take a node 2^3 = `kCarryGrowDepth` steps
inline constexpr int kCarryJumps = 3;
static_assert((1 << kCarryJumps) >= kCarryGrowDepth, "the jumps reach a grow's deepest end");

//: A GROW'S LATTICE: the tiles between its side's free tile and its side's box, a node's offsets a level past the free tile (`span` the most, within the side's
//: cap), its number in mixed radices (`stride`, the last level's 1), its code the free tile's plus its offsets' weights; the side's order's ranks -- see
//: docs/specs/kernels/carry-carve.md
struct CarryLattice {
  int free[kCarryMaxLevels];
  int span[kCarryMaxLevels];
  int stride[kCarryMaxLevels];
  int rank[kCarryMaxLevels];
  unsigned magic[kCarryMaxLevels];
  int nodes, code, bits, cap_bits;
};

FSLA_CARRY_FN inline CarryLattice carry_lattice(const CarryCell& c, const CarryForm& f,
                                                const CarryCodes& k, int side, const int* extent,
                                                const int* free) {
  CarryLattice g{};
  double p[kCarryMaxLevels];
  carry_side_p(c, side, p);
  carry_density_ranks(p, c.levels, g.rank);
  g.cap_bits = carry_bits(carry_side_cap(c, f, side));
  g.bits = 0;
  FSLA_CARRY_UNROLL
  for (int l = 0; l < kCarryMaxLevels; ++l) g.bits += l < c.levels ? carry_bits(free[l]) : 0;
  const int room = g.cap_bits - g.bits;
  int n = 1;
  g.code = 0;
  FSLA_CARRY_UNROLL
  for (int l = kCarryMaxLevels - 1; l >= 0; --l) {
    g.free[l] = l < c.levels ? free[l] : 1;
    const int fb = carry_bits(g.free[l]), span = l < c.levels ? carry_bits(extent[l]) - fb : 0;
    g.span[l] = span < room ? span : room;
    g.magic[l] = carry_magic(g.span[l] + 1);
    g.stride[l] = n;
    n *= g.span[l] + 1;
    g.code += k.weight[l] * fb;
  }
  g.nodes = n;
  return g;
}

//: A NODE of a lattice: its offsets (its number's digits, a level's radix its span and one), its leaves' bits, its tile's code (`k` the cell's codes)
FSLA_CARRY_FN inline int carry_node(const CarryLattice& g, const CarryCodes& k, int i, int* o,
                                    int* bits) {
  auto left = static_cast<unsigned>(i);
  FSLA_CARRY_UNROLL
  for (int l = kCarryMaxLevels - 1; l >= 0; --l) {
    const unsigned q = (left * g.magic[l]) >> kCarryMagicBits;
    o[l] = static_cast<int>(left - q * static_cast<unsigned>(g.span[l] + 1));
    left = q;
  }
  int code = g.code, b = g.bits;
  FSLA_CARRY_UNROLL
  for (int l = 0; l < kCarryMaxLevels; ++l) {
    code += k.weight[l] * o[l];
    b += o[l];
  }
  *bits = b;
  return code;
}

FSLA_CARRY_FN inline void carry_node_tile(const CarryLattice& g, const int* o, int* t) {
  FSLA_CARRY_UNROLL
  for (int l = 0; l < kCarryMaxLevels; ++l) t[l] = g.free[l] << o[l];
}

//: A NODE'S BINDING: the CTA's binding cycles with the node's tile's work and `other`, the image's and the other side's latest
template <class Pricer>
FSLA_CARRY_FN double carry_node_binding(const CarryLattice& g, const CarryCodes& codes,
                                        const Pricer& price, int side, int i, const double* other) {
  int o[kCarryMaxLevels], t[kCarryMaxLevels], bits = 0;
  const int code = carry_node(g, codes, i, o, &bits);
  carry_node_tile(g, o, t);
  const CarryWork w = price(side, t, code);
  double sum[kCarryStreams];
  FSLA_CARRY_UNROLL
  for (int s = 0; s < kCarryStreams; ++s) sum[s] = w.cost[s] + other[s];
  return carry_binding(sum, nullptr);
}

//: A NODE'S NEXT: its first doubling in the side's order with room (the box's, the cap's) whose binding is lower (`b` the nodes'), else the node -- a round of
//: the tile rule: every stream of a doubling below the node's binding is its binding below it
FSLA_CARRY_FN inline int carry_node_next(const CarryLattice& g, const CarryCodes& codes, int levels,
                                         int i, const double* b) {
  int o[kCarryMaxLevels], bits = 0;
  carry_node(g, codes, i, o, &bits);
  const double here = b[i];
  int take = i, take_rank = kCarryMaxLevels;
  FSLA_CARRY_UNROLL
  for (int l = 0; l < kCarryMaxLevels; ++l) {
    const bool room = (l < levels) & (o[l] < g.span[l]) & (bits < g.cap_bits);
    const int j = room ? i + g.stride[l] : i;
    const bool better = room & (b[j] < here) & (g.rank[l] < take_rank);
    take = better ? j : take;
    take_rank = better ? g.rank[l] : take_rank;
  }
  return take;
}

//: A GROW on the host: every node's binding, its next, three jumps; the node the free tile's walk ends at (the device's: a node a lane)
template <class Pricer>
FSLA_CARRY_FN int carry_grow(const CarryLattice& g, const CarryCodes& codes, int levels,
                             const Pricer& price, int side, const double* other) {
  double b[kCarryNodes];
  int next[kCarryNodes], jumped[kCarryNodes];
  for (int i = 0; i < g.nodes; ++i) b[i] = carry_node_binding(g, codes, price, side, i, other);
  for (int i = 0; i < g.nodes; ++i) next[i] = carry_node_next(g, codes, levels, i, b);
  for (int j = 0; j < kCarryJumps; ++j) {
    for (int i = 0; i < g.nodes; ++i) jumped[i] = next[next[i]];
    for (int i = 0; i < g.nodes; ++i) next[i] = jumped[i];
  }
  return next[0];
}

//: THE TILE RULE OF A BOX, a grow at a time: six grows, the readout's first (against the image alone), then the fold's, each against the image and the other
//: side's latest tile; a grow from its side's free tile ends at its lattice's fixed point (a doubling a round, the first in the side's order that lowers the
//: CTA's binding total, until none does); a grow whose input is the one its side's previous grow saw ends the solve (the grows after it repeat) -- see
//: docs/specs/kernels/carry-carve.md
struct CarrySolver {
  int box[kCarryMaxLevels], fold_box[kCarryMaxLevels];
  CarryLattice fold_lattice, read_lattice;
  int fold_tile[kCarryMaxLevels], read_tile[kCarryMaxLevels];
  int fold_input[kCarryMaxLevels], read_input[kCarryMaxLevels];
  int stage, grows;
  bool fold_seen, read_seen, done;
  double other[kCarryStreams];
  double publish[kCarryStreams];
};

//: A BOX'S FREE TILE of a side on the host: its box and order, each readout prefix tested in turn (the device's a lane each), then the tile
template <class Pricer>
FSLA_CARRY_FN void carry_box_free_tile(const CarryCell& c, const CarryCard& r, const CarryForm& f,
                                       const CarryCodes& codes, const Pricer& price, int side,
                                       const int* box, int* out) {
  int extent[kCarryMaxLevels], rank[kCarryMaxLevels], bb[kCarryMaxLevels];
  const int most = carry_side_box(c, f, side, box, extent, rank, bb);
  unsigned tests = 0;
  for (int k = 0; side == kCarryRead && k < most; ++k)
    tests |= carry_read_free_at(c, r, codes, price, bb, rank, k) ? 1u << k : 0u;
  carry_free_tile(c, side, bb, rank, most, tests, out);
}

//: A SOLVE BEGUN from both sides' free tiles in the box: its lattices, the image as the readout's first other
FSLA_CARRY_FN inline void carry_solver_start(CarrySolver* s, const CarryCell& c, const CarryForm& f,
                                             const CarryCodes& codes, const int* box,
                                             const int* fold_free, const int* read_free) {
  FSLA_CARRY_UNROLL
  for (int l = 0; l < kCarryMaxLevels; ++l) {
    s->box[l] = l < c.levels ? box[l] : 1;
    s->fold_tile[l] = s->read_tile[l] = s->fold_input[l] = s->read_input[l] = 1;
  }
  carry_fold_box(c, s->box, s->fold_box);
  s->fold_lattice = carry_lattice(c, f, codes, kCarryFold, s->fold_box, fold_free);
  s->read_lattice = carry_lattice(c, f, codes, kCarryRead, s->box, read_free);
  const CarryWork image = carry_publish(c);
  FSLA_CARRY_UNROLL
  for (int k = 0; k < kCarryStreams; ++k) s->publish[k] = s->other[k] = image.cost[k];
  s->stage = 0;
  s->grows = 0;
  s->fold_seen = s->read_seen = false;
  s->done = false;
}

template <class Pricer>
FSLA_CARRY_FN void carry_solver_begin(CarrySolver* s, const CarryCell& c, const CarryCard& r,
                                      const CarryForm& f, const CarryCodes& codes,
                                      const Pricer& price, const int* box) {
  int fold_free[kCarryMaxLevels], read_free[kCarryMaxLevels];
  carry_box_free_tile(c, r, f, codes, price, kCarryFold, box, fold_free);
  carry_box_free_tile(c, r, f, codes, price, kCarryRead, box, read_free);
  carry_solver_start(s, c, f, codes, box, fold_free, read_free);
}

//: A GROW OF SIDE `SIDE` ENDED at tile `t`, its work `now`: the tile is its side's; the solve ends at the sixth grow or where the next grow's input (this
//: tile) is the one the next side's previous grow saw, else the next grow is the other side's against the image and `now`. Straight code, each choice a select;
//: a grow of a solve already done changes nothing
template <int SIDE>
FSLA_CARRY_FN void carry_solver_grown(CarrySolver* s, const int* t, const double* now) {
  constexpr bool fold = SIDE == kCarryFold;
  const bool live = !s->done;
  bool same = true;
  FSLA_CARRY_UNROLL
  for (int l = 0; l < kCarryMaxLevels; ++l) {
    same = same & ((fold ? s->read_input[l] : s->fold_input[l]) == t[l]);
    if (fold) {
      s->fold_tile[l] = live ? t[l] : s->fold_tile[l];
    } else {
      s->read_tile[l] = live ? t[l] : s->read_tile[l];
    }
  }
  const bool seen = fold ? s->read_seen : s->fold_seen;
  const bool finished = live & ((s->stage == 5) | (seen & same));
  const bool next = live & !finished;
  FSLA_CARRY_UNROLL
  for (int l = 0; l < kCarryMaxLevels; ++l) {
    if (fold) {
      s->read_input[l] = next ? t[l] : s->read_input[l];
    } else {
      s->fold_input[l] = next ? t[l] : s->fold_input[l];
    }
  }
  if (fold) {
    s->read_seen = s->read_seen | next;
  } else {
    s->fold_seen = s->fold_seen | next;
  }
  FSLA_CARRY_UNROLL
  for (int k = 0; k < kCarryStreams; ++k) s->other[k] = next ? s->publish[k] + now[k] : s->other[k];
  s->stage += next ? 1 : 0;
  s->grows += live ? 1 : 0;
  s->done = s->done | finished;
}

//: A GROW OF SIDE `SIDE` on the host: its lattice's walk from the free tile, the tile it ends at priced, the solve moved on
template <int SIDE, class Pricer>
FSLA_CARRY_FN void carry_solver_grow(CarrySolver* s, const CarryCell& c, const CarryCodes& codes,
                                     const Pricer& price) {
  const CarryLattice& g = SIDE == kCarryFold ? s->fold_lattice : s->read_lattice;
  const int at = carry_grow(g, codes, c.levels, price, SIDE, s->other);
  int o[kCarryMaxLevels], t[kCarryMaxLevels], bits = 0;
  const int code = carry_node(g, codes, at, o, &bits);
  carry_node_tile(g, o, t);
  const CarryWork now = price(SIDE, t, code);
  carry_solver_grown<SIDE>(s, t, now.cost);
}

template <class Pricer>
FSLA_CARRY_FN CarrySolve carry_solver_end(const CarrySolver& s, const CarryCell& c,
                                          const CarryCodes& codes, const Pricer& price) {
  CarrySolve out{};
  FSLA_CARRY_UNROLL
  for (int l = 0; l < kCarryMaxLevels; ++l) {
    out.box[l] = s.box[l];
    out.fold_box[l] = s.fold_box[l];
    out.fold_tile[l] = s.fold_tile[l];
    out.read_tile[l] = s.read_tile[l];
  }
  out.fold = price(kCarryFold, out.fold_tile, carry_code_of(codes, out.fold_tile));
  out.read = price(kCarryRead, out.read_tile, carry_code_of(codes, out.read_tile));
  out.publish = carry_publish(c);
  out.total = carry_add(carry_add(out.fold, out.read), out.publish);
  out.cycles = carry_binding(out.total.cost, &out.stream);
  out.grows = s.grows;
  out.nodes =
      s.fold_lattice.nodes > s.read_lattice.nodes ? s.fold_lattice.nodes : s.read_lattice.nodes;
  return out;
}

//: BOTH SIDES' TILES in a box: its grows, a readout's then a fold's, until the solve ends
template <class Pricer>
FSLA_CARRY_FN CarrySolve carry_solve(const CarryCell& c, const CarryCard& r, const CarryForm& f,
                                     const CarryCodes& codes, const Pricer& price, const int* box) {
  CarrySolver s;
  carry_solver_begin(&s, c, r, f, codes, price, box);
  for (int pair = 0; pair < 3 && !s.done; ++pair) {
    carry_solver_grow<kCarryRead>(&s, c, codes, price);
    if (!s.done) carry_solver_grow<kCarryFold>(&s, c, codes, price);
  }
  return carry_solver_end(s, c, codes, price);
}

//: THE CARVE: every box of the search solved, the least binding cycles taken, the first in code order on a tie; the boxes, the most grows a box took and the
//: most nodes a grow's lattice held
template <class Pricer>
FSLA_CARRY_FN CarrySolve carry_search(const CarryCell& c, const CarryCard& r, const CarryForm& f,
                                      const Pricer& price, int* boxes, int* most_grows,
                                      int* most_nodes) {
  const CarryCodes codes = carry_codes_of(c);
  CarrySolve best{};
  best.cycles = -1;
  int seen = 0, most = 0, nodes = 0;
  for (int code = 0; code < codes.count; ++code) {
    int box[kCarryMaxLevels];
    if (!carry_box_at(c, codes, code, box)) continue;
    ++seen;
    const CarrySolve s = carry_solve(c, r, f, codes, price, box);
    most = s.grows > most ? s.grows : most;
    nodes = s.nodes > nodes ? s.nodes : nodes;
    if (best.cycles < 0 || s.cycles < best.cycles) best = s;
  }
  if (boxes != nullptr) *boxes = seen;
  if (most_grows != nullptr) *most_grows = most;
  if (most_nodes != nullptr) *most_nodes = nodes;
  return best;
}

//: A TABLE ITEM, a side's code: its tile, whether it is priced (within the side's cap), its key's code and its share (the key's, from the side's factor table)
struct CarryItem {
  int t[kCarryMaxLevels];
  bool priced;
  int key;
  double p;
};

FSLA_CARRY_FN inline CarryItem carry_item(const CarryCell& c, const CarryForm& f,
                                          const CarryCodes& codes, const double* factors, int side,
                                          int code) {
  CarryItem it{};
  carry_shape_of(codes, code, it.t);
  it.priced = carry_product(it.t, c.levels) <= carry_side_cap(c, f, side);
  double p[kCarryMaxLevels];
  int key[kCarryMaxLevels];
  carry_side_p(c, side, p);
  carry_key_tile(p, it.t, c.levels, key);
  it.key = carry_code_of(codes, key);
  it.p = carry_p_key(factors, key, c.levels);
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
FSLA_CARRY_FN inline CarryWork carry_entry(const CarryCell& c, const CarryCard& r,
                                           const CarryForm& f, int side, const int* t, double P,
                                           double E) {
  return side == kCarryFold ? carry_fold_at(c, r, f, t, P, E) : carry_read_at(c, r, t, P, E);
}

//: THE CALL'S FLOOR with its wave tail -- see docs/specs/kernels/carry-carve.md
struct CarryFloor {
  double us;
  int row;
  double rows[kCarryStreams + 1];
  std::int64_t ctas;
  std::int64_t waves;
  std::int64_t windows;
};

//: THE CALL'S HBM BYTES: each write head's values (`head_dv` bf16 channels a token) and its write side's bytes and scales a level, and its read heads'
//: bytes and scales, read once
FSLA_CARRY_FN inline double carry_hbm_read_bytes(const CarryCell& c, int head_dv,
                                                 std::int64_t write_heads) {
  double widths = 0;
  for (int l = 0; l < c.levels; ++l) widths += c.width[l];
  const double T = static_cast<double>(c.tokens), rows = widths + 4 * c.levels;
  return static_cast<double>(write_heads) * (T * (2 * head_dv + rows) + c.heads * T * rows);
}

//: FIXED by the page's writes and reads: a DRAM sector's bytes, the grain a page's bytes move in
inline constexpr std::uint32_t kCarryStateSector = 32;

//: A PAGE'S BYTES the box moves each way, at the state's stored width `dv` (`head_dv` to the 32-channel group): the 32-byte sectors its sixteen
//: leaves' reads at entry and stores at exit cover (carry_state.cuh `load_from`, `store_from`: a leaf's hi line, its lo line, its tail's exponents and
//: mass), by the page's one accessor (state_page.cuh `Geometry`); a box loads and stores every leaf it holds and the boxes tile a write head's leaves,
//: so every page's sectors move once each way
FSLA_CARRY_FN inline double carry_state_page_bytes(int head_dv) {
  const state_page::Geometry g{static_cast<std::uint32_t>((head_dv + 31) / 32 * 32)};
  constexpr std::uint32_t kMost = (48u * 128u + 128u) / kCarryStateSector;
  bool covered[kMost] = {};
  //: the sectors of the page's offsets `[first, end)` marked covered
  const auto cover = [&](std::uint32_t first, std::uint32_t end) {
    for (std::uint32_t s = first / kCarryStateSector; s <= (end - 1) / kCarryStateSector; ++s)
      covered[s] = true;
  };
  for (std::uint32_t r = 0; r < state_page::kLeaves; ++r) {
    cover(g.hi(r), g.hi(r) + 2 * g.dv);
    cover(g.lo(r), g.lo(r) + g.dv);
    cover(g.tail(r) + state_page::kExpAt,
          g.tail(r) + state_page::kExpAt + g.dv / state_page::kChannelGroup);
    cover(g.tail(r) + state_page::kMassAt, g.tail(r) + state_page::kMassAt + 4);
  }
  double bytes = 0;
  for (std::uint32_t s = 0; s < kMost; ++s) bytes += covered[s] ? kCarryStateSector : 0;
  return bytes;
}

//: the 32-byte sectors a page's offsets `[first, end)` span
FSLA_CARRY_FN inline double carry_state_sectors(std::uint32_t first, std::uint32_t end) {
  return static_cast<double>((end - 1) / kCarryStateSector - first / kCarryStateSector + 1);
}

//: A LEAF'S STORES' SECTORS at exit, at the share `share` of the stored width (`store_from`): a warp's store instruction holds a row's four threads' two
//: channels each, so a row's hi words (16 bytes) and lo bytes (8 bytes) an 8-channel column `j`, a 32-channel group's exponent byte, and the mass, each
//: instruction's sectors at the leaf's offsets in its page (state_page.cuh `Geometry`): the bytes the L2 takes from the SM, a sector a store a row
FSLA_CARRY_FN inline double carry_state_store_sectors(int share, int head_dv) {
  const state_page::Geometry g{static_cast<std::uint32_t>((head_dv + 31) / 32 * 32)};
  double sectors = 0;
  for (std::uint32_t r = 0; r < state_page::kLeaves; ++r) {
    for (std::uint32_t c = 0; c < static_cast<std::uint32_t>(share); c += 8) {
      sectors += carry_state_sectors(g.hi(r) + 2 * c, g.hi(r) + 2 * c + 16)
                 + carry_state_sectors(g.lo(r) + c, g.lo(r) + c + 8);
    }
    for (std::uint32_t c = 0; c < static_cast<std::uint32_t>(share); c += state_page::kChannelGroup)
      sectors +=
          carry_state_sectors(g.tail(r) + state_page::kExpAt + c / state_page::kChannelGroup,
                              g.tail(r) + state_page::kExpAt + c / state_page::kChannelGroup + 1);
    sectors +=
        carry_state_sectors(g.tail(r) + state_page::kMassAt, g.tail(r) + state_page::kMassAt + 4);
  }
  return sectors / state_page::kLeaves;
}

//: THE CALL'S STATE BYTES each way: a stateful call's write heads' pages read at entry and written at exit (`carry_state_page_bytes` a page, a page
//: 16 leaves), none where the call carries no state (a stateless form compiles no state I/O, docs/specs/state/format.md)
FSLA_CARRY_FN inline double carry_state_bytes(const CarryCell& c, int head_dv,
                                              std::int64_t write_heads, bool state) {
  const double pages =
      static_cast<double>((carry_leaves(c) + state_page::kLeaves - 1) / state_page::kLeaves);
  return static_cast<double>(state) * static_cast<double>(write_heads) * pages
         * carry_state_page_bytes(head_dv);
}

//: THE BYTES THE STATE'S STORES HAND THE L2 a stateful call: every leaf's stores' sectors at exit (`carry_state_store_sectors`), each channel slice its own
FSLA_CARRY_FN inline double carry_state_store_bytes(const CarryCell& c, int head_dv,
                                                    std::int64_t write_heads, bool state) {
  const std::int64_t slices = (head_dv + c.dv - 1) / c.dv;
  return static_cast<double>(state) * static_cast<double>(write_heads * slices)
         * static_cast<double>(carry_leaves(c)) * carry_state_store_sectors(c.dv, head_dv)
         * kCarryStateSector;
}

//: THE CALL'S FLOOR in microseconds, on the host: the SMs' side, a CTA's cycles on each of its SM's own streams over the call's windows and waves (the wave
//: tail: every wave takes a CTA's time); the L2 streams, whose rows are the device's, over every CTA and window at once; HBM's bytes priced by warpline
//: on the call's SMs: the operands' and a stateful call's state read, the state written
FSLA_CARRY_FN inline CarryFloor carry_call_floor(const CarryCell& c, const CarryCard& r,
                                                 const CarryWork& total, int head_dv,
                                                 std::int64_t write_heads, bool state) {
  CarryFloor out{};
  out.windows = (c.tokens + r.window - 1) / r.window;
  const std::int64_t slices = (head_dv + c.dv - 1) / c.dv;
  out.ctas = carry_leaves(c) / carry_box_leaves(c) * slices * write_heads;
  out.waves = (out.ctas + r.sms - 1) / r.sms;
  for (int s = 0; s < kCarryStreams; ++s) {
    const bool device = s == kCarryL2Shared;
    const double times = device ? static_cast<double>(out.ctas * out.windows) / r.sms
                                : static_cast<double>(out.windows * out.waves);
    out.rows[s] = total.cost[s] * times / r.clock_ghz / 1e3;
  }
  const double state_bytes = carry_state_bytes(c, head_dv, write_heads, state);
  const pricing::Usage hbm[2] = {
      {pricing::kUseHbmRead, nullptr, nullptr, nullptr, 0, pricing::any_situation(),
       carry_hbm_read_bytes(c, head_dv, write_heads) + state_bytes},
      {pricing::kUseHbmWrite, nullptr, nullptr, nullptr, 0, pricing::any_situation(), state_bytes}};
  out.rows[kCarryStreams] =
      pricing::price(card::facts.view(), hbm, 2, r.sms, r.sms, r.clock_ghz).ns / 1e3;
  out.row = 0;
  for (int i = 1; i < kCarryStreams + 1; ++i)
    out.row = out.rows[i] > out.rows[out.row] ? i : out.row;
  out.us = out.rows[out.row];
  return out;
}

}  // namespace fsla::plan
