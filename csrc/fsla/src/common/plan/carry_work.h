// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// THE CARRY'S WORK FUNCTION AND ITS CARVE (docs/internals/common/plan/carry_work.md): a side's execution tile priced by stream on the card's rates, the tile rule, the box
// search over every budget-filling shape, the call's floor with its wave tail. One text for the host and the device; the desk model it reproduces is measure/floors/carry_model.
#pragma once

#include <math.h>

#include <cstdint>

#if defined(__CUDACC__)
#define FSLA_CARRY_FN __host__ __device__
#else
#define FSLA_CARRY_FN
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
                    1024,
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
//: `tokens` tokens, the CTA's channel share `dv` and its leaf budget `budget`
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

struct CarryForm {
  CarrySupply supply;
  CarryMapping mapping;
  int mask_form;
  int fold_cap;
};

//: THE RULED FORM: the light supply's staged layout, the square mapping, the range words, a fold tile within a fold warpgroup's half of the budget
FSLA_CARRY_FN constexpr CarryForm carry_ruled_form(int budget) {
  return CarryForm{CarrySupply::kRefined, CarryMapping::kSquare, 2, budget / 2};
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
  for (int s = 0; s < kCarryStreams; ++s) out.cost[s] = a.cost[s] + b.cost[s];
  out.steps = a.steps + b.steps;
  out.lists = a.lists + b.lists;
  out.list_tokens = a.list_tokens + b.list_tokens;
  out.adds_lines = a.adds_lines + b.adds_lines;
  out.supply_issue = a.supply_issue + b.supply_issue;
  return out;
}

FSLA_CARRY_FN inline std::int64_t carry_leaves(const CarryCell& c) {
  std::int64_t n = 1;
  for (int l = 0; l < c.levels; ++l) n *= c.width[l];
  return n;
}

FSLA_CARRY_FN inline std::int64_t carry_box_leaves(const CarryCell& c) {
  const std::int64_t n = carry_leaves(c);
  return n < c.budget ? n : c.budget;
}

FSLA_CARRY_FN inline std::int64_t carry_product(const int* t, int levels) {
  std::int64_t n = 1;
  for (int l = 0; l < levels; ++l) n *= t[l];
  return n;
}

//: the share of a window's tokens live on a tile: live on one of its digits on every level, the digits independent within a level
FSLA_CARRY_FN inline double carry_p_tile(const double* p, const int* t, int levels) {
  double out = 1.0;
  for (int l = 0; l < levels; ++l) out *= 1.0 - pow(1.0 - p[l], static_cast<double>(t[l]));
  return out;
}

//: the terms `lo .. hi` of a Binomial(n, p)'s sum: twelve deviations a side
FSLA_CARRY_FN inline void carry_e_ceil_span(std::int64_t n, double p, std::int64_t* lo,
                                            std::int64_t* hi) {
  const double mean = n * p, sd = sqrt(n * p * (1 - p));
  const auto low = static_cast<std::int64_t>(mean - 12 * sd - 2);
  const auto high = static_cast<std::int64_t>(mean + 12 * sd + 3);
  *lo = low > 0 ? low : 0;
  *hi = high < n ? high : n;
}

//: E[ceil(X / k)], X ~ Binomial(n, p): the probability at `lo` from the log-gammas, each next by its ratio
FSLA_CARRY_FN inline double carry_e_ceil(std::int64_t n, double p, int k) {
  if (p >= 1.0) return ceil(static_cast<double>(n) / k);
  if (p <= 0.0) return 0.0;
  std::int64_t lo = 0, hi = 0;
  carry_e_ceil_span(n, p, &lo, &hi);
  const double lq = log1p(-p), ratio = p / (1.0 - p);
  double prob = exp(lgamma(n + 1.0) - lgamma(lo + 1.0) - lgamma(static_cast<double>(n - lo) + 1.0)
                    + lo * log(p) + (n - lo) * lq);
  double sum = 0.0;
  for (std::int64_t x = lo; x <= hi; ++x) {
    sum += static_cast<double>((x + k - 1) / k) * prob;
    prob *= static_cast<double>(n - x) / static_cast<double>(x + 1) * ratio;
  }
  return sum;
}

FSLA_CARRY_FN inline double carry_sectors(const int* t, int levels) {
  double out = 0;
  for (int l = 0; l < levels; ++l) out += (t[l] + 31) / 32;
  return out + 1;
}

FSLA_CARRY_FN inline double carry_chunks(const int* t, int levels) {
  double out = 0;
  for (int l = 0; l < levels; ++l) out += (t[l] + 15) / 16;
  return out + 1;
}

//: the share of a 128-byte line's `m` tokens a listed token's line is not shared with
FSLA_CARRY_FN inline double carry_line_share(double p, int m) {
  return p <= 0 || m <= 1 ? 1.0 : (1.0 - pow(1.0 - p, static_cast<double>(m))) / (m * p);
}

FSLA_CARRY_FN inline double carry_row_lines(const int* t, int levels, double p) {
  double out = 0;
  for (int l = 0; l < levels; ++l) {
    out += t[l] >= 128 ? t[l] / 128.0 : carry_line_share(p, 128 / t[l]);
  }
  return out + carry_line_share(p, 8);
}

FSLA_CARRY_FN inline double carry_value_ops(int levels) { return 2.5 + 0.2 * (levels - 1); }

inline constexpr double kCarryDenOps = 2.0;
inline constexpr double kCarryF16Kmax = 150;

//: a fold warp's 16 rows of a tile, an extent a level: along the inner level (line), or as square as the tile allows
FSLA_CARRY_FN inline void carry_piece(const int* t, int levels, CarryMapping mapping, int* piece) {
  for (int l = 0; l < kCarryMaxLevels; ++l) piece[l] = 1;
  const std::int64_t tile = carry_product(t, levels);
  const int rows = tile < 16 ? static_cast<int>(tile) : 16;
  if (mapping == CarryMapping::kLine) {
    int left = rows;
    for (int l = levels - 1; l >= 0; --l) {
      const int take = t[l] < left ? t[l] : left;
      piece[l] = take;
      left /= take;
    }
    return;
  }
  while (carry_product(piece, levels) < rows) {
    int pick = -1;
    for (int l = levels - 1; l >= 0; --l) {
      if (piece[l] * 2 <= t[l] && (pick < 0 || piece[l] < piece[pick])) pick = l;
    }
    piece[pick] *= 2;
  }
}

//: the refined fold's instructions a value: the expansion's (a thread's two rows' prefixes, digits, FFMA and F2FP) and the den's
FSLA_CARRY_FN inline double carry_fold_ops(const int* t, int levels, CarryMapping mapping) {
  if (levels == 1) return 2.5 + kCarryDenOps;
  int piece[kCarryMaxLevels];
  carry_piece(t, levels, mapping, piece);
  const bool share = piece[levels - 1] >= 16;
  const double prefixes = share ? 1 : 2, inner = share ? 2 : 1;
  return (prefixes * (3 + 2 * (levels - 2)) + inner + 2 + 1) / 2 + kCarryDenOps;
}

FSLA_CARRY_FN inline CarryWork carry_zero() { return CarryWork{}; }

FSLA_CARRY_FN inline double carry_b_read(const CarryCell& c, const CarryRates& r) {
  return 16.0 * c.dv * 2 / r.smem_bytes_a_cycle;
}

FSLA_CARRY_FN inline double carry_step(const CarryCell& c, const CarryRates& r) {
  return r.step_cycles[carry_step_index(c.dv)];
}

FSLA_CARRY_FN inline double carry_extent_sum(const int* t, int levels) {
  double out = 0;
  for (int l = 0; l < levels; ++l) out += t[l];
  return out;
}

//: THE FOLD over the box in tiles of `t`, a (CTA, window) -- see docs/internals/common/plan/carry_work.md#fold
FSLA_CARRY_FN inline CarryWork carry_fold(const CarryCell& c, const CarryRates& r,
                                          const CarryForm& f, const int* t) {
  CarryWork w = carry_zero();
  const int D = c.levels;
  const std::int64_t tile = carry_product(t, D);
  const double L = static_cast<double>(tile);
  const double tiles = static_cast<double>(carry_box_leaves(c) / tile);
  const double P = carry_p_tile(c.write_p, t, D);
  const double En = r.window * P;
  const double Ec = carry_e_ceil(r.window, P, 16);
  const double mb = tile / 64 > 1 ? static_cast<double>(tile / 64) : 1;
  const double steps = tiles * mb * Ec;
  w.steps = steps;
  w.cost[kCarryTensor] = steps * carry_step(c, r);
  w.lists = tiles;
  w.list_tokens = tiles * En;

  const double b_read = carry_b_read(c, r), land = r.land_a_line;
  if (f.supply == CarrySupply::kRefined) {
    const double line = 2.0 * c.dv, chunks = carry_chunks(t, D);
    w.cost[kCarrySmem] += steps * b_read + tiles * En * line / 128 * land
                          + tiles * En * 16 * chunks / 128 * land + tiles * En * (D + 1)
                          + tiles * D * r.ldg_sector * 4;
    const double supply = tiles * En * (line / 16 + 2 * line / 16) / 32
                          + tiles * En * chunks * 3 / 32 + tiles * (16 + 2 * D) + steps / mb
                          + tiles * En * 2 / 32;
    w.supply_issue = supply;
    w.cost[kCarryIssue] += tiles * En * L * carry_fold_ops(t, D, f.mapping) / 32
                           + tiles * En * (D + 1) + steps * 3 * 4 + Ec * tiles * 4 * 2 + supply;
    w.cost[kCarryL2] += tiles * En * (line + 32 * carry_sectors(t, D)) + tiles * D * 128;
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
  const int words = f.mask_form == 2 ? D : 1;
  w.cost[kCarrySmem] += tiles * words * r.ldg_sector * 4;
  const double supply =
      tiles * En * 0.5 + tiles * (20 + 2 * words) + tiles * En * 2 / 32 + supply_copy;
  w.supply_issue = supply;
  w.cost[kCarryIssue] +=
      tiles * En * L * (carry_value_ops(D) + kCarryDenOps) / 32 + loads + steps * 3 * 4 + supply;
  w.cost[kCarryL2] += tiles * En * (128 + 32 * carry_sectors(t, D)) + tiles * words * 128;
  return w;
}

//: THE READOUT over the box in tiles of `t`, the read heads' readers together on M -- see docs/internals/common/plan/carry_work.md#read
FSLA_CARRY_FN inline CarryWork carry_read(const CarryCell& c, const CarryRates& r,
                                          const CarryForm& f, const int* t) {
  CarryWork w = carry_zero();
  const int D = c.levels, G = c.heads;
  const std::int64_t tile = carry_product(t, D);
  const double L = static_cast<double>(tile);
  const double tiles = static_cast<double>(carry_box_leaves(c) / tile);
  const double P = carry_p_tile(c.read_p, t, D);
  const std::int64_t n = static_cast<std::int64_t>(G) * r.window;
  const double ER = n * P;
  const double Em = carry_e_ceil(n, P, 64);
  const double ks = tile / 16 > 1 ? static_cast<double>(tile / 16) : 1;
  const double steps = tiles * Em * ks;
  w.steps = steps;
  w.cost[kCarryTensor] = steps * carry_step(c, r);
  w.kmax = static_cast<double>(carry_leaves(c)) / L;
  w.f16 = w.kmax <= kCarryF16Kmax;
  const double line = w.f16 ? c.dv * 2 + 4 : c.dv * 4 + 4;
  w.cost[kCarryDrain] = tiles * ER * line * r.drain_a_byte;
  w.adds_lines = tiles * ER;
  w.lists = tiles * G;
  w.list_tokens = tiles * ER;

  const double b_read = carry_b_read(c, r), land = r.land_a_line;
  if (f.supply == CarrySupply::kRefined) {
    const double chunks = carry_chunks(t, D), staged = tiles * ER * ks * 1.5 / 8;
    w.cost[kCarrySmem] += steps * b_read + tiles * ER * 16 * chunks / 128 * land + staged * 2
                          + tiles * G * D * r.ldg_sector * 4 + tiles * ER * 2 / 128;
    const double supply =
        tiles * ER * chunks * 3 / 32 + tiles * G * (16 + 2 * D) + tiles * ER * 3 / 32 + tiles * Em;
    w.supply_issue = supply;
    w.cost[kCarryIssue] += tiles * ER * L * carry_value_ops(D) / 32 + staged + steps * 3 * 4
                           + tiles * ER * (line / 8 / 32 + 1.0 / 16) + supply;
    w.cost[kCarryL2] += tiles * ER * (32 * carry_sectors(t, D) + line) + tiles * G * D * 128;
    return w;
  }

  const int words = f.mask_form == 2 ? D : 1;
  const bool staged = f.supply == CarrySupply::kStaged;
  w.cost[kCarrySmem] += steps * b_read;
  if (staged) {
    w.cost[kCarrySmem] +=
        tiles * ER * ((carry_extent_sum(t, D) + 4 * (D + 1)) / 128 * land + (D + 1) / 4.0);
    w.supply_issue =
        tiles * ER * ((D + 1) / 32.0 + 0.25) + tiles * G * (20 + 2 * words) + tiles * ER * 2 / 32;
  } else {
    w.cost[kCarrySmem] += tiles * ER * carry_row_lines(t, D, P) * r.ldg_line;
    w.supply_issue = tiles * G * (20 + 2 * words) + tiles * ER * 2 / 32;
  }
  w.cost[kCarrySmem] += tiles * G * words * r.ldg_sector * 4;
  w.cost[kCarryIssue] += tiles * ER * L * carry_value_ops(D) / 32 + tiles * ER * (D + 1) / 8
                         + steps * 3 * 4 + tiles * ER * (1 + 1.0 / 16)
                         + tiles * G * (20 + 2 * words) + tiles * ER * 2 / 32;
  if (staged) w.cost[kCarryIssue] += tiles * ER * ((D + 1) / 32.0 + 0.25);
  w.cost[kCarryL2] +=
      tiles * ER * 32 * carry_sectors(t, D) + tiles * G * words * 128 + tiles * ER * line;
  return w;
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
  for (int i = 0; i < kCarryL2Rows; ++i) row = footprint >= r.l2_footprint[i] ? i : row;
  return row;
}

FSLA_CARRY_FN inline double carry_l2_rate(const CarryCell& c, const CarryRates& r) {
  return r.l2_rate[carry_l2_row(c, r)];
}

//: THE BINDING STREAM of a (CTA, window)'s work and its cycles: the largest, the first in `CarryStream`'s order on a tie
FSLA_CARRY_FN inline double carry_binding(const CarryWork& w, const CarryRates& r, double l2_rate,
                                          int* stream) {
  double best = w.cost[kCarryTensor];
  int at = kCarryTensor;
  for (int s = kCarrySmem; s < kCarryStreams; ++s) {
    const double v = s == kCarryIssue ? w.cost[s] / r.issue
                     : s == kCarryL2  ? w.cost[s] / l2_rate
                                      : w.cost[s];
    if (v > best) best = v, at = s;
  }
  if (stream != nullptr) *stream = at;
  return best;
}

enum CarrySide : int { kCarryFold = 0, kCarryRead = 1 };

//: A SIDE'S DENSITY ORDER: densest first, a tie the higher level first
FSLA_CARRY_FN inline void carry_density_order(const double* p, int levels, int* order) {
  for (int i = 0; i < levels; ++i) {
    int place = 0;
    for (int m = 0; m < levels; ++m) place += p[m] > p[i] || (p[m] == p[i] && m > i) ? 1 : 0;
    order[place] = i;
  }
}

//: THE PRICER a search reads a tile's work from: the work function itself
struct CarryDirect {
  const CarryCell* cell;
  const CarryRates* rates;
  const CarryForm* form;

  FSLA_CARRY_FN CarryWork operator()(int side, const int* t) const {
    return side == kCarryFold ? carry_fold(*cell, *rates, *form, t)
                              : carry_read(*cell, *rates, *form, t);
  }
};

//: THE TILE RULE: a side's tile in its box, free up to the step's granularity, then doubled along the first level in the side's density order whose doubling lowers the
//: CTA's binding total -- see docs/internals/common/plan/carry_work.md#tile-rule
template <class Pricer>
FSLA_CARRY_FN void carry_grow(const CarryCell& c, const CarryRates& r, const CarryForm& f,
                              const Pricer& price, int side, const int* box, const CarryWork& other,
                              double l2_rate, int* t) {
  const int D = c.levels;
  const double* p = side == kCarryFold ? c.write_p : c.read_p;
  const std::int64_t cap = side == kCarryFold ? f.fold_cap : c.budget;
  int order[kCarryMaxLevels] = {};
  carry_density_order(p, D, order);
  for (int l = 0; l < kCarryMaxLevels; ++l) t[l] = 1;
  const auto room = [&](int l) { return t[l] * 2 <= box[l] && carry_product(t, D) * 2 <= cap; };
  const auto free = [&]() {
    const std::int64_t tile = carry_product(t, D);
    if (side == kCarryFold) return tile < 64;
    if (tile < 16) return true;
    int d[kCarryMaxLevels];
    for (int l = 0; l < kCarryMaxLevels; ++l) d[l] = t[l];
    for (int i = 0; i < D; ++i) {
      const int l = order[i];
      if (d[l] * 2 <= box[l]) {
        d[l] *= 2;
        return static_cast<double>(c.heads) * r.window * carry_p_tile(p, d, D) <= 64;
      }
    }
    return false;
  };
  for (bool changed = true; changed && free();) {
    changed = false;
    for (int i = 0; i < D && !changed; ++i) {
      if (room(order[i])) t[order[i]] *= 2, changed = true;
    }
  }
  for (bool took = true; took;) {
    took = false;
    const double now = carry_binding(carry_add(price(side, t), other), r, l2_rate, nullptr);
    for (int i = 0; i < D && !took; ++i) {
      const int l = order[i];
      if (!room(l)) continue;
      t[l] *= 2;
      took = carry_binding(carry_add(price(side, t), other), r, l2_rate, nullptr) < now;
      if (!took) t[l] /= 2;
    }
  }
}

//: A BOX SOLVED: its folds' half, each side's tile, their work and the binding stream's cycles a (CTA, window)
struct CarrySolve {
  int box[kCarryMaxLevels];
  int fold_box[kCarryMaxLevels];
  int fold_tile[kCarryMaxLevels];
  int read_tile[kCarryMaxLevels];
  CarryWork fold, read, publish, total;
  int stream;
  double cycles;
};

//: THE FOLDS' HALF of a box: along its first write-sparse level of two digits or more, else its first level of two
FSLA_CARRY_FN inline void carry_fold_box(const CarryCell& c, const int* box, int* half) {
  int at = -1;
  for (int l = c.levels - 1; l >= 0; --l) at = box[l] >= 2 ? l : at;
  for (int l = c.levels - 1; l >= 0; --l) at = box[l] >= 2 && c.write_p[l] < 1.0 ? l : at;
  for (int l = 0; l < kCarryMaxLevels; ++l) half[l] = l < c.levels ? box[l] / (l == at ? 2 : 1) : 1;
}

//: BOTH SIDES' TILES in a box, each grown against the other's work, the readout first, two rounds after the first
template <class Pricer>
FSLA_CARRY_FN CarrySolve carry_solve(const CarryCell& c, const CarryRates& r, const CarryForm& f,
                                     const Pricer& price, const int* box) {
  CarrySolve s{};
  for (int l = 0; l < kCarryMaxLevels; ++l) s.box[l] = l < c.levels ? box[l] : 1;
  carry_fold_box(c, s.box, s.fold_box);
  const double l2_rate = carry_l2_rate(c, r);
  s.publish = carry_publish(c, r);
  carry_grow(c, r, f, price, kCarryRead, s.box, s.publish, l2_rate, s.read_tile);
  carry_grow(c, r, f, price, kCarryFold, s.fold_box,
             carry_add(s.publish, price(kCarryRead, s.read_tile)), l2_rate, s.fold_tile);
  for (int round = 0; round < 2; ++round) {
    carry_grow(c, r, f, price, kCarryRead, s.box,
               carry_add(s.publish, price(kCarryFold, s.fold_tile)), l2_rate, s.read_tile);
    carry_grow(c, r, f, price, kCarryFold, s.fold_box,
               carry_add(s.publish, price(kCarryRead, s.read_tile)), l2_rate, s.fold_tile);
  }
  s.fold = price(kCarryFold, s.fold_tile);
  s.read = price(kCarryRead, s.read_tile);
  s.total = carry_add(carry_add(s.fold, s.read), s.publish);
  s.cycles = carry_binding(s.total, r, l2_rate, &s.stream);
  return s;
}

FSLA_CARRY_FN inline int carry_width_bits(int width) {
  int bits = 0;
  while (bits < kCarryMaxWidthBits && (1 << bits) < width) ++bits;
  return bits;
}

//: THE CODES of a cell's shapes, a box's or a tile's: an extent's bits a level, level 0 the most significant, radix its width's bits and one
FSLA_CARRY_FN inline int carry_codes(const CarryCell& c) {
  int n = 1;
  for (int l = 0; l < c.levels; ++l) n *= carry_width_bits(c.width[l]) + 1;
  return n;
}

FSLA_CARRY_FN inline void carry_shape_of(const CarryCell& c, int code, int* t) {
  for (int l = kCarryMaxLevels - 1; l >= 0; --l) {
    const int radix = l < c.levels ? carry_width_bits(c.width[l]) + 1 : 1;
    t[l] = 1 << code % radix;
    code /= radix;
  }
}

FSLA_CARRY_FN inline int carry_code_of(const CarryCell& c, const int* t) {
  int code = 0;
  for (int l = 0; l < c.levels; ++l)
    code = code * (carry_width_bits(c.width[l]) + 1) + carry_width_bits(t[l]);
  return code;
}

//: A BOX OF THE SEARCH: its extents fill the box's leaves, and the storage-innermost level holds 16 digits or its whole width
FSLA_CARRY_FN inline bool carry_box_at(const CarryCell& c, int code, int* box) {
  carry_shape_of(c, code, box);
  const int least = c.width[c.inner] < 16 ? c.width[c.inner] : 16;
  return carry_product(box, c.levels) == carry_box_leaves(c) && box[c.inner] >= least;
}

//: THE CARVE: every box of the search solved, the least binding cycles taken, the first in code order on a tie
template <class Pricer>
FSLA_CARRY_FN CarrySolve carry_search(const CarryCell& c, const CarryRates& r, const CarryForm& f,
                                      const Pricer& price, int* boxes) {
  CarrySolve best{};
  best.cycles = -1;
  int seen = 0;
  for (int code = 0; code < carry_codes(c); ++code) {
    int box[kCarryMaxLevels];
    if (!carry_box_at(c, code, box)) continue;
    ++seen;
    const CarrySolve s = carry_solve(c, r, f, price, box);
    if (best.cycles < 0 || s.cycles < best.cycles) best = s;
  }
  if (boxes != nullptr) *boxes = seen;
  return best;
}

//: A TILE TABLE's entry: a side's tile's streams, the binding's whole input
struct CarryPrice {
  double cost[kCarryStreams];
};

//: A TABLE ENTRY of a side: the tile of `code` priced, false where no grow reaches it (an extent past its level, or past the side's cap)
FSLA_CARRY_FN inline bool carry_price_entry(const CarryCell& c, const CarryRates& r,
                                            const CarryForm& f, int side, int code,
                                            CarryPrice* out) {
  int t[kCarryMaxLevels];
  carry_shape_of(c, code, t);
  const std::int64_t cap = side == kCarryFold ? f.fold_cap : c.budget;
  if (carry_product(t, c.levels) > cap) return false;
  const CarryWork w = side == kCarryFold ? carry_fold(c, r, f, t) : carry_read(c, r, f, t);
  for (int s = 0; s < kCarryStreams; ++s) out->cost[s] = w.cost[s];
  return true;
}

//: THE PRICER of a device search: the tables a call's threads fill, read by code
struct CarryTable {
  const CarryCell* cell;
  const CarryPrice* fold;
  const CarryPrice* read;

  FSLA_CARRY_FN CarryWork operator()(int side, const int* t) const {
    CarryWork w{};
    const CarryPrice& e = (side == kCarryFold ? fold : read)[carry_code_of(*cell, t)];
    for (int s = 0; s < kCarryStreams; ++s) w.cost[s] = e.cost[s];
    return w;
  }
};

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
