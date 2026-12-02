// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// THE CARRY'S PLAN (docs/specs/kernels/planning-launch.md): the record and the range words the planning launch writes and the carry reads, and their place.
#pragma once

#include <cstdint>

#include "plan/carry_work.h"

namespace fsla::plan {

//: FIXED by the call's order: a call has a read side and a write side, the read side first (a range region's slot `side * 4 + level`)
inline constexpr int kPlanSides = 2;
inline constexpr int kPlanRead = 0, kPlanWrite = 1;
inline constexpr int kPlanLevelSides = kPlanSides * kCarryMaxLevels;
//: FIXED by the declaration's bound: 1 to 8 read heads a write head; the density's and the masks' ROWS, read head `g` then the write side at `G`
inline constexpr int kPlanMaxReadHeads = 8;
inline constexpr int kPlanRows = kPlanMaxReadHeads + 1;

//: THE PLAN'S RECORD, the first bytes of the workspace -- see docs/specs/kernels/planning-launch.md
struct alignas(16) CarryPlan {
  std::int32_t box[kCarryMaxLevels];
  std::int32_t fold_box[kCarryMaxLevels];
  std::int32_t fold_tile[kCarryMaxLevels];
  std::int32_t read_tile[kCarryMaxLevels];
  double cycles;
  std::int32_t stream;
  std::int32_t levels;
  std::int32_t read_heads;
};

//: THE RECORD AS A SOLVE'S: the box, the folds' half, both tiles and the binding stream exactly, the cycles within 1e-9 (the device's reciprocals are
//: `carry_rcp`'s)
inline bool carry_plan_is(const CarryPlan& got, const CarrySolve& want) {
  const double off = got.cycles - want.cycles;
  bool ok = got.stream == want.stream && (off < 0 ? -off : off) <= 1e-9 * want.cycles;
  for (int l = 0; l < kCarryMaxLevels; ++l) {
    ok = ok && got.box[l] == want.box[l] && got.fold_box[l] == want.fold_box[l]
         && got.fold_tile[l] == want.fold_tile[l] && got.read_tile[l] == want.read_tile[l];
  }
  return ok;
}

//: FIXED by the record's readers: it is read as whole 16-byte words, and the flag words after it share no line with it
inline constexpr int kPlanRecordBytes = 128;
static_assert(sizeof(CarryPlan) <= kPlanRecordBytes && sizeof(CarryPlan) % 16 == 0,
              "the record is whole 16-byte words within its line");
//: THE FLAG WORDS, the line after the record, zero between calls -- see docs/specs/kernels/planning-launch.md
inline constexpr int kPlanReadyAt = kPlanRecordBytes, kPlanDoneAt = kPlanRecordBytes + 4;

//: THE WRITERS a call takes by default on a card of `sms` multiprocessors, from its items: the fewest items a writer the card allows beside the search's CTA
//: (`ceil(items / (sms - 1))`), and the fewest writers that hold it (`ceil(items / that)`), so the SMs no writer needs are the carry's to enter on --
//: see docs/specs/kernels/planning-launch.md
FSLA_CARRY_FN constexpr std::int64_t carry_plan_writers(int sms, std::int64_t items) {
  if (items <= 0 || sms < 2) return 0;
  const std::int64_t most = (items + sms - 2) / (sms - 1);
  return (items + most - 1) / most;
}

//: THE LAUNCH'S STAMPED PHASES, a warpline site each (docs/specs/measurement/stamps.md): the search's in its order, then a writer's; a warp's phase begins
//: at its site's stamp and ends at its next. The names are the record's (`phase.<name>`), and each CTA's role its own (`carry_plan_role`)
enum CarryPlanSite : std::uint32_t {
  kSiteCell = 1,
  kSiteKeys,
  kSiteChunks,
  kSiteEntries,
  kSiteBoxes,
  kSiteLeast,
  kSiteStage,
  kSiteWait,
  kSiteWrite,
  kCarryPlanSites
};

inline constexpr const char* kCarryPlanSiteNames[kCarryPlanSites] = {
    "", "cell", "keys", "chunks", "entries", "boxes", "least", "stage", "wait", "write"};

//: A CTA'S ROLE in the launch's record: CTA 0 the search, every other a writer
inline const char* carry_plan_role(std::int64_t cta) { return cta == 0 ? "search" : "writers"; }

//: FIXED by the range words' readers: a region starts on a 128-byte line
inline constexpr int kPlanLine = 128;
inline constexpr int kPlanHeadBytes = 2 * kPlanLine;

//: A TILE'S RANGES on a level of `width` digits: its extent's runs of digits, a range word each
FSLA_CARRY_FN constexpr int carry_plan_ranges(int width, int extent) {
  return extent > 0 ? width / extent : 0;
}

//: THE WORKSPACE'S LAYOUT of a call: the record, then a region a masked level-side at its most ranges -- see docs/specs/kernels/planning-launch.md
struct CarryPlanLayout {
  std::int64_t region[kPlanLevelSides];
  std::int64_t words;
  std::int64_t items;
  std::int64_t bytes;
};

//: the layout of `levels` levels of `width_bits`, each side's masked levels (a bit a level) and batch-heads, `tokens` tokens a head, a window of `window` tokens
FSLA_CARRY_FN constexpr CarryPlanLayout carry_plan_layout(int levels, const int* width_bits,
                                                          const int* masked,
                                                          const std::int64_t* heads,
                                                          std::int64_t tokens, int window) {
  CarryPlanLayout p{};
  const std::int64_t windows = window > 0 ? (tokens + window - 1) / window : 0;
  p.words = windows * (window / 32);
  p.bytes = kPlanHeadBytes;
  for (int s = 0; s < kPlanLevelSides; ++s) {
    const int side = s / kCarryMaxLevels, level = s % kCarryMaxLevels;
    const bool has = level < levels && (masked[side] >> level & 1) != 0;
    p.region[s] = has ? p.bytes : -1;
    const std::int64_t bytes =
        has ? heads[side] * (std::int64_t{1} << width_bits[level]) * p.words * 4 : 0;
    p.bytes += (bytes + kPlanLine - 1) / kPlanLine * kPlanLine;
    p.items += has ? heads[side] * (p.words / 32) : 0;
  }
  return p;
}

//: A RANGE WORD'S PLACE in its level-side's region, in words: a batch-head's ranges, a range's token words
FSLA_CARRY_FN constexpr std::int64_t carry_range_word(std::int64_t words, int ranges,
                                                      std::int64_t head, int range,
                                                      std::int64_t word) {
  return (head * ranges + range) * words + word;
}

//: A CALL'S DENSITIES, each side's a level, from the density's `1 + read_heads` rows (`masked` a row's masked levels, a bit each): the G read heads are
//: G x window readers head-major, so a level's read share is their densities' mean; a level past `levels` whole -- see docs/specs/kernels/planning-launch.md
struct CarryDensities {
  double read[kCarryMaxLevels];
  double write[kCarryMaxLevels];
};

FSLA_CARRY_FN inline CarryDensities carry_plan_densities(int levels, const int* masked,
                                                         const std::uint8_t* density,
                                                         int read_heads) {
  CarryDensities d{};
  FSLA_CARRY_UNROLL
  for (int l = 0; l < kCarryMaxLevels; ++l) {
    const bool in = l < levels;
    double read = 0.0;
    FSLA_CARRY_UNROLL
    for (int g = 0; g < kPlanMaxReadHeads; ++g) {
      read += in && g < read_heads ? carry_density(masked[g], l, density[g * levels + l]) : 0.0;
    }
    d.read[l] = in ? read * carry_rcp(read_heads) : 1.0;
    d.write[l] = in ? carry_density(masked[read_heads], l, density[read_heads * levels + l]) : 1.0;
  }
  return d;
}

//: THE CELL THE SEARCH READS, from the call's shape, the host's arm and its densities (`carry_plan_densities`): a level past `levels` whole -- see
//: docs/specs/kernels/planning-launch.md
FSLA_CARRY_FN inline CarryCell carry_plan_cell(int levels, const int* width_bits, int inner,
                                               const CarryDensities& d, int read_heads,
                                               std::int64_t tokens, int dv, int budget) {
  CarryCell c{};
  c.levels = levels;
  c.inner = inner;
  FSLA_CARRY_UNROLL
  for (int l = 0; l < kCarryMaxLevels; ++l) {
    const bool in = l < levels;
    c.width[l] = in ? 1 << width_bits[l] : 1;
    c.read_p[l] = in ? d.read[l] : 1.0;
    c.write_p[l] = in ? d.write[l] : 1.0;
  }
  c.heads = read_heads;
  c.tokens = tokens;
  c.dv = dv;
  c.budget = budget;
  return c;
}

namespace plan_proof {

constexpr int kDesignBits[kCarryMaxLevels] = {8, 8, 0, 0};
constexpr int kDesignMasked[kPlanSides] = {0b10, 0b01};
constexpr std::int64_t kDesignHeads[kPlanSides] = {1, 1};
constexpr CarryPlanLayout kDesign =
    carry_plan_layout(2, kDesignBits, kDesignMasked, kDesignHeads, 65536, 1024);
static_assert(kDesign.words == 2048 && kDesign.items == 2 * 64,
              "the design cell: 2,048 token words, 64 items a masked level-side");
static_assert(
    kDesign.region[kPlanRead * kCarryMaxLevels + 1] == kPlanHeadBytes
        && kDesign.region[kPlanWrite * kCarryMaxLevels] == kPlanHeadBytes + 256 * 2048 * 4,
    "the read side's level 1 first, then the write side's level 0, each at its most ranges");
static_assert(kDesign.region[kPlanRead * kCarryMaxLevels] == -1
                  && kDesign.region[kPlanWrite * kCarryMaxLevels + 1] == -1,
              "a level-side with no mask has no region");
static_assert(carry_plan_ranges(256, 4) == 64 && carry_range_word(2048, 64, 0, 1, 3) == 2048 + 3,
              "a tile of 4 digits on a level of 256 is 64 ranges, a range's words contiguous");

}  // namespace plan_proof

}  // namespace fsla::plan
