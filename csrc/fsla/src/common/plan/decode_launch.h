// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// DECODE'S LAUNCH FUNCTION (docs/specs/kernels/decode.md): the arm to launch and its
// arguments, from a descriptor; the arm half is evaluable over ranges, the args half is not.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <iterator>
#include <string>

#include "plan/decode/facts.h"
#include "plan/levels.h"
#include "plan/rules.h"

namespace fsla::plan {

using DecodeDescriptor = decode::Facts;

//: one decode arm, the key of its kernel `decode_step_kernel<Build, d_v, levels, group>`
struct DecodeArm {
  int d_v;
  int levels;
  int group;

  constexpr bool operator==(const DecodeArm&) const = default;

  constexpr bool operator<(const DecodeArm& o) const {
    if (d_v != o.d_v) return d_v < o.d_v;
    if (levels != o.levels) return levels < o.levels;
    return group < o.group;
  }
};

inline constexpr int kDecodeLevelsUpto[] = {1, 2, 3, 4};
inline constexpr int kDecodeMaxLevels = kDecodeLevelsUpto[std::size(kDecodeLevelsUpto) - 1];

//: what the launch takes besides the arm: the compute capability of the build to launch, the CTA's threads, the zero
//: columns the call's value width is padded by, the device's SMs, each declared level's width (0 beyond the call's
//: `levels`) and its offset into the flattened per-level rows (the prefix sums of the widths), the state's level
//: order: `stored[k]` the declared level (0-based) the state stores at position `k` from the outermost
struct DecodeArgs {
  int cc;
  int threads;
  int pad;
  int sms;
  int widths[kDecodeMaxLevels];
  int row_offsets[kDecodeMaxLevels];
  int stored[kDecodeMaxLevels];
};

//: THE LAUNCH'S LAYOUT, a function of the call's facts: the `leaves` and `atoms` a write head's state holds and the
//: digits of every level together, `total_rows` -- see docs/specs/kernels/decode.md
struct DecodeLayout {
  std::int64_t leaves;
  std::int64_t atoms;
  int total_rows;
};

struct DecodeLaunch {
  DecodeArm arm;
  DecodeArgs args;
  DecodeLayout layout;
};

//: THE MEASUREMENT-ONLY SWITCH (`--//:decode_eight_warps`, refused by the gate): every arm at 8 warps (decode.md#the-launch)
#ifndef FSLA_DECODE_EIGHT_WARPS
#define FSLA_DECODE_EIGHT_WARPS 0
#endif

//: THE WALK'S REGISTERS A THREAD, FIXED by the owner's ruling, not by a card: 128 up to G = 4, the most a thread
//: holds at G = 8 -- see docs/specs/kernels/decode.md#the-launch
inline constexpr int kDecodeRegsPerThread = 128;
//: FIXED by the ISA: the most registers a thread holds
inline constexpr int kDecodeWideRegsPerThread = 255;
//: FIXED by the ruling: the group from which an arm runs at the most
inline constexpr int kDecodeWideGroup = 8;

constexpr int decode_regs_per_thread(int group) {
  return FSLA_DECODE_EIGHT_WARPS || group >= kDecodeWideGroup ? kDecodeWideRegsPerThread
                                                              : kDecodeRegsPerThread;
}

//: FIXED by the ISA: a thread's registers are allocated in eights, a CTA in whole warps
inline constexpr int kDecodeRegGrain = 8;
//: FIXED by the ISA: a warp's threads
inline constexpr int kDecodeWarpThreads = 32;

//: THE CTA'S THREADS: the whole warps `regs_per_sm` holds at the arm's registers, read by the args and `DecodePlan`
constexpr int decode_threads(std::int64_t regs_per_sm, int group) {
  const std::int64_t held =
      (decode_regs_per_thread(group) + kDecodeRegGrain - 1) / kDecodeRegGrain * kDecodeRegGrain;
  return static_cast<int>(regs_per_sm / held / kDecodeWarpThreads * kDecodeWarpThreads);
}

//: the value widths the decode arms are built at (the state's stored widths, d_v at the 32-channel group); a call's
//: `d_v` is served by the narrowest arm that holds it
inline constexpr int kDecodeArmWidths[] = {32, 64};

//: the read heads a write head the arms are compiled at: the carry's set (Blake, 2026-11-27) -- see docs/specs/kernels/decode.md
inline constexpr int kDecodeGroups[] = {1, 2, 4, 8};

inline constexpr std::size_t kMaxDecodeArms =
    std::size(kDecodeArmWidths) * std::size(kDecodeLevelsUpto) * std::size(kDecodeGroups);

using DecodeReach = Reach<DecodeArm, kMaxDecodeArms>;

//: the group, an exact member of `kDecodeGroups`: each a leaf of its own, any other value a hole
constexpr void decode_groups(DecodeReach& r, const DecodeDescriptor& d, int d_v, int levels,
                             std::size_t i = 0) {
  if (i == std::size(kDecodeGroups)) {
    r.hole();
    return;
  }
  const auto here = [&] { r.arm({d_v, levels, kDecodeGroups[i]}); };
  const auto next = [&] { decode_groups(r, d, d_v, levels, i + 1); };
  fork(eq(decode::Reader::group(d), kDecodeGroups[i]), here, next);
}

constexpr void decode_levels(DecodeReach& r, const DecodeDescriptor& d, int d_v) {
  const auto hole = [&] { r.hole(); };
  const auto leaf = [&](std::size_t l) { decode_groups(r, d, d_v, static_cast<int>(l) + 1); };
  ladder(decode::Reader::levels(d), 1, kDecodeLevelsUpto, 4, hole, leaf);
}

//: THE ARM HALF, a decision tree on Truth, exact over ranges (docs/specs/interface/descriptors.md)
constexpr DecodeReach decode_reach(const DecodeDescriptor& d) {
  DecodeReach r;
  const auto hole = [&] { r.hole(); };
  const auto leaf = [&](std::size_t w) { decode_levels(r, d, kDecodeArmWidths[w]); };
  const auto widths = [&] {
    ladder(decode::Reader::d_v(d), 1, kDecodeArmWidths, std::size(kDecodeArmWidths), hole, leaf);
  };
  fork(eq(decode::Reader::cc(d), kHopperCc), widths, hole);
  return r;
}

//: the arm of a point: the same walk, which over a point visits one leaf; a range, or a point no arm serves, aborts
constexpr DecodeArm decode_arm(const DecodeDescriptor& d) { return decode_reach(d).one(); }

//: exact values only: a range aborts
constexpr DecodeArgs decode_args(const DecodeDescriptor& d, const DecodeArm& arm) {
  bool exact = decode::Reader::cc(d).point() && decode::Reader::regs_per_sm(d).point()
               && decode::Reader::sm_count(d).point() && decode::Reader::d_v(d).point()
               && decode::Reader::levels(d).point();
  for (int l = 0; l < kDecodeMaxLevels; ++l) {
    exact = exact && level_width_bits(d, l).point() && level_stored_at(d, l).point();
  }
  if (!exact) std::abort();
  DecodeArgs args{static_cast<int>(decode::Reader::cc(d).lo),
                  decode_threads(decode::Reader::regs_per_sm(d).lo, arm.group),
                  arm.d_v - static_cast<int>(decode::Reader::d_v(d).lo),
                  static_cast<int>(decode::Reader::sm_count(d).lo),
                  {},
                  {},
                  {}};
  int offset = 0;
  for (int l = 0; l < arm.levels; ++l) {
    const auto bits = level_width_bits(d, l).lo;
    args.widths[l] = bits > 0 ? 1 << bits : 0;
    args.row_offsets[l] = offset;
    offset += args.widths[l];
    args.stored[l] = static_cast<int>(level_stored_at(d, l).lo) - 1;
  }
  return args;
}

//: THE LAUNCH'S LAYOUT from the arm and its arguments
constexpr DecodeLayout decode_layout(const DecodeArm& arm, const DecodeArgs& args) {
  DecodeLayout out{1, 0, 0};
  for (int l = 0; l < arm.levels; ++l) {
    out.leaves *= args.widths[l];
    out.total_rows += args.widths[l];
  }
  out.atoms = out.leaves / 16;
  return out;
}

constexpr DecodeLaunch decode_launch(const DecodeDescriptor& d) {
  const DecodeArm arm = decode_arm(d);
  const DecodeArgs args = decode_args(d, arm);
  return {arm, args, decode_layout(arm, args)};
}

//: A LEAF'S LANES at the arm's value width (a lane holds eight channels), and the leaves a warp holds at once, a lane
//: group each: the one count the step's components and its grid both read
constexpr int decode_leaf_lanes(int d_v) { return d_v / 8; }

constexpr int decode_lane_groups(int d_v) { return 32 / decode_leaf_lanes(d_v); }

//: THE STEP'S GRID AND VISITS, right before the launch: each write head of `bh_w` visited by `visits` CTAs -- the
//: wave's CTAs beyond one a head, at most a visit for every position's atoms a visit's warps hold at once (its warps
//: times the arm's lane groups, `decode_lane_groups`) of a head's `atoms` -- on one wave of the declared residency,
//: at most a CTA a visit; `forced` (a gate's CTA count, at least 1) replaces the wave, -1 leaves it -- see
//: docs/specs/kernels/decode.md
struct DecodeGrid {
  int ctas;
  int visits;
};

constexpr DecodeGrid decode_grid(const DecodeArm& arm, const DecodeArgs& args, std::int64_t bh_w,
                                 std::int64_t atoms, std::int64_t forced) {
  const std::int64_t wave = forced >= 1 ? forced : args.sms;
  const std::int64_t held =
      static_cast<std::int64_t>(args.threads / 32) * decode_lane_groups(arm.d_v);
  const std::int64_t supply = atoms / held > 1 ? atoms / held : 1;
  std::int64_t visits = wave / bh_w;
  visits = visits < 1 ? 1 : visits > supply ? supply : visits;
  const std::int64_t ctas = forced >= 1 ? forced : (wave < bh_w * visits ? wave : bh_w * visits);
  return {static_cast<int>(ctas > 1 ? ctas : 1), static_cast<int>(visits)};
}

//: whether the stored levels are a permutation of the call's levels: the one order a state may hold
constexpr bool decode_order_lawful(const DecodeLaunch& launch) {
  int seen = 0;
  for (int k = 0; k < launch.arm.levels; ++k) {
    const int level = launch.args.stored[k];
    if (level < 0 || level >= launch.arm.levels || (seen >> level) & 1) return false;
    seen |= 1 << level;
  }
  return true;
}

//: whether a launch's arguments are the descriptor's own: its device facts, the arm's padding, each level's width and
//: the state's level order
constexpr bool decode_args_reflect(const DecodeDescriptor& d, const DecodeLaunch& launch) {
  const DecodeArgs& a = launch.args;
  bool ok = a.cc == decode::Reader::cc(d).lo && a.sms == decode::Reader::sm_count(d).lo
            && a.threads == decode_threads(decode::Reader::regs_per_sm(d).lo, launch.arm.group)
            && a.pad == launch.arm.d_v - decode::Reader::d_v(d).lo && a.pad >= 0
            && launch.arm.group == decode::Reader::group(d).lo;
  for (int l = 0; l < launch.arm.levels; ++l) {
    const std::int64_t bits = level_width_bits(d, l).lo;
    ok = ok && a.widths[l] == (bits > 0 ? std::int64_t{1} << bits : 0)
         && a.stored[l] == level_stored_at(d, l).lo - 1;
  }
  return ok;
}

inline std::string decode_facts_read(const DecodeDescriptor& d) {
  auto at = [](Interval v) {
    return v.point() ? std::to_string(v.lo) : std::to_string(v.lo) + ".." + std::to_string(v.hi);
  };
  std::string out = "cc=" + at(decode::Reader::cc(d)) + " d_v=" + at(decode::Reader::d_v(d));
  out += " levels=" + at(decode::Reader::levels(d));
  out += " group=" + at(decode::Reader::group(d));
  return out;
}

}  // namespace fsla::plan
