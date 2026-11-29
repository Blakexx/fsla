// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// THE PREFILL LAUNCH FUNCTION'S HOST HALF (docs/internals/common/plan/prefill_launch.md): what the host decides of a call from its descriptor, never its densities.
#pragma once

#include <cstdint>
#include <cstdlib>

#include "plan/carry_work.h"
#include "plan/prefill/facts.h"
#include "plan/levels.h"
#include "plan/rules.h"

namespace fsla::plan {

using PrefillDescriptor = prefill::Facts;

//: THE WINDOW the device of a descriptor runs, in tokens (`window_of_cc`, docs/internals/common/plan/prefill_launch.md#window); a card with none aborts
constexpr int prefill_window(const PrefillDescriptor& d) {
  const int window = prefill::Reader::cc(d).point() ? window_of_cc(prefill::Reader::cc(d).lo) : 0;
  if (window == 0) std::abort();
  return window;
}

//: THE ARM'S CHANNEL SHARE of `d_v` channels: the widest step N with rates (64 to 8) that divides it, 0 where none -- see
//: docs/internals/common/plan/prefill_launch.md#arm
constexpr int prefill_channel_share(int d_v) {
  int share = 0;
  for (int n = 8; n <= 64; n *= 2) share = d_v % n == 0 ? n : share;
  return share;
}

//: THE LAUNCH'S HOST HALF: the leaves a batch-head, the arm, a CTA's box leaves, the CTAs a head, the innermost level, the windows -- see
//: docs/internals/common/plan/prefill_launch.md#the-launch
struct PrefillLaunch {
  int levels;
  int width_bits[kCarryMaxLevels];
  std::int64_t leaves;
  int dv;
  int slices;
  int leaf_budget;
  int cta_leaves;
  std::int64_t ctas_per_head;
  int inner;
  int window;
  std::int64_t windows;
};

//: the launch's counts of `levels` levels from their width bits at a value width of `d_v` (`inner`, `window` and `windows` left 0)
constexpr PrefillLaunch prefill_launch_of(const int* width_bits, int levels, int d_v) {
  PrefillLaunch p{};
  p.levels = levels;
  p.leaves = 1;
  for (int l = 0; l < levels; ++l) {
    p.width_bits[l] = width_bits[l];
    p.leaves <<= width_bits[l];
  }
  p.dv = prefill_channel_share(d_v);
  p.slices = p.dv > 0 ? d_v / p.dv : 0;
  p.leaf_budget = p.dv > 0 ? carry_leaf_budget(p.dv) : 0;
  p.cta_leaves = p.leaves < p.leaf_budget ? static_cast<int>(p.leaves) : p.leaf_budget;
  p.ctas_per_head = p.cta_leaves > 0 ? p.leaves / p.cta_leaves : 0;
  return p;
}

constexpr void prefill_exact(const PrefillDescriptor& d) {
  bool exact = prefill::Reader::cc(d).point() && prefill::Reader::tokens(d).point()
               && prefill::Reader::levels(d).point();
  exact = exact && prefill::Reader::d_v(d).point();
  exact = exact && prefill::Reader::levels(d).lo >= 1
          && prefill::Reader::levels(d).lo <= kCarryMaxLevels;
  exact = exact && prefill::Reader::tokens(d).lo >= 1 && prefill::Reader::cc(d).lo == kHopperCc;
  for (int l = 0; l < kCarryMaxLevels; ++l) {
    exact = exact && level_width_bits(d, l).point() && level_stored_at(d, l).point();
  }
  if (!exact) std::abort();
}

//: the launch of a call from its exact facts; a range aborts
constexpr PrefillLaunch prefill_launch(const PrefillDescriptor& d) {
  prefill_exact(d);
  int width_bits[kCarryMaxLevels] = {};
  const int levels = static_cast<int>(prefill::Reader::levels(d).lo);
  for (int l = 0; l < levels; ++l) width_bits[l] = static_cast<int>(level_width_bits(d, l).lo);
  PrefillLaunch p =
      prefill_launch_of(width_bits, levels, static_cast<int>(prefill::Reader::d_v(d).lo));
  p.inner = static_cast<int>(level_stored_at(d, levels - 1).lo) - 1;
  p.window = prefill_window(d);
  p.windows = (prefill::Reader::tokens(d).lo + p.window - 1) / p.window;
  return p;
}

}  // namespace fsla::plan
