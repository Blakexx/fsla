// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// THE PREFILL LAUNCH FUNCTION'S HOST HALF (docs/specs/kernels/carry-carve.md): what the host decides of a call from its descriptor, never its densities.
#pragma once

#include <cstdint>
#include <cstdlib>

#include "plan/carry_work.h"
#include "plan/prefill/facts.h"
#include "plan/levels.h"
#include "plan/rules.h"

namespace fsla::plan {

using PrefillDescriptor = prefill::Facts;

//: THE WINDOW the device of a descriptor runs, in tokens (`window_of_cc`, docs/specs/kernels/carry-carve.md); a card with none aborts
constexpr int prefill_window(const PrefillDescriptor& d) {
  const int window = prefill::Reader::cc(d).point() ? window_of_cc(prefill::Reader::cc(d).lo) : 0;
  if (window < 1) std::abort();
  return window;
}

//: FIXED by the state's page: a head's channels padded to its 32-channel group; FIXED by the arms: the compiled shares 32 and 64, a wider head
//: split into slices of the widest
inline constexpr int kCarryChannelGroup = 32, kCarryWidestShare = 64;

//: THE ARM'S CHANNEL SHARE of `d_v` channels (ruled 2026-12-02, initially simple): the head padded to the 32-channel group matched 1:1 -- 32 up to
//: 32, 64 up to 64 -- and a wider head split into slices of 64; 0 where `d_v` is no positive multiple of 8 (a value line's 16-byte pieces) -- see
//: docs/specs/kernels/carry-carve.md#channel-share
constexpr int prefill_channel_share(int d_v) {
  if (d_v <= 0 || d_v % 8 != 0) return 0;
  const int padded = (d_v + kCarryChannelGroup - 1) / kCarryChannelGroup * kCarryChannelGroup;
  return padded < kCarryWidestShare ? padded : kCarryWidestShare;
}

//: FIXED by the state's page: a stored width of at most 128 channels (`state_page.cuh`'s value layout, carry.cu's `check_state`)
inline constexpr int kPrefillWidestStored = 128;

//: THE STORED WIDTH of a call's `d_v`: its 32-channel group (`fsla._state.stored_width`), the state's storage width and the carry's tile's, inside the CTA
constexpr int prefill_stored_width(std::int64_t d_v) {
  return static_cast<int>((d_v + kCarryChannelGroup - 1) / kCarryChannelGroup * kCarryChannelGroup);
}

//: THE SLICES of a head of `d_v` channels at its share: one where the padded head is the share, else the 64-channel slices that cover it
constexpr int prefill_slices(int d_v) {
  const int share = prefill_channel_share(d_v);
  return share > 0 ? (d_v + share - 1) / share : 0;
}

//: FIXED by the ruling's examples (2026-12-02): 8 and 32 channels a share of 32, 40 to 64 a share of 64, 96 and 128 two slices of 64, 12 none
static_assert(prefill_channel_share(8) == 32 && prefill_channel_share(32) == 32
                  && prefill_channel_share(40) == 64 && prefill_channel_share(64) == 64
                  && prefill_channel_share(96) == 64 && prefill_channel_share(12) == 0
                  && prefill_slices(40) == 1 && prefill_slices(96) == 2 && prefill_slices(128) == 2
                  && prefill_slices(160) == 3,
              "the share is the padded head's up to 64, a wider head's slices of 64");

//: THE LAUNCH'S HOST HALF: the leaves a batch-head, the stored width (the state's and the carry's tile's, inside the CTA), the arm, a CTA's box leaves, the CTAs a head, the innermost level, the windows -- see
//: docs/specs/kernels/carry-carve.md
struct PrefillLaunch {
  int levels;
  int width_bits[kCarryMaxLevels];
  std::int64_t leaves;
  int stored;
  int dv;
  int slices;
  int leaf_budget;
  int cta_leaves;
  std::int64_t ctas_per_head;
  int inner;
  int window;
  std::int64_t windows;
};

//: the launch's counts of `levels` levels from their width bits at a value width of `d_v`, its tile the stored width's (`inner`,
//: `window` and `windows` left 0)
constexpr PrefillLaunch prefill_launch_of(const int* width_bits, int levels, int d_v) {
  PrefillLaunch p{};
  p.levels = levels;
  p.leaves = 1;
  for (int l = 0; l < levels; ++l) {
    p.width_bits[l] = width_bits[l];
    p.leaves <<= width_bits[l];
  }
  p.stored = prefill_stored_width(d_v);
  p.dv = prefill_channel_share(p.stored);
  p.slices = prefill_slices(p.stored);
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
