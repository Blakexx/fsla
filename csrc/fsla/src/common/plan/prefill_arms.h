// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// THE PREFILL FAMILIES' MATCHERS (docs/specs/interface/descriptors.md): the arm halves of the planning launch's, the carry's,
// the intra's and the readout's launch functions over the prefill's descriptor, decision trees exact over ranges, keyed by the facts
// each family's host dispatch (`arm_switch`) keys its arm by.
#pragma once

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <string>

#include "plan/levels.h"
#include "plan/prefill_launch.h"
#include "plan/rules.h"

namespace fsla::plan {

//: the depths a prefill arm is compiled at (the ruling: every pattern at depth 1-4)
inline constexpr int kPrefillLevelsUpto[] = {1, 2, 3, 4};

//: the carry's share by the stored width a call pads to, a rung each: 32 up to 32, 64 above (in slices of 64)
inline constexpr int kCarryShareUpto[] = {kCarryChannelGroup, kPrefillWidestStored};
inline constexpr int kCarryShares[] = {kCarryChannelGroup, kCarryWidestShare};

//: the stored widths a call pads its values to, the intra's channels, a rung each
inline constexpr int kPrefillStoredUpto[] = {kCarryChannelGroup, 2 * kCarryChannelGroup,
                                             3 * kCarryChannelGroup, kPrefillWidestStored};

//: the carry's stateless and stateful forms, a rung each
inline constexpr int kCarryStates[] = {0, 1};

template <typename R, typename Leaf>
constexpr void prefill_levels(R& r, const PrefillDescriptor& d, const Leaf& leaf) {
  const auto hole = [&] { r.hole(); };
  const auto rung = [&](std::size_t l) { leaf(kPrefillLevelsUpto[l]); };
  ladder(prefill::Reader::levels(d), 1, kPrefillLevelsUpto, std::size(kPrefillLevelsUpto), hole,
         rung);
}

//: the key of `carry_plan_kernel<Build, levels>`
struct CarryPlanArm {
  int levels;

  constexpr bool operator==(const CarryPlanArm&) const = default;

  constexpr bool operator<(const CarryPlanArm& o) const { return levels < o.levels; }
};

using CarryPlanReach = Reach<CarryPlanArm, std::size(kPrefillLevelsUpto)>;

constexpr CarryPlanReach carry_plan_reach(const PrefillDescriptor& d) {
  CarryPlanReach r;
  prefill_levels(r, d, [&](int levels) { r.arm({levels}); });
  return r;
}

//: the arm of a point, the dispatch's (carry_plan.cu); a range, or a point no arm serves, aborts
constexpr CarryPlanArm carry_plan_arm(const PrefillDescriptor& d) {
  return carry_plan_reach(d).one();
}

//: the key of `readout_kernel<Build, levels>`
struct ReadoutArm {
  int levels;

  constexpr bool operator==(const ReadoutArm&) const = default;

  constexpr bool operator<(const ReadoutArm& o) const { return levels < o.levels; }
};

using ReadoutReach = Reach<ReadoutArm, std::size(kPrefillLevelsUpto)>;

constexpr ReadoutReach readout_reach(const PrefillDescriptor& d) {
  ReadoutReach r;
  prefill_levels(r, d, [&](int levels) { r.arm({levels}); });
  return r;
}

//: the arm of a point, the dispatch's (readout.cu); a range, or a point no arm serves, aborts
constexpr ReadoutArm readout_arm(const PrefillDescriptor& d) { return readout_reach(d).one(); }

//: the key of `carry_cta_kernel<Build, levels, share, window, state>`
struct CarryArm {
  int levels;
  int share;
  int window;
  int state;

  constexpr bool operator==(const CarryArm&) const = default;

  constexpr bool operator<(const CarryArm& o) const {
    if (levels != o.levels) return levels < o.levels;
    if (share != o.share) return share < o.share;
    if (window != o.window) return window < o.window;
    return state < o.state;
  }
};

using CarryReach = Reach<CarryArm, std::size(kPrefillLevelsUpto) * std::size(kCarryShares)
                                       * std::size(kCarryStates)>;

constexpr void carry_states(CarryReach& r, const PrefillDescriptor& d, int levels, int share,
                            int window) {
  const auto hole = [&] { r.hole(); };
  const auto rung = [&](std::size_t s) { r.arm({levels, share, window, kCarryStates[s]}); };
  ladder(prefill::Reader::stateful(d), kCarryStates[0], kCarryStates, std::size(kCarryStates), hole,
         rung);
}

//: the card's window, the carry's form parameter (`prefill_window`): a hole on a card with none, or a range of cards
constexpr int carry_window(const PrefillDescriptor& d) {
  const Interval cc = prefill::Reader::cc(d);
  return cc.point() ? window_of_cc(cc.lo) : 0;
}

constexpr CarryReach carry_reach(const PrefillDescriptor& d) {
  CarryReach r;
  const int window = carry_window(d);
  if (window < 1) {
    r.hole();
    return r;
  }
  prefill_levels(r, d, [&](int levels) {
    const auto hole = [&] { r.hole(); };
    const auto share = [&](std::size_t s) { carry_states(r, d, levels, kCarryShares[s], window); };
    ladder(prefill::Reader::d_v(d), 1, kCarryShareUpto, std::size(kCarryShareUpto), hole, share);
  });
  return r;
}

//: the arm of a point, the dispatch's (carry.cu); a range, or a point no arm serves, aborts
constexpr CarryArm carry_arm(const PrefillDescriptor& d) { return carry_reach(d).one(); }

//: the key of `intra_kernel<Build, channels, window>`
struct IntraArm {
  int channels;
  int window;

  constexpr bool operator==(const IntraArm&) const = default;

  constexpr bool operator<(const IntraArm& o) const {
    if (channels != o.channels) return channels < o.channels;
    return window < o.window;
  }
};

using IntraReach = Reach<IntraArm, std::size(kPrefillStoredUpto)>;

constexpr IntraReach intra_reach(const PrefillDescriptor& d) {
  IntraReach r;
  const int window = carry_window(d);
  if (window < 1) {
    r.hole();
    return r;
  }
  const auto hole = [&] { r.hole(); };
  const auto width = [&](std::size_t w) { r.arm({kPrefillStoredUpto[w], window}); };
  ladder(prefill::Reader::d_v(d), 1, kPrefillStoredUpto, std::size(kPrefillStoredUpto), hole,
         width);
  return r;
}

//: the arm of a point, the dispatch's (intra.cu); a range, or a point no arm serves, aborts
constexpr IntraArm intra_arm(const PrefillDescriptor& d) { return intra_reach(d).one(); }

namespace detail {

//: over every value width a call holds, the carry's matcher keys the host's share of the stored width it pads to, and
//: the intra's the stored width
constexpr bool carry_matcher_agrees_with_the_host() {
  for (int d_v = 1; d_v <= kPrefillWidestStored; ++d_v) {
    PrefillDescriptor d{};
    d.assign("cc", Interval{kHopperCc, kHopperCc});
    d.assign("d_v", Interval{d_v, d_v});
    d.assign("levels", Interval{2, 2});
    d.assign("stateful", Interval{1, 1});
    const CarryArm carry = carry_arm(d);
    const IntraArm intra = intra_arm(d);
    const int stored = prefill_stored_width(d_v);
    if (intra.channels != stored || intra.window != kCarryCardWindow) return false;
    if (carry.share != prefill_channel_share(stored) || carry.window != kCarryCardWindow) {
      return false;
    }
  }
  return true;
}

static_assert(carry_matcher_agrees_with_the_host(),
              "the carry's and the intra's matchers key what the host's dispatch keys");

}  // namespace detail

inline std::string prefill_facts_read(const PrefillDescriptor& d) {
  auto at = [](Interval v) {
    return v.point() ? std::to_string(v.lo) : std::to_string(v.lo) + ".." + std::to_string(v.hi);
  };
  return "cc=" + at(prefill::Reader::cc(d)) + " d_v=" + at(prefill::Reader::d_v(d)) + " levels="
         + at(prefill::Reader::levels(d)) + " stateful=" + at(prefill::Reader::stateful(d));
}

}  // namespace fsla::plan
