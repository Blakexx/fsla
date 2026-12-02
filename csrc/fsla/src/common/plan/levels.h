// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// THE PER-LEVEL FACTS (docs/specs/interface/descriptors.md): the one lookup of a level's width and of the state's level order, over a kernel's `Facts`.
#pragma once

#include "plan/rules.h"

namespace fsla::plan {

//: the compute capability of the hopper device (`sm_90a`), the one both launch functions' matchers name
inline constexpr int kHopperCc = 900;

inline constexpr int kHopperWindow = 1024;

//: FIXED by the rows' format (docs/specs/interface/bundle.md), on every card: a tile 64 tokens, a block 16 digits, a block's bytes
inline constexpr int kRowTileTokens = 64, kRowBlockDigits = 16,
                     kRowBlockBytes = kRowTileTokens * kRowBlockDigits;
//: FIXED by the rows' format (docs/specs/interface/operands.md), on every card: a row's largest digit, the rows unit-max -- a digit `d` is
//: `d / kRowTop` of its row's scale
inline constexpr int kRowTop = 255;

//: THE WINDOW OF A CARD, in tokens, from its compute capability: the one statement of it (docs/specs/kernels/carry-carve.md); 0 where no window is derived for the card
constexpr int window_of_cc(std::int64_t cc) { return cc == kHopperCc ? kHopperWindow : 0; }

//: the call's width fact of level `l` (0-based): the log2 of that level's width
template <typename F>
constexpr Interval level_width_bits(const F& d, int l) {
  using R = typename F::Read;
  switch (l) {
    case 0:
      return R::width_bits_1(d);
    case 1:
      return R::width_bits_2(d);
    case 2:
      return R::width_bits_3(d);
    default:
      return R::width_bits_4(d);
  }
}

//: the call's stored-level fact of storage position `k` (0-based, outermost first) -- see docs/specs/interface/descriptors.md
template <typename F>
constexpr Interval level_stored_at(const F& d, int k) {
  using R = typename F::Read;
  switch (k) {
    case 0:
      return R::stored_level_1(d);
    case 1:
      return R::stored_level_2(d);
    case 2:
      return R::stored_level_3(d);
    default:
      return R::stored_level_4(d);
  }
}

}  // namespace fsla::plan
