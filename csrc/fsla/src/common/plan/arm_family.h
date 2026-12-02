// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// THE ARM GENERATOR'S VIEW OF A FAMILY (docs/specs/interface/descriptors.md): for each kernel whose arms the build generates, its facts, its
// arm and the arm's key, and the matcher's arm half over a context. One generator (`arms_gen.cpp`) serves every family through it.
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>

#include "plan/decode/contract.h"
#include "plan/decode_launch.h"

namespace fsla::plan {

//: a family of kernel `K` (its generated definition): `Facts`, `Arm`, `Reach`, the key's `fields` and `key(arm)`, the matcher's `reach` over a context's
//: facts and `arm` over a point's, the matcher's file (named where a context reaches no arm), `read` (the call's facts as text) and `launch_reflects`
//: (whether the launch of a point answers that point's facts)
template <typename K>
struct ArmFamily;

template <>
struct ArmFamily<decode::Kernel> {
  using Facts = decode::Facts;
  using Arm = DecodeArm;
  using Reach = DecodeReach;

  static constexpr std::array<const char*, 3> fields = {"d_v", "levels", "group"};
  static constexpr const char* matcher = "csrc/fsla/src/common/plan/decode_launch.h";

  static constexpr std::array<int, 3> key(const Arm& a) { return {a.d_v, a.levels, a.group}; }

  static constexpr Reach reach(const Facts& d) { return decode_reach(d); }

  static constexpr Arm arm(const Facts& d) { return decode_arm(d); }

  static std::string read(const Facts& d) { return decode_facts_read(d); }

  static bool launch_reflects(const Facts& d) { return decode_args_reflect(d, decode_launch(d)); }
};

}  // namespace fsla::plan
