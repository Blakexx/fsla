// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// THE ARM GENERATOR'S VIEW OF A FAMILY (docs/specs/interface/descriptors.md): for each arm family, the kernel registry whose
// descriptors it reads, its arm and the arm's key, and the matcher's arm half over a context. One generator (`arms_gen.cpp`)
// serves every family through it.
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <tuple>

#include "plan/decode/contract.h"
#include "plan/decode_launch.h"
#include "plan/prefill/contract.h"
#include "plan/produce/contract.h"
#include "plan/produce_arms.h"
#include "plan/produce_backward/contract.h"
#include "plan/prefill_arms.h"
#include "plan/prefill_launch.h"

namespace fsla::plan {

//: THE FAMILIES, a tag each: its name (`bazel/arms.bzl`'s ARM_FAMILIES) and the registry kernels whose descriptors it reads
namespace family {

struct Decode {
  static constexpr std::string_view name = "decode";
  using Kernel = decode::Kernel;
  using Kernels = std::tuple<Kernel>;
};

struct CarryPlan {
  static constexpr std::string_view name = "carry_plan";
  using Kernel = prefill::Kernel;
  using Kernels = std::tuple<Kernel>;
};

struct Carry {
  static constexpr std::string_view name = "carry";
  using Kernel = prefill::Kernel;
  using Kernels = std::tuple<Kernel>;
};

struct Intra {
  static constexpr std::string_view name = "intra";
  using Kernel = prefill::Kernel;
  using Kernels = std::tuple<Kernel>;
};

struct Readout {
  static constexpr std::string_view name = "readout";
  using Kernel = prefill::Kernel;
  using Kernels = std::tuple<Kernel>;
};

struct Produce {
  static constexpr std::string_view name = "produce";
  using Kernels = std::tuple<produce::Kernel, produce_backward::Kernel>;
};

}  // namespace family

//: a family `F`: its `Facts`, `Arm`, `Reach`, key, matcher's `reach` and `arm`, `read` and `launch_reflects`
template <typename F>
struct ArmFamily;

template <>
struct ArmFamily<family::Decode> {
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

//: THE PREFILL FAMILIES' COMMON VIEW: the prefill descriptor and the matchers' file; each family's `launch_reflects` holds its
//: arm to the prefill launch function's object on the point (its depth, its window, its share or stored width)
struct PrefillFamily {
  using Facts = PrefillDescriptor;

  static constexpr const char* matcher = "csrc/fsla/src/common/plan/prefill_arms.h";

  static std::string read(const Facts& d) { return prefill_facts_read(d); }
};

template <>
struct ArmFamily<family::CarryPlan> : PrefillFamily {
  using Arm = CarryPlanArm;
  using Reach = CarryPlanReach;

  static constexpr std::array<const char*, 1> fields = {"levels"};

  static constexpr std::array<int, 1> key(const Arm& a) { return {a.levels}; }

  static constexpr Reach reach(const Facts& d) { return carry_plan_reach(d); }

  static constexpr Arm arm(const Facts& d) { return carry_plan_arm(d); }

  static bool launch_reflects(const Facts& d) { return prefill_launch(d).levels == arm(d).levels; }
};

template <>
struct ArmFamily<family::Readout> : PrefillFamily {
  using Arm = ReadoutArm;
  using Reach = ReadoutReach;

  static constexpr std::array<const char*, 1> fields = {"levels"};

  static constexpr std::array<int, 1> key(const Arm& a) { return {a.levels}; }

  static constexpr Reach reach(const Facts& d) { return readout_reach(d); }

  static constexpr Arm arm(const Facts& d) { return readout_arm(d); }

  static bool launch_reflects(const Facts& d) { return prefill_launch(d).levels == arm(d).levels; }
};

template <>
struct ArmFamily<family::Carry> : PrefillFamily {
  using Arm = CarryArm;
  using Reach = CarryReach;

  static constexpr std::array<const char*, 4> fields = {"levels", "share", "window", "state"};

  static constexpr std::array<int, 4> key(const Arm& a) {
    return {a.levels, a.share, a.window, a.state};
  }

  static constexpr Reach reach(const Facts& d) { return carry_reach(d); }

  static constexpr Arm arm(const Facts& d) { return carry_arm(d); }

  static bool launch_reflects(const Facts& d) {
    const PrefillLaunch p = prefill_launch(d);
    const Arm a = arm(d);
    return p.levels == a.levels && p.dv == a.share && p.window == a.window
           && prefill::Reader::stateful(d).lo == a.state;
  }
};

template <>
struct ArmFamily<family::Intra> : PrefillFamily {
  using Arm = IntraArm;
  using Reach = IntraReach;

  static constexpr std::array<const char*, 2> fields = {"channels", "window"};

  static constexpr std::array<int, 2> key(const Arm& a) { return {a.channels, a.window}; }

  static constexpr Reach reach(const Facts& d) { return intra_reach(d); }

  static constexpr Arm arm(const Facts& d) { return intra_arm(d); }

  static bool launch_reflects(const Facts& d) {
    const PrefillLaunch p = prefill_launch(d);
    const Arm a = arm(d);
    return p.stored == a.channels && p.window == a.window;
  }
};

//: THE PRODUCER: its forward profile's descriptors and its backward profile's, each a `Facts` of its own
template <>
struct ArmFamily<family::Produce> {
  using Arm = ProduceArm;
  using Reach = ProduceReach;

  static constexpr std::array<const char*, 1> fields = {"lo"};
  static constexpr const char* matcher = "csrc/fsla/src/common/plan/produce_arms.h";

  static constexpr std::array<int, 1> key(const Arm& a) { return {a.lo}; }

  template <typename Facts>
  static constexpr Reach reach(const Facts& d) {
    return produce_reach(d);
  }

  template <typename Facts>
  static constexpr Arm arm(const Facts& d) {
    return produce_arm(d);
  }

  template <typename Facts>
  static std::string read(const Facts& d) {
    return produce_facts_read<typename Facts::Read>(d);
  }

  //: the producer's launch is its op's (`produce.cu`), not the planner's: no launch function here to hold the point to
  template <typename Facts>
  static bool launch_reflects(const Facts&) {
    return true;
  }
};

}  // namespace fsla::plan
