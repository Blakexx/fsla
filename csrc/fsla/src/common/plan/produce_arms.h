// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// THE PRODUCER'S MATCHER (docs/specs/interface/descriptors.md): its arm's `lo` from the profile a call's descriptor is of, the
// forward's (hardware/kernels/produce) without the lo plane and the backward profile's (hardware/kernels/produce_backward),
// whose training forward writes it; every other fact the producer reads is run time.
#pragma once

#include <string>

#include "plan/produce/facts.h"
#include "plan/produce_backward/facts.h"
#include "plan/rules.h"

namespace fsla::plan {

//: the key of `produce_kernel<Build, lo>`
struct ProduceArm {
  int lo;

  constexpr bool operator==(const ProduceArm&) const = default;

  constexpr bool operator<(const ProduceArm& o) const { return lo < o.lo; }
};

using ProduceReach = Reach<ProduceArm, 2>;

constexpr ProduceReach produce_reach(const produce::Facts&) {
  ProduceReach r;
  r.arm({0});
  return r;
}

constexpr ProduceReach produce_reach(const produce_backward::Facts&) {
  ProduceReach r;
  r.arm({1});
  return r;
}

template <typename Facts>
constexpr ProduceArm produce_arm(const Facts& d) {
  return produce_reach(d).one();
}

template <typename Reader, typename Facts>
std::string produce_facts_read(const Facts& d) {
  auto at = [](Interval v) {
    return v.point() ? std::to_string(v.lo) : std::to_string(v.lo) + ".." + std::to_string(v.hi);
  };
  return "levels=" + at(Reader::levels(d)) + " group=" + at(Reader::group(d))
         + " d_v=" + at(Reader::d_v(d));
}

}  // namespace fsla::plan
