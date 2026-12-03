// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// THE RUN-TIME ENVIRONMENT (docs/specs/interface/descriptors.md)
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "plan/planner.h"

namespace fsla::plan {

struct DeviceFacts {
  Named read;
  std::string model;
  int cc;
  int sms;
};

const DeviceFacts& device_facts(int device);

template <typename K>
typename K::Descriptor descriptor_of(int device, const Named& call);

template <typename K>
typename K::Descriptor checked_descriptor(const std::vector<std::int64_t>& words, int device);

//: the producer's call as its operands state it
struct ProduceCall {
  std::vector<std::int64_t> widths;
  std::int64_t group, write_heads, hidden, d_v, tokens, batch_heads;
  bool solves[3];
  bool tied;
};

//: the matcher's `lo` of a profile's descriptor, refused unless it is the call's form
int produce_profile_arm(const std::string& profile, const std::vector<std::int64_t>& words,
                        int device, const ProduceCall& call);

}  // namespace fsla::plan
