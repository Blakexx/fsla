// csrc/fsla/src/common/arm.cuh -- an arm's key and constants, any family's, torch-free; see docs/specs/interface/descriptors.md
#pragma once

namespace fsla {

template <int N>
struct ArmKey {
  int v[N];
};

template <int INDEX, int... VALUES>
struct Arm {
  static constexpr int kIndex = INDEX;
  static constexpr int kSize = sizeof...(VALUES);
  static constexpr int values[sizeof...(VALUES)] = {VALUES...};
};

}  // namespace fsla
