// The compliant twin of drift_arm_switch_bad.cuh: every layer of the host primitive is stated.
#pragma once

template <class ArmSet, class Body>
inline void arm_switch(const typename ArmSet::Key& k, Body&& body) {
  static_assert(ArmSet::count >= 0, "a count");
  static_assert(ArmSet::count <= ArmSet::declared, "a subset");
  const int hits = ArmSet::visit(k, body);
  STD_TORCH_CHECK(hits <= 1, "a set");
  STD_TORCH_CHECK(hits == 1, "refused: ", ArmSet::offending_field(k));
}
