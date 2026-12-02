// The compliant twin of drift_host_bad.cpp, for tools/lint/drift_guards.py.

#include "common/arm_switch.cuh"

namespace fixture {

void launch(int D, int dv, int warps_per_cta) {
  fsla::arm_switch<FixtureArmSet>(D, dv, warps_per_cta, [&](auto arm) {
    (void)decltype(arm)::kIndex;
  });
  if (dv < 1 || D > 4) return;  // an admission range, not a dispatch
}

//: device code branches by uniform_switch; a device body is not host text
__device__ int body(int dv) {
  if (dv == 8) return 1;
  return dv ? 2 : 3;
}

}  // namespace fixture
