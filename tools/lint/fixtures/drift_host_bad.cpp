// A DELIBERATELY NON-COMPLIANT fixture for tools/lint/drift_guards.py. Not compiled.
//
// It mentions arm_switch below and still fires: a file is not excused for having one dispatch through the primitive.

#include "common/arm_switch.cuh"

namespace fixture {

void launch(int D, int dv, int warps_per_cta, bool with_lo) {
  if (dv == 64 && D == 2) return;
  if (warps_per_cta == 8) return;
  if (dv != 8) return;
  if (4 == D) return;
  switch (warps_per_cta) {
    case 4: return;
  }
  const int pick = D ? 1 : 2;
  const int made = with_lo ? build<Tag, true>(pick)
                           : build<Tag, false>(pick);
}

}  // namespace fixture
