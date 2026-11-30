// THE CARRY'S PLANNING LAUNCH, its entry points -- docs/internals/carry_plan/carry_plan.md
#pragma once

#include <cstdint>
#include <vector>

#include "common/plan/carry_plan.h"
#include "common/torch_seam.cuh"

namespace fsla {
namespace carry_plan {

//: the launch over a call: the plan's record and range words into the workspace, and its layout -- see docs/internals/carry_plan/carry_plan.md#entry
plan::CarryPlanLayout carry_plan_launch(const std::vector<Tensor>& masks,
                                        const std::vector<int64_t>& slots,
                                        const std::vector<int64_t>& widths,
                                        const std::vector<int64_t>& heads, int64_t tokens,
                                        int64_t inner, int64_t dv, int64_t writers,
                                        const Tensor& density, Tensor& workspace);

//: the op's launch, `carry_plan_launch` with its layout dropped -- see docs/internals/carry_plan/carry_plan.md#entry
void carry_plan(const std::vector<Tensor>& masks, const std::vector<int64_t>& slots,
                const std::vector<int64_t>& widths, const std::vector<int64_t>& heads,
                int64_t tokens, int64_t inner, int64_t dv, int64_t writers, const Tensor& density,
                Tensor& workspace);

//: the bytes of the plan's workspace, from the call's shape alone -- see docs/internals/carry_plan/carry_plan.md#entry
int64_t carry_plan_bytes(const std::vector<int64_t>& widths, const std::vector<int64_t>& masked,
                         const std::vector<int64_t>& heads, int64_t tokens, int64_t device);

}  // namespace carry_plan
}  // namespace fsla
