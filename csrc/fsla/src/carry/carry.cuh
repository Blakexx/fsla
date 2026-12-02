// THE CARRY, its entry point -- docs/specs/kernels/carry.md
#pragma once

#include <cstdint>
#include <vector>

#include "common/torch_seam.cuh"

namespace fsla {
namespace carry {

//: THE CARRY OF A CALL from a zero state: the planning launch over the call's masks and density, then the carry dependent on it, its sums added into
//: `num` and `den` -- see docs/specs/kernels/carry.md
void carry(const std::vector<Tensor>& masks, const std::vector<int64_t>& slots,
           const std::vector<Tensor>& read_rows, const std::vector<Tensor>& read_scales,
           const std::vector<Tensor>& write_rows, const std::vector<Tensor>& write_scales,
           const std::vector<int64_t>& widths, const Tensor& values, const Tensor& density,
           int64_t inner, Tensor& workspace, Tensor& num, Tensor& den);

//: THE CARRY'S BUILT ARMS, the rows of the selection header's arm set: `(levels, share, window)` each
std::vector<std::vector<int64_t>> fsla_carry_arms();

}  // namespace carry
}  // namespace fsla
