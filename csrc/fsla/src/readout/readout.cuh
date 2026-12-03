// THE PREFILL'S READOUT, its entry point -- docs/specs/kernels/intra.md#readout
#pragma once

#include <cstdint>
#include <vector>

#include "common/torch_seam.cuh"

namespace fsla {
namespace readout {

//: THE READOUT OF A CALL'S PLANES into `y`, its arm the matcher's over `descriptor` -- see docs/specs/kernels/intra.md#readout
void readout(const Tensor& num, const Tensor& den, const std::vector<Tensor>& read_scales,
             double eps, Tensor& y, const std::vector<int64_t>& descriptor);

//: the arms this binary carries, the family's rows `(levels)`
std::vector<std::vector<int64_t>> fsla_readout_arms();

}  // namespace readout
}  // namespace fsla
