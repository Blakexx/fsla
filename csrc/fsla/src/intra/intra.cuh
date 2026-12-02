// THE INTRA, its entry point -- docs/specs/kernels/intra.md
#pragma once

#include <cstdint>
#include <vector>

#include "common/torch_seam.cuh"

namespace fsla {
namespace intra {

//: THE INTRA OF A CALL into the carry's planes, `dependent` on the stream's last launch -- see docs/specs/kernels/intra.md#own-kernel
void intra(const std::vector<Tensor>& read_rows, const std::vector<Tensor>& write_rows,
           const std::vector<Tensor>& write_scales, const std::vector<int64_t>& widths,
           const Tensor& values, Tensor& num, Tensor& den, bool dependent);

//: the arms this binary carries, the family's rows `(channels, window)`
std::vector<std::vector<int64_t>> fsla_intra_arms();

}  // namespace intra
}  // namespace fsla
