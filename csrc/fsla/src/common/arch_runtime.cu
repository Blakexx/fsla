// the runtime half of the closed-world arch rule (R4): docs/specs/kernels/families.md

#include "common/torch_seam.cuh"
#include <cuda_runtime.h>

#include "common/arch_caps.cuh"

#include "common/arch_runtime.cuh"
#include "common/select.cuh"

namespace fsla {

//: the current device's card admitted (`common/select.cu`) -- see docs/specs/kernels/families.md
void check_arch_table() { (void)current_card(); }

}  // namespace fsla
