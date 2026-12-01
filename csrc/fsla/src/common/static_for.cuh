// csrc/fsla/src/common/static_for.cuh -- see docs/rules/kernels/registers.md
#pragma once

#include <type_traits>

namespace fsla {

//: `f(I)` for I = 0 .. N-1, I compile-time. -- see docs/rules/kernels/registers.md
template <int N, class F>
__host__ __device__ __forceinline__ void static_for(F&& f) {
  if constexpr (N > 0) {
    static_for<N - 1>(f);
    f(std::integral_constant<int, N - 1>{});
  }
}

}  // namespace fsla
