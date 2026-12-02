---
id: style/cpp
rule: C++ follows the house form: clang-format's layout, self-contained `#pragma once` headers, no using-namespace in a header, no C casts, warnings fixed and never silenced.
applies-to:
  - "csrc/fsla/**"
enforced-by: //csrc/fsla:clang_format, //csrc/fsla:header_selfcheck, //csrc/fsla:clang_tidy_host, //csrc/fsla:clang_tidy_device, //csrc/fsla:host_warnings; names follow CUTLASS's form (PascalCase types, snake_case functions, kConstants) in both clang-tidy profiles' `readability-identifier-naming`, against their baselines; review: a macro's FSLA_ prefix
---
Macros only where the preprocessor is needed; one integer spelling; namespaces follow directories.

<a id="integer-spelling"></a>THE INTEGER SPELLING IS `std::uint32_t` (and its kin) from `<cstdint>`, never the bare `uint32_t`. A lint enforces it, and the rewrite of the existing code comes after the carry's first pass.

## Good

```
#pragma once
namespace fsla::ops {
constexpr int kStageCount = 2;
struct ImageLayout;
}  // namespace fsla::ops
```

## Bad

```
using namespace cute;          // in a header
int n = (int)bytes;            // a C cast
#pragma nv_diag_suppress 177   // a silenced warning
```
