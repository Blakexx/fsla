---
id: interface/seam-refuses
rule: Preconditions are checked at the seam and refused by name, never reached on the device.
applies-to:
  - "csrc/fsla/fsla_api.cpp"
  - "csrc/fsla/src/**/*_api.cuh"
  - "csrc/fsla/src/*/*.cu"
  - "csrc/fsla/src/common/torch_seam.cuh"
enforced-by: review: which precondition a call owes is a reading of the kernel's spec
---
## Good

The launch refuses a call whose leaves exceed the image's capacity, naming both numbers.

## Bad

The kernel traps when the capacity is exceeded, or silently clamps the count.
