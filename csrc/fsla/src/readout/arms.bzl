"""THE PREFILL'S READOUT'S ARM KEY and arms (docs/specs/kernels/intra.md#readout). An arm is the call's levels, 1 to 4 (the reader
factor's product unrolled at compile time), each a row in canonical order, its index the row's. The value width, the heads and the tokens are
run time. Its rows are not written by hand: they are what `prefill_arms.h`'s `readout_reach` reaches over the prefill's descriptors
(hardware/kernels/prefill/descriptors), which `arms_gen` writes and `bazel/arm_rows.py` commits as the generated block below
(`//csrc/fsla:readout_arms` fails when they differ, `bazel run //csrc/fsla:readout_arms_update` writes them); a descriptor no arm covers
fails the build. The readout's kernel is not built: its family has no unit and an empty selection (bazel/arms.bzl's `arm_family` with
`built = False`), and the op refuses by name (`fsla.ops._ext.not_built`).
"""

READOUT_KEY = ("levels",)

# BEGIN GENERATED: bazel/arm_rows.py
#: THE ARMS, GENERATED: what `arms_gen` evaluates the readout matcher into over its kernels' descriptors (hardware/kernels/),
#: a row a line in canonical order, its index the row's. Never edited by hand: `//csrc/fsla:readout_arms` fails when they differ,
#: `bazel run //csrc/fsla:readout_arms_update` writes them
READOUT_ARMS = [
    [1],  # levels=1
    [2],  # levels=2
    [3],  # levels=3
    [4],  # levels=4
]

#: each field's values over the arms
READOUT_DOMAINS = {"levels": [1, 2, 3, 4]}
# END GENERATED: bazel/arm_rows.py
