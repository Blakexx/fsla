"""THE INTRA'S ARM KEY and arms (docs/specs/kernels/intra.md). An arm is a compiled form: the call's value channels, the stored width its
values are padded to, 32, 64, 96 or 128 (the value step's N, the slices' accumulators: docs/specs/kernels/intra.md#whole-width), and the
window (a form parameter, docs/specs/kernels/window.md), each a row in canonical order, its index the row's. The depth, the level widths and
the read heads a write head are run time. Its rows are not written by hand: they are what `prefill_arms.h`'s `intra_reach` reaches over the
prefill's descriptors (hardware/kernels/prefill/descriptors), which `arms_gen` writes and `bazel/arm_rows.py` commits as the generated block
below (`//csrc/fsla:intra_arms` fails when they differ, `bazel run //csrc/fsla:intra_arms_update` writes them); a descriptor no arm covers fails
the build. The intra's kernel is not built: its family has no unit and an empty selection (bazel/arms.bzl's `arm_family` with
`built = False`), and the op refuses by name (`fsla.ops._ext.not_built`).
"""

INTRA_KEY = ("channels", "window")

# BEGIN GENERATED: bazel/arm_rows.py
#: THE ARMS, GENERATED: what `arms_gen` evaluates the intra matcher into over its kernels' descriptors (hardware/kernels/),
#: a row a line in canonical order, its index the row's. Never edited by hand: `//csrc/fsla:intra_arms` fails when they differ,
#: `bazel run //csrc/fsla:intra_arms_update` writes them
INTRA_ARMS = [
    [32, 1024],  # channels=32, window=1024
    [64, 1024],  # channels=64, window=1024
    [96, 1024],  # channels=96, window=1024
    [128, 1024],  # channels=128, window=1024
]

#: each field's values over the arms
INTRA_DOMAINS = {"channels": [32, 64, 96, 128], "window": [1024]}
# END GENERATED: bazel/arm_rows.py
