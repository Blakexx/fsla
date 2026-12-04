"""THE CARRY'S ARM KEY and arms (docs/specs/kernels/carry.md). An arm is a compiled form: the call's levels, 1 to 4 (the ruling: every
pattern at depth 1-4, its levels addressed at compile time), the CTA's channel share, the window (a form parameter,
docs/specs/kernels/window.md) and whether it carries a state (a stateless call runs a form with no state I/O, docs/specs/state/format.md),
each a row in canonical order, its index the row's. Its rows are not written by hand: they are what `prefill_arms.h`'s `carry_reach` reaches
over the prefill's descriptors (hardware/kernels/prefill/descriptors), which `arms_gen` writes and `bazel/arm_rows.py` commits as the
generated block below (`//csrc/fsla:carry_arms` fails when they differ, `bazel run //csrc/fsla:carry_arms_update` writes them); a descriptor
no arm covers fails the build. The carry's kernel is not built: its family has no unit and an empty selection (bazel/arms.bzl's
`arm_family` with `built = False`), and the op refuses by name (`fsla.ops._ext.not_built`).
"""

CARRY_KEY = ("levels", "share", "window", "state")

# BEGIN GENERATED: bazel/arm_rows.py
#: THE ARMS, GENERATED: what `arms_gen` evaluates the carry matcher into over its kernels' descriptors (hardware/kernels/),
#: a row a line in canonical order, its index the row's. Never edited by hand: `//csrc/fsla:carry_arms` fails when they differ,
#: `bazel run //csrc/fsla:carry_arms_update` writes them
CARRY_ARMS = [
    [1, 32, 1024, 0],  # levels=1, share=32, window=1024, state=0
    [1, 32, 1024, 1],  # levels=1, share=32, window=1024, state=1
    [1, 64, 1024, 0],  # levels=1, share=64, window=1024, state=0
    [1, 64, 1024, 1],  # levels=1, share=64, window=1024, state=1
    [2, 32, 1024, 0],  # levels=2, share=32, window=1024, state=0
    [2, 32, 1024, 1],  # levels=2, share=32, window=1024, state=1
    [2, 64, 1024, 0],  # levels=2, share=64, window=1024, state=0
    [2, 64, 1024, 1],  # levels=2, share=64, window=1024, state=1
    [3, 32, 1024, 0],  # levels=3, share=32, window=1024, state=0
    [3, 32, 1024, 1],  # levels=3, share=32, window=1024, state=1
    [3, 64, 1024, 0],  # levels=3, share=64, window=1024, state=0
    [3, 64, 1024, 1],  # levels=3, share=64, window=1024, state=1
    [4, 32, 1024, 0],  # levels=4, share=32, window=1024, state=0
    [4, 32, 1024, 1],  # levels=4, share=32, window=1024, state=1
    [4, 64, 1024, 0],  # levels=4, share=64, window=1024, state=0
    [4, 64, 1024, 1],  # levels=4, share=64, window=1024, state=1
]

#: each field's values over the arms
CARRY_DOMAINS = {"levels": [1, 2, 3, 4], "share": [32, 64], "window": [1024], "state": [0, 1]}
# END GENERATED: bazel/arm_rows.py
