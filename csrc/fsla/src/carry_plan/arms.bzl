"""THE PLANNING LAUNCH'S ARM KEY and arms (docs/specs/kernels/planning-launch.md). An arm is the call's levels, 1 to 4 (the ruling: every
pattern at depth 1-4, its levels addressed at compile time), each a row in canonical order, its index the row's. Its rows are not written by
hand: they are what `prefill_arms.h`'s `carry_plan_reach` reaches over the prefill's descriptors (hardware/kernels/prefill/descriptors),
which `arms_gen` writes and `bazel/arm_rows.py` commits as the generated block below (`//csrc/fsla:carry_plan_arms` fails when they differ,
`bazel run //csrc/fsla:carry_plan_arms_update` writes them); a descriptor no arm covers fails the build. The planning launch's kernel is not
built: its family has no unit and an empty selection (bazel/arms.bzl's `arm_family` with `built = False`), and the op refuses by name
(`fsla.ops._ext.not_built`).
"""

CARRY_PLAN_KEY = ("levels",)

# BEGIN GENERATED: bazel/arm_rows.py
#: THE ARMS, GENERATED: what `arms_gen` evaluates the carry_plan matcher into over its kernels' descriptors (hardware/kernels/),
#: a row a line in canonical order, its index the row's. Never edited by hand: `//csrc/fsla:carry_plan_arms` fails when they differ,
#: `bazel run //csrc/fsla:carry_plan_arms_update` writes them
CARRY_PLAN_ARMS = [
    [1],  # levels=1
    [2],  # levels=2
    [3],  # levels=3
    [4],  # levels=4
]

#: each field's values over the arms
CARRY_PLAN_DOMAINS = {"levels": [1, 2, 3, 4]}
# END GENERATED: bazel/arm_rows.py
