"""THE PRODUCER'S ARM KEY and arms (docs/specs/kernels/producer.md). An arm is the call's form of the lo plane: `lo` 1 with a gradient
(the lo plane and the gain written), 0 without, each a row in canonical order, its index the row's. Its rows are not written by hand: they
are what `produce_arms.h`'s `produce_reach` reaches over the producer's forward descriptors (hardware/kernels/produce, `lo` 0) and its
backward profile's (hardware/kernels/produce_backward, `lo` 1), which `arms_gen` writes and `bazel/arm_rows.py` commits as the generated
block below (`//csrc/fsla:produce_arms` fails when they differ, `bazel run //csrc/fsla:produce_arms_update` writes them). The producer's
kernel is not built: its family has no unit and an empty selection (bazel/arms.bzl's `arm_family` with `built = False`), and the op
refuses by name (`fsla.ops._ext.not_built`).
"""

PRODUCE_KEY = ("lo",)

# BEGIN GENERATED: bazel/arm_rows.py
#: THE ARMS, GENERATED: what `arms_gen` evaluates the produce matcher into over its kernels' descriptors (hardware/kernels/),
#: a row a line in canonical order, its index the row's. Never edited by hand: `//csrc/fsla:produce_arms` fails when they differ,
#: `bazel run //csrc/fsla:produce_arms_update` writes them
PRODUCE_ARMS = [
    [0],  # lo=0
    [1],  # lo=1
]

#: each field's values over the arms
PRODUCE_DOMAINS = {"lo": [0, 1]}
# END GENERATED: bazel/arm_rows.py
