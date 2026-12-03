"""THE INTRA'S ARM KEY, arms, kernel and declarations (docs/specs/kernels/intra.md). An arm is a compiled form: the call's value channels, the
stored width its values are padded to, 32, 64, 96 or 128 (the value step's N, the slices' accumulators: docs/specs/kernels/intra.md#whole-width),
and the window (a form parameter, docs/specs/kernels/window.md), each a row in canonical order, its index the row's. The depth, the level widths
and the read heads a write head are run time. Its rows are not written by hand: they are what `prefill_arms.h`'s `intra_reach` reaches over the
prefill's descriptors (hardware/kernels/prefill/descriptors), which `arms_gen` writes and `bazel/arm_rows.py` commits as the generated block
below (`//csrc/fsla:intra_arms` fails when they differ, `bazel run //csrc/fsla:intra_arms_update` writes them); a descriptor no arm covers fails
the build. Each arm is its own unit (bazel/arms.bzl's `arm_family` with `unit`): the arm header `intra_arm.cuh` defines its kernel and launch,
and the op's host half (`intra.cu`) dispatches the arm the matcher picks from the call's descriptor over the selection header's arm set
(`arm_switch`).
"""

load("//bazel:arms.bzl", "arm_declaration")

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

#: the arm's kernel, as the toolkit demangles its name up to the parameter list, with its template arguments the key's fields (`@field@`) and the
#: architecture's compute capability (`@cc@`): bazel/arms.bzl generates each arm's exact pattern from it, which the SASS gate holds the binary to
#: (every arm carried once) and every declaration below is stated over
INTRA_KERNEL = "fsla::intra::detail::intra_kernel<fsla::arch::BuildTag<fsla::arch::Build{(int)@cc@}>, (int)@channels@, (int)@window@>"

#: the arms' declarations (`arm_declaration`: a rule, the count an arm's kernel may keep, why), each the largest count over the arms it covers, read
#: from the built kernels' static manifests (docs/specs/kernels/intra.md)
_PAIR = ("a CTA's pair, once: its window and pair by one division of its index by the pairs a window, and each item's reader tile and read head by " +
         "one division by the read heads a write head (docs/specs/kernels/intra.md#grid)")
_WIDE = ("a stream's row tile and a plane's row addressed in 64 bits, once a level and once an item: the planes the contract admits pass 2^31 bytes " +
         "(docs/specs/kernels/intra.md#contract)")
_SCALES = ("the producer's write scales, a level a trip of its level loop, each multiplied into its writer's factor as it lands: read after the trip's " +
           "level chunks are issued, so the consumers' level steps run under them (docs/specs/kernels/intra.md#ring)")
_LOOPS = ("the producer's lane-0 copies and the slots' waits in its trip, level and chunk loops; a consumer's ring waits, its releases and the turns' " +
          "passes in its trip and level loops (docs/specs/kernels/intra.md#trip)")
_STEPS = ("a level's chunks' full-barrier waits between its integer steps, each chunk's steps issued as its bytes land, and the width class's " +
          "uniform switch around them (docs/specs/kernels/intra.md#trip)")
_CONVERT = ("a level's products made fp32 in the accumulator's registers, 64 a thread a level (exact, every product under 2^24): the design's " +
            "conversion, beside the other consumer's steps (docs/specs/kernels/intra.md#trip)")

INTRA_DECLARATIONS = [
    arm_declaration("expansion_integer_division", 2, _PAIR, arch = "sm_90a"),
    arm_declaration("expansion_wide_integer", 3, _WIDE, arch = "sm_90a"),
    arm_declaration("load_in_trip", 4, _SCALES, arch = "sm_90a"),
    arm_declaration("loop_convergence", 8, _LOOPS, where = {"channels": [32, 64]}, arch = "sm_90a"),
    arm_declaration("loop_convergence", 12, _LOOPS + "; two slices' value chunks", where = {"channels": [96, 128]}, arch = "sm_90a"),
    arm_declaration("step_branches", 6, _STEPS, arch = "sm_90a"),
    arm_declaration("step_conversion", 64, _CONVERT, arch = "sm_90a"),
]

_STAMPED_JOIN = ("; the stamped variant's piece issue stamp after the producer's lane-0 copies in its chunk loop, which rejoins them there: one more " +
                 "join, its count the build's, measured (docs/specs/measurement/stamps.md)")

#: THE STAMPED VARIANT'S, each in place of the shipped one of the same rule and arms (docs/specs/measurement/stamps.md)
INTRA_STAMPED_DECLARATIONS = [
    arm_declaration("loop_convergence", 10, _LOOPS + _STAMPED_JOIN, where = {"channels": [32, 64]}, arch = "sm_90a"),
    arm_declaration("loop_convergence", 14, _LOOPS + "; two slices' value chunks" + _STAMPED_JOIN, where = {"channels": [96, 128]},
                    arch = "sm_90a"),
]
