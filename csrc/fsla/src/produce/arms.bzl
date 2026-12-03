"""THE PRODUCER'S ARM KEY, arms, kernel and declarations (docs/specs/kernels/producer.md). An arm is the call's form of the lo plane: `lo` 1
with a gradient (the lo plane and the gain written), 0 without, each a row in canonical order, its index the row's. Its rows are not written
by hand: they are what `produce_arms.h`'s `produce_reach` reaches over the producer's forward descriptors (hardware/kernels/produce, `lo` 0)
and its backward profile's (hardware/kernels/produce_backward, `lo` 1), which `arms_gen` writes and `bazel/arm_rows.py` commits as the
generated block below (`//csrc/fsla:produce_arms` fails when they differ, `bazel run //csrc/fsla:produce_arms_update` writes them). Each arm
is its own unit (bazel/arms.bzl's `arm_family` with `unit`): the arm header `produce_arm.cuh` defines its kernel and launch, and the op's
host half (`produce.cu`) dispatches over the selection header's arm set (`arm_switch`).
"""

load("//bazel:arms.bzl", "arm_declaration")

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

#: the arm's kernel, as the toolkit demangles its name up to the parameter list, with its template argument the key's field (`@lo@`, a bool) and the
#: architecture's compute capability (`@cc@`): bazel/arms.bzl generates each arm's exact pattern from it, which the SASS gate holds the binary to
#: (every arm carried once) and every declaration below is stated over
PRODUCE_KERNEL = "fsla::produce::detail::produce_kernel<fsla::arch::BuildTag<fsla::arch::Build{(int)@cc@}>, (bool)@lo@>"

#: the producer's findings, each its design's (docs/specs/kernels/producer.md): a CTA's item by two divisions once (its tile, sequence and
#: write head); a level-side's plane addressed in 64 bits (a head's and a tile's products once a job: the planes the plan admits pass 2^31 bytes);
#: a tied read head's copy reading back the lane's own stored words and the tickets' counts once a launch (the loads in and behind a trip); the
#: joins of a lane's own stores once a job (quad lane 0's scales, lane 0's live count, the gain's quad lanes, the share's last tokens)
_ITEM = "a CTA's item, once: its tile, sequence and write head by two divisions of its index (docs/specs/kernels/producer.md)"
_WIDE = "a level-side's tile address in 64 bits, the head's and the tile's products once a job: the planes the plan admits pass 2^31 bytes (docs/specs/kernels/producer.md)"
_LOADS = "a tied read head's copy reads back the lane's own stored line words, one round trip a tied head a job, and the tickets read the counts once a launch (docs/specs/kernels/producer.md)"
_JOINS = "a lane's own stores once a job: quad lane 0's scales, lane 0's live count, the gain's quad lanes, the share's last-token guards (docs/specs/kernels/producer.md)"

PRODUCE_DECLARATIONS = [
    arm_declaration("expansion_integer_division", 2, _ITEM, arch = "sm_90a"),
    arm_declaration("expansion_wide_integer", 32, _WIDE, where = {"lo": [0]}, arch = "sm_90a"),
    arm_declaration("expansion_wide_integer", 33, _WIDE, where = {"lo": [1]}, arch = "sm_90a"),
    arm_declaration("load_in_trip", 62, _LOADS, where = {"lo": [0]}, arch = "sm_90a"),
    arm_declaration("load_in_trip", 124, _LOADS, where = {"lo": [1]}, arch = "sm_90a"),
    arm_declaration("load_behind_load", 57, _LOADS, where = {"lo": [0]}, arch = "sm_90a"),
    arm_declaration("load_behind_load", 119, _LOADS, where = {"lo": [1]}, arch = "sm_90a"),
    arm_declaration("loop_convergence", 22, _JOINS, where = {"lo": [0]}, arch = "sm_90a"),
    arm_declaration("loop_convergence", 24, _JOINS, where = {"lo": [1]}, arch = "sm_90a"),
]

#: THE STAMPED VARIANT'S, each in place of the shipped one of the same rule and arms (docs/specs/measurement/stamps.md): warpline's cursor stamps in the
#: kernel change the compiler's code, and more of the tile address's products are expanded (measured: 48, against 33 shipped); the kernel holds no spill
#: and no stack frame, as the shipped one: a math warp's cursor is parked in its shared slot (the `CursorSlots` tile) between its stamps
PRODUCE_STAMPED_DECLARATIONS = [
    arm_declaration("expansion_wide_integer", 48, _WIDE + "; the stamped variant's phase stamps change the compiler's code: more of the same products " +
                                                   "(docs/specs/measurement/stamps.md)", where = {"lo": [1]}, arch = "sm_90a"),
]
