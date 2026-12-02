"""THE INTRA'S ARM KEY, arms, kernel and declarations (docs/specs/kernels/intra.md). An arm is a compiled form: the call's value channels, a
multiple of 8 up to 128 (the value step's N, the slices' accumulators: docs/specs/kernels/intra.md#whole-width), and the window (a form
parameter, docs/specs/kernels/window.md), each a row in canonical order, its index the row's. The depth, the level widths and the read heads a
write head are run time. Each arm is its own unit (bazel/arms.bzl's `arm_family` with `unit`): the arm header `intra_arm.cuh` defines its
kernel and launch, and the op's host half (`intra.cu`) dispatches over the selection header's arm set (`arm_switch`).
"""

load("//bazel:arms.bzl", "arm_declaration")

INTRA_KEY = ("channels", "window")

#: the arms: every value width of 8 to 128 channels in eights at the window of 1,024; the domain each field takes
INTRA_ARMS = [[channels, 1024] for channels in range(8, 129, 8)]
INTRA_DOMAINS = {"channels": list(range(8, 129, 8)), "window": [1024]}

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
    arm_declaration("loop_convergence", 8, _LOOPS, where = {"channels": list(range(8, 65, 8))}, arch = "sm_90a"),
    arm_declaration("loop_convergence", 12, _LOOPS + "; two slices' value chunks", where = {"channels": list(range(72, 129, 8))}, arch = "sm_90a"),
    arm_declaration("step_branches", 6, _STEPS, arch = "sm_90a"),
    arm_declaration("step_conversion", 64, _CONVERT, arch = "sm_90a"),
]

_STAMPED_JOIN = ("; the stamped variant's piece issue stamp after the producer's lane-0 copies in its chunk loop, which rejoins them there: one more " +
                 "join, its count the build's, measured (docs/specs/measurement/stamps.md)")

#: THE STAMPED VARIANT'S, each in place of the shipped one of the same rule and arms (docs/specs/measurement/stamps.md)
INTRA_STAMPED_DECLARATIONS = [
    arm_declaration("loop_convergence", 10, _LOOPS + _STAMPED_JOIN, where = {"channels": list(range(8, 65, 8))}, arch = "sm_90a"),
    arm_declaration("loop_convergence", 14, _LOOPS + "; two slices' value chunks" + _STAMPED_JOIN, where = {"channels": list(range(72, 129, 8))},
                    arch = "sm_90a"),
]
