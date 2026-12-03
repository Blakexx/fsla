"""THE PREFILL'S READOUT'S ARM KEY, arms, kernel and declarations (docs/specs/kernels/intra.md#readout). An arm is the call's levels, 1 to 4
(the reader factor's product unrolled at compile time), each a row in canonical order, its index the row's. The value width, the heads and
the tokens are run time. Its rows are not written by hand: they are what `prefill_arms.h`'s `readout_reach` reaches over the prefill's
descriptors (hardware/kernels/prefill/descriptors), which `arms_gen` writes and `bazel/arm_rows.py` commits as the generated block below
(`//csrc/fsla:readout_arms` fails when they differ, `bazel run //csrc/fsla:readout_arms_update` writes them); a descriptor no arm covers
fails the build. Each arm is its own unit (bazel/arms.bzl's `arm_family` with `unit`): the arm header `readout_arm.cuh` defines its kernel
and launch, and the op's host half (`readout.cu`) dispatches the arm the matcher picks from the call's descriptor over the selection
header's arm set (`arm_switch`).
"""

load("//bazel:arms.bzl", "arm_declaration")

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

#: the arm's kernel, as the toolkit demangles its name up to the parameter list, with its template argument the key's field (`@levels@`) and the
#: architecture's compute capability (`@cc@`): bazel/arms.bzl generates each arm's exact pattern from it, which the SASS gate holds the binary to
#: (every arm carried once) and every declaration below is stated over
READOUT_KERNEL = "fsla::readout::detail::readout_kernel<fsla::arch::BuildTag<fsla::arch::Build{(int)@cc@}>, (int)@levels@>"

#: the arms' declarations (`arm_declaration`: a rule, the count an arm's kernel may keep, why), each the largest count over the arms it covers, read
#: from the built kernels' static manifests (docs/specs/kernels/intra.md#readout)
_ENTRY = ("a CTA's tile and read head by one division of its index by the heads, and a thread's first token and step by one division of its " +
          "index by a token's steps, once at the entry (docs/specs/kernels/intra.md#readout)")
_WIDE = ("a tile's first token-head of the planes and its first token of the read head's scales addressed in 64 bits, once at the entry: the " +
         "planes the contract admits pass 2^31 values (docs/specs/kernels/intra.md#readout)")
_STREAM = ("a streaming pass: a trip's loads (its `num` lines, its token's `den` and read scales) are its own, their latency hidden by the SM's " +
           "other warps at full occupancy; a tile is one to four trips at a value width up to 128, too few for a stage-ahead ring " +
           "(docs/specs/kernels/intra.md#readout)")

READOUT_DECLARATIONS = [
    arm_declaration("expansion_integer_division", 2, _ENTRY, arch = "sm_90a"),
] + [
    arm_declaration("load_in_trip", 3 + levels, _STREAM + "; two `num` loads, the `den` and a scale a level", where = {"levels": [levels]}, arch = "sm_90a")
    for levels in [1, 2, 3, 4]
]

#: THE STAMPED VARIANT'S, each in place of the shipped one of the same rule and arms (docs/specs/measurement/stamps.md): its stamps change
#: the compiler's code, the tile's 64-bit addresses kept as wide multiplies
READOUT_STAMPED_DECLARATIONS = [
    arm_declaration("expansion_wide_integer", 4, _WIDE + "; the stamped variant's", arch = "sm_90a"),
]
