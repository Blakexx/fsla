"""THE DECODE FAMILY'S ARM KEY, kernel and declarations (docs/internals/decode/decode.md#arms). Its arms are not listed here: they are
what `decode_reach` (`common/plan/decode_launch.h`) reaches over the contract (`hardware/`), which `arms_gen` writes as the rows file `arm_family` reads, an arm's index
its row's in canonical order. The decode step is one hand unit (`decode.cu`) that dispatches over the selection header's arm set, so the
family has no unit of its own (bazel/arms.bzl's `arm_family`, without `unit`).
"""

load("//bazel:arms.bzl", "arm_declaration")

DECODE_KEY = ("d_v", "levels", "decay", "group")

#: the arm's kernel, as the toolkit demangles its name up to the parameter list, with its template arguments the key's fields (`@field@`) and the
#: architecture's compute capability (`@cc@`): bazel/arms.bzl generates each arm's exact pattern from it, which the SASS gate holds the binary to
#: (every arm carried once) and every declaration below is stated over
DECODE_KERNEL = "fsla::decode::detail::decode_step_kernel<denseref::arch::BuildTag<denseref::arch::Build{(int)@cc@}>, (int)@d_v@, (int)@levels@, (bool)@decay@, (int)@group@>"

#: the expansion rule's findings, declared at today's count (every arm shares it) when the rule landed (2026-11-28)
_EXPANSION_REASON = "found when the expansion rule landed (2026-11-28); owed to the expansion sweep, fixed or justified site by site"

#: the arms' declarations (`arm_declaration`: a rule, the count every arm's kernel may keep, why): THE SKELETON'S VISIT LOOP
#: (docs/internals/decode/decode.md#build-order). A visit's first thread claims the next write head from the queue's
#: cursor, its join in the loop (BSSY/BSYNC); and the finish reads its query heads' sums once a visit and writes their
#: outputs, the load read in the trip that issued it -- once a visit, where the walk's positions are the step's trips
DECODE_DECLARATIONS = [
    arm_declaration("loop_convergence", 6, "the skeleton's visit loop: one thread claims the next write head from the queue's cursor"),
    arm_declaration("load_in_trip", 2, "the skeleton's visit loop: the finish reads its query heads' sums once a visit"),
    arm_declaration("expansion_integer_division", 2, _EXPANSION_REASON, arch = "sm_90a"),
    arm_declaration("expansion_float_division", 1, _EXPANSION_REASON, arch = "sm_90a"),
]
