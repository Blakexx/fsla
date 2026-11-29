"""THE DECODE FAMILY'S ARM KEY, kernel and declarations (docs/internals/decode/decode.md#arms). Its arms are not listed here: they are
what `decode_reach` (`common/plan/decode_launch.h`) reaches over the contract (`hardware/`), which `arms_gen` writes as the rows file `arm_family` reads, an arm's index
its row's in canonical order. The decode step is one hand unit (`decode.cu`) that dispatches over the selection header's arm set, so the
family has no unit of its own (bazel/arms.bzl's `arm_family`, without `unit`).
"""

load("//bazel:arms.bzl", "arm_declaration")

DECODE_KEY = ("d_v", "levels", "group")

#: the arm's kernel, as the toolkit demangles its name up to the parameter list, with its template arguments the key's fields (`@field@`) and the
#: architecture's compute capability (`@cc@`): bazel/arms.bzl generates each arm's exact pattern from it, which the SASS gate holds the binary to
#: (every arm carried once) and every declaration below is stated over
DECODE_KERNEL = "fsla::decode::detail::decode_step_kernel<denseref::arch::BuildTag<denseref::arch::Build{(int)@cc@}>, (int)@d_v@, (int)@levels@, (int)@group@>"

#: the arms' declarations (`arm_declaration`: a rule, the count every arm's kernel may keep, why), each the largest count over
#: the 32 arms (docs/internals/decode/decode_kernel.md#sass-read)
DECODE_DECLARATIONS = [
    arm_declaration("loop_convergence", 63, "the visit loop's joins (a visit's first thread claims it, the finish's join and its head's last visit) and the walk's: " +
                                            "a lane's claim of a position, the lane group's and the first lane's header and leaf stores, the trips of a whole atom's " +
                                            "leaves and the stage's and lists' chunk loops; owed to the convergence sweep, each site fixed or justified"),
    arm_declaration("load_in_trip", 4, "once a visit: the stage reads the digits and the scale it loaded (the prologue's one round trip a chunk), and the finish its query heads' sums"),
    arm_declaration("expansion_integer_division", 6, "once a visit: the visit's head and sequence from its ticket (2), and each level's list length's inverse " +
                                                     "`(2^32 - 1) / n + 1` (D), the exact mixed radix's (docs/internals/decode/decode_kernel.md#exact)", arch = "sm_90a"),
    arm_declaration("expansion_wide_integer", 11, "the operand views' 64-bit strides (torch's, a `Span`) in the stage and the plane's 64-bit page address in a unit's resolve; " +
                                                  "owed to the expansion sweep, the views' strides made 32-bit at the entry", arch = "sm_90a"),
    arm_declaration("expansion_float_division", 1, "the head's last visit: an output's `num / (den + eps)`, once a query head's channel", arch = "sm_90a"),
]
