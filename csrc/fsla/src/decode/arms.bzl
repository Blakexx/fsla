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
    arm_declaration("loop_convergence", 14, "every site's cause read on the desk (docs/internals/decode/decode_kernel.md#convergence): the walk's two claims (2 each: " +
                                            "the assembler wraps a one-lane global atomic, aggregated over the warp, in a convergence region however it is written), " +
                                            "a whole written atom's trip loop (2), and once a visit the term table's warp (2, the arms of G > 1 and D 2 to 4), " +
                                            "the CTA's sums past its threads (2 a trip of 512), the head's join (2) and its last visit (2)"),
    arm_declaration("load_in_trip", 2, "once a head, its last visit: the finish reads its query heads' sums after the join, one round trip"),
]
