"""THE DECODE FAMILY'S ARM KEY, kernel and declarations (docs/specs/kernels/decode.md). Its arms are not listed here: they are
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
#: the 32 arms (docs/specs/kernels/decode.md)
DECODE_DECLARATIONS = [
    arm_declaration("loop_convergence", 20, "every site's cause read on the desk (docs/specs/kernels/decode.md): the two takes, the visit's first and the walk's (2 each: " +
                                            "the assembler branches around a one-lane global atomic predicated in the instruction), the whole atom's two trip loops " +
                                            "(2 each), and once a visit the lone visit's finish (2), the CTA's sums past its threads (2 a trip: one trip at G 1 to 4's " +
                                            "512 threads; at G 8's 256, 3 trips of G (d_v + 1) = 520 sums at d_v 64, 2 of 264 at d_v 32) and the head's join (2); and at G 8 " +
                                            "and d_v 64, at 1, 3 and 4 levels, the join's outputs, a warp's trips over the 520 sums at 256 threads (2): 14 at G 1, 2 " +
                                            "and 4, 16 at G 8 and d_v 32, 18 to 20 at G 8 and d_v 64"),
    arm_declaration("load_in_trip", 2, "once a head, its last visit: the finish reads its query heads' sums after the join, one round trip"),
]

#: THE STAMPED VARIANT'S declarations, each in place of the shipped one of the same rule and arms (docs/specs/measurement/stamps.md): the visit's three stamps (warpline's
#: cursor, one lane's predicated store) and the launch's marks change the compiler's code, and the arms of G 4 at 2, 3 and 4 levels keep 2 to 4 more loop convergence regions
#: than shipped (16, 18 and 16, measured; every other arm keeps its shipped count or fewer: the G 8 arms' 16 to 20)
DECODE_STAMPED_DECLARATIONS = [
    arm_declaration("loop_convergence", 20, "the shipped sites (above) and, in the arms of G 4 at 2 to 4 levels, 2 to 4 more the stamped variant's visit stamps make: " +
                                            "cause not read on the desk: the count is the build's, measured (docs/specs/measurement/stamps.md); " +
                                            "the largest count over the 32 arms, 20 at G 8 and d_v 64 (its shipped count), 18 at G 4 and 3 levels"),
]
