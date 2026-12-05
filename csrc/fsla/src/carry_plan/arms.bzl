"""THE PLANNING LAUNCH'S ARM KEY, arms, kernel and declarations (docs/specs/kernels/planning-launch.md). An arm is the call's levels, 1 to 4
(the ruling: every pattern at depth 1-4, its levels addressed at compile time), each a row in canonical order, its index the row's. Its rows
are not written by hand: they are what `prefill_arms.h`'s `carry_plan_reach` reaches over the prefill's descriptors
(hardware/kernels/prefill/descriptors), which `arms_gen` writes and `bazel/arm_rows.py` commits as the generated block below
(`//csrc/fsla:carry_plan_arms` fails when they differ, `bazel run //csrc/fsla:carry_plan_arms_update` writes them); a descriptor no arm
covers fails the build. Each arm is its own unit (bazel/arms.bzl's `arm_family` with `unit`): the arm header `carry_plan_arm.cuh` defines
its kernel and launch, and the op's host half (`carry_plan.cu`) dispatches the arm the matcher picks from the call's descriptor over the
selection header's arm set (`arm_switch`).
"""

load("//bazel:arms.bzl", "arm_declaration")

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

#: the arm's kernel, as the toolkit demangles its name up to the parameter list, with its template argument the key's field (`@levels@`) and the
#: architecture's compute capability (`@cc@`): bazel/arms.bzl generates each arm's exact pattern from it, which the SASS gate holds the binary to
#: (every arm carried once) and every declaration below is stated over
CARRY_PLAN_KERNEL = "fsla::carry_plan::detail::carry_plan_kernel<fsla::arch::BuildTag<fsla::arch::Build{(int)@cc@}>, (int)@levels@>"

#: the arms' declarations (`arm_declaration`: a rule, the count every arm's kernel may keep, why): the work function's 64-bit counts (`carry_product`'s
#: leaves, the binomial's trials), the one text the host's search shares, up to eight at three and four levels (none at one and two); and
#: the writers' spin on the search's flag, a load read in its own trip by construction
CARRY_PLAN_DECLARATIONS = [
    arm_declaration("expansion_wide_integer", 8, "the work function's 64-bit counts (carry_product's leaves, the binomial's trials): one text with the " +
                                                 "host's search, a few a box, not a step (docs/specs/kernels/planning-launch.md)",
                    where = {"levels": [3, 4]}, arch = "sm_90a"),
    arm_declaration("load_in_trip", 1, "a writer's one thread spins on the search's flag (ld.acquire.gpu, a nanosleep a trip): the load is the wait " +
                                       "(docs/specs/kernels/planning-launch.md)", arch = "sm_90a"),
]

#: THE STAMPED VARIANT'S, each in place of the shipped one of the same rule and arms (docs/specs/measurement/stamps.md): its warps' phase stamps change
#: the compiler's code; the work function's counts keep no 64-bit expansion at one and two levels, the three- and four-level arms' kept
CARRY_PLAN_STAMPED_DECLARATIONS = [
    arm_declaration("expansion_wide_integer", 8, "the work function's 64-bit counts (carry_product's leaves, the binomial's trials), the stamped " +
                                                 "variant's at three and four levels (docs/specs/measurement/stamps.md)",
                    where = {"levels": [3, 4]}, arch = "sm_90a"),
]
