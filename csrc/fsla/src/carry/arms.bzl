"""THE CARRY'S ARM KEY, arms, kernel and declarations (docs/specs/kernels/carry.md). An arm is a compiled form: the call's levels, 1 to 4 (the
ruling: every pattern at depth 1-4, its levels addressed at compile time), the CTA's channel share, the window (a form parameter,
docs/specs/kernels/window.md) and whether it carries a state (a stateless call runs a form with no state I/O, docs/specs/state/format.md), each a
row in canonical order, its index the row's. Each arm is its own unit (bazel/arms.bzl's `arm_family` with
`unit`): the arm header `carry_arm.cuh` defines its kernel and launch, and the op's host half (`carry.cu`) dispatches over the selection header's
arm set (`arm_switch`).
"""

load("//bazel:arms.bzl", "arm_declaration")

CARRY_KEY = ("levels", "share", "window", "state")

#: the arms: a call of 1, 2, 3 or 4 levels at the 64-channel share and the window of 1,024, stateless and carrying a state; the domain each field
#: takes
CARRY_ARMS = [[levels, 64, 1024, state] for levels in (1, 2, 3, 4) for state in (0, 1)]
CARRY_DOMAINS = {"levels": [1, 2, 3, 4], "share": [64], "window": [1024], "state": [0, 1]}

#: the arm's kernel, as the toolkit demangles its name up to the parameter list, with its template arguments the key's fields (`@field@`) and the
#: architecture's compute capability (`@cc@`): bazel/arms.bzl generates each arm's exact pattern from it, which the SASS gate holds the binary to
#: (every arm carried once) and every declaration below is stated over
CARRY_KERNEL = "fsla::carry::detail::carry_cta_kernel<denseref::arch::BuildTag<denseref::arch::Build{(int)@cc@}>, (int)@levels@, (int)@share@, (int)@window@, (int)@state@>"

#: the arms' declarations (`arm_declaration`: a rule, the count every arm's kernel may keep, why), each the largest count over the arms it covers
#: (docs/specs/kernels/carry.md)
_STEPS = "the folds' issue loops: a slot's count exits and the uniform switch to an issue's block of accumulators (docs/specs/kernels/carry-readout.md)"
_LOOPS = "the supply's listing and copy loops and the slots' waits, the folds' and the readout's slot loops (docs/specs/kernels/carry.md)"
_SPILL = ("the generic expansion's per-level offsets and a role's call facts pass the fold's 184 registers (a few values across the fold's setup and its " +
          "tiles' shifts) and, at depth 3 and 4, the readout's 80 (its tile's facts): local reloads beside the steps, owed to the climb's register " +
          "budget a phase (docs/specs/kernels/carry.md)")
_WIDE = ("a tile's range words' addresses (level_tile's `gather_wide`, a 32-by-32 multiply onto a 64-bit base), once a tile a level: at depth 3 and 4 " +
         "the compiler splits the add from the multiply (docs/specs/kernels/carry-supply.md)")

_STATE = ("a stateful form's load of its box at entry and store at exit (a block's 34 values a thread, its page addresses): spilled around the " +
          "fold's setup and exit, once a call, beside the fold's state (docs/specs/kernels/carry.md)")
_STATE_WIDE = "the state's pages' addresses (`gather_wide`, a 32-by-32 multiply onto a 64-bit base), a row's page a block at entry and exit (docs/specs/state/page.md)"


def _stateful(rule, counts, reason):
    """A declaration a depth of the stateful forms, `counts` by depth (1 to 4)."""
    return [arm_declaration(rule, n, reason, where = {"levels": [levels], "state": [1]}, arch = "sm_90a") for levels, n in zip((1, 2, 3, 4), counts)]


CARRY_DECLARATIONS = [
    arm_declaration("step_branches", 62, _STEPS, arch = "sm_90a"),
    arm_declaration("loop_convergence", 164, _LOOPS, arch = "sm_90a"),
    arm_declaration("expansion_wide_integer", 2, _WIDE, where = {"levels": [3], "state": [0]}, arch = "sm_90a"),
    arm_declaration("expansion_wide_integer", 3, _WIDE, where = {"levels": [4], "state": [0]}, arch = "sm_90a"),
    arm_declaration("stack_memory", 16, _SPILL, where = {"levels": [2], "state": [0]}, arch = "sm_90a"),
    arm_declaration("stack_memory", 56, _SPILL, where = {"levels": [3], "state": [0]}, arch = "sm_90a"),
    arm_declaration("stack_memory", 80, _SPILL, where = {"levels": [4], "state": [0]}, arch = "sm_90a"),
    arm_declaration("register_spill", 1, _SPILL, where = {"levels": [2, 3, 4], "state": [0]}, arch = "sm_90a"),
    arm_declaration("register_spill", 1, _STATE, where = {"state": [1]}, arch = "sm_90a"),
] + _stateful("expansion_wide_integer", (6, 9, 5, 12), _STATE_WIDE + "; " + _WIDE) + _stateful("stack_memory", (208, 216, 200, 216), _STATE + "; " + _SPILL)

#: THE STAMPED VARIANT'S, each in place of the shipped one of the same rule and arms (docs/specs/measurement/stamps.md): the launch's two marks change
#: the compiler's code: at depth 3 and 4 the stamped kernel keeps two more loop convergence regions, at depth 4 more of its stack, and at depth 3
#: no 64-bit multiply (measured)
_MARKS = "; the stamped variant's marks change the compiler's code (docs/specs/measurement/stamps.md)"

CARRY_STAMPED_DECLARATIONS = [
    arm_declaration("expansion_wide_integer", 0, "the stamped variant's: see CARRY_DECLARATIONS", where = {"levels": [3], "state": [0]}, arch = "sm_90a"),
    arm_declaration("loop_convergence", 166, _LOOPS + _MARKS, where = {"levels": [3, 4]}, arch = "sm_90a"),
    arm_declaration("stack_memory", 248, _SPILL + _MARKS, where = {"levels": [4], "state": [0]}, arch = "sm_90a"),
] + _stateful("expansion_wide_integer", (2, 5, 6, 13), _STATE_WIDE + _MARKS) + _stateful("stack_memory", (232, 224, 224, 328), _STATE + _MARKS)
