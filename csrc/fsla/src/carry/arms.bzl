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
CARRY_KERNEL = "fsla::carry::detail::carry_cta_kernel<fsla::arch::BuildTag<fsla::arch::Build{(int)@cc@}>, (int)@levels@, (int)@share@, (int)@window@, (int)@state@>"

#: the arms' declarations (`arm_declaration`: a rule, the count every arm's kernel may keep, why), each the largest count over the arms it covers
#: (docs/specs/kernels/carry.md)
_STEPS = ("the folds' issue loops: a slot's count exits and the uniform switch to an issue's block of accumulators, and the consumers' branches on " +
          "a slot's word (its tile, its tile's last, the window's end) (docs/specs/kernels/carry-readout.md)")
_LOOPS = ("the supply's listing and copy loops, the slots' waits and its held hand-over, the folds' and the readout's slot loops to the window's end " +
          "(docs/specs/kernels/carry.md)")
_SPILL = ("the generic expansion's per-level offsets and a role's call facts pass the fold's 184 registers (a few values across the fold's setup and its " +
          "tiles' shifts) and, at depth 3 and 4, the readout's 80 (its tile's facts): local reloads beside the steps, owed to the climb's register " +
          "budget a phase (docs/specs/kernels/carry.md)")
_STATE = ("a stateful form's load of its box at entry and store at exit (a block's 34 values a thread, its page addresses): spilled around the " +
          "fold's setup and exit, once a call, beside the fold's state (docs/specs/kernels/carry.md)")
_STATE_WIDE = ("the state's pages' addresses (`gather_wide`, a 32-by-32 multiply onto a 64-bit base), a row's page a block at entry and exit " +
               "(docs/specs/state/page.md)")
_TABLE_WIDE = ("the supply's level table, once a call: a masked level's range words' address (`gather_wide`, a 32-by-32 multiply onto the " +
               "workspace's 64-bit base), its add scheduled apart from the multiply at depth 3 and 4 (docs/specs/kernels/carry-supply.md)")
_MARKS = "; the stamped variant's marks change the compiler's code (docs/specs/measurement/stamps.md)"


def _by_depth(rule, counts, reason, state):
    """A declaration a depth (1 to 4) of the forms of `state`, `counts` by depth; a depth of count 0 declares none."""
    return [
        arm_declaration(rule, n, reason, where = {"levels": [levels], "state": [state]}, arch = "sm_90a")
        for levels, n in zip((1, 2, 3, 4), counts)
        if n > 0
    ]


#: the arms' declarations (`arm_declaration`: a rule, the count an arm's kernel may keep, why), read from the built kernels' static manifests
CARRY_DECLARATIONS = [
    arm_declaration("loop_convergence", 188, _LOOPS, arch = "sm_90a"),
    arm_declaration("step_branches", 86, _STEPS, where = {"levels": [1, 2]}, arch = "sm_90a"),
    arm_declaration("step_branches", 90, _STEPS, where = {"levels": [3, 4]}, arch = "sm_90a"),
    arm_declaration("register_spill", 1, _SPILL + "; " + _STATE, arch = "sm_90a"),
] + _by_depth("stack_memory", (8, 8, 16, 104), _SPILL, 0) + _by_depth("stack_memory", (160, 136, 136, 184), _STATE + "; " + _SPILL, 1) + \
    _by_depth("expansion_wide_integer", (6, 5, 11, 7), _STATE_WIDE, 1) + _by_depth("expansion_wide_integer", (0, 0, 1, 1), _TABLE_WIDE, 0)

#: THE STAMPED VARIANT'S, each in place of the shipped one of the same rule and arms (docs/specs/measurement/stamps.md): the launch's two marks and
#: each role's phase stamp (the cursor parked across the role's body) change the compiler's code -- the stack frames and the 64-bit multiplies differ
#: (measured)
_STAMP_STATE = "the stamped variant's, a stateful form's: see CARRY_DECLARATIONS"
CARRY_STAMPED_DECLARATIONS = _by_depth("stack_memory", (152, 144, 128, 200), _STATE + _MARKS, 1) + _by_depth("stack_memory", (0, 0, 0, 120), _SPILL + _MARKS, 0) + \
    _by_depth("expansion_wide_integer", (14, 4, 8, 9), _STATE_WIDE + _MARKS, 1) + \
    _by_depth("expansion_wide_integer", (0, 0, 0, 2), "the stamped variant's depth-4 stateless form: the generic expansion's per-level offsets (a 64-bit multiply of two 32-bit places) move with the stamps" + _MARKS, 0) + \
    [arm_declaration("expansion_wide_integer", 0, "the stamped variant's depth-3 stateless form keeps the level table's address one wide multiply-add" + _MARKS,
                     where = {"levels": [3], "state": [0]}, arch = "sm_90a")]
