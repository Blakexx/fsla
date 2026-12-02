"""THE CARRY'S ARM KEY, arms, kernel and declarations (docs/specs/kernels/carry.md). An arm is a compiled form: the call's levels, 1 to 4 (the
ruling: every pattern at depth 1-4, its levels addressed at compile time), the CTA's channel share, the window (a form parameter,
docs/specs/kernels/window.md) and whether it carries a state (a stateless call runs a form with no state I/O, docs/specs/state/format.md), each a
row in canonical order, its index the row's. Each arm is its own unit (bazel/arms.bzl's `arm_family` with
`unit`): the arm header `carry_arm.cuh` defines its kernel and launch, and the op's host half (`carry.cu`) dispatches over the selection header's
arm set (`arm_switch`).
"""

load("//bazel:arms.bzl", "arm_declaration")

CARRY_KEY = ("levels", "share", "window", "state")

#: the arms: a call of 1, 2, 3 or 4 levels at the 32- and the 64-channel share (the head padded to its 32-channel group matched 1:1, a wider head
#: in slices of 64: docs/specs/kernels/carry-carve.md#channel-share) and the window of 1,024, stateless and carrying a state; the domain each
#: field takes
CARRY_ARMS = [[levels, share, 1024, state] for levels in (1, 2, 3, 4) for share in (32, 64) for state in (0, 1)]
CARRY_DOMAINS = {"levels": [1, 2, 3, 4], "share": [32, 64], "window": [1024], "state": [0, 1]}

#: the arm's kernel, as the toolkit demangles its name up to the parameter list, with its template arguments the key's fields (`@field@`) and the
#: architecture's compute capability (`@cc@`): bazel/arms.bzl generates each arm's exact pattern from it, which the SASS gate holds the binary to
#: (every arm carried once) and every declaration below is stated over
CARRY_KERNEL = "fsla::carry::detail::carry_cta_kernel<fsla::arch::BuildTag<fsla::arch::Build{(int)@cc@}>, (int)@levels@, (int)@share@, (int)@window@, (int)@state@>"

#: the arms' declarations (`arm_declaration`: a rule, the count every arm's kernel may keep, why), each the largest count over the arms it covers
#: (docs/specs/kernels/carry.md). THE CTA IS COMPILED IN TWO FORMS, the head's first slice's with the den and every other slice's without (a uniform
#: switch on the slice at the kernel's entry, docs/specs/kernels/carry-carve.md#channel-share): a count over the kernel is the two forms' sum
_FORMS = "; the CTA's two forms, the den's slice and the others (docs/specs/kernels/carry-carve.md#channel-share), each carrying them"
_STEPS = ("the folds' issue loops: a slot's count exits and the uniform switch to an issue's block of accumulators, and the consumers' branches on " +
          "a slot's word (its tile, its tile's last, the window's end) (docs/specs/kernels/carry-readout.md)" + _FORMS)
_LOOPS = ("the supply's listing and copy loops, the slots' waits and its held hand-over, the folds' and the readout's slot loops to the window's end " +
          "(docs/specs/kernels/carry.md)" + _FORMS)
_SPILL = ("the generic expansion's per-level offsets and a role's call facts pass the fold's 184 registers (a few values across the fold's setup and its " +
          "tiles' shifts) and, at depth 3 and 4, the readout's 80 (its tile's facts): local reloads beside the steps, owed to the climb's register " +
          "budget a phase (docs/specs/kernels/carry.md)" + _FORMS)
_STATE = ("a stateful form's load of its box at entry and store at exit (a block's 34 values a thread, its page addresses, its slice's channels): " +
          "spilled around the fold's setup and exit, once a call, beside the fold's state (docs/specs/kernels/carry.md)" + _FORMS)
_STATE_WIDE = ("the state's pages' addresses (`gather_wide`, a 32-by-32 multiply onto a 64-bit base), a row's page a block at entry and exit " +
               "(docs/specs/state/page.md)" + _FORMS)
_VALUES_WIDE = ("the value lines' rows at the head's stride (`gather_wide`, the call's 2 d_v bytes, a 32-by-32 multiply onto a 64-bit base), a " +
                "token's line a copy (docs/specs/kernels/carry-supply.md)" + _FORMS)
_TABLE_WIDE = ("the supply's level table, once a call: a masked level's range words' address (`gather_wide`, a 32-by-32 multiply onto the " +
               "workspace's 64-bit base), its add scheduled apart from the multiply at depth 3 and 4 (docs/specs/kernels/carry-supply.md)")
_MARKS = "; the stamped variant's marks change the compiler's code (docs/specs/measurement/stamps.md)"


def _by_depth(rule, counts, reason, state):
    """A declaration a depth (1 to 4) of the forms of `state`, both shares, `counts` by depth (the larger share's count); a depth of count 0
    declares none."""
    return [
        arm_declaration(rule, n, reason, where = {"levels": [levels], "state": [state]}, arch = "sm_90a")
        for levels, n in zip((1, 2, 3, 4), counts)
        if n > 0
    ]


#: the arms' declarations (`arm_declaration`: a rule, the count an arm's kernel may keep, why), read from the built kernels' static manifests, a
#: depth's the larger of its two shares' counts
CARRY_DECLARATIONS = [
    arm_declaration("loop_convergence", 384, _LOOPS, arch = "sm_90a"),
    arm_declaration("step_branches", 268, _STEPS, where = {"levels": [1, 2]}, arch = "sm_90a"),
    arm_declaration("step_branches", 276, _STEPS, where = {"levels": [3, 4]}, arch = "sm_90a"),
    arm_declaration("register_spill", 1, _SPILL + "; " + _STATE, arch = "sm_90a"),
] + _by_depth("stack_memory", (16, 16, 48, 112), _SPILL, 0) + _by_depth("stack_memory", (280, 288, 296, 304), _STATE + "; " + _SPILL, 1) + \
    _by_depth("expansion_wide_integer", (8, 6, 6, 6), _VALUES_WIDE + "; " + _TABLE_WIDE, 0) + _by_depth("expansion_wide_integer", (30, 17, 22, 92), _STATE_WIDE + "; " + _VALUES_WIDE, 1)

#: THE STAMPED VARIANT'S, each in place of the shipped one of the same rule and arms (docs/specs/measurement/stamps.md): the launch's two marks and
#: each role's phase stamp (the cursor parked across the role's body) change the compiler's code -- the stack frames and the 64-bit multiplies differ
#: (measured)
CARRY_STAMPED_DECLARATIONS = _by_depth("stack_memory", (264, 272, 304, 296), _STATE + _MARKS, 1) + \
    _by_depth("stack_memory", (16, 16, 48, 136), _SPILL + _MARKS, 0) + \
    _by_depth("expansion_wide_integer", (22, 53, 64, 34), _STATE_WIDE + "; " + _VALUES_WIDE + _MARKS, 1) + \
    _by_depth("expansion_wide_integer", (6, 6, 9, 7), _VALUES_WIDE + "; " + _TABLE_WIDE + _MARKS, 0)
