"""THE CARRY'S ARM KEY, arms, kernel and declarations (docs/specs/kernels/carry.md). An arm is a compiled form: the call's levels, 1 to 4 (the
ruling: every pattern at depth 1-4, its levels addressed at compile time), the CTA's channel share, the window (a form parameter,
docs/specs/kernels/window.md) and whether it carries a state (a stateless call runs a form with no state I/O, docs/specs/state/format.md),
each a row in canonical order, its index the row's. Its rows are not written by hand: they are what `prefill_arms.h`'s `carry_reach` reaches
over the prefill's descriptors (hardware/kernels/prefill/descriptors), which `arms_gen` writes and `bazel/arm_rows.py` commits as the
generated block below (`//csrc/fsla:carry_arms` fails when they differ, `bazel run //csrc/fsla:carry_arms_update` writes them); a descriptor
no arm covers fails the build. Each arm is its own unit (bazel/arms.bzl's `arm_family` with `unit`): the arm header `carry_arm.cuh` defines
its kernel and launch, and the op's host half (`carry.cu`) dispatches the arm the matcher picks from the call's descriptor over the
selection header's arm set (`arm_switch`).
"""

load("//bazel:arms.bzl", "arm_declaration")

CARRY_KEY = ("levels", "share", "window", "state")

# BEGIN GENERATED: bazel/arm_rows.py
#: THE ARMS, GENERATED: what `arms_gen` evaluates the carry matcher into over its kernels' descriptors (hardware/kernels/),
#: a row a line in canonical order, its index the row's. Never edited by hand: `//csrc/fsla:carry_arms` fails when they differ,
#: `bazel run //csrc/fsla:carry_arms_update` writes them
CARRY_ARMS = [
    [1, 32, 1024, 0],  # levels=1, share=32, window=1024, state=0
    [1, 32, 1024, 1],  # levels=1, share=32, window=1024, state=1
    [1, 64, 1024, 0],  # levels=1, share=64, window=1024, state=0
    [1, 64, 1024, 1],  # levels=1, share=64, window=1024, state=1
    [2, 32, 1024, 0],  # levels=2, share=32, window=1024, state=0
    [2, 32, 1024, 1],  # levels=2, share=32, window=1024, state=1
    [2, 64, 1024, 0],  # levels=2, share=64, window=1024, state=0
    [2, 64, 1024, 1],  # levels=2, share=64, window=1024, state=1
    [3, 32, 1024, 0],  # levels=3, share=32, window=1024, state=0
    [3, 32, 1024, 1],  # levels=3, share=32, window=1024, state=1
    [3, 64, 1024, 0],  # levels=3, share=64, window=1024, state=0
    [3, 64, 1024, 1],  # levels=3, share=64, window=1024, state=1
    [4, 32, 1024, 0],  # levels=4, share=32, window=1024, state=0
    [4, 32, 1024, 1],  # levels=4, share=32, window=1024, state=1
    [4, 64, 1024, 0],  # levels=4, share=64, window=1024, state=0
    [4, 64, 1024, 1],  # levels=4, share=64, window=1024, state=1
]

#: each field's values over the arms
CARRY_DOMAINS = {"levels": [1, 2, 3, 4], "share": [32, 64], "window": [1024], "state": [0, 1]}
# END GENERATED: bazel/arm_rows.py

#: the arm's kernel, as the toolkit demangles its name up to the parameter list, with its template arguments the key's fields (`@field@`) and the
#: architecture's compute capability (`@cc@`): bazel/arms.bzl generates each arm's exact pattern from it, which the SASS gate holds the binary to
#: (every arm carried once) and every declaration below is stated over
CARRY_KERNEL = "fsla::carry::detail::carry_cta_kernel<fsla::arch::BuildTag<fsla::arch::Build{(int)@cc@}>, (int)@levels@, (int)@share@, (int)@window@, (int)@state@>"

#: the arms' declarations (`arm_declaration`: a rule, the count an arm's kernel may keep, why), an arm at a time where the arms differ
#: (docs/specs/kernels/carry.md). THE CTA IS COMPILED IN TWO FORMS, the head's first slice's with the den and every other slice's without (a uniform
#: switch on the slice at the kernel's entry, docs/specs/kernels/carry-carve.md#channel-share): a count over the kernel is the two forms' sum
_FORMS = "; the CTA's two forms, the den's slice and the others (docs/specs/kernels/carry-carve.md#channel-share), each carrying them"
_STEPS = ("the folds' issue loops: a slot's count exits and the uniform switch to an issue's block of accumulators, and the consumers' branches on " +
          "a slot's word (its tile, its tile's last, the window's end), and the consumers' suspending full waits (`try_wait`'s retry) " +
          "(docs/specs/kernels/carry-readout.md)" + _FORMS)
_LOOPS = ("the supply's listing and copy loops, the slots' waits and its held hand-over, the folds' and the readout's slot loops to the window's end " +
          "(docs/specs/kernels/carry.md)" + _FORMS)
_SPILL = ("the den's form of the fold (the head's first slice: a block's den 2 registers more, 8 at the 64-channel share, 16 at 32) at depth 3 " +
          "and 4: the slot loop's control and the expansion's lanes' offsets past the fold's line (184 at the 64-channel share, 192 at 32), a few " +
          "values reloaded a slot or a window; and a share-32 readout's tile facts past its 64 at depth 4 -- the phases that pass their line, " +
          "docs/specs/kernels/carry.md#register-budget" + _FORMS)
_STATE_WIDE = ("the state's pages' addresses (`gather_wide`, a 32-by-32 multiply onto a 64-bit base), a row's page a block at entry and exit " +
               "(docs/specs/state/page.md)" + _FORMS)
_VALUES_WIDE = ("the value lines' rows at the head's stride (`gather_wide`, the call's 2 d_v bytes, a 32-by-32 multiply onto a 64-bit base), a " +
                "token's line a copy (docs/specs/kernels/carry-supply.md)" + _FORMS)
_TABLE_WIDE = ("the supply's level table, once a call: a masked level's range words' address (`gather_wide`, a 32-by-32 multiply onto the " +
               "workspace's 64-bit base), its add scheduled apart from the multiply at depth 3 and 4 (docs/specs/kernels/carry-supply.md)")
_WIDE = (_STATE_WIDE + "; " + _VALUES_WIDE + "; " + _TABLE_WIDE, _VALUES_WIDE + "; " + _TABLE_WIDE)


#: THE COUNTS, read from the built kernels' static manifests
#: (`fsla_cu13/sass_gate.sm_90a.units/carry_arm_<i>.pic.manifest.json`). NO ARM OF DEPTH 1 OR 2 KEEPS A STACK FRAME OR A SPILL but the stateful
#: share-32 depth 2 (8 bytes); depth 3 and 4 keep 16 to 32 bytes, the den's form of the fold (_SPILL)
#: the arms that keep a stack frame (the declarations below)
_SPILLED = [(2, 32, 1), (3, 32, 0), (3, 32, 1), (3, 64, 0), (3, 64, 1), (4, 32, 0), (4, 32, 1), (4, 64, 0), (4, 64, 1)]
_WIDE_COUNTS = {(1, 32, 1): 24, (1, 64, 1): 10, (2, 32, 1): 30, (2, 64, 1): 10, (3, 32, 0): 2, (3, 32, 1): 23, (3, 64, 0): 5,
                (3, 64, 1): 30, (4, 32, 0): 6, (4, 32, 1): 67, (4, 64, 0): 3, (4, 64, 1): 23}


#: the arms' steps' branches
_SHIPPED_BRANCHES = {(l, s, st): (272 if s == 32 else 176) + 8 * (l // 3) for l, s, _w, st in CARRY_ARMS}

def _by_arm(rule, counts, reason):
    """A declaration an arm of `counts` (`{(levels, share, state): count}`), each its kernel's count as the build reads it (its unit's static
    manifest); an arm of count 0, or absent, declares none (the gate refuses a declaration no place it names has). `reason` a string, or a pair
    (the stateful arms', the stateless')."""
    return [
        arm_declaration(
            rule,
            n,
            reason if type(reason) == "string" else reason[0 if state else 1],
            where = {"levels": [levels], "share": [share], "state": [state]},
            arch = "sm_90a",
        )
        for (levels, share, state), n in sorted(counts.items())
        if n > 0
    ]


#: the arms' declarations (`arm_declaration`: a rule, the count an arm's kernel may keep, why), read from the built kernels' static manifests,
#: an arm's own where the arms differ (above: the counts)
CARRY_DECLARATIONS = [
    arm_declaration("loop_convergence", 372, _LOOPS, arch = "sm_90a"),
] + _by_arm("step_branches", _SHIPPED_BRANCHES, _STEPS) + \
    _by_arm("expansion_wide_integer", _WIDE_COUNTS, _WIDE) + \
    _by_arm("register_spill", {(levels, share, state): 1 for levels, share, state in _SPILLED}, _SPILL) + \
    _by_arm("stack_memory", {(2, 32, 1): 8, (3, 32, 0): 16, (3, 32, 1): 24, (3, 64, 0): 16}, _SPILL) + _by_arm("stack_memory", {(3, 64, 1): 24,
        (4, 32, 0): 32, (4, 32, 1): 32, (4, 64, 0): 32, (4, 64, 1): 32}, _SPILL)

#: THE STAMPED VARIANT'S, each in place of the shipped one of the same rule and arm (docs/specs/measurement/stamps.md): the launch's two marks, each
#: role's phase stamp and its probe's groups inside the role (the cursor taken back from its slot and parked again: a warp collective each, a
#: branch on the row's room) change the compiler's code -- the stack frames, the spills, the 64-bit multiplies, the loops' collectives and the
#: steps' branches differ (its units' static manifests); an arm whose count differs from the shipped one's is declared again, 0 where it has none
_MARKS = "; the stamped variant's marks change the compiler's code (docs/specs/measurement/stamps.md)"
#: the shipped arms' stack frames, as declared above
_SHIPPED_STACK = {(2, 32, 1): 8, (3, 32, 0): 16, (3, 32, 1): 24, (3, 64, 0): 16, (3, 64, 1): 24, (4, 32, 0): 32, (4, 32, 1): 32, (4, 64, 0): 32,
                  (4, 64, 1): 32}
_STAMPED_STACK = {(1, 32, 0): 24, (1, 32, 1): 24, (1, 64, 0): 24, (1, 64, 1): 40, (2, 32, 0): 32, (2, 32, 1): 32, (2, 64, 0): 24, (2, 64, 1): 40,
                  (3, 32, 0): 48, (3, 32, 1): 48, (3, 64, 0): 48, (3, 64, 1): 64, (4, 32, 0): 64, (4, 32, 1): 64, (4, 64, 0): 64, (4, 64, 1): 64}
_STAMPED_WIDE = {(1, 32, 0): 2, (1, 32, 1): 42, (1, 64, 0): 6, (1, 64, 1): 14, (2, 32, 0): 2, (2, 32, 1): 41, (2, 64, 0): 4, (2, 64, 1): 19,
                 (3, 32, 0): 5, (3, 32, 1): 60, (3, 64, 0): 6, (3, 64, 1): 62, (4, 32, 0): 19, (4, 32, 1): 79, (4, 64, 0): 4, (4, 64, 1): 57}
#: the stamped variant's steps' branches: the probe's room branch in each fold slot's loop, both forms
_STAMPED_BRANCHES = {arm: n + 24 for arm, n in _SHIPPED_BRANCHES.items()}
#: the loops' unproven convergence, every arm's: the shipped arms' 372 and the stamped variant's, its probe's collectives in the roles' loops
_STAMPED_CONVERGENCE = 1020

def _in_place(rule, shipped, stamped, reason):
    """The stamped variant's declarations of `rule`: an arm whose count in `stamped` differs from `shipped`'s, at the stamped count (0: none)."""
    return [
        arm_declaration(
            rule,
            stamped.get(arm, 0),
            (reason if type(reason) == "string" else reason[0 if arm[2] else 1]) + _MARKS,
            where = {"levels": [arm[0]], "share": [arm[1]], "state": [arm[2]]},
            arch = "sm_90a",
        )
        for arm in sorted({a: True for a in list(shipped) + list(stamped)})
        if stamped.get(arm, 0) != shipped.get(arm, 0)
    ]

CARRY_STAMPED_DECLARATIONS = _in_place("stack_memory", _SHIPPED_STACK, _STAMPED_STACK, _SPILL) + \
    _in_place("register_spill", {k: 1 for k in _SPILLED}, {k: 1 for k in _STAMPED_STACK}, _SPILL) + \
    _in_place("expansion_wide_integer", _WIDE_COUNTS, _STAMPED_WIDE, _WIDE) + \
    _in_place("step_branches", _SHIPPED_BRANCHES, _STAMPED_BRANCHES, _STEPS) + \
    [arm_declaration("loop_convergence", _STAMPED_CONVERGENCE, _LOOPS + _MARKS, arch = "sm_90a")]
