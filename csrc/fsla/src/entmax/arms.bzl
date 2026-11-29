"""THE PRODUCER'S SOLVES' ARM FAMILIES, one for each kernel (`factor.cu`; docs/internals/entmax/entmax.md#the-contract). A family's arms are not listed
here: they are what `entmax_reach` (`common/plan/entmax_launch.h`) reaches over the kernel's contract (`hardware/kernels/<kernel>/`), which `arms_gen` writes as the
rows file `arm_family` reads, an arm's index its row's in canonical order. The key is the kernel's template arguments the arm fixes, named as the kernel names them: `lw` (the lane width), `ipt` (the
items a thread), `alpha15` (the two kernels that have an alpha: 1 for alpha 1.5, 0 for 2.0) and each plane's element type as the code `common/plan/entmax_launch.h`
states (0 fp32, 1 bf16; the contracts hold bf16 alone), which `ENTMAX_SPELLINGS` spells as the type in the kernel's name.

Each instantiation keeps what its SASS shows on sm_90a today, a cap and never more: the findings of the two checker rules the gate applies to every function,
which the solves' instantiations predate (docs/internals/tools/sass_gate.md#declarations), fixed at the family's Hopper rewrite -- but for the factor
backward's, whose reason is its own (`_REASON`), and the softmax backward, which has none. A row below is
`[lane, items, alpha15, logit, value, load_in_trip, loop_convergence]` (without `alpha15` for the softmax kernels), one arm each; an arm with no row is clean of both rules.
"""

load("//bazel:arms.bzl", "arm_declaration")

ENTMAX_FAMILIES = ["factor_forward", "factor_backward", "softmax_forward", "softmax_backward"]

#: the file whose host dispatch includes each family's selection header
ENTMAX_INCLUDER = {
    "factor_forward": "csrc/fsla/src/entmax/factor.cu",
    "factor_backward": "csrc/fsla/src/entmax/factor.cu",
    "softmax_forward": "csrc/fsla/src/entmax/factor.cu",
    "softmax_backward": "csrc/fsla/src/entmax/factor.cu",
}

#: the type each dtype code spells in a kernel's name (`arm_family`'s `spellings`): 0 fp32, 1 bf16
ENTMAX_SPELLINGS = {"logit": ["float", "__nv_bfloat16"], "value": ["float", "__nv_bfloat16"]}

FACTOR_FORWARD_KEY = ("lw", "ipt", "alpha15", "logit", "value")
FACTOR_BACKWARD_KEY = ("lw", "ipt", "alpha15", "logit", "value")
SOFTMAX_FORWARD_KEY = ("lw", "ipt", "logit", "value")
SOFTMAX_BACKWARD_KEY = ("lw", "ipt", "logit", "value")

ENTMAX_KEYS = {
    "factor_forward": FACTOR_FORWARD_KEY,
    "factor_backward": FACTOR_BACKWARD_KEY,
    "softmax_forward": SOFTMAX_FORWARD_KEY,
    "softmax_backward": SOFTMAX_BACKWARD_KEY,
}

#: each family's kernel, as the toolkit demangles its name up to the parameter list, with its template arguments the key's fields (`@field@`) and the
#: architecture's compute capability (`@cc@`): bazel/arms.bzl generates each arm's exact pattern from it, which the SASS gate holds the binary to
#: (every arm carried once) and every declaration below is stated over
_BUILD = "denseref::arch::BuildTag<denseref::arch::Build{(int)@cc@}>"

ENTMAX_KERNEL = {
    kernel: "fsla::entmax::detail::%s_kernel<%s, (int)@lw@, (int)@ipt@, %s@logit@, @value@>" % (kernel, _BUILD, "(bool)@alpha15@, " if len(ENTMAX_KEYS[kernel]) == 5 else "")
    for kernel in ENTMAX_FAMILIES
}

_PREDATES = "predates the rule; fixed at the family's Hopper rewrite: "
#: A FAMILY WHOSE DECLARATIONS HAVE THEIR OWN REASON: the entmax factor backward's trip loop holds convergence instructions whose cause is open
#: (docs/internals/entmax/factor.md#backward-stages); every other family's are `_PREDATES`
_REASON = {
    "factor_backward": "cause open, the counts fit the slow paths of the trip's division and of each item's square root: ",
}
_FOUND = {
    "load_in_trip": "global loads whose value the same trip reads, in the solves' loops",
    "loop_convergence": "convergence instructions (BSSY, BSYNC, BRA.DIV) inside the solves' loops",
}
_FINDINGS = {
    "factor_forward": [
        [8, 1, 0, 1, 1, 1, 74],
        [8, 1, 1, 1, 1, 1, 75],
        [16, 1, 0, 1, 1, 1, 94],
        [16, 1, 1, 1, 1, 1, 95],
        [32, 1, 0, 1, 1, 1, 15],
        [32, 1, 1, 1, 1, 1, 14],
        [32, 2, 0, 1, 1, 2, 19],
        [32, 2, 1, 1, 1, 2, 20],
        [32, 4, 0, 1, 1, 4, 31],
        [32, 4, 1, 1, 1, 4, 36],
        [32, 8, 0, 1, 1, 0, 65],
        [32, 8, 1, 1, 1, 0, 78],
    ],
    "factor_backward": [
        [16, 1, 0, 1, 1, 0, 4],
        [16, 1, 1, 1, 1, 0, 8],
        [32, 1, 0, 1, 1, 0, 4],
        [32, 1, 1, 1, 1, 0, 8],
        [32, 2, 0, 1, 1, 0, 2],
        [32, 2, 1, 1, 1, 0, 10],
        [32, 4, 0, 1, 1, 0, 2],
        [32, 4, 1, 1, 1, 0, 18],
        [32, 8, 0, 1, 1, 0, 2],
        [32, 8, 1, 1, 1, 0, 34],
    ],
    "softmax_forward": [
        [16, 1, 1, 1, 1, 30],
        [32, 1, 1, 1, 1, 7],
        [32, 2, 1, 1, 2, 24],
        [32, 4, 1, 1, 4, 44],
        [32, 8, 1, 1, 8, 84],
    ],
    "softmax_backward": [],
}

def _declarations(kernel):
    key = ENTMAX_KEYS[kernel]
    return [
        arm_declaration(rule, row[len(key) + i], _REASON.get(kernel, _PREDATES) + _FOUND[rule], where = {field: [row[j]] for j, field in enumerate(key)}, arch = "sm_90a")
        for row in _FINDINGS[kernel]
        for i, rule in enumerate(["load_in_trip", "loop_convergence"])
        if row[len(key) + i]
    ]

#: THE EXPANSION RULE'S FINDINGS, one entry to a family and rule when every instantiation shares a count (a row `[rule, allow]`: every arm), else one to each
#: instantiation (a row `[rule, allow, <the key's fields>]`: that arm): the counts the gate found when the expansion rule landed (2026-11-28), declared at today's count
_EXPANSION_REASON = "found when the expansion rule landed (2026-11-28); owed to the expansion sweep, fixed or justified site by site"
_EXPANSIONS = {
    "factor_backward": [
        ["expansion_float_division", 1, 2, 1, 0, 1, 1],
        ["expansion_float_division", 1, 2, 1, 1, 1, 1],
        ["expansion_float_division", 1, 4, 1, 0, 1, 1],
        ["expansion_float_division", 1, 4, 1, 1, 1, 1],
        ["expansion_float_division", 4, 8, 1, 0, 1, 1],
        ["expansion_float_division", 4, 8, 1, 1, 1, 1],
        ["expansion_float_division", 2, 16, 1, 0, 1, 1],
        ["expansion_float_division", 2, 16, 1, 1, 1, 1],
        ["expansion_float_division", 2, 32, 1, 0, 1, 1],
        ["expansion_float_division", 2, 32, 1, 1, 1, 1],
        ["expansion_float_division", 1, 32, 2, 0, 1, 1],
        ["expansion_float_division", 1, 32, 2, 1, 1, 1],
        ["expansion_float_division", 1, 32, 4, 0, 1, 1],
        ["expansion_float_division", 1, 32, 4, 1, 1, 1],
        ["expansion_float_division", 1, 32, 8, 0, 1, 1],
        ["expansion_float_division", 1, 32, 8, 1, 1, 1],
        ["expansion_float_sqrt", 1, 2, 1, 0, 1, 1],
        ["expansion_float_sqrt", 1, 2, 1, 1, 1, 1],
        ["expansion_float_sqrt", 1, 4, 1, 1, 1, 1],
        ["expansion_float_sqrt", 6, 8, 1, 1, 1, 1],
        ["expansion_float_sqrt", 2, 16, 1, 1, 1, 1],
        ["expansion_float_sqrt", 2, 32, 1, 1, 1, 1],
        ["expansion_float_sqrt", 4, 32, 2, 1, 1, 1],
        ["expansion_float_sqrt", 8, 32, 4, 1, 1, 1],
        ["expansion_float_sqrt", 16, 32, 8, 1, 1, 1],
        ["expansion_integer_division", 1],
        ["expansion_wide_integer", 16, 2, 1, 0, 1, 1],
        ["expansion_wide_integer", 20, 2, 1, 1, 1, 1],
        ["expansion_wide_integer", 12, 4, 1, 0, 1, 1],
        ["expansion_wide_integer", 20, 4, 1, 1, 1, 1],
        ["expansion_wide_integer", 14, 8, 1, 0, 1, 1],
        ["expansion_wide_integer", 20, 8, 1, 1, 1, 1],
        ["expansion_wide_integer", 16, 16, 1, 0, 1, 1],
        ["expansion_wide_integer", 24, 16, 1, 1, 1, 1],
        ["expansion_wide_integer", 16, 32, 1, 0, 1, 1],
        ["expansion_wide_integer", 24, 32, 1, 1, 1, 1],
        ["expansion_wide_integer", 18, 32, 2, 0, 1, 1],
        ["expansion_wide_integer", 23, 32, 2, 1, 1, 1],
        ["expansion_wide_integer", 21, 32, 4, 0, 1, 1],
        ["expansion_wide_integer", 16, 32, 4, 1, 1, 1],
        ["expansion_wide_integer", 16, 32, 8, 0, 1, 1],
        ["expansion_wide_integer", 17, 32, 8, 1, 1, 1],
    ],
    "factor_forward": [
        ["expansion_float_division", 1, 2, 1, 0, 1, 1],
        ["expansion_float_division", 1, 2, 1, 1, 1, 1],
        ["expansion_float_division", 1, 4, 1, 0, 1, 1],
        ["expansion_float_division", 1, 4, 1, 1, 1, 1],
        ["expansion_float_division", 1, 8, 1, 0, 1, 1],
        ["expansion_float_division", 1, 8, 1, 1, 1, 1],
        ["expansion_float_division", 1, 16, 1, 0, 1, 1],
        ["expansion_float_division", 1, 16, 1, 1, 1, 1],
        ["expansion_float_division", 1, 32, 1, 0, 1, 1],
        ["expansion_float_division", 1, 32, 1, 1, 1, 1],
        ["expansion_float_division", 2, 32, 2, 0, 1, 1],
        ["expansion_float_division", 2, 32, 2, 1, 1, 1],
        ["expansion_float_division", 4, 32, 4, 0, 1, 1],
        ["expansion_float_division", 4, 32, 4, 1, 1, 1],
        ["expansion_float_division", 8, 32, 8, 0, 1, 1],
        ["expansion_float_division", 8, 32, 8, 1, 1, 1],
        ["expansion_float_sqrt", 1, 2, 1, 0, 1, 1],
        ["expansion_float_sqrt", 1, 2, 1, 1, 1, 1],
        ["expansion_float_sqrt", 1, 4, 1, 0, 1, 1],
        ["expansion_float_sqrt", 1, 4, 1, 1, 1, 1],
        ["expansion_float_sqrt", 1, 8, 1, 0, 1, 1],
        ["expansion_float_sqrt", 1, 8, 1, 1, 1, 1],
        ["expansion_float_sqrt", 1, 16, 1, 0, 1, 1],
        ["expansion_float_sqrt", 1, 16, 1, 1, 1, 1],
        ["expansion_float_sqrt", 1, 32, 1, 0, 1, 1],
        ["expansion_float_sqrt", 1, 32, 1, 1, 1, 1],
        ["expansion_float_sqrt", 1, 32, 2, 0, 1, 1],
        ["expansion_float_sqrt", 2, 32, 2, 1, 1, 1],
        ["expansion_float_sqrt", 1, 32, 4, 0, 1, 1],
        ["expansion_float_sqrt", 4, 32, 4, 1, 1, 1],
        ["expansion_float_sqrt", 1, 32, 8, 0, 1, 1],
        ["expansion_float_sqrt", 8, 32, 8, 1, 1, 1],
        ["expansion_integer_division", 1],
        ["expansion_wide_integer", 16, 2, 1, 0, 1, 1],
        ["expansion_wide_integer", 16, 2, 1, 1, 1, 1],
        ["expansion_wide_integer", 16, 4, 1, 0, 1, 1],
        ["expansion_wide_integer", 16, 4, 1, 1, 1, 1],
        ["expansion_wide_integer", 16, 8, 1, 0, 1, 1],
        ["expansion_wide_integer", 16, 8, 1, 1, 1, 1],
        ["expansion_wide_integer", 16, 16, 1, 0, 1, 1],
        ["expansion_wide_integer", 16, 16, 1, 1, 1, 1],
        ["expansion_wide_integer", 16, 32, 1, 0, 1, 1],
        ["expansion_wide_integer", 16, 32, 1, 1, 1, 1],
        ["expansion_wide_integer", 33, 32, 2, 0, 1, 1],
        ["expansion_wide_integer", 33, 32, 2, 1, 1, 1],
        ["expansion_wide_integer", 59, 32, 4, 0, 1, 1],
        ["expansion_wide_integer", 59, 32, 4, 1, 1, 1],
        ["expansion_wide_integer", 109, 32, 8, 0, 1, 1],
        ["expansion_wide_integer", 109, 32, 8, 1, 1, 1],
    ],
    "softmax_backward": [
        ["expansion_integer_division", 1],
        ["expansion_wide_integer", 19, 2, 1, 1, 1],
        ["expansion_wide_integer", 19, 4, 1, 1, 1],
        ["expansion_wide_integer", 17, 8, 1, 1, 1],
        ["expansion_wide_integer", 17, 16, 1, 1, 1],
        ["expansion_wide_integer", 17, 32, 1, 1, 1],
        ["expansion_wide_integer", 19, 32, 2, 1, 1],
        ["expansion_wide_integer", 13, 32, 4, 1, 1],
        ["expansion_wide_integer", 9, 32, 8, 1, 1],
    ],
    "softmax_forward": [
        ["expansion_float_division", 1, 2, 1, 1, 1],
        ["expansion_float_division", 1, 4, 1, 1, 1],
        ["expansion_float_division", 2, 8, 1, 1, 1],
        ["expansion_float_division", 1, 16, 1, 1, 1],
        ["expansion_float_division", 1, 32, 1, 1, 1],
        ["expansion_float_division", 4, 32, 2, 1, 1],
        ["expansion_float_division", 8, 32, 4, 1, 1],
        ["expansion_float_division", 16, 32, 8, 1, 1],
        ["expansion_integer_division", 1],
        ["expansion_transcendental", 1, 2, 1, 1, 1],
        ["expansion_transcendental", 1, 4, 1, 1, 1],
        ["expansion_transcendental", 2, 8, 1, 1, 1],
        ["expansion_transcendental", 1, 16, 1, 1, 1],
        ["expansion_transcendental", 2, 32, 1, 1, 1],
        ["expansion_transcendental", 2, 32, 2, 1, 1],
        ["expansion_transcendental", 4, 32, 4, 1, 1],
        ["expansion_transcendental", 8, 32, 8, 1, 1],
        ["expansion_wide_integer", 14, 2, 1, 1, 1],
        ["expansion_wide_integer", 14, 4, 1, 1, 1],
        ["expansion_wide_integer", 21, 8, 1, 1, 1],
        ["expansion_wide_integer", 14, 16, 1, 1, 1],
        ["expansion_wide_integer", 14, 32, 1, 1, 1],
        ["expansion_wide_integer", 31, 32, 2, 1, 1],
        ["expansion_wide_integer", 36, 32, 4, 1, 1],
        ["expansion_wide_integer", 43, 32, 8, 1, 1],
    ],
}

def _expansions(kernel):
    key = ENTMAX_KEYS[kernel]
    return [
        arm_declaration(row[0], row[1], _EXPANSION_REASON, where = {field: [row[2 + j]] for j, field in enumerate(key[:len(row) - 2])}, arch = "sm_90a")
        for row in _EXPANSIONS[kernel]
    ]

ENTMAX_DECLARATIONS = {kernel: _declarations(kernel) + _expansions(kernel) for kernel in ENTMAX_FAMILIES}

#: THE STAMPED VARIANT'S COUNTS (`--//:stamped`), each row `[rule, allow, <the key's fields>]` in place of the shipped count of that arm (0: none): the
#: launch edges' asm is a compiler fence, and the kernel's own 64-bit address multiplies are not shared across it (Blake, 2026-11-29: the
#: stamped build gets its own SASS declarations; docs/internals/common/trace.md#the-sass-gate)
_STAMPED_REASON = "the stamped variant: the launch edges' asm is a compiler fence the kernel's own 64-bit address multiplies are not shared across"
_STAMPED_EXPANSIONS = {
    "factor_backward": [
        ["expansion_float_sqrt", 0, 2, 1, 0, 1, 1],
        ["expansion_wide_integer", 24, 2, 1, 1, 1, 1],
        ["expansion_wide_integer", 24, 4, 1, 1, 1, 1],
        ["expansion_wide_integer", 17, 8, 1, 0, 1, 1],
        ["expansion_wide_integer", 22, 8, 1, 1, 1, 1],
        ["expansion_wide_integer", 18, 16, 1, 0, 1, 1],
        ["expansion_wide_integer", 17, 32, 1, 0, 1, 1],
    ],
    "factor_forward": [
        ["expansion_wide_integer", 17, 8, 1, 0, 1, 1],
        ["expansion_wide_integer", 17, 8, 1, 1, 1, 1],
        ["expansion_wide_integer", 17, 16, 1, 0, 1, 1],
        ["expansion_wide_integer", 17, 16, 1, 1, 1, 1],
        ["expansion_wide_integer", 17, 32, 1, 0, 1, 1],
        ["expansion_wide_integer", 17, 32, 1, 1, 1, 1],
        ["expansion_wide_integer", 34, 32, 2, 0, 1, 1],
        ["expansion_wide_integer", 34, 32, 2, 1, 1, 1],
        ["expansion_wide_integer", 60, 32, 4, 0, 1, 1],
        ["expansion_wide_integer", 60, 32, 4, 1, 1, 1],
    ],
    "softmax_backward": [
        ["expansion_wide_integer", 22, 2, 1, 1, 1],
        ["expansion_wide_integer", 22, 4, 1, 1, 1],
        ["expansion_wide_integer", 19, 8, 1, 1, 1],
        ["expansion_wide_integer", 22, 16, 1, 1, 1],
        ["expansion_wide_integer", 22, 32, 1, 1, 1],
        ["expansion_wide_integer", 24, 32, 2, 1, 1],
    ],
    "softmax_forward": [],
}

ENTMAX_STAMPED_DECLARATIONS = {
    kernel: [
        arm_declaration(row[0], row[1], _STAMPED_REASON, where = {field: [row[2 + j]] for j, field in enumerate(ENTMAX_KEYS[kernel][:len(row) - 2])}, arch = "sm_90a")
        for row in _STAMPED_EXPANSIONS[kernel]
    ]
    for kernel in ENTMAX_FAMILIES
}
