# ptxas signatures and the SASS gate

What the library's SASS gate reads in every build, the cause behind each signature, and how a kernel declares what it
keeps. The rule is [`rules/kernels/linting.md`](../rules/kernels/linting.md).

## The gate

The library's SASS gate is warpline's check on the linked library, run by the library rule itself
(`bazel/private/extension.bzl`'s `_sass_gate`, warpline's `warpline_check_actions` once a built architecture): the
checker's MANIFEST of the binary (every rule of its registry on every function, and the build's ptxas notices counted
under the notice ledger's rules), then its COMPARISON with fsla's declarations. A refusal fails the comparison's action,
so `bazel build //:library` fails, printing it: the kernel, the rule, the count found and declared, the declaration's
reason or `undeclared`, the sites, the fix and fsla's note (`bazel/checker_guidance.json`). The rules, their counts and
the one judgment (`warpline.declare.compare`) are warpline's; fsla's are the declarations, the notice ledger and the
notes. Each architecture's manifest (`warpline-manifest/1`: every kernel's instructions, registers, stack, shared bytes,
barriers, steps and loops, every rule's count and sites) is `//:static_manifest` (`//:static_manifest_stamped` for the
stamped variant), data a store keeps beside a run. The same build checks closed-world rule 2: `cuobjdump --list-ptx`
lists no PTX image. A unit's SASS as text is `bazel build //csrc/fsla:<unit>_sass`, so a SASS diff of two commits is two
builds and `diff`.

| signature | the checker's rule |
|---|---|
| a nonzero stack frame, the `LDL`/`STL` beside it | `stack_memory` |
| a call into a convergence subroutine a converged warp executes | `convergence_call` |
| a predicated step | `step_predicated` |
| a convergence barrier or forward conditional branch in a loop of steps | `step_branches` |
| the conversion unit in a loop of steps | `step_conversion` |
| global memory other than a staging copy in a loop of steps | `step_global` |
| static instructions a step over a declared ceiling | `step_density` |
| the toolkit's notices (a spill, a serialized step, ...) | the notice ledger's rows (`register_spill`, `mma_serialized`, ...) |

and the rules over loops and loads (`load_in_trip`, `load_behind_load`, `loop_convergence`, `loop_held`) and over steps
(`step_work`, `step_port`, `step_rolled`, `step_serialized`, `accumulator_moved`, `wait_all_with_work`, `store_reload`,
`store_unfenced`, `wait_after_issue`, `clock_uniform`). A function's size and a loop's longest step-free run are figures,
bounds once a declaration names one.

## The causes

- LOCAL MEMORY (`LDL`/`STL`, a stack frame): a run-time index into a register array or a struct member array; a
  `constexpr` helper with a run-time argument; a capturing lambda that was not inlined. Static indices only,
  compile-time arguments to constexpr helpers, lambdas only where inlining is verified ([registers](registers.md)).
- A CONVERGENCE SUBROUTINE (`CALL.REL.NOINC $__internal_*`): ptxas outlines a collective it cannot prove convergent --
  under a branch on a loaded value, after a loop whose trip count it cannot prove uniform, inside a lambda with an early
  `return`. This ptxas emits the inline collective for a converged warp and reaches the subroutine only through a
  `BRA.DIV` into a fallback block or past a `BRA.CONV`, so a guarded call is cold code; the gate counts only an unguarded
  call. Control a branch around collectives reads belongs in the uniform datapath (kernel parameters indexed by block
  index, constants); a data-dependent loop exits on a vote. Two further causes: an OUTLINED LAMBDA (past the inliner's
  threshold its by-reference captures go to memory and every collective inside becomes a call -- read the
  `CALL.REL.NOINC` targets' names; a large body dispatches through force-inlined frames, `uniform_switch`), and a LOOP
  BOUNDED BY A PER-THREAD VALUE with shuffles inside, after which ptxas loses convergence for the rest of the enclosing
  loop (take the bound from lane 0 by a shuffle).
- IF-CONVERSION (`@P HMMA`, or a pair body whose non-tensor count equals its `if`-guarded block's): a warp-uniform `if`
  is predicated, not branched, and runs predicated-off on every other warp. A one-trip `for` (`#pragma unroll 1`) forces
  the branch; better, keep dealt or optional work out of step bodies.
- THE PREDICATED CHAIN (BSSY/BSYNC per item in an unrolled loop where every item is live): a straight-line block when all
  items are live, a jump table (`BRX`) when one is, selected by a uniform test.
- A BRANCH INSIDE A STEP (`step_branches`): see below.
- UNCOALESCED COPIES: a warp's copy tasks mapped so its lanes touch different rows make one request a copy; tasks are
  contiguous across a warp's lanes, read by `l1tex__t_requests` a sector.
- ISSUE-BOUND STEPS: instructions executed an MMA above what the card's issue rate leaves beside its tensor pipe at the
  design's warps a scheduler; the budget says which component.

## A branch inside a step

`step_branches` counts, in each innermost loop that holds steps, the convergence barriers and the forward conditional
branches: each ends ptxas's scheduling block inside the step ([ilp](ilp.md#a-step-is-one-block)). One shape is not
counted, the loop's exit laid out as its LATCH: a forward conditional branch out of the loop followed by nothing but
unpredicated register copies (`MOV`, `IMAD.MOV`) and an unconditional back-edge. ptxas lays a loop out so when its exit
is not the fall-through; the copies are carried values it did not coalesce, moved on the back path only, and the shape
costs one issued branch a trip. Other work between the exit and the back-edge, a predicated copy, a branch back into the
loop or a conditional back-edge still counts.

## Declarations, beside the kernels

A kernel states what it keeps beside the unit that compiles it (`bazel/cuda.bzl`'s `declaration(kernel, rule, allow,
reason)` on `cuda_unit(declarations = [...])`), and a family states its arms' beside the arms:
`csrc/fsla/src/<family>/arms.bzl` holds `<FAMILY>_KERNEL`, the arm's kernel name as the toolkit demangles it with
`@<field>@` for each template argument of the key and `@cc@` for the architecture, and `<FAMILY>_DECLARATIONS`,
`arm_declaration(rule, allow, reason, where = {field: [values]})`s over the arms they select. The build generates each
arm's exact pattern for each arm and architecture it carries; nobody writes a kernel regex by hand for an arm.

The library rule writes one declarations file a built architecture (`bazel/gate_declarations.py`): the units'
declarations then the families' (the first that names a kernel applies); each arm as a presence (exactly one); each kernel
the source defines (`tools/kernels.py`) as a presence (at least one: a gate that cannot see a kernel has not gated it);
`strict` (a declaration allowing a count no function it names has is refused, so the declarations say only what is so);
and the notes. A declaration may tighten as well as allow. A library of probes (`bazel/gate_declarations.py --probes`)
owes none of the source's kernels, and keeps a signature only where its units' declarations name it as the cost it
measures.
