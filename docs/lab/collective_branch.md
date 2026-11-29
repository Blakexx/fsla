# `collective_branch`

Mirrors `measure/lab/experiments/collective_branch.cu`, an experiment of the lab
([`docs/internals/tools/lab.md`](../internals/tools/lab.md)).

Eight shuffle chains in a loop, one shuffling warp a scheduler, in five forms: no role-dependent control flow, under a
branch on the warp id, with the warp's role setting the trip count, under a branch on the block index, and under a
branch on a kernel argument. Does a warp collective under control flow that depends on the thread stay inline, and
what does it cost against the inline shuffle?

THE FORM ON sm_90a. This tree's toolkit (CUDA 13.5, fsla-devtools' `pins/cuda_toolkit_pin.json`) builds the source
with no CALL in any of the five forms: the shuffle stays an inline `SHFL`, and the forms under a role's branch (the
warp-id branch and the trip-count role) hold one inline `WARPSYNC.COLLECTIVE` before each of the 8 shuffles, the others
none. The experiment declares that form (CALL 0, WARPSYNC 8 under a role, 0 otherwise), which its build checks.

UNMEASURED: what the inline `WARPSYNC.COLLECTIVE` form costs on an H100 against the inline shuffle; the experiment's
timed run is owed to the next H100 session ([`README.md`](README.md)).
