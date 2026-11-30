# `carry_skeleton`

Mirrors `measure/lab/experiments/carry_skeleton.cu`, an experiment of the lab
([`docs/internals/tools/lab.md`](../internals/tools/lab.md)).

Does the LIBRARY's carry skeleton in the ruled form ([`internals/carry/carry_kernel.md`](../internals/carry/carry_kernel.md)) -- the
CTA's four roles at their registers, their rings' full and empty barriers, the image's two edges and their order of work -- run a call's
windows to the end on every multiprocessor, at both of the folds' shares of the tiles
([`internals/carry/carry_form.md`](../internals/carry/carry_form.md#share)), and what does a window of nothing but its slots and
edges cost? THE CALL HAS NO TOKENS: the supply (built) lists none, so each (tile, window) is one slot of no token, handed to its consumers
and released; the folds and the readout (built) step none.

THE FORM. This file compiles the library's device code and puts a clock around `carry_cta`: a CTA an SM of 512 threads, a call 256
windows, the plan's record written by the host into the workspace (the dependency wait returns at once: nothing launches before the
kernel). The kernel's tracer counts each consumer thread's slots, each warp's lane 0 adding a slot to its CTA's word as it is taken (a count held
across the fold's loop spills its 184 registers): a CTA that hangs,
leaves early or takes a slot more or less than its tiles a window fails the check. ROWS: the design cell's plan, also as its STAMPED TWIN (`timed<true>`, the launch's two edges stamped through
[`carry_read`](carry_read.md#stamped)'s form, an edges row `lab trace` reads) (two levels of 256 digits,
the box 32 x 16, the fold tile 4 x 16 -- one block, the folds alternating the tiles, eight a window, each fold four from its own ring --
and the read tile 32 x 4, four a window), and the same with a fold tile of 16 x 16 (four blocks, two a fold, two tiles a window from one
ring both folds read).

ITS BUILD (sm_90a, `bazel build //measure/lab:carry_skeleton`): no stack frame; the folds' steps compiled (`HGMMA`), a slot's issues
under its count's exits and the block's switch (`BSSY` at most 104); the slots' waits, the supply's loops and the folds' slot loops
wrapped in convergence regions inside the role loops, at most 182 declared (`LOOP_CONVERGENCE`); the tracer's adds inside the fold's
loop (`STEP_GLOBAL` 6).

NOT RUN: no H100 row exists. PREDICTED, before a run (no timeline model of the carry exists, so this is the per-primitive reading, a
bound and not a model: KERNEL_STANDARDS section 32 item 2): a window is the image's two named-barrier hand-offs (about 33 cycles each,
the earlier skeleton's 528 for 16) and each ring's slots, two in flight, a slot's turn the supply's wait for its release and the
consumer's wait for its 64 arrivals, a shared barrier's arrival-to-observation about 50 to 100 cycles each way: four slots a ring a window
in the first row, two round trips, and the readout's four in the second. Both rows 400 to 900 cycles a window a CTA, every CTA's slots
counted as the host's.

WHAT IT IS NOT: a floor for the built kernel -- there a slot's wait overlaps the consumer's steps on the slot before.
