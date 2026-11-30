# The lab's experiments

One page per experiment, mirroring `measure/lab/experiments/<name>.cu`: the question it asks of the machine, its
method, its record (a sample's output, `data:records/fsla/measure/lab/<name>.run/<run>/output.json`) and what it settled. How an experiment is written, run
and recorded, and what guards a measurement, is [`docs/internals/tools/lab.md`](../internals/tools/lab.md); a law
about the machine cites the experiment it rests on ([`docs/KERNEL_STANDARDS.md#s26`](../KERNEL_STANDARDS.md#s26)).

AN EXPERIMENT CITED ONLY AS EVIDENCE IS NOT KEPT (Blake, 2026-11-30, "evidence, not code"; the gate refuses it: `tools/lint/lab_consumed.py`): its rule cites its stored record, which stays in the data repository, and the lab keeps an experiment only while it measures one thing and a build file, tool, test or data file outside the docs names it (the part harnesses that remain are a debt in the gate that leaves with their figures' move into the kernels); a re-measurement of a deleted one is a new experiment written for it when its rule is next changed.

| experiment | kind |
|---|---|
| [`collective_branch`](collective_branch.md) | experiment |
| [`smem_rates`](smem_rates.md) | experiment |
| [`reg_trade`](reg_trade.md) | experiment |
| `data:records/fsla/measure/lab/wgmma_rate.run/20261111T045443Z-23fc4ac0/output.json` | experiment |
| `data:records/fsla/measure/lab/wgmma_selfpipe.run/20261129T151729Z-499682-5159e5ae/output.json` | experiment |
| the roles' compiled counts (ptxas, sm_90a, commit 4d267748) | experiment |
| [`carry_carve`](carry_carve.md) | experiment |
| [`stamp_cost`](stamp_cost.md) | experiment |
| [`clock_time`](clock_time.md) | experiment |
| [`device_probe`](device_probe.md) | experiment |
| `data:records/fsla/measure/lab/byte_expand.run/20261111T054741Z-e65d3d8f/output.json` | experiment |
| `data:records/fsla/measure/lab/drain_rate.run/20261112T015827Z-bc35ef7c/output.json` | experiment |
| [`wgmma_width`](wgmma_width.md) | experiment |
| [`carry_skeleton`](carry_skeleton.md) | experiment |
| [`carry_supply`](carry_supply.md) | experiment |
| [`carry_fold`](carry_fold.md) | experiment |
| [`carry_list`](carry_list.md) | experiment |
| [`carry_fetch`](carry_fetch.md) | experiment |
| the roles' compiled counts (ptxas, sm_90a, commit 4d267748) | do the 2026-11-29 form's four roles -- two folds with register A, the readout with its own adds, a light 4-warp supply -- fit a 512-thread CTA's registers under `setmaxnreg` | CURRENT EVIDENCE | the form's register pool ([`hopper-carry.md`](../architecture/hopper-carry.md#the-cta)) |
| `data:records/fsla/measure/lab/wgmma_selfpipe.run/20261129T151729Z-499682-5159e5ae/output.json` | does a self-pipelined warpgroup, its next register A expanded under the running step, reach the tensor pipe's rate; do a readout's adds from registers overlap its next block's steps | CURRENT EVIDENCE | the form's no-ping-pong and the adds' overlap ([`hopper-carry.md`](../architecture/hopper-carry.md#no-ping-pong), [`#output-adds`](../architecture/hopper-carry.md#output-adds)) |
| [`carry_carve`](carry_carve.md) | what the carry's carve -- the planning launch's search, the work function's over every budget-filling box -- costs on the device once a call, in one CTA | CURRENT EVIDENCE (an H100, stored 2026-11-29: sample `20261129T184046Z-772263-22500115`) | the carve ([`hopper-carry.md`](../architecture/hopper-carry.md#carve)), [`carry_work.md`](../internals/common/plan/carry_work.md#device) |
| [`carry_plan`](carry_plan.md) | what the planning launch costs a call alone, and how much of it the carry sees launched dependent on it (eager, a graph, programmatic or plain) | CURRENT EVIDENCE (an H100, stored 2026-11-29: sample `20261129T184120Z-011567-0540838d`; the narrow tiles' cut and the writers from the items since, their rows predicted) | the mask form ([`hopper-carry.md`](../architecture/hopper-carry.md#mask-pass)), [`carry_plan_kernel.md`](../internals/carry_plan/carry_plan_kernel.md#budget), [`carry_entry.md`](../internals/carry/carry_entry.md#prologue) |
| [`add_rate`](add_rate.md) | experiment |
| [`gather_rate`](gather_rate.md) | experiment |
| [`decode_ring`](decode_ring.md) | experiment |
| [`decode_step`](decode_step.md) | experiment |
| [`step_rolled`](step_rolled.md) | experiment |
| [`entmax_solve`](entmax_solve.md) | experiment |
| `data:records/fsla/measure/lab/launch_gap.run/20261129T160255Z-875986-2955c04e/output.json` | experiment |
| [`carry_plan`](carry_plan.md) | experiment |
| [`stream_rate`](stream_rate.md) | experiment |
| [`newton_row`](newton_row.md) | experiment |
| [`projection_tile`](projection_tile.md) | experiment |
| [`produce_skeleton`](produce_skeleton.md) | experiment |
| [`reader_factor`](reader_factor.md) | experiment |
| [`write_pattern`](write_pattern.md) | experiment |

## The carry's experiments

<a id="carry"></a>Eight experiments measure the carry's components. The library's carry code is what
[`architecture/hopper-carry.md`](../architecture/hopper-carry.md#today) states, and the design it is built toward is
the rest of that page; each row names the form an experiment measures and what cites its record.

| experiment | the question it answers, of the form it measures | what cites its record |
|---|---|---|
| [`carry_skeleton`](carry_skeleton.md) | does the library's skeleton in the ruled form -- two folds, the readout and the light supply at their registers, their rings' slots and the image's edges -- run every window on every SM, and what is a window of slots and edges alone | [`carry_kernel.md`](../internals/carry/carry_kernel.md), hopper-carry's today |
| [`carry_supply`](carry_supply.md) | does the library's light supply hand each consumer every (tile, window)'s live tokens from the range words, 64 a slot, with their value lines and staged rows exactly, and what does a window cost | [`carry_supply.md`](../internals/carry/carry_supply.md) |
| [`carry_fold`](carry_fold.md) | does the library's fold leave every window's image equal to the oracle's state as of the window's start, at both shares of the tiles and a narrow level, and what does a window cost with the readout built | [`carry_fold.md`](../internals/carry/carry_fold.md) |
| [`carry_read`](carry_read.md) | does the library's readout leave `num` and `den` equal to the oracle's readout of the folds' image, at both of its forms and narrow levels, and what does a window cost with every component built | [`carry_read.md`](../internals/carry/carry_read.md) |
| [`carry_list`](carry_list.md) | what does the library's listing (`listing_of`, a (tile, window)'s tokens listed by the supply) cost by live tokens and ANDed words | [`carry_list.md`](../internals/carry/carry_list.md), carry_kernel.md; its select is the lab's own (`carry_select.cuh`), and the library's supply lays its tokens by `lay` |
| [`carry_fetch`](carry_fetch.md) | what do a window's value lines cost, copied by token index into the step's tiles | the copies' floor in carry_kernel.md and [`carry_values.md`](../internals/carry/carry_values.md); the same lab select |
| `data:records/fsla/measure/lab/drain_rate.run/20261112T015827Z-bc35ef7c/output.json` | an SM's capacity for fp32 adds into global memory, by warps issuing and by how the rows spread | hopper-carry (the readout's own adds, the rate the desk model prices them at) |
| [`gather_rate`](gather_rate.md) | the gather's access pattern a row: scattered rows into shared memory, the image out by one bulk copy | `decode_ring`'s page |
| [`reg_trade`](reg_trade.md) | two warpgroups trading registers with `setmaxnreg`: when the compiler honours it, its cost, the state across it | KERNEL_STANDARDS section 5, [`tensor.md`](../internals/common/atoms/tensor.md), open-work |

## The toolkit's move to 13.5: records that carry the 13.0 build

Every record under `data:records/fsla/measure/lab/` but `carry_token`'s carries the 13.0 build (`Build cuda_13.0.r13.0/compiler.36260728_0`;
`carry_token`'s two records, of 2026-11-23, carry 13.5); the tree's toolkit
is 13.5 ([`docs/KERNEL_STANDARDS.md#s26`](../KERNEL_STANDARDS.md#s26): a new toolkit re-measures what its rules cite). A
`[COMPILER]` or `[MACHINE]` rule's records, by what each needs:

- RE-READ UNDER 13.5, no GPU (`bazel build //measure/lab:<name>`, its validation, and `bazel run //measure/lab:<name>.lab -- sass` for the registers: the build's declared SASS counts hold, no
  `setmaxnreg` notice, and each kernel's registers are the record's): `collective_branch` (sm_90a: no `CALL` in any of the five
  forms, one `WARPSYNC.COLLECTIVE` before each of the 8 shuffles in the two role forms, none in the others -- the form its page
  declares), `reg_trade` (no `setmaxnreg` notice, registers 128 and 126, [§5](../KERNEL_STANDARDS.md#s5)'s `[COMPILER]` form)
- OWED TO THE NEXT H100 SESSION (cycles or rates: a GPU run; the record is replaced by the run, its rule stands on the 13.0
  record until then): `reg_trade` sm_90a (§5's trade of about 200 cycles a
  warp); `smem_rates` sm_90a (the shared-memory and global-path prices §29's price list and hardware.md cite); `collective_branch` sm_90a (§26.3 `b`: what the
  inline `WARPSYNC.COLLECTIVE` form costs on an H100 is unmeasured).
- OWED, NOT RE-READABLE HERE: `reg_trade`'s two refused forms (compiled once, recorded on [`reg_trade`](reg_trade.md), their
  sources not kept: their 13.5 compile is owed with the next `reg_trade` run).
