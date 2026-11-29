# The lab's experiments

One page per experiment, mirroring `measure/lab/experiments/<name>.cu`: the question it asks of the machine, its
method, its record (a sample's output, `data:records/fsla/measure/lab/<name>.run/<run>/output.json`) and what it settled. How an experiment is written, run
and recorded, and what guards a measurement, is [`docs/internals/tools/lab.md`](../internals/tools/lab.md); a law
about the machine cites the experiment it rests on ([`docs/KERNEL_STANDARDS.md#s26`](../KERNEL_STANDARDS.md#s26)).

| experiment | kind |
|---|---|
| [`collective_branch`](collective_branch.md) | experiment |
| [`smem_rates`](smem_rates.md) | experiment |
| [`row_span`](row_span.md) | experiment |
| [`vote_stash`](vote_stash.md) | experiment |
| [`facts_block`](facts_block.md) | experiment |
| [`facts_two`](facts_two.md) | experiment |
| [`wgmma_regs`](wgmma_regs.md) | experiment |
| [`bulk_drain`](bulk_drain.md) | experiment |
| [`reg_trade`](reg_trade.md) | experiment |
| [`reg_five`](reg_five.md) | experiment |
| [`row_ring`](row_ring.md) | experiment |
| [`wgmma_rate`](wgmma_rate.md) | experiment |
| [`wgmma_selfpipe`](wgmma_selfpipe.md) | experiment |
| [`carry_roles`](carry_roles.md) | experiment |
| [`carry_carve`](carry_carve.md) | experiment |
| [`stamp_cost`](stamp_cost.md) | experiment |
| [`clock_time`](clock_time.md) | experiment |
| [`device_probe`](device_probe.md) | experiment |
| [`byte_expand`](byte_expand.md) | experiment |
| [`cluster_sum`](cluster_sum.md) | experiment |
| [`state_move`](state_move.md) | experiment |
| [`fold_stream`](fold_stream.md) | experiment |
| [`drain_rate`](drain_rate.md) | experiment |
| [`drain_role`](drain_role.md) | experiment |
| [`state_image`](state_image.md) | experiment |
| [`panel_merge`](panel_merge.md) | experiment |
| [`wgmma_width`](wgmma_width.md) | experiment |
| [`intra_chain`](intra_chain.md) | experiment |
| [`intra_window`](intra_window.md) | experiment |
| [`call_pair`](call_pair.md) | experiment |
| [`facts_lists`](facts_lists.md) | experiment |
| [`mask_prep`](mask_prep.md) | experiment |
| [`mask_prepare_time`](mask_prepare_time.md) | experiment |
| [`gather_pass`](gather_pass.md) | experiment |
| [`cast_cluster`](cast_cluster.md) | experiment |
| [`value_gather`](value_gather.md) | experiment |
| [`value_fetch`](value_fetch.md) | experiment |
| [`carry_skeleton`](carry_skeleton.md) | experiment |
| [`carry_list`](carry_list.md) | experiment |
| [`carry_fetch`](carry_fetch.md) | experiment |
| [`carry_supply`](carry_supply.md) | experiment |
| [`step_swizzle`](step_swizzle.md) | experiment |
| [`carry_roles`](carry_roles.md) | do the 2026-11-29 form's four roles -- two folds with register A, the readout with its own adds, a light 4-warp supply -- fit a 512-thread CTA's registers under `setmaxnreg` | CURRENT EVIDENCE | the form's register pool ([`hopper-carry.md`](../architecture/hopper-carry.md#the-cta)) |
| [`wgmma_selfpipe`](wgmma_selfpipe.md) | does a self-pipelined warpgroup, its next register A expanded under the running step, reach the tensor pipe's rate; do a readout's adds from registers overlap its next block's steps | CURRENT EVIDENCE | the form's no-ping-pong and the adds' overlap ([`hopper-carry.md`](../architecture/hopper-carry.md#no-ping-pong), [`#output-adds`](../architecture/hopper-carry.md#output-adds)) |
| [`carry_carve`](carry_carve.md) | what the carry's carve -- the work function's search over every budget-filling box -- costs on the device once a call, in one CTA | NOT MEASURED (owed: the next H100 hold) | the carve ([`hopper-carry.md`](../architecture/hopper-carry.md#carve)), [`carry_work.md`](../internals/common/plan/carry_work.md#device) |
| [`readout_role`](readout_role.md) | experiment |
| [`value_cast`](value_cast.md) | experiment |
| [`pool_fill`](pool_fill.md) | experiment |
| [`load_rate`](load_rate.md) | experiment |
| [`carry_window`](carry_window.md) | experiment |
| [`carry_token`](carry_token.md) | experiment |
| [`add_rate`](add_rate.md) | experiment |
| [`slot_sum`](slot_sum.md) | experiment |
| [`drain`](drain.md) | experiment |
| [`step_queue`](step_queue.md) | experiment |
| [`fold_forms`](fold_forms.md) | experiment |
| [`gather_rate`](gather_rate.md) | experiment |
| [`decode_ring`](decode_ring.md) | experiment |
| [`gather_group`](gather_group.md) | experiment |
| [`step_rolled`](step_rolled.md) | experiment |
| [`entmax_solve`](entmax_solve.md) | experiment |

## The carry's experiments: evidence and history

<a id="carry"></a>Twenty experiments asked the carry's questions while its form moved; the library's own code is what
[`architecture/hopper-carry.md`](../architecture/hopper-carry.md#today) states today. An experiment is CURRENT EVIDENCE
where a live document or law cites its record for the form the design holds, HISTORY where the form it measured is
dead and only lab pages (or a "the forms before this one" paragraph) cite it. THE CARRY'S FORM CHANGED WHOLE ON
2026-11-29 ([`architecture/hopper-carry.md`](../architecture/hopper-carry.md#what-the-form-overrides): no groups, an
execution tile a side, the coefficients register A on both sides, the values and the image B, a light supply, the
readout's own adds): an experiment of a form it overrides is HISTORY (2026-11-29), its rates still quotable where a
row says so.

| experiment | the question it answered | status | what cites it, or what superseded it |
|---|---|---|---|
| [`carry_skeleton`](carry_skeleton.md) | does the library's skeleton -- three roles, their registers and hand-offs -- run every window on every SM, and what is a window of hand-offs alone | HISTORY (2026-11-29) for its form (three roles with drain warps, leaf groups); the record of the library's code today | [`carry_kernel.md`](../internals/carry/carry_kernel.md), KERNEL_STANDARDS; the CTA is now two folds, a readout and a light supply |
| [`carry_supply`](carry_supply.md) | does the library's fold supply and coefficients list, land and expand exactly from real operands, and what does a window cost | HISTORY (2026-11-29) for its form (each fold warp's own supply over leaf groups, a coefficient tile in shared memory); the record of the library's code today | hopper-carry's today; the supply holds the schedule and the coefficients are register A (2026-11-29) |
| [`carry_list`](carry_list.md) | what does the library's listing (`listing_of`) cost by live tokens and ANDed words | HISTORY (2026-11-29) for its form (a group's listing in the fold's warps); its inline count's rate still quotable | [`carry_list.md`](../internals/carry/carry_list.md), carry_kernel.md; the light supply compacts a tile's list (2026-11-29); its select is the lab's own (`carry_select.cuh`): the library lays its tokens instead, as `carry_supply` measures |
| [`carry_fetch`](carry_fetch.md) | what do a window's value lines cost, copied by token index into the step's tiles | CURRENT EVIDENCE | the copies' floor in carry_kernel.md and [`carry_values.md`](../internals/carry/carry_values.md); the same lab select |
| [`carry_token`](carry_token.md) | the token-stream carry as a packet contract with a gather: a window's cost, which role waits on which, the registers' split | CURRENT EVIDENCE for its rates and its register split (176 and 104, the split the library compiles at and the desk model's fold and readout at depth 2); its form is HISTORY | hopper-carry, CONSTITUTION, KERNEL_STANDARDS, open-work; the packet contract went with the gather (no gather kernel, 2026-11-25) |
| [`carry_window`](carry_window.md) | the roles measured apart, run together under one CTA: a window's cost and its waits | HISTORY (2026-11-29) for its form (values on M, a panel and drain warps); its waits and the den's 5 to 6% still quotable | hopper-carry, ARCHITECTURE, CONSTITUTION, [`carry_floor.md`](../internals/tools/carry_floor.md); its kernel is the lab's composed one, not the library's |
| [`readout_role`](readout_role.md) | one readout warpgroup reading two boxes' images into one accumulator, its sums to a panel and drain warps adding them | HISTORY (2026-11-29) | carry_window, carry_floor.md; the readout is now the image as B and its readers' coefficients register A, its sums added from registers, no panel (2026-11-29) |
| [`drain_rate`](drain_rate.md) | an SM's capacity for fp32 adds into global memory, by warps issuing and by how the rows spread | CURRENT EVIDENCE | hopper-carry (the readout's own adds, the rate the desk model prices them at) |
| [`drain_role`](drain_role.md) | a drain role pulling two warpgroups' partials from shared memory and adding f16 pairs | HISTORY | cited by lab pages alone; the output line is fp32 or the f16 line chosen on the device a call (2026-11-28), and one readout warpgroup holds a token's sums |
| [`bulk_drain`](bulk_drain.md) | a panel's leave by one bulk reduction a panel or a span, against the warps' own reductions | HISTORY | cited by `drain_rate`'s page alone; the drain is the warps' adds from a panel ring (2026-11-25) |
| [`fold_forms`](fold_forms.md) | the fold's step by where its coefficients are, a shared-memory tile or the warpgroup's registers | HISTORY | cited by the lab tool's index alone; neither form is the 2026-11-29 one (the coefficients register A with the tile's leaves on M): its register form, tokens on M by classes, ran 1.40 to 1.80 times its tile form |
| [`fold_stream`](fold_stream.md) | a box folded from one pass over the tokens with no list, by the step's width | HISTORY | cited by the lab tool's index alone; a fold lists each set's tokens from its leaf group's line |
| [`gather_pass`](gather_pass.md) | the re-arrangement of live (token, digit) pairs through shared memory in a gather kernel | HISTORY | there is no gather kernel (2026-11-25); [`mask-preparation.md`](../architecture/mask-preparation.md) cites it as the record of why |
| [`gather_group`](gather_group.md) | the gather of a sparse block's window in the grouped digit stream's plainest form | HISTORY | the same; mask-preparation.md and `carry_token`'s page |
| [`gather_rate`](gather_rate.md) | the gather's access pattern a row: scattered rows into shared memory, the image out by one bulk copy | HISTORY | the same; cited by `gather_group`'s and `decode_ring`'s pages |
| [`value_gather`](value_gather.md) | a 128-byte value by a warp's own scattered load, beside the bulk engine's request | CURRENT EVIDENCE | KERNEL_STANDARDS section 33, [`budgets.md`](../internals/tools/budgets.md) |
| [`mask_prep`](mask_prep.md) | a group's word and its live tokens' counts from a level-side's mask, the lab's own kernel | HISTORY | mask-preparation.md, as "the forms before this one": the library's pass writes leaf groups' lines ([`mask_prepare_time`](mask_prepare_time.md)) |
| [`mask_prepare_time`](mask_prepare_time.md) | what the library's mask-preparation pass costs a token, writing a side's leaf groups' lines and counts | CURRENT EVIDENCE for the pass's cost a token; its leaf-group keying is HISTORY (2026-11-29: the pass is keyed by the tile) | ARCHITECTURE, mask-preparation.md, the pass's internals page, open-work |
| [`reg_trade`](reg_trade.md) | two warpgroups trading registers with `setmaxnreg`: when the compiler honours it, its cost, the state across it | CURRENT EVIDENCE | KERNEL_STANDARDS section 5, [`tensor.md`](../internals/common/atoms/tensor.md), open-work |
| [`reg_five`](reg_five.md) | a CTA of five warpgroups trading registers among its roles | CURRENT EVIDENCE | budgets.md, carry_window |

## The toolkit's move to 13.5: records that carry the 13.0 build

Every record under `data:records/fsla/measure/lab/` but `carry_token`'s carries the 13.0 build (`Build cuda_13.0.r13.0/compiler.36260728_0`;
`carry_token`'s two records, of 2026-11-23, carry 13.5); the tree's toolkit
is 13.5 ([`docs/KERNEL_STANDARDS.md#s26`](../KERNEL_STANDARDS.md#s26): a new toolkit re-runs the experiments its rules cite). A
`[COMPILER]` or `[MACHINE]` rule's records, by what each needs:

- RE-READ UNDER 13.5, no GPU (`bazel build //measure/lab:<name>`, its validation, and `bazel run //measure/lab:<name>.run -- sass` for the registers: the build's declared SASS counts hold, no
  `setmaxnreg` notice, and each kernel's registers are the record's): `collective_branch` (sm_90a: no `CALL` in any of the five
  forms, one `WARPSYNC.COLLECTIVE` before each of the 8 shuffles in the two role forms, none in the others -- the form its page
  declares), `reg_trade` (no `setmaxnreg` notice, registers 128 and 126, [§5](../KERNEL_STANDARDS.md#s5)'s `[COMPILER]` form),
  `wgmma_regs` (the narrowing's `F2FP.BF16.F32.PACK_AB` per bf16 pair, its seven forms' registers 34 to 70,
  [§2](../KERNEL_STANDARDS.md#s2)), `intra_chain` (the cast form `I2FP.F32.S32` declared as `STEP_XU`, its twelve kernels'
  registers, [§29](../KERNEL_STANDARDS.md#s29) item 6).
- OWED TO THE NEXT H100 SESSION (cycles or rates: a GPU run; the record is replaced by the run, its rule stands on the 13.0
  record until then): `wgmma_regs` sm_90a (§2's 110-cycle narrowed step); `reg_trade` sm_90a (§5's trade of about 200 cycles a
  warp); `state_move`, `load_rate` and `value_gather` sm_90a ([§33](../KERNEL_STANDARDS.md#s33)'s scattered 128-byte row: the bulk
  copy 32.8 cycles, one warp's loads 33.0, four warps' 8.5); `intra_chain` sm_90a (§29 item 6's 985 cycles against 1,336);
  `smem_rates` sm_90a, with its sm_86 record, history (Ampere is deleted; the shared-memory rates §29's price list is checked against); `facts_block` sm_90a,
  its record sm_86, history (§26.3 `ee`: the floor counts the writes); `collective_branch` sm_90a, its record sm_86, history (§26.3 `b`: what the
  inline `WARPSYNC.COLLECTIVE` form costs on an H100 is unmeasured).
- OWED, NOT RE-READABLE HERE: `drain` (sm_86, history; §26.3 `q`'s re-check on sm_90a is owed, and its experiment lives on the branch
  `ampere`, no source in this tree); `reg_trade`'s two refused forms (compiled once, recorded on [`reg_trade`](reg_trade.md), their
  sources not kept: their 13.5 compile is owed with the next `reg_trade` run).
