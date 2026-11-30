# The lab's experiments

One page per experiment, mirroring `measure/lab/experiments/<name>.cu`: the question it asks of the machine, its
method, its record (a sample's output, `data:records/fsla/measure/lab/<name>.run/<run>/output.json`) and what it settled. How an experiment is written, run
and recorded, and what guards a measurement, is [`docs/internals/tools/lab.md`](../internals/tools/lab.md); a law
about the machine cites the experiment it rests on ([`docs/KERNEL_STANDARDS.md#s26`](../KERNEL_STANDARDS.md#s26)).

| experiment | kind |
|---|---|
| [`collective_branch`](collective_branch.md) | experiment |
| [`smem_rates`](smem_rates.md) | experiment |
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
| [`gather_pass`](gather_pass.md) | experiment |
| [`cast_cluster`](cast_cluster.md) | experiment |
| [`value_gather`](value_gather.md) | experiment |
| [`value_fetch`](value_fetch.md) | experiment |
| [`carry_skeleton`](carry_skeleton.md) | experiment |
| [`carry_supply`](carry_supply.md) | experiment |
| [`carry_fold`](carry_fold.md) | experiment |
| [`carry_list`](carry_list.md) | experiment |
| [`carry_fetch`](carry_fetch.md) | experiment |
| [`step_swizzle`](step_swizzle.md) | experiment |
| [`carry_roles`](carry_roles.md) | do the 2026-11-29 form's four roles -- two folds with register A, the readout with its own adds, a light 4-warp supply -- fit a 512-thread CTA's registers under `setmaxnreg` | CURRENT EVIDENCE | the form's register pool ([`hopper-carry.md`](../architecture/hopper-carry.md#the-cta)) |
| [`wgmma_selfpipe`](wgmma_selfpipe.md) | does a self-pipelined warpgroup, its next register A expanded under the running step, reach the tensor pipe's rate; do a readout's adds from registers overlap its next block's steps | CURRENT EVIDENCE | the form's no-ping-pong and the adds' overlap ([`hopper-carry.md`](../architecture/hopper-carry.md#no-ping-pong), [`#output-adds`](../architecture/hopper-carry.md#output-adds)) |
| [`carry_carve`](carry_carve.md) | what the carry's carve -- the planning launch's search, the work function's over every budget-filling box -- costs on the device once a call, in one CTA | CURRENT EVIDENCE (an H100, stored 2026-11-29: sample `20261129T184046Z-772263-22500115`) | the carve ([`hopper-carry.md`](../architecture/hopper-carry.md#carve)), [`carry_work.md`](../internals/common/plan/carry_work.md#device) |
| [`carry_plan`](carry_plan.md) | what the planning launch costs a call alone, and how much of it the carry sees launched dependent on it (eager, a graph, programmatic or plain) | CURRENT EVIDENCE (an H100, stored 2026-11-29: sample `20261129T184120Z-011567-0540838d`; the narrow tiles' cut and the writers from the items since, their rows predicted) | the mask form ([`hopper-carry.md`](../architecture/hopper-carry.md#mask-pass)), [`carry_plan_kernel.md`](../internals/carry_plan/carry_plan_kernel.md#budget), [`carry_entry.md`](../internals/carry/carry_entry.md#prologue) |
| [`readout_role`](readout_role.md) | experiment |
| [`value_cast`](value_cast.md) | experiment |
| [`pool_fill`](pool_fill.md) | experiment |
| [`load_rate`](load_rate.md) | experiment |
| [`carry_window`](carry_window.md) | experiment |
| [`carry_token`](carry_token.md) | experiment |
| [`add_rate`](add_rate.md) | experiment |
| [`slot_sum`](slot_sum.md) | experiment |
| [`step_queue`](step_queue.md) | experiment |
| [`fold_forms`](fold_forms.md) | experiment |
| [`gather_rate`](gather_rate.md) | experiment |
| [`decode_ring`](decode_ring.md) | experiment |
| [`decode_step`](decode_step.md) | experiment |
| [`gather_group`](gather_group.md) | experiment |
| [`step_rolled`](step_rolled.md) | experiment |
| [`entmax_solve`](entmax_solve.md) | experiment |
| [`launch_gap`](launch_gap.md) | experiment |
| [`carry_plan`](carry_plan.md) | experiment |
| [`stream_rate`](stream_rate.md) | experiment |
| [`newton_row`](newton_row.md) | experiment |
| [`projection_tile`](projection_tile.md) | experiment |
| [`mask_pack`](mask_pack.md) | experiment |
| [`tma_box`](tma_box.md) | experiment |
| [`l2_policy`](l2_policy.md) | experiment |
| [`dependent_launch`](dependent_launch.md) | experiment |
| [`produce_skeleton`](produce_skeleton.md) | experiment |
| [`reader_factor`](reader_factor.md) | experiment |
| [`write_pattern`](write_pattern.md) | experiment |

## The carry's experiments

<a id="carry"></a>Nineteen experiments measure the carry's components. The library's carry code is what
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
| [`carry_token`](carry_token.md) | the token-stream carry as a packet contract with a gather: a window's cost, which role waits on which, the registers' split | hopper-carry, CONSTITUTION, KERNEL_STANDARDS, open-work, for its rates and its register split (176 and 104, the desk model's fold and readout at depth 2; the library compiles at 184 / 80 / 64) |
| [`carry_window`](carry_window.md) | the roles measured apart -- values on M, a panel and drain warps -- run together under one CTA of the lab's composing: a window's cost and its waits | hopper-carry, ARCHITECTURE, CONSTITUTION, [`carry_floor.md`](../internals/tools/carry_floor.md), for its waits and the den's 5 to 6% |
| [`readout_role`](readout_role.md) | one readout warpgroup reading two boxes' images into one accumulator, its sums to a panel and drain warps adding them | carry_window, carry_floor.md |
| [`drain_rate`](drain_rate.md) | an SM's capacity for fp32 adds into global memory, by warps issuing and by how the rows spread | hopper-carry (the readout's own adds, the rate the desk model prices them at) |
| [`drain_role`](drain_role.md) | a drain role pulling two warpgroups' partials from shared memory and adding f16 pairs | lab pages |
| [`bulk_drain`](bulk_drain.md) | a panel's leave by one bulk reduction a panel or a span, against the warps' own reductions | `drain_rate`'s page |
| [`fold_forms`](fold_forms.md) | the fold's step by where its coefficients are, a shared-memory tile or the warpgroup's registers with tokens on M by classes (the register form runs 1.40 to 1.80 times the tile form) | the lab tool's index |
| [`fold_stream`](fold_stream.md) | a box folded from one pass over the tokens with no list, by the step's width | the lab tool's index |
| [`gather_pass`](gather_pass.md) | the re-arrangement of live (token, digit) pairs through shared memory in a gather kernel | [`ARCHITECTURE.md` section 6.2](../ARCHITECTURE.md#62-the-planning-launch), for why the library has no gather kernel |
| [`gather_group`](gather_group.md) | the gather of a sparse block's window in the grouped digit stream's plainest form | `carry_token`'s page |
| [`gather_rate`](gather_rate.md) | the gather's access pattern a row: scattered rows into shared memory, the image out by one bulk copy | `gather_group`'s and `decode_ring`'s pages |
| [`value_gather`](value_gather.md) | a 128-byte value by a warp's own scattered load, beside the bulk engine's request | KERNEL_STANDARDS section 33, [`budgets.md`](../internals/tools/budgets.md) |
| [`mask_prep`](mask_prep.md) | a group's word and its live tokens' counts from a level-side's mask, the lab's own kernel | the planning launch's writers' form ([`ARCHITECTURE.md` section 6.2](../ARCHITECTURE.md#62-the-planning-launch)) |
| [`reg_trade`](reg_trade.md) | two warpgroups trading registers with `setmaxnreg`: when the compiler honours it, its cost, the state across it | KERNEL_STANDARDS section 5, [`tensor.md`](../internals/common/atoms/tensor.md), open-work |
| [`reg_five`](reg_five.md) | a CTA of five warpgroups trading registers among its roles | budgets.md, carry_window |

## The toolkit's move to 13.5: records that carry the 13.0 build

Every record under `data:records/fsla/measure/lab/` but `carry_token`'s carries the 13.0 build (`Build cuda_13.0.r13.0/compiler.36260728_0`;
`carry_token`'s two records, of 2026-11-23, carry 13.5); the tree's toolkit
is 13.5 ([`docs/KERNEL_STANDARDS.md#s26`](../KERNEL_STANDARDS.md#s26): a new toolkit re-runs the experiments its rules cite). A
`[COMPILER]` or `[MACHINE]` rule's records, by what each needs:

- RE-READ UNDER 13.5, no GPU (`bazel build //measure/lab:<name>`, its validation, and `bazel run //measure/lab:<name>.lab -- sass` for the registers: the build's declared SASS counts hold, no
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
  `smem_rates` sm_90a (the shared-memory and global-path prices §29's price list and hardware.md cite); `collective_branch` sm_90a (§26.3 `b`: what the
  inline `WARPSYNC.COLLECTIVE` form costs on an H100 is unmeasured).
- OWED, NOT RE-READABLE HERE: `reg_trade`'s two refused forms (compiled once, recorded on [`reg_trade`](reg_trade.md), their
  sources not kept: their 13.5 compile is owed with the next `reg_trade` run).
