# The lab's experiments

One page per experiment, mirroring `measure/lab/experiments/<name>.cu`: the question it asks of the machine, its
method, its record (a sample's output, `data:records/fsla/measure/lab/<name>.run/<run>/output.json`) and what it settled. How an experiment is written, run
and recorded, and what guards a measurement, is [`docs/internals/tools/lab.md`](../internals/tools/lab.md); a law
about the machine cites the experiment it rests on ([`docs/KERNEL_STANDARDS.md#s26`](../KERNEL_STANDARDS.md#s26)).

| experiment | kind |
|---|---|
| [`collective_branch`](collective_branch.md) | experiment |
| [`smem_rates`](smem_rates.md) | experiment |
| [`reg_trade`](reg_trade.md) | experiment |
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
| [`drain_rate`](drain_rate.md) | experiment |
| [`state_image`](state_image.md) | experiment |
| [`wgmma_width`](wgmma_width.md) | experiment |
| [`intra_window`](intra_window.md) | experiment |
| [`call_pair`](call_pair.md) | experiment |
| [`carry_skeleton`](carry_skeleton.md) | experiment |
| [`carry_supply`](carry_supply.md) | experiment |
| [`carry_fold`](carry_fold.md) | experiment |
| [`carry_list`](carry_list.md) | experiment |
| [`carry_fetch`](carry_fetch.md) | experiment |
| [`carry_roles`](carry_roles.md) | do the 2026-11-29 form's four roles -- two folds with register A, the readout with its own adds, a light 4-warp supply -- fit a 512-thread CTA's registers under `setmaxnreg` | CURRENT EVIDENCE | the form's register pool ([`hopper-carry.md`](../architecture/hopper-carry.md#the-cta)) |
| [`wgmma_selfpipe`](wgmma_selfpipe.md) | does a self-pipelined warpgroup, its next register A expanded under the running step, reach the tensor pipe's rate; do a readout's adds from registers overlap its next block's steps | CURRENT EVIDENCE | the form's no-ping-pong and the adds' overlap ([`hopper-carry.md`](../architecture/hopper-carry.md#no-ping-pong), [`#output-adds`](../architecture/hopper-carry.md#output-adds)) |
| [`carry_carve`](carry_carve.md) | what the carry's carve -- the planning launch's search, the work function's over every budget-filling box -- costs on the device once a call, in one CTA | CURRENT EVIDENCE (an H100, stored 2026-11-29: sample `20261129T184046Z-772263-22500115`) | the carve ([`hopper-carry.md`](../architecture/hopper-carry.md#carve)), [`carry_work.md`](../internals/common/plan/carry_work.md#device) |
| [`carry_plan`](carry_plan.md) | what the planning launch costs a call alone, and how much of it the carry sees launched dependent on it (eager, a graph, programmatic or plain) | CURRENT EVIDENCE (an H100, stored 2026-11-29: sample `20261129T184120Z-011567-0540838d`; the narrow tiles' cut and the writers from the items since, their rows predicted) | the mask form ([`hopper-carry.md`](../architecture/hopper-carry.md#mask-pass)), [`carry_plan_kernel.md`](../internals/carry_plan/carry_plan_kernel.md#budget), [`carry_entry.md`](../internals/carry/carry_entry.md#prologue) |
| [`readout_role`](readout_role.md) | experiment |
| [`value_cast`](value_cast.md) | experiment |
| [`pool_fill`](pool_fill.md) | experiment |
| [`carry_window`](carry_window.md) | experiment |
| [`carry_token`](carry_token.md) | experiment |
| [`add_rate`](add_rate.md) | experiment |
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
| [`l2_policy`](l2_policy.md) | experiment |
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
| [`gather_group`](gather_group.md) | the gather of a sparse block's window in the grouped digit stream's plainest form | `carry_token`'s page |
| [`gather_rate`](gather_rate.md) | the gather's access pattern a row: scattered rows into shared memory, the image out by one bulk copy | `gather_group`'s and `decode_ring`'s pages |
| [`reg_trade`](reg_trade.md) | two warpgroups trading registers with `setmaxnreg`: when the compiler honours it, its cost, the state across it | KERNEL_STANDARDS section 5, [`tensor.md`](../internals/common/atoms/tensor.md), open-work |

## The toolkit's move to 13.5: records that carry the 13.0 build

Every record under `data:records/fsla/measure/lab/` but `carry_token`'s carries the 13.0 build (`Build cuda_13.0.r13.0/compiler.36260728_0`;
`carry_token`'s two records, of 2026-11-23, carry 13.5); the tree's toolkit
is 13.5 ([`docs/KERNEL_STANDARDS.md#s26`](../KERNEL_STANDARDS.md#s26): a new toolkit re-runs the experiments its rules cite). A
`[COMPILER]` or `[MACHINE]` rule's records, by what each needs:

- OWED, NOT A RE-RUN OF A DELETED EXPERIMENT: a rule whose record predates the toolkit stands on that record (its `data:` path in the rule's citation); an experiment the lab no longer keeps
  (it keeps what a current component's part harness or a tool at run time needs) is re-measured by a new experiment written for it when the rule it serves is next changed.
