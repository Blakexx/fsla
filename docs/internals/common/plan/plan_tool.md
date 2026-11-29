# `plan_tool` (`csrc/fsla/src/common/plan/plan_tool.cpp`)

The planner ([`planner.md`](planner.md)) and a kernel's launch function on a synthetic environment: the kernel (`--kernel decode`, `--kernel prefill`, `--kernel mask_prepare` or one of the four entmax kernels), the
device's facts and the call's given on the command line, no GPU. For decode ([`decode_launch.md`](decode_launch.md)) it prints the descriptor, the arm (`d_v`, `levels`, `group`) and its arguments, the `levels:` line (`widths`, `row_offsets` and `stored`, the state's level order) and the launch's `layout:` line (`leaves`, `atoms`, `total_rows`); for the prefill ([`prefill_launch.md`](prefill_launch.md)) the descriptor, or with `--launch json` the launch's host half; for the mask-preparation pass the descriptor of a call of `width` and `levels`, refused by name outside its contract. For an entmax kernel ([`entmax_launch.md`](entmax_launch.md)) it prints the descriptor, the arm (`lw`, `ipt`, `alpha15` where the kernel has one, `logit`, `value`) and the launch (`klass`, `levels`); `--call` takes several calls, `;` between them, each printed in turn, and `--widths w,...` holds the launch's levels to its one width class (`class: one`, or the refusal). A refusal goes to stderr, exit 1. `//csrc/fsla:plan_tool` is its target;
`tests/unit/test_entmax_matcher.py` drives the entmax kernels with every width from 2, both alphas and bf16 planes, and each refusal (a width of 1, an fp32 plane); `tests/unit/test_planner.py` drives it with devices of other SM counts in range, a count and facts out of range, and calls outside the contract (the group and the state's level order among them).

    plan_tool --kernel decode --device cc=900,regs_per_sm=65536,smem_per_sm=233472,smem_per_cta_optin=232448,max_threads_per_sm=2048,sm_count=120 \
              --call d_v=48,levels=3,batch_heads=1,group=1,width_bits_1=4,...,stored_level_1=1,... [--model <text>]
    plan_tool --kernel prefill --device ... --call d_v=64,levels=2,decay=0,tokens=4096,batch_heads=1,stateful=0,... [--launch json]

`--launch json` is the prefill's: the launch's host half of a call is printed ([`prefill_launch.md`](prefill_launch.md)) as JSON: `levels`, `width_bits`, `leaves` (a batch-head's), the arm's `dv` and `slices`, its `leaf_budget`, `cta_leaves` (a CTA's box), `ctas_per_head`, `inner` (the state's storage-innermost level), `window` and `windows`, and `kernels`: `owed` (with the kernels it waits on) while the prefill is
an owed descriptor, `built`, or `outside the contract`. The launch needs no contract check, so it is printed from the call's facts either way; a fact out of its range aborts. A call of one kernel is refused naming a fact only the other states.

`--segments length,max_tokens,max_heads,batch,heads,window;...` stands alone and needs no device: the segment plan ([`segments.md`](segments.md)) of each
call of `batch` sequences of `heads` write heads, a line of JSON (`steps`, `tokens`, and a head block's `sequences` and `heads`; a maximum 0 is no limit,
`steps` 0 a call with no plan).

`--policy widths/masked/heads/value_width/limit/window` stands alone and needs no device: a step's policy under `limit` bytes ([`segments.md`](segments.md#policy))
as one line of JSON, `tokens` and `heads` (`heads` 0: every head; `tokens` 0: no step fits), the shape as `--step` takes it.

`--step widths/masked/heads/value_width/windows/window` stands alone and needs no device: a step's bytes ([`segments.md`](segments.md#step)) as one line of JSON,
`workspace` and `operands`; the first three are comma lists (the levels' widths; each side's masked levels, a bit a level, and batch-heads, the read side first).

`--cta-carve w,... --write-density n,... --read-density n,...[/n,...]` stands alone and needs no device: the carve ([`cta_carve.md`](cta_carve.md)) of levels of width `2^w` (log2 values), the write side's densities and each read head's (1 to 8 heads, apart by `/`), one number a level, printed as one line of JSON, a read field a list with an entry a read head (`read_heads` of them):
the carve's every field (`write_density` and `read_density` as clamped into 1..256, the derived groups, `write_order` and `read_order` (each side's loop order over the levels, outermost first), `carve_bits`, `cta_leaves`, `split_level`, `folds`, `fold_bits`, `fold_leaves`, the sets, `unit_bits` (lists a level) and `unit_ctas`), then the launch's `ctas_per_head` of those widths
and `units_per_head`, their quotient (the carve holds no count of a head: the tool joins the two). The carve is total, so no density is refused. Each flag takes several calls, `;` between them, one line each.

`--carry-carve widths/write/read/heads,tokens,dv,budget,head_dv,write_heads,inner/supply,mapping,mask,fold_cap[/box[/fold_tile/read_tile]]` stands alone and needs no
device: the carry's carve of a call by its work function ([`carry_work.md`](carry_work.md)): the level widths in digits, each side's densities in 256ths (1 to 256,
256 whole), the read heads, tokens, the arm (the CTA's channel share and leaf budget), the write head's value width and the write heads the call's floor counts, the
storage-innermost level; the form as numbers (`CarrySupply`, `CarryMapping`, `CarryMask` -- 0 a per-level pass, 1 no pass, any other refused -- and the fold cap). With no box it prints the search's; with a box, that box
solved; with tiles too, those tiles priced in it. One line of JSON a call (`;` between them): the box, the folds' half, both tiles, the binding stream and its cycles,
each side's work and the total (`tensor`, `smem`, `issue`, `drain`, `l2` and the counts), the call's floor (`us`, its row, every row, the CTAs, the waves, the windows)
and `search`, the device's loop counts -- the codes, the table's entries, its keys (a density product a side) and those with a binomial's sum, their 16-term
chunks and the most a key holds, the boxes, the grows over them (`grows`), the most a box takes (`most_grows`) and the most nodes a grow's tile lattice holds (`most_nodes`) -- and `tables_agree`, the search over the table built as the device
builds it against the work function's own (the box, both tiles, the binding stream, its cycles and the readout's output line). A write head has 1 to 8 read heads. `measure/floors/carry_model/test_carry_work.py` drives it
against the desk model.

`--carry-plan widths/masked/heads/tokens/window` stands alone and needs no device: the planning launch's workspace of a call
([`carry_plan.md`](carry_plan.md#layout)) -- the levels' digits, each side's masked levels as a bit a level and its batch-heads (the read side first), the tokens
a head and the card's window -- as one line of JSON: `regions` (a level-side's byte offset, `side * 4 + level`, -1 where it has no mask), `words` (a range's
token words), `items` (the writers') and `bytes`, what `fsla::carry_plan_bytes` returns. Each flag takes several calls, `;` between them, one line each.
`tests/unit/test_carry_plan.py` drives it.
