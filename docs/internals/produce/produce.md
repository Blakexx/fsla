# The producer's fused forward

`csrc/fsla/src/produce/produce.cuh` is the producer's one launch from the hidden states to the op's operands (the owner's
ruling of 2026-11-27: one fused forward for inference and training). It is built as KERNEL_STANDARDS
[§19](../../rules/kernels/development-order.md) asks: the skeleton first -- its grid, roles, ring, job table, every output and its
tickets -- with each component a stub at its place, then one component at a time against its line of
[`tools/budgets/produce.json`](#budget). Every component is built: the [PROJECTION](#projection), the SOLVE
([`solve.md`](solve.md)) on its accumulators, the [FORMAT](#format) and the masks, the [GAIN](#gain) and the
[VALUES](#values). Its gate is its oracle tier (every element of every output against the host's exact solve, `tests/oracle/`) and its
perf-cell row (`//measure/floors:produce.perf_run`); an experiment's run of the same CTA checked every routing of the test
matrix under the card's kill timeout (`data:records/fsla/measure/lab/produce_skeleton.run/20261129T193638Z-408742-39d444f7/output.json`). The library launches it ([the launch](#launch)) for every no-gradient CUDA call, and its device
oracle tier grades every plane against the composition in fp64 (`tests/oracle/test_produce_vs_composition.py`).

<a id="plan"></a>
## The plan and the outputs

`Plan` is the launch's one `__grid_constant__` parameter: the shape, each level's width, which level rows are MASKED,
the job table, and every output. A level has G + 1 ROWS, read head `g` at `g` and the write side at `G` (the owner's
order of 2026-11-27). A level-side's rows, scales and lo plane are one tensor over its heads (read head `g` of write head `w` is
query head `w G + g`); its masks are one a row (the owner's 2026-11-28 rulings):

| output | layout | why |
|---|---|---|
| rows, a level-side | u8 `[B, H, ceil(T / 64), ceil(b_l / 16), 64, 16]` (`H_w` on the write side): TILE-MAJOR, a (sequence, head)'s 64-token tiles, each its 16-digit blocks, a block a token's 16 bytes a line, pads zero ([`docs/specs/interface/op.md`](../../specs/interface/bundle.md)) | the public form is the layout its readers load cheapest (the owner's 2026-11-28 ruling on a level's public form); a warpgroup's 64 tokens are one tile, one contiguous run |
| scales, a level-side | fp32 `[B, H, T]`, head-major | a row's fp32 max; head-major so a share's scales are one run of whole 32-byte sectors: token-major over the heads, each sector is written in pieces by `H` CTAs and the L2 reads it back to merge, ~36 us of the cell's 161 (`data:records/fsla/measure/lab/write_pattern.run/20261128T220523Z-920449-1961a050/output.json`). The owner ruled the scales' layout a free axis on 2026-11-28 (the fastest, where no consumer is slower): the public form ([`docs/specs/interface/op.md`](../../specs/interface/bundle.md)); the one built reader of a call's scales, the readout's reader factor, is no slower head-major (`data:records/fsla/measure/lab/reader_factor.run/20261129T184906Z-509867-9e22fe6d/output.json`), and decode reads a token's scale through its strides |
| the lo plane, a level-side | int8, the rows' layout, written only with a gradient on (`produce_cta<..., LO>`) | the backward's residual, int8: `lo = rint(254 (255 r - hi))` in -127..127, `p = (hi + lo / 254) max / 255`, an exact zero (0, 0) (the owner's 2026-11-30 ruling on the lo byte, the signed residual at scale 254) |
| the gain, write level 0's | fp32 `[B, H_w, T]`, head-major, written only with a gradient on | the backward's: write level 0's scale carries `g x max`, so `d g = <d k0, k0 / g> x softplus'(y)` needs `g` apart, and `softplus'(y) = 1 - e^-g` is formed from it |
| masks, a masked (row, level) | i32 `[B, H_w, ceil(T / 32), b_l]`, token-packed | one per (head, level), the write side included (the owner's 2026-11-28 ruling on masks); a tied read head reads the write side's |
| values | bf16 `[B, T, H_w, d_v]`, token-major, raw | no scale a token (the 2026-11-28 values ruling); its readers take a token's values as one run |
| density | u8 `[G + 1, D]`, 255 where a row's level has no mask | the prefill's own input (`docs/specs/interface/masks.md`) |

A read row is a simplex, so its consumer applies its scale at expansion; the producer writes it as every other.

<a id="jobs"></a>
## The job table

A job is one ROW SPAN of one write head's columns: a write level (its `tied` bits naming the read heads whose planes take
copies of its rows, the owner's ruling of 2026-11-27), an untied read entry (its read head), or the values. One table serves every write head, so a
write head's work is one loop over it; a level job's width is its level's, read from the plan, never a second copy, and
a value job's is its span of the channels (`Job::span`, at most 256).

<a id="cta"></a>
## The grid and a CTA

A 1-D grid, a CTA a sequence's 128-token tile and a write head, tiles fastest so a write head's weights are served from L2
to its resident tiles. Tiles are a sequence's own, not the flattened `B T`'s: a warpgroup's 64 tokens then start a mask
word, so every word has one writer and no CTA waits on another (R22). A share past its sequence's end writes nothing.

<a id="roles"></a>
## The roles

Two MATH warpgroups, 64 tokens each, then one LOADER warpgroup: the math warpgroups issue the projection's steps on
one tensor pipe and run their epilogues on their own registers; the loader's thread 0 keeps the ring full. The loader
is a warpgroup so that its registers can move: `setmaxnreg` trades whole warpgroups. The SOLVE needs them. A job's 128
accumulators at the 256-wide class, plus the solve's working set, take more than 200 registers a thread, and ptxas
sizes a CTA's entry count by whole warpgroups (65,536 over 384 threads: 168). So the loader lowers itself to 40 and
each math warpgroup raises itself to what the card's register file leaves it (`Registers<Bt, CTAS>`: 232 on the H100's
64K), each role's whole body inside its own branch (`data:records/fsla/measure/lab/reg_trade.run/20261111T044002Z-68cff01d/output.json`: the form ptxas honours, ~200
cycles a warp once). One CTA an SM: at two, the file leaves a math thread 104, under the 232 the solve is built and
shown spill-free at (`kSolveRegisters`), and `Registers` refuses the instantiation at compile time (R22: that shape
leaves the set).

<a id="ring"></a>
## The ring

Stages of a tile's `x` `[128 x 64]`, a job's weights `[256 x 64]` and the gain's 16-row box (`kGainRow`, on a swizzle
atom's boundary, so its one row lies unswizzled; staged only by write level 0's job and zeroed once a stage at the CTA's
setup, every job's steps reading it, [the gain](#gain)) in bf16, each
row one 128-byte line under the 128-byte swizzle, 50 KB a stage, each stage with a FULL barrier (the loader's arrival stating the stage's bytes, which its tensor copies
complete) and an EMPTY barrier (every math thread's arrival: an arrival under a lane's branch inside the steps' pipeline
makes the toolkit serialize the steps, C7519). The stages are the `Ring` bytes of the CTA's one `SmemLayout`: it takes
what the card leaves, so the depth follows the card's budget -- what the bytes hold past the 1,024 of slack that puts the
first stage on the swizzle atom's boundary, four stages at the one CTA an SM the solve's registers allow on the H100 --
and degrades smoothly where shared memory is short (R12, R22). The barriers', the live words' and the gain rows' setup stores are
fenced to the copies' proxy before the CTA's first barrier, so a copy that later writes a gain row is ordered after them. <a id="math"></a>A math warpgroup runs each job's projection on the ring,
then the job's solve and epilogue.

<a id="projection"></a>
## The projection

A level job's logits are `x` times its span of `route_W`'s columns, a warpgroup's 64 tokens by its width class's
columns. `route_W` is stored `[H_w, C, hidden]`, hidden contiguous (the owner's ruling of 2026-11-27), which is
`wgmma`'s K-major B as it lies, so the weights need no relayout. The loader stages a K-step of 64 hidden a stage by
tensor copies: `x`'s tile as a sequence's own rows (past its end, and past the hidden width, the copy's zeros, so a
ragged tile or K tail needs no guard), the job's rows at its first column (`Job::column`, in `RouterLayout`'s order:
the write levels end to end, then each untied read entry, head by head). A class wider than 64 columns runs as
64-column steps on one A ([`docs/specs/kernels/carry-execution-tile.md`](../../specs/kernels/carry-execution-tile.md): a wider step buys no tensor time). Three
forms are the toolkit's terms for keeping the steps asynchronous (each otherwise serializes every step): the fence
sits in each stage's own block after its polled FULL wait (C7515: a fence before a loop of stages), the release is
every math thread's arrival (C7519: an arrival under lane 0's branch inside the pipeline), and `route_bias` is ADDED
behind the job's wait rather than loaded into the accumulators before the steps (C7515: a register the steps
accumulate defined by another instruction inside their pipeline). A job's bias is one form at every width: each thread loads its column pair of the job's span before the steps (two
guarded loads, their latency under the K-loop), and behind the wait stores it to its warpgroup's row of the job (two
rows a warpgroup, a job's parity's, so one rendezvous a job orders the job's reads after its writes and the next job's
writes after them), then adds a column pair a shared load at the lane's base and an immediate offset: no load in it
holds a 64-bit address or a predicate beside the 128 accumulators (a global load under its width does both, the
price in [`budgets.md`](../../guides/budgets.md)), so the row costs ~160 instructions a warp a job at the 256-wide class
whatever its width.

<a id="access"></a>THE SHARED ACCESSES the projection adds to the ring's (`docs/guides/bank-conflicts.md`), each conflict-free:

| access | lanes | addresses | banks |
|---|---|---|---|
| a bias row's store, `STS.64` | 128 a warpgroup, a thread its column pair | `row + 8 mine`: a warp's 256 contiguous bytes | each 8-lane phase 64 distinct bytes: distinct banks |
| a bias row's read, `LDS.64` a pair | a quad's lanes `t` its columns `2 t, 2 t + 1` of each 8 | `row + 8 t + 32 k`, k the pair: the quad's 32 contiguous bytes, every quad the same | a broadcast: 4 distinct addresses a warp |
| the gain part's `x` read, `LDS.128` | lane `t` its token `t & 1`'s half `t >> 1` | chunk `c = 4 (t >> 1) + (q ^ 2 (t & 1))` of its token's line at `c ^ (row & 7)` | a quarter-warp's 8 lanes: two token rows' sets of parities `{0, 2, 4, 6} ^ k` and `^ (k ^ 1)`, 8 distinct chunks |
| the gain part's row read, `LDS.128` | every lane its half's chunk | the gain row's chunk `c`, unswizzled | 4 distinct chunks a quarter-warp, the rest broadcasts |
The job's first stage zeros the accumulators, so a
stage's steps never wait on a clear. ptxas forms the steps' descriptors on the vector path at the solve's 232
registers and moves them to uniform registers, four moves a step ([`budgets.md`](../../guides/budgets.md)): the K-loop's
~145 instructions a stage a warp at the 256-wide class issue in ~290 cycles a scheduler of a stage's 1,024 or more, so
issue does not bind. The value job stages its K-steps the same way, its span of `v_W` (`{hidden, d_v, H_w}` in
16-row boxes); write level 0's job stages the gain's column besides its own ([the gain](#gain)).

<a id="gain"></a>
## The gain

The write gain `g = softplus(z + gain_bias)` is one more column of `route_W` (its trailing one, the routing's
`gain_columns`), and it multiplies write level 0's scale, so it is formed inside WRITE LEVEL 0'S JOB, the one job that
holds that row ([`docs/specs/interface/operands.md`](../../specs/interface/operands.md)). The loader stages the column's 16-row box (its one
row, the copy's zeros past `C`) in each of the job's stages after the widest class's weights (`kGainRow`, a swizzle
atom's boundary, so the row lies unswizzled). The job's tensor steps have no columns to spare for it -- at the cell
write level 0 fills the 256-wide class, the widest -- and a second step form beside a class's is a second projection
site, which makes ptxas serialize every step of the kernel (C7511). So the gain's dot product runs on the CUDA cores
UNDER the stage's steps: after a stage's steps issue, each lane takes its quad's tokens' products with the gain's row
over half the stage's 64 hidden (`gain_part`: four 16-byte reads of its token's `x` line, in an order that keeps a
quarter-warp's reads on distinct banks under the swizzle, four of the row's, 32 fp32 products), and the stage's release
follows its reads. A step is one block ([`docs/guides/ilp.md`](../../guides/ilp.md)), so the part runs
under EVERY job's steps, never behind a branch on the job: a job that carries no gain reads its stage's gain row --
zeroed once a stage at the CTA's setup, or the last gain box staged there -- and its part is dropped. The cost is issue
and shared reads under steps that bind neither: about 60 instructions a stage a warp in line (a width class's step loop
206 at 256, 173 at 128, 156 below, SASS), two warps a scheduler about 410 issue cycles of a stage's 1,024-1,150, and
about 190 shared wavefronts a stage beside the steps' operand reads. Once the job's accumulators land, a shuffle sums the halves and `form_gain` takes the softplus (fp32,
`max(y, 0) + log1p(e^-|y|)`); the epilogue stores the write row's scale as `g x max`, the tied read heads' copies keep
it ungained, as the composition's read levels are, and with a gradient on `g` is saved head-major for the backward
([the plan](#plan)). The value job reads no other job's output, so its place in the table is free; it runs last, where
its one class's K-loop needs no solve beside it.

<a id="values"></a>
## The values

The value job's accumulators are `x v_W^T` for its span of channels, at its span's own class (the cell's 64 channels
the 64-wide class, every accumulator stored), stored RAW (the 2026-11-28 values ruling): a
channel pair a 4-byte bf16 store at the token's run and an immediate offset, a quad's four lanes 16 contiguous bytes,
a warp's store 8 tokens' runs.

<a id="epilogue"></a>
## The epilogue

A write job writes its write row and copies the rows (never the mask) to each tied read head; a read job writes its read
head's row; the value job's own body writes the values ([the values](#values)).
`store_scales` writes a level-side's scales (a quad's lane 0 its two tokens': a warp's 8 consecutive tokens one 32-byte
sector, head-major), write level 0's row gained. <a id="stores"></a>A level job's rows, lo plane and mask are its
format's ([the format](#format)); the values' stores are 4-byte channel pairs, so a plan's `d_v` is even (the host
refuses an odd one).

<a id="format"></a>
## The format and the masks

A level job's rows are formed in its own registers once its solve has made each value a ratio `r` of the row's max
(entmax's `(1 - z / tau)_+` to its power, `z` shifted by the max; softmax's `e`, max 1): each digit `rint(255 r)` is
the low byte of one FFMA that adds 1.5 x 2^23 (`docs/guides/budgets.md`; a pad column's ratio is 0, a pad token's set
to 0), and with a gradient on the lo byte `rint(254 (255 r - hi))` the low byte of a second (two's complement where it
is negative), `level_bytes`. A quad's lanes hold a token's 16-digit block two bytes a lane, at `2 t` and `8 + 2 t`;
two shuffles and a byte permute give lane `t` the line's word `t` (`line_word`), so the warp stores 8 tokens' 16-byte
lines, 128 contiguous bytes of the tile, a block at a time as it is formed. A tied read head's copy reads the lane's
own stored words back (its own stores, so program order is the only order) after the blocks: it holds no words across
them, and its round trip is a tied routing's.

THE MASK of a masked (row, level) is the digits' nonzero ballot: each value's ballot is its 4 columns' 8 tokens of the
warp, the lane group whose slot the value is keeps it, and every two blocks a slot's two ballots become the column's
16-bit half of the token-packed word (`column_bits`), the warp's 16 tokens one half; the stores and the count follow
the last collective, and a warp's live count is one shared add. The row's blocks, the tied heads, the share's
emptiness and the roles' branch are votes (warp-uniform): a collective after a branch ptxas cannot prove uniform gets a
divergence guard and a whole fallback copy of the code after it, which here was ~8K instructions and every spill
([`budgets.md`](../../guides/budgets.md)).


<a id="solve"></a>
## The solve

A row's entmax or softmax threshold, solved on its job's accumulators, is a FREE AXIS (the owner's ruling of
2026-11-28): any method -- Newton, Halley, bisection, a sorted or
bracketed hybrid, packed half precision -- chosen by measured speed and held to the producer's accuracy class against
the fp64 oracle. It has its own floor, its design's instructions over the issue rate: an exact start and one verifying
pass, about 980 cycles a 64-token block whatever the tokens (`data:records/fsla/measure/lab/entmax_solve.run/20261129T184416Z-344628-fd886cf3/output.json`).
The climb's pick is BINS 16 JUMP, the jump from the threshold of 16 bins'
maxima, confirmed on an H100: 3,187 / 2,827 / 1,756 / 2,357 cycles a block on random, near-the-boundary, collapsed and
five-times-the-scale tokens, within 5% of its prediction and 0.83 / 0.66 / 0.87 / 1.03 of start 8, the first run's
fastest; about 101 us at the cell (`data:records/fsla/measure/lab/entmax_solve.run/20261129T184416Z-344628-fd886cf3/output.json`).

BUILT in that form: `solve.cuh` ([`solve.md`](solve.md)), one body that the CTA and the deleted experiment of
`data:records/fsla/measure/lab/entmax_solve.run/20261129T184416Z-344628-fd886cf3/output.json` both call. It covers the 16 bins' jump at entmax 1.5 and 2,
and the softmax, at the width classes 16 to 256. A math warpgroup's job (`run_job`) picks the job's width class
with `uniform_switch`, runs the projection into that class's accumulators, then (the `solve` phase of the tracer) adds the
bias, sets the pads and solves the row at the job's activation, then forms its rows ([the format](#format)).

<a id="density"></a>
## The tickets

One join with no host read and no clear between launches: the launch's last CTA turns the live counts into the density bytes,
the nearest 256th held to 1..256 less one, `clamp((2 * 256 * live + total) / (2 * total), 1, 256) - 1` (`docs/specs/interface/op.md`
[§2.6](../../specs/interface/density.md): the library's helpers' rule), and zeroes them; a tied read head's byte is its write
side's count, found by its level's write job's `tied` bits, since it reads the write side's mask -- whatever buffer the
plan's mask entry for it names. Thread 0 adds the CTA's counts and takes the launch's ticket, one atomic round trip at the
launch's end.

<a id="trace"></a>
## The tracer

`produce_cta` takes a tracer: the library's `NoTrace` is nothing; a tracer that stamps each phase (`Site`) and each ring
barrier's wait and arrival through warpline, so the composed kernel is read by its timeline in its perf-cell row's stamped run, is
owed (KERNEL_STANDARDS [#stepped](../../rules/kernels/measurement.md)).

<a id="launch"></a>
## The launch

`fsla::produce::produce_forward` (`produce.cu`, the op `produce_forward`) is the library's one launch of the CTA above:
`produce_kernel<Bt, LO>`, a CTA an item at one CTA an SM, its launch's edges stamped behind the compile switch (the stamped
variant's alone; the production kernel carries none). It exists so that the call's bundle is the kernel's planes as written:
`fsla.ops.produce` ([`produce.py`](../../../fsla/ops/produce.py)) allocates every plane in its reader's form ([the plan](#plan)),
and the call's own zeroed tickets (`docs/specs/interface/descriptors.md`: a call builds its workspace), and hands them with `x` and the weights to the
op; the host half checks them against the routing's facts, lowers the routing to the job table and encodes the four tensor maps
through the driver's encoder (reached by the runtime's entry-point query, so the library links no driver). The integers the call
passes carry the C++'s meaning -- the solve's codes, a mask's slot, the counts' size, the rows' grains -- and
`tests/unit/test_produce_plan_facts.py` holds the Python's names to the headers'. Every no-gradient CUDA call takes it; a call
carrying a gradient takes the composition until the backward reads the lo plane ([`docs/specs/precision/lo-plane.md``](../../specs/precision/lo-plane.md)).
The device oracle tier is `tests/oracle/test_produce_vs_composition.py`.

<a id="sass"></a>
## As compiled (sm_90a)

The SASS gate's findings the kernel keeps are DECLARED beside its unit (`csrc/fsla/BUILD.bazel`, with their counts), each the
design's: the CTA's item by two divisions once (`item_of`); a level-side's tile address in 64 bits once a job (the planes the
plan admits pass 2^31 bytes); a tied read head's copy reading back the lane's own stored words, and the tickets' counts read
once a launch (loads in and behind a trip); the joins of a lane's own stores once a job (quad lane 0's scales, lane 0's live
count, the gain's quad lanes, the share's last-token guards). No step loop branches: the gain's part runs in every
job's steps ([the gain](#gain)). A job's weight boxes are
counted by a shift (a box 64 rows or 16), so the loader divides by nothing.

<a id="decode"></a>
## The decode producer

A decode step's producer is weight-bound: its grid is the write heads by the jobs, so at a small `H_w` it fills few of
the card's SMs, a cost in SMs used and not in the data. The producer accepts that underfilled grid (the owner's ruling
of 2026-11-27): a configuration's cost is its own, with no second strategy beside it. Splitting the hidden axis across
CTAs, joined by a cluster or a second kernel, gets a measured row only if a decode measurement shows the producer binds the
step.

<a id="floor"></a>
## The floor

[`measure/floors/produce.work.json`](../../../measure/floors/produce.work.json) declares the kernel's work at the cell
`layer-alt-entmax1.5-256x256-T65536-h4` -- the windows' projection (the level jobs' and the value job's m64n64k16
steps, `x` read from L2 once a job, `route_W` -- the gain's column with write level 0's -- and `v_W` from L2; the gain's
products on the CUDA cores, issue under the steps) and the epilogues' outputs, 323.0 MB written to HBM -- and
at warpline's H100 card (`h100-80gb-hbm3`, its probe's rates, the warpgroup MMA's `tensor m64n64k16 bf16.f32` row among them)
warpline's floor is 135.4 us at hidden 256, the tensor row binding (the epilogues' writes alone 99.3 us). The weights'
544.5 KB shared footprint is priced by the card's `l2.shared` row at 128 KB, the largest measured footprint under it. The solve adds no bytes; its price is issue on the math warps ([the budget](#budget)). Its `kernel_floor` waits on the library launch's stamped run
manifest (`//measure/floors:produce.perf_run`, warpline's standard counters).

<a id="budget"></a>
## The budget

[`tools/budgets/produce.json`](../../../tools/budgets/produce.json) states each component's warp instructions a CTA at the
cell -- its trips times the SASS price of its trip, read from the built kernel -- its registers, and each phase's cycles.
