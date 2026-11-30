# The producer's fused forward: its skeleton and its solve

`csrc/fsla/src/produce/produce.cuh` is the producer's one launch from the hidden states to the op's operands (the owner's
ruling of 2026-11-27: one fused forward for inference and training). It is built as KERNEL_STANDARDS
[§19](../../KERNEL_STANDARDS.md#s19) asks: the skeleton first -- its grid, roles, ring, job table, every output and its
tickets -- with each component a stub at its place, then one component at a time against its line of
[`tools/budgets/produce.json`](#budget). The stubs write every output's zeros, so the skeleton fixes the final output
forms and phase structure before any real component lands. Built so far: the STORES, the [PROJECTION](#projection), the SOLVE ([`solve.md`](solve.md)) on its accumulators, the
[GAIN](#gain) and the [VALUES](#values); the SOLVE writes the level-sides' real scales. Its gate is the lab's
[`produce_skeleton`](../../lab/produce_skeleton.md): every element of every output written for every routing of the test
matrix, under the card's kill timeout, and the empty pipeline read by its timeline. Nothing in the library launches it
yet: the CUDA call raises `not_built("produce")` until the components land.

<a id="plan"></a>
## The plan and the outputs

`Plan` is the launch's one `__grid_constant__` parameter: the shape, each level's width, which level rows are MASKED,
the job table, and every output. A level has G + 1 ROWS, read head `g` at `g` and the write side at `G` (the owner's
order of 2026-11-27). A level-side's rows, scales and lo plane are one tensor over its heads (read head `g` of write head `w` is
query head `w G + g`); its masks are one a row (the owner's 2026-11-28 rulings):

| output | layout | why |
|---|---|---|
| rows, a level-side | u8 `[B, H, ceil(T / 64), ceil(b_l / 16), 64, 16]` (`H_w` on the write side): TILE-MAJOR, a (sequence, head)'s 64-token tiles, each its 16-digit blocks, a block a token's 16 bytes a line, pads zero ([api.md](../../api.md#tile-major)) | the public form is the layout its readers load cheapest (the owner's 2026-11-28 ruling on a level's public form); a warpgroup's 64 tokens are one tile, one contiguous run |
| scales, a level-side | fp32 `[B, H, T]`, head-major | a row's fp32 max; head-major so a share's scales are one run of whole 32-byte sectors: token-major over the heads, each sector is written in pieces by `H` CTAs and the L2 reads it back to merge, ~36 us of the cell's 161 ([write_pattern](../../lab/write_pattern.md)). The owner ruled the scales' layout a free axis on 2026-11-28 (the fastest, where no consumer is slower): the public form ([api.md](../../api.md#head-major-scales)); the one built reader of a call's scales, the readout's reader factor, is no slower head-major ([reader_factor](../../lab/reader_factor.md)), and decode reads a token's scale through its strides |
| the lo plane, a level-side | u8, the rows' layout, written only with a gradient on (`produce_cta<..., LO>`) | the backward's residual: `lo = round(255 (r + 0.5))`, `p = (hi + lo / 255 - 0.5) max / 255` (the owner's 2026-11-28 ruling on the lo byte) |
| the gain, write level 0's | fp32 `[B, H_w, T]`, head-major, written only with a gradient on | the backward's: write level 0's scale carries `g x max`, so `d g = <d k0, k0 / g> x softplus'(y)` needs `g` apart, and `softplus'(y) = 1 - e^-g` is formed from it |
| masks, a masked (row, level) | i32 `[B, H_w, ceil(T / 32), b_l]`, token-packed | one per (head, level), the write side included (the owner's 2026-11-28 ruling on masks); a tied read head reads the write side's |
| values | bf16 `[B, T, H_w, d_v]`, token-major, raw | no scale a token (the 2026-11-28 values ruling); its readers take a token's values as one run |
| growth | fp32 `[B, H_w, d_v]`: a channel's sum over the call's tokens of `|v| x` the token's largest write coefficient | the f16 output line's bound (the 2026-11-28 bound ruling) |
| density | u8 `[G + 1, D]`, 255 where a row's level has no mask | the prefill's own input (api.md §2.6) |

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
64K), each role's whole body inside its own branch ([reg_trade](../../lab/reg_trade.md): the form ptxas honours, ~200
cycles a warp once). One CTA an SM: at two, the file leaves a math thread 104, under the 232 the solve is built and
shown spill-free at (`kSolveRegisters`), and `Registers` refuses the instantiation at compile time (R22: that shape
leaves the set).

<a id="ring"></a>
## The ring

Stages of a tile's `x` `[128 x 64]` and a job's weights `[256 x 64]` in bf16, each row one 128-byte line under the
128-byte swizzle, each stage with a FULL barrier (the loader's arrival stating the stage's bytes, which its tensor copies
complete) and an EMPTY barrier (every math thread's arrival: an arrival under a lane's branch inside the steps' pipeline
makes the toolkit serialize the steps, C7519). The stages are the `Ring` bytes of the CTA's one `SmemLayout`: it takes
what the card leaves, so the depth follows the card's budget -- what the bytes hold past the 1,024 of slack that puts the
first stage on the swizzle atom's boundary, four stages at the one CTA an SM the solve's registers allow on the H100 --
and degrades smoothly where shared memory is short (R12, R22). The barriers' and live words' stores are fenced to the
copies' proxy before the CTA's first barrier. <a id="math"></a>A math warpgroup runs each job's projection on the ring,
then the job's solve and epilogue.

<a id="projection"></a>
## The projection

A level job's logits are `x` times its span of `route_W`'s columns, a warpgroup's 64 tokens by its width class's
columns. `route_W` is stored `[H_w, C, hidden]`, hidden contiguous (the owner's ruling of 2026-11-27), which is
`wgmma`'s K-major B as it lies, so the weights need no relayout. The loader stages a K-step of 64 hidden a stage by
tensor copies: `x`'s tile as a sequence's own rows (past its end, and past the hidden width, the copy's zeros, so a
ragged tile or K tail needs no guard), the job's rows at its first column (`Job::column`, in `RouterLayout`'s order:
the write levels end to end, then each untied read entry, head by head). A class wider than 64 columns runs as
64-column steps on one A ([CONSTITUTION R25](../../CONSTITUTION.md#r25): a wider step buys no tensor time). Three
forms are the toolkit's terms for keeping the steps asynchronous (each otherwise serializes every step): the fence
sits in each stage's own block after its polled FULL wait (C7515: a fence before a loop of stages), the release is
every math thread's arrival (C7519: an arrival under lane 0's branch inside the pipeline), and `route_bias` is ADDED
behind the job's wait rather than loaded into the accumulators before the steps (C7515: a register the steps
accumulate defined by another instruction inside their pipeline). A job's bias is one form at every width: each thread loads its column pair of the job's span before the steps (two
guarded loads, their latency under the K-loop), and behind the wait stores it to its warpgroup's row of the job (two
rows a warpgroup, a job's parity's, so one rendezvous a job orders the job's reads after its writes and the next job's
writes after them), then adds a column pair a shared load at the lane's base and an immediate offset. The global form
it replaces had two cases, a pair a load where the row fills its class and a guarded load a column under its width,
and the guarded case held its 64 loads beside the 128 accumulators with ptxas re-forming each load's 64-bit address
under its predicate: 752 instructions a warp a job at the 256-wide class against the pair case's 165, and the
register file's peak (229 of 232 live), which spilled the traced twin's stamp registers once anything beside it grew.
The job's first stage zeros the accumulators, so a
stage's steps never wait on a clear. ptxas forms the steps' descriptors on the vector path at the solve's 232
registers and moves them to uniform registers, four moves a step ([`budgets.md`](../tools/budgets.md)): the K-loop's
~145 instructions a stage a warp at the 256-wide class issue in ~290 cycles a scheduler of a stage's 1,024 or more, so
issue does not bind. The value job stages its K-steps the same way, its span of `v_W` (`{hidden, d_v, H_w}` in
16-row boxes); write level 0's job stages the gain's column besides its own ([the gain](#gain)).

<a id="gain"></a>
## The gain

The write gain `g = softplus(z + gain_bias)` is one more column of `route_W` (its trailing one, the routing's
`gain_columns`), and it multiplies write level 0's scale, so it is formed inside WRITE LEVEL 0'S JOB, the one job that
holds that row ([CONSTITUTION R23.3](../../CONSTITUTION.md#r23)). The loader stages the column's 16-row box (its one
row, the copy's zeros past `C`) in each of the job's stages after the widest class's weights (`kGainRow`, a swizzle
atom's boundary, so the row lies unswizzled). The job's tensor steps have no columns to spare for it -- at the cell
write level 0 fills the 256-wide class, the widest -- and a second step form beside a class's is a second projection
site, which makes ptxas serialize every step of the kernel (C7511). So the gain's dot product runs on the CUDA cores
UNDER the stage's steps: after a stage's steps issue, each lane takes its quad's tokens' products with the gain's row
over half the stage's 64 hidden (`gain_part`: four 16-byte reads of its token's `x` line, in an order that keeps a
quarter-warp's reads on distinct banks under the swizzle, four of the row's, 32 fp32 products), and the stage's release
follows its reads. Once the job's accumulators land, a shuffle sums the halves and `form_gain` takes the softplus (fp32,
`max(y, 0) + log1p(e^-|y|)`); the epilogue stores the write row's scale as `g x max`, the tied read heads' copies keep
it ungained, as the composition's read levels are, and with a gradient on `g` is saved head-major for the backward
([the plan](#plan)). The value job, which runs last since the growth reads every write level's scale, reads the gained
scale back from the stores quad lane 0 made itself.

<a id="values"></a>
## The values

The value job's accumulators are `x v_W^T` for its span of channels, at its span's own class (the cell's 64 channels
the 64-wide class, every accumulator stored), stored RAW (the 2026-11-28 values ruling): a
channel pair a 4-byte bf16 store at the token's run and an immediate offset, a quad's four lanes 16 contiguous bytes,
a warp's store 8 tokens' runs. Its GROWTH part, `|v|` times the token's largest write coefficient (the product of its
write levels' scales, the gain folded in: what quad lane 0 stored, read back and handed to its quad), is summed over the
warp's 8 lane groups by a scattered sum -- three shuffle steps, each lane keeping half -- so every lane then adds its
own `V / 8` channels to the running sums, one unbranched add a channel (a channel past the span adds zero at its
last): a per-lane branch around the add would put a convergence region in the job loop per channel.

<a id="epilogue"></a>
## The epilogue

A write job writes its write row and copies the rows (never the mask) to each tied read head; a read job writes its read
head's row; the value job's own body writes the values and adds the growth's part ([the values](#values)).
<a id="format"></a>`store_level` writes the scales the solve made (a quad's lane 0 its two tokens': a warp's 8
consecutive tokens one 32-byte sector, head-major) and is the format's and mask's place. <a id="stores"></a>The stores are the STORE COMPONENT. Its shape
answers what the skeleton's runs measured: a stub that divided a chunk's index by its run's chunks spent 29 of its ~46
instructions a 16-byte store on the division, and once that was gone the CTA was still latency-bound -- about two warps
a scheduler, each store's address reused by the next trip of a rolled loop -- with DRAM at half its peak. So a thread
keeps several independent 16-byte stores in flight, each with its own address, and walks a run with no division; a
contiguous run (a row tile, a lo tile, a share's mask words) is the warpgroup's in 16-byte chunks, and a share's
scales are a contiguous run (head-major). The values' stores are 4-byte channel pairs: a plan's `d_v` is even (the host
refuses an odd one).

<a id="solve"></a>
## The solve

A row's entmax or softmax threshold, solved on its job's accumulators, is a FREE AXIS (the owner's ruling of
2026-11-28): any method -- Newton, Halley, bisection, a sorted or
bracketed hybrid, packed half precision -- chosen by measured speed and held to the producer's accuracy class against
the fp64 oracle. It has its own floor, its design's instructions over the issue rate: an exact start and one verifying
pass, about 980 cycles a 64-token block whatever the tokens ([`entmax_solve`](../../lab/entmax_solve.md#the-climb)).
The climb's pick is BINS 16 JUMP, the jump from the threshold of 16 bins'
maxima, confirmed on an H100: 3,187 / 2,827 / 1,756 / 2,357 cycles a block on random, near-the-boundary, collapsed and
five-times-the-scale tokens, within 5% of its prediction and 0.83 / 0.66 / 0.87 / 1.03 of start 8, the first run's
fastest; about 101 us at the cell ([`entmax_solve`](../../lab/entmax_solve.md#climb-measured)).

BUILT in that form: `solve.cuh` ([`solve.md`](solve.md)), one body that the CTA and the lab's
[`entmax_solve`](../../lab/entmax_solve.md#the-producer) both call. It covers the 16 bins' jump at entmax 1.5 and 2,
and the softmax, at the width classes 16 to 256. A math warpgroup's job (`run_job`) picks the job's width class
with `uniform_switch`, runs the projection into that class's accumulators, then (the `solve` phase of the tracer) adds the
bias, sets the pads and solves the row at the job's activation. The rows, the lo plane and the masks are the format's
(a stub: zeros).

<a id="density"></a>
## The tickets

Two joins with no host read and no clear between launches. A (sequence, write head)'s last CTA turns the growth's
running sums into the output and zeroes them; the launch's last CTA turns the live counts into the density bytes,
`(2 * 255 * live + total) / (2 * total)` (api.md §2.6), and zeroes them. The op allocates the sums, counts and tickets
zeroed once. Thread 0 takes the tickets; the sequence's last CTA learns it through a shared flag and copies the growth a
thread a channel, so the launch's end waits on one atomic round trip, not `d_v` dependent ones in series (~13 us at the
cell, [write_pattern](../../lab/write_pattern.md)).

<a id="trace"></a>
## The tracer

`produce_cta` takes a tracer: the library's `NoTrace` is nothing; the lab's stamps each phase (`Site`) and each ring
barrier's wait and arrival through warpline, so the composed kernel is read by its timeline (KERNEL_STANDARDS
[#stepped](../../KERNEL_STANDARDS.md#stepped), [`lab.md#trace`](../tools/lab.md#trace)).

<a id="launch"></a>
## The launch

The library holds the CTA, `produce_cta<Bt, CTAS, LO, Tr>`, as the carry holds its own: no `__global__` is the library's until the op
launches one, and the lab's `produce_skeleton` defines the launch (`CTAS` CTAs an SM, reserving its layout's ring). The kernel's
`tools/coverage.json` entry comes with the library's launch; until then the lab kernel carries the floor's work.

<a id="decode"></a>
## The decode producer

A decode step's producer is weight-bound: its grid is the write heads by the jobs, so at a small `H_w` it fills few of
the card's SMs, a cost in SMs used and not in the data. The producer accepts that underfilled grid (the owner's ruling
of 2026-11-27): a configuration's cost is its own, with no second strategy beside it. Splitting the hidden axis across
CTAs, joined by a cluster or a second kernel, gets a lab row only if a decode measurement shows the producer binds the
step.

<a id="floor"></a>
## The floor

[`measure/floors/produce.work.json`](../../../measure/floors/produce.work.json) declares the kernel's work at the cell
`layer-alt-entmax1.5-256x256-T65536-h4` -- the windows' projection (the level jobs' and the value job's m64n64k16
steps, `x` read from L2 once a job, `route_W` -- the gain's column with write level 0's -- and `v_W` from L2; the gain's
products on the CUDA cores, issue under the steps) and the epilogues' outputs, 323.0 MB written to HBM -- and
[`h100.rates.json`](../../../measure/floors/h100.rates.json) the H100's rates (the streams the lab's `stream_rate`'s,
the tensor row `wgmma_width`'s): warpline's floor is 145.8 us, the tensor row binding (the epilogues' writes alone
101.9 us). The weights' 544.5 KB shared footprint is priced by `stream_rate`'s row at 128 KB, the largest measured
footprint under it. The solve adds no bytes; its price is issue on the math warps ([the budget](#budget)). Its `kernel_floor` waits on the kernel's stamped run manifest
(the lab kernel's run).

<a id="budget"></a>
## The budget

[`tools/budgets/produce.json`](../../../tools/budgets/produce.json) states each component's warp instructions a CTA at the
cell -- its trips times the SASS price of its trip, read from the built kernel -- its registers, and each phase's cycles.
