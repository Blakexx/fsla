# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""The producer's work function (`produce_kernel`, csrc/fsla/src/produce/produce.cuh; docs/specs/kernels/producer.md): a layer
cell's facts to the one launch's work, every amount computed from the cell and the kernel's own geometry.

A CTA is a sequence's 128-token tile and a write head; its JOBS are a write job a level, a read job each untied read entry
of each read head, and the value job, each `ceil(hidden / 64)` ring stages. The LOADER stages each stage by tensor copies:
the tile's `x` box (`[128 x 64]` bf16) and the job's weight rows (its width class's rows of `route_W`, the gain's row with
write level 0's, `round16(d_v)` rows of `v_W` with the value job), a copy reading nothing past a tensor's edge. Each MATH
WARPGROUP steps its 64 tokens of every stage (`wgmma` m64nNk16, a step at most 64 columns wide, four k16 slices a stage), runs
the gain's part on the CUDA cores under every stage (eight 16-byte shared loads a warp), solves a level job's two rows a
thread and stores its share of the planes: the rows tile-major (64-token tiles of 16-digit blocks), the scales head-major,
the masks of each masked own row, a tied read head's copy of the write rows, and the values token-major.

- HBM: `x` and each write head's weights read once; the planes written once.
- L2: every other read of `x` (each CTA's tile, a job at a time: the SMs' own lines) and of the weights (every CTA of a write
  head reads its table: shared, the table's bytes its footprint), and a tied head's copy reading back the stored rows.
- TENSOR: the warp-level MMA instructions (a warpgroup's step is four warps' instructions).
- SHARED: the gain's part's loads (the tensor copies' writes and the steps' operand reads are not the LSU's wavefronts).
- ISSUE: the solve's warp instructions. An entmax job's passes follow its data (the jump): each warp runs its slowest
  row's passes (produce_solve.py, the host's model of the solve, run on the cell's logits by the floor's graph:
  `produce_passes`, whose output `produce.passes.json` lies beside this module). A job's price is its width class's
  instructions a warp from the 256-wide class's SASS (tools/budgets/produce.json's `entmax` and `softmax` lines: an entmax
  job's fixed instructions and one pass's, times its passes), scaled by the class's width (`SOLVE_CLASS`): the other classes
  and entmax 2 are not read separately. A warpgroup that holds no token solves nothing. The bias's add and a narrower
  level's pad are not priced.

THE PHASES are built with warpline's composers (`warpline.compose`): the loader's load under both math warpgroups'
windows, then each warpgroup's solve and its epilogue, each run alone (`serial`, its reason the form built: both
warpgroups solve, then store, at once with the tensor pipe idle; the overlapped form that fits is named in
docs/specs/kernels/producer.md#owed). Two serial pieces of the two warpgroups on one stream are priced as their sum, as
an overlap of the two is.

THE CELL'S LAYER is `measure/cells/layer.py`'s: the write gain learned (its column after the routing's), no projection
bias, the inference forward (no lo plane). A cell whose routing the kernel does not solve, or that is not a layer cell,
is refused."""
from __future__ import annotations

import json
import re
from pathlib import Path

#: a bf16's bytes
BF16 = 2
#: FIXED by produce.cuh's roles: a CTA's token tile, a math warpgroup's tokens (`wgmma`'s m64), its warps
TILE_TOKENS = 128
GROUP_TOKENS = 64
GROUP_WARPS = 4
#: FIXED by produce.cuh's ring: a stage's hidden (one 128-byte swizzled line of bf16), its k16 slices
K_STEP = 64
K_SLICES = K_STEP // 16
LINE = K_STEP * BF16
#: FIXED by produce.cuh's copies: a job's weight rows in boxes of 64 (a class from 64) or 16, the gain's one 16-row box
WIDE_BOX = 64
NARROW_BOX = 16
#: FIXED by solve.cuh and produce.cuh: the width classes from 16 by doublings to 256, a step at most 64 columns wide
NARROWEST = 16
MOST_COLUMNS = 256
WIDEST_STEP = 64
#: FIXED by the format (common/plan/levels.h, produce.cuh): a row block's digits, a mask word's tokens
BLOCK_DIGITS = 16
WORD_TOKENS = 32
#: a mask word and a scale, bytes
MASK_WORD = 4
SCALE = 4
#: FIXED by produce.cuh's `gain_part`: a warp's loads a stage, each a 16-byte vector by 32 lanes (`kHalfChunks` pairs)
GAIN_PART_LOADS = 2 * (LINE // 32)
GAIN_PART_LOAD_BYTES = 32 * 16

#: THE SOLVE'S ISSUE from the 256-wide class's SASS (tools/budgets/produce.json: entmax 1.5 575 instructions a warp outside its
#: passes and 792 a pass, the levels over the max in place ~384 a warp, softmax 531), the class the prices are read at
SOLVE_CLASS = 256
ENTMAX_FIXED = 575 + 384
ENTMAX_PASS = 792
SOFTMAX_FIXED = 531
#: THE SOLVE'S PASSES on the floor's cell (produce_solve.py's output, written by the floor's graph beside this module)
PASSES = Path(__file__).absolute().with_name("produce.passes.json")

_STEP = "bf16.f32"
_ENTMAX = re.compile(r"^entmax(\d+(?:\.\d+)?)$")


def activation(name: str) -> tuple[str, float]:
    """A layer cell's routing entry as `(kind, alpha)`: `("softmax", 0)`, `("entmax", alpha)` or `("tied", 0)`."""
    if name in ("softmax", "tied"):
        return name, 0.0
    found = _ENTMAX.match(name)
    if not found:
        raise ValueError(f"produce: the routing entry {name!r} is no activation of the producer's solve (softmax, "
                         "entmax<alpha>, tied): its work is a layer cell's")
    return "entmax", float(found.group(1))


def width_class(width: int) -> int:
    """A job's width class (solve.cuh's `class_width(class_of(width))`): the next power of two from 16."""
    if not 1 <= width <= MOST_COLUMNS:
        raise ValueError(f"produce: a level of width {width} is outside the producer's 1 to {MOST_COLUMNS}")
    klass = NARROWEST
    while klass < width:
        klass <<= 1
    return klass


def _masked(kind: str) -> bool:
    """Whether an activation's row is masked: it makes exact zeros (`fsla.routing.types.mask_rows`)."""
    return kind == "entmax"


def _solved(kind: str, alpha: float, what: str) -> None:
    if kind == "entmax" and alpha not in (1.5, 2.0):
        raise ValueError(f"produce: {what} is entmax {alpha}: the producer solves softmax and entmax at 1.5 and 2 (solve.cuh)")


def layout(cell: dict) -> dict:
    """The launch's plan on `cell` (produce.cu's `produce_forward`): its geometry, its jobs `(kind, level, columns' first row,
    class)` in the plan's order, and the planes' masked rows."""
    if cell["kind"] != "layer" or cell["dtype"] != "bf16":
        raise ValueError(f"produce: a {cell['kind']} cell in {cell['dtype']}: the producer's work is a bf16 layer cell's")
    routing = cell["routing"]
    widths = [int(w) for w in routing["topology"]]
    write = [activation(a) for a in routing["write"]]
    declared = [[activation(a) for a in head] for head in routing["read"]]
    group = int(cell["group"])
    heads = declared if len(declared) == group else declared * group if len(declared) == 1 else None
    if heads is None or len(write) != len(widths) or any(len(head) != len(widths) for head in heads):
        raise ValueError(f"produce: the routing {routing} at a group of {group} is not a layer's (a write activation a level, "
                         "a read entry a level a head, one read tuple a head or one for every head)")
    if any(kind == "tied" for kind, _ in write):
        raise ValueError(f"produce: the routing {routing} ties a write level: only a read entry is tied")
    jobs, column = [], 0
    for level, (kind, alpha) in enumerate(write):
        _solved(kind, alpha, f"write level {level}")
        jobs.append(("write", level, column, width_class(widths[level])))
        column += widths[level]
    for g, head in enumerate(heads):
        for level, (kind, alpha) in enumerate(head):
            if kind == "tied":
                continue
            _solved(kind, alpha, f"read head {g}'s level {level}")
            jobs.append(("read", level, column, width_class(widths[level])))
            column += widths[level]
    d_v = int(cell["dv"])
    if not (2 <= d_v <= MOST_COLUMNS and d_v % 2 == 0):
        raise ValueError(f"produce: d_v {d_v}: the values' channels are even and at most {MOST_COLUMNS}")
    span = -(-d_v // NARROW_BOX) * NARROW_BOX
    jobs.append(("value", 0, 0, width_class(span)))
    return {"B": int(cell["B"]), "tokens": int(cell["tokens"]), "H_w": int(cell["H"]), "G": group,
            "hidden": int(cell["hidden"]) or int(cell["H"]) * d_v, "d_v": d_v, "widths": widths, "write": write,
            "heads": heads, "columns": column, "jobs": jobs}


def passes(cell: dict) -> list[dict]:
    """The solve's passes on `cell`: produce_solve.py's `job_passes`, as the floor's graph wrote them for its cell
    (`PASSES`); a cell it holds none for is refused by name."""
    if not PASSES.exists():
        raise ValueError(f"produce: the solve's passes are the floor's graph's ({PASSES.name}: `bazel build "
                         "//measure/floors:produce_passes`, measure/floors/produce_solve.py on the cell)")
    found = json.loads(PASSES.read_text())
    #: the cell as JSON reads it (a registry's facts hold tuples where the graph's file holds lists)
    if found["cell"] != json.loads(json.dumps(cell)):
        raise ValueError(f"produce: {PASSES.name} holds the solve's passes on {found['cell']}, not on {cell}: "
                         "measure/floors/produce_solve.py --cell writes a cell's")
    return found["jobs"]


def roles_tiles(plan: dict) -> list[int]:
    """Each math warpgroup's row tiles over the launch: warpgroup 0 a CTA's first 64 tokens, warpgroup 1 its second where the
    call holds them."""
    tiles = -(-plan["tokens"] // GROUP_TOKENS)
    return [plan["B"] * plan["H_w"] * ((tiles + 1 - role) // 2) for role in (0, 1)]


def solve_issue(plan: dict, jobs: list[dict]) -> list[int]:
    """Each math warpgroup's solve warp instructions over the launch: each level job's activation a warp at its class,
    scaled by the class's width over `SOLVE_CLASS` -- an entmax job's fixed instructions a warp and a pass's for each of
    its warps' passes (`jobs`: produce_solve.py's `job_passes`, a warp's passes its slowest row's), a softmax job's
    fixed. A tied read entry has no job."""
    kinds = [a for a, _ in plan["write"]] + [a for head in plan["heads"] for a, _ in head if a != "tied"]
    found = {job["job"]: job for job in jobs}
    total = [0.0, 0.0]
    for index, (kind, (*_, klass)) in enumerate(zip(kinds, (job for job in plan["jobs"] if job[0] != "value"))):
        for role, tiles in enumerate(roles_tiles(plan)):
            warps = tiles * GROUP_WARPS
            if kind != "entmax":
                total[role] += warps * SOFTMAX_FIXED * klass / SOLVE_CLASS
                continue
            if index not in found:
                raise ValueError(f"produce: the solve's passes hold no entmax job {index} of the plan's {plan['jobs']}")
            spread = found[index]["warps"][role]
            if sum(spread) != warps:
                raise ValueError(f"produce: entmax job {index}'s passes count {sum(spread)} warps of math {role}, "
                                 f"the plan {warps}")
            ran = sum(p * count for p, count in enumerate(spread, start=1))
            total[role] += (warps * ENTMAX_FIXED + ran * ENTMAX_PASS) * klass / SOLVE_CLASS
    return [round(t) for t in total]


def _fetched(job: tuple, plan: dict) -> int:
    """A job's weight rows its copies read a stage: its class's rows of `route_W` up to the tensor's edge (the routing's
    columns and the gain's), the gain's one row with write level 0's, or `d_v` rows of `v_W`."""
    kind, level, column, klass = job
    if kind == "value":
        return plan["d_v"]
    rows = plan["columns"] + 1
    gain = 1 if (kind, level) == ("write", 0) else 0
    return min(column + klass, rows) - column + gain


def _mmas(klass: int) -> tuple[str, int]:
    """A stage's steps of a warpgroup at a class: the step's shape and its count (`issue`: a k16 slice, 64 columns a step)."""
    step = min(klass, WIDEST_STEP)
    return f"m64n{step}k16", K_SLICES * (klass // step)


def _planes(plan: dict) -> int:
    """The bytes the launch writes: each level-side's rows (64-token tiles of 16-digit blocks) and scales over its heads (a
    tied read head's copies among them), each masked own row's mask words, and the values."""
    B, T, H_w, G = plan["B"], plan["tokens"], plan["H_w"], plan["G"]
    tiles, words = -(-T // GROUP_TOKENS), -(-T // WORD_TOKENS)
    total = B * T * H_w * plan["d_v"] * BF16
    for level, width in enumerate(plan["widths"]):
        row_bytes = tiles * -(-width // BLOCK_DIGITS) * GROUP_TOKENS * BLOCK_DIGITS
        total += B * H_w * (1 + G) * (row_bytes + T * SCALE)
        own = [plan["write"][level]] + [head[level] for head in plan["heads"] if head[level][0] != "tied"]
        total += sum(B * H_w * words * width * MASK_WORD for kind, _ in own if _masked(kind))
    return total


def _copies(plan: dict) -> int:
    """The bytes a tied read head's copy reads back: the write rows, a tied (head, level) at a time."""
    B, T, H_w = plan["B"], plan["tokens"], plan["H_w"]
    tiles = -(-T // GROUP_TOKENS)
    return sum(B * H_w * tiles * -(-width // BLOCK_DIGITS) * GROUP_TOKENS * BLOCK_DIGITS
               for level, width in enumerate(plan["widths"]) for head in plan["heads"] if head[level][0] == "tied")


def kernel_pattern() -> str:
    """The inference forward's demangled name (no lo plane, csrc/fsla/BUILD.bazel's `(bool)0>` arm) as a run manifest's
    kernel pattern."""
    return re.escape("fsla::produce::detail::produce_kernel<") + ".*" + re.escape("(bool)0>")


def work(descriptor: dict, cell: dict) -> dict:
    """The producer's work on `cell` (a central cell's facts) and its solve's passes there (`passes`): `composition`'s. The
    descriptor (the kernel's, `{}` where none is given) names nothing the cell does not."""
    del descriptor
    return composition(cell, passes(cell))


#: WHY THE SOLVE AND THE EPILOGUE RUN ALONE: the form built (docs/specs/kernels/producer.md)
SOLVE_ALONE = ("the kernel as built solves a job after its window with the tensor pipe idle, both math warpgroups at "
               "once on the job's shared stages; the overlapped form that fits the registers -- the two warpgroups out of "
               "phase, one's solve under the other's steps, each holding one job's accumulators as now -- is unbuilt, its "
               "cost a stage read a solve apart by the two (docs/specs/kernels/producer.md#owed)")
EPILOGUE_ALONE = ("the kernel as built stores a job after its solve with the tensor pipe idle, both math warpgroups at once; "
                  "the overlapped form that fits the registers -- one warpgroup's epilogue under the other's steps -- is "
                  "unbuilt, its cost a stage read a solve apart by the two (docs/specs/kernels/producer.md#owed)")


def composition(cell: dict, jobs: list[dict]) -> dict:
    """`warpline-work/1` on `cell` with the solve's passes `jobs` (produce_solve.py's `job_passes`): the loader's copies
    under the math warpgroups' windows, then each warpgroup's solve and its epilogue, every amount computed (warpline's
    composers, imported here: produce_solve.py reads `layout` where warpline is not installed)."""
    from warpline.compose import overlap, piece, serial, then
    from warpline.compose import work as composed

    plan = layout(cell)
    B, T, H_w, hidden, d_v = plan["B"], plan["tokens"], plan["H_w"], plan["hidden"], plan["d_v"]
    steps, ctas = -(-hidden // K_STEP), B * -(-T // TILE_TOKENS) * H_w
    level_jobs = plan["jobs"]
    x_once = B * T * hidden * BF16
    table = (plan["columns"] + 1 + d_v) * hidden * BF16
    tensor: dict[str, int] = {}
    for *_, klass in level_jobs:
        shape, count = _mmas(klass)
        tensor[shape] = tensor.get(shape, 0) + ctas * steps * count * GROUP_WARPS
    load = piece("loader", "phase.load",
                 hbm={"read": x_once + H_w * table},
                 l2=[{"pattern": "own", "bytes": H_w * len(level_jobs) * x_once - x_once},
                     {"pattern": "shared", "footprint": table,
                      "bytes": ctas * sum(_fetched(job, plan) for job in level_jobs) * hidden * BF16 - H_w * table}])
    window = {"tensor": [{"shape": shape, "dtype": _STEP, "count": count} for shape, count in sorted(tensor.items())],
              "shared": {"read": ctas * GROUP_WARPS * len(level_jobs) * steps * GAIN_PART_LOADS * GAIN_PART_LOAD_BYTES}}
    epilogue = {"hbm": {"write": _planes(plan) / 2}}
    if _copies(plan):
        epilogue["l2"] = [{"pattern": "own", "bytes": _copies(plan) / 2}]
    math = ("math 0", "math 1")
    issue = solve_issue(plan, jobs)
    return composed(
        then(overlap(load, *(piece(role, "phase.window", window) for role in math)),
             *(serial(piece(role, "phase.solve", issue={"other": issue[i]}), why=SOLVE_ALONE) for i, role in enumerate(math)),
             *(serial(piece(role, "phase.epilogue", epilogue), why=EPILOGUE_ALONE) for role in math)),
        kernel=kernel_pattern(),
        about=f"the producer's one launch: {len(level_jobs)} jobs a CTA of {steps} stages, {ctas} CTAs "
              f"(B {B}, T {T}, H_w {H_w}, hidden {hidden}, d_v {d_v}; measure/floors/produce_work.py)")
