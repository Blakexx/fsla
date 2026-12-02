#!/usr/bin/env python3
"""THE DESK MODEL OF THE CARRY UNDER THE EXECUTION CARVE (docs/specs/kernels/carry.md, the owner's rulings of 2026-11-29). Desk only.

From a cell (level widths, each side's density per level, G read heads, T tokens, d_v 64): the CTA's box (the box of
the least binding total),
each side's execution tile by the rule, and per window per CTA every stream's cycles -- the tensor pipe, the
shared-memory pipe (value landings, B reads, the image's publish, the coefficient loads' passes through the banks),
the issue slots, the output adds -- the L2 and HBM bytes, the lists, the registers a thread, the mask's two forms (a per-level
pass or none, OPEN: docs/specs/kernels/planning-launch.md).

Run: python3 desk.py   (prints every cell's row as JSON; tests: test_desk.py, the gate's
//measure/floors:carry_model)

SYMBOLS. W the window (1,024 tokens); a (CTA, window) is the unit every per-CTA figure is a sum over. p_l a side's
density on level l (the share of a level's digits a token is live on; sparse 4 / w_l, dense 1).
A TILE is t_l digits a level (L = prod t_l leaves); its token list is the window's tokens live on the tile: a token is
live on the tile iff on every level it is live on one of the tile's digits, so P(tile) = prod_l (1 - (1 - p_l)^t_l)
(the declared independence of digits within a level) and the list is Binomial(W, P(tile)) -- for the readout G
heads' readers counted together, Binomial(G W, P). The union growth of a doubling along level l is
g = P(2 t_l) / P(t_l) = 1 + (1 - p_l)^t_l.
"""
from __future__ import annotations

import functools
import json
import math
import sys
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


# ------------------------------------------------------------------------------------------------ rates (warpline's H100 card)
def _card():
    """warpline's H100 card (`warpline.facts`: its facts, its architecture's, its measured rates and costs), from the pinned
    module the graph hands in (`dev_config.warpline_python`: a test tier's `warpline+` runfiles)."""
    sys.path.insert(0, str(HERE.parents[2] / "tools"))
    import dev_config

    found = dev_config.warpline_python()
    if not found:
        raise SystemExit("desk: warpline's facts are not here: run it through its Bazel target (//measure/floors:carry_model_test)")
    sys.path.insert(0, found)
    from warpline import facts

    return facts.card("h100-80gb-hbm3")


CARD = _card()
#: the SM clock the desk asks the card at, GHz: the card's locked top, the clock `bazel/floor.bzl`'s `CLOCK_GHZ` asks its floors at (a card's rows are lists
#: of points at the clocks it was recorded at: warpline.facts' `rate_at`, `per_cycle_an_sm` read a row at one)
CLOCK, SMS, SUSTAINED = 1.98, CARD["sm_count"], 1.45
#: THE CARRY'S OWN NUMBERS (no hardware fact): the constants of `measure/floors/carry_rates.json`
RATES = json.loads((HERE.parent / "carry_rates.json").read_text())

STEP = 4 / CARD.rates.row("tensor", "m64n64k16", "bf16.f32").rate_at(CLOCK)   # an m64n64k16 (a warp instruction each of a warpgroup's 4 warps) a 32.0 cycles of the SM's one tensor pipe
#: an m64n64k16 step's B (K 16 x N 64 bf16) through the shared-memory port, a wavefront (the banks' words) a cycle: 16 cycles
B_READ = 2048 / (CARD["shared_banks"] * CARD["shared_bank_bytes"])
LAND = CARD.rates.cost("shared.port", "cp.async.cg").cycles   # the shared port's cycles a 128 B a cp.async.cg line lands
LDG_SECTOR_LOW = CARD.rates.cost("shared.port", "ld.global.cg").cycles / 4   # ld.global.cg a 128 B line -> a 32 B sector
LAND_CA = CARD.rates.cost("shared.port", "cp.async.ca").cycles   # 16 bytes a lane, port cycles a 128 B; the supply's 4- and 8-byte copies
                               # at it, ESTIMATED (the card's cost is the 16-byte form)
LDG_LINE_HIGH = 1.0            # ESTIMATED: a warp load instruction's wavefront a distinct line it touches
STMATRIX = round(128 / CARD.rates.row("shared.write").rate_at(CLOCK), 1)   # a 16-byte-a-lane store, a cycle a wavefront (128 B): the card's shared stores
ISSUE = CARD.rates.row("issue").rate_at(CLOCK)   # warp instructions a cycle an SM
DRAIN = CARD.rates.cost("global.reduce", "red.global.add.v2.f32", "own").cycles / 128   # a byte of fp32 adds into a CTA's own lines, the readout's two-wide reductions
HBM_READ = CARD.rates.row("hbm.read").per_cycle_an_sm(CLOCK)   # bytes a cycle an SM at CLOCK (a device stream: the card's bytes a nanosecond over its SMs and the clock)
HBM_WRITE = CARD.rates.row("hbm.write").per_cycle_an_sm(CLOCK)
L2_SHARED = sorted((r.key[0], r.per_cycle_an_sm(CLOCK)) for r in CARD.rates.rows if r.stream == "l2.shared" and r.sms == SMS)
#: THE PLAN'S LAUNCH in us (carry_rates.json's PLAN_LAUNCH_US): the carry launched programmatically, its first read of the plan after the plan's last CTA exits, its prologue hidden behind a search of 6.4 us, eager (0.51 in a graph;
#: a plain launch's entry 1.54 eager, 0.77 a graph, its prologue after it) -- the plan form's (mask_forms) launch
PLAN_LAUNCH_US = RATES["constants"]["PLAN_LAUNCH_US"]["value"]
#: THE PLANNING LAUNCH'S WRITERS (data:records/fsla/measure/lab/carry_plan.run/20261129T184120Z-011567-0540838d/output.json, H100, its counted
#: launches): an ITEM (a masked level-side's batch-head over 32 token words) at a level of 64 digits or more is about 6,800 warp instructions at
#: every tile (a warp's share ORed four digits a trip whatever its ranges), at the record's 1.52 times its issue price over four schedulers, 1.3 us;
#: at 16 digits (a share of one digit) 0.95 us (the four-level cells' two writer counts); the tail's fixed part past the search (the flag's
#: hand-off, the last item's barrier, the exit) about 1.1 us -- the design's tiles' and 16 digits' prices MEASURED, the one- and two-digit tiles'
#: PREDICTED
PLAN_ITEM_US = {16: 0.95, 64: 1.3}
PLAN_TAIL_US = 1.1
#: an item's token words (`kItemWords`): a lane a word, a warp's 32 words one 128-byte store
PLAN_ITEM_WORDS = 32
PREDICTED_LONE_STEP = RATES["constants"]["PREDICTED_LONE_STEP"]["value"]  # a PREDICTION: one warpgroup, two groups in flight, a step 48 cycles

DV, W, K_LIVE, CTA = 64, 1024, 4, 512


def l2_row(footprint):
    row = L2_SHARED[0]
    for r in L2_SHARED:
        if footprint >= r[0]:
            row = r
    return row


# ------------------------------------------------------------------------------------------------ the binomial
@functools.cache
def e_ceil(n: int, p: float, k: int) -> float:
    """E[ceil(X / k)], X ~ Binomial(n, p)."""
    if p >= 1.0:
        return math.ceil(n / k)
    if p <= 0.0:
        return 0.0
    lp, lq = math.log(p), math.log1p(-p)
    mean = n * p
    sd = math.sqrt(n * p * (1 - p))
    lo, hi = max(0, int(mean - 12 * sd - 2)), min(n, int(mean + 12 * sd + 3))
    lg = math.lgamma(n + 1)
    return sum(math.ceil(x / k) * math.exp(lg - math.lgamma(x + 1) - math.lgamma(n - x + 1) + x * lp + (n - x) * lq)
               for x in range(lo, hi + 1))


def p_tile(p, t):
    return math.prod(1.0 - (1.0 - pl) ** tl for pl, tl in zip(p, t))


# ------------------------------------------------------------------------------------------------ a cell
class Cell:
    def __init__(self, name, widths, write_p, read_p, G, T):
        self.name, self.widths, self.wp, self.rp, self.G, self.T = name, list(widths), list(write_p), list(read_p), G, T
        self.D, self.N = len(widths), math.prod(widths)

    @property
    def ctas(self):  # CTAs a write head (d_v 64: one value slice)
        return self.N // min(CTA, self.N)


def densities(widths, kind, side):
    """The cells' patterns: sparse a level = 4 live digits of w (p = 4 / w); alt: the write side sparse on
    level 0, the read side on level 1, every other level dense."""
    D = len(widths)
    flags = {"dense": [False] * D, "sparse": [True] * D,
             "alt": [i == (0 if side == "write" else 1) for i in range(D)]}[kind]
    return [K_LIVE / w if f else 1.0 for w, f in zip(widths, flags)]


def make_cell(name, widths, kind, G, T):
    return Cell(name, widths, densities(widths, kind, "write"), densities(widths, kind, "read"), G, T), kind


# ------------------------------------------------------------------------------------------------ the streams a (CTA, window)
STREAMS = ("tensor", "smem", "issue", "drain")  # cycles a (CTA, window), but issue: warp instructions (a cycle at ISSUE)


def zero():
    return dict.fromkeys(STREAMS, 0.0) | {"l2": 0.0, "steps": 0.0, "lists": 0.0, "list_tokens": 0.0, "adds_lines": 0.0, "supply_issue": 0.0}


def sectors(t):
    """32-byte sectors of a token's row bytes on a tile (the tile-major layout: a level's t digits contiguous), and one
    for the token's scales."""
    return sum(math.ceil(x / 32) for x in t) + 1


def row_lines(t, P):
    """Distinct 128-byte lines a listed token's rows on a tile touch, a level and the scales: the tile-major layout puts
    128 / t_l tokens' bytes of a range in a line, so a line is shared by the list's tokens in it (P the list's share of
    the window's tokens); the scales 8 tokens a line (fp32, H_w 4)."""
    def share(m):
        return 1.0 if P <= 0 or m <= 1 else (1.0 - (1.0 - P) ** m) / (m * P)
    return sum(x / 128 if x >= 128 else share(128 // x) for x in t) + share(8)


VALUE_OPS = lambda D: RATES["constants"]["VALUE_OPS_BASE"]["value"] + RATES["constants"]["VALUE_OPS_PER_LEVEL"]["value"] * (D - 1)  # noqa: E731  ESTIMATED, the form of a value's expansion: a PRMT (2^23 + byte), an FFMA (times the
# prefix product, less its bias), half an F2FP pair; the higher levels' prefix (PRMT, FFMA, FMUL a digit) amortized: ESTIMATED 0.2 a level


#: THE DEN (ruled, form-v2 later): a fold thread sums its fragment's bf16-rounded coefficients -- a pair unpacked (a
#: LOP or a shift a value) and added: ESTIMATED 2 instructions a value
DEN_OPS = 2.0
FOLD_CAP = 256   # a fold tile's leaves at most: one fold warpgroup's half (its accumulators); the register budget may cap it


#: THE MASK'S TWO FORMS, OPEN (docs/specs/kernels/planning-launch.md): a per-level pass writes a range word a (level,
#: range, window) that the supply reads, or there is no pass and the supply reads the producer's masks itself
MASK_FORMS = ("per_level", "no_pass")


def no_pass_reads(cell: Cell, t, p):
    """THE NO-PASS FORM'S READS of one side's masks a (tile, window), `p` the side's densities: the producer's masks
    (fsla/routing/masks.py, PREFILL: int32 [B, H, ceil(T / 32), width_l], a word 32 tokens at one digit, a token word's
    digits contiguous, its row 4 w_l bytes), the window's W / 32 token words a level. A masked level's tile range is t_l
    contiguous words a token word, read as the window's rows run: a 16-byte load a lane, 128 t_l bytes a level, so
    ceil(t_l / 4) loads (one narrower below 4 digits); a lane's words ORed (a 3-input LOP3 a 2 more words); past 4 digits a
    token word's range spans t_l / 4 lanes (past 128 digits, several loads, a lane's ORed first), ORed across them (a
    SHFL.BFLY and a LOP3 a halving) and moved to the token word's lane (a SHFL and a SEL), so a lane holds its 32 tokens'
    liveness on the tile, the range word's word; the
    levels ANDed as the range words are, and the list built from there as in the per-level form. A DENSE level-side has
    no mask (absent) and neither form reads one: it is priced as the per-level form prices its word in both, so the
    forms differ only on the masked levels. ESTIMATED: a load's L1 wavefronts are the distinct 128-byte lines its lanes
    touch (LDG_LINE_HIGH a line: a token word's range its own line when its row is 128 bytes or more, the rows' lines
    shared below that); its L2 bytes its sectors, ceil(t_l / 8) a token word. Not priced: tiles sharing a range re-read
    its words (L1 hits), as the per-level form re-reads its range words.
    Returns (the list's instructions more than the per-level form's, its shared-pipe cycles, its L2 bytes)."""
    words, warp = W // 32, 32
    more, smem, l2 = 0, 0.0, 0
    for x, w, pl in zip(t, cell.widths, p):
        if pl >= 1.0:
            smem += 4 * LDG_SECTOR_LOW
            l2 += 128
            continue
        loads = (words * x + 127) // 128
        ors = loads * min(2, x // 2)
        lanes, spans = min(x // 4, warp), max(1, x // (4 * warp))   # a token word's run: its lanes in a load, its loads
        across = (loads if spans == 1 else words) * 2 * lanes.bit_length() + words * (spans - 1) if x >= 8 else 0
        lines = words * ((4 * x + 127) // 128) if 4 * w >= 128 else words * 4 * w // 128
        more += loads + ors + across - 1
        smem += lines * LDG_LINE_HIGH
        l2 += words * 32 * ((x + 7) // 8)
    return more, smem, l2


def fold_tile_cost(cell: Cell, t, coef="high", mask="per_level"):
    """The fold over the CTA's box in tiles of t: tensor, shared pipe, issue, L2 a (CTA, window)."""
    c = zero()
    L = math.prod(t)
    tiles = CTA // L if cell.N >= CTA else cell.N // L
    P = p_tile(cell.wp, t)
    En = W * P
    Ec = e_ceil(W, P, 16)
    mb = max(1, L // 64)
    steps = tiles * mb * Ec

    c["steps"] = steps
    c["tensor"] = steps * STEP
    c["smem"] += steps * B_READ + tiles * En * LAND
    sec = sectors(t)
    lines = row_lines(t, P)
    # the coefficient rows into register A through L1 (sm_86's counters: a load from L2 passes the banks): a wavefront a
    # distinct line a warp load touches (ESTIMATED). "high": each of the warpgroup's 4 warps loads the tokens its
    # fragments hold (the same tokens: leaves are on M); "low": one warp loads, the others take them by shuffles
    # (the shuffles' cost on the port UNVERIFIED, priced as issue only)
    if coef == "staged":   # layout B: the supply's cp.async lands the bytes (0.5 a 128 B); a fold warp's ld.shared
        # covers 4 listed tokens' staged rows (consecutive in list order: about one wavefront) a level and the scales
        c["smem"] += tiles * En * ((sum(t) + 4 * (cell.D + 1)) / 128 * LAND + (cell.D + 1))
        loads = tiles * En * (cell.D + 1)
        supply_copy = tiles * En * ((cell.D + 1) / 32 + 0.25)      # a lane a token a level's cp.async, and its address
    else:
        c["smem"] += tiles * En * (4 if coef == "high" else 1) * lines * LDG_LINE_HIGH
        loads = tiles * En * ((cell.D + 1) if coef == "high" else (cell.D + 1) / 4 + L / 64)
        supply_copy = 0.0
    # the mask's reads: the per-level pass's D range words a tile-window (a lane a word), or no pass's (no_pass_reads)
    words = cell.D
    more, mask_smem, mask_l2 = no_pass_reads(cell, t, cell.wp) if mask == "no_pass" else (0, 0.0, 0)
    c["smem"] += tiles * words * LDG_SECTOR_LOW * 4 if mask == "per_level" else tiles * mask_smem
    # the supply's work (the fold's own in layout A, the supply warpgroup's in B): the value lines' copies, the list
    supply = (tiles * En * 0.5                              # the value line's cp.async: 8 lanes a line, its address
              + tiles * (20 + 2 * words + more)             # the list: words, AND, popc, scan, compaction
              + tiles * En * 2 / 32                         # the list's stores
              + supply_copy)
    c["supply_issue"] = supply
    c["issue"] += (tiles * En * L * (VALUE_OPS(cell.D) + DEN_OPS) / 32   # the expansion into register A, and the den
                   + loads
                   + steps * 3 * 4                          # a step: arrive, the wgmma, commit/wait (a wait two steps); 4 warps
                   + supply)
    c["l2"] += tiles * En * (128 + 32 * sec) + (tiles * words * 128 if mask == "per_level" else tiles * mask_l2)
    c["lists"], c["list_tokens"] = tiles, tiles * En
    return c


def read_tile_cost(cell: Cell, r, coef="high", mask="per_level"):
    """The readout over the box in tiles of r, the G heads' readers together on M."""
    c = zero()
    L = math.prod(r)
    tiles = CTA // L if cell.N >= CTA else cell.N // L
    P = p_tile(cell.rp, r)
    n = cell.G * W
    ER = n * P
    Em = e_ceil(n, P, 64)
    ksteps = max(1, L // 16)
    steps = tiles * Em * ksteps
    c["steps"] = steps
    c["tensor"] = steps * STEP
    c["smem"] += steps * B_READ
    sec = sectors(r)

    words = cell.D        # a read head's masks, as the fold's (fold_tile_cost)
    more, mask_smem, mask_l2 = no_pass_reads(cell, r, cell.rp) if mask == "no_pass" else (0, 0.0, 0)
    if coef == "staged":   # layout B: staged by the supply; a warp instruction covers 8 readers' consecutive rows
        c["smem"] += tiles * ER * ((sum(r) + 4 * (cell.D + 1)) / 128 * LAND + (cell.D + 1) / 4)
        c["supply_issue"] = tiles * ER * ((cell.D + 1) / 32 + 0.25) + tiles * cell.G * (20 + 2 * words + more) + tiles * ER * 2 / 32
    else:
        c["smem"] += tiles * ER * row_lines(r, P) * LDG_LINE_HIGH   # a reader's row: one quad of one warp loads it
        c["supply_issue"] = tiles * cell.G * (20 + 2 * words + more) + tiles * ER * 2 / 32
    c["smem"] += tiles * cell.G * words * LDG_SECTOR_LOW * 4 if mask == "per_level" else tiles * cell.G * mask_smem
    line = DV * 4 + 4                       # a reader's line of adds: its fp32 channels and its den (fp32 only, ruled 2026-11-30)
    c["drain"] = tiles * ER * line * DRAIN
    c["adds_lines"] = tiles * ER
    c["issue"] += (tiles * ER * L * VALUE_OPS(cell.D) / 32
                   + tiles * ER * (cell.D + 1) / 8          # a reader's row loads: 8 readers a warp instruction
                   + steps * 3 * 4
                   + tiles * ER * (1 + 1 / 16)              # the adds: a warp instruction a reader (v2 reds) and its den
                   + tiles * cell.G * (20 + 2 * words + more) + tiles * ER * 2 / 32)
    if coef == "staged":
        c["issue"] += tiles * ER * ((cell.D + 1) / 32 + 0.25)   # the supply's copies of the readers' bytes
    masks = tiles * cell.G * words * 128 if mask == "per_level" else tiles * cell.G * mask_l2
    c["l2"] += tiles * ER * 32 * sec + masks + tiles * ER * line
    c["lists"], c["list_tokens"] = tiles * cell.G, tiles * ER
    return c


def publish_cost(cell: Cell):
    """The image a window: the box's state as bf16 into shared memory (stmatrix), the readout's B."""
    c = zero()
    leaves = min(CTA, cell.N)
    c["smem"] = leaves * DV * 2 / 128 * STMATRIX
    c["issue"] = leaves * DV / 2 / 32 + leaves * DV * 2 / 512    # F2FP pairs, stmatrix.x4 (512 B a warp instruction)
    return c


def add(*cs):
    out = zero()
    for c in cs:
        for k, v in c.items():
            if isinstance(v, (int, float)) and k in out:
                out[k] += v
    return out


def binding(c, cell: Cell):
    """The CTA-window's binding stream, L2 priced at its row (bytes over a cycle an SM at its footprint)."""
    fp = cell.T * (128 + cell.D * 32 * (1 + cell.G))
    _, rate = l2_row(fp)
    rows = {k: c[k] for k in STREAMS} | {"issue": c["issue"] / ISSUE, "l2": c["l2"] / rate}
    k = max(rows, key=rows.get)
    return k, rows[k], rows


# ------------------------------------------------------------------------------------------------ the tile rule
def density_order(p):
    """Densest first (a side's loop order reversed: its densest level is innermost; a tie keeps the lower level outside,
    so the higher level is the denser)."""
    return sorted(range(len(p)), key=lambda l: (-p[l], -l))


def grow(cell, box, side, other, coef, mask):
    """A side's tile in its box: free up to the MMA granularity, then a doubling along a level (in the side's density
    order, the first that does) only while the CTA's binding total falls."""
    D = cell.D
    p = cell.wp if side == "fold" else cell.rp
    cap = FOLD_CAP if side == "fold" else CTA           # a fold tile is within one fold warpgroup's half (its accumulators)
    t = [1] * D
    order = density_order(p)
    cost = (lambda tt: fold_tile_cost(cell, tt, coef, mask)) if side == "fold" else \
        (lambda tt: read_tile_cost(cell, tt, coef, mask))

    def free(tt):
        L = math.prod(tt)
        if side == "fold":
            return L < 64
        if L < 16:
            return True
        d = list(tt)
        # the doubled tile's readers on M still within the granularity
        for l in order:
            if d[l] * 2 <= box[l]:
                d[l] *= 2
                return cell.G * W * p_tile(p, d) <= 64
        return False

    # the free phase, densest level first
    changed = True
    while changed:
        changed = False
        if not free(t):
            break
        for l in order:
            if t[l] * 2 <= box[l] and math.prod(t) * 2 <= cap:
                t[l] *= 2
                changed = True
                break
    # the priced phase
    while True:
        cur = binding(add(cost(t), other), cell)[1]
        took = False
        for l in order:
            if t[l] * 2 > box[l] or math.prod(t) * 2 > cap:
                continue
            d = list(t)
            d[l] *= 2
            if binding(add(cost(d), other), cell)[1] < cur:
                t, took = d, True
                break
        if not took:
            return t


def fold_box(cell, box):
    """The folds' split (2026-11-23): along a write-sparse level first, otherwise a write-dense one."""
    half = list(box)
    for l in range(cell.D):
        if box[l] >= 2 and cell.wp[l] < 1.0:
            half[l] //= 2
            return half
    for l in range(cell.D):
        if box[l] >= 2:
            half[l] //= 2
            return half
    return half


def solve(cell, box, coef="high", mask="per_level"):
    """Both sides' tiles in the box, each grown against the other's current cost (two rounds)."""
    fb = fold_box(cell, box)
    pub = publish_cost(cell)
    r = grow(cell, box, "read", add(pub), coef, mask)
    f = grow(cell, fb, "fold", add(pub, read_tile_cost(cell, r, coef, mask)), coef, mask)
    for _ in range(2):
        r = grow(cell, box, "read", add(pub, fold_tile_cost(cell, f, coef, mask)), coef, mask)
        f = grow(cell, fb, "fold", add(pub, read_tile_cost(cell, r, coef, mask)), coef, mask)
    fc, rc = fold_tile_cost(cell, f, coef, mask), read_tile_cost(cell, r, coef, mask)
    tot = add(fc, rc, pub)
    return {"box": box, "fold_box": fb, "fold_tile": f, "read_tile": r, "fold": fc, "read": rc, "publish": pub, "total": tot,
            "binding": binding(tot, cell)}


def storage_inner(cell):
    """The state's storage-innermost level (docs/specs/state/format.md, `fsla/_state.py`'s `level_order`): the
    level the most parties -- the write side and the G read heads -- read dense, a tie the later declared level."""
    counts = [(cell.wp[l] == 1.0) + cell.G * (cell.rp[l] == 1.0) for l in range(cell.D)]
    return sorted(range(cell.D), key=lambda l: (counts[l], l))[-1]


def boxes(cell):
    """The search's boxes: the extents fill the leaf budget, the storage-innermost level at least 16 digits or its whole
    width (R20; the carve's ruling of 2026-11-29)."""
    leaves = min(CTA, cell.N)
    inner = storage_inner(cell)
    least = min(16, cell.widths[inner])
    for e in product(*[[1 << b for b in range(w.bit_length())] for w in cell.widths]):
        if math.prod(e) == leaves and e[inner] >= least:
            yield list(e)


def best_box(cell, coef="high", mask="per_level"):
    best = None
    for e in boxes(cell):
        s = solve(cell, e, coef, mask)
        if best is None or s["binding"][1] < best["binding"][1]:
            best = s
    return best


# ------------------------------------------------------------------------------------------------ registers a thread
def registers(cell, s):
    """ESTIMATED from the form (the compiled counts refine.py reads):
    accumulators, one three-buffer A ring over every (step, M-block) issue whatever the tile, the expansion's bytes and
    floats, the loop's addressing and list."""
    acc_f = min(CTA, cell.N) * DV // 256            # the box's state, half a fold warpgroup's 128 threads
    fold = {"accumulators": acc_f, "A fragments": 3 * 4, "expansion": 4 * cell.D + 12, "addressing, list": 32}
    read = {"accumulators (two reader blocks)": 64, "A fragments": 3 * 4, "expansion": 2 * cell.D + 8, "addressing, list": 32}
    return {"fold": fold, "fold_total": sum(fold.values()), "read": read, "read_total": sum(read.values()),
            "fourth_warpgroup_left": 512 - 2 * sum(fold.values()) - sum(read.values())}


# ------------------------------------------------------------------------------------------------ the call, a write head
def call_us(cell, s):
    """A write head's floor in us: the CTA-windows over the card, every stream overlapped (the largest)."""
    cw = cell.ctas * math.ceil(cell.T / W)
    tot = s["total"]
    own = {k: (tot[k] / ISSUE if k == "issue" else tot[k]) * cw / SMS / CLOCK / 1e3 for k in STREAMS}
    fp = cell.T * (128 + cell.D * 32 * (1 + cell.G))
    _, rate = l2_row(fp)
    dev = {"l2": tot["l2"] * cw / (rate * SMS * CLOCK) / 1e3,
           "hbm": (cell.T * (2 * DV + sum(cell.widths) + 4 * cell.D) + cell.G * cell.T * (sum(cell.widths) + 4 * cell.D))
           / (HBM_READ * SMS * CLOCK) / 1e3}
    rows = own | dev
    k = max(rows, key=rows.get)
    sus = {kk: v * CLOCK / SUSTAINED for kk, v in own.items()} | dev
    ks = max(sus, key=sus.get)
    return {"us": rows[k], "binding": k, "rows": rows, "us_sustained": sus[ks], "binding_sustained": ks}


# ------------------------------------------------------------------------------------------------ the mask's two forms
def mask_forms(cell, s, search_us=None):
    """The mask's two forms on a solve's tiles (docs/specs/kernels/planning-launch.md), and a third, THE PLAN: THE PASS each needs -- the
    per-level pass, a launch that reads the producer's masks and writes a range word a (masked level, range) of the tile,
    sum_l w_l / t_l bits a token a side (a read head each) over the masked levels, its workspace and its HBM floor (no
    launch where no level-side is masked); no pass, none -- and THE SUPPLY'S
    READS a (tile, window) a mask (the fold's, a read head's): the warp instructions that make the tile's 32 list words
    (the loads, the ORs, the levels' ANDs; the popc, scan and compaction after them are the same in both), the
    shared-memory pipe's cycles of the loads (L1), the L2 bytes. A form's list instructions in the tile costs are these
    and one more a level, the same in both (fold_tile_cost, refine.fold_cost); a dense level's word is priced in both
    (no_pass_reads). THE PLAN: a launch between the producer and the carry runs the carve's search once (`search_us`, the
    device search's predicted microseconds, docs/specs/kernels/carry-carve.md: one CTA, its boxes a warp each) and writes the plan
    (each side's tile ranges a level) and the per-level pass's range words for exactly those ranges, so the carry runs no
    search and its supply ANDs one range word a level -- the per-level form's tiles and supply; its cost the launch's
    gap to the carry's first read (PLAN_LAUNCH_US, carry_rates.json), the search and past it the writers' tail or the pass's HBM floor, the
    larger (`writers_tail`: the default writers from the items, data:records/fsla/measure/lab/carry_plan.run/20261129T184120Z-011567-0540838d/output.json), serial (the range words need the plan) -- against
    which the per-level and no-pass carries each run the search themselves (`carry_search_us`) and the per-level pass's
    own launch overhead is not priced."""
    f, r = s["fold_tile"], s["read_tile"]
    wm, rm = [p < 1.0 for p in cell.wp], [p < 1.0 for p in cell.rp]     # the masked level-sides: a dense one has none
    masks_in = (sum(w for w, m in zip(cell.widths, wm) if m) + cell.G * sum(w for w, m in zip(cell.widths, rm) if m)) / 8
    rows = (sum(cell.widths) + 4 * cell.D) * (1 + cell.G)
    words = {"write": sum(w / t for w, t, m in zip(cell.widths, f, wm) if m) / 8,
             "read_per_head": sum(w / t for w, t, m in zip(cell.widths, r, rm) if m) / 8}
    per_tok = words["write"] + cell.G * words["read_per_head"]
    out = {"routing_rows_bytes_a_token": rows, "masks_in_bytes_a_token": masks_in}
    ands = cell.D - 1
    out["per_level"] = {
        "launches": int(any(wm + rm)), "bytes_a_token_write": words["write"], "bytes_a_token_read_head": words["read_per_head"],
        "workspace_bytes_a_token": per_tok, "workspace_MB": cell.T * per_tok / 1e6,
        "pass_us": cell.T * (per_tok + masks_in) / (HBM_WRITE * SMS * CLOCK) / 1e3,
        "supply": {side: {"warp_instr": cell.D + ands, "pipe_cycles": cell.D * 4 * LDG_SECTOR_LOW, "l2_bytes": cell.D * 128}
                   for side in ("fold", "read_per_head")}}
    sup = {}
    for side, t, p in (("fold", f, cell.wp), ("read_per_head", r, cell.rp)):
        more, smem, l2 = no_pass_reads(cell, t, p)
        sup[side] = {"warp_instr": cell.D + ands + more, "pipe_cycles": smem, "l2_bytes": l2}
    out["no_pass"] = {"launches": 0, "workspace_bytes_a_token": 0.0, "workspace_MB": 0.0, "pass_us": 0.0, "supply": sup}

    #: the plan: the per-level pass's range words and supply, the search moved from the carry into the plan's launch
    out["per_level"]["carry_search_us"] = out["no_pass"]["carry_search_us"] = search_us
    lv = out["per_level"]
    writers = writers_tail(cell)
    after = max(writers["tail_us"], lv["pass_us"])
    out["plan"] = {"launches": 1, "launch_us": PLAN_LAUNCH_US, "search_us": search_us, "carry_search_us": 0.0,
                   "workspace_bytes_a_token": lv["workspace_bytes_a_token"], "workspace_MB": lv["workspace_MB"],
                   "pass_us": lv["pass_us"], "supply": lv["supply"], "writers": writers, "after_search_us": after,
                   "plan_us": None if search_us is None else PLAN_LAUNCH_US + search_us + after}
    return out


# ------------------------------------------------------------------------------------------------ the planning launch's writers
def plan_items(cell):
    """THE WRITERS' ITEMS in the walk's order (the level-sides by slot, the read side's first, each its batch-heads' 32-word blocks in turn): each
    item's level width. A write head's read side has G batch-heads, its write side one; a dense level-side has no mask and no items."""
    blocks = math.ceil(math.ceil(cell.T / 32) / PLAN_ITEM_WORDS)
    out = []
    for heads, ps in ((cell.G, cell.rp), (1, cell.wp)):
        for w, p in zip(cell.widths, ps):
            if p < 1.0:
                out += [w] * (heads * blocks)
    return out


def plan_writers(items, sms=SMS):
    """THE DEFAULT WRITERS, the device's (`default_writers`, csrc/fsla/src/carry_plan/carry_plan_kernel.cuh): the fewest items a writer the card
    allows beside the search's CTA, and the fewest writers that hold it, so the SMs no writer needs are the carry's to enter on."""
    if items <= 0 or sms < 2:
        return 0
    most = math.ceil(items / (sms - 1))
    return math.ceil(items / most)


def item_us(width):
    return PLAN_ITEM_US[16] if width <= 16 else PLAN_ITEM_US[64]


def writers_tail(cell, writers=None):
    """THE WRITERS' TAIL PAST THE SEARCH at `writers` (the default's by `plan_writers`): writer `w` takes the items `w, w + W, ...` (the device's
    walk), each at its level's price (`item_us`), the slowest writer's sum and the fixed part (`PLAN_TAIL_US`); with the SMs it leaves the carry
    (the card's less the writers and the search's) against the carry's CTAs a write head, and the writers at one more item a writer, which would
    leave more of them, at its price: the trade the writer count is (the carry's entry on a free SM is unmeasured, so the default takes the fewer
    items)."""
    items = plan_items(cell)
    W = plan_writers(len(items)) if writers is None else min(writers, len(items))
    if W == 0:
        return {"items": 0, "writers": 0, "items_a_writer": 0, "tail_us": 0.0, "sms_left_to_carry": SMS - 1, "carry_ctas": cell.ctas}

    def slowest(n):
        return max(sum(item_us(w) for w in items[k::n]) for k in range(n))

    out = {"items": len(items), "writers": W, "items_a_writer": math.ceil(len(items) / W),
           "tail_us": PLAN_TAIL_US + slowest(W), "sms_left_to_carry": SMS - 1 - W, "carry_ctas": cell.ctas}
    more = math.ceil(len(items) / (out["items_a_writer"] + 1))
    if more < W:
        out["one_more_item"] = {"writers": more, "sms_left_to_carry": SMS - 1 - more,
                                "tail_us": PLAN_TAIL_US + slowest(more)}
    return out


# ------------------------------------------------------------------------------------------------ the cells
def cells():
    out = [
        ("design: (256,256) alt 64K, 1 read head", (256, 256), "alt", 1, 65536),
        ("(256,256) alt 64K, 8 read heads", (256, 256), "alt", 8, 65536),
        ("(256,256) sparse 64K, 1 read head", (256, 256), "sparse", 1, 65536),
        ("(256,256) sparse 64K, 8 read heads", (256, 256), "sparse", 8, 65536),
        ("(256,256) dense 64K, 1 read head", (256, 256), "dense", 1, 65536),
        ("(64,64,16) alt 64K, 1 read head", (64, 64, 16), "alt", 1, 65536),
        ("(64,64,16) sparse 64K, 1 read head", (64, 64, 16), "sparse", 1, 65536),
        ("(16,16,16,16) alt 64K, 1 read head", (16, 16, 16, 16), "alt", 1, 65536),
        ("(16,16,16,16) sparse 64K, 1 read head", (16, 16, 16, 16), "sparse", 1, 65536),
        ("design at 16K", (256, 256), "alt", 1, 16384),
        ("design at 256K", (256, 256), "alt", 1, 262144),
    ]
    return [(n, *make_cell(n, w, k, G, T)) for n, w, k, G, T in out]


def run():
    """Every cell's row: the box the cost model picks, the tiles, the call's microseconds,
    the window's streams, the registers and the mask's two forms (no pass solved on the best box)."""
    rows = []
    for name, cell, kind in cells():
        s_best = best_box(cell)
        s_low = solve(cell, s_best["box"], coef="low")
        s_np = solve(cell, s_best["box"], mask="no_pass")
        mf = mask_forms(cell, s_best)
        cu, cu_low, cu_np = call_us(cell, s_best), call_us(cell, s_low), call_us(cell, s_np)
        rows.append({
            "cell": name, "T": cell.T, "G": cell.G, "widths": cell.widths,
            "best_box": s_best["box"], "fold_box": s_best["fold_box"],
            "fold_tile": s_best["fold_tile"], "read_tile": s_best["read_tile"],
            "carry_us": cu, "carry_us_coef_low": cu_low["us"],
            "carry_us_no_pass": cu_np["us"],
            "cta_window": {k: round(v, 1) for k, v in s_best["total"].items() if isinstance(v, float)},
            "fold": {k: round(v, 2) for k, v in s_best["fold"].items() if isinstance(v, (int, float))},
            "read": {k: (round(v, 2) if isinstance(v, float) else v) for k, v in s_best["read"].items()},
            "registers": registers(cell, s_best),
            "mask": mf,
        })
    return rows


if __name__ == "__main__":
    print(json.dumps(run(), indent=1, default=str))
