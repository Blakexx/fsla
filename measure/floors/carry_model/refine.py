"""THE REFINED LAYOUT B (docs/architecture/hopper-carry.md#the-cta, 2026-11-29): the supply keeps the schedule in its registers
and issues every copy into ring slots -- the value lines (the fold's B), the raw routing bytes and the scales (both
sides' A, expanded by the consumers) -- and the consumers hold no list state (the fold: a slot's barrier and its valid
count; the readout: its readers' token indices for the adds). The fold's row-to-leaf mapping is a free axis. A d_v 32
cell. The lone-warp supply (416 threads) as an UNVERIFIED option. Desk only; registers are COUNTED (no ptxas).

Run: python3 refine.py   (prints every cell's row as JSON)

PRICES BEYOND desk.py'S:
- A STAGED ROW LANDS (staged_landing): a level of 16 digits or more in 16-byte cp.async.cg chunks (desk.LAND, 0.257 port cycles a 128 B),
  a narrower level's word or two and each level's scale by cp.async.ca (desk.LAND_CA, 1.25, the 16-byte-a-lane copy's line: ESTIMATED
  for these 4- and 8-byte copies): a chunk a level (a tile range of at most
  16 digits lies in one aligned chunk of the tile-major row; past 16, ceil(t / 16)) and one for the token's scales.
- A STAGED READ is an ld.shared INSTRUCTION, a wavefront each: a fold warp's instruction serves 4 listed tokens (the
  lanes t = 0..3; the 8 lanes g broadcast), a b32 or v4 of the chunk that holds the warp's piece on a level, and the
  scale: (D + 1) instructions a warp a 4 tokens, so D + 1 wavefronts a (token, tile) over the warpgroup's 4 warps.
  The readout: a thread's 2 readers' words of its k-step's 4 leaves, ~1.5 instructions a reader a k-step, 16 readers a
  warp instruction pair, 2 wavefronts each (8 readers' rows, stride 16 (D + 1) bytes): ESTIMATED.
- THE MAPPING (a fold warp's 16 rows of the tile): "line" -- the warp's rows run along the tile's innermost level as far
  as 16 (a [1, 16] piece of [4, 16]), so a thread's two rows (g and g + 8) share every outer digit; "square" -- the
  piece as square as the tile allows ([4, 4] of [4, 16]), so they differ on an outer digit. A thread a token: a prefix
  (the outer levels' product times the scale, and its 2^23 bias) is 3 + 2 (D - 2) instructions, an inner digit's PRMT 1,
  a value's FFMA 1, a pair's F2FP 1 a 2 values; the den 2 a value. The words a thread holds a token: sum over the
  piece's levels of ceil(piece_l / 4). THE STAGED BYTES a token a tile, summed over the 4 warps' pieces, over the tile's
  own (the duplication), are reported; the port's price is the instructions, not the bytes.
- THE MASK'S TWO FORMS (OPEN): the supply's list words from a per-level pass's range words or, with no pass, from the
  producer's masks (desk.no_pass_reads); each cell's row prints both (`mask`, mask_rows).
"""
from __future__ import annotations

import json
import math

import desk


def set_dv(dv):
    """d_v on N (granule 8): the step m64n{dv}k16 (24 cycles at 32, carry_rates.json), B dv x 16 x 2 bytes, the value line
    2 dv bytes, the box's leaves 512 x 64 / dv at the same 128 accumulator registers a fold thread."""
    desk.DV = dv
    desk.STEP = desk.STEP_CYCLES_N[dv]
    desk.B_READ = 16 * dv * 2 / 128
    desk.CTA = 512 * 64 // dv
    #: the tile is the cost model's choice up to a fold warpgroup's half of the box (its accumulators): one ring of three
    #: A buffers over every (step, block) issue holds 12 A registers whatever the tile (176 at 64-256 leaves)
    desk.FOLD_CAP = desk.CTA // 2


desk.STEP_CYCLES_N = {64: desk.STEP} | {
    n: round((desk.record_row("wgmma_width", f"{n} columns, 8 steps a group") - desk.record_row("wgmma_width", f"{n} columns, 4 steps a group")) / 4, 3)
    for n in (32, 16, 8)}


def pieces(t, mapping):
    """A fold warp's 16 rows of a tile t (the tile's M = prod t, at most 64 here: 4 warps x 16): its extent a level."""
    D = len(t)
    piece = [1] * D
    inner = list(range(D))[::-1]            # the tile's levels innermost (the last, the densest by the growth) first
    rows = min(16, math.prod(t))
    if mapping == "line":
        left = rows
        for l in inner:
            take = min(t[l], left)
            piece[l], left = take, left // take
    else:                                   # square: double the level of the smallest piece extent with room
        while math.prod(piece) < rows:
            cand = [l for l in inner if piece[l] * 2 <= t[l]]
            l = min(cand, key=lambda x: (piece[x], inner.index(x)))
            piece[l] *= 2
    return piece


def expansion(cell, t, mapping):
    """(instructions a value, words a thread holds a token, the staged bytes' duplication) of a fold tile."""
    D = cell.D
    p = pieces(t, mapping)
    if D == 1:
        ops = 2.5
    else:
        # a thread's two rows g, g + 8: the same outer digits when the piece's innermost extent reaches 16
        share = p[-1] >= 16
        prefixes = 1 if share else 2
        inner = 2 if share else 1          # rows g, g + 8 differ on an outer digit, not the inner one
        ops = (prefixes * (3 + 2 * (D - 2)) + inner + 2 + 1) / 2
    words = sum(math.ceil(x / 4) for x in p)
    dup = 4 * max(1, math.prod(t) // 64) * sum(p) / sum(t) if math.prod(t) >= 64 else sum(p) / sum(t)  # 4 warps x the tile's blocks
    return ops + desk.DEN_OPS, words, dup, p


def chunks(t):
    return sum(math.ceil(x / 16) for x in t) + 1


def staged_landing(t, D):
    """A STAGED ROW'S LANDING a listed token (carry_work.h's carry_staged_landing): a level of 16 digits or more its 16-byte cg chunks, a
    narrower one's word or two and each level's scale ca copies."""
    cg = sum(16 * math.ceil(x / 16) for x in t[:D] if x >= 16)
    ca = 4 * D + sum((4 if x <= 4 else x) for x in t[:D] if x < 16)
    return (cg * desk.LAND + ca * desk.LAND_CA) / 128


def supply_tile(t, D, heads, E, P, fold):
    """THE LIGHT SUPPLY'S ISSUE A (TILE, WINDOW), its SASS price at the design cell (docs/internals/carry/carry_supply.md#budget;
    carry_work.h's carry_supply_tile): the tile's facts, words, listing and waits; a slot's iteration and close; the lay's
    trips, the expected most of 32 lanes' words (mean and 2.07 deviations); the value lines a half of 32 tokens; each level's
    head a slot and its 16-byte chunks and scale a half. RE-FITTED to the built supply's static counts (the prefetch's tile 146 and
    133; the tile-major rows' slot places +5 a slot and a level's line +1 a half): within 10% at the cell."""
    slots, halves = max(1.0, E / 64 + 0.5), E / 32 + 0.5
    trips = 32 * P + 2.07 * math.sqrt(32 * P * (1 - P) + 1e-300)
    copies = 10 * slots * D + halves * (7.5 * (chunks(t[:D]) - 1) + 7 * D)
    if fold:
        return 146 + 79 * slots + 12 * trips + 40 * halves + copies
    return 133 + 64 * (heads - 1) + 41 * (slots + heads - 1) + 12 * trips * heads + 44 * slots + copies


MAPPING = "square"


def fold_cost(cell, t, _coef, mask):
    c = desk.zero()
    D = cell.D
    L = math.prod(t)
    tiles = desk.CTA // L if cell.N >= desk.CTA else cell.N // L
    P = desk.p_tile(cell.wp, t)
    En = desk.W * P
    Ec = desk.e_ceil(desk.W, P, 16)
    mb = max(1, L // 64)
    steps = tiles * mb * Ec
    ops, _words, _dup, _p = expansion(cell, t, MAPPING)
    c["steps"], c["tensor"] = steps, steps * desk.STEP
    line = 2 * desk.DV
    # the supply's mask reads: the per-level pass's D range words, or no pass's (desk.no_pass_reads)
    more, mask_smem, mask_l2 = desk.no_pass_reads(cell, t, cell.wp) if mask == "no_pass" else (0, 0.0, 0)
    masks = tiles * D * desk.LDG_SECTOR_LOW * 4 if mask == "per_level" else tiles * mask_smem
    c["smem"] += (steps * desk.B_READ                                    # B, the value tile
                  + tiles * En * line / 128 * desk.LAND                  # the value lines' landing
                  + tiles * En * staged_landing(t, D)                    # the staged row's landing
                  + tiles * En * (D + 1)                                 # the staged reads: D + 1 wavefronts a token
                  + masks)                                               # the supply's mask reads
    supply = tiles * (supply_tile(t, D, 1, En, P, True) + more)          # the light supply's SASS price a (tile, window)
    c["supply_issue"] = supply
    c["issue"] += (tiles * En * L * ops / 32 + tiles * En * (D + 1)      # expansion + den; the staged loads (warp instr)
                   + steps * 3 * 4 + Ec * tiles * 4 * 2 + supply)        # the steps; a slot's wait and release a warp
    c["l2"] += tiles * En * (line + 32 * desk.sectors(t)) + (tiles * D * 128 if mask == "per_level" else tiles * mask_l2)
    c["lists"], c["list_tokens"] = tiles, tiles * En
    return c


def read_cost(cell, r, _coef, mask):
    c = desk.zero()
    D = cell.D
    L = math.prod(r)
    tiles = desk.CTA // L if cell.N >= desk.CTA else cell.N // L
    P = desk.p_tile(cell.rp, r)
    n = cell.G * desk.W
    ER = n * P
    Em = desk.e_ceil(n, P, 64)
    ks = max(1, L // 16)
    steps = tiles * Em * ks
    c["steps"], c["tensor"] = steps, steps * desk.STEP
    staged_instr = tiles * ER * ks * 1.5 / 8                              # a reader a k-step 1.5 a thread, 2 readers, 16 a warp
    more, mask_smem, mask_l2 = desk.no_pass_reads(cell, r, cell.rp) if mask == "no_pass" else (0, 0.0, 0)   # a read head's
    masks = tiles * cell.G * D * desk.LDG_SECTOR_LOW * 4 if mask == "per_level" else tiles * cell.G * mask_smem
    c["smem"] += (steps * desk.B_READ + tiles * ER * staged_landing(r, D) + staged_instr * 2
                  + masks + tiles * ER * 2 / 128)  # + the token indices' slot words
    line = desk.DV * 4 + 4                  # a reader's fp32 line and its den
    c["drain"] = tiles * ER * line * desk.DRAIN
    c["adds_lines"] = tiles * ER
    supply = tiles * (supply_tile(r, D, cell.G, ER, P, False) + cell.G * more)
    c["supply_issue"] = supply
    c["issue"] += (tiles * ER * L * desk.VALUE_OPS(D) / 32 + staged_instr + steps * 3 * 4
                   + tiles * ER * (line / 8 / 32 + 1 / 16)               # the adds: red.v2 (8 B a lane), the den
                   + supply)
    c["l2"] += tiles * ER * (32 * desk.sectors(r) + line) + (tiles * cell.G * D * 128 if mask == "per_level" else tiles * cell.G * mask_l2)
    c["lists"], c["list_tokens"] = tiles * cell.G, tiles * ER
    return c


desk.fold_tile_cost = fold_cost
desk.read_tile_cost = read_cost


def r8(x):
    return 8 * math.ceil(x / 8)


def registers(cell, s):
    """COUNTED (ptxas: 176 at every tile). The fold: the box's state 128, the den 8, A one ring of 3 x 4, the expansion (the piece's words a token x 4
    tokens, 4 scales, 8 temporaries), the slot state 8 (a slot index, its phase, the ring's base, the valid count). The
    readout: 2 reader blocks' accumulators 64, A 12, its words (2 readers' k-step words 4, scales 2, temporaries 6),
    the slot state and its readers' token indices 8. The supply: the schedule a lane (the D range words, their AND,
    its prefix, the list's cursor, the ring's slot and phase, a token's index), the copies' addresses (64-bit), the
    tables' bases: 40."""
    _ops, words, dup, p = expansion(cell, s["fold_tile"], MAPPING)
    #: MEASURED at depth 2 (ptxas sm_90a): the fold fits 176 at tiles of 64, 128 and 256 leaves at both
    #: mappings, the readout 96, the supply 32; deeper calls COUNTED: a prefix word a level more a token held (4 a thread)
    fold = 176 if cell.D == 2 or desk.DV != 64 else r8(176 + 4 * (cell.D - 2))
    read, supply = 96, 32
    return {"fold": fold, "read": read, "supply": supply, "piece": p, "words_a_token": words, "staged_duplication": dup,
            "pool_512": 128 * (2 * fold + read + supply), "pool_416_lone_warp_UNVERIFIED": 128 * (2 * fold + read) + 32 * supply,
            "launch_regs_416": 65536 // 416 // 8 * 8}


def mask_rows(cell):
    """THE MASK'S TWO FORMS at the square mapping (docs/architecture/hopper-carry.md#mask-pass), each its own search: its
    box and tiles, the call's floor and binding, the supply's busy share, the supply's mask reads a (tile, window) and the
    pass it needs (desk.mask_forms); `no_pass_over_per_level` the no-pass carry's floor over the per-level one's, and
    `..._and_pass` over the per-level carry's and its pass's floors (a launch's own overhead not priced). THE PLAN
    (`plan`): the per-level form's box, tiles and floor, its search moved into a launch of its own (desk.mask_forms; the
    search's microseconds are the device's, data:records/fsla/measure/lab/carry_carve.run/20261129T184046Z-772263-22500115/output.json, not this model's); `plan_over_no_pass_us` its call over no pass's with the
    search on both paths."""
    out = {}
    for mask in desk.MASK_FORMS:
        s = desk.best_box(cell, coef="staged", mask=mask)
        cu = desk.call_us(cell, s)
        _k, cyc, _rows = desk.binding(s["total"], cell)
        sup = s["fold"]["supply_issue"] + s["read"]["supply_issue"]
        forms = desk.mask_forms(cell, s)
        out[mask] = {"box": s["box"], "fold_tile": s["fold_tile"], "read_tile": s["read_tile"], "us": cu["us"],
                     "binding": cu["binding"], "window_cycles": cyc, "supply_busy_4warps": sup / (4 * cyc)} | forms[mask]
        if mask == "per_level":
            out["plan"] = {k: out[mask][k] for k in ("box", "fold_tile", "read_tile", "us", "binding")} | forms["plan"]
    #: THE PLAN FORM'S CALL OVER NO PASS'S where the search does not hide (measured, data:records/fsla/measure/lab/carry_plan.run/20261129T184120Z-011567-0540838d/output.json): the search on both paths (mask_forms'
    #: `search_us` and `carry_search_us`), so the per-level carry and mask_forms' plan launch and pass against the no-pass carry
    plan = out["plan"]
    out["plan_over_no_pass_us"] = plan["us"] + plan["launch_us"] + plan["after_search_us"] - out["no_pass"]["us"]
    out["no_pass_over_per_level"] = out["no_pass"]["us"] / out["per_level"]["us"]
    out["no_pass_over_per_level_and_pass"] = out["no_pass"]["us"] / (out["per_level"]["us"] + out["per_level"]["pass_us"])
    return out


def run():
    out = []
    cells = [(n, c, k, 64) for n, c, k in desk.cells()]
    n, c, k = next(x for x in desk.cells() if x[0].startswith("design:"))
    cells.append(("design at d_v 32", desk.Cell("design at d_v 32", c.widths, c.wp, c.rp, 1, c.T), "alt", 32))
    global MAPPING
    for name, cell, kind, dv in cells:
        set_dv(dv)
        row = {"cell": name, "d_v": dv}
        for mapping in ("square", "line"):
            MAPPING = mapping
            s = desk.best_box(cell, coef="staged")
            cu = desk.call_us(cell, s)
            kk, cyc, rows = desk.binding(s["total"], cell)
            sup = s["fold"]["supply_issue"] + s["read"]["supply_issue"]
            adds, lone = s["read"]["drain"], s["read"]["steps"] * desk.PREDICTED_LONE_STEP
            row[mapping] = {
                "box": s["box"], "fold_tile": s["fold_tile"], "read_tile": s["read_tile"], "us": cu["us"], "binding": cu["binding"],
                "us_sustained": cu["us_sustained"], "rows": cu["rows"], "window_cycles": cyc, "regs": registers(cell, s),
                "supply_busy_4warps": sup / (4 * cyc), "supply_busy_lone_warp": sup / cyc,
                "adds_over_mma": adds / max(1.0, s["read"]["steps"] * desk.STEP), "serialized_over_window": (adds + lone) / cyc}
        MAPPING = "square"
        row["mask"] = mask_rows(cell)
        out.append(row)
    set_dv(64)
    return out


if __name__ == "__main__":
    print(json.dumps(run(), indent=1, default=str))
