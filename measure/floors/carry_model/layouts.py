"""The two supply layouts (docs/architecture/hopper-carry.md#supply, 2026-11-29), and the readout's own adds' back-pressure.
(A) each fold warpgroup supplies itself: its lists, value-line copies, and its coefficient bytes loaded from global
into registers by each of its 4 warps; (B) a light 4-warp supply: the lists (range words ANDed a tile, compacted) and the
copies (value lines, and the routing bytes into shared memory), no coefficients; the folds and the readout expand from
the staged bytes. Registers are COUNTED from the form (the compiled counts: the roles' compiled counts (ptxas, sm_90a, commit 4d267748)), setmaxnreg rounding to 8; the fold's A is
one three-buffer ring (12 registers) whatever the tile, as desk.py's registers() counts it.
Run: python3 layouts.py   (prints every cell's row as JSON)"""
import json
import math

import desk


def r8(x):
    return 8 * math.ceil(x / 8)


def regs(layout, cell, s):
    addr = 32 if layout == "A" else 16
    fold = r8(128 + 3 * 4 + 4 * cell.D + 12 + addr)
    read = r8(64 + 12 + 2 * cell.D + 8 + addr)
    supply = 48 if layout == "B" else 0
    pool = 128 * (2 * fold + read + supply)
    return {"fold": fold, "read": read, "supply": supply, "pool_512": pool if layout == "B" else None,
            "pool_384": 128 * (2 * fold + read) if layout == "A" else None,
            "fits_512": (layout == "B" and pool <= 65536) or (layout == "A" and 128 * (2 * fold + read + 24) <= 65536),
            "fits_384": layout == "A" and 128 * (2 * fold + read) <= 65536}


def run():
    out = []
    for name, cell, kind in desk.cells():
        row = {"cell": name}
        for layout, coef, cap in (("A", "high", 256), ("B", "staged", 64), ("B@256", "staged", 256)):
            desk.FOLD_CAP = cap
            s = desk.best_box(cell, coef=coef)
            cu = desk.call_us(cell, s)
            k, cyc, rows = desk.binding(s["total"], cell)
            lay = layout[0]
            sup = s["fold"]["supply_issue"] + s["read"]["supply_issue"]
            d = {"box": s["box"], "fold_tile": s["fold_tile"], "read_tile": s["read_tile"], "us": round(cu["us"], 1),
                 "binding": cu["binding"], "window_cycles": round(cyc), "regs": regs(lay, cell, s)}
            if lay == "B":
                d["supply_warp_instr"] = round(sup)
                d["supply_busy"] = round(sup / (4 * cyc), 3)          # a warp's issue slot a cycle, 4 warps
            else:
                d["fold_supply_share_of_fold_issue"] = round(s["fold"]["supply_issue"] / max(1, s["fold"]["issue"]), 3)
            # THE READOUT'S OWN ADDS (no drain): 9.6 cycles (`data:records/fsla/measure/lab/drain_rate.run/20261112T015827Z-bc35ef7c/output.json`) a 128-byte line an SM
            adds = s["read"]["drain"]
            mma = s["read"]["steps"] * desk.STEP
            lone = s["read"]["steps"] * desk.PREDICTED_LONE_STEP
            d["adds"] = {"add_cycles": round(adds), "readout_mma_cycles": round(mma), "adds_over_mma": round(adds / max(1, mma), 2),
                         "serialized_chain": round(adds + lone), "overlapped_chain": round(max(adds, lone)),
                         "window": round(cyc), "serialized_over_window": round((adds + lone) / cyc, 2),
                         "per_block": {"adds": round(64 * (desk.DV * 4 + 4) / 128 * 9.6),
                                       "mma": round(max(1, math.prod(s["read_tile"]) // 16) * desk.STEP)}}
            row[layout] = d
        out.append(row)
    return out


if __name__ == "__main__":
    print(json.dumps(run(), indent=1))
