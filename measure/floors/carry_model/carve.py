"""A port of csrc/fsla/src/common/plan/cta_carve.h (fsla 2d22803e) to Python: prefill_carve<TotalSaving> line for line.

Inputs as the header takes them: width bits, densities in 256ths (1..256), read_density a list of heads' lists.
Tested in test_carve.py against the header's proofs, tests/unit/test_cta_carve.py's and test_prefill_carve.py's
hand-worked cases and properties, and (a sample) against a plan_tool binary from the bazel cache.
"""
from __future__ import annotations

MAX_LEVELS, MAX_HEADS, MAX_WIDTH_BITS, CTA_LEAF_BITS, WHOLE, LEAST_SET_BITS = 4, 8, 8, 9, 256, 4


def clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def group_bits(density: int, width_bits: int) -> int:
    live = density << width_bits
    return sum(1 for b in range(MAX_WIDTH_BITS) if b < width_bits and live > (3 << (b + 7)))


def loop_order(density, levels):
    order = list(range(MAX_LEVELS))
    for l in range(levels):
        place = sum(1 for m in range(levels) if density[m] < density[l] or (density[m] == density[l] and m < l))
        order[place] = l
    return order


def least_sets(order, levels, box_bits, gbits):
    g = list(gbits)
    for _ in range(LEAST_SET_BITS):
        s = sum(min(g[l], box_bits[l]) for l in range(levels))
        grow = -1
        for i in range(levels):
            l = order[i]
            if g[l] < box_bits[l]:
                grow = l
        if s < LEAST_SET_BITS and grow >= 0:
            g[grow] += 1
    return g


def cta_carve(width_bits, write_bits, read_bits, levels):
    """TotalSaving: nine doublings, each to the open level of the largest key (worth << 5 | spare << 1 | any_reads)."""
    carve = [0] * levels
    ws = sum(write_bits[:levels])
    rs = [sum(r[:levels]) for r in read_bits]
    for _ in range(CTA_LEAF_BITS):
        best, best_key, bw, br = -1, -1, 0, [False] * len(read_bits)
        for l in range(levels):
            share = carve[l]
            is_open = share + 1 <= width_bits[l]
            writes = write_bits[l] > share
            reads = [r[l] > share for r in read_bits]
            worth = ((1 << ws) >> 1 if writes else 0) + sum((1 << rs[h]) >> 1 for h in range(len(read_bits)) if reads[h])
            key = ((worth << 5) | ((MAX_WIDTH_BITS - share) << 1) | (1 if any(reads) else 0)) if is_open else -1
            if key > best_key:
                best, best_key, bw, br = l, key, int(writes), reads
        if best >= 0:
            carve[best] += 1
        ws -= bw
        rs = [rs[h] - (1 if br[h] else 0) for h in range(len(read_bits))]
    return carve


def prefill_carve(width_bits, write_density, read_density):
    """The header's PrefillCarve as a dict (the plan_tool's field names), one read head or several."""
    levels = clamp(len(width_bits), 0, MAX_LEVELS)
    heads = clamp(len(read_density), 1, MAX_HEADS)
    wb = [clamp(w, 0, MAX_WIDTH_BITS) for w in width_bits]
    wd = [clamp(d, 1, WHOLE) for d in write_density]
    rd = [[clamp(d, 1, WHOLE) for d in h] for h in read_density]
    wsize = [group_bits(wd[l], wb[l]) for l in range(levels)]
    rsize = [[group_bits(h[l], wb[l]) for l in range(levels)] for h in rd]
    read_sum = [sum(h[l] for h in rd) for l in range(levels)]
    wo, ro = loop_order(wd, levels), loop_order(read_sum, levels)
    carve = cta_carve(wb, wsize, rsize, levels)
    cta_leaves = 1 << sum(carve)
    split = -1
    for l in range(MAX_LEVELS - 1, -1, -1):
        if l < levels and carve[l] >= 1:
            split = l
    for l in range(MAX_LEVELS - 1, -1, -1):
        if l < levels and carve[l] >= 1 and wsize[l] < wb[l]:
            split = l
    folds = 2 if split >= 0 else 1
    fold_bits = [carve[l] - (1 if l == split else 0) for l in range(levels)]
    wg = least_sets(wo, levels, fold_bits, wsize)
    rg = [least_sets(loop_order(rd[h], levels), levels, carve, rsize[h]) for h in range(heads)]
    fold_set = 1 << sum(min(wg[l], fold_bits[l]) for l in range(levels))
    read_set = [1 << sum(min(rg[h][l], carve[l]) for l in range(levels)) for h in range(heads)]
    unit_bits = [max(0, wg[l] - carve[l]) for l in range(levels)]
    return {"levels": levels, "width_bits": wb, "read_heads": heads, "write_density": wd, "read_density": rd,
            "write_size_bits": wsize, "read_size_bits": rsize, "write_group_bits": wg, "read_group_bits": rg,
            "write_order": wo[:levels], "read_order": ro[:levels], "carve_bits": carve, "cta_leaves": cta_leaves,
            "split_level": split, "folds": folds, "fold_bits": fold_bits, "fold_leaves": cta_leaves // folds,
            "fold_set_leaves": fold_set, "fold_sets": cta_leaves // folds // fold_set,
            "read_set_leaves": read_set, "read_sets": [cta_leaves // s for s in read_set],
            "unit_bits": unit_bits, "unit_ctas": 1 << sum(unit_bits),
            "ctas_per_head": 1 << (sum(wb) - sum(carve)), "units_per_head": 1 << (sum(wb) - sum(carve) - sum(unit_bits))}
