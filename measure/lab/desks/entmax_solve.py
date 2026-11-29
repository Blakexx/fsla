"""THE DESK OF `entmax_solve` (measure/lab/experiments/entmax_solve.cu, docs/lab/entmax_solve.md): every arm of the experiment's `enum Arm` in
numpy float32, as the device runs them, on the experiment's own tokens (`gen` is the host `fixture`'s generator, bit for bit).
`python measure/lab/desks/entmax_solve.py passes [rows]` prints each arm's passes a token, a warp (16 tokens' vote) and a block
(4 warps' most), the tokens with no pass, the threshold against fp64's and the levels off the stored values' clause, and writes
`desk_arms_<rows>.json`; `... accuracy [rows]` grades each arm's float32 levels against the tree's fp64 entmax
(`fsla.routing.entmax.reference.entmax`) under `tests/oracle/tolerances.py`'s ENTMAX_VALUES clauses and the u8 digits
`rint(255 p / max)` against fp64's. Halley as the device: settled at F4 >= -1e-3, its step min(max(halley, newton), tau) where
F4 >= 0, else Newton. THE JUMP as the device: a pass tests its side by its parity (the least member where even, the greatest
non-member where odd, each only where F4 has that side's sign; the half-steered arm's first pass both), settles also where
|F4| <= 1e-4, and steps to the closed form from the left (Newton where its root is not real), to max(Newton, the closed form)
from the right; a settled token's bound and threshold are kept. THE BINS start: each lane's b bins' maxima (64 / b consecutive
values). THE STEER: one pass of f16x2 sums (numpy float16, each operation rounded once as the device's) before the first.
`... producer [rows]` runs THE PRODUCER'S SOLVE as the library's body does (`csrc/fsla/src/produce/solve.cuh`): the 16 bins'
jump at entmax 1.5 and 2 and the softmax, at widths 256, 64 and 13 (the classes 256, 64 and 16, a class's columns past the
width pads), on the kinds and the tie (a value at the row's fp64 threshold), and grades each against the tree's fp64
oracle as the accuracy table does, the scale (the level's max) too; on the tie it runs the entmax solves once more with
the fp32-resolution stop removed and counts the tokens that then reach the cap."""
import json
import pathlib
import re
import sys

import numpy as np

W = 256
M64 = (1 << 64) - 1
f32 = np.float32
CAP = 16
KINDS = ["random", "near", "collapsed", "five", "tie"]
PAD = f32(-1e15)
LOG2E = f32(1.4426950408889634)


def _arm_names():
    """the arms, from the experiment's own `enum Arm` (the one declaration): kNewton -> newton, kSupport16 -> support16"""
    src = (pathlib.Path(__file__).parent.parent / "experiments" / "entmax_solve.cu").read_text()
    body = re.search(r"enum Arm : int \{([^}]*)\}", src).group(1)
    return [m.group(1).lower() for m in re.finditer(r"\bk([A-Z]\w*)", body) if m.group(1) != "Arms"]


def arm_parameters(name):
    """(candidates a lane, the step, the free test skips a warp's passes, the candidates are bins' maxima, the half-precision
    steer): the N of `startN`, `supportN` and `binsN` is the candidates a token, a lane's share a quarter; a name ending
    `halley` steps by Halley, `jump` or `half` by the jump"""
    digits = int("".join(ch for ch in name if ch.isdigit()) or 0)
    step = "halley" if name.endswith("halley") else "jump" if name.endswith(("jump", "half")) else "newton"
    if name.startswith("start"):
        return digits // 4, step, False, False, False
    if name.startswith("support"):
        return digits // 4, step, True, False, False
    if name.startswith("bins"):
        return digits // 4, step, False, True, name.endswith("half")
    return 0, step, False, False, False


def gen(kind, rows, width=W, alpha=1.5):
    """the kinds of the experiment's `fixture`: one seeded generator a kind, `width` columns a token; the tie's rows a random
    row whose greatest non-member is moved to the float32 nearest its fp64 threshold at `alpha`"""
    s = (0x9e3779b97f4a7c15 * (kind + 17)) & M64
    out = np.empty((rows, width), np.float32)

    def nxt():
        nonlocal s
        s = (s + 0x9e3779b97f4a7c15) & M64
        z = s
        z = ((z ^ (z >> 30)) * 0xbf58476d1ce4e5b9) & M64
        z = ((z ^ (z >> 27)) * 0x94d049bb133111eb) & M64
        return ((z ^ (z >> 31)) >> 11) * (1.0 / 9007199254740992.0)

    for r in range(rows):
        top = int(nxt() * width) % width
        for c in range(width):
            u1 = nxt()
            u2 = nxt()
            base = np.sqrt(-2.0 * np.log(1.0 - u1)) * np.cos(6.283185307179586 * u2)
            v = base
            if kind == 1:
                u1 = nxt()
                u2 = nxt()
                v = np.round(base * 2) / 2 + 1e-4 * np.sqrt(-2.0 * np.log(1.0 - u1)) * np.cos(6.283185307179586 * u2)
            if kind == 2:
                v = 20.0 if c == top else -20.0
            if kind == 3:
                v = 5 * base
            out[r, c] = v
        if kind == 4:
            z = out[r].astype(np.float64)
            m = z.max()
            tau = oracle_tau(z - m, alpha)
            below = np.where(z - m <= tau, z, -np.inf)
            if np.isfinite(below.max()):
                out[r, int(np.argmax(below))] = np.float32(m + tau)
    return out


def oracle_tau(x, alpha):
    """the experiment's host oracle on ONE shifted row x (float64): the sorted closed form in its order of operations, the
    threshold in x units (entmax 1.5 in its own units X = x / 2)"""
    s = -np.sort(-x)
    k = np.arange(1, len(x) + 1, dtype=np.float64)
    if alpha == 1.5:
        X = s / 2
        mean = np.cumsum(X) / k
        delta = np.maximum((1 - k * (np.cumsum(X * X) / k - mean * mean)) / k, 0)
        cand = mean - np.sqrt(delta)
        return 2 * cand[np.nonzero(cand <= X)[0][-1]]
    cand = (np.cumsum(s) - 1) / k
    return cand[np.nonzero(cand < s)[0][-1]]


def oracle(x):
    """fp64 sorted closed form of entmax 1.5 on the shifted tokens x (z units): the threshold in x units and the support size"""
    x = x.astype(np.float64)
    s = -np.sort(-x, -1) / 2
    k = np.arange(1, W + 1)
    mean = np.cumsum(s, -1) / k
    sq = np.cumsum(s * s, -1) / k
    delta = np.maximum((1 - k * (sq - mean ** 2)) / k, 0)
    cand = mean - np.sqrt(delta)
    ok = cand <= s
    idx = W - 1 - np.argmax(ok[:, ::-1], -1)
    return 2 * cand[np.arange(len(x)), idx], idx + 1


def lane_topm(x, m):
    """each of the 4 lanes' top m values (lane t holds the columns with (c >> 1) & 3 == t), lane-major"""
    cols = np.arange(W)
    out = []
    for t in range(4):
        v = x[:, ((cols >> 1) & 3) == t]
        out.append(-np.sort(-v, -1)[:, :m])
    return np.concatenate(out, -1)


def lane_bins(x, b):
    """each of the 4 lanes' b bins' maxima, a bin the 64 / b consecutive values v of the lane (column 8 (v >> 1) + 2 t + (v & 1)),
    lane-major"""
    v = np.arange(64)
    out = []
    for t in range(4):
        out.append(x[:, 8 * (v >> 1) + 2 * t + (v & 1)].reshape(len(x), b, 64 // b).max(-1))
    return np.concatenate(out, -1)


def steer(x, lo):
    """THE HALF-PRECISION STEER as the device: pairs (v, v + 1) packed to float16, y = relu(x - lo) (one rounding), Q += y y,
    P += y, n += (y > 0) in float16 two chains a lane-token, summed in float32 over the halves, chains and quad; lo plus the
    piece's root in y where F4 >= 0 and the root is real, else Newton's step, kept in [lo, -1/16]"""
    rows = len(x)
    v = np.arange(64)
    neg = (-lo).astype(np.float16).astype(np.float64)
    lanes = []
    for t in range(4):
        h = x[:, 8 * (v >> 1) + 2 * t + (v & 1)].astype(np.float16).astype(np.float64)
        acc = np.zeros((3, 2, rows, 2))  # n, P, Q; chain; token; half
        for q in range(32):
            y = np.maximum((h[:, 2 * q:2 * q + 2] + neg[:, None]).astype(np.float16).astype(np.float64), 0)
            c = q & 1
            acc[2, c] = (y * y + acc[2, c]).astype(np.float16)
            acc[1, c] = (acc[1, c] + y).astype(np.float16)
            acc[0, c] = (acc[0, c] + (y > 0)).astype(np.float16)
        a = acc.astype(f32)
        lanes.append((a[:, 0, :, 0] + a[:, 0, :, 1]) + (a[:, 1, :, 0] + a[:, 1, :, 1]))
    r = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3])
    n, P, Q = r[0], r[1], r[2]
    F = (Q - 4).astype(f32)
    with np.errstate(all="ignore"):
        root = (F >= 0) & (P * P - n * F >= 0)
        cf = ((P - np.sqrt(np.maximum(P * P - n * F, 0))) / n).astype(f32)
        nt = (F / (2 * P)).astype(f32)
    return np.minimum(np.maximum(lo + np.where(root, cf, nt), lo), f32(-0.0625)).astype(f32)


def candidate_tau(c):
    """the exact threshold of the candidates c [tokens, K]: the support is {s_j : f_C(s_j) < 0} from the prefix sums (no root
    a candidate), its threshold one closed form"""
    s = -np.sort(-c, -1)
    K = c.shape[1]
    P = np.cumsum(s, -1, dtype=f32)
    Q = np.cumsum(s * s, -1, dtype=f32)
    n = np.arange(1, K + 1, dtype=f32)
    inside = (Q - 2 * P * s + n * s * s) / 4 - 1 < 0
    k = inside.sum(-1).astype(f32)
    Pk = np.where(inside, s, 0).sum(-1, dtype=f32)
    Qk = np.where(inside, s * s, 0).sum(-1, dtype=f32)
    return ((Pk - np.sqrt(np.maximum(Pk * Pk - k * (Qk - 4), 0))) / k).astype(f32)


def passes(x, lo0, halley=False, jump=False, both_first=False):
    """from the bound lo0: each pass the support {x > lo}'s n, P, Q, least member and greatest non-member, the closed form t;
    a token settles at the pass where t <= its least member or F <= 0 (the jump: its side's test, or |F| <= 1e-4); returns the
    pass each settled at (0: not by the cap) and its threshold"""
    rows = len(x)
    lo = lo0.astype(f32).copy()
    first = np.zeros(rows, int)
    tau = np.zeros(rows, f32)
    for step in range(CAP):
        m = x > lo[:, None]
        n = m.sum(-1).astype(f32)
        P = np.where(m, x, 0).sum(-1, dtype=f32)
        Q = np.where(m, x * x, 0).sum(-1, dtype=f32)
        least = np.where(m, x, 0).min(-1)
        great = np.where(m, f32(-3e38), x).max(-1)
        t = ((P - np.sqrt(np.maximum(P * P - n * (Q - 4), 0))) / n).astype(f32)
        F4 = (Q - 2 * P * lo + n * lo * lo - 4).astype(f32)
        G = (P - n * lo).astype(f32)
        newton = (lo + F4 / (2 * G)).astype(f32)
        ok = (t <= least) | (F4 <= 0)

        if jump:
            left = F4 >= 0
            if both_first and step == 0:
                ok = (t <= least) & (great <= t)
            elif step % 2 == 0:
                ok = left & (t <= least)
            else:
                ok = ~left & (great <= t)
            ok = ok | (np.abs(F4) <= 1e-4)
            real = P * P - n * (Q - 4) >= 0
            nxt = np.where(left, np.where(real, t, newton), np.maximum(newton, t))
        elif halley:
            ok = ok & (F4 >= -1e-3)
            with np.errstate(all="ignore"):
                hal = (lo + 2 * F4 * G / (4 * G * G - F4 * n)).astype(f32)
            hal = np.where(np.isnan(hal), newton, hal)
            nxt = np.where(F4 >= 0, np.minimum(np.maximum(hal, newton), t), newton)
        else:
            nxt = newton
        newly = (first == 0) & ok
        tau = np.where(newly, t, tau)
        first = np.where(newly, step + 1, first)
        lo = np.where(first == 0, nxt, lo).astype(f32)
        if (first > 0).all():
            break
    return first, tau


def arm_run(x, m, step, free, rows, bins=False, half=False):
    """one arm on the shifted tokens x: its start, the warps the free test skips, its passes and threshold"""
    halley, jump = step == "halley", step == "jump"
    if m == 0:
        return (*passes(x, np.full(rows, -2, f32), halley), np.zeros(rows, bool), np.full(rows, -2, f32))
    c = lane_bins(x, m) if bins else lane_topm(x, m)
    lo = candidate_tau(c)
    fr = (c.reshape(-1, 4, m)[:, :, m - 1] <= lo[:, None]).all(-1)
    skipw = fr.reshape(-1, 16).all(-1) if free else np.zeros(rows // 16, bool)
    first, tau = passes(x, steer(x, lo) if half else lo, halley, jump, half)
    skip = np.repeat(skipw, 16)
    return first, tau, skip, lo


def passes_table(rows):
    out = {}
    for kind, kname in enumerate(KINDS):
        z = gen(kind, rows)
        x = (z - z.max(-1, keepdims=True)).astype(f32)
        t64, _ = oracle(x)
        for name in _arm_names():
            m, step, free, bins, half = arm_parameters(name)
            first, tau, skip, lo = arm_run(x, m, step, free, rows, bins, half)
            first = np.where(skip, 0, first)
            tau = np.where(skip, lo, tau)
            warp = first.reshape(-1, 16).max(-1)
            block = warp.reshape(-1, 4).max(-1)
            lev = np.maximum((x - tau[:, None]) / 2, 0) ** 2
            lev64 = np.maximum((x.astype(np.float64) - t64[:, None]) / 2, 0) ** 2
            off = int((np.abs(lev - lev64) > np.maximum(2e-5 * lev64, 2e-6)).sum())
            r = dict(row=float(first.mean()), most=int(first.max()), warp=float(warp.mean()), block=float(block.mean()),
                     nopass_rows=int((first == 0).sum()), tau_err=float(np.abs(tau - t64).max()), off=off,
                     capped=int(((first == 0) & ~skip).sum()))
            out[f"{name},{kname}"] = r
            print(f"{kname:9s} {name:10s} row {r['row']:.3f} (most {r['most']}) warp {r['warp']:.3f} block {r['block']:.3f} "
                  f"no-pass rows {r['nopass_rows']} |tau-t64| {r['tau_err']:.2e} off {off} capped {r['capped']}", flush=True)
    with open(f"desk_arms_{rows}.json", "w") as f:
        json.dump(out, f, indent=1)


def accuracy_table(rows):
    import torch

    from fsla.routing.entmax.reference import entmax as ref_entmax
    from tests.oracle.tolerances import ENTMAX_VALUES

    print(f"ENTMAX_VALUES clauses {ENTMAX_VALUES.clauses}")
    for kind, kname in enumerate(KINDS):
        z = gen(kind, rows)
        p64 = ref_entmax(torch.from_numpy(z.astype(np.float64)), 1.5, dim=-1).numpy()
        allowance = np.min([np.maximum(r * np.abs(p64), a) for r, a in ENTMAX_VALUES.clauses], axis=0)
        x = (z - z.max(-1, keepdims=True)).astype(f32)
        for name in _arm_names():
            m, step, free, bins, half = arm_parameters(name)
            _, tau, skip, lo = arm_run(x, m, step, free, rows, bins, half)
            tau = np.where(skip, lo, tau)
            base = np.maximum(np.float32(0.5) * x - np.float32(0.5) * tau[:, None], 0).astype(f32)
            lev = (base * base).astype(np.float64)
            off = int((np.abs(lev - p64) > allowance).sum())
            d = np.rint(255 * lev / lev.max(-1, keepdims=True))
            d64 = np.rint(255 * p64 / p64.max(-1, keepdims=True))
            print(f"{kname:9s} {name:13s} levels off ENTMAX_VALUES {off:3d} of {lev.size}; digits differing {int((d != d64).sum())} "
                  f"(more than one off {int((np.abs(d - d64) > 1).sum())}); mask bits differing "
                  f"{int(((d != 0) != (d64 != 0)).sum())}; worst level error {np.abs(lev - p64).max():.2e}", flush=True)


def lane_cols(N, t):
    """lane t's columns of a class of N, in its values' order v: 8 (v >> 1) + 2 t + (v & 1)"""
    v = np.arange(N // 4)
    return 8 * (v >> 1) + 2 * t + (v & 1)


def padded(z, N):
    """the rows of z widened to the class's N columns, the columns past the width the pad"""
    out = np.full((len(z), N), PAD, np.float32)
    out[:, :z.shape[1]] = z
    return out


def candidate_tau_alpha(c, alpha):
    """the exact threshold of the candidates c [tokens, K] at alpha 1.5 (`candidate_tau`) or 2: s_j in the candidates'
    support when 1 + n_j s_j - P_j > 0, the threshold (P_k - 1) / k"""
    if alpha == 1.5:
        return candidate_tau(c)
    s = -np.sort(-c, -1)
    P = np.cumsum(s, -1, dtype=f32)
    n = np.arange(1, c.shape[1] + 1, dtype=f32)
    inside = 1 + n * s - P > 0
    k = inside.sum(-1).astype(f32)
    Pk = np.where(inside, s, 0).sum(-1, dtype=f32)
    return ((Pk - 1) / k).astype(f32)


def producer_entmax(z, N, alpha, stop=True):
    """THE LIBRARY'S ENTMAX on the rows z: padded to N, shifted by the max, the start the threshold of each lane's 4 bins'
    maxima (V / 4 consecutive values a bin), then the jump's passes by parity (the least member on even passes, the
    greatest non-member on odd), the closed form a pass's next bound at alpha 2, the stop |4 f| <= 1e-4 (alpha 1.5) or
    |f| <= 1e-6 n (alpha 2) where `stop`; returns the shifted rows, the pass each settled at (0: the cap), the threshold"""
    zp = padded(z, N)
    x = (zp - zp.max(-1, keepdims=True)).astype(f32)
    rows, V = len(x), N // 4
    bins = [x[:, lane_cols(N, t)].reshape(rows, 4, V // 4).max(-1) for t in range(4)]
    lo = candidate_tau_alpha(np.concatenate(bins, -1), alpha)
    first = np.zeros(rows, int)
    tau = np.zeros(rows, f32)

    for step in range(CAP):
        m = x > lo[:, None]
        n = m.sum(-1).astype(f32)
        P = np.where(m, x, 0).sum(-1, dtype=f32)
        least = np.where(m, x, 0).min(-1)
        great = np.where(m, f32(-3e38), x).max(-1)
        if alpha == 1.5:
            Q = np.where(m, x * x, 0).sum(-1, dtype=f32)
            t = ((P - np.sqrt(np.maximum(P * P - n * (Q - 4), 0))) / n).astype(f32)
            F = (Q - 2 * P * lo + n * lo * lo - 4).astype(f32)
            newton = (lo + F / (2 * (P - n * lo))).astype(f32)
            real = P * P - n * (Q - 4) >= 0
            nxt = np.where(F >= 0, np.where(real, t, newton), np.maximum(newton, t))
            settle = np.abs(F) <= 1e-4
        else:
            t = ((P - 1) / n).astype(f32)
            F = (P - n * lo - 1).astype(f32)
            nxt = t
            settle = np.abs(F) <= f32(1e-6) * n
        left = F >= 0
        ok = (left & (t <= least)) if step % 2 == 0 else (~left & (great <= t))
        if stop:
            ok = ok | settle
        newly = (first == 0) & ok
        tau = np.where(first == 0, t, tau)
        first = np.where(newly, step + 1, first)
        lo = np.where(first == 0, nxt, lo).astype(f32)
        if (first > 0).all():
            break
    return x, first, tau


def producer_softmax(z, N):
    """THE LIBRARY'S SOFTMAX on the rows z: padded to N, e = 2^(x log2 e - max log2 e), the scale 1 / sum e; returns e and
    the scale"""
    zp = padded(z, N)
    mk = (zp.max(-1, keepdims=True) * LOG2E).astype(f32)
    e = np.exp2((zp * LOG2E - mk).astype(f32)).astype(f32)
    return e, (f32(1) / e.sum(-1, dtype=f32)).astype(f32)


def producer_table(rows):
    """the producer's solve at every width and kind against the tree's fp64 oracle: levels, scales, digits, mask bits, the
    passes a block; on the tie, the tokens that reach the cap with the stop removed"""
    import torch

    from fsla.routing.entmax.reference import entmax as ref_entmax
    from tests.oracle.tolerances import ENTMAX_VALUES

    out = {}
    for name, alpha in (("bins16jump", 1.5), ("entmax2jump", 2.0), ("softmax", None)):
        for width, N in ((256, 256), (64, 64), (13, 16)):
            for kind, kname in enumerate(KINDS):
                if alpha is None and kname == "tie":
                    continue
                z = gen(kind, rows, width, alpha or 1.5)
                z64 = torch.from_numpy(z.astype(np.float64))
                if alpha is None:
                    p64 = torch.softmax(z64, -1).numpy()
                    e, scale = producer_softmax(z, N)
                    lev = (e[:, :width] * scale[:, None]).astype(np.float64)
                    first = np.zeros(rows, int)
                else:
                    p64 = ref_entmax(z64, alpha, dim=-1).numpy()
                    x, first, tau = producer_entmax(z, N, alpha)
                    x = x[:, :width]
                    if alpha == 1.5:
                        base = np.maximum(f32(0.5) * x - f32(0.5) * tau[:, None], 0).astype(f32)
                        lev = (base * base).astype(np.float64)
                        scale = (f32(0.25) * tau * tau).astype(f32)
                    else:
                        lev = np.maximum(x - tau[:, None], 0).astype(np.float64)
                        scale = -tau
                allowance = np.min([np.maximum(r * np.abs(p64), a) for r, a in ENTMAX_VALUES.clauses], axis=0)
                top64 = p64.max(-1)
                off = int((np.abs(lev - p64) > allowance).sum())
                scales_off = int((np.abs(scale - top64) > np.min([np.maximum(r * top64, a) for r, a in ENTMAX_VALUES.clauses], axis=0)).sum())
                d = np.rint(255 * lev / lev.max(-1, keepdims=True))
                d64 = np.rint(255 * p64 / top64[:, None])
                block = first.reshape(-1, 16).max(-1).reshape(-1, 4).max(-1)
                r = dict(off=off, scales_off=scales_off, digits=int((d != d64).sum()), far=int((np.abs(d - d64) > 1).sum()),
                         mask=int(((d != 0) != (d64 != 0)).sum()), capped=int((first == 0).sum()) if alpha else 0,
                         row=float(first.mean()), warp=float(first.reshape(-1, 16).max(-1).mean()), block=float(block.mean()))
                if alpha and kname == "tie":
                    _, nostop, _ = producer_entmax(z, N, alpha, stop=False)
                    r["capped_without_the_stop"] = int((nostop == 0).sum())
                out[f"{name},{width},{kname}"] = r
                print(f"{name:11s} {width:3d} {kname:9s} levels off {off} scales off {scales_off} digits {r['digits']} "
                      f"(>1 off {r['far']}) mask {r['mask']} capped {r['capped']} passes row {r['row']:.3f} warp {r['warp']:.3f} "
                      f"block {r['block']:.3f}" + (f" capped without the stop {r['capped_without_the_stop']}"
                                                   if "capped_without_the_stop" in r else ""), flush=True)
    with open(f"desk_producer_{rows}.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    table = {"passes": passes_table, "accuracy": accuracy_table, "producer": producer_table}[sys.argv[1]]
    table(int(sys.argv[2]) if len(sys.argv) > 2 else 16896)
