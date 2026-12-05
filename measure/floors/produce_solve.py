# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE PRODUCER'S SOLVE ON THE HOST (csrc/fsla/src/produce/solve.cuh's `entmax`, docs/specs/kernels/producer.md#owed):
the jump method in numpy, vectorized over every row of a level job, so each row's SETTLED PASS is the kernel's `first`
(0 where the cap ended it), and each warp's PASSES are its slowest row's (a warp loops until all its rows settle,
`__all_sync`; a capped row holds it the cap's 16).

THE METHOD, as the kernel runs it, in fp32 in the kernel's order: a row's values a lane at the kernel's columns
(`column(v, t)`, a pad past the level's width); THE START, each lane's four bins' maxima sorted, the row's max, the
shift, the quad's merge (its shuffle network, run as written) and the candidates' threshold (their prefix test, the
lanes' scans, the closed form); THE PASSES, the sums past the bound on the side the pass's parity names (two chains a
lane by the value's parity, then the quad's sum), the jump and the side's test, the stop. A fused multiply-add is one
rounding (its product exact in fp64); the approximate division and square root (`__fdividef`, `sqrt.approx`) are the
correctly rounded ones, so a row whose test sits within an ulp of its edge can settle a pass from the kernel's -- the
device's check counts them (tests/unit/test_produce_solve_device.py).

THE ROWS of a job run as the kernel holds them: a warpgroup a 64-token row tile, its warp `w` the tile's tokens `16 w`
to `16 w + 15`, math warpgroup 0 the first tile of a CTA's 128 tokens and math warpgroup 1 the second; a token past the
call's end in a live warpgroup solves the zero logits its copies' fill gives, a warpgroup holding none solves nothing.

THE LOGITS on a layer cell (`job_passes`) are its layer's (measure/cells/layer.py): `route_W` exactly as the layer draws
it (the cell's seed, the first parameter its construction draws, cast to bf16, times its gain), and the hidden states by
the cell's law (fsla_devtools' `realize`: standard normals rounded to bf16) from the host's generator at the cell's seed
+ 500, whose values the device's generator does not share (the law, so every row's distribution, is the same; the
device's check compares the two draws' passes). Each logit is the bf16 operands' products summed exactly and rounded
once to fp32, the same bits on every machine.

`produce_solve.py --cell CELL.json --out PASSES.json` writes a cell's passes: the floor's graph runs it on the
producer's floor cell (measure/floors/BUILD.bazel's `produce_passes`), whose output produce_work.py reads in the floor's
action, an interpreter without numpy."""
from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

#: FIXED by solve.cuh (held by tests/unit/test_produce_solve.py): the passes a row is given, a lane's bins, the stops, a
#: pad's logit
CAP = 16
BINS = 4
SETTLE15 = np.float32(1e-4)
SETTLE2 = np.float32(1e-6)
PAD = np.float32(-1.0e15)
#: FIXED by produce.cuh: a math warpgroup's tokens (a row tile), a warp's, a CTA's token tile
GROUP_TOKENS = 64
WARP_TOKENS = 16
TILE_TOKENS = 128

_F = np.float32


def _fma(a, b, c):
    """`fmaf(a, b, c)`: the product exact in fp64, one rounding to fp32 (a tie twice rounded is the one way it differs)."""
    return (np.asarray(a, np.float64) * np.asarray(b, np.float64) + np.asarray(c, np.float64)).astype(_F)


def _div(a, b):
    return (np.asarray(a, _F) / np.asarray(b, _F)).astype(_F)


def _closed_form(n, P, Q):
    """Entmax 1.5's piece's closed form, the smaller root of `n tau^2 - 2 P tau + Q - 4` (solve.cuh's `closed_form`)."""
    disc = _fma(P, P, -(n * (Q - _F(4.0))))
    return _div(P - np.sqrt(np.maximum(disc, _F(0.0))), n)


def lanes(width: int) -> np.ndarray:
    """`[4, V]`: lane `t`'s value `v`'s column at the width class `4 V` (solve.cuh's `column`)."""
    V = width // 4
    v, t = np.arange(V)[None, :], np.arange(4)[:, None]
    return 8 * (v >> 1) + 2 * t + (v & 1)


def _clean(A: np.ndarray) -> np.ndarray:
    """A bitonic run's half-cleaners, the larger to the lower index (solve.cuh's `clean`), on the last axis."""
    A = A.copy()
    M, j = A.shape[-1], A.shape[-1] // 2
    while j > 0:
        for i in range(M):
            if (i ^ j) > i:
                hi, lo = np.maximum(A[..., i], A[..., i ^ j]), np.minimum(A[..., i], A[..., i ^ j])
                A[..., i], A[..., i ^ j] = hi, lo
        j >>= 1
    return A


def quad_merge(A: np.ndarray) -> np.ndarray:
    """`[R, 4, M]`, each lane's run descending, to one descending order, lane `t` its positions `t M` on: solve.cuh's
    `quad_merge`, its shuffles and keeps as written."""
    t = np.arange(4)

    def keep(hi: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.where(hi[None, :, None], np.maximum(a, b), np.minimum(a, b))

    A = keep((t & 1) == 0, A, A[:, t ^ 1, ::-1])
    A = _clean(A)
    A = keep(t < 2, A, A[:, t ^ 3, ::-1])
    A = keep((t & 1) == 0, A, A[:, t ^ 1, :])
    return _clean(A)


def _quad_sum(x: np.ndarray) -> np.ndarray:
    """`[R, 4]` to `[R]`: the xor shuffles' sum over distances 1 then 2, every lane's `(x0 + x1) + (x2 + x3)`."""
    return (x[:, 0] + x[:, 1]) + (x[:, 2] + x[:, 3])


def _start(s: np.ndarray, sq: bool) -> np.ndarray:
    """THE CANDIDATES' EXACT THRESHOLD from the quad's shifted descending order `s` `[R, 4, M]` (solve.cuh's
    `candidate_tau`)."""
    R, _, M = s.shape
    P, Q = np.empty_like(s), np.empty_like(s)
    P[..., 0] = s[..., 0]
    Q[..., 0] = s[..., 0] * s[..., 0] if sq else 0.0
    for i in range(1, M):
        P[..., i] = P[..., i - 1] + s[..., i]
        Q[..., i] = _fma(s[..., i], s[..., i], Q[..., i - 1]) if sq else 0.0
    t = np.arange(4)

    def before(total):
        up1 = np.where(t >= 1, total[:, (t - 1) % 4], _F(0.0))
        inclusive = total + up1
        up2 = np.where(t >= 2, inclusive[:, (t - 2) % 4], _F(0.0))
        return (inclusive + up2) - total

    before_p = before(P[..., M - 1])
    before_q = before(Q[..., M - 1]) if sq else None
    n = np.zeros((R, 4), _F)
    Pk = np.zeros((R, 4), _F)
    Qk = np.zeros((R, 4), _F)
    base = (t * M + 1).astype(_F)[None, :]
    for i in range(M):
        x = s[..., i]
        Pj, nj = P[..., i] + before_p, base + _F(i)
        if sq:
            inside = _fma(x, _fma(nj, x, _F(-2.0) * Pj), Q[..., i] + before_q) < _F(4.0)
        else:
            inside = _fma(nj, x, _F(1.0) - Pj) > _F(0.0)
        n = np.where(inside, n + _F(1.0), n)
        Pk = np.where(inside, Pk + x, Pk)
        if sq:
            Qk = np.where(inside, _fma(x, x, Qk), Qk)
    n, Pk, Qk = _quad_sum(n), _quad_sum(Pk), _quad_sum(Qk)
    return _closed_form(n, Pk, Qk) if sq else _div(Pk - _F(1.0), n)


def _sums(X: np.ndarray, lo: np.ndarray, left: bool, sq: bool):
    """THE JUMP'S PASS (solve.cuh's `jump_sums`) on `X` `[V, R, 4]` (a value's lanes, row-major in the value): the
    count, sum and squares past `lo`, the least member (from the max, 0) or the greatest non-member, two chains a lane
    by the value's parity, then the quad's sum."""
    V, R, _ = X.shape
    n = np.zeros((2, R, 4), _F)
    P = np.zeros((2, R, 4), _F)
    Q = np.zeros((2, R, 4), _F)
    edge = np.zeros((2, R, 4), _F) if left else np.full((2, R, 4), _F(-3.0e38))
    bound = lo[:, None]
    for v in range(V):
        c, x = v & 1, X[v]
        inside = x > bound
        n[c] += inside
        P[c] = np.where(inside, P[c] + x, P[c])
        if sq:
            Q[c] = np.where(inside, _fma(x, x, Q[c]), Q[c])
        if left:
            edge[c] = np.where(inside, np.minimum(edge[c], x), edge[c])
        else:
            edge[c] = np.where(inside, edge[c], np.maximum(edge[c], x))
    nn, PP, QQ = _quad_sum(n[0] + n[1]), _quad_sum(P[0] + P[1]), _quad_sum(Q[0] + Q[1])
    lane_edge = np.minimum(edge[0], edge[1]) if left else np.maximum(edge[0], edge[1])
    return nn, PP, QQ, (lane_edge.min(axis=1) if left else lane_edge.max(axis=1))


def settle(logits: np.ndarray, width: int, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Each row's SETTLED PASS (1 to `CAP`, 0 where the cap ended it: the kernel's `first`) and its threshold `tau`
    (over the row's max), for `logits` `[R, width]` fp32 at entmax `alpha` (1.5 or 2), the job's width class the next
    power of two from 16."""
    if alpha not in (1.5, 2.0):
        raise ValueError(f"produce_solve: entmax {alpha}: the solve is entmax 1.5 or 2")
    sq = alpha == 1.5
    klass = max(16, 1 << (int(width) - 1).bit_length())
    R, V = logits.shape[0], klass // 4
    columns = lanes(klass)
    padded = np.full((R, klass), PAD, _F)
    padded[:, :width] = logits
    #: `[V, R, 4]`: value v of lane t of each row
    X = np.ascontiguousarray(padded[:, columns].transpose(2, 0, 1))
    del padded
    #: THE START: each lane's bins' maxima, sorted; the row's max; the shift; the quad's merge; the candidates' threshold
    span = V // BINS
    bins = X.reshape(BINS, span, R, 4).max(axis=1).transpose(1, 2, 0)
    bins = -np.sort(-bins, axis=2)
    m = bins[:, :, 0].max(axis=1)
    X -= m[None, :, None]
    s = quad_merge(bins) - m[:, None, None]
    lo = _start(s, sq)

    first = np.zeros(R, np.int32)
    tau = np.zeros(R, _F)
    live = np.arange(R)
    for step in range(CAP):
        left = step % 2 == 0
        b = lo[live]
        nn, PP, QQ, edge = _sums(X[:, live], b, left, sq)
        if sq:
            closed = _closed_form(nn, PP, QQ)
            F = _fma(nn * b, b, _fma(-(_F(2.0) * PP), b, QQ)) - _F(4.0)
            newton = b + _div(F, _F(2.0) * _fma(-nn, b, PP))
            real = _fma(PP, PP, -(nn * (QQ - _F(4.0)))) >= _F(0.0)
            following = np.where(F >= 0, np.where(real, closed, newton), np.maximum(newton, closed))
            stop = np.abs(F) <= SETTLE15
        else:
            closed = _div(PP - _F(1.0), nn)
            F = _fma(-nn, b, PP) - _F(1.0)
            following = closed
            stop = np.abs(F) <= SETTLE2 * nn
        on_left = F >= 0
        ok = ((on_left & (closed <= edge)) if left else (~on_left & (edge <= closed))) | stop
        tau[live] = closed
        first[live[ok]] = step + 1
        lo[live] = np.where(ok, b, following)
        live = live[~ok]
        if live.size == 0:
            break
    return first, tau


def warp_passes(first: np.ndarray) -> np.ndarray:
    """Each warp's passes, `first` `[..., 16 k]` its rows a warp's 16 consecutive tokens: its slowest row's, the cap
    where a row is capped."""
    trips = np.where(first == 0, CAP, first)
    return trips.reshape(*trips.shape[:-1], -1, WARP_TOKENS).max(axis=-1)


# ---- a layer cell's logits and its jobs' passes ------------------------------------------------------------------------


def _bf16(values: np.ndarray) -> np.ndarray:
    """fp32 values rounded to bf16 (to nearest, ties to even), as fp32."""
    bits = np.asarray(values, _F).view(np.uint32)
    return ((bits + np.uint32(0x7FFF) + ((bits >> 16) & np.uint32(1))) & np.uint32(0xFFFF0000)).view(_F)


def _draws(cell: dict):
    """The cell's `route_W` `[H_w, columns, hidden]` (the layer's own draw) and hidden states `[B, T, hidden]` (the
    cell's law on the host's generator), bf16 values as fp32."""
    import produce_work
    import torch

    plan = produce_work.layout(cell)
    torch.manual_seed(int(cell["seed"]))
    W = torch.empty(plan["H_w"], plan["columns"] + 1, plan["hidden"])
    torch.nn.init.kaiming_uniform_(W.view(-1, plan["hidden"]), a=5 ** 0.5)
    W = W.to(torch.bfloat16)
    if float(cell.get("gain", 1.0)) != 1.0:
        W = W.mul_(float(cell["gain"]))
    x = np.random.default_rng(int(cell["seed"]) + 500).standard_normal((plan["B"], plan["tokens"], plan["hidden"]), _F)
    return plan, W.float().numpy(), _bf16(x)


def _fixed(a: np.ndarray, bits: int) -> list[tuple[np.ndarray, float]]:
    """`a` as two integer-valued fp64 parts and their quanta, `a = sum(part * quantum)`: the first's quantum the finest
    whose values stay under 2^bits, the second the first's remainder at the next `bits` (a value under its quantum
    rounded to it)."""
    reach = int(np.ceil(np.log2(max(float(np.abs(a).max()), 2.0 ** -126)))) + 1
    parts, rest = [], a.astype(np.float64)
    for k in (bits - reach, 2 * bits - reach):
        part = np.round(rest * 2.0 ** k)
        parts.append((part, 2.0 ** -k))
        rest = rest - part * 2.0 ** -k
    return parts


def _bits(hidden: int) -> int:
    """A fixed-point part's bits: two parts' products, summed over `hidden`, stay under 2^53."""
    return (52 - int(np.ceil(np.log2(hidden)))) // 2


def _products(xs: list, W: np.ndarray) -> np.ndarray:
    """`x @ W.T` rounded once to fp32 from `x`'s fixed-point parts `xs`, the same bits on every machine: each part's
    product is an exact integer in fp64 whatever its sums' order, and the four are added from the finest."""
    ws = _fixed(W, _bits(W.shape[-1]))
    terms = sorted(((xp, wp, qx * qw) for xp, qx in xs for wp, qw in ws), key=lambda t: t[2])
    total = np.zeros((xs[0][0].shape[0], W.shape[0]))
    for xp, wp, quantum in terms:
        total += (xp @ wp.T) * quantum
    return total.astype(_F)


@lru_cache(maxsize=4)
def _job_passes(key: str) -> tuple:
    cell = json.loads(key)
    plan, W, x = _draws(cell)
    B, T, H_w = plan["B"], plan["tokens"], plan["H_w"]
    tiles = -(-T // GROUP_TOKENS)
    xs = _fixed(x.reshape(B * T, -1), _bits(plan["hidden"]))
    kinds = list(plan["write"]) + [a for head in plan["heads"] for a in head if a[0] != "tied"]
    out = []
    level_jobs = (j for j in plan["jobs"] if j[0] != "value")
    for index, ((kind, alpha), (_, level, column, klass)) in enumerate(zip(kinds, level_jobs)):
        if kind != "entmax":
            continue
        width = plan["widths"][level]
        #: the rows of the live row tiles (sequence, head, token), a tile's tokens past T the zero logits its copies'
        #: fill gives
        logits = np.zeros((B, H_w, tiles * GROUP_TOKENS, width), _F)
        for w in range(H_w):
            logits[:, w, :T] = _products(xs, W[w, column:column + width]).reshape(B, T, width)
        first, _ = settle(logits.reshape(-1, width), width, alpha)
        warps = warp_passes(first.reshape(B, H_w, tiles, GROUP_TOKENS))
        #: a CTA's first row tile is math warpgroup 0's, its second math warpgroup 1's
        roles = [np.bincount(warps[:, :, role::2].ravel(), minlength=CAP + 1)[1:].tolist() for role in (0, 1)]
        out.append({"job": index, "alpha": alpha, "class": klass,
                    "rows": np.bincount(first, minlength=CAP + 1).tolist(), "warps": roles})
    return tuple(out)


def job_passes(cell: dict) -> list[dict]:
    """A layer cell's entmax jobs' passes from its logits by the host's draw: each `{"job": its index among the level jobs (the
    plan's order), "alpha", "class": its width class, "rows": its rows by settled pass (`[0]` capped, `[p]` settled at pass p),
    "warps": [math 0's, math 1's] warps by passes (`[p - 1]` the warps of p passes)}`."""
    return [dict(job) for job in _job_passes(json.dumps(cell, sort_keys=True))]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cell", type=Path, required=True,
                    help="a layer cell's facts, JSON (`//measure/floors:produce_cell`'s `produce.cell.json`)")
    ap.add_argument("--out", type=Path, required=True, help="the passes, JSON: the cell and its entmax jobs' passes")
    a = ap.parse_args()
    cell = json.loads(a.cell.read_text())
    a.out.write_text(json.dumps({"cell": cell, "jobs": job_passes(cell)}, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
