"""THE OP ON ONE SEGMENT, AND THE LAYER'S SEGMENTS.

`fsla.prefill` runs the prefill call over the segment it is handed, building its own descriptor and workspace, and
continues the state it is handed; the layer cuts a call into the head blocks and token steps of its segment policy's
plan, so its projections are bounded with the op. Graded here: the op against the fp64 oracle per slot, and a segmented
call against the whole call, over token steps (short first segments among them), head blocks of whole sequences and of a
range of one sequence's heads, stateless and on views of the caller's state, and the refusal of a plan no split can serve
(docs/specs/interface/op.md section 4.2).

A SEGMENTED CALL AGAINST THE WHOLE CALL IS A CONSISTENCY CHECK, not a measurement of the stored state's error: the two agree
to `2^-20` of the largest output (fp32 ULPs of a different summation order) plus the store's rounding of each state the
segmented call stores between its segments and the whole call does not, read through the readers' leaf weights where a
readout is compared, and each readout's one rounding to bf16 (docs/specs/interface/op.md#bf16-output). The store's
rounding is the declared store (`tests.oracle.fixtures.state_quantum`, twice an s24 quantum a store, `entry_rounding`
read through the readers); its error against the fp64 recurrence is measured by the oracle tier
(`tests/oracle/test_prefill_vs_oracle.py`: the handed-back state under PREFILL_STATE, the chained call's readout under
PREFILL_READOUT, the worst error a rule allows recorded with `--oracle-margins`). A split sits on a window boundary: a
boundary inside a window moves its pairs from the intra to the carry, a different arithmetic. """
from __future__ import annotations

import dataclasses

import pytest
import torch

import fsla
from fsla.ops.naive import naive_fsla
from fsla.ops.window import window_of
from fsla.routing.quant import ScaledBlock, tile_major
from tests.oracle.fixtures import assert_slots_close, entry_rounding, prefill_readout_cell, state_quantum
from tests.oracle.tolerances import PREFILL_READOUT

pytestmark = [pytest.mark.cuda,
              pytest.mark.skipif(not torch.cuda.is_available(), reason="the prefill kernels are CUDA")]

WIDTHS = (256, 256)


def _routing() -> fsla.Routing:
    return fsla.Routing(topology=tuple(WIDTHS[:2]), write=(fsla.entmax(1.5), fsla.softmax()),
                        read=((fsla.softmax(), fsla.entmax(1.5)),))


def _layer(hidden: int = 64, heads: int = 2, **kwargs) -> fsla.FSLA:
    torch.manual_seed(0)
    return fsla.FSLA(_routing(), hidden_size=hidden, num_heads=heads, d_v=64, **kwargs)


def _bundles(tokens: int, heads: int = 2):
    layer = _layer(heads=heads).cuda().eval()
    with torch.no_grad():
        #: the shipped producer (the fused kernel): the torch composition's solve is not a kernel every line builds
        routes, _values, masks, _density = layer._produce(torch.randn(1, tokens, 64, device="cuda"))
        values = torch.randn(1, tokens, heads, 64, device="cuda").bfloat16()
    return routes, values, masks


def _cut_masks(masks, span: slice):
    """One stretch of a call's masks: the token-packed words of the stretch, whole 32-token words (a window is); an
    absent (dense) entry stays absent."""
    first, last = span.start // 32, -(-span.stop // 32)
    cut = lambda m: None if m is None else m[:, :, first:last].contiguous()  # noqa: E731
    return fsla.Masks(masks.consumer, tuple(tuple(cut(m) for m in head) for head in masks.read),
                      tuple(cut(m) for m in masks.write))


def _cut_block(block: ScaledBlock, span: slice) -> ScaledBlock:
    """One stretch of tokens of a level-side: its rows re-tiled from the stretch, its scales sliced."""
    return ScaledBlock(data=tile_major(block.rows()[:, span]), scale=block.scale[:, :, span].contiguous(), form=block.form,
                       width=block.width)


def _cut(routes, span: slice):
    """One stretch of tokens of a bundle: every level-side's."""
    return dataclasses.replace(routes, read=tuple(_cut_block(b, span) for b in routes.read),
                               write=tuple(_cut_block(b, span) for b in routes.write))


@pytest.mark.requires_kernel("produce", "carry_plan", "carry", "intra", "readout")
def test_the_op_matches_the_fp64_oracle_per_slot():
    routes, values, masks = _bundles(2 * window_of())
    with torch.no_grad():
        y, state = fsla.prefill(routes, values, masks, fsla.density_of_masks(routes, masks))
    assert state is None and tuple(y.shape) == (1, 2 * window_of(), 2, 64)
    _, write = routes.dequantized()
    ref = naive_fsla(
        values.double(),
        tuple(r.double() for r in routes.dequantized()[0]),
        tuple(w.double() for w in write),
        routes.topology,
        None,
    )[0]
    assert_slots_close(y.double(), ref, rule=PREFILL_READOUT, what="prefill readout",
                       cell=prefill_readout_cell(routes, values, ref))


#: a call of four windows cut at these windows: a short first segment of one window, then the rest; three windows then
#: one; two short segments then the rest
_SPLITS = [(1,), (3,), (1, 2)]


@pytest.mark.requires_kernel("produce", "carry_plan", "carry", "intra", "readout")
@pytest.mark.parametrize("splits", _SPLITS, ids=lambda splits: "-".join(map(str, splits)))
def test_segments_carried_through_a_state_are_the_whole_call(splits):
    """The window grid is global, so a segment boundary on a window boundary moves no pair: segments through one state are
    the whole call to fp32 ULPs, the store's rounding of each state handed between them, read by every later segment
    through its readers' leaf weights (`entry_rounding`), and each readout's one rounding to bf16."""
    W = window_of()
    routes, values, masks = _bundles(4 * W)
    bounds = [0, *(k * W for k in splits), 4 * W]
    with torch.no_grad():
        whole, _ = fsla.prefill(routes, values, masks, fsla.density_of_masks(routes, masks))
        state = fsla.dense_state(routes.topology, batch=routes.batch, write_heads=routes.write_heads, d_v=values.shape[-1],
                                 device=routes.device)
        parts, stored = [], []
        for start, stop in zip(bounds, bounds[1:]):
            span = slice(start, stop)
            cut_routes, cut_values, cut_masks = _cut(routes, span), values[:, span], _cut_masks(masks, span)
            y, state = fsla.prefill(
                cut_routes, cut_values, cut_masks, fsla.density_of_masks(cut_routes, cut_masks), state=state
            )
            parts.append(y)
            stored.append(state.materialize())
    #: each later segment reads every store before it: the stores' roundings add, the state being a sum
    upstream = torch.cat([torch.zeros_like(parts[0], dtype=torch.float64)] + [
        sum(entry_rounding(_cut(routes, slice(start, stop)), entry) for entry in stored[:i])
        for i, (start, stop) in enumerate(zip(bounds[1:], bounds[2:]), start=1)], dim=1)
    rounding = prefill_readout_cell(routes, values, whole.double(), upstream=upstream).upstream_atol
    err = (torch.cat(parts, dim=1).double() - whole.double()).abs()
    #: each readout is rounded once to bf16 (half its unit in the last place, 2^-8 of it), the two calls' apart by both
    allowed = float(whole.abs().max()) * 2 ** -20 + rounding + 2 ** -7 * whole.double().abs()
    assert bool((err <= allowed).all()), (f"{int((err > allowed).sum())} slots off the whole call; the worst is "
                                          f"{float((err - allowed).max()):.4g} past its allowance")


def store_rounding(states) -> torch.Tensor:
    """The declared store's rounding of each of ``states`` (twice its s24 quantum a leaf-channel, `state_quantum`), summed:
    what states stored at those points move a later state by, the state being a sum."""
    return sum(2.0 * state_quantum(s) for s in states)


#: the policies a call of 2 sequences of 4 heads is cut by: token steps, whole sequences a block, a range of one sequence's
#: heads a block, and both axes at once
_POLICIES = [
    lambda w: fsla.max_tokens(2 * w),
    lambda w: fsla.SegmentPolicy(max_heads=4),
    lambda w: fsla.SegmentPolicy(max_heads=3),
    lambda w: fsla.SegmentPolicy(max_tokens=w, max_heads=1),
]


@pytest.mark.requires_kernel("produce", "carry_plan", "carry", "intra", "readout")
@pytest.mark.parametrize("policy", _POLICIES)
def test_a_segmented_layer_matches_the_whole_call(policy):
    layer = _layer(heads=4, segments=None).cuda().eval()
    x = torch.randn(2, 4 * window_of(), 64, device="cuda")
    with torch.no_grad():
        whole, whole_cont = layer(x)
    assert whole_cont.state is None
    layer.segments = policy(window_of())
    with torch.no_grad():
        segmented, cont = layer(x)
    assert cont.state is None, "a stateless call hands no state back, however it is cut"
    #: the op's readouts agree to fp32 ULPs; the layer's output passes a bf16 projection, one ULP of it
    torch.testing.assert_close(segmented, whole, rtol=2 ** -7, atol=float(whole.abs().max()) * 2 ** -7)


@pytest.mark.requires_kernel("produce", "carry_plan", "carry", "intra", "readout")
@pytest.mark.parametrize("policy", _POLICIES)
def test_a_stateful_segmented_call_leaves_the_whole_calls_state(policy):
    """Head blocks run on views of the caller's state, bound to the whole call first, so the segmented call's state is the
    whole call's; a continuation after it, on the whole state, is the whole call's continuation."""
    layer = _layer(heads=4, segments=None).cuda().eval()
    x, more = torch.randn(2, 4 * window_of(), 64, device="cuda"), torch.randn(2, window_of(), 64, device="cuda")
    with torch.no_grad():
        _, whole = layer(x, continuation=fsla.LayerContinuation(state=layer.new_state(2, "cuda")))
        y_whole, whole = layer(more, continuation=whole)
        layer.segments = policy(window_of())
        plan = layer._segment_plan(x)
        _, segmented = layer(x, continuation=fsla.LayerContinuation(state=layer.new_state(2, "cuda")))
        layer.segments = None
        y_segmented, segmented = layer(more, continuation=segmented)
        #: the states the segmented call stores between its token steps, as the whole call over each step's prefix stores them
        steps = [layer(x[:, :k * plan.tokens], continuation=fsla.LayerContinuation(state=layer.new_state(2, "cuda")))[1]
                 for k in range(1, plan.steps)]
    a, b = whole.state.materialize(), segmented.state.materialize()
    #: the intermediate stores, and the two calls' last stores of sums those moved
    rounding = store_rounding([step.state.materialize() for step in steps]) + (2 * store_rounding([a]) if steps else 0.0)
    allowed = float(a.abs().max()) * 2 ** -20 + rounding
    assert bool(((b.double() - a.double()).abs() <= allowed).all()), "the segmented call's state is off the whole call's"
    torch.testing.assert_close(y_segmented, y_whole, rtol=2 ** -7, atol=float(y_whole.abs().max()) * 2 ** -7)


@pytest.mark.requires_kernel("produce", "carry_plan", "carry", "intra", "readout")
def test_the_memory_handle_cuts_a_call_whose_one_window_of_every_head_does_not_fit_by_heads():
    from fsla.segmentation import step_bytes

    layer = _layer(heads=4, segments=None).cuda().eval()
    x = torch.randn(2, 2 * window_of(), 64, device="cuda")
    context = layer._segment_context(x)
    head = sum(step_bytes(dataclasses.replace(context, batch=1, write_heads=1, query_heads=1), window_of()))
    layer.segments = fsla.max_memory(3 * head)
    plan = layer._segment_plan(x)
    assert (plan.tokens, plan.block_sequences, plan.block_heads) == (window_of(), 1, 3) and len(plan.blocks()) == 4
    with torch.no_grad():
        segmented, _ = layer(x)
        layer.segments = None
        whole, _ = layer(x)
    torch.testing.assert_close(segmented, whole, rtol=2 ** -7, atol=float(whole.abs().max()) * 2 ** -7)


def test_a_maximum_below_one_window_is_refused_before_anything_runs_when_the_sequence_must_be_split():
    """A split sits on a window boundary, so a sequence longer than a maximum that is below one window has no plan: the planner
    refuses it, naming the window, before the producer or any kernel. A sequence no longer than the maximum is one step."""
    layer = _layer(segments=fsla.SegmentPolicy(max_tokens=window_of() - 1, max_heads=1)).cuda().eval()
    with torch.no_grad(), pytest.raises(RuntimeError, match=rf"the window is {window_of()} tokens"):
        layer(torch.randn(2, 3 * window_of(), 64, device="cuda"))
    assert layer._segment_plan(torch.empty(2, window_of() - 1, 64, device="cuda")).steps == 1
