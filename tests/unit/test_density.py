# Copyright 2026 Blake Bottum
# SPDX-License-Identifier: Apache-2.0
"""THE PREFILL'S DENSITY (docs/specs/interface/masks.md): the helpers that build it against a brute-force count in integers,
the call's refusals by their words, and that it changes no defined result. No device.

Symbols: ``B`` batch, ``T`` tokens, ``H`` query heads, ``H_w`` write heads, ``G = H / H_w`` read heads a write head, ``D``
levels, ``w`` a level's width; the density is a uint8 ``[1 + G, D]``, rows ``0 .. G - 1`` read head ``g`` and row ``G`` the
write side; a byte ``b`` is the share ``(b + 1) / 256``; with ``live`` a level's live (token, digit) pairs and ``total`` all of
them, ``b = clamp((2 * 256 * live + total) // (2 * total), 1, 256) - 1``.
"""
from __future__ import annotations

import pytest
import torch
from conftest import build_layer

import fsla
from fsla.ops.naive import naive_fsla
from fsla.routing.factors import RouteFactors
from fsla.routing.masks import PREFILL, Masks, density_of_masks, head_rows, masks_and_density, pack_tokens
from fsla.routing.types import OpaqueActivation, Topology, entmax, softmax, tied


def _topology(widths, read_heads=1):
    """Opaque levels: every (head, level) may make zeros, so every one has its mask."""
    return Topology.opaque(widths, read_heads)


def _mixed_topology():
    """Level 0 softmax read, entmax write; level 1 entmax read, softmax write; level 2 opaque: absent are read 0 and write
    1."""
    return Topology(widths=(4, 8, 4), write=(entmax(1.5), softmax(), OpaqueActivation()),
                    read=((softmax(), entmax(2.0), OpaqueActivation()),))


def _softmax_topology(widths):
    return Topology(widths=tuple(widths), write=(softmax(),) * len(widths), read=((softmax(),) * len(widths),))


def _levels(gen, B, T, H, widths, keep):
    """Nonnegative levels of shape ``[B, T, H, w]`` a level, each digit zero with probability ``1 - keep``."""
    out = []
    for w in widths:
        level = torch.rand(B, T, H, w, generator=gen) + 0.5
        out.append(level * (torch.rand(B, T, H, w, generator=gen) < keep))
    return out


def _bundle(widths, B, T, H, H_w, keep, seed=5, topology=None):
    gen = torch.Generator().manual_seed(seed)
    topology = _topology(widths, H // H_w) if topology is None else topology
    routes = RouteFactors.from_levels(topology, _levels(gen, B, T, H, widths, keep), _levels(gen, B, T, H_w, widths, keep))
    return routes, gen


def _byte(live, total):
    return min(max((2 * 256 * live + total) // (2 * total), 1), 256) - 1


def _dense_byte(routes, level):
    """The byte of a level with no mask: its LOGICAL width's digits live of its ALIGNED width's."""
    return _byte(routes.topology.widths[level], routes.aligned_topology.widths[level])


def _brute_density(routes):
    """The byte of each (head, level)'s live ``(token, digit)`` pairs, counted one entry at a time over its rows, in
    integers."""
    out = []
    for head in range(routes.group + 1):
        row = []
        for level in range(routes.topology.D):
            rows = head_rows(routes, head, level)
            total = rows.numel() // rows.shape[-1] * routes.aligned_topology.widths[level]  # the ALIGNED digits
            row.append(_byte(sum(1 for entry in rows.reshape(-1).tolist() if entry != 0), total))
        out.append(row)
    return torch.tensor(out, dtype=torch.uint8)


def _packed(live):
    """One level's PREFILL words of a bool ``[B, T, H_w, w]`` at its ALIGNED width (the data format,
    docs/specs/state/format.md#two-topologies): the digits past ``w`` zero words."""
    from fsla.routing.masks import aligned_words
    from fsla.routing.topology import padded_level_width

    return aligned_words(pack_tokens(live), padded_level_width(live.shape[-1]))


def _masks_of(routes, read_live, write_live):
    """PREFILL masks of one read head from one bool ``[B, T, H_w, w]`` a level and side, for a pattern the rows do not make."""
    return Masks(PREFILL, (tuple(_packed(live) for live in read_live),), tuple(_packed(live) for live in write_live))


def _one_of(total_tokens, live):
    """A bool ``[1, T, 1, 1]`` level of ``T = total_tokens`` pairs with the first ``live`` set."""
    bits = torch.zeros(1, total_tokens, 1, 1, dtype=torch.bool)
    bits[0, :live] = True
    return bits


CASES = [
    ((8,), 1, 1, 1, 1),
    ((4, 8), 2, 31, 2, 2),
    ((4, 4, 8), 1, 33, 3, 3),
    ((2, 4, 4, 8), 2, 70, 1, 1),
    ((8, 4), 1, 65, 4, 2),
]


@pytest.mark.parametrize(("widths", "B", "T", "H", "H_w"), CASES)
def test_the_helpers_equal_a_brute_force_count_and_the_masks_are_the_rows_nonzero(widths, B, T, H, H_w):
    routes, _ = _bundle(widths, B, T, H, H_w, keep=0.4)
    masks, density = masks_and_density(routes)
    want = _brute_density(routes)
    assert (
        density.dtype is torch.uint8
        and tuple(density.shape) == (H // H_w + 1, len(widths))
        and density.device == routes.device
    )
    torch.testing.assert_close(density, want, rtol=0, atol=0)
    torch.testing.assert_close(density_of_masks(routes, masks), want, rtol=0, atol=0)
    masks.check(routes)
    assert masks.consumer == PREFILL
    for row in range(masks.G + 1):
        for level in range(len(widths)):
            rows, words = head_rows(routes, row, level), masks.entry(row, level)
            for b, t, h, d in [
                (0, 0, 0, 0),
                (B - 1, T - 1, rows.shape[2] - 1, rows.shape[3] - 1),
                (0, T // 2, 0, rows.shape[3] // 2),
            ]:
                bit = (int(words[b, h, t // 32, d]) >> (t % 32)) & 1
                assert bit == int(rows[b, t, h, d] != 0), "a bit is 1 exactly where the row is not zero"


def test_a_level_all_live_is_exactly_255_and_a_level_all_dead_is_one_in_256_the_byte_0():
    routes, _ = _bundle((4, 8), 2, 45, 2, 2, keep=1.0)
    _, density = masks_and_density(routes)
    assert torch.equal(density, torch.tensor([[_dense_byte(routes, 0), _dense_byte(routes, 1)]] * 2, dtype=torch.uint8))
    dead, _ = _bundle((4, 8), 2, 45, 2, 2, keep=0.0)
    _, density = masks_and_density(dead)
    assert torch.equal(density, torch.zeros(2, 2, dtype=torch.uint8))
    #: bits past T are not tokens: a word set whole counts only the T tokens it holds
    whole = Masks(PREFILL, tuple(tuple(torch.full_like(m, -1) for m in head) for head in masks_and_density(routes)[0].read),
                  tuple(torch.zeros_like(m) for m in masks_and_density(routes)[0].write))
    dense = [_dense_byte(routes, 0), _dense_byte(routes, 1)]
    assert torch.equal(density_of_masks(routes, whole), torch.tensor([dense, [0, 0]], dtype=torch.uint8))


def test_a_half_rounds_up_and_just_below_a_half_rounds_down():
    """A width-1 level is aligned to 16 digits, so ``total`` is 16 a token. 32 tokens, live 5: total 512, 256 * 5 / 512 = 2.5,
    a half, to 3 256ths (round-half-even would give 2; ``2 * 256 * live`` is congruent to ``total`` modulo ``2 * total``),
    the byte 2. 13 tokens, live 2: 2.46, just below a half, to 2, the byte 1; 12 tokens, live 2: 2.67, to 3, the byte 2."""
    for tokens, live, want in ((32, 5, 2), (13, 2, 1), (12, 2, 2)):
        assert _byte(live, tokens * 16) == want
        routes, _ = _bundle((1,), 1, tokens, 1, 1, keep=1.0)
        bits = _one_of(tokens, live)
        masks = _masks_of(routes, [bits], [bits])
        assert torch.equal(density_of_masks(routes, masks), torch.full((2, 1), want, dtype=torch.uint8))
    assert (2 * 256 * 5) % (2 * 512) == 512


def test_the_density_of_masks_a_caller_has_is_the_set_bits_not_the_rows():
    """A bit of 1 over a zero row is allowed (it guarantees nothing) and counts: the density is of the masks."""
    routes, _ = _bundle((4,), 1, 40, 1, 1, keep=0.25)
    widened = Masks(
        PREFILL, ((torch.full_like(masks_and_density(routes)[0].read[0][0], -1),),), masks_and_density(routes)[0].write
    )
    assert int(density_of_masks(routes, widened)[0, 0]) == _dense_byte(routes, 0)
    assert int(masks_and_density(routes)[1][0, 0]) < 255


def test_the_density_of_masks_refuses_masks_that_do_not_fit_the_bundle():
    routes, _ = _bundle((4, 8), 1, 40, 1, 1, keep=0.5)
    masks, _ = masks_and_density(routes)
    short = Masks(PREFILL, ((masks.read[0][0][:, :, :1], *masks.read[0][1:]),), masks.write)
    with pytest.raises(ValueError, match=r"Masks.read\[0\]\[0\] \(prefill layout\)"):
        density_of_masks(routes, short)


# --------------------------------------------------------------- the call's refusals, by their words


def _call_operands(T=40):
    routes, gen = _bundle((4, 8), 1, T, 2, 2, keep=0.5)
    values = torch.randn(1, T, 2, 8, generator=gen)
    masks, density = masks_and_density(routes)
    return routes, values, masks, density


def test_a_missing_density_is_refused():
    routes, values, masks, _ = _call_operands()
    with pytest.raises(TypeError, match="density"):
        fsla.prefill(routes, values, masks)


@pytest.mark.parametrize(
    ("make", "error", "words"),
    [
        (lambda D: [[255] * D, [255] * D], TypeError, r"`density` is a uint8 torch.Tensor \[1 \+ G, D\], got list"),
        (lambda D: torch.ones(3, D, dtype=torch.uint8), ValueError, r"`density` is \[1 \+ G, D\]=\(2, 2\) .*got \(3, 2\)"),
        (lambda D: torch.ones(2, D + 1, dtype=torch.uint8), ValueError, r"`density` is \[1 \+ G, D\]=\(2, 2\) .*got \(2, 3\)"),
        (lambda D: torch.ones(D, dtype=torch.uint8), ValueError, r"`density` is \[1 \+ G, D\]=\(2, 2\) .*got \(2,\)"),
        (lambda D: torch.ones(2, D), ValueError, r"`density` is a uint8 tensor .*got torch.float32"),
        (lambda D: torch.ones(2, D, dtype=torch.float64), ValueError, r"`density` is a uint8 tensor .*got torch.float64"),
        (lambda D: torch.ones(2, D, dtype=torch.int32), ValueError, r"`density` is a uint8 tensor .*got torch.int32"),
        (lambda D: torch.ones(2, D, dtype=torch.int64), ValueError, r"`density` is a uint8 tensor .*got torch.int64"),
        (lambda D: torch.ones(2, D, dtype=torch.bool), ValueError, r"`density` is a uint8 tensor .*got torch.bool"),
        (
            lambda D: torch.ones(2, D, dtype=torch.uint8, device="meta"),
            ValueError,
            r"`density` is on meta but the rows are on cpu",
        ),
    ],
)
def test_the_calls_refusals_name_the_density_clause(make, error, words):
    routes, values, masks, _ = _call_operands()
    with torch.no_grad(), pytest.raises(error, match=words):
        fsla.prefill(routes, values, masks, make(routes.topology.D))


def test_no_byte_of_the_density_is_refused_and_none_changes_the_refusal_the_call_gives():
    """Nothing about the values is checked and every byte is a valid density: 0, 1, 128 and 255 pass the density's clause, and
    four different densities meet the same refusal, the built envelope's (this machine has no device)."""
    routes, values, masks, density = _call_operands()
    messages = []
    for given in (density, *(torch.full_like(density, b) for b in (0, 1, 128, 255))):
        with torch.no_grad(), pytest.raises(NotImplementedError, match="CUDA kernel") as raised:
            fsla.prefill(routes, values, masks, given)
        messages.append(str(raised.value))
    assert len(set(messages)) == 1


def test_the_reference_result_does_not_change_with_the_density():
    """The oracle takes no density. Masks that keep the guarantee (a zero bit over a zero row) give the rows' result, and
    widening bits to 1 guarantees nothing and changes nothing: the two mask sets have very different densities and the same
    result."""
    routes, gen = _bundle((4, 8), 1, 37, 2, 2, keep=0.3)
    v = torch.randn(1, 37, 2, 3, generator=gen, dtype=torch.float64)
    sparse, sparse_density = masks_and_density(routes)
    full = Masks(
        PREFILL,
        (tuple(_packed(torch.ones_like(head_rows(routes, 0, level), dtype=torch.bool)) for level in range(2)),),
        tuple(_packed(torch.ones_like(head_rows(routes, 1, level), dtype=torch.bool)) for level in range(2)),
    )
    full_density = density_of_masks(routes, full)
    assert int(sparse_density.max()) < 128 and torch.equal(
        full_density, torch.tensor([[_dense_byte(routes, 0), _dense_byte(routes, 1)]] * 2, dtype=torch.uint8))
    read, write = routes.dequantized()
    results = [naive_fsla(v, read, write, routes.topology, None, masks=masks)[0] for masks in (sparse, full, None)]
    torch.testing.assert_close(results[0], results[1], rtol=0, atol=0)
    torch.testing.assert_close(results[0], results[2], rtol=0, atol=0)


# --------------------------------------------------------------- the dense flag is the mask's absence


def _absent(masks):
    return tuple(tuple(m is None for m in row) for row in (*masks.read, masks.write))


def test_a_softmax_side_has_no_mask_and_the_byte_255_where_an_entmax_side_and_an_opaque_level_keep_their_masks():
    """Which level-sides have no mask is decided from the declaration: the rows are drawn sparse everywhere, so a softmax
    side's absence is not the data's doing, and the other sides' bytes are the integer rule's."""
    topology = _mixed_topology()
    routes, _ = _bundle((4, 8, 4), 2, 45, 2, 2, keep=0.4, topology=topology)
    masks, density = masks_and_density(routes)
    assert _absent(masks) == ((True, False, False), (False, True, False))
    masks.check(routes)
    want = _brute_density(routes)
    want[0, 0] = _dense_byte(routes, 0)
    want[1, 1] = _dense_byte(routes, 1)
    torch.testing.assert_close(density, want, rtol=0, atol=0)
    torch.testing.assert_close(density_of_masks(routes, masks), want, rtol=0, atol=0)
    assert int(want[0, 1]) < 255, "the present sides are counted from their bits"
    for row, level in ((0, 0), (1, 1)):
        live = masks.live(routes, row, level)
        assert (
            live.dtype is torch.bool and tuple(live.shape) == tuple(head_rows(routes, row, level).shape) and bool(live.all())
        )
        with pytest.raises(ValueError, match="is absent"):
            masks.bits(row, level, routes.tokens)
    assert len(masks.tensors()) == 4


def test_an_all_softmax_bundle_has_every_prefill_entry_absent_and_every_byte_255():
    routes, _ = _bundle((4, 8), 1, 40, 2, 2, keep=0.3, topology=_softmax_topology((4, 8)))
    masks, density = masks_and_density(routes)
    assert masks.read == ((None, None),) and masks.write == (None, None) and masks.tensors() == ()
    assert torch.equal(density, torch.tensor([[_dense_byte(routes, 0), _dense_byte(routes, 1)]] * 2, dtype=torch.uint8))
    assert torch.equal(density_of_masks(routes, masks), density)
    masks.check(routes)


def test_the_oracle_with_an_absent_entry_equals_the_oracle_with_an_all_ones_mask_there_exactly():
    topology = _mixed_topology()
    routes, gen = _bundle((4, 8, 4), 1, 37, 2, 2, keep=0.6, topology=topology)
    v = torch.randn(1, 37, 2, 3, generator=gen, dtype=torch.float64)
    masks, _ = masks_and_density(routes)

    def ones(row, level):
        return _packed(torch.ones_like(head_rows(routes, row, level), dtype=torch.bool))

    filled = Masks(
        PREFILL,
        tuple(tuple(ones(g, i) if m is None else m for i, m in enumerate(head)) for g, head in enumerate(masks.read)),
        tuple(ones(masks.G, i) if m is None else m for i, m in enumerate(masks.write)),
    )
    read, write = routes.dequantized()
    absent_result = naive_fsla(v, read, write, topology, None, masks=masks)[0]
    filled_result = naive_fsla(v, read, write, topology, None, masks=filled)[0]
    torch.testing.assert_close(absent_result, filled_result, rtol=0, atol=0)


def test_a_bundle_for_the_decode_step_is_refused_by_its_words():
    routes, _ = _bundle((4, 8), 1, 1, 1, 1, keep=1.0)
    masks, _ = masks_and_density(routes)
    with pytest.raises(ValueError, match=r"the decode step takes no masks"):
        Masks("decode", masks.read, (masks.write[0], None))


def test_the_call_accepts_a_bundle_with_absent_entries_and_reads_no_density_value():
    """The call validates the absent entries' bundle and meets the built envelope's refusal, whatever bytes the density
    holds."""
    routes, gen = _bundle((4, 8, 4), 1, 40, 2, 2, keep=0.5, topology=_mixed_topology())
    values = torch.randn(1, 40, 2, 8, generator=gen)
    masks, density = masks_and_density(routes)
    assert any(entry is None for entry in (*masks.read[0], *masks.write))
    for given in (density, torch.zeros_like(density)):
        with torch.no_grad(), pytest.raises(NotImplementedError, match="CUDA kernel"):
            fsla.prefill(routes, values, masks, given)


def test_the_prefill_producer_makes_a_mask_for_a_side_that_can_make_zeros_and_none_for_one_that_cannot():
    """A tied entmax level has its mask on both sides, even where its rows come out dense; an untied level whose read is
    softmax and write entmax has its write mask only; the density byte of an absent entry is 255."""
    mixed = [(entmax(1.5), softmax()), (entmax(1.5), tied())]
    layer = build_layer(hidden_size=32, num_heads=2, d_v=32, widths=(16, 16), routing=mixed)
    routes, _values, masks, density = layer._produce(torch.randn(2, 40, 32, dtype=torch.float64))
    masks.check(routes)
    assert masks.read[0][0] is None and masks.write[0] is not None and masks.read[0][1] is masks.write[1] is not None
    assert int(density[0, 0]) == 255
    assert torch.equal(density, density_of_masks(routes, masks))


def test_each_read_head_has_its_own_mask_a_tied_one_the_write_sides():
    """ONE MASK A (HEAD, LEVEL): read heads that differ -- one entmax, one softmax -- each have their own entry, the softmax
    head's absent (255); a tied head's entry is the write side's own tensor; each head's density byte counts its own query
    heads."""
    from fsla import FSLA, Routing

    routing = Routing(topology=(16, 16), write=(softmax(), entmax(1.5)),
                      read=((entmax(1.5), softmax()), (softmax(), tied())))
    layer = FSLA(routing, hidden_size=32, num_heads=2, d_v=32).double()
    routes, _values, masks, density = layer._produce(torch.randn(2, 40, 32, dtype=torch.float64))
    masks.check(routes)
    assert _absent(masks) == ((False, True), (True, False), (True, False))
    assert masks.read[1][1] is masks.write[1]
    for row in range(3):
        for level in range(2):
            live = masks.live(routes, row, level)
            assert not ((head_rows(routes, row, level) != 0) & ~live).any(), "a zero bit over a nonzero row"
    assert torch.equal(density, density_of_masks(routes, masks)) and tuple(density.shape) == (3, 2)
    assert [int(density[0, 1]), int(density[1, 0]), int(density[2, 0])] == [255, 255, 255]
    assert int(density[0, 0]) < 255 and int(density[1, 1]) == int(density[2, 1]) < 255, (
        "a tied head's byte is the write side's"
    )


# ------------------------------------------------------- the density is over the ALIGNED width (a non-power-of-two level)


@pytest.mark.parametrize("widths", [(5,), (13, 100), (3, 17, 31)])
def test_the_density_counts_live_digits_over_the_aligned_width_and_a_dense_level_is_logical_over_aligned(widths):
    """A level of logical width ``w`` aligned to ``a``: its mask's live digits are of ``w`` at most, the total is ``a`` of
    every token, so an all-live level is ``w / a``, never 255; a dense level (no mask) is that same share, not 100%."""
    aligned = RouteFactors.from_levels(
        _topology(widths), [torch.ones(1, 40, 1, w) for w in widths], [torch.ones(1, 40, 1, w) for w in widths]
    ).aligned_topology.widths
    assert any(w != a for w, a in zip(widths, aligned)), "a level off a power of two"
    routes, _ = _bundle(widths, 1, 40, 1, 1, keep=1.0)
    masks, density = masks_and_density(routes)
    want = [_byte(w, a) for w, a in zip(widths, aligned)]
    assert density.tolist() == [want, want] and torch.equal(density_of_masks(routes, masks), density)
    dense_routes, _ = _bundle(widths, 1, 40, 1, 1, keep=0.3, topology=_softmax_topology(widths))
    dense_masks, dense_density = masks_and_density(dense_routes)
    assert dense_masks.tensors() == () and dense_density.tolist() == [want, want]
    assert torch.equal(density_of_masks(dense_routes, dense_masks), dense_density)
    sparse, sparse_density = masks_and_density(_bundle(widths, 1, 40, 1, 1, keep=0.3)[0])
    assert _brute_density(_bundle(widths, 1, 40, 1, 1, keep=0.3)[0]).tolist() == sparse_density.tolist()
