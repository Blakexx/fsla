"""THE STATE OWNS ITS FORMAT: the constructed format, pinned without a kernel.

`fsla/_state.py::StateFormat` is what every kernel derives its addressing from and what every call is checked against
(docs/specs/state/format.md). It is FIXED AT CONSTRUCTION (`fsla.dense_state(routing, batch=, write_heads=, d_v=,
device=)`, docs/specs/state/format.md): the per-level widths `B_l` in the declared order, the STORAGE level order
(`order`, the declared levels outermost first, set from the routing: the fewest parties reading a level dense outermost,
ties in the declared order), the page rectangle, the stored width `DV` (`d_v` at the 32-channel group), the dtype and the
page ids. No CUDA extension and no GPU: the plane is made on the CPU.

**THE ONE ADMISSION LAW.** Prefill and decode share one seam, `FSLAState._entry`, which builds the call's presented format
through `format_of` and checks it through `StateFormat.check` (asserted structurally below).
"""

from __future__ import annotations

import inspect
import types

import pytest
import torch

import fsla
from fsla._state import (
    MIN_LEVEL_WIDTH,
    PAGE_RECTANGLE_BITS,
    STATE_DTYPE,
    DenseState,
    StateFormat,
    aligned_width,
    format_of,
    level_order,
    stored_width,
)
from fsla.routing.types import Topology, entmax, softmax, tied


def _format(**over):
    fields = dict(D=2, widths=(16, 32), B=(16, 32), order=(0, 1), page_bits=PAGE_RECTANGLE_BITS, DV=64,
                  dtype=STATE_DTYPE, ids=2 * 16 * 32 // 16)
    fields.update(over)
    return StateFormat(**fields)


#: the alternating split: the write side sparse on level 0 and dense on 1, the read side the other way round
ALTERNATING = Topology(widths=(16, 16), write=(entmax(1.5), softmax()), read=((softmax(), entmax(1.5)),))
ALTERNATING_G4 = Topology(widths=(16, 16), write=ALTERNATING.write, read=ALTERNATING.read * 4)


def test_the_descriptor_is_exactly_these_eight_fields():
    assert [f.name for f in StateFormat.__dataclass_fields__.values()] == ["D", "widths", "B", "order", "page_bits",
                                                                             "DV", "dtype", "ids"]


def test_derived_properties_read_off_the_fields():
    fmt = _format(order=(1, 0))
    assert (fmt.N, fmt.leaves, fmt.cols, fmt.atoms_per_bh, fmt.stored_widths) == (512, 512, 65, 32, (32, 16))
    odd = _format(widths=(3, 31), B=(16, 32))
    assert (odd.N, odd.leaves, odd.stored_widths) == (512, 93, (16, 32))


@pytest.mark.parametrize("width,stored", [(16, 8), (24, 24), (24, 64), (3, 8), (1, 1), (100, 256)])
def test_the_stored_width_is_the_logical_widths_aligned_width(width, stored):
    """The law (Blake 2026-12-03, docs/specs/state/format.md#two-topologies): the stored width is the aligned width, the next
    power of two at or above 16 holding the logical width -- never another power of two, never the logical width itself."""
    with pytest.raises(ValueError, match="the stored width is the aligned width"):
        _format(widths=(16, width), B=(16, stored))
    assert MIN_LEVEL_WIDTH == 16


@pytest.mark.parametrize("width", [0, 257, 2.0])
def test_a_logical_width_is_one_to_two_hundred_fifty_six(width):
    with pytest.raises(ValueError, match="logical width is 1 to 256"):
        _format(widths=(16, width), B=(16, 16))


@pytest.mark.parametrize("width", [1, 3, 15, 16, 17, 31, 33, 100, 200, 256])
def test_any_logical_width_is_stored_at_its_aligned_width(width):
    fmt = _format(widths=(16, width), B=(16, aligned_width(width)))
    assert fmt.B[1] & (fmt.B[1] - 1) == 0 and MIN_LEVEL_WIDTH <= fmt.B[1] < 2 * max(width, MIN_LEVEL_WIDTH)


@pytest.mark.parametrize("order", [(0, 0), (1,), (0, 2)])
def test_the_order_is_a_permutation_of_the_levels(order):
    with pytest.raises(ValueError, match="permutation"):
        _format(order=order)


def test_dv_is_whole_channel_groups_and_the_stored_width_rounds_up_to_one():
    with pytest.raises(ValueError, match="channel group"):
        _format(DV=48)
    assert [stored_width(d) for d in (1, 32, 33, 64)] == [32, 32, 64, 64]


def test_the_level_order_puts_the_fewest_dense_readers_outermost_ties_declared():
    #: G = 1: level 0 is dense for the read head, level 1 for the write side -- a tie, so the declared order
    assert level_order(ALTERNATING) == (0, 1)
    #: G = 4 read heads dense on level 0 outnumber the write side on level 1: level 0 goes innermost
    assert level_order(ALTERNATING_G4) == (1, 0)
    #: a tied read entry reads as the write side's activation
    tied_read = Topology(widths=(16, 16), write=(softmax(), entmax(1.5)), read=((entmax(1.5), tied()),))
    assert level_order(tied_read) == (1, 0)


def test_construction_fixes_the_format_and_a_zeroed_plane():
    s = fsla.dense_state(ALTERNATING_G4, batch=2, write_heads=3, d_v=40, device="cpu")
    assert isinstance(s, DenseState)
    assert s.format == format_of(ALTERNATING_G4, batch_heads=6, d_v=40)
    assert s.format.DV == 64 and s.format.order == (1, 0) and s.shape == (2, 3, 256, 41)
    assert s._plane.shape == (6, 16, s.format.page_bytes) and not s._plane.any()


def test_a_state_is_on_its_planes_device_as_torch_resolved_it(monkeypatch):
    """A state made on ``"cuda"`` is on its plane's ``cuda:0`` -- the device a call's routing carries -- so the seam's
    device check admits the routing on the state's own device and still refuses another (no CUDA: the plane's
    allocation stands in, resolving ``"cuda"`` as torch does on device 0)."""
    from fsla.engine.facts import planes

    asked = []

    class _Plane:
        def __init__(self, device):
            asked.append(device)
            self.device = torch.device("cuda", 0) if device == torch.device("cuda") else device

    monkeypatch.setattr(planes, "dense_plane", lambda bh, atoms, page_bytes, *, device: _Plane(device))
    s = fsla.dense_state(ALTERNATING_G4, batch=2, write_heads=3, d_v=40, device="cuda")
    assert asked == [torch.device("cuda")] and s.device == torch.device("cuda", 0)
    routes = types.SimpleNamespace(topology=ALTERNATING_G4, batch=2, write_heads=3, device=torch.device("cuda", 0))
    assert s._entry(routes, d_v=40) is s._plane
    with pytest.raises(ValueError, match="this state is on cuda:0; the call's routing is on cuda:1"):
        s._entry(types.SimpleNamespace(**{**vars(routes), "device": torch.device("cuda", 1)}), d_v=40)
    assert fsla.dense_state(ALTERNATING_G4, batch=1, write_heads=1, d_v=32, device="cpu").device == torch.device("cpu")


def test_materialize_undoes_the_storage_order_alone():
    s = fsla.dense_state(ALTERNATING_G4, batch=1, write_heads=1, d_v=32, device="cpu")
    from fsla.ops.state_format import encode_pages

    #: a leaf's value is its storage index; the declared view reads it back at (d0, d1) = storage (d1, d0)
    stored = torch.zeros(1, 256, 33)
    stored[0, :, 0] = torch.arange(256, dtype=torch.float32)
    s._plane.copy_(encode_pages(stored.view(1, 16, 16, 33)).view_as(s._plane))
    declared = s.materialize()[0, 0, :, 0].view(16, 16)
    assert declared[3, 5].item() == 5 * 16 + 3


@pytest.mark.parametrize("field,over", [("widths", {"widths": (16, 64), "B": (16, 64)}), ("widths", {"widths": (16, 31)}),
                                        ("order", {"order": (1, 0)}), ("DV", {"DV": 32}), ("ids", {"ids": 1})])
def test_check_refuses_a_call_that_disagrees_naming_the_field(field, over):
    """A call whose logical widths differ is refused even where the aligned widths agree: a state of 31 digits and a call
    of 32 are two routings."""
    with pytest.raises(ValueError, match=f"{field}="):
        _format().check(_format(**over))


ODD = Topology(widths=(3, 31), write=(entmax(1.5), softmax()), read=((softmax(), entmax(1.5)),))


def test_a_state_of_odd_widths_stores_their_aligned_widths_and_reports_the_logical_leaves():
    s = fsla.dense_state(ODD, batch=1, write_heads=2, d_v=8, device="cpu")
    assert (s.format.widths, s.format.B, s.format.N, s.format.leaves) == ((3, 31), (16, 32), 512, 93)
    assert s.shape == (1, 2, 93, 9) and s._plane.shape == (2, 512 // 16, s.format.page_bytes)
    assert s.materialize().shape == (1, 2, 93, 9) and not s.materialize().any()


def test_materialize_drops_the_digits_past_the_logical_width_and_undoes_the_order():
    """Each stored leaf holds its storage index; the logical leaves read back in the declared order over the logical widths,
    the stored-but-unused digits dropped."""
    from fsla.ops.state_format import encode_pages

    s = fsla.dense_state(ODD, batch=1, write_heads=1, d_v=32, device="cpu")
    stored_widths = s.format.stored_widths
    stored = torch.zeros(1, s.format.N, 33)
    stored[0, :, 0] = torch.arange(s.format.N, dtype=torch.float32)
    s._plane.copy_(encode_pages(stored.view(1, s.format.atoms_per_bh, 16, 33)).view_as(s._plane))
    declared = s.materialize()[0, 0, :, 0].view(3, 31)
    outer, inner = s.format.order
    for d0, d1 in ((0, 0), (2, 30), (1, 17)):
        digits = (d0, d1)
        assert declared[d0, d1].item() == digits[outer] * stored_widths[1] + digits[inner]


def test_the_one_seam_builds_the_presented_format_and_checks_it():
    source = inspect.getsource(DenseState._entry)
    assert "format_of(" in source and ".check(" in source
