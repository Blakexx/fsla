"""Focused tests for the production entmax solve: its width limit's refusal and the refusals of the deleted standalone
kernels' scaffolding (the forward Function and the two backward seams), which fire on the host."""

import pytest
import torch

from fsla.routing.projection import RouterLayout
from fsla.routing.types import Topology, entmax, softmax


def _layout(widths, write, read):
    return RouterLayout(Topology(widths=tuple(widths), write=tuple(write), read=tuple(read)))


def test_production_routing_width_limit_rejects_at_the_level():
    with pytest.raises(ValueError, match="width must be <= 256"):
        Topology(widths=(257,), write=(softmax(),), read=((softmax(),),))


def _cpu_layout(alpha=1.5):
    return _layout((8, 8), (softmax(), softmax()), ((entmax(alpha), softmax()),))


@pytest.mark.parametrize("alpha", [1.5, 2.0])
def test_the_factor_backward_seam_refuses_by_name_as_unbuilt(alpha):
    """The standalone factor backward kernel is deleted; its seam keeps its signature and refuses by name."""
    from fsla.ops._ext import KernelNotBuilt
    from fsla.routing.entmax.production import _launch_factor_backward_into_logits

    values = torch.zeros(2, 4, 8)
    with pytest.raises(KernelNotBuilt, match="entmax_factor_backward kernel is not built"):
        _launch_factor_backward_into_logits(values, values, None, torch.zeros(2, 1, 8, dtype=torch.int32), values, alpha)


def test_the_softmax_backward_seam_refuses_by_name_as_unbuilt():
    from fsla.ops._ext import KernelNotBuilt
    from fsla.routing.entmax.production import _launch_softmax_backward_into_logits

    values = torch.zeros(2, 4, 8)
    with pytest.raises(KernelNotBuilt, match="routing_softmax_backward kernel is not built"):
        _launch_softmax_backward_into_logits(values, values, None, values)


def test_the_standalone_solve_functions_forward_refuses_by_name():
    """The standalone forward kernels are deleted with the backward's: the autograd Function's forward refuses, and
    the fused producer is the one forward."""
    from fsla.ops._ext import KernelNotBuilt
    from fsla.routing.entmax.production import _ProductionLevelsFn

    layout = _cpu_layout()
    logits = torch.zeros(2, 4, layout.packed_router_width, dtype=torch.bfloat16, requires_grad=True)
    with pytest.raises(KernelNotBuilt, match="standalone entmax and softmax solve kernel is not built"):
        _ProductionLevelsFn.apply(logits, layout)
