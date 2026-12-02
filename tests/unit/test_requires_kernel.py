"""THE OWED MARKER on a CPU-runnable case (`tests/conftest.py`: `requires_kernel`): the entmax factor's backward seam
refuses by name, so this test is a strict xfail (`entmax_factor_backward not built`), counted in the owed line; were the
kernel built, it would pass and the marker would turn it into a failure. No device."""
from __future__ import annotations

import pytest

from fsla.routing.entmax import production


@pytest.mark.requires_kernel("entmax_factor_backward")
def test_a_call_of_an_unbuilt_kernel_is_owed():
    production._launch_factor_backward_into_logits(None, None, None, None, None, 1.5)
