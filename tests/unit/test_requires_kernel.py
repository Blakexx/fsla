"""THE OWED MARKER on a CPU-runnable case (`tests/conftest.py`: `requires_kernel`): the intra's launch refuses by name, so this
test is a strict xfail (`intra not built`), counted in the owed line; were the intra built, it would pass and the marker would turn it
into a failure. No device."""
from __future__ import annotations

import pytest

from fsla.ops import intra


@pytest.mark.requires_kernel("intra")
def test_a_call_of_the_unbuilt_intra_is_owed():
    intra.intra_forward(None, None, None)
