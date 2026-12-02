"""THE OWED MARKER on a CPU-runnable case (`tests/conftest.py`: `requires_kernel`): the prefill's composition refuses by
name, so this test is a strict xfail (`prefill not built`), counted in the owed line; were the prefill built, it would pass
and the marker would turn it into a failure. No device."""
from __future__ import annotations

import pytest

from fsla.ops import prefill


@pytest.mark.requires_kernel("prefill")
def test_a_call_of_the_unbuilt_prefill_is_owed():
    prefill.prefill(None)
