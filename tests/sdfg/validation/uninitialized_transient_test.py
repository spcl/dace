# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests the validation warning for transients that are read before they are written."""

import warnings

import pytest

import dace


@pytest.mark.parametrize(
    "lifetime,initialized",
    [
        (dace.AllocationLifetime.Automatic, False),
        (dace.AllocationLifetime.SDFG, False),
        (dace.AllocationLifetime.Global, False),
        (dace.AllocationLifetime.Persistent, True),  # Keeps its contents from the previous call
        (dace.AllocationLifetime.External, True),  # Set by the caller
    ],
)
def test_read_before_write_depends_on_lifetime(lifetime, initialized):
    sdfg = dace.SDFG("read_before_write")
    sdfg.add_transient("tmp", [20], dace.float64, lifetime=lifetime)
    sdfg.add_array("A", [20], dace.float64)
    state = sdfg.add_state()
    state.add_nedge(state.add_read("tmp"), state.add_write("A"), dace.Memlet("tmp[0:20]"))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sdfg.validate()
    assert any("uninitialized transient" in str(w.message) for w in caught) == (not initialized)


if __name__ == "__main__":
    test_read_before_write_depends_on_lifetime(dace.AllocationLifetime.Automatic, False)
    test_read_before_write_depends_on_lifetime(dace.AllocationLifetime.Persistent, True)
