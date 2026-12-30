# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``OrderCopies``: the access that comes behind the source of a copy gets an edge from the target of the copy."""

import numpy as np
import pytest

import dace
from dace.transformation.passes.canonicalize import canonicalize
from dace.transformation.passes.order_copies import OrderCopies


def copy_and_overwrite(name: str, copied: str, overwritten: str, behind: bool) -> dace.SDFG:
    """``A = x; y = A[copied]; A[overwritten] = 0`` in one state. Only the source of the copy orders the overwrite, and
    without ``behind`` nothing does."""
    sdfg = dace.SDFG(name)
    for array, size in (("x", 8), ("A", 8), ("y", 4)):
        sdfg.add_array(array, [size], dace.float64)
    state = sdfg.add_state()
    old, new, y = state.add_access("A"), state.add_access("A"), state.add_access("y")
    for label, span, inputs, code, target in (
        ("fill", "0:8", dict(v=dace.Memlet("x[i]")), "o = v", old),
        ("clear", overwritten, {}, "o = 0", new),
    ):
        _, entry, _ = state.add_mapped_tasklet(
            label,
            dict(i=span),
            inputs,
            code,
            dict(o=dace.Memlet("A[i]")),
            external_edges=True,
            output_nodes=dict(A=target),
        )
        if label == "clear" and behind:
            state.add_nedge(old, entry, dace.Memlet())
    state.add_nedge(old, y, dace.Memlet(f"A[{copied}] -> [0:4]"))
    return sdfg


@pytest.mark.parametrize("overwritten, behind, edges", [("0:8", True, 1), ("4:8", True, None), ("0:8", False, None)])
def test_only_an_overlapping_access_behind_the_source_is_ordered(overwritten, behind, edges):
    sdfg = copy_and_overwrite(f"order_copies_{overwritten[0]}_{behind}", "0:4", overwritten, behind)
    assert OrderCopies().apply_pass(sdfg, {}) == edges
    assert OrderCopies().apply_pass(sdfg, {}) is None


# Reproducer (never remove): lowering a map split its state and moved the overwrite of A ahead of a copy of A (canonicalize)
def test_canonicalize_keeps_a_copy_ahead_of_the_overwrite_of_its_source():
    sdfg = copy_and_overwrite("order_copies_canonicalize", "0:4", "0:8", True)
    canonicalize(sdfg)
    x, A, y = np.arange(1.0, 9.0), np.ones(8), np.zeros(4)
    sdfg(x=x, A=A, y=y)
    assert np.array_equal(y, x[:4]) and not A.any()


if __name__ == "__main__":
    test_only_an_overlapping_access_behind_the_source_is_ordered("0:8", True, 1)
    test_only_an_overlapping_access_behind_the_source_is_ordered("4:8", True, None)
    test_only_an_overlapping_access_behind_the_source_is_ordered("0:8", False, None)
    test_canonicalize_keeps_a_copy_ahead_of_the_overwrite_of_its_source()
