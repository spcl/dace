# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A copy edge is a copy made at its source: what comes behind the source sees the copy, also through another node."""

import itertools

import numpy as np
import pytest

import dace
from dace import Memlet


def add_map(state: dace.SDFGState, code: str, read: dace.nodes.AccessNode, write: dace.nodes.AccessNode, size: int):
    """``write[i] = code(read[i])`` over all elements."""
    return state.add_mapped_tasklet(
        f"to_{write.data}",
        {"i": f"0:{size}"},
        {"x": Memlet(f"{read.data}[i]")},
        f"y = {code}",
        {"y": Memlet(f"{write.data}[i]")},
        input_nodes={read.data: read},
        output_nodes={write.data: write},
        external_edges=True,
    )


def copy_beside(case: str, order: tuple[int, ...], size: int) -> dace.SDFG:
    """``a = A; b = a; D = 2 a`` and behind ``D``, by an empty edge alone, one more access.

    ``read``: ``E = 3 b``. ``write_target``: ``b = 7 A``, then ``E = b``. ``write_source``: ``a = 7 A``, and ``E = b``
    from the node the copy writes. The nodes of ``a`` and ``b`` enter the state in ``order``."""
    sdfg = dace.SDFG(f"copy_beside_{case}_{''.join(map(str, order))}_{size}")
    for name in "ADE":
        sdfg.add_array(name, [size], dace.float64)
    for name in "ab":
        sdfg.add_transient(name, [size], dace.float64)
    state = sdfg.add_state()
    later_data = "a" if case == "write_source" else "b"
    made = {i: state.add_access(("a", "b", later_data)[i]) for i in order}
    source, target, later = made[0], made[1], made[2]
    add_map(state, "x", state.add_read("A"), source, size)
    doubled = state.add_write("D")
    add_map(state, "2 * x", source, doubled, size)
    state.add_nedge(source, target, Memlet(data="a", subset=f"0:{size}", other_subset=f"0:{size}"))
    if case == "read":
        state.add_nedge(doubled, later, Memlet())
        add_map(state, "3 * x", later, state.add_write("E"), size)
    else:
        unused, entry, unused_exit = add_map(state, "7 * x", state.add_read("A"), later, size)
        state.add_nedge(doubled, entry, Memlet())
        add_map(state, "x", later if case == "write_target" else target, state.add_write("E"), size)
    sdfg.validate()
    return sdfg


@pytest.mark.parametrize("size", [1, 64])
@pytest.mark.parametrize("order", list(itertools.permutations(range(3))))
@pytest.mark.parametrize("case, factor", [("read", 3), ("write_target", 7), ("write_source", 1)])
def test_an_access_behind_the_source_of_a_copy(case: str, factor: int, order: tuple[int, ...], size: int) -> None:
    """Reproducer (12-25): esirkepov copies ``__inl13_xint`` and reads it through a node that only the source of the
    copy comes before."""
    a = np.arange(1.0, size + 1)
    d, e = np.zeros(size), np.zeros(size)
    copy_beside(case, order, size)(A=a, D=d, E=e)
    np.testing.assert_array_equal(d, 2 * a)
    np.testing.assert_array_equal(e, factor * a)


if __name__ == "__main__":
    pytest.main([__file__])
