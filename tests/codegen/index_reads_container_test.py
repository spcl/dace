# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""An index that reads a container accesses it by the name and layout it has in the generated code."""

import numpy as np
import pytest

import dace
from dace import Memlet, subsets, symbolic

SIZE = 8


def element(data: str, *indices: str) -> Memlet:
    exprs = [symbolic.pystr_to_symbolic(index) for index in indices]
    return Memlet(data=data, subset=subsets.Range.from_indices(exprs))


def offset_sdfg(name: str, use: str) -> dace.SDFG:
    """Copies ``off`` to the persistent ``saved`` and ``start``, one of which an index of ``A`` reads then."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [2 * SIZE], dace.float64)
    sdfg.add_array("B", [SIZE], dace.float64)
    sdfg.add_array("off", [2, 2], dace.int64)
    sdfg.add_transient("saved", [2, 2], dace.int64, lifetime=dace.AllocationLifetime.Persistent)
    sdfg.add_scalar("start", dace.int64, transient=True, lifetime=dace.AllocationLifetime.Persistent)
    copy = sdfg.add_state(is_start_block=True)
    copy.add_nedge(copy.add_read("off"), copy.add_write("start"), Memlet("off[1, 0]"))
    copy.add_nedge(copy.add_read("off"), copy.add_write("saved"), Memlet("off[0:2, 0:2]"))
    state = sdfg.add_state()
    value = "a"
    memlets = {"a": element("A", "i + start" if use == "scalar" else "i + saved[1, 0]")}
    assignments = {}
    if use == "interstate_edge":
        sdfg.add_symbol("k", dace.float64)
        assignments = {"k": "A[saved[1, 0]]"}
        value, memlets = "k + i", {}
    sdfg.add_edge(copy, state, dace.InterstateEdge(assignments=assignments))
    begin = symbolic.pystr_to_symbolic("saved[1, 0]")
    window = Memlet(data="A", subset=subsets.Range([(begin, begin + SIZE - 1, 1)]))
    if use == "copy":
        window.other_subset = subsets.Range([(0, SIZE - 1, 1)])
        state.add_nedge(state.add_read("A"), state.add_write("B"), window)
        return sdfg
    if use == "pointer":
        value, memlets = "a[i]", {"a": window}
    state.add_mapped_tasklet(
        "shift", dict(i=f"0:{SIZE}"), memlets, f"b = {value}", dict(b=Memlet("B[i]")), external_edges=True
    )
    return sdfg


# Reproducer (never remove): the index printed ``saved``, which the generated code holds as ``__state->__0_saved``, so
# ``'saved' was not declared in this scope`` (QE vexx_bp_k_gpu)
@pytest.mark.parametrize("use", ["memlet", "scalar", "pointer", "copy", "interstate_edge"])
def test_an_index_reads_a_persistent_container(use):
    B = np.zeros(SIZE)
    offset_sdfg(f"index_reads_container_{use}", use)(A=np.arange(2.0 * SIZE), B=B, off=np.array([[0, 1], [3, 2]]))
    assert np.array_equal(B, np.arange(SIZE) + 3)


if __name__ == "__main__":
    for use in ("memlet", "scalar", "pointer", "copy", "interstate_edge"):
        test_an_index_reads_a_persistent_container(use)
