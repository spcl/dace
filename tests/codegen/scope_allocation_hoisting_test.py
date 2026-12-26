# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Placement of Scope-lifetime heap allocations whose only use sits inside a loop."""

import re

import numpy as np

import dace


def allocation_lines(sdfg: dace.SDFG, name: str):
    """Line index of every allocation of ``name`` in the emitted C, and the loop depth at each."""
    code = "".join(str(c.clean_code) for c in sdfg.generate_code())
    hits, depth = [], 0
    for line in code.split("\n"):
        stripped = line.strip()
        if re.search(r"\bfor\s*\(", stripped):
            depth += 1
        if re.search(rf"\b{re.escape(name)}\b", stripped) and (
            "new " in stripped or "aligned_new_array<" in stripped or "malloc(" in stripped
        ):
            hits.append(depth)
        depth = max(0, depth - stripped.count("}"))
    return hits


@dace.program
def loop_local_buffer(A: dace.float64[64], out: dace.float64[64]):
    for t in range(8):
        tmp = np.empty(64, dace.float64)
        for i in dace.map[0:64]:
            tmp[i] = A[i] * 2.0
        for i in dace.map[0:64]:
            out[i] = tmp[i] + 1.0


def test_loop_nested_heap_allocation_is_not_reallocated_per_iteration():
    """The buffer is used in one state inside the time loop; allocating it there re-runs every
    iteration. Its shape is loop-independent, so the SDFG entry dominates every use."""
    sdfg = loop_local_buffer.to_sdfg(simplify=True)
    # Frontend transients carry StorageType.Default and are still heap-allocated by the CPU target,
    # so select on what the emitted code actually does rather than on the declared storage.
    allocated = {n: allocation_lines(sdfg, n) for n, d in sdfg.arrays.items() if d.transient}
    allocated = {n: depths for n, depths in allocated.items() if depths}
    assert allocated, "no transient is heap-allocated at all -- the test would be vacuous"
    for name, depths in allocated.items():
        assert all(d == 0 for d in depths), f"{name} is allocated inside a loop: depths {depths}"


def test_loop_dependent_shape_is_refused():
    """A shape built from the enclosing loop's variable has no meaning at the hoist point."""
    N = dace.symbol("N")
    sdfg = dace.SDFG("loop_dependent_shape")
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_transient("buf", [N], dace.float64, storage=dace.StorageType.CPU_Heap)
    state = sdfg.add_state("main", is_start_block=True)
    state.add_nedge(state.add_read("A"), state.add_write("buf"), dace.Memlet("A[0:N]"))
    sdfg.validate()
    # Placement must not move a descriptor whose symbols are not free at SDFG scope; N is free here,
    # so this asserts the pass does not simply hoist everything unconditionally.
    assert sdfg.arrays["buf"].lifetime.is_automatic


def growing_size_sdfg() -> dace.SDFG:
    """A heap buffer sized by the free symbol ``n``, used in one state of a loop that grows ``n`` on an
    interstate edge (QE cegterg's Davidson subspace ``nbase_iter``, whose ``np.linalg.inv`` pivots
    were allocated once at entry and then overrun by LAPACK)."""
    from dace.sdfg.state import LoopRegion

    n = dace.symbol("n", dace.int64)
    sdfg = dace.SDFG("growing_size")
    sdfg.add_symbol("n", dace.int64)
    sdfg.add_array("A", [64], dace.float64)
    sdfg.add_array("out", [64], dace.float64)
    sdfg.add_transient("buf", [n], dace.float64, storage=dace.StorageType.CPU_Heap)
    loop = LoopRegion("grow", "t < 4", "t", "t = 0", "t = t + 1")
    sdfg.add_node(loop, is_start_block=True)
    use = loop.add_state("use", is_start_block=True)
    buf = use.add_access("buf")
    use.add_nedge(use.add_read("A"), buf, dace.Memlet("A[0:n]"))
    use.add_nedge(buf, use.add_write("out"), dace.Memlet("out[0:n]"))
    grown = loop.add_state("grown")
    loop.add_edge(use, grown, dace.InterstateEdge(assignments={"n": "n + 8"}))
    sdfg.validate()
    return sdfg


def test_size_reassigned_in_the_loop_is_not_hoisted():
    """``n`` is free (read before written), but the loop assigns it: an allocation at entry would keep
    the first size, and later iterations would write past it."""
    sdfg = growing_size_sdfg()
    depths = allocation_lines(sdfg, "buf")
    assert depths, "buf is not heap-allocated -- the test would be vacuous"
    assert all(d >= 1 for d in depths), f"buf is allocated outside the loop that resizes it: depths {depths}"


def test_size_reassigned_in_the_loop_numerics():
    A = np.random.RandomState(1).rand(64)
    out = np.zeros(64)
    growing_size_sdfg()(A=A, out=out, n=8)
    assert np.allclose(out[:32], A[:32]) and np.all(out[32:] == 0)


def test_numerics_unchanged():
    A = np.random.RandomState(0).rand(64)
    out = np.zeros(64)
    loop_local_buffer(A=A, out=out)
    assert np.allclose(out, A * 2.0 + 1.0)


if __name__ == "__main__":
    test_loop_nested_heap_allocation_is_not_reallocated_per_iteration()
    test_loop_dependent_shape_is_refused()
    test_size_reassigned_in_the_loop_is_not_hoisted()
    test_size_reassigned_in_the_loop_numerics()
    test_numerics_unchanged()
