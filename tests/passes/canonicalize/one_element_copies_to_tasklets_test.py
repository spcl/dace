# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A one-element copy left after forwarding is a copy tasklet in the canonical form."""

import numpy as np

import dace
from dace.sdfg import nodes
from dace.transformation.passes.canonicalize.one_element_copies_to_tasklets import OneElementCopiesToTasklets
from dace.transformation.passes.canonicalize.pipeline import canonicalize

N, M = dace.symbol("N"), dace.symbol("M")


def scalar_copy_sdfg() -> dace.SDFG:
    """``t = y[i]`` as a copy from the map entry into a scalar two tasklets read."""
    sdfg = dace.SDFG("one_element_copy")
    sdfg.add_array("y", [N], dace.float64)
    sdfg.add_array("s", [N], dace.float64)
    sdfg.add_array("u", [N], dace.float64)
    sdfg.add_scalar("t", dace.float64, transient=True)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("rows", {"i": "0:N"})
    t = state.add_access("t")
    state.add_memlet_path(state.add_read("y"), entry, t, memlet=dace.Memlet("y[i]", other_subset="0"))
    double = state.add_tasklet("double", {"x"}, {"o"}, "o = 2.0 * x")
    inc = state.add_tasklet("inc", {"x"}, {"o"}, "o = x + 1.0")
    for tasklet, out in ((double, "s"), (inc, "u")):
        state.add_edge(t, None, tasklet, "x", dace.Memlet("t[0]"))
        state.add_memlet_path(tasklet, exit_node, state.add_write(out), src_conn="o", memlet=dace.Memlet(f"{out}[i]"))
    sdfg.validate()
    return sdfg


def access_copies(sdfg: dace.SDFG) -> list:
    return [
        e
        for state in sdfg.states()
        for e in state.edges()
        if isinstance(e.dst, nodes.AccessNode) and isinstance(e.src, (nodes.AccessNode, nodes.MapEntry))
    ]


def test_a_scalar_copy_from_a_map_entry_becomes_a_copy_tasklet():
    sdfg = scalar_copy_sdfg()
    assert OneElementCopiesToTasklets().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert not access_copies(sdfg)
    y = np.arange(5.0)
    s, u = np.zeros(5), np.zeros(5)
    sdfg(y=y, s=s, u=u, N=5)
    np.testing.assert_array_equal(s, 2.0 * y)
    np.testing.assert_array_equal(u, y + 1.0)


def test_a_copy_outside_every_map_stays_a_copy():
    """A reduction's ``priv_r = r[0]`` and ``r[0] = priv_r`` became tasklets, each a one-thread GPU kernel."""
    sdfg = dace.SDFG("top_level_copy")
    sdfg.add_array("r", [1], dace.float64)
    sdfg.add_scalar("priv_r", dace.float64, transient=True)
    state = sdfg.add_state()
    state.add_nedge(state.add_read("r"), state.add_access("priv_r"), dace.Memlet("r[0]", other_subset="0"))
    sdfg.validate()
    assert OneElementCopiesToTasklets().apply_pass(sdfg, {}) is None
    assert len(access_copies(sdfg)) == 1


@dace.program
def guard_prep_beside_row_work(y: dace.float64[N], s: dace.float64[N], a: dace.float64[N, M], c: dace.float64[N, M]):
    for i in range(N):
        s[i] = y[i] + 1.0
        if y[i] > 0.0:
            for j in range(M):
                c[i, j] = a[i, j] * 2.0


def test_canonicalization_leaves_no_one_element_access_copy():
    """The guard's ``y_index = y[i]`` was an access-node copy, which MapFission widens wrongly."""
    sdfg = guard_prep_beside_row_work.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu", validate=True)
    copies = [
        e
        for state in sdfg.states()
        for e in state.edges()
        if isinstance(e.dst, nodes.AccessNode)
        and isinstance(e.src, (nodes.AccessNode, nodes.MapEntry))
        and dace.symbolic.equal(e.data.subset.num_elements(), 1) is True
        and not e.data.is_empty()
    ]
    assert not copies, copies


if __name__ == "__main__":
    test_a_scalar_copy_from_a_map_entry_becomes_a_copy_tasklet()
    test_a_copy_outside_every_map_stays_a_copy()
    test_canonicalization_leaves_no_one_element_access_copy()
