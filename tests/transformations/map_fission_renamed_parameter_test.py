# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""MapFission (nested pattern) on a map whose nested body takes the map parameter under another name (j := i)
leaves the binding j := i on the nest once the map moved inside it: i is then undefined (ICON VT doall616 through
OffloadToAccelerator.fission_kernels_over_maps)."""

import numpy as np

import dace
from dace.sdfg import nodes
from dace.transformation.dataflow import MapFission

N = dace.symbol("N", dace.int64)


def build() -> dace.SDFG:
    inner = dace.SDFG("body")
    inner.add_symbol("j", dace.int64)
    for name in ("a", "b", "c"):
        inner.add_array(name, [N], dace.float64)
    first = inner.add_state("first", is_start_block=True)
    t = first.add_tasklet("t1", {"x"}, {"y"}, "y = 2 * x")
    first.add_edge(first.add_read("a"), None, t, "x", dace.Memlet("a[j]"))
    first.add_edge(t, "y", first.add_write("b"), None, dace.Memlet("b[j]"))
    second = inner.add_state_after(first, "second")
    t = second.add_tasklet("t2", {"x"}, {"y"}, "y = x + 1")
    second.add_edge(second.add_read("a"), None, t, "x", dace.Memlet("a[j]"))
    second.add_edge(t, "y", second.add_write("c"), None, dace.Memlet("c[j]"))

    sdfg = dace.SDFG("renamed_param")
    for name in ("a", "b", "c"):
        sdfg.add_array(name, [N], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("outer", dict(i="0:N"))
    nest = state.add_nested_sdfg(inner, {"a"}, {"b", "c"}, symbol_mapping={"j": "i", "N": "N"})
    state.add_memlet_path(state.add_read("a"), entry, nest, memlet=dace.Memlet("a[0:N]"), dst_conn="a")
    for name in ("b", "c"):
        state.add_memlet_path(nest, exit_node, state.add_write(name), memlet=dace.Memlet(f"{name}[0:N]"), src_conn=name)
    sdfg.validate()
    return sdfg


# Reproducer: ICON VT doall616 through OffloadToAccelerator.fission_kernels_over_maps failed validation with
# "Missing symbols on nested SDFG: ['_loop_it_85']" after the nest kept {_loop_it_51: _loop_it_85}
def test_map_fission_rebinds_a_parameter_passed_under_another_name():
    sdfg = build()
    state = sdfg.start_state
    entry = next(n for n in state.nodes() if isinstance(n, nodes.MapEntry))
    nest = next(n for n in state.nodes() if isinstance(n, nodes.NestedSDFG))
    assert MapFission.can_be_applied_to(sdfg, map_entry=entry, nested_sdfg=nest, expr_index=1)
    MapFission.apply_to(sdfg, map_entry=entry, nested_sdfg=nest, expr_index=1)
    sdfg.validate()
    assert "i" not in {str(s) for s in sdfg.free_symbols}
    a = np.random.rand(8)
    b, c = np.zeros(8), np.zeros(8)
    sdfg(a=a, b=b, c=c, N=8)
    assert np.allclose(b, 2 * a) and np.allclose(c, a + 1)


if __name__ == "__main__":
    test_map_fission_rebinds_a_parameter_passed_under_another_name()
