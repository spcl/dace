# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""RecomputeIndexTables: an integer index table ``X[i] = base + i`` is recomputed at each gather that reads it."""

import numpy as np

import dace
from dace import dtypes
from dace.sdfg import nodes
from dace.transformation.passes.cpu_specialization.pipeline import cpu_specialize
from dace.transformation.passes.cpu_specialization.recompute_index_tables import RecomputeIndexTables

N = dace.symbol("N")
T = dace.symbol("T")


def table_gather_sdfg(name: str, base_written_after: bool, base_is_symbol: bool = False) -> dace.SDFG:
    """``X[i] = base + i`` in one map, ``out[j] = vol[X[j]]`` in the next; ``base`` is a container, optionally rewritten
    later, or a symbol."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("vol", [N], dace.float64)
    sdfg.add_array("base", [1], dace.int64)
    sdfg.add_array("out", [T], dace.float64)
    sdfg.add_array("X", [T], dace.int64, transient=True)
    sdfg.add_scalar("s", dace.int64, transient=True, lifetime=dtypes.AllocationLifetime.Automatic)
    state = sdfg.add_state()
    base, table = state.add_read("base"), state.add_access("X")
    entry, exit_ = state.add_map("table", {"i": "0:T"})
    iota = state.add_tasklet("iota", {}, {"o"}, "o = i")
    if base_is_symbol:
        add = state.add_tasklet("add", {"t"}, {"o"}, "o = B + t")
    else:
        add = state.add_tasklet("add", {"b", "t"}, {"o"}, "o = b + t")
    scalar = state.add_access("s")
    state.add_nedge(entry, iota, dace.Memlet())
    state.add_edge(iota, "o", scalar, None, dace.Memlet("s[0]"))
    state.add_edge(scalar, None, add, "t", dace.Memlet("s[0]"))
    if base_is_symbol:
        sdfg.add_symbol("B", dace.int64)
        state.remove_node(base)
    else:
        state.add_memlet_path(base, entry, add, dst_conn="b", memlet=dace.Memlet("base[0]"))
    state.add_memlet_path(add, exit_, table, src_conn="o", memlet=dace.Memlet("X[i]"))
    state.add_mapped_tasklet(
        "gather",
        {"j": "0:T"},
        {"x": dace.Memlet("X[j]"), "v": dace.Memlet("vol[0:N]")},
        "o = v[x]",
        {"o": dace.Memlet("out[j]")},
        input_nodes={"X": table},
        external_edges=True,
    )
    if base_written_after:
        result = next(n for n in state.data_nodes() if n.data == "out")
        rewrite = state.add_tasklet("rewrite", {"v"}, {"o"}, "o = 0")
        state.add_edge(result, None, rewrite, "v", dace.Memlet("out[0]"))
        state.add_edge(rewrite, "o", state.add_write("base"), None, dace.Memlet("base[0]"))
    sdfg.validate()
    return sdfg


# Reproducer: WarpX field gather kept 18 per-particle tables ``idx + arange(taps)`` and loaded every tap's index from
# them, so the gather stayed indirect: 0.80x numba on four cores, 1.28x with the tables recomputed
def test_an_index_table_is_recomputed_at_its_gather():
    sdfg = table_gather_sdfg("index_table_recomputed", False)
    cpu_specialize(sdfg)
    assert "X" not in sdfg.arrays
    vol = np.arange(32, dtype=np.float64) * 0.5
    out = np.zeros(8)
    sdfg(vol=vol, base=np.array([5], dtype=np.int64), out=out, N=32, T=8)
    assert np.array_equal(out, vol[5:13])


# Reproducer: blasst's key positions ``kv_start + arange(128)`` read no container, so the recomputation at the gather
# had no in-edge, left the gather's map, and the CPU finalize raised "Leftover nodes in queue"
def test_a_table_of_symbols_only_is_recomputed_inside_its_gather():
    sdfg = table_gather_sdfg("index_table_of_symbols", False, base_is_symbol=True)
    assert RecomputeIndexTables().apply_pass(sdfg, {}) == 1
    [state] = sdfg.states()
    [recompute] = [n for n in state.nodes() if isinstance(n, nodes.Tasklet) and n.label.endswith("_at_read")]
    assert state.scope_dict()[recompute].map.label == "gather_map"
    sdfg.validate()
    vol = np.arange(32, dtype=np.float64) * 0.5
    out = np.zeros(8)
    sdfg(vol=vol, base=np.array([0], dtype=np.int64), out=out, N=32, T=8, B=5)
    assert np.array_equal(out, vol[5:13])


def test_a_table_whose_input_is_rewritten_in_the_state_stays():
    """A second write of ``base`` in the state could land between the table and the gather: the table stays."""
    sdfg = table_gather_sdfg("index_table_kept", True)
    cpu_specialize(sdfg)
    assert "X" in sdfg.arrays


def test_a_table_a_map_exit_only_orders_is_left_alone():
    # Reproducer: cp2k_density_matrix_trs4's CPU finalize raised TypeError ('NoneType' object is not subscriptable)
    # on its diag_rows table, whose one access node's one in-edge is an empty ordering edge out of a map exit
    sdfg = dace.SDFG("table_ordered_only")
    sdfg.add_array("out", [T], dace.int64)
    sdfg.add_array("X", [T], dace.int64, transient=True)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("fill", {"i": "0:T"})
    iota = state.add_tasklet("iota", {}, {"o"}, "o = i")
    state.add_nedge(entry, iota, dace.Memlet())
    state.add_memlet_path(iota, exit_, state.add_write("out"), src_conn="o", memlet=dace.Memlet("out[i]"))
    table = state.add_access("X")
    state.add_nedge(exit_, table, dace.Memlet())
    sdfg.validate()
    before = sdfg.to_json()
    assert RecomputeIndexTables().apply_pass(sdfg, {}) is None
    assert sdfg.to_json() == before


if __name__ == "__main__":
    test_an_index_table_is_recomputed_at_its_gather()
    test_a_table_of_symbols_only_is_recomputed_inside_its_gather()
    test_a_table_whose_input_is_rewritten_in_the_state_stays()
    test_a_table_a_map_exit_only_orders_is_left_alone()
