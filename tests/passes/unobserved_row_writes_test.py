# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A dump row nothing reads loses its fill and the scatter stores that land in it."""

import numpy as np

import dace
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock
from dace.transformation.passes.unobserved_row_writes import DropUnobservedRowWrites

N = dace.symbol("N")
M = dace.symbol("M")


def dump_row_sdfg(read_rows: str = "0:N") -> dace.SDFG:
    """``sink = zeros(N + 1, 4); sink[0:N] = c; sink[pos[i]] += v[i]; c = sink[read_rows]``, the row read into a
    symbol of the scatter's nested body (``pos = where(ok, x, N)``)."""
    sdfg = dace.SDFG(f"dump_row_{read_rows.replace(':', '_').replace(' ', '').replace('+', 'p')}")
    sdfg.add_array("pos", [M], dace.int64)
    sdfg.add_array("v", [M, 4], dace.float64)
    sdfg.add_array("c", [N + 1, 4], dace.float64)
    sdfg.add_transient("sink", [N + 1, 4], dace.float64)
    state = sdfg.add_state("init", is_start_block=True)
    state.add_mapped_tasklet(
        "dump_fill", {"t": "0:4"}, {}, "o = 0.0", {"o": dace.Memlet("sink[N, t]")}, external_edges=True
    )
    state.add_nedge(state.add_read("c"), state.add_write("sink"), dace.Memlet("c[0:N, 0:4] -> [0:N, 0:4]"))
    body = dace.SDFG("scatter_body")
    body.add_symbol("i", dace.int64)
    body.add_array("p", [M], dace.int64)
    body.add_array("vv", [M, 4], dace.float64)
    body.add_array("s", [N + 1, 4], dace.float64)
    read = body.add_state("read", is_start_block=True)
    store = body.add_state("store")
    body.add_edge(read, store, dace.InterstateEdge(assignments={"r": "p[i]"}))
    entry, exit_ = store.add_map("cols", {"t": "0:4"})
    tasklet = store.add_tasklet("add", {"a"}, {"b"}, "b = a")
    store.add_memlet_path(store.add_read("vv"), entry, tasklet, dst_conn="a", memlet=dace.Memlet("vv[i, t]"))
    store.add_memlet_path(
        tasklet, exit_, store.add_write("s"), src_conn="b", memlet=dace.Memlet("s[r, t]", wcr="lambda x, y: x + y")
    )
    state = sdfg.add_state_after(state, "scatter")
    outer_entry, outer_exit = state.add_map("scatter", {"i": "0:M"})
    nested = state.add_nested_sdfg(body, {"p", "vv"}, {"s"}, symbol_mapping={"i": "i", "M": "M", "N": "N"})
    state.add_memlet_path(state.add_read("pos"), outer_entry, nested, dst_conn="p", memlet=dace.Memlet("pos[0:M]"))
    state.add_memlet_path(state.add_read("v"), outer_entry, nested, dst_conn="vv", memlet=dace.Memlet("v[0:M, 0:4]"))
    state.add_memlet_path(
        nested,
        outer_exit,
        state.add_write("sink"),
        src_conn="s",
        memlet=dace.Memlet("sink[0:N + 1, 0:4]", wcr="lambda x, y: x + y", dynamic=True),
    )
    state = sdfg.add_state_after(state, "back")
    copy = f"sink[{read_rows}, 0:4] -> [{read_rows}, 0:4]"
    state.add_nedge(state.add_read("sink"), state.add_write("c"), dace.Memlet(copy))
    sdfg.validate()
    return sdfg


def scatter(c: np.ndarray, pos: np.ndarray, v: np.ndarray, rows: int) -> np.ndarray:
    sink = np.zeros((c.shape[0], 4))
    sink[: c.shape[0] - 1] = c[:-1]
    np.add.at(sink, pos, v)
    out = c.copy()
    out[:rows] = sink[:rows]
    return out


def test_a_dump_row_nobody_reads_loses_its_fill_and_its_stores():
    # Reproducer: cp2k_density_matrix_trs4's sink row 3n, where every invalid block product lands
    sdfg = dump_row_sdfg()
    assert DropUnobservedRowWrites().apply_pass(sdfg, {}) == 2
    assert DropUnobservedRowWrites().apply_pass(sdfg, {}) is None
    assert not any(isinstance(n, nodes.Tasklet) and n.label == "dump_fill" for n in sdfg.start_block.nodes())
    body = next(n.sdfg for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.NestedSDFG))
    blocks = [b for b in body.nodes() if isinstance(b, ConditionalBlock)]
    assert len(blocks) == 1 and "r" in blocks[0].branches[0][0].as_string
    n, m = 7, 40
    rng = np.random.default_rng(3)
    pos = rng.integers(0, n + 1, m).astype(np.int64)
    v = rng.random((m, 4))
    c = rng.random((n + 1, 4))
    want = scatter(c, pos, v, n)
    sdfg(pos=pos, v=v, c=c, N=n, M=m)
    assert np.allclose(c, want)


def test_a_dump_row_that_is_read_keeps_its_writes():
    sdfg = dump_row_sdfg("0:N + 1")
    assert DropUnobservedRowWrites().apply_pass(sdfg, {}) is None


if __name__ == "__main__":
    test_a_dump_row_nobody_reads_loses_its_fill_and_its_stores()
    test_a_dump_row_that_is_read_keeps_its_writes()
