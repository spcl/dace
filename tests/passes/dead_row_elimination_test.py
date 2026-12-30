# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""EliminateDeadStores (row case): rows of a transient nothing reads lose their fills, shrink out of maps and fills,
and guard the stores a run-time index sends there."""

import numpy as np
import pytest

import dace
from dace.libraries.standard.nodes.fill.node import FillLibraryNode
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock
from dace.transformation.passes.canonicalize.dead_stores import EliminateDeadStores

N = dace.symbol("N")
M = dace.symbol("M")


def dump_row_sdfg(read_rows: str = "0:N", second_row: str | None = None) -> dace.SDFG:
    """``sink = zeros(N + 1, 4); sink[0:N] = c; sink[pos[i]] += v[i]; c = sink[read_rows]``, the row read into a
    symbol of the scatter's nested body (``pos = where(ok, x, N)``)."""
    sdfg = dace.SDFG(f"dump_row_{read_rows.replace(':', '_').replace(' ', '').replace('+', 'p')}_{second_row is None}")
    sdfg.add_array("pos", [M], dace.int64)
    sdfg.add_array("v", [M, 4], dace.float64)
    sdfg.add_symbol("N", dace.int32)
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
    if second_row is not None:
        # A second store of the same state, at another row
        second = store.add_tasklet("put", {}, {"b"}, "b = 1.0")
        store.add_edge(second, "b", store.add_write("s"), None, dace.Memlet(f"s[{second_row}, 0]"))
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
    assert EliminateDeadStores().apply_pass(sdfg, {}) == 2
    assert EliminateDeadStores().apply_pass(sdfg, {}) is None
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
    before = sdfg.to_json()
    assert EliminateDeadStores().apply_pass(sdfg, {}) is None
    assert sdfg.to_json() == before


def fill_then_read(fill: str, read: str, transient: bool = True) -> dace.SDFG:
    """``sink[fill] = 1`` over a map ``i``, then ``c[read] = sink[read]``."""
    sdfg = dace.SDFG("rows_" + "".join(ch if ch.isalnum() else "_" for ch in fill + read) + str(transient))
    sdfg.add_symbol("N", dace.int32)
    sdfg.add_array("c", [N + 1, 4], dace.float64)
    sdfg.add_array("sink", [N + 1, 4], dace.float64, transient=transient)
    state = sdfg.add_state("fill", is_start_block=True)
    state.add_mapped_tasklet(
        "ones", {"i": "0:N", "t": "0:4"}, {}, "o = 1.0", {"o": dace.Memlet(f"sink[{fill}, t]")}, external_edges=True
    )
    state = sdfg.add_state_after(state, "back")
    state.add_nedge(state.add_read("sink"), state.add_write("c"), dace.Memlet(f"sink[{read}, 0:4] -> [{read}, 0:4]"))
    sdfg.validate()
    return sdfg


def map_range(sdfg: dace.SDFG) -> str:
    return next(str(n.map.range) for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry))


def test_a_map_writing_an_affine_row_runs_over_the_live_rows_alone():
    sdfg = fill_then_read("i + 1", "2:N")
    assert EliminateDeadStores().apply_pass(sdfg, {}) == 1
    assert map_range(sdfg) == "1:N - 1, 0:4"
    assert EliminateDeadStores().apply_pass(sdfg, {}) is None
    n = 6
    c = np.zeros((n + 1, 4))
    sdfg(c=c, N=n)
    assert np.allclose(c[2:n], 1.0) and np.allclose(c[:2], 0.0) and np.allclose(c[n], 0.0)


def test_a_map_into_rows_all_read_or_a_non_transient_is_kept():
    assert EliminateDeadStores().apply_pass(fill_then_read("i", "0:N"), {}) is None
    assert EliminateDeadStores().apply_pass(fill_then_read("i + 1", "2:N", transient=False), {}) is None


def test_a_fill_node_fills_the_live_rows_alone():
    sdfg = dace.SDFG("rows_fill_node")
    sdfg.add_symbol("N", dace.int32)
    sdfg.add_array("c", [4, N + 1], dace.float64)
    sdfg.add_transient("sink", [4, N + 1], dace.float64)
    state = sdfg.add_state("fill", is_start_block=True)
    fill = FillLibraryNode("fill", value=2.0)
    state.add_node(fill)
    state.add_edge(
        fill, FillLibraryNode.OUTPUT_CONNECTOR_NAME, state.add_write("sink"), None, dace.Memlet("sink[0:4, 1:N + 1]")
    )
    state = sdfg.add_state_after(state, "back")
    state.add_nedge(state.add_read("sink"), state.add_write("c"), dace.Memlet("sink[0:4, 1:N] -> [0:4, 1:N]"))
    sdfg.validate()
    # Live rows lie along the second axis here
    assert EliminateDeadStores().apply_pass(sdfg, {}) == 1
    edge = next(e for s in sdfg.states() for e in s.edges() if e.src is fill)
    assert str(edge.data.subset) == "0:4, 1:N"
    assert EliminateDeadStores().apply_pass(sdfg, {}) is None
    n = 5
    c = np.zeros((4, n + 1))
    sdfg(c=c, N=n)
    assert np.allclose(c[:, 1:n], 2.0) and np.allclose(c[:, n], 0.0) and np.allclose(c[:, 0], 0.0)


def test_a_fill_of_the_whole_array_stays_whole():
    # Reproducer: polybench adi's np.zeros fills of v, p and q, read only inside their boundary rows, shrank
    # along different axes and no longer fused into one parallel map
    sdfg = dace.SDFG("rows_whole_fill")
    sdfg.add_array("c", [N, N], dace.float64)
    sdfg.add_transient("sink", [N, N], dace.float64)
    state = sdfg.add_state("fill", is_start_block=True)
    state.add_mapped_tasklet(
        "zeros", {"i": "0:N", "j": "0:N"}, {}, "o = 0.0", {"o": dace.Memlet("sink[i, j]")}, external_edges=True
    )
    state = sdfg.add_state_after(state, "back")
    state.add_nedge(state.add_read("sink"), state.add_write("c"), dace.Memlet("sink[1:N - 1, 0:N] -> [1:N - 1, 0:N]"))
    sdfg.validate()
    before = sdfg.to_json()
    assert EliminateDeadStores().apply_pass(sdfg, {}) is None
    assert sdfg.to_json() == before


def test_a_map_computing_the_whole_array_runs_over_the_read_columns_alone():
    # Reproducer: tmp[i, j] = 2 * a[i, j] over all four columns, out[i] = tmp[i, 0]: the whole-array rule kept the
    # three dead columns, which then ran as an inner map of the fused kernel
    @dace.program
    def dead_columns(a: dace.float64[N, 4], out: dace.float64[N]):
        tmp = np.empty((N, 4), dtype=np.float64)
        for i, j in dace.map[0:N, 0:4]:
            tmp[i, j] = a[i, j] * 2.0
        for i in dace.map[0:N]:
            out[i] = tmp[i, 0]

    sdfg = dead_columns.to_sdfg(simplify=True)
    assert EliminateDeadStores().apply_pass(sdfg, {}) == 1
    entry = next(
        n for n, parent in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry) and len(n.map.params) == 2
    )
    assert str(entry.map.range[1][0]) == "0" and str(entry.map.range[1][1]) == "0"
    a = np.random.rand(7, 4)
    out = np.zeros(7)
    sdfg(a=a, out=out, N=7)
    assert np.allclose(out, 2.0 * a[:, 0])


def test_a_map_runs_over_a_symbolic_read_half_alone():
    # Reproducer: out[0:N // 2] = tmp[0:N // 2] left tmp's producer over 0:N: N // 2 - 1 <= N - 1 holds for a
    # nonnegative extent N (the canonical contract), which sympy does not derive through the floor
    @dace.program
    def read_half(a: dace.float64[N], out: dace.float64[N]):
        tmp = np.empty_like(a)
        for i in dace.map[0:N]:
            tmp[i] = a[i] * 2.0
        for i in dace.map[0 : N // 2]:
            out[i] = tmp[i]

    sdfg = read_half.to_sdfg(simplify=True)
    assert EliminateDeadStores().apply_pass(sdfg, {}) == 1
    ends = sorted(str(n.map.range[0][1]) for n, parent in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry))
    assert ends == ["py_floor(N, 2) - 1"] * 2
    a = np.random.rand(7)
    out = np.zeros(7)
    sdfg(a=a, out=out, N=7)
    assert np.allclose(out[:3], 2.0 * a[:3]) and np.allclose(out[3:], 0.0)


@pytest.mark.parametrize("through", ["assignment", "condition"])
def test_a_row_an_interstate_edge_reads_is_kept(through: str):
    """``t[N] = 7; c[0:N] = t[0:N]``, then ``k = t[N]`` on an interstate edge or ``if t[N] > 0`` reads row ``N``
    outside every dataflow read: control flow reads count as the whole array."""
    sdfg = dace.SDFG(f"rows_interstate_{through}")
    sdfg.add_symbol("N", dace.int32)
    sdfg.add_array("c", [N + 1], dace.float64)
    sdfg.add_array("out", [1], dace.float64)
    sdfg.add_transient("t", [N + 1], dace.float64)
    state = sdfg.add_state("init", is_start_block=True)
    seven = state.add_tasklet("seven", {}, {"o"}, "o = 7.0")
    state.add_edge(seven, "o", state.add_write("t"), None, dace.Memlet("t[N]"))
    state.add_mapped_tasklet("row", {"i": "0:N"}, {}, "o = 1.0", {"o": dace.Memlet("t[i]")}, external_edges=True)
    back = sdfg.add_state_after(state, "back")
    back.add_nedge(back.add_read("t"), back.add_write("c"), dace.Memlet("t[0:N] -> [0:N]"))
    store = dace.SDFGState("store")
    if through == "assignment":
        sdfg.add_symbol("k", dace.float64)
        sdfg.add_node(store)
        sdfg.add_edge(back, store, dace.InterstateEdge(assignments={"k": "t[N]"}))
        code = "o = k"
    else:
        branch = ConditionalBlock("if_row")
        sdfg.add_node(branch)
        sdfg.add_edge(back, branch, dace.InterstateEdge())
        body = dace.sdfg.state.ControlFlowRegion("then", sdfg=sdfg, parent=branch)
        body.add_node(store, is_start_block=True)
        branch.add_branch(dace.properties.CodeBlock("t[N] > 0"), body)
        code = "o = 7.0"
    write = store.add_tasklet("write", {}, {"o"}, code)
    store.add_edge(write, "o", store.add_write("out"), None, dace.Memlet("out[0]"))
    sdfg.validate()
    before = sdfg.to_json()
    assert EliminateDeadStores().apply_pass(sdfg, {}) is None
    assert sdfg.to_json() == before
    out = np.zeros(1)
    sdfg(c=np.zeros(5), out=out, N=4)
    assert out[0] == 7.0


def test_a_store_state_at_two_rows_is_left_unguarded():
    # Reproducer: comparing the store rows r and 0 as lengths (both positive) made sympy raise "Inconsistent
    # assumptions", the bug class extended ead9510dba fixed in DropUnobservedRowWrites
    sdfg = dump_row_sdfg(second_row="0")
    assert EliminateDeadStores().apply_pass(sdfg, {}) == 1  # the dump row's fill alone
    body = next(n.sdfg for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.NestedSDFG))
    assert not any(isinstance(b, ConditionalBlock) for b in body.nodes())


@dace.program
def branch_writes_a_dead_column(a: dace.float64[N], b: dace.float64[N]):
    t = np.empty((N, 2))
    for i in dace.map[0:N]:
        if a[i] > 0:
            t[i, 0] = a[i] * 2
            t[i, 1] = a[i] * 3
        else:
            t[i, 0] = a[i]
            t[i, 1] = -a[i]
    b[:] = t[:, 0] + 1


@dace.program
def branch_reads_its_dead_column(a: dace.float64[N], b: dace.float64[N]):
    t = np.empty((N, 2))
    for i in dace.map[0:N]:
        if a[i] > 0:
            t[i, 1] = a[i] * 3
            t[i, 0] = t[i, 1] * 2
        else:
            t[i, 1] = -a[i]
            t[i, 0] = t[i, 1]
    b[:] = t[:, 0] + 1


def tasklet_codes(sdfg: dace.SDFG) -> list[str]:
    return [n.code.as_string for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.Tasklet)]


def test_a_dead_column_a_nested_branch_stores_goes():
    """Reproducer: a map body's ``if`` stores ``t[i, 1]`` in both branches while only ``t[:, 0]`` is read; the
    nested SDFG's stores stayed because only a single-row store state was handled (by a guard)."""
    from dace.transformation.passes.canonicalize.pipeline import canonicalize

    sdfg = branch_writes_a_dead_column.to_sdfg()
    canonicalize(sdfg)
    codes = tasklet_codes(sdfg)
    assert not any("dace.float64(3)" in code or "- __in" in code for code in codes), codes
    a = np.random.default_rng(0).random(6) - 0.5
    b = np.zeros(6)
    sdfg(a=a, b=b, N=6)
    assert np.allclose(b, np.where(a > 0, 2 * a, a) + 1)


def test_a_column_the_nest_reads_keeps_its_stores():
    from dace.transformation.passes.canonicalize.pipeline import canonicalize

    sdfg = branch_reads_its_dead_column.to_sdfg()
    canonicalize(sdfg)
    a = np.random.default_rng(0).random(6) - 0.5
    b = np.zeros(6)
    sdfg(a=a, b=b, N=6)
    assert np.allclose(b, np.where(a > 0, 6 * a, -a) + 1)


@dace.program
def nest_reads_one_column(a: dace.float64[N, 4], b: dace.float64[N]):
    t = np.empty((N, 4))
    for i in dace.map[0:N]:
        for j in range(4):
            t[i, j] = a[i, j] * (j + 1)
    b[:] = t[:, 2]


def test_a_collapsed_nest_runs_over_the_read_column_alone():
    """Reproducer: the row rule ran before fusion and collapse, when ``t[i, j]`` was a loop inside a map; the
    collapsed map then computed all four columns of ``t`` though only ``t[:, 2]`` is read."""
    from dace.transformation.passes.canonicalize.pipeline import canonicalize

    sdfg = nest_reads_one_column.to_sdfg()
    canonicalize(sdfg)
    entries = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry)]
    assert sum(entry.map.range.num_elements() for entry in entries) == N, [e.map.range for e in entries]
    a = np.random.default_rng(0).random((6, 4))
    b = np.zeros(6)
    sdfg(a=a, b=b, N=6)
    assert np.allclose(b, a[:, 2] * 3)


@dace.program
def recurrence_feeds_a_dead_column(a: dace.float64[N], b: dace.float64[N]):
    t = np.empty((N, 2))
    t[0, 0] = a[0]
    t[0, 1] = a[0]
    for i in range(1, N):
        t[i, 0] = t[i - 1, 0] + a[i]
        t[i, 1] = t[i - 1, 1] * a[i]
    b[:] = t[:, 0]


@dace.program
def recurrence_column_read_at_the_end(a: dace.float64[N], b: dace.float64[N], c: dace.float64[1]):
    t = np.empty((N, 2))
    t[0, 0] = a[0]
    t[0, 1] = a[0]
    for i in range(1, N):
        t[i, 0] = t[i - 1, 0] + a[i]
        t[i, 1] = t[i - 1, 1] * a[i]
    b[:] = t[:, 0]
    c[0] = t[N - 1, 1]


def test_a_column_only_its_own_recurrence_reads_goes():
    """Reproducer: ``t[i, 1] = t[i - 1, 1] * a[i]`` reads only itself, yet its read (at the loop variable, which the
    pass took for undecidable on every axis) kept column 1 live."""
    from dace.transformation.passes.canonicalize.pipeline import canonicalize

    sdfg = recurrence_feeds_a_dead_column.to_sdfg()
    canonicalize(sdfg)
    assert not any("*" in code for code in tasklet_codes(sdfg)), tasklet_codes(sdfg)
    a = np.random.default_rng(0).random(6) + 0.5
    b = np.zeros(6)
    sdfg(a=a, b=b, N=6)
    assert np.allclose(b, np.cumsum(a))


def test_a_recurrence_column_read_after_the_loop_stays():
    from dace.transformation.passes.canonicalize.pipeline import canonicalize

    sdfg = recurrence_column_read_at_the_end.to_sdfg()
    canonicalize(sdfg)
    a = np.random.default_rng(0).random(6) + 0.5
    b = np.zeros(6)
    c = np.zeros(1)
    sdfg(a=a, b=b, c=c, N=6)
    assert np.allclose(b, np.cumsum(a))
    assert np.allclose(c[0], np.prod(a))


@dace.program
def scratch_row_read_at_its_end(a: dace.float64[N, N], out: dace.float64[N]):
    for i in range(N):
        tmp = np.empty([N], dtype=np.float64)
        for j in range(N):
            tmp[j] = a[i, j] * 2.0
        out[i] = tmp[N - 1]


def test_a_scratch_row_read_at_one_element_computes_that_element_alone():
    """Reproducer (tsvc s257 shape): the inner map wrote all of ``tmp`` though only ``tmp[N - 1]`` is read: the row
    rule shrank top-level maps only, and asked ``N - 1 >= 0`` of rows that a read of ``tmp[N - 1]`` already bounds."""
    from dace.transformation.passes.canonicalize.pipeline import canonicalize

    sdfg = scratch_row_read_at_its_end.to_sdfg()
    canonicalize(sdfg)
    entries = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry)]
    assert sum(entry.map.range.num_elements() for entry in entries) == N, [e.map.range for e in entries]
    assert all(desc.total_size == 1 for desc in sdfg.arrays.values() if desc.transient)
    a = np.random.default_rng(0).random((6, 6))
    out = np.zeros(6)
    sdfg(a=a, out=out, N=6)
    assert np.allclose(out, a[:, -1] * 2.0)


def clamped_hull_read() -> dace.SDFG:
    """``sink[i] = a[i]`` over ``0:N``, read at the hull of two clamped windows that facts make all of ``0:N``."""
    sdfg = dace.SDFG("clamped_hull_read")
    sdfg.add_symbol("r", dace.int64)
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("c", [N], dace.float64)
    sdfg.add_array("sink", [N], dace.float64, transient=True)
    sdfg.set_symbol_predicates("N", frozenset({dace.symbolic.Predicate.POSITIVE}))
    sdfg.set_symbol_predicates("r", frozenset({dace.symbolic.Predicate.NONNEGATIVE}))
    state = sdfg.add_state("fill", is_start_block=True)
    state.add_mapped_tasklet(
        "copy", {"i": "0:N"}, {"x": dace.Memlet("a[i]")}, "o = x", {"o": dace.Memlet("sink[i]")}, external_edges=True
    )
    state = sdfg.add_state_after(state, "back")
    rows = "Min(N - 1, Max(0, -r)):Min(N - 1, Max(0, N + r - 1)) + 1"
    state.add_nedge(state.add_read("sink"), state.add_write("c"), dace.Memlet(f"sink[{rows}] -> [{rows}]"))
    sdfg.validate()
    return sdfg


def test_clamped_reads_that_cover_the_whole_array_leave_the_map_range_as_written():
    sdfg = clamped_hull_read()
    assert EliminateDeadStores().apply_pass(sdfg, {}) is None
    assert map_range(sdfg) == "0:N"


if __name__ == "__main__":
    test_a_dump_row_nobody_reads_loses_its_fill_and_its_stores()
    test_a_dump_row_that_is_read_keeps_its_writes()
    test_a_map_writing_an_affine_row_runs_over_the_live_rows_alone()
    test_a_map_into_rows_all_read_or_a_non_transient_is_kept()
    test_a_fill_node_fills_the_live_rows_alone()
    test_a_fill_of_the_whole_array_stays_whole()
    test_a_map_computing_the_whole_array_runs_over_the_read_columns_alone()
    test_a_map_runs_over_a_symbolic_read_half_alone()
    test_a_row_an_interstate_edge_reads_is_kept("assignment")
    test_a_row_an_interstate_edge_reads_is_kept("condition")
    test_a_store_state_at_two_rows_is_left_unguarded()
    test_a_dead_column_a_nested_branch_stores_goes()
    test_a_column_the_nest_reads_keeps_its_stores()
    test_a_collapsed_nest_runs_over_the_read_column_alone()
    test_a_column_only_its_own_recurrence_reads_goes()
    test_a_recurrence_column_read_after_the_loop_stays()
    test_a_scratch_row_read_at_one_element_computes_that_element_alone()
    test_clamped_reads_that_cover_the_whole_array_leave_the_map_range_as_written()
