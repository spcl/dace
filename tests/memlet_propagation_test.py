# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import itertools

import numpy as np
import pytest
import sympy

import dace
from dace.sdfg.propagation import (
    ascending_range,
    propagate_memlet,
    propagate_memlets_sdfg,
    propagate_memlets_state,
    propagate_subset,
)
from dace.sdfg.state import SymbolResolver
from dace.symbolic import Facts, same_value


def test_conditional():

    @dace.program
    def conditional(in1, out):
        for i in dace.map[0:10]:
            if i >= 1:
                out[i] = in1[i - 1]
            else:
                out[i] = in1[i]

    inp = np.random.rand(10)
    outp = np.zeros((10,))
    conditional(inp, outp)
    expected = inp.copy()
    expected[1:] = inp[0:-1]
    assert np.allclose(outp, expected)


def test_conditional_nested():

    @dace.program
    def conditional(in1, out):
        for i in dace.map[0:10]:
            if i >= 1:
                out[i] = in1[i - 1]
            else:
                out[i] = in1[i]

    @dace.program
    def nconditional(in1, out):
        conditional(in1, out)

    inp = np.random.rand(10)
    outp = np.zeros((10,))
    nconditional(inp, outp)
    expected = inp.copy()
    expected[1:] = inp[0:-1]
    assert np.allclose(outp, expected)


def test_runtime_conditional():

    @dace.program
    def rconditional(in1, out, mask):
        for i in dace.map[0:10]:
            if mask[i] > 0:
                out[i] = in1[i - 1]
            else:
                out[i] = in1[i]

    inp = np.random.rand(10)
    mask = np.ones((10,))
    mask[0] = 0
    outp = np.zeros((10,))
    rconditional(inp, outp, mask)
    expected = inp.copy()
    expected[1:] = inp[0:-1]
    assert np.allclose(outp, expected)


S = dace.symbol("S")
S1 = dace.symbol("S1")
S2 = dace.symbol("S2")


@dace.program
def tasklet_in_nested_sdfg(
    a: dace.float64[S, S],
    b: dace.float64[S, S],
    offset1: dace.int64,
    offset2: dace.int64,
):
    for i, j in dace.map[S1:S2:1, S1:S2:1] @ dace.dtypes.ScheduleType.Sequential:
        a[i + offset1, j + offset2] = ((1.5 * b[i + offset1, j + offset2]) + (2.0 * a[i + offset1, j + offset2])) / 3.5


def test_nsdfg_memlet_propagation():
    sdfg = tasklet_in_nested_sdfg.to_sdfg(simplify=False)
    propagate_memlets_sdfg(sdfg)

    for n, g in sdfg.all_nodes_recursive():
        if isinstance(n, dace.SDFGState):
            propagate_memlets_state(n.sdfg, n)


def test_nsdfg_memlet_propagation_with_one_sparse_dimension():
    N = dace.symbol("N")
    M = dace.symbol("M")

    @dace.program
    def sparse(A: dace.float32[M, N], ind: dace.int32[M, N]):
        for i, j in dace.map[0:M, 0:N]:
            A[i, ind[i, j]] += 1

    sdfg = sparse.to_sdfg(simplify=False)
    propagate_memlets_sdfg(sdfg)

    # Verify all memlet subsets and volumes in the main state of the program, i.e. around the NSDFG.
    map_state = next(itertools.islice(sdfg.states(), 1, None))
    i = dace.symbol("i")
    j = dace.symbol("j")

    outer_in = map_state.edges()[0].data
    if outer_in.volume != M * N:
        raise RuntimeError("Expected a volume of M*N on the outer input memlet")
    if not same_value(outer_in.subset[0], (0, M - 1, 1)) or not same_value(outer_in.subset[1], (0, N - 1, 1)):
        raise RuntimeError("Expected subset of outer in memlet to be [0:M, 0:N], found " + str(outer_in.subset))

    # Symbols minted here carry the default dtype, which is part of a symbol's identity; the SDFG's
    # map parameters carry the inferred one. Only the values they stand for are being compared.
    inner_in = map_state.edges()[1].data
    if inner_in.volume != 1:
        raise RuntimeError("Expected a volume of 1 on the inner input memlet")
    if not same_value(inner_in.subset[0], (i, i, 1)) or not same_value(inner_in.subset[1], (j, j, 1)):
        raise RuntimeError("Expected subset of inner in memlet to be [i, j], found " + str(inner_in.subset))

    inner_out = map_state.edges()[2].data
    if inner_out.volume != 1:
        raise RuntimeError("Expected a volume of 1 on the inner output memlet")
    if inner_out.subset[0] != (i, i, 1) or inner_out.subset[1] != (0, N - 1, 1):
        raise RuntimeError("Expected subset of inner out memlet to be [i, 0:N], found " + str(inner_out.subset))

    outer_out = map_state.edges()[3].data
    if outer_out.volume != M * N:
        raise RuntimeError("Expected a volume of M*N on the outer output memlet")
    if not same_value(outer_out.subset[0], (0, M - 1, 1)) or not same_value(outer_out.subset[1], (0, N - 1, 1)):
        raise RuntimeError("Expected subset of outer out memlet to be [0:M, 0:N], found " + str(outer_out.subset))


def test_nested_conditional_in_loop_in_map():
    N = dace.symbol("N")
    M = dace.symbol("M")

    @dace.program
    def nested_conditional_in_loop_in_map(A: dace.float64[M, N]):
        for i in dace.map[0:M]:
            for j in range(2, N, 1):
                if A[0][0]:
                    A[i, j] = 1
                else:
                    A[i, j] = 2
                A[i, j] = A[i, j] * A[i, j]

    sdfg = nested_conditional_in_loop_in_map.to_sdfg(simplify=True)
    dace.propagate_memlets_sdfg(sdfg)

    # Verify that the memlet propagation works correctly
    i = dace.symbol("i")
    state = sdfg.source_nodes()[0]
    rnode = state.source_nodes()[0]
    # Input memlets for A should be [0:M, 2:N] (immediately outside of nested SDFG should be [0:i+1, 0:N])
    out_edges = state.out_edges(rnode)
    assert len(out_edges) == 1
    assert out_edges[0].data.subset.ranges == [(0, M - 1, 1), (0, N - 1, 1)]
    nsdfg_node = next(n for n in state.nodes() if isinstance(n, dace.nodes.NestedSDFG))
    assert state.in_edges(nsdfg_node)[0].data.subset.ranges == [(0, i, 1), (0, N - 1, 1)]
    # Output memlets for A should be [0:M, 2:N] (immediately outside of nested SDFG should be [i, 2:N])
    wnode = state.sink_nodes()[0]
    in_edges = state.in_edges(wnode)
    assert len(in_edges) == 1
    assert in_edges[0].data.subset.ranges == [(0, M - 1, 1), (2, N - 1, 1)]
    assert state.out_edges(nsdfg_node)[0].data.subset.ranges == [(i, i, 1), (2, N - 1, 1)]

    N = 20
    M = 20
    a_test = np.zeros((M, N), dtype=np.float64)
    sdfg(a_test, M=M, N=N)
    a_valid = np.zeros((M, N), dtype=np.float64)
    for i in range(M):
        for j in range(2, N, 1):
            a_valid[i, j] = 4.0

    assert np.allclose(a_test, a_valid)


def test_union_around_loop_does_not_assume_it_runs():
    """A read before a loop that may not run stays covered: the bound is ``Max(1, N - 1)``."""
    N = dace.symbol("N")
    M = dace.symbol("M")

    @dace.program
    def read_before_loop(A: dace.float64[M], B: dace.float64[M]):
        for i in dace.map[0:M]:
            s = A[1]
            for j in range(2, N):
                s += A[j]
            B[i] = s

    sdfg = read_before_loop.to_sdfg(simplify=True)
    propagate_memlets_sdfg(sdfg)

    state, nsdfg_node = next((s, n) for s in sdfg.states() for n in s.nodes() if isinstance(n, dace.nodes.NestedSDFG))
    (edge,) = [e for e in state.in_edges(nsdfg_node) if e.data.data == "A"]
    assert edge.data.subset.ranges == [(1, sympy.Max(1, N - 1), 1)], edge.data.subset


def test_strided_write_keeps_the_multiplier():
    """``C[2 * i]`` covers every second element, not the first ``N``.

    A single-element access has ``re - rb + 1 == 1``, which equals the stride of a unit-stride map
    range, and ``2 * i`` at a zero map begin starts where the map range starts. Both halves of the
    ``i:i+stride`` special case in :class:`~dace.sdfg.propagation.AffineSMemlet` therefore hold for
    an access it was never meant to cover, and returning the map range verbatim drops the
    multiplier -- an under-approximated write set, which is unsound.
    """
    N = dace.symbol("N")

    @dace.program
    def strided_write(A: dace.float64[2 * N], C: dace.float64[2 * N]):
        for i in dace.map[0:N]:
            with dace.tasklet:
                a << A[2 * i]
                c >> C[2 * i]
                c = a

    sdfg = strided_write.to_sdfg(simplify=False)
    propagate_memlets_sdfg(sdfg)

    state = next(s for s in sdfg.states() if any(isinstance(n, dace.sdfg.nodes.MapExit) for n in s.nodes()))
    out_edge = next(
        e
        for e in state.edges()
        if isinstance(e.src, dace.sdfg.nodes.MapExit)
        and isinstance(e.dst, dace.sdfg.nodes.AccessNode)
        and e.dst.data == "C"
    )
    out = out_edge.data

    assert out.subset.ranges == [(0, 2 * N - 2, 2)], out.subset
    assert out.subset.num_elements() == N, out.subset.num_elements()
    # The written elements must be inside the propagated set; the bug put 2*N-2 outside it.
    # The element is written inside the map, so the map runs
    facts = SymbolResolver().facts_at(state, out_edge.src)
    assert out.subset.covers(dace.subsets.Range([(2 * N - 2, 2 * N - 2, 1)]), facts)


def test_a_supplied_symbol_table_propagates_what_the_derived_one_does():
    """``propagate_memlet`` derives the scope's symbols itself, which walks every descriptor in the
    SDFG. Callers propagating several memlets through ONE scope node hand it the table instead, so
    the two paths have to agree -- a table that differed would silently widen or narrow the outer
    subset of every edge such a caller builds.
    """
    N = dace.symbol("N")

    @dace.program
    def scaled(a: dace.float64[N], out: dace.float64[N]):
        for i in dace.map[0:N]:
            out[i] = a[i] * 2.0

    sdfg = scaled.to_sdfg(simplify=False)
    state = next(s for s in sdfg.states() if any(isinstance(n, dace.nodes.MapEntry) for n in s.nodes()))
    entry = next(n for n in state.nodes() if isinstance(n, dace.nodes.MapEntry))
    edge = next(e for e in state.out_edges(entry) if not e.data.is_empty())

    derived = propagate_memlet(state, edge.data, entry, True)
    supplied = propagate_memlet(
        state, edge.data, entry, True, defined_variables=state.symbols_defined_at(entry).keys() | sdfg.constants.keys()
    )
    assert derived.subset == supplied.subset, (derived, supplied)
    assert derived.volume == supplied.volume, (derived, supplied)


def test_a_strided_range_keeps_the_dtype_of_its_bound_symbols():
    """The last index of a strided map range is built from the bound symbols, never re-parsed from text: the range
    end ``S + 4*py_floor(E - S - 1, 4)`` is the last ``i`` the map visits."""
    S = dace.symbol("S", dace.uint32)
    E = dace.symbol("E", dace.uint32)
    sdfg = dace.SDFG("strided_uint_bounds")
    sdfg.add_symbol("S", dace.uint32)
    sdfg.add_symbol("E", dace.uint32)
    sdfg.add_array("A", [E * E], dace.float64)
    sdfg.add_array("B", [E], dace.float64)
    state = sdfg.add_state()
    square = dace.symbol("i", dace.uint32) ** 2
    state.add_mapped_tasklet(
        "gather",
        {"i": dace.subsets.Range([(S, E - 1, 4)])},
        {"a": dace.Memlet(data="A", subset=dace.subsets.Range([(square, square, 1)]))},
        "b = a",
        {"b": dace.Memlet("B[i]")},
        external_edges=True,
    )
    propagate_memlets_sdfg(sdfg)
    outer = next(e.data for e in state.edges() if isinstance(e.dst, dace.sdfg.nodes.MapEntry))
    last = S + 4 * dace.symbolic.py_floor(E - S - 1, 4)
    assert outer.subset == dace.subsets.Range([(S**2, last**2, 1)]), outer.subset
    sdfg.validate()


def test_a_nested_symbol_named_like_an_outer_one_widens_the_border_memlet():
    """The nest assigns its own ``k``; the parent's ``k`` (assigned before the nest) never reaches it, because the
    nest maps no symbols. The border memlet must not name ``k``: it covers the whole array."""
    inner = dace.SDFG("writes_at_own_k")
    inner.add_array("a", [10], dace.float64)
    inner.add_symbol("k", dace.int64)
    first = inner.add_state("first", is_start_block=True)
    write = inner.add_state("write")
    inner.add_edge(first, write, dace.InterstateEdge(assignments={"k": "3"}))
    tasklet = write.add_tasklet("one", {}, {"o": None}, "o = 1.0")
    write.add_edge(tasklet, "o", write.add_write("a"), None, dace.Memlet("a[k]"))

    sdfg = dace.SDFG("outer_k")
    sdfg.add_array("a", [10], dace.float64)
    sdfg.add_symbol("k", dace.int64)
    start = sdfg.add_state("start", is_start_block=True)
    host = sdfg.add_state("host")
    sdfg.add_edge(start, host, dace.InterstateEdge(assignments={"k": "5"}))
    nest = host.add_nested_sdfg(inner, {}, {"a": None}, symbol_mapping={})
    host.add_edge(nest, "a", host.add_write("a"), None, dace.Memlet("a[0:10]"))

    propagate_memlets_sdfg(sdfg)

    (border,) = host.out_edges(nest)
    assert border.data.subset == dace.subsets.Range([(0, 9, 1)])


def test_undefined_symbol_propagation():
    """A subset over a symbol undefined outside the scope (e.g. one a nested scope assigns) propagates to the whole
    array, whether the undefined name is given as a string or as a symbol; a defined one propagates exactly (#2293)."""
    N = dace.symbol("N")
    k = dace.symbol("k")
    array = dace.data.Array(dace.float64, [20])
    map_range = dace.subsets.Range([(0, N - 1, 1)])
    facts = dace.symbolic.Facts.none()

    for undefined_variables in ({"k"}, {k}):
        propagated = propagate_subset(
            [dace.Memlet("A[i + k]")], array, ["i"], map_range, facts, undefined_variables=undefined_variables
        )
        assert propagated == dace.Memlet("A[0:20]", volume=N), propagated

    propagated = propagate_subset([dace.Memlet("A[i + k]")], array, ["i"], map_range, facts)
    assert propagated == dace.Memlet("A[k:N + k]", volume=N), propagated


def test_typed_parameter_symbol():
    """A memlet may spell a map parameter with a symbol of another dtype (e.g., a typed loop variable).

    Symbols compare by dtype, so without reconciling the two, the patterns see a parameter-independent
    access. Through a range bounded by scope-local symbols (dynamic map inputs), that access was then
    propagated to the map range itself, leaking the scope-local bounds into the outer memlet.
    """
    N = dace.symbol("N")
    i = dace.symbol("i")
    j = dace.symbol("j", dace.int64)
    b, e = dace.symbol("b"), dace.symbol("e")
    arr = dace.data.Array(dace.float64, [N, N])
    memlet = dace.Memlet(data="A", subset=dace.subsets.Range([(i, i, 1), (j, j, 1)]))

    # Scope-local range: only ``i`` and ``N`` are defined outside, so the dimension over ``j`` is overapproximated
    local = propagate_subset(
        [memlet], arr, ["j"], dace.subsets.Range([(b, e - 1, 1)]), Facts.none(), defined_variables={i, N}
    )
    assert local.subset == dace.subsets.Range([(i, i, 1), (0, N - 1, 1)]), local.subset

    # Defined range: the typed ``j`` is still the parameter and is propagated exactly
    defined = propagate_subset(
        [memlet], arr, ["j"], dace.subsets.Range([(0, N - 1, 1)]), Facts.none(), defined_variables={i, N}
    )
    assert defined.subset == dace.subsets.Range([(i, i, 1), (0, N - 1, 1)]), defined.subset
    assert "j" not in defined.subset.free_symbols


def test_nested_sdfg_connector_in_mapped_symbols():
    """
    A connector written in the nested SDFG's own symbols is the container it is connected to when the symbol mapping
    restates it as that container, and its memlets propagate in the parent's symbols.
    """
    M = dace.symbol("M")
    outer = dace.SDFG("prop_mapped_connector")
    outer.add_symbol("M", dace.int64)
    outer.add_array("A", [M + 1], dace.float64)
    outer.add_array("B", [M + 1], dace.float64)
    state = outer.add_state()
    inner = dace.SDFG("inner")
    inner.add_symbol("N", dace.int64)
    inner.add_array("a", ["N"], dace.float64)
    inner.add_array("b", ["N"], dace.float64)
    inner.add_state().add_mapped_tasklet(
        "cp", {"i": "0:N"}, {"v": dace.Memlet("a[i]")}, "w = v", {"w": dace.Memlet("b[i]")}, external_edges=True
    )
    node = state.add_nested_sdfg(inner, {"a"}, {"b"}, {"N": "M + 1"})
    state.add_edge(state.add_read("A"), None, node, "a", dace.Memlet("A[0:M+1]"))
    state.add_edge(node, "b", state.add_write("B"), None, dace.Memlet("B[0:M+1]"))
    outer.validate()

    propagate_memlets_sdfg(outer)

    for edge in state.all_edges(node):
        assert edge.data.subset == dace.subsets.Range([(0, M, 1)]), edge.data.subset


def test_nested_sdfg_connector_offset():
    """
    A connector keeping an offset of its own (e.g., one-based indices) is the container it is connected to, and its
    memlets propagate in the container's index space.
    """
    outer = dace.SDFG("prop_connector_offset")
    outer.add_array("A", [4], dace.float64)
    outer.add_array("B", [4], dace.float64)
    state = outer.add_state()
    inner = dace.SDFG("inner")
    inner.add_array("a", [4], dace.float64, offset=[-1])
    inner.add_array("b", [4], dace.float64, offset=[-1])
    inner.add_state().add_mapped_tasklet(
        "cp", {"i": "2:4"}, {"v": dace.Memlet("a[i]")}, "w = v", {"w": dace.Memlet("b[i]")}, external_edges=True
    )
    node = state.add_nested_sdfg(inner, {"a"}, {"b"})
    state.add_edge(state.add_read("A"), None, node, "a", dace.Memlet("A[0:4]"))
    state.add_edge(node, "b", state.add_write("B"), None, dace.Memlet("B[0:4]"))
    outer.validate()

    propagate_memlets_sdfg(outer)

    for edge in state.all_edges(node):
        assert edge.data.subset == dace.subsets.Range([(1, 2, 1)]), edge.data.subset


def propagated(subset: str, length: int, rng: tuple) -> dace.subsets.Range:
    memlet = dace.Memlet(f"A[{subset}]")
    arr = dace.data.Array(dace.float64, [length])
    return propagate_subset([memlet], arr, ["i"], dace.subsets.Range([rng]), dace.symbolic.Facts.none()).subset


@pytest.mark.parametrize(
    "subset, length, rng, expected",
    [
        ("i % 5", 8, (0, 4, 1), (0, 4, 1)),  # every point counts, the last one included
        ("i % 5", 8, (3, 3, 1), (3, 3, 1)),  # a single point
        ("50 - i:50 - i + 2", 60, (0, 9, 1), (41, 51, 1)),  # negative multiplier over a range subset
        ("50 - i", 60, (10, 0, -4), (40, 48, 1)),  # the lattice starts at 10, not at 0
        ("i % 4", 8, (10, 3, -1), (0, 3, 1)),  # a descending image wraps
    ],
)
def test_propagated_extent(subset, length, rng, expected):
    got = propagated(subset, length, rng)
    assert [(int(b), int(e)) for b, e, _ in got.ranges] == [expected[:2]], got


def test_ascending_range_ends_on_the_last_index():
    assert ascending_range(10, 1, -4) == (2, 10, 4)
    assert ascending_range(9, 0, -1) == (0, 9, 1)


def nest_reading_on_an_edge(also_in_a_state: bool) -> dace.Memlet:
    """The propagated memlet of ``x`` into a nest that reads ``x[i + 1]`` on its interstate edge."""
    nest = dace.SDFG("reads_on_edge")
    nest.add_symbol("i", dace.int32)
    nest.add_array("x", (10,), dace.int32)
    nest.add_array("y", (10,), dace.float64)
    first = nest.add_state(is_start_block=True)
    second = nest.add_state_after(first, assignments={"k": "x[i + 1]"})
    second.add_edge(
        second.add_tasklet("t", {"a"} if also_in_a_state else {}, {"b"}, "b = k"),
        "b",
        second.add_write("y"),
        None,
        dace.Memlet("y[i]"),
    )
    if also_in_a_state:
        tasklet = second.nodes()[0]
        second.add_edge(second.add_read("x"), None, tasklet, "a", dace.Memlet("x[i]"))

    sdfg = dace.SDFG(f"reads_on_edge_outer_{also_in_a_state}")
    sdfg.add_array("x", (10,), dace.int32)
    sdfg.add_array("y", (10,), dace.float64)
    state = sdfg.add_state(is_start_block=True)
    entry, exit_node = state.add_map("m", {"i": "0:9"})
    node = state.add_nested_sdfg(nest, {"x"}, {"y"}, {"i": "i"})
    state.add_memlet_path(state.add_read("x"), entry, node, dst_conn="x", memlet=dace.Memlet("x[0:10]"))
    state.add_memlet_path(node, exit_node, state.add_write("y"), src_conn="y", memlet=dace.Memlet("y[0:10]"))
    propagate_memlets_sdfg(sdfg)
    return state.in_edges(node)[0].data


def test_a_read_on_a_nests_interstate_edge_bounds_its_connector():
    assert nest_reading_on_an_edge(False).subset == dace.subsets.Range.from_string("i + 1")


def test_a_read_on_a_nests_interstate_edge_joins_the_reads_of_its_states():
    assert nest_reading_on_an_edge(True).subset.covers(dace.subsets.Range.from_string("i:i + 1"), Facts.none())


def test_an_unannotated_nest_writes_each_element_it_writes():
    """A nest whose states were never annotated (LoopToMap's loop body, a loaded SDFG) is propagated as written: its one
    unconditional write ``B[i] = A[i]`` is not dynamic. Dynamic, warpx's 312 per-particle producer maps refused vertical
    fusion and kept 49 particle-length temporaries."""
    from dace.sdfg.propagation import propagate_memlets_nested_sdfg

    N = dace.symbol("N")
    inner = dace.SDFG("unannotated_body")
    inner.add_array("a", [N], dace.float64)
    inner.add_array("b", [N], dace.float64)
    inner.add_symbol("i", dace.int64)
    body = inner.add_state("body")
    copy = body.add_tasklet("copy", {"x"}, {"y"}, "y = x")
    body.add_edge(body.add_read("a"), None, copy, "x", dace.Memlet("a[i]"))
    body.add_edge(copy, "y", body.add_write("b"), None, dace.Memlet("b[i]"))

    outer = dace.SDFG("unannotated_outer")
    outer.add_array("A", [N], dace.float64)
    outer.add_array("B", [N], dace.float64)
    state = outer.add_state()
    entry, exit_node = state.add_map("per_element", {"i": "0:N"})
    nest = state.add_nested_sdfg(inner, {"a": None}, {"b": None}, symbol_mapping={"i": "i", "N": "N"})
    state.add_memlet_path(state.add_read("A"), entry, nest, dst_conn="a", memlet=dace.Memlet("A[0:N]"))
    write = dace.Memlet("B[0:N]")
    write.dynamic = True
    state.add_memlet_path(nest, exit_node, state.add_write("B"), src_conn="b", memlet=write)
    assert body.dynamic_executions and body.executions == 0

    propagate_memlets_nested_sdfg(outer, state, nest)
    out = state.out_edges(nest)[0].data
    assert str(out.subset) == "i" and not out.dynamic


def own_symbol_write(outer_has_symbol: bool, constant: bool = False):
    """A nested SDFG owns ``s`` and writes ``b[s]``; ``s`` is not in its symbol mapping."""
    outer = dace.SDFG(f"prop_own_symbol_{int(outer_has_symbol)}_{int(constant)}")
    outer.add_array("B", [10], dace.float64)
    if outer_has_symbol:
        outer.add_symbol("s", dace.int64)
    state = outer.add_state()
    inner = dace.SDFG("inner")
    inner.add_array("b", [10], dace.float64)
    inner.add_symbol("s", dace.int64)
    if constant:
        inner.add_constant("s", 3)
    first = inner.add_state()
    second = inner.add_state()
    inner.add_edge(first, second, dace.InterstateEdge(assignments={} if constant else {"s": "3"}))
    second.add_edge(second.add_tasklet("w", {}, {"o"}, "o = 1"), "o", second.add_write("b"), None, dace.Memlet("b[s]"))
    node = state.add_nested_sdfg(inner, {}, {"b": None})
    state.add_edge(node, "b", state.add_write("B"), None, dace.Memlet("B[3]"))
    propagate_memlets_sdfg(outer)
    return next(iter(state.out_edges(node))).data


def test_nested_sdfg_own_symbol_is_not_the_outer_symbol_of_the_same_name():
    """A symbol the nested SDFG assigns itself is not the outer symbol of the same name: the range widens."""
    memlet = own_symbol_write(outer_has_symbol=True)
    assert memlet.subset == dace.subsets.Range([(0, 9, 1)]), memlet.subset


def test_widened_border_memlet_is_dynamic():
    """A range widened because its bound is unknown outside only bounds where the writes land."""
    memlet = own_symbol_write(outer_has_symbol=False)
    assert memlet.subset == dace.subsets.Range([(0, 9, 1)]), memlet.subset
    assert memlet.dynamic


def test_nested_sdfg_own_constant_is_not_the_outer_symbol_of_the_same_name():
    """A nested constant is not the outer symbol of the same name: the range widens and becomes dynamic."""
    memlet = own_symbol_write(outer_has_symbol=True, constant=True)
    assert memlet.subset == dace.subsets.Range([(0, 9, 1)]), memlet.subset
    assert memlet.dynamic


SUM = "lambda x, y: x + y"


def border_of_a_zeroed_sum(layout: str, zero_wcr: str | None) -> dace.Memlet:
    """A nest zeroes ``bad[0]`` (``zero_wcr`` on that store) and adds ``a[0]`` to it; the outer write's memlet."""
    N = dace.symbol("N")
    inner = dace.SDFG(f"zeroed_sum_{layout}")
    inner.add_array("a", [N], dace.int64)
    inner.add_array("bad", [1], dace.int64)
    if layout == "branches":
        branches = dace.sdfg.state.ConditionalBlock("pick")
        inner.add_node(branches, is_start_block=True)
        zero_region = dace.sdfg.state.ControlFlowRegion("zero_branch", sdfg=inner)
        sum_region = dace.sdfg.state.ControlFlowRegion("sum_branch", sdfg=inner)
        branches.add_branch(dace.properties.CodeBlock("N > 4"), zero_region)
        branches.add_branch(None, sum_region)
        zero = zero_region.add_state("zero", is_start_block=True)
        total = sum_region.add_state("sum", is_start_block=True)
    elif layout == "states":
        zero = inner.add_state("zero", is_start_block=True)
        total = inner.add_state_after(zero, "sum")
    else:
        zero = total = inner.add_state("zero_then_sum", is_start_block=True)
    # The sum's write node comes first, so a rule keeping the first candidate's WCR keeps the sum's
    adder = total.add_tasklet("add", {"x"}, {"y"}, "y = x")
    total.add_edge(total.add_read("a"), None, adder, "x", dace.Memlet("a[0]"))
    total.add_edge(adder, "y", total.add_write("bad"), None, dace.Memlet("bad[0]", wcr=SUM))
    tasklet = zero.add_tasklet("zero", {}, {"y"}, "y = 0")
    zeroed = zero.add_write("bad")
    zero.add_edge(tasklet, "y", zeroed, None, dace.Memlet("bad[0]", wcr=zero_wcr))
    if layout == "one_state":
        zero.add_nedge(zeroed, adder, dace.Memlet())
    outer = dace.SDFG(f"zeroed_sum_outer_{layout}")
    outer.add_array("A", [N], dace.int64)
    outer.add_array("out", [1], dace.int64)
    state = outer.add_state()
    nest = state.add_nested_sdfg(inner, {"a"}, {"bad"}, {"N": "N"})
    state.add_edge(state.add_read("A"), None, nest, "a", dace.Memlet("A[0:N]"))
    state.add_edge(nest, "bad", state.add_write("out"), None, dace.Memlet("out[0]"))
    propagate_memlets_sdfg(outer)
    return state.out_edges(nest)[0].data


@pytest.mark.parametrize("layout", ["states", "one_state", "branches"])
def test_a_plain_store_beside_a_sum_makes_the_nest_write_plain(layout: str) -> None:
    """The nest's write of a zeroed count is a plain write: as the sum's WCR, the zero became an update and later
    passes read the count uninitialized (SymmetricScatterToGather's check, icon_scatter)."""
    assert border_of_a_zeroed_sum(layout, None).wcr is None


@pytest.mark.parametrize("layout", ["states", "one_state", "branches"])
def test_writes_with_one_wcr_keep_it_on_the_nest_write(layout: str) -> None:
    assert border_of_a_zeroed_sum(layout, SUM).wcr == SUM


def test_negative_multiplier_propagates_to_an_ordered_interval():
    """``A[3*j - 2*i]`` over ``i in 0:10`` covers ``A[3*j - 20 : 3*j]``: a negative multiplier swaps the ends."""
    j = dace.symbol("j")
    subset = propagated("3*j - 2*i", 100, (0, 9, 1))
    ((begin, end, step),) = subset.ranges
    assert same_value(begin, 3 * j - 18) and same_value(end, 3 * j), subset


@pytest.mark.parametrize("use_exact", (False, True))
def test_propagate_tile_through_symexpr(use_exact: bool):
    """
    Tests propagating through (1) bounded symbolic expressions; and (2) tiling expressions.

    A ``SymExpr(exact, approx)`` range bound propagates the subset through its exact part, so the clipped tiles of
    ``MapTiling`` stay in bounds, and the volume through its approximation, the full tile. The memlet is not dynamic:
    the GPU passes take a dynamic memlet for an access that may not happen.
    """
    TS = 128
    N = dace.symbol("N")
    M = dace.symbol("M")
    tile_i = dace.symbol("tile_i")
    tile_j = dace.symbol("tile_j")

    if not use_exact:
        re_expr = lambda s, n: dace.symbolic.SymExpr(sympy.Min(n - 1, s + TS - 1), s + TS - 1)
    else:
        re_expr = lambda s, n: sympy.Min(n - 1, s + TS - 1)

    arr = dace.float64[N, M]
    result = propagate_subset(
        [dace.Memlet("A[i, j]")],
        arr,
        ["i", "j"],
        dace.subsets.Range([(tile_i, re_expr(tile_i, N), 1), (tile_j, re_expr(tile_j, M), 1)]),
        dace.symbolic.Facts.none(),
        defined_variables=[tile_i, tile_j, N, M],
    )
    expected = dace.subsets.Range(
        [(tile_i, sympy.Min(N - 1, tile_i + TS - 1), 1), (tile_j, sympy.Min(M - 1, tile_j + TS - 1), 1)]
    )
    assert result.subset == expected, result.subset
    assert not result.dynamic
    volume = expected.num_elements() if use_exact else TS * TS
    assert dace.symbolic.simplify(result.volume - volume) == 0, result.volume

    # Through the tile map: the clipped tiles cover exactly the array
    outer = propagate_subset(
        [result],
        arr,
        ["tile_i", "tile_j"],
        dace.subsets.Range([(0, N - 1, TS), (0, M - 1, TS)]),
        dace.symbolic.Facts.none(),
        defined_variables=[N, M],
    )
    assert outer.subset == dace.subsets.Range.from_array(arr), outer.subset
    # The exact volume of a clipped tile depends on the tile parameters, which the outside does not know
    assert outer.dynamic == use_exact
    if not use_exact:
        assert outer.volume == TS * TS * sympy.ceiling(N / TS) * sympy.ceiling(M / TS), outer.volume


def test_wrapped_index_covers_the_modulo():
    """``A[(i + 3) % N]`` over ``i in 0:N`` wraps, so it reads all of ``A[0:N]``, not ``A[3 % N:2 % N + 1]``."""
    N = dace.symbol("N")

    @dace.program
    def wrapped_read(A: dace.float64[N], B: dace.float64[N]):
        for i in dace.map[0:N]:
            B[i] = A[(i + 3) % N]

    sdfg = wrapped_read.to_sdfg(simplify=True)
    (edge,) = [e for e in sdfg.start_state.edges() if e.data.data == "A" and isinstance(e.src, dace.nodes.AccessNode)]
    assert edge.data.subset.ranges == [(0, N - 1, 1)], edge.data.subset


def test_constant_range_index_with_an_outer_parameter_covers_the_modulo():
    """``tw[(i * n) % 21]`` over a constant inner ``n in 0:21`` depends on the outer ``i``: it reads all of ``tw``."""
    sdfg = dace.SDFG("constant_range_outer_parameter")
    sdfg.add_array("tw", [21], dace.float64)
    sdfg.add_array("out", [8, 21], dace.float64)
    state = sdfg.add_state()
    outer_entry, outer_exit = state.add_map("outer", {"i": "0:8"})
    inner_entry, inner_exit = state.add_map("inner", {"n": "0:21"})
    tasklet = state.add_tasklet("copy", {"inp"}, {"o"}, "o = inp")
    state.add_memlet_path(
        state.add_read("tw"), outer_entry, inner_entry, tasklet, dst_conn="inp", memlet=dace.Memlet("tw[(i * n) % 21]")
    )
    state.add_memlet_path(
        tasklet, inner_exit, outer_exit, state.add_write("out"), src_conn="o", memlet=dace.Memlet("out[i, n]")
    )
    (edge,) = [e for e in state.in_edges(inner_entry) if e.data.data == "tw"]
    assert edge.data.subset.ranges == [(0, 20, 1)], edge.data.subset


def test_multiplier_of_unknown_sign():
    """``A[K * i]`` may run either way through ``A``, so it reads all of it; ``A[P * i]`` with a positive ``P`` reads
    every ``P``-th element up to ``P * (N - 1)``."""
    N = dace.symbol("N")
    K = dace.symbol("K")
    P = dace.symbol("P", positive=True)

    @dace.program
    def unknown_sign_read(A: dace.float64[N], B: dace.float64[N]):
        for i in dace.map[0:N]:
            B[i] = A[K * i]

    @dace.program
    def positive_read(A: dace.float64[N], B: dace.float64[N]):
        for i in dace.map[0:N]:
            B[i] = A[P * i]

    for program, expected in ((unknown_sign_read, (0, N - 1, 1)), (positive_read, (0, P * (N - 1), P))):
        sdfg = program.to_sdfg(simplify=True)
        (edge,) = [
            e for e in sdfg.start_state.edges() if e.data.data == "A" and isinstance(e.src, dace.nodes.AccessNode)
        ]
        ((begin, end, step),) = edge.data.subset.ranges
        assert all(sympy.expand(a - b) == 0 for a, b in zip((begin, end, step), expected)), edge.data.subset


if __name__ == "__main__":
    test_undefined_symbol_propagation()
    test_conditional()
    test_conditional_nested()
    test_runtime_conditional()
    test_nsdfg_memlet_propagation_with_one_sparse_dimension()
    test_nested_conditional_in_loop_in_map()
    test_union_around_loop_does_not_assume_it_runs()
    test_strided_write_keeps_the_multiplier()
    test_a_supplied_symbol_table_propagates_what_the_derived_one_does()
    test_a_strided_range_keeps_the_dtype_of_its_bound_symbols()
    test_typed_parameter_symbol()
    test_nested_sdfg_connector_in_mapped_symbols()
    test_nested_sdfg_connector_offset()
    test_propagated_extent("i % 5", 8, (0, 4, 1), (0, 4, 1))
    test_propagated_extent("i % 5", 8, (3, 3, 1), (3, 3, 1))
    test_propagated_extent("50 - i:50 - i + 2", 60, (0, 9, 1), (41, 51, 1))
    test_propagated_extent("50 - i", 60, (10, 0, -4), (40, 48, 1))
    test_propagated_extent("i % 4", 8, (10, 3, -1), (0, 3, 1))
    test_ascending_range_ends_on_the_last_index()
    test_a_read_on_a_nests_interstate_edge_bounds_its_connector()
    test_a_read_on_a_nests_interstate_edge_joins_the_reads_of_its_states()
    test_an_unannotated_nest_writes_each_element_it_writes()
    test_nested_sdfg_own_symbol_is_not_the_outer_symbol_of_the_same_name()
    test_widened_border_memlet_is_dynamic()
    test_nested_sdfg_own_constant_is_not_the_outer_symbol_of_the_same_name()
    test_a_plain_store_beside_a_sum_makes_the_nest_write_plain("states")
    test_writes_with_one_wcr_keep_it_on_the_nest_write("states")
    test_a_plain_store_beside_a_sum_makes_the_nest_write_plain("one_state")
    test_writes_with_one_wcr_keep_it_on_the_nest_write("one_state")
    test_a_plain_store_beside_a_sum_makes_the_nest_write_plain("branches")
    test_writes_with_one_wcr_keep_it_on_the_nest_write("branches")
    test_negative_multiplier_propagates_to_an_ordered_interval()
    test_propagate_tile_through_symexpr(False)
    test_propagate_tile_through_symexpr(True)
    test_wrapped_index_covers_the_modulo()
    test_multiplier_of_unknown_sign()
