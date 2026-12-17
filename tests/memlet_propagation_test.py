# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
import itertools

import numpy as np
import pytest
import sympy

import dace
from dace.sdfg.propagation import (
    GenericSMemlet,
    Trend,
    ascending_range,
    propagate_memlets_sdfg,
    propagate_subset,
    trend_of,
)
from dace.sdfg.state import SymbolResolver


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
    if outer_in.subset[0] != (0, M - 1, 1) or outer_in.subset[1] != (0, N - 1, 1):
        raise RuntimeError("Expected subset of outer in memlet to be [0:M, 0:N], found " + str(outer_in.subset))

    inner_in = map_state.edges()[1].data
    if inner_in.volume != 1:
        raise RuntimeError("Expected a volume of 1 on the inner input memlet")
    if inner_in.subset[0] != (i, i, 1) or inner_in.subset[1] != (j, j, 1):
        raise RuntimeError("Expected subset of inner in memlet to be [i, j], found " + str(inner_in.subset))

    inner_out = map_state.edges()[2].data
    if inner_out.volume != 1:
        raise RuntimeError("Expected a volume of 1 on the inner output memlet")
    if inner_out.subset[0] != (i, i, 1) or inner_out.subset[1] != (0, N - 1, 1):
        raise RuntimeError("Expected subset of inner out memlet to be [i, 0:N], found " + str(inner_out.subset))

    outer_out = map_state.edges()[3].data
    if outer_out.volume != M * N:
        raise RuntimeError("Expected a volume of M*N on the outer output memlet")
    if outer_out.subset[0] != (0, M - 1, 1) or outer_out.subset[1] != (0, N - 1, 1):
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
        [memlet], arr, ["j"], dace.subsets.Range([(b, e - 1, 1)]), dace.symbolic.Facts.none(), defined_variables={i, N}
    )
    assert local.subset == dace.subsets.Range([(i, i, 1), (0, N - 1, 1)]), local.subset

    # Defined range: the typed ``j`` is still the parameter and is propagated exactly
    defined = propagate_subset(
        [memlet], arr, ["j"], dace.subsets.Range([(0, N - 1, 1)]), dace.symbolic.Facts.none(), defined_variables={i, N}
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


def test_negative_affine_transform_detects_negative_multiplier():
    """`match[a] < 0 == True` was a chained comparison, so a negative multiplier was never
    detected, and a symbolic one raised a TypeError instead of returning False."""
    i, j, n = (dace.symbol(name) for name in "ijN")
    facts = dace.symbolic.Facts.none()

    assert trend_of(-2 * i + 3 * j, i, facts) is Trend.DECREASING
    assert trend_of(2 * i + 3 * j, i, facts) is Trend.INCREASING
    assert trend_of(n * i + 3 * j, i, facts) is Trend.UNKNOWN

    # the interval of a negative multiplier must come out ordered
    pattern = GenericSMemlet()
    expr = (-2 * i + 3 * j, -2 * i + 3 * j, 1)
    rng = dace.subsets.Range([(0, 10, 1)])
    assert pattern.can_be_applied([expr], [{j}, [i]], rng, [], 0, 1, facts)
    begin, end, _, _ = pattern.propagate(None, expr, rng, facts)
    assert sympy.simplify(end - begin).is_positive


if __name__ == "__main__":
    test_conditional()
    test_conditional_nested()
    test_runtime_conditional()
    test_nsdfg_memlet_propagation_with_one_sparse_dimension()
    test_nested_conditional_in_loop_in_map()
    test_union_around_loop_does_not_assume_it_runs()
    test_wrapped_index_covers_the_modulo()
    test_multiplier_of_unknown_sign()
    test_strided_write_keeps_the_multiplier()
    test_typed_parameter_symbol()
    test_nested_sdfg_connector_in_mapped_symbols()
    test_nested_sdfg_connector_offset()
    test_propagated_extent("i % 5", 8, (0, 4, 1), (0, 4, 1))
    test_propagated_extent("i % 5", 8, (3, 3, 1), (3, 3, 1))
    test_propagated_extent("50 - i:50 - i + 2", 60, (0, 9, 1), (41, 51, 1))
    test_propagated_extent("50 - i", 60, (10, 0, -4), (40, 48, 1))
    test_propagated_extent("i % 4", 8, (10, 3, -1), (0, 3, 1))
    test_ascending_range_ends_on_the_last_index()
    test_nested_sdfg_own_symbol_is_not_the_outer_symbol_of_the_same_name()
    test_widened_border_memlet_is_dynamic()
    test_nested_sdfg_own_constant_is_not_the_outer_symbol_of_the_same_name()
    test_negative_affine_transform_detects_negative_multiplier()
