# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The vectorizer's entry gates leave a map scalar BEFORE any tile pass mutates, so a whole run never raises.

Each shape below used to be found only after tiling began (an access with no tile-op lowering) and was undone by
restoring a snapshot of the SDFG. They are now found on the graph as it enters, and the run keeps the kernel correct.
"""

import math
import warnings
from unittest import mock

import numpy as np
import pytest

import dace
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.convert_tasklets_to_tile_ops import unlowerable_tasklet_violations
from dace.transformation.passes.vectorization.enums import ISA
from dace.transformation.passes.vectorization.utils import pass_invariants, tile_access
from dace.transformation.passes.vectorization.utils.map_predicates import NO_VECTORIZE_MARKER, map_tile_widths
from dace.transformation.passes.vectorization.vectorize_multi_dim import (
    EMITTABLE_TILE_NODE_TYPES,
    AssertNoUnsplattableAccesses,
    VectorizeCPUMultiDim,
)

N = dace.symbol("N")


def lane_id_store() -> dace.SDFG:
    """``for i in map(0:N): B[i] = i``: a zero-input tasklet whose value differs per lane."""
    sdfg = dace.SDFG("lane_id_store")
    sdfg.add_array("B", [N], dace.int64)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("m", {"i": "0:N"})
    tasklet = state.add_tasklet("iota", set(), {"o"}, "o = i")
    state.add_nedge(entry, tasklet, dace.Memlet())
    state.add_memlet_path(tasklet, exit_, state.add_access("B"), src_conn="o", memlet=dace.Memlet("B[i]"))
    return sdfg


def indexed_arm() -> dace.SDFG:
    """``for i in map(0:N): B[i] = A[i] if C[i] > 0 else V[K[i]]``: an array subscript inside a conditional arm."""
    sdfg = dace.SDFG("indexed_arm")
    for name, dtype in (("A", dace.float64), ("B", dace.float64), ("C", dace.float64), ("K", dace.int64)):
        sdfg.add_array(name, [N], dtype)
    sdfg.add_array("V", [N], dace.float64)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("m", {"i": "0:N"})
    tasklet = state.add_tasklet(
        "pick", {"a", "c", "v", "k"}, {"o"}, "o = (a if (c > 0) else v[k])", language=dace.Language.Python
    )
    for name, conn, memlet in (
        ("A", "a", "A[i]"),
        ("C", "c", "C[i]"),
        ("K", "k", "K[i]"),
        ("V", "v", "V[0:N]"),
    ):
        state.add_memlet_path(state.add_access(name), entry, tasklet, dst_conn=conn, memlet=dace.Memlet(memlet))
    state.add_memlet_path(tasklet, exit_, state.add_access("B"), src_conn="o", memlet=dace.Memlet("B[i]"))
    return sdfg


def shared_row(table: str) -> dace.SDFG:
    """``for i, j in map(0:N, 0:6): B[i, j] = T[K[i], j]`` (``table`` ``T``) or ``V[K[i]]``: every lane over ``j`` reads
    at one index."""
    sdfg = dace.SDFG(f"shared_row_{table}")
    sdfg.add_array("B", [N, 6], dace.float64)
    sdfg.add_array(table, {"T": [N, 6], "V": [N]}[table], dace.float64)
    sdfg.add_array("K", [N], dace.int64)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("m", {"i": "0:N", "j": "0:6"})
    pick = state.add_tasklet("indirection", {"a", "k"}, {"o"}, "o = a[k]", language=dace.Language.Python)
    window = {"T": "T[0:N, j]", "V": "V[0:N]"}[table]
    state.add_memlet_path(state.add_access(table), entry, pick, dst_conn="a", memlet=dace.Memlet(window))
    state.add_memlet_path(state.add_access("K"), entry, pick, dst_conn="k", memlet=dace.Memlet("K[i]"))
    state.add_memlet_path(pick, exit_, state.add_access("B"), src_conn="o", memlet=dace.Memlet("B[i, j]"))
    return sdfg


def shared_row_of_a_table() -> dace.SDFG:
    return shared_row("T")


def shared_element() -> dace.SDFG:
    return shared_row("V")


@pytest.mark.parametrize("build", [lane_id_store, indexed_arm, shared_row_of_a_table, shared_element])
def test_the_gate_marks_the_map_scalar_before_tiling(build):
    sdfg = build()
    with pytest.warns(UserWarning, match=r"leaving map\(s\) \['m'\] .* un-tiled"):
        assert AssertNoUnsplattableAccesses(widths=(4,)).apply_pass(sdfg, {}) is None
    labels = {n.map.label for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry)}
    assert labels == {"m" + NO_VECTORIZE_MARKER}


def test_a_lane_id_store_runs_correct_through_the_vectorizer():
    sdfg = lane_id_store()
    with pytest.warns(UserWarning, match="un-tiled"):
        VectorizeCPUMultiDim(VectorizeConfig(widths=(4,), target_isa=ISA.SCALAR)).apply_pass(sdfg, {})
    b = np.zeros(13, dtype=np.int64)
    sdfg(B=b, N=13)
    np.testing.assert_array_equal(b, np.arange(13))


def test_an_indexed_arm_runs_correct_through_the_vectorizer():
    sdfg = indexed_arm()
    with pytest.warns(UserWarning, match="un-tiled"):
        VectorizeCPUMultiDim(VectorizeConfig(widths=(4,), target_isa=ISA.SCALAR)).apply_pass(sdfg, {})
    n = 13
    rng = np.random.default_rng(0)
    a, c, v = rng.random(n), rng.random(n) - 0.5, rng.random(n)
    k = rng.integers(0, n, n)
    b = np.zeros(n)
    sdfg(A=a, B=b, C=c, K=k, V=v, N=n)
    np.testing.assert_array_equal(b, np.where(c > 0, a, v[k]))


# Reproducer: xsbench's ``nuclide_grid[idx[i], j]`` tiled over ``j`` raised VectorizeUnsupported once tiling had begun
@pytest.mark.parametrize("table", ["T", "V"])
def test_a_row_every_lane_shares_runs_correct_through_the_vectorizer(table):
    sdfg = shared_row(table)
    with pytest.warns(UserWarning, match="un-tiled"):
        VectorizeCPUMultiDim(VectorizeConfig(widths=(4,), target_isa=ISA.SCALAR)).apply_pass(sdfg, {})
    n = 13
    rng = np.random.default_rng(0)
    values = {"T": rng.random((n, 6)), "V": rng.random(n)}
    k = rng.integers(0, n, n)
    b = np.zeros((n, 6))
    sdfg(B=b, K=k, N=n, **{table: values[table]})
    np.testing.assert_array_equal(b, values["T"][k] if table == "T" else np.repeat(values["V"][k, None], 6, 1))


INDEX_CODE = {"cast": "o = dace.int64(x) + 1", "term": "o = x + 1", "copy": "o = x"}


def indexed_by_a_scalar(nested: bool, how: str) -> dace.SDFG:
    """``for i in map(0:N): k = X[i] + 1; j = k; B[i] = T[j, j]`` (``how`` ``term``), with ``k = int(X[i]) + 1``
    (``cast``) or with ``k = X[i]`` (``copy``); ``nested`` takes the index in an SDFG of its own, which gets ``k``
    through a connector."""
    dtype = dace.float64 if how == "cast" else dace.int64
    body = dace.SDFG("body")
    body.add_array("X", [N], dtype)
    body.add_scalar("k", dace.int64, transient=True)
    first = body.add_state("first", is_start_block=True)
    store = first.add_access("k")
    index = first.add_tasklet("index", {"x"}, {"o"}, INDEX_CODE[how])
    first.add_edge(first.add_read("X"), None, index, "x", dace.Memlet("X[i]"))
    first.add_edge(index, "o", store, None, dace.Memlet("k[0]"))
    reader = dace.SDFG("reader") if nested else body
    for sdfg in (body, reader) if nested else (body,):
        sdfg.add_array("T", [8, 8], dace.float64)
        sdfg.add_array("B", [N], dace.float64)
        sdfg.add_symbol("i", dace.int64)
    before = first
    if nested:
        reader.add_scalar("k", dace.int64)
        before = reader.add_state("before", is_start_block=True)
        node = first.add_nested_sdfg(reader, {"k", "T"}, {"B"})
        first.add_edge(store, None, node, "k", dace.Memlet("k[0]"))
        first.add_edge(first.add_read("T"), None, node, "T", dace.Memlet("T[0:8, 0:8]"))
        first.add_edge(node, "B", first.add_write("B"), None, dace.Memlet("B[i]"))
    reader.add_symbol("j", dace.int64)
    read = reader.add_state("read")
    reader.add_edge(before, read, dace.InterstateEdge(assignments={"j": "k"}))
    load = read.add_tasklet("load", {"a"}, {"o"}, "o = a")
    read.add_edge(read.add_read("T"), None, load, "a", dace.Memlet("T[j, j]"))
    read.add_edge(load, "o", read.add_write("B"), None, dace.Memlet("B[i]"))

    sdfg = dace.SDFG(f"indexed_by_a_scalar_{how}{int(nested)}")
    sdfg.add_array("X", [N], dtype)
    sdfg.add_array("T", [8, 8], dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("m", {"i": "0:N"})
    node = state.add_nested_sdfg(body, {"X", "T"}, {"B"})
    state.add_memlet_path(state.add_read("X"), entry, node, dst_conn="X", memlet=dace.Memlet("X[i]"))
    state.add_memlet_path(state.add_read("T"), entry, node, dst_conn="T", memlet=dace.Memlet("T[0:8, 0:8]"))
    state.add_memlet_path(node, exit_, state.add_write("B"), src_conn="B", memlet=dace.Memlet("B[i]"))
    return sdfg


# Reproducer (warpx_esirkepov_deposition, GPU): the scalar became one value per lane and the symbol taking it did not:
# "a value of type int64_t* cannot be assigned to an entity of type int64_t". An index that is an integer term over array elements still tiles
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("how", ["cast", "term", "copy"])
def test_a_symbol_taking_a_scalar_computed_per_lane_runs_correct_through_the_vectorizer(nested, how):
    sdfg = indexed_by_a_scalar(nested, how)
    config = VectorizeConfig(widths=(4,), target_isa=ISA.SCALAR)
    if how == "cast":
        with pytest.warns(UserWarning, match="which a tasklet computes per lane"):
            VectorizeCPUMultiDim(config).apply_pass(sdfg, {})
    else:
        VectorizeCPUMultiDim(config).apply_pass(sdfg, {})
    labels = [n.map.label for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry)]
    assert all(NO_VECTORIZE_MARKER in label for label in labels) == (how == "cast"), labels
    rng = np.random.default_rng(0)
    table, k = rng.random((8, 8)), rng.integers(0, 6, 13)
    b = np.zeros(13)
    sdfg(X=k + 0.5 if how == "cast" else k, T=table, B=b, N=13)
    want = k if how == "copy" else k + 1
    np.testing.assert_array_equal(b, table[want, want])


def sum_of_two() -> dace.SDFG:
    """``for i in map(0:N): C[i] = A[i] + B[i]``: three data edges in one map body."""
    sdfg = dace.SDFG("sum_of_two")
    for name in "ABC":
        sdfg.add_array(name, [N], dace.float64)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("m", {"i": "0:N"})
    tasklet = state.add_tasklet("add", {"a", "b"}, {"c"}, "c = a + b")
    for name, conn in (("A", "a"), ("B", "b")):
        state.add_memlet_path(state.add_read(name), entry, tasklet, dst_conn=conn, memlet=dace.Memlet(f"{name}[i]"))
    state.add_memlet_path(tasklet, exit_, state.add_write("C"), src_conn="c", memlet=dace.Memlet("C[i]"))
    return sdfg


# Reproducer: the gate rebuilt the symbol definitions of a state for every access it classified (cloudsc vectorize, ault 938830)
@pytest.mark.parametrize(
    "check",
    [
        pass_invariants.jointly_indexed_violations,
        pass_invariants.nested_gather_violations,
        pass_invariants.pair_gather_violations,
    ],
)
def test_the_gate_builds_the_symbol_definitions_of_a_state_once(check):
    sdfg = sum_of_two()
    original = tile_access.build_symbol_definition_map
    with (
        mock.patch.object(tile_access, "build_symbol_definition_map", autospec=True, side_effect=original) as built,
        mock.patch.object(pass_invariants, "build_symbol_definition_map", new=built),
    ):
        assert list(check(sdfg, (4,))) == []
    assert built.call_count == 1


def elementwise(code: str, dtype: dace.typeclass = dace.float64, size: str | int = N) -> dace.SDFG:
    """``for i in map(0:size): O[i] = code(A[i], B[i])``."""
    sdfg = dace.SDFG("elementwise")
    for name in "ABO":
        sdfg.add_array(name, [size], dtype)
    reads = {f"_{name.lower()}": dace.Memlet(f"{name}[i]") for name in "AB" if f"_{name.lower()}" in code}
    sdfg.add_state().add_mapped_tasklet(
        "m", {"i": f"0:{size}"}, reads, code, {"_o": dace.Memlet("O[i]")}, external_edges=True
    )
    return sdfg


def vectorize(sdfg: dace.SDFG) -> int:
    """Vectorize ``sdfg`` at width 4 and count its tile ops."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*un-tiled")
        VectorizeCPUMultiDim(VectorizeConfig(widths=(4,), target_isa=ISA.SCALAR)).apply_pass(sdfg, {})
    return sum(isinstance(node, EMITTABLE_TILE_NODE_TYPES) for node, _ in sdfg.all_nodes_recursive())


UNLOWERABLE = [
    ("_o = erf(_a)", dace.float64, lambda a, b: [math.erf(x) for x in a]),
    ("_o = copysign(_a, _b)", dace.float64, np.copysign),
    ("if _b > 9: _o = _a", dace.float64, lambda a, b: np.where(b > 9, a, 0)),
    ("_o = ~_a", dace.int64, lambda a, b: ~a),
    ("_o = _a // _b", dace.int64, lambda a, b: a // b),
]


# Reproducer: the exit check raised VectorizeUnsupported on a call no tile op implements
@pytest.mark.parametrize("code, dtype, expected", UNLOWERABLE)
def test_a_tasklet_no_tile_op_lowers_runs_correct_through_the_vectorizer(code, dtype, expected):
    sdfg = elementwise(code, dtype)
    assert vectorize(sdfg) == 0
    values = np.arange(1, 14)
    a, b = values.astype(dtype.type), (20 - values).astype(dtype.type)
    o = np.zeros_like(a)
    sdfg(**{name: value for name, value in (("A", a), ("B", b), ("O", o), ("N", 13)) if name in sdfg.arglist()})
    np.testing.assert_allclose(o, expected(a, b), rtol=1e-15)


@pytest.mark.parametrize("code", ["_o = _a if _b > 0 else 0", "_o = (1.0 - _a * _a) * _b", "_o = min(_a, _b)"])
def test_a_tasklet_the_later_passes_split_still_tiles(code):
    assert vectorize(elementwise(code)) > 0


def test_a_scalar_map_over_arrays_of_one_tile_width_passes_the_exit_check():
    """The exit check took the length-4 arrays of an un-tiled map for tiles (utf8_validate, csv_tokenize)."""
    assert vectorize(elementwise("_o = erf(_a)", size=4)) == 0


def test_a_map_of_one_iteration_compiles():
    """A one-lane operand is bound by value: the pure expansion subscripted it by a lane no loop declares."""
    sdfg = elementwise("_o = _a + _b", size=1)
    vectorize(sdfg)
    o = np.zeros(1)
    sdfg(A=np.ones(1), B=np.ones(1), O=o)
    assert o[0] == 2.0


def test_a_length_one_array_beside_a_map_of_one_iteration_is_no_tile():
    """The exit check took a lane-invariant read of a length-1 array for a tile of one lane (durbin)."""
    sdfg = elementwise("_o = erf(_a)", size=1)
    state = sdfg.start_state
    entry = next(node for node in state.nodes() if isinstance(node, dace.nodes.MapEntry))
    state.out_edges(entry)[0].data = dace.Memlet("A[0]")
    vectorize(sdfg)
    o = np.zeros(1)
    sdfg(A=np.ones(1), B=np.ones(1), O=o)
    assert o[0] == pytest.approx(math.erf(1), rel=1e-15)


def test_the_tile_widths_of_a_range_with_an_overapproximation():
    """``simplify`` refused the ``SymExpr`` bound (huffman_decode)."""
    sdfg = elementwise("_o = _a + _b")
    state = sdfg.start_state
    entry = next(node for node in state.nodes() if isinstance(node, dace.nodes.MapEntry))
    entry.map.range[0] = (0, dace.symbolic.SymExpr("N - 1", "N"), 1)
    assert map_tile_widths(state, entry, (4,), {}) == (4,)


def scatter_copy_through_two_indices() -> dace.SDFG:
    """``for i in map(0:N): A[K[L[i]]] = B[i]`` as a copy."""
    sdfg = dace.SDFG("scatter_copy")
    for name, dtype in (("A", dace.float64), ("B", dace.float64), ("K", dace.int64), ("L", dace.int64)):
        sdfg.add_array(name, [N], dtype)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("m", {"i": "0:N"})
    read, stored = state.add_access("B"), state.add_access("A")
    state.add_nedge(entry, read, dace.Memlet())
    state.add_nedge(read, stored, dace.Memlet(data="B", subset="i", other_subset="K[L[i]]"))
    state.add_nedge(stored, exit_, dace.Memlet())
    return sdfg


def test_the_nested_gather_gate_reads_the_far_end_of_a_copy():
    assert len(list(pass_invariants.nested_gather_violations(scatter_copy_through_two_indices(), (4,)))) == 1


def test_the_read_of_one_part_of_a_complex_pair_is_lowered():
    """``part = pair[0]`` becomes a ``pair_first`` tile op. The gate refused it and complex kernels lost their tiles."""
    sdfg = dace.SDFG("pair_part")
    sdfg.add_array("A", [N, 2], dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("m", {"i": "0:N"})
    tasklet = state.add_tasklet("read_re", {"pair"}, {"part"}, "part = pair[0]")
    state.add_memlet_path(state.add_access("A"), entry, tasklet, dst_conn="pair", memlet=dace.Memlet("A[i, 0:2]"))
    state.add_memlet_path(tasklet, exit_, state.add_access("B"), src_conn="part", memlet=dace.Memlet("B[i]"))
    assert list(unlowerable_tasklet_violations(sdfg, (4,))) == []


if __name__ == "__main__":
    for case in UNLOWERABLE:
        test_a_tasklet_no_tile_op_lowers_runs_correct_through_the_vectorizer(*case)
    for code in ("_o = _a if _b > 0 else 0", "_o = (1.0 - _a * _a) * _b", "_o = min(_a, _b)"):
        test_a_tasklet_the_later_passes_split_still_tiles(code)
    test_a_scalar_map_over_arrays_of_one_tile_width_passes_the_exit_check()
    test_a_map_of_one_iteration_compiles()
    test_a_length_one_array_beside_a_map_of_one_iteration_is_no_tile()
    test_the_tile_widths_of_a_range_with_an_overapproximation()
    test_the_nested_gather_gate_reads_the_far_end_of_a_copy()
    test_the_read_of_one_part_of_a_complex_pair_is_lowered()
    test_the_gate_marks_the_map_scalar_before_tiling(lane_id_store)
    test_the_gate_marks_the_map_scalar_before_tiling(indexed_arm)
    test_the_gate_marks_the_map_scalar_before_tiling(shared_row_of_a_table)
    test_the_gate_marks_the_map_scalar_before_tiling(shared_element)
    test_a_row_every_lane_shares_runs_correct_through_the_vectorizer("T")
    test_a_row_every_lane_shares_runs_correct_through_the_vectorizer("V")
    test_a_lane_id_store_runs_correct_through_the_vectorizer()
    test_an_indexed_arm_runs_correct_through_the_vectorizer()
    for nested in (False, True):
        for how in INDEX_CODE:
            test_a_symbol_taking_a_scalar_computed_per_lane_runs_correct_through_the_vectorizer(nested, how)
    for check in (
        pass_invariants.jointly_indexed_violations,
        pass_invariants.nested_gather_violations,
        pass_invariants.pair_gather_violations,
    ):
        test_the_gate_builds_the_symbol_definitions_of_a_state_once(check)
