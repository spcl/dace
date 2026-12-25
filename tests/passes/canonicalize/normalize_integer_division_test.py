# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``NormalizeIntegerDivision``: residual sympy floor() must not reach codegen, and an interstate
``nb = (n + 255) / 256`` keeps C's truncation through canonicalization (QE newdxx's block count)."""

import numpy as np
import pytest
import sympy

import dace
from dace import symbolic
from dace.codegen.targets.cpp import sym2cpp
from dace.sdfg.state import LoopRegion
from dace.subsets import Range
from dace.symbolic import head_name, pystr_to_symbolic, symbol
from dace.transformation.passes.canonicalize.normalization.normalize_integer_division import (
    NormalizeIntegerDivision,
    normalize,
)
from dace.transformation.passes.canonicalize.pipeline import canonicalize

N = dace.symbol("N")


def test_parsed_dace_source_already_uses_int_floor():
    """`//` in an SDFG string is fine -- pystr_to_symbolic maps it onto Python's py_floor, as `//` on a bare dace
    symbol does. This pass exists for the OTHER spelling, python's `//` applied to a compound sympy expression in
    transformation code, which still lands on sympy floor()."""
    assert head_name(pystr_to_symbolic("(N - 1) // 2")) == "py_floor"
    assert head_name(symbol("N") // 2) == "py_floor"
    assert isinstance((symbol("N") - 1) // 2, sympy.floor)


@pytest.mark.parametrize("expression", ["(N + 1) * 4 // 8", "(N - 1) // 2", "floor(N / 2)", "(2 * N + 3) // 4"])
def test_normalize_is_value_preserving_and_survives_codegen(expression):
    n = symbol("N")
    # python `//` on a compound sympy expression -> sympy.floor. A bare symbol's `//` is already py_floor,
    # so its residual floor is spelled out.
    floored = eval(expression, {"N": n, "floor": sympy.floor})
    assert floored.atoms(sympy.floor), f"{expression} did not produce a sympy floor"
    converted = normalize(floored)
    assert not converted.atoms(sympy.floor)
    for value in range(12):
        assert int(converted.subs({n: value})) == int(floored.subs({n: value})), value
    assert "1 / 2" not in sym2cpp(converted), sym2cpp(converted)


@pytest.mark.parametrize("expression", ["floor(sqrt(N))", "floor(0.5 * N)", "floor(log(N + 1))"])
# Reproducer: CPF: render and canonicalization fixes for v1.0.1 (6db8721f3d)
def test_a_floor_of_no_integer_quotient_keeps_its_floor(expression):
    n = symbol("N")
    floored = eval(expression, {"N": n, "floor": sympy.floor, "sqrt": sympy.sqrt, "log": sympy.log})
    converted = normalize(floored)
    for value in range(1, 12):
        assert int(converted.subs({n: value})) == int(floored.subs({n: value})), value
        assert converted.subs({n: value}).is_integer, value


def test_pass_rewrites_map_ranges_memlets_and_shapes():
    """All three places a bad index reaches codegen from."""
    i = symbol("i")
    sdfg = dace.SDFG("residual_floor")
    sdfg.add_array("a", [(N + 1) // 2], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("m", {"i": Range([(0, N - 1, 1)])})
    entry.map.range = Range([((i + 1) // 2, N - 1, 1)])
    tasklet = state.add_tasklet("t", {"inp"}, {"out"}, "out = inp + 1.0")
    read, write = state.add_read("a"), state.add_write("a")
    state.add_memlet_path(
        read, entry, tasklet, dst_conn="inp", memlet=dace.Memlet(data="a", subset=Range.from_indices([i // 2]))
    )
    state.add_memlet_path(tasklet, exit_node, write, src_conn="out", memlet=dace.Memlet("a[i]"))

    assert NormalizeIntegerDivision().apply_pass(sdfg, {}) >= 3
    for expr in (*sdfg.arrays["a"].shape, entry.map.range.ranges[0][0]):
        assert not sympy.sympify(expr).atoms(sympy.floor), expr
    for edge in state.edges():
        if edge.data is not None and edge.data.subset is not None:
            for bound in edge.data.subset.free_symbols:
                assert "floor" not in str(bound)


def test_pass_is_a_noop_on_a_clean_sdfg():
    """No floors -> no rewrites, so the pass never reports spurious modification."""

    @dace.program
    def clean(a: dace.float64[N], b: dace.float64[N]):
        for i in dace.map[0:N]:
            b[i] = a[i * 2 // 3]

    sdfg = clean.to_sdfg(simplify=True)
    assert NormalizeIntegerDivision().apply_pass(sdfg, {}) is None


def test_normalized_kernel_computes_the_same_numbers():
    """End to end: a strided read whose index carries a residual floor still validates."""

    @dace.program
    def strided(a: dace.float64[N], b: dace.float64[N]):
        for i in dace.map[0:N]:
            b[i] = a[(i + 1) // 2]

    sdfg = strided.to_sdfg(simplify=True)
    NormalizeIntegerDivision().apply_pass(sdfg, {})
    size = 16
    a = np.arange(size, dtype=np.float64)
    b = np.zeros(size)
    sdfg(a=a, b=b, N=size)
    np.testing.assert_allclose(b, a[(np.arange(size) + 1) // 2])


def block_count_sdfg(dtype: dace.typeclass) -> dace.SDFG:
    """``nb = (n + 255) / 256`` on an interstate edge, then ``out[i - 1] = 1`` for ``i = 1 .. nb``."""
    sdfg = dace.SDFG("interstate_block_count_" + dtype.to_string())
    sdfg.add_symbol("n", dtype)
    sdfg.add_array("out", [8], dace.int64)
    init = sdfg.add_state("init", is_start_block=True)
    loop = LoopRegion("blocks", "i <= nb", "i", "i = 1", "i = i + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(init, loop, dace.InterstateEdge(assignments={"nb": "(n + 255) / 256"}))
    body = loop.add_state("body", is_start_block=True)
    mark = body.add_tasklet("mark", {}, {"m"}, "m = 1")
    body.add_edge(mark, "m", body.add_write("out"), None, dace.Memlet("out[i - 1]"))
    return sdfg


def block_count(sdfg: dace.SDFG) -> str:
    (assignment,) = [e.data.assignments["nb"] for e in sdfg.all_interstate_edges() if "nb" in e.data.assignments]
    return assignment


def test_integer_division_on_an_edge_truncates():
    sdfg = block_count_sdfg(dace.int32)
    assert NormalizeIntegerDivision().apply_pass(sdfg, {}) == 1
    count = symbolic.pystr_to_symbolic(block_count(sdfg))
    n = symbolic.symbol("n")
    assert [count.subs(n, value) for value in (256, 300, -300)] == [1, 2, 0]


def test_float_division_on_an_edge_stays():
    sdfg = block_count_sdfg(dace.float64)
    assert NormalizeIntegerDivision().apply_pass(sdfg, {}) is None
    assert block_count(sdfg) == "(n + 255) / 256"


def test_canonicalized_block_loop_runs_its_block_count():
    sdfg = block_count_sdfg(dace.int32)
    canonicalize(sdfg)
    for count in (256, 257):
        out = np.zeros(8, np.int64)
        sdfg(n=np.int32(count), out=out)
        assert out.sum() == (count + 255) // 256, count


if __name__ == "__main__":
    test_parsed_dace_source_already_uses_int_floor()
    for source in ["(N + 1) * 4 // 8", "(N - 1) // 2", "floor(N / 2)", "(2 * N + 3) // 4"]:
        test_normalize_is_value_preserving_and_survives_codegen(source)
    for source in ["floor(sqrt(N))", "floor(0.5 * N)", "floor(log(N + 1))"]:
        test_a_floor_of_no_integer_quotient_keeps_its_floor(source)
    test_pass_rewrites_map_ranges_memlets_and_shapes()
    test_pass_is_a_noop_on_a_clean_sdfg()
    test_normalized_kernel_computes_the_same_numbers()
    test_integer_division_on_an_edge_truncates()
    test_float_division_on_an_edge_stays()
    test_canonicalized_block_loop_runs_its_block_count()
