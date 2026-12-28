# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests that a symbol is a name: expressions do not depend on which symbol objects DaCe created before."""

import pytest
import sympy

import dace
from dace import symbolic
from dace.sdfg.propagation import propagate_memlets_sdfg


# Reproducer: ``N + 1`` of one SDFG gave the ``N`` of another SDFG its type (SymPy's cache)
def test_a_composite_dimension_does_not_declare_its_symbols():
    first, second = dace.SDFG("first"), dace.SDFG("second")
    first.add_symbol("Shared", dace.int32)
    first.add_array("A", [dace.symbol("Shared", dace.int32) + 1], dace.float64)
    dimension = dace.symbol("Shared", dace.int64) + 1
    second.add_array("A", [dimension], dace.float64)
    state = second.add_state(is_start_block=True)
    tasklet = state.add_tasklet("fill", {}, {"o"}, "o = 1")
    state.add_edge(tasklet, "o", state.add_write("A"), None, dace.Memlet("A[0]"))
    assert not second.symbols
    with pytest.raises(dace.sdfg.InvalidSDFGError, match='"A" uses the undeclared symbol "Shared"'):
        second.validate()
    second.add_symbol("Shared", dace.int64)
    second.validate()


# Reproducer: ``int_floor(z, 3)`` printed as ``z / 3`` for a double ``z``, and a SymPy ``N`` differed from a DaCe ``N``
def test_printing_and_comparing_do_not_depend_on_symbol_objects():
    expr = symbolic.int_floor(symbolic.symbol("z"), sympy.Integer(3))
    integer = symbolic.Facts([], frozenset({"z"}))
    with symbolic.printing_facts(lambda: integer):
        assert symbolic.symstr(expr, cpp_mode=True) == "(((z) / (3)))"
    with symbolic.printing_facts(symbolic.Facts.none):
        assert symbolic.symstr(expr, cpp_mode=True) == "(int_floor(z, 3))"
    assert symbolic.symstr(expr, cpp_mode=True) == "(((z) / (3)))"
    assert not symbolic.inequal_symbols(sympy.Symbol("N"), symbolic.symbol("N"))


# Reproducer: ``inequal_symbols`` told a SymPy symbol from the DaCe symbol of the same name
# Reproducer: simplification under the range of ``i`` put ``i`` into the memlet outside the map
def test_a_memlet_outside_a_map_does_not_use_its_parameter():
    sdfg = dace.SDFG("parameter_leak")
    for name in ("M", "Z"):
        sdfg.add_symbol(name, dace.int64)
    sdfg.add_array("A", ["100*M*M + 100*Z*Z + 100"], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    _, _, map_exit = state.add_mapped_tasklet(
        "fill", {"i": "0:Z"}, {}, "o = i", {"o": dace.Memlet("A[M*i + Z]")}, external_edges=True
    )
    propagate_memlets_sdfg(sdfg)
    outer_edge = state.out_edges(map_exit)[0]
    assert "i" not in {str(name) for name in outer_edge.data.subset.free_symbols}
    sdfg.validate()

    outer_edge.data = dace.Memlet("A[i]")
    with pytest.raises(dace.sdfg.InvalidSDFGEdgeError, match="only an inner scope binds"):
        sdfg.validate()


if __name__ == "__main__":
    test_a_composite_dimension_does_not_declare_its_symbols()
    test_printing_and_comparing_do_not_depend_on_symbol_objects()
    test_a_memlet_outside_a_map_does_not_use_its_parameter()
