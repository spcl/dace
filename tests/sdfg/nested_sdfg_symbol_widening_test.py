# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import copy
import pathlib
import tempfile

import numpy as np
import pytest

import dace
from dace.sdfg import infer_types
from dace.sdfg.validation import InvalidSDFGError

N = dace.symbol("N", dace.int64)

OFFSET = 2**33


def _map_over_nested_sdfg(inner_type: dace.typeclass, mapped_value: str = "i", start: int = 0) -> dace.SDFG:
    """
    A map over ``start:start + N`` whose body is a nested SDFG writing its symbol ``n``, which is declared
    ``inner_type`` and mapped to ``mapped_value``, to ``A[i - start]``.
    """
    inner = dace.SDFG("inner")
    inner.add_symbol("n", inner_type)
    inner.add_array("a", [1], dace.int64)
    inner_state = inner.add_state()
    tasklet = inner_state.add_tasklet("write_n", {}, {"o"}, "o = n")
    inner_state.add_edge(tasklet, "o", inner_state.add_write("a"), None, dace.Memlet("a[0]"))

    sdfg = dace.SDFG("nested_sdfg_symbol_widening")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", [N], dace.int64)
    # The nested SDFG sees exactly its one-element connector, so the element of A goes through a view
    sdfg.add_view("A_element", [1], dace.int64)
    state = sdfg.add_state()
    map_entry, map_exit = state.add_map("m", {"i": f"{start}:{start} + N"})
    nsdfg = state.add_nested_sdfg(inner, {}, {"a"}, symbol_mapping={"n": mapped_value})
    state.add_nedge(map_entry, nsdfg, dace.Memlet())
    element = state.add_access("A_element")
    state.add_edge(nsdfg, "a", element, None, dace.Memlet("A_element[0]"))
    state.add_memlet_path(
        element, map_exit, state.add_write("A"), src_conn="views", memlet=dace.Memlet(f"A[i - {start}]")
    )
    return sdfg


def nested_symbol_program(
    name: str, outer_type: dace.typeclass, inner_type: dace.typeclass, body: str, extent: str = "8"
) -> dace.SDFG:
    """A nested SDFG declaring ``n`` as ``inner_type`` and writing ``body`` to ``a[k]`` for ``k`` in ``0:extent``;
    ``n`` is mapped to the outer symbol ``s`` of ``outer_type``."""
    inner = dace.SDFG(f"{name}_inner")
    inner.add_symbol("n", inner_type)
    inner.add_array("a", [8], dace.float64)
    inner_state = inner.add_state()
    map_entry, map_exit = inner_state.add_map("m", {"k": f"0:{extent}"})
    tasklet = inner_state.add_tasklet("w", {}, {"o"}, body)
    inner_state.add_nedge(map_entry, tasklet, dace.Memlet())
    inner_state.add_memlet_path(tasklet, map_exit, inner_state.add_write("a"), src_conn="o", memlet=dace.Memlet("a[k]"))

    sdfg = dace.SDFG(name)
    sdfg.add_symbol("s", outer_type)
    sdfg.add_array("A", [8], dace.float64)
    state = sdfg.add_state()
    nsdfg = state.add_nested_sdfg(inner, {}, {"a"}, symbol_mapping={"n": "s"})
    state.add_edge(nsdfg, "a", state.add_write("A"), None, dace.Memlet("A[0:8]"))
    return sdfg


def inferred_declaration(sdfg: dace.SDFG) -> dace.typeclass:
    infer_types.infer_connector_types(sdfg)
    return next(n.sdfg for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.NestedSDFG)).symbols["n"]


def test_symbol_narrower_than_a_map_parameter_is_an_error():
    with pytest.raises(InvalidSDFGError, match='"n" of inner has the type int, but its value "i" needs int64'):
        _map_over_nested_sdfg(dace.int32).validate()


# Reproducer (never remove): uint32 row pointers became int64 symbols, the iterator over a row stayed uint32 (spmv_2x)
def test_an_iterator_over_unsigned_row_pointers_is_as_wide_as_their_symbols():
    @dace.program
    def row_sums(starts: dace.uint32[5], values: dace.float64[8], sums: dace.float64[4]):
        for i in range(4):
            first = starts[i]
            last = starts[i + 1]
            for j in dace.map[first:last]:
                sums[i] += values[j]

    starts, values, sums = np.array([0, 2, 2, 5, 8], np.uint32), np.arange(8.0), np.zeros(4)
    row_sums.to_sdfg(simplify=True).validate()
    row_sums(starts, values, sums)
    assert np.array_equal(sums, [1, 0, 9, 18])


def test_value_beyond_32_bits_reaches_the_nested_sdfg():
    sdfg = _map_over_nested_sdfg(dace.int64, start=OFFSET)
    A = np.zeros(4, dtype=np.int64)
    sdfg(A=A, N=4)
    assert np.array_equal(A, np.arange(4, dtype=np.int64) + OFFSET)


def test_declared_wider_symbol_is_kept():
    sdfg = _map_over_nested_sdfg(dace.int64)
    sdfg.set_symbol_type("N", dace.int32)
    assert inferred_declaration(sdfg) == dace.int64


def test_a_number_needs_a_type_that_holds_it():
    _map_over_nested_sdfg(dace.int8, "100").validate()
    with pytest.raises(InvalidSDFGError, match='its value "300" needs int'):
        _map_over_nested_sdfg(dace.int8, "300").validate()


def test_a_specialized_symbol_keeps_its_type():
    sdfg = dace.SDFG("specialized")
    sdfg.add_symbol("n", dace.int32)
    sdfg.specialize({"n": 8})
    assert sdfg.constants_prop["n"][0].dtype == dace.int32
    with pytest.raises(TypeError, match="does not hold"):
        sdfg.specialize({"n": OFFSET})


def test_a_literal_does_not_make_an_expression_wider():
    sdfg = _map_over_nested_sdfg(dace.int32, "i + 1")
    sdfg.set_symbol_type("N", dace.int32)
    sdfg.validate()


def test_integer_symbol_mapped_to_a_float_stays_integer():
    """A ``double`` map bound does not compile; the value is truncated into the integer declaration instead."""
    sdfg = nested_symbol_program("int_symbol_float_value", dace.float64, dace.int32, "o = k", extent="n")
    assert inferred_declaration(sdfg) == dace.int32
    A = np.zeros(8)
    sdfg(A=A, s=5.0)
    assert np.array_equal(A, np.where(np.arange(8) < 5, np.arange(8), 0.0)), A


def test_unsigned_value_keeps_a_signed_declaration_signed():
    """``n - 10`` with n = 5 is -5, not 2**64 - 5."""
    sdfg = nested_symbol_program("signed_symbol_unsigned_value", dace.uint64, dace.int64, "o = n - 10")
    assert inferred_declaration(sdfg) == dace.int64
    A = np.zeros(8)
    sdfg(A=A, s=5)
    assert np.array_equal(A, np.full(8, -5.0)), A


def test_a_nested_sdfg_declares_a_parent_symbol_with_the_parent_type(tmp_path):
    """The nested SDFG took the type of the symbol object in the parent's descriptor (``int``) over the parent's
    declaration (``int64``). Both levels agree in memory, where the objects are shared, but a saved SDFG re-types each
    descriptor from its own level's declaration, and the reloaded connector no longer matched (ICON velocity
    tendencies after LoopToMap)."""
    sdfg = dace.SDFG("parent_declares_n")
    sdfg.add_symbol("n", dace.int64)
    sdfg.add_array("A", ["n"], dace.float64)  # the shape holds an untyped symbol object
    inner = dace.SDFG("body")
    inner.arrays["A"] = copy.deepcopy(sdfg.arrays["A"])  # as LoopToMap nests a loop body
    body = inner.add_state()
    one = body.add_tasklet("one", {}, {"o"}, "o = 1")
    body.add_edge(one, "o", body.add_write("A"), None, dace.Memlet("A[0]"))
    state = sdfg.add_state()
    nsdfg = state.add_nested_sdfg(inner, {}, {"A"})
    state.add_edge(nsdfg, "A", state.add_write("A"), None, dace.Memlet("A[0:n]"))

    assert inner.symbols["n"] == dace.int64, inner.symbols["n"]
    sdfg.save(str(tmp_path / "parent_declares_n.sdfg"))
    dace.SDFG.from_file(str(tmp_path / "parent_declares_n.sdfg")).validate()


if __name__ == "__main__":
    test_symbol_narrower_than_a_map_parameter_is_an_error()
    test_an_iterator_over_unsigned_row_pointers_is_as_wide_as_their_symbols()
    test_value_beyond_32_bits_reaches_the_nested_sdfg()
    test_declared_wider_symbol_is_kept()
    test_a_number_needs_a_type_that_holds_it()
    test_a_specialized_symbol_keeps_its_type()
    test_a_literal_does_not_make_an_expression_wider()
    test_integer_symbol_mapped_to_a_float_stays_integer()
    test_unsigned_value_keeps_a_signed_declaration_signed()
    test_a_nested_sdfg_declares_a_parent_symbol_with_the_parent_type(pathlib.Path(tempfile.mkdtemp()))
