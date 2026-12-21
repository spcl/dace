# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Negative-index semantics: the SDFG IR never wraps, the Python frontend cleans literals while it parses.

The SDFG IR gives a negative index one meaning wherever it appears -- a memlet subset, a map range, an inter-state
edge: it is the plain index, and an access that falls outside the data container is invalid. Nothing adds the shape
of the dimension, so an index that only becomes negative after constant or symbol propagation stays negative, and
code generation emits it as it is. The Python frontend is the one place that keeps Python's meaning for the negative
literals of a ``@dace.program``, by adding the dimension size at parse time (see :ref:`negative-indices`).
"""

import ast

import numpy as np
import pytest

import dace
from dace.frontend.python import astutils
from dace.sdfg.utils import specialize_scalar
from dace.transformation.passes.constant_propagation import ConstantPropagation
from dace.transformation.passes.symbol_propagation import SymbolPropagation


def _subset(text: str, arrays):
    """The ``astrange_to_symrange`` result of a subscript written as source text, with array sizes known."""
    node = ast.parse(f"A[{text}]").body[0].value
    return astutils.subscript_to_slice(node, arrays, without_array=True)


@pytest.fixture
def arrays():
    sdfg = dace.SDFG("negative_index_subscript")
    sdfg.add_array("A", [25, 2], dace.int32)
    return sdfg.arrays


def test_a_negative_literal_index_is_not_wrapped(arrays):
    """``A[-1, 0]`` in the IR is ``(-1, 0)``; the dimension size of 25 is never added."""
    assert _subset("-1, 0", arrays) == [(-1, -1, 1), (0, 0, 1)]


def test_a_computed_negative_index_is_not_wrapped(arrays):
    """``(-1) + (-9)`` is what propagation leaves of a Fortran offset index; it folds to -10, never to 15."""
    assert _subset("(-1) + (-9), 0", arrays) == [(-10, -10, 1), (0, 0, 1)]


def test_a_negative_slice_bound_is_not_wrapped(arrays):
    """``A[-5:-1]`` in the IR is the inclusive range -5..-2, not 20..23."""
    assert _subset("-5:-1", arrays) == [(-5, -2, 1), (0, 1, 1)]


def propagation_view_sdfg(name: str) -> dace.SDFG:
    """An inter-state array read indexed Fortran-style, the form propagation folds into a negative constant.

    ``table[-offset_d0 + rlend, ...]`` is the offset-relative arithmetic the Fortran frontend emits. Propagation
    substitutes ``rlend = -9`` and the specialized offsets, leaving ``table[(-1) + (-9), ...]``.
    """
    sdfg = dace.SDFG(name)
    sdfg.add_array("table", shape=(25, 2), strides=(1, 25), dtype=dace.int32)
    sdfg.add_array("out", shape=(1,), dtype=dace.int32)
    for symbol in ("offset_d0", "offset_d1", "n_childdom", "rlend", "endblk"):
        sdfg.add_symbol(symbol, dace.int32)
    first = sdfg.add_state("first", is_start_block=True)
    second = sdfg.add_state_after(first, "second")
    third = sdfg.add_state_after(second, "third")
    for edge in sdfg.edges():
        if edge.src is first and edge.dst is second:
            edge.data.assignments["rlend"] = "-9"
        elif edge.src is second and edge.dst is third:
            edge.data.assignments["endblk"] = (
                "table[-offset_d0 + rlend, -offset_d1 + ((1) if (n_childdom < 1) else (n_childdom))]"
            )
    tasklet = third.add_tasklet("write_result", {}, {"o"}, "o = endblk")
    third.add_edge(tasklet, "o", third.add_write("out"), None, dace.Memlet("out[0]"))
    return sdfg


def _propagate(sdfg: dace.SDFG, passes: str) -> None:
    """Runs the simplify passes the miscompile needed, then specializes the symbols the Fortran program would."""
    transforms = [SymbolPropagation()] if passes == "symbol" else [SymbolPropagation(), ConstantPropagation()]
    for transform in transforms:
        transform.apply_pass(sdfg, {})
    _specialize(sdfg)


def _specialize(sdfg: dace.SDFG) -> None:
    """Binds the three symbols the Fortran program knows at this point, as the reproducer does."""
    for symbol, value in (("offset_d0", 1), ("offset_d1", 1), ("n_childdom", 0)):
        specialize_scalar(sdfg, symbol, value)


def _run_through_view(sdfg: dace.SDFG) -> int:
    """Compile and run ``sdfg`` on a ``base[17:, :]`` view, the logical-index-1 shift of the original miscompile."""
    compiled = sdfg.compile()
    base = np.empty((42, 2), dtype=np.int32, order="F")
    base[:, 0] = 2 * np.arange(42, dtype=np.int32)
    base[:, 1] = 2 * np.arange(42, dtype=np.int32) + 1
    out = np.zeros(1, dtype=np.int32)
    with dace.config.set_temporary("compiler", "allow_view_arguments", value=True):
        compiled(table=base[17:, :], out=out)
    return int(out[0])


@pytest.mark.parametrize("passes", ("symbol", "all"))
def test_a_propagated_offset_index_reads_the_element_it_names(passes):
    """The original miscompile: propagation folded ``table[(-1) + (-9)]`` and code generation added 25, reading 15.

    Before the fix this returned 64 instead of 14. A negative index that propagation produces is out of range in
    the IR and is not rewritten, so the transformed SDFG reads the same element as the untransformed one.
    """
    reference = propagation_view_sdfg(f"negative_index_reference_{passes}")
    _specialize(reference)
    expected = _run_through_view(reference)

    sdfg = propagation_view_sdfg(f"negative_index_propagated_{passes}")
    _propagate(sdfg, passes)

    assert _run_through_view(sdfg) == expected == 14


def test_the_code_generator_emits_the_propagated_index_unchanged():
    """The miscompile came from codegen re-parsing ``table[(-1) + (-9)]`` and adding the shape; it emits -10."""
    sdfg = propagation_view_sdfg("negative_index_codegen")
    _propagate(sdfg, "all")

    assignment = next(
        e.data.assignments["endblk"] for e in sdfg.all_interstate_edges() if "endblk" in e.data.assignments
    )
    assert "(- 1)" in assignment and "(- 9)" in assignment, assignment

    code = sdfg.generate_code()[0].clean_code
    table_reads = [line.strip() for line in code.splitlines() if "table[" in line]
    assert any("table[-10]" in line.replace(" ", "") for line in table_reads), table_reads


@dace.program
def frontend_negative_index(A: dace.int64[10]):
    """A negative literal index and a negative literal slice bound in a ``@dace.program``."""
    return A[-2], A[-5:-1]


def test_a_python_program_keeps_python_negative_indexing():
    """``A[-2]`` and ``A[-5:-1]`` read from the back, as the same expression does in NumPy."""
    A = np.arange(10, dtype=np.int64) * 11
    last_but_one, middle = frontend_negative_index(A)
    assert np.asarray(last_but_one) == A[-2]
    assert np.array_equal(np.asarray(middle), A[-5:-1])


@dace.program
def frontend_folded_negative_index(A: dace.int64[10]):
    """A negative constant the user folded: ``-5 + 2`` is ``-3`` before any symbol is bound."""
    return A[-5 + 2]


def test_a_python_program_keeps_the_python_meaning_of_a_folded_negative_constant():
    """The frontend cleans a folded negative constant as it cleans a literal, since only the user wrote it."""
    A = np.arange(10, dtype=np.int64) * 11
    assert np.asarray(frontend_folded_negative_index(A)) == A[-3]


if __name__ == "__main__":
    _sdfg = dace.SDFG("negative_index_subscript")
    _sdfg.add_array("A", [25, 2], dace.int32)
    test_a_negative_literal_index_is_not_wrapped(_sdfg.arrays)
    test_a_computed_negative_index_is_not_wrapped(_sdfg.arrays)
    test_a_negative_slice_bound_is_not_wrapped(_sdfg.arrays)
    for _passes in ("symbol", "all"):
        test_a_propagated_offset_index_reads_the_element_it_names(_passes)
    test_the_code_generator_emits_the_propagated_index_unchanged()
    test_a_python_program_keeps_python_negative_indexing()
    test_a_python_program_keeps_the_python_meaning_of_a_folded_negative_constant()
