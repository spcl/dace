# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Tests for deferred replacement expansion: calls with a registered replacement emit a
:class:`~dace.sdfg.analysis.schedule_tree.treenodes.ReplacementCallNode`,
which ``tree_to_sdfg`` expands through the classic replacement implementation
(reusing it instead of reimplementing each call as tree emission).
"""

import os
from unittest import mock

import numpy as np
import pytest

import dace
from dace.frontend.python import nextgen
from dace.frontend.python.common import InvalidProgram
from dace.libraries.blas.environments.intel_mkl import IntelMKL
from dace.libraries.blas.environments.openblas import OpenBLAS
from dace.libraries.lapack.environments.cusolverdn import cuSolverDn
from dace.sdfg.analysis.schedule_tree import treenodes as tn
from dace.transformation.dataflow import MapFusionVertical


def _nodes_of_type(tree, node_type):
    return [node for node in tree.preorder_traversal() if isinstance(node, node_type)]


def test_sum_tuple_axis_structure():

    @dace.program
    def prog(A: dace.float64[4, 5, 6]):
        return np.sum(A, axis=(0, 2))

    tree = nextgen.parse_program(prog)
    assert not _nodes_of_type(tree, tn.PythonCallbackNode)
    calls = _nodes_of_type(tree, tn.ReplacementCallNode)
    assert len(calls) == 1
    assert calls[0].qualname == "numpy.sum"
    assert calls[0].keyword_arguments == {"axis": (0, 2)}
    assert calls[0].data_arguments == {"A"}


def test_sum_tuple_axis_execution():

    @dace.program
    def prog(A: dace.float64[4, 5, 6]):
        return np.sum(A, axis=(0, 2))

    tree = nextgen.parse_program(prog)
    func = tree.as_sdfg().compile()
    A = np.random.rand(4, 5, 6)
    assert np.allclose(func(A=A), A.sum(axis=(0, 2)))


def test_max_tuple_axis_execution():

    @dace.program
    def prog(A: dace.float64[4, 5, 6]):
        return np.max(A, axis=(1, 2))

    tree = nextgen.parse_program(prog)
    assert not _nodes_of_type(tree, tn.PythonCallbackNode)
    func = tree.as_sdfg().compile()
    A = np.random.rand(4, 5, 6)
    assert np.allclose(func(A=A), A.max(axis=(1, 2)))


def test_mean_execution():
    """numpy.mean chains two replacements through NestedCall states."""

    @dace.program
    def prog(A: dace.float64[4, 5, 6]):
        return np.mean(A, axis=(0, 1))

    tree = nextgen.parse_program(prog)
    assert not _nodes_of_type(tree, tn.PythonCallbackNode)
    func = tree.as_sdfg().compile()
    A = np.random.rand(4, 5, 6)
    assert np.allclose(func(A=A), A.mean(axis=(0, 1)))


def test_transpose_execution():

    @dace.program
    def prog(A: dace.float64[4, 5, 6]):
        return np.transpose(A, (2, 0, 1))

    tree = nextgen.parse_program(prog)
    assert not _nodes_of_type(tree, tn.PythonCallbackNode)
    func = tree.as_sdfg().compile()
    A = np.random.rand(4, 5, 6)
    assert np.allclose(func(A=A), np.transpose(A, (2, 0, 1)))


def test_scalar_axis_defers_to_the_replacement():
    """A single constant axis lowers through the deferred replacement
    expansion, which produces a Reduce library node -- not the WCR map the
    frontend used to emit itself, which was correct but left nothing for the
    reduction expansions and tiling heuristics to recognize."""

    @dace.program
    def prog(A: dace.float64[4, 5]):
        return np.sum(A, axis=1)

    tree = nextgen.parse_program(prog)
    assert not _nodes_of_type(tree, tn.PythonCallbackNode)
    calls = _nodes_of_type(tree, tn.ReplacementCallNode)
    assert [node.qualname for node in calls] == ["numpy.sum"]
    assert calls[0].keyword_arguments == {"axis": 1}

    A = np.random.rand(4, 5)
    assert np.allclose(prog(A), A.sum(axis=1))


def test_ufunc_reduce_method_structure():
    """``numpy.add.reduce(...)`` -- an ast.Attribute call whose base resolves
    to a numpy.ufunc -- routes through the ufunc registry keyspace
    (get_ufunc('reduce')) via a
    ReplacementCallNode tagged with ufunc_name/ufunc_method, rather than
    going untyped as a plain "reduce" free-function call."""

    @dace.program
    def prog(A: dace.int32[10]):
        return np.add.reduce(A)

    tree = nextgen.parse_program(prog)
    assert not _nodes_of_type(tree, tn.PythonCallbackNode)
    calls = _nodes_of_type(tree, tn.ReplacementCallNode)
    assert len(calls) == 1
    assert calls[0].ufunc_name == "add"
    assert calls[0].ufunc_method == "reduce"
    assert calls[0].data_arguments == {"A"}


def test_ufunc_reduce_axis_execution():

    @dace.program
    def prog(A: dace.int32[2, 3, 4]):
        return np.add.reduce(A, axis=(0, 2))

    tree = nextgen.parse_program(prog)
    assert not _nodes_of_type(tree, tn.PythonCallbackNode)
    func = tree.as_sdfg().compile()
    A = np.random.randint(1, 10, size=(2, 3, 4)).astype(np.int32)
    assert np.array_equal(func(A=A), np.add.reduce(A, axis=(0, 2)))


def test_ufunc_accumulate_execution():
    # A 2-D (not 1-D) array: implement_ufunc_accumulate's map over the
    # non-accumulated dimensions degenerates to a zero-parameter map for a
    # 1-D input, an unrelated pre-existing gap in the registry
    # implementation itself (shared with classic, not a nextgen routing
    # issue) -- matches the shapes ufunc_support_test.py's own accumulate
    # coverage uses (never 1-D).

    @dace.program
    def prog(A: dace.int32[3, 4]):
        return np.add.accumulate(A)

    tree = nextgen.parse_program(prog)
    assert not _nodes_of_type(tree, tn.PythonCallbackNode)
    func = tree.as_sdfg().compile()
    A = np.random.randint(1, 10, size=(3, 4)).astype(np.int32)
    assert np.array_equal(func(A=A), np.add.accumulate(A))


def test_ufunc_outer_execution():

    @dace.program
    def prog(A: dace.int32[3], B: dace.int32[3]):
        return np.add.outer(A, B)

    tree = nextgen.parse_program(prog)
    assert not _nodes_of_type(tree, tn.PythonCallbackNode)
    func = tree.as_sdfg().compile()
    A = np.random.randint(1, 10, size=(3,)).astype(np.int32)
    B = np.random.randint(1, 10, size=(3,)).astype(np.int32)
    assert np.array_equal(func(A=A, B=B), np.add.outer(A, B))


def test_ufunc_keyword_argument_execution():
    """A direct ufunc call (no method) with a keyword argument, previously
    rejected outright, now defers to the registry ufunc implementation
    instead of the lightweight no-keyword elementwise mechanism. (A bare
    `np.add(A, B, out=C)` statement, with no assignment, hits the separate
    and unrelated `target is None` gap -- use a return instead, matching
    ufunc_support_test.py::test_ufunc_add_where's pattern.)"""

    @dace.program
    def prog(A: dace.int32[10], B: dace.int32[10], W: dace.bool_[10]):
        return np.add(A, B, where=W)

    tree = nextgen.parse_program(prog)
    assert not _nodes_of_type(tree, tn.PythonCallbackNode)
    calls = _nodes_of_type(tree, tn.ReplacementCallNode)
    assert len(calls) == 1
    assert calls[0].ufunc_name == "add"
    assert calls[0].ufunc_method is None
    func = tree.as_sdfg().compile()
    A = np.random.randint(1, 10, size=(10,)).astype(np.int32)
    B = np.random.randint(1, 10, size=(10,)).astype(np.int32)
    W = np.random.randint(2, size=(10,)).astype(np.bool_)
    C = func(A=A, B=B, W=W)
    assert np.array_equal((A + B)[W], C[W])


def test_ufunc_unsupported_keyword_falls_back():
    """A keyword the registry ufunc implementation does not understand stays
    a callback rather than silently being dropped."""

    @dace.program
    def prog(A: dace.int32[10], B: dace.int32[10]):
        return np.add(A, B, casting="unsafe", nonexistent_kwarg=1)

    tree = nextgen.parse_program(prog)
    assert _nodes_of_type(tree, tn.PythonCallbackNode)
    assert not _nodes_of_type(tree, tn.ReplacementCallNode)


def test_concatenate_sequence_of_containers_structure():
    """A static sequence whose elements are data containers (e.g. the
    ``(A, B)`` in ``numpy.concatenate((A, B))``) passes through as a list of
    container names, rather than being rejected as an un-representable
    by-value argument."""

    @dace.program
    def prog(A: dace.float64[4, 5], B: dace.float64[4, 5]):
        return np.concatenate((A, B))

    tree = nextgen.parse_program(prog)
    assert not _nodes_of_type(tree, tn.PythonCallbackNode)
    calls = _nodes_of_type(tree, tn.ReplacementCallNode)
    assert len(calls) == 1
    assert calls[0].qualname == "numpy.concatenate"
    assert calls[0].arguments == [("A", "B")]
    assert calls[0].data_arguments == {"A", "B"}


def test_concatenate_sequence_of_containers_execution():

    @dace.program
    def prog(A: dace.float64[4, 5], B: dace.float64[4, 5]):
        return np.concatenate((A, B))

    tree = nextgen.parse_program(prog)
    func = tree.as_sdfg().compile()
    A = np.random.rand(4, 5)
    B = np.random.rand(4, 5)
    assert np.allclose(func(A=A, B=B), np.concatenate((A, B)))


def test_hstack_list_of_containers_execution():

    @dace.program
    def prog(A: dace.float64[4, 5], B: dace.float64[4, 5]):
        return np.hstack([A, B])

    tree = nextgen.parse_program(prog)
    assert not _nodes_of_type(tree, tn.PythonCallbackNode)
    func = tree.as_sdfg().compile()
    A = np.random.rand(4, 5)
    B = np.random.rand(4, 5)
    assert np.allclose(func(A=A, B=B), np.hstack([A, B]))


def test_reshape_to_another_size():

    @dace.program
    def prog(A: dace.float64[6]):
        b = np.reshape(A, (2, 4))
        return b + 1.0

    with pytest.raises(InvalidProgram, match="Cannot reshape"):
        nextgen.parse_program(prog)


def test_reshape_view_execution():
    """Both ``A.reshape(shape)`` and ``numpy.reshape(A, shape)`` resolve
    through the dedicated frontend view path (no callback, no
    ReplacementCallNode) and produce identical, correct results."""

    @dace.program
    def prog_method(A: dace.float64[6]):
        b = A.reshape((2, 3))
        return b + 1.0

    @dace.program
    def prog_function(A: dace.float64[6]):
        b = np.reshape(A, (2, 3))
        return b + 1.0

    A = np.random.rand(6)
    expected = np.reshape(A, (2, 3)) + 1.0

    for prog in (prog_method, prog_function):
        tree = nextgen.parse_program(prog)
        assert not _nodes_of_type(tree, tn.PythonCallbackNode)
        assert not _nodes_of_type(tree, tn.ReplacementCallNode)
        assert _nodes_of_type(tree, tn.ViewNode)
        func = tree.as_sdfg().compile()
        assert np.allclose(func(A=A), expected)


def test_fill_bare_statement_execution():
    """A bare-statement, zero-output method call (``A.fill(value)``, no
    assignment target) lowers through deferred replacement expansion."""

    @dace.program
    def prog(A: dace.float64[10]):
        A.fill(2.0)

    tree = nextgen.parse_program(prog)
    assert not _nodes_of_type(tree, tn.PythonCallbackNode)
    calls = _nodes_of_type(tree, tn.ReplacementCallNode)
    assert len(calls) == 1
    assert calls[0].qualname == "fill"
    assert calls[0].receiver == "A"

    func = tree.as_sdfg().compile()
    A = np.random.rand(10)
    func(A=A)
    assert np.allclose(A, np.full(10, 2.0))


def test_unused_result():

    @dace.program
    def prog(A: dace.float64[4, 5, 6]):
        np.sum(A, axis=(0, 2))
        A[0, 0, 0] = 1

    A = np.zeros((4, 5, 6))
    tree = nextgen.parse_program(prog)
    assert not _nodes_of_type(tree, tn.PythonCallbackNode)
    tree.as_sdfg()(A=A)
    assert A[0, 0, 0] == 1


# --- Expansion inside a dataflow scope (a map body becomes a nested SDFG)


def _build(program, *arguments):
    from dace.sdfg.analysis.schedule_tree.tree_to_sdfg import from_schedule_tree

    tree = nextgen.parse_program(program, *arguments)
    assert not _nodes_of_type(tree, tn.PythonCallbackNode)
    sdfg = from_schedule_tree(tree)
    sdfg.validate()
    return sdfg


def test_replacement_in_map_execution():
    """A registry call inside a map expands in the nested SDFG the map body
    becomes, instead of falling back to the interpreter."""

    @dace.program
    def prog(A: dace.float64[4, 8], out: dace.float64[4]):
        for i in dace.map[0:4]:
            out[i] = np.mean(A[i])

    A = np.random.rand(4, 8)
    out = np.zeros(4)
    _build(prog, A, out)(A=A, out=out)
    assert np.allclose(out, A.mean(axis=1))


def test_reduce_in_map_execution():

    @dace.program
    def prog(A: dace.float64[4, 8], out: dace.float64[4]):
        for i in dace.map[0:4]:
            out[i] = dace.reduce(lambda a, b: a + b, A[i], identity=0)

    A = np.random.rand(4, 8)
    out = np.zeros(4)
    _build(prog, A, out)(A=A, out=out)
    assert np.allclose(out, A.sum(axis=1))


def test_reduce_with_output_argument_in_map_execution():
    """The replacement writes an ARGUMENT rather than its result, so the
    nested SDFG's output connectors cannot be read off the call node."""
    N = dace.symbol("N")

    @dace.program
    def summed(X_in: dace.float32[N], X_out: dace.float32[1]):
        dace.reduce(lambda a, b: a + b, X_in, X_out, identity=0)

    @dace.program
    def prog(A: dace.float32[4, 8], out: dace.float32[4, 1]):
        for i in dace.map[0:4]:
            summed(A[i], out[i])

    A = np.random.rand(4, 8).astype(np.float32)
    out = np.zeros((4, 1), np.float32)
    _build(prog, A, out)(A=A, out=out)
    assert np.allclose(out.squeeze(), A.sum(axis=1), rtol=1e-5)


@dace.program
def _reshape_transposed(a: dace.float64[4, 3, 2], b: dace.float64[24]):
    result = np.reshape(np.transpose(a, axes=(1, 0, 2)), (6, 4))
    result[0, 1] = 100  # NumPy makes a copy here, so ``a`` does not change
    b[:] = np.reshape(result * 2, (24,))


@dace.program
def _reshape_columns(a: dace.float64[4, 3, 2], b: dace.float64[24]):
    for k in range(2):
        b[k * 12 : (k + 1) * 12] = np.reshape(a[:, :, k], (12,))


@pytest.mark.parametrize("program", [_reshape_transposed, _reshape_columns])
def test_reshape_that_copies_is_not_a_callback(program):
    """If the elements are not in the order of the new shape, the result is a view of a copy, not of the argument."""
    a, b, expected = np.random.rand(4, 3, 2), np.zeros(24), np.zeros(24)
    a_expected = a.copy()
    tree = nextgen.parse_program(program, a, b)
    assert not any(isinstance(node, tn.PythonCallbackNode) for node in tree.preorder_traversal())
    program(a, b)
    program.f(a_expected, expected)
    assert np.allclose(b, expected)
    assert np.allclose(a, a_expected)


@dace.program
def _dot_of_slices(a: dace.float64[8, 8], b: dace.float64[8]):
    for i in range(8):
        b[i] = np.dot(a[i, :i], b[:i]) + 1


def test_slices_as_operands_are_not_copied():
    a, b, expected = np.random.rand(8, 8), np.zeros(8), np.zeros(8)
    tree = nextgen.parse_program(_dot_of_slices, a, b)
    created = [descriptor for descriptor in tree.containers.values() if descriptor.transient]
    assert all(isinstance(descriptor, dace.data.View) or descriptor.total_size == 1 for descriptor in created)
    _dot_of_slices(a, b)
    _dot_of_slices.f(a, expected)
    assert np.allclose(b, expected)


@dace.program
def _update_with_replacement(a: dace.float64[8, 8]):
    for k in range(8):
        a[:] = np.minimum(a[:], np.add.outer(a[:, k], a[k, :]))


def test_elementwise_update_through_a_slice_is_not_copied():
    a = np.random.rand(8, 8)
    expected = a.copy()
    tree = nextgen.parse_program(_update_with_replacement, a)
    assert not any(name.startswith("__overlap") for name in tree.containers)
    _update_with_replacement(a)
    _update_with_replacement.f(expected)
    assert np.allclose(a, expected)


def test_update_of_a_named_slice_is_not_copied():

    @dace.program
    def update(a: dace.float64[8, 8]):
        part = a[2:6, 1:5]
        part *= 5

    a = np.random.rand(8, 8)
    expected = a.copy()
    assert not any(name.startswith("__overlap") for name in nextgen.parse_program(update, a).containers)
    update(a)
    update.f(expected)
    assert np.allclose(a, expected)


@dace.program
def _array_with_loop_variable_as_size(a: dace.float64[5, 6], b: dace.float64[5], n: dace.int64):
    for i in range(1, n):
        ones = np.ones(i)
        for j in dace.map[0:5]:
            local = np.zeros(3)
            for k in range(3):
                if a[j, k] > 0.5:
                    local[k] = ones[0] + i
                else:
                    local[k] = ones[i - 1] * a[j, k]
            b[j] += local[0] + local[2]


@dace.program
def _array_with_computed_size(a: dace.float64[5, 6], b: dace.float64[5], n: dace.int64):
    size = n + 2
    ones = np.ones(size)
    for j in dace.map[0:5]:
        local = np.zeros(3)
        for k in range(3):
            if a[j, k] > 0.5:
                local[k] = ones[0] + n
            else:
                local[k] = ones[size - 1] * a[j, k]
        b[j] += local[0] + local[2]


@pytest.mark.parametrize("program", [_array_with_loop_variable_as_size, _array_with_computed_size])
def test_symbols_have_the_same_type_in_nested_sdfgs(program):
    a, result, expected = np.random.rand(5, 6), np.zeros(5), np.zeros(5)
    program(a, result, 5)
    program.f(a, expected, 5)
    assert np.allclose(result, expected)


@dace.program
def _overwrite_argument(a: dace.float64[4, 4]):
    a[:, 0:2] = np.dot(a[:, 1:3], a[1:3, 1:3])


def test_overwritten_operand_is_read_first():
    a = np.random.rand(4, 4)
    expected = a.copy()
    _overwrite_argument(a)
    _overwrite_argument.f(expected)
    assert np.allclose(a, expected)


SIZE = dace.symbol("SIZE", dtype=dace.int64)


@dace.program
def _where(a: dace.float64[SIZE], b: dace.float64[SIZE]):
    b[:] = np.where(a > 0, 0, a * 2)


def test_symbols_have_the_declared_type():
    """Otherwise, the range ``0:SIZE`` is not equal to the shape ``SIZE``, which prevents fusion."""
    sdfg = _where.to_sdfg(simplify=True)
    maps = [node.map for state in sdfg.states() for node in state.nodes() if isinstance(node, dace.nodes.MapEntry)]
    assert len(maps) > 1
    assert all(each.range == maps[0].range for each in maps)
    assert sdfg.apply_transformations_repeated(MapFusionVertical) == len(maps) - 1


def _cholesky_runs_in_python(has_device_library: bool) -> bool:
    """Whether a factorization is a callback on a machine without LAPACK, with or without the library for GPUs."""

    @dace.program
    def program(A: dace.float64[4, 4]):
        return np.linalg.cholesky(A)

    missing = staticmethod(lambda: False)
    with (
        mock.patch.object(OpenBLAS, "is_installed", missing),
        mock.patch.object(IntelMKL, "is_installed", missing),
        mock.patch.object(cuSolverDn, "is_installed", staticmethod(lambda: has_device_library), create=True),
        mock.patch.dict(os.environ, {"DACE_frontend_strict_fallback": "0"}),
    ):
        tree = nextgen.parse_program(program)
    return bool(_nodes_of_type(tree, tn.PythonCallbackNode))


def test_function_of_missing_library_runs_in_python():
    assert _cholesky_runs_in_python(has_device_library=False)


def test_function_of_missing_library_is_kept_for_device():
    """The graph can still be moved to a GPU, whose implementation of the node can be compiled."""
    assert not _cholesky_runs_in_python(has_device_library=True)


if __name__ == "__main__":
    test_reshape_that_copies_is_not_a_callback(_reshape_transposed)
    test_reshape_that_copies_is_not_a_callback(_reshape_columns)
    test_slices_as_operands_are_not_copied()
    test_elementwise_update_through_a_slice_is_not_copied()
    test_update_of_a_named_slice_is_not_copied()
    test_overwritten_operand_is_read_first()
    test_symbols_have_the_declared_type()
    for _program in [_array_with_loop_variable_as_size, _array_with_computed_size]:
        test_symbols_have_the_same_type_in_nested_sdfgs(_program)
    test_sum_tuple_axis_structure()
    test_sum_tuple_axis_execution()
    test_max_tuple_axis_execution()
    test_mean_execution()
    test_transpose_execution()
    test_scalar_axis_defers_to_the_replacement()
    test_ufunc_reduce_method_structure()
    test_ufunc_reduce_axis_execution()
    test_ufunc_accumulate_execution()
    test_ufunc_outer_execution()
    test_ufunc_keyword_argument_execution()
    test_ufunc_unsupported_keyword_falls_back()
    test_concatenate_sequence_of_containers_structure()
    test_concatenate_sequence_of_containers_execution()
    test_hstack_list_of_containers_execution()
    test_reshape_to_another_size()
    test_reshape_view_execution()
    test_fill_bare_statement_execution()
    test_unused_result()
    test_replacement_in_map_execution()
    test_reduce_in_map_execution()
    test_reduce_with_output_argument_in_map_execution()
    test_function_of_missing_library_runs_in_python()
    test_function_of_missing_library_is_kept_for_device()
