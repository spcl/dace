# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Reproducers for Python and Triton backend failures found by the SC A100 Triton tournament."""

import ast
import contextlib
from collections.abc import Iterator

import numpy as np

import dace
from dace.codegen.python.dialects.triton import Triton
from dace.codegen.python.kernel import KernelAccesses, scalar

N = dace.symbol("N", dtype=dace.int64)


@contextlib.contextmanager
def python_backend() -> Iterator[None]:
    with dace.config.set_temporary("compiler", "backend", value="python"):
        yield


@dace.program
def shifted_sizes(out: dace.int64[4]):
    for lvl in range(4):
        s = N >> lvl
        out[lvl] = s


def test_a_symbolic_shift_of_a_loop_iterator_runs():
    out = np.zeros(4, np.int64)
    with python_backend():
        shifted_sizes.to_sdfg().compile()(out=out, N=64)

    assert out.tolist() == [64, 32, 16, 8]


def test_a_sized_c_type_cast_in_a_kernel_scalar_is_the_dialect_cast():
    """A zero of the index type reaches a kernel as ``int64_t(0)``, which is C++, not Triton."""
    assert scalar("int64_t(0)", Triton()) == "tl.cast(0, tl.int64)"
    assert scalar("int64(0)", Triton()) == "tl.cast(0, tl.int64)"


def test_a_dace_type_cast_in_a_kernel_tasklet_is_the_dialect_cast():
    """A tasklet converts with ``dace.float32(x)``, and a kernel has no ``dace`` module."""
    tree = KernelAccesses(dace.SDFG("kernel"), Triton()).visit(ast.parse("x = dace.float32(y) + double(z)"))

    assert ast.unparse(tree) == "x = tl.cast(y, tl.float32) + tl.cast(z, tl.float64)"


def test_the_builtin_extremum_of_two_values_in_a_kernel_tasklet_is_the_dialect_one():
    tree = KernelAccesses(dace.SDFG("kernel"), Triton()).visit(ast.parse("x = max(y, min(z, 1.0))"))

    assert ast.unparse(tree) == "x = Max(y, Min(z, 1.0))"


def test_an_abort_guard_in_a_kernel_calls_the_dialect_abort():
    """A precondition guard of the vectorizer is a tasklet ``if <condition>: abort()``, and ``abort`` is a host function."""
    emitter = Triton().emitter_type(dace.SDFG("kernel"), Triton())
    emitter.line("abort()")

    assert emitter.lines == ["tile_abort()"]


if __name__ == "__main__":
    test_a_symbolic_shift_of_a_loop_iterator_runs()
    test_a_sized_c_type_cast_in_a_kernel_scalar_is_the_dialect_cast()
    test_a_dace_type_cast_in_a_kernel_tasklet_is_the_dialect_cast()
    test_the_builtin_extremum_of_two_values_in_a_kernel_tasklet_is_the_dialect_one()
    test_an_abort_guard_in_a_kernel_calls_the_dialect_abort()
