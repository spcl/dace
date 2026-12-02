# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Reproducers for Python and Triton backend failures found by the SC A100 Triton tournament."""

import ast
import contextlib
from collections.abc import Iterator

import numpy as np

import dace
from dace.codegen.python.dialects.triton import Triton
from dace.codegen.python.emit import kernel_containers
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


def test_the_select_of_a_scalar_tasklet_in_a_kernel_is_the_dialect_select():
    tree = KernelAccesses(dace.SDFG("kernel"), Triton()).visit(ast.parse("x = ITE(c, a, 0.0)"))

    assert ast.unparse(tree) == "x = tl.where(c, a, 0.0)"


def test_a_global_array_only_a_kernel_accesses_is_left_to_the_host_to_allocate():
    sdfg = dace.SDFG("kernel_buffers")
    sdfg.add_array("a", [8], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_scalar("shared", dace.float64, storage=dace.StorageType.GPU_Global, transient=True)
    sdfg.add_scalar("local", dace.float64, storage=dace.StorageType.Register, transient=True)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("kernel", {"i": "0:8"}, schedule=dace.ScheduleType.GPU_Device)
    tasklet = state.add_tasklet("copy", {"x"}, {"y", "z"}, "y = x\nz = x")
    state.add_memlet_path(state.add_read("a"), entry, tasklet, dst_conn="x", memlet=dace.Memlet("a[i]"))
    state.add_edge(tasklet, "y", state.add_write("shared"), None, dace.Memlet("shared[0]"))
    state.add_edge(tasklet, "z", state.add_write("local"), None, dace.Memlet("local[0]"))

    assert kernel_containers(sdfg) == {"local"}


def test_an_abort_guard_in_a_kernel_calls_the_dialect_abort():
    """A precondition guard of the vectorizer is a tasklet ``if <condition>: abort()``, and ``abort`` is a host function."""
    emitter = Triton().emitter_type(dace.SDFG("kernel"), Triton())
    emitter.line("abort()")

    assert emitter.lines == ["tile_abort()"]


def test_a_tasklet_casts_with_the_c_type_names_it_was_written_with():
    sdfg = dace.SDFG("c_casts")
    sdfg.add_array("out", [2], dace.float64)
    state = sdfg.add_state()
    tasklet = state.add_tasklet("cast", {}, {"a", "b"}, "a = double(3)\nb = int64_t(2.5)")
    state.add_edge(tasklet, "a", state.add_write("out"), None, dace.Memlet("out[0]"))
    state.add_edge(tasklet, "b", state.add_write("out"), None, dace.Memlet("out[1]"))
    out = np.zeros(2)
    with python_backend():
        sdfg.compile()(out=out)

    assert out.tolist() == [3.0, 2.0]


if __name__ == "__main__":
    test_a_symbolic_shift_of_a_loop_iterator_runs()
    test_a_sized_c_type_cast_in_a_kernel_scalar_is_the_dialect_cast()
    test_a_dace_type_cast_in_a_kernel_tasklet_is_the_dialect_cast()
    test_the_builtin_extremum_of_two_values_in_a_kernel_tasklet_is_the_dialect_one()
    test_the_select_of_a_scalar_tasklet_in_a_kernel_is_the_dialect_select()
    test_a_global_array_only_a_kernel_accesses_is_left_to_the_host_to_allocate()
    test_an_abort_guard_in_a_kernel_calls_the_dialect_abort()
    test_a_tasklet_casts_with_the_c_type_names_it_was_written_with()
