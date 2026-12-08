# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Reproducers for Python and Triton backend failures found by the SC A100 Triton tournament."""

import ast
import contextlib
from collections.abc import Iterator

import numpy as np

import dace
from dace.codegen.python.dialects.triton import Triton
from dace.codegen.python.emit import kernel_containers
from dace.codegen.python.kernel import KernelAccesses, is_host_value, scalar
from dace.codegen.python.prepare import demote_kernel_scalars
from dace.libraries.tileops import TileITE
from dace.libraries.tileops.kinds import SYMBOL, TILE
from dace.transformation.passes.vectorization.convert_tasklets_to_tile_ops import ConvertTaskletsToTileOps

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


@dace.program
def doubled(a: dace.float64[N]):
    return a * 2.0


def test_the_host_function_allocates_and_returns_its_result():
    """dbcsr, minife and vector_stencil_4d_vc return their result: a caller of the generated host function (the
    benchmark adapter) has no ``__return`` array to pass."""
    a = np.arange(5, dtype=np.float64)
    with python_backend():
        compiled = doubled.to_sdfg().compile()

    assert np.array_equal(compiled.function(a=a, N=5), a * 2.0)
    assert np.array_equal(compiled(a=a, N=5), a * 2.0)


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


def test_a_host_array_of_one_element_a_kernel_reads_is_taken_by_value():
    scalar_value = dace.data.Scalar(dace.float64, storage=dace.StorageType.Default, transient=True)
    host = dace.data.Array(dace.float64, [1], storage=dace.StorageType.Default, transient=True)
    device = dace.data.Array(dace.float64, [1], storage=dace.StorageType.GPU_Global, transient=True)
    row = dace.data.Array(dace.float64, [4], storage=dace.StorageType.CPU_Heap, transient=True)

    assert is_host_value(scalar_value) and is_host_value(host)
    assert not is_host_value(device) and not is_host_value(row)


def test_a_tile_broadcast_takes_a_scalar_or_a_tile_value():
    """A lane-invariant value computed from tiles is a tile already, which ``tl.full`` refuses."""
    assert Triton().full([512], "x", dace.float32) == "tl.cast(x + tl.zeros([512], tl.float32), tl.float32)"
    assert Triton().full([512], "(0.0)", dace.float32) == "tl.full([512], (0.0), tl.float32)"


def test_a_global_scalar_only_kernels_access_becomes_a_register_unless_it_accumulates():
    sdfg = dace.SDFG("kernel_scalars")
    sdfg.add_array("a", [8], dace.float64, storage=dace.StorageType.GPU_Global)
    for name in ("shared", "total"):
        sdfg.add_scalar(name, dace.float64, storage=dace.StorageType.GPU_Global, transient=True)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("kernel", {"i": "0:8"}, schedule=dace.ScheduleType.GPU_Device)
    tasklet = state.add_tasklet("copy", {"x"}, {"y", "z"}, "y = x\nz = x")
    state.add_memlet_path(state.add_read("a"), entry, tasklet, dst_conn="x", memlet=dace.Memlet("a[i]"))
    state.add_edge(tasklet, "y", state.add_write("shared"), None, dace.Memlet("shared[0]"))
    state.add_edge(tasklet, "z", state.add_write("total"), None, dace.Memlet("total[0]", wcr="lambda a, b: a + b"))

    demote_kernel_scalars(sdfg)

    assert sdfg.arrays["shared"].storage is dace.StorageType.Register
    assert sdfg.arrays["total"].storage is dace.StorageType.GPU_Global


def test_a_select_over_a_tile_condition_widens_its_scalar_result():
    sdfg = dace.SDFG("select_of_a_tile_condition")
    sdfg.add_array("cond", [4], dace.bool_, transient=True, storage=dace.StorageType.Register)
    sdfg.add_scalar("s", dace.float64, transient=True, storage=dace.StorageType.Register)
    state = sdfg.add_state()
    ite = TileITE("select", widths=(4,), kind_t=SYMBOL, kind_e=SYMBOL, expr_t="2.0", expr_e="3.0", kind_mask=TILE)
    state.add_node(ite)
    state.add_edge(state.add_access("cond"), None, ite, "_mask", dace.Memlet("cond[0:4]"))
    out = state.add_edge(ite, "_o", state.add_access("s"), None, dace.Memlet("s[0]"))

    assert ConvertTaskletsToTileOps(widths=(4,))._ensure_output_widened(state, out, ite)
    assert tuple(sdfg.arrays["s"].shape) == (4,)


def test_the_math_functions_the_host_binds_are_the_dialect_ones_in_a_kernel():
    """The host function binds ``sqrt`` to NumPy's, which Triton rejects as a kernel function."""
    emitter = Triton().emitter_type(dace.SDFG("kernel"), Triton())
    emitter.line("x = sqrt(y) + tl.exp(z) + tan(w)")

    assert emitter.lines == ["x = tl.sqrt(y) + tl.exp(z) + libdevice.tan(w)"]


def test_a_host_scalar_a_kernel_takes_by_value_is_read_as_a_value_in_a_tasklet():
    sdfg = dace.SDFG("kernel")
    sdfg.add_scalar("alpha", dace.float32, storage=dace.StorageType.Default)
    tree = KernelAccesses(sdfg, Triton(), {"alpha"}).visit(ast.parse("x = alpha[0] * y"))

    assert ast.unparse(tree) == "x = alpha * y"


def test_an_abort_guard_in_a_kernel_calls_the_dialect_abort():
    """A precondition guard of the vectorizer is a tasklet ``if <condition>: abort()``, and ``abort`` is a host function."""
    emitter = Triton().emitter_type(dace.SDFG("kernel"), Triton())
    emitter.line("abort()")

    assert emitter.lines == ["tile_abort()"]


def test_a_tasklet_casts_and_selects_with_the_names_it_was_written_with():
    sdfg = dace.SDFG("c_casts")
    sdfg.add_array("out", [2], dace.float64)
    state = sdfg.add_state()
    tasklet = state.add_tasklet("cast", {}, {"a", "b"}, "a = double(3)\nb = ITE(a > 1, int64_t(2.5), 0)")
    state.add_edge(tasklet, "a", state.add_write("out"), None, dace.Memlet("out[0]"))
    state.add_edge(tasklet, "b", state.add_write("out"), None, dace.Memlet("out[1]"))
    out = np.zeros(2)
    with python_backend():
        sdfg.compile()(out=out)

    assert out.tolist() == [3.0, 2.0]


# Reproducer (amg_setup, Python backend): a copy into a map exit with a write-conflict resolution was emitted as a
# plain assignment, so ``free = free and ...`` kept only the last iteration's value
def test_a_copy_through_a_map_exit_with_a_conflict_resolution_combines_into_its_destination():
    sdfg = dace.SDFG("wcr_copy")
    sdfg.add_array("flags", [4], dace.int64)
    sdfg.add_array("out", [1], dace.int64)
    sdfg.add_scalar("one", dace.int64, transient=True)
    state = sdfg.add_state()
    entry, leave = state.add_map("all", {"k": "0:4"}, schedule=dace.ScheduleType.Sequential)
    read = state.add_read("flags")
    tasklet = state.add_tasklet("flag", {"f": None}, {"o": None}, "o = f")
    one = state.add_access("one")
    out = state.add_write("out")
    state.add_memlet_path(read, entry, tasklet, dst_conn="f", memlet=dace.Memlet("flags[k]"))
    state.add_edge(tasklet, "o", one, None, dace.Memlet("one[0]"))
    state.add_memlet_path(one, leave, out, memlet=dace.Memlet("out[0]", wcr="lambda a, b: a and b"))
    result = np.ones(1, np.int64)

    with python_backend():
        sdfg.compile()(flags=np.array([1, 0, 1, 1], np.int64), out=result)

    assert result[0] == 0


# Reproducer (histogram_equalization, Triton): "Ternary expression with dynamic condition has inconsistent types int32
# and int64" in the address of a clamped bin
def test_a_conditional_in_a_kernel_index_is_a_dialect_select():
    from dace.codegen.python.kernel import KernelEmitter

    emitter = KernelEmitter(dace.SDFG("index"), Triton())

    assert emitter.index("((n - 1) if (v > n - 1) else (v))") == "tl.where(v > n - 1, n - 1, v)"
    assert emitter.index("i + 1") == "i + 1"


if __name__ == "__main__":
    test_a_symbolic_shift_of_a_loop_iterator_runs()
    test_the_host_function_allocates_and_returns_its_result()
    test_a_sized_c_type_cast_in_a_kernel_scalar_is_the_dialect_cast()
    test_a_dace_type_cast_in_a_kernel_tasklet_is_the_dialect_cast()
    test_the_builtin_extremum_of_two_values_in_a_kernel_tasklet_is_the_dialect_one()
    test_the_select_of_a_scalar_tasklet_in_a_kernel_is_the_dialect_select()
    test_a_global_array_only_a_kernel_accesses_is_left_to_the_host_to_allocate()
    test_a_host_array_of_one_element_a_kernel_reads_is_taken_by_value()
    test_a_tile_broadcast_takes_a_scalar_or_a_tile_value()
    test_a_global_scalar_only_kernels_access_becomes_a_register_unless_it_accumulates()
    test_a_select_over_a_tile_condition_widens_its_scalar_result()
    test_the_math_functions_the_host_binds_are_the_dialect_ones_in_a_kernel()
    test_a_host_scalar_a_kernel_takes_by_value_is_read_as_a_value_in_a_tasklet()
    test_an_abort_guard_in_a_kernel_calls_the_dialect_abort()
    test_a_tasklet_casts_and_selects_with_the_names_it_was_written_with()
    test_a_copy_through_a_map_exit_with_a_conflict_resolution_combines_into_its_destination()
    test_a_conditional_in_a_kernel_index_is_a_dialect_select()
