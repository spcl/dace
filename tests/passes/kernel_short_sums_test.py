# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A sum of a few values inside a GPU kernel is one thread's work: no thread block and no thread axis for it."""

import numpy as np
import pytest

import dace
from dace.libraries.blas.nodes.dot import Dot
from dace.sdfg import nodes
from dace.transformation.passes.finalize.finalize import canonicalize_set_fast_implementations
from dace.transformation.passes.offloading.offload_to_accelerator import OffloadToAccelerator


def dots_per_row(length: int | str):
    """``map b (GPU_Device) { r[b] = dot(x[b, :], x[b, :]) }``."""
    sdfg = dace.SDFG(f"dots_per_row_{length}")
    if isinstance(length, str):
        sdfg.add_symbol(length, dace.int64)
        sdfg.add_premise(length, dace.PremiseKind.SMALL)
    sdfg.add_array("x", [1000, length], dace.float64, dace.StorageType.GPU_Global)
    sdfg.add_array("r", [1000], dace.float64, dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    entry, leave = state.add_map("rows", {"b": "0:1000"}, schedule=dace.ScheduleType.GPU_Device)
    node = Dot("dot")
    read = state.add_read("x")
    for conn in ("_x", "_y"):
        state.add_memlet_path(read, entry, node, dst_conn=conn, memlet=dace.Memlet(f"x[b, 0:{length}]"))
    state.add_memlet_path(node, leave, state.add_write("r"), src_conn="_result", memlet=dace.Memlet("r[b]"))
    return sdfg, state, node


# Reproducer (never remove): a 3-value dot per kernel iteration took one block of 256 threads each (cfd)
def test_a_dot_of_a_few_elements_in_a_kernel_runs_in_one_thread():
    sdfg, _, node = dots_per_row(3)

    canonicalize_set_fast_implementations(sdfg, dace.DeviceType.GPU)
    assert node.implementation == "pure_accumulate"


# Reproducer (never remove): a length declared SMALL selected cuBLAS, a host call, inside the kernel
def test_a_dot_of_a_small_symbolic_length_in_a_kernel_runs_in_one_thread():
    sdfg, _, node = dots_per_row("L")

    canonicalize_set_fast_implementations(sdfg, dace.DeviceType.GPU)
    assert node.implementation == "pure_accumulate"


def test_a_long_dot_in_a_kernel_keeps_its_block_reduction():
    sdfg, _, node = dots_per_row(4096)

    canonicalize_set_fast_implementations(sdfg, dace.DeviceType.GPU)
    assert node.implementation == "CUDA (block strided)"


def sums_over_a_short_axis():
    """``map i, k: r[i] += A[i, k] * A[i, k]; B[i, k] = A[i, k]`` with three values of ``k``."""
    sdfg = dace.SDFG("sums_over_a_short_axis")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", ["N", 3], dace.float64)
    sdfg.add_array("B", ["N", 3], dace.float64)
    sdfg.add_array("r", ["N"], dace.float64)
    state = sdfg.add_state()
    state.add_mapped_tasklet(
        "square",
        {"i": "0:N", "k": "0:3"},
        {"a": dace.Memlet("A[i, k]")},
        "s = a * a\nb = a",
        {"s": dace.Memlet("r[i]", wcr="lambda x, y: x + y"), "b": dace.Memlet("B[i, k]")},
        external_edges=True,
    )
    return sdfg


# Reproducer (never remove): the reduced 3-element axis became a thread axis and every sum an atomic add (cfd)
def test_a_kernel_sums_a_short_axis_in_each_thread():
    sdfg = sums_over_a_short_axis()

    OffloadToAccelerator().apply_pass(sdfg, {})

    maps = [(n.map, s.entry_node(n)) for n, s in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry)]
    (kernel,) = [m for m, parent in maps if parent is None and m.schedule == dace.ScheduleType.GPU_Device]
    assert kernel.params == ["i"]
    assert [m.params for m, parent in maps if parent is not None] == [["k"]]


@pytest.mark.gpu
def test_the_short_sums_match_numpy():
    pytest.importorskip("cupy")
    sdfg = sums_over_a_short_axis()
    sdfg.apply_gpu_transformations()
    a = np.random.default_rng(1).random((1000, 3))
    b, r = np.zeros_like(a), np.zeros(1000)

    sdfg(A=a, B=b, r=r, N=1000)

    np.testing.assert_allclose(r, (a * a).sum(axis=1), rtol=1e-12)
    np.testing.assert_array_equal(b, a)


if __name__ == "__main__":
    test_a_dot_of_a_few_elements_in_a_kernel_runs_in_one_thread()
    test_a_dot_of_a_small_symbolic_length_in_a_kernel_runs_in_one_thread()
    test_a_long_dot_in_a_kernel_keeps_its_block_reduction()
    test_a_kernel_sums_a_short_axis_in_each_thread()
    test_the_short_sums_match_numpy()
