# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``Transpose`` over a degenerate or strided operand, on every expansion that can run here.

A ``(1, 1)`` transpose is a one-element copy, and the BLAS expansions take ``_inp`` / ``_out`` as
buffers while the codegen types a single-element subset as a SCALAR -- so ``cblas_domatcopy`` was
handed a value where it declared a pointer and the BUILD failed. The frontend used to route every
unit extent around the node with a hand-written map; these pin that the node itself handles them,
which is what let that detour go.

That detour also covered a case the unit-extent tests do not: a strided operand. Every BLAS call
here states the leading dimension as the operand's own extent, so a COLUMN of a wider array walks
the wrong memory and answers plausible wrong numbers instead of failing (npbench ``nbody``, whose
``pos[:, 0:1]`` is an ``(N, 1)`` view of an ``(N, 3)`` array).
"""

import re

import numpy as np
import pytest

import dace
from dace.libraries.blas import environments as blas_environments
from dace.libraries.linalg import Transpose

#: Every 2D shape with a unit extent, plus one genuine matrix as the control.
SHAPES = [(1, 1), (5, 1), (1, 5), (4, 3)]


def build(shape, implementation):
    sdfg = dace.SDFG(f"transpose_{implementation}_{shape[0]}x{shape[1]}")
    sdfg.add_array("a", list(shape), dace.float64)
    sdfg.add_array("out", [shape[1], shape[0]], dace.float64)
    state = sdfg.add_state()
    node = Transpose("t", dace.float64)
    node.implementation = implementation
    state.add_node(node)
    state.add_edge(state.add_read("a"), None, node, "_inp", dace.Memlet.from_array("a", sdfg.arrays["a"]))
    state.add_edge(node, "_out", state.add_write("out"), None, dace.Memlet.from_array("out", sdfg.arrays["out"]))
    return sdfg


def run(shape, implementation):
    sdfg = build(shape, implementation)
    sdfg.expand_library_nodes()
    sdfg.validate()
    a = np.arange(shape[0] * shape[1], dtype=np.float64).reshape(shape)
    out = np.zeros((shape[1], shape[0]), dtype=np.float64)
    sdfg(a=a.copy(), out=out)
    # A transpose moves elements, it does not compute: anything but bitwise equality is a defect.
    assert np.array_equal(out, a.T), f"{implementation} {shape}: {out} != {a.T}"


#: A column of a wider matrix: an ``(N, 1)`` operand whose consecutive elements sit ``COLUMNS``
#: apart, which is the shape ``pos[:, 0:1]`` gives npbench's ``nbody``.
ROWS, COLUMNS = 5, 3


def build_strided(implementation):
    """A Transpose whose input memlet is a strided COLUMN of a wider array."""
    sdfg = dace.SDFG(f"transpose_strided_{implementation}")
    sdfg.add_array("a", [ROWS, COLUMNS], dace.float64)
    sdfg.add_array("out", [1, ROWS], dace.float64)
    state = sdfg.add_state()
    node = Transpose("t", dace.float64)
    node.implementation = implementation
    state.add_node(node)
    state.add_edge(state.add_read("a"), None, node, "_inp", dace.Memlet(f"a[0:{ROWS}, 0:1]"))
    state.add_edge(node, "_out", state.add_write("out"), None, dace.Memlet.from_array("out", sdfg.arrays["out"]))
    return sdfg


@pytest.mark.parametrize("shape", SHAPES)
def test_transpose_pure_handles_a_unit_extent(shape):
    run(shape, "pure")


@pytest.mark.parametrize("shape", SHAPES)
def test_transpose_openblas_handles_a_unit_extent(shape):
    assert blas_environments.openblas.OpenBLAS.is_installed(), "OpenBLAS is not installed"
    run(shape, "OpenBLAS")


@pytest.mark.parametrize("implementation", ["MKL", "OpenBLAS", "cuBLAS", "HPTT", "CPU", "CUDA"])
def test_a_one_element_operand_is_a_plain_tasklet_copy_on_every_vendor_expansion(implementation):
    """A one-element operand is a scalar to the codegen but a buffer to the vendor call, so every expansion emits the
    copy itself, including the ones this machine cannot build. A nested SDFG holding only a Python tasklet says the
    vendor call was never emitted."""
    from dace.sdfg.nodes import NestedSDFG, Tasklet

    sdfg = build((1, 1), implementation)
    sdfg.expand_library_nodes()
    assert any(isinstance(n, NestedSDFG) for n, _ in sdfg.all_nodes_recursive()), (
        f"{implementation} emitted a library call for a one-element operand"
    )
    tasklets = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, Tasklet)]
    assert tasklets and all(t.language == dace.dtypes.Language.Python for t in tasklets)


def test_a_one_element_operand_copies_its_value_through_the_cpu_tensor_expansion():
    run((1, 1), "CPU")


@pytest.mark.parametrize("implementation", ["HPTT", "CPU", "CUDA"])
def test_differing_operand_types_are_refused_by_the_tensor_and_tiled_expansions(implementation):
    sdfg = build((4, 3), implementation)
    sdfg.arrays["out"].dtype = dace.float32
    with pytest.raises(NotImplementedError, match="equal operand types"):
        sdfg.expand_library_nodes()


def test_differing_operand_types_expand_pure_when_the_pure_expansion_is_set():
    sdfg = build((4, 3), "pure")
    sdfg.arrays["out"].dtype = dace.float32
    sdfg.expand_library_nodes()
    assert not any(
        isinstance(n, dace.nodes.Tasklet) and n.language == dace.dtypes.Language.CPP
        for n, _ in sdfg.all_nodes_recursive()
    )


@pytest.mark.parametrize("implementation", ["MKL", "OpenBLAS", "cuBLAS"])
def test_a_genuine_matrix_still_reaches_the_blas_call(implementation):
    """...and the interception must not swallow the matrices the node exists for."""
    from dace.sdfg.nodes import Tasklet

    sdfg = build((4, 3), implementation)
    sdfg.expand_library_nodes()
    assert any(
        isinstance(n, Tasklet) and n.language == dace.dtypes.Language.CPP for n, _ in sdfg.all_nodes_recursive()
    ), f"{implementation} lost its library call"


@pytest.mark.parametrize("implementation", ["MKL", "OpenBLAS", "cuBLAS"])
def test_a_strided_operand_reaches_the_blas_call_with_its_row_stride(implementation):
    """A column of a wider array has contiguous rows, so it is a BLAS operand whose leading dimension is the wider
    array's row stride, not its own extent: stating the extent would walk the wrong memory and answer plausible
    wrong numbers."""
    from dace.sdfg.nodes import Tasklet

    sdfg = build_strided(implementation)
    sdfg.expand_library_nodes()
    calls = [
        n.code.as_string
        for n, _ in sdfg.all_nodes_recursive()
        if isinstance(n, Tasklet) and n.language == dace.dtypes.Language.CPP
    ]
    assert len(calls) == 1 and re.search(rf"_inp, {COLUMNS}\b", calls[0]), calls


@pytest.mark.parametrize("implementation", ["pure", "OpenBLAS"])
def test_a_strided_operand_transposes_correctly(implementation):
    assert implementation != "OpenBLAS" or blas_environments.openblas.OpenBLAS.is_installed(), (
        "OpenBLAS is not installed"
    )
    sdfg = build_strided(implementation)
    sdfg.expand_library_nodes()
    sdfg.validate()
    a = np.arange(ROWS * COLUMNS, dtype=np.float64).reshape(ROWS, COLUMNS)
    out = np.zeros((1, ROWS), dtype=np.float64)
    sdfg(a=a.copy(), out=out)
    assert np.array_equal(out, a[:, 0:1].T), f"{implementation}: {out} != {a[:, 0:1].T}"


def expansion_maps(sdfg):
    """Every map the expansion built, including the ones inside the nested SDFG it returns."""
    return [
        node.map
        for nested in sdfg.all_sdfgs_recursive()
        for state in nested.states()
        for node in state.nodes()
        if isinstance(node, dace.nodes.MapEntry)
    ]


def test_a_device_resident_operand_expands_to_a_device_map():
    """The element-wise expansion is where a strided device operand LANDS -- every packed-layout
    expansion declines it -- so the map it builds has to carry a device schedule. Left at the
    default it is a host loop over ``GPU_Global`` memory, which validation rejects at codegen
    (npbench nbody, whose ``pos[:, 0:1]`` reaches this expansion three times per step)."""
    sdfg = build((4, 3), "pure")
    for desc in sdfg.arrays.values():
        desc.storage = dace.StorageType.GPU_Global
    sdfg.expand_library_nodes()

    maps = expansion_maps(sdfg)
    assert maps, "the element-wise expansion should have built a map"
    assert all(m.schedule == dace.ScheduleType.GPU_Device for m in maps), (
        f"device-resident operands need a device schedule, got {[m.schedule for m in maps]}"
    )

    # Non-vacuity: the same expansion on host data must NOT be forced onto the device.
    host = build((4, 3), "pure")
    host.expand_library_nodes()
    host_maps = expansion_maps(host)
    assert all(m.schedule == dace.ScheduleType.Default for m in host_maps), (
        f"host operands must keep the default schedule, got {[m.schedule for m in host_maps]}"
    )


if __name__ == "__main__":
    for s in SHAPES:
        test_transpose_pure_handles_a_unit_extent(s)
    for s in SHAPES:
        test_transpose_openblas_handles_a_unit_extent(s)
    for impl in ("HPTT", "CPU", "CUDA"):
        test_differing_operand_types_are_refused_by_the_tensor_and_tiled_expansions(impl)
    test_a_one_element_operand_copies_its_value_through_the_cpu_tensor_expansion()
    for impl in ("MKL", "OpenBLAS", "cuBLAS", "HPTT", "CPU", "CUDA"):
        test_a_one_element_operand_is_a_plain_tasklet_copy_on_every_vendor_expansion(impl)
    for impl in ("MKL", "OpenBLAS", "cuBLAS"):
        test_a_genuine_matrix_still_reaches_the_blas_call(impl)
        test_a_strided_operand_reaches_the_blas_call_with_its_row_stride(impl)
    for impl in ("pure", "OpenBLAS"):
        test_a_strided_operand_transposes_correctly(impl)
    test_a_device_resident_operand_expands_to_a_device_map()
    test_differing_operand_types_expand_pure_when_the_pure_expansion_is_set()
