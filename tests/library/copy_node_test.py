# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for ``CopyLibraryNode`` and its pure, CPU, CUDA, cross-storage, register, and shared-memory expansions."""

import contextlib
import copy as _copy
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pytest

import dace
from dace import symbolic
from dace.codegen.common import get_gpu_backend
from dace.libraries.standard.helper import collapse_shape_and_strides
from dace.libraries.standard.nodes.copy import CopyLibraryNode, select_copy_implementation
from dace.libraries.standard.nodes.copy.common import _make_expansion_sdfg, cuda2d_pitch_params, is_dynamic_shared
from dace.libraries.standard.nodes.fill import FillLibraryNode
from dace.sdfg.graph import SubgraphView
from dace.transformation.passes.gpu_specialization.helpers.gpu_helpers import is_gpu_copy_or_fill_libnode
from dace.transformation.subgraph import GPUPersistentKernel


@dataclass
class _ArraySpec:
    """Per-side array spec for :func:`_make_copy_sdfg`.

    :param shape: array shape.
    :param storage: storage type.
    :param strides: explicit strides; ``None`` keeps DaCe's packed-C default.
    :param total_size: explicit buffer total size; only consulted when ``strides`` is set
        (defaults to ``prod(shape)``).
    :param transient: transient-array flag.
    :param subset: memlet subset string; defaults to the full per-dim range.
    :param name: SDFG-visible array name; defaults to ``src`` / ``dst`` from position.
    :param dtype: element type; ``None`` defers to the helper's ``dtype`` argument.
    """

    shape: Sequence[int]
    storage: dace.dtypes.StorageType
    strides: Sequence[int] | None = None
    total_size: int | None = None
    transient: bool = False
    subset: str | None = None
    name: str | None = None
    dtype: dace.dtypes.typeclass | None = None


def _make_copy_sdfg(
    src: _ArraySpec,
    dst: _ArraySpec,
    *,
    implementation: str | None = None,
    name: str = "copy_sdfg",
    libnode_name: str = "cp",
    dtype: dace.dtypes.typeclass = dace.float64,
) -> tuple[dace.SDFG, CopyLibraryNode]:
    """One-state SDFG copying ``src`` -> ``dst`` via a single ``CopyLibraryNode``.

    :param src: source-side array spec.
    :param dst: destination-side array spec.
    :param implementation: pinned ``CopyLibraryNode.implementation`` (``None`` keeps ``'Auto'``).
    :param name: SDFG name.
    :param libnode_name: libnode label.
    :param dtype: fallback dtype when a spec leaves ``dtype=None``.
    :returns: ``(sdfg, libnode)``.
    """
    sdfg, src_name, dst_name, src_acc, dst_acc, src_subset, dst_subset = _make_copy_skeleton(src, dst, name, dtype)
    libnode = CopyLibraryNode(name=libnode_name)
    if implementation is not None:
        libnode.implementation = implementation
    state = sdfg.start_state
    state.add_edge(
        src_acc, None, libnode, CopyLibraryNode.INPUT_CONNECTOR_NAME, dace.memlet.Memlet(f"{src_name}[{src_subset}]")
    )
    state.add_edge(
        libnode, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, dst_acc, None, dace.memlet.Memlet(f"{dst_name}[{dst_subset}]")
    )
    return sdfg, libnode


def _make_copy_skeleton(src: _ArraySpec, dst: _ArraySpec, name: str, dtype: dace.dtypes.typeclass):
    """Shared scaffolding for :func:`_make_copy_sdfg` and :func:`_make_legacy_copy_sdfg`: builds the arrays + AccessNodes and returns the subsets."""
    sdfg = dace.SDFG(name)
    src_name = src.name or "src"
    dst_name = dst.name or "dst"
    for arr_name, spec in ((src_name, src), (dst_name, dst)):
        kwargs = {"transient": spec.transient}
        if spec.strides is not None:
            # Sympify each stride so string entries (``"src_stride"``) become
            # SDFG symbols. ``Array.validate`` rejects raw strings, and
            # ``add_array`` only sympifies the shape, not the strides.
            kwargs["strides"] = [dace.symbolic.pystr_to_symbolic(s) for s in spec.strides]
            kwargs["total_size"] = spec.total_size if spec.total_size is not None else int(np.prod(spec.shape))
        sdfg.add_array(arr_name, spec.shape, spec.dtype or dtype, storage=spec.storage, **kwargs)
    state = sdfg.add_state("main")
    src_acc = state.add_access(src_name)
    dst_acc = state.add_access(dst_name)
    src_subset = src.subset if src.subset is not None else ", ".join(f"0:{s}" for s in src.shape)
    dst_subset = dst.subset if dst.subset is not None else ", ".join(f"0:{s}" for s in dst.shape)
    return sdfg, src_name, dst_name, src_acc, dst_acc, src_subset, dst_subset


def _make_legacy_copy_sdfg(
    src: _ArraySpec, dst: _ArraySpec, *, name: str = "copy_legacy", dtype: dace.dtypes.typeclass = dace.float64
) -> dace.SDFG:
    """One-state SDFG copying ``src`` -> ``dst`` via a canonical direct AN -> AN edge.

    Legacy DaCe memlet convention (``data=dst``, ``subset``=dst write region,
    ``other_subset``=src read region) -- the standard copy lowering's output and
    the baseline for comparing against the :class:`CopyLibraryNode` path.
    """
    sdfg, src_name, dst_name, src_acc, dst_acc, src_subset, dst_subset = _make_copy_skeleton(src, dst, name, dtype)
    sdfg.start_state.add_edge(
        src_acc, None, dst_acc, None, dace.memlet.Memlet(data=dst_name, subset=dst_subset, other_subset=src_subset)
    )
    return sdfg


def _fortran_strides(shape):
    """Column-major Fortran-packed strides, via the same helper ``Array.is_packed_fortran_strides`` checks against."""
    return dace.data.Array(dace.float64, shape=shape)._get_packed_fortran_strides()


def _compile_no_copynd(sdfg: dace.SDFG):
    """Assert the generated C++ contains no ``dace::CopyND`` template, then compile.

    The libnodes displace the runtime CopyND fallback entirely, the shared-memory collective
    included: a per-thread loop nest has every thread of the block copy the whole region, and
    ``dace/codegen/cpf.py`` bans the template outright.
    """
    for obj in sdfg.generate_code():
        assert "CopyND<" not in obj.code, f"unexpected dace::CopyND in generated code object {obj.name}"
    return sdfg.compile()


def _helper_test_copy(implementation: str, node_name: str, storage: dace.dtypes.StorageType, backend):
    """Helper method to run `storage` -> `storage` tests with fixed sizes using `backend` to check correctness"""
    sdfg, _ = _make_copy_sdfg(
        _ArraySpec(shape=[200], storage=storage, subset="150:200", name="A"),
        _ArraySpec(shape=[200], storage=storage, subset="50:100", name="B"),
        implementation=implementation,
        name=node_name,
    )
    sdfg.validate()
    sdfg.expand_library_nodes()
    sdfg.validate()
    exe = _compile_no_copynd(sdfg)

    A = backend.arange(200, dtype=backend.float64)
    B = backend.zeros(200, dtype=backend.float64)
    exe(A=A, B=B)

    backend.testing.assert_array_equal(B[50:100], A[150:200])
    assert backend.all(B[:50] == 0)
    assert backend.all(B[100:] == 0)


def _helper_test_copy_cpu(implementation: str, node_name: str):
    """Helper method to run `CPU_Heap` -> `CPU_Heap` tests."""
    _helper_test_copy(implementation, node_name, dace.dtypes.StorageType.CPU_Heap, np)


def _helper_test_copy_gpu(implementation: str, node_name: str):
    """Helper method to run `GPU_Global` -> `GPU_Global` tests."""
    cp = pytest.importorskip("cupy")
    _helper_test_copy(implementation, node_name, dace.dtypes.StorageType.GPU_Global, cp)


def test_copy_cpu_pure():
    """Pure (mapped tasklet) expansion on CPU_Heap -> CPU_Heap."""
    _helper_test_copy_cpu(implementation="MappedTasklet", node_name="copy_cpu_pure")


def test_copy_pure_map_runs_over_the_destinations_own_bounds():
    """The ``MappedTasklet`` map of ``B[50:100] = A[150:200]`` ranges over ``50:100``, the elements a neighbouring map
    writing ``B`` runs over: inlined, it reads and writes the views of both slices at ``__i0 - 50``."""
    from dace.transformation.interstate import InlineSDFG

    sdfg, _ = _make_copy_sdfg(
        _ArraySpec(shape=[200], storage=dace.dtypes.StorageType.CPU_Heap, subset="150:200", name="A"),
        _ArraySpec(shape=[200], storage=dace.dtypes.StorageType.CPU_Heap, subset="50:100", name="B"),
        implementation="MappedTasklet",
        name="copy_pure_own_bounds",
    )
    sdfg.expand_library_nodes(recursive=False)
    nested = next(n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.NestedSDFG))
    InlineSDFG.apply_to(sdfg, nested_sdfg=nested)
    (entry,) = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry)]
    assert entry.map.range == dace.subsets.Range.from_string("50:100")
    (state,) = sdfg.states()
    (tasklet,) = [n for n in state.nodes() if isinstance(n, dace.nodes.Tasklet)]
    assert state.in_edges(tasklet)[0].data.subset == dace.subsets.Range.from_string("__i0 - 50")
    assert state.out_edges(tasklet)[0].data.subset == dace.subsets.Range.from_string("__i0 - 50")
    sdfg.validate()
    A = np.arange(200, dtype=np.float64)
    B = np.zeros(200)
    sdfg(A=A, B=B)
    np.testing.assert_array_equal(B[50:100], A[150:200])
    assert np.all(B[:50] == 0) and np.all(B[100:] == 0)


def test_copy_pure_moves_a_single_element():
    """A Copy narrowed to one element (as moving a loop into its lanes does) collapses to no dimension at all."""
    sdfg, _ = _make_copy_sdfg(
        _ArraySpec(shape=[4, 8], storage=dace.dtypes.StorageType.CPU_Heap, subset="2, 5", name="A"),
        _ArraySpec(shape=[8], storage=dace.dtypes.StorageType.CPU_Heap, subset="3", name="B"),
        implementation="MappedTasklet",
        name="copy_pure_one",
    )
    sdfg.expand_library_nodes()
    sdfg.validate()
    A = np.arange(32, dtype=np.float64).reshape(4, 8)
    B = np.zeros(8, dtype=np.float64)
    sdfg(A=A, B=B)
    want = np.zeros(8)
    want[3] = A[2, 5]
    np.testing.assert_array_equal(B, want)


def test_copy_cpu_memcpy():
    """CPU expansion (std::memcpy) on CPU_Heap -> CPU_Heap."""
    _helper_test_copy_cpu(
        implementation="MemcpyCPU",
        node_name="copy_cpu_memcpy",
    )


def test_copy_cpu_memcpy_non_trivially_copyable():
    """CPU expansion of a non-trivially-copyable type must not emit a raw memcpy, which skips its copy assignment."""
    sdfg, _ = _make_copy_sdfg(
        _ArraySpec(shape=[200], storage=dace.dtypes.StorageType.CPU_Heap, name="A"),
        _ArraySpec(shape=[200], storage=dace.dtypes.StorageType.CPU_Heap, name="B"),
        implementation="MemcpyCPU",
        name="copy_cpu_memcpy_non_trivially_copyable",
        dtype=dace.opaque("non_trivial"),
    )
    sdfg.append_global_code(
        "struct non_trivial { double v; non_trivial& operator=(const non_trivial& o) { v = o.v; return *this; } };"
    )
    sdfg.expand_library_nodes()

    assert "memcpy(" not in _generated_code(sdfg)
    sdfg.compile()


def test_copy_fortran_packed_same_rank():
    """Same-rank Fortran-packed (column-major) full copy is contiguous and same-layout, so the
    Auto path routes it to the serial ``std::memcpy`` (``MemcpyCPU``); it is well below the
    parallel byte threshold. A flat byte copy is exact for two Fortran-packed operands."""
    sdfg, libnode = _make_copy_sdfg(
        _ArraySpec(shape=(4, 5, 6), storage=dace.dtypes.StorageType.CPU_Heap, strides=(1, 4, 20)),
        _ArraySpec(shape=(4, 5, 6), storage=dace.dtypes.StorageType.CPU_Heap, strides=(1, 4, 20)),
        name="copy_fortran_packed_same_rank",
    )
    sdfg.validate()
    sdfg.expand_library_nodes()
    assert libnode.implementation == "MemcpyCPU"

    src_data = np.arange(120, dtype=np.float64).reshape(4, 5, 6, order="F").copy(order="F")
    dst_data = np.zeros((4, 5, 6), dtype=np.float64, order="F")
    sdfg(src=src_data, dst=dst_data)
    assert np.array_equal(dst_data, src_data)


def test_copy_fortran_packed_strided_slice():
    """Same-rank Fortran-packed strided-slice copy via the Auto-routed MappedTasklet."""
    sdfg, libnode = _make_copy_sdfg(
        _ArraySpec(
            shape=(8, 10, 12), storage=dace.dtypes.StorageType.CPU_Heap, strides=(1, 8, 80), subset="2:6, 3:7, 4:8"
        ),
        _ArraySpec(
            shape=(8, 10, 12), storage=dace.dtypes.StorageType.CPU_Heap, strides=(1, 8, 80), subset="2:6, 3:7, 4:8"
        ),
        name="copy_fortran_packed_strided_slice",
    )
    sdfg.validate()
    sdfg.expand_library_nodes()
    assert libnode.implementation == "MappedTasklet"

    src_data = np.arange(960, dtype=np.float64).reshape(8, 10, 12, order="F").copy(order="F")
    dst_data = np.zeros((8, 10, 12), dtype=np.float64, order="F")
    sdfg(src=src_data, dst=dst_data)
    assert np.array_equal(dst_data[2:6, 3:7, 4:8], src_data[2:6, 3:7, 4:8])
    untouched = dst_data.copy()
    untouched[2:6, 3:7, 4:8] = 0
    assert np.all(untouched == 0)


def test_copy_mixed_c_fortran_via_mapped_tasklet():
    """Mixed C-packed -> Fortran-packed same-rank copy lowers via MappedTasklet."""
    sdfg, libnode = _make_copy_sdfg(
        _ArraySpec(shape=(6, 7), storage=dace.dtypes.StorageType.CPU_Heap, strides=(7, 1)),
        _ArraySpec(shape=(6, 7), storage=dace.dtypes.StorageType.CPU_Heap, strides=(1, 6)),
        name="copy_mixed_c_fortran",
    )
    sdfg.validate()
    sdfg.expand_library_nodes()
    assert libnode.implementation == "MappedTasklet"

    src_data = np.arange(42, dtype=np.float64).reshape(6, 7).copy(order="C")
    dst_data = np.zeros((6, 7), dtype=np.float64, order="F")
    sdfg(src=src_data, dst=dst_data)
    assert np.array_equal(dst_data, src_data)


def test_copy_rank_mismatch_mixed_layouts_raises():
    """Rank-mismatch with mixed C/F packed layouts is rejected (1-D walker has no shared layout)."""
    # src is C-packed (3, 8) -- strides (8, 1); dst is Fortran-packed (2, 3, 4)
    # -- strides (1, 2, 6). Same volume = 24.
    sdfg, _ = _make_copy_sdfg(
        _ArraySpec(shape=(3, 8), storage=dace.dtypes.StorageType.CPU_Heap),
        _ArraySpec(shape=(2, 3, 4), storage=dace.dtypes.StorageType.CPU_Heap, strides=(1, 2, 6)),
        name="copy_rank_mismatch_mixed_raises",
    )
    sdfg.validate()
    with pytest.raises(ValueError, match="same major order"):
        sdfg.expand_library_nodes()


def test_copy_rank_mismatch_padded_src_raises():
    """Rank-mismatch with padded (neither C- nor F-packed) strides is rejected."""
    # src padded (row stride 8 instead of 6), dst flat (120,).
    sdfg, _ = _make_copy_sdfg(
        _ArraySpec(
            shape=(4, 5, 6), storage=dace.dtypes.StorageType.CPU_Heap, strides=(5 * 8, 8, 1), total_size=4 * 5 * 8
        ),
        _ArraySpec(shape=(120,), storage=dace.dtypes.StorageType.CPU_Heap),
        name="copy_rank_mismatch_padded_raises",
    )
    sdfg.validate()
    with pytest.raises(ValueError, match="same major order"):
        sdfg.expand_library_nodes()


def test_copy_rank_mismatch_strided_src_subset():
    """Rank-mismatch from a non-contiguous C-layout src subset walks the collapsed strides."""
    sdfg, _ = _make_copy_sdfg(
        _ArraySpec(shape=(8, 10), storage=dace.dtypes.StorageType.CPU_Heap, subset="0:8, 2:6"),
        _ArraySpec(shape=(32,), storage=dace.dtypes.StorageType.CPU_Heap),
        name="copy_rank_mismatch_strided_subset",
    )
    sdfg.validate()
    sdfg.expand_library_nodes()
    exe = _compile_no_copynd(sdfg)
    A = np.arange(80, dtype=np.float64).reshape(8, 10).copy()
    B = np.zeros(32, dtype=np.float64)
    exe(src=A, dst=B)
    np.testing.assert_array_equal(B, A[:, 2:6].reshape(32))


def test_copy_rank_mismatch_strided_dst_subset():
    """Symmetric to the src-side variant: non-contiguous C-layout subset on the dst side."""
    sdfg, _ = _make_copy_sdfg(
        _ArraySpec(shape=(32,), storage=dace.dtypes.StorageType.CPU_Heap),
        _ArraySpec(shape=(8, 10), storage=dace.dtypes.StorageType.CPU_Heap, subset="0:8, 2:6"),
        name="copy_rank_mismatch_strided_dst_subset",
    )
    sdfg.validate()
    sdfg.expand_library_nodes()
    exe = _compile_no_copynd(sdfg)
    A = np.arange(32, dtype=np.float64)
    B = np.zeros((8, 10), dtype=np.float64)
    exe(src=A, dst=B)
    np.testing.assert_array_equal(B[:, 2:6], A.reshape(8, 4))


def test_copy_same_subset_different_array_shapes():
    """A ``0:N`` slice copies between arrays of different total shape as long as the per-dim subset sizes match."""
    N = 10
    sdfg, _ = _make_copy_sdfg(
        _ArraySpec(shape=(200,), storage=dace.dtypes.StorageType.CPU_Heap, subset=f"0:{N}", name="A"),
        _ArraySpec(shape=(500,), storage=dace.dtypes.StorageType.CPU_Heap, subset=f"0:{N}", name="B"),
        name="copy_same_subset_diff_shape",
    )
    sdfg.expand_library_nodes()
    sdfg.validate()
    exe = _compile_no_copynd(sdfg)
    A = np.arange(200, dtype=np.float64)
    B = np.zeros(500, dtype=np.float64)
    exe(A=A, B=B)
    np.testing.assert_array_equal(B[:N], A[:N])


def test_copy_1d_slice_from_2d_source():
    """A row-slice ``[i, 0:N]`` of a 2D array copies into a 1D array (singleton dims collapse to same rank)."""
    sdfg, _ = _make_copy_sdfg(
        _ArraySpec(shape=(5, 10), storage=dace.dtypes.StorageType.CPU_Heap, subset="2, 0:10", name="A"),
        _ArraySpec(shape=(10,), storage=dace.dtypes.StorageType.CPU_Heap, subset="0:10", name="B"),
        name="copy_1d_slice_from_2d",
    )
    sdfg.expand_library_nodes()
    sdfg.validate()
    exe = _compile_no_copynd(sdfg)
    A = np.arange(50, dtype=np.float64).reshape(5, 10).copy()
    B = np.zeros(10, dtype=np.float64)
    exe(A=A, B=B)
    np.testing.assert_array_equal(B, A[2])


def test_copy_transpose_pattern_rejected():
    """Same-rank copy with per-dim shapes swapped (transpose) is rejected upfront."""
    sdfg, _ = _make_copy_sdfg(
        _ArraySpec(shape=(3, 4), storage=dace.dtypes.StorageType.CPU_Heap),
        _ArraySpec(shape=(4, 3), storage=dace.dtypes.StorageType.CPU_Heap),
        name="copy_transpose_pattern",
    )
    sdfg.validate()
    with pytest.raises(ValueError, match="matching per-dim shapes"):
        sdfg.expand_library_nodes()


def test_copy_4d_to_1d_flatten_c_packed():
    """4D -> 1D flatten via MappedTasklet rank-mismatch (extends beyond the 3D->1D coverage)."""
    sdfg, libnode = _make_copy_sdfg(
        _ArraySpec(shape=(2, 3, 4, 5), storage=dace.dtypes.StorageType.CPU_Heap),
        _ArraySpec(shape=(120,), storage=dace.dtypes.StorageType.CPU_Heap),
        name="copy_4d_to_1d_c",
    )
    sdfg.validate()
    sdfg.expand_library_nodes()
    assert libnode.implementation == "MappedTasklet"

    src = np.arange(120, dtype=np.float64).reshape(2, 3, 4, 5).copy(order="C")
    dst = np.zeros(120, dtype=np.float64)
    sdfg(src=src, dst=dst)
    assert np.array_equal(dst, src.ravel(order="C"))


def test_copy_1d_to_4d_inflate_c_packed():
    """1D -> 4D inflate (higher-rank destination); inverse direction of the flatten path."""
    sdfg, libnode = _make_copy_sdfg(
        _ArraySpec(shape=(24,), storage=dace.dtypes.StorageType.CPU_Heap),
        _ArraySpec(shape=(2, 3, 4), storage=dace.dtypes.StorageType.CPU_Heap),
        name="copy_1d_to_3d_c",
    )
    sdfg.validate()
    sdfg.expand_library_nodes()
    assert libnode.implementation == "MappedTasklet"

    src = np.arange(24, dtype=np.float64)
    dst = np.zeros((2, 3, 4), dtype=np.float64)
    sdfg(src=src, dst=dst)
    assert np.array_equal(dst, src.reshape(2, 3, 4))


def test_copy_3d_to_2d_collapse_first_two_dims():
    """3D -> 2D collapse of the first two dims (C-order) via MappedTasklet rank-mismatch."""
    sdfg, libnode = _make_copy_sdfg(
        _ArraySpec(shape=(2, 3, 4), storage=dace.dtypes.StorageType.CPU_Heap),
        _ArraySpec(shape=(6, 4), storage=dace.dtypes.StorageType.CPU_Heap),
        name="copy_3d_to_2d_collapse",
    )
    sdfg.validate()
    sdfg.expand_library_nodes()
    assert libnode.implementation == "MappedTasklet"

    src = np.arange(24, dtype=np.float64).reshape(2, 3, 4).copy(order="C")
    dst = np.zeros((6, 4), dtype=np.float64)
    sdfg(src=src, dst=dst)
    assert np.array_equal(dst, src.reshape(6, 4))


def test_copy_4d_to_2d_collapse_pair_dims_fortran():
    """4D -> 2D Fortran-packed reshape: walk both sides in column-major order."""
    sdfg, libnode = _make_copy_sdfg(
        _ArraySpec(shape=(2, 3, 4, 5), storage=dace.dtypes.StorageType.CPU_Heap, strides=(1, 2, 6, 24)),
        _ArraySpec(shape=(6, 20), storage=dace.dtypes.StorageType.CPU_Heap, strides=(1, 6)),
        name="copy_4d_to_2d_f",
    )
    sdfg.validate()
    sdfg.expand_library_nodes()
    assert libnode.implementation == "MappedTasklet"

    src = np.arange(120, dtype=np.float64).reshape(2, 3, 4, 5, order="F").copy(order="F")
    dst = np.zeros((6, 20), dtype=np.float64, order="F")
    sdfg(src=src, dst=dst)
    assert np.array_equal(dst, src.reshape(6, 20, order="F"))


# Reproducer (never remove): a 1-D source, packed both ways, made the reshape walk a Fortran destination row by row
# (copy MappedTasklet layout, B12 review)
def test_copy_1d_to_2d_inflate_fortran_packed():
    sdfg, libnode = _make_copy_sdfg(
        _ArraySpec(shape=(6,), storage=dace.dtypes.StorageType.CPU_Heap),
        _ArraySpec(shape=(2, 3), storage=dace.dtypes.StorageType.CPU_Heap, strides=(1, 2)),
        name="copy_1d_to_2d_f",
    )
    sdfg.validate()
    sdfg.expand_library_nodes()
    assert libnode.implementation == "MappedTasklet"

    src = np.arange(6, dtype=np.float64)
    dst = np.zeros((2, 3), dtype=np.float64, order="F")
    sdfg(src=src, dst=dst)
    assert np.array_equal(dst, src.reshape(2, 3, order="F"))


def test_copy_strided_step_2_cpu_same_rank():
    """Same-rank 1D copy with subset step=2 (every other element)."""
    sdfg, libnode = _make_copy_sdfg(
        _ArraySpec(shape=(10,), storage=dace.dtypes.StorageType.CPU_Heap, subset="0:10:2"),
        _ArraySpec(shape=(5,), storage=dace.dtypes.StorageType.CPU_Heap, subset="0:5"),
        name="copy_step2_cpu",
    )
    sdfg.validate()
    sdfg.expand_library_nodes()
    assert libnode.implementation == "MappedTasklet"

    src = np.arange(10, dtype=np.float64)
    dst = np.zeros(5, dtype=np.float64)
    sdfg(src=src, dst=dst)
    assert np.array_equal(dst, src[0:10:2])


@pytest.mark.gpu
def test_copy_gpu_pure():
    """Pure (mapped tasklet) expansion on GPU_Global -> GPU_Global."""
    _helper_test_copy_gpu("MappedTasklet", "copy_gpu_pure")


@pytest.mark.gpu
def test_copy_cuda_d2d():
    """CUDA expansion (cudaMemcpyDeviceToDevice) on GPU_Global -> GPU_Global."""
    _helper_test_copy_gpu("MemcpyCUDA1D", "copy_cuda_d2d")


@pytest.mark.gpu
def test_copy_cuda_1d_single_element():
    """CUDA expansion (cudaMemcpyDeviceToDevice) on GPU_Global -> GPU_Global for a single element."""
    import cupy as cp

    sdfg, _ = _make_copy_sdfg(
        _ArraySpec(
            shape=[200], strides=["src_stride"], storage=dace.dtypes.StorageType.GPU_Global, subset="130", name="gpu_A"
        ),
        _ArraySpec(
            shape=[200], strides=["dst_stride"], storage=dace.dtypes.StorageType.GPU_Global, subset="15", name="gpu_B"
        ),
        implementation="MemcpyCUDA1D",
        name="copy_cuda_1d_single_element",
    )
    # ``add_array`` registered the stride symbols at default int.
    sdfg.validate()

    sdfg.expand_library_nodes()
    sdfg.validate()

    exe = _compile_no_copynd(sdfg)

    A = cp.arange(200, dtype=cp.float64)
    B = cp.zeros(200, dtype=cp.float64)

    ref = B.copy()
    ref[15] = A[130]

    exe(gpu_A=A, gpu_B=B, src_stride=1, dst_stride=1)

    cp.testing.assert_array_equal(ref, B)


def test_copy_pure_host_to_device_rejected():
    """Pure expansion must reject CPU_Heap -> GPU_Global (needs cudaMemcpy)."""
    sdfg, _ = _make_copy_sdfg(
        _ArraySpec(shape=[128], storage=dace.dtypes.StorageType.CPU_Heap),
        _ArraySpec(shape=[128], storage=dace.dtypes.StorageType.GPU_Global),
        implementation="MappedTasklet",
        name="copy_pure_h2d_reject",
    )
    sdfg.validate()
    with pytest.raises(Exception, match="CPU/GPU boundary"):
        sdfg.expand_library_nodes()


def test_copy_pure_device_to_host_rejected():
    """Pure expansion must reject GPU_Global -> CPU_Heap (needs cudaMemcpy)."""
    sdfg, _ = _make_copy_sdfg(
        _ArraySpec(shape=[128], storage=dace.dtypes.StorageType.GPU_Global),
        _ArraySpec(shape=[128], storage=dace.dtypes.StorageType.CPU_Heap),
        implementation="MappedTasklet",
        name="copy_pure_d2h_reject",
    )
    sdfg.validate()
    with pytest.raises(Exception, match="CPU/GPU boundary"):
        sdfg.expand_library_nodes()


@pytest.mark.gpu
def test_copy_cuda_host_to_device():
    """CUDAHostToDevice expansion for CPU_Heap -> GPU_Global."""
    import cupy as cp

    sdfg, _ = _make_copy_sdfg(
        _ArraySpec(shape=[128], storage=dace.dtypes.StorageType.CPU_Heap),
        _ArraySpec(shape=[128], storage=dace.dtypes.StorageType.GPU_Global),
        implementation="MemcpyCUDA1D",
        name="copy_cuda_h2d",
    )
    sdfg.validate()
    sdfg.expand_library_nodes()
    sdfg.validate()
    exe = _compile_no_copynd(sdfg)

    src = np.arange(128, dtype=np.float64)
    dst = cp.zeros(128, dtype=cp.float64)
    exe(src=src, dst=dst)

    cp.testing.assert_array_equal(dst, cp.asarray(src))


@pytest.mark.gpu
def test_copy_cuda_device_to_host():
    """CUDADeviceToHost expansion for GPU_Global -> CPU_Heap."""
    import cupy as cp

    sdfg, _ = _make_copy_sdfg(
        _ArraySpec(shape=[128], storage=dace.dtypes.StorageType.GPU_Global),
        _ArraySpec(shape=[128], storage=dace.dtypes.StorageType.CPU_Heap),
        implementation="MemcpyCUDA1D",
        name="copy_cuda_d2h",
    )
    sdfg.validate()
    sdfg.expand_library_nodes()
    sdfg.validate()
    exe = _compile_no_copynd(sdfg)

    src = cp.arange(128, dtype=cp.float64)
    dst = np.zeros(128, dtype=np.float64)
    exe(src=src, dst=dst)

    np.testing.assert_array_equal(dst, cp.asnumpy(src))


@pytest.mark.gpu
def test_copy_cuda_4d_strided_host_to_device():
    """A 4D strided CPU_Heap -> GPU_Global slice copy via ``MemcpyCUDANDStrided`` produces correct output."""
    import cupy as cp

    # Slice into a larger array so the outer dims are strided, exercising the
    # per-row strided CUDA path rather than a single contiguous memcpy.
    sdfg, _ = _make_copy_sdfg(
        _ArraySpec(
            shape=(7, 8, 9, 10), storage=dace.dtypes.StorageType.CPU_Heap, subset="1:6, 1:7, 1:8, 1:9", name="A_full"
        ),
        _ArraySpec(shape=(5, 6, 7, 8), storage=dace.dtypes.StorageType.GPU_Global, name="B_dst"),
        implementation="MemcpyCUDANDStrided",
        name="copy_cuda_4d_strided_h2d",
        libnode_name="cp_4d_strided",
    )
    sdfg.validate()
    sdfg.expand_library_nodes()
    sdfg.validate()
    exe = _compile_no_copynd(sdfg)

    # ``reshape`` returns a numpy view; DaCe rejects views by default
    # (``compiler.allow_view_arguments``). Build directly as a fresh array.
    A = np.empty((7, 8, 9, 10), dtype=np.float64)
    A[:] = np.arange(7 * 8 * 9 * 10).reshape(7, 8, 9, 10)
    B = cp.zeros((5, 6, 7, 8), dtype=cp.float64)
    exe(A_full=A, B_dst=B)

    expected = A[1:6, 1:7, 1:8, 1:9]
    cp.testing.assert_array_equal(B, cp.asarray(expected))


def _interior_copy_sdfg(host_to_device: bool, pool: bool = False) -> tuple[dace.SDFG, CopyLibraryNode]:
    """Copy the interior ``1:N-1`` of a host ``(N, N, N)`` array to/from a device ``(N-2, N-2, N-2)`` one."""
    host = _ArraySpec(shape=(9, 9, 9), storage=dace.dtypes.StorageType.CPU_Heap, subset="1:8, 1:8, 1:8", name="H")
    device = _ArraySpec(shape=(7, 7, 7), storage=dace.dtypes.StorageType.GPU_Global, name="D", transient=pool)
    src, dst = (host, device) if host_to_device else (device, host)
    sdfg, node = _make_copy_sdfg(src, dst, name=f"copy_interior_{int(host_to_device)}", libnode_name="cp_interior")
    if pool:
        sdfg.arrays["D"].pool = True
    return sdfg, node


@pytest.mark.parametrize("backend", ["cuda", "hip"])
def test_interior_copy_across_the_boundary_is_one_pitched_copy(backend):
    """A 3D interior crossing the CPU/GPU boundary is one ``Memcpy3DAsync``, not one ``gpuMemcpyAsync`` per row.

    A pooled device operand on HIP moves row by row: HIP refuses pitched copies of pooled memory whose rows end at the
    pitch.
    """
    with dace.config.set_temporary("compiler", "cuda", "backend", value=backend):
        sdfg, node = _interior_copy_sdfg(host_to_device=True)
        assert select_copy_implementation(node, sdfg.start_state) == "MemcpyCUDANDStrided"
        sdfg.expand_library_nodes()
        codes = [n.code.as_string for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.Tasklet)]
        assert len(codes) == 1 and f"{backend}Memcpy3DAsync(" in codes[0]
        assert not any(isinstance(n, dace.nodes.MapEntry) for n, _ in sdfg.all_nodes_recursive())

        pooled, pooled_node = _interior_copy_sdfg(host_to_device=True, pool=True)
        assert select_copy_implementation(pooled_node, pooled.start_state) == "MemcpyCUDANDStrided"
        pooled.expand_library_nodes()
        codes = [n.code.as_string for n, _ in pooled.all_nodes_recursive() if isinstance(n, dace.nodes.Tasklet)]
        assert len(codes) == 1
        assert ("Memcpy3DAsync(" if backend == "cuda" else "hipMemcpyAsync(") in codes[0]


@pytest.mark.parametrize("backend", ["cuda", "hip"])
def test_a_pooled_window_across_the_boundary_is_pitched_on_cuda_and_moves_row_by_row_on_hip(backend):
    """A 2-D window of a pooled array is one ``cudaMemcpy2DAsync``, which HIP may refuse for pooled memory."""
    host = _ArraySpec(shape=(4, 9), storage=dace.dtypes.StorageType.CPU_Heap, subset="0:4, 1:8", name="H")
    device = _ArraySpec(shape=(4, 7), storage=dace.dtypes.StorageType.GPU_Global, name="D", transient=True)
    sdfg, node = _make_copy_sdfg(host, device, name="copy_pooled_window", libnode_name="cp_window")
    sdfg.arrays["D"].pool = True
    with dace.config.set_temporary("compiler", "cuda", "backend", value=backend):
        expected = "MemcpyCUDA2D" if backend == "cuda" else "MemcpyCUDANDStrided"
        assert select_copy_implementation(node, sdfg.start_state) == expected


# Reproducer (never remove): a pitched copy of a 2x6 box into a 3x4 box wrote the source's box into the destination
# (copy selector, B12 review)
@pytest.mark.parametrize("backend", ["cuda", "hip"])
def test_a_reshaping_window_copy_across_the_boundary_is_not_one_pitched_copy(backend):
    host = _ArraySpec(shape=(4, 8), storage=dace.dtypes.StorageType.CPU_Heap, subset="0:2, 0:6", name="H")
    device = _ArraySpec(shape=(5, 8), storage=dace.dtypes.StorageType.GPU_Global, subset="0:3, 0:4", name="D")
    sdfg, node = _make_copy_sdfg(host, device, name="copy_reshaped_window")
    with dace.config.set_temporary("compiler", "cuda", "backend", value=backend):
        with pytest.raises(ValueError, match="strided cross-CPU/GPU copy"):
            select_copy_implementation(node, sdfg.start_state)


@pytest.mark.gpu
@pytest.mark.parametrize("host_to_device", [True, False])
def test_interior_copy_across_the_boundary_gpu(host_to_device):
    """The pitched 3D interior copy moves exactly the interior, in both directions."""
    import cupy as cp

    sdfg, _ = _interior_copy_sdfg(host_to_device)
    sdfg.expand_library_nodes()
    exe = _compile_no_copynd(sdfg)
    full = np.arange(9 * 9 * 9, dtype=np.float64).reshape(9, 9, 9)
    if host_to_device:
        D = cp.zeros((7, 7, 7), dtype=cp.float64)
        exe(H=full, D=D)
        cp.testing.assert_array_equal(D, cp.asarray(full[1:8, 1:8, 1:8]))
    else:
        H = np.zeros((9, 9, 9), dtype=np.float64)
        exe(H=H, D=cp.asarray(full[1:8, 1:8, 1:8]))
        expected = np.zeros((9, 9, 9))
        expected[1:8, 1:8, 1:8] = full[1:8, 1:8, 1:8]
        np.testing.assert_array_equal(H, expected)


STEPPED = {
    "columns": ((4, 9), "0:4, 0:8:2", (4, 4)),
    "two_axes": ((6, 4, 8), "0:6:2, 0:4, 1:8:2", (3, 4, 4)),
}


def _stepped_copy_sdfg(case: str, host_to_device: bool) -> tuple[dace.SDFG, CopyLibraryNode]:
    """Copy a stepped slice of a host array to, or from, a contiguous device array."""
    shape, subset, packed = STEPPED[case]
    host = _ArraySpec(shape=shape, storage=dace.dtypes.StorageType.CPU_Heap, subset=subset, name="H")
    device = _ArraySpec(shape=packed, storage=dace.dtypes.StorageType.GPU_Global, name="D")
    src, dst = (host, device) if host_to_device else (device, host)
    return _make_copy_sdfg(src, dst, name=f"copy_stepped_{case}_{int(host_to_device)}", libnode_name="cp_stepped")


@pytest.mark.parametrize("case", STEPPED)
@pytest.mark.parametrize("host_to_device", [True, False])
def test_a_stepped_copy_across_the_boundary_is_pitched_copies_of_one_element_rows(case, host_to_device):
    """No axis is contiguous on the stepped side, so the innermost one goes with the step as its pitch."""
    with dace.config.set_temporary("compiler", "cuda", "backend", value="cuda"):
        sdfg, node = _stepped_copy_sdfg(case, host_to_device)
        assert select_copy_implementation(node, sdfg.start_state) == "MemcpyCUDANDStrided"
        sdfg.expand_library_nodes()
        codes = [n.code.as_string for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.Tasklet)]
        assert len(codes) == 1 and "cudaMemcpy2DAsync(" in codes[0] and "1 * sizeof" in codes[0], codes


@pytest.mark.gpu
@pytest.mark.parametrize("case", STEPPED)
@pytest.mark.parametrize("host_to_device", [True, False])
def test_a_stepped_copy_across_the_boundary_gpu(case, host_to_device):
    """The stepped elements move, and on the way back the elements between them keep their values."""
    import cupy as cp

    shape, subset, packed = STEPPED[case]
    window = tuple(slice(*map(int, part.split(":"))) for part in subset.split(","))
    sdfg, _ = _stepped_copy_sdfg(case, host_to_device)
    sdfg.expand_library_nodes()
    exe = _compile_no_copynd(sdfg)
    full = np.arange(math.prod(shape), dtype=np.float64).reshape(shape)
    if host_to_device:
        D = cp.zeros(packed, dtype=cp.float64)
        exe(H=full, D=D)
        cp.testing.assert_array_equal(D, cp.asarray(full[window]))
    else:
        H = np.full(shape, -1.0)
        exe(H=H, D=cp.asarray(np.ascontiguousarray(full[window])))
        expected = np.full(shape, -1.0)
        expected[window] = full[window]
        np.testing.assert_array_equal(H, expected)


def _mirror_interior_sdfg(read_halo: bool) -> tuple[dace.SDFG, CopyLibraryNode]:
    """Copy the interior of a host ``(N, N, N)`` array into the interior of a device transient of the same shape, then
    back out to a host ``(N-2, N-2, N-2)`` array -- or, with ``read_halo``, the whole transient to a host ``(N, N, N)``."""
    n = 12
    sdfg = dace.SDFG(f"copy_mirror_{int(read_halo)}")
    sdfg.add_array("H", (n, n, n), dace.float64, storage=dace.dtypes.StorageType.CPU_Heap)
    sdfg.add_array("D", (n, n, n), dace.float64, storage=dace.dtypes.StorageType.GPU_Global, transient=True)
    out_shape = (n, n, n) if read_halo else (n - 2, n - 2, n - 2)
    sdfg.add_array("O", out_shape, dace.float64, storage=dace.dtypes.StorageType.CPU_Heap)
    first = sdfg.add_state("to_device", is_start_block=True)
    node = CopyLibraryNode(name="cp_in")
    first.add_node(node)
    interior = f"1:{n - 1}, 1:{n - 1}, 1:{n - 1}"
    first.add_edge(first.add_read("H"), None, node, CopyLibraryNode.INPUT_CONNECTOR_NAME, dace.Memlet(f"H[{interior}]"))
    first.add_edge(
        node, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, first.add_write("D"), None, dace.Memlet(f"D[{interior}]")
    )
    second = sdfg.add_state_after(first, "to_host")
    back = CopyLibraryNode(name="cp_out")
    second.add_node(back)
    read = f"0:{n}, 0:{n}, 0:{n}" if read_halo else interior
    second.add_edge(second.add_read("D"), None, back, CopyLibraryNode.INPUT_CONNECTOR_NAME, dace.Memlet(f"D[{read}]"))
    second.add_edge(
        back, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, second.add_write("O"), None, sdfg.make_array_memlet("O")
    )
    return sdfg, node


def _interior_4d_sdfg(host_to_device: bool) -> tuple[dace.SDFG, CopyLibraryNode]:
    """Copy the interior of a host ``(8, 8, 8, 8)`` array to/from a device ``(6, 6, 6, 6)`` one: six pitched 3D copies."""
    host = _ArraySpec(
        shape=(8, 8, 8, 8), storage=dace.dtypes.StorageType.CPU_Heap, subset="1:7, 1:7, 1:7, 1:7", name="H"
    )
    device = _ArraySpec(shape=(6, 6, 6, 6), storage=dace.dtypes.StorageType.GPU_Global, name="D")
    src, dst = (host, device) if host_to_device else (device, host)
    return _make_copy_sdfg(src, dst, name=f"copy_interior4d_{int(host_to_device)}", libnode_name="cp_interior4d")


@pytest.mark.parametrize("host_to_device", [True, False])
def test_interior_4d_copy_across_the_boundary_is_a_loop_of_pitched_copies(host_to_device):
    """A 4D interior is one ``Memcpy3DAsync`` per index of its outermost axis."""
    sdfg, node = _interior_4d_sdfg(host_to_device)
    assert select_copy_implementation(node, sdfg.start_state) == "MemcpyCUDANDStrided"
    sdfg.expand_library_nodes()
    codes = [n.code.as_string for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.Tasklet)]
    assert len(codes) == 1 and "Memcpy3DAsync(" in codes[0]
    entries = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry)]
    assert [n.map.range.size() for n in entries] == [[6]]


@pytest.mark.gpu
@pytest.mark.parametrize("read_halo", [False, True])
def test_interior_copy_with_unread_halo_gpu(read_halo):
    """The selected copy moves the interior into its own slots; what is read of the transient is right."""
    sdfg, _ = _mirror_interior_sdfg(read_halo)
    sdfg.expand_library_nodes()
    exe = _compile_no_copynd(sdfg)
    full = np.arange(12**3, dtype=np.float64).reshape(12, 12, 12)
    out = np.zeros((12, 12, 12) if read_halo else (10, 10, 10))
    exe(H=full, O=out)
    got = out[1:11, 1:11, 1:11] if read_halo else out
    np.testing.assert_array_equal(got, full[1:11, 1:11, 1:11])


@pytest.mark.gpu
@pytest.mark.parametrize("host_to_device", [True, False])
def test_interior_4d_copy_across_the_boundary_gpu(host_to_device):
    """The 4D interior copy moves exactly the interior, in both directions."""
    import cupy as cp

    sdfg, _ = _interior_4d_sdfg(host_to_device)
    sdfg.expand_library_nodes()
    exe = _compile_no_copynd(sdfg)
    full = np.arange(8**4, dtype=np.float64).reshape(8, 8, 8, 8)
    if host_to_device:
        D = cp.zeros((6, 6, 6, 6), dtype=cp.float64)
        exe(H=full, D=D)
        cp.testing.assert_array_equal(D, cp.asarray(full[1:7, 1:7, 1:7, 1:7]))
    else:
        H = np.zeros((8, 8, 8, 8), dtype=np.float64)
        exe(H=H, D=cp.asarray(full[1:7, 1:7, 1:7, 1:7]))
        expected = np.zeros((8, 8, 8, 8))
        expected[1:7, 1:7, 1:7, 1:7] = full[1:7, 1:7, 1:7, 1:7]
        np.testing.assert_array_equal(H, expected)


@pytest.mark.gpu
def test_symbolic_interior_copy_round_trip_gpu():
    """A symbolic 4D interior is a loop of pitched copies whose count is known only at run time, in both directions."""
    sdfg = dace.SDFG("copy_symbolic_round_trip")
    sdfg.add_symbol("N", dace.int64)
    shape = ("N", "N", "N", "N")
    sdfg.add_array("H", shape, dace.float64, storage=dace.dtypes.StorageType.CPU_Heap)
    sdfg.add_array("D", shape, dace.float64, storage=dace.dtypes.StorageType.GPU_Global, transient=True)
    sdfg.add_array("O", shape, dace.float64, storage=dace.dtypes.StorageType.CPU_Heap)
    interior = "1:N-1, 1:N-1, 1:N-1, 1:N-1"
    copies = []
    for label, src, dst in (("to_device", "H", "D"), ("to_host", "D", "O")):
        state = sdfg.add_state(label, is_start_block=not copies)
        if copies:
            sdfg.add_edge(copies[-1][0], state, dace.InterstateEdge())
        node = CopyLibraryNode(name=f"cp_{label}")
        state.add_node(node)
        state.add_edge(
            state.add_read(src), None, node, CopyLibraryNode.INPUT_CONNECTOR_NAME, dace.Memlet(f"{src}[{interior}]")
        )
        state.add_edge(
            node, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, state.add_write(dst), None, dace.Memlet(f"{dst}[{interior}]")
        )
        copies.append((state, node))
    assert [select_copy_implementation(n, st) for st, n in copies] == ["MemcpyCUDANDStrided"] * 2
    sdfg.expand_library_nodes()
    exe = _compile_no_copynd(sdfg)
    n = 7
    full = np.arange(n**4, dtype=np.float64).reshape(n, n, n, n).copy()
    out = np.zeros((n, n, n, n))
    exe(H=full, O=out, N=n)
    expected = np.zeros((n, n, n, n))
    expected[1:-1, 1:-1, 1:-1, 1:-1] = full[1:-1, 1:-1, 1:-1, 1:-1]
    np.testing.assert_array_equal(out, expected)


@pytest.mark.gpu
def test_pooled_interior_copy_across_the_boundary_gpu():
    """A pooled device transient receives exactly the interior."""
    sdfg = dace.SDFG("copy_pooled_interior")
    sdfg.add_array("H", (9, 9, 9), dace.float64, storage=dace.dtypes.StorageType.CPU_Heap)
    sdfg.add_array("D", (9, 9, 9), dace.float64, storage=dace.dtypes.StorageType.GPU_Global, transient=True)
    sdfg.arrays["D"].pool = True
    sdfg.add_array("O", (9, 9, 9), dace.float64, storage=dace.dtypes.StorageType.CPU_Heap)
    first = sdfg.add_state("to_device", is_start_block=True)
    zero = CopyLibraryNode(name="cp_zero")
    first.add_node(zero)
    first.add_edge(first.add_read("O"), None, zero, CopyLibraryNode.INPUT_CONNECTOR_NAME, sdfg.make_array_memlet("O"))
    d = first.add_access("D")
    first.add_edge(zero, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, d, None, sdfg.make_array_memlet("D"))
    node = CopyLibraryNode(name="cp_in")
    first.add_node(node)
    first.add_edge(
        first.add_read("H"), None, node, CopyLibraryNode.INPUT_CONNECTOR_NAME, dace.Memlet("H[1:8, 1:8, 1:8]")
    )
    d2 = first.add_write("D")
    first.add_edge(node, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, d2, None, dace.Memlet("D[1:8, 1:8, 1:8]"))
    first.add_edge(d, None, node, None, dace.Memlet())
    second = sdfg.add_state_after(first, "to_host")
    back = CopyLibraryNode(name="cp_out")
    second.add_node(back)
    second.add_edge(second.add_read("D"), None, back, CopyLibraryNode.INPUT_CONNECTOR_NAME, sdfg.make_array_memlet("D"))
    second.add_edge(
        back, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, second.add_write("O"), None, sdfg.make_array_memlet("O")
    )
    sdfg.expand_library_nodes()
    exe = _compile_no_copynd(sdfg)
    full = np.arange(9**3, dtype=np.float64).reshape(9, 9, 9)
    out = np.zeros((9, 9, 9))
    exe(H=full, O=out)
    expected = np.zeros((9, 9, 9))
    expected[1:8, 1:8, 1:8] = full[1:8, 1:8, 1:8]
    np.testing.assert_array_equal(out, expected)


def test_copy_fortran_packed_cpu_default_pure():
    """A same-side CPU copy of a Fortran-packed array expands and produces correct output."""
    shape = (4, 5, 6)
    f_strides = _fortran_strides(shape)
    total = int(np.prod(shape))

    sdfg, _ = _make_copy_sdfg(
        _ArraySpec(shape=shape, storage=dace.dtypes.StorageType.CPU_Heap, strides=f_strides, total_size=total),
        _ArraySpec(shape=shape, storage=dace.dtypes.StorageType.CPU_Heap, strides=f_strides, total_size=total),
        name="copy_fortran_cpu",
        libnode_name="cp_fortran_cpu",
    )
    sdfg.validate()
    sdfg.expand_library_nodes()
    sdfg.validate()
    exe = _compile_no_copynd(sdfg)

    A = np.arange(total, dtype=np.float64).reshape(shape, order="F").copy(order="F")
    B = np.zeros(shape, dtype=np.float64, order="F")
    exe(src=A, dst=B)
    np.testing.assert_array_equal(B, A)


@pytest.mark.gpu
def test_copy_fortran_packed_gpu_falls_back_to_pure():
    """A same-side GPU copy of a Fortran-packed array expands and produces correct output."""
    import cupy as cp

    shape = (4, 5, 6)
    f_strides = _fortran_strides(shape)
    total = int(np.prod(shape))

    sdfg, _ = _make_copy_sdfg(
        _ArraySpec(shape=shape, storage=dace.dtypes.StorageType.GPU_Global, strides=f_strides, total_size=total),
        _ArraySpec(shape=shape, storage=dace.dtypes.StorageType.GPU_Global, strides=f_strides, total_size=total),
        implementation="MemcpyCUDA1D",
        name="copy_fortran_gpu",
        libnode_name="cp_fortran_gpu",
    )
    sdfg.validate()
    sdfg.expand_library_nodes()
    sdfg.validate()
    exe = _compile_no_copynd(sdfg)

    host = np.arange(total, dtype=np.float64).reshape(shape, order="F").copy(order="F")
    A = cp.asfortranarray(cp.asarray(host))
    B = cp.asfortranarray(cp.zeros(shape, dtype=cp.float64))
    exe(src=A, dst=B)
    cp.testing.assert_array_equal(B, A)


def c_to_fortran_device_copy():
    """A GPU_Global C-packed (6, 7) array copied into a GPU_Global Fortran-packed one."""
    return _make_copy_sdfg(
        _ArraySpec(shape=(6, 7), storage=dace.dtypes.StorageType.GPU_Global, strides=(7, 1)),
        _ArraySpec(shape=(6, 7), storage=dace.dtypes.StorageType.GPU_Global, strides=(1, 6)),
        name="copy_c_to_fortran_device",
    )


def test_a_device_copy_between_c_and_fortran_layouts_is_not_one_flat_memcpy():
    """Both ends are contiguous, so the copy kept the one-call ``MemcpyCUDA1D``, which moves the
    bytes in order and so transposes the elements. npbench vexx_k reshapes with ``order='F'``, and
    every DFT of its GPU canonicalize column read transposed data."""
    sdfg, libnode = c_to_fortran_device_copy()
    sdfg.validate()
    assert select_copy_implementation(libnode, sdfg.start_state) == "MappedTasklet"


@pytest.mark.gpu
def test_a_device_copy_between_c_and_fortran_layouts_keeps_the_values():
    import cupy as cp

    sdfg, _ = c_to_fortran_device_copy()
    sdfg.expand_library_nodes()
    sdfg.validate()
    host = np.arange(42, dtype=np.float64).reshape(6, 7)
    src = cp.asarray(host)
    dst = cp.asfortranarray(cp.zeros((6, 7), dtype=cp.float64))
    sdfg(src=src, dst=dst)
    cp.testing.assert_array_equal(dst, src)


def test_a_sequential_device_copy_keeps_an_implementation_it_has():
    """``set_fast_implementations`` stamped ``pure`` on every sequential node for the GPU, and a Copy
    has no ``pure`` expansion: the fp64 x 2 vectorized CloudSC SDFG then failed to expand with
    ``KeyError: Unknown implementation for node CopyLibraryNode: pure``."""
    from dace.transformation.auto.auto_optimize import set_fast_implementations

    sdfg, libnode = _make_copy_sdfg(
        _ArraySpec(shape=(8,), storage=dace.dtypes.StorageType.GPU_Global),
        _ArraySpec(shape=(8,), storage=dace.dtypes.StorageType.GPU_Global),
        name="sequential_device_copy",
    )
    libnode.schedule = dace.dtypes.ScheduleType.Sequential
    set_fast_implementations(sdfg, dace.dtypes.DeviceType.GPU)
    # None is the default: the node's own selector.
    assert libnode.implementation is None or libnode.implementation in libnode.implementations, libnode.implementation
    sdfg.expand_library_nodes()


@pytest.mark.gpu
def test_copy_fortran_packed_cpu_to_gpu_uses_outermost_chunk():
    """A cross-CPU/GPU copy of a Fortran-packed array expands and produces correct output."""
    import cupy as cp

    shape = (4, 5, 6)
    f_strides = _fortran_strides(shape)
    total = int(np.prod(shape))

    sdfg, _ = _make_copy_sdfg(
        _ArraySpec(shape=shape, storage=dace.dtypes.StorageType.CPU_Heap, strides=f_strides, total_size=total),
        _ArraySpec(shape=shape, storage=dace.dtypes.StorageType.GPU_Global, strides=f_strides, total_size=total),
        implementation="MemcpyCUDA1D",
        name="copy_fortran_h2d",
        libnode_name="cp_fortran_h2d",
    )
    sdfg.validate()
    sdfg.expand_library_nodes()
    sdfg.validate()
    exe = _compile_no_copynd(sdfg)

    host = np.arange(total, dtype=np.float64).reshape(shape, order="F").copy(order="F")
    dev = cp.asfortranarray(cp.zeros(shape, dtype=cp.float64))
    exe(src=host, dst=dev)
    cp.testing.assert_array_equal(dev, cp.asarray(host))


def test_copy_no_common_stride1_axis_raises():
    """A cross-CPU/GPU copy with no shared stride-1 axis has no pitched or per-row form: the refusal names it."""
    # src C-packed (stride-1 innermost), dst Fortran-packed (stride-1
    # outermost): after the partial slice the two have no shared stride-1 axis.
    shape = (4, 5, 6)
    sdfg, _ = _make_copy_sdfg(
        _ArraySpec(
            shape=shape,
            storage=dace.dtypes.StorageType.CPU_Heap,
            strides=(30, 6, 1),
            total_size=120,
            subset="0:4, 0:4, 0:5",
        ),
        _ArraySpec(
            shape=shape,
            storage=dace.dtypes.StorageType.GPU_Global,
            strides=(1, 4, 20),
            total_size=120,
            subset="0:4, 0:4, 0:5",
        ),
        implementation="Auto",  # exercise the refine-time strided-pattern check
        name="copy_no_common_stride1",
        libnode_name="cp_no_common",
    )
    sdfg.validate()
    with pytest.raises(ValueError, match="'cp_no_common' has a strided cross-CPU/GPU copy.*no common stride-1 axis"):
        sdfg.expand_library_nodes()


def test_copy_node_storage_from_edges():
    """``src_storage`` / ``dst_storage`` resolve live from the node's ``_in`` / ``_out`` edges."""
    sdfg, node = _make_copy_sdfg(
        _ArraySpec(shape=[10], storage=dace.dtypes.StorageType.CPU_Heap, name="A"),
        _ArraySpec(shape=[10], storage=dace.dtypes.StorageType.GPU_Global, name="B"),
        name="storage_from_edges",
        libnode_name="edges_to_storage",
    )
    state = sdfg.start_state
    assert node.src_storage(state) == dace.dtypes.StorageType.CPU_Heap
    assert node.dst_storage(state) == dace.dtypes.StorageType.GPU_Global


def test_copy_node_storage_defaults_when_unattached():
    """Without edges, the storage methods fall back to ``StorageType.Default``."""
    sdfg = dace.SDFG("storage_unattached")
    state = sdfg.add_state("main")
    node = CopyLibraryNode(name="unattached")
    state.add_node(node)

    assert node.src_storage(state) == dace.dtypes.StorageType.Default
    assert node.dst_storage(state) == dace.dtypes.StorageType.Default


def test_is_gpu_copy_libnode_detects_gpu_storage():
    """A copy touching GPU memory is a GPU stream consumer. Regression: the helper
    resolves src/dst storage live via ``src_storage(state)`` / ``dst_storage(state)``;
    it must not pass a stale extra ``sdfg`` argument (which raised ``TypeError`` and
    broke experimental GPU code generation)."""
    sdfg, node = _make_copy_sdfg(
        _ArraySpec(shape=[10], storage=dace.dtypes.StorageType.CPU_Heap, name="A"),
        _ArraySpec(shape=[10], storage=dace.dtypes.StorageType.GPU_Global, name="B"),
        name="gpu_copy_detect",
        libnode_name="gpu_copy",
    )
    state = sdfg.start_state
    assert is_gpu_copy_or_fill_libnode(node, state.sdfg, state) is True


def test_is_gpu_copy_libnode_false_for_cpu_only():
    """A purely CPU<->CPU copy is not a GPU stream consumer (exercises both the
    src and dst storage resolution branches)."""
    sdfg, node = _make_copy_sdfg(
        _ArraySpec(shape=[10], storage=dace.dtypes.StorageType.CPU_Heap, name="A"),
        _ArraySpec(shape=[10], storage=dace.dtypes.StorageType.CPU_Heap, name="B"),
        name="cpu_copy_detect",
        libnode_name="cpu_copy",
    )
    state = sdfg.start_state
    assert is_gpu_copy_or_fill_libnode(node, state.sdfg, state) is False


def test_copy_cross_storage_validation_rejects_without_flag():
    """The ``MemcpyCPU`` expansion rejects a CPU<->GPU storage mismatch at expansion time."""
    sdfg, _ = _make_copy_sdfg(
        _ArraySpec(shape=[64], storage=dace.dtypes.StorageType.CPU_Heap),
        _ArraySpec(shape=[64], storage=dace.dtypes.StorageType.GPU_Global),
        implementation="MemcpyCPU",
        name="copy_cross_reject",
    )
    sdfg.validate()  # the SDFG is valid; only the expansion rejects the mismatch
    with pytest.raises(Exception):
        sdfg.expand_library_nodes()


def test_copy_across_dtypes_casts_rather_than_memcpying():
    """A dtype-changing copy expands to a tasklet that spells the cast (npbench adi did not compile)."""
    sdfg, _ = _make_copy_sdfg(
        _ArraySpec(shape=[10], storage=dace.dtypes.StorageType.CPU_Heap, dtype=dace.float32, name="A"),
        _ArraySpec(shape=[10], storage=dace.dtypes.StorageType.CPU_Heap, dtype=dace.float64, name="B"),
        name="dtype_mismatch",
        libnode_name="cp_cast",
    )
    sdfg.expand_library_nodes()
    sdfg.validate()
    casts = tasklet_codes(sdfg)
    assert casts, "the converting copy left no tasklet to carry the cast"
    assert any("dace.float64(" in c for c in casts), casts


def test_pinned_memcpy_cpu_rejects_dtype_change():
    """A pinned byte-moving expansion must refuse a cast instead of sizing the transfer by the wrong dtype."""
    sdfg, _ = _make_copy_sdfg(
        _ArraySpec(shape=[10], storage=dace.dtypes.StorageType.CPU_Heap, dtype=dace.float32, name="A"),
        _ArraySpec(shape=[10], storage=dace.dtypes.StorageType.CPU_Heap, dtype=dace.float64, name="B"),
        implementation="MemcpyCPU",
        name="pinned_memcpy_cpu_cast",
        libnode_name="cp_pinned_cast",
    )
    with pytest.raises(ValueError, match="MemcpyCPU") as err:
        sdfg.expand_library_nodes()
    assert "implementation 'Cast'" in str(err.value)


@pytest.mark.parametrize("dst_dtype", [dace.float64, dace.bool_])
def test_complex_to_real_copy_is_refused(dst_dtype):
    """A complex value has no single real or boolean conversion, so the copy refuses instead of emitting bad C++."""
    sdfg, _ = _make_copy_sdfg(
        _ArraySpec(shape=[10], storage=dace.dtypes.StorageType.CPU_Heap, dtype=dace.complex128, name="A"),
        _ArraySpec(shape=[10], storage=dace.dtypes.StorageType.CPU_Heap, dtype=dst_dtype, name="B"),
        name=f"complex_to_{dst_dtype.to_string()}",
        libnode_name="cp_complex",
    )
    with pytest.raises(dace.sdfg.InvalidSDFGError, match="cannot convert dace::complex128"):
        sdfg.validate()


def tasklet_codes(sdfg: dace.SDFG) -> list[str]:
    """The code of every tasklet in ``sdfg`` and its nested SDFGs."""
    return [n.code.as_string for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.sdfg.nodes.Tasklet)]


@pytest.mark.parametrize(
    "src_dtype, dst_dtype, single",
    [(dace.float64, dace.float32, False), (dace.float64, dace.float32, True), (dace.int32, dace.float64, False)],
)
def test_gpu_to_gpu_cast_is_a_kernel_not_a_memcpy(src_dtype, dst_dtype, single):
    """A converting GPU_Global -> GPU_Global copy is a tasklet (mapped on the device), never a gpuMemcpy."""
    shape = [1] if single else [16]
    sdfg, node = _make_copy_sdfg(
        _ArraySpec(shape=shape, storage=dace.dtypes.StorageType.GPU_Global, dtype=src_dtype, name="A"),
        _ArraySpec(shape=shape, storage=dace.dtypes.StorageType.GPU_Global, dtype=dst_dtype, name="B"),
        name="gpu_cast",
    )
    assert select_copy_implementation(node, sdfg.start_state) == "Cast"
    sdfg.expand_library_nodes()
    codes = tasklet_codes(sdfg)
    assert any(f"dace.{dst_dtype.to_string()}(" in c for c in codes), codes
    assert not any("Memcpy" in c for c in codes), codes
    if not single:
        maps = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.sdfg.nodes.MapEntry)]
        assert [(m.map.schedule, m.map.gpu_block_size) for m in maps] == [(dace.ScheduleType.GPU_Device, [256, 1, 1])]


@pytest.mark.gpu
@pytest.mark.parametrize("strided", [False, True])
def test_host_device_cast_round_trip(strided):
    """fp64 host -> fp32 device -> fp64 host rounds every element to fp32, strided host side included."""
    shape, sub = ((8, 16), "0:8, 0:16:2") if strided else ((64,), "0:64")
    dev_shape = (8, 8) if strided else shape
    dev_sub = ", ".join(f"0:{n}" for n in dev_shape)
    sdfg = dace.SDFG(f"host_device_cast_round_trip_{int(strided)}")
    sdfg.add_array("A", shape, dace.float64)
    sdfg.add_array("B", shape, dace.float64)
    sdfg.add_transient("G", dev_shape, dace.float32, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    a, g, b = state.add_read("A"), state.add_access("G"), state.add_write("B")
    h2d, d2h = CopyLibraryNode("h2d"), CopyLibraryNode("d2h")
    state.add_edge(a, None, h2d, CopyLibraryNode.INPUT_CONNECTOR_NAME, dace.Memlet(f"A[{sub}]"))
    state.add_edge(h2d, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, g, None, dace.Memlet(f"G[{dev_sub}]"))
    state.add_edge(g, None, d2h, CopyLibraryNode.INPUT_CONNECTOR_NAME, dace.Memlet(f"G[{dev_sub}]"))
    state.add_edge(d2h, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, b, None, dace.Memlet(f"B[{sub}]"))

    rng = np.random.default_rng(0)
    A = rng.random(shape)
    B = np.zeros(shape)
    sdfg(A=A, B=B)
    region = (slice(None), slice(0, 16, 2)) if strided else slice(None)
    expected = A[region].astype(np.float32).astype(np.float64)
    np.testing.assert_array_equal(B[region], expected)
    assert not np.array_equal(B[region], A[region]), "the round trip did not narrow"
    code = "".join(obj.code for obj in sdfg.generate_code())
    assert "MallocAsync" in code


def test_cpu_memcpy_rejects_non_contiguous_subset():
    """CPU (memcpy) expansion must reject a non-contiguous 2D slice."""
    # Partial dim 0 over a smaller dim 1 makes the source slice non-contiguous.
    sdfg, _ = _make_copy_sdfg(
        _ArraySpec(shape=[10, 20], storage=dace.dtypes.StorageType.CPU_Heap, subset="2:6, 0:10", name="A"),
        _ArraySpec(shape=[4, 20], storage=dace.dtypes.StorageType.CPU_Heap, subset="0:4, 0:10", name="B"),
        implementation="MemcpyCPU",
        name="cpu_noncontig",
        libnode_name="cp_nc",
    )
    with pytest.raises(Exception, match="contiguous"):
        sdfg.expand_library_nodes()


def test_strided_expansions_accept_non_contiguous():
    """The ``MappedTasklet`` expansion accepts a non-contiguous subset."""
    sdfg, _ = _make_copy_sdfg(
        _ArraySpec(shape=[10, 20], storage=dace.dtypes.StorageType.CPU_Heap, subset="2:6, 0:10", name="A"),
        _ArraySpec(shape=[4, 20], storage=dace.dtypes.StorageType.CPU_Heap, subset="0:4, 0:10", name="B"),
        implementation="MappedTasklet",
        name="noncontig_MappedTasklet",
    )
    sdfg.expand_library_nodes()


# A (1, N) array whose unit leading dim carries a padded stride (here 64) is a
# non-packed descriptor, yet the accessed row ``[0, 0:N]`` is one physical run of
# N contiguous elements: the pad sits on an extent-1 axis that is never stepped.
# ``is_contiguous_subset`` therefore reports True (the 1D-slice special case), and
# the copy safely lowers to a single flat block. A fresh contiguous (1, N) array
# backs it with no view (``total_size`` only needs to cover the accessed run).
_PADDED_N = 60
_PADDED_STRIDE = 64
_PADDED_ROWS = 3


def _padded_unit_spec(storage, name):
    """``_ArraySpec`` for a (1, ``_PADDED_N``) array with a padded (non-packed) leading stride."""
    return _ArraySpec(
        shape=(1, _PADDED_N), storage=storage, strides=(_PADDED_STRIDE, 1), total_size=_PADDED_N, name=name
    )


def _padded_multirow_spec(storage, name):
    """``_ArraySpec`` for a (``_PADDED_ROWS``, ``_PADDED_N``) array whose rows carry the padded stride.

    Unlike the unit-row spec, the leading dim has extent > 1, so the inter-row pitch gap
    (``_PADDED_STRIDE - _PADDED_N`` unused elements per row) is actually stepped over: the full
    ``[0:ROWS, 0:N]`` copy is genuinely non-contiguous.
    """
    return _ArraySpec(
        shape=(_PADDED_ROWS, _PADDED_N),
        storage=storage,
        strides=(_PADDED_STRIDE, 1),
        total_size=_PADDED_STRIDE * _PADDED_ROWS,
        name=name,
    )


def test_copy_padded_unit_dim_same_storage_cpu():
    """Same-storage CPU copy of a padded (1, N) array: contiguous run, CPU<->CPU map fallback, exact result."""
    sdfg, node = _make_copy_sdfg(
        _padded_unit_spec(dace.dtypes.StorageType.CPU_Heap, "A"),
        _padded_unit_spec(dace.dtypes.StorageType.CPU_Heap, "B"),
        name="copy_padded_unit_cpu",
        libnode_name="cp_padded_cpu",
    )
    state = sdfg.start_state
    _, inp, in_sub, _, out, out_sub = node.validate(state.sdfg, state, allow_cross_storage=True)
    # The accessed row is a single contiguous run (1D-slice special case).
    assert in_sub.is_contiguous_subset(inp)
    assert out_sub.is_contiguous_subset(out)
    # CPU<->CPU multi-element copies never route to a memcpy libnode; they fall back to a map.
    assert select_copy_implementation(node, state) == "MappedTasklet"

    sdfg.validate()
    sdfg.expand_library_nodes()
    sdfg.validate()
    exe = _compile_no_copynd(sdfg)

    A = np.zeros((1, _PADDED_N), dtype=np.float64)  # fresh + contiguous: A.base is None, so no view rejection
    B = np.zeros((1, _PADDED_N), dtype=np.float64)
    A[0, :] = np.arange(1, _PADDED_N + 1, dtype=np.float64)
    exe(A=A, B=B)
    np.testing.assert_array_equal(B, A)


def test_copy_padded_unit_dim_cross_storage_selection():
    """Cross CPU/GPU copy of a padded (1, N) array is a single contiguous row: flat ``cudaMemcpy``, not pitched.

    With only one row the pitch gap is never crossed, so the row is one contiguous run on both sides and
    ``MemcpyCUDA1D`` is exact (a pitched ``cudaMemcpy2D`` would be equivalent but needlessly 2D)."""
    for src_storage, dst_storage in (
        (dace.dtypes.StorageType.CPU_Heap, dace.dtypes.StorageType.GPU_Global),
        (dace.dtypes.StorageType.GPU_Global, dace.dtypes.StorageType.CPU_Heap),
    ):
        sdfg, node = _make_copy_sdfg(
            _padded_unit_spec(src_storage, "A"),
            _padded_unit_spec(dst_storage, "B"),
            name="copy_padded_unit_cross",
            libnode_name="cp_padded_cross",
        )
        state = sdfg.start_state
        _, inp, in_sub, _, out, out_sub = node.validate(state.sdfg, state, allow_cross_storage=True)
        assert in_sub.is_contiguous_subset(inp)
        assert out_sub.is_contiguous_subset(out)
        assert select_copy_implementation(node, state) == "MemcpyCUDA1D"


def test_copy_padded_multirow_cross_storage_uses_pitched():
    """Cross CPU/GPU copy of a padded multi-row (ROWS, N) array must route to the pitched ``cudaMemcpy2D``.

    With more than one row the inter-row pitch gap is stepped over, so the region is genuinely
    non-contiguous and a flat ``MemcpyCUDA1D`` would drag the padding bytes between rows into the copy.
    This pins the dangerous direction: were ``is_contiguous_subset`` to ever wrongly report this subset
    contiguous, ``_refine_cuda_impl_for_subsets`` would keep the flat copy and silently corrupt the data --
    this test would catch it before the numerical damage.
    """
    for src_storage, dst_storage in (
        (dace.dtypes.StorageType.CPU_Heap, dace.dtypes.StorageType.GPU_Global),
        (dace.dtypes.StorageType.GPU_Global, dace.dtypes.StorageType.CPU_Heap),
    ):
        sdfg, node = _make_copy_sdfg(
            _padded_multirow_spec(src_storage, "A"),
            _padded_multirow_spec(dst_storage, "B"),
            name="copy_padded_multirow_cross",
            libnode_name="cp_padded_multirow",
        )
        state = sdfg.start_state
        _, inp, in_sub, _, out, out_sub = node.validate(state.sdfg, state, allow_cross_storage=True)
        assert not in_sub.is_contiguous_subset(inp)
        assert not out_sub.is_contiguous_subset(out)
        assert select_copy_implementation(node, state) == "MemcpyCUDA2D"


@pytest.mark.parametrize("backend", ["cuda", "hip"])
def test_pitched_copy_out_of_a_level_slab(backend):
    """A device-side copy of one level out of ``(5, L, N)`` is a checked pitched copy on CUDA and a kernel on HIP.

    HIP refuses a pitched copy out of stream-ordered (pooled) memory whose rows end exactly at the pitch, as
    the last level's do, with "invalid argument"; the unchecked call let the copy drop silently.
    """
    sdfg, node = _make_copy_sdfg(
        _ArraySpec(shape=[5, 7, 32], storage=dace.dtypes.StorageType.GPU_Global, subset="0:5, 6, 0:32", name="A"),
        _ArraySpec(shape=[5, 32], storage=dace.dtypes.StorageType.GPU_Global, name="B"),
        name="copy_level_slab",
        libnode_name="cp_level",
    )
    with dace.config.set_temporary("compiler", "cuda", "backend", value=backend):
        impl = select_copy_implementation(node, sdfg.start_state)
        if backend == "hip":
            assert impl == "MappedTasklet"
            return
        assert impl == "MemcpyCUDA2D"
        tasklet = type(node).implementations[impl].expansion(node, sdfg.start_state, sdfg)
    assert tasklet.code.as_string.startswith("DACE_GPU_CHECK(cudaMemcpy2DAsync(")


@pytest.mark.gpu
def test_copy_padded_unit_dim_cross_storage_gpu():
    """Cross CPU->GPU copy of a padded (1, N) array expands to a pitched copy and is numerically exact."""
    import cupy as cp

    sdfg, _ = _make_copy_sdfg(
        _padded_unit_spec(dace.dtypes.StorageType.CPU_Heap, "A"),
        _padded_unit_spec(dace.dtypes.StorageType.GPU_Global, "B"),
        name="copy_padded_unit_h2d",
        libnode_name="cp_padded_h2d",
    )
    sdfg.validate()
    sdfg.expand_library_nodes()
    sdfg.validate()
    exe = _compile_no_copynd(sdfg)

    A = np.zeros((1, _PADDED_N), dtype=np.float64)
    A[0, :] = np.arange(1, _PADDED_N + 1, dtype=np.float64)
    B = cp.zeros((1, _PADDED_N), dtype=cp.float64)
    exe(A=A, B=B)
    cp.testing.assert_array_equal(B, cp.asarray(A))


def test_register_copy_expands_with_register_storage():
    """A Register -> Register ``MappedTasklet`` copy expands to a Sequential (thread-level) map."""
    reg = dace.dtypes.StorageType.Register
    sdfg, _ = _make_copy_sdfg(
        _ArraySpec(shape=[8], storage=reg, transient=True, name="R_in"),
        _ArraySpec(shape=[8], storage=reg, transient=True, name="R_out"),
        implementation="MappedTasklet",
        name="reg_copy_ok",
        libnode_name="regcpy",
    )
    sdfg.expand_library_nodes()

    found_sequential = False
    for n, _ in sdfg.all_nodes_recursive():
        if isinstance(n, dace.sdfg.nodes.MapEntry):
            if n.schedule == dace.dtypes.ScheduleType.Sequential:
                found_sequential = True
                break
    assert found_sequential, "RegisterCopy expansion should contain a Sequential map."


def test_direct_assignment_cpu_same_storage():
    """``Tasklet`` impl on CPU_Heap -> CPU_Heap (single element) compiles and runs."""
    sdfg, _ = _make_copy_sdfg(
        _ArraySpec(shape=[4], storage=dace.dtypes.StorageType.CPU_Heap, subset="2:3", name="A"),
        _ArraySpec(shape=[4], storage=dace.dtypes.StorageType.CPU_Heap, subset="1:2", name="B"),
        implementation="Tasklet",
        name="direct_assign_cpu",
    )
    sdfg.validate()
    sdfg.expand_library_nodes()
    sdfg.validate()
    exe = _compile_no_copynd(sdfg)

    A = np.arange(4, dtype=np.float64)
    B = np.zeros(4, dtype=np.float64)
    exe(A=A, B=B)
    assert B[1] == A[2]


def test_direct_assignment_register_to_register():
    """A size-1 Register -> Register ``Tasklet`` copy expands to a Python tasklet with no map."""
    reg = dace.dtypes.StorageType.Register
    sdfg, _ = _make_copy_sdfg(
        _ArraySpec(shape=[1], storage=reg, transient=True, subset="0", name="R_in"),
        _ArraySpec(shape=[1], storage=reg, transient=True, subset="0", name="R_out"),
        implementation="Tasklet",
        name="direct_assign_reg",
        libnode_name="da",
    )
    sdfg.expand_library_nodes()

    found_tasklet = False
    found_map = False
    for n, _ in sdfg.all_nodes_recursive():
        if (
            isinstance(n, dace.sdfg.nodes.Tasklet)
            and n.language == dace.Language.Python
            and "_cpy_out = _cpy_in" in n.code.as_string
        ):
            found_tasklet = True
        if isinstance(n, dace.sdfg.nodes.MapEntry):
            found_map = True
    assert found_tasklet, "Tasklet impl should produce a Python tasklet with ``_cpy_out = _cpy_in``."
    assert not found_map, "Tasklet impl should NOT produce a map."


def test_direct_assignment_rejects_multi_element():
    """``Tasklet`` is size-1 only; rejects multi-element copies."""
    sdfg, _ = _make_copy_sdfg(
        _ArraySpec(shape=[32], storage=dace.dtypes.StorageType.GPU_Global, transient=True, name="G_in"),
        _ArraySpec(shape=[32], storage=dace.dtypes.StorageType.GPU_Shared, transient=True, name="S_out"),
        implementation="Tasklet",
        name="da_multi_bad",
        libnode_name="da_multi_bad",
    )
    with pytest.raises(Exception, match="single-element subsets"):
        sdfg.expand_library_nodes()


def test_direct_assignment_rejects_cross_boundary():
    """``Tasklet`` rejects CPU<->GPU pairings via the same-storage check."""
    sdfg, _ = _make_copy_sdfg(
        _ArraySpec(shape=[1], storage=dace.dtypes.StorageType.CPU_Heap, subset="0", name="C_in"),
        _ArraySpec(shape=[1], storage=dace.dtypes.StorageType.GPU_Global, transient=True, subset="0", name="G_out"),
        implementation="Tasklet",
        name="da_cross_bad",
        libnode_name="da_cross",
    )
    sdfg.validate()
    with pytest.raises(Exception, match="storage types must match"):
        sdfg.expand_library_nodes()


def _global_to_shared_in_kernel(g_subset, s_subset, *, g_shape, s_shape, name):
    """Global -> Shared ``CopyLibraryNode`` inside a ``GPU_Device`` map.

    The collective needs a thread block to split across, so it only has a lowering in device-level
    code; the same SDFG without the kernel map is refused at expansion.
    """
    sdfg = dace.SDFG(name)
    sdfg.add_array("G_in", g_shape, dace.float64, dace.dtypes.StorageType.GPU_Global, transient=True)
    sdfg.add_array("S_out", s_shape, dace.float64, dace.dtypes.StorageType.GPU_Shared, transient=True)
    state = sdfg.add_state("main")
    me, mx = state.add_map("kernel", dict(_k="0:1"), schedule=dace.dtypes.ScheduleType.GPU_Device)
    libnode = CopyLibraryNode(name="shmcpy")
    libnode.implementation = "SharedMemoryCollective"
    state.add_node(libnode)
    state.add_memlet_path(
        state.add_access("G_in"),
        me,
        libnode,
        dst_conn=CopyLibraryNode.INPUT_CONNECTOR_NAME,
        memlet=dace.Memlet(f"G_in[{g_subset}]"),
    )
    s_acc = state.add_access("S_out")
    state.add_edge(libnode, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, s_acc, None, dace.Memlet(f"S_out[{s_subset}]"))
    state.add_memlet_path(s_acc, mx, memlet=dace.Memlet())
    return sdfg


def test_shared_memory_copy_global_to_shared_is_collective():
    """Global -> Shared lowers to a block-collective runtime call with the barrier on, and no GPU_ThreadBlock map.

    The barrier is the helper's trailing ``__syncthreads()``, requested by the ``false`` ASYNC
    template argument rather than spelled in the tasklet.
    """
    sdfg = _global_to_shared_in_kernel("0:64", "0:64", g_shape=[64], s_shape=[64], name="shmcpy_collective")
    sdfg.expand_library_nodes()

    bodies = [
        n.code.as_string
        for n, _ in sdfg.all_nodes_recursive()
        if isinstance(n, dace.sdfg.nodes.Tasklet) and n.language == dace.Language.CPP
    ]
    assert any("dace::BlockCollective3D<" in b and ", false>::Load(" in b for b in bodies), bodies

    # No GPU_ThreadBlock map: the collective tasklet is itself the block-level op.
    for n, _ in sdfg.all_nodes_recursive():
        if isinstance(n, dace.sdfg.nodes.MapEntry):
            assert n.schedule != dace.dtypes.ScheduleType.GPU_ThreadBlock, (
                "SharedMemoryCopy (Global->Shared) should not generate a GPU_ThreadBlock map."
            )


def test_shared_memory_collective_outside_a_kernel_is_refused():
    """Without an enclosing kernel there is no thread block to split across, so refuse by name."""
    sdfg, _ = _make_copy_sdfg(
        _ArraySpec(shape=[64], storage=dace.dtypes.StorageType.GPU_Global, transient=True, name="G_in"),
        _ArraySpec(shape=[64], storage=dace.dtypes.StorageType.GPU_Shared, transient=True, name="S_out"),
        implementation="SharedMemoryCollective",
        name="shmcpy_no_kernel",
        libnode_name="shmcpy",
    )
    with pytest.raises(Exception, match="not in device-level code"):
        sdfg.expand_library_nodes()


def _libnode_in_tblock_scope(src_storage, dst_storage, src_subset, dst_subset, src_shape=None, dst_shape=None):
    """Build an SDFG with a ``CopyLibraryNode`` nested inside a ``GPU_ThreadBlock``
    map; returns ``(sdfg, libnode, state)`` for scope-aware dispatcher tests."""
    src_shape = src_shape or [16]
    dst_shape = dst_shape or [16]
    sdfg = dace.SDFG(f"in_tblock_{src_storage.name}_{dst_storage.name}")
    sdfg.add_array(
        "src", src_shape, dace.float64, storage=src_storage, transient=(src_storage != dace.dtypes.StorageType.CPU_Heap)
    )
    sdfg.add_array(
        "dst", dst_shape, dace.float64, storage=dst_storage, transient=(dst_storage != dace.dtypes.StorageType.CPU_Heap)
    )
    state = sdfg.add_state("main")
    src_acc = state.add_access("src")
    dst_acc = state.add_access("dst")
    ome, omx = state.add_map("device_map", {"bi": "0:1"}, schedule=dace.dtypes.ScheduleType.GPU_Device)
    ime, imx = state.add_map("tblock_map", {"ti": "0:16"}, schedule=dace.dtypes.ScheduleType.GPU_ThreadBlock)
    libnode = CopyLibraryNode(name="cp")
    state.add_memlet_path(
        src_acc,
        ome,
        ime,
        libnode,
        dst_conn=CopyLibraryNode.INPUT_CONNECTOR_NAME,
        memlet=dace.memlet.Memlet(f"src[{src_subset}]"),
    )
    state.add_memlet_path(
        libnode,
        imx,
        omx,
        dst_acc,
        src_conn=CopyLibraryNode.OUTPUT_CONNECTOR_NAME,
        memlet=dace.memlet.Memlet(f"dst[{dst_subset}]"),
    )
    return sdfg, libnode, state


# Auto-dispatch unit tests for Shared-involved copies. One exact-impl
# assertion per unique routing rule (symmetric directions share the rule);
# end-to-end correctness lives in the ``test_copy_*_roundtrip`` tests.
# The "no single-element -> MappedTasklet" invariant is exhaustively
# covered by ``test_auto_dispatch_single_element_never_mapped_tasklet``.


def test_auto_dispatch_multi_element_shared_register_routes_to_mapped_tasklet():
    """Rule 2 (multi): Shared <-> Register multi-element -> ``MappedTasklet``."""
    sdfg, node = _make_copy_sdfg(
        _ArraySpec(shape=[8], storage=dace.dtypes.StorageType.GPU_Shared, transient=True, name="S_in"),
        _ArraySpec(shape=[8], storage=dace.dtypes.StorageType.Register, transient=True, name="R_out"),
        name="auto_shm_to_reg",
        libnode_name="cp_shm_reg",
    )
    assert select_copy_implementation(node, sdfg.start_state) == "MappedTasklet"


def test_auto_dispatch_single_element_shared_register_routes_to_tasklet():
    """Rule 2 (single): Shared <-> Register single-element -> ``Tasklet``."""
    sdfg, node = _make_copy_sdfg(
        _ArraySpec(shape=[8], storage=dace.dtypes.StorageType.GPU_Shared, transient=True, subset="3", name="S_in"),
        _ArraySpec(shape=[1], storage=dace.dtypes.StorageType.Register, transient=True, subset="0", name="R_out"),
        name="auto_shm_reg_single",
        libnode_name="cp_shm_reg_single",
    )
    assert select_copy_implementation(node, sdfg.start_state) == "Tasklet"


def test_auto_dispatch_global_shared_outside_tblock_routes_to_collective():
    """Rule 3 (multi): Global <-> Shared outside a ThreadBlock map -> ``SharedMemoryCollective``."""
    sdfg, node = _make_copy_sdfg(
        _ArraySpec(shape=[64], storage=dace.dtypes.StorageType.GPU_Global, transient=True, name="G_in"),
        _ArraySpec(shape=[64], storage=dace.dtypes.StorageType.GPU_Shared, transient=True, name="S_out"),
        name="auto_global_to_shm",
        libnode_name="cp_global_shm",
    )
    assert select_copy_implementation(node, sdfg.start_state) == "SharedMemoryCollective"


def test_auto_dispatch_single_element_global_shared_outside_tblock_still_collective():
    """Rule 3 (single): Global <-> Shared single-element outside ThreadBlock -> ``SharedMemoryCollective``."""
    sdfg, node = _make_copy_sdfg(
        _ArraySpec(shape=[64], storage=dace.dtypes.StorageType.GPU_Global, transient=True, subset="5", name="G_in"),
        _ArraySpec(shape=[8], storage=dace.dtypes.StorageType.GPU_Shared, transient=True, subset="3", name="S_out"),
        name="auto_global_shm_single",
        libnode_name="cp_global_shm_single",
    )
    assert select_copy_implementation(node, sdfg.start_state) == "SharedMemoryCollective"


def test_auto_dispatch_shared_shared_outside_tblock_routes_to_collective():
    """Rule 3 (Shared<->Shared): outside ThreadBlock -> ``SharedMemoryCollective``."""
    sdfg, node = _make_copy_sdfg(
        _ArraySpec(shape=[32], storage=dace.dtypes.StorageType.GPU_Shared, transient=True, name="S_a"),
        _ArraySpec(shape=[32], storage=dace.dtypes.StorageType.GPU_Shared, transient=True, name="S_b"),
        name="auto_shm_to_shm",
        libnode_name="cp_shm_shm",
    )
    assert select_copy_implementation(node, sdfg.start_state) == "SharedMemoryCollective"


def test_auto_dispatch_global_shared_inside_tblock_routes_to_mapped_tasklet():
    """Rule 4 (multi): Global -> Shared *inside* a ThreadBlock map is per-thread -> ``MappedTasklet``."""
    sdfg, node, state = _libnode_in_tblock_scope(
        dace.dtypes.StorageType.GPU_Global, dace.dtypes.StorageType.GPU_Shared, src_subset="0:4", dst_subset="0:4"
    )
    assert select_copy_implementation(node, state) == "MappedTasklet"


def test_auto_dispatch_global_shared_inside_tblock_single_element_routes_to_tasklet():
    """Rule 4 (single): Global -> Shared single-element *inside* a ThreadBlock map -> ``Tasklet``."""
    sdfg, node, state = _libnode_in_tblock_scope(
        dace.dtypes.StorageType.GPU_Global, dace.dtypes.StorageType.GPU_Shared, src_subset="ti", dst_subset="ti"
    )
    assert select_copy_implementation(node, state) == "Tasklet"


def test_shared_memory_collective_single_element_still_synchronizes():
    """A single-element collective Global -> Shared still carries the barrier (it is volume-independent).

    One element collapses to rank 0; the lowering hands it the degenerate 1x1x1 region rather than
    an empty loop nest, and still asks the helper for its trailing ``__syncthreads()``.
    """
    sdfg = _global_to_shared_in_kernel("5", "3", g_shape=[64], s_shape=[8], name="auto_global_shm_single_e2e")
    sdfg.expand_library_nodes()
    bodies = [
        n.code.as_string
        for n, _ in sdfg.all_nodes_recursive()
        if isinstance(n, dace.sdfg.nodes.Tasklet) and n.language == dace.Language.CPP
    ]
    assert any(
        "dace::BlockCollective3D<" in b and ", false>::Load" in b and b.rstrip().endswith("1, 1, 1);") for b in bodies
    ), bodies


_SINGLE_ELT_STORAGES = [
    dace.dtypes.StorageType.CPU_Heap,
    dace.dtypes.StorageType.GPU_Global,
    dace.dtypes.StorageType.GPU_Shared,
    dace.dtypes.StorageType.Register,
]


@pytest.mark.parametrize("src_storage", _SINGLE_ELT_STORAGES)
@pytest.mark.parametrize("dst_storage", _SINGLE_ELT_STORAGES)
def test_auto_dispatch_single_element_never_mapped_tasklet(src_storage, dst_storage):
    """Invariant: no single-element copy is ever routed to ``MappedTasklet`` (a 0-D map crashes in propagation), over every storage pair."""
    src_kwargs = {"transient": True} if src_storage != dace.dtypes.StorageType.CPU_Heap else {}
    dst_kwargs = {"transient": True} if dst_storage != dace.dtypes.StorageType.CPU_Heap else {}
    sdfg, node = _make_copy_sdfg(
        _ArraySpec(shape=[8], storage=src_storage, subset="3", name="src", **src_kwargs),
        _ArraySpec(shape=[8], storage=dst_storage, subset="5", name="dst", **dst_kwargs),
        name=f"auto_single_{src_storage.name}_{dst_storage.name}",
        libnode_name=f"cp_single_{src_storage.name}_{dst_storage.name}",
    )
    state = sdfg.start_state
    impl = select_copy_implementation(node, state)
    assert impl != "MappedTasklet", (
        f"Single-element {src_storage.name} -> {dst_storage.name} routed to MappedTasklet; "
        "single-element copies must use Tasklet / MemcpyCUDA1D / SharedMemoryCollective."
    )


# Auto-dispatch unit tests for Shared-involved copies. One exact-impl
# assertion per unique routing rule (symmetric directions share the rule);
# end-to-end correctness lives in the ``test_copy_*_roundtrip`` tests.
# The "no single-element -> MappedTasklet" invariant is exhaustively
# covered by ``test_auto_dispatch_single_element_never_mapped_tasklet``.

# Auto-dispatch unit tests for Shared-involved copies. One exact-impl
# assertion per unique routing rule (symmetric directions share the rule);
# end-to-end correctness lives in the ``test_copy_*_roundtrip`` tests.
# The "no single-element -> MappedTasklet" invariant is exhaustively
# covered by ``test_auto_dispatch_single_element_never_mapped_tasklet``.


def test_shared_memory_copy_rejects_no_shared():
    """SharedMemoryCopy expansion rejects if neither side is GPU_Shared."""
    sdfg, _ = _make_copy_sdfg(
        _ArraySpec(shape=[32], storage=dace.dtypes.StorageType.GPU_Global, transient=True, name="G_in"),
        _ArraySpec(shape=[32], storage=dace.dtypes.StorageType.Register, transient=True, name="R_out"),
        implementation="SharedMemoryCollective",
        name="shmcpy_bad",
        libnode_name="shmcpy_bad",
    )
    with pytest.raises(Exception, match="GPU_Shared / GPU_Global storages"):
        sdfg.expand_library_nodes()


def test_shared_memory_copy_rejects_cpu():
    """SharedMemoryCopy expansion rejects CPU_Heap storage."""
    sdfg, _ = _make_copy_sdfg(
        _ArraySpec(shape=[32], storage=dace.dtypes.StorageType.CPU_Heap, name="C_in"),
        _ArraySpec(shape=[32], storage=dace.dtypes.StorageType.GPU_Shared, transient=True, name="S_out"),
        implementation="SharedMemoryCollective",
        name="shmcpy_cpu",
        libnode_name="shmcpy_cpu",
    )
    with pytest.raises(Exception, match="GPU_Shared / GPU_Global storages"):
        sdfg.expand_library_nodes()


def test_shared_memory_copy_rejects_inside_tblock_map():
    """A collective ``SharedMemoryCollective`` copy nested in a GPU_ThreadBlock map raises at expansion."""
    sdfg = dace.SDFG("shmcpy_in_tblock")
    sdfg.add_array("A", [256], dace.float64, dace.dtypes.StorageType.GPU_Global)
    sdfg.add_array("B", [256], dace.float64, dace.dtypes.StorageType.GPU_Global)
    sdfg.add_array("shmem", [32], dace.float64, dace.dtypes.StorageType.GPU_Shared, transient=True)

    state = sdfg.add_state("main")
    a = state.add_access("A")
    shm = state.add_access("shmem")

    ome, omx = state.add_map("device_map", {"bi": "0:256:32"}, schedule=dace.dtypes.ScheduleType.GPU_Device)
    # ThreadBlock map is an invalid parent for a collective copy.
    ime, imx = state.add_map("tblock_map", {"ti": "0:32"}, schedule=dace.dtypes.ScheduleType.GPU_ThreadBlock)

    libnode = CopyLibraryNode(name="shmcpy_bad")
    libnode.implementation = "SharedMemoryCollective"

    state.add_memlet_path(
        a, ome, ime, libnode, dst_conn=CopyLibraryNode.INPUT_CONNECTOR_NAME, memlet=dace.Memlet("A[bi:bi+32]")
    )
    state.add_memlet_path(
        libnode, imx, omx, shm, src_conn=CopyLibraryNode.OUTPUT_CONNECTOR_NAME, memlet=dace.Memlet("shmem[0:32]")
    )

    with pytest.raises(Exception, match="GPU_ThreadBlock"):
        sdfg.expand_library_nodes()


@pytest.mark.gpu
def test_copy_roundtrip_variant_a_cooperative_load():
    """Variant A: collective load OUTSIDE the tblock_map (block-cooperative ``dace::CopyND`` + ``__syncthreads()``), per-thread writeback inside it, round-tripping through Global ``B``."""
    import cupy as cp

    N = 256
    TILE = 32
    sdfg = dace.SDFG("roundtrip_variant_a")
    sdfg.add_array("A", [N], dace.float64, dace.dtypes.StorageType.GPU_Global)
    sdfg.add_array("B", [N], dace.float64, dace.dtypes.StorageType.GPU_Global)
    sdfg.add_array("tile", [TILE], dace.float64, dace.dtypes.StorageType.GPU_Shared, transient=True)

    state = sdfg.add_state("main")
    a = state.add_access("A")
    tile = state.add_access("tile")
    b = state.add_access("B")

    ome, omx = state.add_map("device_map", {"bi": f"0:{N}:{TILE}"}, schedule=dace.dtypes.ScheduleType.GPU_Device)

    # Cooperative load: libnode sits OUTSIDE the tblock map (between ome and ime).
    load = CopyLibraryNode(name="load_a_to_tile")
    state.add_memlet_path(
        a, ome, load, dst_conn=CopyLibraryNode.INPUT_CONNECTOR_NAME, memlet=dace.Memlet(f"A[bi:bi+{TILE}]")
    )
    state.add_edge(load, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, tile, None, dace.Memlet(f"tile[0:{TILE}]"))

    ime, imx = state.add_map("tblock_map", {"ti": f"0:{TILE}"}, schedule=dace.dtypes.ScheduleType.GPU_ThreadBlock)
    t = state.add_tasklet("writeback", {"v"}, {"o"}, "o = v")
    state.add_memlet_path(tile, ime, t, dst_conn="v", memlet=dace.Memlet("tile[ti]"))
    state.add_memlet_path(t, imx, omx, b, src_conn="o", memlet=dace.Memlet("B[bi+ti]"))

    sdfg.validate()
    sdfg.expand_library_nodes()
    sdfg.validate()

    A = cp.arange(N, dtype=cp.float64) * 3.0 + 0.5
    B = cp.zeros(N, dtype=cp.float64)
    sdfg(A=A, B=B)
    cp.testing.assert_array_equal(B, A)


@pytest.mark.gpu
def test_copy_roundtrip_variant_b_per_thread_load():
    """Variant B: per-thread load INSIDE the tblock_map -- each thread copies ``A[bi+ti] -> tile[ti] -> B[bi+ti]`` via its own ``Tasklet`` (no block-collective)."""
    import cupy as cp

    N = 256
    TILE = 32
    sdfg = dace.SDFG("roundtrip_variant_b")
    sdfg.add_array("A", [N], dace.float64, dace.dtypes.StorageType.GPU_Global)
    sdfg.add_array("B", [N], dace.float64, dace.dtypes.StorageType.GPU_Global)
    sdfg.add_array("tile", [TILE], dace.float64, dace.dtypes.StorageType.GPU_Shared, transient=True)

    state = sdfg.add_state("main")
    a = state.add_access("A")
    tile = state.add_access("tile")
    b = state.add_access("B")

    ome, omx = state.add_map("device_map", {"bi": f"0:{N}:{TILE}"}, schedule=dace.dtypes.ScheduleType.GPU_Device)
    ime, imx = state.add_map("tblock_map", {"ti": f"0:{TILE}"}, schedule=dace.dtypes.ScheduleType.GPU_ThreadBlock)

    # Per-thread load: libnode INSIDE the tblock map -- each thread copies one cell.
    load = CopyLibraryNode(name="load_a_to_tile_per_thread")
    state.add_memlet_path(
        a, ome, ime, load, dst_conn=CopyLibraryNode.INPUT_CONNECTOR_NAME, memlet=dace.Memlet("A[bi+ti]")
    )
    state.add_edge(load, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, tile, None, dace.Memlet("tile[ti]"))

    # Per-thread store: libnode INSIDE the tblock map -- each thread writes its cell.
    store = CopyLibraryNode(name="store_tile_to_b_per_thread")
    state.add_edge(tile, None, store, CopyLibraryNode.INPUT_CONNECTOR_NAME, dace.Memlet("tile[ti]"))
    state.add_memlet_path(
        store, imx, omx, b, src_conn=CopyLibraryNode.OUTPUT_CONNECTOR_NAME, memlet=dace.Memlet("B[bi+ti]")
    )

    sdfg.validate()
    sdfg.expand_library_nodes()
    sdfg.validate()

    A = cp.arange(N, dtype=cp.float64) * 5.0 - 2.0
    B = cp.zeros(N, dtype=cp.float64)
    sdfg(A=A, B=B)
    cp.testing.assert_array_equal(B, A)


@pytest.mark.gpu
def test_copy_full_pipeline_roundtrip():
    """Pipeline: Global -> Shared (collective) -> per-thread (Register -> Register -> Shared) -> Global; exercises auto-dispatched Shared<->Register libnodes alongside the block-cooperative load."""
    import cupy as cp

    N = 256
    TILE = 32
    sdfg = dace.SDFG("full_pipeline_roundtrip")
    sdfg.add_array("A", [N], dace.float64, dace.dtypes.StorageType.GPU_Global)
    sdfg.add_array("B", [N], dace.float64, dace.dtypes.StorageType.GPU_Global)
    sdfg.add_array("shm_in", [TILE], dace.float64, dace.dtypes.StorageType.GPU_Shared, transient=True)
    sdfg.add_array("shm_out", [TILE], dace.float64, dace.dtypes.StorageType.GPU_Shared, transient=True)
    sdfg.add_array("reg_a", [1], dace.float64, dace.dtypes.StorageType.Register, transient=True)
    sdfg.add_array("reg_b", [1], dace.float64, dace.dtypes.StorageType.Register, transient=True)

    state = sdfg.add_state("main")
    a = state.add_access("A")
    shm_in = state.add_access("shm_in")
    shm_out = state.add_access("shm_out")
    b = state.add_access("B")

    ome, omx = state.add_map("device_map", {"bi": f"0:{N}:{TILE}"}, schedule=dace.dtypes.ScheduleType.GPU_Device)

    # Global -> Shared (collective load).
    load = CopyLibraryNode(name="load_a_to_shm")
    state.add_memlet_path(
        a, ome, load, dst_conn=CopyLibraryNode.INPUT_CONNECTOR_NAME, memlet=dace.Memlet(f"A[bi:bi+{TILE}]")
    )
    state.add_edge(load, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, shm_in, None, dace.Memlet(f"shm_in[0:{TILE}]"))

    # Single GPU_ThreadBlock map carries:
    #   Shared(shm_in) -> Register(reg_a) -> Register(reg_b) -> Shared(shm_out)
    #     -> Global(B) (per-thread tasklet for the last leg)
    ime, imx = state.add_map("tblock_map", {"ti": f"0:{TILE}"}, schedule=dace.dtypes.ScheduleType.GPU_ThreadBlock)
    s2r = CopyLibraryNode(name="shm_to_reg_a")
    r2r = CopyLibraryNode(name="reg_a_to_reg_b")
    r2s = CopyLibraryNode(name="reg_b_to_shm")
    reg_a = state.add_access("reg_a")
    reg_b = state.add_access("reg_b")

    state.add_memlet_path(
        shm_in, ime, s2r, dst_conn=CopyLibraryNode.INPUT_CONNECTOR_NAME, memlet=dace.Memlet("shm_in[ti]")
    )
    state.add_edge(s2r, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, reg_a, None, dace.Memlet("reg_a[0]"))
    state.add_edge(reg_a, None, r2r, CopyLibraryNode.INPUT_CONNECTOR_NAME, dace.Memlet("reg_a[0]"))
    state.add_edge(r2r, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, reg_b, None, dace.Memlet("reg_b[0]"))
    state.add_edge(reg_b, None, r2s, CopyLibraryNode.INPUT_CONNECTOR_NAME, dace.Memlet("reg_b[0]"))
    state.add_memlet_path(
        r2s, imx, shm_out, src_conn=CopyLibraryNode.OUTPUT_CONNECTOR_NAME, memlet=dace.Memlet("shm_out[ti]")
    )

    # Per-thread Shared -> Global writeback via a tasklet -- avoids a
    # second block-collective copy in the same kernel.
    ime2, imx2 = state.add_map("writeback_map", {"tj": f"0:{TILE}"}, schedule=dace.dtypes.ScheduleType.GPU_ThreadBlock)
    tw = state.add_tasklet("writeback", {"v"}, {"o"}, "o = v")
    state.add_memlet_path(shm_out, ime2, tw, dst_conn="v", memlet=dace.Memlet("shm_out[tj]"))
    state.add_memlet_path(tw, imx2, omx, b, src_conn="o", memlet=dace.Memlet("B[bi+tj]"))

    sdfg.validate()
    sdfg.expand_library_nodes()
    sdfg.validate()

    A = cp.arange(N, dtype=cp.float64) * 2.0 + 1.0
    B = cp.zeros(N, dtype=cp.float64)
    sdfg(A=A, B=B)
    cp.testing.assert_array_equal(B, A)


def test_copy_pure_cpu_2d():
    """Pure expansion on a 2D slice copy, CPU_Heap."""
    sdfg, _ = _make_copy_sdfg(
        _ArraySpec(shape=[10, 20], storage=dace.dtypes.StorageType.CPU_Heap, subset="2:8, 5:15", name="A"),
        _ArraySpec(shape=[10, 20], storage=dace.dtypes.StorageType.CPU_Heap, subset="0:6, 0:10", name="B"),
        implementation="MappedTasklet",
        name="copy_2d_cpu",
        libnode_name="cp2d",
    )
    sdfg.validate()
    sdfg.expand_library_nodes()
    sdfg.validate()
    exe = _compile_no_copynd(sdfg)

    A = np.arange(200, dtype=np.float64).reshape(10, 20).copy()
    B = np.zeros((10, 20), dtype=np.float64)
    exe(A=A, B=B)

    np.testing.assert_array_equal(B[0:6, 0:10], A[2:8, 5:15])


@pytest.mark.gpu
def test_copy_single_element_h2d():
    """Single-element host -> GPU copy compiles and round-trips."""
    pytest.importorskip("cupy")
    import cupy as cp

    sdfg, _ = _make_copy_sdfg(
        _ArraySpec(shape=[1], storage=dace.dtypes.StorageType.CPU_Heap, name="host"),
        _ArraySpec(shape=[1], storage=dace.dtypes.StorageType.GPU_Global, name="dev"),
        name="single_elem_h2d",
        libnode_name="copy_h2d",
    )

    host = np.array([math.pi], dtype=np.float64)
    dev = cp.zeros(1, dtype=cp.float64)

    _compile_no_copynd(sdfg)(host=host, dev=dev)
    np.testing.assert_allclose(cp.asnumpy(dev), host)


@pytest.mark.gpu
def test_copy_two_element_h2d():
    """A 2-element host -> GPU copy compiles and round-trips (pointer-typed connectors, unlike single element)."""
    pytest.importorskip("cupy")
    import cupy as cp

    sdfg, _ = _make_copy_sdfg(
        _ArraySpec(shape=[2], storage=dace.dtypes.StorageType.CPU_Heap, name="host"),
        _ArraySpec(shape=[2], storage=dace.dtypes.StorageType.GPU_Global, name="dev"),
        name="two_elem_h2d",
        libnode_name="copy_h2d_2",
    )

    host = np.array([1.0, 2.0], dtype=np.float64)
    dev = cp.zeros(2, dtype=cp.float64)
    _compile_no_copynd(sdfg)(host=host, dev=dev)
    np.testing.assert_allclose(cp.asnumpy(dev), host)


@pytest.mark.gpu
def test_copy_single_element_d2h():
    """Single-element GPU -> host copy compiles and round-trips."""
    pytest.importorskip("cupy")
    import cupy as cp

    sdfg, _ = _make_copy_sdfg(
        _ArraySpec(shape=[1], storage=dace.dtypes.StorageType.GPU_Global, name="dev"),
        _ArraySpec(shape=[1], storage=dace.dtypes.StorageType.CPU_Heap, name="host"),
        name="single_elem_d2h",
        libnode_name="copy_d2h",
    )

    dev = cp.array([math.e], dtype=cp.float64)
    host = np.zeros(1, dtype=np.float64)

    _compile_no_copynd(sdfg)(host=host, dev=dev)
    np.testing.assert_allclose(host, cp.asnumpy(dev))


# Legacy direct-edge miscompile regression pins: each test builds the SDFG twice
# -- with a CopyLibraryNode and with the canonical direct AN -> AN edge -- and checks
# both against a NumPy for-loop. The libnode's advantage is rank-mismatch reshapes
# with per-side layout strides, which the legacy memcpy path miscompiles or fails to
# compile. The legacy-fails assertions are informational: if legacy ever produces
# correct output, the test fails and should be deleted (the advantage is gone).


def test_legacy_matches_libnode_on_rank_mismatch_fortran_collapse():
    """Legacy direct edge and the libnode agree on a 4D->2D Fortran-packed reshape."""
    src = _ArraySpec(
        shape=(2, 3, 4, 5), storage=dace.dtypes.StorageType.CPU_Heap, strides=(1, 2, 6, 24), total_size=120
    )
    dst = _ArraySpec(shape=(6, 20), storage=dace.dtypes.StorageType.CPU_Heap, strides=(1, 6), total_size=120)
    sdfg_lib, _ = _make_copy_sdfg(src, dst, name="legacy_fortran_collapse_lib")
    sdfg_leg = _make_legacy_copy_sdfg(src, dst, name="legacy_fortran_collapse_leg")

    A = np.arange(120, dtype=np.float64).reshape(2, 3, 4, 5, order="F").copy(order="F")
    expected = np.zeros((6, 20), dtype=np.float64, order="F")
    # Fortran-order flat walk: src index (i,j,k,l) -> flat n = i + j*2 + k*6 + l*24
    # dst index (p, q) -> flat n = p + q*6
    flat = np.empty(120, dtype=np.float64)
    for l in range(5):
        for k in range(4):
            for j in range(3):
                for i in range(2):
                    flat[i + j * 2 + k * 6 + l * 24] = A[i, j, k, l]
    for q in range(20):
        for p in range(6):
            expected[p, q] = flat[p + q * 6]

    B_lib = np.zeros((6, 20), dtype=np.float64, order="F")
    sdfg_lib.expand_library_nodes()
    _compile_no_copynd(sdfg_lib)(src=A, dst=B_lib)
    np.testing.assert_array_equal(B_lib, expected)

    def run(exe):
        out = np.zeros((6, 20), dtype=np.float64, order="F")
        exe(src=A, dst=out)
        return out

    # Was a pin on the legacy direct edge MISCOMPILING this reshape. Legacy now agrees with the
    # libnode, so the case is kept as a positive test guarding the fix rather than deleted with it.
    np.testing.assert_array_equal(run(sdfg_leg.compile()), expected)


def test_single_element_in_kernel_register_to_gpu_global_routes_to_tasklet():
    """Single-element in-kernel Register -> GPU_Global routes to a direct Tasklet, not MappedTasklet."""
    sdfg = dace.SDFG("reg_to_gpuglobal_in_kernel")
    sdfg.add_array("R", [1, 1, 1], dace.float64, dace.StorageType.Register, transient=True)
    sdfg.add_array("G", [4, 4, 4], dace.float64, dace.StorageType.GPU_Global, transient=True)
    state = sdfg.add_state("s")

    # Wrap the copy inside a GPU_Device map so ``is_devicelevel_gpu`` returns True.
    me, mx = state.add_map("kernel", dict(i="0:1"), schedule=dace.dtypes.ScheduleType.GPU_Device)
    r = state.add_access("R")
    g = state.add_access("G")
    libnode = CopyLibraryNode(name="reg_to_g")
    state.add_node(libnode)
    state.add_memlet_path(me, r, memlet=dace.Memlet())
    state.add_edge(r, None, libnode, CopyLibraryNode.INPUT_CONNECTOR_NAME, dace.Memlet("R[0, 0, 0]"))
    state.add_edge(libnode, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, g, None, dace.Memlet("G[0, 0, 0]"))
    state.add_memlet_path(g, mx, memlet=dace.Memlet())

    sdfg.expand_library_nodes()

    nsdfg_count = sum(1 for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.NestedSDFG))
    assert nsdfg_count == 0, (
        f"Single-element in-kernel copy should expand to a direct Tasklet, "
        f"not a NestedSDFG; got {nsdfg_count} NestedSDFG(s)."
    )
    assignments = [
        n
        for n, _ in sdfg.all_nodes_recursive()
        if isinstance(n, dace.nodes.Tasklet) and "_cpy_out = _cpy_in" in n.code.as_string
    ]
    assert assignments, "Expected at least one ``_cpy_out = _cpy_in`` Tasklet from the expansion."


def test_register_location_detection():
    """Register location detection distinguishes in-kernel from host-side copies."""
    sdfg = dace.SDFG("register_location_detection")
    sdfg.add_array("R", [1], dace.float64, dace.StorageType.Register, transient=True)
    sdfg.add_array("G", [1], dace.float64, dace.StorageType.GPU_Global, transient=True)
    state = sdfg.add_state("s")

    r = state.add_access("R")
    g = state.add_access("G")
    libnode = CopyLibraryNode(name="reg_to_g")
    state.add_node(libnode)
    state.add_edge(r, None, libnode, CopyLibraryNode.INPUT_CONNECTOR_NAME, dace.Memlet("R[0]"))
    state.add_edge(libnode, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, g, None, dace.Memlet("G[0]"))

    sdfg.expand_library_nodes()

    nsdfg_count = sum(1 for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.NestedSDFG))
    assert nsdfg_count == 0, (
        f"Single-element in-kernel copy should expand to a direct Memcpy (cross-boundary), "
        f"not a NestedSDFG; got {nsdfg_count} NestedSDFG(s)."
    )
    # ``cuda``/``hip``: the expansion spells the backend it was configured for, so ask which.
    memcpy_call = f"{get_gpu_backend()}Memcpy"
    assignments = [
        n
        for n, _ in sdfg.all_nodes_recursive()
        if isinstance(n, dace.nodes.Tasklet) and memcpy_call in n.code.as_string
    ]
    assert assignments, f"Expected at least one ``{memcpy_call}`` Tasklet from the expansion."


def test_cuda2d_pitch_params_branches():
    """``cuda2d_pitch_params`` returns element-count ``(dpitch, spitch, width, height)`` for each
    supported 2D stride pattern and ``None`` otherwise. It is the single source of truth shared by
    the ``MemcpyCUDA2D`` selector gate and the expander, so selector and expander cannot drift."""
    # Contiguous rows (inner stride 1): pitch = outer stride, width = columns, height = rows.
    assert cuda2d_pitch_params([4, 3], [3, 1], [10, 1]) == (10, 3, 3, 4)
    # Contiguous columns (outer stride 1): the roles of the two axes swap.
    assert cuda2d_pitch_params([4, 3], [1, 4], [1, 8]) == (8, 4, 4, 3)
    # Neither axis unit-strided, but outer/inner ratio equals the inner width -> one strided run.
    assert cuda2d_pitch_params([4, 2], [4, 2], [6, 3]) == (3, 2, 1, 8)
    # No single cudaMemcpy2DAsync expresses this pattern.
    assert cuda2d_pitch_params([4, 3], [5, 2], [5, 2]) is None


@contextlib.contextmanager
def _pinned_transfer_threshold(value):
    """Pin ``compiler.cpu.parallel_transfer_min_elements`` so Auto selection is deterministic."""
    orig = dace.config.Config.get("compiler", "cpu", "parallel_transfer_min_elements")
    dace.config.Config.set("compiler", "cpu", "parallel_transfer_min_elements", value=value)
    try:
        yield
    finally:
        dace.config.Config.set("compiler", "cpu", "parallel_transfer_min_elements", value=orig)


def _cpu_copy_sdfg(extent, name):
    """Single-state CPU_Heap -> CPU_Heap ``CopyLibraryNode`` copy over ``0:extent``."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("src", [extent], dace.float64, dace.dtypes.StorageType.CPU_Heap)
    sdfg.add_array("dst", [extent], dace.float64, dace.dtypes.StorageType.CPU_Heap)
    state = sdfg.add_state("s")
    libnode = CopyLibraryNode(name="cp")
    state.add_edge(
        state.add_access("src"), None, libnode, CopyLibraryNode.INPUT_CONNECTOR_NAME, dace.Memlet(f"src[0:{extent}]")
    )
    state.add_edge(
        libnode, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, state.add_access("dst"), None, dace.Memlet(f"dst[0:{extent}]")
    )
    sdfg.validate()
    return sdfg, libnode


# Reproducer: tactics conv2d replay: every copy expansion warned 'Symbol "N" of the copy input descriptor is not
# declared, so it gets the default type int' (236 warnings) and typed the extent int32 inside the expansion.
def test_copy_expansion_declares_extent_symbols_with_their_type():
    import warnings

    sdfg = dace.SDFG("copy_expansion_symbol_types")
    sdfg.add_symbol("N_copy_typed", dace.int64)
    sdfg.add_array("src", ["N_copy_typed"], dace.float64)
    sdfg.add_array("dst", ["N_copy_typed"], dace.float64)
    state = sdfg.add_state("s")
    libnode = CopyLibraryNode(name="cp")
    state.add_edge(
        state.add_access("src"), None, libnode, libnode.INPUT_CONNECTOR_NAME, dace.Memlet("src[0:N_copy_typed]")
    )
    state.add_edge(
        libnode, libnode.OUTPUT_CONNECTOR_NAME, state.add_access("dst"), None, dace.Memlet("dst[0:N_copy_typed]")
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*is not declared.*")
        sdfg.expand_library_nodes(recursive=True)
    nested = [sd for sd in sdfg.all_sdfgs_recursive() if sd.parent_nsdfg_node is not None]
    assert nested and all(sd.symbols["N_copy_typed"] == dace.int64 for sd in nested)


def _generated_code(sdfg):
    return "\n".join(obj.code for obj in sdfg.generate_code())


def _device_code(sdfg):
    """The GPU target's code object, whatever the backend calls its file.

    The CUDA target emits ``.cu`` for CUDA and ``.cpp`` for HIP, so selecting on the language
    would silently find nothing on a HIP-configured machine (``StopIteration``, not a failed
    assertion). Select on the target that produced it instead.
    """
    from dace.codegen.targets.cuda import CUDACodeGen

    return next(obj.clean_code for obj in sdfg.generate_code() if obj.target is CUDACodeGen)


def test_copy_below_threshold_emits_memcpy():
    """A constant-size CPU copy below the threshold lowers to a single ``memcpy``, not an OpenMP loop."""
    with _pinned_transfer_threshold(1024):
        sdfg, libnode = _cpu_copy_sdfg(100, "copy_below_threshold")
        sdfg.expand_library_nodes(recursive=True)
        assert libnode.implementation == "MemcpyCPU"
        code = _generated_code(sdfg)
        assert "dace::CopyImpl<" in code
        assert "#pragma omp parallel for" not in code


def test_copy_at_threshold_emits_omp_parallel_for():
    """A constant-size CPU copy at/above the threshold lowers to an OpenMP element map, not ``memcpy``."""
    with _pinned_transfer_threshold(1024):
        sdfg, libnode = _cpu_copy_sdfg(4096, "copy_at_threshold")
        sdfg.expand_library_nodes(recursive=True)
        assert libnode.implementation == "MappedTasklet"
        code = _generated_code(sdfg)
        assert "#pragma omp parallel for" in code
        assert "dace::CopyImpl<" not in code


def test_copy_symbolic_size_emits_omp_parallel_for():
    """A symbolic (compile-time-unknown) CPU copy size is assumed large, so it takes the same
    OpenMP-parallel path as a large constant, never the single-call ``memcpy``."""
    with _pinned_transfer_threshold(1024):
        n = dace.symbol("N_copy_symbolic")
        sdfg, libnode = _cpu_copy_sdfg(n, "copy_symbolic_size")
        libnode.schedule = dace.dtypes.ScheduleType.CPU_Multicore
        sdfg.expand_library_nodes(recursive=True)
        assert libnode.implementation == "MappedTasklet"
        entry = next(
            node
            for node, parent in sdfg.all_nodes_recursive()
            if isinstance(node, dace.sdfg.nodes.MapEntry)
            and node.map.schedule == dace.dtypes.ScheduleType.CPU_Multicore
        )
        assert entry.map.omp_parallel_if is not None
        code = _generated_code(sdfg)
        pragma = next(line.strip() for line in code.splitlines() if line.strip().startswith("#pragma omp parallel for"))
        assert "if(" in pragma
        assert "dace::CopyImpl<" not in code


def test_implicit_symbolic_copy_emits_guarded_omp_parallel_for():
    """A copy lifted during code generation gets the same runtime work guard as an explicit symbolic copy."""
    with _pinned_transfer_threshold(1024), dace.config.set_temporary("compiler", "cpu", "explicit_copy", value=True):
        n = dace.symbol("N_implicit_copy_symbolic")
        sdfg = dace.SDFG("implicit_copy_symbolic_size")
        sdfg.add_array("src", [n], dace.float64)
        sdfg.add_array("dst", [n], dace.float64)
        state = sdfg.add_state("copy")
        state.add_nedge(state.add_read("src"), state.add_write("dst"), dace.Memlet(f"src[0:{n}]"))
        code = _generated_code(sdfg)
        pragma = next(line.strip() for line in code.splitlines() if line.strip().startswith("#pragma omp parallel for"))
        assert "if(" in pragma
        program = sdfg.compile()
        for count in (12, 4096):
            src = np.arange(count, dtype=np.float64)
            dst = np.zeros(count)
            program(src=src, dst=dst, N_implicit_copy_symbolic=count)
            np.testing.assert_array_equal(dst, src)


# --- Regression pins for the codegen bugs fixed alongside the explicit-copy lowering ---


def test_collapse_expands_tiled_dimension():
    """A tiled range addresses ``tile`` contiguous elements per step; collapsing must yield two dims."""
    subset = dace.subsets.Range.from_string("1, 0:10:8:2, 3")
    shape, strides = collapse_shape_and_strides(subset, (64, 4, 1))
    assert [int(s) for s in shape] == [2, 2]
    assert [int(s) for s in strides] == [32, 4]


def test_copy_tiled_subset_rank_mismatch_numbers():
    """The 1-D walker over a tiled C-layout source visits tile-innermost, matching subset order."""
    sdfg, _ = _make_copy_sdfg(
        _ArraySpec(shape=(2, 16, 4), storage=dace.dtypes.StorageType.CPU_Heap, subset="1, 0:10:8:2, 3", name="A"),
        _ArraySpec(shape=(4,), storage=dace.dtypes.StorageType.CPU_Heap, name="B"),
        name="copy_tiled_subset",
    )
    sdfg.validate()
    sdfg.expand_library_nodes()
    exe = _compile_no_copynd(sdfg)
    A = np.arange(128, dtype=np.float64).reshape(2, 16, 4).copy()
    B = np.zeros(4, dtype=np.float64)
    exe(A=A, B=B)
    np.testing.assert_array_equal(B, np.concatenate([A[1, 0:2, 3], A[1, 8:10, 3]]))


def test_copy_symbolic_shapes_that_cannot_be_compared_are_not_refused():
    """``ceiling(N/2)`` vs ``floor(N/2)`` is "cannot tell", not "different" -- expansion must proceed."""
    n = dace.symbol("N_sym_cmp")
    sdfg = dace.SDFG("copy_symbolic_shape_cmp")
    sdfg.add_array("A", [n], dace.float64)
    sdfg.add_array("B", [n], dace.float64)
    state = sdfg.add_state("main")
    libnode = CopyLibraryNode(name="cp")
    state.add_edge(
        state.add_access("A"),
        None,
        libnode,
        CopyLibraryNode.INPUT_CONNECTOR_NAME,
        dace.memlet.Memlet("A[0:int_ceil(N_sym_cmp, 2)]"),
    )
    state.add_edge(
        libnode,
        CopyLibraryNode.OUTPUT_CONNECTOR_NAME,
        state.add_access("B"),
        None,
        dace.memlet.Memlet("B[0:py_floor(N_sym_cmp, 2)]"),
    )
    sdfg.expand_library_nodes()
    assert libnode.implementation == "MappedTasklet"


def test_copy_zero_element_expands_to_an_empty_map():
    """A zero-element copy transfers nothing, so mismatched per-dim shapes are not grounds to refuse."""
    sdfg, _ = _make_copy_sdfg(
        _ArraySpec(shape=(20, 20), storage=dace.dtypes.StorageType.CPU_Heap, subset="2:17, 2:2", name="A"),
        _ArraySpec(shape=(20, 20), storage=dace.dtypes.StorageType.CPU_Heap, subset="2:18, 3:3", name="B"),
        name="copy_zero_size",
    )
    sdfg.expand_library_nodes()
    sdfg.validate()
    A = np.arange(400, dtype=np.float64).reshape(20, 20).copy()
    B = np.zeros((20, 20), dtype=np.float64)
    _compile_no_copynd(sdfg)(A=A, B=B)
    np.testing.assert_array_equal(B, np.zeros((20, 20)))


def test_copy_between_two_cpu_storages_is_a_memcpy():
    """CPU_ThreadLocal and CPU_Heap differ only in the allocator; a plain memcpy between them is correct."""
    sdfg, libnode = _make_copy_sdfg(
        _ArraySpec(shape=(16,), storage=dace.dtypes.StorageType.CPU_ThreadLocal, transient=True, name="A"),
        _ArraySpec(shape=(16,), storage=dace.dtypes.StorageType.CPU_Heap, transient=True, name="B"),
        implementation="MemcpyCPU",
        name="copy_threadlocal_to_heap",
    )
    sdfg.expand_library_nodes()
    assert "dace::CopyImpl<" in _generated_code(sdfg)


def test_copy_struct_member_name_is_a_valid_identifier():
    """A struct member name carries a '.', which cannot appear in the emitted C++ SDFG/function name."""
    sdfg = dace.SDFG("copy_struct_member_name")
    sdfg.add_datadesc("S", dace.data.Structure({"f": dace.data.Array(dace.float64, (16,))}, name="S"))
    sdfg.add_array("B", [16], dace.float64)
    state = sdfg.add_state("main")
    libnode = CopyLibraryNode(name="copy_S.f_to_B")
    state.add_edge(
        state.add_access("S.f"), None, libnode, CopyLibraryNode.INPUT_CONNECTOR_NAME, dace.memlet.Memlet("S.f[0:16]")
    )
    state.add_edge(
        libnode, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, state.add_access("B"), None, dace.memlet.Memlet("B[0:16]")
    )
    ctx = _make_expansion_sdfg(libnode, state, allow_cross_storage=True)
    assert "." not in ctx.sdfg.name
    assert "." not in ctx.state.label


def test_single_element_in_kernel_cross_boundary_is_a_tasklet():
    """cudaMemcpyAsync cannot be issued from device code, so an in-kernel single-element copy assigns."""
    sdfg = dace.SDFG("single_elt_in_kernel_cross")
    sdfg.add_array("H", [1], dace.float64, dace.dtypes.StorageType.CPU_Heap)
    sdfg.add_array("G", [4], dace.float64, dace.dtypes.StorageType.GPU_Global, transient=True)
    state = sdfg.add_state("s")
    me, mx = state.add_map("kernel", dict(i="0:1"), schedule=dace.dtypes.ScheduleType.GPU_Device)
    h = state.add_access("H")
    g = state.add_access("G")
    libnode = CopyLibraryNode(name="h_to_g")
    state.add_node(libnode)
    state.add_memlet_path(me, h, memlet=dace.Memlet())
    state.add_edge(h, None, libnode, CopyLibraryNode.INPUT_CONNECTOR_NAME, dace.Memlet("H[0]"))
    state.add_edge(libnode, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, g, None, dace.Memlet("G[0]"))
    state.add_memlet_path(g, mx, memlet=dace.Memlet("G[0]"))
    assert select_copy_implementation(libnode, state) == "Tasklet"


def test_host_scalar_endpoint_memcpy_takes_its_address():
    """A pointer connector bound to a scalar-defined variable must bind its ADDRESS, not its value."""
    sdfg = dace.SDFG("scalar_endpoint_memcpy")
    sdfg.add_scalar("s", dace.float32)
    sdfg.add_scalar("gs", dace.float32, dace.dtypes.StorageType.GPU_Global, transient=True)
    sdfg.add_array("out", [1], dace.float32, dace.dtypes.StorageType.GPU_Global, transient=True)
    state = sdfg.add_state("s0")
    state.add_nedge(state.add_read("s"), state.add_write("gs"), dace.Memlet("s"))
    state.add_nedge(state.add_read("gs"), state.add_write("out"), dace.Memlet("gs"))
    # Checks the connector binding of the legacy generator
    with dace.config.set_temporary("compiler", "cpu", "implementation", value="legacy"):
        code = _generated_code(sdfg)
    src = CopyLibraryNode.INPUT_CONNECTOR_NAME
    dst = CopyLibraryNode.OUTPUT_CONNECTOR_NAME
    assert f"MemcpyAsync({dst}, {src}" in code
    assert f"{src} = &s;" in code, code


def test_opaque_handle_endpoint_is_not_addressed():
    """The other half of the scalar-endpoint rule: an opaque handle (``MPI_Comm`` and friends) IS
    already the pointer its connector names, so it passes through by value instead of gaining an
    ``&`` -- ``&handle`` is one indirection too many and does not compile."""
    handle = dace.dtypes.opaque("MPI_Comm")
    sdfg = dace.SDFG("opaque_handle_endpoint")
    sdfg.add_scalar("h", handle, transient=True)
    sdfg.add_array("out", [1], dace.int32)
    state = sdfg.add_state("s0")
    tasklet = state.add_tasklet("use_handle", {"_h"}, {"_o"}, "take_handle(_h);\n_o = 0;", language=dace.Language.CPP)
    tasklet.in_connectors["_h"] = dace.dtypes.pointer(handle)
    state.add_edge(state.add_access("h"), None, tasklet, "_h", dace.memlet.Memlet("h"))
    state.add_edge(tasklet, "_o", state.add_write("out"), None, dace.memlet.Memlet("out[0]"))

    # Checks the connector binding of the legacy generator
    with dace.config.set_temporary("compiler", "cpu", "implementation", value="legacy"):
        code = _generated_code(sdfg)
    assert "_h = h;" in code, code
    assert "&h" not in code, code


def test_host_tasklet_writing_gpu_memory_gets_the_stream_in_scope():
    """``__dace_current_stream`` is declared for a host tasklet that only WRITES GPU memory."""
    sdfg = dace.SDFG("h2d_stream_scope")
    sdfg.add_array("A", [64], dace.float64)
    sdfg.add_array("gA", [64], dace.float64, dace.dtypes.StorageType.GPU_Global, transient=True)
    sdfg.add_array("B", [64], dace.float64, dace.dtypes.StorageType.GPU_Global, transient=True)
    state = sdfg.add_state("s0")
    state.add_nedge(state.add_read("A"), state.add_write("gA"), dace.Memlet("A[0:64]"))
    state.add_nedge(state.add_read("gA"), state.add_write("B"), dace.Memlet("gA[0:64]"))
    # Checks the connector binding of the legacy generator
    with (
        dace.config.set_temporary("compiler", "cuda", "max_concurrent_streams", value=-1),
        dace.config.set_temporary("compiler", "cpu", "implementation", value="legacy"),
    ):
        code = _generated_code(sdfg)
    stream_decl = code.find("__dace_current_stream = ")
    memcpy_call = code.find("MemcpyAsync(_cpy_out, _cpy_in")
    assert stream_decl != -1 and memcpy_call != -1, code
    assert stream_decl < memcpy_call


def test_in_kernel_copy_does_not_emit_a_grid_barrier():
    """A grid barrier releases only once EVERY thread reaches it. The copy expansion runs inside a
    single-thread component of a persistent kernel, so a barrier at its own state boundary is
    reached by one thread of one block and hangs the grid. Ordering comes from the enclosing
    state's barrier, which sits outside that guard."""
    N = dace.symbol("N_gbar", dtype=dace.int64)

    @dace.program(auto_optimize=False, device=dace.dtypes.DeviceType.GPU)
    def gbar_prog(A: dace.float64[N], B: dace.float64[N]):
        a = 10.2
        for t in range(1, 10):
            if t < N:
                A[:] = (A + B + a) / 2
                a += 1

    sdfg = gbar_prog.to_sdfg()
    sdfg.apply_gpu_transformations()
    # ``a`` is updated by a host-scheduled tasklet between kernel launches (an ordinary, correct
    # placement: ``OffloadToAccelerator`` no longer claims a scalar as device-written just because
    # an ordering edge follows a kernel, see 4301f15e6). GPUPersistentKernel does not promote
    # storage on its callers' behalf either; gpu_scalar_execution_context_test.py's own scalar
    # tester sets its accumulator's storage before applying the transform. Every thread here
    # recomputes the same ``a`` sequence redundantly, so Register (one copy per thread) is exact.
    sdfg.arrays["a"].storage = dace.StorageType.Register
    # The compute states, named rather than positional: the offloading places its transfers where
    # the control flow wants them, not only at the start and the sink, and a persistent kernel that
    # swallowed one would be a kernel doing its own host copy.
    # Everything between the start and the sink. GPUPersistentKernel launches its subgraph FROM a
    # block outside it, so the start block has to stay out: it is the only one with no predecessor
    # to launch from, and a subgraph holding it leaves the transform with no entry state at all.
    content_nodes = set(sdfg.nodes()) - {sdfg.start_block, sdfg.sink_nodes()[0]}
    transform = GPUPersistentKernel()
    transform.setup_match(SubgraphView(sdfg, content_nodes))
    transform.kernel_prefix = "stuff"
    transform.apply(sdfg)

    # Legacy CUDA target: ``GPU_Persistent`` (and with it the grid barrier this pins) is the
    # legacy generator's scope; the experimental one registers no dispatcher for that schedule.
    with dace.config.set_temporary("compiler", "cuda", "implementation", value="legacy"):
        cuda = _device_code(sdfg)
    marker = "DACE_DFI void copy_"
    assert marker in cuda, cuda
    start = cuda.index(marker)
    end = cuda.index("DACE_DFI", start + len(marker))
    assert "cooperative_groups::this_grid().sync();" not in cuda[start:end], cuda[start:end]
    # The kernel's own state machine still gets its barriers.
    assert "cooperative_groups::this_grid().sync();" in cuda[end:]


def test_a_multi_state_nested_sdfg_below_the_kernel_keeps_its_barriers():
    """A nested SDFG with several states below the kernel map is a state machine, and its states
    still need grid barriers between them -- the lone-state narrowing must not eat those."""
    inner = dace.SDFG("inner_states")
    inner.add_array("X", [32], dace.float64, storage=dace.dtypes.StorageType.GPU_Global)
    s1 = inner.add_state("one", is_start_block=True)
    s2 = inner.add_state("two")
    inner.add_edge(s1, s2, dace.InterstateEdge())
    t1 = s1.add_tasklet("w1", {}, {"o"}, "o = 1.0")
    s1.add_edge(t1, "o", s1.add_write("X"), None, dace.Memlet("X[0]"))
    t2 = s2.add_tasklet("w2", {}, {"o"}, "o = 2.0")
    s2.add_edge(t2, "o", s2.add_write("X"), None, dace.Memlet("X[1]"))

    sdfg = dace.SDFG("persistent_nested_state_machine")
    sdfg.add_array("X", [32], dace.float64, storage=dace.dtypes.StorageType.GPU_Global)
    state = sdfg.add_state("launch")
    entry, exit_ = state.add_map(
        "kernel_launch_map", dict(ignore="0"), schedule=dace.dtypes.ScheduleType.GPU_Persistent
    )
    nsdfg = state.add_nested_sdfg(inner, [], ["X"])
    state.add_nedge(entry, nsdfg, dace.Memlet())
    state.add_edge_pair(
        exit_,
        nsdfg,
        state.add_write("X"),
        internal_connector="X",
        internal_memlet=dace.Memlet.from_array("X", sdfg.arrays["X"]),
    )
    sdfg.validate()

    with dace.config.set_temporary("compiler", "cuda", "implementation", value="legacy"):
        cuda = _device_code(sdfg)
    # One barrier per inner state: the transition between them is a sync point.
    assert cuda.count("cooperative_groups::this_grid().sync();") >= 2, cuda


def test_shared_to_global_uses_the_block_collective_helper():
    """Inside a kernel, a 1-D Shared -> Global copy splits across the thread block instead of
    every thread copying the whole region (which races on shared memory written by other threads)."""
    sdfg = dace.SDFG("shared_to_global_collective")
    sdfg.add_array("G", [32], dace.float64, dace.dtypes.StorageType.GPU_Global)
    sdfg.add_array("S", [32], dace.float64, dace.dtypes.StorageType.GPU_Shared, transient=True)
    state = sdfg.add_state("s")
    me, mx = state.add_map("kernel", dict(i="0:1"), schedule=dace.dtypes.ScheduleType.GPU_Device)
    s_acc = state.add_access("S")
    g_acc = state.add_access("G")
    libnode = CopyLibraryNode(name="s_to_g")
    state.add_node(libnode)
    state.add_memlet_path(me, s_acc, memlet=dace.Memlet())
    state.add_edge(s_acc, None, libnode, CopyLibraryNode.INPUT_CONNECTOR_NAME, dace.Memlet("S[0:32]"))
    state.add_edge(libnode, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, g_acc, None, dace.Memlet("G[0:32]"))
    state.add_memlet_path(g_acc, mx, memlet=dace.Memlet("G[0:32]"))
    libnode.implementation = "SharedMemoryCollective"
    sdfg.expand_library_nodes()
    bodies = [n.code.as_string for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.Tasklet)]
    assert any("dace::BlockCollective3D<" in b and ">::Store(" in b for b in bodies), bodies


def test_symbolic_extent_expansions_keep_their_ranges_symbolic():
    """A copy / fill whose extent is a symbolic POWER must expand.

    ``sym2cpp(R ** K)`` is ``dace::math::ipow(R, K)``; rendering an extent through it and handing the
    text back to the range parser splits the qualified name on ':' and raises
    ``SyntaxError: Invalid range``. Both expansions must therefore build their map ranges and memlet
    subsets from the symbolic expression, never from a rendered string. Reproduces the npbench
    ``stockham_fft`` expansion failure.
    """
    R, K = dace.symbol("R"), dace.symbol("K")
    extent = R**K

    sdfg = dace.SDFG("symbolic_extent_copy")
    sdfg.add_symbol(R)
    sdfg.add_symbol(K)
    sdfg.add_array("src", [extent], dace.float64)
    sdfg.add_array("dst", [extent], dace.float64)
    state = sdfg.add_state("main")
    libnode = CopyLibraryNode("cpy")
    libnode.implementation = "MappedTasklet"
    state.add_node(libnode)
    state.add_edge(
        state.add_access("src"), None, libnode, CopyLibraryNode.INPUT_CONNECTOR_NAME, dace.Memlet(f"src[0:{extent}]")
    )
    state.add_edge(
        libnode, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, state.add_access("dst"), None, dace.Memlet(f"dst[0:{extent}]")
    )
    sdfg.expand_library_nodes()
    sdfg.validate()

    fill_sdfg = dace.SDFG("symbolic_extent_fill")
    fill_sdfg.add_symbol(R)
    fill_sdfg.add_symbol(K)
    fill_sdfg.add_array("out", [extent], dace.float64)
    fill_state = fill_sdfg.add_state("main")
    fill = FillLibraryNode("zero")
    fill.implementation = "pure"
    fill_state.add_node(fill)
    fill_state.add_edge(
        fill, FillLibraryNode.OUTPUT_CONNECTOR_NAME, fill_state.add_access("out"), None, dace.Memlet(f"out[0:{extent}]")
    )
    fill_sdfg.expand_library_nodes()
    fill_sdfg.validate()

    for expanded in (sdfg, fill_sdfg):
        entries = [n for n, _ in expanded.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry)]
        assert entries, f"{expanded.name}: no map emitted"
        for entry in entries:
            for _, end, _ in entry.map.range:
                # The extent survives as a symbolic expression over R and K (possibly wrapped in a
                # ceiling by the element count), not as a C++ rendering of it.
                assert "::" not in str(end), f"{expanded.name}: C++ spelling leaked into a map range: {end}"
                assert {str(s) for s in symbolic.pystr_to_symbolic(str(end)).free_symbols} == {"R", "K"}, (
                    f"{expanded.name}: extent lost its symbols: {end}"
                )
        for st in expanded.states():
            for e in st.edges():
                if e.data is not None and not e.data.is_empty() and e.data.subset is not None:
                    assert "::" not in str(e.data.subset), (
                        f"{expanded.name}: C++ spelling leaked into a memlet subset: {e.data.subset}"
                    )


def _make_in_kernel_copy_sdfg(
    src_storage: dace.dtypes.StorageType,
    dst_storage: dace.dtypes.StorageType,
    src_dtype: dace.typeclass = dace.float64,
    dst_dtype: dace.typeclass = dace.float64,
) -> tuple[dace.SDFG, CopyLibraryNode]:
    """A multi-element ``CopyLibraryNode`` sitting inside a ``GPU_Device`` map."""
    sdfg = dace.SDFG("in_kernel_copy")
    sdfg.add_array("src", [4, 8], src_dtype, storage=src_storage)
    sdfg.add_array("dst", [4, 8], dst_dtype, storage=dst_storage)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("kern", dict(i="0:4"), schedule=dace.dtypes.ScheduleType.GPU_Device)
    libnode = CopyLibraryNode(name="cp")
    state.add_memlet_path(
        state.add_read("src"),
        entry,
        libnode,
        dst_conn=CopyLibraryNode.INPUT_CONNECTOR_NAME,
        memlet=dace.memlet.Memlet("src[0:4, 0:8]"),
    )
    state.add_memlet_path(
        libnode,
        exit_,
        state.add_write("dst"),
        src_conn=CopyLibraryNode.OUTPUT_CONNECTOR_NAME,
        memlet=dace.memlet.Memlet("dst[0:4, 0:8]"),
    )
    return sdfg, libnode


def test_in_kernel_cross_boundary_copy_is_refused_by_selection():
    """Device code can neither address host memory nor issue a Memcpy, so no implementation fits.

    Auto used to answer ``MappedTasklet`` for every in-kernel multi-element copy, boundary
    unchecked; the expansion then rejected it and pointed at ``MemcpyCUDA1D``, which device code
    cannot issue either. The refusal belongs where the choice is made, and it has to name the
    kernel, because moving the copy out of it is the fix.
    """
    sdfg, libnode = _make_in_kernel_copy_sdfg(dace.dtypes.StorageType.CPU_Heap, dace.dtypes.StorageType.GPU_Global)
    state = sdfg.start_state
    with pytest.raises(ValueError, match="inside a kernel"):
        select_copy_implementation(libnode, state)


def test_in_kernel_device_to_device_copy_still_maps():
    """The refusal is only for the boundary -- an in-kernel device copy maps, across the block's lanes."""
    sdfg, libnode = _make_in_kernel_copy_sdfg(dace.dtypes.StorageType.GPU_Global, dace.dtypes.StorageType.GPU_Global)
    assert select_copy_implementation(libnode, sdfg.start_state) == "CUDA (block)"


def test_a_host_level_cross_boundary_copy_never_falls_back_to_a_mapped_tasklet():
    """``Register`` is outside the storage set the CUDA branch tested, so it reached the fallback.

    At host level a ``Register`` endpoint IS host memory, so the copy crosses the boundary and has
    to be a ``cudaMemcpy`` -- a mapped tasklet cannot dereference the device side, and answering
    with one only moves the failure into the expansion.
    """
    sdfg, libnode = _make_copy_sdfg(
        _ArraySpec(shape=(4, 8), storage=dace.dtypes.StorageType.Register, transient=True),
        _ArraySpec(shape=(4, 8), storage=dace.dtypes.StorageType.GPU_Global, transient=True),
    )
    assert select_copy_implementation(libnode, sdfg.start_state) == "MemcpyCUDA1D"


def _shared_stage_sdfg(g_shape, tile, offset, *, s_shape=None, o_shape=None, dtype=dace.float64, sync=True):
    """Kernel staging ``G[offset : offset+tile]`` through a ``GPU_Shared`` transient into ``O``.

    Both hops are ``CopyLibraryNode``s, so one SDFG exercises the Global -> Shared and the
    Shared -> Global directions of the collective. The GPU arrays are transients fed from host
    arrays, so a running test needs a GPU but not cupy.

    :param g_shape: source array shape.
    :param tile: per-dim copy extents.
    :param offset: per-dim start of the source region (the edge-tile case uses a non-zero one).
    :param s_shape: shared transient shape; defaults to ``tile`` (a larger one gives it a padded stride).
    :param o_shape: output shape; defaults to ``tile`` (a larger one leaves sentinel cells to check).
    :param sync: the libnodes' ``sync`` property.
    :returns: ``(sdfg, load_node, store_node)``.
    """
    s_shape = list(s_shape or tile)
    o_shape = list(o_shape or tile)
    gpu, shared = dace.dtypes.StorageType.GPU_Global, dace.dtypes.StorageType.GPU_Shared
    sdfg = dace.SDFG(f"shared_stage_{len(tile)}d_{'x'.join(str(t) for t in tile)}")
    sdfg.add_array("G_h", g_shape, dtype)
    sdfg.add_array("O_h", o_shape, dtype)
    sdfg.add_array("G", g_shape, dtype, gpu, transient=True)
    sdfg.add_array("O", o_shape, dtype, gpu, transient=True)
    sdfg.add_array("S", s_shape, dtype, shared, transient=True)
    g_full = ", ".join(f"0:{s}" for s in g_shape)
    o_full = ", ".join(f"0:{s}" for s in o_shape)

    # The sentinel travels to the device too, so an overrun by the store side is visible on the way back.
    h2d = sdfg.add_state("h2d", is_start_block=True)
    h2d.add_nedge(h2d.add_access("G_h"), h2d.add_access("G"), dace.Memlet(data="G", subset=g_full, other_subset=g_full))
    h2d.add_nedge(h2d.add_access("O_h"), h2d.add_access("O"), dace.Memlet(data="O", subset=o_full, other_subset=o_full))
    state = sdfg.add_state_after(h2d, "main")
    d2h = sdfg.add_state_after(state, "d2h")
    d2h.add_nedge(
        d2h.add_access("O"), d2h.add_access("O_h"), dace.Memlet(data="O_h", subset=o_full, other_subset=o_full)
    )

    # A one-iteration GPU_Device map guards its body down to thread 0, which would run the
    # block collective single-threaded. Range = block size is the shape a kernel really has.
    me, mx = state.add_map("kernel", dict(_k="0:128"), schedule=dace.dtypes.ScheduleType.GPU_Device)
    me.map.gpu_block_size = [128, 1, 1]
    g_acc, s_acc, o_acc = state.add_access("G"), state.add_access("S"), state.add_access("O")
    g_sub = ", ".join(f"{o}:{o + t}" for o, t in zip(offset, tile))
    t_sub = ", ".join(f"0:{t}" for t in tile)

    load = CopyLibraryNode(name="load", sync=sync)
    store = CopyLibraryNode(name="store", sync=sync)
    state.add_node(load)
    state.add_node(store)
    state.add_memlet_path(
        g_acc, me, load, dst_conn=CopyLibraryNode.INPUT_CONNECTOR_NAME, memlet=dace.Memlet(f"G[{g_sub}]")
    )
    state.add_edge(load, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, s_acc, None, dace.Memlet(f"S[{t_sub}]"))
    state.add_edge(s_acc, None, store, CopyLibraryNode.INPUT_CONNECTOR_NAME, dace.Memlet(f"S[{t_sub}]"))
    state.add_memlet_path(
        store, mx, o_acc, src_conn=CopyLibraryNode.OUTPUT_CONNECTOR_NAME, memlet=dace.Memlet(f"O[{t_sub}]")
    )
    return sdfg, load, store


def _collective_bodies(sdfg: dace.SDFG):
    """CPP tasklet bodies produced by expanding ``sdfg``'s copy libnodes."""
    sdfg.expand_library_nodes()
    return [n.code.as_string for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.Tasklet)]


@pytest.mark.parametrize("tile,offset", [([32, 32], [0, 0]), ([37, 53], [3, 5]), ([8, 256], [1, 0])])
def test_shared_collective_2d_uses_block_collective(tile, offset):
    """A 2-D staging load lowers to ``dace::BlockCollective3D``, never to the per-thread ``dace::CopyND``."""
    sdfg, _, _ = _shared_stage_sdfg([64, 320], tile, offset)
    bodies = _collective_bodies(sdfg)
    assert sum("dace::BlockCollective3D<" in b for b in bodies) == 2, bodies
    assert not any("CopyND" in b for b in bodies), bodies


def test_shared_collective_3d_uses_block_collective():
    """Same for a 3-D region: rank 3 is the collective's ceiling, not its fallback."""
    sdfg, _, _ = _shared_stage_sdfg([16, 24, 40], [8, 16, 32], [2, 3, 4])
    bodies = _collective_bodies(sdfg)
    assert sum("dace::BlockCollective3D<" in b for b in bodies) == 2, bodies
    assert not any("CopyND" in b for b in bodies), bodies


def test_shared_collective_sync_property_controls_the_barrier():
    """``sync=False`` passes ASYNC=true, so a chain of staged copies can share one barrier."""
    on, _, _ = _shared_stage_sdfg([64, 64], [32, 32], [0, 0], sync=True)
    off, _, _ = _shared_stage_sdfg([64, 64], [32, 32], [0, 0], sync=False)
    on_bodies = [b for b in _collective_bodies(on) if "BlockCollective3D" in b]
    off_bodies = [b for b in _collective_bodies(off) if "BlockCollective3D" in b]
    assert on_bodies and all(b.split(">::")[0].endswith("false") for b in on_bodies), on_bodies
    assert off_bodies and all(b.split(">::")[0].endswith("true") for b in off_bodies), off_bodies


def test_shared_collective_rank4_loops_over_rank3_collectives():
    """Rank 4 after collapsing is a loop over its outermost axis of asynchronous rank-3 collectives,
    with the node's one barrier after the loop."""
    sdfg, _, _ = _shared_stage_sdfg([8, 8, 8, 8], [4, 4, 4, 4], [1, 1, 1, 1])
    bodies = [b for b in _collective_bodies(sdfg) if "BlockCollective3D" in b]
    assert len(bodies) == 2, bodies
    for body in bodies:
        assert body.startswith("for (int64_t __cpy_o0 = 0; __cpy_o0 < 4; ++__cpy_o0)"), body
        assert (", true>::Load(" in body or ", true>::Store(" in body) and body.rstrip().endswith("__syncthreads();"), (
            body
        )


def test_shared_collective_names_the_direction_of_each_copy():
    """A staging load is ``Load`` and a write-back ``Store``: the runtime vectorizes on the global side only."""
    sdfg, _, _ = _shared_stage_sdfg([64, 320], [37, 53], [3, 5], dtype=dace.float16)
    bodies = [b for b in _collective_bodies(sdfg) if "BlockCollective3D" in b]
    assert sorted(b.split(">::")[1].split("(")[0] for b in bodies) == ["Load", "Store"], bodies


def test_shared_collective_refuses_reshape():
    """A rank-mismatched (reshape) copy has no one-to-one index mapping; refuse rather than guess."""
    sdfg = dace.SDFG("shared_reshape")
    sdfg.add_array("G", [4, 5], dace.float64, dace.dtypes.StorageType.GPU_Global)
    sdfg.add_array("S", [20], dace.float64, dace.dtypes.StorageType.GPU_Shared, transient=True)
    sdfg.add_array("O", [20], dace.float64, dace.dtypes.StorageType.GPU_Global)
    state = sdfg.add_state("main")
    me, mx = state.add_map("kernel", dict(_k="0:1"), schedule=dace.dtypes.ScheduleType.GPU_Device)
    # A padded source stride keeps the 2-D side from collapsing to rank 1.
    sdfg.arrays["G"].strides = [8, 1]
    sdfg.arrays["G"].total_size = 32
    load = CopyLibraryNode(name="load")
    state.add_node(load)
    state.add_memlet_path(
        state.add_access("G"),
        me,
        load,
        dst_conn=CopyLibraryNode.INPUT_CONNECTOR_NAME,
        memlet=dace.Memlet("G[0:4, 0:5]"),
    )
    s_acc = state.add_access("S")
    state.add_edge(load, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, s_acc, None, dace.Memlet("S[0:20]"))
    state.add_memlet_path(s_acc, mx, state.add_access("O"), memlet=dace.Memlet("O[0:20]"))
    with pytest.raises(Exception, match="rank-mismatched"):
        sdfg.expand_library_nodes()


def test_shared_collective_refuses_dtype_conversion():
    """The collective moves bytes; a converting copy belongs to Cast."""
    sdfg, load, _ = _shared_stage_sdfg([64, 64], [32, 32], [0, 0])
    sdfg.arrays["S"].dtype = dace.float32
    load.implementation = "SharedMemoryCollective"
    with pytest.raises(Exception, match="must match for implementation 'SharedMemoryCollective'"):
        sdfg.expand_library_nodes()


@pytest.mark.gpu
@pytest.mark.parametrize(
    "g_shape,tile,offset",
    [
        ([320], [96], [7]),
        ([64, 320], [32, 32], [0, 0]),
        ([64, 320], [37, 53], [3, 5]),
        ([64, 320], [8, 256], [1, 0]),
        ([16, 24, 40], [8, 16, 32], [2, 3, 4]),
    ],
)
def test_shared_collective_moves_exactly_the_right_elements(g_shape, tile, offset):
    """The staged region matches the source slice exactly, and nothing outside the tile is written.

    ``O`` is one element wider than the tile in every dimension and pre-filled with a sentinel, so a
    collective that overruns a partial (edge) tile shows up as a clobbered sentinel rather than as a
    value that happens to be right.
    """
    o_shape = [t + 1 for t in tile]
    sdfg, _, _ = _shared_stage_sdfg(g_shape, tile, offset, o_shape=o_shape)
    g = np.arange(int(np.prod(g_shape)), dtype=np.float64).reshape(g_shape) + 0.5
    o = np.full(o_shape, -7.0, dtype=np.float64)
    sdfg(G_h=g, O_h=o)

    expected = g[tuple(slice(s, s + t) for s, t in zip(offset, tile))]
    tile_view = o[tuple(slice(0, t) for t in tile)]
    assert np.array_equal(tile_view, expected), (tile_view, expected)
    # Every cell outside the tile must still hold the sentinel.
    mask = np.ones(o_shape, dtype=bool)
    mask[tuple(slice(0, t) for t in tile)] = False
    assert np.all(o[mask] == -7.0)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [dace.float16, dace.float32, dace.float64])
@pytest.mark.parametrize(
    "g_shape,tile,offset",
    [
        ([64, 320], [32, 64], [3, 16]),
        ([64, 320], [37, 53], [3, 5]),
        ([64, 320], [8, 256], [1, 0]),
        ([64, 320], [3, 6], [1, 2]),
        ([600, 8], [590, 8], [7, 0]),
        ([16, 24, 40], [8, 16, 3], [2, 3, 1]),
        ([6, 8, 8, 40], [3, 4, 4, 29], [1, 2, 1, 3]),
    ],
)
def test_shared_collective_vectors_elements_and_rank4_move_exactly_the_right_elements(g_shape, tile, offset, dtype):
    """Rows of whole 16-byte vectors, rows off a vector boundary or of odd length, fewer and more items than the
    block has lanes, and the rank-4 loop nest stage exactly the source slice and write nothing outside the tile."""
    o_shape = [t + 1 for t in tile]
    sdfg, _, _ = _shared_stage_sdfg(g_shape, tile, offset, o_shape=o_shape, dtype=dtype)
    sdfg.name = f"{sdfg.name}_{dtype.to_string()}_{'x'.join(map(str, tile))}"
    npdtype = dtype.as_numpy_dtype()
    g = (np.arange(int(np.prod(g_shape))) % 2003).astype(npdtype).reshape(g_shape)
    o = np.full(o_shape, -7, dtype=npdtype)
    sdfg(G_h=g, O_h=o)

    expected = g[tuple(slice(s, s + t) for s, t in zip(offset, tile))]
    assert np.array_equal(o[tuple(slice(0, t) for t in tile)], expected)
    mask = np.ones(o_shape, dtype=bool)
    mask[tuple(slice(0, t) for t in tile)] = False
    assert np.all(o[mask] == -7)


@pytest.mark.gpu
def test_shared_collective_row_offsets_past_int32():
    """Rows more than 2**31 elements apart (a tile of a 144-level x 16M-column field): the collectives' strides and
    offsets are 64-bit, so the second row is read from where it is, not from a wrapped-around address."""
    row = 2**31 + 64
    sdfg, _, _ = _shared_stage_sdfg([2, row], [2, 64], [0, 0], dtype=dace.uint8)
    sdfg.name = "shared_stage_past_int32"
    g = np.zeros((2, row), dtype=np.uint8)
    g[:, :64] = np.arange(128, dtype=np.uint8).reshape(2, 64)
    o = np.zeros((2, 64), dtype=np.uint8)
    sdfg(G_h=g, O_h=o)
    assert np.array_equal(o, g[:, :64])


@pytest.mark.gpu
def test_shared_collective_honors_a_padded_shared_stride():
    """A shared destination wider than the tile (the bank-conflict padding a staging pass may want:
    measured 32287 vs 3412 GB/s on a 64x64 fp64 column read) still lands in the right cells."""
    tile = [32, 32]
    sdfg, _, _ = _shared_stage_sdfg([64, 320], tile, [1, 3], s_shape=[32, 33], o_shape=[33, 33])
    g = np.arange(64 * 320, dtype=np.float64).reshape(64, 320) + 0.5
    o = np.full((33, 33), -7.0, dtype=np.float64)
    sdfg(G_h=g, O_h=o)
    assert np.array_equal(o[0:32, 0:32], g[1:33, 3:35])
    assert np.all(o[32, :] == -7.0) and np.all(o[:, 32] == -7.0)


def _tb_sibling_stage_sdfg(tile, tb_range):
    """Staging kernel in its real shape: collective load, ``GPU_ThreadBlock`` compute, collective store.

    The libnodes are SIBLINGS of the thread-block map, which is the case ``devicelevel_block_size``
    cannot see -- it walks up the scope chain and finds only the device map.
    """
    gpu, shared = dace.dtypes.StorageType.GPU_Global, dace.dtypes.StorageType.GPU_Shared
    sdfg = dace.SDFG("tb_sibling_stage")
    sdfg.add_array("G_h", [64, 320], dace.float64)
    sdfg.add_array("O_h", tile, dace.float64)
    sdfg.add_array("G", [64, 320], dace.float64, gpu, transient=True)
    sdfg.add_array("O", tile, dace.float64, gpu, transient=True)
    sdfg.add_array("S", tile, dace.float64, shared, transient=True)
    sdfg.add_array("S2", tile, dace.float64, shared, transient=True)
    g_full, t_sub = "0:64, 0:320", ", ".join(f"0:{t}" for t in tile)

    h2d = sdfg.add_state("h2d", is_start_block=True)
    h2d.add_nedge(h2d.add_access("G_h"), h2d.add_access("G"), dace.Memlet(data="G", subset=g_full, other_subset=g_full))
    st = sdfg.add_state_after(h2d, "main")
    d2h = sdfg.add_state_after(st, "d2h")
    d2h.add_nedge(d2h.add_access("O"), d2h.add_access("O_h"), dace.Memlet(data="O_h", subset=t_sub, other_subset=t_sub))

    me, mx = st.add_map("blocks", dict(bi="0:1"), schedule=dace.dtypes.ScheduleType.GPU_Device)
    g, s, s2, o = st.add_access("G"), st.add_access("S"), st.add_access("S2"), st.add_access("O")
    load, store = CopyLibraryNode(name="load"), CopyLibraryNode(name="store")
    st.add_node(load)
    st.add_node(store)
    st.add_memlet_path(
        g,
        me,
        load,
        dst_conn=CopyLibraryNode.INPUT_CONNECTOR_NAME,
        memlet=dace.Memlet(f"G[1:{1 + tile[0]}, 3:{3 + tile[1]}]"),
    )
    st.add_edge(load, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, s, None, dace.Memlet(f"S[{t_sub}]"))
    tme, tmx = st.add_map("threads", tb_range, schedule=dace.dtypes.ScheduleType.GPU_ThreadBlock)
    tl = st.add_tasklet("scale", {"i_"}, {"o_"}, "o_ = i_ * 2.0")
    params = list(tb_range.keys())
    st.add_memlet_path(s, tme, tl, dst_conn="i_", memlet=dace.Memlet(f"S[{', '.join(params)}]"))
    st.add_memlet_path(tl, tmx, s2, src_conn="o_", memlet=dace.Memlet(f"S2[{', '.join(params)}]"))
    st.add_edge(s2, None, store, CopyLibraryNode.INPUT_CONNECTOR_NAME, dace.Memlet(f"S2[{t_sub}]"))
    st.add_memlet_path(store, mx, o, src_conn=CopyLibraryNode.OUTPUT_CONNECTOR_NAME, memlet=dace.Memlet(f"O[{t_sub}]"))
    return sdfg


def test_shared_collective_block_dims_come_from_sibling_thread_block_maps():
    """The collective is sized from the kernel's thread-block map, not ``default_block_size``.

    A libnode next to the thread-block map is outside it, so the scope walk reports the config
    default (128,1,1) while codegen launches 32x8; ``GetLinearTID<128,1,1>`` would then hand 224 of
    the 256 threads a duplicate id and leave most rows of the tile unwritten.
    """
    sdfg = _tb_sibling_stage_sdfg([8, 32], dict(ti="0:8", tj="0:32"))
    bodies = [b for b in _collective_bodies(sdfg) if "BlockCollective3D" in b]
    assert len(bodies) == 2, bodies
    # Reversed map extents, as codegen orders them: tj is threadIdx.x.
    assert all("dace::BlockCollective3D<double, 32, 8, 1," in b for b in bodies), bodies


def test_shared_collective_refuses_conflicting_thread_block_sizes():
    """Codegen launches the over-approximated maximum of differing thread-block maps; refuse rather
    than guess a geometry the linear thread id would be built from."""
    sdfg = _tb_sibling_stage_sdfg([8, 32], dict(ti="0:8", tj="0:32"))
    state = sdfg.state(1)
    tb = next(
        n
        for n in state.nodes()
        if isinstance(n, dace.nodes.MapEntry) and n.schedule == dace.dtypes.ScheduleType.GPU_ThreadBlock
    )
    scope = state.entry_node(tb)
    scope.map.gpu_block_size = [64, 1, 1]
    with pytest.raises(Exception, match="single thread-block size"):
        sdfg.expand_library_nodes()


@pytest.mark.gpu
def test_shared_collective_in_a_thread_block_kernel_moves_the_whole_tile():
    """End to end in the staging shape: every element of the tile makes the round trip."""
    sdfg = _tb_sibling_stage_sdfg([8, 32], dict(ti="0:8", tj="0:32"))
    g = np.arange(64 * 320, dtype=np.float64).reshape(64, 320) + 0.5
    o = np.full((8, 32), -7.0, dtype=np.float64)
    sdfg(G_h=g, O_h=o)
    assert np.array_equal(o, g[1:9, 3:35] * 2.0)


def _kernel_collective_body(src: _ArraySpec, dst: _ArraySpec, name: str) -> str:
    """Emitted tasklet body for a ``SharedMemoryCollective`` copy placed inside a ``GPU_Device`` map."""
    sdfg = dace.SDFG(name)
    for arr_name, spec in (("A", src), ("B", dst)):
        sdfg.add_array(
            arr_name,
            spec.shape,
            dace.float64,
            storage=spec.storage,
            transient=True,
            strides=[dace.symbolic.pystr_to_symbolic(s) for s in spec.strides],
            total_size=spec.total_size,
        )
    state = sdfg.add_state("main")
    me, mx = state.add_map("kernel", dict(_k="0:1"), schedule=dace.dtypes.ScheduleType.GPU_Device)
    libnode = CopyLibraryNode(name="cp")
    libnode.implementation = "SharedMemoryCollective"
    state.add_node(libnode)
    sub = ", ".join(f"0:{s}" for s in src.shape)
    state.add_memlet_path(
        state.add_access("A"),
        me,
        libnode,
        dst_conn=CopyLibraryNode.INPUT_CONNECTOR_NAME,
        memlet=dace.Memlet(f"A[{sub}]"),
    )
    b_acc = state.add_access("B")
    state.add_edge(libnode, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, b_acc, None, dace.Memlet(f"B[{sub}]"))
    state.add_memlet_path(b_acc, mx, memlet=dace.Memlet())
    sdfg.expand_library_nodes()
    return next(
        n.code.as_string
        for n, _ in sdfg.all_nodes_recursive()
        if isinstance(n, dace.nodes.Tasklet) and "BlockCollective3D" in n.code.as_string
    )


def test_shared_collective_lane_axis_follows_the_global_side_both_directions():
    """Lanes walk the stride-1 axis of whichever operand is GPU_Global, on loads AND on stores.

    Shared memory is banked rather than line-based, so coalescing is decided entirely by the global
    end: a load must read contiguously, a store must WRITE contiguously. Choosing the axis from the
    source position instead of from the global operand costs a measured 6.3x (64x64 fp64) to 8.1x
    (64x64 fp32) on a transposed store on MI300A.

    The emitted signature is ``Load(src, sz, sy, sx, dst, dz, dy, dx, zlen, ylen, xlen)``, so the
    global side's ``x`` stride being 1 is the property under test.
    """
    gpu, shared = dace.dtypes.StorageType.GPU_Global, dace.dtypes.StorageType.GPU_Shared
    # Global is column-major, shared is row-major, so the two disagree about which axis is fastest.
    global_f = dict(shape=[32, 32], strides=[1, 64], total_size=64 * 32)
    shared_c = dict(shape=[32, 32], strides=[32, 1], total_size=32 * 32)

    load = _kernel_collective_body(
        _ArraySpec(storage=gpu, **global_f), _ArraySpec(storage=shared, **shared_c), "lane_axis_load"
    )
    # src is the global side: its x stride (4th argument) must be 1.
    assert "Load(_cpy_in, 0, 64, 1, _cpy_out, 0, 1, 32, 1, 32, 32)" in load, load

    store = _kernel_collective_body(
        _ArraySpec(storage=shared, **shared_c), _ArraySpec(storage=gpu, **global_f), "lane_axis_store"
    )
    # dst is the global side now: its x stride (8th argument) must be 1, and the shared side follows.
    assert "Store(_cpy_in, 0, 1, 32, _cpy_out, 0, 64, 1, 1, 32, 32)" in store, store


_TMA_STORAGE_PAIRS = [
    (dace.StorageType.GPU_Global, dace.StorageType.GPU_Shared),
    (dace.StorageType.GPU_Shared, dace.StorageType.GPU_Global),
]


@pytest.mark.parametrize(
    "src_storage,dst_storage",
    [(s, d) for s in _SINGLE_ELT_STORAGES for d in _SINGLE_ELT_STORAGES if (s, d) not in _TMA_STORAGE_PAIRS],
)
def test_memory_engine_copy_rejects_no_shared(src_storage, dst_storage):
    """`MemoryEngineBulk` expansion accepts only cases `GPU_Global`->`GPU_Shared` or `GPU_Shared`->`GPU_Global`."""
    sdfg, _ = _make_copy_sdfg(
        _ArraySpec(shape=[32], storage=src_storage, transient=src_storage == dace.StorageType.GPU_Shared, name="In"),
        _ArraySpec(shape=[32], storage=dst_storage, transient=dst_storage == dace.StorageType.GPU_Shared, name="Out"),
        implementation="MemoryEngineBulk",
        name="tma_bad",
        libnode_name="tma_bad_node",
    )
    with pytest.raises(ValueError, match="GPU_Global <-> GPU_Shared"):
        sdfg.expand_library_nodes()


@pytest.mark.parametrize("src_storage,dst_storage", _TMA_STORAGE_PAIRS, ids=["global_to_shared", "shared_to_global"])
def test_memory_engine_copy_rejects_outside_kernel(src_storage, dst_storage):
    """A `MemoryEngineBulk` copy needs an enclosing `GPU_Device` map."""
    sdfg, _ = _make_copy_sdfg(
        _ArraySpec(shape=[32], storage=src_storage, transient=src_storage == dace.StorageType.GPU_Shared, name="In"),
        _ArraySpec(shape=[32], storage=dst_storage, transient=dst_storage == dace.StorageType.GPU_Shared, name="Out"),
        implementation="MemoryEngineBulk",
        name="tma_no_kernel",
        libnode_name="tma_no_kernel_node",
    )
    with pytest.raises(ValueError, match="GPU_Device"):
        sdfg.expand_library_nodes()


def test_memory_engine_copy_rejects_inside_tblock_map():
    """A `MemoryEngineBulk` copy nested in a `GPU_ThreadBlock` map raises at expansion."""
    sdfg = dace.SDFG("tma_in_tblock")
    sdfg.add_array("A", [256], dace.float64, dace.StorageType.GPU_Global)
    sdfg.add_array("B", [256], dace.float64, dace.StorageType.GPU_Global)
    sdfg.add_array("shmem", [32], dace.float64, dace.StorageType.GPU_Shared, transient=True)

    state = sdfg.add_state("main")
    a = state.add_access("A")
    shm = state.add_access("shmem")

    ome, omx = state.add_map("device_map", {"bi": "0:256:32"}, schedule=dace.ScheduleType.GPU_Device)
    # ThreadBlock map is an invalid parent for a collective copy.
    ime, imx = state.add_map("tblock_map", {"ti": "0:32"}, schedule=dace.ScheduleType.GPU_ThreadBlock)

    libnode = CopyLibraryNode(name="tma_bad")
    libnode.implementation = "MemoryEngineBulk"

    state.add_memlet_path(
        a, ome, ime, libnode, dst_conn=CopyLibraryNode.INPUT_CONNECTOR_NAME, memlet=dace.Memlet("A[bi:bi+32]")
    )
    state.add_memlet_path(
        libnode, imx, omx, shm, src_conn=CopyLibraryNode.OUTPUT_CONNECTOR_NAME, memlet=dace.Memlet("shmem[0:32]")
    )

    with pytest.raises(ValueError, match="GPU_ThreadBlock"):
        sdfg.expand_library_nodes()


#: Tile edge of the memory engine kernels.
_TMA_TILE = 32
#: Global extents: ``M`` leaves a partial tile (out-of-bound box elements), ``N`` keeps every row pitch a
#: multiple of 16 bytes for all dtypes, as the memory engine requires.
_TMA_M, _TMA_N = 156, 208


def _add_tma_copy(state, src, src_path, dst, dst_path, src_subset, dst_subset, name="tma_copy"):
    """Wire ``src -> *src_path -> CopyLibraryNode(MemoryEngineBulk) -> *dst_path -> dst``."""
    libnode = CopyLibraryNode(name=name)
    libnode.implementation = "MemoryEngineBulk"
    state.add_memlet_path(
        src,
        *src_path,
        libnode,
        dst_conn=CopyLibraryNode.INPUT_CONNECTOR_NAME,
        memlet=dace.Memlet(f"{src.data}[{src_subset}]"),
    )
    state.add_memlet_path(
        libnode,
        *dst_path,
        dst,
        src_conn=CopyLibraryNode.OUTPUT_CONNECTOR_NAME,
        memlet=dace.Memlet(f"{dst.data}[{dst_subset}]"),
    )
    return libnode


def _add_nested_tma_load(state, sdfg, a, shmem, path, tile=None, subtile=False):
    """Wire ``a -> *path -> NestedSDFG{A -> MemoryEngineBulk -> S} -> shmem``, the copy one SDFG level below
    the kernel map (the tensor map and barrier must be routed through the NestedSDFG).

    :param subtile: let the outer memlet cover only the tile, which depends on the kernel map parameters. The inner
                    array keeps the shape of ``A`` and is indexed in its coordinates, as DaCe requires.
    """
    T = tile or _TMA_TILE
    inner = dace.SDFG("tma_nested_load")
    for name, outer_name in (("A", a.data), ("S", shmem.data)):
        inner.add_datadesc(name, _copy.deepcopy(sdfg.arrays[outer_name]))
        inner.arrays[name].transient = False
    inner_state = inner.add_state("copy")
    _add_tma_copy(
        inner_state,
        inner_state.add_access("A"),
        [],
        inner_state.add_access("S"),
        [],
        f"block_i:block_i+{T}, block_j:block_j+{T}",
        f"0:{T}, 0:{T}",
    )
    nsdfg = state.add_nested_sdfg(inner, {"A"}, {"S"}, symbol_mapping={"block_i": "block_i", "block_j": "block_j"})
    outer = (
        dace.Memlet(f"{a.data}[block_i:block_i+{T}, block_j:block_j+{T}]")
        if subtile
        else dace.Memlet.from_array(a.data, sdfg.arrays[a.data])
    )
    state.add_memlet_path(a, *path, nsdfg, dst_conn="A", memlet=outer)
    state.add_edge(nsdfg, "S", shmem, None, dace.Memlet.from_array(shmem.data, sdfg.arrays[shmem.data]))
    return inner


def _make_memory_engine_copy_transpose_double(dtype, nested=False, extents=None):
    """Creates a `B = 2 * A^T` kernel on GPU using the `MemoryEngineBulk` expansion to copy to shared memory.

    :param nested: put the copy into a NestedSDFG inside the kernel map.
    :param extents: ``(M, N, T)`` global extents and tile edge; defaults to ``(_TMA_M, _TMA_N, _TMA_TILE)``.
    """
    M, N, T = extents or (_TMA_M, _TMA_N, _TMA_TILE)
    sdfg = dace.SDFG(
        f"tma_transpose_{dtype.to_string()}{'_nested' if nested else ''}{'_subtile' if nested == 'subtile' else ''}"
        + (f"_{M}x{N}x{T}" if extents else "")
    )
    state = sdfg.add_state("main")

    bi, bj, ti, tj = (dace.symbol(s) for s in ("bi", "bj", "ti", "tj"))

    sdfg.add_array("A", [M, N], dtype, dace.StorageType.GPU_Global)
    sdfg.add_array("B", [N, M], dtype, dace.StorageType.GPU_Global)
    sdfg.add_array("shmem", [T, T], dtype, dace.StorageType.GPU_Shared, transient=True)

    a = state.add_access("A")
    b = state.add_access("B")
    shmem = state.add_access("shmem")

    global_map_entry, global_map_exit = state.add_map(
        "device", {"block_i": f"0:{M}:{T}", "block_j": f"0:{N}:{T}"}, schedule=dace.ScheduleType.GPU_Device
    )
    block_map_entry, block_map_exit = state.add_map(
        "block", {"thread_i": f"0:{T}", "thread_j": f"0:{T}"}, schedule=dace.ScheduleType.GPU_ThreadBlock
    )

    @dace.program
    def inner(A: dtype[T, T], B: dtype[N, M]):
        if bj + tj < B.shape[0] and bi + ti < B.shape[1]:
            B[bj + tj, bi + ti] = A[ti, tj] * 2

    nested_sdfg = state.add_nested_sdfg(
        inner.to_sdfg(),
        {"A"},
        {"B"},
        symbol_mapping={"bi": "block_i", "bj": "block_j", "ti": "thread_i", "tj": "thread_j"},
    )

    if nested:
        _add_nested_tma_load(state, sdfg, a, shmem, [global_map_entry], T, subtile=nested == "subtile")
    else:
        _add_tma_copy(
            state, a, [global_map_entry], shmem, [], f"block_i:block_i+{T}, block_j:block_j+{T}", f"0:{T}, 0:{T}"
        )
    state.add_memlet_path(shmem, block_map_entry, nested_sdfg, dst_conn="A", memlet=dace.Memlet(f"shmem[0:{T}, 0:{T}]"))
    state.add_memlet_path(
        nested_sdfg, block_map_exit, global_map_exit, b, src_conn="B", memlet=dace.Memlet(f"B[0:{N}, 0:{M}]")
    )

    return sdfg


def _make_memory_engine_store_double(dtype, extents=None, pad=0):
    """Creates a `B = 2 * A` kernel whose threads fill a shared tile that a `MemoryEngineBulk` copy stores.

    :param extents: ``(M, N, T)`` global extents and tile edge; defaults to ``(_TMA_M, _TMA_N, _TMA_TILE)``.
    :param pad: columns of padding after every row of ``B``, which then is a window into a ``(M + pad) x (N + pad)``
                buffer the caller owns, to see writes past the array.
    """
    M, N, T = extents or (_TMA_M, _TMA_N, _TMA_TILE)
    sdfg = dace.SDFG(
        f"tma_store_{dtype.to_string()}" + (f"_{M}x{N}x{T}" if extents else "") + (f"_pad{pad}" if pad else "")
    )
    state = sdfg.add_state("main")
    bi, bj, ti, tj = (dace.symbol(s) for s in ("bi", "bj", "ti", "tj"))

    sdfg.add_array("A", [M, N], dtype, dace.StorageType.GPU_Global)
    sdfg.add_array(
        "B", [M, N], dtype, dace.StorageType.GPU_Global, strides=[N + pad, 1], total_size=(M - 1) * (N + pad) + N
    )
    sdfg.add_array("shmem", [T, T], dtype, dace.StorageType.GPU_Shared, transient=True)

    me, mx = state.add_map(
        "device", {"block_i": f"0:{M}:{T}", "block_j": f"0:{N}:{T}"}, schedule=dace.ScheduleType.GPU_Device
    )
    te, tx = state.add_map(
        "block", {"thread_i": f"0:{T}", "thread_j": f"0:{T}"}, schedule=dace.ScheduleType.GPU_ThreadBlock
    )

    @dace.program
    def inner(A: dtype[M, N], S: dtype[T, T]):
        if bi + ti < M and bj + tj < N:
            S[ti, tj] = A[bi + ti, bj + tj] * 2

    nested_sdfg = state.add_nested_sdfg(
        inner.to_sdfg(),
        {"A"},
        {"S"},
        symbol_mapping={"bi": "block_i", "bj": "block_j", "ti": "thread_i", "tj": "thread_j"},
    )
    shmem = state.add_access("shmem")
    state.add_memlet_path(
        state.add_access("A"), me, te, nested_sdfg, dst_conn="A", memlet=dace.Memlet(f"A[0:{M}, 0:{N}]")
    )
    state.add_memlet_path(nested_sdfg, tx, shmem, src_conn="S", memlet=dace.Memlet(f"shmem[0:{T}, 0:{T}]"))
    # Out-of-bound box elements of the last tile row are dropped by the memory engine
    _add_tma_copy(
        state, shmem, [], state.add_access("B"), [mx], f"0:{T}, 0:{T}", f"block_i:block_i+{T}, block_j:block_j+{T}"
    )
    return sdfg


def _make_memory_engine_loop_double(dtype, extents=None):
    """Creates a `B = 2 * A` kernel looping over the column tiles of a row block: the `MemoryEngineBulk` load
    runs once per iteration, reusing one mbarrier across phases.

    :param extents: ``(M, N, T)`` global extents and tile edge; defaults to ``(_TMA_M, _TMA_N, _TMA_TILE)``.
    """
    M, N, T = extents or (_TMA_M, _TMA_N, _TMA_TILE)
    sdfg = dace.SDFG(f"tma_loop_{dtype.to_string()}" + (f"_{M}x{N}x{T}" if extents else ""))
    state = sdfg.add_state("main")
    bi, bj, ti, tj = (dace.symbol(s) for s in ("bi", "bj", "ti", "tj"))

    sdfg.add_array("A", [M, N], dtype, dace.StorageType.GPU_Global)
    sdfg.add_array("B", [M, N], dtype, dace.StorageType.GPU_Global)
    sdfg.add_array("shmem", [T, T], dtype, dace.StorageType.GPU_Shared, transient=True)

    me, mx = state.add_map("device", {"block_i": f"0:{M}:{T}"}, schedule=dace.ScheduleType.GPU_Device)
    le, lx = state.add_map("loop", {"block_j": f"0:{N}:{T}"}, schedule=dace.ScheduleType.Sequential)
    te, tx = state.add_map(
        "block", {"thread_i": f"0:{T}", "thread_j": f"0:{T}"}, schedule=dace.ScheduleType.GPU_ThreadBlock
    )

    @dace.program
    def inner(S: dtype[T, T], B: dtype[M, N]):
        if bi + ti < M and bj + tj < N:
            B[bi + ti, bj + tj] = S[ti, tj] * 2

    nested_sdfg = state.add_nested_sdfg(
        inner.to_sdfg(),
        {"S"},
        {"B"},
        symbol_mapping={"bi": "block_i", "bj": "block_j", "ti": "thread_i", "tj": "thread_j"},
    )
    shmem = state.add_access("shmem")
    _add_tma_copy(
        state, state.add_access("A"), [me, le], shmem, [], f"block_i:block_i+{T}, block_j:block_j+{T}", f"0:{T}, 0:{T}"
    )
    state.add_memlet_path(shmem, te, nested_sdfg, dst_conn="S", memlet=dace.Memlet(f"shmem[0:{T}, 0:{T}]"))
    state.add_memlet_path(
        nested_sdfg, tx, lx, mx, state.add_access("B"), src_conn="B", memlet=dace.Memlet(f"B[0:{M}, 0:{N}]")
    )
    return sdfg


def _make_memory_engine_pair_load_double(dtype, extents=None):
    """Creates a `B = 2 * A` kernel whose block handles two neighbouring column tiles, loaded by two
    `MemoryEngineBulk` copies into the two halves of one `(2T, T)` shared container (the second at a nonzero offset)."""
    M, N, T = extents or (_TMA_M, _TMA_N, _TMA_TILE)
    sdfg = dace.SDFG(f"tma_pair_load_{dtype.to_string()}_{M}x{N}x{T}")
    state = sdfg.add_state("main")
    bi, bj, ti, tj = (dace.symbol(s) for s in ("bi", "bj", "ti", "tj"))

    sdfg.add_array("A", [M, N], dtype, dace.StorageType.GPU_Global)
    sdfg.add_array("B", [M, N], dtype, dace.StorageType.GPU_Global)
    sdfg.add_array("shmem", [2 * T, T], dtype, dace.StorageType.GPU_Shared, transient=True)

    me, mx = state.add_map(
        "device", {"block_i": f"0:{M}:{T}", "block_j": f"0:{N}:{2 * T}"}, schedule=dace.ScheduleType.GPU_Device
    )
    te, tx = state.add_map(
        "block", {"thread_i": f"0:{T}", "thread_j": f"0:{T}"}, schedule=dace.ScheduleType.GPU_ThreadBlock
    )

    @dace.program
    def inner(S: dtype[2 * T, T], B: dtype[M, N]):
        if bi + ti < M:
            if bj + tj < N:
                B[bi + ti, bj + tj] = S[ti, tj] * 2
            if bj + T + tj < N:
                B[bi + ti, bj + T + tj] = S[T + ti, tj] * 2

    nested_sdfg = state.add_nested_sdfg(
        inner.to_sdfg(),
        {"S"},
        {"B"},
        symbol_mapping={"bi": "block_i", "bj": "block_j", "ti": "thread_i", "tj": "thread_j"},
    )
    a, shmem = state.add_access("A"), state.add_access("shmem")
    _add_tma_copy(
        state, a, [me], shmem, [], f"block_i:block_i+{T}, block_j:block_j+{T}", f"0:{T}, 0:{T}", name="tma_left"
    )
    _add_tma_copy(
        state,
        a,
        [me],
        shmem,
        [],
        f"block_i:block_i+{T}, block_j+{T}:block_j+{2 * T}",
        f"{T}:{2 * T}, 0:{T}",
        name="tma_right",
    )
    # The second tile can lie entirely outside of ``A``, which propagation would not clamp
    for edge in state.out_edges(a):
        edge.data = dace.Memlet.from_array("A", sdfg.arrays["A"])
    state.add_memlet_path(shmem, te, nested_sdfg, dst_conn="S", memlet=dace.Memlet(f"shmem[0:{2 * T}, 0:{T}]"))
    state.add_memlet_path(
        nested_sdfg, tx, mx, state.add_access("B"), src_conn="B", memlet=dace.Memlet(f"B[0:{M}, 0:{N}]")
    )
    return sdfg


def _make_memory_engine_pair_store_double(dtype, extents=None, pad=0):
    """Creates a `B = 2 * A` kernel whose block fills two neighbouring column tiles in the two halves of one
    `(2T, T)` shared container, which two `MemoryEngineBulk` copies store (the second from a nonzero offset).

    :param pad: columns of padding after every row of ``B`` (see :func:`_make_memory_engine_store_double`).
    """
    M, N, T = extents or (_TMA_M, _TMA_N, _TMA_TILE)
    sdfg = dace.SDFG(f"tma_pair_store_{dtype.to_string()}_{M}x{N}x{T}" + (f"_pad{pad}" if pad else ""))
    state = sdfg.add_state("main")
    bi, bj, ti, tj = (dace.symbol(s) for s in ("bi", "bj", "ti", "tj"))

    sdfg.add_array("A", [M, N], dtype, dace.StorageType.GPU_Global)
    sdfg.add_array(
        "B", [M, N], dtype, dace.StorageType.GPU_Global, strides=[N + pad, 1], total_size=(M - 1) * (N + pad) + N
    )
    sdfg.add_array("shmem", [2 * T, T], dtype, dace.StorageType.GPU_Shared, transient=True)

    me, mx = state.add_map(
        "device", {"block_i": f"0:{M}:{T}", "block_j": f"0:{N}:{2 * T}"}, schedule=dace.ScheduleType.GPU_Device
    )
    te, tx = state.add_map(
        "block", {"thread_i": f"0:{T}", "thread_j": f"0:{T}"}, schedule=dace.ScheduleType.GPU_ThreadBlock
    )

    @dace.program
    def inner(A: dtype[M, N], S: dtype[2 * T, T]):
        if bi + ti < M:
            if bj + tj < N:
                S[ti, tj] = A[bi + ti, bj + tj] * 2
            if bj + T + tj < N:
                S[T + ti, tj] = A[bi + ti, bj + T + tj] * 2

    nested_sdfg = state.add_nested_sdfg(
        inner.to_sdfg(),
        {"A"},
        {"S"},
        symbol_mapping={"bi": "block_i", "bj": "block_j", "ti": "thread_i", "tj": "thread_j"},
    )
    shmem, b = state.add_access("shmem"), state.add_access("B")
    state.add_memlet_path(
        state.add_access("A"), me, te, nested_sdfg, dst_conn="A", memlet=dace.Memlet(f"A[0:{M}, 0:{N}]")
    )
    state.add_memlet_path(nested_sdfg, tx, shmem, src_conn="S", memlet=dace.Memlet(f"shmem[0:{2 * T}, 0:{T}]"))
    _add_tma_copy(
        state, shmem, [], b, [mx], f"0:{T}, 0:{T}", f"block_i:block_i+{T}, block_j:block_j+{T}", name="tma_left"
    )
    _add_tma_copy(
        state,
        shmem,
        [],
        b,
        [mx],
        f"{T}:{2 * T}, 0:{T}",
        f"block_i:block_i+{T}, block_j+{T}:block_j+{2 * T}",
        name="tma_right",
    )
    # The second tile can lie entirely outside of ``B``, which propagation would not clamp
    for edge in state.in_edges(b):
        edge.data = dace.Memlet.from_array("B", sdfg.arrays["B"])
    return sdfg


#: ``(builder, expected result from A, whether the copy is a load)`` per memory engine kernel.
_TMA_KERNELS = {
    "transpose": (_make_memory_engine_copy_transpose_double, lambda A: A.transpose() * 2, True),
    "nested": (
        lambda dtype, extents=None: _make_memory_engine_copy_transpose_double(dtype, nested=True, extents=extents),
        lambda A: A.transpose() * 2,
        True,
    ),
    "nested_subtile": (
        lambda dtype, extents=None: _make_memory_engine_copy_transpose_double(dtype, nested="subtile", extents=extents),
        lambda A: A.transpose() * 2,
        True,
    ),
    "store": (_make_memory_engine_store_double, lambda A: A * 2, False),
    "loop": (_make_memory_engine_loop_double, lambda A: A * 2, True),
}

#: Like ``_TMA_KERNELS`` for the kernels with two copies into one shared container, taking ``extents``.
_TMA_PAIR_KERNELS = {
    "pair_load": (_make_memory_engine_pair_load_double, lambda A: A * 2, True),
    "pair_store": (_make_memory_engine_pair_store_double, lambda A: A * 2, False),
}
#: Extents where the second tile of a pair is complete, partial, and entirely out of bounds.
_TMA_PAIR_EXTENTS = [(32, 64, 16), (40, 48, 16), (50, 80, 16), (33, 32, 16), (64, 128, 32), (70, 112, 32)]
#: Kernels storing to ``B`` that can run on a padded ``B``, and the extents leaving partial tiles on both axes.
_TMA_BOUNDED_STORES = {
    "store": _make_memory_engine_store_double,
    "pair_store": _make_memory_engine_pair_store_double,
}
_TMA_BOUNDED_EXTENTS = [(50, 48, 16), (96, 80, 32), (65, 112, 32), (33, 64, 16), (20, 16, 32), (40, 32, 16)]

_DTYPE_SELECTION = [dace.int8, dace.int32, dace.int64, dace.float16, dace.float32, dace.float64]


def test_memory_engine_nested_subtile_tensor_map_is_host_evaluable():
    """An outer memlet covering a map-parameter dependent tile does not move the tensor map: it describes the whole
    array with a zero base offset, and the tile is selected by the device-side coordinates."""
    sdfg = _make_memory_engine_copy_transpose_double(dace.float64, nested="subtile")
    sdfg.expand_library_nodes()
    sdfg.validate()
    code = {o.title: o.clean_code for o in sdfg.generate_code()}
    assert f"_tma_dims[2] = {{(cuuint64_t)({_TMA_N}), (cuuint64_t)({_TMA_M})}}" in code["Frame"]
    assert "(void *)(A + 0)" in code["Frame"]  # readable names give the connector its array's name
    assert "block_j" in code["CUDA"] and "_tma_coords" in code["CUDA"]


@pytest.mark.parametrize("implementation", ["legacy", "experimental"])
@pytest.mark.parametrize("kernel", list(_TMA_KERNELS))
def test_memory_engine_copy_codegen(kernel, implementation):
    """The expansion routes the tensor map to a ``__grid_constant__`` kernel parameter encoded on the host,
    and (for loads) initializes an mbarrier once at the top of the kernel, with either CUDA code generator."""
    builder, _, is_load = _TMA_KERNELS[kernel]
    sdfg = builder(dace.float64)
    sdfg.expand_library_nodes()
    sdfg.validate()

    tasklets = {n.label: (n, st) for n, st in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.Tasklet)}
    desc_init, desc_state = tasklets["tma_copy_tma_desc_init"]
    assert desc_state.sdfg is sdfg and desc_state.scope_dict()[desc_init] is None
    if is_load:
        bar_init, bar_state = tasklets["tma_copy_tma_barrier_init"]
        assert bar_state.sdfg is sdfg
        assert bar_state.scope_dict()[bar_init].schedule == dace.ScheduleType.GPU_Device
    else:
        assert "tma_copy_tma_barrier_init" not in tasklets

    with dace.config.set_temporary("compiler", "cuda", "implementation", value=implementation):
        code = {obj.title: obj.clean_code for obj in sdfg.generate_code()}
    kernel_protos = [line for line in code["CUDA"].splitlines() if line.lstrip().startswith("__global__")]
    assert len(kernel_protos) == 1 and "const __grid_constant__ CUtensorMap tma_desc" in kernel_protos[0]
    launchers = [line for line in code["CUDA"].splitlines() if "__dace_runkernel_" in line and "(" in line]
    assert launchers and not any("__grid_constant__" in line for line in launchers)
    assert "__shared__ __align__(128)" in code["CUDA"]
    assert ("dace::cuda::tma_load<2>" if is_load else "dace::cuda::tma_store<2>") in code["CUDA"]
    assert "dace::cuda::make_tiled_tensor_map(__state, CU_TENSOR_MAP_DATA_TYPE_FLOAT64" in code["Frame"]
    assert '#include "dace/cuda/memoryengine.cuh"' in code["Frame"]


@pytest.mark.parametrize("implementation", ["legacy", "experimental"])
@pytest.mark.parametrize("kernel", ["transpose", "nested", "nested_subtile"])
def test_memory_engine_load_is_asynchronous_by_default(kernel, implementation):
    """Code generation runs ``InsertAsyncWaits`` before expanding: the load only issues the copy and returns its
    arrival token, and a wait on that token follows before the tile is read (token mode)."""
    builder, _, _ = _TMA_KERNELS[kernel]
    sdfg = builder(dace.float64)
    with dace.config.set_temporary("compiler", "cuda", "implementation", value=implementation):
        cuda = {obj.title: obj.clean_code for obj in sdfg.generate_code()}["CUDA"]
    assert cuda.count("dace::cuda::tma_load_async<2>") == 1
    assert cuda.count("dace::cuda::mbarrier_wait_token") == 1
    assert cuda.index("tma_load_async<2>") < cuda.index("mbarrier_wait_token")
    assert "dace::cuda::tma_load<2>" not in cuda
    # The barrier the waits use is the one of the copy, initialized once (postprocessing adds no second one)
    assert cuda.count("dace::cuda::tma_barrier_init") == 1


@pytest.mark.parametrize("implementation", ["legacy", "experimental"])
def test_memory_engine_load_can_stay_synchronous(implementation):
    """``asynchronous=False`` keeps the load waiting for its own completion."""
    sdfg = _make_memory_engine_copy_transpose_double(dace.float64)
    (copy_node,) = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, CopyLibraryNode)]
    copy_node.asynchronous = False
    with dace.config.set_temporary("compiler", "cuda", "implementation", value=implementation):
        cuda = {obj.title: obj.clean_code for obj in sdfg.generate_code()}["CUDA"]
    assert cuda.count("dace::cuda::tma_load<2>") == 1
    assert "tma_load_async" not in cuda and "mbarrier_wait" not in cuda


def test_memory_engine_store_ignores_asynchronous():
    """Stores are always synchronous: ``InsertAsyncWaits`` leaves them alone."""
    sdfg = _make_memory_engine_store_double(dace.float64)
    cuda = {obj.title: obj.clean_code for obj in sdfg.generate_code()}["CUDA"]
    assert cuda.count("dace::cuda::tma_store<2>") == 1
    assert "mbarrier_wait" not in cuda


@pytest.mark.parametrize("implementation", ["legacy", "experimental"])
def test_memory_engine_copy_shared_stays_static(implementation):
    """The shared side of a memory engine copy is pinned to (aligned) static shared memory, even where the shared
    memory planner would otherwise move it to dynamic shared memory."""
    sdfg = _make_memory_engine_copy_transpose_double(dace.float64)
    sdfg.expand_library_nodes()
    assert is_dynamic_shared(sdfg.arrays["shmem"].storage) is False
    # 8 KiB of shared memory exceed this limit, so an unpinned container would become dynamic
    with (
        dace.config.set_temporary("compiler", "cuda", "implementation", value=implementation),
        dace.config.set_temporary("compiler", "cuda", "max_static_shared_memory", value=4096),
    ):
        code = {obj.title: obj.clean_code for obj in sdfg.generate_code()}
    assert f"__shared__ __align__(128) double shmem[{_TMA_TILE * _TMA_TILE}];" in code["CUDA"]


@pytest.mark.parametrize(
    "storage,reason",
    [
        (dace.StorageType.GPU_Shared(dynamic=True), "dynamic shared memory"),
        (dace.StorageType.GPU_Shared, "symbolic size"),
    ],
)
def test_memory_engine_copy_rejects_non_static_shared(storage, reason):
    """A shared container that cannot be placed in static shared memory is not aligned for the memory engine."""
    sdfg = _make_memory_engine_copy_transpose_double(dace.float64)
    sdfg.arrays["shmem"].storage = storage
    if reason == "symbolic size":
        sdfg.arrays["shmem"].set_shape([dace.symbol("T0"), _TMA_TILE])
    with pytest.raises(ValueError, match=reason):
        sdfg.expand_library_nodes()


def test_memory_engine_copy_rejects_misaligned_pitch():
    """A global row pitch that is not a multiple of 16 bytes cannot be described by a tensor map."""
    sdfg = _make_memory_engine_copy_transpose_double(dace.float32)
    sdfg.arrays["A"].set_shape([_TMA_M, 206])
    with pytest.raises(ValueError, match="multiples of 16 bytes"):
        sdfg.expand_library_nodes()


def _require_memory_engine():
    """Return cupy, or skip unless a GPU with a memory engine (compute capability 9.0+) is present."""
    cp = pytest.importorskip("cupy")
    if int(cp.cuda.Device().compute_capability) < 90:
        pytest.skip("The memory engine (TMA) requires compute capability 9.0 or newer")
    return cp


#: ``(M, N, T)``: a single exact tile, a partial last tile row, a partial last tile column, partial in both,
#: a remainder of one row, and a grid narrower than a tile. Every ``N`` keeps the row pitch a multiple of 16 bytes
#: for all dtypes and every ``T * itemsize`` a multiple of 16 bytes for 1-byte dtypes.
_TMA_EXTENTS = [(16, 16, 16), (32, 32, 32), (50, 48, 16), (96, 80, 32), (65, 112, 32), (33, 64, 16), (20, 16, 32)]


@pytest.mark.parametrize("kernel", list(_TMA_KERNELS))
@pytest.mark.parametrize("extents", _TMA_EXTENTS, ids=lambda e: "x".join(map(str, e)))
def test_memory_engine_copy_extents_expand(kernel, extents):
    """Every extent of the GPU test expands and generates code (no GPU needed)."""
    sdfg = _TMA_KERNELS[kernel][0](dace.int8, extents=extents)
    sdfg.expand_library_nodes()
    sdfg.validate()
    with dace.config.set_temporary("compiler", "cuda", "implementation", value="experimental"):
        assert "dace::cuda::tma_" in {o.title: o.clean_code for o in sdfg.generate_code()}["CUDA"]


@pytest.mark.gpu
@pytest.mark.parametrize("kernel", list(_TMA_KERNELS))
@pytest.mark.parametrize("extents", _TMA_EXTENTS, ids=lambda e: "x".join(map(str, e)))
@pytest.mark.parametrize("dtype", [dace.int8, dace.float32, dace.float64])
def test_memory_engine_copy_extents(kernel, dtype, extents):
    """Run the `MemoryEngineBulk` kernels on global extents that are, and are not, multiples of the tile."""
    cp = _require_memory_engine()
    builder, expected, _ = _TMA_KERNELS[kernel]
    M, N, _ = extents
    sdfg = builder(dtype, extents=extents)
    A = (cp.arange(M * N) % 50).astype(dtype.as_numpy_dtype()).reshape((M, N))
    B = cp.full_like(expected(A), 77)

    sdfg(A=A, B=B)

    cp.testing.assert_array_equal(expected(A), B)


@pytest.mark.gpu
@pytest.mark.parametrize("kernel", list(_TMA_KERNELS))
@pytest.mark.parametrize("dtype", _DTYPE_SELECTION)
def test_memory_engine_copy(kernel, dtype):
    """Run the `MemoryEngineBulk` kernels on multiple datatypes."""
    cp = _require_memory_engine()
    builder, expected, _ = _TMA_KERNELS[kernel]
    sdfg = builder(dtype)
    # Values stay small enough to be exact in every dtype after doubling
    A = (cp.arange(_TMA_M * _TMA_N) % 50).astype(dtype.as_numpy_dtype()).reshape((_TMA_M, _TMA_N))
    B = cp.zeros_like(expected(A))

    sdfg(A=A, B=B)

    cp.testing.assert_array_equal(expected(A), B)


def _ids(extents):
    return "x".join(map(str, extents))


@pytest.mark.parametrize("kernel", list(_TMA_PAIR_KERNELS))
@pytest.mark.parametrize("extents", _TMA_PAIR_EXTENTS, ids=_ids)
def test_memory_engine_pair_copy_expand(kernel, extents):
    """The kernels with two copies into one shared container expand and generate code (no GPU needed)."""
    sdfg = _TMA_PAIR_KERNELS[kernel][0](dace.int8, extents=extents)
    sdfg.expand_library_nodes()
    sdfg.validate()
    with dace.config.set_temporary("compiler", "cuda", "implementation", value="experimental"):
        code = {o.title: o.clean_code for o in sdfg.generate_code()}["CUDA"]
    assert len(re.findall(r"dace::cuda::tma_(?:load|store)<", code)) == 2
    # Both copies use the one shared container, the second one at an offset of one tile
    assert f"shmem[{extents[2] * extents[2]}]" in code or f"shmem + {extents[2] * extents[2]}" in code


@pytest.mark.gpu
@pytest.mark.parametrize("kernel", list(_TMA_PAIR_KERNELS))
@pytest.mark.parametrize("extents", _TMA_PAIR_EXTENTS, ids=_ids)
@pytest.mark.parametrize("dtype", [dace.int8, dace.float32, dace.float64])
def test_memory_engine_copy_at_shared_offset(kernel, dtype, extents):
    """Two copies share one shared container: one at offset zero and one a tile (128 byte multiple) further."""
    cp = _require_memory_engine()
    builder, expected, _ = _TMA_PAIR_KERNELS[kernel]
    M, N, _ = extents
    A = (cp.arange(M * N) % 50).astype(dtype.as_numpy_dtype()).reshape((M, N))
    B = cp.full_like(A, 77)

    builder(dtype, extents=extents)(A=A, B=B)

    cp.testing.assert_array_equal(expected(A), B)


@pytest.mark.parametrize("kernel", list(_TMA_BOUNDED_STORES))
def test_memory_engine_padded_store_expands(kernel):
    """The padded store keeps the row pitch of the padded buffer in its tensor map (no GPU needed)."""
    extents = (50, 48, 16)
    sdfg = _TMA_BOUNDED_STORES[kernel](dace.float32, extents=extents, pad=extents[2])
    sdfg.expand_library_nodes()
    sdfg.validate()
    with dace.config.set_temporary("compiler", "cuda", "implementation", value="experimental"):
        code = {o.title: o.clean_code for o in sdfg.generate_code()}["Frame"]
    assert f"({48 + 16}) * 4" in code.replace(" ", " ")


@pytest.mark.gpu
@pytest.mark.parametrize("kernel", list(_TMA_BOUNDED_STORES))
@pytest.mark.parametrize("extents", _TMA_BOUNDED_EXTENTS, ids=_ids)
@pytest.mark.parametrize("dtype", [dace.int8, dace.float32, dace.float64])
def test_memory_engine_store_writes_nothing_out_of_bounds(kernel, dtype, extents):
    """The elements of a partial store tile beyond the array are dropped, not written.

    ``B`` is the top left window of a buffer with a full tile of padding after the last row and every row, filled
    with a value the kernel never produces: the padding must keep it, and so must the window's neighbours.
    """
    cp = _require_memory_engine()
    M, N, T = extents
    sentinel = 55  # odd, and the kernel only produces even values
    A = (cp.arange(M * N) % 50).astype(dtype.as_numpy_dtype()).reshape((M, N))
    padded = cp.full((M + T, N + T), sentinel, dtype=dtype.as_numpy_dtype())
    sdfg = _TMA_BOUNDED_STORES[kernel](dtype, extents=extents, pad=T)

    sdfg(A=A, B=padded)

    reference = cp.full_like(padded, sentinel)
    reference[:M, :N] = A * 2
    cp.testing.assert_array_equal(reference, padded)


def test_in_kernel_dtype_changing_cross_boundary_copy_is_refused():
    """Cast refuses a multi-element CPU/GPU crossing inside a kernel instead of mapping it."""
    sdfg, libnode = _make_in_kernel_copy_sdfg(
        dace.dtypes.StorageType.CPU_Heap,
        dace.dtypes.StorageType.GPU_Global,
        dst_dtype=dace.float32,
    )
    assert select_copy_implementation(libnode, sdfg.start_state) == "Cast"
    with pytest.raises(ValueError, match="inside a kernel"):
        sdfg.expand_library_nodes()


def test_block_level_shared_memory_cast_is_refused():
    """A block-level GPU_Shared copy has no converting form, so Cast refuses it."""
    sdfg, libnode = _make_copy_sdfg(
        _ArraySpec(shape=[16], storage=dace.dtypes.StorageType.GPU_Shared, transient=True, dtype=dace.float64),
        _ArraySpec(shape=[16], storage=dace.dtypes.StorageType.GPU_Global, transient=True, dtype=dace.float32),
        name="shared_memory_cast",
    )
    assert select_copy_implementation(libnode, sdfg.start_state) == "Cast"
    with pytest.raises(ValueError, match="block-level GPU_Shared"):
        sdfg.expand_library_nodes()


def test_host_level_cross_boundary_cast_stages_through_a_pooled_device_buffer():
    """A host-to-device Cast moves host-dtype bytes into a pooled GPU buffer and casts on the device."""
    sdfg, libnode = _make_copy_sdfg(
        _ArraySpec(shape=[16], storage=dace.dtypes.StorageType.CPU_Heap, dtype=dace.float64),
        _ArraySpec(shape=[16], storage=dace.dtypes.StorageType.GPU_Global, transient=True, dtype=dace.float32),
        name="host_level_cast_staged",
    )
    assert select_copy_implementation(libnode, sdfg.start_state) == "Cast"
    sdfg.expand_library_nodes()
    stages = [
        d
        for s in sdfg.all_sdfgs_recursive()
        for n, d in s.arrays.items()
        if n == "stage" and d.storage == dace.dtypes.StorageType.GPU_Global
    ]
    assert [(d.dtype, d.pool) for d in stages] == [(dace.float64, True)]
    assert any("dace.float32(" in c for c in tasklet_codes(sdfg))


def block_copy_in_kernel_sdfg(name: str) -> dace.SDFG:
    """``map i (GPU_Device) { B[i, 0:1000] = A[i, 0:1000] }`` through a CopyLibraryNode left to ``Auto``."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [8, 1000], dace.float64, dace.StorageType.GPU_Global)
    sdfg.add_array("B", [8, 1000], dace.float64, dace.StorageType.GPU_Global)
    state = sdfg.add_state("s")
    me, mx = state.add_map("kernel", dict(i="0:8"), schedule=dace.dtypes.ScheduleType.GPU_Device)
    copy = CopyLibraryNode(name="copy_row")
    state.add_memlet_path(
        state.add_read("A"), me, copy, dst_conn=CopyLibraryNode.INPUT_CONNECTOR_NAME, memlet=dace.Memlet("A[i, 0:1000]")
    )
    state.add_memlet_path(
        copy,
        mx,
        state.add_write("B"),
        src_conn=CopyLibraryNode.OUTPUT_CONNECTOR_NAME,
        memlet=dace.Memlet("B[i, 0:1000]"),
    )
    return sdfg


def test_a_copy_into_shared_data_inside_a_kernel_runs_on_the_block():
    """One CTA per kernel iteration: the block's lanes split the row, not one thread walking all of it."""
    sdfg = block_copy_in_kernel_sdfg("copy_block_in_kernel_schedule")
    sdfg.expand_library_nodes()
    sdfg.validate()
    lanes = [
        n.map
        for n, _ in sdfg.all_nodes_recursive()
        if isinstance(n, dace.nodes.MapEntry) and n.map.schedule == dace.dtypes.ScheduleType.GPU_ThreadBlock
    ]
    assert len(lanes) == 1 and lanes[0].gpu_force_syncthreads


@pytest.mark.gpu
def test_a_copy_on_the_block_inside_a_kernel_moves_every_row():
    import cupy  # Only present on GPU runners.

    sdfg = block_copy_in_kernel_sdfg("copy_block_in_kernel_run")
    a = cupy.arange(8000, dtype=cupy.float64).reshape(8, 1000)
    b = cupy.zeros((8, 1000), dtype=cupy.float64)
    sdfg(A=a, B=b)
    np.testing.assert_array_equal(cupy.asnumpy(b), cupy.asnumpy(a))


# Reproducer: covariance, vectorized and then finalized, ran forever in ``for (__i0 = __i0; __i0 < __i0 + 8; ...)``
@pytest.mark.parametrize("window, stride", (("__i0:__i0 + 4", "1"), ("0:4", "__i0 + 1")), ids=("bounds", "stride"))
@pytest.mark.parametrize("kind", ("copy", "fill"))
def test_a_transfer_in_a_map_does_not_capture_the_parameter_of_the_map(kind, window, stride):
    """The element map reads the bounds and strides of its target, which name the ``__i0`` of the map around it."""
    sdfg = dace.SDFG(f"{kind}_in_a_map_over_i0")
    sdfg.add_array("src", [16], dace.float64)
    sdfg.add_array("dst", [4, 16], dace.float64)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("blocks", {"__i0": "0:4"}, schedule=dace.ScheduleType.Sequential)
    inner = dace.SDFG("block")
    inner.add_symbol("__i0", dace.int64)
    inner.add_array("src", [16], dace.float64)
    inner.add_array("dst", [4, 16], dace.float64)
    inner.add_view("target", [16], dace.float64, strides=[dace.symbolic.pystr_to_symbolic(stride)])
    moved = inner.add_state()
    if kind == "copy":
        node = CopyLibraryNode("blockwise")
        node.implementation = "MappedTasklet"
        moved.add_edge(moved.add_read("src"), None, node, node.INPUT_CONNECTOR_NAME, dace.Memlet("src[0:4]"))
    else:
        node = FillLibraryNode("blockwise", value=7)
        node.implementation = "pure"
        moved.add_node(node)
    target = moved.add_access("target")
    moved.add_edge(node, node.OUTPUT_CONNECTOR_NAME, target, None, dace.Memlet(f"target[{window}]"))
    moved.add_edge(target, "views", moved.add_write("dst"), None, dace.Memlet("dst[__i0, 0:16]"))
    nested = state.add_nested_sdfg(inner, {"src"}, {"dst"}, {"__i0": "__i0"})
    state.add_memlet_path(state.add_read("src"), entry, nested, dst_conn="src", memlet=dace.Memlet("src[0:16]"))
    state.add_memlet_path(nested, exit_, state.add_write("dst"), src_conn="dst", memlet=dace.Memlet("dst[0:4, 0:16]"))
    sdfg.expand_library_nodes()
    maps = [n.map for n, parent in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry)]
    assert len(maps) == 2 and len({param for m in maps for param in m.params}) == 2
    # Checked before the run, which would not end
    assert not any(set(m.params) & m.range.free_symbols for m in maps)
    src, dst, expected = np.arange(1.0, 17.0), np.zeros((4, 16)), np.zeros((4, 16))
    for i in range(4):
        at = np.arange(i, i + 4) if stride == "1" else np.arange(4) * (i + 1)
        expected[i, at] = src[:4] if kind == "copy" else 7
    sdfg(src=src, dst=dst)
    assert np.array_equal(dst, expected)


if __name__ == "__main__":
    for kind in ("copy", "fill"):
        test_a_transfer_in_a_map_does_not_capture_the_parameter_of_the_map(kind, "__i0:__i0 + 4", "1")
        test_a_transfer_in_a_map_does_not_capture_the_parameter_of_the_map(kind, "0:4", "__i0 + 1")
    test_copy_cpu_pure()
    test_copy_pure_map_runs_over_the_destinations_own_bounds()
    test_copy_cpu_memcpy()
    test_copy_fortran_packed_same_rank()
    test_copy_fortran_packed_strided_slice()
    test_copy_mixed_c_fortran_via_mapped_tasklet()
    test_copy_rank_mismatch_mixed_layouts_raises()
    test_copy_rank_mismatch_padded_src_raises()
    test_copy_rank_mismatch_strided_src_subset()
    test_copy_rank_mismatch_strided_dst_subset()
    test_copy_same_subset_different_array_shapes()
    test_copy_1d_slice_from_2d_source()
    test_copy_transpose_pattern_rejected()
    test_copy_4d_to_1d_flatten_c_packed()
    test_copy_1d_to_4d_inflate_c_packed()
    test_copy_3d_to_2d_collapse_first_two_dims()
    test_copy_4d_to_2d_collapse_pair_dims_fortran()
    test_copy_strided_step_2_cpu_same_rank()
    test_copy_pure_host_to_device_rejected()
    test_copy_pure_device_to_host_rejected()
    test_copy_fortran_packed_cpu_default_pure()
    test_copy_no_common_stride1_axis_raises()
    test_copy_node_storage_from_edges()
    test_copy_node_storage_defaults_when_unattached()
    test_copy_cross_storage_validation_rejects_without_flag()
    test_copy_across_dtypes_casts_rather_than_memcpying()
    test_pinned_memcpy_cpu_rejects_dtype_change()
    for dst_dtype in (dace.float64, dace.bool_):
        test_complex_to_real_copy_is_refused(dst_dtype)
    test_gpu_to_gpu_cast_is_a_kernel_not_a_memcpy(dace.float64, dace.float32, False)
    test_gpu_to_gpu_cast_is_a_kernel_not_a_memcpy(dace.float64, dace.float32, True)
    test_gpu_to_gpu_cast_is_a_kernel_not_a_memcpy(dace.int32, dace.float64, False)
    test_in_kernel_dtype_changing_cross_boundary_copy_is_refused()
    test_block_level_shared_memory_cast_is_refused()
    test_host_level_cross_boundary_cast_stages_through_a_pooled_device_buffer()
    test_cpu_memcpy_rejects_non_contiguous_subset()
    test_strided_expansions_accept_non_contiguous()
    test_copy_padded_unit_dim_same_storage_cpu()
    test_copy_padded_unit_dim_cross_storage_selection()
    test_copy_padded_multirow_cross_storage_uses_pitched()
    test_pitched_copy_out_of_a_level_slab("cuda")
    test_pitched_copy_out_of_a_level_slab("hip")
    test_register_copy_expands_with_register_storage()
    test_direct_assignment_cpu_same_storage()
    test_direct_assignment_register_to_register()
    test_direct_assignment_rejects_multi_element()
    test_direct_assignment_rejects_cross_boundary()
    test_shared_memory_copy_global_to_shared_is_collective()
    test_auto_dispatch_multi_element_shared_register_routes_to_mapped_tasklet()
    test_auto_dispatch_single_element_shared_register_routes_to_tasklet()
    test_auto_dispatch_global_shared_outside_tblock_routes_to_collective()
    test_auto_dispatch_single_element_global_shared_outside_tblock_still_collective()
    test_auto_dispatch_shared_shared_outside_tblock_routes_to_collective()
    test_auto_dispatch_global_shared_inside_tblock_routes_to_mapped_tasklet()
    test_auto_dispatch_global_shared_inside_tblock_single_element_routes_to_tasklet()
    test_shared_memory_collective_single_element_still_synchronizes()
    for dst_storage in _SINGLE_ELT_STORAGES:
        for src_storage in _SINGLE_ELT_STORAGES:
            test_auto_dispatch_single_element_never_mapped_tasklet(src_storage, dst_storage)
    test_shared_memory_copy_rejects_no_shared()
    test_shared_memory_copy_rejects_cpu()
    test_shared_memory_copy_rejects_inside_tblock_map()
    test_copy_pure_cpu_2d()
    test_legacy_matches_libnode_on_rank_mismatch_fortran_collapse()
    test_single_element_in_kernel_register_to_gpu_global_routes_to_tasklet()
    test_register_location_detection()
    test_cuda2d_pitch_params_branches()
    test_copy_below_threshold_emits_memcpy()
    test_copy_at_threshold_emits_omp_parallel_for()
    test_copy_symbolic_size_emits_omp_parallel_for()
    test_implicit_symbolic_copy_emits_guarded_omp_parallel_for()
    test_collapse_expands_tiled_dimension()
    test_copy_tiled_subset_rank_mismatch_numbers()
    test_copy_symbolic_shapes_that_cannot_be_compared_are_not_refused()
    test_copy_zero_element_expands_to_an_empty_map()
    test_copy_between_two_cpu_storages_is_a_memcpy()
    test_copy_struct_member_name_is_a_valid_identifier()
    test_single_element_in_kernel_cross_boundary_is_a_tasklet()
    test_host_scalar_endpoint_memcpy_takes_its_address()
    test_opaque_handle_endpoint_is_not_addressed()
    test_host_tasklet_writing_gpu_memory_gets_the_stream_in_scope()
    test_in_kernel_copy_does_not_emit_a_grid_barrier()
    test_a_multi_state_nested_sdfg_below_the_kernel_keeps_its_barriers()
    test_memory_engine_nested_subtile_tensor_map_is_host_evaluable()
    for implementation in ("legacy", "experimental"):
        for kernel in ("transpose", "nested", "nested_subtile"):
            test_memory_engine_load_is_asynchronous_by_default(kernel, implementation)
        test_memory_engine_load_can_stay_synchronous(implementation)
    test_memory_engine_store_ignores_asynchronous()
    test_shared_to_global_uses_the_block_collective_helper()
    test_symbolic_extent_expansions_keep_their_ranges_symbolic()
    test_in_kernel_cross_boundary_copy_is_refused_by_selection()
    test_in_kernel_device_to_device_copy_still_maps()
    test_a_host_level_cross_boundary_copy_never_falls_back_to_a_mapped_tasklet()
    test_copy_gpu_pure()
    test_copy_cuda_d2d()
    test_copy_cuda_1d_single_element()
    test_copy_cuda_host_to_device()
    test_copy_cuda_device_to_host()
    test_copy_cuda_4d_strided_host_to_device()
    test_interior_copy_across_the_boundary_is_one_pitched_copy("cuda")
    test_interior_copy_across_the_boundary_is_one_pitched_copy("hip")
    test_interior_copy_across_the_boundary_gpu(True)
    test_interior_copy_across_the_boundary_gpu(False)
    test_a_pooled_window_across_the_boundary_is_pitched_on_cuda_and_moves_row_by_row_on_hip("cuda")
    test_a_pooled_window_across_the_boundary_is_pitched_on_cuda_and_moves_row_by_row_on_hip("hip")
    test_interior_4d_copy_across_the_boundary_is_a_loop_of_pitched_copies(True)
    test_interior_4d_copy_across_the_boundary_is_a_loop_of_pitched_copies(False)
    test_interior_copy_with_unread_halo_gpu(False)
    test_interior_copy_with_unread_halo_gpu(True)
    test_interior_4d_copy_across_the_boundary_gpu(True)
    test_interior_4d_copy_across_the_boundary_gpu(False)
    test_pooled_interior_copy_across_the_boundary_gpu()
    test_symbolic_interior_copy_round_trip_gpu()
    test_copy_fortran_packed_gpu_falls_back_to_pure()
    test_copy_fortran_packed_cpu_to_gpu_uses_outermost_chunk()
    test_copy_padded_unit_dim_cross_storage_gpu()
    test_copy_roundtrip_variant_a_cooperative_load()
    test_copy_roundtrip_variant_b_per_thread_load()
    test_copy_full_pipeline_roundtrip()
    test_copy_single_element_h2d()
    test_copy_two_element_h2d()
    test_copy_single_element_d2h()
    for tile, offset in (([32, 32], [0, 0]), ([37, 53], [3, 5]), ([8, 256], [1, 0])):
        test_shared_collective_2d_uses_block_collective(tile, offset)
    test_shared_collective_3d_uses_block_collective()
    test_shared_collective_sync_property_controls_the_barrier()
    test_shared_collective_rank4_loops_over_rank3_collectives()
    test_shared_collective_names_the_direction_of_each_copy()
    test_shared_collective_refuses_reshape()
    test_shared_collective_refuses_dtype_conversion()
    for g_shape, tile, offset in (
        ([320], [96], [7]),
        ([64, 320], [32, 32], [0, 0]),
        ([64, 320], [37, 53], [3, 5]),
        ([64, 320], [8, 256], [1, 0]),
        ([16, 24, 40], [8, 16, 32], [2, 3, 4]),
    ):
        test_shared_collective_moves_exactly_the_right_elements(g_shape, tile, offset)
    test_shared_collective_honors_a_padded_shared_stride()
    test_shared_collective_block_dims_come_from_sibling_thread_block_maps()
    test_shared_collective_refuses_conflicting_thread_block_sizes()
    test_shared_collective_in_a_thread_block_kernel_moves_the_whole_tile()
    test_shared_collective_lane_axis_follows_the_global_side_both_directions()
    test_copy_pure_moves_a_single_element()
    test_copy_cpu_memcpy_non_trivially_copyable()
    test_a_device_copy_between_c_and_fortran_layouts_is_not_one_flat_memcpy()
    test_a_sequential_device_copy_keeps_an_implementation_it_has()
    test_is_gpu_copy_libnode_detects_gpu_storage()
    test_is_gpu_copy_libnode_false_for_cpu_only()
    for src_dtype, dst_dtype, single in (
        (dace.float64, dace.float32, False),
        (dace.float64, dace.float32, True),
        (dace.int32, dace.float64, False),
    ):
        test_gpu_to_gpu_cast_is_a_kernel_not_a_memcpy(src_dtype, dst_dtype, single)
    test_shared_memory_collective_outside_a_kernel_is_refused()
    test_copy_expansion_declares_extent_symbols_with_their_type()
    for src_storage in _SINGLE_ELT_STORAGES:
        for dst_storage in _SINGLE_ELT_STORAGES:
            if (src_storage, dst_storage) not in _TMA_STORAGE_PAIRS:
                test_memory_engine_copy_rejects_no_shared(src_storage, dst_storage)
    for src_storage, dst_storage in _TMA_STORAGE_PAIRS:
        test_memory_engine_copy_rejects_outside_kernel(src_storage, dst_storage)
    test_memory_engine_copy_rejects_inside_tblock_map()
    for implementation in ("legacy", "experimental"):
        for kernel in _TMA_KERNELS:
            test_memory_engine_copy_codegen(kernel, implementation)
        test_memory_engine_copy_shared_stays_static(implementation)
    test_memory_engine_copy_rejects_non_static_shared(
        dace.StorageType.GPU_Shared(dynamic=True), "dynamic shared memory"
    )
    test_memory_engine_copy_rejects_non_static_shared(dace.StorageType.GPU_Shared, "symbolic size")
    test_memory_engine_copy_rejects_misaligned_pitch()
    for kernel in _TMA_KERNELS:
        for extents in _TMA_EXTENTS:
            test_memory_engine_copy_extents_expand(kernel, extents)
    for kernel in _TMA_PAIR_KERNELS:
        for extents in _TMA_PAIR_EXTENTS:
            test_memory_engine_pair_copy_expand(kernel, extents)
    for kernel in _TMA_BOUNDED_STORES:
        test_memory_engine_padded_store_expands(kernel)
    test_a_copy_into_shared_data_inside_a_kernel_runs_on_the_block()
    # GPU: test_a_device_copy_between_c_and_fortran_layouts_keeps_the_values()
    # GPU: test_host_device_cast_round_trip(strided)
    # GPU: test_shared_collective_vectors_elements_and_rank4_move_exactly_the_right_elements(...)
    # GPU: test_shared_collective_row_offsets_past_int32()
    # GPU: test_memory_engine_copy_extents(kernel, dtype, extents)
    # GPU: test_memory_engine_copy(kernel, dtype)
    # GPU: test_memory_engine_copy_at_shared_offset(kernel, dtype, extents)
    # GPU: test_memory_engine_store_writes_nothing_out_of_bounds(kernel, dtype, extents)
    # GPU: test_a_copy_on_the_block_inside_a_kernel_moves_every_row()
