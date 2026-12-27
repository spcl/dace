# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""GPU tile-vectorizer applicability rule: only tile an innermost map running
inside a GPU kernel.

half2 (FP16x2) tile ops lower to ``__device__`` intrinsics -> compile only inside a
GPU kernel. Rule (``is_gpu_resident_map`` / ``MarkTileDims(require_gpu_resident=True)``):
tile an innermost map iff either

* ``GPU_Device``-scheduled (map is itself the kernel), or
* non-kernel (e.g. ``Sequential``) map with a ``GPU_Device`` PARENT map.

Host-side map -> skipped. No nested SDFG needed: a parent GPU_Device map in the same
state's scope tree already carries a sequential inner map onto the device.
"""

import os

os.environ.setdefault("MPI4PY_RC_INITIALIZE", "0")
os.environ.setdefault("OMPI_MCA_pml", "ob1")
os.environ.setdefault("OMPI_MCA_btl", "self,vader")
os.environ.setdefault("UCX_VFS_ENABLE", "n")

import numpy as np

import dace
from dace.dtypes import ScheduleType
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.mark_tile_dims import MarkTileDims
from dace.transformation.passes.vectorization.utils.map_predicates import is_gpu_resident_map, is_innermost_map
from dace.transformation.passes.vectorization.vectorize_multi_dim import (
    EMITTABLE_TILE_NODE_TYPES,
    VectorizeMultiDim,
)


def _single_map_sdfg(sched):
    """A single innermost map ``j -> B[j] = A[j]`` scheduled ``sched``."""
    sdfg = dace.SDFG("single_map_single_map_sdfg")
    sdfg.add_array("A", [8], dace.float16)
    sdfg.add_array("B", [8], dace.float16)
    state = sdfg.add_state()
    a, b = state.add_read("A"), state.add_write("B")
    me, mx = state.add_map("m", dict(j="0:8"), schedule=sched)
    t = state.add_tasklet("c", {"inp"}, {"out"}, "out = inp")
    state.add_memlet_path(a, me, t, dst_conn="inp", memlet=dace.Memlet("A[j]"))
    state.add_memlet_path(t, mx, b, src_conn="out", memlet=dace.Memlet("B[j]"))
    return sdfg, state, me


def _nested_maps_sdfg(outer_sched, inner_sched):
    """A perfectly nested ``i`` (outer) / ``j`` (inner) map pair, each schedulable."""
    sdfg = dace.SDFG("nested_maps")
    sdfg.add_array("A", [8, 8], dace.float16)
    sdfg.add_array("B", [8, 8], dace.float16)
    state = sdfg.add_state()
    a, b = state.add_read("A"), state.add_write("B")
    oe, ox = state.add_map("outer", dict(i="0:8"), schedule=outer_sched)
    ie, ix = state.add_map("inner", dict(j="0:8"), schedule=inner_sched)
    t = state.add_tasklet("c", {"inp"}, {"out"}, "out = inp")
    state.add_memlet_path(a, oe, ie, t, dst_conn="inp", memlet=dace.Memlet("A[i, j]"))
    state.add_memlet_path(t, ix, ox, b, src_conn="out", memlet=dace.Memlet("B[i, j]"))
    return sdfg, state, oe, ie


# Reproducer: Canonicalization + vectorization: Symm BLAS lift, WCR nested-reduction fix, pow/ipow cleanup (9b80c9ac52)
def test_gpu_device_map_is_resident():
    """A GPU_Device-scheduled map is itself the kernel -> resident."""
    _, state, me = _single_map_sdfg(ScheduleType.GPU_Device)
    assert is_gpu_resident_map(state, me)


# Reproducer: Canonicalization + vectorization: Symm BLAS lift, WCR nested-reduction fix, pow/ipow cleanup (9b80c9ac52)
def test_host_map_is_not_resident():
    """A top-level host map (no GPU parent) is not resident."""
    for sched in (ScheduleType.Sequential, ScheduleType.CPU_Multicore):
        _, state, me = _single_map_sdfg(sched)
        assert not is_gpu_resident_map(state, me), sched


# Reproducer: Canonicalization + vectorization: Symm BLAS lift, WCR nested-reduction fix, pow/ipow cleanup (9b80c9ac52)
def test_sequential_inner_with_gpu_parent_is_resident():
    """A Sequential inner map under a GPU_Device parent map runs on the device."""
    _, state, oe, ie = _nested_maps_sdfg(ScheduleType.GPU_Device, ScheduleType.Sequential)
    assert is_innermost_map(state, ie)
    assert is_gpu_resident_map(state, ie)  # sequential inner, GPU_Device parent
    assert is_gpu_resident_map(state, oe)  # the parent kernel itself


# Reproducer: Canonicalization + vectorization: Symm BLAS lift, WCR nested-reduction fix, pow/ipow cleanup (9b80c9ac52)
def test_sequential_inner_without_gpu_parent_is_not_resident():
    """The same nest with a host parent map stays host-side."""
    sdfg, state, oe, ie = _nested_maps_sdfg(ScheduleType.CPU_Multicore, ScheduleType.Sequential)
    assert not is_gpu_resident_map(state, ie)


# Reproducer: Canonicalization + vectorization: Symm BLAS lift, WCR nested-reduction fix, pow/ipow cleanup (9b80c9ac52)
def test_mark_tile_dims_skips_host_map_under_gpu_gate():
    """With ``require_gpu_resident``, a host innermost map produces no tile spec;
    without the gate, the same map tiles normally."""
    sdfg, state, me = _single_map_sdfg(ScheduleType.Sequential)
    assert MarkTileDims(widths=(2,), require_gpu_resident=True).apply_pass(sdfg, {}) is None
    specs = MarkTileDims(widths=(2,), require_gpu_resident=False).apply_pass(sdfg, {})
    assert specs is not None and me in specs


# Reproducer: Canonicalization + vectorization: Symm BLAS lift, WCR nested-reduction fix, pow/ipow cleanup (9b80c9ac52)
def test_mark_tile_dims_tiles_gpu_resident_maps():
    """The gate keeps a GPU_Device map and a Sequential-under-GPU inner map."""
    sdfg, state, me = _single_map_sdfg(ScheduleType.GPU_Device)
    specs = MarkTileDims(widths=(2,), require_gpu_resident=True).apply_pass(sdfg, {})
    assert specs is not None and me in specs

    sdfg2, state, oe, ie = _nested_maps_sdfg(ScheduleType.GPU_Device, ScheduleType.Sequential)
    specs2 = MarkTileDims(widths=(2,), require_gpu_resident=True).apply_pass(sdfg2, {})
    assert specs2 is not None and ie in specs2  # inner sequential map, tiled (device-resident)


# Reproducer: no map was marked, the pipeline dropped the empty result, and the stride pass then selected the map itself
def test_an_even_run_leaves_the_only_map_alone_when_it_is_shorter_than_a_tile():
    """The only map stays scalar when the marking pass leaves it out: 4 iterations under a block tile of 8 lanes."""
    sdfg, state, entry = _single_map_sdfg(ScheduleType.Sequential)
    for desc in sdfg.arrays.values():
        desc.dtype = dace.float64
    (tasklet,) = [node for node in state.nodes() if isinstance(node, dace.nodes.Tasklet)]
    tasklet.code.as_string = "out = inp + inp"
    entry.map.range = dace.subsets.Range([(0, 3, 1)])
    VectorizeMultiDim(VectorizeConfig(widths=(8,), assume_even=True), even_widths=(8,)).apply_pass(sdfg, {})
    found = [node for node, parent in sdfg.all_nodes_recursive()]
    assert [str(step) for n in found if isinstance(n, dace.nodes.MapEntry) for begin, end, step in n.map.range] == ["1"]
    assert not any(isinstance(node, EMITTABLE_TILE_NODE_TYPES) for node in found)
    target = np.zeros(8)
    sdfg(A=np.arange(8.0), B=target)
    assert target.tolist() == [0, 2, 4, 6, 0, 0, 0, 0]


if __name__ == "__main__":
    test_gpu_device_map_is_resident()
    test_host_map_is_not_resident()
    test_sequential_inner_with_gpu_parent_is_resident()
    test_sequential_inner_without_gpu_parent_is_not_resident()
    test_mark_tile_dims_skips_host_map_under_gpu_gate()
    test_mark_tile_dims_tiles_gpu_resident_maps()
    test_an_even_run_leaves_the_only_map_alone_when_it_is_shorter_than_a_tile()
    print("ok")
