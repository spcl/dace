# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A row map holding work that leaves it beside a column map becomes one kernel per part on GPU, not a host loop of
launches."""

import numpy as np
import pytest

import dace
from dace import dtypes
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.canonicalize.finalize import finalize_for_target, offload_to_gpu
from dace.transformation.passes.canonicalize.pipeline import canonicalize

N, M = dace.symbol("N"), dace.symbol("M")


@dace.program
def row_work_beside_columns(y: dace.float64[N], s: dace.float64[N], a: dace.float64[N, M], c: dace.float64[N, M]):
    for i in range(N):
        s[i] = y[i] + 1.0
        if y[i] > 0.0:
            for j in range(M):
                c[i, j] = a[i, j] * 2.0


def gpu_sdfg() -> dace.SDFG:
    sdfg = row_work_beside_columns.to_sdfg(simplify=True)
    canonicalize(sdfg, target="gpu", validate=True)
    offload_to_gpu(sdfg)
    finalize_for_target(sdfg, "gpu", validate=True)
    return sdfg


def test_row_work_beside_a_column_map_becomes_two_kernels():
    """The guard's prep ``y_index = y[i]`` sinks into the column kernel and the row work gets its own: the row map
    was a host loop launching two kernels per row."""
    sdfg = gpu_sdfg()
    assert not any(isinstance(r, LoopRegion) for r in sdfg.all_control_flow_regions(recursive=True))
    kernels = [
        n
        for n, state in sdfg.all_nodes_recursive()
        if isinstance(n, nodes.MapEntry) and n.map.schedule == dtypes.ScheduleType.GPU_Device
    ]
    assert sorted(len(k.map.params) for k in kernels) == [1, 2], [k.map.params for k in kernels]


@pytest.mark.gpu
def test_row_work_beside_a_column_map_computes_the_same_values():
    import cupy as cp

    sdfg = gpu_sdfg()
    n, m = 37, 300
    rng = np.random.default_rng(4)
    y, a = rng.uniform(-1.0, 1.0, n), rng.random((n, m))
    s, c = cp.zeros(n), cp.full((n, m), 5.0)
    sdfg(y=cp.asarray(y), s=s, a=cp.asarray(a), c=c, N=n, M=m)
    np.testing.assert_allclose(cp.asnumpy(s), y + 1.0)
    np.testing.assert_allclose(cp.asnumpy(c), np.where(y[:, None] > 0.0, 2.0 * a, 5.0))


def inner_map_fed_only_by_prep() -> dace.SDFG:
    sdfg = dace.SDFG("fission_inner_map_fed_only_by_prep")
    sdfg.add_array("r", [N], dace.float64)
    sdfg.add_array("c", [N, M], dace.float64)
    sdfg.add_scalar("s", dace.float64, transient=True)
    state = sdfg.add_state()
    outer, outer_exit = state.add_map("rows", {"i": "0:N"})
    inner, inner_exit = state.add_map("cols", {"j": "0:M"})
    # Row work that leaves the map, reading nothing
    leave = state.add_tasklet("leave", {}, {"o": None}, "o = 2.0 * i")
    state.add_nedge(outer, leave, dace.Memlet())
    state.add_memlet_path(leave, outer_exit, state.add_write("r"), src_conn="o", memlet=dace.Memlet("r[i]"))
    # The inner map's only link to the row map is the prep it reads
    prep = state.add_tasklet("prep", {}, {"o": None}, "o = 1.0 * i")
    state.add_nedge(outer, prep, dace.Memlet())
    scalar = state.add_access("s")
    state.add_edge(prep, "o", scalar, None, dace.Memlet("s[0]"))
    body = state.add_tasklet("body", {"v": None}, {"o": None}, "o = v + j")
    state.add_memlet_path(scalar, inner, body, dst_conn="v", memlet=dace.Memlet("s[0]"))
    state.add_memlet_path(
        body, inner_exit, outer_exit, state.add_write("c"), src_conn="o", memlet=dace.Memlet("c[i, j]")
    )
    return sdfg


def test_an_inner_map_fed_only_by_sunk_prep_stays_in_its_row_map():
    # Reproducer (E1 GPU canon, stockham_fft): sinking the prep cut the inner map's only edge from the row map, so
    # it left the scope, fission isolated its output and the offload hit StopIteration walking the memlet tree
    from dace.transformation.passes.gpu_specialization.fission_imperfect_kernels import FissionImperfectKernels

    sdfg = inner_map_fed_only_by_prep()
    sdfg.validate()
    assert FissionImperfectKernels().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    r, c = np.zeros(5), np.zeros((5, 4))
    sdfg(r=r, c=c, N=5, M=4)
    np.testing.assert_allclose(r, 2.0 * np.arange(5))
    np.testing.assert_allclose(c, np.arange(5)[:, None] + np.arange(4)[None, :])


if __name__ == "__main__":
    test_row_work_beside_a_column_map_becomes_two_kernels()
    test_row_work_beside_a_column_map_computes_the_same_values()
    test_an_inner_map_fed_only_by_sunk_prep_stays_in_its_row_map()
