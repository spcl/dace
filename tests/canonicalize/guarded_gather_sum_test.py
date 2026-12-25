# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""ICON velocity tendencies' ``z_w_concorr_mc``: a sum over the three edges of a cell, gathered through index arrays under
``istep == 1``, is one fill and one kernel on the GPU, with no array between them."""

import numpy as np
import pytest

import dace
from dace import data
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.canonicalize.pipeline import RECOMPOSE, canonicalize, stage_labels
from dace.transformation.passes.finalize.finalize import offload_to_gpu

B, E, L, Q = (dace.symbol(name, dtype=dace.int64, positive=True) for name in ("B", "E", "L", "Q"))
istep = dace.symbol("istep", dtype=dace.int64)


@dace.program
def guarded_gather_sum(
    values: dace.float64[E, L, Q],
    blk: dace.int64[3, B, Q],
    idx: dace.int64[3, B, Q],
    weight: dace.float64[B, 3, Q],
    out: dace.float64[B, L, Q],
):
    """The nest as the recompose stage gets it: each map holds the guard."""
    for i0, jk, i1 in dace.map[0:B, 0:L, 0:Q]:
        if istep == 1:
            out[i0, jk, i1] = 0.0
    for jk in dace.map[1:L]:
        acc = np.empty((B, Q), np.float64)
        for i0, i1 in dace.map[0:B, 0:Q]:
            if istep == 1:
                acc[i0, i1] = 0.0
        for n in dace.map[0:3]:
            gathered = np.empty((B, Q), np.float64)
            for i0, i1 in dace.map[0:B, 0:Q]:
                if istep == 1:
                    gathered[i0, i1] = values[blk[n, i0, i1], jk, idx[n, i0, i1]]
            for i0, i1 in dace.map[0:B, 0:Q]:
                if istep == 1:
                    acc[i0, i1] += weight[i0, n, i1] * gathered[i0, i1]
        if istep == 1:
            out[:, jk, :] = acc


def recomposed(name: str) -> dace.SDFG:
    sdfg = guarded_gather_sum.to_sdfg(simplify=True)
    sdfg.name = name
    labels = stage_labels("gpu")
    return canonicalize(sdfg, target="gpu", stages=labels[labels.index(RECOMPOSE) :])


def check_values(sdfg: dace.SDFG, step: int, place=np.asarray, fetch=np.asarray) -> None:
    rng = np.random.default_rng(20261224)
    b, e, levels, q = 3, 4, 9, 70
    values, weight = rng.random((e, levels, q)), rng.random((b, 3, q))
    blk, idx = rng.integers(0, e, (3, b, q)), rng.integers(0, q, (3, b, q))
    out = np.full((b, levels, q), 7.0)
    expected = out.copy()
    if step == 1:
        expected[:] = 0
        for level in range(1, levels):
            expected[:, level] = sum(weight[:, n] * values[blk[n], level, idx[n]] for n in range(3))
    values, blk, idx, weight, out = (place(array) for array in (values, blk, idx, weight, out))
    sdfg(values=values, blk=blk, idx=idx, weight=weight, out=out, B=b, E=e, L=levels, Q=q, istep=step)
    np.testing.assert_allclose(fetch(out), expected, rtol=1e-13)


def test_a_guarded_gather_sum_is_one_fill_and_one_kernel():
    """Reproducer (12-24): the sum was four kernels per level under a host loop, with the arrays ``acc`` and
    ``gathered`` between them."""
    sdfg = recomposed("guarded_gather_sum_structure")
    offload_to_gpu(sdfg, validate=True)
    maps = [node.map for node, unused in sdfg.all_nodes_recursive() if isinstance(node, nodes.MapEntry)]
    assert sum(m.schedule == dace.ScheduleType.GPU_Device for m in maps) == 2
    assert not [region for region in sdfg.all_control_flow_regions(recursive=True) if isinstance(region, LoopRegion)]
    device_copies = {f"{name}_gpu" for name in ("values", "blk", "idx", "weight", "out")}
    buffers = [
        name
        for unused, name, desc in sdfg.arrays_recursive()
        if desc.transient and isinstance(desc, data.Array) and desc.total_size != 1 and name not in device_copies
    ]
    assert buffers == []


@pytest.mark.parametrize("step", [1, 2])
def test_the_whole_pipeline_takes_guards_in_every_element(step: int):
    """Reproducer (12-25): the arm without the guard kept the map that fills ``gathered``, read by the guard alone. Its
    exit had no edge, and the next validation failed."""
    sdfg = guarded_gather_sum.to_sdfg(simplify=True)
    sdfg.name = f"guarded_gather_sum_whole_{step}"
    canonicalize(sdfg, target="cpu", validate=True)
    check_values(sdfg, step)


@pytest.mark.gpu
@pytest.mark.parametrize("step", [1, 2])
def test_a_guarded_gather_sum_computes_what_numpy_does(step: int):
    import cupy as cp

    sdfg = recomposed(f"guarded_gather_sum_values_{step}")
    offload_to_gpu(sdfg, validate=True)
    # The arguments of an offloaded program live on the device
    check_values(sdfg, step, cp.asarray, cp.asnumpy)
