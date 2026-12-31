# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A per-row reduction inside a host loop survives the GPU vectorizer (CloudSC fluxes).

Canonicalizing for the GPU lowers ``acc += a[jl, jm]`` to a ``Reduce`` over a row view ``x[0:M]`` and a
copy of the result into a length-1 output ``y``, both inside a nested SDFG. Widening that nested SDFG's
boundary to the outer arrays used to keep ``Reduce.axes == [0]`` (now the length-1 row dim of
``a[jl, 0:M]``, so the reduce became a copy) and to leave the copy's implicit destination at ``s[0]``.
"""

import numpy as np
import pytest

import dace
from dace.libraries.standard.nodes.reduce import Reduce
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import offload_to_gpu
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeGPUMultiDim

L, M = dace.symbol("L"), dace.symbol("M")


@dace.program
def row_sums(a: dace.float64[L, M], s: dace.float64[L]):
    for jl in dace.map[0:L]:
        acc = 0.0
        for jm in range(M):
            acc = acc + a[jl, jm]
        s[jl] = acc


def vectorized_row_sums() -> dace.SDFG:
    sdfg = row_sums.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True, target="gpu")
    offload_to_gpu(sdfg)
    VectorizeGPUMultiDim(VectorizeConfig(widths=(2,))).apply_pass(sdfg, {})
    sdfg.validate()
    return sdfg


def test_the_reduce_keeps_reducing_the_row_after_widening():
    sdfg = vectorized_row_sums()
    reduces = [(n, st) for n, st in sdfg.all_nodes_recursive() if isinstance(n, Reduce)]
    assert reduces
    for node, state in reduces:
        (edge,) = state.in_edges(node)
        extents = edge.data.subset.size()
        # Under the No-View contract the input keeps its full rank (``a[i, 0:M]``), so a reduced axis may have
        # extent 1; what must hold is that the row axis, every axis wider than 1, is still reduced.
        wide = [axis for axis, extent in enumerate(extents) if extent != 1]
        assert wide and (node.axes is None or set(wide) <= set(node.axes)), (str(edge.data), node.axes)


def test_the_result_lands_on_its_row():
    """Each row's result is written to ``s[jl]``: a write of a fixed number of elements names the row it lands on."""
    sdfg = vectorized_row_sums()
    writes = [
        e.data.subset
        for e, _ in sdfg.all_edges_recursive()
        if isinstance(e.data, dace.Memlet)
        and e.data.data == "s"
        and isinstance(e.dst, (dace.nodes.AccessNode, dace.nodes.ExitNode))
    ]
    rows = [subset for subset in writes if subset is not None and not dace.symbolic.issymbolic(subset.num_elements())]
    assert rows and all(subset.free_symbols for subset in rows), [str(subset) for subset in writes]


# Reproducer: the Reduce in the kernel got the GPU_Device schedule of a host-level one, so its expansion nested a kernel
# in the kernel ("GPU code generation does not implement ScheduleType.GPU_Device maps nested in a kernel")
def test_the_reduce_in_a_kernel_expands_to_device_code_of_that_kernel():
    sdfg = vectorized_row_sums()

    assert sdfg.generate_code()


@pytest.mark.gpu
def test_row_sums_on_the_device():
    import cupy

    sdfg = vectorized_row_sums()
    a = np.random.default_rng(0).random((33, 5))
    s = cupy.zeros(33)
    sdfg(a=cupy.asarray(a), s=s, L=33, M=5)
    np.testing.assert_allclose(s.get(), a.sum(axis=1), rtol=1e-12)


if __name__ == "__main__":
    test_the_reduce_keeps_reducing_the_row_after_widening()
    test_the_result_lands_on_its_row()
    test_the_reduce_in_a_kernel_expands_to_device_code_of_that_kernel()
    test_row_sums_on_the_device()
