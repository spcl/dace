# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``GPUAuto`` keeps vector partials only for the folds the device vector types have. The runtime defines ``+`` and
``*`` for them, and ``max`` and ``min`` for floating point only, so any other fold over a vector does not compile."""

import numpy as np
import pytest

import dace
from dace.libraries.standard.nodes.reduce import ExpandReduceGPUAuto

SIZE = 64
FOLDS = {
    "sum": ("lambda a, b: a + b", np.add),
    "max": ("lambda a, b: max(a, b)", np.maximum),
    "min": ("lambda a, b: min(a, b)", np.minimum),
    "bitand": ("lambda a, b: a & b", np.bitwise_and),
    "bitor": ("lambda a, b: a | b", np.bitwise_or),
    "bitxor": ("lambda a, b: a ^ b", np.bitwise_xor),
}
INTEGERS = [dace.int32, dace.uint32, dace.int64, dace.uint64]
#: (fold, type, whether its partials are vectors)
CASES = [(fold, dtype, fold == "sum") for fold in FOLDS for dtype in INTEGERS]
CASES += [(fold, dtype, True) for fold in ("sum", "max", "min") for dtype in (dace.float32, dace.float64)]


def whole_reduction(fold: str, dtype: dace.typeclass) -> dace.SDFG:
    sdfg = dace.SDFG(f"vector_partials_{fold}_{dtype.to_string()}")
    sdfg.add_array("A", [SIZE], dtype, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("B", [1], dtype, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    wcr = FOLDS[fold][0]
    identity = dace.dtypes.reduction_identity(dtype, dace.frontend.operations.detect_reduction_type(wcr))
    node = state.add_reduce(wcr, None, identity)
    node.implementation = "GPUAuto"
    state.add_edge(state.add_read("A"), None, node, "_in", dace.Memlet(f"A[0:{SIZE}]"))
    state.add_edge(node, "_out", state.add_write("B"), None, dace.Memlet("B[0]"))
    return sdfg


@pytest.mark.parametrize("fold,dtype,vectors", CASES)
def test_partials_are_vectors_only_for_folds_the_vector_types_have(fold, dtype, vectors):
    sdfg = whole_reduction(fold, dtype)
    (state,) = sdfg.states()
    (node,) = (n for n in state.nodes() if isinstance(n, dace.nodes.LibraryNode))
    expanded = ExpandReduceGPUAuto.expansion(node, state, sdfg)
    partials = {name for name, desc in expanded.arrays.items() if isinstance(desc.dtype, dace.dtypes.vector)}
    assert partials == ({"acc_vec"} if vectors else set())


@pytest.mark.parametrize("backend,distances", [("cuda", [1, 2, 4, 8, 16]), ("hip", [1, 2, 4, 8, 16, 32])])
def test_the_lanes_of_a_warp_fold_by_shuffles_in_the_graph(backend, distances):
    """Each step shuffles the partial of the lane ``distance`` away and folds it with the node's own reduction."""
    sdfg = whole_reduction("sum", dace.float64)
    (state,) = sdfg.states()
    (node,) = (n for n in state.nodes() if isinstance(n, dace.nodes.LibraryNode))
    with dace.config.set_temporary("compiler", "cuda", "backend", value=backend):
        expanded = ExpandReduceGPUAuto.expansion(node, state, sdfg)
    shuffles = [
        (n, parent)
        for n, parent in expanded.all_nodes_recursive()
        if isinstance(n, dace.nodes.Tasklet) and n.label == "warp_shuffle"
    ]
    codes = [n.code.as_string.strip() for n, parent in shuffles]
    assert codes == [f"__other = dace::warp_shfl_xor(__mine, {distance});" for distance in distances]
    for n, parent in shuffles:
        (fold,) = parent.out_edges(n)
        assert fold.dst.data == "acc" and fold.data.wcr is not None


@pytest.mark.gpu
@pytest.mark.parametrize("fold,dtype,vectors", CASES)
def test_a_whole_device_reduction_matches_numpy(fold, dtype, vectors):
    import cupy

    low = 0 if dtype in (dace.uint32, dace.uint64) else -1000
    values = np.random.default_rng(7).integers(low, 1000, SIZE).astype(dtype.type)
    out = cupy.full(1, 77, dtype=dtype.type)
    whole_reduction(fold, dtype)(A=cupy.asarray(values), B=out)
    assert out.get()[0] == FOLDS[fold][1].reduce(values)


if __name__ == "__main__":
    for case in CASES:
        test_partials_are_vectors_only_for_folds_the_vector_types_have(*case)
        test_a_whole_device_reduction_matches_numpy(*case)
