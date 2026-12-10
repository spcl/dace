# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The GPU vectorizer tiles only maps that run in a GPU kernel. A map the offload left on the host (sgs_pcg's masked
row sum in its sequential sweep) was split and nested by the tile passes that select through the shared gate, though
MarkTileDims refused to tile it, and its body got device tile ops that no host code can run: the Triton backend
refused "library node '_nnr_seed_const_bcast' outside a tile kernel was not expanded"."""

import dace
from dace.sdfg import nodes
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeGPUMultiDim

N, NNZ = dace.symbol("N"), dace.symbol("NNZ")


@dace.program
def lower_sweep(
    indptr: dace.int64[N + 1], idx: dace.int64[NNZ], data: dace.float64[NNZ], r: dace.float64[N], y: dace.float64[N]
):
    for i in range(N):
        s = r[i]
        for k in range(indptr[i], indptr[i + 1]):
            j = idx[k]
            if j < i:
                s = s - data[k] * y[j]
        y[i] = s


def row_sum_maps(sdfg: dace.SDFG) -> list[nodes.MapEntry]:
    return [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry)]


def test_a_host_map_gets_no_device_tile_ops():
    sdfg = lower_sweep.to_sdfg(simplify=True)
    # Not offloaded: the row sum stays a host map over the row, as sgs_pcg's offload leaves it
    canonicalize(sdfg, target="gpu")
    maps = row_sum_maps(sdfg)
    assert len(maps) == 1, [m.map.label for m in maps]
    maps[0].map.schedule = dace.ScheduleType.Sequential

    VectorizeGPUMultiDim(VectorizeConfig(widths=(4,), tile_programs=True)).apply_pass(sdfg, {})

    maps = row_sum_maps(sdfg)
    assert len(maps) == 1, f"the host map was split: {[m.map.label for m in maps]}"
    assert all(str(step) == "1" for _, _, step in maps[0].map.range)
    tile_ops = [
        n.label
        for n, _ in sdfg.all_nodes_recursive()
        if isinstance(n, nodes.LibraryNode) and type(n).__module__.startswith("dace.libraries.tileops")
    ]
    assert tile_ops == []


if __name__ == "__main__":
    test_a_host_map_gets_no_device_tile_ops()
