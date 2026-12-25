# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A linear algebra node in a GPU kernel adds its result to an output that all iterations of the kernel share."""

import numpy as np
import pytest

import dace
from dace.libraries.blas import Dot
from dace.libraries.blas.nodes.gemm import Gemm
from dace.libraries.blas.nodes.gemv import Gemv
from dace.sdfg import nodes

BATCH = 40
M, K, N = 5, 6, 7
SYMBOLIC = {M: "M", K: "K", N: "N"}
#: node, the shapes of its two operands, their connectors, the output connector and the shape of the output
NODES = {
    "dot": (Dot, {"_x": (K,), "_y": (K,)}, "_result", (1,)),
    "gemv": (Gemv, {"_A": (M, K), "_x": (K,)}, "_y", (M,)),
    "gemm": (Gemm, {"_a": (M, K), "_b": (K, N)}, "_c", (M, N)),
}
#: Where the node is in the kernel -> the storage of its scratch result
PLACES = {
    "whole_block": dace.StorageType.GPU_Shared,
    "sequential": dace.StorageType.Register,
    "in_thread_block_map": dace.StorageType.Register,
    "beside_thread_block_map": dace.StorageType.GPU_Shared,
    "into_registers": dace.StorageType.Register,
    "run_time_size": dace.StorageType.GPU_Global,
}


def whole(name: str, shape: tuple[int | str, ...], *leading: str, **kwargs) -> dace.Memlet:
    return dace.Memlet(f"{name}[{', '.join([*leading, *(f'0:{size}' for size in shape)])}]", **kwargs)


def summed_over_a_kernel(case: str, place: str, implementation: str = "pure") -> dace.SDFG:
    """``for b in kernel: O += node(P[b], Q[b])``, with the node at ``place`` in the kernel."""
    node_type, operands, out_conn, out_shape = NODES[case]
    sdfg = dace.SDFG(f"wcr_in_kernel_{case}_{place}_{implementation.split()[0]}")
    if place == "run_time_size":
        operands = {conn: tuple(SYMBOLIC[size] for size in shape) for conn, shape in operands.items()}
        out_shape = tuple(SYMBOLIC.get(size, size) for size in out_shape)
        for symbol in SYMBOLIC.values():
            sdfg.add_symbol(symbol, dace.int64)
    device = dace.StorageType.GPU_Global
    state = sdfg.add_state()
    entry, leave = state.add_map("batch", {"b": f"0:{BATCH}"}, schedule=dace.ScheduleType.GPU_Device)
    entries, exits, leading = [entry], [leave], ["b"]
    if place == "in_thread_block_map":
        inner, inner_exit = state.add_map("lanes", {"t": "0:4"}, schedule=dace.ScheduleType.GPU_ThreadBlock)
        entries, exits, leading = [entry, inner], [inner_exit, leave], ["b", "t"]
    elif place == "beside_thread_block_map":
        sdfg.add_array("count", [BATCH, 32], dace.float64, device)
        inner, inner_exit = state.add_map("lanes", {"t": "0:32"}, schedule=dace.ScheduleType.GPU_ThreadBlock)
        mark = state.add_tasklet("mark", {}, {"out"}, "out = b + t")
        state.add_nedge(entry, inner, dace.Memlet())
        state.add_nedge(inner, mark, dace.Memlet())
        written = dace.Memlet("count[b, t]")
        state.add_memlet_path(mark, inner_exit, leave, state.add_write("count"), src_conn="out", memlet=written)
    node = node_type(case)
    node.implementation = implementation
    if place == "sequential":
        node.schedule = dace.ScheduleType.Sequential
    state.add_node(node)
    for name, (connector, shape) in zip("PQ", operands.items()):
        sdfg.add_array(name, [BATCH, *([4] if len(leading) == 2 else []), *shape], dace.float64, device)
        read = whole(name, shape, *leading)
        state.add_memlet_path(state.add_read(name), *entries, node, dst_conn=connector, memlet=read)
    sdfg.add_array("O", out_shape, dace.float64, device)
    added = whole("O", out_shape, wcr="lambda x, y: x + y")
    if place == "into_registers":
        sdfg.add_transient("own", out_shape, dace.float64, dace.StorageType.Register)
        zero, own = state.add_access("own"), state.add_access("own")
        elements = ["out"] if out_shape == (1,) else [f"out{list(i)}" for i in np.ndindex(out_shape)]
        init = state.add_tasklet("zero", {}, {"out"}, "\n".join(f"{element} = 0" for element in elements))
        state.add_nedge(entry, init, dace.Memlet())
        state.add_edge(init, "out", zero, None, whole("own", out_shape))
        state.add_nedge(zero, node, dace.Memlet())
        state.add_edge(node, out_conn, own, None, whole("own", out_shape, wcr="lambda x, y: x + y"))
        added.other_subset = dace.subsets.Range.from_array(sdfg.arrays["own"])
        state.add_memlet_path(own, *exits, state.add_write("O"), memlet=added)
    else:
        state.add_memlet_path(node, *exits, state.add_write("O"), src_conn=out_conn, memlet=added)
    sdfg.validate()
    return sdfg


@pytest.mark.parametrize("place", PLACES)
@pytest.mark.parametrize("case", NODES)
def test_the_threads_that_fill_the_scratch_can_all_see_it(case: str, place: str) -> None:
    sdfg = summed_over_a_kernel(case, place)
    sdfg.expand_library_nodes()
    if case == "dot" and place == "run_time_size":
        assert sdfg.arrays["O_unfolded"].storage == dace.StorageType.GPU_Shared  # one element, whatever the length
        return
    scratch = "own_unfolded" if place == "into_registers" else "O_unfolded"
    assert sdfg.arrays[scratch].storage == PLACES[place]
    maps = [n.map for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry)]
    fold = next(m for m in maps if m.label == f"{case}_fold")
    on_each_thread = PLACES[place] == dace.StorageType.Register
    assert fold.schedule == (dace.ScheduleType.Sequential if on_each_thread else dace.ScheduleType.GPU_ThreadBlock)
    assert fold.schedule in {m.schedule for m in maps if m.label not in ("batch", "lanes", fold.label)}


def test_a_block_collective_is_refused_where_each_thread_runs_the_node() -> None:
    sdfg = summed_over_a_kernel("dot", "in_thread_block_map", "CUDA (block strided)")
    with pytest.raises(NotImplementedError, match="cannot run on each thread"):
        sdfg.expand_library_nodes()


@pytest.mark.gpu
@pytest.mark.parametrize(
    "case, place, implementation",
    [
        *((case, "whole_block", "pure") for case in NODES),
        *((case, "whole_block", "CUDA (block strided)") for case in NODES),
        ("gemv", "beside_thread_block_map", "pure"),
        ("gemm", "sequential", "pure"),
        ("gemm", "in_thread_block_map", "pure"),
        ("gemm", "into_registers", "pure"),
        ("gemm", "run_time_size", "pure"),
    ],
)
def test_every_iteration_adds_its_result(case: str, place: str, implementation: str) -> None:
    cupy = pytest.importorskip("cupy")
    sdfg = summed_over_a_kernel(case, place, implementation)
    sizes = {"M": M, "K": K, "N": N} if place == "run_time_size" else {}
    shapes = {
        name: [int(dace.symbolic.evaluate(size, sizes)) for size in desc.shape]
        for name, desc in sdfg.arrays.items()
        if not desc.transient
    }
    data = {name: np.random.default_rng(i).random(shape) for i, (name, shape) in enumerate(shapes.items())}
    device = {name: cupy.asarray(value) for name, value in data.items()}
    subscripts = {"dot": "...k,...k->...", "gemv": "...mk,...k->...m", "gemm": "...mk,...kn->...mn"}[case]
    product = np.einsum(subscripts, data["P"], data["Q"])
    expected = data["O"] + product.reshape(-1, *NODES[case][3]).sum(axis=0)
    sdfg(**device, **sizes)
    np.testing.assert_allclose(cupy.asnumpy(device["O"]), expected, rtol=1e-12)


if __name__ == "__main__":
    pytest.main([__file__])
