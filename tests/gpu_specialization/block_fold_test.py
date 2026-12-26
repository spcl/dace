# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A kernel whose block folds a wide reduction (``OwnerAxesToThreads.reduce_across_block``, QE ``vexx_k``'s
``contrib = sum(qr * weight, axis=(1, 2))``): the fold reads a register accumulator of the output's rank, a kernel that
stores more than its accumulations keeps its per-thread loop, and no kernel fuses into one split into lanes."""

import numpy as np
import pytest

import dace
from dace.codegen import cpf
from dace.codegen.python.prepare import require_python_tasklets
from dace.libraries.standard import Reduce
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.dataflow.map_fusion_vertical import MapFusionVertical
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import finalize_for_target, offload_to_gpu
from dace.transformation.passes.gpu_specialization.owner_axes_to_threads import OwnerAxesToThreads

A, H, B, N = (dace.symbol(s, dtype=dace.int64) for s in ("A", "H", "B", "N"))


@dace.program
def box_sums(Q: dace.float64[A, H, H, B], W: dace.float64[A, H, H], out: dace.float64[A, B]):
    src = Q * W[:, :, :, None]
    for k0 in range(A):
        for k3 in range(B):
            out[k0, k3] = 0
            for j1 in range(H):
                for j2 in range(H):
                    out[k0, k3] = out[k0, k3] + src[k0, j1, j2, k3]


@dace.program
def box_sums_onto(Q: dace.float64[A, H, H, B], W: dace.float64[A, H, H], out: dace.float64[A, B]):
    src = Q * W[:, :, :, None]
    for k0 in range(A):
        for k3 in range(B):
            for j1 in range(H):
                for j2 in range(H):
                    out[k0, k3] = out[k0, k3] + src[k0, j1, j2, k3]


@dace.program
def stored_column_sums(S: dace.float64[A, B], E: dace.float64[A], src: dace.float64[A, B], out: dace.float64[B]):
    src[:] = S * E[:, None]
    for k1 in range(B):
        out[k1] = 0
        for j0 in range(A):
            out[k1] = out[k1] + src[j0, k1]


@dace.program
def gathered_sums_onto(f: dace.float64[N], tab: dace.int64[A, B], sign: dace.float64[B, A], out: dace.float64[A]):
    for c in range(A):
        for v in range(B):
            out[c] += f[tab[c, v]] * sign[v, c]


@dace.program
def two_kernels(X: dace.float64[N], Y: dace.float64[N, 32]):
    tmp = np.empty((N,), dace.float64)
    for i in dace.map[0:N]:
        tmp[i] = 2.0 * X[i]
    for b in dace.map[0:N]:
        for t in dace.map[0:32]:
            Y[b, t] = tmp[b] + t


def offloaded(program) -> dace.SDFG:
    sdfg = program.to_sdfg(simplify=True)
    canonicalize(sdfg, target="gpu")
    offload_to_gpu(sdfg)
    finalize_for_target(sdfg, "gpu", validate=True)
    return sdfg


def folds(sdfg: ControlFlowRegion) -> list[str]:
    """The block folds: a ``Reduce`` over the lanes' partials in shared memory."""
    return [
        n.label
        for n, parent in sdfg.all_nodes_recursive()
        if isinstance(n, Reduce)
        and parent.sdfg.arrays[parent.in_edges(n)[0].data.data].storage == dace.StorageType.GPU_Shared
    ]


def test_a_block_fold_into_a_two_dimensional_output_reads_its_whole_accumulator():
    sdfg = offloaded(box_sums)
    assert folds(sdfg)
    assert cpf.render(sdfg, language="cuda").device_code


def test_a_kernel_storing_its_reduced_operand_keeps_the_per_thread_loop():
    sdfg = offloaded(stored_column_sums)
    assert not folds(sdfg)
    assert cpf.render(sdfg, language="cuda").device_code


# Reproducer: OwnerAxesToThreads wrote the block fold as a C++ tasklet of its own (``double __total; ...``), and
# SplitTasklets parsed it as Python when AutoSpecializeKernels vectorized another kernel of the program.
def test_the_block_fold_is_a_reduce_and_leaves_no_cpp_tasklet():
    sdfg = offloaded(box_sums)
    assert folds(sdfg)
    assert not [
        n.label
        for n, parent in sdfg.all_nodes_recursive()
        if isinstance(n, dace.nodes.Tasklet) and n.code.language != dace.Language.Python
    ]


# Reproducer: the lanes of mesh_scatter gather through an index, so their body is a nested SDFG. Its accumulation counted
# as one beside the fold, the fold took ``pure``, and all 256 threads ran ``out[c] = out[c] + total`` unguarded.
def test_a_fold_beside_lanes_with_a_nested_body_is_one_block_collective():
    sdfg = offloaded(gathered_sums_onto)
    assert folds(sdfg)
    code = cpf.render(sdfg, language="cuda").device_code
    assert code.count("BlockReduce<") == len(folds(sdfg))


# Reproducer: with no thread-block lowering, the fold ran whole on all 256 threads, each updating ``out[i]``.
@pytest.mark.parametrize(
    "folded, wcr", [("slots[0:8, 0:32]", "lambda a, b: a + b"), ("slots[0, 0:32]", "lambda a, b: a + 2 * b")]
)
def test_a_fold_without_a_block_lowering_beside_a_thread_block_map_is_refused(folded: str, wcr: str):
    sdfg = dace.SDFG("fold_on_every_thread")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("slots", [8, 32], dace.float64, storage=dace.StorageType.GPU_Shared, transient=True)
    sdfg.add_array("out", ["N"], dace.float64, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    kernel, kernel_exit = state.add_map("kernel", {"i": "0:N"}, schedule=dace.ScheduleType.GPU_Device)
    lanes, lanes_exit = state.add_map("lanes", {"a": "0:8", "b": "0:32"}, schedule=dace.ScheduleType.GPU_ThreadBlock)
    fill = state.add_tasklet("fill", {}, {"slot"}, "slot = a + b")
    slots = state.add_access("slots")
    fold = state.add_reduce(wcr, None, None)
    state.add_nedge(kernel, lanes, dace.Memlet())
    state.add_nedge(lanes, fill, dace.Memlet())
    state.add_memlet_path(fill, lanes_exit, slots, src_conn="slot", memlet=dace.Memlet("slots[a, b]"))
    state.add_edge(slots, None, fold, "_in", dace.Memlet(folded))
    state.add_memlet_path(fold, kernel_exit, state.add_write("out"), src_conn="_out", memlet=dace.Memlet("out[i]"))
    with pytest.raises(ValueError, match="every thread of the block"):
        sdfg.expand_library_nodes()


@dace.program
def near_sums(x: dace.float64[A, B, N], w: dace.float64[H], out: dace.float64[A, B, N]):
    for i in range(A):
        for j in range(B):
            for k in range(N):
                for r in range(H):
                    out[i, j, k] = out[i, j, k] + w[r] * x[max(i - r, 0), j, k]


def arms(sdfg: dace.SDFG) -> dict[bool, ControlFlowRegion]:
    """The two versions of a kernel, by whether a block or a thread serves an owner."""
    [versions] = [
        block
        for block in sdfg.all_control_flow_blocks(recursive=True)
        if isinstance(block, ConditionalBlock) and "_by_owners" in block.label
    ]
    return {condition is not None: branch for condition, branch in versions.branches}


# Reproducer: a stencil's sum over R neighbours took the block form because nothing bounds R, one block of 256 threads
# per grid point (vector_stencil_4d on an RTX: 2061 ms, 12 ms in 1.1.10)
@pytest.mark.parametrize("program", [near_sums, box_sums])
def test_the_run_decides_between_a_block_and_a_thread_per_owner(program):
    sdfg = offloaded(program)
    found = arms(sdfg)
    assert {block: bool(folds(branch)) for block, branch in found.items()} == {True: True, False: False}
    [condition] = [c.as_string for c, _ in found[True].parent_graph.branches if c is not None]
    test = dace.symbolic.pystr_to_symbolic(condition)

    def by_block(**sizes: int) -> bool:
        return bool(test.subs({s: sizes[str(s)] for s in test.free_symbols}))

    few, many, short, long = 8, 4096, 2, 4096
    assert by_block(A=few, B=few, N=few, H=long)
    assert not by_block(A=few, B=few, N=few, H=short)
    assert not by_block(A=many, B=many, N=many, H=long)


def test_the_versions_of_a_kernel_in_a_loop_have_their_own_buffer():
    """Reproducer (never remove): the copy of the state was asked for the buffers a loop carries before it had an SDFG
    to look them up in."""
    device = {"schedule": dace.ScheduleType.GPU_Device, "external_edges": True}
    sdfg = dace.SDFG("row_sums_in_a_loop")
    for name in ("N", "H"):
        sdfg.add_symbol(name, dace.int64)
    sdfg.add_array("x", ["N", "H"], dace.float64, storage=dace.StorageType.GPU_Global)
    for name in ("sums", "last"):
        sdfg.add_array(name, ["N"], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_transient("kept", ["N"], dace.float64, storage=dace.StorageType.GPU_Global)
    steps = LoopRegion("steps", "k < 2", "k", "k = 0", "k = k + 1", sdfg=sdfg)
    sdfg.add_node(steps, is_start_block=True)
    state = steps.add_state("work", is_start_block=True)
    total = dace.Memlet("sums[i]", wcr="lambda a, b: a + b")
    state.add_mapped_tasklet(
        "rows", {"i": "0:N", "r": "0:H"}, {"v": dace.Memlet("x[i, r]")}, "o = v", {"o": total}, **device
    )
    kept = {"kept": state.add_access("kept")}
    state.add_mapped_tasklet(
        "fill", {"i": "0:N"}, {}, "o = i", {"o": dace.Memlet("kept[i]")}, output_nodes=kept, **device
    )
    state.add_nedge(kept["kept"], state.add_write("last"), dace.Memlet("kept[0:N]"))
    sdfg.validate()

    assert OwnerAxesToThreads().apply_pass(sdfg, {})

    sdfg.validate()
    buffers = [
        {
            node.data
            for block in branch.all_control_flow_blocks()
            if isinstance(block, dace.SDFGState)
            for node in block.data_nodes()
            if node.data.startswith("kept")
        }
        for branch in arms(sdfg).values()
    ]
    assert all(buffers) and not buffers[0] & buffers[1], buffers


@pytest.mark.parametrize("lanes", [True, False])
def test_a_kernel_fuses_into_another_only_if_both_or_neither_split_into_lanes(lanes: bool):
    sdfg = two_kernels.to_sdfg(simplify=True)
    for node, parent in sdfg.all_nodes_recursive():
        if isinstance(node, dace.nodes.MapEntry):
            inner = node.map.params == ["t"]
            node.map.schedule = (
                (dace.ScheduleType.GPU_ThreadBlock if lanes else dace.ScheduleType.Sequential)
                if inner
                else dace.ScheduleType.GPU_Device
            )
    assert sdfg.apply_transformations(MapFusionVertical) == (0 if lanes else 1)


@pytest.mark.gpu
def test_a_block_fold_into_a_two_dimensional_output_matches_numpy_on_the_gpu():
    cupy = pytest.importorskip("cupy")
    rng = np.random.default_rng(0)
    Q, W = rng.random((3, 20, 20, 50)), rng.random((3, 20, 20))
    out = cupy.zeros((3, 50))
    offloaded(box_sums)(Q=cupy.asarray(Q), W=cupy.asarray(W), out=out, A=3, H=20, B=50)
    assert np.allclose(cupy.asnumpy(out), np.einsum("aijb,aij->ab", Q, W))


@pytest.mark.gpu
def test_a_block_fold_onto_set_values_keeps_them_on_the_gpu():
    cupy = pytest.importorskip("cupy")
    rng = np.random.default_rng(2)
    Q, W = rng.random((3, 20, 20, 50)), rng.random((3, 20, 20))
    out = cupy.ones((3, 50))
    offloaded(box_sums_onto)(Q=cupy.asarray(Q), W=cupy.asarray(W), out=out, A=3, H=20, B=50)
    assert np.allclose(cupy.asnumpy(out), 1 + np.einsum("aijb,aij->ab", Q, W))


@pytest.mark.gpu
def test_a_gathered_block_fold_adds_its_total_once_on_the_gpu():
    cupy = pytest.importorskip("cupy")
    rng = np.random.default_rng(3)
    f, tab, sign = rng.random(5000), rng.integers(0, 5000, (2000, 700)), rng.random((700, 2000))
    out = cupy.ones(2000)
    offloaded(gathered_sums_onto)(
        f=cupy.asarray(f), tab=cupy.asarray(tab), sign=cupy.asarray(sign), out=out, A=2000, B=700, N=5000
    )
    assert np.allclose(cupy.asnumpy(out), 1 + (f[tab] * sign.T).sum(axis=1))


@pytest.mark.gpu
@pytest.mark.parametrize("terms", [3, 300])
def test_both_versions_of_a_sum_over_neighbours_match_numpy_on_the_gpu(terms: int):
    cupy = pytest.importorskip("cupy")
    rng = np.random.default_rng(3)
    x, w = rng.random((6, 5, 7)), rng.random(terms)
    out = cupy.ones((6, 5, 7))
    offloaded(near_sums)(x=cupy.asarray(x), w=cupy.asarray(w), out=out, A=6, B=5, N=7, H=terms)
    rows = np.maximum(np.arange(6)[:, None] - np.arange(terms)[None, :], 0)
    assert np.allclose(cupy.asnumpy(out), 1 + np.einsum("r,irjk->ijk", w, x[rows]))


@pytest.mark.gpu
def test_a_kernel_storing_its_reduced_operand_matches_numpy_on_the_gpu():
    cupy = pytest.importorskip("cupy")
    rng = np.random.default_rng(1)
    S, E = rng.random((700, 40)), rng.random(700)
    src, out = cupy.zeros((700, 40)), cupy.zeros(40)
    offloaded(stored_column_sums)(S=cupy.asarray(S), E=cupy.asarray(E), src=src, out=out, A=700, B=40)
    assert np.allclose(cupy.asnumpy(src), S * E[:, None])
    assert np.allclose(cupy.asnumpy(out), (S * E[:, None]).sum(axis=0))


# Reproducer: the Python (Triton) backend refused a block fold: "tasklet 'contrib_block_fold' is CPP, not Python"
def test_a_tile_program_keeps_the_per_owner_loop_instead_of_a_cpp_block_fold():
    sdfg = box_sums.to_sdfg(simplify=True)
    canonicalize(sdfg, target="gpu")
    offload_to_gpu(sdfg, tile_programs=True)
    assert not folds(sdfg)
    require_python_tasklets(sdfg)


def test_block_fold_with_higher_rank_accumulator_survives_memlet_propagation():
    """# Reproducer (ls3df_scf): ``reduce_across_block`` added ``acc -> lanes_exit`` before ``lanes_exit -> slots``,
    leaving ``_is_data_src = None`` on the inner memlet; subsequent ``propagate_memlets_sdfg`` then overwrote the
    1D ``partials`` outer edge with the 3D register accumulator subset and failed validation."""
    from dace.sdfg.propagation import propagate_memlets_sdfg

    sdfg = offloaded(box_sums)
    assert folds(sdfg)
    propagate_memlets_sdfg(sdfg)
    sdfg.validate()


if __name__ == "__main__":
    test_a_block_fold_into_a_two_dimensional_output_reads_its_whole_accumulator()
    test_a_kernel_storing_its_reduced_operand_keeps_the_per_thread_loop()
    test_the_block_fold_is_a_reduce_and_leaves_no_cpp_tasklet()
    test_a_fold_beside_lanes_with_a_nested_body_is_one_block_collective()
    test_a_fold_without_a_block_lowering_beside_a_thread_block_map_is_refused("slots[0:8, 0:32]", "lambda a, b: a + b")
    test_a_fold_without_a_block_lowering_beside_a_thread_block_map_is_refused(
        "slots[0, 0:32]", "lambda a, b: a + 2 * b"
    )
    for sums in (near_sums, box_sums):
        test_the_run_decides_between_a_block_and_a_thread_per_owner(sums)
    test_a_kernel_fuses_into_another_only_if_both_or_neither_split_into_lanes(True)
    test_a_kernel_fuses_into_another_only_if_both_or_neither_split_into_lanes(False)
    test_a_block_fold_into_a_two_dimensional_output_matches_numpy_on_the_gpu()
    test_a_block_fold_onto_set_values_keeps_them_on_the_gpu()
    test_a_gathered_block_fold_adds_its_total_once_on_the_gpu()
    for terms in (3, 300):
        test_both_versions_of_a_sum_over_neighbours_match_numpy_on_the_gpu(terms)
    test_a_kernel_storing_its_reduced_operand_matches_numpy_on_the_gpu()
    test_a_tile_program_keeps_the_per_owner_loop_instead_of_a_cpp_block_fold()
    test_the_versions_of_a_kernel_in_a_loop_have_their_own_buffer()
