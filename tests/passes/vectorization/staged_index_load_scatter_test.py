# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A store index loaded through a scalar (``s = idx[i] - 1``, then ``j = s + 1`` on an edge) scatters per lane.

The load was staged as a tile before the store was classified, so the index looked the same in every lane.
"""

import numpy as np
import pytest

import dace
from dace.libraries.tileops import TileScatter
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, SDFGState
from dace.transformation.passes.finalize.finalize import offload_to_gpu
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.enums import ISA, BranchMode, RemainderStrategy
from dace.transformation.passes.vectorization.inline_held_index_loads import InlineHeldIndexLoads
from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeCPUMultiDim, VectorizeGPUMultiDim

N = dace.symbol("N")
SIZE = 21


def store(state: SDFGState, index: str, code: str) -> None:
    tasklet = state.add_tasklet("compute", {"v"}, {"o"}, code)
    state.add_edge(state.add_read("x"), None, tasklet, "v", dace.Memlet("x[i]"))
    state.add_edge(tasklet, "o", state.add_write("out"), None, dace.Memlet(f"out[{index}]"))


def index_body(else_index: str | None, copied: bool = False, rewritten: bool = False) -> dace.SDFG:
    """``s = idx[i] - 1; j = s + 1; k = s + 1 + N``, then ``out[j] = 2 x[i]``, or that under ``x[i] > 0`` with
    ``out[else_index] = x[i] - 1`` in the other branch. ``copied`` loads ``s = idx[i]``; ``rewritten`` stores to
    ``idx[i]`` between the load and the edge."""
    body = dace.SDFG("body")
    for name in ("i", "j", "k", "N"):
        body.add_symbol(name, dace.int64)
    body.add_array("idx", [N], dace.int64)
    body.add_array("x", [N], dace.float64)
    body.add_array("out", [2 * N], dace.float64)
    body.add_scalar("s", dace.int64, transient=True)
    load = body.add_state("load", is_start_block=True)
    if copied:
        load.add_nedge(load.add_read("idx"), load.add_write("s"), dace.Memlet("idx[i]"))
    else:
        rank = load.add_tasklet("rank", {"p"}, {"o"}, "o = p - 1")
        load.add_edge(load.add_read("idx"), None, rank, "p", dace.Memlet("idx[i]"))
        load.add_edge(rank, "o", load.add_write("s"), None, dace.Memlet("s[0]"))
    last = load
    if rewritten:
        last = body.add_state_after(load, "rewrite")
        zero = last.add_tasklet("zero", {}, {"o"}, "o = 0")
        last.add_edge(zero, "o", last.add_write("idx"), None, dace.Memlet("idx[i]"))
    index = "s" if copied else "s + 1"
    edge = dace.InterstateEdge(assignments={"j": index, "k": f"{index} + N"})
    if else_index is None:
        after = body.add_state("store")
        body.add_edge(last, after, edge)
        store(after, "j", "o = v * 2.0")
        return body
    branch = ConditionalBlock("branch")
    body.add_node(branch)
    body.add_edge(last, branch, edge)
    for label, condition, target, code in (
        ("then", CodeBlock("x[i] > 0.0"), "j", "o = v * 2.0"),
        ("otherwise", None, else_index, "o = v - 1.0"),
    ):
        region = ControlFlowRegion(label, sdfg=body)
        branch.add_branch(condition, region)
        store(region.add_state(f"{label}_store", is_start_block=True), target, code)
    return body


def mapped(body: dace.SDFG, name: str) -> dace.SDFG:
    sdfg = dace.SDFG(name)
    for array, desc in body.arrays.items():
        if not desc.transient:
            sdfg.add_array(array, desc.shape, desc.dtype)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("lanes", {"i": "0:N"})
    nested = state.add_nested_sdfg(body, {"idx", "x"}, {"out"}, {"i": "i", "N": "N"})
    for array in ("idx", "x"):
        state.add_memlet_path(state.add_read(array), entry, nested, dst_conn=array, memlet=dace.Memlet(f"{array}[0:N]"))
    state.add_memlet_path(nested, exit_node, state.add_write("out"), src_conn="out", memlet=dace.Memlet("out[0:2*N]"))
    return sdfg


def check_vectorized(body: dace.SDFG, name: str, else_offset: int | None, remainder: RemainderStrategy) -> set[str]:
    """Vectorize ``body`` over a map, compare it to numpy, and return the names of its tile nodes."""
    sdfg = mapped(body, name)
    config = VectorizeConfig(
        widths=(8,),
        target_isa=ISA.SCALAR,
        remainder_strategy=remainder,
        branch_mode=BranchMode.MERGE,
        validate_all=True,
    )
    VectorizeCPUMultiDim(config).apply_pass(sdfg, {})
    rng = np.random.default_rng(3)
    idx, x = rng.permutation(SIZE).astype(np.int64), rng.random(SIZE) - 0.5
    want, out = np.zeros(2 * SIZE), np.zeros(2 * SIZE)
    for i in range(SIZE):
        if else_offset is None or x[i] > 0:
            want[idx[i]] = 2 * x[i]
        else:
            want[idx[i] + else_offset] = x[i] - 1
    sdfg(idx=idx, x=x, out=out, N=SIZE)
    assert np.array_equal(out, want)
    return {type(n).__name__ for n, parent in sdfg.all_nodes_recursive() if isinstance(n, nodes.LibraryNode)}


REMAINDERS = [RemainderStrategy.SCALAR_POSTAMBLE, RemainderStrategy.MASKED_TAIL]


@pytest.mark.parametrize("copied", [False, True])
@pytest.mark.parametrize("remainder", REMAINDERS)
def test_a_store_at_an_index_a_scalar_holds_scatters(remainder: RemainderStrategy, copied: bool):
    name = f"staged_plain_{remainder.name.lower()}_{copied}"
    assert "TileScatter" in check_vectorized(index_body(None, copied), name, None, remainder)


# Reproducer: TSVC s124, 'ITE_a_ite: output-kind rule violated', once its counter loop became a map
@pytest.mark.parametrize("remainder", REMAINDERS)
def test_two_branches_storing_at_one_loaded_index_select_and_scatter(remainder: RemainderStrategy):
    tiles = check_vectorized(index_body("j"), f"staged_same_{remainder.name.lower()}", 0, remainder)
    assert {"TileITE", "TileScatter"} <= tiles


@pytest.mark.parametrize("remainder", REMAINDERS)
def test_two_branches_storing_at_different_loaded_indices_keep_their_values(remainder: RemainderStrategy):
    """Branches storing at different elements are no select into one tile: the map stays scalar."""
    check_vectorized(index_body("k"), f"staged_different_{remainder.name.lower()}", SIZE, remainder)


def held_guard_body() -> dace.SDFG:
    """``g = x[i]; j = idx[i]``, then ``out[j] = 2 x[i]`` when ``g > 0`` and ``out[j] = x[i] - 1`` otherwise."""
    body = dace.SDFG("body")
    for name in ("i", "j", "N"):
        body.add_symbol(name, dace.int64)
    body.add_array("idx", [N], dace.int64)
    body.add_array("x", [N], dace.float64)
    body.add_array("out", [2 * N], dace.float64)
    body.add_scalar("g", dace.float64, transient=True)
    load = body.add_state("load", is_start_block=True)
    load.add_nedge(load.add_read("x"), load.add_write("g"), dace.Memlet("x[i]"))
    branch = ConditionalBlock("branch")
    body.add_node(branch)
    body.add_edge(load, branch, dace.InterstateEdge(assignments={"j": "idx[i]"}))
    for label, condition, code in (
        ("then", CodeBlock("g > 0.0"), "o = v * 2.0"),
        ("otherwise", None, "o = v - 1.0"),
    ):
        region = ControlFlowRegion(label, sdfg=body)
        branch.add_branch(condition, region)
        store(region.add_state(f"{label}_store", is_start_block=True), "j", code)
    return body


# Reproducer: 'SharedMemoryCollective ... declares thread-block sizes [(128, 1, 1), (1, 1, 1)]'
def test_a_scatter_beside_a_tile_copy_declares_the_block_size_of_its_kernel():
    """The scatter stores on one thread, and the copy of ``x`` into the tile of ``g`` runs on the whole block."""
    sdfg = mapped(held_guard_body(), "staged_guard_device")
    offload_to_gpu(sdfg)
    VectorizeGPUMultiDim(VectorizeConfig(widths=(8,))).apply_pass(sdfg, {})
    assert any(isinstance(n, TileScatter) for n, parent in sdfg.all_nodes_recursive())
    sdfg.expand_library_nodes()
    sizes = {
        n.map.range.num_elements()
        for n, parent in sdfg.all_nodes_recursive()
        if isinstance(n, nodes.MapEntry) and n.map.schedule == dace.ScheduleType.GPU_ThreadBlock
    }
    assert sizes == {128}
    sdfg.generate_code()


@pytest.mark.gpu
@pytest.mark.parametrize("else_index", [None, "j"])
def test_a_store_at_an_index_a_scalar_holds_scatters_on_the_device(else_index: str | None):
    """A plain store and a two-branch store, over more iterations than one block tile holds."""
    import cupy

    sdfg = mapped(index_body(else_index), f"staged_device_{else_index}")
    offload_to_gpu(sdfg)
    VectorizeGPUMultiDim(VectorizeConfig(widths=(8,))).apply_pass(sdfg, {})
    assert any(isinstance(n, TileScatter) for n, parent in sdfg.all_nodes_recursive())
    size = 3001
    rng = np.random.default_rng(3)
    idx, x = rng.permutation(size).astype(np.int64), rng.random(size) - 0.5
    want, out = np.zeros(2 * size), cupy.zeros(2 * size)
    want[idx] = 2 * x if else_index is None else np.where(x > 0, 2 * x, x - 1)
    sdfg(idx=cupy.asarray(idx), x=cupy.asarray(x), out=out, N=size)
    assert np.array_equal(out.get(), want)


def test_a_load_whose_source_is_rewritten_before_the_edge_is_not_inlined():
    for rewritten, index in ((False, "idx[i]"), (True, "s + 1")):
        body = index_body(None, rewritten=rewritten)
        InlineHeldIndexLoads().apply_pass(body, {})
        (edge,) = [e for e in body.all_interstate_edges() if e.data.assignments]
        assert dace.symbolic.pystr_to_symbolic(edge.data.assignments["j"]) == dace.symbolic.pystr_to_symbolic(index)


def test_a_load_from_a_view_is_not_inlined_into_an_interstate_assignment():
    body = index_body(None, copied=True)
    (load,) = [state for state in body.states() if state.label == "load"]
    body.add_view("view", [N], dace.int64)
    (copy,) = load.edges()
    load.remove_edge(copy)
    view = load.add_access("view")
    load.add_edge(copy.src, None, view, "views", dace.Memlet("idx[0:N]"))
    load.add_edge(view, None, copy.dst, None, dace.Memlet("view[i]"))
    body.validate()
    InlineHeldIndexLoads().apply_pass(body, {})
    (edge,) = [e for e in body.all_interstate_edges() if e.data.assignments]
    assert edge.data.assignments["j"] == "s"


if __name__ == "__main__":
    for strategy in REMAINDERS:
        for copy_load in (False, True):
            test_a_store_at_an_index_a_scalar_holds_scatters(strategy, copy_load)
        test_two_branches_storing_at_one_loaded_index_select_and_scatter(strategy)
        test_two_branches_storing_at_different_loaded_indices_keep_their_values(strategy)
    test_a_load_whose_source_is_rewritten_before_the_edge_is_not_inlined()
    test_a_load_from_a_view_is_not_inlined_into_an_interstate_assignment()
    test_a_scatter_beside_a_tile_copy_declares_the_block_size_of_its_kernel()
    for index_name in (None, "j"):
        test_a_store_at_an_index_a_scalar_holds_scatters_on_the_device(index_name)
