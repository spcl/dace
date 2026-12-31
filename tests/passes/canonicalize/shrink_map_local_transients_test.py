# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A map-body-local transient must shrink to the box its accesses name."""

import copy

import numpy as np
import pytest
from ordered_set import OrderedSet

import dace
from dace.transformation.passes.canonicalize.shrink_map_local_transients import (
    ShrinkMapLocalTransients,
    shared_dimensions,
    uniform_subset,
)
from dace.transformation.passes.finalize.finalize import finalize_transient_storage

N = dace.symbol("N", dace.int64)


def scratch_inside_a_map() -> dace.SDFG:
    """A map whose body writes and reads one element of a FULL-extent transient."""
    sdfg = dace.SDFG("map_local_scratch")
    sdfg.add_array("A", [N, N], dace.float64)
    sdfg.add_array("B", [N, N], dace.float64)
    sdfg.add_transient("scratch", [N, N], dace.float64)

    state = sdfg.add_state()
    entry, exit_node = state.add_map("body", dict(i="0:N", j="0:N"))
    produce = state.add_tasklet("produce", {"a"}, {"s"}, "s = a * 2.0")
    consume = state.add_tasklet("consume", {"s"}, {"b"}, "b = s + 1.0")
    scratch = state.add_access("scratch")

    state.add_memlet_path(state.add_read("A"), entry, produce, dst_conn="a", memlet=dace.Memlet("A[i, j]"))
    state.add_edge(produce, "s", scratch, None, dace.Memlet("scratch[i, j]"))
    state.add_edge(scratch, None, consume, "s", dace.Memlet("scratch[i, j]"))
    state.add_memlet_path(consume, exit_node, state.add_write("B"), src_conn="b", memlet=dace.Memlet("B[i, j]"))
    return sdfg


def test_map_body_local_transient_shrinks_to_the_box_it_names():
    sdfg = scratch_inside_a_map()
    assert tuple(str(s) for s in sdfg.arrays["scratch"].shape) == ("N", "N")

    assert ShrinkMapLocalTransients().apply_pass(sdfg, {}) == 1
    assert tuple(int(s) for s in sdfg.arrays["scratch"].shape) == (1, 1)
    for edge in next(iter(sdfg.states())).edges():
        if edge.data.data == "scratch":
            assert str(edge.data.subset) == "0, 0"
    sdfg.validate()

    size = 64
    a = np.random.rand(size, size)
    b = np.zeros((size, size))
    sdfg(A=a, B=b, N=size)
    assert np.allclose(b, a * 2.0 + 1.0)


def test_finalize_leaves_no_symbolically_sized_stack_array():
    """``Register`` storage is the stack; a symbolic extent there overflows it at run time."""
    sdfg = scratch_inside_a_map()
    finalize_transient_storage(sdfg, dace.DeviceType.CPU)

    for sd, name, desc in sdfg.arrays_recursive():
        if not desc.transient or desc.storage != dace.StorageType.Register:
            continue
        assert not dace.symbolic.issymbolic(desc.total_size), f"{name} is a symbolically sized stack array"

    # Big enough that the unshrunk extent (size*size doubles) cannot live on a thread stack.
    size = 4096
    a = np.random.rand(size, size)
    b = np.zeros((size, size))
    sdfg(A=a, B=b, N=size)
    assert np.allclose(b, a * 2.0 + 1.0)


def scratch_inside_a_kernel(schedule: dace.ScheduleType) -> dace.SDFG:
    """``out[i] = (a[i] * 2) + 1`` through a full-extent ``GPU_Global`` scratch, under ``schedule``.

    The shape the GPU offload leaves after a fusion pulls a producer into its consumer: npbench
    warpx_boris_push carries three such ``(np_particles,)`` buffers per kernel.
    """
    sdfg = dace.SDFG(f"kernel_local_scratch_{schedule.name}")
    sdfg.add_array("A", [N], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("B", [N], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_transient("scratch", [N], dace.float64, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("body", dict(i="0:N"), schedule=schedule)
    produce = state.add_tasklet("produce", {"a"}, {"s"}, "s = a * 2.0")
    consume = state.add_tasklet("consume", {"s"}, {"b"}, "b = s + 1.0")
    scratch = state.add_access("scratch")
    state.add_memlet_path(state.add_read("A"), entry, produce, dst_conn="a", memlet=dace.Memlet("A[i]"))
    state.add_edge(produce, "s", scratch, None, dace.Memlet("scratch[i]"))
    state.add_edge(scratch, None, consume, "s", dace.Memlet("scratch[i]"))
    state.add_memlet_path(consume, exit_node, state.add_write("B"), src_conn="b", memlet=dace.Memlet("B[i]"))
    return sdfg


def test_a_kernel_local_device_scratch_shrinks_to_a_register():
    """When the pass skipped the scratch as not resizable, the scratch kept its full extent, and the
    codegen hoist then gave every kernel iteration a whole slice: an ``np_particles * np_particles``
    device buffer that faulted warpx_boris_push on the GPU canonicalize column."""
    sdfg = scratch_inside_a_kernel(dace.ScheduleType.GPU_Device)
    assert ShrinkMapLocalTransients().apply_pass(sdfg, {}) == 1
    desc = sdfg.arrays["scratch"]
    assert tuple(int(s) for s in desc.shape) == (1,)
    assert desc.storage == dace.StorageType.Register, "a shrunk device scratch shared by every thread"
    sdfg.validate()


def test_a_host_map_leaves_its_device_scratch_alone():
    """Under a host map the buffer is not thread-private, so it keeps its extent and storage."""
    sdfg = scratch_inside_a_kernel(dace.ScheduleType.Sequential)
    assert ShrinkMapLocalTransients().apply_pass(sdfg, {}) is None
    assert sdfg.arrays["scratch"].storage == dace.StorageType.GPU_Global


@pytest.mark.gpu
def test_a_shrunk_kernel_scratch_computes_the_values():
    import cupy  # GPU-only dependency; a CPU collection of this file must not need it

    sdfg = scratch_inside_a_kernel(dace.ScheduleType.GPU_Device)
    ShrinkMapLocalTransients().apply_pass(sdfg, {})
    size = 1 << 16
    a = np.random.default_rng(2).random(size)
    arrays = {"A": cupy.asarray(a), "B": cupy.zeros(size)}
    sdfg(**arrays, N=size)
    assert np.allclose(arrays["B"].get(), a * 2.0 + 1.0)


def scratch_inside_a_nested_body(reassign: bool = False, copy: bool = False) -> dace.SDFG:
    """``B[i] = A[i] * 2 + 1`` with the map body nested into its own SDFG, which owns a full-extent
    scratch indexed by the symbol ``k`` the map binds to ``i``.

    :param reassign: Add a second state after an interstate edge that assigns ``k``, so the
        accesses name more than one element across the nest.
    :param copy: ``B[i] = A[i] * 2`` instead, the scratch copied to ``B`` by a memlet of ``B``.
    """
    body = dace.SDFG("nested_body_scratch_inside_a_nested_body")
    body.add_array("A", [N], dace.float64)
    body.add_array("B", [N], dace.float64)
    body.add_transient("scratch", [N], dace.float64)
    body.add_symbol("k", dace.int64)
    state = body.add_state("compute", is_start_block=True)
    produce = state.add_tasklet("produce", {"a"}, {"s"}, "s = a * 2.0")
    scratch = state.add_access("scratch")
    state.add_edge(state.add_read("A"), None, produce, "a", dace.Memlet("A[k]"))
    state.add_edge(produce, "s", scratch, None, dace.Memlet("scratch[k]"))
    if copy:
        state.add_edge(scratch, None, state.add_write("B"), None, dace.Memlet("B[k]", other_subset="k"))
    else:
        consume = state.add_tasklet("consume", {"s"}, {"b"}, "b = s + 1.0")
        state.add_edge(scratch, None, consume, "s", dace.Memlet("scratch[k]"))
        state.add_edge(consume, "b", state.add_write("B"), None, dace.Memlet("B[k]"))
    if reassign:
        again = body.add_state_after(state, "again", assignments={"k": "N - 1 - k"})
        rewrite = again.add_tasklet("rewrite", {"s"}, {"b"}, "b = s")
        again.add_edge(again.add_read("scratch"), None, rewrite, "s", dace.Memlet("scratch[k]"))
        again.add_edge(rewrite, "b", again.add_write("B"), None, dace.Memlet("B[k]"))

    sdfg = dace.SDFG(f"nested_scratch_{reassign}_{copy}")
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    outer = sdfg.add_state()
    entry, exit_node = outer.add_map("rows", dict(i="0:N"))
    nest = outer.add_nested_sdfg(body, {"A"}, {"B"}, symbol_mapping={"k": "i", "N": "N"})
    outer.add_memlet_path(outer.add_read("A"), entry, nest, dst_conn="A", memlet=dace.Memlet("A[0:N]"))
    outer.add_memlet_path(nest, exit_node, outer.add_write("B"), src_conn="B", memlet=dace.Memlet("B[0:N]"))
    sdfg.validate()
    return sdfg


def test_a_nested_body_scratch_shrinks_to_the_box_its_symbol_names():
    """npbench warpx_boris_push nests each kernel body, and four ``(np_particles,)`` scratch buffers
    of those nests were left full-size: every thread then got a whole copy, an ``np_particles**2``
    device allocation that faulted on the GPU canonicalize column."""
    sdfg = scratch_inside_a_nested_body()
    assert ShrinkMapLocalTransients().apply_pass(sdfg, {}) == 1
    nest = next(n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.NestedSDFG))
    assert tuple(int(s) for s in nest.sdfg.arrays["scratch"].shape) == (1,)
    sdfg.validate()

    size = 64
    a = np.random.rand(size)
    b = np.zeros(size)
    sdfg(A=a, B=b, N=size)
    assert np.allclose(b, a * 2.0 + 1.0)


# Reproducer: a nest's scratch copied out by the other container's memlet stayed full-size (warpx field gather's
# ``xint`` once the row-3 sink nested its guarded map bodies)
def test_a_nested_scratch_copied_out_by_the_other_containers_memlet_shrinks():
    sdfg = scratch_inside_a_nested_body(copy=True)
    assert ShrinkMapLocalTransients().apply_pass(sdfg, {}) == 1
    nest = next(n for n, parent in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.NestedSDFG))
    assert tuple(int(s) for s in nest.sdfg.arrays["scratch"].shape) == (1,)
    sdfg.validate()
    a = np.random.rand(64)
    b = np.zeros(64)
    sdfg(A=a, B=b, N=64)
    assert np.allclose(b, a * 2.0)


def test_a_nested_scratch_whose_symbol_is_reassigned_keeps_its_extent():
    """After ``k = N - 1 - k`` the same text names another element, so one box is not enough."""
    sdfg = scratch_inside_a_nested_body(reassign=True)
    assert ShrinkMapLocalTransients().apply_pass(sdfg, {}) is None
    nest = next(n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.NestedSDFG))
    assert tuple(str(s) for s in nest.sdfg.arrays["scratch"].shape) == ("N",)


def test_a_copy_naming_the_other_container_keeps_the_extent():
    """``x[i] -> t[i]`` is a memlet of ``x``: shrinking ``t`` would leave the copy writing ``t[i]`` out of bounds."""
    sdfg = dace.SDFG("map_local_copy_in")
    sdfg.add_array("x", [6], dace.float64)
    sdfg.add_array("y", [6], dace.float64)
    sdfg.add_transient("t", [6], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("m", {"i": "0:6"})
    t = state.add_access("t")
    tasklet = state.add_tasklet("inc", {"a": None}, {"b": None}, "b = a + 1")
    state.add_memlet_path(state.add_read("x"), entry, t, memlet=dace.Memlet("x[i]", other_subset="i"))
    state.add_edge(t, None, tasklet, "a", dace.Memlet("t[i]"))
    state.add_memlet_path(tasklet, exit_node, state.add_write("y"), src_conn="b", memlet=dace.Memlet("y[i]"))
    assert ShrinkMapLocalTransients().apply_pass(sdfg, {}) is None


def scratch_written_by_a_nest(index: str) -> dace.SDFG:
    """``b[i] = 2 * (a[i] + 1)`` per map iteration: a nested SDFG stores ``a[i] + 1`` to ``t[index]`` of its own
    full-extent descriptor of the map-local ``t``, and the map body reads ``t[i]``."""
    body = dace.SDFG(f"scratch_written_by_a_nest_body_{index}")
    for symbol in ("i", "n"):
        body.add_symbol(symbol, dace.int64)
    body.add_array("a", ["n"], dace.float64)
    body.add_array("t", ["n"], dace.float64)
    inner = body.add_state()
    store = inner.add_tasklet("store", {"x"}, {"y"}, "y = x + 1")
    inner.add_edge(inner.add_read("a"), None, store, "x", dace.Memlet("a[i]"))
    inner.add_edge(store, "y", inner.add_write("t"), None, dace.Memlet(f"t[{index}]"))
    sdfg = dace.SDFG(f"scratch_written_by_a_nest_{index}")
    sdfg.add_array("a", ["n"], dace.float64)
    sdfg.add_array("b", ["n"], dace.float64)
    sdfg.add_transient("t", ["n"], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("rows", {"i": "0:n"})
    nested = state.add_nested_sdfg(body, {"a": None}, {"t": None}, symbol_mapping={"i": "i", "n": "n"})
    scratch = state.add_access("t")
    use = state.add_tasklet("use", {"x"}, {"y"}, "y = 2 * x")
    state.add_memlet_path(state.add_read("a"), entry, nested, dst_conn="a", memlet=dace.Memlet("a[i]"))
    state.add_edge(nested, "t", scratch, None, dace.Memlet("t[i]"))
    state.add_edge(scratch, None, use, "x", dace.Memlet("t[i]"))
    state.add_memlet_path(use, exit_node, state.add_write("b"), src_conn="y", memlet=dace.Memlet("b[i]"))
    return sdfg


def test_a_scratch_a_nest_indexes_at_the_box_shrinks_with_the_nest_descriptor():
    sdfg = scratch_written_by_a_nest("i")
    assert ShrinkMapLocalTransients().apply_pass(sdfg, {}) == 1
    body = next(sd for sd in sdfg.all_sdfgs_recursive() if sd is not sdfg)
    assert tuple(sdfg.arrays["t"].shape) == tuple(body.arrays["t"].shape) == (1,)
    sdfg.validate()
    a, b = np.arange(6.0), np.zeros(6)
    sdfg(a=a, b=b, n=6)
    np.testing.assert_array_equal(b, 2 * (a + 1))


def test_a_scratch_a_nest_indexes_elsewhere_keeps_its_extent():
    sdfg = scratch_written_by_a_nest("0")
    assert ShrinkMapLocalTransients().apply_pass(sdfg, {}) is None


K = dace.symbol("K", dace.int64)


def row_scratch_sdfg(
    name: str, fortran: bool = False, read_after: bool = False, through_view: bool = False
) -> dace.SDFG:
    """Per row ``i``: an inner map over ``k`` stores ``A[i, k] * 2`` to ``t[i, k]``, a second one reads ``t[i, k] + 1``
    into ``B[i, k]``; ``t`` is ``(N, K)`` and the body's accesses to it are ``t[i, 0:K]`` and ``t[i, k]``. With
    ``read_after`` a state after the map copies ``t`` into ``C``; with ``through_view`` the second map reads ``t[i, :]``
    through a View of stride ``N``."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [N, K], dace.float64)
    sdfg.add_array("B", [N, K], dace.float64)
    sdfg.add_transient("t", [N, K], dace.float64)
    if fortran:
        sdfg.arrays["t"].set_strides_from_layout(0, 1)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("rows", {"i": "0:N"})
    produce_entry, produce_exit = state.add_map("produce", {"k": "0:K"})
    consume_entry, consume_exit = state.add_map("consume", {"k": "0:K"})
    produce = state.add_tasklet("produce", {"a"}, {"s"}, "s = a * 2.0")
    consume = state.add_tasklet("consume", {"s"}, {"b"}, "b = s + 1.0")
    scratch = state.add_access("t")
    state.add_memlet_path(
        state.add_read("A"), entry, produce_entry, produce, dst_conn="a", memlet=dace.Memlet("A[i, k]")
    )
    state.add_memlet_path(produce, produce_exit, scratch, src_conn="s", memlet=dace.Memlet("t[i, k]"))
    if through_view:
        sdfg.add_view("v", [K], dace.float64, strides=[N])
        view = state.add_access("v")
        state.add_edge(scratch, None, view, "views", dace.Memlet("t[i, 0:K]"))
        state.add_memlet_path(view, consume_entry, consume, dst_conn="s", memlet=dace.Memlet("v[k]"))
    else:
        state.add_memlet_path(scratch, consume_entry, consume, dst_conn="s", memlet=dace.Memlet("t[i, k]"))
    state.add_memlet_path(
        consume, consume_exit, exit_node, state.add_write("B"), src_conn="b", memlet=dace.Memlet("B[i, k]")
    )
    if read_after:
        sdfg.add_array("C", [N, K], dace.float64)
        after = sdfg.add_state_after(state, "after")
        after.add_nedge(after.add_read("t"), after.add_write("C"), dace.Memlet("t[0:N, 0:K]"))
    sdfg.validate()
    return sdfg


def run_rows(sdfg: dace.SDFG, seed: int) -> tuple[np.ndarray, np.ndarray]:
    a = np.random.default_rng(seed).random((7, 5))
    b = np.zeros((7, 5))
    sdfg(A=a, B=b, N=7, K=5)
    return a, b


def test_a_row_scratch_drops_the_dimension_its_map_indexes():
    sdfg = row_scratch_sdfg("row_scratch_shrinks")
    reference = copy.deepcopy(sdfg)
    reference.name = "row_scratch_shrinks_reference"
    assert ShrinkMapLocalTransients().apply_pass(sdfg, {}) == 1
    desc = sdfg.arrays["t"]
    assert (str(desc.shape[0]), str(desc.shape[1])) == ("1", "K"), desc.shape
    subsets_named = {str(e.data.subset) for e in sdfg.start_block.edges() if e.data.data == "t"}
    assert subsets_named == {"0, 0:K", "0, k"}, subsets_named
    sdfg.validate()
    a, b = run_rows(sdfg, 5)
    _, expected = run_rows(reference, 5)
    np.testing.assert_allclose(b, expected)
    np.testing.assert_allclose(b, a * 2.0 + 1.0)


def test_a_column_major_row_scratch_keeps_its_layout():
    sdfg = row_scratch_sdfg("row_scratch_fortran", fortran=True)
    assert ShrinkMapLocalTransients().apply_pass(sdfg, {}) == 1
    desc = sdfg.arrays["t"]
    assert desc.is_packed_fortran_strides(), desc.strides
    sdfg.validate()
    a, b = run_rows(sdfg, 6)
    np.testing.assert_allclose(b, a * 2.0 + 1.0)


def test_a_row_scratch_read_after_the_map_keeps_its_extent():
    """After the map every row of ``t`` is live at once: one row's buffer cannot hold them."""
    sdfg = row_scratch_sdfg("row_scratch_read_after", read_after=True)
    assert ShrinkMapLocalTransients().apply_pass(sdfg, {}) is None
    assert tuple(str(s) for s in sdfg.arrays["t"].shape) == ("N", "K")


# Reproducer: Extents compared by value at every view and transient removal site; counterexamples fixed;... (cc45541710)
def test_a_column_major_row_scratch_read_through_a_view_keeps_its_extent():
    """The View of ``t[i, 0:K]`` keeps the stride ``N`` it was given; shrunk to ``(1, K)``, ``t``'s row is packed."""
    sdfg = row_scratch_sdfg("row_scratch_fortran_view", fortran=True, through_view=True)
    assert ShrinkMapLocalTransients().apply_pass(sdfg, {}) is None
    assert tuple(str(s) for s in sdfg.arrays["t"].shape) == ("N", "K")
    a, b = run_rows(sdfg, 7)
    np.testing.assert_allclose(b, a * 2.0 + 1.0)


def two_spellings_state(name: str) -> tuple[dace.SDFGState, list]:
    """Two edges naming ``t[i, 0:(K - 1) // 2 + 1]``: one parsed (``py_floor``), one built with Python's ``//``."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [N, K], dace.float64)
    sdfg.add_transient("t", [N, K], dace.float64)
    state = sdfg.add_state()
    i = dace.symbol("i")
    parsed = dace.Memlet("t[i, 0:py_floor(K - 1, 2) + 1]")
    built = dace.Memlet(data="t", subset=dace.subsets.Range([(i, i, 1), (0, (K - 1) // 2, 1)]))
    t = state.add_access("t")
    first = state.add_edge(state.add_read("A"), None, t, None, parsed)
    second = state.add_edge(t, None, state.add_write("A"), None, built)
    return state, [first, second]


# Reproducer: Extents compared by value at every view and transient removal site; counterexamples fixed;... (cc45541710)
def test_one_box_spelled_two_ways_is_one_box():
    _, edges = two_spellings_state("uniform_subset_spelling")
    assert uniform_subset(edges) is not None


# Reproducer: Extents compared by value at every view and transient removal site; counterexamples fixed;... (cc45541710)
def test_a_dimension_spelled_two_ways_is_shared():
    _, edges = two_spellings_state("shared_dimensions_spelling")
    shared = shared_dimensions(edges, OrderedSet())
    assert shared is not None and all(kept is not None for kept in shared), shared


def lane_scratch_sdfg(name: str, variant: str = "private") -> dace.SDFG:
    """``b[l] = 2 * a[l] + 1`` per lane of ``map[l]``, through ``s[l]`` of a ``(n,)`` transient the map hands to its
    nested body, which writes and then reads it (graupel's ``fnew``). ``variant``: ``cross_lane`` reads ``s[(l + 1) %
    n]``, ``written_before`` fills ``s`` before the map, ``read_after`` copies ``s`` to ``c`` after it, ``read_by_condition``
    tests ``s[3]`` in a branch after it, ``in_a_loop``
    repeats the map and adds the value ``s`` held before."""
    body = dace.SDFG(f"{name}_body")
    for symbol in ("l", "n"):
        body.add_symbol(symbol, dace.int64)
    for array in ("a", "b", "s"):
        body.add_array(array, ["n"], dace.float64)
    store = body.add_state("store")
    carried = variant == "in_a_loop"
    inputs = {"x": None, "z": None} if carried else {"x": None}
    tasklet = store.add_tasklet("store", inputs, {"y": None}, "y = x * 2.0 + z" if carried else "y = x * 2.0")
    store.add_edge(store.add_read("a"), None, tasklet, "x", dace.Memlet("a[l]"))
    if carried:
        store.add_edge(store.add_read("s"), None, tasklet, "z", dace.Memlet("s[l]"))
    store.add_edge(tasklet, "y", store.add_write("s"), None, dace.Memlet("s[l]"))
    load = body.add_state_after(store, "load")
    read = "s[(l + 1) % n]" if variant == "cross_lane" else "s[l]"
    tasklet = load.add_tasklet("load", {"x": None}, {"y": None}, "y = x + 1.0")
    load.add_edge(load.add_read("s"), None, tasklet, "x", dace.Memlet(read))
    load.add_edge(tasklet, "y", load.add_write("b"), None, dace.Memlet("b[l]"))

    sdfg = dace.SDFG(name)
    for array in ("a", "b", "c"):
        sdfg.add_array(array, ["n"], dace.float64)
    sdfg.add_transient("s", ["n"], dace.float64)
    if variant == "in_a_loop":
        loop = dace.sdfg.state.LoopRegion("repeat", "t < 2", "t", "t = 0", "t = t + 1")
        sdfg.add_node(loop, is_start_block=True)
        state = loop.add_state("lanes", is_start_block=True)
    else:
        state = sdfg.add_state("lanes")
    entry, exit_node = state.add_map("lanes", {"l": "0:n"})
    nested = state.add_nested_sdfg(
        body, {"a": None, "s": None}, {"b": None, "s": None}, symbol_mapping={"l": "l", "n": "n"}
    )
    scratch_in = state.add_access("s")
    if variant == "written_before":
        state.add_mapped_tasklet(
            "fill",
            {"l": "0:n"},
            {},
            "y = 5.0",
            {"y": dace.Memlet("s[l]")},
            external_edges=True,
            output_nodes={"s": scratch_in},
        )
    state.add_memlet_path(state.add_read("a"), entry, nested, dst_conn="a", memlet=dace.Memlet("a[l]"))
    outer_read = "s[0:n]" if variant == "cross_lane" else "s[l]"
    state.add_memlet_path(scratch_in, entry, nested, dst_conn="s", memlet=dace.Memlet(outer_read))
    state.add_memlet_path(nested, exit_node, state.add_write("b"), src_conn="b", memlet=dace.Memlet("b[l]"))
    scratch_out = state.add_access("s")
    state.add_memlet_path(nested, exit_node, scratch_out, src_conn="s", memlet=dace.Memlet("s[l]"))
    if variant == "read_after":
        state.add_nedge(scratch_out, state.add_write("c"), dace.Memlet("s[0:n]"))
    if variant == "read_by_condition":
        check = dace.sdfg.state.ConditionalBlock("check")
        sdfg.add_node(check)
        sdfg.add_edge(state, check, dace.InterstateEdge())
        branch = dace.sdfg.state.ControlFlowRegion("then", sdfg=sdfg)
        check.add_branch(dace.properties.CodeBlock("s[3] > 0"), branch)
        branch.add_state("nothing", is_start_block=True)
    sdfg.validate()
    return sdfg


# Reproducer: graupel_substep_sedimentation kept fnew, on, fin_0 as (KLON,) arrays its lane map only indexes per lane
def test_a_lane_private_scratch_of_a_nested_body_becomes_one_element_of_the_body():
    sdfg = lane_scratch_sdfg("lane_scratch")
    assert ShrinkMapLocalTransients().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    body = next(sd for sd in sdfg.all_sdfgs_recursive() if sd is not sdfg)
    assert "s" not in sdfg.arrays
    assert body.arrays["s"].transient and tuple(body.arrays["s"].shape) == (1,)
    nested = next(n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.sdfg.nodes.NestedSDFG))
    assert "s" not in nested.in_connectors and "s" not in nested.out_connectors
    a, b = np.arange(7.0), np.zeros(7)
    sdfg(a=a, b=b, c=np.zeros(7), n=7)
    np.testing.assert_array_equal(b, 2 * a + 1)


@pytest.mark.parametrize("variant", ["cross_lane", "written_before", "read_after", "read_by_condition", "in_a_loop"])
def test_a_scratch_shared_across_lanes_or_live_outside_the_map_stays(variant: str):
    sdfg = lane_scratch_sdfg(f"lane_scratch_{variant}", variant)
    ShrinkMapLocalTransients().apply_pass(sdfg, {})
    assert "s" in sdfg.arrays and tuple(str(d) for d in sdfg.arrays["s"].shape) == ("n",)


def test_a_fusion_temporary_whose_other_element_died_is_a_canonical_scalar():
    """Reproducer: fusion keeps ``tmp[i, 0:2]`` as a ``(1, 2)`` temporary, the dead write of ``tmp[i, 1]`` goes, and
    the canonical form kept the ``(1, 2)`` buffer for one element: the shrink ran only in the target finalize."""
    from dace.transformation.passes.canonicalize.pipeline import canonicalize

    M = dace.symbol("M", dace.int64)

    @dace.program
    def half_used(a: dace.float64[M], b: dace.float64[M]):
        tmp = dace.define_local([M, 2], dace.float64)
        for i in dace.map[0:M]:
            tmp[i, 0] = a[i] + 1
            tmp[i, 1] = a[i] - 1
        for i in dace.map[0:M]:
            b[i] = tmp[i, 0] * 2

    sdfg = half_used.to_sdfg()
    canonicalize(sdfg)
    transients = {name: desc for sd in sdfg.all_sdfgs_recursive() for name, desc in sd.arrays.items() if desc.transient}
    assert all(isinstance(desc, dace.data.Scalar) for desc in transients.values()), transients
    a = np.arange(5.0)
    b = np.zeros(5)
    sdfg(a=a, b=b, M=5)
    assert np.allclose(b, (a + 1) * 2)


def test_a_scratch_row_read_at_its_first_element_is_a_canonical_scalar():
    """Reproducer: dead-row elimination cut the row loop to ``j = 0``, but the one-iteration map stayed and its
    parameter still indexed the ``(1, M)`` fusion temporary, so the shrink saw no fixed box and the buffer stayed."""
    from dace.transformation.passes.canonicalize.pipeline import canonicalize

    M = dace.symbol("M", dace.int64)

    @dace.program
    def first_of_row(a: dace.float64[M, M], out: dace.float64[M]):
        tmp = np.zeros([M, M], dtype=np.float64)
        for i in dace.map[0:M]:
            for j in range(M):
                tmp[i, j] = a[i, j] * 2.0
        for i in dace.map[0:M]:
            out[i] = tmp[i, 0]

    sdfg = first_of_row.to_sdfg()
    canonicalize(sdfg)
    transients = {name: desc for sd in sdfg.all_sdfgs_recursive() for name, desc in sd.arrays.items() if desc.transient}
    assert all(isinstance(desc, dace.data.Scalar) for desc in transients.values()), transients
    a = np.random.default_rng(6).random((5, 5))
    out = np.zeros(5)
    sdfg(a=a, out=out, M=5)
    assert np.allclose(out, 2.0 * a[:, 0])


def block_scratch_sdfg(name: str, variant: str = "private") -> dace.SDFG:
    """``b[i] = 2 * a[i] + 1`` per block ``i`` of ``map[i]``, through the block's ``(m, n)`` slice ``s[i, 0:m, 0:n]``
    of a ``(nb, m, n)`` transient the map hands to its nested body (cloudsc_monolith's temporaries). ``variant``:
    ``read_after`` copies ``s`` to ``c`` after the map, ``gpu`` makes the block map a kernel, ``other_block`` reads
    block ``0`` in the body, ``widened`` stores through a one-trip map ``b = i`` and binds the whole array (a
    propagation that could not narrow the memlet), ``copy`` copies the block onto itself inside a map, the copy's
    ``other_subset`` naming ``s`` again beyond the map exit."""
    read = "0" if variant == "other_block" else "i"
    widened = variant == "widened"
    body = dace.SDFG(f"{name}_body")
    for symbol in ("i", "nb", "m", "n"):
        body.add_symbol(symbol, dace.int64)
    for array in ("a", "b", "s"):
        body.add_array(array, ["nb", "m", "n"], dace.float64)
    store = body.add_state("store")
    store.add_mapped_tasklet(
        "store",
        {"b": "i", "k": "0:m", "j": "0:n"} if widened else {"k": "0:m", "j": "0:n"},
        {"x": dace.Memlet("a[i, k, j]")},
        "y = x * 2.0",
        {"y": dace.Memlet("s[b, k, j]" if widened else "s[i, k, j]")},
        external_edges=True,
    )
    if variant == "copy":
        copy = body.add_state_after(store, "copy")
        entry, exit_node = copy.add_map("copy", {"b": "i", "k": "0:m", "j": "0:n"})
        inside = copy.add_access("s")
        copy.add_memlet_path(copy.add_read("s"), entry, inside, memlet=dace.Memlet("s[b, k, j]"))
        moved = dace.Memlet(data="s", subset="b, k, j", other_subset="b, k, j")
        copy.add_memlet_path(inside, exit_node, copy.add_write("s"), memlet=moved)
        store = copy
    load = body.add_state_after(store, "load")
    load.add_mapped_tasklet(
        "load",
        {"k": "0:m", "j": "0:n"},
        {"x": dace.Memlet(f"s[{read}, k, j]")},
        "y = x + 1.0",
        {"y": dace.Memlet("b[i, k, j]")},
        external_edges=True,
    )

    sdfg = dace.SDFG(name)
    for array in ("a", "b", "c"):
        sdfg.add_array(array, ["nb", "m", "n"], dace.float64)
    sdfg.add_transient("s", ["nb", "m", "n"], dace.float64)
    state = sdfg.add_state("blocks")
    schedule = dace.ScheduleType.GPU_Device if variant == "gpu" else dace.ScheduleType.Default
    entry, exit_node = state.add_map("blocks", {"i": "0:nb"}, schedule=schedule)
    nested = state.add_nested_sdfg(
        body, {"a": None}, {"b": None, "s": None}, symbol_mapping={"i": "i", "nb": "nb", "m": "m", "n": "n"}
    )
    state.add_memlet_path(state.add_read("a"), entry, nested, dst_conn="a", memlet=dace.Memlet("a[i, 0:m, 0:n]"))
    state.add_memlet_path(nested, exit_node, state.add_write("b"), src_conn="b", memlet=dace.Memlet("b[i, 0:m, 0:n]"))
    scratch = state.add_access("s")
    written = "s[0:nb, 0:m, 0:n]" if widened else "s[i, 0:m, 0:n]"
    state.add_memlet_path(nested, exit_node, scratch, src_conn="s", memlet=dace.Memlet(written))
    if variant == "read_after":
        state.add_nedge(scratch, state.add_write("c"), dace.Memlet("s[0:nb, 0:m, 0:n]"))
    sdfg.validate()
    return sdfg


# Reproducer: cloudsc_monolith allocated every temporary over all blocks (``zqx[nblocks, 5, klev, 64]``) though each
# iteration of its one block map touches only its own block: the workspace streamed GBs through memory
@pytest.mark.parametrize("variant", ["private", "widened", "copy"])
def test_a_block_slice_scratch_of_a_nested_body_becomes_a_transient_of_the_body(variant: str):
    sdfg = block_scratch_sdfg(f"block_scratch_{variant}", variant)
    assert ShrinkMapLocalTransients().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    body = next(sd for sd in sdfg.all_sdfgs_recursive() if sd is not sdfg)
    assert "s" not in sdfg.arrays
    assert body.arrays["s"].transient and tuple(str(d) for d in body.arrays["s"].shape) == ("1", "m", "n")
    for state in body.states():
        for edge in state.edges():
            named = [edge.data.subset] if edge.data.data == "s" else []
            if edge.data.other_subset is not None and edge.data.data == "s":
                named.append(edge.data.other_subset)
            assert all(str(subset.ranges[0][0]) == "0" for subset in named), edge.data
    nested = next(n for n, parent in sdfg.all_nodes_recursive() if isinstance(n, dace.sdfg.nodes.NestedSDFG))
    assert "s" not in nested.out_connectors
    a, b = np.random.default_rng(7).random((3, 4, 5)), np.zeros((3, 4, 5))
    sdfg(a=a, b=b, c=np.zeros((3, 4, 5)), nb=3, m=4, n=5)
    np.testing.assert_allclose(b, 2 * a + 1)


@pytest.mark.parametrize("variant", ["read_after", "gpu", "other_block"])
def test_a_block_slice_scratch_shared_live_after_or_in_a_kernel_stays(variant: str):
    sdfg = block_scratch_sdfg(f"block_scratch_{variant}", variant)
    ShrinkMapLocalTransients().apply_pass(sdfg, {})
    assert "s" in sdfg.arrays and tuple(str(d) for d in sdfg.arrays["s"].shape) == ("nb", "m", "n")


if __name__ == "__main__":
    test_map_body_local_transient_shrinks_to_the_box_it_names()
    test_finalize_leaves_no_symbolically_sized_stack_array()
    test_a_kernel_local_device_scratch_shrinks_to_a_register()
    test_a_host_map_leaves_its_device_scratch_alone()
    test_a_shrunk_kernel_scratch_computes_the_values()
    test_a_nested_body_scratch_shrinks_to_the_box_its_symbol_names()
    test_a_nested_scratch_copied_out_by_the_other_containers_memlet_shrinks()
    test_a_nested_scratch_whose_symbol_is_reassigned_keeps_its_extent()
    test_a_copy_naming_the_other_container_keeps_the_extent()
    test_a_scratch_a_nest_indexes_at_the_box_shrinks_with_the_nest_descriptor()
    test_a_scratch_a_nest_indexes_elsewhere_keeps_its_extent()
    test_a_row_scratch_drops_the_dimension_its_map_indexes()
    test_a_column_major_row_scratch_keeps_its_layout()
    test_a_row_scratch_read_after_the_map_keeps_its_extent()
    test_a_column_major_row_scratch_read_through_a_view_keeps_its_extent()
    test_one_box_spelled_two_ways_is_one_box()
    test_a_dimension_spelled_two_ways_is_shared()
    test_a_lane_private_scratch_of_a_nested_body_becomes_one_element_of_the_body()
    test_a_scratch_shared_across_lanes_or_live_outside_the_map_stays("cross_lane")
    test_a_scratch_shared_across_lanes_or_live_outside_the_map_stays("written_before")
    test_a_scratch_shared_across_lanes_or_live_outside_the_map_stays("read_after")
    test_a_scratch_shared_across_lanes_or_live_outside_the_map_stays("read_by_condition")
    test_a_scratch_shared_across_lanes_or_live_outside_the_map_stays("in_a_loop")
    test_a_fusion_temporary_whose_other_element_died_is_a_canonical_scalar()
    test_a_scratch_row_read_at_its_first_element_is_a_canonical_scalar()
    test_a_block_slice_scratch_of_a_nested_body_becomes_a_transient_of_the_body("private")
    test_a_block_slice_scratch_of_a_nested_body_becomes_a_transient_of_the_body("widened")
    test_a_block_slice_scratch_of_a_nested_body_becomes_a_transient_of_the_body("copy")
    test_a_block_slice_scratch_shared_live_after_or_in_a_kernel_stays("read_after")
    test_a_block_slice_scratch_shared_live_after_or_in_a_kernel_stays("gpu")
    test_a_block_slice_scratch_shared_live_after_or_in_a_kernel_stays("other_block")
