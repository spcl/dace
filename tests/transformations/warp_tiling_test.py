# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests WarpTiling and fusion on the softmax operator."""

import numpy as np
import pytest

import dace
from dace.transformation.dataflow import (
    MapFusionVertical,
    ReduceExpansion,
    TrivialMapElimination,
    Vectorization,
    WarpTiling,
)
from dace.transformation.interstate import HoistState, InlineSDFG, StateFusion
from dace.transformation.subgraph import MultiExpansion, SubgraphFusion

dn1, dn2, dn3, dr = (dace.symbol(s) for s in ("dn1", "dn2", "dn3", "dr"))


@dace.program
def softmax_fwd(inp: dace.float32[dn1, dn2, dn3, dr], out: dace.float32[dn1, dn2, dn3, dr]):
    max = np.max(inp, axis=-1)
    max_keepdims = np.reshape(max, (dn1, dn2, dn3, 1))
    exp_arr = np.exp(inp - max_keepdims)
    sum = np.sum(exp_arr, axis=-1)
    sum_keepdims = np.reshape(sum, (dn1, dn2, dn3, 1))
    out[:] = exp_arr / sum_keepdims


# Numerically-stable version of softmax
def softmax(x):
    tmp_max = np.max(x, axis=-1, keepdims=True)
    tmp_out = np.exp(x - tmp_max)
    tmp_sum = np.sum(tmp_out, axis=-1, keepdims=True)
    return tmp_out / tmp_sum


@pytest.mark.gpu
def test_warp_softmax(vector_length=1):
    # Get SDFG
    sdfg = softmax_fwd.to_sdfg(simplify=True)

    # Apply transformations
    sdfg.apply_transformations_repeated(ReduceExpansion, validate_all=True)
    MultiExpansion.apply_to(sdfg, sdfg.node(0).nodes())
    SubgraphFusion.apply_to(sdfg, sdfg.node(0).nodes())
    sdfg.expand_library_nodes()
    sdfg.simplify()
    sdfg.apply_transformations_repeated([TrivialMapElimination, MapFusionVertical], validate_all=True)
    sdfg.apply_gpu_transformations(simplify=False)
    assert sdfg.apply_transformations(WarpTiling) == 1
    sdfg.apply_transformations_repeated([HoistState, InlineSDFG, StateFusion], validate_all=True)
    sdfg.apply_transformations_repeated([TrivialMapElimination, MapFusionVertical], validate_all=True)
    if vector_length != 1:
        sdfg.apply_transformations_repeated(
            Vectorization,
            dict(vector_len=vector_length, preamble=False, postamble=False, strided_map=False),
            validate_all=True,
        )
    sdfg.specialize(dict(dn1=2, dn2=16, dn3=128, dr=128))

    # Check validity
    sdfg.validate()
    assert sdfg.number_of_nodes() == 1
    state = sdfg.node(0)
    assert len([c for c in state.scope_children()[None] if isinstance(c, dace.nodes.MapEntry)]) == 1

    # Check correctness
    inp = np.random.rand(2, 16, 128, 128).astype(np.float32)
    out = np.random.rand(2, 16, 128, 128).astype(np.float32)
    reg_out = softmax(inp)

    sdfg(inp=inp, out=out)

    assert np.allclose(out, reg_out, rtol=1e-4, atol=1e-6)


def warp_matvec_plus(accumulator: str = "scalar") -> tuple[dace.SDFG, dace.nodes.MapEntry]:
    """``y[i] = b[i] + A[i, :] @ x`` with the accumulator in the kernel body itself (not nested): a register scalar, a
    register array of length one, or the element ``acc[i]`` of a device array, one per kernel iteration. With
    ``element_filled_before`` an earlier state stores ``b`` in ``acc`` and the kernel only adds."""
    sdfg = dace.SDFG("warp_matvec_plus")
    for name, shape in (("A", ["M", "N"]), ("x", ["N"]), ("b", ["M"]), ("y", ["M"])):
        sdfg.add_array(name, shape, dace.float64, storage=dace.StorageType.GPU_Global)
    element = "acc[i]" if accumulator.startswith("element") else "acc[0]"
    if accumulator.startswith("element"):
        sdfg.add_array("acc", ["M"], dace.float64, transient=True, storage=dace.StorageType.GPU_Global)
    elif accumulator == "length_one":
        sdfg.add_array("acc", [1], dace.float64, transient=True, storage=dace.StorageType.Register)
    else:
        sdfg.add_scalar("acc", dace.float64, transient=True, storage=dace.StorageType.Register)
    state = sdfg.add_state()
    rows, rows_exit = state.add_map("rows", dict(i="0:M"), schedule=dace.ScheduleType.GPU_Device)
    cols, cols_exit = state.add_map("cols", dict(j="0:N"))
    A, x, b, y = (state.add_access(name) for name in "Axby")
    acc_init, acc = state.add_access("acc"), state.add_access("acc")
    init = state.add_tasklet("init", {"inp"}, {"out"}, "out = inp")
    mult = state.add_tasklet("mult", {"a", "v"}, {"out"}, "out = a * v")
    store = state.add_tasklet("store", {"inp"}, {"out"}, "out = inp")
    state.add_memlet_path(b, rows, init, dst_conn="inp", memlet=dace.Memlet("b[i]"))
    state.add_edge(init, "out", acc_init, None, dace.Memlet(element))
    state.add_memlet_path(A, rows, cols, mult, dst_conn="a", memlet=dace.Memlet("A[i, j]"))
    state.add_memlet_path(x, rows, cols, mult, dst_conn="v", memlet=dace.Memlet("x[j]"))
    state.add_nedge(acc_init, cols, dace.Memlet())
    sum_into = dace.Memlet(element, wcr="lambda a, b: a + b", dynamic=accumulator == "length_one")
    state.add_memlet_path(mult, cols_exit, acc, src_conn="out", memlet=sum_into)
    state.add_edge(acc, None, store, "inp", dace.Memlet(element))
    state.add_memlet_path(store, rows_exit, y, src_conn="out", memlet=dace.Memlet("y[i]"))
    if accumulator == "element_filled_in_this_state":
        for edge in list(state.memlet_path(next(e for e in state.in_edges(init)))):
            state.remove_edge_and_connectors(edge)
        state.remove_nodes_from([b, init, acc_init])
        state.add_nedge(rows, cols, dace.Memlet())
        _, _, fill_exit = state.add_mapped_tasklet(
            "fill",
            dict(k="0:M"),
            {"inp": dace.Memlet("b[k]")},
            "out = inp",
            {"out": dace.Memlet("acc[k]")},
            schedule=dace.ScheduleType.GPU_Device,
            external_edges=True,
        )
        state.add_nedge(state.out_edges(fill_exit)[0].dst, rows, dace.Memlet())
    if accumulator == "element_filled_before":
        for edge in list(state.memlet_path(next(e for e in state.in_edges(init)))):
            state.remove_edge_and_connectors(edge)
        state.remove_nodes_from([b, init, acc_init])
        state.add_nedge(rows, cols, dace.Memlet())
        fill = sdfg.add_state_before(state)
        fill.add_mapped_tasklet(
            "fill",
            dict(k="0:M"),
            {"inp": dace.Memlet("b[k]")},
            "out = inp",
            {"out": dace.Memlet("acc[k]")},
            schedule=dace.ScheduleType.GPU_Device,
            external_edges=True,
        )
    sdfg.validate()
    return sdfg, rows


@pytest.mark.gpu
def test_warp_reduction_counts_the_initial_value_once():
    """Each lane's partial starts at the identity, so ``b[i]`` is added once, not once per lane."""
    import cupy as cp

    sdfg, rows = warp_matvec_plus()
    # A ``Default`` inner map reads as an explicit thread-block map to ``can_be_applied``; it is the one to stride.
    WarpTiling.apply_to(sdfg, mapentry=rows, verify=False)
    sdfg.validate()
    seeds = [
        node
        for node, parent in sdfg.all_nodes_recursive()
        if isinstance(node, dace.nodes.Tasklet) and node.label == "lane_partial_seed"
    ]
    assert len(seeds) == 1 and seeds[0].code.as_string.strip() == "__out = dace.float64(0.0)"
    assert seeds[0].language == dace.dtypes.Language.Python

    m, n = 37, 300
    rng = np.random.default_rng(0)
    A, x, b = rng.random((m, n)), rng.random(n), rng.random(m)
    y = cp.zeros(m)
    sdfg(A=cp.asarray(A), x=cp.asarray(x), b=cp.asarray(b), y=y, M=m, N=n)
    np.testing.assert_allclose(y.get(), b + A @ x, rtol=1e-12)


def test_warp_reduction_into_a_length_one_array_writes_a_value():
    """The lane fold into a length-1 accumulator array is a plain element write: a dynamic one inferred a pointer
    connector, emitted ``acc = ...`` and did not compile (sptrsv_level's row sum after scalar promotion)."""
    # Reproducer: lanereduce kept the dynamic flag of the WCR memlet it replaces (scifix-levels 12-07)
    sdfg, rows = warp_matvec_plus("length_one")
    WarpTiling.apply_to(sdfg, mapentry=rows, verify=False)
    sdfg.validate()
    dace.sdfg.infer_types.infer_connector_types(sdfg)
    ((fold, state),) = (
        (node, parent)
        for node, parent in sdfg.all_nodes_recursive()
        if isinstance(node, dace.nodes.Tasklet) and node.label == "lanereduce"
    )
    (out,) = state.out_edges(fold)
    assert not out.data.dynamic and out.data.wcr is None
    assert fold.out_connectors["__out"] == dace.float64
    # The lanes fold their partials by shuffles in the graph, and each adds the total to the accumulator
    assert fold.language == dace.Language.Python
    shuffles = [n for n in state.nodes() if isinstance(n, dace.nodes.Tasklet) and n.label == "warp_shuffle"]
    assert len(shuffles) == 5


@pytest.mark.gpu
@pytest.mark.parametrize("accumulator", ["element", "element_filled_before", "element_filled_in_this_state"])
def test_warp_reduction_into_a_device_element_of_the_kernel_is_folded_by_the_lanes(accumulator):
    """The lanes stride the reduction into ``acc[i]`` of a device array: each needs a partial, or every lane stores its
    own share over the others' (the running sum of a pooled mean in a kernel of its own)."""
    # Reproducer: convt2d_maxpool_htanh_mean_tanh, wrong and different between runs at size M
    import cupy as cp

    sdfg, rows = warp_matvec_plus(accumulator)
    WarpTiling.apply_to(sdfg, mapentry=rows, verify=False)
    sdfg.validate()
    m, n = 37, 300
    rng = np.random.default_rng(0)
    A, x, b = rng.random((m, n)), rng.random(n), rng.random(m)
    y = cp.zeros(m)
    sdfg(A=cp.asarray(A), x=cp.asarray(x), b=cp.asarray(b), y=y, M=m, N=n)
    np.testing.assert_allclose(y.get(), b + A @ x, rtol=1e-12)


def warp_matvec_leaves() -> dace.SDFG:
    """``y[i] += A[i, :] @ x``: the inner reduction leaves the kernel map into the one global element ``i`` owns."""
    sdfg = dace.SDFG("warp_matvec_leaves")
    for name, shape in (("A", ["M", "N"]), ("x", ["N"]), ("y", ["M"])):
        sdfg.add_array(name, shape, dace.float64, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    rows, rows_exit = state.add_map("rows", dict(i="0:M"), schedule=dace.ScheduleType.GPU_Device)
    cols, cols_exit = state.add_map("cols", dict(j="0:N"))
    A, x, y = (state.add_access(name) for name in "Axy")
    mult = state.add_tasklet("mult", {"a", "v"}, {"out"}, "out = a * v")
    state.add_memlet_path(A, rows, cols, mult, dst_conn="a", memlet=dace.Memlet("A[i, j]"))
    state.add_memlet_path(x, rows, cols, mult, dst_conn="v", memlet=dace.Memlet("x[j]"))
    state.add_memlet_path(
        mult, cols_exit, rows_exit, y, src_conn="out", memlet=dace.Memlet("y[i]", wcr="lambda a, b: a + b")
    )
    sdfg.validate()
    return sdfg, rows


@pytest.mark.gpu
def test_warp_reduction_leaving_the_kernel_counts_the_global_once():
    """The fold into an element the kernel owns reads ``y[i]`` once and adds every lane's partial to it."""
    import cupy as cp

    sdfg, rows = warp_matvec_leaves()
    WarpTiling.apply_to(sdfg, mapentry=rows, verify=False)
    sdfg.validate()
    ((fold, state),) = (
        (node, parent)
        for node, parent in sdfg.all_nodes_recursive()
        if isinstance(node, dace.nodes.Tasklet) and node.label == "lanereduce"
    )
    assert fold.language == dace.Language.Python and fold.code.as_string.count("__acc") == 1

    m, n = 37, 300
    rng = np.random.default_rng(0)
    A, x, initial = rng.random((m, n)), rng.random(n), rng.random(m)
    y = cp.asarray(initial)
    sdfg(A=cp.asarray(A), x=cp.asarray(x), y=y, M=m, N=n)
    np.testing.assert_allclose(y.get(), initial + A @ x, rtol=1e-12)


def warp_matvec_nested_body(depth: int) -> tuple[dace.SDFG, dace.nodes.MapEntry]:
    """``warp_matvec_leaves`` with the product ``depth`` nested SDFGs deep, each connector the whole of ``y``."""
    sdfg = dace.SDFG("warp_matvec_nested_body")
    body = dace.SDFG("body")
    for name, shape in (("A", ["M", "N"]), ("x", ["N"]), ("y", ["M"])):
        sdfg.add_array(name, shape, dace.float64, storage=dace.StorageType.GPU_Global)
        body.add_array(name, shape, dace.float64, storage=dace.StorageType.GPU_Global)
    inner = body.add_state()
    mult = inner.add_tasklet("mult", {"a", "v"}, {"out"}, "out = a * v")
    inner.add_edge(inner.add_read("A"), None, mult, "a", dace.Memlet("A[i, j]"))
    inner.add_edge(inner.add_read("x"), None, mult, "v", dace.Memlet("x[j]"))
    inner.add_edge(mult, "out", inner.add_write("y"), None, dace.Memlet("y[i]", wcr="lambda a, b: a + b"))
    symbols = {s: s for s in ("M", "N", "i", "j")}
    for _ in range(depth - 1):
        outer = dace.SDFG("body")
        for name, desc in body.arrays.items():
            outer.add_datadesc(name, desc.clone())
        middle = outer.add_state()
        body.name = "innermost"
        node = middle.add_nested_sdfg(body, {"A", "x"}, {"y"}, symbols)
        for name in ("A", "x"):
            middle.add_edge(middle.add_read(name), None, node, name, dace.Memlet.from_array(name, outer.arrays[name]))
        into_y = dace.Memlet("y[i]", wcr="lambda a, b: a + b")
        middle.add_edge(node, "y", middle.add_write("y"), None, into_y)
        body = outer
    state = sdfg.add_state()
    rows, rows_exit = state.add_map("rows", dict(i="0:M"), schedule=dace.ScheduleType.GPU_Device)
    cols, cols_exit = state.add_map("cols", dict(j="0:N"))
    nest = state.add_nested_sdfg(body, {"A", "x"}, {"y"}, symbols)
    for name in ("A", "x"):
        state.add_memlet_path(
            state.add_read(name),
            rows,
            cols,
            nest,
            dst_conn=name,
            memlet=dace.Memlet.from_array(name, sdfg.arrays[name]),
        )
    into_y = dace.Memlet("y[i]", wcr="lambda a, b: a + b")
    state.add_memlet_path(nest, cols_exit, rows_exit, state.add_write("y"), src_conn="y", memlet=into_y)
    sdfg.validate()
    return sdfg, rows


@pytest.mark.parametrize("depth", [1, 2])
def test_warp_reduction_restates_the_nested_connector_as_the_partial(depth):
    """The lanes' partial replaces the accumulator on the whole memlet tree, the nested SDFG's connector included."""
    # Reproducer: qe_regterg, "Connector describes Array (nvec, nkb), not the container" in BlockTileKernels
    sdfg, rows = warp_matvec_nested_body(depth)
    WarpTiling.apply_to(sdfg, mapentry=rows, verify=False)
    sdfg.validate()
    dace.sdfg.propagation.propagate_memlets_sdfg(sdfg)
    connectors = [
        (node.sdfg.arrays["y"], parent.sdfg.arrays[parent.out_edges(node)[0].data.data])
        for node, parent in sdfg.all_nodes_recursive()
        if isinstance(node, dace.nodes.NestedSDFG) and node.label in ("body", "innermost")
    ]
    assert len(connectors) == depth
    assert all(isinstance(inside, dace.data.Scalar) and isinstance(out, dace.data.Scalar) for inside, out in connectors)


@pytest.mark.gpu
@pytest.mark.parametrize("depth", [1, 2])
def test_warp_reduction_from_a_nested_body_adds_every_product_once(depth):
    """The nested body folds into the lane partial, which is then added to ``y[i]``."""
    import cupy as cp

    sdfg, rows = warp_matvec_nested_body(depth)
    WarpTiling.apply_to(sdfg, mapentry=rows, verify=False)
    m, n = 37, 300
    rng = np.random.default_rng(0)
    A, x, b = rng.random((m, n)), rng.random(n), rng.random(m)
    y = cp.asarray(b)
    sdfg(A=cp.asarray(A), x=cp.asarray(x), y=y, M=m, N=n)
    np.testing.assert_allclose(y.get(), b + A @ x, rtol=1e-12)


def warp_two_consumers_in_a_nested_body(outer_tmp: str | None) -> tuple[dace.SDFG, dace.nodes.MapEntry]:
    """Every kernel iteration is a nested SDFG whose two maps read its transient row ``tmp``. The kernel's SDFG has no
    ``tmp`` (``outer_tmp`` None) or an unrelated one of another type and shape."""
    sdfg = dace.SDFG("warp_two_consumers_in_a_nested_body")
    body = dace.SDFG("body")
    for name in ("A", "out1", "out2"):
        for owner in (sdfg, body):
            owner.add_array(name, ["M", "N"], dace.float64, storage=dace.StorageType.GPU_Global)
    body.add_transient("tmp", ["N"], dace.float64, storage=dace.StorageType.GPU_Global)
    inner = body.add_state()
    tmp = inner.add_access("tmp")
    inner.add_mapped_tasklet(
        "fill",
        dict(j="0:N"),
        {"a": dace.Memlet("A[i, j]")},
        "out = 2 * a",
        {"out": dace.Memlet("tmp[j]")},
        input_nodes={"A": inner.add_read("A")},
        output_nodes={"tmp": tmp},
        external_edges=True,
    )
    for k, name in enumerate(("out1", "out2"), 1):
        inner.add_mapped_tasklet(
            f"use{k}",
            {f"j{k}": "0:N"},
            {"t": dace.Memlet(f"tmp[j{k}]")},
            f"out = t + {k}",
            {"out": dace.Memlet(f"{name}[i, j{k}]")},
            input_nodes={"tmp": tmp},
            output_nodes={name: inner.add_write(name)},
            external_edges=True,
        )
    if outer_tmp is not None:
        sdfg.add_scalar("tmp", dace.int32, transient=True)
    state = sdfg.add_state()
    rows, rows_exit = state.add_map("rows", dict(i="0:M"), schedule=dace.ScheduleType.GPU_Device)
    nest = state.add_nested_sdfg(body, {"A"}, {"out1", "out2"}, {s: s for s in ("M", "N", "i")})
    whole = {name: dace.Memlet.from_array(name, sdfg.arrays[name]) for name in ("A", "out1", "out2")}
    state.add_memlet_path(state.add_read("A"), rows, nest, dst_conn="A", memlet=whole["A"])
    for name in ("out1", "out2"):
        state.add_memlet_path(nest, rows_exit, state.add_write(name), src_conn=name, memlet=whole[name])
    sdfg.validate()
    return sdfg, rows


@pytest.mark.parametrize("outer_tmp", [None, "int32 scalar"])
def test_warp_replica_buffer_has_the_descriptor_of_the_nested_one(outer_tmp):
    """The buffer of a replicated map is a copy of the one in the map's own SDFG, not of an outer namesake."""
    # Reproducer: replicate_maps read the outer SDFG's arrays for a buffer of a nested one
    sdfg, rows = warp_two_consumers_in_a_nested_body(outer_tmp)
    WarpTiling.apply_to(sdfg, mapentry=rows, verify=False)
    sdfg.validate()
    (body,) = (
        node.sdfg
        for node, _ in sdfg.all_nodes_recursive()
        if isinstance(node, dace.nodes.NestedSDFG) and node.label == "body"
    )
    buffers = [desc for desc in body.arrays.values() if desc.transient]
    assert len(buffers) == 2
    assert all(desc.is_equivalent(body.arrays["tmp"]) for desc in buffers)


@pytest.mark.gpu
def test_warp_replicated_map_feeds_both_consumers():
    """Each consumer reads the row its own copy of the producer wrote."""
    import cupy as cp

    sdfg, rows = warp_two_consumers_in_a_nested_body(None)
    WarpTiling.apply_to(sdfg, mapentry=rows, verify=False)
    m, n = 7, 300
    A = np.random.default_rng(0).random((m, n))
    out1, out2 = cp.zeros((m, n)), cp.zeros((m, n))
    sdfg(A=cp.asarray(A), out1=out1, out2=out2, M=m, N=n)
    np.testing.assert_allclose(out1.get(), 2 * A + 1, rtol=1e-12)
    np.testing.assert_allclose(out2.get(), 2 * A + 2, rtol=1e-12)


def warp_two_sums_through_one_connector() -> tuple[dace.SDFG, dace.nodes.MapEntry]:
    """``y[i] += A[i, :] @ x + B[i, :] @ x`` with both tasklets folding through one exit connector of the inner map."""
    sdfg = dace.SDFG("warp_two_sums_through_one_connector")
    for name, shape in (("A", ["M", "N"]), ("B", ["M", "N"]), ("x", ["N"]), ("y", ["M"])):
        sdfg.add_array(name, shape, dace.float64, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    rows, rows_exit = state.add_map("rows", dict(i="0:M"), schedule=dace.ScheduleType.GPU_Device)
    cols, cols_exit = state.add_map("cols", dict(j="0:N"))
    x, y = state.add_access("x"), state.add_access("y")
    rows_exit.add_in_connector("IN_y")
    rows_exit.add_out_connector("OUT_y")
    cols_exit.add_in_connector("IN_y")
    cols_exit.add_out_connector("OUT_y")
    total = "lambda a, b: a + b"
    for name in "AB":
        mult = state.add_tasklet(f"mult_{name}", {"a", "v"}, {"out"}, "out = a * v")
        state.add_memlet_path(state.add_read(name), rows, cols, mult, dst_conn="a", memlet=dace.Memlet(f"{name}[i, j]"))
        state.add_memlet_path(x, rows, cols, mult, dst_conn="v", memlet=dace.Memlet("x[j]"))
        state.add_edge(mult, "out", cols_exit, "IN_y", dace.Memlet("y[i]", wcr=total))
    state.add_edge(cols_exit, "OUT_y", rows_exit, "IN_y", dace.Memlet("y[i]", wcr=total))
    state.add_edge(rows_exit, "OUT_y", y, None, dace.Memlet("y[0:M]", wcr=total))
    sdfg.validate()
    return sdfg, rows


def test_warp_reduction_moves_every_edge_of_a_shared_connector_to_the_partial():
    """Every tasklet behind the connector folds into the lane partial, not only the first."""
    # Reproducer: a fused multi-direction stencil raised InvalidSDFGEdgeError in the lane version
    sdfg, rows = warp_two_sums_through_one_connector()
    WarpTiling.apply_to(sdfg, mapentry=rows, verify=False)
    sdfg.validate()


@pytest.mark.gpu
def test_warp_reduction_through_a_shared_connector_adds_every_sum():
    """One lane partial holds both sums and the global is counted once."""
    import cupy as cp

    sdfg, rows = warp_two_sums_through_one_connector()
    WarpTiling.apply_to(sdfg, mapentry=rows, verify=False)

    m, n = 37, 300
    rng = np.random.default_rng(0)
    A, B, x, initial = rng.random((m, n)), rng.random((m, n)), rng.random(n), rng.random(m)
    y = cp.asarray(initial)
    sdfg(A=cp.asarray(A), B=cp.asarray(B), x=cp.asarray(x), y=y, M=m, N=n)
    np.testing.assert_allclose(y.get(), initial + A @ x + B @ x, rtol=1e-12)


def warp_two_connectors(second_wcr: str | None) -> tuple[dace.SDFG, dace.nodes.MapEntry]:
    """``A[i, j]`` summed into ``y[i]`` and ``B[i, j]`` written or summed there, each through its own connector."""
    sdfg = dace.SDFG(f"warp_two_connectors_{'sum' if second_wcr else 'write'}")
    for name, shape in (("A", ["M", "N"]), ("B", ["M", "N"]), ("y", ["M"])):
        sdfg.add_array(name, shape, dace.float64, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    rows, rows_exit = state.add_map("rows", dict(i="0:M"), schedule=dace.ScheduleType.GPU_Device)
    cols, cols_exit = state.add_map("cols", dict(j="0:N"), schedule=dace.ScheduleType.Sequential)
    for name, wcr in (("A", "lambda a, b: a + b"), ("B", second_wcr)):
        copy = state.add_tasklet(f"copy_{name}", {"a"}, {"out"}, "out = a")
        state.add_memlet_path(state.add_read(name), rows, cols, copy, dst_conn="a", memlet=dace.Memlet(f"{name}[i, j]"))
        for exit_node, source, connector in ((cols_exit, copy, "out"), (rows_exit, cols_exit, f"OUT_{name}")):
            exit_node.add_in_connector(f"IN_{name}")
            exit_node.add_out_connector(f"OUT_{name}")
            state.add_edge(source, connector, exit_node, f"IN_{name}", dace.Memlet("y[i]", wcr=wcr))
        state.add_edge(rows_exit, f"OUT_{name}", state.add_write("y"), None, dace.Memlet("y[0:M]", wcr=wcr))
    sdfg.validate()
    return sdfg, rows


def test_a_plain_write_beside_a_reduction_gets_no_lanes():
    """Lanes would fold the sum after every plain write, so the kernel keeps one thread per row."""
    sdfg, rows = warp_two_connectors(None)
    assert not WarpTiling.can_be_applied_to(sdfg, mapentry=rows)
    sdfg, rows = warp_two_connectors("lambda a, b: a + b")
    assert WarpTiling.can_be_applied_to(sdfg, mapentry=rows)


@pytest.mark.gpu
def test_warp_reductions_through_two_connectors_add_both_sums():
    """Each fold reads the element after the one before wrote it."""
    import cupy as cp

    sdfg, rows = warp_two_connectors("lambda a, b: a + b")
    WarpTiling.apply_to(sdfg, mapentry=rows)

    m, n = 37, 300
    rng = np.random.default_rng(0)
    A, B, initial = rng.random((m, n)), rng.random((m, n)), rng.random(m)
    y = cp.asarray(initial)
    sdfg(A=cp.asarray(A), B=cp.asarray(B), y=y, M=m, N=n)
    np.testing.assert_allclose(y.get(), initial + A.sum(1) + B.sum(1), rtol=1e-12)


@pytest.mark.gpu
def test_warp_reduction_over_fewer_terms_than_lanes_counts_each_once():
    """A map shorter than a warp still splits its sums: the lanes past its end add the identity."""
    import cupy as cp

    sdfg, rows = warp_two_connectors("lambda a, b: a + b")
    [cols] = [n for n, parent in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry) and n.label == "cols"]
    cols.map.range = dace.subsets.Range([(0, 7, 1)])
    cols.map.schedule = dace.ScheduleType.Default
    WarpTiling.apply_to(sdfg, mapentry=rows, verify=False)

    m, n = 37, 8
    rng = np.random.default_rng(0)
    A, B, initial = rng.random((m, n)), rng.random((m, n)), rng.random(m)
    y = cp.asarray(initial)
    sdfg(A=cp.asarray(A), B=cp.asarray(B), y=y, M=m, N=n)
    np.testing.assert_allclose(y.get(), initial + A.sum(1) + B.sum(1), rtol=1e-12)


def test_warp_tiling_skips_an_ordering_edge_into_a_tasklet():
    """An inner map exit ordered before a tasklet by an empty edge (bout_arakawa's GPU kernel) is lane-strided."""
    sdfg = dace.SDFG("warp_ordering_edge_into_tasklet")
    for name, shape in (("A", ["M", "N"]), ("B", ["M", "N"]), ("C", ["M"])):
        sdfg.add_array(name, shape, dace.float64, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    rows, rows_exit = state.add_map("rows", dict(i="0:M"), schedule=dace.ScheduleType.GPU_Device)
    cols, cols_exit = state.add_map("cols", dict(j="0:N"))
    A, B, C = (state.add_access(name) for name in "ABC")
    copy = state.add_tasklet("copy", {"inp"}, {"out"}, "out = inp")
    edge = state.add_tasklet("edge", {}, {"out"}, "out = 1.0")
    state.add_memlet_path(A, rows, cols, copy, dst_conn="inp", memlet=dace.Memlet("A[i, j]"))
    state.add_memlet_path(copy, cols_exit, rows_exit, B, src_conn="out", memlet=dace.Memlet("B[i, j]"))
    state.add_nedge(cols_exit, edge, dace.Memlet())
    state.add_memlet_path(edge, rows_exit, C, src_conn="out", memlet=dace.Memlet("C[i]"))
    sdfg.validate()

    WarpTiling.apply_to(sdfg, mapentry=rows, verify=False)
    sdfg.validate()
    assert str(cols.map.range[0][2]) == "32"


def forces_over_all_bodies(nested: bool) -> tuple[dace.SDFG, dace.nodes.MapEntry]:
    """``acc[i, k] += x[j] * w[k]`` for k in 0..2 and ``total[0] += x[j]`` over all ``j``, in a kernel over ``i``: the
    elements of ``acc`` share one exit connector and ``total`` belongs to no iteration. With ``nested`` the loop over
    ``j`` is inside a nested SDFG, as an inlined function leaves it."""
    sdfg = dace.SDFG("forces_over_all_bodies")
    body = dace.SDFG("body") if nested else sdfg
    for owner in dict.fromkeys((sdfg, body)):
        owner.add_array("x", ["N"], dace.float64, storage=dace.StorageType.GPU_Global)
        owner.add_array("acc", ["M", 3], dace.float64, storage=dace.StorageType.GPU_Global)
        owner.add_array("total", [1], dace.float64, storage=dace.StorageType.GPU_Global)
    state = body.add_state()
    add = "lambda a, b: a + b"
    scopes = [] if nested else [state.add_map("rows", dict(i="0:M"), schedule=dace.ScheduleType.GPU_Device)]
    scopes.append(state.add_map("terms", dict(j="0:N"), schedule=dace.ScheduleType.Sequential))
    entries, exits = [s[0] for s in scopes], [s[1] for s in scopes][::-1]
    tasklet = state.add_tasklet("pair", {"a"}, {"o0", "o1", "o2", "s"}, "o0 = a\no1 = 2 * a\no2 = 3 * a\ns = a")
    state.add_memlet_path(state.add_read("x"), *entries, tasklet, dst_conn="a", memlet=dace.Memlet("x[j]"))
    for name, outputs, subset in (("acc", ("o0", "o1", "o2"), "acc[i, 0:3]"), ("total", ("s",), "total[0]")):
        for scope_exit in exits:
            scope_exit.add_in_connector(f"IN_{name}")
            scope_exit.add_out_connector(f"OUT_{name}")
        for k, output in enumerate(outputs):
            element = f"acc[i, {k}]" if name == "acc" else "total[0]"
            state.add_edge(tasklet, output, exits[0], f"IN_{name}", dace.Memlet(element, wcr=add))
        if not nested:
            row = dace.Memlet(subset, wcr=add)
            state.add_edge(exits[0], f"OUT_{name}", exits[1], f"IN_{name}", row)
        whole = subset if nested else {"acc": "acc[0:M, 0:3]", "total": "total[0]"}[name]
        state.add_edge(exits[-1], f"OUT_{name}", state.add_write(name), None, dace.Memlet(whole, wcr=add))
    rows = entries[0]

    if nested:
        outer = sdfg.add_state()
        rows, rows_exit = outer.add_map("rows", dict(i="0:M"), schedule=dace.ScheduleType.GPU_Device)
        nest = outer.add_nested_sdfg(body, {"x"}, {"acc", "total"}, {s: s for s in ("M", "N", "i")})
        outer.add_memlet_path(outer.add_read("x"), rows, nest, dst_conn="x", memlet=dace.Memlet("x[0:N]"))
        for name, subset in (("acc", "acc[0:M, 0:3]"), ("total", "total[0]")):
            outer.add_memlet_path(
                nest, rows_exit, outer.add_write(name), src_conn=name, memlet=dace.Memlet(subset, wcr=add)
            )
    sdfg.validate()
    return sdfg, rows


def reductions_inside_the_lane_loop(sdfg: dace.SDFG) -> list[str]:
    """The device containers a tasklet inside a strided lane map still reduces into, one atomic per term each."""
    return [
        edge.data.data
        for state in (s for nested in sdfg.all_sdfgs_recursive() for s in nested.states())
        for edge in state.edges()
        if isinstance(edge.src, dace.nodes.Tasklet)
        and edge.data.wcr is not None
        and isinstance(edge.dst, dace.nodes.MapExit)
        and state.sdfg.arrays[edge.data.data].storage == dace.StorageType.GPU_Global
    ]


@pytest.mark.parametrize("nested", [False, True])
def test_warp_reductions_the_block_cannot_fold_accumulate_per_lane(nested):
    sdfg, rows = forces_over_all_bodies(nested)
    WarpTiling.apply_to(sdfg, mapentry=rows, verify=False)
    sdfg.validate()
    assert reductions_inside_the_lane_loop(sdfg) == []


@pytest.mark.gpu
@pytest.mark.parametrize("nested", [False, True])
def test_warp_per_lane_partials_add_every_term_once(nested):
    import cupy as cp

    sdfg, rows = forces_over_all_bodies(nested)
    WarpTiling.apply_to(sdfg, mapentry=rows, verify=False)
    m, n = 37, 300
    x = np.arange(n, dtype=np.float64)
    acc, total = cp.ones((m, 3)), cp.ones(1)
    sdfg(x=cp.asarray(x), acc=acc, total=total, M=m, N=n)
    np.testing.assert_allclose(acc.get(), 1 + x.sum() * np.tile([1.0, 2.0, 3.0], (m, 1)), rtol=1e-12)
    np.testing.assert_allclose(total.get(), 1 + m * x.sum(), rtol=1e-12)


def test_warp_reads_an_element_filled_in_this_state_from_the_filled_node():
    """The fold starts at the element's value: it reads the node the fill writes, not a read node of its own that
    nothing orders after the fill."""
    sdfg, rows = warp_matvec_plus("element_filled_in_this_state")
    WarpTiling.apply_to(sdfg, mapentry=rows, verify=False)
    sdfg.validate()
    (state,) = sdfg.states()
    unordered = [n for n in state.source_nodes() if isinstance(n, dace.nodes.AccessNode) and n.data == "acc"]
    assert unordered == []


def lanes_kernel(form: str) -> tuple[dace.SDFG, dace.nodes.MapEntry]:
    """A kernel over ``i`` whose lanes reduce over ``j`` into a global array in a ``form`` no lane partial stands for."""
    sdfg = dace.SDFG(f"lanes_{form}")
    for size in ("M", "N"):
        sdfg.add_symbol(size, dace.int64)
    sdfg.add_array("x", ["N"], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("acc", ["N"], dace.float64, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    rows, rows_exit = state.add_map("rows", dict(i="0:M"), schedule=dace.ScheduleType.GPU_Device)
    terms, terms_exit = state.add_map("terms", dict(j="0:N"), schedule=dace.ScheduleType.Sequential)
    code, element = "out = a", "acc[0]"
    wcr = "lambda a, b: a + b"
    if form == "varies_along_the_lanes":
        element = "acc[j]"
    elif form == "dynamic":
        code = "if a > 2:\n    out = a"
    elif form == "custom":
        wcr = "lambda a, b: a + b + a * b"
    elif form == "two_elements":
        code, element = "out[0] = a\nout[1] = a", "acc[0:2]"
    tasklet = state.add_tasklet("term", {"a"}, {"out"}, code)
    state.add_memlet_path(state.add_read("x"), rows, terms, tasklet, dst_conn="a", memlet=dace.Memlet("x[j]"))
    written = dace.Memlet(element, wcr=wcr, dynamic=form == "dynamic")
    state.add_memlet_path(tasklet, terms_exit, rows_exit, state.add_write("acc"), src_conn="out", memlet=written)
    sdfg.validate()
    return sdfg, rows


@pytest.mark.parametrize("form", ["varies_along_the_lanes", "dynamic", "custom", "two_elements"])
def test_warp_leaves_a_reduction_no_lane_partial_stands_for(form):
    sdfg, rows = lanes_kernel(form)
    WarpTiling.apply_to(sdfg, mapentry=rows, verify=False)
    sdfg.validate()
    assert reductions_inside_the_lane_loop(sdfg) == ["acc"]
    assert not [name for nested in sdfg.all_sdfgs_recursive() for name in nested.arrays if "_lane" in name]


@pytest.mark.gpu
def test_warp_reduction_that_varies_along_the_lanes_adds_every_term_once():
    import cupy as cp

    sdfg, rows = lanes_kernel("varies_along_the_lanes")
    WarpTiling.apply_to(sdfg, mapentry=rows, verify=False)
    m, n = 37, 300
    x = np.arange(n, dtype=np.float64)
    acc = cp.ones(n)
    sdfg(x=cp.asarray(x), acc=acc, M=m, N=n)
    np.testing.assert_allclose(acc.get(), 1 + m * x, rtol=1e-12)


if __name__ == "__main__":
    test_warp_softmax()
    test_warp_reduction_counts_the_initial_value_once()
    test_warp_reduction_into_a_length_one_array_writes_a_value()
    test_warp_reduction_leaving_the_kernel_counts_the_global_once()
    test_warp_reduction_moves_every_edge_of_a_shared_connector_to_the_partial()
    test_warp_reduction_through_a_shared_connector_adds_every_sum()
    test_a_plain_write_beside_a_reduction_gets_no_lanes()
    test_warp_reductions_through_two_connectors_add_both_sums()
    test_warp_reduction_over_fewer_terms_than_lanes_counts_each_once()
    test_warp_tiling_skips_an_ordering_edge_into_a_tasklet()
    for nested in (False, True):
        test_warp_reductions_the_block_cannot_fold_accumulate_per_lane(nested)
        test_warp_per_lane_partials_add_every_term_once(nested)
    test_warp_reads_an_element_filled_in_this_state_from_the_filled_node()
    for form in ("varies_along_the_lanes", "dynamic", "custom", "two_elements"):
        test_warp_leaves_a_reduction_no_lane_partial_stands_for(form)
    test_warp_reduction_that_varies_along_the_lanes_adds_every_term_once()
