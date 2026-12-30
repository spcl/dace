# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import copy
import os
import uuid
from typing import Any

import numpy as np
import pytest
import sympy

import dace
from dace import SDFG, SDFGState
from dace import data as dace_data
from dace import symbolic as dace_symbolic
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.dealias import convert_legacy_nested_sdfgs
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation import pass_pipeline as ppl
from dace.transformation.dataflow import MapExpansion, MapFusionVertical
from dace.transformation.dataflow.map_fusion_helper import is_node_reachable_from
from dace.transformation.passes import FuseMaps
from dace.transformation.passes.dead_dataflow_elimination import DeadDataflowElimination


def count_nodes(
    graph: SDFG | SDFGState,
    node_type: tuple[type, ...] | type,
    return_nodes: bool = False,
) -> int | list[nodes.Node]:
    """Counts the number of nodes of a particular type in `graph`.

    If `graph` is an SDFGState then only count the nodes inside this state,
    but if `graph` is an SDFG count in all states.

    Args:
        graph: The graph to scan.
        node_type: The type or sequence of types of nodes to look for.
    """

    states = graph.states() if isinstance(graph, dace.SDFG) else [graph]
    found_nodes: list[nodes.Node] = []
    for state_nodes in states:
        found_nodes.extend(node for node in state_nodes.nodes() if isinstance(node, node_type))
    if return_nodes:
        return found_nodes
    return len(found_nodes)


def unique_name(name: str) -> str:
    """Adds a unique string to `name`."""
    maximal_length = 200
    unique_sufix = str(uuid.uuid1()).replace("-", "_")
    if len(name) > (maximal_length - len(unique_sufix)):
        name = name[: (maximal_length - len(unique_sufix) - 1)]
    return f"{name}_{unique_sufix}"


def make_sdfg_args(sdfg: dace.SDFG, spec: dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    if spec:
        sdfg = copy.deepcopy(sdfg)
        sdfg.replace_dict(spec)
    ref = {
        name: (
            np.array(np.random.rand(*desc.shape), copy=True, dtype=desc.dtype.as_numpy_dtype())
            if isinstance(desc, dace_data.Array)
            else np.array(np.random.rand(1), copy=True, dtype=desc.dtype.as_numpy_dtype())[0]
        )
        for name, desc in sdfg.arrays.items()
        if not desc.transient
    }
    if spec:
        ref.update(spec)
    res = copy.deepcopy(ref)

    for args in [res, ref]:
        for arg, value in args.items():
            if arg not in sdfg.arrays:
                continue
            desc = sdfg.arrays[arg]
            if desc.transient or (not isinstance(desc, dace_data.Array)):
                continue
            val_strides = tuple(ss // value.itemsize for ss in value.strides)
            assert val_strides == desc.strides

    return ref, res


def compile_and_run_sdfg(
    sdfg: dace.SDFG,
    *args: Any,
    **kwargs: Any,
) -> dace.codegen.CompiledSDFG:
    """This function guarantees that the SDFG is compiled and run.

    This function will modify the name of the SDFG to ensure that the code is
    regenerated and recompiled properly. It will also suppress warnings about
    shared objects that are loaded multiple times.
    """

    with dace.config.set_temporary("compiler.use_cache", value=False):
        sdfg_clone = copy.deepcopy(sdfg)

        sdfg_clone.name = unique_name(sdfg_clone.name)
        sdfg_clone._recompile = True
        sdfg_clone._regenerate_code = True  # TODO(phimuell): Find out if it has an effect.
        csdfg = sdfg_clone.compile()
        csdfg(*args, **kwargs)

    return csdfg


def apply_fusion(
    sdfg: SDFG,
    removed_maps: int | None = None,
    final_maps: int | None = None,
    unspecific: bool = False,
    apply_once: bool = False,
    strict_dataflow: bool = True,
    allow_intermediates_with_symbolic_size: bool | None = None,
    map_fusion_opt: dict[str, Any] = dict(),
    where: dict[str, dace.nodes.Node] | None = None,
) -> SDFG:
    """Applies the Map fusion transformation.

    The function checks that the number of maps has been reduced, it is also possible
    to specify the number of removed maps. It is also possible to specify the final
    number of maps.
    If `unspecific` is set to `True` then the function will just apply the
    transformation and not check if maps were removed at all.
    If `strict_dataflow` is set to `True`, the default, then the function will perform
    the fusion in strict dataflow mode.
    """
    num_maps_before = None if unspecific else count_nodes(sdfg, nodes.MapEntry)

    with dace.config.temporary_config():
        dace.Config.set("optimizer", "match_exception", value=True)
        if where is not None:
            assert apply_once
            options = {"strict_dataflow": strict_dataflow}
            if allow_intermediates_with_symbolic_size is not None:
                options = options | {"allow_intermediates_with_symbolic_size": allow_intermediates_with_symbolic_size}
            MapFusionVertical.apply_to(
                sdfg=sdfg,
                options=options | map_fusion_opt,
                expr_index=0,
                verify=True,
                **where,
            )
            sdfg.validate()
        else:
            map_fusion = MapFusionVertical(
                strict_dataflow=strict_dataflow,
                allow_intermediates_with_symbolic_size=allow_intermediates_with_symbolic_size,
                **map_fusion_opt,
            )
            apply_function = sdfg.apply_transformations if apply_once else sdfg.apply_transformations_repeated
            apply_function(map_fusion, validate=True, validate_all=True)

    if unspecific:
        return sdfg

    num_maps_after = count_nodes(sdfg, nodes.MapEntry)
    has_processed = False
    if removed_maps is not None:
        has_processed = True
        rm = num_maps_before - num_maps_after
        assert rm == removed_maps, f"Expected to remove {removed_maps} but removed {rm}"
    if final_maps is not None:
        has_processed = True
        assert final_maps == num_maps_after, (
            f"Expected that only {final_maps} maps remain, but there are sill {num_maps_after}."
        )
    if not has_processed:
        assert num_maps_after < num_maps_before, f"Maps after: {num_maps_after}; Maps before: {num_maps_before}"
    return sdfg


@dace.program
def fusion_simple(A: dace.float32[10, 20], B: dace.float32[10, 20], out: dace.float32[1]):
    tmp = dace.define_local([10, 20], dtype=A.dtype)
    tmp_2 = dace.define_local([10, 20], dtype=A.dtype)
    for i, j in dace.map[0:10, 0:20]:
        with dace.tasklet:
            a << A[i, j]
            b >> tmp[i, j]

            b = a * a

    for i, j in dace.map[0:10, 0:20]:
        with dace.tasklet:
            a << tmp[i, j]
            b << B[i, j]
            c >> tmp_2[i, j]

            c = a + b

    for i, j in dace.map[0:10, 0:20]:
        with dace.tasklet:
            a << tmp_2[i, j]
            b >> out(1, lambda a, b: a + b)[0]

            b = a


@dace.program
def fusion_rename(A: dace.float32[10, 20], B: dace.float32[10, 20], out: dace.float32[1]):
    tmp = dace.define_local([10, 20], dtype=A.dtype)
    tmp_2 = dace.define_local([10, 20], dtype=A.dtype)
    for i, j in dace.map[0:10, 0:20]:
        with dace.tasklet:
            a << A[i, j]
            b >> tmp[i, j]

            b = a * a

    for i, j in dace.map[0:20, 0:10]:
        with dace.tasklet:
            a << tmp[j, i]
            b << B[j, i]
            c >> tmp_2[j, i]

            c = a + b

    for m, n in dace.map[0:10, 0:20]:
        with dace.tasklet:
            a << tmp_2[m, n]
            b >> out(1, lambda a, b: a + b)[0]

            b = a


@dace.program
def multiple_fusions(A: dace.float32[10, 20], B: dace.float32[10, 20], C: dace.float32[10, 20], out: dace.float32[1]):
    A_prime = dace.define_local([10, 20], dtype=A.dtype)
    A_prime_copy = dace.define_local([10, 20], dtype=A.dtype)
    for i, j in dace.map[0:10, 0:20]:
        with dace.tasklet:
            inp << A[i, j]
            out1 >> out(1, lambda a, b: a + b)[0]
            out2 >> A_prime[i, j]
            out3 >> A_prime_copy[i, j]
            out1 = inp
            out2 = inp * inp
            out3 = inp * inp

    for i, j in dace.map[0:10, 0:20]:
        with dace.tasklet:
            inp << A_prime[i, j]
            out1 >> B[i, j]
            out1 = inp + 1

    for i, j in dace.map[0:10, 0:20]:
        with dace.tasklet:
            inp << A_prime_copy[i, j]
            out2 >> C[i, j]
            out2 = inp + 2


@dace.program
def fusion_chain(A: dace.float32[10, 20], B: dace.float32[10, 20]):
    tmp1 = A * 2
    tmp2 = tmp1 * 4
    B[:] = tmp2 + 5


@dace.program
def fusion_with_transient(A: dace.float64[2, 20]):
    res = np.ndarray([2, 20], dace.float64)
    for i in dace.map[0:20]:
        for j in dace.map[0:2]:
            with dace.tasklet:
                a << A[j, i]
                t >> res[j, i]
                t = a * a
    for i in dace.map[0:20]:
        for j in dace.map[0:2]:
            with dace.tasklet:
                t << res[j, i]
                o >> A[j, i]
                o = t * 2


@dace.program
def fusion_shared_output(A: dace.float32[10, 20], B: dace.float32[10, 20], C: dace.float32[10, 20]):
    tmp = A + 3
    B[:] = tmp * 4
    C[:] = tmp / 6


@dace.program
def fusion_indirect_access(A: dace.float32[100], B: dace.float32[100], idx: dace.int32[30], out: dace.float32[30]):
    tmp = (A + B * 2) + 3
    out[:] = tmp[idx]


def make_interstate_transient_fusion_sdfg():
    sdfg = dace.SDFG(unique_name("interstate_transient_fusion"))
    state1 = sdfg.add_state("state1", is_start_block=True)
    state2 = sdfg.add_state_after(state1, "state2")

    for name in ["A", "B", "C", "D"]:
        sdfg.add_array(name, shape=(20, 20), dtype=dace.float64, transient=False)
    sdfg.arrays["B"].transient = True

    A1, B1, C1 = (state1.add_access(name) for name in ["A", "B", "C"])
    state1.add_mapped_tasklet(
        "map_1_1",
        map_ranges={"__i0": "0:20", "__i1": "0:20"},
        inputs={"__in1": dace.Memlet("A[__i0, __i1]")},
        code="__out = __in1 + 20",
        outputs={"__out": dace.Memlet("B[__i0, __i1]")},
        input_nodes={"A": A1},
        output_nodes={"B": B1},
        external_edges=True,
    )
    state1.add_mapped_tasklet(
        "map_2_1",
        map_ranges={"__i3": "0:20", "__i4": "0:20"},
        inputs={"__in1": dace.Memlet("B[__i3, __i4]")},
        code="__out = __in1 + 10",
        outputs={"__out": dace.Memlet("C[__i3, __i4]")},
        input_nodes={"B": B1},
        output_nodes={"C": C1},
        external_edges=True,
    )

    B2, D2 = (state2.add_access(name) for name in ["B", "D"])
    state2.add_mapped_tasklet(
        "map_1_2",
        map_ranges={"__i4": "0:20", "__i3": "0:20"},
        inputs={"__in1": dace.Memlet("B[__i4, __i3]")},
        code="__out = __in1 + 6",
        outputs={"__out": dace.Memlet("D[__i4, __i3]")},
        input_nodes={"B": B2},
        output_nodes={"D": D2},
        external_edges=True,
    )

    return sdfg, state1, state2


def test_fusion_simple():
    sdfg = fusion_simple.to_sdfg(simplify=True)
    sdfg = apply_fusion(sdfg, final_maps=1)

    A = np.random.rand(10, 20).astype(np.float32)
    B = np.random.rand(10, 20).astype(np.float32)
    out = np.zeros(shape=1, dtype=np.float32)
    compile_and_run_sdfg(sdfg, A=A, B=B, out=out)

    diff = abs(np.sum(A * A + B) - out)
    print("Difference:", diff)
    assert diff <= 1e-3


def test_fusion_rename():
    sdfg = fusion_rename.to_sdfg(simplify=True)
    sdfg = apply_fusion(sdfg, final_maps=1)

    A = np.random.rand(10, 20).astype(np.float32)
    B = np.random.rand(10, 20).astype(np.float32)
    out = np.zeros(shape=1, dtype=np.float32)
    compile_and_run_sdfg(sdfg, A=A, B=B, out=out)

    diff = abs(np.sum(A * A + B) - out)
    print("Difference:", diff)
    assert diff <= 1e-3


def test_fusion_shared():
    sdfg = fusion_shared_output.to_sdfg(simplify=True)
    sdfg = apply_fusion(sdfg)

    A = np.random.rand(10, 20).astype(np.float32)
    B = np.random.rand(10, 20).astype(np.float32)
    C = np.random.rand(10, 20).astype(np.float32)

    B_res = (A + 3) * 4
    C_res = (A + 3) / 6
    sdfg(A=A, B=B, C=C)

    assert np.allclose(B_res, B)
    assert np.allclose(C_res, C)


def test_indirect_accesses():
    sdfg = fusion_indirect_access.to_sdfg(simplify=True)
    sdfg = apply_fusion(sdfg, final_maps=2)

    A = np.random.rand(100).astype(np.float32)
    B = np.random.rand(100).astype(np.float32)
    idx = ((np.random.rand(30) * 100) % 100).astype(np.int32)
    out = np.zeros(shape=30, dtype=np.float32)

    res = ((A + B * 2) + 3)[idx]
    compile_and_run_sdfg(sdfg, A=A, B=B, idx=idx, out=out)

    assert np.allclose(res, out)


def test_multiple_fusions():
    sdfg = multiple_fusions.to_sdfg(simplify=True)

    sdfg.save(os.path.join("_dacegraphs", "before2.sdfg"))
    sdfg.simplify()
    sdfg = apply_fusion(sdfg)

    A = np.random.rand(10, 20).astype(np.float32)
    B = np.zeros_like(A)
    C = np.zeros_like(A)
    out = np.zeros(shape=1, dtype=np.float32)
    compile_and_run_sdfg(sdfg, A=A, B=B, C=C, out=out)
    diff1 = np.linalg.norm(A * A + 1 - B)
    diff2 = np.linalg.norm(A * A + 2 - C)
    print("Difference1:", diff1)
    assert diff1 <= 1e-4

    print("Difference2:", diff2)
    assert diff2 <= 1e-4


def test_fusion_chain():
    sdfg = fusion_chain.to_sdfg(simplify=True)
    sdfg.simplify()
    assert count_nodes(sdfg, nodes.MapEntry) > 1
    sdfg = apply_fusion(sdfg, final_maps=1)

    A = np.random.rand(10, 20).astype(np.float32)
    B = np.zeros_like(A)
    sdfg(A=A, B=B)
    diff = np.linalg.norm(A * 8 + 5 - B)
    print("Difference:", diff)
    assert diff <= 1e-4


def test_fusion_with_transient():
    A = np.random.rand(2, 20)
    expected = A * A * 2
    sdfg = fusion_with_transient.to_sdfg(simplify=True)
    sdfg.simplify()
    sdfg = apply_fusion(sdfg, removed_maps=2)

    compile_and_run_sdfg(sdfg, A=A)
    assert np.allclose(A, expected)


def test_fusion_with_transient_scalar():
    N = 10
    K = 4

    def build_sdfg():
        sdfg = dace.SDFG(unique_name("map_fusion_with_transient_scalar"))
        state = sdfg.add_state()
        sdfg.add_array("A", (N, K), dace.float64)
        sdfg.add_array("B", (N,), dace.float64)
        sdfg.add_array("T", (N,), dace.float64, transient=True)
        t_node = state.add_access("T")
        sdfg.add_scalar("V", dace.float64, transient=True)
        v_node = state.add_access("V")

        me1, mx1 = state.add_map("map1", dict(i=f"0:{N}"))
        tlet1 = state.add_tasklet("select", {"_v"}, {"_out"}, f"_out = _v[i, {K - 1}]")
        state.add_memlet_path(
            state.add_access("A"), me1, tlet1, dst_conn="_v", memlet=dace.Memlet.from_array("A", sdfg.arrays["A"])
        )
        state.add_edge(tlet1, "_out", v_node, None, dace.Memlet("V[0]"))
        state.add_memlet_path(v_node, mx1, t_node, memlet=dace.Memlet("T[i]"))

        me2, mx2 = state.add_map("map2", dict(j=f"0:{N}"))
        tlet2 = state.add_tasklet("numeric", {"_inp"}, {"_out"}, "_out = _inp + 1")
        state.add_memlet_path(t_node, me2, tlet2, dst_conn="_inp", memlet=dace.Memlet("T[j]"))
        state.add_memlet_path(tlet2, mx2, state.add_access("B"), src_conn="_out", memlet=dace.Memlet("B[j]"))

        return sdfg

    sdfg = build_sdfg()
    sdfg = apply_fusion(sdfg)

    A = np.random.rand(N, K)
    B = np.repeat(np.nan, N)
    compile_and_run_sdfg(sdfg, A=A, B=B)

    assert np.allclose(B, (A[:, K - 1] + 1))


def test_fusion_with_inverted_indices():

    @dace.program
    def inverted_maps(A: dace.int32[10]):
        B = np.empty_like(A)
        for i in dace.map[0:10]:
            B[i] = i
        for i in dace.map[0:10]:
            A[9 - i] = B[9 - i] + 5

    ref = np.arange(5, 15, dtype=np.int32)

    sdfg = inverted_maps.to_sdfg(simplify=True)
    val0 = np.ndarray((10,), dtype=np.int32)
    sdfg(A=val0)
    assert np.array_equal(val0, ref)

    # This can not be fused
    apply_fusion(sdfg, removed_maps=0)

    val1 = np.ndarray((10,), dtype=np.int32)
    compile_and_run_sdfg(sdfg, A=val1)
    assert np.array_equal(val1, ref), f"REF: {ref}; VAL: {val1}"


def test_fusion_with_empty_memlet():

    N = dace.symbol("N", positive=True)

    @dace.program
    def inner_product(A: dace.float32[N], B: dace.float32[N], out: dace.float32[1]):
        tmp = np.empty_like(A)
        for i in dace.map[0:N:128]:
            for j in dace.map[0:128]:
                tmp[i + j] = A[i + j] * B[i + j]
        for i in dace.map[0:N:128]:
            lsum = dace.float32(0)
            for j in dace.map[0:128]:
                lsum = lsum + tmp[i + j]
            out[0] += lsum

    sdfg = inner_product.to_sdfg(simplify=True)
    apply_fusion(sdfg, removed_maps=2)

    A = np.arange(1024, dtype=np.float32)
    B = np.arange(1024, dtype=np.float32)
    val = np.zeros((1,), dtype=np.float32)
    compile_and_run_sdfg(sdfg, A=A, B=B, out=val, N=1024)
    ref = A @ B
    assert np.allclose(val[0], ref)


def test_fusion_of_seeded_reduction_preserves_copy_out_numerics():
    """A seeded reduction's plain copy-out remains numerically correct after producer fusion.

    This is the ``LoopToReduce``/``LoopToMap`` shape: the inner MapExit has a WCR IN edge and a plain
    OUT edge into the seed-initialized private scalar. Propagation derives WCR for that OUT edge too;
    the enclosing Map still privatizes the scalar and initializes it on every iteration.
    """
    sdfg = dace.SDFG("fusion_of_seeded_reduction")
    sdfg.add_array("a", (3, 4), dace.float64)
    sdfg.add_array("out", (3,), dace.float64)
    sdfg.add_array("tmp", (3, 4), dace.float64, transient=True)
    sdfg.add_scalar("_priv_out", dace.float64, transient=True)
    state = sdfg.add_state(is_start_block=True)

    outer_entry, outer_exit = state.add_map("outer", {"i": "0:3"})
    a = state.add_read("a")
    state.add_edge(a, None, outer_entry, "IN_a", dace.Memlet("a[0:3, 0:4]"))
    outer_entry.add_scope_connectors("a")
    outer_exit.add_scope_connectors("out")
    state.add_edge(outer_exit, "OUT_out", state.add_write("out"), None, dace.Memlet("out[0:3]"))

    private_seed = state.add_access("_priv_out")
    seed = state.add_tasklet("seed", {}, {"_out": None}, "_out = 5.0")
    state.add_nedge(outer_entry, seed, dace.Memlet())
    state.add_edge(seed, "_out", private_seed, None, dace.Memlet("_priv_out[0]"))

    producer_entry, producer_exit = state.add_map("producer", {"j": "0:4"})
    producer = state.add_tasklet("produce", {"_a": None}, {"_tmp": None}, "_tmp = _a * _a")
    state.add_edge(outer_entry, "OUT_a", producer_entry, "IN_a", dace.Memlet("a[i, 0:4]"))
    producer_entry.add_scope_connectors("a")
    state.add_edge(producer_entry, "OUT_a", producer, "_a", dace.Memlet("a[i, j]"))
    state.add_edge(producer, "_tmp", producer_exit, "IN_tmp", dace.Memlet("tmp[i, j]"))
    producer_exit.add_scope_connectors("tmp")
    tmp = state.add_access("tmp")
    state.add_edge(producer_exit, "OUT_tmp", tmp, None, dace.Memlet("tmp[i, 0:4]"))

    reduce_entry, reduce_exit = state.add_map("reduce", {"j": "0:4"})
    reduce = state.add_tasklet("reduce", {"_a": None, "_tmp": None}, {"_priv": None}, "_priv = _tmp + 0 * _a")
    outer_entry.add_in_connector("IN_a_reduce")
    state.add_edge(state.add_read("a"), None, outer_entry, "IN_a_reduce", dace.Memlet("a[0:3, 0:4]"))
    outer_entry.add_out_connector("OUT_a_reduce")
    state.add_edge(outer_entry, "OUT_a_reduce", reduce_entry, "IN_a_reduce", dace.Memlet("a[i, 0:4]"))
    reduce_entry.add_scope_connectors("a_reduce")
    state.add_edge(reduce_entry, "OUT_a_reduce", reduce, "_a", dace.Memlet("a[i, j]"))
    state.add_edge(tmp, None, reduce_entry, "IN_tmp", dace.Memlet("tmp[i, 0:4]"))
    reduce_entry.add_scope_connectors("tmp")
    state.add_edge(reduce_entry, "OUT_tmp", reduce, "_tmp", dace.Memlet("tmp[i, j]"))
    state.add_nedge(private_seed, reduce_entry, dace.Memlet())
    wcr = "lambda a, b: a + b"
    state.add_edge(reduce, "_priv", reduce_exit, "IN__priv_out", dace.Memlet("_priv_out[0]", wcr=wcr))
    reduce_exit.add_scope_connectors("_priv_out")
    private_result = state.add_access("_priv_out")
    state.add_edge(reduce_exit, "OUT__priv_out", private_result, None, dace.Memlet("_priv_out[0]"))
    state.add_edge(private_result, None, outer_exit, "IN_out", dace.Memlet("out[i]", other_subset="0"))
    sdfg.validate()

    a_value = np.arange(12, dtype=np.float64).reshape(3, 4) + 1
    expected = 5 + (a_value * a_value).sum(axis=1)
    out = np.zeros(3)
    compile_and_run_sdfg(sdfg, a=a_value, out=out)
    assert np.array_equal(out, expected)

    assert sdfg.apply_transformations(MapFusionVertical(), validate_all=True) == 1
    propagated = next(edge for edge in state.out_edges(reduce_exit) if edge.dst is private_result)
    assert propagated.data.wcr == wcr
    out[:] = 0
    compile_and_run_sdfg(sdfg, a=a_value, out=out)
    assert np.array_equal(out, expected)


def test_fusion_with_nested_sdfg_0():

    def reference(A, B, C):
        tmp = np.zeros_like(A)
        for i in dace.map[0:10]:
            if C[i] < 0:
                tmp[i] = B[i] - A[i]
            else:
                tmp[i] = B[i] + A[i]
        for i in dace.map[0:10]:
            A[i] = tmp[i] * 2

    def _make_sdfg() -> dace.SDFG:
        sdfg = SDFG("fusion_with_nested_sdfg_0")
        state = sdfg.add_state(is_start_block=True)

        for name in "ABCT":
            sdfg.add_array(
                name,
                shape=(10,),
                dtype=dace.float64,
                transient=False,
            )
        sdfg.arrays["T"].transient = True

        me1, mx1 = state.add_map("first_map", ndrange={"__i0": "0:10"})
        nsdfg = state.add_nested_sdfg(
            sdfg=_make_nested_sdfg(),
            inputs={"a", "b", "c"},
            outputs={"t"},
            symbol_mapping={},
        )

        for name in "ABC":
            state.add_edge(
                state.add_access(name),
                None,
                me1,
                "IN_" + name,
                dace.Memlet(f"{name}[0:10]"),
            )
            me1.add_in_connector("IN_" + name)
            state.add_edge(
                me1,
                "OUT_" + name,
                nsdfg,
                name.lower(),
                dace.Memlet(f"{name}[__i0]"),
            )
            me1.add_out_connector("OUT_" + name)
        state.add_edge(
            nsdfg,
            "t",
            mx1,
            "IN_T",
            dace.Memlet("T[__i0]"),
        )
        T = state.add_access("T")
        state.add_edge(
            mx1,
            "OUT_T",
            T,
            None,
            dace.Memlet("T[0:10]"),
        )
        mx1.add_in_connector("IN_T")
        mx1.add_out_connector("OUT_T")

        state.add_mapped_tasklet(
            "comp2",
            map_ranges={"__i4": "0:10"},
            inputs={"__in1": dace.Memlet("T[__i4]")},
            code="__out = __in1 * 2",
            outputs={"__out": dace.Memlet("A[__i4]")},
            input_nodes={T},
            external_edges=True,
        )

        nsdfg.integrate_into_parent()

        sdfg.validate()
        return sdfg

    def _make_nested_sdfg() -> dace.SDFG:
        sdfg = SDFG("Nested")

        for name in "abct":
            sdfg.add_scalar(
                name,
                dtype=dace.float64,
                transient=False,
            )

        state_head = sdfg.add_state("head_state", is_start_block=True)
        state_if_guard = sdfg.add_state("state_if_guard")
        sdfg.add_edge(
            state_head,
            state_if_guard,
            dace.InterstateEdge(
                condition="1",
                assignments={"__tmp2": "c < 0.0"},
            ),
        )

        def _make_branch_tasklet(
            state: dace.SDFGState,
            code: str,
        ) -> None:
            tasklet = state.add_tasklet(
                state.label + "_tasklet",
                inputs={"__in1", "__in2"},
                code=code,
                outputs={"__out"},
            )
            state.add_edge(
                state.add_access("b"),
                None,
                tasklet,
                "__in1",
                dace.Memlet("b[0]"),
            )
            state.add_edge(
                state.add_access("a"),
                None,
                tasklet,
                "__in2",
                dace.Memlet("a[0]"),
            )
            state.add_edge(
                tasklet,
                "__out",
                state.add_access("t"),
                None,
                dace.Memlet("t[0]"),
            )

        state_trueb = sdfg.add_state("true_branch")
        _make_branch_tasklet(state_trueb, "__out = __in1 - __in2")
        state_falseb = sdfg.add_state("false_branch")
        _make_branch_tasklet(state_falseb, "__out = __in1 + __in2")
        state_if_end = sdfg.add_state("if_join")

        sdfg.add_edge(state_if_guard, state_trueb, dace.InterstateEdge(condition="__tmp2"))
        sdfg.add_edge(state_if_guard, state_falseb, dace.InterstateEdge(condition="not __tmp2"))
        sdfg.add_edge(state_falseb, state_if_end, dace.InterstateEdge())
        sdfg.add_edge(state_trueb, state_if_end, dace.InterstateEdge())
        sdfg.validate()
        return sdfg

    sdfg = _make_sdfg()
    apply_fusion(sdfg)

    for sd in sdfg.all_sdfgs_recursive():
        if sd is not sdfg:
            node = sd.parent_nsdfg_node
            state = sd.parent
            for e0 in state.out_edges(node):
                for e1 in state.memlet_tree(e0):
                    dst = state.memlet_path(e1)[-1].dst
                assert isinstance(dst, dace.nodes.AccessNode)

    ref, res = make_sdfg_args(sdfg)
    reference(**ref)

    compile_and_run_sdfg(sdfg, **res)
    assert all(np.allclose(ref[k], res[k]) for k in ref.keys())


def test_fusion_with_nested_sdfg_1():

    # As a side effect this test also ensures that dynamic consumer edges, does not
    #  impact fusing, i.e. allow that fusion can take place.
    @dace.program
    def fusion_with_nested_sdfg_1(A: dace.int32[10], B: dace.int32[10], C: dace.int32[10]):
        tmp = np.empty([10], dtype=np.int32)
        for i in dace.map[0:10]:
            with dace.tasklet:
                a << A[i]
                b << B[i]
                t >> tmp[i]
                t = b - a
        for i in dace.map[0:10]:
            if C[i] < 0:
                A[i] = tmp[i] * 2
            else:
                B[i] = tmp[i] * 2

    sdfg = fusion_with_nested_sdfg_1.to_sdfg(simplify=True)
    apply_fusion(sdfg)

    if sdfg.num_states() != 1:
        return

    for sd in sdfg.all_sdfgs_recursive():
        if sd is not sdfg:
            node = sd.parent_nsdfg_node
            state = sd.parent
            for e0 in state.in_edges(node):
                for e1 in state.memlet_tree(e0):
                    src = state.memlet_path(e1)[0].src
                assert isinstance(src, dace.nodes.AccessNode)


def test_interstate_fusion():
    """Transient between two maps is used in another state and must become shared."""
    sdfg, state1, state2 = make_interstate_transient_fusion_sdfg()

    A = np.random.rand(20, 20)
    C = np.random.rand(20, 20)
    D = np.random.rand(20, 20)

    ref_C = A + 30
    ref_D = A + 26

    apply_fusion(sdfg, removed_maps=1)
    assert sdfg.number_of_nodes() == 2
    assert len([node for node in state1.data_nodes() if node.data == "B"]) == 1

    compile_and_run_sdfg(sdfg, A=A, C=C, D=D)

    assert np.allclose(C, ref_C)
    assert np.allclose(D, ref_D)


def test_fuse_indirect_accesses():

    @dace.program(auto_optimize=False)
    def inner_product(
        A: dace.float32[20],
        B: dace.float32[20],
        idx: dace.int32[20],
        out: dace.float32[20],
    ):
        tmp1 = np.empty_like(A)
        tmp2 = np.empty_like(A)
        for i in dace.map[0:20]:
            tmp1[i] = A[i] * B[i]
        for i in dace.map[0:20]:
            tmp2[i] = tmp1[i] + A[i]
        for i in dace.map[0:20]:
            with dace.tasklet:
                __arr << tmp2(1)[:]
                __idx << idx[i]
                __out >> out[i]
                __out = __arr[__idx]

    sdfg = inner_product.to_sdfg(simplify=True)
    assert sdfg.number_of_nodes() == 1
    assert count_nodes(sdfg, nodes.MapEntry) == 3

    apply_fusion(sdfg, final_maps=2)

    # The last map, with the indirect access, can not be fused, so check that.
    state = next(iter(sdfg.nodes()))
    assert len(list(state.sink_nodes())) == 1
    out_node = next(iter(state.sink_nodes()))
    assert out_node.data == "out"
    assert state.in_degree(out_node) == 1

    # Now find the last map and the indirect access Tasklet
    last_map_exit = next(iter(state.in_edges(out_node))).src
    last_map_entry = state.entry_node(last_map_exit)
    assert isinstance(last_map_exit, nodes.MapExit)
    assert state.in_degree(last_map_exit) == 1

    indirect_access_tasklet = next(iter(state.in_edges(last_map_exit))).src
    assert isinstance(indirect_access_tasklet, nodes.Tasklet)
    assert indirect_access_tasklet.code == "__out = __arr[__idx]"  # TODO: Regex with connectors

    # The tasklet can only be connected to a map entry.
    assert all(in_edge.src is last_map_entry for in_edge in state.in_edges(indirect_access_tasklet))


def make_correction_offset_sdfg(
    range_read: bool,
    second_read_start: int,
) -> SDFG:
    """Make the SDFGs for the `test_offset_correction_*` tests.

    Args:
        range_read: If `True` then a range is read in the second map.
            if `False` then only a scalar is read.
        second_read_start: Where the second map should start reading.
    """
    sdfg = SDFG("offset_correction_test")
    state = sdfg.add_state(is_start_block=True)
    shapes = {
        "A": (20, 10),
        "B": (20, 8),
        "C": (20, 2) if range_read else (20, 1),
    }
    descs = {}
    for name, shape in shapes.items():
        _, desc = sdfg.add_array(name, shape, dace.float64, transient=False)
        descs[name] = desc
    sdfg.arrays["B"].transient = True
    A, B, C = (state.add_access(name) for name in sorted(shapes.keys()))

    state.add_mapped_tasklet(
        "first_map",
        map_ranges={"i": "0:20", "j": "2:8"},
        inputs={"__in1": dace.Memlet("A[i, j]")},
        code="__out = __in1 + 1.0",
        outputs={"__out": dace.Memlet("B[i, j]")},
        input_nodes={"A": A},
        output_nodes={"B": B},
        external_edges=True,
    )
    state.add_mapped_tasklet(
        "second_map",
        map_ranges=({"l": "0:20", "k": "0:2"} if range_read else {"l": "0:20"}),
        inputs={"__in1": dace.Memlet(f"B[l, {second_read_start}{'+k' if range_read else ''}]")},
        code="__out = __in1",
        outputs={"__out": dace.Memlet(f"C[l, {'k' if range_read else '0'}]")},
        input_nodes={"B": B},
        output_nodes={"C": C},
        external_edges=True,
    )
    sdfg.validate()
    assert sdfg.apply_transformations_repeated(MapExpansion, validate_all=True) > 0
    return sdfg


def test_offset_correction_range_read():

    np.random.seed(42)
    A = np.random.rand(20, 10)
    C = np.zeros((20, 2))
    exp = (A + 1.0)[:, 3:5].copy()

    sdfg = make_correction_offset_sdfg(range_read=True, second_read_start=3)

    compile_and_run_sdfg(sdfg, A=A, C=C)
    assert np.allclose(C, exp)
    C[:] = 0.0

    apply_fusion(sdfg)

    compile_and_run_sdfg(sdfg, A=A, C=C)
    assert np.allclose(C, exp)


def test_offset_correction_scalar_read():

    np.random.seed(42)
    A = np.random.rand(20, 10)
    C = np.zeros((20, 1))
    exp = (A + 1.0)[:, 3].copy().reshape((-1, 1))

    sdfg = make_correction_offset_sdfg(range_read=False, second_read_start=3)

    sdfg(A=A, C=C)
    assert np.allclose(C, exp)
    C[:] = 0.0

    apply_fusion(sdfg)

    sdfg(A=A, C=C)
    assert np.allclose(C, exp)


def test_offset_correction_empty():

    # Because the second map starts reading from 1, but the second map only
    #  starts writing from 2 there is no overlap and it can not be fused.
    #  NOTE: This computation is useless.
    sdfg = make_correction_offset_sdfg(range_read=True, second_read_start=1)

    apply_fusion(sdfg, removed_maps=0)


def test_different_offsets():

    def reference(A, B):
        N, M = A.shape
        return (A + 1) + B[1 : (N + 1), 2 : (M + 2)]

    def _make_sdfg(N: int, M: int) -> dace.SDFG:
        sdfg = dace.SDFG(unique_name("test_different_access"))
        names = ["A", "B", "__tmp", "ret"]
        def_shape = (N, M)
        sshape = {"B": (N + 1, M + 2), "__tmp": (N + 1, M + 1)}
        for name in names:
            sdfg.add_array(
                name,
                shape=sshape.get(name, def_shape),
                dtype=dace.float64,
                transient=False,
            )
        sdfg.arrays["__tmp"].transient = True

        state = sdfg.add_state(is_start_block=True)
        A, B, _tmp, _return = (state.add_access(name) for name in names)

        state.add_mapped_tasklet(
            "comp1",
            map_ranges={"__i0": f"0:{N}", "__i1": f"0:{M}"},
            inputs={"__in": dace.Memlet("A[__i0, __i1]")},
            code="__out = __in + 1.0",
            outputs={"__out": dace.Memlet("__tmp[__i0 + 1, __i1 + 1]")},
            input_nodes={A},
            output_nodes={_tmp},
            external_edges=True,
        )
        state.add_mapped_tasklet(
            "comp2",
            map_ranges={"__i0": f"0:{N}", "__i1": f"0:{M}"},
            inputs={
                "__in1": dace.Memlet("__tmp[__i0 + 1, __i1 + 1]"),
                "__in2": dace.Memlet("B[__i0 + 1, __i1 + 2]"),
            },
            code="__out = __in1 + __in2",
            outputs={"__out": dace.Memlet("ret[__i0, __i1]")},
            input_nodes={_tmp, B},
            output_nodes={_return},
            external_edges=True,
        )

        sdfg.validate()
        return sdfg

    N, M = 14, 17
    sdfg = _make_sdfg(N, M)
    apply_fusion(sdfg, final_maps=1)

    A = np.array(np.random.rand(N, M), dtype=np.float64, copy=True)
    B = np.array(np.random.rand(N + 1, M + 2), dtype=np.float64, copy=True)
    res = np.array(np.random.rand(N, M), dtype=np.float64, copy=True)

    ref = reference(A, B)
    compile_and_run_sdfg(sdfg, A=A, B=B, ret=res)
    assert np.allclose(ref, res)


def _make_strict_dataflow_sdfg_pointwise(
    input_data: str = "A",
    intermediate_data: str = "T",
    output_data: str | None = None,
    input_read: str = "__i0",
    output_write: str | None = None,
) -> tuple[dace.SDFG, dace.SDFGState]:
    """
    Creates the SDFG for the strict data flow tests.

    The SDFG will read and write into `A`, but it is pointwise, thus the Maps can
    be fused. Furthermore, this particular SDFG guarantees that no data race occurs.
    """
    if output_data is None:
        output_data = input_data
    if output_write is None:
        output_write = input_read

    sdfg = dace.SDFG(unique_name("strict_dataflow_sdfg_pointwise"))
    state = sdfg.add_state(is_start_block=True)
    for name in {input_data, intermediate_data, output_data}:
        sdfg.add_array(
            name,
            shape=(10,),
            dtype=dace.float64,
            transient=False,
        )

    if intermediate_data not in {input_data, output_data}:
        sdfg.arrays[intermediate_data].transient = True

    input_node, intermediate_node, output_node = (
        state.add_access(name) for name in [input_data, intermediate_data, output_data]
    )

    state.add_mapped_tasklet(
        "first_comp",
        map_ranges={"__i0": "0:10"},
        inputs={"__in1": dace.Memlet(f"{input_data}[{input_read}]")},
        code="__out = __in1 + 2.0",
        outputs={"__out": dace.Memlet(f"{intermediate_data}[__i0]")},
        input_nodes={input_node},
        output_nodes={intermediate_node},
        external_edges=True,
    )
    state.add_mapped_tasklet(
        "second_comp",
        map_ranges={"__i1": "0:10"},
        inputs={"__in1": dace.Memlet(f"{intermediate_data}[__i1]")},
        code="__out = __in1 + 3.0",
        outputs={"__out": dace.Memlet(f"{output_data}[{output_write}]")},
        input_nodes={intermediate_node},
        output_nodes={output_node},
        external_edges=True,
    )
    sdfg.validate()
    return sdfg, state


def test_fusion_strict_dataflow_pointwise():
    sdfg, state = _make_strict_dataflow_sdfg_pointwise(input_data="A")

    # However, if strict dataflow is disabled, then it will be able to fuse.
    apply_fusion(sdfg, removed_maps=1, strict_dataflow=False)


def test_fusion_strict_dataflow_not_pointwise():
    sdfg, state = _make_strict_dataflow_sdfg_pointwise(
        input_data="A",
        input_read="__i0",
        output_write="9 - __i0",
    )

    # Because the dependency is not pointwise even disabling strict dataflow
    #  will not make it work.
    apply_fusion(sdfg, removed_maps=0, strict_dataflow=False)


def test_fusion_dataflow_intermediate():
    sdfg, _ = _make_strict_dataflow_sdfg_pointwise(
        input_data="A",
        intermediate_data="O",
        output_data="O",
    )
    apply_fusion(sdfg, removed_maps=0, strict_dataflow=True)

    # Because the intermediate is also output of the second map it is not possible
    #  to fuse even without strict dataflow mode.
    apply_fusion(sdfg, removed_maps=0, strict_dataflow=False)


def test_fusion_dataflow_intermediate_2():
    # The transformation applies for two reasons, first reading and writing `A`
    #  is pointwise. Furthermore, there is no further access to `A` after the
    #  intermediate node. Note that if the second map would also have an output
    #  that refers to `A` then the transformation would not apply regardless
    #  of the strict dataflow mode.
    sdfg, state = _make_strict_dataflow_sdfg_pointwise(
        input_data="A",
        intermediate_data="A",
        output_data="O",
    )
    apply_fusion(sdfg, removed_maps=1, strict_dataflow=True)
    map_exit = next(iter(node for node in state.nodes() if isinstance(node, nodes.MapExit)))
    assert state.out_degree(map_exit) == 2
    assert {"A", "O"} == {edge.dst.data for edge in state.out_edges(map_exit) if isinstance(edge.dst, nodes.AccessNode)}


def test_fusion_dataflow_intermediate_3():
    # This is exactly the same situation as in `test_fusion_dataflow_intermediate_2()`
    #  with the exception that now the access to `A` is no longer pointwise, thus
    #  the transformation does not apply. Note that this SDFG is wrong, it is only
    #  here to show that the case is detected.
    sdfg, state = _make_strict_dataflow_sdfg_pointwise(
        input_data="A",
        intermediate_data="A",
        output_data="O",
        input_read="9 - __i0",
        output_write="__i0",
    )
    apply_fusion(sdfg, removed_maps=0, strict_dataflow=True)


def test_fusion_dataflow_intermediate_downstream():
    # Because the intermediate `T` is used downstream again,
    #  the transformation can not apply.
    sdfg, state = _make_strict_dataflow_sdfg_pointwise(
        input_data="A",
        intermediate_data="T",
        output_data="output_1",
    )
    sdfg.arrays["output_1"].transient = False
    sdfg.arrays["T"].transient = True
    output_1 = next(iter(dnode for dnode in state.sink_nodes()))
    assert isinstance(output_1, nodes.AccessNode) and output_1.data == "output_1"

    # Make the real output node.
    sdfg.arrays["O"] = sdfg.arrays["A"].clone()
    state.add_mapped_tasklet(
        "downstream_computation",
        map_ranges={"__i10": "0:10"},
        inputs={"__in1": dace.Memlet("output_1[__i10]")},
        code="__out = __in1 + 10.0",
        outputs={"__out": dace.Memlet("T[__i10]")},
        input_nodes={output_1},
        external_edges=True,
    )

    # Make another state where `T` is written back, such that it is not dead data flow.
    state2 = sdfg.add_state_after(state)
    sdfg.add_datadesc("output_2", sdfg.arrays["output_1"].clone())
    state2.add_nedge(
        state2.add_access("T"),
        state2.add_access("output_2"),
        sdfg.make_array_memlet("T"),
    )
    sdfg.validate()

    apply_fusion(sdfg, removed_maps=0, strict_dataflow=True)
    # A privatized intermediate stays refused under `relaxed_dataflow` as well: only one fused in place is free of it.
    apply_fusion(sdfg, removed_maps=0, strict_dataflow=True, map_fusion_opt={"relaxed_dataflow": True})

    # However without strict dataflow, the merge is possible.
    apply_fusion(sdfg, removed_maps=1, strict_dataflow=False)
    assert state.in_degree(output_1) == 1
    assert state.out_degree(output_1) == 1
    assert all(isinstance(edge.src, nodes.MapExit) for edge in state.in_edges(output_1))
    assert all(isinstance(edge.dst, nodes.MapEntry) for edge in state.out_edges(output_1))

    upper_map_exit = next(iter(edge.src for edge in state.in_edges(output_1)))
    assert isinstance(upper_map_exit, nodes.MapExit)
    assert state.out_degree(upper_map_exit) == 2
    assert {"T", "output_1"} == {
        edge.dst.data for edge in state.out_edges(upper_map_exit) if isinstance(edge.dst, nodes.AccessNode)
    }


def test_fusion_non_strict_dataflow_implicit_dependency():
    """
    This test simulates if the fusion respect implicit dependencies, given by access nodes.

    This test simulates a situation that could arise if non strict dataflow is enabled.
    The test ensures that the fusion does not continue fusing in this situation.
    """
    sdfg = dace.SDFG(unique_name("fusion_strict_dataflow_implicit_dependency_sdfg"))
    state = sdfg.add_state(is_start_block=True)
    names = ["A", "B", "T1", "T2", "C"]
    for name in names:
        sdfg.add_array(
            name,
            shape=(10,),
            dtype=dace.float64,
            transient=False,
        )
    sdfg.arrays["T1"].transient = True
    sdfg.arrays["T2"].transient = True

    me, mx = state.add_map("first_map", ndrange={"__i0": "0:10"})
    tskl1 = state.add_tasklet("tskl1", inputs={"__in1", "__in2"}, code="__out = __in1 * __in2", outputs={"__out"})
    tskl2 = state.add_tasklet("tskl2", inputs={"__in1", "__in2"}, code="__out = (__in1 + __in2) / 2", outputs={"__out"})
    A, B, T1, T2 = (state.add_access(name) for name in names[:-1])

    state.add_edge(A, None, me, "IN_A", dace.Memlet("A[0:10]"))
    state.add_edge(B, None, me, "IN_B", dace.Memlet("B[0:10]"))
    me.add_in_connector("IN_A")
    me.add_in_connector("IN_B")

    state.add_edge(me, "OUT_A", tskl1, "__in1", dace.Memlet("A[__i0]"))
    state.add_edge(me, "OUT_B", tskl1, "__in2", dace.Memlet("B[__i0]"))
    state.add_edge(me, "OUT_A", tskl2, "__in1", dace.Memlet("A[__i0]"))
    state.add_edge(me, "OUT_B", tskl2, "__in2", dace.Memlet("B[__i0]"))
    me.add_out_connector("OUT_A")
    me.add_out_connector("OUT_B")

    state.add_edge(tskl1, "__out", mx, "IN_T1", dace.Memlet("T1[__i0]"))
    state.add_edge(tskl2, "__out", mx, "IN_T2", dace.Memlet("T2[__i0]"))
    mx.add_in_connector("IN_T1")
    mx.add_in_connector("IN_T2")

    state.add_edge(mx, "OUT_T1", T1, None, dace.Memlet("T1[0:10]"))
    state.add_edge(mx, "OUT_T2", T2, None, dace.Memlet("T2[0:10]"))
    mx.add_out_connector("OUT_T1")
    mx.add_out_connector("OUT_T2")

    state.add_mapped_tasklet(
        "second_map",
        map_ranges={"__i0": "0:10"},
        inputs={"__in1": dace.Memlet("T1[__i0]")},
        code="if __in1 < 0.5:\n\t__out = 100.",
        outputs={"__out": dace.Memlet("T2[__i0]", dynamic=True)},
        input_nodes={T1},
        external_edges=True,
    )

    state2 = sdfg.add_state_after(state)
    state2.add_edge(
        state2.add_access("T2"),
        None,
        state2.add_access("C"),
        None,
        dace.Memlet("T2[0:10] -> [0:10]"),
    )
    sdfg.validate()

    apply_fusion(sdfg, removed_maps=0, strict_dataflow=False)


def _make_inner_conflict_shared_scalar(
    has_conflict: bool,
) -> dace.SDFG:
    """Generate the SDFG for tests with the inner dependency.

    If `has_conflict` is `True` then a transient scalar is used inside both Map bodies.
    Therefore, `MapFusionVertical` should not be able to fuse them.
    In case `has_conflict` is `False` then different scalars are used which allows
    fusing the two maps.
    """
    sdfg = dace.SDFG(unique_name("inner_map_dependency_sdfg" if has_conflict else "inner_map_dependency_resolved_sdfg"))
    state = sdfg.add_state(is_start_block=True)

    name_arrays = ["A", "T", "C"]
    for aname in name_arrays:
        sdfg.add_array(
            aname,
            shape=(10,),
            dtype=dace.float64,
            transient=False,
        )
    sdfg.arrays["T"].transient = True

    name_scalars = ["s", "s"] if has_conflict else ["s1", "s2"]
    for sname in set(name_scalars):
        sdfg.add_scalar(
            sname,
            dtype=dace.float64,
            transient=True,
        )
    A, T, C = (state.add_access(aname) for aname in name_arrays)
    s1, s2 = (state.add_access(sname) for sname in name_scalars)

    me1, mx1 = state.add_map(
        "map_1",
        ndrange={"__i0": "0:10"},
    )
    tsklt1 = state.add_tasklet(
        "tskl1",
        inputs={"__in1"},
        outputs={"__out"},
        code="__out = __in1 + 1.0",
    )

    # Create the first map series.
    state.add_edge(A, None, me1, "IN_A", dace.Memlet("A[0:10]"))
    me1.add_in_connector("IN_A")
    state.add_edge(me1, "OUT_A", s1, None, dace.Memlet("A[__i0] -> [0]"))
    me1.add_out_connector("OUT_A")
    state.add_edge(s1, None, tsklt1, "__in1", dace.Memlet(f"{s1.data}[0]"))
    state.add_edge(tsklt1, "__out", mx1, "IN_T", dace.Memlet("T[__i0]"))
    mx1.add_in_connector("IN_T")
    state.add_edge(mx1, "OUT_T", T, None, dace.Memlet("T[0:10]"))
    mx1.add_out_connector("OUT_T")

    # Create the second map.
    me2, mx2 = state.add_map(
        "map_2",
        ndrange={"__i0": "0:10"},
    )
    tsklt2 = state.add_tasklet(
        "tskl2",
        inputs={"__in1"},
        outputs={"__out"},
        code="__out = __in1 + 3.0",
    )

    state.add_edge(T, None, me2, "IN_T", dace.Memlet("T[0:10]"))
    me2.add_in_connector("IN_T")
    state.add_edge(me2, "OUT_T", s2, None, dace.Memlet("T[__i0]"))
    me2.add_out_connector("OUT_T")
    state.add_edge(s2, None, tsklt2, "__in1", dace.Memlet(f"{s2.data}[0]"))
    state.add_edge(tsklt2, "__out", mx2, "IN_C", dace.Memlet("C[__i0]"))
    mx2.add_in_connector("IN_C")
    state.add_edge(mx2, "OUT_C", C, None, dace.Memlet("C[0:10]"))
    mx2.add_out_connector("OUT_C")
    sdfg.validate()
    return sdfg


def test_inner_map_dependency():
    # Because the scalar is not shared the maps can not be fused.
    sdfg = _make_inner_conflict_shared_scalar(has_conflict=True)
    apply_fusion(sdfg, removed_maps=0, final_maps=2)


def test_inner_map_dependency_resolved():
    # Because the scalars are different, the scalar
    sdfg = _make_inner_conflict_shared_scalar(has_conflict=False)
    apply_fusion(sdfg, removed_maps=1, final_maps=1)


def _make_inner_shared_rows(second_row: str, second_col: int) -> dace.SDFG:
    """``T[i] = A[i] + 1; C[i] = T[i] + 3``, each body staging its input in the transient ``W``: the first at
    ``W[i, 0]``, the second at ``W[second_row, second_col]``."""
    sdfg = dace.SDFG(unique_name("inner_shared_rows"))
    state = sdfg.add_state(is_start_block=True)
    for name in ("A", "C"):
        sdfg.add_array(name, shape=(10,), dtype=dace.float64)
    sdfg.add_array("T", shape=(10,), dtype=dace.float64, transient=True)
    sdfg.add_array("W", shape=(11, 2), dtype=dace.float64, transient=True)
    T = state.add_access("T")
    for label, src, dst, row, col, code, prev in (
        ("map_1", "A", T, "__i0", 0, "__out = __in1 + 1.0", None),
        ("map_2", "T", "C", second_row, second_col, "__out = __in1 + 3.0", T),
    ):
        me, mx = state.add_map(label, ndrange={"__i0": "0:10"})
        w = state.add_access("W")
        tasklet = state.add_tasklet(label + "_t", {"__in1"}, {"__out"}, code)
        state.add_memlet_path(
            prev if prev is not None else state.add_read(src),
            me,
            w,
            memlet=dace.Memlet(f"{src}[__i0] -> [{row}, {col}]"),
        )
        state.add_edge(w, None, tasklet, "__in1", dace.Memlet(f"W[{row}, {col}]"))
        out = dst if isinstance(dst, nodes.AccessNode) else state.add_write(dst)
        state.add_memlet_path(tasklet, mx, out, src_conn="__out", memlet=dace.Memlet(f"{out.data}[__i0]"))
    sdfg.validate()
    return sdfg


def test_inner_data_both_bodies_touch_apart_in_every_iteration_fuses():
    """Both bodies stage through ``W``, each in its own row and column per iteration: no iteration of one sees what
    the other touches, so the maps fuse (lulesh's in-place shape-function rows ``b[e, :, 0]`` / ``b[e, :, 2]``)."""
    sdfg = _make_inner_shared_rows("__i0", 1)
    apply_fusion(sdfg, removed_maps=1, final_maps=1)
    A = np.random.rand(10)
    C = np.zeros(10)
    sdfg(A=A, C=C)
    assert np.allclose(C, A + 4.0)


def test_inner_data_both_bodies_touch_across_iterations_stays():
    """The second body stages at ``W[i + 1, 0]``, the row the first body's next iteration writes: not fused."""
    sdfg = _make_inner_shared_rows("__i0 + 1", 0)
    apply_fusion(sdfg, removed_maps=0, final_maps=2)


def _impl_fusion_intermediate_different_access(modified_shape: bool, traditional_memlet_direction: bool):

    def reference(A, B):
        T = np.zeros((A.shape[0] + 1, 2))
        for i in range(A.shape[0]):
            T[i + 1, 0] = A[i] * 2
            T[i + 1, 1] = A[i] / 2
        for j in range(A.shape[0]):
            B[j] = np.sin(T[j + 1, 1])

    sdfg = dace.SDFG(unique_name("fusion_intermediate_different_access_sdfg"))
    state = sdfg.add_state(is_start_block=True)
    for name in "AB":
        sdfg.add_array(
            name,
            shape=(10,),
            dtype=dace.float64,
            transient=False,
        )
    sdfg.add_array(
        "T",
        shape=(11, 2),
        dtype=dace.float64,
        transient=True,
    )

    # For this intermediate, which essentially represents `[A[i] * 2, A[i] / 2]` in
    #  the reference above, there are two important remarks:
    #  - It exists because one data stream, i.e. `T[i + 1, 1]` would be dead data flow
    #       and currently the transformation can not handle this.
    #  - The strange shape is because the transformation can not handle this case.
    #       This is a limitation of the implementation.
    sdfg.add_array(
        "temp",
        shape=(
            (
                1,
                2,
            )
            if modified_shape
            else (2,)
        ),
        dtype=dace.float64,
        transient=True,
    )

    A, B, T, temp = (state.add_access(name) for name in ["A", "B", "T", "temp"])

    me1, mx1 = state.add_map(
        "first_map",
        ndrange={"__i0": "0:10"},
    )

    state.add_edge(A, None, me1, "IN_A", dace.Memlet("A[0:10]"))
    me1.add_in_connector("IN_A")
    me1.add_out_connector("OUT_A")

    tsklt1_1 = state.add_tasklet(
        "tsklt1_1",
        inputs={"__in1"},
        outputs={"__out"},
        code="__out = __in1 * 2.0",
    )
    state.add_edge(me1, "OUT_A", tsklt1_1, "__in1", dace.Memlet("A[__i0]"))
    state.add_edge(tsklt1_1, "__out", temp, None, dace.Memlet("temp[0, 0]" if modified_shape else "temp[0]"))

    tsklt1_2 = state.add_tasklet(
        "tsklt1_2",
        inputs={"__in1"},
        outputs={"__out"},
        code="__out = __in1 / 2.0",
    )
    state.add_edge(me1, "OUT_A", tsklt1_2, "__in1", dace.Memlet("A[__i0]"))
    state.add_edge(tsklt1_2, "__out", temp, None, dace.Memlet("temp[0, 1]" if modified_shape else "temp[1]"))

    temp_subset = "0, 0:2" if modified_shape else "0:2"
    T_subset = "__i0 + 1, 0:2"

    if traditional_memlet_direction:
        mem_data = "T"
        mem_subset = T_subset
        mem_other_subset = temp_subset
    else:
        mem_data = "temp"
        mem_subset = temp_subset
        mem_other_subset = T_subset

    state.add_edge(temp, None, mx1, "IN_temp", dace.Memlet(f"{mem_data}[{mem_subset}] -> [{mem_other_subset}]"))
    state.add_edge(mx1, "OUT_temp", T, None, dace.Memlet("T[1:11, 0:2]"))
    mx1.add_in_connector("IN_temp")
    mx1.add_out_connector("OUT_temp")

    state.add_mapped_tasklet(
        "comp2",
        map_ranges={"__i1": "0:10"},
        inputs={"__in1": dace.Memlet("T[__i1 + 1, 1]")},
        code="__out = math.sin(__in1)",
        outputs={"__out": dace.Memlet("B[__i1]")},
        input_nodes={T},
        output_nodes={B},
        external_edges=True,
    )
    sdfg.validate()

    apply_fusion(sdfg, removed_maps=1, final_maps=1)

    ref, res = make_sdfg_args(sdfg)
    reference(**ref)

    compile_and_run_sdfg(sdfg, **res)
    assert all(np.allclose(ref[k], res[k]) for k in ref.keys())


def test_fusion_intermediate_different_access():
    _impl_fusion_intermediate_different_access(modified_shape=False, traditional_memlet_direction=False)


def test_fusion_intermediate_different_access_2():
    _impl_fusion_intermediate_different_access(modified_shape=False, traditional_memlet_direction=True)


def test_fusion_intermediate_different_access_mod_shape():
    _impl_fusion_intermediate_different_access(modified_shape=True, traditional_memlet_direction=False)


def test_fusion_intermediate_different_access_mod_shape_2():
    _impl_fusion_intermediate_different_access(modified_shape=True, traditional_memlet_direction=True)


def test_fusion_multiple_producers_consumers():
    """Multiple producer and consumer nodes.

    This test is very similar to the `test_fusion_intermediate_different_access()`
    and `test_fusion_intermediate_different_access_mod_shape()` test, with the
    exception that now full data is used in the second map.
    The two producers converge on one `IN_` connector of the first MapExit, so the reduced
    intermediate is sized from the box they tile rather than from either one alone.
    """

    def reference(A, B):
        T = np.zeros((A.shape[0], 2))
        for i in range(A.shape[0]):
            T[i, 0] = A[i] * 2
            T[i, 1] = A[i] / 2
        for j in range(A.shape[0]):
            B[j] = np.sin(T[j, 1]) + np.cos(T[j, 0])

    sdfg = dace.SDFG(unique_name("fusion_multiple_producers_consumers_sdfg"))
    state = sdfg.add_state(is_start_block=True)
    for name in "AB":
        sdfg.add_array(
            name,
            shape=(10,),
            dtype=dace.float64,
            transient=False,
        )
    sdfg.add_array(
        "T",
        shape=(10, 2),
        dtype=dace.float64,
        transient=True,
    )

    A, B, T = (state.add_access(name) for name in ["A", "B", "T"])

    me1, mx1 = state.add_map(
        "first_map",
        ndrange={"__i0": "0:10"},
    )

    state.add_edge(A, None, me1, "IN_A", dace.Memlet("A[0:10]"))
    me1.add_in_connector("IN_A")
    me1.add_out_connector("OUT_A")

    tsklt1_1 = state.add_tasklet(
        "tsklt1_1",
        inputs={"__in1"},
        outputs={"__out"},
        code="__out = __in1 * 2.0",
    )
    state.add_edge(me1, "OUT_A", tsklt1_1, "__in1", dace.Memlet("A[__i0]"))
    state.add_edge(tsklt1_1, "__out", mx1, "IN_T", dace.Memlet("T[__i0, 0]"))

    tsklt1_2 = state.add_tasklet(
        "tsklt1_2",
        inputs={"__in1"},
        outputs={"__out"},
        code="__out = __in1 / 2.0",
    )
    state.add_edge(me1, "OUT_A", tsklt1_2, "__in1", dace.Memlet("A[__i0]"))
    state.add_edge(tsklt1_2, "__out", mx1, "IN_T", dace.Memlet("T[__i0, 1]"))
    mx1.add_in_connector("IN_T")

    state.add_edge(
        mx1,
        "OUT_T",
        T,
        None,
        dace.Memlet("T[0:10, 0:2]"),
    )
    mx1.add_out_connector("OUT_T")

    state.add_mapped_tasklet(
        "comp2",
        map_ranges={"__i1": "0:10"},
        inputs={
            "__in1": dace.Memlet("T[__i1, 1]"),
            "__in2": dace.Memlet("T[__i1, 0]"),
        },
        code="__out = math.sin(__in1) + math.cos(__in2)",
        outputs={"__out": dace.Memlet("B[__i1]")},
        input_nodes={T},
        output_nodes={B},
        external_edges=True,
    )
    sdfg.validate()

    apply_fusion(sdfg, removed_maps=1, final_maps=1)

    ref, res = make_sdfg_args(sdfg)
    reference(**ref)

    compile_and_run_sdfg(sdfg, **res)
    assert all(np.allclose(ref[k], res[k]) for k in ref.keys())


def test_fusion_multiple_consumers():
    """The intermediate is consumed multiple times in the second map."""

    def reference(A, B, C):
        T = np.zeros_like(A)
        for i in range(A.shape[0]):
            T[i] = np.sin(A[i] * 2)
        for j in range(A.shape[0]):
            B[j] = T[j] * 3.0
            C[j] = T[j] - 1.0

    sdfg = dace.SDFG(unique_name("fusion_multiple_consumers_sdfg"))
    state = sdfg.add_state(is_start_block=True)
    for name in "ABCT":
        sdfg.add_array(
            name,
            shape=(10,),
            dtype=dace.float64,
            transient=False,
        )
    sdfg.arrays["T"].transient = True

    A, B, C, T = (state.add_access(name) for name in ["A", "B", "C", "T"])

    state.add_mapped_tasklet(
        "comp1",
        map_ranges={"__i1": "0:10"},
        inputs={
            "__in1": dace.Memlet("A[__i1]"),
        },
        code="__out = math.sin(2 * __in1)",
        outputs={"__out": dace.Memlet("T[__i1]")},
        input_nodes={A},
        output_nodes={T},
        external_edges=True,
    )

    me2, mx2 = state.add_map(
        "second_map",
        ndrange={"__i0": "0:10"},
    )

    state.add_edge(T, None, me2, "IN_T", dace.Memlet("T[0:10]", volume=20))
    me2.add_in_connector("IN_T")
    me2.add_out_connector("OUT_T")

    tsklt2_1 = state.add_tasklet(
        "tsklt2_1",
        inputs={"__in1"},
        outputs={"__out"},
        code="__out = __in1 * 3.0",
    )
    state.add_edge(me2, "OUT_T", tsklt2_1, "__in1", dace.Memlet("T[__i0]"))
    state.add_edge(tsklt2_1, "__out", mx2, "IN_B", dace.Memlet("B[__i0]"))

    tsklt2_2 = state.add_tasklet(
        "tsklt2_2",
        inputs={"__in1"},
        outputs={"__out"},
        code="__out = __in1 - 1.0",
    )
    state.add_edge(me2, "OUT_T", tsklt2_2, "__in1", dace.Memlet("T[__i0]"))
    state.add_edge(tsklt2_2, "__out", mx2, "IN_C", dace.Memlet("C[__i0]"))
    mx2.add_in_connector("IN_B")
    mx2.add_in_connector("IN_C")

    state.add_edge(
        mx2,
        "OUT_B",
        B,
        None,
        dace.Memlet("B[0:10]"),
    )
    state.add_edge(
        mx2,
        "OUT_C",
        C,
        None,
        dace.Memlet("C[0:10]"),
    )
    mx2.add_out_connector("OUT_B")
    mx2.add_out_connector("OUT_C")
    sdfg.validate()

    apply_fusion(sdfg, removed_maps=1, final_maps=1)

    ref, res = make_sdfg_args(sdfg)
    reference(**ref)

    compile_and_run_sdfg(sdfg, **res)
    assert all(np.allclose(ref[k], res[k]) for k in ref.keys())


def test_fusion_different_global_accesses():

    def reference(A, B):
        T = np.zeros_like(A)
        for i in range(10):
            T[i] = A[i] - B[i + 1]
        for i in range(10):
            A[i] = np.sin(T[i])
            B[i + 1] = np.cos(T[i])

    sdfg = dace.SDFG(unique_name("fusion_different_global_accesses_sdfg"))
    state = sdfg.add_state(is_start_block=True)
    for name in "ABT":
        sdfg.add_array(
            name,
            shape=(11,),
            dtype=dace.float64,
            transient=False,
        )
    sdfg.arrays["T"].transient = True
    T = state.add_access("T")

    state.add_mapped_tasklet(
        "first_comp",
        map_ranges={"__i0": "0:10"},
        inputs={"__in1": dace.Memlet("A[__i0]"), "__in2": dace.Memlet("B[__i0 + 1]")},
        code="__out = __in1 - __in2",
        outputs={"__out": dace.Memlet("T[__i0]")},
        output_nodes={T},
        external_edges=True,
    )
    state.add_mapped_tasklet(
        "second_comp",
        map_ranges={"__i4": "0:10"},
        inputs={"__in1": dace.Memlet("T[__i4]")},
        code="__out1 = math.sin(__in1)\n__out2 = math.cos(__in1)",
        outputs={
            "__out1": dace.Memlet("A[__i4]"),
            "__out2": dace.Memlet("B[__i4 + 1]"),
        },
        input_nodes={T},
        external_edges=True,
    )
    sdfg.validate()

    apply_fusion(sdfg, removed_maps=1, final_maps=1)

    ref, res = make_sdfg_args(sdfg)
    reference(**ref)

    compile_and_run_sdfg(sdfg, **res)
    assert all(np.allclose(ref[k], res[k]) for k in ref.keys())


def test_fusion_dynamic_producer():

    def reference(A, B):
        for i in range(10):
            if B[i] < 0.5:
                A[i] = 0.0
        for i in range(10):
            B[i] = np.sin(A[i])

    sdfg = dace.SDFG(unique_name("fusion_dynamic_producer_sdfg"))
    state = sdfg.add_state(is_start_block=True)
    for name in "AB":
        sdfg.add_array(
            name,
            shape=(10,),
            dtype=dace.float64,
            transient=False,
        )
    B_top, B_bottom, A = (state.add_access(name) for name in "BBA")

    state.add_mapped_tasklet(
        "comp1",
        map_ranges={"__i0": "0:10"},
        inputs={"__in1": dace.Memlet("B[__i0]")},
        code="if __in1 < 0.5:\n\t__out = 0.0",
        outputs={"__out": dace.Memlet("A[__i0]", dynamic=True)},
        input_nodes={B_top},
        output_nodes={A},
        external_edges=True,
    )
    state.add_mapped_tasklet(
        "comp2",
        map_ranges={"__i3": "0:10"},
        inputs={"__in1": dace.Memlet("A[__i3]")},
        code="__out = math.sin(__in1)",
        outputs={"__out": dace.Memlet("B[__i3]")},
        input_nodes={A},
        output_nodes={B_bottom},
        external_edges=True,
    )
    sdfg.validate()

    # In case dynamic Memlets should be handled, we specify `unspecific`, i.e.
    #  only validation tests are done. However, we run a verification step to see
    #  if the transformation did the right thing.
    apply_fusion(sdfg, unspecific=True)

    ref, res = make_sdfg_args(sdfg)
    reference(**ref)

    compile_and_run_sdfg(sdfg, **res)
    assert all(np.allclose(ref[k], res[k]) for k in ref.keys())


def test_fusion_intrinsic_memlet_direction():

    def reference(A, B):
        T = A + 10.0
        B[:] = np.sin(T)

    sdfg = dace.SDFG(unique_name("fusion_dynamic_producer_sdfg"))
    state = sdfg.add_state(is_start_block=True)

    for name in "ATB":
        sdfg.add_array(
            name,
            shape=(10, 11, 12),
            dtype=dace.float64,
            transient=False,
        )
    sdfg.arrays["T"].transient = True

    for num in "12":
        sdfg.add_scalar(
            "t" + num,
            dtype=dace.float64,
            transient=True,
        )

    A, T, B, t1, t2 = (state.add_access(name) for name in ["A", "T", "B", "t1", "t2"])

    tsklt1, me1, mx1 = state.add_mapped_tasklet(
        "comp1",
        map_ranges={
            "__i1": "0:10",
            "__i2": "0:11",
            "__i3": "0:12",
        },
        inputs={"__in1": dace.Memlet("A[__i1, __i2, __i3]")},
        code="__out = __in1 + 10.0",
        outputs={"__out": dace.Memlet("T[__i1, __i2, __i3]")},
        input_nodes={A},
        output_nodes={T},
        external_edges=True,
    )

    tsklt2, me2, mx2 = state.add_mapped_tasklet(
        "comp2",
        map_ranges={
            "__i1": "0:10",
            "__i2": "0:11",
            "__i3": "0:12",
        },
        inputs={"__in1": dace.Memlet("T[__i1, __i2, __i3]")},
        code="__out = math.sin(__in1)",
        outputs={"__out": dace.Memlet("B[__i1, __i2, __i3]")},
        input_nodes={T},
        output_nodes={B},
        external_edges=True,
    )

    for me in [me1, me2]:
        dace.transformation.dataflow.MapExpansion.apply_to(
            sdfg,
            options={"inner_schedule": dace.ScheduleType.Default},
            map_entry=me,
        )

    # Now add a transient scalar at the output of `tsklt1`.
    tsklt1_oedge = next(iter(state.out_edges(tsklt1)))
    me1_inner = tsklt1_oedge.dst
    state.add_edge(
        tsklt1,
        "__out",
        t1,
        None,
        dace.Memlet("t1[0]"),
    )
    state.add_edge(
        t1,
        None,
        me1_inner,
        tsklt1_oedge.dst_conn,
        dace.Memlet("t1[0] -> [__i1, __i2, __i3]"),
    )
    state.remove_edge(tsklt1_oedge)
    tsklt1_oedge = None

    # Now add a transient scalar in the front of `tsklt2`.
    tsklt2_iedge = next(iter(state.in_edges(tsklt2)))
    me2_inner = tsklt2_iedge.src
    state.add_edge(
        me2_inner,
        tsklt2_iedge.src_conn,
        t2,
        None,
        dace.Memlet("t2[0] -> [__i1, __i2, __i3]"),
    )
    state.add_edge(
        t2,
        None,
        tsklt2,
        "__in1",
        dace.Memlet("t2[0]"),
    )
    state.remove_edge(tsklt2_iedge)
    tsklt2_iedge = None
    sdfg.validate()

    # By Specifying `apply_once` we only perform one fusion, which will eliminate `T`.
    #  This is not efficient, we do this to make sure that the update of the Memlets
    #  has worked.
    apply_fusion(sdfg, apply_once=True)

    for edge in state.edges():
        # There should be no edge, that references `T`.
        assert edge.data.data != "T"

        # If an edge is connected to `t2` or `t1` then its data should refer to it.
        #  no other Memlet shall refer to them.
        for t in [t1, t2]:
            if edge.src is t or edge.dst is t:
                assert edge.data.data == t.data
            else:
                assert edge.data.data != t.data

    ref, res = make_sdfg_args(sdfg)
    reference(**ref)

    compile_and_run_sdfg(sdfg, **res)
    assert all(np.allclose(ref[k], res[k]) for k in ref.keys())


def _make_possible_cycle_if_fuesed_sdfg() -> tuple[dace.SDFG, nodes.MapExit, nodes.AccessNode, nodes.MapEntry]:
    """Generate an SDFG that if two maps would be fused a cycle would be created.

    Essentially tests if the MapFusionVertical detects this special case.
    """
    sdfg = dace.SDFG(unique_name("possible_cycle_if_fuesed_sdfg"))
    state = sdfg.add_state(is_start_block=True)

    names = ["A", "B", "T", "U", "V"]
    for name in names:
        sdfg.add_array(
            name,
            shape=(10,),
            dtype=dace.float64,
            transient=True,
        )
    sdfg.arrays["A"].transient = False
    sdfg.arrays["B"].transient = False

    A, B, T, U, V = (state.add_access(name) for name in names)

    _, _, first_map_exit = state.add_mapped_tasklet(
        "map1",
        map_ranges={"__i": "0:10"},
        inputs={"__in": dace.Memlet("A[__i]")},
        code="__out1 = __in + 10\n__out2 = __in - 10",
        outputs={
            "__out1": dace.Memlet("T[__i]"),
            "__out2": dace.Memlet("U[__i]"),
        },
        input_nodes={A},
        output_nodes={T, U},
        external_edges=True,
    )

    state.add_mapped_tasklet(
        "map2",
        map_ranges={"__i": "0:10"},
        inputs={"__in": dace.Memlet("U[__i]")},
        code="__out = math.sin(__in)",
        outputs={"__out": dace.Memlet("V[__i]")},
        input_nodes={U},
        output_nodes={V},
        external_edges=True,
    )

    _, second_map_entry, _ = state.add_mapped_tasklet(
        "map3",
        map_ranges={"__i": "0:10"},
        inputs={
            "__in1": dace.Memlet("T[__i]"),
            "__in2": dace.Memlet("V[__i]"),
        },
        code="__out = __in1 + __in2",
        outputs={"__out": dace.Memlet("B[__i]")},
        input_nodes={T, V},
        output_nodes={B},
        external_edges=True,
    )
    sdfg.validate()

    return sdfg, first_map_exit, T, second_map_entry


def test_possible_cycle_if_fuesed_sdfg():
    sdfg, first_map_exit, array, second_map_entry = _make_possible_cycle_if_fuesed_sdfg()

    would_transformation_apply = MapFusionVertical.can_be_applied_to(
        sdfg,
        first_map_exit=first_map_exit,
        array=array,
        second_map_entry=second_map_entry,
    )
    assert not would_transformation_apply


def _make_multi_producer_intermediate() -> tuple[dace.SDFG, dace.SDFGState]:
    """Produces an SDFG where the intermediate node has multiple producer.

    It can be fused because the downstream map only updates it partially.
    """
    sdfg = dace.SDFG(unique_name("multi_producer_intermediate"))
    state = sdfg.add_state(is_start_block=True)
    state2 = sdfg.add_state_after(state)

    anames = ["a", "t", "o1", "o2"]
    for aname in anames:
        sdfg.add_array(
            name=aname,
            shape=(20, (15 if aname == "o1" else 20)),
            dtype=dace.float64,
            transient=(aname == "t"),
        )
    t = state.add_access("t")

    state.add_mapped_tasklet(
        "comp1",
        map_ranges={"__i0": "0:20", "__i1": "0:5"},
        inputs={"__in": dace.Memlet("a[__i0, __i1]")},
        code="__out = __in + 1.0",
        outputs={"__out": dace.Memlet("t[__i0, __i1]")},
        output_nodes={t},
        external_edges=True,
    )
    state.add_mapped_tasklet(
        "comp2",
        map_ranges={"__i0": "0:20", "__i1": "15:20"},
        inputs={"__in": dace.Memlet("a[__i0, __i1]")},
        code="__out = __in + 2.0",
        outputs={"__out": dace.Memlet("t[__i0, __i1]")},
        output_nodes={t},
        external_edges=True,
    )

    state.add_mapped_tasklet(
        "first_map",
        map_ranges={"__i0": "0:20", "__i1": "5:15"},
        inputs={"__in": dace.Memlet("a[__i0, __i1]")},
        code="__out = __in + 3.0",
        outputs={"__out": dace.Memlet("t[__i0, __i1]")},
        output_nodes={t},
        external_edges=True,
    )

    state.add_mapped_tasklet(
        "second_map",
        map_ranges={"__i0": "0:20", "__i1": "5:15"},
        inputs={"__in": dace.Memlet("t[__i0, __i1]")},
        code="__out = __in + 4.0",
        outputs={"__out": dace.Memlet("o1[__i0, __i1 - 5]")},
        input_nodes={t},
        external_edges=True,
    )

    state2.add_nedge(
        state2.add_access("t"),
        state2.add_access("o2"),
        dace.Memlet("t[0:20, 0:20] -> [0:20, 0:20]"),
    )
    sdfg.validate()

    return sdfg, state


def test_multi_producer_sdfg():
    sdfg, state = _make_multi_producer_intermediate()
    assert count_nodes(state, nodes.MapEntry) == 4

    ac_initial = count_nodes(state, nodes.AccessNode, return_nodes=True)
    assert len(ac_initial) == 5
    assert any(state.out_degree(ac) == 1 and state.in_degree(ac) == 3 for ac in ac_initial if ac.data == "t")

    ref, res = make_sdfg_args(sdfg)
    compile_and_run_sdfg(sdfg, **ref)

    apply_fusion(sdfg, removed_maps=1)

    ac_after = count_nodes(state, nodes.AccessNode, return_nodes=True)
    assert len(ac_after) == 6  # The additional one is the transient.
    assert any(state.out_degree(ac) == 0 and state.in_degree(ac) == 3 for ac in ac_initial if ac.data == "t")

    compile_and_run_sdfg(sdfg, **res)
    assert all(np.allclose(ref[name], res[name]) for name in ref)


def _make_reuse_connector() -> tuple[SDFG, SDFGState]:
    sdfg = dace.SDFG(unique_name("reuse_connector"))
    state = sdfg.add_state(is_start_block=True)

    for name in "abt":
        sdfg.add_array(
            name,
            shape=((5 if name != "a" else 10),),
            dtype=dace.float64,
            transient=(name == "t"),
        )
    t = state.add_access("t")

    state.add_mapped_tasklet(
        "comp1",
        map_ranges={"__i": "0:5"},
        inputs={"__in": dace.Memlet("a[__i]")},
        code="__out = __in + 10.",
        outputs={"__out": dace.Memlet("t[__i]")},
        output_nodes={t},
        external_edges=True,
    )
    state.add_mapped_tasklet(
        "comp2",
        map_ranges={"__i": "0:5"},
        inputs={"__in1": dace.Memlet("t[__i]"), "__in2": dace.Memlet("a[__i + 5]")},
        code="__out = __in1 + __in2",
        outputs={"__out": dace.Memlet("b[__i]")},
        input_nodes={t},
        external_edges=True,
    )
    sdfg.validate()

    return sdfg, state


def test_reuse_connector():
    sdfg, state = _make_reuse_connector()
    ac_nodes_before = count_nodes(sdfg, nodes.AccessNode, return_nodes=True)
    assert len(ac_nodes_before) == 4
    assert count_nodes(sdfg, nodes.MapEntry) == 2

    # Find the subsets of the `a` nodes.
    a_nodes_subset_init = set()
    for ac in ac_nodes_before:
        if ac.data != "a":
            continue
        assert state.out_degree(ac) == 1
        a_nodes_subset_init.add(next(iter(state.out_edges(ac))).data.subset[0])
    assert len(a_nodes_subset_init) == 2
    assert {(0, 4, 1), (5, 9, 1)} == a_nodes_subset_init

    ref, res = make_sdfg_args(sdfg)
    compile_and_run_sdfg(sdfg, **ref)

    apply_fusion(sdfg, removed_maps=1)

    assert count_nodes(sdfg, nodes.MapEntry) == 1
    ac_nodes = count_nodes(sdfg, nodes.AccessNode, return_nodes=True)
    assert len(ac_nodes) == 3
    a_nodes = [ac for ac in ac_nodes if ac.data == "a"]
    assert len(a_nodes) == 1
    a_node = a_nodes[0]
    assert state.out_degree(a_node) == 1
    a_oedge = next(iter(state.out_edges(a_node)))
    # Test if the subset has been updated.
    assert a_oedge.data.subset[0] == (0, 9, 1)

    compile_and_run_sdfg(sdfg, **res)

    assert all(np.allclose(ref[name], res[name]) for name in ref)


def _make_consolidation_sdfg_merge(
    consume_same_range: bool,
) -> tuple[dace.SDFG, dace.SDFGState, nodes.AccessNode]:
    sdfg = dace.SDFG(unique_name("consolidation"))
    state = sdfg.add_state(is_start_block=True)

    sdfg.add_array(
        "a",
        shape=(10,),
        dtype=dace.float64,
        transient=False,
    )
    sdfg.add_array(
        "t",
        shape=(5,),
        dtype=dace.float64,
        transient=True,
    )
    sdfg.add_array(
        "b",
        shape=(5,),
        dtype=dace.float64,
        transient=False,
    )

    a, t, b = (state.add_access(name) for name in "atb")
    state.add_mapped_tasklet(
        "first_comp",
        map_ranges={"__i": "0:5"},
        inputs={"__in": dace.Memlet("a[__i]")},
        code="__out = __in + 1.0",
        outputs={"__out": dace.Memlet("t[__i]")},
        input_nodes={a},
        output_nodes={t},
        external_edges=True,
    )
    state.add_mapped_tasklet(
        "second_comp",
        map_ranges={"__j": "0:5"},
        inputs={"__in1": dace.Memlet("t[__j]"), "__in2": dace.Memlet("a[__j]" if consume_same_range else "a[__j + 5]")},
        code="__out = __in1 * __in2",
        outputs={"__out": dace.Memlet("b[__j]")},
        input_nodes={t, a},
        output_nodes={b},
        external_edges=True,
    )
    sdfg.validate()

    return sdfg, state, a


def test_map_fusion_consolidate_consume_same_range_not_allowed():
    sdfg, state, a = _make_consolidation_sdfg_merge(consume_same_range=True)

    ref, res = make_sdfg_args(sdfg)
    compile_and_run_sdfg(sdfg, **ref)

    apply_fusion(
        sdfg,
        removed_maps=1,
        map_fusion_opt={
            "never_consolidate_edges": True,
        },
    )

    compile_and_run_sdfg(sdfg, **res)
    assert all(np.allclose(ref[k], res[k]) for k in ref)
    assert state.degree(a) == 2


def test_map_fusion_consolidate_consume_same_range_if_not_extending():
    sdfg, state, a = _make_consolidation_sdfg_merge(consume_same_range=True)

    ref, res = make_sdfg_args(sdfg)
    compile_and_run_sdfg(sdfg, **ref)

    apply_fusion(
        sdfg,
        removed_maps=1,
        map_fusion_opt={
            "consolidate_edges_only_if_not_extending": True,
        },
    )

    compile_and_run_sdfg(sdfg, **res)
    assert all(np.allclose(ref[k], res[k]) for k in ref)

    # Because they consume the same range the edges are consolidated.
    assert state.degree(a) == 1


def test_map_fusion_consolidate_consume_not_same_range_if_not_extending():
    sdfg, state, a = _make_consolidation_sdfg_merge(consume_same_range=False)

    ref, res = make_sdfg_args(sdfg)
    compile_and_run_sdfg(sdfg, **ref)

    apply_fusion(
        sdfg,
        removed_maps=1,
        map_fusion_opt={
            "consolidate_edges_only_if_not_extending": True,
        },
    )

    compile_and_run_sdfg(sdfg, **res)
    assert all(np.allclose(ref[k], res[k]) for k in ref)

    # Because they consume different ranges and we only allow if not extending,
    #  the edges are not consolidated.
    assert state.degree(a) == 2


def test_map_fusion_consolidate_consume_not_same_range_default():
    sdfg, state, a = _make_consolidation_sdfg_merge(consume_same_range=False)

    ref, res = make_sdfg_args(sdfg)
    compile_and_run_sdfg(sdfg, **ref)

    apply_fusion(
        sdfg,
        removed_maps=1,
    )

    compile_and_run_sdfg(sdfg, **res)
    assert all(np.allclose(ref[k], res[k]) for k in ref)
    assert state.degree(a) == 1


def _make_map_fusion_nested_sdfg_slicing(
    nb_cells: int | str,
    nb_levels: int | str,
    c2e_dim: int | str,
    strict_dataflow: bool,
) -> tuple[
    dace.SDFG, dace.SDFGState, nodes.MapExit, nodes.AccessNode, nodes.MapEntry, nodes.NestedSDFG, nodes.NestedSDFG
]:

    if isinstance(nb_cells, str):
        nb_cells = dace_symbolic.pystr_to_symbolic(nb_cells)
    if isinstance(nb_levels, str):
        nb_levels = dace_symbolic.pystr_to_symbolic(nb_levels)
    if isinstance(c2e_dim, str):
        c2e_dim = dace_symbolic.pystr_to_symbolic(c2e_dim)

    def make_hood_nsdfg(local_hood_single_stride) -> dace.SDFG:
        sdfg = dace.SDFG(unique_name("hood_sdfg"))
        state = sdfg.add_state(is_start_block=True)

        for x in [nb_cells, nb_levels, c2e_dim]:
            if isinstance(x, str):
                sdfg.add_symbol(x, dace.int32)

        sdfg.add_array(
            "cell_data",
            shape=(nb_cells,),
            strides=(nb_levels,),
            dtype=dace.int32,
            transient=False,
        )
        sdfg.add_array(
            "c2e",
            shape=(c2e_dim,),
            strides=(1,),
            dtype=dace.int32,
            transient=False,
        )
        if strict_dataflow:
            local_hood_shape = (1, c2e_dim, 1)
            local_hood_strides = (1, local_hood_single_stride, 1)
        else:
            local_hood_shape = (c2e_dim,)
            local_hood_strides = (local_hood_single_stride,)

        sdfg.add_array(
            "local_hood",
            shape=local_hood_shape,
            strides=local_hood_strides,
            dtype=dace.int32,
            transient=False,
        )

        cell_data = state.add_access("cell_data")
        c2e = state.add_access("c2e")
        local_hood = state.add_access("local_hood")

        hood_me, hood_mx = state.add_map("hood_map", ndrange={"__i": f"0:{c2e_dim}"})
        hood_tasklet = state.add_tasklet(
            "hood_tasklet",
            inputs={"__field", "__index"},
            code="__out = __field[__index] if __index != -1 else 2147483647",
            outputs={"__out"},
        )

        state.add_edge(cell_data, None, hood_me, "IN_cell_data", dace.Memlet(f"cell_data[0:{nb_cells}]"))
        state.add_edge(c2e, None, hood_me, "IN_c2e", dace.Memlet(f"c2e[0:{c2e_dim}]"))
        hood_me.add_scope_connectors("cell_data")
        hood_me.add_scope_connectors("c2e")

        state.add_edge(hood_me, "OUT_cell_data", hood_tasklet, "__field", dace.Memlet(f"cell_data[0:{nb_cells}]"))
        state.add_edge(hood_me, "OUT_c2e", hood_tasklet, "__index", dace.Memlet("c2e[__i]"))

        state.add_edge(
            hood_tasklet,
            "__out",
            hood_mx,
            "IN_local_hood",
            dace.Memlet("local_hood[0, __i, 0]" if strict_dataflow else "local_hood[__i]"),
        )
        hood_mx.add_scope_connectors("local_hood")

        state.add_edge(
            hood_mx,
            "OUT_local_hood",
            local_hood,
            None,
            dace.Memlet(f"local_hood[0, 0:{c2e_dim}, 0]" if strict_dataflow else f"local_hood[0:{c2e_dim}]"),
        )

        sdfg.validate()

        return sdfg

    def make_reducing_nsdfg(inner_value_single_stride) -> dace.SDFG:
        sdfg = dace.SDFG(unique_name("reducing_nested_sdfg"))
        init_state = sdfg.add_state(is_start_block=True)
        reducing_state = sdfg.add_state_after(init_state)

        if isinstance(c2e_dim, str):
            sdfg.add_symbol(c2e_dim, dace.int32)

        sdfg.add_scalar(
            "_out",
            dtype=dace.int32,
            transient=False,
        )
        if strict_dataflow:
            input_shape = (1, c2e_dim, 1)
            input_strides = (0, inner_value_single_stride, 0)
        else:
            input_shape = (c2e_dim,)
            input_strides = (inner_value_single_stride,)

        sdfg.add_array(
            "_in",
            shape=input_shape,
            dtype=dace.int32,
            strides=input_strides,
            transient=False,
        )

        init_tlet = init_state.add_tasklet(
            "init",
            inputs=set(),
            outputs={"__out"},
            code="__out = 0",
        )
        init_state.add_edge(init_tlet, "__out", init_state.add_access("_out"), None, dace.Memlet("_out[0]"))

        reducing_state.add_mapped_tasklet(
            "reduction",
            map_ranges={"__i": f"0:{c2e_dim}"},
            inputs={"__in": dace.Memlet("_in[0, __i, 0]" if strict_dataflow else "_in[__i]")},
            code="__out = __in",
            outputs={"__out": dace.Memlet("_out[0]", wcr="lambda x, y: x + y")},
            external_edges=True,
        )

        sdfg.validate()

        return sdfg

    sdfg = dace.SDFG(unique_name("map_fusion_nested_sdfg_slicing_sdfg"))
    state = sdfg.add_state(is_start_block=True)

    for x in [nb_cells, nb_levels, c2e_dim]:
        if isinstance(x, str):
            sdfg.add_symbol(x, dace.int32)

    sdfg.add_array(
        "cell_data",
        shape=(nb_cells, nb_levels),
        dtype=dace.int32,
        transient=False,
    )
    sdfg.add_array(
        "c2e",
        shape=(nb_cells, c2e_dim),
        dtype=dace.int32,
        transient=False,
    )
    sdfg.add_array(
        "result_data",
        shape=(nb_cells, nb_levels),
        dtype=dace.int32,
        transient=False,
    )
    sdfg.add_array(
        "intermediate",
        shape=(nb_cells, c2e_dim, nb_levels),
        dtype=dace.int32,
        transient=True,
    )
    sdfg.add_scalar(
        "accumulator",
        dtype=dace.int32,
        transient=True,
    )

    cell_data = state.add_access("cell_data")
    result_data = state.add_access("result_data")
    c2e = state.add_access("c2e")
    intermediate = state.add_access("intermediate")
    accumulator = state.add_access("accumulator")

    me1, mx1 = state.add_map("map1", ndrange={"__iCell": f"0:{nb_cells}", "__iK": f"0:{nb_levels}"})

    state.add_edge(cell_data, None, me1, "IN_cell_data", dace.Memlet(f"cell_data[0:{nb_cells}, 0:{nb_levels}]"))
    state.add_edge(c2e, None, me1, "IN_c2e", dace.Memlet(f"c2e[0:{nb_cells}, 0:{c2e_dim}]"))
    me1.add_scope_connectors("cell_data")
    me1.add_scope_connectors("c2e")

    hood_nsdfg = state.add_nested_sdfg(
        sdfg=make_hood_nsdfg(local_hood_single_stride=sdfg.arrays["intermediate"].strides[1]),
        inputs={"c2e", "cell_data"},
        outputs={"local_hood"},
        symbol_mapping={},
    )
    state.add_edge(me1, "OUT_c2e", hood_nsdfg, "c2e", dace.Memlet(f"c2e[__iCell, 0:{c2e_dim}]"))
    state.add_edge(me1, "OUT_cell_data", hood_nsdfg, "cell_data", dace.Memlet(f"cell_data[0:{nb_cells}, __iK]"))
    state.add_edge(
        hood_nsdfg, "local_hood", mx1, "IN_intermediate", dace.Memlet(f"intermediate[__iCell, 0:{c2e_dim}, __iK]")
    )
    mx1.add_scope_connectors("intermediate")
    state.add_edge(
        mx1,
        "OUT_intermediate",
        intermediate,
        None,
        dace.Memlet(f"intermediate[0:{nb_cells}, 0:{c2e_dim}, 0:{nb_levels}]"),
    )

    me2, mx2 = state.add_map("map2", ndrange={"__iCell": f"0:{nb_cells}", "__iK": f"0:{nb_levels}"})

    reduction_nsdfg = state.add_nested_sdfg(
        sdfg=make_reducing_nsdfg(inner_value_single_stride=sdfg.arrays["intermediate"].strides[1]),
        inputs={"_in"},
        outputs={"_out"},
        symbol_mapping={},  # Will be populated automatically.
    )

    state.add_edge(
        intermediate,
        None,
        me2,
        "IN_intermediate",
        dace.Memlet(f"intermediate[0:{nb_cells}, 0:{c2e_dim}, 0:{nb_levels}]"),
    )
    me2.add_scope_connectors("intermediate")

    state.add_edge(
        me2, "OUT_intermediate", reduction_nsdfg, "_in", dace.Memlet(f"intermediate[__iCell, 0:{c2e_dim}, __iK]")
    )
    state.add_edge(reduction_nsdfg, "_out", accumulator, None, dace.Memlet("accumulator[0]"))

    state.add_edge(accumulator, None, mx2, "IN_result", dace.Memlet("[0] -> result_data[__iCell, __iK]"))
    mx2.add_scope_connectors("result")
    state.add_edge(mx2, "OUT_result", result_data, None, dace.Memlet(f"result_data[0:{nb_cells}, 0:{nb_levels}]"))

    hood_nsdfg.integrate_into_parent()
    reduction_nsdfg.integrate_into_parent()

    sdfg.validate()

    return sdfg, state, mx1, intermediate, me2, reduction_nsdfg, hood_nsdfg


@pytest.mark.parametrize("strict_dataflow", [True, False])
@pytest.mark.parametrize("symbolic_size", [True, False])
def test_map_fusion_nested_sdfg_slicing(symbolic_size: bool, strict_dataflow: bool):

    if symbolic_size:
        nb_cells = "nb_cells"
        nb_levels = "nb_levels"
        c2e_dim = "c2e_dim"
    else:
        nb_cells = 4
        nb_levels = 7
        c2e_dim = 5

    sdfg, state, mx1, intermediate, me2, reduction_nsdfg, hood_nsdfg = _make_map_fusion_nested_sdfg_slicing(
        nb_cells=nb_cells, nb_levels=nb_levels, c2e_dim=c2e_dim, strict_dataflow=strict_dataflow
    )

    assert state.in_degree(reduction_nsdfg) == 1
    inner_reduction = reduction_nsdfg.sdfg.arrays["_in"]
    assert count_nodes(state, nodes.MapEntry) == 2

    if strict_dataflow:
        assert len(inner_reduction.strides) == 3
        assert str(inner_reduction.shape[1]) == str(c2e_dim)
        assert inner_reduction.strides[1] == sdfg.arrays["intermediate"].strides[1]
    else:
        assert len(inner_reduction.strides) == 1
        assert str(inner_reduction.shape[0]) == str(c2e_dim)
        assert inner_reduction.strides[0] == sdfg.arrays["intermediate"].strides[1]

    spec = (
        {
            nb_cells: 4,
            nb_levels: 7,
            c2e_dim: 5,
        }
        if symbolic_size
        else {}
    )

    ref, res = make_sdfg_args(sdfg, spec=spec)
    compile_and_run_sdfg(sdfg, **ref)

    apply_fusion(
        sdfg=sdfg,
        final_maps=1,
        apply_once=True,
        strict_dataflow=strict_dataflow,
        allow_intermediates_with_symbolic_size=symbolic_size,
        where={
            "first_map_exit": mx1,
            "array": intermediate,
            "second_map_entry": me2,
        },
    )

    inner_reduction = reduction_nsdfg.sdfg.arrays["_in"]
    inner_local_hood = hood_nsdfg.sdfg.arrays["local_hood"]

    assert state.in_degree(reduction_nsdfg) == 1
    outer_reduction_node = next(iter(state.in_edges(reduction_nsdfg))).src
    assert isinstance(outer_reduction_node, nodes.AccessNode)
    outer_reduction = outer_reduction_node.desc(sdfg)

    _to_symb = lambda x: tuple(dace_symbolic.pystr_to_symbolic(xx) for xx in x)

    if strict_dataflow:
        exp_outer_reduction_shape = _to_symb((1, c2e_dim, 1))
        exp_outer_reduction_strides = _to_symb((c2e_dim, 1, 1))
        exp_inner_reduction_shape = _to_symb((1, c2e_dim, 1))
        exp_inner_reduction_strides = _to_symb((c2e_dim, 1, 1))
        exp_inner_local_hood_shape = exp_inner_reduction_shape
        exp_inner_local_hood_strides = exp_inner_reduction_strides
    else:
        exp_outer_reduction_shape = _to_symb((c2e_dim,))
        exp_outer_reduction_strides = _to_symb((1,))
        exp_inner_reduction_shape = _to_symb((c2e_dim,))
        exp_inner_reduction_strides = _to_symb((1,))
        exp_inner_local_hood_shape = _to_symb((c2e_dim,))
        exp_inner_local_hood_strides = _to_symb((1,))

    assert exp_outer_reduction_shape == outer_reduction.shape
    assert exp_outer_reduction_strides == outer_reduction.strides
    assert exp_inner_reduction_shape == inner_reduction.shape
    assert exp_inner_reduction_strides == inner_reduction.strides
    assert exp_inner_local_hood_shape == inner_local_hood.shape
    assert exp_inner_local_hood_strides == inner_local_hood.strides

    compile_and_run_sdfg(sdfg, **res)
    assert all(np.allclose(ref[k], res[k]) for k in ref)


def _make_map_fusion_with_non_slicing_nsdfg() -> tuple[
    dace.SDFG, dace.SDFGState, nodes.MapExit, nodes.AccessNode, nodes.MapEntry, nodes.NestedSDFG
]:

    def make_nested_sdfg() -> dace.SDFG:
        sdfg = dace.SDFG(unique_name("nested"))
        state = sdfg.add_state(is_start_block=True)
        for name in ["aa", "bb"]:
            sdfg.add_scalar(name, dtype=dace.float64, transient=False)

        inner_tlet = state.add_tasklet(
            "inner_tasklet",
            inputs={"__in"},
            code="__out = math.sin(__in)",
            outputs={"__out"},
        )

        state.add_edge(state.add_access("aa"), None, inner_tlet, "__in", dace.Memlet("aa[0]"))
        state.add_edge(inner_tlet, "__out", state.add_access("bb"), None, dace.Memlet("bb[0]"))
        sdfg.validate()
        return sdfg

    sdfg = dace.SDFG(unique_name("map_fusion_non_slicing_nested_sdfg"))
    state = sdfg.add_state(is_start_block=True)

    for name in "abc":
        sdfg.add_array(
            name,
            shape=(10,),
            dtype=dace.float64,
            transient=(name == "b"),
        )
    a, b, c = (state.add_access(name) for name in "abc")

    _, me1, mx1 = state.add_mapped_tasklet(
        "map1",
        map_ranges={"__i": "0:10"},
        inputs={"__in": dace.Memlet("a[__i]")},
        code="__out = __in + 1.0",
        outputs={"__out": dace.Memlet("b[__i]")},
        external_edges=True,
        input_nodes={a},
        output_nodes={b},
    )

    tlet_that_will_be_replaced_with_a_nsdfg, me2, mx2 = state.add_mapped_tasklet(
        "map2",
        map_ranges={"__i": "0:10"},
        inputs={"aa": dace.Memlet("b[__i]")},
        code="",
        outputs={"bb": dace.Memlet("c[__i]")},
        external_edges=True,
        input_nodes={b},
        output_nodes={c},
    )

    nsdfg = state.add_nested_sdfg(
        sdfg=make_nested_sdfg(),
        inputs={"aa"},
        outputs={"bb"},
    )
    dace.transformation.helpers.redirect_edge(
        state,
        next(iter(state.in_edges(tlet_that_will_be_replaced_with_a_nsdfg))),
        new_dst=nsdfg,
    )
    dace.transformation.helpers.redirect_edge(
        state,
        next(iter(state.out_edges(tlet_that_will_be_replaced_with_a_nsdfg))),
        new_src=nsdfg,
    )
    state.remove_node(tlet_that_will_be_replaced_with_a_nsdfg)

    nsdfg.integrate_into_parent()

    sdfg.validate()

    return sdfg, state, mx1, c, me2, nsdfg


@pytest.mark.parametrize("strict_dataflow", [True, False])
def test_map_fusion_with_non_slicing_nsdfg(strict_dataflow: bool):
    sdfg, state, mx1, c, me2, nsdfg = _make_map_fusion_with_non_slicing_nsdfg()

    assert all(e.data.src_subset.num_elements() == 1 for e in state.in_edges(nsdfg))
    assert all(e.data.dst_subset.num_elements() == 1 for e in state.out_edges(nsdfg))

    ref, res = make_sdfg_args(sdfg)
    compile_and_run_sdfg(sdfg, **ref)

    # Here it is possible to apply the fusion, because the nested SDFG does not need
    #  to know the size.
    apply_fusion(
        sdfg,
        removed_maps=1,
        strict_dataflow=strict_dataflow,
    )

    if strict_dataflow:
        assert all(
            len(ie.src.desc(sdfg).shape) == 1 and ie.src.desc(sdfg).shape[0] == 1 for ie in state.in_edges(nsdfg)
        )
    else:
        assert all(isinstance(ie.src.desc(sdfg), dace_data.Scalar) for ie in state.in_edges(nsdfg))

    compile_and_run_sdfg(sdfg, **res)
    assert all(np.allclose(ref[k], res[k]) for k in ref)


def _make_multiple_top_level_connections_sdfg() -> tuple[
    dace.SDFG, dace.SDFGState, dace.nodes.MapExit, dace.nodes.AccessNode, dace.nodes.MapEntry, dace.nodes.MapExit
]:
    sdfg = dace.SDFG(unique_name("multiple_top_level_connections"))
    state = sdfg.add_state(is_start_block=True)

    sdfg.add_array(
        "a",
        shape=(10, 4, 15),
        dtype=dace.float64,
        transient=False,
    )
    sdfg.add_array(
        "b",
        shape=(10, 4, 15),
        dtype=dace.float64,
        transient=True,
    )
    sdfg.add_array(
        "c",
        shape=(10, 15),
        dtype=dace.float64,
        transient=False,
    )
    sdfg.add_array(
        "d",
        shape=(10, 15),
        dtype=dace.float64,
        transient=False,
    )
    a, b, c, d = (state.add_access(name) for name in "abcd")

    def make_first_map(
        sdfg: dace.SDFG, state: dace.SDFGState, a: dace.nodes.AccessNode, b: dace.nodes.AccessNode
    ) -> tuple[dace.nodes.MapExit, dace.nodes.MapExit]:
        ome, omx = state.add_map("first_map", {"i": "0:10", "j": "0:15"})
        ime, imx = state.add_map("first_map_inner", {"k": "0:4"})
        inner_tlet = state.add_tasklet(
            "inner_tasklet",
            inputs={"__in"},
            outputs={"__out"},
            code="__out = __in + 1.0 * k",
        )

        state.add_edge(a, None, ome, "IN_a", dace.Memlet("a[0:10, 0:4, 0:15]"))
        state.add_edge(ome, "OUT_a", ime, "IN_a", dace.Memlet("a[i, 0:4, j]"))
        state.add_edge(ime, "OUT_a", inner_tlet, "__in", dace.Memlet("a[i, k, j]"))
        ome.add_scope_connectors("a")
        ime.add_scope_connectors("a")

        state.add_edge(inner_tlet, "__out", imx, "IN_b", dace.Memlet("b[i, k, j]"))
        state.add_edge(imx, "OUT_b", omx, "IN_b", dace.Memlet("b[i, 0:4, j]"))
        state.add_edge(omx, "OUT_b", b, None, dace.Memlet("b[0:10, 0:4, 0:15]"))
        imx.add_scope_connectors("b")
        omx.add_scope_connectors("b")

        return omx, imx

    def make_second_map(
        sdfg: dace.SDFG,
        state: dace.SDFGState,
        b: dace.nodes.AccessNode,
        c: dace.nodes.AccessNode,
        d: dace.nodes.AccessNode,
    ) -> dace.nodes.MapEntry:
        me, mx = state.add_map("second_map", {"i": "0:10", "j": "0:15"})
        tlet1 = state.add_tasklet(
            "tasklet1",
            inputs={"__in"},
            outputs={"__out"},
            code="__out = __in + 1.0",
        )
        tlet2 = state.add_tasklet(
            "tasklet2",
            inputs={"__in"},
            outputs={"__out"},
            code="__out = __in + 2.0",
        )

        state.add_edge(b, None, me, "IN_b1", dace.Memlet("b[0:10, 1, 0:15]"))
        state.add_edge(me, "OUT_b1", tlet1, "__in", dace.Memlet("b[i, 1, j]"))
        state.add_edge(tlet1, "__out", mx, "IN_c", dace.Memlet("c[i, j]"))
        state.add_edge(mx, "OUT_c", c, None, dace.Memlet("c[0:10, 0:15]"))
        me.add_scope_connectors("b1")
        mx.add_scope_connectors("c")

        state.add_edge(b, None, me, "IN_b2", dace.Memlet("b[0:10, 2, 0:15]"))
        state.add_edge(me, "OUT_b2", tlet2, "__in", dace.Memlet("b[i, 2, j]"))
        state.add_edge(tlet2, "__out", mx, "IN_d", dace.Memlet("d[i, j]"))
        state.add_edge(mx, "OUT_d", d, None, dace.Memlet("d[0:10, 0:15]"))
        me.add_scope_connectors("b2")
        mx.add_scope_connectors("d")

        return me

    first_map_exit, inner_map_exit = make_first_map(sdfg, state, a, b)
    second_map_entry = make_second_map(sdfg, state, b, c, d)
    sdfg.validate()

    return sdfg, state, first_map_exit, b, second_map_entry, inner_map_exit


@pytest.mark.parametrize("strict_dataflow", [True, False])
def test_map_fusion_multiple_top_level_connections(strict_dataflow: bool):
    sdfg, state, first_map_exit, b, second_map_entry, inner_map_exit = _make_multiple_top_level_connections_sdfg()

    initial_maps = count_nodes(state, dace.nodes.MapExit, return_nodes=True)
    assert len(initial_maps) == 3
    assert first_map_exit in initial_maps
    assert inner_map_exit in initial_maps
    assert state.exit_node(second_map_entry) in initial_maps
    initial_nested_maps = [node for node in initial_maps if state.scope_dict()[state.entry_node(node)] is not None]
    assert len(initial_nested_maps) == 1
    assert state.scope_dict()[inner_map_exit] is not None

    initial_ac = {dnode.data for dnode in count_nodes(state, dace.nodes.AccessNode, return_nodes=True)}
    assert len(initial_ac) == 4
    assert "b" in initial_ac

    ref, res = make_sdfg_args(sdfg)
    compile_and_run_sdfg(sdfg, **ref)

    apply_fusion(
        sdfg,
        removed_maps=1,
        strict_dataflow=strict_dataflow,
    )

    maps_after_fusion = count_nodes(state, dace.nodes.MapExit, return_nodes=True)
    assert len(maps_after_fusion) == 2
    assert inner_map_exit in maps_after_fusion
    assert state.scope_dict()[state.entry_node(inner_map_exit)] is not None

    ac_after_fusion = {dnode.data for dnode in count_nodes(state, dace.nodes.AccessNode, return_nodes=True)}
    assert len(ac_after_fusion) == 4
    assert "b" not in ac_after_fusion
    assert initial_ac.difference(["b"]).issubset(ac_after_fusion)

    compile_and_run_sdfg(sdfg, **res)
    assert all(np.allclose(ref[k], res[k]) for k in ref)


def _make_multiple_top_level_connections_with_shared_intermediate_sdfg():
    sdfg, state, first_map_exit, b, second_map_entry, inner_map_exit = _make_multiple_top_level_connections_sdfg()

    sdfg.add_array(
        "e",
        shape=(10, 15),
        dtype=dace.float64,
        transient=False,
    )
    sdfg.add_array(
        "f",
        shape=(10, 4, 15),
        dtype=dace.float64,
        transient=False,
    )

    state.add_mapped_tasklet(
        "partial_consume",
        map_ranges={"i": "0:10", "j": "0:15"},
        inputs={"__in": dace.Memlet("b[i, 1, j]")},
        code="__out = __in + 5.0",
        outputs={"__out": dace.Memlet("e[i, j]")},
        input_nodes={b},
        external_edges=True,
    )
    state.add_mapped_tasklet(
        "full_consume",
        map_ranges={"i": "0:10", "k": "0:4", "j": "0:15"},
        inputs={"__in": dace.Memlet("b[i, k, j]")},
        code="__out = __in + 6.0",
        outputs={"__out": dace.Memlet("f[i, k, j]")},
        input_nodes={b},
        external_edges=True,
    )

    sdfg.validate()
    return sdfg, state, first_map_exit, b, second_map_entry, inner_map_exit


@pytest.mark.parametrize("strict_dataflow", [True, False])
def test_map_fusion_multiple_top_level_connections_with_shared_intermediate(strict_dataflow: bool):
    """Similar situation as in `test_map_fusion_multiple_top_level_connections()` but here the
    intermediate is shared with another top level Maps.
    """
    sdfg, state, first_map_exit, b, second_map_entry, inner_map_exit = (
        _make_multiple_top_level_connections_with_shared_intermediate_sdfg()
    )

    initial_maps = count_nodes(state, dace.nodes.MapExit, return_nodes=True)
    assert len(initial_maps) == 5
    assert first_map_exit in initial_maps
    assert inner_map_exit in initial_maps
    assert state.exit_node(second_map_entry) in initial_maps
    initial_nested_maps = [node for node in initial_maps if state.scope_dict()[state.entry_node(node)] is not None]
    assert len(initial_nested_maps) == 1
    assert state.scope_dict()[inner_map_exit] is not None

    initial_ac = {dnode.data for dnode in count_nodes(state, dace.nodes.AccessNode, return_nodes=True)}
    assert len(initial_ac) == 6
    assert "b" in initial_ac

    ref, res = make_sdfg_args(sdfg)
    compile_and_run_sdfg(sdfg, **ref)

    apply_fusion(
        sdfg,
        removed_maps=1,
        strict_dataflow=strict_dataflow,
        apply_once=True,
        where={
            "first_map_exit": first_map_exit,
            "array": b,
            "second_map_entry": second_map_entry,
        },
    )

    maps_after_fusion = count_nodes(state, dace.nodes.MapExit, return_nodes=True)
    assert len(maps_after_fusion) == 4
    assert inner_map_exit in maps_after_fusion
    assert state.scope_dict()[state.entry_node(inner_map_exit)] is not None

    ac_after_fusion = {dnode.data for dnode in count_nodes(state, dace.nodes.AccessNode, return_nodes=True)}
    assert len(ac_after_fusion) == 7
    assert "b" in ac_after_fusion
    assert initial_ac.issubset(ac_after_fusion)

    compile_and_run_sdfg(sdfg, **res)
    assert all(np.allclose(ref[k], res[k]) for k in ref)


def _make_multiple_top_level_connections_multi_producer_sdfg() -> tuple[
    dace.SDFG, dace.SDFGState, dace.nodes.MapExit, dace.nodes.AccessNode, dace.nodes.MapEntry
]:
    sdfg = dace.SDFG(unique_name("multiple_top_level_connections"))
    state = sdfg.add_state(is_start_block=True)

    sdfg.add_array(
        "a",
        shape=(10, 2, 15),
        dtype=dace.float64,
        transient=False,
    )
    sdfg.add_array(
        "b",
        shape=(10, 2, 15),
        dtype=dace.float64,
        transient=True,
    )
    sdfg.add_array(
        "c",
        shape=(10, 15),
        dtype=dace.float64,
        transient=False,
    )
    sdfg.add_array(
        "d",
        shape=(10, 15),
        dtype=dace.float64,
        transient=False,
    )
    a, b, c, d = (state.add_access(name) for name in "abcd")

    def make_first_map(
        sdfg: dace.SDFG, state: dace.SDFGState, a: dace.nodes.AccessNode, b: dace.nodes.AccessNode
    ) -> dace.nodes.MapExit:
        me, mx = state.add_map("first_map", {"i": "0:10", "j": "0:15"})
        tlet1 = state.add_tasklet(
            "tasklet2_1",
            inputs={"__in"},
            outputs={"__out"},
            code="__out = __in + 3.0",
        )
        tlet2 = state.add_tasklet(
            "tasklet2_2",
            inputs={"__in"},
            outputs={"__out"},
            code="__out = __in + 4.0",
        )

        state.add_edge(a, None, me, "IN_a1", dace.Memlet("a[0:10, 0, 0:15]"))
        state.add_edge(me, "OUT_a1", tlet1, "__in", dace.Memlet("a[i, 0, j]"))
        state.add_edge(tlet1, "__out", mx, "IN_b1", dace.Memlet("b[i, 0, j]"))
        state.add_edge(mx, "OUT_b1", b, None, dace.Memlet("b[0:10, 0, 0:15]"))
        me.add_scope_connectors("a1")
        mx.add_scope_connectors("b1")

        state.add_edge(a, None, me, "IN_a2", dace.Memlet("a[0:10, 1, 0:15]"))
        state.add_edge(me, "OUT_a2", tlet2, "__in", dace.Memlet("a[i, 1, j]"))
        state.add_edge(tlet2, "__out", mx, "IN_b2", dace.Memlet("b[i, 1, j]"))
        state.add_edge(mx, "OUT_b2", b, None, dace.Memlet("b[0:10, 1, 0:15]"))
        me.add_scope_connectors("a2")
        mx.add_scope_connectors("b2")

        return mx

    def make_second_map(
        sdfg: dace.SDFG,
        state: dace.SDFGState,
        b: dace.nodes.AccessNode,
        c: dace.nodes.AccessNode,
        d: dace.nodes.AccessNode,
    ) -> dace.nodes.MapEntry:
        me, mx = state.add_map("second_map", {"i": "0:10", "j": "0:15"})
        tlet1 = state.add_tasklet(
            "tasklet2_1",
            inputs={"__in"},
            outputs={"__out"},
            code="__out = __in + 1.0",
        )
        tlet2 = state.add_tasklet(
            "tasklet2_2",
            inputs={"__in"},
            outputs={"__out"},
            code="__out = __in + 2.0",
        )

        state.add_edge(b, None, me, "IN_b1", dace.Memlet("b[0:10, 0, 0:15]"))
        state.add_edge(me, "OUT_b1", tlet1, "__in", dace.Memlet("b[i, 0, j]"))
        state.add_edge(tlet1, "__out", mx, "IN_c", dace.Memlet("c[i, j]"))
        state.add_edge(mx, "OUT_c", c, None, dace.Memlet("c[0:10, 0:15]"))
        me.add_scope_connectors("b1")
        mx.add_scope_connectors("c")

        state.add_edge(b, None, me, "IN_b2", dace.Memlet("b[0:10, 1, 0:15]"))
        state.add_edge(me, "OUT_b2", tlet2, "__in", dace.Memlet("b[i, 1, j]"))
        state.add_edge(tlet2, "__out", mx, "IN_d", dace.Memlet("d[i, j]"))
        state.add_edge(mx, "OUT_d", d, None, dace.Memlet("d[0:10, 0:15]"))
        me.add_scope_connectors("b2")
        mx.add_scope_connectors("d")

        return me

    first_map_exit = make_first_map(sdfg, state, a, b)
    second_map_entry = make_second_map(sdfg, state, b, c, d)
    sdfg.validate()

    return sdfg, state, first_map_exit, b, second_map_entry


@pytest.mark.parametrize("strict_dataflow", [True, False])
def test_map_fusion_multiple_top_level_connections_multi_producer(strict_dataflow: bool):
    sdfg, state, first_map_exit, b, second_map_entry = _make_multiple_top_level_connections_multi_producer_sdfg()

    initial_maps = count_nodes(state, dace.nodes.MapExit, return_nodes=True)
    assert len(initial_maps) == 2

    initial_ac = {dnode.data for dnode in count_nodes(state, dace.nodes.AccessNode, return_nodes=True)}
    assert len(initial_ac) == 4
    assert "b" in initial_ac

    ref, res = make_sdfg_args(sdfg)
    compile_and_run_sdfg(sdfg, **ref)

    # Both exit edges write one intermediate, so they share a single reduced intermediate.
    apply_fusion(
        sdfg,
        removed_maps=1,
        strict_dataflow=strict_dataflow,
    )

    maps_after_fusion = count_nodes(state, dace.nodes.MapExit, return_nodes=True)
    assert len(maps_after_fusion) == 1

    ac_after_fusion = {dnode.data for dnode in count_nodes(state, dace.nodes.AccessNode, return_nodes=True)}
    assert len(ac_after_fusion) == 4
    assert "b" not in ac_after_fusion
    assert initial_ac.difference(["b"]).issubset(ac_after_fusion)

    compile_and_run_sdfg(sdfg, **res)
    assert all(np.allclose(ref[k], res[k]) for k in ref)


def _make_stable_label_fusion_sdfg() -> tuple[
    dace.SDFG,
    dace.nodes.MapExit,
    dace.nodes.AccessNode,
    dace.nodes.MapEntry,
    dace.nodes.MapExit,
    dace.nodes.AccessNode,
    dace.nodes.MapEntry,
]:
    sdfg = dace.SDFG(unique_name("stable_label_sdfg"))
    state = sdfg.add_state(is_start_block=True)

    for aname in "abcd":
        sdfg.add_array(
            aname,
            shape=(10, 20),
            dtype=dace.float64,
            transient=(aname in "bc"),
        )
    b = state.add_access("b")
    c = state.add_access("c")

    _, _, mx_c = state.add_mapped_tasklet(
        "comp_c",
        map_ranges={
            "__i": "0:10",
            "__j": "0:20",
        },
        inputs={"__in": dace.Memlet("a[__i, __j]")},
        code="__out = __in + 1.3",
        outputs={"__out": dace.Memlet("b[__i, __j]")},
        output_nodes={b},
        external_edges=True,
    )

    _, me_b, mx_b = state.add_mapped_tasklet(
        "comp_b",
        map_ranges={
            "__i": "0:10",
            "__j": "0:20",
        },
        inputs={"__in": dace.Memlet("b[__i, __j]")},
        code="__out = __in + 1.2",
        outputs={"__out": dace.Memlet("c[__i, __j]")},
        input_nodes={b},
        output_nodes={c},
        external_edges=True,
    )

    (
        _,
        me_a,
        _,
    ) = state.add_mapped_tasklet(
        "comp_a",
        map_ranges={
            "__i": "0:10",
            "__j": "0:20",
        },
        inputs={"__in": dace.Memlet("c[__i, __j]")},
        code="__out = __in + 1.7",
        outputs={"__out": dace.Memlet("d[__i, __j]")},
        input_nodes={c},
        external_edges=True,
    )

    sdfg.validate()

    return sdfg, mx_c, b, me_b, mx_b, c, me_a


@pytest.mark.parametrize("forward_fusion", [True, False])
def test_map_fusion_stable_label(forward_fusion: bool):
    sdfg, mx_c, b, me_b, mx_b, c, me_a = _make_stable_label_fusion_sdfg()

    initial_maps = count_nodes(sdfg, dace.nodes.MapEntry, True)
    assert len(initial_maps) == 3
    assert {"comp_c_map", "comp_b_map", "comp_a_map"} == {me.map.label for me in initial_maps}
    assert {"a", "b", "c", "d"} == sdfg.arrays.keys()

    ref, res = make_sdfg_args(sdfg)
    compile_and_run_sdfg(sdfg, **ref)

    if forward_fusion:
        apply_fusion(
            sdfg,
            removed_maps=1,
            apply_once=True,
            where={
                "first_map_exit": mx_c,
                "array": b,
                "second_map_entry": me_b,
            },
        )
        assert {"comp_b_map", "comp_a_map"} == {me.map.label for me in count_nodes(sdfg, dace.nodes.MapEntry, True)}
        assert "b" not in sdfg.arrays

        apply_fusion(
            sdfg,
            removed_maps=1,
            apply_once=True,
            where={
                "first_map_exit": mx_b,
                "array": c,
                "second_map_entry": me_a,
            },
        )
        assert "c" not in sdfg.arrays

    else:
        apply_fusion(
            sdfg,
            removed_maps=1,
            apply_once=True,
            where={
                "first_map_exit": mx_b,
                "array": c,
                "second_map_entry": me_a,
            },
        )
        assert {"comp_c_map", "comp_a_map"} == {me.map.label for me in count_nodes(sdfg, dace.nodes.MapEntry, True)}
        assert "c" not in sdfg.arrays

        apply_fusion(
            sdfg,
            removed_maps=1,
            apply_once=True,
            where={
                "first_map_exit": mx_c,
                "array": b,
                "second_map_entry": me_b,
            },
        )
        assert "b" not in sdfg.arrays

    after_maps = count_nodes(sdfg, dace.nodes.MapEntry, True)
    assert len(after_maps) == 1
    assert "comp_a_map" == after_maps[0].map.label

    compile_and_run_sdfg(sdfg, **res)
    assert all(np.allclose(ref[k], res[k]) for k in ref)


def test_map_fusion_inout_connector_intermediate_rename_consistency():
    """Pins the InOut-connector structural split that ``MapFusionVertical``
    performs when the fusion intermediate's data name matches an InOut
    connector of a NestedSDFG inside the producer map's body. Without the
    split, the rename ``inter_name -> __map_fusion_<inter_name>`` would
    produce a NestedSDFG whose InOut connector references the original
    outer data on the input edge and the renamed transient on the output
    edge -- a validation error (`Inout connector X is connected to
    different input ({'X'}) and output ({'__map_fusion_X'}) arrays`).

    Reproducer minimised from TSVC s221::

        for i in range(1, N):
            a[i] = a[i] + c[i] * d[i]    # NestedSDFG InOut on 'a' (in-place RMW)
            b[i] = b[i-1] + a[i] + d[i]  # consumer of 'a', emits a Scan + apply map

    The fix in ``MapFusionVertical.apply`` runs ``_split_inout_for_intermediate``
    before the standard rename machinery: it allocates a fresh inner array
    ``__map_fusion_split_<name>`` inside the NestedSDFG, renames every inner
    read-side AccessNode of ``<name>`` to the fresh name, adds a new input
    connector with the fresh name, and redirects the outer input edge to it.
    The NestedSDFG's ``<name>`` connector becomes output-only; the standard
    rename machinery can then rename it to ``__map_fusion_<name>`` cleanly.

    Test asserts (post-fix): fusion APPLIES, validation passes, the
    NestedSDFG's InOut overlap is empty, and the numerical outputs match
    the pre-fuse reference oracle bit-exact.
    """
    sdfg = dace.SDFG("mf_inout_repro")
    sdfg.add_array("a", [10], dace.float64, transient=False)
    sdfg.add_array("b", [10], dace.float64, transient=False)
    sdfg.add_array("c", [10], dace.float64, transient=False)

    state = sdfg.add_state("main")

    # Map 1's body: an InOut-on-`a` NestedSDFG performing `a[i] = a[i] + c[i]`.
    inner = dace.SDFG("inner")
    inner.add_array("a", [1], dace.float64, transient=False)
    inner.add_array("c", [1], dace.float64, transient=False)
    ist = inner.add_state("istate")
    a_r = ist.add_read("a")
    c_r = ist.add_read("c")
    a_w = ist.add_write("a")
    t = ist.add_tasklet("upd", {"_a", "_c"}, {"_o"}, "_o = _a + _c")
    ist.add_edge(a_r, None, t, "_a", dace.Memlet(data="a", subset="0"))
    ist.add_edge(c_r, None, t, "_c", dace.Memlet(data="c", subset="0"))
    ist.add_edge(t, "_o", a_w, None, dace.Memlet(data="a", subset="0"))

    me1, mx1 = state.add_map("m1", {"i": "0:10"})
    nsdfg = state.add_nested_sdfg(inner, inputs={"a", "c"}, outputs={"a"})  # 'a' is InOut

    a_src = state.add_read("a")
    c_src = state.add_read("c")
    a_inter = state.add_access("a")  # producer output, consumer input

    state.add_memlet_path(a_src, me1, nsdfg, dst_conn="a", memlet=dace.Memlet(data="a", subset="i"))
    state.add_memlet_path(c_src, me1, nsdfg, dst_conn="c", memlet=dace.Memlet(data="c", subset="i"))
    state.add_memlet_path(nsdfg, mx1, a_inter, src_conn="a", memlet=dace.Memlet(data="a", subset="i"))

    # Map 2: simple consumer `b[i] = a[i] + 1`.
    me2, mx2 = state.add_map("m2", {"i": "0:10"})
    t2 = state.add_tasklet("cons", {"_a"}, {"_b"}, "_b = _a + 1.0")
    b_dst = state.add_write("b")
    state.add_memlet_path(a_inter, me2, t2, dst_conn="_a", memlet=dace.Memlet(data="a", subset="i"))
    state.add_memlet_path(t2, mx2, b_dst, src_conn="_b", memlet=dace.Memlet(data="b", subset="i"))

    convert_legacy_nested_sdfgs(sdfg)
    sdfg.validate()

    # Numeric oracle: capture pre-fuse output, then optionally re-run post-fuse.
    rng = np.random.default_rng(221)
    a_in = rng.standard_normal(10)
    c_in = rng.standard_normal(10)
    ref = {"a": a_in.copy(), "b": np.zeros(10), "c": c_in.copy()}
    res = {"a": a_in.copy(), "b": np.zeros(10), "c": c_in.copy()}
    sdfg_ref = copy.deepcopy(sdfg)
    sdfg_ref(**ref)

    # Apply MapFusionVertical (the actual production pass) and ensure validation holds.
    from dace.transformation.passes.pattern_matching import PatternMatchAndApplyRepeated

    res_apply = PatternMatchAndApplyRepeated([MapFusionVertical()]).apply_pass(sdfg, {})
    sdfg.validate()

    # The structural split must let the fusion APPLY (refusal was the pre-fix
    # behavior; pinning the split here prevents a future regression that
    # reintroduces a refusal-only path on this shape).
    assert res_apply is not None and "MapFusionVertical" in res_apply, (
        "MapFusionVertical must apply on the InOut shape via the structural split, "
        f"not refuse; got result={res_apply!r}."
    )

    # After the split + fusion the NestedSDFG's InOut overlap must be empty
    # (the connector that was InOut is now output-only).
    nsdfgs = [n for st in sdfg.states() for n in st.nodes() if isinstance(n, nodes.NestedSDFG)]
    assert nsdfgs, "expected at least one NestedSDFG to survive the fusion"
    for n in nsdfgs:
        inout = set(n.in_connectors) & set(n.out_connectors)
        assert not inout, f"NestedSDFG {n.label} still has InOut overlap after split: {sorted(inout)}"

    # Numerically, the fused SDFG produces the same outputs as the pre-fuse oracle.
    sdfg(**res)
    assert np.allclose(ref["a"], res["a"]), "a-array semantics broken by fusion (InOut split desync)"
    assert np.allclose(ref["b"], res["b"]), "b-array semantics broken by fusion"


def _make_ordering_edge_beside_intermediate_sdfg(shared: bool) -> SDFG:
    """`a -> map1 -> t -> map2 -> b`, plus the redundant ordering edge `t -> map2entry`.

    That extra empty Memlet is what `StateFusionExtended` leaves behind next to the RAW edge.
    With `shared` the intermediate is non-transient, so the AccessNode survives the fusion.
    """
    sdfg = SDFG(unique_name("ordering_edge_beside_intermediate"))
    for name in ("a", "b"):
        sdfg.add_array(name, shape=(10,), dtype=dace.float64, transient=False)
    sdfg.add_array("t", shape=(10,), dtype=dace.float64, transient=not shared)
    state = sdfg.add_state(is_start_block=True)

    t = state.add_access("t")
    state.add_mapped_tasklet(
        "produce",
        map_ranges={"__i": "0:10"},
        inputs={"__in": dace.Memlet("a[__i]")},
        code="__out = __in + 10.0",
        outputs={"__out": dace.Memlet("t[__i]")},
        output_nodes={t},
        external_edges=True,
    )
    _, second_entry, _ = state.add_mapped_tasklet(
        "consume",
        map_ranges={"__i": "0:10"},
        inputs={"__in": dace.Memlet("t[__i]")},
        code="__out = __in * 2.0",
        outputs={"__out": dace.Memlet("b[__i]")},
        input_nodes={t},
        external_edges=True,
    )
    state.add_nedge(t, second_entry, dace.Memlet())
    sdfg.validate()
    return sdfg


@pytest.mark.parametrize("shared", [False, True])
def test_fusion_with_an_ordering_edge_beside_the_intermediate(shared: bool):
    """An ordering edge next to the data edge must not block fusion, nor survive it as a self loop.

    The empty Memlet has no `dst_conn`, so `partition_first_outputs` raised `AttributeError` on
    `dst_conn.startswith("IN_")`; the matcher swallowed that as "cannot apply" and the pair silently
    never fused. `handle_intermediate_set` tripped the same assumption once matching got past it.
    """
    sdfg = _make_ordering_edge_beside_intermediate_sdfg(shared)
    a = np.random.rand(10)
    ref = (a + 10.0) * 2.0

    apply_fusion(sdfg, removed_maps=1)

    state = sdfg.start_block
    fused_entry = count_nodes(state, nodes.MapEntry, return_nodes=True)
    assert len(fused_entry) == 1
    assert not [e for e in state.in_edges(fused_entry[0]) if e.data.is_empty()], "ordering edge became a self loop"

    res = {"a": a.copy(), "b": np.zeros(10)}
    if shared:
        res["t"] = np.zeros(10)
    sdfg(**res)
    assert np.allclose(res["b"], ref), "fusing across the ordering edge changed the result"


def test_intermediate_reaching_the_second_map_only_by_an_ordering_edge(capsys):
    """An intermediate that reaches the second Map only through an ordering edge must be refused.

    Skipping the empty edge leaves ``found_second_map`` False and ``has_found_a_consumer`` unbound,
    so the invariant assert fired from inside ``can_be_applied``. The matcher swallows that as a
    warning, but under ``python -O`` both asserts vanish and the intermediate would be rewired
    without the producer-covers-consumer check ever having run.
    """
    sdfg = SDFG(unique_name("ordering_edge_only_intermediate"))
    for name in ("a", "b"):
        sdfg.add_array(name, shape=(10,), dtype=dace.float64, transient=False)
    sdfg.add_array("t", shape=(10,), dtype=dace.float64, transient=True)
    state = sdfg.add_state(is_start_block=True)

    t = state.add_access("t")
    state.add_mapped_tasklet(
        "produce",
        map_ranges={"__i": "0:10"},
        inputs={"__in": dace.Memlet("a[__i]")},
        code="__out = __in + 10.0",
        outputs={"__out": dace.Memlet("t[__i]")},
        output_nodes={t},
        external_edges=True,
    )
    _, second_entry, _ = state.add_mapped_tasklet(
        "consume",
        map_ranges={"__i": "0:10"},
        inputs={"__in": dace.Memlet("a[__i]")},
        code="__out = __in * 2.0",
        outputs={"__out": dace.Memlet("b[__i]")},
        external_edges=True,
    )
    # `t` never feeds the second Map with data -- only this ordering edge reaches it.
    state.add_nedge(t, second_entry, dace.Memlet())
    sdfg.validate()

    sdfg.apply_transformations_repeated(MapFusionVertical, validate_all=True)

    # `PatternMatchAndApply` reports a raising `can_be_applied` by printing, then carries on.
    reported = [line for line in capsys.readouterr().out.splitlines() if "triggered a" in line]
    assert not reported, f"can_be_applied raised instead of refusing: {reported}"


def test_ordering_edge_beside_an_inout_read():
    """An ordering edge beside a read of an in/out array must not stop the read/write analysis.

    `a` is read by the first Map and written by the second, so it is an in/out of the fused Map and
    `has_read_write_dependency()` calls `find_subsets()` on it. `find_subsets()` walked EVERY edge
    between the AccessNode and the MapEntry, including the empty ordering Memlet, and sliced its
    `dst_conn` -- which an ordering edge does not have -- raising
    `TypeError: 'NoneType' object is not subscriptable` from inside `can_be_applied`. The matcher
    swallowed that as "cannot apply", so the pair silently never fused.
    """
    sdfg = SDFG(unique_name("ordering_edge_beside_inout_read"))
    sdfg.add_array("a", shape=(10,), dtype=dace.float64, transient=False)
    sdfg.add_array("t", shape=(10,), dtype=dace.float64, transient=True)
    state = sdfg.add_state(is_start_block=True)

    a_read = state.add_access("a")
    t = state.add_access("t")
    a_write = state.add_access("a")
    _, first_entry, _ = state.add_mapped_tasklet(
        "produce",
        map_ranges={"__i": "0:10"},
        inputs={"__in": dace.Memlet("a[__i]")},
        code="__out = __in + 10.0",
        outputs={"__out": dace.Memlet("t[__i]")},
        input_nodes={a_read},
        output_nodes={t},
        external_edges=True,
    )
    state.add_mapped_tasklet(
        "consume",
        map_ranges={"__i": "0:10"},
        inputs={"__in": dace.Memlet("t[__i]")},
        code="__out = __in * 2.0",
        outputs={"__out": dace.Memlet("a[__i]")},
        input_nodes={t},
        output_nodes={a_write},
        external_edges=True,
    )
    # The extra empty Memlet `StateFusionExtended` leaves beside the real read of `a`.
    state.add_nedge(a_read, first_entry, dace.Memlet())
    sdfg.validate()

    a = np.random.rand(10)
    ref = (a + 10.0) * 2.0

    # `apply_fusion` runs with `optimizer.match_exception` on, so a raising `can_be_applied` fails.
    apply_fusion(sdfg, removed_maps=1)

    res = {"a": a.copy()}
    sdfg(**res)
    assert np.allclose(res["a"], ref), "fusing beside the ordering edge changed the result"


def _make_partially_written_shared_intermediate_sdfg() -> dace.SDFG:
    """Builds the mark/search pattern of CloudSC's selection sort.

    The mark Map contains a NestedSDFG that writes a single element
    `A[i - 1, idx[i - 1] - 1]` per iteration, but its connector Memlet claims the
    whole array (a frontend's conservative widening for a data dependent index).
    The search Map contains a NestedSDFG that reads full rows of `A`, again with a
    whole array connector Memlet. `A` is non transient, i.e. shared data, and
    Fortran layout, matching the original bug.
    """
    N = dace.symbol("N")

    # The inner mark SDFG: writes one element, the connector claims the full array.
    inner_mark = dace.SDFG(unique_name("mark_inner"))
    inner_mark.add_symbol("i", dace.int32)
    inner_mark.add_symbol("N", dace.int32)
    inner_mark.add_array("A", (N, 5), dace.bool_, strides=(1, N))
    inner_mark.add_scalar("idx_at", dace.int32, transient=False)
    istate = inner_mark.add_state()
    ia = istate.add_access("A")
    iidx = istate.add_access("idx_at")
    t = istate.add_tasklet("mark", {"_in_idx": dace.int32}, {"_out": dace.bool_}, "_out = 0")
    istate.add_edge(iidx, None, t, "_in_idx", dace.Memlet("idx_at[0]"))
    istate.add_edge(t, "_out", ia, None, dace.Memlet("A[i - 1, idx_at - 1]"))

    # The inner search SDFG: reads one row, the connector claims the full array.
    inner_search = dace.SDFG(unique_name("search_inner"))
    inner_search.add_symbol("j", dace.int32)
    inner_search.add_symbol("N", dace.int32)
    inner_search.add_array("A", (N, 5), dace.bool_, strides=(1, N))
    inner_search.add_array("B", (N,), dace.int32)
    istate2 = inner_search.add_state()
    ia2 = istate2.add_access("A")
    ib2 = istate2.add_access("B")
    t2i = istate2.add_tasklet(
        "search", {"_a": dace.pointer(dace.bool_)}, {"_b": dace.int32}, "_b = _a[0] + _a[1] + _a[2] + _a[3] + _a[4]"
    )
    istate2.add_edge(ia2, None, t2i, "_a", dace.Memlet("A[j - 1, 0:5]"))
    istate2.add_edge(t2i, "_b", ib2, None, dace.Memlet("B[j - 1]"))

    sdfg = dace.SDFG(unique_name("partial_write_shared_intermediate"))
    sdfg.add_array("A", (N, 5), dace.bool_, strides=(1, N))
    sdfg.add_array("idx", (N,), dace.int32)
    sdfg.add_array("B", (N,), dace.int32)

    # `A[:, :] = True`
    s0 = sdfg.add_state("init")
    a0 = s0.add_access("A")
    me0, mx0 = s0.add_map("init_map", {"ii": "0:N", "jj": "0:5"})
    t0 = s0.add_tasklet("one", {}, {"_o": dace.bool_}, "_o = 1")
    s0.add_edge(me0, None, t0, None, dace.Memlet())
    s0.add_edge(t0, "_o", mx0, "IN_1", dace.Memlet("A[ii, jj]"))
    s0.add_edge(mx0, "OUT_1", a0, None, dace.Memlet("A[0:N, 0:5]"))
    mx0.add_in_connector("IN_1")
    mx0.add_out_connector("OUT_1")

    s1 = sdfg.add_state("main")
    a1 = s1.add_access("A")
    idx1 = s1.add_access("idx")
    b1 = s1.add_access("B")

    me1, mx1 = s1.add_map("mark_map", {"i": "1:N + 1"})
    me1.add_in_connector("IN_1")
    me1.add_out_connector("OUT_1")
    mx1.add_in_connector("IN_1")
    mx1.add_out_connector("OUT_1")
    nsdfg = s1.add_nested_sdfg(
        inner_mark, {"idx_at": dace.int32}, {"A": dace.bool_}, symbol_mapping={"i": "i", "N": "N"}
    )
    # Pinned: `generate_code` inlines host nested SDFGs, and inlining this one drops the `idx_at`
    # descriptor while leaving `idx_at` in the `A[i - 1, idx_at - 1]` subset, so the SDFG still
    # validates but `arglist()` raises `KeyError: 'idx_at'` (a separate InlineSDFG bug). Pinning also
    # keeps the shape this test is about -- a NestedSDFG producer -- intact through compilation.
    nsdfg.no_inline = True
    s1.add_edge(idx1, None, me1, "IN_1", dace.Memlet("idx[0:N]"))
    # The index is staged in a scalar of the connector's own descriptor: `idx_at` is used as a value in a subset.
    sdfg.add_scalar("idx_at", dace.int32, transient=True)
    idx_at = s1.add_access("idx_at")
    s1.add_edge(me1, "OUT_1", idx_at, None, dace.Memlet("idx[i - 1]"))
    s1.add_edge(idx_at, None, nsdfg, "idx_at", dace.Memlet("idx_at[0]"))
    s1.add_edge(nsdfg, "A", mx1, "IN_1", dace.Memlet("A[0:N, 0:5]"))
    s1.add_edge(mx1, "OUT_1", a1, None, dace.Memlet("A[0:N, 0:5]"))

    me2, mx2 = s1.add_map("search_map", {"j": "1:N + 1"})
    me2.add_in_connector("IN_2")
    me2.add_out_connector("OUT_2")
    mx2.add_in_connector("IN_1")
    mx2.add_out_connector("OUT_1")
    nsdfg2 = s1.add_nested_sdfg(inner_search, {"A": dace.bool_}, {"B": dace.int32}, symbol_mapping={"j": "j", "N": "N"})
    nsdfg2.no_inline = True
    s1.add_edge(a1, None, me2, "IN_2", dace.Memlet("A[0:N, 0:5]"))
    s1.add_edge(me2, "OUT_2", nsdfg2, "A", dace.Memlet("A[0:N, 0:5]"))
    s1.add_edge(nsdfg2, "B", mx2, "IN_1", dace.Memlet("B[0:N]"))
    s1.add_edge(mx2, "OUT_1", b1, None, dace.Memlet("B[0:N]"))

    sdfg.add_edge(s0, s1, dace.InterstateEdge())
    convert_legacy_nested_sdfgs(sdfg)
    sdfg.validate()
    return sdfg


def test_map_fusion_partial_write_of_shared_intermediate_not_fused():
    """A NestedSDFG producer that only partially writes its shared intermediate must
    not be fused.

    The connector Memlets of both Maps claim the whole array, so the claim based
    coverage test sees a pointwise producer/consumer pair. But the mark NestedSDFG
    writes a single element per iteration, so the privatized per-iteration buffer
    is mostly undefined; the search Map then reads garbage and the shared mode
    write back copies it over the whole shared array (the CloudSC `llindex1`/
    `iorder` segfault). The fusion must be refused; without the guard this test
    fails on the numerics comparison (or crashes).
    """
    sdfg = _make_partially_written_shared_intermediate_sdfg()

    n = 8
    idx = np.array([5, 4, 3, 2, 1, 5, 4, 3], dtype=np.int32)
    A_ref = np.zeros((n, 5), dtype=np.bool_, order="F")
    B_ref = np.full(n, -1, dtype=np.int32)
    compile_and_run_sdfg(sdfg, A=A_ref, idx=idx, B=B_ref, N=n)
    assert np.all(B_ref == 4), "reference broken"

    maps_before = count_nodes(sdfg, nodes.MapEntry)
    with dace.config.temporary_config():
        dace.Config.set("optimizer", "match_exception", value=True)
        applied = sdfg.apply_transformations_repeated(MapFusionVertical(strict_dataflow=True))
    assert applied == 0, "partial write of a shared intermediate must not be fused"
    assert count_nodes(sdfg, nodes.MapEntry) == maps_before

    A_res = np.zeros((n, 5), dtype=np.bool_, order="F")
    B_res = np.full(n, -1, dtype=np.int32)
    compile_and_run_sdfg(sdfg, A=A_res, idx=idx, B=B_res, N=n)
    assert np.array_equal(A_ref, A_res)
    assert np.array_equal(B_ref, B_res)


def _make_nsdfg_producer_shared_intermediate_sdfg(inner_mark: SDFG) -> SDFG:
    """The mark/search skeleton around a NestedSDFG producer of a shared intermediate.

    `A` is the non transient, i.e. shared, intermediate. The mark Map runs `inner_mark`,
    whose `A` connector Memlet claims the *whole* array -- a frontend's conservative
    widening -- and the search Map reads full rows of `A` behind an equally wide claim.
    Only the body of `inner_mark` differs between the callers, and each body defines less
    of `A` than the claim promises, so fusing (which privatizes `A` into a per iteration
    buffer and copies the whole buffer back) would publish undefined data.

    Both Maps are sequential so that the deliberately racy inner writes have one defined
    outcome to compare against.
    """
    N = dace.symbol("N")

    inner_search = SDFG(unique_name("search_inner"))
    inner_search.add_symbol("j", dace.int32)
    inner_search.add_symbol("N", dace.int32)
    inner_search.add_array("A", (N, 5), dace.float64)
    inner_search.add_array("B", (N,), dace.float64)
    search_state = inner_search.add_state(is_start_block=True)
    search_a = search_state.add_access("A")
    search_b = search_state.add_access("B")
    search_tasklet = search_state.add_tasklet(
        "search", {"_a": dace.pointer(dace.float64)}, {"_b": dace.float64}, "_b = _a[0] + _a[1] + _a[2] + _a[3] + _a[4]"
    )
    search_state.add_edge(search_a, None, search_tasklet, "_a", dace.Memlet("A[j - 1, 0:5]"))
    search_state.add_edge(search_tasklet, "_b", search_b, None, dace.Memlet("B[j - 1]"))

    sdfg = SDFG(unique_name("nsdfg_producer_shared_intermediate"))
    sdfg.add_array("A", (N, 5), dace.float64)
    sdfg.add_array("idx", (N,), dace.int32)
    sdfg.add_array("B", (N,), dace.float64)

    # `A[:, :] = 1.0`, so that the unwritten part of `A` is a known value.
    init_state = sdfg.add_state("init", is_start_block=True)
    init_a = init_state.add_access("A")
    init_state.add_mapped_tasklet(
        "init_map",
        map_ranges={"ii": "0:N", "jj": "0:5"},
        inputs={},
        code="_o = 1.0",
        outputs={"_o": dace.Memlet("A[ii, jj]")},
        output_nodes={"A": init_a},
        external_edges=True,
    )

    state = sdfg.add_state("main")
    a_node = state.add_access("A")
    idx_node = state.add_access("idx")
    b_node = state.add_access("B")

    mark_entry, mark_exit = state.add_map("mark_map", {"i": "1:N + 1"}, schedule=dace.ScheduleType.Sequential)
    mark_entry.add_in_connector("IN_1")
    mark_entry.add_out_connector("OUT_1")
    mark_exit.add_in_connector("IN_1")
    mark_exit.add_out_connector("OUT_1")
    mark_nsdfg = state.add_nested_sdfg(
        inner_mark, {"idx_at": dace.int32}, {"A": dace.float64}, symbol_mapping={"i": "i", "N": "N"}
    )
    # Pinned for the same reason as in `_make_partially_written_shared_intermediate_sdfg()`:
    #  `generate_code` inlines host nested SDFGs, which would dissolve the very shape -- a
    #  NestedSDFG producer -- that these tests are about.
    mark_nsdfg.no_inline = True
    state.add_edge(idx_node, None, mark_entry, "IN_1", dace.Memlet("idx[0:N]"))
    state.add_edge(mark_entry, "OUT_1", mark_nsdfg, "idx_at", dace.Memlet("idx[i - 1]"))
    state.add_edge(mark_nsdfg, "A", mark_exit, "IN_1", dace.Memlet("A[0:N, 0:5]"))
    state.add_edge(mark_exit, "OUT_1", a_node, None, dace.Memlet("A[0:N, 0:5]"))

    search_entry, search_exit = state.add_map("search_map", {"j": "1:N + 1"}, schedule=dace.ScheduleType.Sequential)
    search_entry.add_in_connector("IN_1")
    search_entry.add_out_connector("OUT_1")
    search_exit.add_in_connector("IN_1")
    search_exit.add_out_connector("OUT_1")
    search_nsdfg = state.add_nested_sdfg(
        inner_search, {"A": dace.float64}, {"B": dace.float64}, symbol_mapping={"j": "j", "N": "N"}
    )
    search_nsdfg.no_inline = True
    state.add_edge(a_node, None, search_entry, "IN_1", dace.Memlet("A[0:N, 0:5]"))
    state.add_edge(search_entry, "OUT_1", search_nsdfg, "A", dace.Memlet("A[0:N, 0:5]"))
    state.add_edge(search_nsdfg, "B", search_exit, "IN_1", dace.Memlet("B[0:N]"))
    state.add_edge(search_exit, "OUT_1", b_node, None, dace.Memlet("B[0:N]"))

    sdfg.add_edge(init_state, state, dace.InterstateEdge())
    convert_legacy_nested_sdfgs(sdfg)
    sdfg.validate()
    return sdfg


def _assert_nsdfg_producer_fusion_is_refused(sdfg: SDFG, expected_a: np.ndarray, expected_b: np.ndarray) -> None:
    """Run `sdfg`, refuse to fuse it and run it again, expecting the same numbers."""
    n = expected_b.shape[0]
    idx = np.arange(1, n + 1, dtype=np.int32)

    a_ref = np.zeros((n, 5), dtype=np.float64)
    b_ref = np.full(n, -1.0, dtype=np.float64)
    compile_and_run_sdfg(sdfg, A=a_ref, idx=idx, B=b_ref, N=n)
    assert np.allclose(a_ref, expected_a), "reference broken"
    assert np.allclose(b_ref, expected_b), "reference broken"

    maps_before = count_nodes(sdfg, nodes.MapEntry)
    with dace.config.temporary_config():
        dace.Config.set("optimizer", "match_exception", value=True)
        applied = sdfg.apply_transformations_repeated(MapFusionVertical(strict_dataflow=True))
    assert applied == 0, "an undecidable inner write must not be accepted as full coverage"
    assert count_nodes(sdfg, nodes.MapEntry) == maps_before

    a_res = np.zeros((n, 5), dtype=np.float64)
    b_res = np.full(n, -1.0, dtype=np.float64)
    compile_and_run_sdfg(sdfg, A=a_res, idx=idx, B=b_res, N=n)
    assert np.allclose(a_ref, a_res)
    assert np.allclose(b_ref, b_res)


def test_fusion_refuses_rank_mismatched_inner_write():
    """An inner write of a different rank than the intermediate must not count as coverage.

    The inner `A` is a Scalar, which `_can_nsdfg_be_handled_for_intermediate()` waves
    through unconditionally, so a rank-1 inner write reaches the coverage guard against a
    rank-2 intermediate. `Subset.covers()` RETURNS a truthy `ValueError` instance on a
    dimensionality mismatch instead of raising, so the guard used to read that error as
    "covered" and accepted a nest that defines a single element of `A[0:N, 0:5]`.
    """
    inner_mark = SDFG(unique_name("mark_inner_scalar"))
    inner_mark.add_symbol("i", dace.int32)
    inner_mark.add_symbol("N", dace.int32)
    inner_mark.add_scalar("A", dace.float64, transient=False)
    inner_mark.add_scalar("idx_at", dace.int32, transient=False)
    mark_state = inner_mark.add_state(is_start_block=True)
    mark_idx = mark_state.add_access("idx_at")
    mark_a = mark_state.add_access("A")
    mark_tasklet = mark_state.add_tasklet("mark", {"_in": dace.int32}, {"_out": dace.float64}, "_out = _in")
    mark_state.add_edge(mark_idx, None, mark_tasklet, "_in", dace.Memlet("idx_at[0]"))
    mark_state.add_edge(mark_tasklet, "_out", mark_a, None, dace.Memlet("A[0]"))

    n = 8
    # Only `A[0, 0]` is ever written, by the last iteration of the sequential Map.
    expected_a = np.ones((n, 5), dtype=np.float64)
    expected_a[0, 0] = n
    _assert_nsdfg_producer_fusion_is_refused(
        _make_nsdfg_producer_shared_intermediate_sdfg(inner_mark),
        expected_a,
        expected_a.sum(axis=1),
    )


def test_fusion_refuses_conditionally_written_shared_intermediate():
    """A covering write behind a branch does not define the intermediate on every execution.

    The guard used to union the writes of *all* states of the nest, which
    `SDFG.states()` also collects out of `ConditionalBlock` branches and `LoopRegion`
    bodies, and to accept the first covering one. Here the only covering write sits in a
    branch that is not taken for `i <= 2`, so on those iterations the privatized buffer
    stays undefined and the write back would publish it.
    """
    N = dace.symbol("N")
    inner_mark = SDFG(unique_name("mark_inner_conditional"))
    inner_mark.add_symbol("i", dace.int32)
    inner_mark.add_symbol("N", dace.int32)
    inner_mark.add_array("A", (N, 5), dace.float64)
    inner_mark.add_scalar("idx_at", dace.int32, transient=False)
    conditional = dace.sdfg.state.ConditionalBlock("maybe")
    inner_mark.add_node(conditional, is_start_block=True)
    branch = dace.sdfg.state.ControlFlowRegion("branch_body", sdfg=inner_mark)
    conditional.add_branch(dace.sdfg.state.CodeBlock("i > 2"), branch)
    mark_state = branch.add_state("write_all", is_start_block=True)
    mark_idx = mark_state.add_access("idx_at")
    mark_a = mark_state.add_access("A")
    mark_state.add_mapped_tasklet(
        "write_all",
        map_ranges={"ii": "0:N", "jj": "0:5"},
        inputs={"_in": dace.Memlet("idx_at[0]")},
        code="_out = _in",
        outputs={"_out": dace.Memlet("A[ii, jj]")},
        input_nodes={"idx_at": mark_idx},
        output_nodes={"A": mark_a},
        external_edges=True,
    )

    n = 8
    # The last iteration of the sequential Map takes the branch and overwrites everything.
    expected_a = np.full((n, 5), float(n), dtype=np.float64)
    _assert_nsdfg_producer_fusion_is_refused(
        _make_nsdfg_producer_shared_intermediate_sdfg(inner_mark),
        expected_a,
        expected_a.sum(axis=1),
    )


def test_fusion_refuses_inner_write_without_a_destination_subset():
    """A missing destination subset is not a statement that the whole container is written.

    The copy `tmp -> A` names `tmp`, so it has no `other_subset` and reports `dst_subset`
    as `None`. That does not mean "all of `A`": the transferred shape comes from
    `Memlet.subset` and the missing side only fixes the base at index zero, so a single
    row of `A` is written. The guard used to read the `None` as a whole array write.
    """
    N = dace.symbol("N")
    inner_mark = SDFG(unique_name("mark_inner_no_dst_subset"))
    inner_mark.add_symbol("i", dace.int32)
    inner_mark.add_symbol("N", dace.int32)
    inner_mark.add_array("A", (N, 5), dace.float64)
    inner_mark.add_scalar("idx_at", dace.int32, transient=False)
    inner_mark.add_array("tmp", (N, 5), dace.float64, transient=True)
    mark_state = inner_mark.add_state(is_start_block=True)
    mark_idx = mark_state.add_access("idx_at")
    mark_tmp = mark_state.add_access("tmp")
    mark_a = mark_state.add_access("A")
    mark_state.add_mapped_tasklet(
        "fill_row",
        map_ranges={"k": "0:5"},
        inputs={"_in": dace.Memlet("idx_at[0]")},
        code="_out = _in",
        outputs={"_out": dace.Memlet("tmp[0, k]")},
        input_nodes={"idx_at": mark_idx},
        output_nodes={"tmp": mark_tmp},
        external_edges=True,
    )
    mark_state.add_edge(mark_tmp, None, mark_a, None, dace.Memlet(data="tmp", subset="0, 0:5"))
    assert mark_state.edges_between(mark_tmp, mark_a)[0].data.dst_subset is None, "test premise broken"

    n = 8
    # Only row 0 is written, by the last iteration of the sequential Map.
    expected_a = np.ones((n, 5), dtype=np.float64)
    expected_a[0, :] = n
    _assert_nsdfg_producer_fusion_is_refused(
        _make_nsdfg_producer_shared_intermediate_sdfg(inner_mark),
        expected_a,
        expected_a.sum(axis=1),
    )


def _make_empty_memlet_ordering_sdfg(ordering_only: bool, both: bool) -> SDFG:
    """Two fusable Maps with an empty Memlet into the first MapEntry.

    `tmp` is read AND written by the first Map and is the intermediate, which is what
    routes `has_read_write_dependency()` into `find_subsets()`.

    :param ordering_only: order a node that has no data edge at all against the Map,
        instead of putting the ordering edge on the intermediate's read node.
    :param both: use both ordering edges at once. `relocate_nodes()` deduplicates the
        empty Memlets of `all_edges()` by the `(src, dst)` pair; keying on `dst` alone --
        which for an INCOMING edge is the scope node itself -- would drop the second
        ordering edge whatever its source, isolating a node whose only edge it was.
    """
    sdfg = SDFG(unique_name("empty_memlet_ordering"))
    state = sdfg.add_state("state", is_start_block=True)

    for name in ("A", "B"):
        sdfg.add_array(name, shape=(20,), dtype=dace.float64, transient=False)
    sdfg.add_array("tmp", shape=(20,), dtype=dace.float64, transient=True)

    a_node, b_node = (state.add_access(name) for name in ("A", "B"))
    tmp_read, tmp_inter = (state.add_access("tmp") for _ in range(2))
    # The first Map reads `tmp` before it writes it, so pin the initial value instead of
    #  leaving the read undefined.
    tmp_read.setzero = True
    tmp_inter.setzero = True

    _, first_entry, _ = state.add_mapped_tasklet(
        "first",
        map_ranges={"__i": "0:20"},
        inputs={"__a": dace.Memlet("A[__i]"), "__t": dace.Memlet("tmp[__i]")},
        code="__out = __a + __t",
        outputs={"__out": dace.Memlet("tmp[__i]")},
        input_nodes={"A": a_node, "tmp": tmp_read},
        output_nodes={"tmp": tmp_inter},
        external_edges=True,
    )
    state.add_mapped_tasklet(
        "second",
        map_ranges={"__i": "0:20"},
        inputs={"__t": dace.Memlet("tmp[__i]")},
        code="__out = __t * 2.0",
        outputs={"__out": dace.Memlet("B[__i]")},
        input_nodes={"tmp": tmp_inter},
        output_nodes={"B": b_node},
        external_edges=True,
    )

    if ordering_only or both:
        sdfg.add_array("C", shape=(20,), dtype=dace.float64, transient=False)
        state.add_nedge(state.add_access("C"), first_entry, dace.Memlet())
    if not ordering_only or both:
        # The same node carries both a data edge and an ordering edge.
        state.add_nedge(tmp_read, first_entry, dace.Memlet())

    sdfg.validate()
    return sdfg


@pytest.mark.parametrize(("ordering_only", "both"), [(False, False), (True, False), (False, True)])
def test_fusion_empty_memlet_ordering(ordering_only: bool, both: bool):
    """An empty Memlet into the MapEntry must not stop the two Maps from fusing.

    With `both` the MapEntry has two ordering edges from two different sources, which is
    what pins the `(src, dst)` keyed deduplication in `relocate_nodes()`: keyed on `dst`
    alone the `C` edge is dropped and `C` becomes an isolated node, which `validate_all`
    then rejects.
    """
    sdfg = _make_empty_memlet_ordering_sdfg(ordering_only, both)

    # `apply_fusion()` validates after every application, so a dropped ordering edge shows
    #  up as the isolated `C` node it leaves behind.
    apply_fusion(sdfg, removed_maps=1)

    state = sdfg.start_block
    expected_orderings = 2 if both else 1
    fused_entry = count_nodes(state, nodes.MapEntry, return_nodes=True)
    assert len(fused_entry) == 1
    orderings = [e for e in state.in_edges(fused_entry[0]) if e.data.is_empty()]
    assert len(orderings) == expected_orderings, "an ordering edge was deduplicated away"
    assert len({(e.src, e.dst) for e in orderings}) == expected_orderings

    a = np.random.rand(20)
    res = {"A": a.copy(), "B": np.zeros(20)}
    if ordering_only or both:
        res["C"] = np.zeros(20)
    compile_and_run_sdfg(sdfg, **res)
    assert np.allclose(res["B"], a * 2.0), "fusing across the ordering edges changed the result"


def _make_ordering_into_intermediate_sdfg() -> SDFG:
    """cg's shape: an ordering edge reaches the second Map only THROUGH the intermediate.

    ``fill`` writes ``B``, an empty Memlet puts it before the intermediate ``tmp``, the first
    Map writes ``tmp`` and the second reads ``tmp`` to write ``B`` again. Nothing else keeps
    the fill before that second write: the whole constraint is the path
    ``B_filled -> tmp -> second_entry``, which fusion turns around by making ``tmp`` an output.
    """
    sdfg = SDFG(unique_name("ordering_into_intermediate"))
    state = sdfg.add_state("state", is_start_block=True)

    for name in ("A", "B"):
        sdfg.add_array(name, shape=(20,), dtype=dace.float64, transient=False)
    sdfg.add_array("tmp", shape=(20,), dtype=dace.float64, transient=True)

    a_node, b_filled, b_out = state.add_access("A"), state.add_access("B"), state.add_access("B")
    tmp_inter = state.add_access("tmp")

    state.add_mapped_tasklet(
        "fill",
        map_ranges={"__i": "0:20"},
        inputs={},
        code="__out = 0.0",
        outputs={"__out": dace.Memlet("B[__i]")},
        output_nodes={"B": b_filled},
        external_edges=True,
    )
    state.add_mapped_tasklet(
        "first",
        map_ranges={"__i": "0:20"},
        inputs={"__a": dace.Memlet("A[__i]")},
        code="__out = __a + 1.0",
        outputs={"__out": dace.Memlet("tmp[__i]")},
        input_nodes={"A": a_node},
        output_nodes={"tmp": tmp_inter},
        external_edges=True,
    )
    state.add_mapped_tasklet(
        "second",
        map_ranges={"__i": "0:20"},
        inputs={"__t": dace.Memlet("tmp[__i]")},
        code="__out = __t * 2.0",
        outputs={"__out": dace.Memlet("B[__i]")},
        input_nodes={"tmp": tmp_inter},
        output_nodes={"B": b_out},
        external_edges=True,
    )

    state.add_nedge(b_filled, tmp_inter, dace.Memlet())
    sdfg.validate()
    return sdfg


def test_fusion_keeps_ordering_that_ran_through_the_intermediate():
    """Fusing must not silently drop the happens-before an intermediate carried.

    The edge itself survives the rewrite, so counting edges proves nothing -- what breaks is
    its REACH: once ``tmp`` is an output of the fused Map, ``B_filled -> tmp`` no longer puts
    the fill before the Map that writes ``B``. That is a scheduling hazard, not a value the
    reference disagrees with, so the assertion is reachability rather than numerics (cg's
    zero-fill of ``p`` floated past its writer and only surfaced as a NaN 100 iterations on).
    """
    sdfg = _make_ordering_into_intermediate_sdfg()
    state = sdfg.start_block
    b_filled = next(
        n
        for n in state.data_nodes()
        if n.data == "B" and state.in_degree(n) > 0 and any(e.data.is_empty() for e in state.out_edges(n))
    )

    apply_fusion(sdfg, removed_maps=1)

    entries = count_nodes(state, nodes.MapEntry, return_nodes=True)
    assert len(entries) == 2, "expected the fill Map and the fused Map"
    fused_entry = next(e for e in entries if not e.map.label.startswith("fill"))
    assert is_node_reachable_from(state, b_filled, fused_entry), (
        "the fill is no longer ordered before the Map that overwrites B"
    )

    a = np.random.rand(20)
    res = {"A": a.copy(), "B": np.zeros(20)}
    compile_and_run_sdfg(sdfg, **res)
    assert np.allclose(res["B"], (a + 1.0) * 2.0), "fusing changed the result"


def test_map_fusion_refuses_a_nested_producer_updating_the_whole_intermediate_in_place():
    """The first Map's nested SDFG adds 1 to all of ``x`` in every iteration, through an in and out connector
    claiming the whole array. The second Map's iteration ``i`` must read ``x`` after the last update, so the Maps
    are not fused."""
    n = 8
    inc_all = dace.SDFG("inc_all")
    inc_all.add_array("x", [n], dace.float64)
    inner = inc_all.add_state()
    ime, imx = inner.add_map("inc", {"j": f"0:{n}"})
    inc = inner.add_tasklet("inc", {"a"}, {"b"}, "b = a + 1")
    inner.add_memlet_path(inner.add_read("x"), ime, inc, dst_conn="a", memlet=dace.Memlet("x[j]"))
    inner.add_memlet_path(inc, imx, inner.add_write("x"), src_conn="b", memlet=dace.Memlet("x[j]"))

    double = dace.SDFG("double")
    double.add_symbol("i", dace.int64)
    double.add_array("x", [n], dace.float64)
    double.add_array("Y", [n], dace.float64)
    dstate = double.add_state()
    dbl = dstate.add_tasklet("dbl", {"a"}, {"b"}, "b = 2 * a")
    dstate.add_edge(dstate.add_read("x"), None, dbl, "a", dace.Memlet("x[i]"))
    dstate.add_edge(dbl, "b", dstate.add_write("Y"), None, dace.Memlet("Y[i]"))

    sdfg = dace.SDFG("map_fusion_whole_in_place_producer")
    sdfg.add_array("X", [n], dace.float64)
    sdfg.add_array("Y", [n], dace.float64)
    sdfg.add_array("x", [n], dace.float64, transient=True)
    state = sdfg.add_state()
    x0, x1 = state.add_access("x"), state.add_access("x")
    state.add_nedge(state.add_read("X"), x0, dace.Memlet(f"X[0:{n}]"))
    me0, mx0 = state.add_map("m0", {"i": f"0:{n}"}, schedule=dace.ScheduleType.Sequential)
    n0 = state.add_nested_sdfg(inc_all, {"x"}, {"x"}, symbol_mapping={})
    state.add_memlet_path(x0, me0, n0, dst_conn="x", memlet=dace.Memlet(f"x[0:{n}]"))
    state.add_memlet_path(n0, mx0, x1, src_conn="x", memlet=dace.Memlet(f"x[0:{n}]"))
    me1, mx1 = state.add_map("m1", {"i": f"0:{n}"}, schedule=dace.ScheduleType.Sequential)
    n1 = state.add_nested_sdfg(double, {"x"}, {"Y"}, symbol_mapping={"i": "i"})
    state.add_memlet_path(x1, me1, n1, dst_conn="x", memlet=dace.Memlet(f"x[0:{n}]"))
    state.add_memlet_path(n1, mx1, state.add_write("Y"), src_conn="Y", memlet=dace.Memlet(f"Y[0:{n}]"))
    after = sdfg.add_state_after(state)
    after.add_nedge(after.add_read("x"), after.add_write("X"), dace.Memlet(f"x[0:{n}]"))
    sdfg.validate()

    assert sdfg.apply_transformations_repeated(MapFusionVertical) == 0
    X, Y = np.arange(n, dtype=np.float64), np.zeros(n)
    sdfg(X=X, Y=Y)
    assert np.allclose(X, np.arange(n) + n)
    assert np.allclose(Y, 2 * X)


@pytest.mark.parametrize("allow_intermediates_with_symbolic_size", [False, True])
def test_map_fusion_symbolic_intermediate(allow_intermediates_with_symbolic_size: bool):
    """Vertical fusion should only create symbolic-sized intermediates when explicitly allowed.

    Each Map body is a nested SDFG containing a ``LoopRegion``: the first Map a forward loop and
    the second Map a backward loop. This tests that the symbolic-intermediate handling works
    together with nested SDFGs that contain control flow.
    """
    N = dace.symbol("N", positive=True)

    sdfg = dace.SDFG(unique_name("map_fusion_symbolic_intermediate"))
    state = sdfg.add_state(is_start_block=True)
    sdfg.add_array("A", shape=(N, N), dtype=dace.float64, transient=False)
    sdfg.add_array("B", shape=(N,), dtype=dace.float64, transient=False)
    sdfg.add_array("tmp", shape=(N, N), dtype=dace.float64, transient=True)

    # Body of the first Map: a nested SDFG with a forward loop that produces one row of `tmp`.
    first_body = dace.SDFG(unique_name("first_map_body"))
    first_body.add_array("__in", shape=(N,), dtype=dace.float64, transient=False)
    first_body.add_array("__out", shape=(N,), dtype=dace.float64, transient=False)
    forward_loop = LoopRegion(
        "forward_loop",
        condition_expr="j < N",
        loop_var="j",
        initialize_expr="j = 0",
        update_expr="j = j + 1",
    )
    first_body.add_node(forward_loop, is_start_block=True)
    forward_state = forward_loop.add_state("forward_body")
    forward_tasklet = forward_state.add_tasklet(
        "compute",
        {"__i"},
        {"__o"},
        "__o = __i[j] + (__i[j - 1] if j > 0 else __i[j])",
    )
    forward_state.add_memlet_path(
        forward_state.add_access("__in"),
        forward_tasklet,
        dst_conn="__i",
        memlet=dace.Memlet("__in"),
    )
    forward_state.add_memlet_path(
        forward_tasklet,
        forward_state.add_access("__out"),
        src_conn="__o",
        memlet=dace.Memlet("__out[j]"),
    )

    # Body of the second Map: a nested SDFG with a backward loop that consumes one row of `tmp`.
    # The loop overwrites the scalar `__out` every iteration, so the final value (at `j == 0`)
    # is `tmp[i, 0] + tmp[i, 1]`.
    second_body = dace.SDFG(unique_name("second_map_body"))
    second_body.add_array("__in", shape=(N,), dtype=dace.float64, transient=False)
    second_body.add_scalar("__out", dtype=dace.float64, transient=False)
    backward_loop = LoopRegion(
        "backward_loop",
        condition_expr="j >= 0",
        loop_var="j",
        initialize_expr="j = N - 1",
        update_expr="j = j - 1",
    )
    second_body.add_node(backward_loop, is_start_block=True)
    backward_state = backward_loop.add_state("backward_body")
    backward_tasklet = backward_state.add_tasklet(
        "compute",
        {"__i"},
        {"__o"},
        "__o = __i[j] + (__i[j + 1] if j + 1 < N else __i[j])",
    )
    backward_state.add_memlet_path(
        backward_state.add_access("__in"),
        backward_tasklet,
        dst_conn="__i",
        memlet=dace.Memlet("__in"),
    )
    backward_state.add_memlet_path(
        backward_tasklet,
        backward_state.add_access("__out"),
        src_conn="__o",
        memlet=dace.Memlet("__out[0]"),
    )

    A = state.add_access("A")
    B = state.add_access("B")
    tmp = state.add_access("tmp")

    # First Map: A -> tmp
    me1, mx1 = state.add_map("first_map", ndrange={"i": "0:N"})
    first_nsdfg = state.add_nested_sdfg(sdfg=first_body, inputs={"__in"}, outputs={"__out"})
    state.add_edge(A, None, me1, "IN___in", dace.Memlet("A[0:N, 0:N]"))
    me1.add_scope_connectors("__in")
    state.add_edge(me1, "OUT___in", first_nsdfg, "__in", dace.Memlet("A[i, 0:N]"))
    state.add_edge(first_nsdfg, "__out", mx1, "IN___out", dace.Memlet("tmp[i, 0:N]"))
    mx1.add_scope_connectors("__out")
    state.add_edge(mx1, "OUT___out", tmp, None, dace.Memlet("tmp[0:N, 0:N]"))

    # Second Map: tmp -> B
    me2, mx2 = state.add_map("second_map", ndrange={"i": "0:N"})
    second_nsdfg = state.add_nested_sdfg(sdfg=second_body, inputs={"__in"}, outputs={"__out"})
    state.add_edge(tmp, None, me2, "IN___in", dace.Memlet("tmp[0:N, 0:N]"))
    me2.add_scope_connectors("__in")
    state.add_edge(me2, "OUT___in", second_nsdfg, "__in", dace.Memlet("tmp[i, 0:N]"))
    state.add_edge(second_nsdfg, "__out", mx2, "IN___out", dace.Memlet("B[i]"))
    mx2.add_scope_connectors("__out")
    state.add_edge(mx2, "OUT___out", B, None, dace.Memlet("B[0:N]"))

    # Connector descriptors of the nested SDFGs must describe the parent containers.
    first_nsdfg.integrate_into_parent()
    second_nsdfg.integrate_into_parent()

    sdfg.validate()

    ref, res = make_sdfg_args(sdfg, dict(N=10))
    compile_and_run_sdfg(sdfg, **ref)

    apply_fusion(
        sdfg,
        removed_maps=(1 if allow_intermediates_with_symbolic_size else 0),
        apply_once=True,
        strict_dataflow=True,
        allow_intermediates_with_symbolic_size=allow_intermediates_with_symbolic_size,
    )

    if allow_intermediates_with_symbolic_size:
        assert count_nodes(state, nodes.MapEntry) == 1

        compile_and_run_sdfg(sdfg, **res)
        assert all(np.allclose(ref[k], res[k]) for k in ref)
    else:
        assert count_nodes(state, nodes.MapEntry) == 2


def test_ordering_edge_beside_an_inout_read_computes_the_fused_values():
    """An empty Memlet orders ``a`` against the first Map beside its real read; it accesses nothing."""
    sdfg = SDFG(unique_name("ordering_edge_beside_inout_read"))
    sdfg.add_array("a", [10], dace.float64)
    sdfg.add_array("t", [10], dace.float64, transient=True)
    state = sdfg.add_state(is_start_block=True)
    a_read, t, a_write = state.add_access("a"), state.add_access("t"), state.add_access("a")
    _, first_entry, _ = state.add_mapped_tasklet(
        "produce",
        {"__i": "0:10"},
        {"__in": dace.Memlet("a[__i]")},
        "__out = __in + 10.0",
        {"__out": dace.Memlet("t[__i]")},
        input_nodes={a_read},
        output_nodes={t},
        external_edges=True,
    )
    state.add_mapped_tasklet(
        "consume",
        {"__i": "0:10"},
        {"__in": dace.Memlet("t[__i]")},
        "__out = __in * 2.0",
        {"__out": dace.Memlet("a[__i]")},
        input_nodes={t},
        output_nodes={a_write},
        external_edges=True,
    )
    state.add_nedge(a_read, first_entry, dace.Memlet())

    a = np.random.rand(10)
    ref = (a + 10.0) * 2.0
    apply_fusion(sdfg, removed_maps=1)
    sdfg(a=a)
    assert np.allclose(a, ref)


def make_nested_producer_below_inner_map() -> SDFG:
    """``T[i, j] = 2 * A[i, j]`` written by a nested SDFG inside a map over ``j`` inside a map over ``i``, the nested
    SDFG addressing the whole of ``T`` with the outer ``i``; then ``B[i, j] = T[i, j] + 1``."""
    sdfg = SDFG(unique_name("nested_producer_below_inner_map"))
    state = sdfg.add_state(is_start_block=True)
    for name in "ABT":
        sdfg.add_array(name, shape=(8, 6), dtype=dace.float64, transient=name == "T")

    inner = SDFG("producer")
    inner.add_symbol("i", dace.int64)
    inner.add_symbol("j", dace.int64)
    inner.add_array("a", shape=(8, 6), dtype=dace.float64)
    inner.add_array("t", shape=(8, 6), dtype=dace.float64)
    inner_state = inner.add_state(is_start_block=True)
    inner_state.add_mapped_tasklet(
        "double",
        map_ranges={"__k": "0:1"},
        inputs={"__in": dace.Memlet("a[i, j]")},
        code="__out = 2.0 * __in",
        outputs={"__out": dace.Memlet("t[i, j]")},
        external_edges=True,
    )

    me1, mx1 = state.add_map("first_map", ndrange={"i": "0:8"})
    me1_in, mx1_in = state.add_map("first_inner_map", ndrange={"j": "0:6"})
    nsdfg = state.add_nested_sdfg(inner, {"a"}, {"t"}, symbol_mapping={"i": "i", "j": "j"})
    a, t = state.add_access("A"), state.add_access("T")
    state.add_memlet_path(a, me1, me1_in, nsdfg, dst_conn="a", memlet=dace.Memlet("A[i, j]"))
    state.add_memlet_path(nsdfg, mx1_in, mx1, t, src_conn="t", memlet=dace.Memlet("T[i, j]"))

    me2, mx2 = state.add_map("second_map", ndrange={"i": "0:8"})
    me2_in, mx2_in = state.add_map("second_inner_map", ndrange={"j": "0:6"})
    plus_one = state.add_tasklet("plus_one", {"__in"}, {"__out"}, "__out = __in + 1.0")
    state.add_memlet_path(t, me2, me2_in, plus_one, dst_conn="__in", memlet=dace.Memlet("T[i, j]"))
    state.add_memlet_path(plus_one, mx2_in, mx2, state.add_access("B"), src_conn="__out", memlet=dace.Memlet("B[i, j]"))
    sdfg.validate()
    return sdfg


def test_fusion_rebases_a_nested_producer_below_an_inner_map():
    """The reduced ``T`` holds one ``i`` row, so the nested SDFG must write row ``0`` of it, not row ``i``."""
    sdfg = make_nested_producer_below_inner_map()
    a = np.random.rand(8, 6)
    b = np.zeros((8, 6))

    apply_fusion(sdfg, removed_maps=1, apply_once=True)

    nsdfg = next(n for n, parent in sdfg.all_nodes_recursive() if isinstance(n, nodes.NestedSDFG))
    reduced = nsdfg.sdfg.arrays["t"]
    writes = [e.data for st in nsdfg.sdfg.states() for e in st.edges() if e.data.data == "t"]
    assert writes
    for memlet in writes:
        for index, extent in zip(memlet.subset.min_element(), reduced.shape):
            # in bounds of the reduced container for every row the outer map visits
            last = dace_symbolic.pystr_to_symbolic(str(index)).subs({"j": 5})
            assert all(int(last.subs({"i": row})) < extent for row in range(8)), f"{memlet} is out of {reduced.shape}"

    compile_and_run_sdfg(sdfg, A=a, B=b)
    assert np.allclose(b, 2.0 * a + 1.0)


def test_a_conditional_producer_is_not_fused():
    """Fusing a conditional writer into its reader puts the reader's statements under the writer's guard, one nested
    SDFG each; the two maps stay apart and compute what they computed."""
    sdfg = dace.SDFG(unique_name("conditional_producer"))
    for name in "AB":
        sdfg.add_array(name, (10,), dace.float64)
    sdfg.add_array("T", (10,), dace.float64, transient=True)
    state = sdfg.add_state(is_start_block=True)
    intermediate = state.add_access("T")
    state.add_mapped_tasklet(
        "maybe",
        {"i": "0:10"},
        {"_a": dace.Memlet("A[i]")},
        "if _a > 0:\n\t_b = _a",
        {"_b": dace.Memlet("T[i]", dynamic=True)},
        external_edges=True,
        output_nodes={"T": intermediate},
    )
    state.add_mapped_tasklet(
        "read",
        {"j": "0:10"},
        {"_a": dace.Memlet("T[j]")},
        "_b = _a",
        {"_b": dace.Memlet("B[j]")},
        external_edges=True,
        input_nodes={"T": intermediate},
    )

    FuseMaps().apply_pass(sdfg, {})

    assert count_nodes(state, nodes.MapEntry) == 2
    assert not any(
        e.src.data == e.dst.data
        for e in state.edges()
        if isinstance(e.src, nodes.AccessNode) and isinstance(e.dst, nodes.AccessNode)
    )
    sdfg.validate()


def _two_maps_writing_out(second_column: int) -> tuple[SDFG, SDFGState]:
    """``for i: T[i] = 2 * A[i]; B[i, 0] = A[i]`` then ``for i: B[i, c] = T[i] + 1`` (bout_elm_pb's ``ddt_P`` planes)."""
    sdfg = SDFG(f"two_maps_writing_out_{second_column}")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", ["N"], dace.float64)
    sdfg.add_array("B", ["N", 2], dace.float64)
    sdfg.add_transient("T", ["N"], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    a, t, b = state.add_read("A"), state.add_access("T"), state.add_write("B")
    _, first_entry, first_exit = state.add_mapped_tasklet(
        "first",
        {"i": "0:N"},
        {"x": dace.Memlet("A[i]")},
        "t = 2 * x\nb = x",
        {"t": dace.Memlet("T[i]"), "b": dace.Memlet("B[i, 0]")},
        input_nodes={"A": a},
        output_nodes={"T": t, "B": b},
        external_edges=True,
    )
    state.add_mapped_tasklet(
        "second",
        {"j": "0:N"},
        {"y": dace.Memlet("T[j]")},
        "b = y + 1",
        {"b": dace.Memlet(f"B[j, {second_column}]")},
        input_nodes={"T": t},
        output_nodes={"B": b},
        external_edges=True,
    )
    sdfg.validate()
    return sdfg, state


@pytest.mark.parametrize("second_column, fuses", [(1, True), (0, False)])
def test_maps_writing_one_output_fuse_only_where_their_writes_are_disjoint(second_column: int, fuses: bool):
    """Each element of ``B`` has one writer when the columns differ, so the fused map writes the same values; the
    same column is a write-write conflict the program order decides, and stays two maps."""
    sdfg, _ = _two_maps_writing_out(second_column)
    applied = sdfg.apply_transformations_repeated(MapFusionVertical(), validate=True)
    assert (applied == 1) == fuses
    if fuses:
        n = 5
        a = np.random.default_rng(0).random(n)
        b = np.zeros((n, 2))
        sdfg(A=a, B=b, N=n)
        assert np.allclose(b[:, 0], a) and np.allclose(b[:, 1], 2 * a + 1)


def test_maps_accumulating_into_disjoint_columns_fuse():
    """Accumulations into disjoint columns of ``B`` have one writer per element, as plain stores do: the fused map
    no longer materializes the intermediate between them (nbody's N x N distance arrays)."""
    sdfg, state = _two_maps_writing_out(1)
    for edge in state.edges():
        if edge.data.data == "B":
            edge.data.wcr = "lambda a, b: a + b"
    assert sdfg.apply_transformations_repeated(MapFusionVertical(), validate=True) == 1
    n = 5
    a = np.random.default_rng(0).random(n)
    b = np.ones((n, 2))
    sdfg(A=a, B=b, N=n)
    assert np.allclose(b[:, 0], 1 + a) and np.allclose(b[:, 1], 2 + 2 * a)


@pytest.mark.parametrize("second_reads", [False, True])
def test_map_writing_a_container_through_two_nodes_fuses_unless_the_second_map_reads_it(second_reads: bool):
    """``B[i, 0] = A[i]`` and ``B[i, 2] = -A[i]`` through two nodes of ``B``, then ``B[j, 1] = T[j] + 1``: only writes
    of ``B`` meet, disjointly, and the maps fuse; the second map reading ``B[N - 1 - j, 0]``, another iteration's
    write, keeps them apart."""
    sdfg = SDFG(unique_name("two_nodes_of_one_output"))
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", ["N"], dace.float64)
    sdfg.add_array("B", ["N", 3], dace.float64)
    sdfg.add_array("C", ["N"], dace.float64)
    sdfg.add_transient("T", ["N"], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    a, t, b0, b2 = state.add_read("A"), state.add_access("T"), state.add_access("B"), state.add_access("B")
    entry, exit_ = state.add_map("first", {"i": "0:N"})
    tasklet = state.add_tasklet("first", {"x"}, {"t", "b", "c"}, "t = 2 * x\nb = x\nc = -x")
    state.add_memlet_path(a, entry, tasklet, dst_conn="x", memlet=dace.Memlet("A[i]"))
    writes = (("t", t, "T[i]", "T[0:N]"), ("b", b0, "B[i, 0]", "B[0:N, 0]"), ("c", b2, "B[i, 2]", "B[0:N, 2]"))
    for conn, node, inner, outer in writes:
        exit_.add_in_connector("IN_" + conn)
        exit_.add_out_connector("OUT_" + conn)
        state.add_edge(tasklet, conn, exit_, "IN_" + conn, dace.Memlet(inner))
        state.add_edge(exit_, "OUT_" + conn, node, None, dace.Memlet(outer))
    inputs, code = ({"y": dace.Memlet("T[j]")}, "b = y + 1\nc = 0.0")
    if second_reads:
        inputs, code = {**inputs, "w": dace.Memlet("B[N - 1 - j, 0]")}, "b = y + 1\nc = w"
    state.add_mapped_tasklet(
        "second",
        {"j": "0:N"},
        inputs,
        code,
        {"b": dace.Memlet("B[j, 1]"), "c": dace.Memlet("C[j]")},
        input_nodes={"T": t, "B": b0},
        external_edges=True,
    )
    sdfg.validate()
    sdfg.apply_transformations_repeated(MapFusionVertical(), validate=True)
    assert count_nodes(state, nodes.MapEntry) == (2 if second_reads else 1)
    n = 7
    a = np.random.default_rng(0).random(n)
    b, c = np.zeros((n, 3)), np.ones(n)
    sdfg(A=a, B=b, C=c, N=n)
    assert np.allclose(b[:, 0], a) and np.allclose(b[:, 1], 2 * a + 1) and np.allclose(b[:, 2], -a)
    assert np.allclose(c, a[::-1] if second_reads else 0.0)


def test_map_fusion_conditional_write_of_a_shared_element_not_fused():
    """A one-element claim is no proof of a write: ``if (c[k]) t[k] = 1`` leaves the old value in the shared array, and
    a privatized buffer would hand the consumer (and the write back) an undefined element instead."""
    n = 6

    def run(fuse: bool) -> np.ndarray:
        sdfg = dace.SDFG(unique_name("conditional_write_of_shared_element"))
        sdfg.add_array("C", (n,), dace.float64)
        sdfg.add_array("B", (n,), dace.float64)
        sdfg.add_array("T", (n,), dace.float64, transient=True)
        init = sdfg.add_state(is_start_block=True)
        init.add_mapped_tasklet(
            "seed", {"i": f"0:{n}"}, {}, "_b = 7.0", {"_b": dace.Memlet("T[i]")}, external_edges=True
        )
        state = sdfg.add_state_after(init)

        inner = dace.SDFG("conditional_write")
        inner.add_array("c", (n,), dace.float64)
        inner.add_array("t", (n,), dace.float64)
        inner.add_symbol("k", dace.int64)
        guard = ConditionalBlock("guard", sdfg=inner)
        inner.add_node(guard, is_start_block=True)
        branch = ControlFlowRegion("then", sdfg=inner)
        guard.add_branch(CodeBlock("c[k] > 0"), branch)
        write = branch.add_state("write", is_start_block=True)
        tasklet = write.add_tasklet("one", {}, {"_o": dace.float64}, "_o = 1.0")
        write.add_edge(tasklet, "_o", write.add_write("t"), None, dace.Memlet("t[k]"))

        entry, exit_node = state.add_map("mark", {"i": f"0:{n}"})
        nsdfg = state.add_nested_sdfg(
            inner, {"c": dace.pointer(dace.float64)}, {"t": dace.pointer(dace.float64)}, symbol_mapping={"k": "i"}
        )
        intermediate = state.add_access("T")
        state.add_memlet_path(state.add_read("C"), entry, nsdfg, dst_conn="c", memlet=dace.Memlet(f"C[0:{n}]"))
        state.add_memlet_path(nsdfg, exit_node, intermediate, src_conn="t", memlet=dace.Memlet("T[i]"))
        state.add_mapped_tasklet(
            "read",
            {"j": f"0:{n}"},
            {"_a": dace.Memlet("T[j]")},
            "_b = _a",
            {"_b": dace.Memlet("B[j]")},
            external_edges=True,
            input_nodes={"T": intermediate},
        )
        sdfg.validate()
        if fuse:
            FuseMaps().apply_pass(sdfg, {})
        c = np.array([1.0, -1.0] * (n // 2))
        b = np.zeros(n)
        sdfg(C=c, B=b)
        return b

    expected = np.array([1.0, 7.0] * (n // 2))
    assert np.array_equal(run(False), expected)
    assert np.array_equal(run(True), expected)


@pytest.mark.parametrize("through_view", [False, True])
def test_input_read_through_two_nodes_fuses(through_view: bool):
    """The second Map reads ``x``, which neither Map writes, through two access nodes (or the array and a View)."""
    sdfg = dace.SDFG(unique_name(f"input_through_two_nodes_{through_view}"))
    state = sdfg.add_state()
    for name in ("a", "x", "out"):
        sdfg.add_array(name, [10], dace.float64)
    sdfg.add_transient("t", [10], dace.float64)
    t = state.add_access("t")
    state.add_mapped_tasklet(
        "first", {"i": "0:10"}, {"_a": dace.Memlet("a[i]")}, "_t = _a + 1.0", {"_t": dace.Memlet("t[i]")},
        external_edges=True, output_nodes={"t": t},
    )  # fmt: skip
    other, again = state.add_access("x"), "x"
    if through_view:
        state.remove_node(other)
        sdfg.add_view("v", [10], dace.float64)
        other, again = state.add_access("v"), "v"
        state.add_edge(state.add_access("x"), None, other, "views", dace.Memlet("x[0:10]"))
    entry, exit_node = state.add_map("second", {"i": "0:10"})
    tasklet = state.add_tasklet("second", {"_t", "_x", "_y"}, {"_o"}, "_o = _t * _x + _y")
    state.add_memlet_path(t, entry, tasklet, dst_conn="_t", memlet=dace.Memlet("t[i]"))
    state.add_memlet_path(state.add_access("x"), entry, tasklet, dst_conn="_x", memlet=dace.Memlet("x[i]"))
    state.add_memlet_path(other, entry, tasklet, dst_conn="_y", memlet=dace.Memlet(f"{again}[9 - i]"))
    state.add_memlet_path(tasklet, exit_node, state.add_access("out"), src_conn="_o", memlet=dace.Memlet("out[i]"))
    sdfg.validate()

    ref, res = make_sdfg_args(sdfg)
    compile_and_run_sdfg(sdfg, **ref)
    assert sdfg.apply_transformations_repeated(MapFusionVertical, validate=True, validate_all=True) == 1
    assert count_nodes(sdfg, nodes.MapEntry) == 1 and "t" not in {n.data for n in state.data_nodes()}
    compile_and_run_sdfg(sdfg, **res)
    assert np.allclose(ref["out"], res["out"])


def test_an_output_that_only_orders_the_second_map_is_a_pure_output():
    """The first Map writes ``t`` and ``b[:, 0]``, the second reads ``t`` and writes ``b[:, 1]``, ordered after the
    first Map's ``b`` by an empty Memlet."""
    sdfg = dace.SDFG(unique_name("output_that_only_orders"))
    sdfg.add_array("a", [10], dace.float64)
    sdfg.add_array("b", [10, 2], dace.float64)
    sdfg.add_transient("t", [10], dace.float64)
    state = sdfg.add_state()
    t, first_b = state.add_access("t"), state.add_access("b")
    entry, exit_node = state.add_map("first", {"i": "0:10"})
    tasklet = state.add_tasklet("first", {"_a"}, {"_t", "_b"}, "_t = _a + 1.0; _b = 2.0 * _a")
    state.add_memlet_path(state.add_access("a"), entry, tasklet, dst_conn="_a", memlet=dace.Memlet("a[i]"))
    state.add_memlet_path(tasklet, exit_node, t, src_conn="_t", memlet=dace.Memlet("t[i]"))
    state.add_memlet_path(tasklet, exit_node, first_b, src_conn="_b", memlet=dace.Memlet("b[i, 0]"))
    _, second, _ = state.add_mapped_tasklet(
        "second", {"i": "0:10"}, {"_t": dace.Memlet("t[i]")}, "_b = 3.0 * _t", {"_b": dace.Memlet("b[i, 1]")},
        external_edges=True, input_nodes={"t": t},
    )  # fmt: skip
    state.add_nedge(first_b, second, dace.Memlet())
    sdfg.validate()

    ref, res = make_sdfg_args(sdfg)
    compile_and_run_sdfg(sdfg, **ref)
    assert sdfg.apply_transformations_repeated(MapFusionVertical(relaxed_dataflow=True), validate_all=True) == 1
    assert count_nodes(sdfg, nodes.MapEntry) == 1
    assert "t" not in sdfg.arrays and sum(n.data == "b" for n in state.data_nodes()) == 1
    compile_and_run_sdfg(sdfg, **res)
    assert np.allclose(ref["b"], res["b"])


def test_an_ordering_edge_into_a_node_another_reader_shares_keeps_that_reader_after_the_fused_map():
    """The first Map is ordered before the readers of ``g``: the second Map and a tasklet. The Maps fuse, and the
    tasklet, which ran after the first Map, is ordered after the fused one (nbody: ``G`` scales the potential
    energy beside the product that reads it)."""
    sdfg = dace.SDFG(unique_name("ordering_into_a_shared_read"))
    for name in ("a", "out"):
        sdfg.add_array(name, [10], dace.float64)
    sdfg.add_array("g", [1], dace.float64)
    sdfg.add_array("scaled", [1], dace.float64)
    sdfg.add_transient("t", [10], dace.float64)
    state = sdfg.add_state()
    t, g = state.add_access("t"), state.add_access("g")
    _, _, first_exit = state.add_mapped_tasklet(
        "first", {"i": "0:10"}, {"_a": dace.Memlet("a[i]")}, "_t = _a + 1.0", {"_t": dace.Memlet("t[i]")},
        external_edges=True, output_nodes={"t": t},
    )  # fmt: skip
    entry, exit_node = state.add_map("second", {"i": "0:10"})
    tasklet = state.add_tasklet("second", {"_t", "_g"}, {"_o"}, "_o = _t * _g")
    state.add_memlet_path(t, entry, tasklet, dst_conn="_t", memlet=dace.Memlet("t[i]"))
    state.add_memlet_path(g, entry, tasklet, dst_conn="_g", memlet=dace.Memlet("g[0]"))
    state.add_memlet_path(tasklet, exit_node, state.add_access("out"), src_conn="_o", memlet=dace.Memlet("out[i]"))
    scale = state.add_tasklet("scale", {"_g"}, {"_s"}, "_s = 2.0 * _g")
    state.add_edge(g, None, scale, "_g", dace.Memlet("g[0]"))
    state.add_edge(scale, "_s", state.add_access("scaled"), None, dace.Memlet("scaled[0]"))
    state.add_nedge(first_exit, g, dace.Memlet())
    sdfg.validate()

    ref, res = make_sdfg_args(sdfg)
    compile_and_run_sdfg(sdfg, **ref)
    assert (
        MapFusionVertical(relaxed_dataflow=False).can_be_applied_to(
            sdfg, first_map_exit=first_exit, array=t, second_map_entry=entry
        )
        is False
    )
    assert sdfg.apply_transformations_repeated(MapFusionVertical(relaxed_dataflow=True), validate_all=True) == 1
    assert count_nodes(sdfg, nodes.MapEntry) == 1 and "t" not in sdfg.arrays
    fused_exit = next(n for n in state.nodes() if isinstance(n, nodes.MapExit))
    assert [e.data.is_empty() for e in state.edges_between(fused_exit, scale)] == [True]
    assert not state.in_edges(g)
    compile_and_run_sdfg(sdfg, **res)
    assert np.allclose(ref["out"], res["out"]) and np.allclose(ref["scaled"], res["scaled"])


def test_a_node_only_the_first_map_ordered_stays_in_the_enclosing_scope():
    """Inside an outer Map, an ordering tasklet runs after the first inner Map and before the second. The inner Maps
    fuse and that order goes, which leaves the tasklet without inputs: it stays ordered after the outer entry, so the
    outer scope still holds it (cloudsc's ``zqx_order``)."""
    sdfg = dace.SDFG(unique_name("ordering_node_inside_an_outer_map"))
    for name in ("a", "out"):
        sdfg.add_array(name, [4, 10], dace.float64)
    sdfg.add_transient("t", [10], dace.float64)
    state = sdfg.add_state()
    outer_entry, outer_exit = state.add_map("outer", {"j": "0:4"})
    first_entry, first_exit = state.add_map("first", {"i": "0:10"})
    first = state.add_tasklet("first", {"_a"}, {"_t"}, "_t = _a + 1.0")
    state.add_memlet_path(
        state.add_read("a"), outer_entry, first_entry, first, dst_conn="_a", memlet=dace.Memlet("a[j, i]")
    )
    t = state.add_access("t")
    state.add_memlet_path(first, first_exit, t, src_conn="_t", memlet=dace.Memlet("t[i]"))
    second_entry, second_exit = state.add_map("second", {"i": "0:10"})
    second = state.add_tasklet("second", {"_t"}, {"_o"}, "_o = 2.0 * _t")
    state.add_memlet_path(t, second_entry, second, dst_conn="_t", memlet=dace.Memlet("t[i]"))
    state.add_memlet_path(
        second, second_exit, outer_exit, state.add_write("out"), src_conn="_o", memlet=dace.Memlet("out[j, i]")
    )
    order = state.add_tasklet("order", {}, {}, "")
    state.add_nedge(first_exit, order, dace.Memlet())
    state.add_nedge(order, second_entry, dace.Memlet())
    sdfg.validate()

    ref, res = make_sdfg_args(sdfg)
    compile_and_run_sdfg(sdfg, **ref)
    assert sdfg.apply_transformations_repeated(MapFusionVertical(relaxed_dataflow=True), validate_all=True) == 1
    assert count_nodes(sdfg, nodes.MapEntry) == 2
    assert state.entry_node(order) is outer_entry
    compile_and_run_sdfg(sdfg, **res)
    assert np.allclose(ref["out"], res["out"])


def test_a_read_node_only_the_first_map_ordered_stays_after_the_fused_map():
    """``flag`` is written by the first Map into one node and read by a third Map through another, which an empty
    Memlet orders after the first Map and before the second. Fused, that node itself follows the fused Map: as a source
    node it read the value before the write, and dead dataflow elimination dropped the write.
    Reproducer: canonicalizing ``flag = x < c; y = where(flag, ...); x = where(flag, 0, x)`` zeroed nothing."""
    sdfg = dace.SDFG(unique_name("ordered_read_node_after_fusion"))
    for name in ("a", "b", "z"):
        sdfg.add_array(name, [10], dace.float64)
    sdfg.add_transient("flag", [10], dace.float64)
    state = sdfg.add_state()
    written, read = state.add_access("flag"), state.add_access("flag")
    first_exit = state.add_mapped_tasklet(
        "first", {"i": "0:10"}, {"_a": dace.Memlet("a[i]")}, "_f = _a * 2.0", {"_f": dace.Memlet("flag[i]")},
        external_edges=True, output_nodes={"flag": written},
    )[2]  # fmt: skip
    second_entry = state.add_mapped_tasklet(
        "second", {"i": "0:10"}, {"_f": dace.Memlet("flag[i]")}, "_b = _f + 1.0", {"_b": dace.Memlet("b[i]")},
        external_edges=True, input_nodes={"flag": written},
    )[1]  # fmt: skip
    state.add_mapped_tasklet(
        "third", {"i": "0:10"}, {"_f": dace.Memlet("flag[i]")}, "_z = _f - 1.0", {"_z": dace.Memlet("z[i]")},
        external_edges=True, input_nodes={"flag": read},
    )  # fmt: skip
    state.add_nedge(first_exit, read, dace.Memlet())
    state.add_nedge(read, second_entry, dace.Memlet())
    sdfg.validate()

    ref, res = make_sdfg_args(sdfg)
    compile_and_run_sdfg(sdfg, **ref)
    assert sdfg.apply_transformations(MapFusionVertical(relaxed_dataflow=True), validate_all=True) == 1
    fused_exit = next(
        n for n in state.nodes() if isinstance(n, nodes.MapExit) and "b" in state.out_edges(n)[0].data.data
    )
    assert [e.data.is_empty() for e in state.in_edges(read)] == [True] and state.in_edges(read)[0].src is fused_exit
    ppl.Pipeline([DeadDataflowElimination()]).apply_pass(sdfg, {})
    compile_and_run_sdfg(sdfg, **res)
    assert np.allclose(ref["z"], res["z"]) and np.allclose(ref["b"], res["b"])


@dace.program
def last_value_of_a_constant_loop(a: dace.float64[20, 3], b: dace.float64[20], t: dace.float64[20]):
    for i in dace.map[0:20]:
        for k in range(3):
            t[i] = a[i, k] * 2.0
    for i in dace.map[0:20]:
        b[i] = t[i] + 1.0


# Reproducer: a nested SDFG producer whose write sits in a loop that runs three times did not count as defining the
#  shared intermediate, so its consumer never fused (velocity's three-neighbour accumulation, ``for k in range(3)``)
def test_a_write_in_a_loop_that_always_runs_defines_the_intermediate():
    sdfg = last_value_of_a_constant_loop.to_sdfg(simplify=True)
    assert sdfg.apply_transformations_repeated(MapFusionVertical) == 1
    rng = np.random.default_rng(0)
    a, b, t = rng.random((20, 3)), np.zeros(20), np.zeros(20)
    sdfg(a=a, b=b, t=t)
    assert np.allclose(t, a[:, 2] * 2.0) and np.allclose(b, a[:, 2] * 2.0 + 1.0)


def test_exclusive_fusion_purges_removed_intermediate_data_facts() -> None:
    """Exclusive vertical fusion removing a transient must purge its ``premise_repo`` facts."""
    from dace.symbolic import FactKind, Premise, PremiseSource

    @dace.program
    def chain_with_fact(a: dace.float64[16], out: dace.float64[16]):
        t = np.empty(16, dtype=np.float64)
        for i in dace.map[0:16]:
            t[i] = a[i] * a[i]
        for i in dace.map[0:16]:
            out[i] = t[i] + 1.0

    sdfg = chain_with_fact.to_sdfg(simplify=True)
    sdfg.premise_repo.add("t", Premise(FactKind.BOUND, sympy.Integer(0), source=PremiseSource.INFERRED))
    sdfg.validate()
    assert sdfg.apply_transformations_repeated(MapFusionVertical) == 1
    assert "t" not in sdfg.arrays
    assert "t" not in sdfg.premise_repo.data
    sdfg.validate()


# Reproducer (never remove): the InOut split matched connectors by their own name, so an InOut connector named
# otherwise than the intermediate it writes kept its input edge while fusion shrank its descriptor (ICON
# velocity_tendencies, connector ``acc_zwv`` writing ``loop_body_acc_zwv``).
def test_inout_split_finds_a_connector_named_otherwise_than_the_intermediate():
    sdfg = dace.SDFG(unique_name("mf_inout_other_name"))
    for name in ("a", "b", "c"):
        sdfg.add_array(name, [10], dace.float64)
    sdfg.add_array("t", [10], dace.float64, transient=True)

    init = sdfg.add_state("init")
    init.add_mapped_tasklet(
        "fill",
        {"i": "0:10"},
        {"_a": dace.Memlet("a[i]")},
        "_t = 2.0 * _a",
        {"_t": dace.Memlet("t[i]")},
        external_edges=True,
    )
    state = sdfg.add_state_after(init, "main")

    inner = dace.SDFG("inner")
    inner.add_array("x", [1], dace.float64)
    inner.add_array("c", [1], dace.float64)
    inner_state = inner.add_state()
    upd = inner_state.add_tasklet("upd", {"_x", "_c"}, {"_o"}, "_o = _x + _c")
    inner_state.add_edge(inner_state.add_read("x"), None, upd, "_x", dace.Memlet("x[0]"))
    inner_state.add_edge(inner_state.add_read("c"), None, upd, "_c", dace.Memlet("c[0]"))
    inner_state.add_edge(upd, "_o", inner_state.add_write("x"), None, dace.Memlet("x[0]"))

    me1, mx1 = state.add_map("m1", {"i": "0:10"})
    nsdfg = state.add_nested_sdfg(inner, inputs={"x", "c"}, outputs={"x"})
    t_inter = state.add_access("t")
    state.add_memlet_path(state.add_read("t"), me1, nsdfg, dst_conn="x", memlet=dace.Memlet("t[i]"))
    state.add_memlet_path(state.add_read("c"), me1, nsdfg, dst_conn="c", memlet=dace.Memlet("c[i]"))
    state.add_memlet_path(nsdfg, mx1, t_inter, src_conn="x", memlet=dace.Memlet("t[i]"))
    me2, mx2 = state.add_map("m2", {"i": "0:10"})
    cons = state.add_tasklet("cons", {"_t"}, {"_b"}, "_b = _t + 1.0")
    state.add_memlet_path(t_inter, me2, cons, dst_conn="_t", memlet=dace.Memlet("t[i]"))
    state.add_memlet_path(cons, mx2, state.add_write("b"), src_conn="_b", memlet=dace.Memlet("b[i]"))
    convert_legacy_nested_sdfgs(sdfg)
    sdfg.validate()

    rng = np.random.default_rng(7)
    a, c = rng.standard_normal(10), rng.standard_normal(10)
    ref = {"a": a.copy(), "b": np.zeros(10), "c": c.copy()}
    res = {"a": a.copy(), "b": np.zeros(10), "c": c.copy()}
    copy.deepcopy(sdfg)(**ref)

    FuseMaps().apply_pass(sdfg, {})
    sdfg.validate()

    for node, parent in sdfg.all_nodes_recursive():
        if not isinstance(node, nodes.NestedSDFG):
            continue
        for edge in parent.in_edges(node) + parent.out_edges(node):
            conn = edge.dst_conn if edge.dst is node else edge.src_conn
            if edge.data.data is None or conn is None:
                continue
            inner_desc, outer_desc = node.sdfg.arrays[conn], parent.sdfg.arrays[edge.data.data]
            assert inner_desc.is_equivalent(outer_desc, symbol_mapping=node.symbol_mapping), (
                f"connector {conn} describes {inner_desc}, not {edge.data.data}: {outer_desc}"
            )
    sdfg(**res)
    assert np.allclose(ref["b"], res["b"])


if __name__ == "__main__":
    test_map_fusion_refuses_a_nested_producer_updating_the_whole_intermediate_in_place()
    test_fusion_intrinsic_memlet_direction()
    test_fusion_dynamic_producer()
    test_fusion_different_global_accesses()
    test_fusion_multiple_consumers()
    test_fusion_intermediate_different_access()
    test_fusion_intermediate_different_access_mod_shape()
    test_fusion_non_strict_dataflow_implicit_dependency()
    test_fusion_strict_dataflow_pointwise()
    test_fusion_strict_dataflow_not_pointwise()
    test_fusion_dataflow_intermediate()
    test_fusion_dataflow_intermediate_2()
    test_fusion_dataflow_intermediate_downstream()
    test_indirect_accesses()
    test_fusion_shared()
    test_fusion_with_transient()
    test_fusion_rename()
    test_fusion_simple()
    test_multiple_fusions()
    test_fusion_chain()
    test_fusion_with_transient_scalar()
    test_fusion_with_inverted_indices()
    test_fusion_with_empty_memlet()
    test_fusion_of_seeded_reduction_preserves_copy_out_numerics()
    test_fusion_with_nested_sdfg_0()
    test_interstate_fusion()
    test_fusion_with_nested_sdfg_1()
    test_fuse_indirect_accesses()
    test_offset_correction_range_read()
    test_offset_correction_scalar_read()
    test_offset_correction_empty()
    test_different_offsets()
    test_inner_map_dependency()
    test_inner_map_dependency_resolved()
    test_inner_data_both_bodies_touch_apart_in_every_iteration_fuses()
    test_inner_data_both_bodies_touch_across_iterations_stays()
    test_possible_cycle_if_fuesed_sdfg()
    test_multi_producer_sdfg()
    test_reuse_connector()
    test_map_fusion_consolidate_consume_not_same_range_default()
    test_map_fusion_consolidate_consume_same_range_not_allowed()
    test_map_fusion_consolidate_consume_same_range_if_not_extending()
    test_map_fusion_consolidate_consume_not_same_range_if_not_extending()
    for symbolic_size in (True, False):
        for strict_dataflow in (True, False):
            test_map_fusion_nested_sdfg_slicing(symbolic_size, strict_dataflow)
    test_map_fusion_multiple_top_level_connections(True)
    test_map_fusion_multiple_top_level_connections(False)
    test_map_fusion_multiple_top_level_connections_with_shared_intermediate(True)
    test_map_fusion_multiple_top_level_connections_with_shared_intermediate(False)
    test_map_fusion_stable_label(forward_fusion=True)
    test_map_fusion_stable_label(forward_fusion=False)
    test_map_fusion_partial_write_of_shared_intermediate_not_fused()
    test_fusion_refuses_rank_mismatched_inner_write()
    test_fusion_refuses_conditionally_written_shared_intermediate()
    test_fusion_refuses_inner_write_without_a_destination_subset()
    test_fusion_empty_memlet_ordering(ordering_only=False, both=False)
    test_fusion_empty_memlet_ordering(ordering_only=True, both=False)
    test_fusion_empty_memlet_ordering(ordering_only=False, both=True)
    test_fusion_keeps_ordering_that_ran_through_the_intermediate()
    test_map_fusion_symbolic_intermediate(allow_intermediates_with_symbolic_size=True)
    test_map_fusion_symbolic_intermediate(allow_intermediates_with_symbolic_size=False)
    test_map_fusion_multiple_top_level_connections_multi_producer(True)
    test_map_fusion_multiple_top_level_connections_multi_producer(False)
    test_ordering_edge_beside_an_inout_read()
    test_ordering_edge_beside_an_inout_read_computes_the_fused_values()
    test_fusion_rebases_a_nested_producer_below_an_inner_map()
    test_maps_writing_one_output_fuse_only_where_their_writes_are_disjoint(1, True)
    test_maps_writing_one_output_fuse_only_where_their_writes_are_disjoint(0, False)
    test_maps_accumulating_into_disjoint_columns_fuse()
    test_map_writing_a_container_through_two_nodes_fuses_unless_the_second_map_reads_it(False)
    test_map_writing_a_container_through_two_nodes_fuses_unless_the_second_map_reads_it(True)
    test_map_fusion_conditional_write_of_a_shared_element_not_fused()
    test_input_read_through_two_nodes_fuses(False)
    test_input_read_through_two_nodes_fuses(True)
    test_an_output_that_only_orders_the_second_map_is_a_pure_output()
    test_an_ordering_edge_into_a_node_another_reader_shares_keeps_that_reader_after_the_fused_map()
    test_a_node_only_the_first_map_ordered_stays_in_the_enclosing_scope()
    test_a_read_node_only_the_first_map_ordered_stays_after_the_fused_map()
    test_a_write_in_a_loop_that_always_runs_defines_the_intermediate()
    test_exclusive_fusion_purges_removed_intermediate_data_facts()
    test_inout_split_finds_a_connector_named_otherwise_than_the_intermediate()


def read_through_outer_entry() -> SDFG:
    """Per row: ``T = A + 1``, then ``T = 10 * T + T'``, where ``T'`` reads ``T`` through the entry of the row map and
    runs after the write because its map also reads the written node."""
    sdfg = SDFG("read_through_outer_entry")
    for name in ("A", "T"):
        sdfg.add_array(name, [4, 5], dace.float64)
    state = sdfg.add_state()
    row_entry, row_exit = state.add_map("rows", {"i": "0:4"})
    write_entry, write_exit = state.add_map("write", {"j": "0:5"})
    read_entry, read_exit = state.add_map("read", {"j": "0:5"})
    add = state.add_tasklet("add", {"a"}, {"o"}, "o = a + 1.0")
    combine = state.add_tasklet("combine", {"new", "old"}, {"o"}, "o = 10.0 * new + old")
    between, after = state.add_access("T"), state.add_access("T")

    state.add_memlet_path(state.add_read("A"), row_entry, write_entry, add, memlet=dace.Memlet("A[i, j]"), dst_conn="a")
    state.add_memlet_path(add, write_exit, between, memlet=dace.Memlet("T[i, j]"), src_conn="o")
    state.add_memlet_path(between, read_entry, combine, memlet=dace.Memlet("T[i, j]"), dst_conn="new")
    state.add_memlet_path(
        state.add_read("T"), row_entry, read_entry, combine, memlet=dace.Memlet("T[i, j]"), dst_conn="old"
    )
    state.add_memlet_path(combine, read_exit, after, memlet=dace.Memlet("T[i, j]"), src_conn="o")
    state.add_memlet_path(after, row_exit, state.add_write("T"), memlet=dace.Memlet("T[i, j]"))
    sdfg.validate()
    return sdfg


def test_a_read_through_the_enclosing_scope_is_not_overtaken_by_the_fusion():
    """Reproducer (cloudsc_sedimentation on the GPU): fused, the read of ``T`` through the outer entry ran ahead of
    the write it had followed, and saw the old value."""
    sdfg = read_through_outer_entry()
    assert sdfg.apply_transformations_repeated(MapFusionVertical, options={"relaxed_dataflow": True}) == 0

    A = np.random.default_rng(0).random((4, 5))
    T = np.zeros((4, 5))
    sdfg(A=A, T=T)
    np.testing.assert_allclose(T, 11.0 * (A + 1.0))


def test_the_accesses_of_a_map_come_in_edge_order():
    """A container read through several nodes is judged by its last one: in memory order, equal runs fused differently."""
    sdfg = dace.SDFG("accesses_in_edge_order")
    sdfg.add_array("A", [20], dace.float64)
    state = sdfg.add_state()
    entry, _ = state.add_map("m", {"i": "0:20"})
    reads = [state.add_access("A") for _ in range(12)]
    for index, read in enumerate(reads):
        entry.add_in_connector(f"IN_{index}")
        state.add_edge(read, None, entry, f"IN_{index}", dace.Memlet("A[0:20]"))
    assert list(MapFusionVertical().get_access_set(entry, state)) == reads
