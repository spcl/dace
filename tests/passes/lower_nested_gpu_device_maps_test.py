# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests for :class:`LowerNestedGPUDeviceMaps`: nested ``GPU_Device`` maps become one bound-checked kernel."""

import warnings
from typing import Literal

import numpy as np
import pytest

import dace
from dace.libraries.standard.nodes.fill import FillLibraryNode
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion, StateSubgraphView
from dace.transformation import helpers
from dace.transformation.gpu_helpers import gpu_kernels
from dace.transformation.passes.lower_nested_gpu_device_maps import LowerNestedGPUDeviceMaps

GPU_DEVICE = dace.dtypes.ScheduleType.GPU_Device
GPU_GLOBAL = dace.dtypes.StorageType.GPU_Global
K = dace.symbol("K", dtype=dace.int32)


def lower(sdfg: dace.SDFG) -> int | None:
    lowered = LowerNestedGPUDeviceMaps().apply_pass(sdfg, {})
    sdfg.validate()
    return lowered


def build_outer_with_two_sibling_inner_gpu_kernels(j_ranges: tuple[str, str] = ("0:J + 1", "0:J")) -> dace.SDFG:
    """``vertical_loop (0:K)`` wrapping a NestedSDFG with sibling GPU maps over ``(j_range, 0:I)``."""
    J = dace.symbol("J", dtype=dace.int32)
    I_SIZE = dace.symbol("I", dtype=dace.int32)

    sdfg = dace.SDFG("lower_nested_gpu_maps")
    sdfg.add_array("A", [K, J + 1, I_SIZE], dace.float64, storage=GPU_GLOBAL)
    sdfg.add_array("B", [K, J, I_SIZE], dace.float64, storage=GPU_GLOBAL)

    state = sdfg.add_state("s")
    outer_me, outer_mx = state.add_map("vertical_loop", dict(__k="0:K"), schedule=GPU_DEVICE)

    inner = dace.SDFG("nested_sdfg")
    inner.add_symbol("__k", dace.int32)
    inner.add_array("a_in", [K, J + 1, I_SIZE], dace.float64, storage=GPU_GLOBAL)
    inner.add_array("b_out", [K, J, I_SIZE], dace.float64, storage=GPU_GLOBAL)
    inner_state = inner.add_state("nested_root", is_start_block=True)

    for label, j_range, out, value in (("a", j_ranges[0], "a_in", "1.0"), ("b", j_ranges[1], "b_out", "2.0")):
        me, mx = inner_state.add_map(f"horizontal_loop_{label}", dict(__j=j_range, __i="0:I"), schedule=GPU_DEVICE)
        tasklet = inner_state.add_tasklet(f"write_{label}", {}, {"_o": dace.float64}, f"_o = {value}")
        inner_state.add_memlet_path(me, tasklet, memlet=dace.Memlet())
        inner_state.add_memlet_path(
            tasklet, mx, inner_state.add_write(out), src_conn="_o", memlet=dace.Memlet(f"{out}[__k, __j, __i]")
        )

    nsdfg = state.add_nested_sdfg(inner, {}, {"a_in": None, "b_out": None})
    state.add_memlet_path(outer_me, nsdfg, memlet=dace.Memlet())
    state.add_memlet_path(
        nsdfg, outer_mx, state.add_write("A"), src_conn="a_in", memlet=dace.Memlet("A[__k, 0:J + 1, 0:I]")
    )
    state.add_memlet_path(
        nsdfg, outer_mx, state.add_write("B"), src_conn="b_out", memlet=dace.Memlet("B[__k, 0:J, 0:I]")
    )
    return sdfg


def gpu_device_maps(sdfg: dace.SDFG) -> list[tuple[bool, dace.nodes.MapEntry]]:
    """Every ``GPU_Device`` map of the hierarchy, flagged whether it sits in a NestedSDFG."""
    return [
        (sub is not sdfg, node)
        for sub in sdfg.all_sdfgs_recursive()
        for state in sub.states()
        for node in state.nodes()
        if isinstance(node, dace.nodes.MapEntry) and node.map.schedule == GPU_DEVICE
    ]


def count_gpu_device_maps(sdfg: dace.SDFG) -> tuple[int, int]:
    """``(top_level, inside_nsdfgs)`` counts of ``GPU_Device`` ``MapEntry``s."""
    nested = [in_nsdfg for in_nsdfg, _ in gpu_device_maps(sdfg)]
    return nested.count(False), nested.count(True)


def kernel_entry(sdfg: dace.SDFG) -> dace.nodes.MapEntry:
    return next(node for in_nsdfg, node in gpu_device_maps(sdfg) if not in_nsdfg)


def nested_sdfg_nodes(sdfg: dace.SDFG) -> list[dace.nodes.NestedSDFG]:
    return [
        node
        for sub in sdfg.all_sdfgs_recursive()
        for state in sub.states()
        for node in state.nodes()
        if isinstance(node, dace.nodes.NestedSDFG)
    ]


def build_nested_kernel_with_internal_inout_node() -> dace.SDFG:
    """The inner GPU map reads, bumps and rewrites ``c_io`` through an internal access node."""
    J = dace.symbol("J", dtype=dace.int32)
    sdfg = dace.SDFG("lower_nested_inout")
    sdfg.add_array("C", [K, J], dace.float64, storage=GPU_GLOBAL)
    state = sdfg.add_state("s")
    outer_me, outer_mx = state.add_map("vertical_loop", dict(__k="0:K"), schedule=GPU_DEVICE)

    inner = dace.SDFG("nested_sdfg")
    inner.add_symbol("__k", dace.int32)
    inner.add_array("c_io", [K, J], dace.float64, storage=GPU_GLOBAL)
    inner_state = inner.add_state("nested_root", is_start_block=True)
    me, mx = inner_state.add_map("horizontal_loop", dict(__j="0:J"), schedule=GPU_DEVICE)
    c_mid = inner_state.add_access("c_io")
    t1 = inner_state.add_tasklet("bump", {"i": None}, {"o": None}, "o = i + 1.0")
    t2 = inner_state.add_tasklet("bump2", {"i": None}, {"o": None}, "o = i + 2.0")
    inner_state.add_memlet_path(
        inner_state.add_read("c_io"), me, t1, dst_conn="i", memlet=dace.Memlet("c_io[__k, __j]")
    )
    inner_state.add_edge(t1, "o", c_mid, None, dace.Memlet("c_io[__k, __j]"))
    inner_state.add_edge(c_mid, None, t2, "i", dace.Memlet("c_io[__k, __j]"))
    inner_state.add_memlet_path(
        t2, mx, inner_state.add_write("c_io"), src_conn="o", memlet=dace.Memlet("c_io[__k, __j]")
    )

    nsdfg = state.add_nested_sdfg(inner, {"c_io": None}, {"c_io": None})
    state.add_memlet_path(state.add_read("C"), outer_me, nsdfg, dst_conn="c_io", memlet=dace.Memlet("C[__k, 0:J]"))
    state.add_memlet_path(nsdfg, outer_mx, state.add_write("C"), src_conn="c_io", memlet=dace.Memlet("C[__k, 0:J]"))
    return sdfg


def test_inner_kernel_with_internal_inout_node_lowers_clean():
    """Nesting an internal nontransient read/write access node leaves one valid outer kernel."""
    sdfg = build_nested_kernel_with_internal_inout_node()

    lower(sdfg)

    assert count_gpu_device_maps(sdfg) == (1, 0)


def kernel_with_directly_nested_gpu_maps(ranges: tuple[str, ...], in_nested_sdfg: bool = False) -> dace.SDFG:
    """Directly nested GPU maps write one to their owned indices, joined only by ordering memlets."""
    params = ["__k", "__j", "__i"][: len(ranges)]
    sdfg = dace.SDFG(f"direct_{len(ranges)}_{'nested' if in_nested_sdfg else 'flat'}")
    sdfg.add_array("A", [16, 32, 32][: len(ranges)], dace.float64, storage=GPU_GLOBAL)
    state = sdfg.add_state("s")
    scopes = [state.add_map(f"map{p}", {p: r}, schedule=GPU_DEVICE) for p, r in zip(params, ranges, strict=True)]
    tasklet = state.add_tasklet("w", {}, {"_v": dace.float64}, "_v = 1.0")
    state.add_memlet_path(*(entry for entry, _ in scopes), tasklet, memlet=dace.Memlet())
    state.add_memlet_path(
        tasklet,
        *(exit_node for _, exit_node in reversed(scopes)),
        state.add_write("A"),
        src_conn="_v",
        memlet=dace.Memlet(f"A[{', '.join(params)}]"),
    )
    if in_nested_sdfg:
        kernel, kernel_exit = scopes[0]
        body = StateSubgraphView(state, list(state.all_nodes_between(kernel, kernel_exit)))
        helpers.nest_state_subgraph(sdfg, state, body)
    sdfg.validate()
    return sdfg


def run_on_cpu(sdfg: dace.SDFG, **arrays: np.ndarray) -> None:
    """Run a lowered kernel on the host by selecting multicore maps and host arrays."""
    for sub in sdfg.all_sdfgs_recursive():
        for desc in sub.arrays.values():
            if desc.storage == GPU_GLOBAL:
                desc.storage = dace.dtypes.StorageType.CPU_Heap
        for state in sub.states():
            for node in state.nodes():
                if isinstance(node, dace.nodes.MapEntry) and node.map.schedule == GPU_DEVICE:
                    node.map.schedule = dace.dtypes.ScheduleType.CPU_Multicore
    sdfg(**arrays)


@pytest.mark.parametrize("in_nested_sdfg", [False, True])
def test_gpu_maps_nested_three_deep_become_one_kernel_computing_each_iteration_once(in_nested_sdfg):
    """Three direct or NestedSDFG-separated layers execute every owned index exactly once."""
    sdfg = kernel_with_directly_nested_gpu_maps(("0:16", "2:30:4", "1:7"), in_nested_sdfg)

    lower(sdfg)

    assert count_gpu_device_maps(sdfg) == (1, 0)
    assert kernel_entry(sdfg).map.params == ["__k", "__j", "__i"]
    A = np.zeros((16, 32, 32))
    run_on_cpu(sdfg, A=A)
    expected = np.zeros((16, 32, 32))
    expected[:, 2:30:4, 1:7] = 1.0
    assert np.array_equal(A, expected)


def kernel_with_ordered_neighbors(global_neighbors: bool) -> dace.SDFG:
    """An inner map between the tasklets ``before`` and ``after``, ordered by edges without data. The tasklets write
    global memory or registers."""
    sdfg = dace.SDFG("ordering_around_absorbed_map")
    for name, size in (("A", 1), ("B", 4), ("C", 1)):
        if name == "B" or global_neighbors:
            sdfg.add_array(name, [size], dace.int32, storage=GPU_GLOBAL)
        else:
            sdfg.add_scalar(name, dace.int32, storage=dace.StorageType.Register, transient=True)
    state = sdfg.add_state()
    outer, outer_exit = state.add_map("outer", {"k": "0:1"}, schedule=GPU_DEVICE)
    before = state.add_tasklet("before", {}, {"out": dace.int32}, "out = 1")
    inner, inner_exit = state.add_map("inner", {"i": "0:4"}, schedule=GPU_DEVICE)
    body = state.add_tasklet("body", {}, {"out": dace.int32}, "out = 2")
    after = state.add_tasklet("after", {}, {"out": dace.int32}, "out = 3")
    state.add_memlet_path(outer, before, memlet=dace.Memlet())
    state.add_nedge(before, inner, dace.Memlet())
    state.add_memlet_path(inner, body, memlet=dace.Memlet())
    state.add_memlet_path(body, inner_exit, state.add_write("B"), src_conn="out", memlet=dace.Memlet("B[i]"))
    state.add_nedge(inner_exit, after, dace.Memlet())
    for tasklet, name in ((before, "A"), (after, "C")):
        if global_neighbors:
            state.add_memlet_path(
                tasklet, outer_exit, state.add_write(name), src_conn="out", memlet=dace.Memlet(f"{name}[k]")
            )
        else:
            written = state.add_write(name)
            state.add_edge(tasklet, "out", written, None, dace.Memlet(f"{name}[0]"))
            state.add_nedge(written, outer_exit, dace.Memlet())
    return sdfg


def test_ordering_edges_around_an_absorbed_map_are_preserved():
    sdfg = kernel_with_ordered_neighbors(global_neighbors=False)
    lower(sdfg)
    (state,) = sdfg.states()
    guarded = next(n for n in state.nodes() if isinstance(n, dace.nodes.NestedSDFG))
    before, after = (next(n for n in state.nodes() if n.label == label) for label in ("before", "after"))
    assert any(e.data.is_empty() for e in state.edges_between(before, guarded))
    assert any(e.data.is_empty() for e in state.edges_between(guarded, after))


def test_the_kernels_of_a_split_keep_the_order_of_their_parts():
    sdfg = kernel_with_ordered_neighbors(global_neighbors=True)
    lower(sdfg)
    (state,) = sdfg.states()
    kernels = {n.label: state.entry_node(n) for n in state.nodes() if isinstance(n, dace.nodes.CodeNode)}
    before, body, after = (kernels[label] for label in ("before", "if_of_nested_inner", "after"))
    assert state.edges_between(state.exit_node(before), body) and state.edges_between(state.exit_node(body), after)


def build_inner_kernel_with_range(
    inner_range: str,
    symbol_mapping: dict[str, str] | None = None,
    param: str = "__j",
    loop_var: str | None = None,
    sequential_scope: Literal["inside", "around"] | None = None,
) -> dace.SDFG:
    """Kernel ``__k`` over ``0:K`` wrapping a NestedSDFG with one ``GPU_Device`` map ``param`` over ``inner_range``.

    With ``loop_var``, the map sits in a loop ``loop_var = 0..3`` inside the NestedSDFG. With ``sequential_scope``,
    it sits in a sequential map ``__t`` over ``0:2``, inside the NestedSDFG or around the NestedSDFG in the kernel.
    """
    symbol_mapping = {"K": "K", **(symbol_mapping or {"__k": "__k"})}
    sdfg = dace.SDFG("inner_range_kernel")
    sdfg.add_symbol("K", dace.int32)
    for value in symbol_mapping.values():
        for name in map(str, dace.symbolic.pystr_to_symbolic(value).free_symbols):
            if name not in sdfg.symbols and name != "__k":
                sdfg.add_symbol(name, dace.int32)
    sdfg.add_array("A", [K, 32], dace.float64, storage=GPU_GLOBAL)

    state = sdfg.add_state("s")
    outer_me, outer_mx = state.add_map("vertical", dict(__k="0:K"), schedule=GPU_DEVICE)

    inner = dace.SDFG("nested")
    for name in symbol_mapping:
        inner.add_symbol(name, dace.int32)
    inner.add_array("a_out", [K, 32], dace.float64, storage=GPU_GLOBAL)
    region: ControlFlowRegion = inner
    if loop_var is not None:
        region = LoopRegion("time", f"{loop_var} < 4", loop_var, f"{loop_var} = 0", f"{loop_var} = {loop_var} + 1")
        inner.add_node(region, is_start_block=True)
    inner_state = region.add_state("root", is_start_block=True)
    scopes = [inner_state.add_map("horizontal", {param: inner_range}, schedule=GPU_DEVICE)]
    if sequential_scope == "inside":
        scopes.insert(0, inner_state.add_map("seq", dict(__t="0:2"), schedule=dace.dtypes.ScheduleType.Sequential))
    tasklet = inner_state.add_tasklet("w", {}, {"_a": dace.float64}, "_a = 1.0")
    inner_state.add_memlet_path(*(entry for entry, _ in scopes), tasklet, memlet=dace.Memlet())
    inner_state.add_memlet_path(
        tasklet,
        *(exit_node for _, exit_node in reversed(scopes)),
        inner_state.add_write("a_out"),
        src_conn="_a",
        memlet=dace.Memlet(f"a_out[__k, {param}]"),
    )

    nsdfg = state.add_nested_sdfg(inner, {}, {"a_out": None}, symbol_mapping=symbol_mapping)
    kernel_scopes = [(outer_me, outer_mx)]
    if sequential_scope == "around":
        kernel_scopes.append(state.add_map("seq", dict(__t="0:2"), schedule=dace.dtypes.ScheduleType.Sequential))
    state.add_memlet_path(*(entry for entry, _ in kernel_scopes), nsdfg, memlet=dace.Memlet())
    state.add_memlet_path(
        nsdfg,
        *(exit_node for _, exit_node in reversed(kernel_scopes)),
        state.add_write("A"),
        src_conn="a_out",
        memlet=dace.Memlet("A[__k, 0:32]"),
    )
    return sdfg


def absorbed_range(sdfg: dace.SDFG, param: str) -> tuple:
    kernel = kernel_entry(sdfg)
    return kernel.map.range[kernel.map.params.index(param)]


def guard_conditions(sdfg: dace.SDFG) -> list[str]:
    """Condition strings of every ``ConditionalBlock`` in the hierarchy."""
    return [
        block.branches[0][0].as_string
        for sub in sdfg.all_sdfgs_recursive()
        for block in sub.all_control_flow_blocks()
        if isinstance(block, ConditionalBlock)
    ]


@pytest.mark.parametrize(
    "inner_range, symbol_mapping, expected",
    [
        pytest.param("5:10", None, ("5", "9"), id="lower_bound_is_not_widened_to_the_origin"),
        pytest.param(
            "0:M",
            {"__k": "__k", "M": "N", "N": "M"},
            ("0", "N - 1"),
            id="swapping_symbol_mapping_is_applied_simultaneously",
        ),
    ],
)
def test_the_absorbed_range_is_the_inner_range_as_the_kernel_sees_it(inner_range, symbol_mapping, expected):
    """A kernel must not launch iterations no inner map owns, nor read a bound through a mapping applied twice."""
    sdfg = build_inner_kernel_with_range(inner_range, symbol_mapping)
    lower(sdfg)

    begin, end, _ = absorbed_range(sdfg, "__j")
    assert (str(begin), str(end)) == expected


@pytest.mark.parametrize("nest_twice", [False, True])
def test_a_bound_naming_a_nested_scope_symbol_is_hoisted_in_the_kernel_symbols(nest_twice):
    """``M`` exists only inside the NestedSDFG(s); the hoisted bound must say the outer ``K`` it maps to."""
    sdfg = build_inner_kernel_with_range("0:M", {"__k": "__k", "M": "K"})
    if nest_twice:
        inner = nested_sdfg_nodes(sdfg)[0].sdfg
        body = inner.start_block
        helpers.nest_state_subgraph(inner, body, StateSubgraphView(body, body.nodes()))
        assert len(nested_sdfg_nodes(sdfg)) == 2
    lower(sdfg)

    begin, end, _ = absorbed_range(sdfg, "__j")
    assert (str(begin), str(end)) == ("0", "K - 1")
    assert "M" not in sdfg.free_symbols


@pytest.mark.parametrize("j_ranges", [("0:10:2", "1:10:3"), ("3:12:3", "0:6"), ("4:8", "0:10:4")])
def test_each_guard_admits_exactly_the_iterations_of_its_own_map(j_ranges):
    """Siblings share one bounding-box kernel dimension, so the guard alone keeps a body from the iterations
    only its sibling owns."""
    sdfg = build_outer_with_two_sibling_inner_gpu_kernels(j_ranges)
    lower(sdfg)

    begin, end, step = (int(x) for x in absorbed_range(sdfg, "__j"))
    launched = range(begin, end + 1, step)
    conditions = guard_conditions(sdfg)
    assert len(conditions) == 2
    for label, j_range in zip("ab", j_ranges, strict=True):
        owned_begin, owned_end, owned_step = (int(x) for x in dace.subsets.Range.from_string(j_range)[0])
        owned = list(range(owned_begin, owned_end + 1, owned_step))
        matching = [
            condition
            for condition in conditions
            if [j for j in launched if eval(condition, {"__j": j, "__i": 0, "I": 1})] == owned
        ]
        assert len(matching) == 1, (label, owned, conditions)


def test_strided_guard_offsets_from_the_whole_lower_bound_expression():
    sdfg = build_inner_kernel_with_range("N - 1:N + 10:4", {"__k": "__k", "N": "N"})
    lower(sdfg)
    A = np.zeros((1, 32))

    run_on_cpu(sdfg, A=A, K=1, N=4)

    expected = np.zeros((1, 32))
    expected[0, [3, 7, 11]] = 1.0
    assert np.array_equal(A, expected)


@pytest.mark.parametrize("inner_range, loop_var, unavailable", [("__k:__k + 4", None, "__k"), ("0:t + 1", "t", "'t'")])
def test_a_bound_the_host_cannot_evaluate_is_refused(inner_range, loop_var, unavailable):
    """The grid is sized on the host, where neither a kernel parameter nor an in-kernel loop variable exists."""
    sdfg = build_inner_kernel_with_range(inner_range, loop_var=loop_var)
    sdfg.validate()

    with pytest.raises(NotImplementedError, match=unavailable):
        lower(sdfg)


def build_inner_kernel_reusing_the_outer_param(name: str) -> dace.SDFG:
    """Kernel ``i`` writes ``B[i]``; a same-state inner kernel reuses ``i`` and writes ``A[i, j] = 10 * i + j``."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [3, 4], dace.float64, storage=GPU_GLOBAL)
    sdfg.add_array("B", [1], dace.float64, storage=GPU_GLOBAL)

    state = sdfg.add_state("s")
    outer_me, outer_mx = state.add_map("outer", dict(i="0:1"), schedule=GPU_DEVICE)
    outer_me.map.schedule = outer_me.map.schedule.replace(block_size=(32, 1, 1))
    inner_me, inner_mx = state.add_map("inner", dict(i="0:3", j="0:4"), schedule=GPU_DEVICE)

    seven = state.add_tasklet("seven", {}, {"b": dace.float64}, "b = 7.0")
    state.add_memlet_path(outer_me, seven, memlet=dace.Memlet())
    state.add_memlet_path(seven, outer_mx, state.add_write("B"), src_conn="b", memlet=dace.Memlet("B[i]"))

    index = state.add_tasklet("index", {}, {"a": dace.float64}, "a = 10 * i + j")
    state.add_memlet_path(outer_me, inner_me, index, memlet=dace.Memlet())
    state.add_memlet_path(index, inner_mx, outer_mx, state.add_write("A"), src_conn="a", memlet=dace.Memlet("A[i, j]"))
    return sdfg


def test_an_inner_param_reusing_a_kernel_param_gets_its_own_dimension():
    """The reused name appears once in the kernel params; the outer body keeps the outer index."""
    sdfg = build_inner_kernel_reusing_the_outer_param("inner_reuses_outer_param")
    lower(sdfg)

    state = sdfg.start_block
    params = kernel_entry(sdfg).map.params
    assert len(params) == 3 and len(set(params)) == 3, params
    assert params[0] == "i" and "j" in params, params
    b_write = next(e for e in state.edges() if e.data.data == "B" and isinstance(e.src, dace.nodes.Tasklet))
    assert str(b_write.data.subset) == "i", b_write.data.subset

    A, B = np.zeros((3, 4)), np.zeros(1)
    run_on_cpu(sdfg, A=A, B=B)
    assert np.array_equal(A, 10.0 * np.arange(3)[:, None] + np.arange(4)) and B[0] == 7


def test_an_inner_param_shadowing_a_nested_symbol_is_renamed():
    """The NestedSDFG binds ``j`` to the outer ``N``; the absorbed param must not inherit that binding."""
    sdfg = build_inner_kernel_with_range("0:4", {"__k": "__k", "j": "N"}, param="j")
    lower(sdfg)

    absorbed = kernel_entry(sdfg).map.params[1]
    assert absorbed != "j", kernel_entry(sdfg).map.params
    nested = next(n for n in sdfg.start_block.nodes() if isinstance(n, dace.nodes.NestedSDFG))
    assert str(nested.symbol_mapping[absorbed]) == absorbed, nested.symbol_mapping
    assert str(nested.symbol_mapping["j"]) == "N", nested.symbol_mapping


def test_a_transient_local_to_the_inner_body_moves_with_it():
    """A scalar the inner body allocates for itself crosses no map edge but must still be declared."""
    sdfg = build_inner_kernel_with_range("0:32")
    inner = nested_sdfg_nodes(sdfg)[0].sdfg
    inner.add_scalar("tmp", dace.float64, transient=True, storage=dace.dtypes.StorageType.Register)
    body = inner.start_block
    write = next(n for n in body.nodes() if isinstance(n, dace.nodes.Tasklet))
    exit_edge = body.out_edges(write)[0]
    copy = body.add_tasklet("copy", {"_in": dace.float64}, {"_out": dace.float64}, "_out = _in")
    tmp = body.add_access("tmp")
    body.add_edge(write, "_a", tmp, None, dace.Memlet("tmp[0]"))
    body.add_edge(tmp, None, copy, "_in", dace.Memlet("tmp[0]"))
    body.add_edge(copy, "_out", exit_edge.dst, exit_edge.dst_conn, exit_edge.data)
    body.remove_edge(exit_edge)
    sdfg.validate()

    lower(sdfg)

    holder = next(
        sub
        for sub in sdfg.all_sdfgs_recursive()
        for state in sub.states()
        for n in state.nodes()
        if isinstance(n, dace.nodes.AccessNode) and n.data == "tmp"
    )
    assert "tmp" in holder.arrays and holder.arrays["tmp"].transient


def test_a_sequential_map_below_the_kernel_is_not_absorbed():
    """Only ``GPU_Device`` maps are flattened; absorbing a sequential one would parallelize it."""
    sdfg = build_inner_kernel_with_range("0:32")
    inner_map = next(
        node
        for sub in sdfg.all_sdfgs_recursive()
        if sub is not sdfg
        for state in sub.states()
        for node in state.nodes()
        if isinstance(node, dace.nodes.MapEntry)
    )
    inner_map.map.schedule = dace.dtypes.ScheduleType.Sequential

    assert lower(sdfg) is None
    assert kernel_entry(sdfg).map.params == ["__k"]
    assert inner_map.map.schedule == dace.dtypes.ScheduleType.Sequential


@pytest.mark.parametrize("sequential_scope", ["inside", "around"])
def test_a_gpu_map_behind_a_sequential_map_is_absorbed(sequential_scope):
    """A sequential scope between the kernel and an inner GPU map, above or below the NestedSDFG, does not hide it."""
    sdfg = build_inner_kernel_with_range("0:32", sequential_scope=sequential_scope)

    assert lower(sdfg) == 1

    assert count_gpu_device_maps(sdfg) == (1, 0)
    assert kernel_entry(sdfg).map.params == ["__k", "__j"]


def test_sibling_bounds_carrying_an_overapproximation_are_unioned():
    """A ``SymExpr`` bound (main plus overapproximation) must not break the sibling union."""
    sdfg = build_outer_with_two_sibling_inner_gpu_kernels()
    first = next(node for in_nsdfg, node in gpu_device_maps(sdfg) if in_nsdfg)
    rng = list(first.map.range)
    rng[0] = (0, dace.symbolic.SymExpr("J", "J + 1"), 1)
    first.map.range = dace.subsets.Range(rng)

    lower(sdfg)

    begin, end, _ = absorbed_range(sdfg, "__j")
    assert begin == 0
    widest = end.approx if isinstance(end, dace.symbolic.SymExpr) else end
    assert widest == dace.symbolic.pystr_to_symbolic("J + 1"), end


# Reproducer (never remove): code beside a nested device map ran once per iteration of that map (#2259 review 4, 3)
@pytest.mark.parametrize("beside", ("before", "after"))
def test_a_kernel_with_other_writes_beside_a_nested_map_is_split(beside):
    sdfg = dace.SDFG(f"beside_{beside}")
    for name, shape in (("x", [8]), ("S", [8]), ("T", [8, 16])):
        sdfg.add_array(name, shape, dace.float64, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    device = dace.ScheduleType.GPU_Device
    entry, exit_node = state.add_map("kernel", {"i": "0:8"}, schedule=device)
    inner, inner_exit = state.add_map("inner", {"j": "0:16"}, schedule=device)
    fill = state.add_tasklet(
        "fill", {} if beside == "after" else {"s"}, {"t"}, "t = j" if beside == "after" else "t = s"
    )
    table = state.add_access("T")
    if beside == "after":
        # S[i] reads two elements that other iterations of the inner map write
        use = state.add_tasklet("use", {"a", "b"}, {"s"}, "s = a + b")
        state.add_nedge(entry, inner, dace.Memlet())
        state.add_nedge(inner, fill, dace.Memlet())
        state.add_memlet_path(fill, inner_exit, table, src_conn="t", memlet=dace.Memlet("T[i, j]"))
        for connector, index in (("a", 0), ("b", 15)):
            state.add_edge(table, None, use, connector, dace.Memlet(f"T[i, {index}]"))
        state.add_memlet_path(use, exit_node, state.add_write("S"), src_conn="s", memlet=dace.Memlet("S[i]"))
    else:
        # S[i] is accumulated once per i, not once per (i, j)
        use = state.add_tasklet("use", {"a"}, {"s"}, "s = a")
        total = state.add_access("S")
        state.add_memlet_path(state.add_read("x"), entry, use, dst_conn="a", memlet=dace.Memlet("x[i]"))
        state.add_edge(use, "s", total, None, dace.Memlet("S[i]", wcr="lambda a, b: a + b"))
        state.add_memlet_path(total, inner, fill, dst_conn="s", memlet=dace.Memlet("S[i]"))
        state.add_memlet_path(fill, inner_exit, exit_node, table, src_conn="t", memlet=dace.Memlet("T[i, j]"))
    sdfg.validate()
    LowerNestedGPUDeviceMaps().apply_pass(sdfg, {})
    sdfg.validate()
    assert sum(isinstance(n, dace.nodes.MapEntry) for n, _ in sdfg.all_nodes_recursive()) == 2
    (serial,) = (
        entry
        for entry, parent in sdfg.all_nodes_recursive()
        if isinstance(entry, dace.nodes.MapEntry)
        and any(isinstance(n, dace.nodes.Tasklet) and n.label == "use" for n in parent.scope_subgraph(entry).nodes())
    )
    assert serial.map.range.num_elements() == 8, "the code beside the map runs once per i"


# Reproducer (never remove): the device map that a library node becomes in a kernel was not lowered (#2259 review 5, 2)
@pytest.mark.parametrize("implementation", ("old", "new"))
def test_a_library_node_in_a_kernel_becomes_part_of_it(implementation):
    sdfg = dace.SDFG("fill_rows")
    sdfg.add_array("A", [8, 16], dace.float64, storage=GPU_GLOBAL)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("rows", {"i": "0:8"}, schedule=GPU_DEVICE)
    fill = FillLibraryNode("fill", value=3)
    state.add_nedge(entry, fill, dace.Memlet())
    state.add_memlet_path(
        fill,
        exit_node,
        state.add_write("A"),
        src_conn=FillLibraryNode.OUTPUT_CONNECTOR_NAME,
        memlet=dace.Memlet("A[i, 0:16]"),
    )
    with dace.config.set_temporary("compiler", "cuda", "implementation", value=implementation):
        code = "".join(obj.clean_code for obj in sdfg.generate_code())
    assert code.count("__global__") == 1 and "= blockIdx.y" in code, "one kernel over both dimensions"


def device_map(
    state: dace.SDFGState,
    param: str,
    size: int | str,
    read: str | None,
    write: str,
    around=(),
    code="b = a + 1",
    wcr=None,
):
    """A device map over ``param`` below the scopes ``around`` that computes ``write`` from ``read``, two memlets."""
    entry, exit_node = state.add_map(f"over_{param}", {param: f"0:{size}"}, schedule=GPU_DEVICE)
    tasklet = state.add_tasklet("compute", {"a"} if read else {}, {"b"}, code)
    if read:
        source = state.add_read(read.split("[")[0])
        state.add_memlet_path(
            source, *(scope[0] for scope in around), entry, tasklet, dst_conn="a", memlet=dace.Memlet(read)
        )
    else:
        state.add_memlet_path(*(scope[0] for scope in around), entry, tasklet, memlet=dace.Memlet())
    target = state.add_write(write.split("[")[0])
    memlet = dace.Memlet(write, wcr=wcr)
    state.add_memlet_path(
        tasklet, exit_node, *(scope[1] for scope in reversed(around)), target, src_conn="b", memlet=memlet
    )
    return entry, exit_node


def kernel_around(name: str, build) -> dace.SDFG:
    """A kernel over ``i`` whose body is a nested SDFG with ``A`` and ``B`` (8 x 16) and ``S`` (8), which ``build`` fills."""
    sdfg, body = dace.SDFG(name), dace.SDFG("body")
    for owner in (sdfg, body):
        for array, shape in (("A", [8, 16]), ("B", [8, 16]), ("S", [8])):
            owner.add_array(array, shape, dace.float64, storage=GPU_GLOBAL)
    body.add_symbol("i", dace.int64)
    build(body)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("kernel", {"i": "0:8"}, schedule=GPU_DEVICE)
    call = state.add_nested_sdfg(body, set("ABS"), set("ABS"), {"i": "i"})
    for array in "ABS":
        memlet = dace.Memlet.from_array(array, sdfg.arrays[array])
        state.add_memlet_path(state.add_read(array), entry, call, dst_conn=array, memlet=memlet)
        state.add_memlet_path(
            call,
            exit_node,
            state.add_write(array),
            src_conn=array,
            memlet=dace.Memlet.from_array(array, sdfg.arrays[array]),
        )
    sdfg.validate()
    return sdfg


def read_beside(body: dace.SDFG) -> None:
    """Every row is divided by its first element, which the map overwrites."""
    body.add_scalar("first", dace.float64, storage=dace.StorageType.Register, transient=True)
    load = body.add_state(is_start_block=True)
    load.add_nedge(load.add_read("A"), load.add_write("first"), dace.Memlet("A[i, 0] -> [0]"))
    divide = body.add_state_after(load)
    entry, _ = device_map(divide, "j", 16, "A[i, j]", "A[i, j]", code="b = a / v")
    tasklet = next(node for node in divide.nodes() if isinstance(node, dace.nodes.Tasklet))
    tasklet.add_in_connector("v")
    divide.add_memlet_path(divide.add_read("first"), entry, tasklet, dst_conn="v", memlet=dace.Memlet("first[0]"))


def condition_beside(body: dace.SDFG) -> None:
    """Whether a row is filled depends on an element that the map overwrites."""
    block = ConditionalBlock("is_empty")
    body.add_node(block, is_start_block=True)
    arm = ControlFlowRegion("arm", sdfg=body)
    block.add_branch(dace.properties.CodeBlock("A[i, 0] == 0"), arm)
    device_map(arm.add_state(is_start_block=True), "j", 16, None, "A[i, j]", code="b = 1")


def view_of_the_same(body: dace.SDFG) -> None:
    """The second map reads through a view what other iterations of the first one write."""
    body.add_view("V", [16], dace.float64, storage=GPU_GLOBAL)
    first = body.add_state(is_start_block=True)
    device_map(first, "j", 16, None, "A[i, j]", code="b = j")
    second = body.add_state_after(first)
    entry, _ = device_map(second, "j", 16, "V[15 - j]", "B[i, j]")
    view = next(node for node in second.data_nodes() if node.data == "V")
    second.add_edge(second.add_read("A"), None, view, "views", dace.Memlet("A[i, 0:16]"))


def loop_around(body: dace.SDFG) -> None:
    """An element belongs to another iteration of the map in the next iteration of the loop."""
    loop = LoopRegion("loop", "k < 2", "k", "k = 0", "k = k + 1")
    body.add_node(loop, is_start_block=True)
    device_map(loop.add_state(is_start_block=True), "j", 8, None, "A[i, j + k]", code="b = 10 * k + j")


def two_reductions(body: dace.SDFG) -> None:
    """A maximum of a sum is not a sum of maxima."""
    first = body.add_state(is_start_block=True)
    device_map(first, "j", 16, "A[i, j]", "S[i]", code="b = a", wcr="lambda x, y: x + y")
    device_map(body.add_state_after(first), "j", 16, "B[i, j]", "S[i]", code="b = a", wcr="lambda x, y: max(x, y)")


def other_parameters(body: dace.SDFG) -> None:
    """Each of the maps would run once per iteration of the other."""
    first = body.add_state(is_start_block=True)
    device_map(first, "j", 16, "A[i, j]", "S[i]", code="b = a", wcr="lambda x, y: x + y")
    device_map(body.add_state_after(first), "k", 8, "A[i, k]", "B[i, k]")


def loop_variable_after_the_loop(body: dace.SDFG) -> None:
    """The value of the loop variable leaves the kernel of the loop, which is not split again."""
    loop = LoopRegion("loop", "k < 4", "k", "k = 0", "k = k + 1")
    body.add_node(loop, is_start_block=True)
    body.add_symbol("k", dace.int64)
    device_map(loop.add_state(is_start_block=True), "j", 4, None, "A[i, 4 * k + j]", code="b = 1")
    after = body.add_state("after")
    body.add_edge(loop, after, dace.InterstateEdge())
    after.add_edge(after.add_tasklet("last", {}, {"o"}, "o = k"), "o", after.add_write("S"), None, dace.Memlet("S[i]"))


#: The parameters of the kernels that remain. One that cannot be split stays whole, with its map nested.
DEPENDENT = {
    read_beside: [["i", "j"]],  # A copy of the first elements comes before it
    condition_beside: [["i"]],
    view_of_the_same: [["i", "j"], ["i", "j"]],
    loop_around: [["i"]],
    two_reductions: [["i", "j"], ["i", "j"]],
    other_parameters: [["i", "j"], ["i", "k"]],
    loop_variable_after_the_loop: [["i"], ["i"]],
}


# Reproducer (never remove): such maps shared a kernel, whose threads then read or wrote in the wrong order (#2259 review 5)
@pytest.mark.parametrize("build", DEPENDENT)
def test_maps_that_depend_on_other_iterations_do_not_share_a_kernel(build):
    sdfg = kernel_around(build.__name__, build)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        LowerNestedGPUDeviceMaps().apply_pass(sdfg, {})
    sdfg.validate()
    assert [kernel.map.params for _, _, kernel in gpu_kernels(sdfg)] == DEPENDENT[build]
    if build is read_beside:
        first = [desc for owner in sdfg.all_sdfgs_recursive() for name, desc in owner.arrays.items() if name == "first"]
        assert first and all(list(desc.shape) == [8] and desc.storage == GPU_GLOBAL for desc in first)


def read_offset(body: dace.SDFG, through_scalar: bool) -> None:
    """An offset that every iteration of the kernel reads once, for all iterations of the map."""
    load, source = body.add_state(is_start_block=True), "S[i]"
    body.add_symbol("start", dace.int64)
    if through_scalar:
        body.add_scalar("v", dace.float64, storage=dace.StorageType.Register, transient=True)
        load.add_nedge(load.add_read("S"), load.add_write("v"), dace.Memlet("S[i] -> [0]"))
        source = "v"
    use = body.add_state("use")
    body.add_edge(load, use, dace.InterstateEdge(assignments={"start": source}))
    device_map(use, "j", 4, None, "A[i, start + j]", code="b = 1")


# Reproducer (never remove): a symbol that is set once was taken to change, and the split that followed cannot follow the
# symbol (#2259 review 6, 3 and 4)
@pytest.mark.parametrize("through_scalar", (False, True))
def test_a_map_with_an_offset_that_is_set_once_shares_the_kernel(through_scalar):
    assert lower(kernel_around("offset", lambda body: read_offset(body, through_scalar))) == 1


# Reproducer (never remove): fission gave a transient an element per iteration, and left the edge that reads it (#2259 review 6, 3)
def test_a_kernel_whose_control_flow_reads_a_transient_is_not_split():
    def build(body):
        read_offset(body, through_scalar=True)
        after = body.add_state_after(body.sink_nodes()[0])
        after.add_edge(
            after.add_tasklet("set", {}, {"o"}, "o = 1"), "o", after.add_write("B"), None, dace.Memlet("B[i, 0]")
        )

    with pytest.warns(UserWarning, match="cannot be split"):
        assert LowerNestedGPUDeviceMaps().apply_pass(kernel_around("control", build), {}) is None


def sum_row(body: dace.SDFG) -> dace.SDFGState:
    """The sum of row ``i`` of ``A`` in the register ``total``, computed by a device map in the returned state."""
    body.add_scalar("total", dace.float64, storage=dace.StorageType.Register, transient=True)
    clear = body.add_state(is_start_block=True)
    zero = clear.add_tasklet("clear", {}, {"o"}, "o = 0")
    clear.add_edge(zero, "o", clear.add_write("total"), None, dace.Memlet("total[0]"))
    add = body.add_state_after(clear)
    device_map(add, "j", 16, "A[i, j]", "total[0]", code="b = a", wcr="lambda x, y: x + y")
    return add


def store_row_sums(name: str) -> dace.SDFG:
    def build(body):
        store = body.add_state_after(sum_row(body))
        tasklet = store.add_tasklet("store", {"v"}, {"o"}, "o = v")
        store.add_edge(store.add_read("total"), None, tasklet, "v", dace.Memlet("total[0]"))
        store.add_edge(tasklet, "o", store.add_write("S"), None, dace.Memlet("S[i]"))

    return kernel_around(name, build)


def test_a_store_of_a_sum_is_not_in_the_kernel_of_the_sum():
    sdfg = store_row_sums("store_sum")
    lower(sdfg)
    assert len(gpu_kernels(sdfg)) > 1


def overwrite_after_a_read(body: dace.SDFG) -> None:
    """A map reads ``S[i]``, and a tasklet ordered behind it without data overwrites it."""
    state = body.add_state()
    _, over_j = device_map(state, "j", 16, "S[i]", "B[i, j]")
    tasklet = state.add_tasklet("overwrite", {}, {"s"}, "s = 100")
    state.add_nedge(over_j, tasklet, dace.Memlet())
    state.add_edge(tasklet, "s", state.add_write("S"), None, dace.Memlet("S[i]"))


def overwrite_after_a_write(body: dace.SDFG) -> None:
    """Two loops write ``B[i, :]``, ordered without data behind the first write. A map sums ``A[i, :]`` afterwards."""
    state = body.add_state()
    first, _ = device_map(state, "j", 16, "A[i, j]", "B[i, j]")
    second, _ = device_map(state, "j", 16, "A[i, j]", "B[i, j]", code="b = a + 2")
    for entry in (first, second):
        entry.map.schedule = dace.ScheduleType.Sequential
    written = state.out_edges(state.exit_node(first))[0].dst
    state.add_nedge(written, second, dace.Memlet())
    device_map(body.add_state_after(state), "j", 16, "A[i, j]", "S[i]", code="b = a", wcr="lambda x, y: x + y")


# Reproducer (never remove): fission took an edge without data for a scalar or gave it a subset (#2259 review 8, C1, C2)
@pytest.mark.parametrize("build", (overwrite_after_a_read, overwrite_after_a_write))
def test_a_kernel_with_an_edge_without_data_is_split(build):
    sdfg = kernel_around(build.__name__, build)
    lower(sdfg)
    A, B, S = np.arange(128.0).reshape(8, 16).copy(), np.zeros((8, 16)), np.arange(8.0)
    run_on_cpu(sdfg, A=A, B=B, S=S)
    if build is overwrite_after_a_read:
        assert np.array_equal(B, np.repeat(np.arange(8.0) + 1, 16).reshape(8, 16)) and (S == 100).all()
    else:
        assert np.array_equal(B, A + 2) and np.array_equal(S, np.arange(8.0) + A.sum(axis=1))


@pytest.mark.gpu
@pytest.mark.parametrize("implementation", ("old", "new"))
def test_the_sum_of_a_nested_map_is_stored(implementation):
    import cupy as cp  # Only GPU tests use CuPy

    A, S = cp.arange(128.0).reshape(8, 16), cp.zeros(8)
    with dace.config.set_temporary("compiler", "cuda", "implementation", value=implementation):
        store_row_sums(f"store_sum_{implementation}")(A=A, B=cp.zeros((8, 16)), S=S)
    assert np.array_equal(S.get(), np.arange(128.0).reshape(8, 16).sum(axis=1))


# Reproducer (never remove): the maps shared a kernel, whose threads then compared their own element with 1, not the sum (#2259 review 7)
def test_maps_do_not_share_a_kernel_that_reads_their_sum_in_private_memory():
    def build(body):
        add = sum_row(body)
        branch = ConditionalBlock("branch")
        body.add_node(branch)
        body.add_edge(add, branch, dace.InterstateEdge())
        above = ControlFlowRegion("above", sdfg=body)
        branch.add_branch(dace.properties.CodeBlock("total > 1"), above)
        device_map(above.add_state(is_start_block=True), "j", 16, None, "B[i, j]", code="b = 1")

    sdfg = kernel_around("private_sum", build)
    with pytest.warns(UserWarning, match="cannot be split"):
        assert not lower(sdfg)


# Reproducer (never remove): the arguments of a kernel that is split, but absorbs nothing, had no type (#2259 review 6, 6)
def test_the_kernels_of_a_split_have_typed_arguments():
    def build(body):
        first = body.add_state(is_start_block=True)
        set_one = first.add_tasklet("set", {}, {"o"}, "o = 1")
        first.add_edge(set_one, "o", first.add_write("S"), None, dace.Memlet("S[i]"))
        loop = LoopRegion("loop", "k < 2", "k", "k = 0", "k = k + 1")
        body.add_node(loop)
        body.add_edge(first, loop, dace.InterstateEdge())
        device_map(loop.add_state(is_start_block=True), "j", 8, None, "A[i, j + k]", code="b = 10 * k + j")

    with dace.config.set_temporary("compiler", "cuda", "implementation", value="old"):
        with pytest.warns(UserWarning, match="cannot be split"):
            code = "".join(obj.clean_code for obj in kernel_around("typed", build).generate_code())
    assert "void&" not in code and "void &" not in code


def test_a_loop_around_a_map_may_index_other_dimensions():
    """Each iteration of the map keeps its own column in every iteration of the loop."""

    def build(body):
        loop = LoopRegion("loop", "k < 8", "k", "k = 0", "k = k + 1")
        body.add_node(loop, is_start_block=True)
        device_map(loop.add_state(is_start_block=True), "j", 16, "A[k, j]", "A[k, j]")

    assert lower(kernel_around("loop_over_rows", build)) == 1


# Reproducer (never remove): what a split kernel hands on stayed in registers, which are host memory between kernels (#2259 review 5, 4)
def test_a_value_between_the_parts_of_a_split_kernel_is_in_device_memory():
    sdfg = dace.SDFG("handed_on")
    for name, shape in (("A", [8]), ("B", [8, 16]), ("C", [8])):
        sdfg.add_array(name, shape, dace.float64, storage=GPU_GLOBAL)
    sdfg.add_scalar("v", dace.float64, storage=dace.StorageType.Register, transient=True)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("kernel", {"i": "0:8"}, schedule=GPU_DEVICE)
    load, value = state.add_tasklet("load", {"a"}, {"o"}, "o = a"), state.add_access("v")
    state.add_memlet_path(state.add_read("A"), entry, load, dst_conn="a", memlet=dace.Memlet("A[i]"))
    state.add_edge(load, "o", value, None, dace.Memlet("v[0]"))
    inner, inner_exit = state.add_map("inner", {"j": "0:16"}, schedule=GPU_DEVICE)
    fill, store = (state.add_tasklet(name, {"a"}, {"o"}, "o = a") for name in ("fill", "store"))
    state.add_memlet_path(value, inner, fill, dst_conn="a", memlet=dace.Memlet("v[0]"))
    state.add_memlet_path(
        fill, inner_exit, exit_node, state.add_write("B"), src_conn="o", memlet=dace.Memlet("B[i, j]")
    )
    state.add_edge(value, None, store, "a", dace.Memlet("v[0]"))
    state.add_memlet_path(store, exit_node, state.add_write("C"), src_conn="o", memlet=dace.Memlet("C[i]"))
    lower(sdfg)
    assert len(gpu_device_maps(sdfg)) > 1, "the kernel is split"
    between = [desc for desc in sdfg.arrays.values() if desc.transient and desc.total_size != 1]
    assert between and all(desc.storage == GPU_GLOBAL for desc in between)


# Reproducer (never remove): the kernels in maps of the host were not lowered (#2259 review 5, 10)
def test_a_kernel_in_a_host_map_absorbs_its_maps():
    assert lower(kernel_in_host_map("in_host_map", 16)) == 1


def kernel_in_host_map(name: str, size: int | str) -> dace.SDFG:
    """``A[h, i, j] = 1`` in a kernel over ``i`` in a host map over ``h``, for ``j`` below ``size``."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [2, 8, 16], dace.float64, storage=GPU_GLOBAL)
    state = sdfg.add_state()
    host = state.add_map("host", {"h": "0:2"}, schedule=dace.ScheduleType.Sequential)
    kernel = state.add_map("kernel", {"i": "0:8"}, schedule=GPU_DEVICE)
    device_map(state, "j", size, None, "A[h, i, j]", (host, kernel), code="b = 1")
    return sdfg


# Reproducer (never remove): a range that names the parameter of a host map was refused, though the host knows it (last #2259 review)
def test_the_range_of_an_absorbed_map_may_name_a_host_map_parameter():
    assert lower(kernel_in_host_map("host_parameter", "h + 9")) == 1


@pytest.mark.gpu
@pytest.mark.parametrize("implementation", ("old", "new"))
def test_a_range_with_a_host_map_parameter_runs(implementation):
    import cupy as cp  # Only GPU tests use CuPy

    A = cp.zeros((2, 8, 16))
    with dace.config.set_temporary("compiler", "cuda", "implementation", value=implementation):
        kernel_in_host_map(f"host_parameter_{implementation}", "h + 9")(A=A)
    expected = np.zeros((2, 8, 16))
    expected[0, :, :9] = expected[1, :, :10] = 1
    assert np.array_equal(A.get(), expected)


if __name__ == "__main__":
    test_a_store_of_a_sum_is_not_in_the_kernel_of_the_sum()
    for generator in ("old", "new"):
        test_the_sum_of_a_nested_map_is_stored(generator)
    test_maps_do_not_share_a_kernel_that_reads_their_sum_in_private_memory()
    for builder in (overwrite_after_a_read, overwrite_after_a_write):
        test_a_kernel_with_an_edge_without_data_is_split(builder)
    for build in DEPENDENT:
        test_maps_that_depend_on_other_iterations_do_not_share_a_kernel(build)
    for scalar in (False, True):
        test_a_map_with_an_offset_that_is_set_once_shares_the_kernel(scalar)
    test_a_kernel_whose_control_flow_reads_a_transient_is_not_split()
    test_the_kernels_of_a_split_have_typed_arguments()
    test_a_loop_around_a_map_may_index_other_dimensions()
    test_a_value_between_the_parts_of_a_split_kernel_is_in_device_memory()
    test_a_kernel_in_a_host_map_absorbs_its_maps()
    test_the_range_of_an_absorbed_map_may_name_a_host_map_parameter()
    for generator in ("old", "new"):
        test_a_range_with_a_host_map_parameter_runs(generator)
        test_a_library_node_in_a_kernel_becomes_part_of_it(generator)
    for order in ("before", "after"):
        test_a_kernel_with_other_writes_beside_a_nested_map_is_split(order)
    test_inner_kernel_with_internal_inout_node_lowers_clean()
    for in_nested_sdfg in [False, True]:
        test_gpu_maps_nested_three_deep_become_one_kernel_computing_each_iteration_once(in_nested_sdfg)
    test_ordering_edges_around_an_absorbed_map_are_preserved()
    test_the_kernels_of_a_split_keep_the_order_of_their_parts()
    for inner_range, symbol_mapping, expected in [
        ("5:10", None, ("5", "9")),
        ("0:M", {"__k": "__k", "M": "N", "N": "M"}, ("0", "N - 1")),
    ]:
        test_the_absorbed_range_is_the_inner_range_as_the_kernel_sees_it(inner_range, symbol_mapping, expected)
    for nest_twice in [False, True]:
        test_a_bound_naming_a_nested_scope_symbol_is_hoisted_in_the_kernel_symbols(nest_twice)
    for j_ranges in [("0:10:2", "1:10:3"), ("3:12:3", "0:6"), ("4:8", "0:10:4")]:
        test_each_guard_admits_exactly_the_iterations_of_its_own_map(j_ranges)
    test_strided_guard_offsets_from_the_whole_lower_bound_expression()
    for inner_range, loop_var, unavailable in [("__k:__k + 4", None, "__k"), ("0:t + 1", "t", "'t'")]:
        test_a_bound_the_host_cannot_evaluate_is_refused(inner_range, loop_var, unavailable)
    test_an_inner_param_reusing_a_kernel_param_gets_its_own_dimension()
    test_an_inner_param_shadowing_a_nested_symbol_is_renamed()
    test_a_transient_local_to_the_inner_body_moves_with_it()
    test_a_sequential_map_below_the_kernel_is_not_absorbed()
    for sequential_scope in ["inside", "around"]:
        test_a_gpu_map_behind_a_sequential_map_is_absorbed(sequential_scope)
    test_sibling_bounds_carrying_an_overapproximation_are_unioned()
