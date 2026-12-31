# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for :class:`NestedGPUDeviceMapLowering`: nested ``GPU_Device`` maps become one bound-checked kernel."""

import re
from typing import Literal

import numpy as np
import pytest

import dace
from dace.libraries.standard.nodes.sync import Sync, SyncScope, has_grid_sync
from dace.sdfg.state import ConditionalBlock, LoopRegion, StateSubgraphView
from dace.transformation import helpers
from dace.transformation.passes.lower_nested_gpu_device_maps import NestedGPUDeviceMapLowering, same_iteration

GPU_DEVICE = dace.dtypes.ScheduleType.GPU_Device
GPU_GLOBAL = dace.dtypes.StorageType.GPU_Global
K = dace.symbol("K", dtype=dace.int32)


def lower(sdfg: dace.SDFG) -> int | None:
    return NestedGPUDeviceMapLowering().apply_pass(sdfg, {})


def build_outer_with_two_sibling_inner_gpu_kernels(j_ranges: tuple[str, str] = ("0:J + 1", "0:J")) -> dace.SDFG:
    """``vertical_loop (0:K)`` wrapping a NestedSDFG with sibling GPU maps over ``(j_range, 0:I)``."""
    J = dace.symbol("J", dtype=dace.int32)
    I_SIZE = dace.symbol("I", dtype=dace.int32)

    sdfg = dace.SDFG("lower_nested_gpu_maps")
    sdfg.add_array("A", [K, J + 1, I_SIZE], dace.float64, storage=GPU_GLOBAL)
    sdfg.add_array("B", [K, J, I_SIZE], dace.float64, storage=GPU_GLOBAL)

    state = sdfg.add_state("s")
    outer_me, outer_mx = state.add_map("vertical_loop", dict(__k="0:K"), schedule=GPU_DEVICE)

    inner = dace.SDFG("nested_sdfg_build_outer_with_two_sibling_inner_gpu_kernels")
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


def test_pass_flattens_nested_gpu_kernels_validates_clean():
    """The kernel gains the inner params, the inner maps disappear, and each guarded body binds ``__k``."""
    sdfg = build_outer_with_two_sibling_inner_gpu_kernels()
    assert count_gpu_device_maps(sdfg) == (1, 2)

    assert NestedGPUDeviceMapLowering().apply_pass(sdfg, {}) == 2

    assert count_gpu_device_maps(sdfg) == (1, 0)
    assert set(kernel_entry(sdfg).map.params) >= {"__j", "__i"}, kernel_entry(sdfg).map.params
    guarded = [n for n in nested_sdfg_nodes(sdfg) if n.label.startswith("if_of_nested_")]
    assert len(guarded) == 2, [n.label for n in guarded]
    for node in guarded:
        assert "__k" in node.symbol_mapping, (node.label, sorted(node.symbol_mapping))
    sdfg.validate()


def build_nested_kernel_with_internal_inout_node() -> dace.SDFG:
    """Kernel wrapping a NestedSDFG whose inner GPU map reads, bumps and rewrites ``c_io`` through an
    internal non-transient access node: ``c_read -> map -> t1 -> c_mid -> t2 -> map -> c_write``."""
    J = dace.symbol("J", dtype=dace.int32)

    sdfg = dace.SDFG("lower_nested_inout")
    sdfg.add_array("C", [K, J], dace.float64, storage=GPU_GLOBAL)

    state = sdfg.add_state("s")
    outer_me, outer_mx = state.add_map("vertical_loop", dict(__k="0:K"), schedule=GPU_DEVICE)

    inner = dace.SDFG("nested_sdfg_build_nested_kernel_with_internal_inout_node")
    inner.add_symbol("__k", dace.int32)
    inner.add_array("c_io", [K, J], dace.float64, storage=GPU_GLOBAL)
    inner_state = inner.add_state("nested_root", is_start_block=True)

    me, mx = inner_state.add_map("horizontal_loop", dict(__j="0:J"), schedule=GPU_DEVICE)
    c_read = inner_state.add_read("c_io")
    c_mid = inner_state.add_access("c_io")
    c_write = inner_state.add_write("c_io")
    t1 = inner_state.add_tasklet("bump", {"i": None}, {"o": None}, "o = i + 1.0")
    t2 = inner_state.add_tasklet("bump2", {"i": None}, {"o": None}, "o = i + 2.0")
    inner_state.add_memlet_path(c_read, me, t1, dst_conn="i", memlet=dace.Memlet("c_io[__k, __j]"))
    inner_state.add_edge(t1, "o", c_mid, None, dace.Memlet("c_io[__k, __j]"))
    inner_state.add_edge(c_mid, None, t2, "i", dace.Memlet("c_io[__k, __j]"))
    inner_state.add_memlet_path(t2, mx, c_write, src_conn="o", memlet=dace.Memlet("c_io[__k, __j]"))

    nsdfg = state.add_nested_sdfg(inner, {"c_io": None}, {"c_io": None})
    state.add_memlet_path(state.add_read("C"), outer_me, nsdfg, dst_conn="c_io", memlet=dace.Memlet("C[__k, 0:J]"))
    state.add_memlet_path(nsdfg, outer_mx, state.add_write("C"), src_conn="c_io", memlet=dace.Memlet("C[__k, 0:J]"))
    return sdfg


def test_inner_kernel_with_internal_inout_node_lowers_clean():
    """An internal inout node of a non-transient array is nested by data name, not as an ``AccessNode`` leaking
    into the NestedSDFG connectors."""
    sdfg = build_nested_kernel_with_internal_inout_node()

    NestedGPUDeviceMapLowering().apply_pass(sdfg, {})

    assert count_gpu_device_maps(sdfg) == (1, 0)
    for node in nested_sdfg_nodes(sdfg):
        for conn in [*node.in_connectors, *node.out_connectors]:
            assert isinstance(conn, str), conn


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

    inner = dace.SDFG("nested_build_inner_kernel_with_range")
    for name in symbol_mapping:
        inner.add_symbol(name, dace.int32)
    inner.add_array("a_out", [K, 32], dace.float64, storage=GPU_GLOBAL)
    region = inner
    if loop_var is not None:
        region = dace.sdfg.state.LoopRegion(
            "time", f"{loop_var} < 4", loop_var, f"{loop_var} = 0", f"{loop_var} = {loop_var} + 1"
        )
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


def guard_conditions(sdfg: dace.SDFG) -> dict[str, str]:
    """Condition string of every ``ConditionalBlock`` in the hierarchy, by block label."""
    return {
        block.label: block.branches[0][0].as_string
        for sub in sdfg.all_sdfgs_recursive()
        for block in sub.all_control_flow_blocks()
        if isinstance(block, ConditionalBlock)
    }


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
    NestedGPUDeviceMapLowering().apply_pass(sdfg, {})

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
    NestedGPUDeviceMapLowering().apply_pass(sdfg, {})

    begin, end, _ = absorbed_range(sdfg, "__j")
    assert (str(begin), str(end)) == ("0", "K - 1")
    assert "M" not in sdfg.free_symbols


@pytest.mark.parametrize("inner_range, has_step_term", [("0:10:2", True), ("0:10", False)])
def test_bound_check_checks_the_step_only_of_a_strided_range(inner_range, has_step_term):
    """A strided map must not let the iterations it skips into its body; a unit step needs no check."""
    sdfg = build_inner_kernel_with_range(inner_range)
    NestedGPUDeviceMapLowering().apply_pass(sdfg, {})

    (condition,) = guard_conditions(sdfg).values()
    assert ("% 2" in condition) == has_step_term, condition


@pytest.mark.parametrize("j_ranges", [("0:10:2", "1:10:3"), ("3:12:3", "0:6"), ("4:8", "0:10:4")])
def test_each_guard_admits_exactly_the_iterations_of_its_own_map(j_ranges):
    """Siblings share one bounding-box kernel dimension, so the guard alone keeps a body from the iterations
    only its sibling owns."""
    sdfg = build_outer_with_two_sibling_inner_gpu_kernels(j_ranges)
    NestedGPUDeviceMapLowering().apply_pass(sdfg, {})

    begin, end, step = (int(x) for x in absorbed_range(sdfg, "__j"))
    launched = range(begin, end + 1, step)
    conditions = guard_conditions(sdfg)
    for label, j_range in zip("ab", j_ranges, strict=True):
        owned_begin, owned_end, owned_step = (int(x) for x in dace.subsets.Range.from_string(j_range)[0])
        condition = conditions[f"bound_check_horizontal_loop_{label}"]
        admitted = [j for j in launched if eval(condition, {"__j": j, "__i": 0, "I": 1})]
        assert admitted == list(range(owned_begin, owned_end + 1, owned_step)), (label, condition, admitted)


def test_ordering_edges_around_an_absorbed_map_are_preserved():
    sdfg = dace.SDFG("ordering_around_absorbed_map")
    for name, size in (("A", 1), ("B", 4), ("C", 1)):
        sdfg.add_array(name, [size], dace.int32, storage=GPU_GLOBAL)
    state = sdfg.add_state()
    outer, outer_exit = state.add_map("outer", {"k": "0:1"}, schedule=GPU_DEVICE)
    before = state.add_tasklet("before", {}, {"out": dace.int32}, "out = 1")
    inner, inner_exit = state.add_map("inner", {"i": "0:4"}, schedule=GPU_DEVICE)
    body = state.add_tasklet("body", {}, {"out": dace.int32}, "out = 2")
    after = state.add_tasklet("after", {}, {"out": dace.int32}, "out = 3")
    state.add_memlet_path(outer, before, memlet=dace.Memlet())
    state.add_memlet_path(before, outer_exit, state.add_write("A"), src_conn="out", memlet=dace.Memlet("A[k]"))
    state.add_nedge(before, inner, dace.Memlet())
    state.add_memlet_path(inner, body, memlet=dace.Memlet())
    state.add_memlet_path(body, inner_exit, state.add_write("B"), src_conn="out", memlet=dace.Memlet("B[i]"))
    state.add_nedge(inner_exit, after, dace.Memlet())
    state.add_memlet_path(after, outer_exit, state.add_write("C"), src_conn="out", memlet=dace.Memlet("C[k]"))

    lower(sdfg)

    guarded = next(n for n in state.nodes() if isinstance(n, dace.nodes.NestedSDFG))
    assert any(e.data.is_empty() for e in state.edges_between(before, guarded))
    assert any(e.data.is_empty() for e in state.edges_between(guarded, after))


def test_strided_guard_offsets_from_the_whole_lower_bound_expression():
    sdfg = build_inner_kernel_with_range("N - 1:N + 10:4", {"__k": "__k", "N": "N"})
    lower(sdfg)
    A = np.zeros((1, 32))

    run_on_cpu(sdfg, A=A, K=1, N=4)

    expected = np.zeros((1, 32))
    expected[0, [3, 7, 11]] = 1.0
    assert np.array_equal(A, expected)


@pytest.mark.parametrize("read, written", [(None, "S[0]"), ("S[j + 1]", "S[j]")])
def test_a_map_that_does_not_own_its_elements_is_not_merged(read: str | None, written: str):
    """Two iterations of the merged kernel would write one element, or one would read what another writes."""
    sdfg = dace.SDFG("unowned_elements")
    sdfg.add_array("S", [5], dace.int32, storage=GPU_GLOBAL)
    state = sdfg.add_state()
    inner, inner_exit = state.add_map("inner", {"j": "0:4"}, schedule=GPU_DEVICE)
    body = state.add_tasklet("body", {"a"} if read else {}, {"out": dace.int32}, "out = 2")
    if read:
        state.add_memlet_path(state.add_read("S"), inner, body, dst_conn="a", memlet=dace.Memlet(read))
    else:
        state.add_memlet_path(inner, body, memlet=dace.Memlet())
    state.add_memlet_path(body, inner_exit, state.add_write("S"), src_conn="out", memlet=dace.Memlet(written))

    assert not same_iteration([(state, inner)])


def test_a_device_map_mixing_static_and_dynamic_thread_block_maps_is_refused():
    """A block-strided loop would run the dynamic thread-block map in every thread of the block."""
    sdfg = persistent_kernel(tiled=True)
    state = sdfg.start_state
    device = strided_map(sdfg)
    sdfg.add_array("R", [2], dace.int64, storage=GPU_GLOBAL)
    dynamic, dynamic_exit = state.add_map("dyn", {"k": "lo:hi"}, schedule=dace.dtypes.ScheduleType.GPU_ThreadBlock)
    dynamic.add_in_connector("lo")
    dynamic.add_in_connector("hi")
    reader = state.add_read("R")
    state.add_memlet_path(reader, kernel_of(sdfg), device, dynamic, dst_conn="lo", memlet=dace.Memlet("R[0]"))
    state.add_memlet_path(reader, kernel_of(sdfg), device, dynamic, dst_conn="hi", memlet=dace.Memlet("R[1]"))
    state.add_nedge(dynamic, dynamic_exit, dace.Memlet())
    state.add_nedge(dynamic_exit, state.exit_node(device), dace.Memlet())
    with pytest.raises(NotImplementedError, match="static and dynamic"):
        lower(sdfg)


def test_the_thread_index_is_linear_over_a_multidimensional_block():
    """Every thread of a 2D or 3D block takes its own iterations, not only the threads of its first row."""
    sdfg = persistent_kernel(tiled=False)
    lower(sdfg)
    codes = [
        n.code.as_string
        for n, _ in sdfg.all_nodes_recursive()
        if isinstance(n, dace.nodes.Tasklet) and n.label == "persistent_ids"
    ]
    assert "threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z)" in codes[0]
    assert "blockDim.x * blockDim.y * blockDim.z" in codes[0]


def test_a_descending_inner_map_is_refused_not_silently_lowered():
    """``Map.validate`` rejects negative steps, so an inner map walking downward never reaches a guard that would
    admit none of its iterations."""
    sdfg = build_inner_kernel_with_range("9:-1:-1")

    with pytest.raises(dace.sdfg.InvalidSDFGError, match="negative step"):
        NestedGPUDeviceMapLowering().apply_pass(sdfg, {})


def kernel_with_directly_nested_gpu_maps(ranges: tuple[str, ...], in_nested_sdfg: bool = False) -> dace.SDFG:
    """``GPU_Device`` maps over ``ranges`` nested straight in each other's scope, writing ``A[k, j, i] = 1``.

    The maps are joined only by empty memlets, which carry ordering rather than data. With ``in_nested_sdfg``, every
    map below the outermost one sits in a NestedSDFG.
    """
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
    """Run a lowered kernel on the host: every ``GPU_Device`` map becomes multicore and every array host memory."""
    for sub in sdfg.all_sdfgs_recursive():
        for desc in sub.arrays.values():
            if desc.storage == GPU_GLOBAL:
                desc.storage = dace.dtypes.StorageType.CPU_Heap
        for state in sub.states():
            for node in state.nodes():
                if isinstance(node, dace.nodes.MapEntry) and node.map.schedule == GPU_DEVICE:
                    node.map.schedule = dace.dtypes.ScheduleType.CPU_Multicore
    sdfg(**arrays)


def test_directly_nested_gpu_map_lowers_without_detaching_its_body():
    """The ordering edge into the inner scope must be re-anchored, not dropped with the map."""
    sdfg = kernel_with_directly_nested_gpu_maps(("0:16", "0:32"))
    NestedGPUDeviceMapLowering().apply_pass(sdfg, {})

    assert count_gpu_device_maps(sdfg) == (1, 0)
    assert set(kernel_entry(sdfg).map.params) == {"__k", "__j"}, kernel_entry(sdfg).map.params
    state = next(iter(sdfg.states()))
    body = next(n for n in state.nodes() if isinstance(n, dace.nodes.NestedSDFG))
    assert state.in_degree(body) > 0, "the guarded body was detached from the kernel scope"


@pytest.mark.parametrize("in_nested_sdfg", [False, True])
def test_gpu_maps_nested_three_deep_become_one_kernel_computing_each_iteration_once(in_nested_sdfg):
    """Every layer is absorbed into the outermost kernel, whether the inner maps are direct or behind a NestedSDFG."""
    sdfg = kernel_with_directly_nested_gpu_maps(("0:16", "2:30:4", "1:7"), in_nested_sdfg)

    NestedGPUDeviceMapLowering().apply_pass(sdfg, {})

    assert count_gpu_device_maps(sdfg) == (1, 0)
    assert kernel_entry(sdfg).map.params == ["__k", "__j", "__i"]
    A = np.zeros((16, 32, 32))
    run_on_cpu(sdfg, A=A)
    expected = np.zeros((16, 32, 32))
    expected[:, 2:30:4, 1:7] = 1.0
    assert np.array_equal(A, expected)


@pytest.mark.parametrize("in_nested_sdfg", [False, True])
def test_a_deeper_bound_naming_an_enclosing_map_param_is_refused(in_nested_sdfg):
    """A triangular nest has no rectangular grid: ``__i in 0:__j`` cannot be sized where the kernel is launched."""
    sdfg = kernel_with_directly_nested_gpu_maps(("0:16", "0:32", "0:__j"), in_nested_sdfg)

    with pytest.raises(NotImplementedError, match="__j"):
        NestedGPUDeviceMapLowering().apply_pass(sdfg, {})


@pytest.mark.parametrize("inner_range, loop_var, unavailable", [("__k:__k + 4", None, "__k"), ("0:t + 1", "t", "'t'")])
def test_a_bound_the_host_cannot_evaluate_is_refused(inner_range, loop_var, unavailable):
    """The grid is sized on the host, where neither a kernel parameter nor an in-kernel loop variable exists."""
    sdfg = build_inner_kernel_with_range(inner_range, loop_var=loop_var)
    sdfg.validate()

    with pytest.raises(NotImplementedError, match=unavailable):
        NestedGPUDeviceMapLowering().apply_pass(sdfg, {})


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
    NestedGPUDeviceMapLowering().apply_pass(sdfg, {})

    state = next(iter(sdfg.states()))
    params = kernel_entry(sdfg).map.params
    assert len(params) == 3 and len(set(params)) == 3, params
    assert params[0] == "i" and "j" in params, params
    b_write = next(e for e in state.edges() if e.data.data == "B" and isinstance(e.src, dace.nodes.Tasklet))
    assert str(b_write.data.subset) == "i", b_write.data.subset


def test_the_flattened_kernel_declares_each_index_once():
    """nvcc rejects a second declaration of one index name in a kernel scope."""
    sdfg = build_inner_kernel_reusing_the_outer_param("inner_reuses_outer_param_codegen")
    NestedGPUDeviceMapLowering().apply_pass(sdfg, {})
    code = "".join(obj.clean_code for obj in sdfg.generate_code() if obj.title == "CUDA")

    kernel = code.split("__global__ void")[1].split("DACE_EXPORTED")[0]
    declared = re.findall(r"\bint\s+(\w+)\s*=", kernel)
    assert declared.count("i") == 1 and declared.count("j") == 1, declared


@pytest.mark.gpu
def test_the_flattened_kernel_computes_both_indices():
    """Outer and inner writes each land at their own index."""
    import cupy  # Only present on GPU runners.

    sdfg = build_inner_kernel_reusing_the_outer_param("inner_reuses_outer_param_run")
    NestedGPUDeviceMapLowering().apply_pass(sdfg, {})
    A = cupy.zeros((3, 4), dtype=cupy.float64)
    B = cupy.zeros((1,), dtype=cupy.float64)

    sdfg(A=A, B=B)

    expected = np.array([[0.0, 1.0, 2.0, 3.0], [10.0, 11.0, 12.0, 13.0], [20.0, 21.0, 22.0, 23.0]])
    assert np.array_equal(cupy.asnumpy(A), expected)
    assert cupy.asnumpy(B).tolist() == [7.0]


def test_an_inner_param_shadowing_a_nested_symbol_is_renamed():
    """The NestedSDFG binds ``j`` to the outer ``N``; the absorbed param must not inherit that binding."""
    sdfg = build_inner_kernel_with_range("0:4", {"__k": "__k", "j": "N"}, param="j")
    NestedGPUDeviceMapLowering().apply_pass(sdfg, {})

    absorbed = kernel_entry(sdfg).map.params[1]
    assert absorbed != "j", kernel_entry(sdfg).map.params
    nested = next(n for n in next(iter(sdfg.states())).nodes() if isinstance(n, dace.nodes.NestedSDFG))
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

    NestedGPUDeviceMapLowering().apply_pass(sdfg, {})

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

    assert NestedGPUDeviceMapLowering().apply_pass(sdfg, {}) is None
    assert kernel_entry(sdfg).map.params == ["__k"]
    assert inner_map.map.schedule == dace.dtypes.ScheduleType.Sequential


@pytest.mark.parametrize("sequential_scope", ["inside", "around"])
def test_a_gpu_map_behind_a_sequential_map_is_absorbed(sequential_scope):
    """A sequential scope between the kernel and an inner GPU map, above or below the NestedSDFG, does not hide it."""
    sdfg = build_inner_kernel_with_range("0:32", sequential_scope=sequential_scope)

    assert NestedGPUDeviceMapLowering().apply_pass(sdfg, {}) == 1

    assert count_gpu_device_maps(sdfg) == (1, 0)
    assert kernel_entry(sdfg).map.params == ["__k", "__j"]


def test_sibling_bounds_carrying_an_overapproximation_are_unioned():
    """A ``SymExpr`` bound (main plus overapproximation) must not break the sibling union."""
    sdfg = build_outer_with_two_sibling_inner_gpu_kernels()
    first = next(node for in_nsdfg, node in gpu_device_maps(sdfg) if in_nsdfg)
    rng = list(first.map.range)
    rng[0] = (0, dace.symbolic.SymExpr("J", "J + 1"), 1)
    first.map.range = dace.subsets.Range(rng)

    NestedGPUDeviceMapLowering().apply_pass(sdfg, {})

    begin, end, _ = absorbed_range(sdfg, "__j")
    assert begin == 0
    widest = end.approx if isinstance(end, dace.symbolic.SymExpr) else end
    assert widest == dace.symbolic.pystr_to_symbolic("J + 1"), end


# Persistent kernels ###################################################################################################

GPU_PERSISTENT = dace.dtypes.ScheduleType.GPU_Persistent
N = dace.symbol("N", dtype=dace.int64)


def persistent_kernel(tiled: bool) -> dace.SDFG:
    """A persistent kernel whose device map doubles ``A``, tiled into thread-block maps or not."""
    sdfg = dace.SDFG(f"persistent_{'tiled' if tiled else 'flat'}")
    sdfg.add_array("A", [N], dace.float64, storage=GPU_GLOBAL)
    state = sdfg.add_state()
    kernel_entry, kernel_exit = state.add_map("kernel", {"ignore": "0:1"}, schedule=GPU_PERSISTENT)
    if tiled:
        device = state.add_map("device", {"t": "0:N:32"}, schedule=GPU_DEVICE)
        block = state.add_map("block", {"i": "t:t + 32"}, schedule=dace.dtypes.ScheduleType.GPU_ThreadBlock)
        scopes = [kernel_entry, device[0], block[0]], [block[1], device[1], kernel_exit]
    else:
        device = state.add_map("device", {"i": "0:N"}, schedule=GPU_DEVICE)
        scopes = [kernel_entry, device[0]], [device[1], kernel_exit]
    tasklet = state.add_tasklet("double", {"a"}, {"b"}, "b = 2 * a")
    state.add_memlet_path(state.add_read("A"), *scopes[0], tasklet, dst_conn="a", memlet=dace.Memlet("A[i]"))
    state.add_memlet_path(tasklet, *scopes[1], state.add_write("A"), src_conn="b", memlet=dace.Memlet("A[i]"))
    return sdfg


def kernel_of(sdfg: dace.SDFG) -> dace.nodes.MapEntry:
    return next(
        n
        for n, _ in sdfg.all_nodes_recursive()
        if isinstance(n, dace.nodes.MapEntry) and n.map.schedule == GPU_PERSISTENT
    )


def strided_map(sdfg: dace.SDFG) -> dace.nodes.MapEntry:
    return next(
        n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry) and n.map.label == "device"
    )


def test_a_lowered_persistent_kernel_is_not_lowered_again():
    """Its grid barriers are Sync nodes, which is how the pass knows it lowered the kernel."""
    sdfg = persistent_kernel(False)
    assert lower(sdfg) == 1
    assert lower(sdfg) is None


@pytest.mark.parametrize("tiled", [False, True])
def test_a_device_map_of_a_persistent_kernel_becomes_a_grid_stride_loop(tiled: bool):
    sdfg = persistent_kernel(tiled)
    assert lower(sdfg) == 1
    kernel = kernel_of(sdfg)
    assert has_grid_sync(next(s for s in sdfg.states() if kernel in s.nodes()), kernel)
    loop = strided_map(sdfg)
    assert loop.map.schedule == dace.dtypes.ScheduleType.Sequential
    first, _, step = loop.map.range[0]
    blk, nblk, tid, nthr = (dace.symbolic.pystr_to_symbolic(f"__dace_{k}") for k in ("blk", "nblk", "tid", "nthr"))
    if tiled:
        # Each iteration is one tile, which the thread-block map spreads over the threads of a block
        assert (first, step) == (32 * blk, 32 * nblk)
    else:
        assert (first, step) == (blk * nthr + tid, nblk * nthr)
    # A grid barrier ends every state of the kernel body
    syncs = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, Sync)]
    assert syncs and all(s.scope == SyncScope.GRID for s in syncs)


@dace.program
def row_sums(R: dace.int64[N + 1], A: dace.float64[K], b: dace.float64[N]):
    for ignore in dace.map[0:1]:
        for i in dace.map[0:N]:

            @dace.map(_[R[i] : R[i + 1]])
            def accumulate(j):
                a << A[j]
                out >> b(1, lambda x, y: x + y)[i]
                out = a


def test_a_thread_block_map_with_a_dynamic_range_runs_in_each_thread_of_a_thread_strided_loop():
    """Codegen runs such a thread-block map sequentially, so every thread takes its own device-map iterations."""
    sdfg = row_sums.to_sdfg()
    sdfg.apply_gpu_transformations()
    for state in sdfg.states():
        for node in state.nodes():
            if isinstance(node, dace.nodes.MapEntry):
                outermost = state.entry_node(node) is None
                node.map.schedule = GPU_PERSISTENT if outermost else dace.dtypes.ScheduleType.Default
    dace.sdfg.infer_types.set_default_schedule_and_storage_types(sdfg, None)
    lower(sdfg)
    loop = next(
        n
        for n, _ in sdfg.all_nodes_recursive()
        if isinstance(n, dace.nodes.MapEntry)
        and n.map.schedule == dace.dtypes.ScheduleType.Sequential
        and "i" in n.map.params
    )
    first, _, step = loop.map.range[0]
    blk, nblk, tid, nthr = (dace.symbolic.pystr_to_symbolic(f"__dace_{k}") for k in ("blk", "nblk", "tid", "nthr"))
    assert (first, step) == (blk * nthr + tid, nblk * nthr)
    tblock_maps = [
        n
        for n, _ in sdfg.all_nodes_recursive()
        if isinstance(n, dace.nodes.MapEntry) and n.map.schedule == dace.dtypes.ScheduleType.GPU_ThreadBlock
    ]
    assert not tblock_maps


def persistent_kernel_with_flag(scalar: bool = False) -> dace.SDFG:
    """A persistent kernel that doubles ``A`` in a device map and raises a global flag outside it."""
    sdfg = persistent_kernel(tiled=False)
    if scalar:
        sdfg.add_scalar("flag", dace.int32, storage=GPU_GLOBAL)
    else:
        sdfg.add_array("flag", [1], dace.int32, storage=GPU_GLOBAL)
    state = sdfg.start_state
    kernel = kernel_of(sdfg)
    exit_ = state.exit_node(kernel)
    tasklet = state.add_tasklet("raise_flag", {}, {"f"}, "f = 1")
    state.add_nedge(kernel, tasklet, dace.Memlet())
    state.add_memlet_path(tasklet, exit_, state.add_write("flag"), src_conn="f", memlet=dace.Memlet("flag[0]"))
    return sdfg


def test_a_persistent_kernel_writes_global_memory_outside_its_maps_from_one_thread():
    """The map-free parts run where codegen would run them: global writes on one thread, register updates on all."""
    sdfg = persistent_kernel_with_flag()
    sdfg.validate()
    lower(sdfg)
    guards = [
        condition.as_string
        for region in sdfg.all_control_flow_regions(recursive=True)
        if isinstance(region, ConditionalBlock)
        for condition, _ in region.branches
    ]
    expected = dace.symbolic.pystr_to_symbolic("(__dace_blk == 0) and (__dace_tid == 0)")
    assert [dace.symbolic.pystr_to_symbolic(g) for g in guards] == [expected], guards


@pytest.mark.old_gpu_codegen_only  # GPU_Persistent kernels: not supported by the experimental CUDA codegen
def test_a_lowered_persistent_kernel_waits_for_the_grid_only_at_its_sync_nodes():
    """A barrier inside the guard of the one thread that writes the flag would wait forever for the other threads."""
    sdfg = persistent_kernel_with_flag()
    syncs = "cooperative_groups::this_grid().sync();"
    code = "\n".join(c.clean_code for c in sdfg.generate_code())
    lower(sdfg)
    sync_nodes = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, Sync)]
    assert code.count(syncs) == len(sync_nodes) > 0, code


@pytest.mark.old_gpu_codegen_only  # GPU_Persistent kernels: not supported by the experimental CUDA codegen
@pytest.mark.parametrize("scalar", [False, True])
def test_a_persistent_kernel_promises_no_exclusive_access_to_what_it_writes(scalar: bool):
    """The threads of the kernel read the flag another thread raised: under ``__restrict__`` nvcc kept the value from
    before the barrier, and a loop over the flag never ended."""
    code = "\n".join(c.clean_code for c in persistent_kernel_with_flag(scalar).generate_code() if c.language == "cu")
    assert re.search(r"int\s*\*\s*flag\b", code), code
    assert not re.search(r"__restrict__\s*flag\b", code), code


@pytest.mark.old_gpu_codegen_only  # GPU_Persistent kernels: not supported by the experimental CUDA codegen
@pytest.mark.gpu
@pytest.mark.parametrize("tiled", [False, True])
def test_the_lowered_persistent_kernel_computes_each_element_once(tiled: bool):
    import cupy  # Only present on GPU runners.

    sdfg = persistent_kernel(tiled)
    sdfg.name = f"persistent_numeric_{'tiled' if tiled else 'flat'}"
    a = cupy.arange(1000, dtype=cupy.float64)
    expected = 2 * cupy.asnumpy(a)
    sdfg(A=a, N=a.size)
    assert np.array_equal(cupy.asnumpy(a), expected)


# Reproducer (never remove): the kernel index has 64 bits, the thread body declared it as int32 (persistent_map_cudatest)
@pytest.mark.old_gpu_codegen_only  # dynamic GPU_ThreadBlock maps: not supported by the experimental CUDA codegen
def test_a_dynamic_map_in_a_persistent_kernel_generates_code():
    H, W = dace.symbol("H"), dace.symbol("W")

    @dace.program
    def increment(a: dace.float32[H, W]):
        for block in dace.map[0:1]:
            for i in dace.map[0:H]:
                for j in dace.map[0:W]:
                    a[i, j] += 1

    sdfg = increment.to_sdfg()
    sdfg.apply_gpu_transformations()
    schedules = {
        "block": dace.ScheduleType.GPU_Persistent,
        "i": dace.ScheduleType.GPU_Device,
        "j": dace.ScheduleType.GPU_ThreadBlock(dynamic=True),
    }
    for node, parent in sdfg.all_nodes_recursive():
        if isinstance(node, dace.nodes.MapEntry) and node.map.params[0] in schedules:
            node.map.schedule = schedules[node.map.params[0]]
    with dace.config.set_temporary("compiler", "cuda", "backend", value="cuda"):
        assert "DynamicMap" in "".join(unit.code for unit in sdfg.generate_code())


def build_body_that_binds_the_absorbed_param(binder: Literal["map", "loop", "assignment"]) -> dace.SDFG:
    """A kernel over ``i`` whose NestedSDFG binds ``j`` in ``binder`` and then sums ``A[i, :]`` into ``S[i]`` in a
    device map over ``j``; before that it writes ``B[i, :] = A[i, :] + 2``, or ``B[i, 3]`` for ``assignment``."""
    sdfg, body = dace.SDFG(f"binds_the_absorbed_param_{binder}"), dace.SDFG("body")
    shapes = {"A": [8, 16], "B": [8, 16], "S": [8]}
    for owner in (sdfg, body):
        for name, shape in shapes.items():
            owner.add_array(name, shape, dace.float64, storage=GPU_GLOBAL)
    body.add_symbol("i", dace.int32)

    def add_two(state: dace.SDFGState, *scope: dace.nodes.Node) -> None:
        tasklet = state.add_tasklet("add_two", {"a"}, {"b"}, "b = a + 2")
        state.add_memlet_path(state.add_read("A"), *scope[:1], tasklet, dst_conn="a", memlet=dace.Memlet("A[i, j]"))
        state.add_memlet_path(tasklet, *scope[1:], state.add_write("B"), src_conn="b", memlet=dace.Memlet("B[i, j]"))

    if binder == "map":
        first = body.add_state("first", is_start_block=True)
        add_two(first, *first.add_map("over_j", dict(j="0:16"), schedule=dace.dtypes.ScheduleType.Sequential))
    elif binder == "loop":
        first = LoopRegion("over_j", "j < 16", "j", "j = 0", "j = j + 1")
        body.add_node(first, is_start_block=True)
        add_two(first.add_state(is_start_block=True))
    else:
        start = body.add_state("start", is_start_block=True)
        first = body.add_state("first")
        body.add_edge(start, first, dace.InterstateEdge(assignments={"j": "3"}))
        add_two(first)

    total = body.add_state_after(first, "total")
    entry, exit_node = total.add_map("sum_j", dict(j="0:16"), schedule=GPU_DEVICE)
    to_sum = total.add_tasklet("copy", {"a"}, {"s"}, "s = a")
    total.add_memlet_path(total.add_read("A"), entry, to_sum, dst_conn="a", memlet=dace.Memlet("A[i, j]"))
    total.add_memlet_path(
        to_sum, exit_node, total.add_write("S"), src_conn="s", memlet=dace.Memlet("S[i]", wcr="lambda x, y: x + y")
    )

    state = sdfg.add_state("s")
    outer_me, outer_mx = state.add_map("kernel", dict(i="0:8"), schedule=GPU_DEVICE)
    call = state.add_nested_sdfg(body, dict.fromkeys(shapes), dict.fromkeys(shapes), {"i": "i"})
    for name in shapes:
        whole = dace.Memlet.from_array(name, sdfg.arrays[name])
        state.add_memlet_path(state.add_read(name), outer_me, call, dst_conn=name, memlet=whole)
        state.add_memlet_path(
            call, outer_mx, state.add_write(name), src_conn=name, memlet=dace.Memlet.from_array(name, sdfg.arrays[name])
        )
    return sdfg


def expected_of_the_binding_body(binder: str, A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    B = np.zeros_like(A)
    columns = [3] if binder == "assignment" else list(range(A.shape[1]))
    B[:, columns] = A[:, columns] + 2
    return B, A.sum(axis=1)


# Reproducer (never remove): an absorbed param became a symbol of a NestedSDFG that binds the same name
@pytest.mark.parametrize("binder", ["map", "loop", "assignment"])
def test_an_absorbed_param_avoids_a_name_that_the_body_binds(binder):
    sdfg = build_body_that_binds_the_absorbed_param(binder)

    assert lower(sdfg) == 1
    sdfg.validate()
    assert "j" not in kernel_entry(sdfg).map.params, kernel_entry(sdfg).map.params

    A = np.arange(128.0).reshape(8, 16)
    B, S = np.zeros((8, 16)), np.zeros(8)
    run_on_cpu(sdfg, A=A, B=B, S=S)
    expected_B, expected_S = expected_of_the_binding_body(binder, A)
    assert np.array_equal(B, expected_B)
    assert np.array_equal(S, expected_S)


@pytest.mark.gpu
@pytest.mark.parametrize("binder", ["map", "loop", "assignment"])
def test_a_kernel_whose_body_binds_the_absorbed_param_computes(binder):
    import cupy  # Only present on GPU runners.

    sdfg = build_body_that_binds_the_absorbed_param(binder)
    assert lower(sdfg) == 1
    A = cupy.arange(128.0).reshape(8, 16)
    B, S = cupy.zeros((8, 16)), cupy.zeros(8)

    sdfg(A=A, B=B, S=S)

    expected_B, expected_S = expected_of_the_binding_body(binder, cupy.asnumpy(A))
    assert np.array_equal(cupy.asnumpy(B), expected_B)
    assert np.array_equal(cupy.asnumpy(S), expected_S)


if __name__ == "__main__":
    test_a_dynamic_map_in_a_persistent_kernel_generates_code()
    test_pass_flattens_nested_gpu_kernels_validates_clean()
    test_inner_kernel_with_internal_inout_node_lowers_clean()
    for inner_range, symbol_mapping, expected in [
        ("5:10", None, ("5", "9")),
        ("0:M", {"__k": "__k", "M": "N", "N": "M"}, ("0", "N - 1")),
    ]:
        test_the_absorbed_range_is_the_inner_range_as_the_kernel_sees_it(inner_range, symbol_mapping, expected)
    for nest_twice in [False, True]:
        test_a_bound_naming_a_nested_scope_symbol_is_hoisted_in_the_kernel_symbols(nest_twice)
    for inner_range, has_step_term in [("0:10:2", True), ("0:10", False)]:
        test_bound_check_checks_the_step_only_of_a_strided_range(inner_range, has_step_term)
    for j_ranges in [("0:10:2", "1:10:3"), ("3:12:3", "0:6"), ("4:8", "0:10:4")]:
        test_each_guard_admits_exactly_the_iterations_of_its_own_map(j_ranges)
    test_ordering_edges_around_an_absorbed_map_are_preserved()
    test_strided_guard_offsets_from_the_whole_lower_bound_expression()
    test_a_map_that_does_not_own_its_elements_is_not_merged(None, "S[0]")
    test_a_map_that_does_not_own_its_elements_is_not_merged("S[j + 1]", "S[j]")
    test_a_device_map_mixing_static_and_dynamic_thread_block_maps_is_refused()
    test_the_thread_index_is_linear_over_a_multidimensional_block()
    test_a_descending_inner_map_is_refused_not_silently_lowered()
    test_directly_nested_gpu_map_lowers_without_detaching_its_body()
    for in_nested_sdfg in [False, True]:
        test_gpu_maps_nested_three_deep_become_one_kernel_computing_each_iteration_once(in_nested_sdfg)
    for in_nested_sdfg in [False, True]:
        test_a_deeper_bound_naming_an_enclosing_map_param_is_refused(in_nested_sdfg)
    for inner_range, loop_var, unavailable in [("__k:__k + 4", None, "__k"), ("0:t + 1", "t", "'t'")]:
        test_a_bound_the_host_cannot_evaluate_is_refused(inner_range, loop_var, unavailable)
    test_an_inner_param_reusing_a_kernel_param_gets_its_own_dimension()
    test_the_flattened_kernel_declares_each_index_once()
    test_an_inner_param_shadowing_a_nested_symbol_is_renamed()
    test_a_transient_local_to_the_inner_body_moves_with_it()
    test_a_sequential_map_below_the_kernel_is_not_absorbed()
    for sequential_scope in ["inside", "around"]:
        test_a_gpu_map_behind_a_sequential_map_is_absorbed(sequential_scope)
    test_sibling_bounds_carrying_an_overapproximation_are_unioned()
    test_the_flattened_kernel_computes_both_indices()
    for tiled in [False, True]:
        test_a_device_map_of_a_persistent_kernel_becomes_a_grid_stride_loop(tiled)
    test_a_lowered_persistent_kernel_is_not_lowered_again()
    test_a_persistent_kernel_writes_global_memory_outside_its_maps_from_one_thread()
    test_a_lowered_persistent_kernel_waits_for_the_grid_only_at_its_sync_nodes()
    for scalar in (False, True):
        test_a_persistent_kernel_promises_no_exclusive_access_to_what_it_writes(scalar)
    test_a_thread_block_map_with_a_dynamic_range_runs_in_each_thread_of_a_thread_strided_loop()
    for binder in ["map", "loop", "assignment"]:
        test_an_absorbed_param_avoids_a_name_that_the_body_binds(binder)
        test_a_kernel_whose_body_binds_the_absorbed_param_computes(binder)
