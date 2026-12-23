# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The guard step of specialization: canonicalization pushes invariant guards inward, ``hoist_invariant_guards``
takes them back up, and what it leaves behind is fused.

Two contracts: maps that end up under equal hoisted guards are fused, and the versioning guard derive-parallelism
emits (``if <side condition>: map else: sequential loop``) is a different kind of guard that neither the push-in
passes nor the hoist may take apart.
"""

import copy

import numpy as np

import dace
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.passes.canonicalize.guards import (
    hoist_invariant_guards,
    hoist_map_invariant_guards,
    resolve_through_mapping,
)
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.move_if_into_loop import MoveIfIntoLoop

N = dace.symbol("N")
C = dace.symbol("C")
INC = dace.symbol("INC")


def maps(sdfg: dace.SDFG) -> list[nodes.MapEntry]:
    return [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry)]


def conditionals(sdfg: dace.SDFG) -> list[ConditionalBlock]:
    return [b for b in sdfg.all_control_flow_blocks(recursive=True) if isinstance(b, ConditionalBlock)]


@dace.program
def two_maps_under_one_guard(x: dace.float64[N], y: dace.float64[N], z: dace.float64[N]):
    for i in dace.map[0:N]:
        if C > 0:
            y[i] = 2.0 * x[i]
    for i in dace.map[0:N]:
        if C > 0:
            z[i] = y[i] + 1.0


def test_maps_under_equal_hoisted_guards_are_fused():
    """Canonicalization keeps the map-invariant ``C > 0`` innermost and fuses the conditional producer into its reader
    under the equal guard: one map, one guard. Hoisted, the guard leaves the map, which stays one."""
    sdfg = two_maps_under_one_guard.to_sdfg(simplify=True)
    canonicalize(sdfg)
    # The canonical form: the producer fused into its reader, the equal guards merged innermost.
    assert len(maps(sdfg)) == 1 and len(conditionals(sdfg)) == 1
    hoist_invariant_guards(sdfg, require_full_hoist=False)

    guards = [b for b in sdfg.nodes() if isinstance(b, ConditionalBlock)]
    assert len(guards) == 1 and len(conditionals(sdfg)) == 1, conditionals(sdfg)
    assert len(maps(sdfg)) == 1, "the two maps under the merged guard were not fused"
    views = [
        name for sd in sdfg.all_sdfgs_recursive() for name, d in sd.arrays.items() if isinstance(d, dace.data.View)
    ]
    assert not views, f"the hoist minted views (No-View nested SDFGs bind whole containers): {views}"
    for c_value in (1, 0):
        x = np.random.rand(16)
        y = np.full(16, 7.0)
        z = np.full(16, 9.0)
        sdfg(x=x, y=y, z=z, N=16, C=c_value)
        expected_y = 2.0 * x if c_value > 0 else np.full(16, 7.0)
        assert np.allclose(y, expected_y) and np.allclose(z, expected_y + 1.0 if c_value > 0 else np.full(16, 9.0))


@dace.program
def strided_update(a: dace.float64[N * 4], b: dace.float64[N]):
    for i in range(N):
        a[i * INC] = 0.5 * a[i * INC] + b[i]


def versioning_guard(sdfg: dace.SDFG) -> ConditionalBlock:
    """The guard the ``VersionUnder*Premises`` passes emit: one branch a Map, the other a sequential LoopRegion."""
    for block in conditionals(sdfg):
        branches = [region for _, region in block.branches]
        has_map = [any(isinstance(n, nodes.MapEntry) for n, _ in region.all_nodes_recursive()) for region in branches]
        has_loop = [any(isinstance(r, LoopRegion) for r in region.all_control_flow_regions()) for region in branches]
        if len(branches) == 2 and any(has_map) and any(has_loop) and has_map != has_loop:
            return block
    raise AssertionError("no map-or-loop versioning guard in the canonical form")


def test_the_versioning_guard_survives_push_in_and_hoist():
    """``a[i * INC] = 0.5 * a[i * INC] + b[i]`` is no reduction and ``i * INC`` is injective only when ``INC != 0``, so
    derive-parallelism emits ``if INC != 0: map else: loop``.
    The guard selects between two schedules of one computation; the push-in pass and the hoist must leave it as is."""
    sdfg = strided_update.to_sdfg(simplify=True)
    canonicalize(sdfg, lift=False)  # lifting turns the INC == 0 loop into a Reduce, leaving no loop arm
    guard = versioning_guard(sdfg)
    condition = guard.branches[0][0].as_string

    MoveIfIntoLoop().apply_pass(sdfg, {})
    hoist_invariant_guards(sdfg, require_full_hoist=False)
    hoist_invariant_guards(sdfg, require_full_hoist=True)

    after = versioning_guard(sdfg)
    assert after.branches[0][0].as_string == condition
    for inc in (1, 0):
        a = np.random.rand(32)
        b = np.random.rand(8)
        expected = a.copy()
        for i in range(8):
            expected[i * inc] = 0.5 * expected[i * inc] + b[i]
        sdfg(a=a, b=b, N=8, INC=inc)
        assert np.allclose(a, expected)


def guard_on_a_device_flag() -> dace.SDFG:
    """A GPU kernel whose body branches on ``flag[0]``, read in the condition through a connector."""
    gpu = dace.StorageType.GPU_Global
    sdfg = dace.SDFG("guard_on_device_flag")
    for name in ("a", "b"):
        sdfg.add_array(name, [N], dace.float64, storage=gpu)
    sdfg.add_array("flag", [1], dace.int32, storage=gpu)
    inner = dace.SDFG("guard_on_device_flag_body")
    inner.add_symbol("i", dace.int64)
    inner.add_array("a", [N], dace.float64, storage=gpu)
    inner.add_array("b", [N], dace.float64, storage=gpu)
    inner.add_array("flag", [1], dace.int32, storage=gpu)
    guard = ConditionalBlock("if_flag", sdfg=inner)
    inner.add_node(guard, is_start_block=True)
    branch = ControlFlowRegion("if_flag_body", sdfg=inner)
    guard.add_branch(CodeBlock("flag[0] > 0"), branch)
    body = branch.add_state("scale", is_start_block=True)
    scale = body.add_tasklet("scale", {"x"}, {"y"}, "y = 2.0 * x")
    body.add_edge(body.add_read("a"), None, scale, "x", dace.Memlet("a[i]"))
    body.add_edge(scale, "y", body.add_write("b"), None, dace.Memlet("b[i]"))
    state = sdfg.add_state("main", is_start_block=True)
    entry, exit_ = state.add_map("kernel", dict(i="0:N"), schedule=dace.ScheduleType.GPU_Device)
    nest = state.add_nested_sdfg(inner, {"a": None, "flag": None}, {"b": None}, symbol_mapping={"N": N, "i": "i"})
    state.add_memlet_path(state.add_read("a"), entry, nest, dst_conn="a", memlet=dace.Memlet("a[0:N]"))
    state.add_memlet_path(state.add_read("flag"), entry, nest, dst_conn="flag", memlet=dace.Memlet("flag[0]"))
    state.add_memlet_path(nest, exit_, state.add_write("b"), src_conn="b", memlet=dace.Memlet("b[0:N]"))
    sdfg.validate()
    return sdfg


def test_a_guard_reading_device_memory_stays_in_the_kernel():
    """A kernel's guard on ``flag[0]`` is map-invariant, but ``flag`` lives in device memory: hoisted out of the
    kernel, the guard became a host branch dereferencing a device pointer (cloudsc_subsidence_forcing's species
    guard on ``iphase``, a SIGSEGV on the GPU canon column). It stays inside the kernel."""
    sdfg = guard_on_a_device_flag()
    hoist_invariant_guards(sdfg, require_full_hoist=True)
    sdfg.validate()
    assert not [b for b in sdfg.nodes() if isinstance(b, ConditionalBlock)], "the guard left the kernel"


def guarded_map(state: dace.SDFGState, label: str, bodies: list[tuple[str, list[str], str]]) -> None:
    """``map i: { if C > 0: out[i] = f(ins[i]) }`` per ``(out, ins, f)`` in ``bodies``, ``f`` reading ``v_<in>``."""
    inner = dace.SDFG(f"{label}_body")
    inner.add_symbol("i", dace.int64)
    inner.add_symbol("C", dace.int64)
    names = list(dict.fromkeys(name for out, ins, code in bodies for name in [*ins, out]))
    for name in names:
        inner.add_array(name, [N], dace.float64)
    previous = None
    for index, (out, ins, code) in enumerate(bodies):
        guard = ConditionalBlock(f"{label}_if_{index}", sdfg=inner)
        inner.add_node(guard, is_start_block=previous is None)
        if previous is not None:
            inner.add_edge(previous, guard, dace.InterstateEdge())
        previous = guard
        branch = ControlFlowRegion(f"{label}_if_{index}_body", sdfg=inner)
        guard.add_branch(CodeBlock("C > 0"), branch)
        body = branch.add_state(f"{label}_{index}", is_start_block=True)
        tasklet = body.add_tasklet(f"{label}_{index}", {f"v_{name}": None for name in ins}, {"o": None}, f"o = {code}")
        for name in ins:
            body.add_edge(body.add_read(name), None, tasklet, f"v_{name}", dace.Memlet(f"{name}[i]"))
        body.add_edge(tasklet, "o", body.add_write(out), None, dace.Memlet(f"{out}[i]"))
    outs = [body[0] for body in bodies]
    ins = [name for name in names if name not in outs]
    entry, exit_ = state.add_map(label, dict(i="0:N"))
    nest = state.add_nested_sdfg(
        inner, dict.fromkeys(ins), dict.fromkeys(outs), symbol_mapping={"N": N, "i": "i", "C": C}
    )
    for name in ins:
        state.add_memlet_path(state.add_read(name), entry, nest, dst_conn=name, memlet=dace.Memlet(f"{name}[0:N]"))
    for name in outs:
        state.add_memlet_path(nest, exit_, state.add_write(name), src_conn=name, memlet=dace.Memlet(f"{name}[0:N]"))


def equal_guards_in_one_map_body() -> dace.SDFG:
    """``map: { if C > 0: y = 2x; if C > 0: z = x + 1 }``, then ``map: { if C > 0: w = y * z }``."""
    sdfg = dace.SDFG("equal_guards_in_one_map_body")
    sdfg.add_symbol("C", dace.int64)
    for name in ("x", "y", "z", "w"):
        sdfg.add_array(name, [N], dace.float64)
    first = sdfg.add_state("first", is_start_block=True)
    guarded_map(first, "produce", [("y", ["x"], "2.0 * v_x"), ("z", ["x"], "v_x + 1.0")])
    guarded_map(sdfg.add_state_after(first, "second"), "consume", [("w", ["y", "z"], "v_y * v_z")])
    sdfg.validate()
    return sdfg


def test_equal_guards_in_one_map_body_hoist_and_fuse():
    """Two equal guards in one map body (what fusing guarded maps leaves) used to stop the hoist, which takes a body
    with ONE guard: the producer map stayed guarded inside and never fused with its hoisted consumer."""
    sdfg = equal_guards_in_one_map_body()
    reference = copy.deepcopy(sdfg)
    reference.name = f"{sdfg.name}_reference"
    hoist_invariant_guards(sdfg, require_full_hoist=False)
    sdfg.validate()
    assert len([b for b in sdfg.nodes() if isinstance(b, ConditionalBlock)]) == 1, conditionals(sdfg)
    assert len(conditionals(sdfg)) == 1, "a guard stayed inside a map body"
    assert len(maps(sdfg)) == 1, "the producer and consumer maps under the hoisted guard were not fused"
    for c_value in (1, 0):
        x = np.random.rand(16)
        results = []
        for program in (reference, sdfg):
            arrays = {name: np.full(16, 3.0) for name in ("y", "z", "w")}
            program(x=x.copy(), **arrays, N=16, C=c_value)
            results.append(arrays)
        for name in ("y", "z", "w"):
            assert np.allclose(results[0][name], results[1][name]), name


@dace.program
def guard_in_the_inner_map(x: dace.float64[N, N], first: dace.float64[N], z: dace.float64[N, N]):
    for i in dace.map[0:N]:
        first[i] = x[i, 0]
        for j in dace.map[0:N]:
            if C > 0:
                z[i, j] = 2.0 * x[i, j]


def test_the_scope_a_guard_is_hoisted_into_names_only_the_row_of_its_iteration():
    """The guard moves between the maps into a nested SDFG around the inner one: its memlets keep the row ``i``, so
    later passes see that no two iterations of the outer map write the same row."""
    sdfg = guard_in_the_inner_map.to_sdfg(simplify=True)
    hoist_map_invariant_guards(sdfg)
    sdfg.validate()
    [(scope, state)] = [
        (n, st)
        for n, st in sdfg.all_nodes_recursive()
        if isinstance(n, nodes.NestedSDFG) and n.label.endswith("_guard_scope")
    ]
    outer = state.entry_node(scope).map.params[0]
    subsets = {e.data.data: str(e.data.subset) for e in state.in_edges(scope) + state.out_edges(scope)}
    assert subsets == {"x": f"{outer}, 0:N", "z": f"{outer}, 0:N"}


def guarded_reader_of_a_map_local_scalar() -> dace.SDFG:
    """``map: { t = 2x; y = t; if C > 0: z = t }``, ``t`` a scalar inside the map (CloudSC's ``zfluxq``)."""
    sdfg = dace.SDFG("guarded_reader_of_a_map_local_scalar")
    sdfg.add_symbol("C", dace.int64)
    for name in ("x", "y", "z"):
        sdfg.add_array(name, [N], dace.float64)
    sdfg.add_scalar("t", dace.float64, transient=True)
    inner = dace.SDFG("guarded_body")
    for name in ("N", "i", "C"):
        inner.add_symbol(name, dace.int64)
    inner.add_scalar("t", dace.float64)
    inner.add_array("z", [N], dace.float64)
    guard = ConditionalBlock("if_c")
    inner.add_node(guard, is_start_block=True)
    branch = ControlFlowRegion("if_c_body", sdfg=inner)
    guard.add_branch(CodeBlock("C > 0"), branch)
    body = branch.add_state("store_z", is_start_block=True)
    store = body.add_tasklet("store_z", {"v"}, {"o"}, "o = v")
    body.add_edge(body.add_read("t"), None, store, "v", dace.Memlet("t[0]"))
    body.add_edge(store, "o", body.add_write("z"), None, dace.Memlet("z[i]"))

    state = sdfg.add_state(is_start_block=True)
    entry, exit_ = state.add_map("columns", {"i": "0:N"})
    double = state.add_tasklet("double", {"v"}, {"o"}, "o = 2.0 * v")
    plain = state.add_tasklet("store_y", {"v"}, {"o"}, "o = v")
    local = state.add_access("t")
    nest = state.add_nested_sdfg(inner, {"t"}, {"z"}, symbol_mapping={"N": N, "i": "i", "C": C})
    state.add_memlet_path(state.add_read("x"), entry, double, dst_conn="v", memlet=dace.Memlet("x[i]"))
    state.add_edge(double, "o", local, None, dace.Memlet("t[0]"))
    state.add_edge(local, None, plain, "v", dace.Memlet("t[0]"))
    state.add_edge(local, None, nest, "t", dace.Memlet("t[0]"))
    state.add_memlet_path(plain, exit_, state.add_write("y"), src_conn="o", memlet=dace.Memlet("y[i]"))
    state.add_memlet_path(nest, exit_, state.add_write("z"), src_conn="z", memlet=dace.Memlet("z[0:N]"))
    sdfg.validate()
    return sdfg


def test_each_copy_of_a_hoisted_map_owns_its_map_local_scalar():
    """Both copies named one ``t``, so it was allocated outside the maps and the threads of a map overwrote it."""
    sdfg = guarded_reader_of_a_map_local_scalar()
    hoist_map_invariant_guards(sdfg)
    sdfg.validate()
    holders: dict[str, list[str]] = {}
    for state in sdfg.states():
        for name in dict.fromkeys(node.data for node in state.data_nodes() if sdfg.arrays[node.data].transient):
            holders.setdefault(name, []).append(state.label)
    assert len(maps(sdfg)) == 2, "the guard was not hoisted into two copies of the map"
    assert len(holders) == 2 and all(len(states) == 1 for states in holders.values()), holders
    for c_value in (1, 0):
        x, y, z = np.random.rand(16), np.zeros(16), np.full(16, 3.0)
        sdfg(x=x, y=y, z=z, N=16, C=c_value)
        assert np.allclose(y, 2.0 * x) and np.allclose(z, 2.0 * x if c_value else 3.0)


def test_a_condition_symbol_mapped_to_a_comparison_resolves():
    """The mapping may carry a condition, and may swap two names."""
    text, names = resolve_through_mapping(CodeBlock("flag and a < b"), {"flag": "n > 0", "a": "b", "b": "a"})
    assert names == {"n", "a", "b"}
    assert eval(text, {"n": 1, "a": 1, "b": 0}) and not eval(text, {"n": 1, "a": 0, "b": 1})


if __name__ == "__main__":
    test_maps_under_equal_hoisted_guards_are_fused()
    test_the_versioning_guard_survives_push_in_and_hoist()
    test_a_guard_reading_device_memory_stays_in_the_kernel()
    test_equal_guards_in_one_map_body_hoist_and_fuse()
    test_the_scope_a_guard_is_hoisted_into_names_only_the_row_of_its_iteration()
    test_each_copy_of_a_hoisted_map_owns_its_map_local_scalar()
    test_a_condition_symbol_mapped_to_a_comparison_resolves()
