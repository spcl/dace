# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Transformations keep the types and facts that symbols, loops, maps and interstate edges declare."""

import numpy as np

import dace
from dace import symbolic
from dace.codegen.targets import cpp
from dace.memlet import Memlet
from dace.sdfg import nodes
from dace.sdfg.sdfg import InterstateEdge
from dace.sdfg.state import LoopRegion, SDFGState
from dace.sdfg.symbol_repo import SymbolRepo
from dace.transformation.dataflow import MapExpansion, MapToForLoop, StripMining, TrivialMapElimination
from dace.transformation.interstate import LoopToMap, MoveLoopIntoMap, NestSDFG
from dace.transformation.interstate.loop_lifting import LoopLifting
from dace.transformation.pass_pipeline import Pipeline
from dace.transformation.passes.loop_local_memory_reduction import LoopLocalMemoryReduction
from dace.transformation.passes.scalar_to_symbol import ScalarToSymbolPromotion


def write(state: SDFGState, data: str, subset: str, code: str) -> None:
    tasklet = state.add_tasklet("write", {}, {"out"}, f"out = {code}")
    state.add_edge(tasklet, "out", state.add_write(data), None, Memlet(f"{data}[{subset}]"))


def add_loop(parent, iterator: str, end: str = "N", start: bool = True) -> LoopRegion:
    loop = LoopRegion(
        f"loop_{iterator}", f"{iterator} < {end}", iterator, f"{iterator} = 0", f"{iterator} = {iterator} + 1"
    )
    parent.add_node(loop, is_start_block=start, ensure_unique_name=True)
    return loop


def state_machine_loop(name: str, reads_before: bool = False, reads_after: bool = False) -> dace.SDFG:
    """``A[i] = i * i`` for every ``i``. Stores ``i`` in ``seen`` before and after the loop if requested."""
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("N", dace.int32)
    sdfg.add_symbol("i", dace.int64)
    sdfg.add_array("A", ["N"], dace.int64)
    sdfg.add_array("seen", [2], dace.int64)
    before, guard, body, after = (sdfg.add_state(label) for label in ("before", "guard", "body", "after"))
    if reads_before:
        write(before, "seen", "0", "i")
    if reads_after:
        write(after, "seen", "1", "i")
    write(body, "A", "i", "i * i")
    sdfg.add_edge(before, guard, InterstateEdge(assignments={"i": "0"}))
    sdfg.add_edge(guard, body, InterstateEdge("i < N"))
    sdfg.add_edge(body, guard, InterstateEdge(assignments={"i": "i + 1"}))
    sdfg.add_edge(guard, after, InterstateEdge("i >= N"))
    return sdfg


def loop_nest() -> tuple[dace.SDFG, LoopRegion, LoopRegion]:
    """Two loops over ``A``. Both iterators are declared int64, the bounds are int32."""
    sdfg = dace.SDFG("loop_nest")
    sdfg.add_symbol("N", dace.int32)
    sdfg.add_array("A", ["N", "N"], dace.int64)
    outer = add_loop(sdfg, "i")
    inner = add_loop(outer, "j")
    write(inner.add_state(is_start_block=True), "A", "i, j", "j * j")
    outer.symbol_repo = SymbolRepo({"i": dace.int64})
    inner.symbol_repo = SymbolRepo({"j": dace.int64})
    sdfg.validate()
    return sdfg, outer, inner


def map_over(params: dict[str, str]) -> tuple[dace.SDFG, SDFGState, nodes.MapEntry]:
    """A map over ``A``. Every parameter is declared int64, the bounds are int32."""
    sdfg = dace.SDFG("map_over")
    sdfg.add_symbol("N", dace.int32)
    sdfg.add_array("A", ["N"] * len(params), dace.int64)
    state = sdfg.add_state()
    _, entry, _ = state.add_mapped_tasklet(
        "work", params, {}, "out = 1", {"out": Memlet(f"A[{', '.join(params)}]")}, external_edges=True
    )
    entry.symbol_repo = SymbolRepo(dict.fromkeys(params, dace.int64))
    sdfg.validate()
    return sdfg, state, entry


def map_parameter_types(sdfg: dace.SDFG) -> dict[str, dace.typeclass]:
    types = {}
    for node, state in sdfg.all_nodes_recursive():
        if isinstance(node, nodes.MapEntry):
            types.update(node.new_symbols(state.sdfg, state, state.sdfg.symbols))
    return types


def loop_types(sdfg: dace.SDFG) -> list[tuple[str, dace.typeclass]]:
    return [
        item
        for region in sdfg.all_control_flow_regions(recursive=True)
        if isinstance(region, LoopRegion)
        for item in region.new_symbols(region.sdfg.symbols).items()
    ]


def dynamic_range_map() -> tuple[dace.SDFG, nodes.MapEntry]:
    """A map whose dynamic input ``lim`` is declared int64."""
    sdfg = dace.SDFG("dynamic_range")
    sdfg.add_array("A", [20], dace.float64)
    sdfg.add_scalar("n", dace.int32, transient=True)
    first = sdfg.add_state()
    write(first, "n", "0", "5")
    state = sdfg.add_state_after(first)
    entry, exit_node = state.add_map("work", {"i": "0:lim"})
    entry.add_in_connector("lim")
    state.add_edge(state.add_read("n"), None, entry, "lim", Memlet("n[0]"))
    tasklet = state.add_tasklet("work", {}, {"out"}, "out = 1")
    state.add_nedge(entry, tasklet, Memlet())
    state.add_memlet_path(tasklet, exit_node, state.add_write("A"), src_conn="out", memlet=Memlet("A[i]"))
    entry.symbol_repo = SymbolRepo({"lim": dace.int64})
    sdfg.validate()
    return sdfg, entry


# Reproducer: LoopLifting dropped the declared int64 type, so ``i * i`` overflowed in the generated code
def test_loop_lifting_keeps_iterator_type():
    size = 50000
    A = np.zeros(size, dtype=np.int64)
    state_machine_loop("lifting_type")(A=A, seen=np.zeros(2, dtype=np.int64), N=np.int32(size), i=0)
    assert A[-1] == (size - 1) ** 2


# Reproducer: LoopLifting removed an iterator that was also a program input, which the program then read uninitialized
def test_loop_lifting_declines_if_the_iterator_is_read_outside_the_loop():
    for before, after, last in ((True, False, 0), (True, True, 4), (False, True, 4)):
        name = f"iterator_read_{int(before)}_{int(after)}"
        sdfg = state_machine_loop(name, reads_before=before, reads_after=after)
        assert sdfg.apply_transformations(LoopLifting) == 0
        A, seen = np.zeros(4, dtype=np.int64), np.zeros(2, dtype=np.int64)
        sdfg(A=A, seen=seen, N=np.int32(4), i=3)
        assert A.tolist() == [0, 1, 4, 9]
        assert seen.tolist() == [3 if before else 0, last]


# Reproducer: passes raised in the middle of ``apply`` when a relation used the symbol they remove
def test_passes_remove_symbols_that_relations_use():
    sdfg = dace.SDFG("assigned_symbol")
    for name in ("N", "k"):
        sdfg.add_symbol(name, dace.int64)
    sdfg.add_array("A", ["N"], dace.float64)
    sdfg.add_symbol_relation("k <= N")
    first, second = sdfg.add_state(), sdfg.add_state()
    sdfg.add_edge(first, second, InterstateEdge(assignments={"k": "N - 1"}))
    write(second, "A", "k", "1")
    sdfg.simplify()
    assert "k" not in sdfg.symbols

    lifted = state_machine_loop("iterator")
    lifted.add_symbol_relation("i <= N")
    assert lifted.apply_transformations(LoopLifting) == 1

    nested = dace.SDFG("constant")
    for name in ("N", "M"):
        nested.add_symbol(name, dace.int64)
    nested.add_array("A", ["M"], dace.float64)
    nested.add_symbol_relation("M <= N")
    nested.add_constant("N", 10)
    write(nested.add_state(), "A", "0", "N")
    assert nested.apply_transformations(NestSDFG) == 1


# Reproducer: the first loop decided the type of the C++ variable that all loops with that iterator share
def test_codegen_declares_widest_iterator_type():
    sdfg = dace.SDFG("two_types")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", ["N"], dace.int64)
    first, second = add_loop(sdfg, "i"), add_loop(sdfg, "i", start=False)
    sdfg.add_edge(first, second, InterstateEdge())
    for loop, dtype in ((first, dace.int32), (second, dace.int64)):
        write(loop.add_state(is_start_block=True), "A", "i", "i")
        loop.symbol_repo = SymbolRepo({"i": dtype})
    assert "int64_t i;" in sdfg.generate_code()[0].clean_code


# Reproducer: LoopToMap, MoveLoopIntoMap, MapExpansion and MapToForLoop built new loops and maps without the declared types
def test_rebuilt_loops_and_maps_keep_types():
    sdfg, outer, inner = loop_nest()
    LoopToMap.apply_to(sdfg, loop=outer)
    sdfg.validate()
    assert map_parameter_types(sdfg)["i"] == dace.int64
    LoopToMap.apply_to(inner.sdfg, loop=inner)
    assert map_parameter_types(sdfg) == {"i": dace.int64, "j": dace.int64}

    sdfg, state, entry = map_over({"i": "0:N", "j": "0:N"})
    entry.symbol_repo.add_relation(symbolic.as_relation("i <= j"))
    MapExpansion.apply_to(sdfg, map_entry=entry)
    sdfg.validate()
    assert map_parameter_types(sdfg) == {"i": dace.int64, "j": dace.int64}
    assert not entry.symbol_repo.relations
    MapToForLoop.apply_to(
        sdfg, map_entry=next(n for n in state.nodes() if isinstance(n, nodes.MapEntry) and n is not entry)
    )
    assert loop_types(sdfg) == [("j", dace.int64)]

    sdfg = dace.SDFG("move_loop")
    sdfg.add_symbol("N", dace.int32)
    sdfg.add_array("A", ["N", "N"], dace.int64)
    loop = add_loop(sdfg, "i")
    loop.add_state(is_start_block=True).add_mapped_tasklet(
        "work", {"j": "0:N"}, {}, "out = i * i", {"out": Memlet("A[j, i]")}, external_edges=True
    )
    loop.symbol_repo = SymbolRepo({"i": dace.int64})
    assert sdfg.apply_transformations(MoveLoopIntoMap) == 1
    assert loop_types(sdfg) == [("i", dace.int64)]


# Reproducer: declarations stayed on maps that no longer bind the name, which made the SDFG invalid
def test_maps_drop_declarations_of_names_they_lose():
    sdfg, _, _ = map_over({"i": "0:N", "j": "0:1"})
    assert sdfg.apply_transformations(TrivialMapElimination) == 1
    sdfg.validate()

    sdfg, entry = dynamic_range_map()
    StripMining.apply_to(sdfg, map_entry=entry, options={"tile_size": 2})
    sdfg.validate()
    assert "lim" not in entry.symbol_repo.types

    sdfg, entry = dynamic_range_map()
    ScalarToSymbolPromotion().apply_pass(sdfg, {})
    sdfg.validate()
    assert "lim" not in entry.in_connectors


# Reproducer: LoopLocalMemoryReduction raised when a premise contradicts its assumption of positive symbols
def test_memory_reduction_with_nonpositive_premise():
    sdfg = dace.SDFG("reduction")
    sdfg.add_symbol(dace.symbol("K", dace.int64, nonpositive=True))
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_transient("A", ["N"], dace.float64)
    sdfg.add_array("B", ["N"], dace.float64)
    loop = add_loop(sdfg, "i")
    first = loop.add_state(is_start_block=True)
    tasklet = first.add_tasklet("copy", {"inp"}, {"out"}, "out = inp")
    first.add_edge(first.add_read("A"), None, tasklet, "inp", Memlet("A[i]"))
    first.add_edge(tasklet, "out", first.add_write("B"), None, Memlet("B[i]"))
    write(loop.add_state_after(first), "A", "i + K", "1")
    reduction = LoopLocalMemoryReduction()
    reduction.assume_positive_symbols = True
    Pipeline([reduction]).apply_pass(sdfg, {})
    assert sdfg.arrays["A"].shape == (symbolic.symbol("N"),)


# Reproducer: writes that may overlap counted as free of conflicts, so they were not atomic
def test_undecided_overlap_is_a_write_conflict():
    sdfg = dace.SDFG("conflict")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", ["N + 2"], dace.float64)
    state = sdfg.add_state()
    target = state.add_write("A")
    for name, window in (("first", "0:N + 1"), ("second", "1:N + 2")):
        entry, exit_node = state.add_map(name, {"i": window}, schedule=dace.ScheduleType.CPU_Multicore)
        tasklet = state.add_tasklet(name, {}, {"out"}, "out = 1")
        state.add_nedge(entry, tasklet, Memlet())
        exit_node.add_in_connector("IN_A")
        exit_node.add_out_connector("OUT_A")
        state.add_edge(tasklet, "out", exit_node, "IN_A", Memlet("A[i]", wcr="lambda a, b: a + b"))
        state.add_edge(exit_node, "OUT_A", target, None, Memlet(f"A[{window}]", wcr="lambda a, b: a + b"))
    writes = [edge for edge in state.edges() if edge.dst_conn == "IN_A"]
    assert all(cpp.is_write_conflicted_with_reason(state, edge) is target for edge in writes)


if __name__ == "__main__":
    test_loop_lifting_keeps_iterator_type()
    test_loop_lifting_declines_if_the_iterator_is_read_outside_the_loop()
    test_passes_remove_symbols_that_relations_use()
    test_codegen_declares_widest_iterator_type()
    test_rebuilt_loops_and_maps_keep_types()
    test_maps_drop_declarations_of_names_they_lose()
    test_memory_reduction_with_nonpositive_premise()
    test_undecided_overlap_is_a_write_conflict()
