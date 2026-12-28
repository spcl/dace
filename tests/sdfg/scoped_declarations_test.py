# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests the declarations that loops, maps and interstate edges carry, through copies, renames, removals and files."""

import pytest

import dace
from dace import symbolic
from dace.sdfg.state import LoopRegion
from dace.sdfg.symbol_repo import SymbolRepo
from dace.sdfg.utils import inline_control_flow_regions, merge_maps
from dace.transformation.interstate.loop_unroll import LoopUnroll
from dace.transformation.passes.prune_symbols import RemoveUnusedSymbols
from dace.transformation.passes.unique_loop_iterators import UniqueLoopIterators


def writing_loop(name: str) -> LoopRegion:
    """``for i in 0:N: A[i] = 1``."""
    loop = LoopRegion(name, "i < N", "i", "i = 0", "i = i + 1")
    body = loop.add_state("body", is_start_block=True)
    tasklet = body.add_tasklet("fill", {}, {"o"}, "o = 1")
    body.add_edge(tasklet, "o", body.add_write("A"), None, dace.Memlet("A[i]"))
    return loop


def loop_sdfg() -> tuple[dace.SDFG, LoopRegion]:
    sdfg = dace.SDFG("declared_loop")
    sdfg.add_symbol("N", dace.int32)
    sdfg.add_array("A", ["N"], dace.float64)
    loop = writing_loop("loop")
    sdfg.add_node(loop, is_start_block=True)
    return sdfg, loop


def map_sdfg() -> tuple[dace.SDFG, dace.SDFGState, dace.nodes.MapEntry]:
    sdfg = dace.SDFG("declared_map")
    sdfg.add_symbol("N", dace.int32)
    sdfg.add_array("A", ["N"], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    _, entry, _ = state.add_mapped_tasklet(
        "fill", {"i": "0:N"}, {}, "o = 1", {"o": dace.Memlet("A[i]")}, external_edges=True
    )
    return sdfg, state, entry


# Reproducer: UniqueLoopIterators and SDFGState.replace_dict left the old name in the scope
def test_renaming_a_bound_name_renames_its_declaration():
    sdfg, loop = loop_sdfg()
    loop.symbol_repo = SymbolRepo({"i": dace.int64})
    UniqueLoopIterators().apply_pass(sdfg, {})
    sdfg.validate()
    assert loop.new_symbols(sdfg.symbols) == {loop.loop_variable: dace.int64}

    sdfg, state, entry = map_sdfg()
    entry.symbol_repo = SymbolRepo({"i": dace.int64})
    state.replace_dict({"i": "k"})
    sdfg.validate()
    assert entry.new_symbols(sdfg, state, sdfg.symbols) == {"k": dace.int64}


# Reproducer: SDFGState.replace_dict renamed a declared map parameter and left the old name in the scope
# Reproducer: LoopUnroll copied an inner loop without its declarations
def test_unrolling_keeps_the_declarations_of_inner_loops():
    sdfg = dace.SDFG("unrolled_declaration")
    sdfg.add_symbol("N", dace.int32)
    sdfg.add_array("A", ["N"], dace.float64)
    outer = LoopRegion("outer", "j < 2", "j", "j = 0", "j = j + 1")
    sdfg.add_node(outer, is_start_block=True)
    inner = writing_loop("inner")
    outer.add_node(inner, is_start_block=True)
    inner.symbol_repo = SymbolRepo({"i": dace.int64})
    LoopUnroll.apply_to(sdfg, loop=outer)
    sdfg.validate()
    copies = [region for region in sdfg.all_control_flow_regions() if isinstance(region, LoopRegion)]
    assert [region.new_symbols(sdfg.symbols) for region in copies] == [{"i": dace.int64}] * 2


# Reproducer: the type declared for an interstate assignment had no effect on the generated code
def test_the_type_declared_for_an_assignment_wins():
    sdfg = dace.SDFG("declared_assignment")
    sdfg.add_symbol("N", dace.int32)
    sdfg.add_array("A", [20], dace.float64)
    first = sdfg.add_state(is_start_block=True)
    second = sdfg.add_state()
    edge = dace.InterstateEdge(assignments={"k": "N"})
    sdfg.add_edge(first, second, edge)
    edge.symbol_repo = SymbolRepo({"k": dace.int64})
    second.add_mapped_tasklet("fill", {"i": "0:k"}, {}, "o = i", {"o": dace.Memlet("A[i]")}, external_edges=True)
    assert second.symbols_defined_at_state()["k"] == dace.int64
    assert "int64_t k;" in sdfg.generate_code()[0].clean_code


# Reproducer: RemoveUnusedSymbols broke the facts of a loop and the type declared for a dead assignment
def test_removing_unused_symbols_respects_the_declarations_of_scopes():
    sdfg, loop = loop_sdfg()
    edge = dace.InterstateEdge(assignments={"dead": "N + 1"})
    sdfg.add_edge(loop, sdfg.add_state("last"), edge)
    edge.symbol_repo = SymbolRepo({"dead": dace.int64})
    sdfg.add_symbol("U", dace.int32)
    loop.symbol_repo = SymbolRepo()
    loop.symbol_repo.add_relation(symbolic.as_relation("i < U"))
    RemoveUnusedSymbols().apply_pass(sdfg, {})
    assert "U" in sdfg.symbols and not edge.assignments
    sdfg.validate()


# Reproducer: RemoveUnusedSymbols deleted a dead assignment with a declared type and made the SDFG invalid
# Reproducer: an expansion gave its symbols a guessed type instead of the type around the node
def test_a_nested_sdfg_takes_the_types_of_its_parent():
    sdfg = dace.SDFG("mapped_types")
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_array("A", ["M"], dace.float64)
    inner = dace.SDFG("inner")
    with pytest.warns(UserWarning, match="is not declared"):
        inner.add_array("A", ["N"], dace.float64)
    inner.add_transient("T", [symbolic.pystr_to_symbolic("K + 1")], dace.float64)
    state = inner.add_state(is_start_block=True)
    state.add_nedge(state.add_access("T"), state.add_write("A"), dace.Memlet("A[0]"))
    outer_state = sdfg.add_state(is_start_block=True)
    node = outer_state.add_nested_sdfg(inner, {}, {"A": None}, {"N": "M", "K": "M - 1"})
    outer_state.add_edge(node, "A", outer_state.add_write("A"), None, dace.Memlet("A[0:M]"))
    assert inner.symbols == {"N": dace.int64, "K": dace.int64}


# Reproducer: elements built from a declared loop or map took the inferred type
def test_elements_built_from_a_scope_keep_its_types():
    sdfg, loop = loop_sdfg()
    loop.symbol_repo = SymbolRepo({"i": dace.int64})
    rebuilt = sdfg.as_schedule_tree().as_sdfg()
    [rebuilt_loop] = [region for region in rebuilt.all_control_flow_regions() if isinstance(region, LoopRegion)]
    assert rebuilt_loop.symbol_repo.types == {"i": dace.int64}
    inline_control_flow_regions(sdfg)
    edges = [edge.data for edge in sdfg.all_interstate_edges() if "i" in edge.data.assignments]
    assert [edge.symbol_repo.types for edge in edges] == [{"i": dace.int64}] * 2

    sdfg = dace.SDFG("merged_maps")
    state = sdfg.add_state(is_start_block=True)
    outer, outer_exit = state.add_map("outer", {"i": "0:4"})
    inner, inner_exit = state.add_map("inner", {"j": "0:4"})
    for source, target in ((outer, inner), (inner, inner_exit), (inner_exit, outer_exit)):
        state.add_nedge(source, target, dace.Memlet())
    outer.symbol_repo, inner.symbol_repo = SymbolRepo({"i": dace.int64}), SymbolRepo({"j": dace.int16})
    merged, _ = merge_maps(state, outer, outer_exit, inner, inner_exit)
    assert merged.symbol_repo.types == {"i": dace.int64, "j": dace.int16}


def without_repository(sdfg: dace.SDFG, **symbols: str) -> dict:
    """The JSON of ``sdfg`` as DaCe wrote it before the symbol repository: every name is in ``symbols``."""
    obj = sdfg.to_json()
    del obj["attributes"]["symbol_repo"]
    obj["attributes"]["symbols"].update(symbols)
    return obj


# Reproducer: a file that lists a loop iterator or map parameter as a symbol failed validation
def test_loading_an_old_file_moves_types_into_the_scopes_that_bind_them():
    loaded = dace.SDFG.from_json(without_repository(loop_sdfg()[0], i="int64"))
    loaded.validate()
    assert "i" not in loaded.symbols
    assert loaded.start_block.new_symbols(loaded.symbols) == {"i": dace.int64}

    loaded = dace.SDFG.from_json(without_repository(map_sdfg()[0], i="int64"))
    loaded.validate()
    entry = next(node for node in loaded.start_block.nodes() if isinstance(node, dace.nodes.MapEntry))
    assert "i" not in loaded.symbols
    assert entry.new_symbols(loaded, loaded.start_block, loaded.symbols) == {"i": dace.int64}


# Reproducer: a file that lists a map parameter as a symbol failed validation
if __name__ == "__main__":
    test_elements_built_from_a_scope_keep_its_types()
    test_renaming_a_bound_name_renames_its_declaration()
    test_unrolling_keeps_the_declarations_of_inner_loops()
    test_the_type_declared_for_an_assignment_wins()
    test_removing_unused_symbols_respects_the_declarations_of_scopes()
    test_a_nested_sdfg_takes_the_types_of_its_parent()
    test_loading_an_old_file_moves_types_into_the_scopes_that_bind_them()
