# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests the declarations that loops, maps and interstate edges carry, through copies, renames, removals and files."""

import pytest

import dace
from dace import symbolic
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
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
    sdfg.symbol_repo.add("i", dace.int64, at=loop)
    UniqueLoopIterators().apply_pass(sdfg, {})
    sdfg.validate()
    assert loop.new_symbols(sdfg.symbols) == {loop.loop_variable: dace.int64}

    sdfg, state, entry = map_sdfg()
    sdfg.symbol_repo.add("i", dace.int64, at=entry)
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
    sdfg.symbol_repo.add("i", dace.int64, at=inner)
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
    sdfg.symbol_repo.add("k", dace.int64, at=edge)
    second.add_mapped_tasklet("fill", {"i": "0:k"}, {}, "o = i", {"o": dace.Memlet("A[i]")}, external_edges=True)
    assert second.symbols_defined_at_state()["k"] == dace.int64
    assert "int64_t k;" in sdfg.generate_code()[0].clean_code


# Reproducer: RemoveUnusedSymbols broke the facts of a loop and the type declared for a dead assignment
def test_removing_unused_symbols_respects_the_declarations_of_scopes():
    sdfg, loop = loop_sdfg()
    edge = dace.InterstateEdge(assignments={"dead": "N + 1"})
    sdfg.add_edge(loop, sdfg.add_state("last"), edge)
    sdfg.symbol_repo.add("dead", dace.int64, at=edge)
    sdfg.add_symbol("U", dace.int32)
    sdfg.symbol_repo.add_relation(symbolic.as_relation("i < U"), at=loop)
    with pytest.raises(ValueError, match="i < U"):
        sdfg.remove_symbol("U")
    RemoveUnusedSymbols().apply_pass(sdfg, {})
    assert "U" in sdfg.symbols and not edge.assignments
    sdfg.validate()


# Reproducer: RemoveUnusedSymbols deleted a dead assignment with a declared type and made the SDFG invalid
# Reproducer: ConditionalBlock.add_branch kept a shape symbol that a map in the branch binds
def test_a_branch_releases_the_symbols_its_scopes_bind():
    sdfg = dace.SDFG("branch_scopes")
    with pytest.warns(UserWarning, match="is not declared"):
        sdfg.add_transient("T", ["p"], dace.float64)
    block = ConditionalBlock("block")
    sdfg.add_node(block, is_start_block=True)
    branch = ControlFlowRegion("branch")
    branch.add_state("state", is_start_block=True).add_map("m", {"p": "0:4"})
    block.add_branch(None, branch)
    assert "p" not in sdfg.symbols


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
    test_renaming_a_bound_name_renames_its_declaration()
    test_unrolling_keeps_the_declarations_of_inner_loops()
    test_the_type_declared_for_an_assignment_wins()
    test_removing_unused_symbols_respects_the_declarations_of_scopes()
    test_a_branch_releases_the_symbols_its_scopes_bind()
    test_a_nested_sdfg_takes_the_types_of_its_parent()
    test_loading_an_old_file_moves_types_into_the_scopes_that_bind_them()
