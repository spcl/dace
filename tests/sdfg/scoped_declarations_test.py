# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests the types of names that loops, maps and interstate edges bind, through copies, renames, removals and files."""

import re

import dace
from dace import symbolic
from dace.properties import CodeBlock
from dace.sdfg.state import LoopRegion
from dace.sdfg.type_inference import infer_iteration_symbol_type
from dace.sdfg.utils import inline_control_flow_regions
from dace.transformation.interstate import LoopToMap
from dace.transformation.interstate.loop_unroll import LoopUnroll
from dace.transformation.passes.prune_symbols import RemoveUnusedSymbols


def writing_loop(name: str) -> LoopRegion:
    """``for i in 0:N: A[i] = 1``. The start makes ``i`` 64-bit."""
    loop = LoopRegion(name, "i < N", "i", "i = dace.int64(0)", "i = i + 1")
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


# Reproducer: LoopUnroll copied an inner loop without its declarations
def test_unrolling_keeps_the_declarations_of_inner_loops():
    sdfg = dace.SDFG("unrolled_declaration")
    sdfg.add_symbol("N", dace.int32)
    sdfg.add_array("A", ["N"], dace.float64)
    outer = LoopRegion("outer", "j < 2", "j", "j = 0", "j = j + 1")
    sdfg.add_node(outer, is_start_block=True)
    inner = writing_loop("inner")
    outer.add_node(inner, is_start_block=True)
    LoopUnroll.apply_to(sdfg, loop=outer)
    sdfg.validate()
    copies = [region for region in sdfg.all_control_flow_regions() if isinstance(region, LoopRegion)]
    assert [region.new_symbols(sdfg.symbols) for region in copies] == [{"i": dace.int64}] * 2


def test_an_assigned_name_takes_the_type_of_its_value_or_the_default():
    sdfg = dace.SDFG("assigned_types")
    sdfg.add_symbol("N", dace.int64)
    edge = dace.InterstateEdge(assignments={"k": "N", "unknown": "undeclared_function(N)"})
    sdfg.add_edge(sdfg.add_state(is_start_block=True), sdfg.add_state(), edge)
    assert edge.new_symbols(sdfg, sdfg.symbols) == {"k": dace.int64, "unknown": symbolic.DEFAULT_SYMBOL_TYPE}


# Reproducer: RemoveUnusedSymbols removed a symbol that a premise uses
def test_removing_unused_symbols_keeps_the_symbols_of_premises():
    sdfg, _ = loop_sdfg()
    sdfg.add_symbol("U", dace.int32)
    sdfg.add_symbol_relation("N < U")
    RemoveUnusedSymbols().apply_pass(sdfg, {})
    assert "U" in sdfg.symbols


# Reproducer: an expansion gave its symbols a guessed type instead of the type around the node
def test_a_nested_sdfg_takes_the_types_of_its_parent():
    sdfg = dace.SDFG("mapped_types")
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_array("A", ["M"], dace.float64)
    inner = dace.SDFG("inner")
    inner.add_symbol("N", dace.int64)
    inner.add_array("A", ["N"], dace.float64)
    inner.add_transient("T", [symbolic.pystr_to_symbolic("K + 1")], dace.float64)
    state = inner.add_state(is_start_block=True)
    state.add_nedge(state.add_access("T"), state.add_write("A"), dace.Memlet("A[0]"))
    outer_state = sdfg.add_state(is_start_block=True)
    node = outer_state.add_nested_sdfg(inner, {}, {"A": None}, {"N": "M", "K": "M - 1"})
    outer_state.add_edge(node, "A", outer_state.add_write("A"), None, dace.Memlet("A[0:M]"))
    assert inner.symbols == {"N": dace.int64, "K": dace.int64}


# Reproducer: elements built from a loop lost the type of its iterator, which then overflowed
def test_the_type_of_an_iterator_follows_its_range():
    rebuilt = loop_sdfg()[0].as_schedule_tree().as_sdfg()
    [loop] = [region for region in rebuilt.all_control_flow_regions() if isinstance(region, LoopRegion)]
    assert loop.new_symbols(rebuilt.symbols) == {"i": dace.int64}

    sdfg, _ = loop_sdfg()
    inline_control_flow_regions(sdfg)
    sdfg.validate()
    assert re.search(r"int64_t i\b", sdfg.generate_code()[0].clean_code)

    sdfg, _ = loop_sdfg()
    assert sdfg.apply_transformations(LoopToMap) == 1
    [(entry, state)] = [(n, s) for n, s in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry)]
    assert entry.new_symbols(sdfg, state, sdfg.symbols) == {"i": dace.int64}


def without_repository(sdfg: dace.SDFG, **symbols: str) -> dict:
    """The JSON of ``sdfg`` as DaCe wrote it before the symbol repository: every name is in ``symbols``."""
    obj = sdfg.to_json()
    del obj["attributes"]["symbol_repo"]
    obj["attributes"]["symbols"].update(symbols)
    return obj


# Reproducer: a file that lists a loop iterator or map parameter as a symbol failed validation
def test_loading_an_old_file_drops_listed_iterators():
    sdfg, loop = loop_sdfg()
    loop.init_statement = CodeBlock("i = 0")
    loaded = dace.SDFG.from_json(without_repository(sdfg, i="int64"))
    loaded.validate()
    assert "i" not in loaded.symbols
    assert loaded.start_block.new_symbols(loaded.symbols) == {"i": dace.int64}

    loaded = dace.SDFG.from_json(without_repository(map_sdfg()[0], i="int64"))
    loaded.validate()
    assert "i" not in loaded.symbols


# Reproducer (never remove): an undeclared bound gave an iterator no type, and a bound over an earlier parameter
# of the same map gave the default type (type_inference.py, nodes.py) (#2673)
def test_every_iterator_has_a_type():
    assert infer_iteration_symbol_type("N", symbols={}) == dace.int32
    sdfg = dace.SDFG("triangular_map")
    sdfg.add_symbol("N", dace.int64)
    state = sdfg.add_state(is_start_block=True)
    entry, _ = state.add_map("m", {"i": "0:N", "j": "0:i"})
    assert entry.new_symbols(sdfg, state, sdfg.symbols) == {"i": dace.int64, "j": dace.int64}


# Reproducer (never remove): SymPy failed to order two typed constants (npbench resnet on GPU, #2673)
def test_a_bound_with_a_repeated_literal_has_a_type():
    bound = symbolic.pystr_to_symbolic("int_ceil(C*(H + 2)*(W + 2), 32) - 1")
    assert infer_iteration_symbol_type(0, bound, symbols=dict.fromkeys("CHW", dace.int64)) == dace.int64
    constants = [symbolic.TypedConstant(2, dtype) for dtype in (dace.int32, dace.int64)]
    assert constants[0].compare(constants[1]) == -constants[1].compare(constants[0]) != 0


if __name__ == "__main__":
    test_a_bound_with_a_repeated_literal_has_a_type()
    test_unrolling_keeps_the_declarations_of_inner_loops()
    test_an_assigned_name_takes_the_type_of_its_value_or_the_default()
    test_removing_unused_symbols_keeps_the_symbols_of_premises()
    test_a_nested_sdfg_takes_the_types_of_its_parent()
    test_the_type_of_an_iterator_follows_its_range()
    test_loading_an_old_file_drops_listed_iterators()
    test_every_iterator_has_a_type()
