# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Shared reaching-write analysis for the value-forwarding family (ticket 10-A, template A)."""

from eliminate_copy_back_test import deposit
from fill_through_copies_test import fill_then_copies_sdfg
from fold_scalar_read_copies_test import broadcast_by_a_map, copy_beside_a_writer, doubled
from forward_copies_map_test import column_copy_sdfg, halo_sdfg
from forward_copies_offset_test import shifted_copy_sdfg

import dace
from dace import subsets
from dace.sdfg import nodes
from dace.transformation.passes.canonicalize import value_forwarding as vf
from dace.transformation.passes.canonicalize.value_forwarding import Copy, Fill, Store

N = dace.symbol("N")


@dace.program
def same_iteration_round_trip(
    a: dace.float64[N], b: dace.float64[N], c: dace.float64[N], d: dace.float64[N], e: dace.float64[N]
):
    """TSVC s323: ``a[i]`` is stored and reloaded at the SAME ``i`` (copied from the member test)."""
    for i in range(1, N):
        a[i] = b[i - 1] + c[i] * d[i]
        b[i] = a[i] + c[i] * e[i]


def prepared(program: dace.program) -> dace.SDFG:
    """``program`` as an SDFG with the loop bodies fused into one state each (copied from the member test)."""
    from dace.transformation.interstate.state_fusion_with_happens_before import StateFusionExtended
    from dace.transformation.passes.canonicalize.idiom_recognition.lift_preprocess import LiftPreprocess
    from dace.transformation.passes.pattern_matching import PatternMatchAndApplyRepeated

    sdfg = program.to_sdfg(simplify=True)
    PatternMatchAndApplyRepeated([StateFusionExtended()]).apply_pass(sdfg, {})
    LiftPreprocess().apply_pass(sdfg, {})
    return sdfg


def test_offset_copy_finds_shifted_source():
    """A shifted copy read later reads its source at the shifted index."""
    sdfg = shifted_copy_sdfg(write_between=False)
    matches = [value for value in vf.reaching_writes(sdfg).values() if isinstance(value, Copy) and value.src == "q"]
    assert matches
    assert all(isinstance(item.subset, subsets.Range) for item in matches)


def test_copy_map_finds_column_source():
    """A transposed column copy read element by element is read from the column."""
    sdfg = column_copy_sdfg("column_copy")
    matches = [value for value in vf.reaching_writes(sdfg).values() if isinstance(value, Copy) and value.src == "pos"]
    assert matches


def test_copy_map_finds_halo_source():
    """A clamped halo gather is read from its source at the clamped index."""
    sdfg = halo_sdfg("halo_gather")
    matches = [value for value in vf.reaching_writes(sdfg).values() if isinstance(value, Copy) and value.src == "T"]
    assert matches


def test_store_to_load_finds_tasklet_output():
    """A value stored this iteration is read from the storing tasklet."""
    sdfg = prepared(same_iteration_round_trip)
    matches = [value for value in vf.reaching_writes(sdfg).values() if isinstance(value, Store)]
    assert matches
    assert all(isinstance(item.tasklet, nodes.Tasklet) and item.connector for item in matches)


def test_copy_back_finds_in_place_target():
    """A slice update through a transient is a candidate to write its target in place."""
    sdfg = deposit.to_sdfg(simplify=True)
    matches = [value for value in vf.reaching_writes(sdfg).values() if isinstance(value, Copy) and value.src == "A"]
    assert matches


def test_fill_finds_constant():
    """Copies of a constant-filled array read the constant."""
    sdfg = fill_then_copies_sdfg()
    matches = [value for value in vf.reaching_writes(sdfg).values() if isinstance(value, Fill)]
    assert len(matches) == 2
    assert all("3" in item.value for item in matches)


def test_scalar_read_finds_source_element():
    """The frontend's scalar read copy reads the source element."""
    sdfg = doubled.to_sdfg(simplify=True)
    matches = [value for value in vf.reaching_writes(sdfg).values() if isinstance(value, Copy)]
    assert matches


def test_wcr_writer_refuses():
    """A WCR edge never forwards: it reads its destination."""
    sdfg = halo_sdfg("halo_wcr", body="o = v")
    wcr_edges = []
    for state in sdfg.states():
        for edge in state.edges():
            if edge.data.data == "padded" and isinstance(edge.src, nodes.Tasklet):
                edge.data.wcr = "lambda a, b: a + b"
                wcr_edges.append(edge)
    assert wcr_edges and all(vf.wcr_writer(edge) for edge in wcr_edges)
    matches = [value for value in vf.reaching_writes(sdfg).values() if isinstance(value, Copy) and value.src == "T"]
    assert not matches


def test_view_source_refuses():
    """A view bound to the scalar alone keeps it: the view would lose its binding."""
    sdfg = dace.SDFG("copy_out_of_a_view_bound_to_the_scalar")
    sdfg.add_view("v", [1], dace.float64)
    sdfg.add_scalar("s", dace.float64, transient=True)
    sdfg.add_array("B", [1], dace.float64)
    state = sdfg.add_state()
    produce = state.add_tasklet("produce", {}, {"o"}, "o = 3.0")
    view = state.add_access("v")
    state.add_edge(produce, "o", view, None, dace.Memlet("v[0]"))
    scalar = state.add_access("s")
    state.add_edge(view, "views", scalar, None, dace.Memlet("s[0]"))
    use = state.add_tasklet("use", {"x"}, {"y"}, "y = x")
    state.add_edge(scalar, None, use, "x", dace.Memlet("s[0]"))
    state.add_edge(use, "y", state.add_write("B"), None, dace.Memlet("B[0]"))
    sdfg.validate()
    assert vf.view_source(sdfg, "v")
    assert not vf.reaching_writes(sdfg)


def test_source_written_between_refuses():
    """A write to the source between the copy and the read keeps the copy."""
    sdfg = shifted_copy_sdfg(write_between=True)
    assert vf.source_written_between(sdfg, "q", sdfg.start_block)
    matches = [value for value in vf.reaching_writes(sdfg).values() if isinstance(value, Copy) and value.src == "q"]
    assert not matches


def test_nested_symbol_mapping_differs_refuses():
    """A copy broadcast into a nested SDFG stays: the connector must match the whole container."""
    sdfg = broadcast_by_a_map("broadcast_nested", nested=True)
    state = sdfg.start_state
    scalar = next(node for node in state.data_nodes() if node.data == "s")
    edge = state.out_edges(scalar)[0]
    assert vf.nested_symbol_mapping_differs(state, edge)
    assert not vf.reaching_writes(sdfg)
    assert not vf.reaching_writes(sdfg, scopes=False)
    assert not vf.reaching_writes(sdfg, scopes=True)


def test_scalar_broadcast_folds_with_scopes():
    """A plain broadcast reads the source element with scopes=True (the FINISH stage at :1050)."""
    sdfg = broadcast_by_a_map("broadcast_fold")
    assert not [value for value in vf.reaching_writes(sdfg, scopes=False).values() if isinstance(value, Copy)]
    matches = [value for value in vf.reaching_writes(sdfg, scopes=True).values() if isinstance(value, Copy)]
    assert matches
    assert vf.reaching_writes(sdfg)


def test_scalar_beside_unordered_writer_stays():
    """A copy beside an unordered overwrite stays: covered by the snapshot refusal, not a named predicate."""
    sdfg = copy_beside_a_writer(ordered=False)
    assert vf.reaching_writes(sdfg) == {}


if __name__ == "__main__":
    test_offset_copy_finds_shifted_source()
    test_copy_map_finds_column_source()
    test_copy_map_finds_halo_source()
    test_store_to_load_finds_tasklet_output()
    test_copy_back_finds_in_place_target()
    test_fill_finds_constant()
    test_scalar_read_finds_source_element()
    test_wcr_writer_refuses()
    test_view_source_refuses()
    test_source_written_between_refuses()
    test_nested_symbol_mapping_differs_refuses()
    test_scalar_broadcast_folds_with_scopes()
    test_scalar_beside_unordered_writer_stays()
