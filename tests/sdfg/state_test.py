# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import warnings
from copy import deepcopy
from unittest import mock

import pytest

import dace
from dace import subsets as sbs
from dace.sdfg import utils as sdutil
from dace.sdfg.scope import get_node_schedule, is_in_scope
from dace.sdfg.state import BreakBlock, ContinueBlock, ControlFlowBlock, ControlFlowRegion, ReturnBlock, SDFGState


def test_read_write_set():
    sdfg = dace.SDFG("graph")
    sdfg.add_array("A", [10], dace.float64)
    sdfg.add_array("B", [10], dace.float64)
    sdfg.add_array("C", [10], dace.float64)
    state = sdfg.add_state("state")
    task1 = state.add_tasklet("work1", {"A"}, {"B"}, "B = A + 1")
    task2 = state.add_tasklet("work2", {"B"}, {"C"}, "C = B + 1")
    read_a = state.add_access("A")
    rw_b = state.add_access("B")
    write_c = state.add_access("C")
    state.add_memlet_path(read_a, task1, dst_conn="A", memlet=dace.Memlet("A[2]"))
    state.add_memlet_path(task1, rw_b, src_conn="B", memlet=dace.Memlet("B[2]"))
    state.add_memlet_path(rw_b, task2, dst_conn="B", memlet=dace.Memlet("B[2]"))
    state.add_memlet_path(task2, write_c, src_conn="C", memlet=dace.Memlet("C[2]"))

    read_set, write_set = state.read_and_write_sets()
    assert {"B", "A"} == read_set
    assert {"C", "B"} == write_set


def test_read_write_set_y_formation():
    sdfg = dace.SDFG("graph")
    state = sdfg.add_state("state")
    sdfg.add_array("A", [2], dace.float64)
    sdfg.add_array("B", [2], dace.float64)
    sdfg.add_array("C", [2], dace.float64)
    task1 = state.add_tasklet("work1", {"A"}, {"B"}, "B = A + 1")
    task2 = state.add_tasklet("work2", {"B"}, {"C"}, "C += B + 1")
    task3 = state.add_tasklet("work3", {"A"}, {"B"}, "B = A + 2")
    read_a = state.add_access("A")
    rw_b = state.add_access("B")
    write_c = state.add_access("C")
    state.add_memlet_path(read_a, task1, dst_conn="A", memlet=dace.Memlet(data="A", subset="0"))
    state.add_memlet_path(read_a, task3, dst_conn="A", memlet=dace.Memlet(data="A", subset="1"))
    state.add_memlet_path(task1, rw_b, src_conn="B", memlet=dace.Memlet(data="B", subset="0"))
    state.add_memlet_path(task3, rw_b, src_conn="B", memlet=dace.Memlet(data="B", subset="0"))
    state.add_memlet_path(rw_b, task2, dst_conn="B", memlet=dace.Memlet(data="B", subset="0"))
    state.add_memlet_path(task2, write_c, src_conn="C", memlet=dace.Memlet(data="C", subset="0"))

    read_set, write_set = state.read_and_write_sets()
    assert {"B", "A"} == read_set
    assert {"C", "B"} == write_set


def test_deepcopy_state():
    N = dace.symbol("N")

    @dace.program
    def double_loop(arr: dace.float32[N]):
        for i in range(N):
            arr[i] *= 2
        for i in range(N):
            arr[i] *= 2

    sdfg = double_loop.to_sdfg()
    copied_sdfg = deepcopy(sdfg)
    copied_sdfg.validate()


def test_read_and_write_set_filter():
    sdfg = dace.SDFG("graph")
    state = sdfg.add_state("state")
    sdfg.add_array("A", [2, 2], dace.float64)
    sdfg.add_scalar("B", dace.float64)
    sdfg.add_array("C", [2, 2], dace.float64)
    A, B, C = (state.add_access(name) for name in ("A", "B", "C"))

    state.add_nedge(
        A,
        B,
        dace.Memlet("B[0] -> [0, 0]"),
    )
    state.add_nedge(
        B,
        C,
        dace.Memlet("C[1, 1] -> [0]"),
    )
    state.add_nedge(
        B,
        C,
        dace.Memlet("B[0] -> [0, 0]"),
    )
    sdfg.validate()

    expected_reads = {
        "A": [sbs.Range.from_string("0, 0")],
        "B": [sbs.Range.from_string("0")],
    }
    expected_writes = {
        "B": [sbs.Range.from_string("0")],
        "C": [sbs.Range.from_string("0, 0"), sbs.Range.from_string("1, 1")],
    }
    read_set, write_set = state._read_and_write_sets()

    for expected_sets, computed_sets in [(expected_reads, read_set), (expected_writes, write_set)]:
        assert expected_sets.keys() == computed_sets.keys(), (
            f"Expected the set to contain '{expected_sets.keys()}' but got '{computed_sets.keys()}'."
        )
        for access_data in expected_sets.keys():
            for exp in expected_sets[access_data]:
                found_match = False
                for res in computed_sets[access_data]:
                    if res == exp:
                        found_match = True
                        break
                assert found_match, f"Could not find the subset '{exp}' only got '{computed_sets}'"


def test_read_and_write_set_selection():
    sdfg = dace.SDFG("graph")
    state = sdfg.add_state("state")
    sdfg.add_array("A", [2, 2], dace.float64)
    sdfg.add_scalar("B", dace.float64)
    A, B = (state.add_access(name) for name in ("A", "B"))

    state.add_nedge(
        A,
        B,
        dace.Memlet("A[0, 0]"),
    )
    sdfg.validate()

    expected_reads = {
        "A": [sbs.Range.from_string("0, 0")],
    }
    expected_writes = {
        "B": [sbs.Range.from_string("0")],
    }
    read_set, write_set = state._read_and_write_sets()

    for expected_sets, computed_sets in [(expected_reads, read_set), (expected_writes, write_set)]:
        assert expected_sets.keys() == computed_sets.keys(), (
            f"Expected the set to contain '{expected_sets.keys()}' but got '{computed_sets.keys()}'."
        )
        for access_data in expected_sets.keys():
            for exp in expected_sets[access_data]:
                found_match = False
                for res in computed_sets[access_data]:
                    if res == exp:
                        found_match = True
                        break
                assert found_match, f"Could not find the subset '{exp}' only got '{computed_sets}'"


def test_read_and_write_set_names():
    sdfg = dace.SDFG("test_read_and_write_set_names")
    state = sdfg.add_state(is_start_block=True)

    # The arrays use different symbols for their sizes, but they are known to be the
    #  same. This happens for example if the SDFG is the result of some automatic
    #  translation from another IR, such as GTIR in GT4Py.
    names = ["A", "B"]
    for name in names:
        sdfg.add_symbol(f"{name}_size_0", dace.int32)
        sdfg.add_symbol(f"{name}_size_1", dace.int32)
        sdfg.add_array(
            name,
            shape=(f"{name}_size_0", f"{name}_size_1"),
            dtype=dace.float64,
            transient=False,
        )
    A, B = (state.add_access(name) for name in names)

    # Print copy `A` into `B`.
    #  Because, `dst_subset` is `None` we expect that everything is transferred.
    state.add_nedge(
        A,
        B,
        dace.Memlet("A[0:A_size_0, 0:A_size_1]"),
    )
    expected_read_set = {
        "A": [sbs.Range.from_string("0:A_size_0, 0:A_size_1")],
    }
    expected_write_set = {
        "B": [sbs.Range.from_string("0:B_size_0, 0:B_size_1")],
    }
    read_set, write_set = state._read_and_write_sets()

    for expected_sets, computed_sets in [(expected_read_set, read_set), (expected_write_set, write_set)]:
        assert expected_sets.keys() == computed_sets.keys(), (
            f"Expected the set to contain '{expected_sets.keys()}' but got '{computed_sets.keys()}'."
        )
        for access_data in expected_sets.keys():
            for exp in expected_sets[access_data]:
                found_match = False
                for res in computed_sets[access_data]:
                    if res == exp:
                        found_match = True
                        break
                assert found_match, f"Could not find the subset '{exp}' only got '{computed_sets}'"


def test_add_mapped_tasklet():
    sdfg = dace.SDFG("test_add_mapped_tasklet")
    state = sdfg.add_state(is_start_block=True)

    for name in "AB":
        sdfg.add_array(name, (10, 10), dace.float64)
    A, B = (state.add_access(name) for name in "AB")

    tsklt, me, mx = state.add_mapped_tasklet(
        "test_map",
        map_ranges={"i": "0:10", "j": "0:10"},
        inputs={"__in": dace.Memlet("A[i, j]")},
        code="__out = math.sin(__in)",
        outputs={"__out": dace.Memlet("B[j, i]")},
        external_edges=True,
        output_nodes=[B],
        input_nodes={A},
    )
    sdfg.validate()
    assert all(out_edge.dst is B for out_edge in state.out_edges(mx))
    assert all(in_edge.src is A for in_edge in state.in_edges(me))


def _make_find_upstream_and_downstream_node_test_sdfg():
    sdfg = dace.SDFG("find_u_d_stream_node_test_sdfg")
    state = sdfg.add_state()

    for name in "ab":
        sdfg.add_array(name, shape=(10,), dtype=dace.float64, transient=True)
    a, b = (state.add_access(name) for name in "ab")

    tlet, me, mx = state.add_mapped_tasklet(
        "computation",
        map_ranges={"__i": "0:10"},
        inputs={"__in": dace.Memlet("a[__i]")},
        code="__out = __in + 1.0",
        outputs={"__out": dace.Memlet("b[__i]")},
        external_edges=True,
        input_nodes={a},
        output_nodes={b},
    )
    sdfg.validate()

    return sdfg, state, a, me, tlet, mx, b


def test_find_upstream_nodes():
    sdfg, state, a, me, tlet, _, _ = _make_find_upstream_and_downstream_node_test_sdfg()

    found = sdutil.find_upstream_nodes(
        node_to_start=tlet,
        state=state,
    )
    assert found == {a, me, tlet}


def test_find_upstream_nodes_bloking():
    sdfg, state, a, me, tlet, _, _ = _make_find_upstream_and_downstream_node_test_sdfg()

    seen = {me}
    found = sdutil.find_upstream_nodes(
        node_to_start=tlet,
        state=state,
        seen=seen,
    )
    assert found is seen
    assert found == {me, tlet}


def test_find_downstream_nodes():
    sdfg, state, _, _, tlet, mx, b = _make_find_upstream_and_downstream_node_test_sdfg()

    found = sdutil.find_downstream_nodes(
        node_to_start=tlet,
        state=state,
    )
    assert found == {tlet, mx, b}


def test_find_downstream_nodes_bloking():
    sdfg, state, _, _, tlet, mx, b = _make_find_upstream_and_downstream_node_test_sdfg()

    seen = {mx}
    found = sdutil.find_downstream_nodes(
        node_to_start=tlet,
        state=state,
        seen=seen,
    )
    assert found is seen
    assert found == {mx, tlet}


def _make_ambiguous_start_region():
    """A region whose start block is only resolvable through `_start_block`.

    The two blocks are unconnected, so `source_nodes()` is ambiguous and the explicitly
    set start block is the only thing that disambiguates it.
    """
    sdfg = dace.SDFG("cfg_start_block")
    cfg = ControlFlowRegion("cfg", sdfg)
    sdfg.add_node(cfg, is_start_block=True)
    other = cfg.add_state("other")
    start = cfg.add_state("start", is_start_block=True)
    assert cfg.start_block is start
    return cfg, other, start


def test_start_block_survives_removal_of_another_block():
    cfg, other, start = _make_ambiguous_start_region()

    cfg.remove_node(other)

    assert cfg.start_block is start
    # The index used to be left at 1 while only one block remained, which put a stale,
    # out-of-range `start_block` into the serialized SDFG and changed its hash.
    assert cfg._start_block is None or cfg._start_block < cfg.number_of_nodes()
    serialized_start = cfg.to_json(parent=cfg.parent_graph).get("start_block")
    assert serialized_start is None or serialized_start < cfg.number_of_nodes()


def test_start_block_repinned_when_start_block_removed():
    cfg, other, start = _make_ambiguous_start_region()

    cfg.remove_node(start)

    # The removal leaves a single source, so the pin names it rather than being cleared: a cleared
    # pin is not reconstructed by the getter and to_json would serialize the absence.
    assert cfg.start_block is other
    assert cfg.node(cfg._start_block) is other


@pytest.mark.parametrize("cls", [SDFGState, BreakBlock, ContinueBlock, ReturnBlock])
def test_every_control_flow_block_answers_the_meta_access_queries(cls):
    """Callers dispatch on ControlFlowBlock -- offload_to_accelerator guards on exactly that
    isinstance and then calls replace_meta_accesses -- so the query has to be answerable by every
    block, not only by the two regions that have meta accesses. It was declared on
    AbstractControlFlowRegion, which BreakBlock is not: tsvc ext_break_capture lost its whole GPU
    column to `'BreakBlock' object has no attribute 'replace_meta_accesses'`."""
    block = cls("b")

    assert isinstance(block, ControlFlowBlock)
    assert block.get_meta_codeblocks() == []
    assert block.get_meta_read_memlets() == []
    assert block.replace_meta_accesses({"a": "a_gpu"}) is None


def test_removing_a_path_between_access_nodes_and_a_tasklet_removes_only_the_tasklet_connectors():
    """An access node has no connectors: removing its edge must not ask it to drop ``None``, which warns."""
    sdfg = dace.SDFG("remove_memlet_path_connectorless")
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_array("B", [1], dace.float64)
    state = sdfg.add_state()
    tasklet = state.add_tasklet("copy", {"a"}, {"b"}, "b = a")
    read = state.add_edge(state.add_read("A"), None, tasklet, "a", dace.Memlet("A[0]"))
    write = state.add_edge(tasklet, "b", state.add_write("B"), None, dace.Memlet("B[0]"))

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        state.remove_memlet_path(read)
        state.remove_memlet_path(write)

    assert not tasklet.in_connectors and not tasklet.out_connectors


def two_accesses_through_one_scope_connector(write: bool) -> tuple[SDFGState, list, object]:
    """A map whose two inner access nodes share one connector: the state, the inner edges and the outer one."""
    sdfg = dace.SDFG("shared_scope_connector")
    sdfg.add_array("A", [8, 2], dace.float64)
    state = sdfg.add_state()
    entry, map_exit = state.add_map("m", {"i": "0:8"})
    scope = map_exit if write else entry
    scope.add_in_connector("IN_A")
    scope.add_out_connector("OUT_A")
    inner = []
    for column, name in enumerate(("first", "second")):
        sdfg.add_transient(name, [1], dace.float64)
        value, element = state.add_access(name), dace.Memlet(f"A[i, {column}]")
        if write:
            tasklet = state.add_tasklet(name, {}, {"o"}, f"o = {column + 1}")
            state.add_nedge(entry, tasklet, dace.Memlet())
            state.add_edge(tasklet, "o", value, None, dace.Memlet(f"{name}[0]"))
            inner.append(state.add_edge(value, None, map_exit, "IN_A", element))
        else:
            inner.append(state.add_edge(entry, "OUT_A", value, None, element))
            state.add_nedge(value, map_exit, dace.Memlet())
    whole = dace.Memlet("A[0:8, 0:2]")
    if write:
        outer = state.add_edge(map_exit, "OUT_A", state.add_write("A"), None, whole)
    else:
        outer = state.add_edge(state.add_read("A"), None, entry, "IN_A", whole)
    return state, inner, outer


def test_removing_one_write_leaves_the_map_exit_connector_its_other_writes_share():
    """The edge behind the exit went with the first write, and the second one led nowhere."""
    state, writes, outer = two_accesses_through_one_scope_connector(write=True)
    state.remove_memlet_path(writes[0])
    assert state.memlet_path(writes[1]) == [writes[1], outer]
    state.sdfg.validate()
    state.remove_memlet_path(writes[1])
    assert outer not in state.edges() and not outer.src.in_connectors and not outer.src.out_connectors


def test_removing_the_edge_behind_a_map_exit_removes_the_write():
    state, _, outer = two_accesses_through_one_scope_connector(write=True)
    state.remove_memlet_path(outer)
    assert outer not in state.edges() and outer.dst not in state.nodes()


def test_removing_the_edge_ahead_of_a_map_entry_keeps_it_for_the_other_reads():
    state, reads, outer = two_accesses_through_one_scope_connector(write=False)
    state.remove_memlet_path(outer)
    assert reads[0] not in state.edges() and state.memlet_path(reads[1]) == [outer, reads[1]]


# Reproducer: a state-local transient scalar that a tasklet names in its code became a state argument.
def test_a_local_transient_scalar_a_tasklet_names_is_no_argument() -> None:
    sdfg = dace.SDFG("named_local_scalar")
    sdfg.add_scalar("s", dace.float64, transient=True)
    sdfg.add_array("B", [4], dace.float64)
    state = sdfg.add_state()
    writer = state.add_tasklet("writer", {}, {"c"}, "c = 1.0")
    state.add_edge(writer, "c", state.add_write("s"), None, dace.Memlet("s[0]"))
    reader = state.add_tasklet("reader", {}, {"b"}, "b = s")
    state.add_edge(reader, "b", state.add_write("B"), None, dace.Memlet("B[0]"))

    assert list(state.arglist()) == ["B"]


def test_a_state_moves_whole_into_an_empty_one():
    """The lowering of a map moves the state around it: as many nodes and edges as there are, once per map."""
    sdfg = dace.SDFG("moves_whole")
    for name in "AB":
        sdfg.add_array(name, [4], dace.float64)
    source = sdfg.add_state("source", is_start_block=True)
    target = sdfg.add_state_after(source, "target")
    nests = []
    for name in ("first", "second"):
        inner = dace.SDFG(name)
        for data in "ab":
            inner.add_array(data, [4], dace.float64)
        inner.add_loop(None, inner.add_state(), None, "i", "i < 2", "0", "i + 1")
        nests.append(source.add_nested_sdfg(inner, {"a"}, {"b"}))
        source.add_edge(source.add_read("A"), None, nests[-1], "a", dace.Memlet("A[0:4]"))
        source.add_edge(nests[-1], "b", source.add_write("B"), None, dace.Memlet("B[0:4]"))
    nodes, edges = source.nodes(), source.edges()
    with mock.patch.object(SDFGState, "add_edge", autospec=True) as added:
        source.move_contents_to(target)
    assert not added.called
    assert source.is_empty() and not source.edges() and source.scope_children() == {None: []}
    assert target.nodes() == nodes and target.edges() == edges and target.node_id(nodes[-1]) == len(nodes) - 1
    assert all(nest.sdfg.parent is target and nest.sdfg.parent_sdfg is sdfg for nest in nests)
    kept = list(sdfg.cfg_list)
    sdfg.reset_cfg_list()
    assert kept == sdfg.cfg_list and len(kept) == 5
    with pytest.raises(ValueError, match="not an empty state"):
        source.move_contents_to(target)


def test_scope_schedule_queries_do_not_copy_the_scope_dict() -> None:
    """get_node_schedule and is_in_scope ask for single parents: a copy of the whole map per query is quadratic."""
    sdfg = dace.SDFG("scope_queries")
    sdfg.add_array("A", [4], dace.float64)
    sdfg.add_array("B", [4], dace.float64)
    state = sdfg.add_state("main", is_start_block=True)
    tasklet, entry, _ = state.add_mapped_tasklet(
        "work",
        {"i": "0:4"},
        {"x": dace.Memlet("A[i]")},
        "y = x + 1.0",
        {"y": dace.Memlet("B[i]")},
        external_edges=True,
    )
    entry.map.schedule = dace.ScheduleType.GPU_Device
    state.scope_dict()

    with mock.patch.object(SDFGState, "scope_dict", autospec=True, side_effect=SDFGState.scope_dict) as copied:
        assert get_node_schedule(sdfg, state, tasklet) == dace.ScheduleType.GPU_Device
        assert is_in_scope(sdfg, state, tasklet, [dace.ScheduleType.GPU_Device])
    assert copied.call_count == 0


def test_unordered_arglist_with_empty_shared_transients_skips_recomputation() -> None:
    """Passing an explicit empty shared_transients list does not recompute sdfg.shared_transients()."""
    sdfg = dace.SDFG("empty_shared")
    sdfg.add_array("A", [4], dace.float64)
    state = sdfg.add_state("s0", is_start_block=True)
    state.add_read("A")

    with mock.patch.object(sdfg, "shared_transients", wraps=sdfg.shared_transients) as scanned:
        state.unordered_arglist(shared_transients=[])
    assert scanned.call_count == 0


def test_map_ranges_are_a_mapping_or_any_sequence_of_pairs():
    state = dace.SDFG("map_ranges").add_state()
    pairs = [("i", "0:4"), ("j", "0:8:2")]
    maps = [state.add_map("m", ranges)[0].map for ranges in (dict(pairs), pairs, tuple(pairs))]
    assert all(m.params == ["i", "j"] and m.range == maps[0].range for m in maps)


if __name__ == "__main__":
    test_a_state_moves_whole_into_an_empty_one()
    test_scope_schedule_queries_do_not_copy_the_scope_dict()
    test_unordered_arglist_with_empty_shared_transients_skips_recomputation()
    test_read_and_write_set_selection()
    test_read_and_write_set_filter()
    test_read_write_set()
    test_read_write_set_y_formation()
    test_read_and_write_set_names()
    test_deepcopy_state()
    test_add_mapped_tasklet()
    test_find_upstream_nodes()
    test_find_upstream_nodes_bloking()
    test_find_downstream_nodes()
    test_find_downstream_nodes_bloking()
    test_start_block_survives_removal_of_another_block()
    test_start_block_repinned_when_start_block_removed()
    for _cls in (SDFGState, BreakBlock, ContinueBlock, ReturnBlock):
        test_every_control_flow_block_answers_the_meta_access_queries(_cls)
    test_removing_a_path_between_access_nodes_and_a_tasklet_removes_only_the_tasklet_connectors()
    test_removing_one_write_leaves_the_map_exit_connector_its_other_writes_share()
    test_removing_the_edge_behind_a_map_exit_removes_the_write()
    test_removing_the_edge_ahead_of_a_map_entry_keeps_it_for_the_other_reads()
    test_a_local_transient_scalar_a_tasklet_names_is_no_argument()
    test_map_ranges_are_a_mapping_or_any_sequence_of_pairs()
