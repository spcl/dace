# Copyright 2019-2024 ETH Zurich and the DaCe authors. All rights reserved.
import warnings
from copy import deepcopy

import dace
from dace import subsets as sbs
from dace.sdfg import utils as sdutil
from dace.sdfg.state import ControlFlowRegion, StateSubgraphView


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


def test_start_block_reset_when_start_block_removed():
    cfg, other, start = _make_ambiguous_start_region()

    cfg.remove_node(start)

    assert cfg._start_block is None
    assert cfg.start_block is other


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


def test_read_and_write_set_names_match_subsets():
    """The names are found without the subsets, including in a subgraph and with empty memlets."""
    sdfg = dace.SDFG("names")
    for name in "ABCD":
        sdfg.add_array(name, [10], dace.float64)
    state = sdfg.add_state()
    a, b, c, d = (state.add_access(name) for name in "ABCD")
    state.add_nedge(a, b, dace.Memlet("A[0:10]"))
    state.add_nedge(b, c, dace.Memlet("B[0:10]"))
    state.add_nedge(c, d, dace.Memlet())  # Only orders the nodes

    assert state.read_and_write_sets() == ({"A", "B"}, {"B", "C"})
    subgraph = StateSubgraphView(state, [b, c, d])
    assert subgraph.read_and_write_sets() == ({"B"}, {"C"})
    reads, writes = state._read_and_write_sets()
    assert state.read_and_write_sets() == (set(reads), set(writes))


def test_source_and_sink_nodes():
    region = ControlFlowRegion("region")
    first, second, third = (region.add_state(name) for name in ("first", "second", "third"))
    region.add_edge(first, second, dace.InterstateEdge())
    assert region.source_nodes() == [first, third]
    assert region.sink_nodes() == [second, third]
    region.add_edge(third, third, dace.InterstateEdge())
    assert region.source_nodes() == [first]
    assert region.sink_nodes() == [second]
    region.remove_node(first)
    assert region.source_nodes() == [second]


def test_data_names_include_structure_members():
    sdfg = dace.SDFG("members")
    sdfg.add_array("A", [10], dace.float64)
    assert set(sdfg.arrays.keys()) == {"A"}
    sdfg.add_datadesc("S", dace.data.Structure({"x": dace.data.Array(dace.float64, [10])}, name="S"))
    assert set(sdfg.arrays.keys()) == {"A", "S", "S.x"}


if __name__ == "__main__":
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
    test_start_block_reset_when_start_block_removed()
    test_removing_a_path_between_access_nodes_and_a_tasklet_removes_only_the_tasklet_connectors()
    test_read_and_write_set_names_match_subsets()
    test_source_and_sink_nodes()
    test_data_names_include_structure_members()
