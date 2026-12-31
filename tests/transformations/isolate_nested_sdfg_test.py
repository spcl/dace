# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later

import random
from unittest import mock

import dace
from dace import nodes as dace_nodes
from dace.transformation.helpers import isolate_nested_sdfg


def count_node(sdfg: dace.SDFG | dace.SDFGState, node_type, return_nodes: bool = False):
    states = [sdfg] if isinstance(sdfg, dace.SDFGState) else sdfg.states()
    found_nodes = [node for state in states for node in state.nodes() if isinstance(node, node_type)]

    return found_nodes if return_nodes else len(found_nodes)


def count_writes(sdfg: dace.SDFG):
    """Count the number of write nodes.

    A write is defined as an incoming edge on an AccessNode. Thus this function
    essentially sums up the input degree of all AccessNodes.
    """
    nb_writes = 0
    for state in sdfg.states():
        for dnode in state.data_nodes():
            nb_writes += state.in_degree(dnode)
    return nb_writes


def _make_nested_sdfg_simple() -> dace.SDFG:
    """Make a simple nested SDFG."""
    sdfg = dace.SDFG("nested_sdfg")
    state = sdfg.add_state(is_start_block=True)

    for name in "AB":
        sdfg.add_array(
            name=name,
            shape=(10,),
            dtype=dace.float64,
            transient=False,
        )
    state.add_mapped_tasklet(
        "comp",
        map_ranges={"__i": "1:9"},
        inputs={"__in": dace.Memlet("A[__i]")},
        code="__out = __in + 1.0",
        outputs={"__out": dace.Memlet("B[__i]")},
        external_edges=True,
    )
    sdfg.validate()
    return sdfg


def _make_nested_sdfg_adding() -> dace.SDFG:
    """Make an SDFG that adds the inputs together."""
    sdfg = dace.SDFG("adding_nested_sdfg")
    state = sdfg.add_state(is_start_block=True)

    for name in "ABC":
        sdfg.add_array(
            name=name,
            shape=(10,),
            dtype=dace.float64,
            transient=False,
        )
    state.add_mapped_tasklet(
        "comp",
        map_ranges={"__i": "0:10"},
        inputs={
            "__in1": dace.Memlet("A[__i]"),
            "__in2": dace.Memlet("B[__i]"),
        },
        code="__out = __in1 + __in2",
        outputs={"__out": dace.Memlet("C[__i]")},
        external_edges=True,
    )
    sdfg.validate()
    return sdfg


def _make_already_isloated_nested_sdfg() -> tuple[dace.SDFG, dace.SDFGState, dace_nodes.NestedSDFG]:
    """Creates a nested SDFG that is already isolated."""
    outer_sdfg = dace.SDFG("already_isolate_nested_sdfg")
    state = outer_sdfg.add_state(is_start_block=True)

    for name in "AB":
        outer_sdfg.add_array(
            name=name,
            shape=(10,),
            dtype=dace.float64,
            transient=False,
        )

    inner_sdfg = _make_nested_sdfg_simple()
    nsdfg = state.add_nested_sdfg(
        sdfg=inner_sdfg,
        inputs={"A"},
        outputs={"B"},
        symbol_mapping={},
    )
    state.add_edge(state.add_access("A"), None, nsdfg, "A", dace.Memlet("A[0:10]"))
    state.add_edge(nsdfg, "B", state.add_access("B"), None, dace.Memlet("B[0:10]"))
    outer_sdfg.validate()

    return outer_sdfg, state, nsdfg


def _make_non_empty_pre_set_sdfg() -> tuple[dace.SDFG, dace.SDFGState, dace_nodes.NestedSDFG]:
    """Generates an SDFG that has a non empty pre set."""
    outer_sdfg = dace.SDFG("non_empty_pre_set_nested_sdfg")
    state = outer_sdfg.add_state(is_start_block=True)

    for name in "ABT":
        outer_sdfg.add_array(
            name=name,
            shape=(10,),
            dtype=dace.float64,
            transient=False,
        )
    outer_sdfg.arrays["T"].transient = True

    A, B, T = (state.add_access(name) for name in "ABT")

    state.add_mapped_tasklet(
        "outer_comp",
        map_ranges={"__i": "0:10"},
        inputs={"__in": dace.Memlet("A[__i]")},
        code="__out = __in + 2.0",
        outputs={"__out": dace.Memlet("T[__i]")},
        external_edges=True,
        input_nodes={A},
        output_nodes={T},
    )

    inner_sdfg = _make_nested_sdfg_simple()
    nsdfg = state.add_nested_sdfg(
        sdfg=inner_sdfg,
        inputs={"A"},
        outputs={"B"},
        symbol_mapping={},
    )
    state.add_edge(T, None, nsdfg, "A", dace.Memlet("T[0:10]"))
    state.add_edge(nsdfg, "B", B, None, dace.Memlet("B[0:10]"))
    outer_sdfg.validate()

    return outer_sdfg, state, nsdfg


def _make_non_empty_pre_set_sdfg_2() -> tuple[dace.SDFG, dace.SDFGState, dace_nodes.NestedSDFG]:
    outer_sdfg = dace.SDFG("non_empty_pre_set_nested_sdfg_2")
    state = outer_sdfg.add_state(is_start_block=True)

    for name in "ABCT":
        outer_sdfg.add_array(
            name=name,
            shape=(10,),
            dtype=dace.float64,
            transient=False,
        )
    outer_sdfg.arrays["T"].transient = True

    A, B, C, T = (state.add_access(name) for name in "ABCT")

    state.add_mapped_tasklet(
        "outer_comp",
        map_ranges={"__i": "0:10"},
        inputs={"__in": dace.Memlet("B[__i]")},
        code="__out = __in + 2.0",
        outputs={"__out": dace.Memlet("T[__i]")},
        external_edges=True,
        input_nodes={B},
        output_nodes={T},
    )

    inner_sdfg = _make_nested_sdfg_adding()
    nsdfg = state.add_nested_sdfg(
        sdfg=inner_sdfg,
        inputs={"A", "B"},
        outputs={"C"},
        symbol_mapping={},
    )

    state.add_edge(A, None, nsdfg, "A", dace.Memlet("A[0:10]"))
    state.add_edge(T, None, nsdfg, "B", dace.Memlet("T[0:10]"))
    state.add_edge(nsdfg, "C", C, None, dace.Memlet("C[0:10]"))
    outer_sdfg.validate()

    return outer_sdfg, state, nsdfg


def _make_non_empty_post_state_sdfg() -> tuple[dace.SDFG, dace.SDFGState, dace_nodes.NestedSDFG]:
    """Generates an SDFG that will have an non empty post state and an empty pre state."""
    outer_sdfg = dace.SDFG("non_empty_post_set_nested_sdfg")
    state = outer_sdfg.add_state(is_start_block=True)

    for name in "ABT":
        outer_sdfg.add_array(
            name=name,
            shape=(10,),
            dtype=dace.float64,
            transient=False,
        )
    outer_sdfg.arrays["T"].transient = True
    A, B, T = (state.add_access(name) for name in "ABT")

    inner_sdfg = _make_nested_sdfg_simple()
    nsdfg = state.add_nested_sdfg(
        sdfg=inner_sdfg,
        inputs={"A"},
        outputs={"B"},
        symbol_mapping={},
    )
    state.add_edge(A, None, nsdfg, "A", dace.Memlet("A[0:10]"))
    state.add_edge(nsdfg, "B", T, None, dace.Memlet("T[0:10]"))

    state.add_mapped_tasklet(
        "outer_comp",
        map_ranges={"__i": "0:10"},
        inputs={"__in": dace.Memlet("T[__i]")},
        code="__out = __in + 2.0",
        outputs={"__out": dace.Memlet("B[__i]")},
        external_edges=True,
        input_nodes={T},
        output_nodes={B},
    )
    outer_sdfg.validate()

    return outer_sdfg, state, nsdfg


def _make_non_empty_post_state_sdfg_2() -> tuple[dace.SDFG, dace.SDFGState, dace_nodes.NestedSDFG]:
    outer_sdfg = dace.SDFG("non_empty_post_set_nested_sdfg_2")
    state = outer_sdfg.add_state(is_start_block=True)

    for name in "ABC":
        outer_sdfg.add_array(
            name=name,
            shape=(10,),
            dtype=dace.float64,
            transient=False,
        )
    A, B, C = (state.add_access(name) for name in "ABC")

    inner_sdfg = _make_nested_sdfg_simple()
    nsdfg = state.add_nested_sdfg(
        sdfg=inner_sdfg,
        inputs={"A"},
        outputs={"B"},
        symbol_mapping={},
    )
    state.add_edge(A, None, nsdfg, "A", dace.Memlet("A[0:10]"))
    state.add_edge(nsdfg, "B", B, None, dace.Memlet("B[0:10]"))

    state.add_mapped_tasklet(
        "outer_comp",
        map_ranges={"__i": "0:10"},
        inputs={"__in": dace.Memlet("A[__i]")},
        code="__out = __in + 2.0",
        outputs={"__out": dace.Memlet("C[__i]")},
        external_edges=True,
        input_nodes={A},
        output_nodes={C},
    )
    outer_sdfg.validate()

    return outer_sdfg, state, nsdfg


def _make_multi_path_nested_sdfg() -> tuple[dace.SDFG, dace.SDFGState, dace_nodes.NestedSDFG]:
    """Creates an SDFG that has a path around the nested SDFG."""
    outer_sdfg = dace.SDFG("multi_path_nested_sdfg")
    state = outer_sdfg.add_state(is_start_block=True)

    aname_small = ["A", "T1", "T2", "T3"]
    aname_big = ["T4", "B"]

    for name in aname_small + aname_big:
        outer_sdfg.add_array(
            name=name,
            shape=((10,) if name in aname_small else (20,)),
            dtype=dace.float64,
            transient=(len(name) != 1),
        )
    A, T1, T2, T3, T4, B = (state.add_access(name) for name in aname_small + aname_big)

    state.add_mapped_tasklet(
        "comp_pre1",
        map_ranges={"__i": "0:10"},
        inputs={"__in": dace.Memlet("A[__i]")},
        code="__out = __in + 1.0",
        outputs={"__out": dace.Memlet("T1[__i]")},
        external_edges=True,
        input_nodes={A},
        output_nodes={T1},
    )

    inner_sdfg = _make_nested_sdfg_adding()
    nsdfg_node = state.add_nested_sdfg(
        sdfg=inner_sdfg,
        inputs={"A", "B"},
        outputs={"C"},
        symbol_mapping={},
    )
    state.add_edge(A, None, nsdfg_node, "A", dace.Memlet("A[0:10]"))
    state.add_edge(T1, None, nsdfg_node, "B", dace.Memlet("T1[0:10]"))

    state.add_edge(nsdfg_node, "C", T2, None, dace.Memlet("T2[0:10]"))
    state.add_mapped_tasklet(
        "comp_post1",
        map_ranges={"__i": "0:10"},
        inputs={"__in": dace.Memlet("A[__i]")},
        code="__out = __in + 2.0",
        outputs={"__out": dace.Memlet("T3[__i]")},
        external_edges=True,
        input_nodes={A},
        output_nodes={T3},
    )

    state.add_nedge(T3, T4, dace.Memlet("T3[0:10] -> [0:10]"))
    state.add_nedge(T2, T4, dace.Memlet("T2[0:10] -> [10:20]"))
    state.add_mapped_tasklet(
        "comp_post2",
        map_ranges={"__i": "0:20"},
        inputs={"__in": dace.Memlet("T4[__i]")},
        code="__out = __in + 3.0",
        outputs={"__out": dace.Memlet("B[__i]")},
        external_edges=True,
        input_nodes={T4},
        output_nodes={B},
    )
    outer_sdfg.validate()

    return outer_sdfg, state, nsdfg_node


def test_already_isolated_sdfg():
    sdfg, state, nsdfg_node = _make_already_isloated_nested_sdfg()

    assert sdfg.start_block is state
    assert sdfg.number_of_nodes() == 1
    assert count_node(sdfg, dace_nodes.NestedSDFG) == 1
    assert count_node(sdfg, dace_nodes.AccessNode) == 2
    assert count_node(nsdfg_node.sdfg, dace_nodes.AccessNode) == 2
    assert count_node(nsdfg_node.sdfg, dace_nodes.MapEntry) == 1

    # Now perform the split, because the nested SDFG is already isolated, the pre
    #  and post states should be empty.
    pre_state, middle_state, post_state = isolate_nested_sdfg(state=state, nsdfg_node=nsdfg_node)

    sdfg.validate()
    assert sdfg.number_of_nodes() == 3
    assert sdfg.start_block is pre_state
    assert pre_state.number_of_nodes() == 0
    assert post_state.number_of_nodes() == 0
    assert count_node(middle_state, dace_nodes.NestedSDFG) == 1
    assert count_node(middle_state, dace_nodes.AccessNode) == 2


def test_non_empty_pre_set():
    sdfg, state, nsdfg_node = _make_non_empty_pre_set_sdfg()

    assert sdfg.start_block is state
    assert sdfg.number_of_nodes() == 1
    assert count_node(sdfg, dace_nodes.NestedSDFG) == 1
    assert count_node(sdfg, dace_nodes.AccessNode) == 3
    assert count_node(sdfg, dace_nodes.MapEntry) == 1
    assert count_node(nsdfg_node.sdfg, dace_nodes.AccessNode) == 2
    assert count_node(nsdfg_node.sdfg, dace_nodes.MapEntry) == 1
    initial_writes = count_writes(sdfg)

    # Now perform the split. The post state should be empty, and the pre state should
    #  contain the map.
    pre_state, middle_state, post_state = isolate_nested_sdfg(state=state, nsdfg_node=nsdfg_node)

    sdfg.validate()
    assert sdfg.number_of_nodes() == 3
    assert sdfg.start_block is pre_state
    assert count_node(sdfg, dace_nodes.NestedSDFG) == 1
    assert count_node(sdfg, dace_nodes.AccessNode) == 4
    assert count_node(sdfg, dace_nodes.MapEntry) == 1
    assert initial_writes == count_writes(sdfg)

    pre_ac_nodes = count_node(pre_state, dace_nodes.AccessNode, return_nodes=True)
    assert len(pre_ac_nodes) == 2
    assert {"A", "T"} == {n.data for n in pre_ac_nodes}
    assert count_node(pre_state, dace_nodes.MapEntry) == 1
    assert pre_state.number_of_nodes() == 5

    middle_ac_nodes = count_node(middle_state, dace_nodes.AccessNode, return_nodes=True)
    assert len(middle_ac_nodes) == 2
    assert {"T", "B"} == {n.data for n in middle_ac_nodes}
    assert count_node(middle_state, dace_nodes.NestedSDFG) == 1
    assert middle_state.number_of_nodes() == 3

    assert post_state.number_of_nodes() == 0


def test_non_empty_pre_set_2():
    sdfg, state, nsdfg_node = _make_non_empty_pre_set_sdfg_2()

    assert sdfg.start_block is state
    assert sdfg.number_of_nodes() == 1
    assert count_node(sdfg, dace_nodes.NestedSDFG) == 1
    assert count_node(sdfg, dace_nodes.AccessNode) == 4
    assert count_node(sdfg, dace_nodes.MapEntry) == 1
    assert count_node(nsdfg_node.sdfg, dace_nodes.AccessNode) == 3
    assert count_node(nsdfg_node.sdfg, dace_nodes.MapEntry) == 1
    initial_writes = count_writes(sdfg)

    # Now we apply the isolation. The pre set is not empty, but only one AccessNode,
    #  that is used as input of the nested SDFG, is involved. So the other must be
    #  ignored.
    pre_state, middle_state, post_state = isolate_nested_sdfg(state=state, nsdfg_node=nsdfg_node)

    sdfg.validate()
    assert sdfg.number_of_nodes() == 3
    assert sdfg.start_block is pre_state
    assert count_node(sdfg, dace_nodes.NestedSDFG) == 1
    assert count_node(sdfg, dace_nodes.AccessNode) == 5
    assert count_node(sdfg, dace_nodes.MapEntry) == 1
    assert initial_writes == count_writes(sdfg)

    pre_ac_nodes = count_node(pre_state, dace_nodes.AccessNode, return_nodes=True)
    assert len(pre_ac_nodes) == 2
    assert {"B", "T"} == {n.data for n in pre_ac_nodes}
    assert count_node(pre_state, dace_nodes.MapEntry) == 1

    middle_ac_nodes = count_node(middle_state, dace_nodes.AccessNode, return_nodes=True)
    assert len(middle_ac_nodes) == 3
    assert {"A", "C", "T"} == {n.data for n in middle_ac_nodes}
    assert count_node(middle_state, dace_nodes.NestedSDFG) == 1

    assert post_state.number_of_nodes() == 0


def test_non_empty_post_set():
    sdfg, state, nsdfg_node = _make_non_empty_post_state_sdfg()

    assert sdfg.start_block is state
    assert sdfg.number_of_nodes() == 1
    assert count_node(sdfg, dace_nodes.NestedSDFG) == 1
    assert count_node(sdfg, dace_nodes.AccessNode) == 3
    assert count_node(sdfg, dace_nodes.MapEntry) == 1
    assert count_node(nsdfg_node.sdfg, dace_nodes.AccessNode) == 2
    assert count_node(nsdfg_node.sdfg, dace_nodes.MapEntry) == 1
    initial_writes = count_writes(sdfg)

    # Now perform the split. The pre state will be empty, but the map will be relocated to the post state.
    pre_state, middle_state, post_state = isolate_nested_sdfg(state=state, nsdfg_node=nsdfg_node)

    assert sdfg.number_of_nodes() == 3
    assert sdfg.start_block is pre_state
    assert count_node(sdfg, dace_nodes.NestedSDFG) == 1
    assert count_node(sdfg, dace_nodes.AccessNode) == 4
    assert count_node(sdfg, dace_nodes.MapEntry) == 1
    assert initial_writes == count_writes(sdfg)

    assert pre_state.number_of_nodes() == 0

    middle_ac_nodes = count_node(middle_state, dace_nodes.AccessNode, return_nodes=True)
    assert len(middle_ac_nodes) == 2
    assert {"T", "A"} == {n.data for n in middle_ac_nodes}
    assert count_node(middle_state, dace_nodes.NestedSDFG) == 1
    assert middle_state.number_of_nodes() == 3

    post_ac_nodes = count_node(post_state, dace_nodes.AccessNode, return_nodes=True)
    assert len(post_ac_nodes) == 2
    assert {"T", "B"} == {n.data for n in post_ac_nodes}
    assert count_node(post_state, dace_nodes.MapEntry) == 1
    assert post_state.number_of_nodes() == 5


def test_non_empty_post_set_2():
    sdfg, state, nsdfg_node = _make_non_empty_post_state_sdfg_2()

    assert sdfg.start_block is state
    assert sdfg.number_of_nodes() == 1
    assert count_node(sdfg, dace_nodes.NestedSDFG) == 1
    assert count_node(sdfg, dace_nodes.AccessNode) == 3
    assert count_node(sdfg, dace_nodes.MapEntry) == 1
    assert count_node(nsdfg_node.sdfg, dace_nodes.AccessNode) == 2
    assert count_node(nsdfg_node.sdfg, dace_nodes.MapEntry) == 1
    initial_writes = count_writes(sdfg)

    # Now apply the isolation. The post set here uses an input of the nested SDFG.
    pre_state, middle_state, post_state = isolate_nested_sdfg(state=state, nsdfg_node=nsdfg_node)

    assert sdfg.number_of_nodes() == 3
    assert sdfg.start_block is pre_state
    assert count_node(sdfg, dace_nodes.NestedSDFG) == 1
    assert count_node(sdfg, dace_nodes.AccessNode) == 4
    assert count_node(sdfg, dace_nodes.MapEntry) == 1
    assert initial_writes == count_writes(sdfg)

    assert pre_state.number_of_nodes() == 0

    middle_ac_nodes = count_node(middle_state, dace_nodes.AccessNode, return_nodes=True)
    assert len(middle_ac_nodes) == 2
    assert {"A", "B"} == {n.data for n in middle_ac_nodes}
    assert count_node(middle_state, dace_nodes.NestedSDFG) == 1

    post_ac_nodes = count_node(post_state, dace_nodes.AccessNode, return_nodes=True)
    assert len(post_ac_nodes) == 2
    assert {"A", "C"} == {n.data for n in post_ac_nodes}
    assert count_node(post_state, dace_nodes.MapEntry) == 1


def test_multi_path_islolation():
    sdfg, state, nsdfg_node = _make_multi_path_nested_sdfg()

    assert sdfg.start_block is state
    assert sdfg.number_of_nodes() == 1
    assert count_node(sdfg, dace_nodes.NestedSDFG) == 1
    assert count_node(sdfg, dace_nodes.AccessNode) == 6
    assert count_node(sdfg, dace_nodes.MapEntry) == 3
    assert count_node(nsdfg_node.sdfg, dace_nodes.AccessNode) == 3
    assert count_node(nsdfg_node.sdfg, dace_nodes.MapEntry) == 1
    initial_writes = count_writes(sdfg)

    # Now perform the split
    pre_state, middle_state, post_state = isolate_nested_sdfg(state=state, nsdfg_node=nsdfg_node)

    assert sdfg.number_of_nodes() == 3
    assert sdfg.start_block is pre_state
    assert initial_writes == count_writes(sdfg)

    pre_ac_nodes = count_node(pre_state, dace_nodes.AccessNode, return_nodes=True)
    pre_me_nodes = count_node(pre_state, dace_nodes.MapEntry, return_nodes=True)
    assert len(pre_ac_nodes) == 2
    assert {"A", "T1"} == {n.data for n in pre_ac_nodes}
    assert len(pre_me_nodes) == 1
    assert all(me.map.label.startswith("comp_pre") for me in pre_me_nodes)

    middle_ac_nodes = count_node(middle_state, dace_nodes.AccessNode, return_nodes=True)
    assert len(middle_ac_nodes) == 3
    assert {"A", "T1", "T2"} == {n.data for n in middle_ac_nodes}
    assert count_node(middle_state, dace_nodes.NestedSDFG) == 1

    post_ac_nodes = count_node(post_state, dace_nodes.AccessNode, return_nodes=True)
    post_me_nodes = count_node(post_state, dace_nodes.MapEntry, return_nodes=True)
    assert len(post_ac_nodes) == 5
    assert {"A", "T3", "T2", "T4", "B"} == {n.data for n in post_ac_nodes}
    assert len(post_me_nodes) == 2
    assert all(me.map.label.startswith("comp_post") for me in post_me_nodes)


def _make_data_name_ordering_sdfg() -> tuple[dace.SDFG, dace.SDFGState, dace_nodes.NestedSDFG]:
    """Build a state with TWO separate AccessNodes for transient ``T``:
    one is written by a map that feeds an array name, the other is the
    NestedSDFG's input AccessNode. There is no direct edge between them
    - the chain exists only via the shared data name.
    """
    outer_sdfg = dace.SDFG("data_name_ordering")
    state = outer_sdfg.add_state(is_start_block=True)

    outer_sdfg.add_array("A", shape=(10,), dtype=dace.float64, transient=False)
    outer_sdfg.add_array("B", shape=(10,), dtype=dace.float64, transient=False)
    outer_sdfg.add_array("T", shape=(10,), dtype=dace.float64, transient=True)

    state.add_mapped_tasklet(
        "comp_pre",
        map_ranges={"__i": "0:10"},
        inputs={"__in": dace.Memlet("A[__i]")},
        code="__out = __in + 1.0",
        outputs={"__out": dace.Memlet("T[__i]")},
        external_edges=True,
    )

    inner_sdfg = _make_nested_sdfg_simple()
    nsdfg = state.add_nested_sdfg(sdfg=inner_sdfg, inputs={"A"}, outputs={"B"}, symbol_mapping={})
    t_read = state.add_access("T")
    b_write = state.add_access("B")
    state.add_edge(t_read, None, nsdfg, "A", dace.Memlet("T[0:10]"))
    state.add_edge(nsdfg, "B", b_write, None, dace.Memlet("B[0:10]"))

    outer_sdfg.validate()
    return outer_sdfg, state, nsdfg


def test_isolate_data_name_ordering():
    sdfg, state, nsdfg_node = _make_data_name_ordering_sdfg()

    pre_state, middle_state, post_state = isolate_nested_sdfg(state=state, nsdfg_node=nsdfg_node)
    sdfg.validate()

    # Pre state must contain the pre-tasklet map + its T-writer AccessNode.
    pre_ac = count_node(pre_state, dace_nodes.AccessNode, return_nodes=True)
    assert {"A", "T"} == {n.data for n in pre_ac}
    assert count_node(pre_state, dace_nodes.MapEntry) == 1

    # Middle state holds the NSDFG and its input/output AccessNodes only.
    middle_ac = count_node(middle_state, dace_nodes.AccessNode, return_nodes=True)
    assert {"T", "B"} == {n.data for n in middle_ac}
    assert count_node(middle_state, dace_nodes.NestedSDFG) == 1

    # Post state stays empty: nothing reads from B in the original state.
    assert post_state.number_of_nodes() == 0


def _make_data_name_ordering_pre_and_post_sdfg() -> tuple[dace.SDFG, dace.SDFGState, dace_nodes.NestedSDFG]:
    """Extend the previous case with a post-tasklet that reads the NSDFG's
    output ``B`` via a SEPARATE AccessNode and writes ``C``. The post
    tasklet must land in post_state.
    """
    outer_sdfg = dace.SDFG("data_name_ordering_pre_and_post")
    state = outer_sdfg.add_state(is_start_block=True)

    outer_sdfg.add_array("A", shape=(10,), dtype=dace.float64, transient=False)
    outer_sdfg.add_array("B", shape=(10,), dtype=dace.float64, transient=True)
    outer_sdfg.add_array("C", shape=(10,), dtype=dace.float64, transient=False)
    outer_sdfg.add_array("T", shape=(10,), dtype=dace.float64, transient=True)

    state.add_mapped_tasklet(
        "comp_pre",
        map_ranges={"__i": "0:10"},
        inputs={"__in": dace.Memlet("A[__i]")},
        code="__out = __in + 1.0",
        outputs={"__out": dace.Memlet("T[__i]")},
        external_edges=True,
    )

    inner_sdfg = _make_nested_sdfg_simple()
    nsdfg = state.add_nested_sdfg(sdfg=inner_sdfg, inputs={"A"}, outputs={"B"}, symbol_mapping={})
    t_read = state.add_access("T")
    b_write = state.add_access("B")
    state.add_edge(t_read, None, nsdfg, "A", dace.Memlet("T[0:10]"))
    state.add_edge(nsdfg, "B", b_write, None, dace.Memlet("B[0:10]"))

    state.add_mapped_tasklet(
        "comp_post",
        map_ranges={"__i": "0:10"},
        inputs={"__in": dace.Memlet("B[__i]")},
        code="__out = __in * __in",
        outputs={"__out": dace.Memlet("C[__i]")},
        external_edges=True,
    )

    outer_sdfg.validate()
    return outer_sdfg, state, nsdfg


def test_isolate_data_name_ordering_pre_and_post():
    sdfg, state, nsdfg_node = _make_data_name_ordering_pre_and_post_sdfg()

    pre_state, middle_state, post_state = isolate_nested_sdfg(state=state, nsdfg_node=nsdfg_node)
    sdfg.validate()

    pre_ac = count_node(pre_state, dace_nodes.AccessNode, return_nodes=True)
    pre_me = count_node(pre_state, dace_nodes.MapEntry, return_nodes=True)
    assert {"A", "T"} == {n.data for n in pre_ac}
    assert len(pre_me) == 1
    assert pre_me[0].map.label.startswith("comp_pre")

    middle_ac = count_node(middle_state, dace_nodes.AccessNode, return_nodes=True)
    assert {"T", "B"} == {n.data for n in middle_ac}
    assert count_node(middle_state, dace_nodes.NestedSDFG) == 1

    post_ac = count_node(post_state, dace_nodes.AccessNode, return_nodes=True)
    post_me = count_node(post_state, dace_nodes.MapEntry, return_nodes=True)
    assert {"B", "C"} == {n.data for n in post_ac}
    assert len(post_me) == 1
    assert post_me[0].map.label.startswith("comp_post")


def _make_stencil_swap_sibling_sdfg() -> tuple[dace.SDFG, dace.SDFGState, dace_nodes.NestedSDFG]:
    """The stencil read-then-overwrite pair that produced the jacobi miscompile.

    A NestedSDFG reads ``A`` and writes ``B``; a SIBLING map then reads ``B``
    (the NSDFG's output, edge-connected) and writes ``A`` via a SEPARATE
    AccessNode ``a_out``. ``a_out`` shares the data name ``A`` with the NSDFG's
    input, so the data-name ordering heuristic is tempted to treat it as a
    PRE-predecessor -- but it is reachable FORWARD from the NSDFG
    (``NSDFG -> B -> sibling -> a_out``), i.e. a genuine successor that must
    land in POST. This is the ``B = f(A); A = f(B)`` shape (jacobi).
    """
    outer_sdfg = dace.SDFG("stencil_swap_sibling")
    state = outer_sdfg.add_state(is_start_block=True)

    for name in "AB":
        outer_sdfg.add_array(name, shape=(10,), dtype=dace.float64, transient=False)

    inner_sdfg = _make_nested_sdfg_simple()  # reads A, writes B := A + 1
    nsdfg = state.add_nested_sdfg(sdfg=inner_sdfg, inputs={"A"}, outputs={"B"}, symbol_mapping={})
    a_in = state.add_access("A")
    b = state.add_access("B")
    state.add_edge(a_in, None, nsdfg, "A", dace.Memlet("A[0:10]"))
    state.add_edge(nsdfg, "B", b, None, dace.Memlet("B[0:10]"))

    # Sibling map: reads the SAME ``B`` node (edge-connected to the NSDFG output)
    # and writes a fresh ``A`` AccessNode. Wired by hand (not external_edges) so
    # ``B`` is shared, making the sibling forward-reachable from the NSDFG.
    me, mx = state.add_map("comp_sibling", {"__i": "1:9"})
    tasklet = state.add_tasklet("sib", {"__in"}, {"__out"}, "__out = __in * 2.0")
    a_out = state.add_access("A")
    me.add_in_connector("IN_B")
    me.add_out_connector("OUT_B")
    mx.add_in_connector("IN_A")
    mx.add_out_connector("OUT_A")
    state.add_edge(b, None, me, "IN_B", dace.Memlet("B[1:9]"))
    state.add_edge(me, "OUT_B", tasklet, "__in", dace.Memlet("B[__i]"))
    state.add_edge(tasklet, "__out", mx, "IN_A", dace.Memlet("A[__i]"))
    state.add_edge(mx, "OUT_A", a_out, None, dace.Memlet("A[1:9]"))

    outer_sdfg.validate()
    return outer_sdfg, state, nsdfg


def test_isolate_stencil_swap_sibling_to_post():
    """The sibling that writes the NSDFG's input array but CONSUMES its output
    must land in POST, not PRE (forward-reachable successors win over the
    data-name guess). Regression for the jacobi inlined-MapToForLoop duplication."""
    sdfg, state, nsdfg_node = _make_stencil_swap_sibling_sdfg()

    pre_state, middle_state, post_state = isolate_nested_sdfg(state=state, nsdfg_node=nsdfg_node)
    sdfg.validate()

    # Pre state is empty: the NSDFG's only input ``A`` is a pure source.
    assert count_node(pre_state, dace_nodes.MapEntry) == 0

    # Middle holds the NSDFG and its I/O AccessNodes only.
    assert count_node(middle_state, dace_nodes.NestedSDFG) == 1
    assert {"A", "B"} == {n.data for n in count_node(middle_state, dace_nodes.AccessNode, return_nodes=True)}

    # The sibling map -- and its ``A`` write -- belong to POST (it reads the
    # NSDFG's ``B`` output). Before the forward-reachability guard it was pulled
    # into PRE and the lowered map ended up duplicated.
    post_me = count_node(post_state, dace_nodes.MapEntry, return_nodes=True)
    assert len(post_me) == 1
    assert post_me[0].map.label.startswith("comp_sibling")
    assert "A" in {n.data for n in count_node(post_state, dace_nodes.AccessNode, return_nodes=True)}


def test_isolate_stencil_swap_sibling_numerics():
    """End-to-end: isolating the stencil-swap pair must preserve ``B = A + 1``
    THEN ``A = B * 2`` ordering (NSDFG before sibling)."""
    import numpy as np

    sdfg, state, nsdfg_node = _make_stencil_swap_sibling_sdfg()
    isolate_nested_sdfg(state=state, nsdfg_node=nsdfg_node)
    sdfg.validate()

    A = np.arange(10, dtype=np.float64) + 1.0
    B = np.zeros(10, dtype=np.float64)
    A0 = A.copy()
    sdfg(A=A, B=B)

    # NSDFG writes only B[1:9] := A[1:9] + 1 (B[0]/B[9] keep their zero init),
    # then the sibling writes A[1:9] := B[1:9] * 2 reading the JUST-written B.
    expected_B = np.zeros(10, dtype=np.float64)
    expected_B[1:9] = A0[1:9] + 1.0
    expected_A = A0.copy()
    expected_A[1:9] = expected_B[1:9] * 2.0
    assert np.allclose(B, expected_B)
    assert np.allclose(A, expected_A)


def _make_read_then_overwrite_sibling_sdfg() -> tuple[dace.SDFG, dace.SDFGState, dace_nodes.NestedSDFG]:
    """A NestedSDFG and a sibling map both read the SAME ``A`` AccessNode; the sibling then overwrites ``A``
    through a separate AccessNode ``a_out``. ``a_out`` is not reachable from the NSDFG, but it is reachable
    from the NSDFG's input ``a_in``: the overwrite comes after every read of ``a_in``, the NSDFG's included.
    This is CloudSC's ``zqxfgr_safe2 = where(zqxfg[2] != 0, zqxfg[2], 1)`` beside
    ``zqxfg[2] = where(zllo2, zqxfg[2] - zevap2, zqxfg[2])``.
    """
    outer_sdfg = dace.SDFG("read_then_overwrite_sibling")
    state = outer_sdfg.add_state(is_start_block=True)

    for name in "AB":
        outer_sdfg.add_array(name, shape=(10,), dtype=dace.float64, transient=False)

    inner_sdfg = _make_nested_sdfg_simple()  # reads A, writes B := A + 1
    nsdfg = state.add_nested_sdfg(sdfg=inner_sdfg, inputs={"A"}, outputs={"B"}, symbol_mapping={})
    a_in = state.add_access("A")
    state.add_edge(a_in, None, nsdfg, "A", dace.Memlet("A[0:10]"))
    state.add_edge(nsdfg, "B", state.add_access("B"), None, dace.Memlet("B[0:10]"))

    me, mx = state.add_map("comp_overwrite", {"__i": "1:9"})
    tasklet = state.add_tasklet("ovw", {"__in"}, {"__out"}, "__out = __in * 2.0")
    a_out = state.add_access("A")
    me.add_in_connector("IN_A")
    me.add_out_connector("OUT_A")
    mx.add_in_connector("IN_A")
    mx.add_out_connector("OUT_A")
    state.add_edge(a_in, None, me, "IN_A", dace.Memlet("A[1:9]"))
    state.add_edge(me, "OUT_A", tasklet, "__in", dace.Memlet("A[__i]"))
    state.add_edge(tasklet, "__out", mx, "IN_A", dace.Memlet("A[__i]"))
    state.add_edge(mx, "OUT_A", a_out, None, dace.Memlet("A[1:9]"))

    outer_sdfg.validate()
    return outer_sdfg, state, nsdfg


def test_isolate_keeps_an_overwrite_of_the_input_after_the_nested_sdfg():
    """The overwrite of the NSDFG's input array, downstream of the AccessNode the NSDFG reads, must not be
    pulled into PRE: there it ran before the NSDFG, which then read the overwritten values."""
    import numpy as np

    sdfg, state, nsdfg_node = _make_read_then_overwrite_sibling_sdfg()
    pre_state, middle_state, post_state = isolate_nested_sdfg(state=state, nsdfg_node=nsdfg_node)
    sdfg.validate()

    assert count_node(pre_state, dace_nodes.MapEntry) == 0, "the overwrite was moved before the NSDFG"
    assert count_node(middle_state, dace_nodes.NestedSDFG) == 1
    post_me = count_node(post_state, dace_nodes.MapEntry, return_nodes=True)
    assert len(post_me) == 1 and post_me[0].map.label.startswith("comp_overwrite")

    A = np.arange(10, dtype=np.float64) + 1.0
    B = np.zeros(10, dtype=np.float64)
    A0 = A.copy()
    sdfg(A=A, B=B)
    expected_B = np.zeros(10, dtype=np.float64)
    expected_B[1:9] = A0[1:9] + 1.0
    expected_A = A0.copy()
    expected_A[1:9] = A0[1:9] * 2.0
    assert np.allclose(B, expected_B), "the NSDFG read the overwritten A"
    assert np.allclose(A, expected_A)


def _make_overwrite_through_the_nested_sdfg_sdfg() -> tuple[dace.SDFG, dace.SDFGState, dace_nodes.NestedSDFG]:
    """One ``A`` AccessNode feeds the NSDFG (``B := A + 1``) and a sibling map (``C := A * 3``); a second map
    then overwrites ``A := B * 2`` from the NSDFG's output. Only the path through the NSDFG orders the sibling's
    read before the overwrite, so a split that moves the NSDFG out of the state leaves the sibling and the
    overwrite unordered in POST (CloudSC's ``zqxfgr_safe2`` read beside the ``zqxfg[2]`` update, the other of
    its two ``np.minimum`` calls isolated).
    """
    outer_sdfg = dace.SDFG("overwrite_through_the_nested_sdfg")
    state = outer_sdfg.add_state(is_start_block=True)

    for name in "ABC":
        outer_sdfg.add_array(name, shape=(10,), dtype=dace.float64, transient=False)

    inner_sdfg = _make_nested_sdfg_simple()  # reads A, writes B := A + 1
    nsdfg = state.add_nested_sdfg(sdfg=inner_sdfg, inputs={"A"}, outputs={"B"}, symbol_mapping={})
    a_in = state.add_access("A")
    b = state.add_access("B")
    state.add_edge(a_in, None, nsdfg, "A", dace.Memlet("A[0:10]"))
    state.add_edge(nsdfg, "B", b, None, dace.Memlet("B[0:10]"))

    def mapped(label: str, src: dace_nodes.AccessNode, dst: str, code: str) -> None:
        me, mx = state.add_map(label, {"__i": "1:9"})
        tasklet = state.add_tasklet(label + "_t", {"__in"}, {"__out"}, code)
        me.add_in_connector("IN_1")
        me.add_out_connector("OUT_1")
        mx.add_in_connector("IN_1")
        mx.add_out_connector("OUT_1")
        state.add_edge(src, None, me, "IN_1", dace.Memlet(f"{src.data}[1:9]"))
        state.add_edge(me, "OUT_1", tasklet, "__in", dace.Memlet(f"{src.data}[__i]"))
        state.add_edge(tasklet, "__out", mx, "IN_1", dace.Memlet(f"{dst}[__i]"))
        state.add_edge(mx, "OUT_1", state.add_access(dst), None, dace.Memlet(f"{dst}[1:9]"))

    mapped("comp_sibling_read", a_in, "C", "__out = __in * 3.0")
    mapped("comp_overwrite", b, "A", "__out = __in * 2.0")
    outer_sdfg.validate()
    return outer_sdfg, state, nsdfg


def test_isolate_refuses_to_leave_a_read_unordered_before_an_overwrite():
    """Isolating the NSDFG would put the sibling's read of ``A`` and the overwrite of ``A`` in POST with no path
    between them; the split is refused instead, and the inliners keep the state's ordering."""
    import numpy as np

    from dace.transformation.passes.fusion_inline import InlineSDFGs

    sdfg, state, nsdfg_node = _make_overwrite_through_the_nested_sdfg_sdfg()
    assert not isolate_nested_sdfg(state=state, nsdfg_node=nsdfg_node, test_if_applicable=True)

    InlineSDFGs().apply_pass(sdfg, {})
    sdfg.validate()
    A = np.arange(10, dtype=np.float64) + 1.0
    B = np.zeros(10, dtype=np.float64)
    C = np.zeros(10, dtype=np.float64)
    A0 = A.copy()
    sdfg(A=A, B=B, C=C)
    assert np.allclose(C[1:9], A0[1:9] * 3.0), "the sibling read the overwritten A"
    assert np.allclose(B[1:9], A0[1:9] + 1.0)
    assert np.allclose(A[1:9], (A0[1:9] + 1.0) * 2.0)


def test_an_accumulated_output_stays_out_of_the_pre_state():
    """As ``test_a_node_an_ordering_edge_puts_before_takes_its_outputs_to_the_pre_state``, but ``first`` adds into
    ``B``. Moved to the pre state, the accumulation lost contributions (a model's backward pass kept one of three
    gradient terms), so the split is refused instead."""
    sdfg = dace.SDFG("accumulated_before_isolated")
    for name in "ABCD":
        sdfg.add_array(name, shape=(10,), dtype=dace.float64)
    state = sdfg.add_state(is_start_block=True)
    first = state.add_nested_sdfg(_make_nested_sdfg_simple(), {"A"}, {"B"})
    state.add_edge(state.add_read("A"), None, first, "A", dace.Memlet("A[0:10]"))
    state.add_edge(first, "B", state.add_write("B"), None, dace.Memlet("B[0:10]", wcr="lambda a, b: a + b"))
    d = state.add_access("D")
    state.add_nedge(first, d, dace.Memlet())
    isolated = state.add_nested_sdfg(_make_nested_sdfg_simple(), {"A"}, {"B"})
    state.add_edge(d, None, isolated, "A", dace.Memlet("D[0:10]"))
    state.add_edge(isolated, "B", state.add_write("C"), None, dace.Memlet("C[0:10]"))
    sdfg.validate()

    assert isolate_nested_sdfg(state, isolated, test_if_applicable=True) is False


def test_a_node_an_ordering_edge_puts_before_takes_its_outputs_to_the_pre_state():
    """``first`` must run before the isolated node (an empty edge orders it before ``D``), so the pre state holds it;
    its output ``B`` went to the post state without its producer and the split was refused."""
    sdfg = dace.SDFG("ordered_before_isolated")
    for name in "ABCD":
        sdfg.add_array(name, shape=(10,), dtype=dace.float64)
    state = sdfg.add_state(is_start_block=True)
    first = state.add_nested_sdfg(_make_nested_sdfg_simple(), {"A"}, {"B"})
    state.add_edge(state.add_read("A"), None, first, "A", dace.Memlet("A[0:10]"))
    state.add_edge(first, "B", state.add_write("B"), None, dace.Memlet("B[0:10]"))
    d = state.add_access("D")
    state.add_nedge(first, d, dace.Memlet())
    isolated = state.add_nested_sdfg(_make_nested_sdfg_simple(), {"A"}, {"B"})
    state.add_edge(d, None, isolated, "A", dace.Memlet("D[0:10]"))
    state.add_edge(isolated, "B", state.add_write("C"), None, dace.Memlet("C[0:10]"))
    sdfg.validate()

    pre, middle, post = isolate_nested_sdfg(state, isolated)

    assert first in pre.nodes() and isolated in middle.nodes()
    assert [e.dst.data for e in pre.out_edges(first) if not e.data.is_empty()] == ["B"]
    assert not count_node(post, dace_nodes.NestedSDFG)
    sdfg.validate()


def test_an_output_another_writer_also_fills_stays_out_of_the_pre_state():
    """As above, but ``B`` has a second producer the walk does not pull in. Moving ``B`` to the pre state keeps only
    the edge from ``first`` and drops ``second``'s write (warpx_boris_push lost every element), so the split is
    refused instead."""
    sdfg = dace.SDFG("second_writer_of_pre_output")
    for name in "ABCDE":
        sdfg.add_array(name, shape=(10,), dtype=dace.float64)
    state = sdfg.add_state(is_start_block=True)
    b = state.add_write("B")
    first = state.add_nested_sdfg(_make_nested_sdfg_simple(), {"A"}, {"B"})
    state.add_edge(state.add_read("A"), None, first, "A", dace.Memlet("A[0:10]"))
    state.add_edge(first, "B", b, None, dace.Memlet("B[0:10]"))
    second = state.add_nested_sdfg(_make_nested_sdfg_simple(), {"A"}, {"B"})
    state.add_edge(state.add_read("E"), None, second, "A", dace.Memlet("E[0:10]"))
    state.add_edge(second, "B", b, None, dace.Memlet("B[0:10]"))
    d = state.add_access("D")
    state.add_nedge(first, d, dace.Memlet())
    isolated = state.add_nested_sdfg(_make_nested_sdfg_simple(), {"A"}, {"B"})
    state.add_edge(d, None, isolated, "A", dace.Memlet("D[0:10]"))
    state.add_edge(isolated, "B", state.add_write("C"), None, dace.Memlet("C[0:10]"))
    sdfg.validate()
    writes = count_writes(sdfg)

    assert isolate_nested_sdfg(state, isolated, test_if_applicable=True) is False
    assert count_writes(sdfg) == writes


def test_a_write_the_post_state_reads_again_runs_only_before_the_isolated_node():
    """``Y = T`` runs before the isolated node (an empty edge orders it before ``D``), which then writes ``Y``; a post
    reader of ``T`` and ``Y`` replicated the copy into the post state, which overwrote the isolated node's ``Y``."""
    import numpy as np

    sdfg = dace.SDFG("copy_read_again_after_isolated")
    for name in "TYDF":
        sdfg.add_array(name, shape=(10,), dtype=dace.float64)
    state = sdfg.add_state(is_start_block=True)
    t, copied = state.add_read("T"), state.add_access("Y")
    state.add_nedge(t, copied, dace.Memlet("T[0:10]"))
    d = state.add_access("D")
    state.add_nedge(copied, d, dace.Memlet())
    isolated = state.add_nested_sdfg(_make_nested_sdfg_simple(), {"A"}, {"B"})
    state.add_edge(d, None, isolated, "A", dace.Memlet("D[0:10]"))
    state.add_edge(isolated, "B", state.add_write("Y"), None, dace.Memlet("Y[0:10]"))
    other = state.add_nested_sdfg(_make_nested_sdfg_simple(), {"A"}, {"B"})
    state.add_edge(t, None, other, "A", dace.Memlet("T[0:10]"))
    state.add_nedge(copied, other, dace.Memlet())
    state.add_edge(other, "B", state.add_write("F"), None, dace.Memlet("F[0:10]"))
    sdfg.validate()

    pre, middle, post = isolate_nested_sdfg(state, isolated)

    assert not any(n.data == "Y" and post.in_degree(n) for n in post.data_nodes())
    sdfg.validate()
    T, D = np.random.rand(10), np.random.rand(10)
    Y, F = np.zeros(10), np.zeros(10)
    sdfg(T=T, Y=Y, D=D, F=F)
    assert np.allclose(Y[1:9], D[1:9] + 1.0), "the copy ran again after the isolated node"
    assert np.allclose(F[1:9], T[1:9] + 1.0)


# Reproducer: an access node written before the isolated node and again after it refused the split, so graupel's
# species nest stayed nested and its level loop kept a team per map
def test_a_node_written_before_and_after_the_isolated_node_takes_both_writes_in_order():
    """``first`` writes ``P`` before the isolated node (an empty edge orders it before ``D``) and ``second`` writes
    ``P`` again from the isolated node's output: the pre state takes a copy of ``P`` with ``first``'s write."""
    import numpy as np

    sdfg = dace.SDFG("written_before_and_after_isolated")
    for name in "ACDP":
        sdfg.add_array(name, shape=(10,), dtype=dace.float64)
    state = sdfg.add_state(is_start_block=True)
    p = state.add_access("P")
    first = state.add_nested_sdfg(_make_nested_sdfg_simple(), {"A"}, {"B"})
    state.add_edge(state.add_read("A"), None, first, "A", dace.Memlet("A[0:10]"))
    state.add_edge(first, "B", p, None, dace.Memlet("P[0:10]"))
    d = state.add_access("D")
    state.add_nedge(first, d, dace.Memlet())
    isolated = state.add_nested_sdfg(_make_nested_sdfg_simple(), {"A"}, {"B"})
    state.add_edge(d, None, isolated, "A", dace.Memlet("D[0:10]"))
    c = state.add_access("C")
    state.add_edge(isolated, "B", c, None, dace.Memlet("C[0:10]"))
    second = state.add_nested_sdfg(_make_nested_sdfg_simple(), {"A"}, {"B"})
    state.add_edge(c, None, second, "A", dace.Memlet("C[0:10]"))
    state.add_edge(second, "B", p, None, dace.Memlet("P[0:10]"))
    sdfg.validate()

    pre, middle, post = isolate_nested_sdfg(state, isolated)

    assert first in pre.nodes() and isolated in middle.nodes() and second in post.nodes()
    assert [e.dst.data for e in pre.out_edges(first) if not e.data.is_empty()] == ["P"]
    sdfg.validate()
    A, D = np.random.rand(10), np.random.rand(10)
    C, P = np.zeros(10), np.zeros(10)
    sdfg(A=A, C=C, D=D, P=P)
    assert np.allclose(P[1:9], D[1:9] + 2.0), "the write before the isolated node landed last"


# Reproducer: an empty edge from a code node into a node written after the isolated node only orders that code node
# first; taken for a write, it put a copy of the node into the pre state (cloudsc: zac_mask, tendency_loc_t wrong)
# The state order keeps that order, so the node stays in the post state.
def test_an_empty_edge_into_a_node_written_after_the_isolated_node_is_no_write_before_it():
    sdfg = dace.SDFG("empty_edge_into_node_written_after_isolated")
    for name in "ACDP":
        sdfg.add_array(name, shape=(10,), dtype=dace.float64)
    state = sdfg.add_state(is_start_block=True)
    p = state.add_access("P")
    first = state.add_nested_sdfg(_make_nested_sdfg_simple(), {"A"}, {"B"})
    state.add_edge(state.add_read("A"), None, first, "A", dace.Memlet("A[0:10]"))
    d = state.add_access("D")
    state.add_edge(first, "B", d, None, dace.Memlet("D[0:10]"))
    state.add_nedge(first, p, dace.Memlet())
    isolated = state.add_nested_sdfg(_make_nested_sdfg_simple(), {"A"}, {"B"})
    state.add_edge(d, None, isolated, "A", dace.Memlet("D[0:10]"))
    c = state.add_access("C")
    state.add_edge(isolated, "B", c, None, dace.Memlet("C[0:10]"))
    second = state.add_nested_sdfg(_make_nested_sdfg_simple(), {"A"}, {"B"})
    state.add_edge(c, None, second, "A", dace.Memlet("C[0:10]"))
    state.add_edge(second, "B", p, None, dace.Memlet("P[0:10]"))
    sdfg.validate()

    pre, middle, post = isolate_nested_sdfg(state, isolated)
    assert isolated in middle.nodes() and p in post.nodes() and not any(n.data == "P" for n in pre.data_nodes())
    sdfg.validate()


def test_an_ordering_edge_into_the_isolated_node_puts_its_source_in_the_pre_state():
    """An empty edge from a tasklet (the inliner's ordering node) into the isolated node refused the split: its
    source is no input, it only runs first."""
    sdfg = dace.SDFG("ordering_edge_into_isolated")
    for name in "AB":
        sdfg.add_array(name, shape=(10,), dtype=dace.float64)
    state = sdfg.add_state(is_start_block=True)
    order = state.add_tasklet("order", {}, {}, "")
    isolated = state.add_nested_sdfg(_make_nested_sdfg_simple(), {"A"}, {"B"})
    state.add_nedge(order, isolated, dace.Memlet())
    state.add_edge(state.add_read("A"), None, isolated, "A", dace.Memlet("A[0:10]"))
    state.add_edge(isolated, "B", state.add_write("B"), None, dace.Memlet("B[0:10]"))
    sdfg.validate()

    pre, middle, post = isolate_nested_sdfg(state, isolated)

    assert order in pre.nodes() and isolated in middle.nodes()
    assert not any(isinstance(e.src, dace_nodes.Tasklet) for e in middle.in_edges(isolated))
    sdfg.validate()


# Reproducer: an ordering edge from an access node put that node alone into the pre state, an isolated node that
# failed validation (cloudsc: pfsqrf in UnaryOp_1034's pre state)
def test_an_ordering_edge_from_an_access_node_leaves_no_isolated_node():
    sdfg = dace.SDFG("ordering_edge_from_access_node")
    for name in "ABE":
        sdfg.add_array(name, shape=(10,), dtype=dace.float64)
    state = sdfg.add_state(is_start_block=True)
    isolated = state.add_nested_sdfg(_make_nested_sdfg_simple(), {"A"}, {"B"})
    state.add_nedge(state.add_access("E"), isolated, dace.Memlet())
    state.add_edge(state.add_read("A"), None, isolated, "A", dace.Memlet("A[0:10]"))
    state.add_edge(isolated, "B", state.add_write("B"), None, dace.Memlet("B[0:10]"))
    sdfg.validate()

    if isolate_nested_sdfg(state, isolated, test_if_applicable=True):
        isolate_nested_sdfg(state, isolated)
    sdfg.validate()


def test_an_ordering_edge_from_a_written_access_node_runs_its_writer_first():
    """The written node goes to the pre state with its writer: it keeps an edge there."""
    sdfg = dace.SDFG("ordering_edge_from_written_node")
    for name in "ABE":
        sdfg.add_array(name, shape=(10,), dtype=dace.float64)
    state = sdfg.add_state(is_start_block=True)
    e = state.add_access("E")
    fill = state.add_tasklet("fill", {}, {"o"}, "o = 1.0")
    state.add_edge(fill, "o", e, None, dace.Memlet("E[0]"))
    isolated = state.add_nested_sdfg(_make_nested_sdfg_simple(), {"A"}, {"B"})
    state.add_nedge(e, isolated, dace.Memlet())
    state.add_edge(state.add_read("A"), None, isolated, "A", dace.Memlet("A[0:10]"))
    state.add_edge(isolated, "B", state.add_write("B"), None, dace.Memlet("B[0:10]"))
    sdfg.validate()

    pre, middle, post = isolate_nested_sdfg(state, isolated)

    assert fill in pre.nodes() and isolated in middle.nodes()
    sdfg.validate()


# Reproducer (never remove): tokens ordering a pre-state tasklet before both a pre and a post reader are replicated
# into the post state, and the tasklet moving out took the token with it before the replicated edges were trimmed
# (KeyError on the token's access node, cloudsc and graupel in the 12-08 canonicalize sweep)
def test_an_order_read_on_both_sides_of_the_isolated_node_leaves_with_its_writer():
    sdfg = dace.SDFG("token_on_both_sides")
    for name in "ABC":
        sdfg.add_array(name, shape=(10,), dtype=dace.float64)
    state = sdfg.add_state(is_start_block=True)
    first = state.add_tasklet("first", {}, {}, "")
    fill = state.add_tasklet("fill", {}, {"o"}, "o = 1.0")
    state.add_edge(fill, "o", state.add_write("A"), None, dace.Memlet("A[0]"))
    later = state.add_tasklet("later", {}, {"o"}, "o = 2.0")
    state.add_edge(later, "o", state.add_write("C"), None, dace.Memlet("C[0]"))
    state.add_order(first, fill)
    state.add_order(first, later)
    isolated = state.add_nested_sdfg(_make_nested_sdfg_simple(), {"A"}, {"B"})
    a = next(n for n in state.data_nodes() if n.data == "A")
    state.add_edge(a, None, isolated, "A", dace.Memlet("A[0:10]"))
    state.add_edge(isolated, "B", state.add_write("B"), None, dace.Memlet("B[0:10]"))
    sdfg.validate()

    pre, middle, post = isolate_nested_sdfg(state, isolated)

    assert first in pre.nodes() and fill in pre.nodes() and isolated in middle.nodes() and later in post.nodes()
    sdfg.validate()


# Reproducer (never remove): refused, so offloading refused a callback with such an edge (fuzzing of offloading)
def test_an_ordering_edge_out_of_the_isolated_node_puts_its_target_in_the_post_state():
    sdfg = dace.SDFG("order_after")
    for name in "AB":
        sdfg.add_array(name, shape=(10,), dtype=dace.float64)
    state = sdfg.add_state(is_start_block=True)
    isolated, after = (
        state.add_nested_sdfg(_make_nested_sdfg_simple(), {"A"}, {"B"}),
        state.add_tasklet("t", {}, {}, ""),
    )
    state.add_edge(state.add_read("A"), None, isolated, "A", dace.Memlet("A[0:10]"))
    state.add_edge(isolated, "B", state.add_write("B"), None, dace.Memlet("B[0:10]"))
    state.add_nedge(isolated, after, dace.Memlet())
    assert isolate_nested_sdfg(state, isolated, test_if_applicable=True)

    pre, middle, post = isolate_nested_sdfg(state, isolated)

    assert isolated in middle.nodes() and after in post.nodes() and after not in middle.nodes()
    sdfg.validate()


def test_the_part_that_moved_out_leaves_at_once():
    """Removed one by one, each node handed the order it carried to the next node to remove."""
    sdfg, state, nest = _make_non_empty_pre_set_sdfg()
    source = next(edge.dst for edge in state.out_edges(nest))
    for name in "CD":
        sdfg.add_array(name, [10], dace.float64)
        target = state.add_access(name)
        state.add_mapped_tasklet(
            f"to_{name}",
            {"i": "0:10"},
            {"v": dace.Memlet(f"{source.data}[i]")},
            "o = v",
            {"o": dace.Memlet(f"{name}[i]")},
            external_edges=True,
            input_nodes={source.data: source},
            output_nodes={name: target},
        )
        source = target
    with mock.patch.object(dace.SDFGState, "keep_order_through", autospec=True) as kept:
        pre, middle, post = isolate_nested_sdfg(state, nest)
    assert post is state and kept.call_count == 1
    sdfg.validate()
    assert [count_node(part, dace_nodes.MapEntry) for part in (pre, middle, post)] == [1, 0, 2]
    assert not [node for node in post.nodes() if post.degree(node) == 0]


def test_the_writers_of_one_container_keep_one_order_in_the_pre_state():
    """They were visited in the order of their addresses, so two runs of one program numbered the nodes differently."""

    shuffled = random.Random(0)

    def pre_state_order() -> list[str]:
        sdfg, state, nest = _make_non_empty_pre_set_sdfg()
        # Nodes whose addresses are in another order each time
        writes = [dace_nodes.AccessNode("T") for _ in range(9)]
        shuffled.shuffle(writes)
        for k, write in enumerate(writes):
            fill = state.add_tasklet(f"fill_{k}", {}, {"o"}, "o = 0.0")
            state.add_node(write)
            state.add_edge(fill, "o", write, None, dace.Memlet(f"T[{k}]"))
        # The larger part stays in its state as it is: more nodes after the nested SDFG, so the part before it moves
        source = next(edge.dst for edge in state.out_edges(nest))
        for k in range(20):
            sdfg.add_scalar(f"after_{k}", dace.float64)
            use = state.add_tasklet(f"use_{k}", {"v"}, {"o"}, "o = v")
            state.add_edge(source, None, use, "v", dace.Memlet(f"{source.data}[0]"))
            state.add_edge(use, "o", state.add_access(f"after_{k}"), None, dace.Memlet(f"after_{k}[0]"))
        pre, _, post = isolate_nested_sdfg(state, nest)
        assert post is state
        return [node.label for node in pre.nodes()]

    orders = [pre_state_order() for _ in range(10)]
    assert sum(label.startswith("fill_") for label in orders[0]) == 9
    assert all(order == orders[0] for order in orders)


if __name__ == "__main__":
    test_the_writers_of_one_container_keep_one_order_in_the_pre_state()
    test_the_part_that_moved_out_leaves_at_once()
    test_already_isolated_sdfg()
    test_non_empty_pre_set()
    test_non_empty_pre_set_2()
    test_non_empty_post_set()
    test_non_empty_post_set_2()
    test_multi_path_islolation()
    test_isolate_data_name_ordering()
    test_isolate_data_name_ordering_pre_and_post()
    test_isolate_stencil_swap_sibling_to_post()
    test_isolate_stencil_swap_sibling_numerics()
    test_isolate_keeps_an_overwrite_of_the_input_after_the_nested_sdfg()
    test_isolate_refuses_to_leave_a_read_unordered_before_an_overwrite()
    test_an_accumulated_output_stays_out_of_the_pre_state()
    test_a_node_an_ordering_edge_puts_before_takes_its_outputs_to_the_pre_state()
    test_an_output_another_writer_also_fills_stays_out_of_the_pre_state()
    test_a_write_the_post_state_reads_again_runs_only_before_the_isolated_node()
    test_a_node_written_before_and_after_the_isolated_node_takes_both_writes_in_order()
    test_an_empty_edge_into_a_node_written_after_the_isolated_node_is_no_write_before_it()
    test_an_ordering_edge_into_the_isolated_node_puts_its_source_in_the_pre_state()
    test_an_ordering_edge_from_an_access_node_leaves_no_isolated_node()
    test_an_ordering_edge_from_a_written_access_node_runs_its_writer_first()
    test_an_order_read_on_both_sides_of_the_isolated_node_leaves_with_its_writer()
    test_an_ordering_edge_out_of_the_isolated_node_puts_its_target_in_the_post_state()
