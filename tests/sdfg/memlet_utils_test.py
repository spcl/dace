# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.

import copy
import re

import numpy as np
import pytest

import dace
from dace.sdfg import graph
from dace.sdfg import memlet_utils as mu


def _replace_zero_with_one(memlet: dace.Memlet) -> dace.Memlet:
    if not isinstance(memlet.subset, dace.subsets.Range):
        return memlet

    for i, (rb, rend, rs) in enumerate(memlet.subset.ndrange()):
        if rb == 0:
            memlet.subset.ranges[i] = (1, 1, rs)
    return memlet


@pytest.mark.parametrize("filter_type", ["none", "same_array", "different_array"])
def test_replace_memlet(filter_type: str) -> None:
    # Prepare SDFG
    sdfg = dace.SDFG("replace_memlet")
    sdfg.add_array("A", [2, 2], dace.float64)
    sdfg.add_array("B", [1], dace.float64)
    state1 = sdfg.add_state()
    state2 = sdfg.add_state()
    state3 = sdfg.add_state()
    end_state = sdfg.add_state()
    sdfg.add_edge(state1, state2, dace.InterstateEdge("A[0, 0] > 0"))
    sdfg.add_edge(state1, state3, dace.InterstateEdge("A[0, 0] <= 0"))
    sdfg.add_edge(state2, end_state, dace.InterstateEdge())
    sdfg.add_edge(state3, end_state, dace.InterstateEdge())

    t2 = state2.add_tasklet("write_one", {}, {"out"}, "out = 1")
    t3 = state3.add_tasklet("write_two", {}, {"out"}, "out = 2")
    w2 = state2.add_write("B")
    w3 = state3.add_write("B")
    state2.add_memlet_path(t2, w2, src_conn="out", memlet=dace.Memlet("B"))
    state3.add_memlet_path(t3, w3, src_conn="out", memlet=dace.Memlet("B"))

    # Filter memlets
    if filter_type == "none":
        filter = set()
    elif filter_type == "same_array":
        filter = {"A"}
    elif filter_type == "different_array":
        filter = {"B"}

    # Replace memlets in conditions
    replacer = mu.MemletReplacer(sdfg.arrays, _replace_zero_with_one, filter)
    for e in sdfg.edges():
        e.data.condition.code[0] = replacer.visit(e.data.condition.code[0])

    # Compile and run
    sdfg.compile()

    A = np.array([[1, 1], [1, -1]], dtype=np.float64)
    B = np.array([0], dtype=np.float64)
    sdfg(A=A, B=B)

    if filter_type in {"none", "same_array"}:
        assert B[0] == 2
    else:
        assert B[0] == 1


def _perform_non_lin_delin_test(sdfg: dace.SDFG, edge: graph.MultiConnectorEdge) -> None:
    assert sdfg.number_of_nodes() == 1
    state: dace.SDFGState = next(iter(sdfg.states()))
    assert state.number_of_nodes() == 2
    assert state.number_of_edges() == 1
    assert all(isinstance(node, dace.nodes.AccessNode) for node in state.nodes())
    assert isinstance(edge.src, dace.nodes.AccessNode)
    assert isinstance(edge.dst, dace.nodes.AccessNode)
    sdfg.validate()

    a = np.random.rand(*sdfg.arrays["a"].shape)
    b_unopt = np.random.rand(*sdfg.arrays["b"].shape)
    b_opt = b_unopt.copy()
    sdfg(a=a, b=b_unopt)

    assert mu.can_memlet_be_turned_into_a_map(edge, state, sdfg)
    mu.memlet_to_map(edge, state, sdfg)
    assert state.number_of_nodes() == 5

    # Now looking for the tasklet and checking if the memlets follows the expected
    #  simple pattern.
    tasklet: dace.nodes.Tasklet = next(iter([node for node in state.nodes() if isinstance(node, dace.nodes.Tasklet)]))
    pattern: re.Pattern = re.compile(r"(__j[0-9])|(__j[0-9]+\s*\+\s*[0-9]+)|([0-9]+)")

    assert state.in_degree(tasklet) == 1
    assert state.out_degree(tasklet) == 1
    in_edge = next(iter(state.in_edges(tasklet)))
    out_edge = next(iter(state.out_edges(tasklet)))

    assert all(pattern.fullmatch(str(idxs[0]).strip()) for idxs in in_edge.data.src_subset), (
        f"IN: {in_edge.data.src_subset}"
    )
    assert all(pattern.fullmatch(str(idxs[0]).strip()) for idxs in out_edge.data.dst_subset), (
        f"OUT: {out_edge.data.dst_subset}"
    )

    # Now call it again after the optimization.
    sdfg(a=a, b=b_opt)
    assert np.allclose(b_unopt, b_opt)


def _make_non_lin_delin_sdfg(
    shape_a: tuple[int, ...], shape_b: tuple[int, ...] | None = None
) -> tuple[dace.SDFG, dace.SDFGState, dace.nodes.AccessNode, dace.nodes.AccessNode]:

    if shape_b is None:
        shape_b = shape_a

    sdfg = dace.SDFG("bypass1")
    state = sdfg.add_state(is_start_block=True)

    ac = []
    for name, shape in [("a", shape_a), ("b", shape_b)]:
        sdfg.add_array(
            name=name,
            shape=shape,
            dtype=dace.float64,
            transient=False,
        )
        ac.append(state.add_access(name))

    return sdfg, state, ac[0], ac[1]


def test_non_lin_delin_1():
    sdfg, state, a, b = _make_non_lin_delin_sdfg((10, 10))
    e = state.add_nedge(
        a,
        b,
        dace.Memlet("a[0:10, 0:10] -> [0:10, 0:10]"),
    )
    _perform_non_lin_delin_test(sdfg, e)


def test_non_lin_delin_2():
    sdfg, state, a, b = _make_non_lin_delin_sdfg((10, 10), (100, 100))
    e = state.add_nedge(
        a,
        b,
        dace.Memlet("a[0:10, 0:10] -> [50:60, 40:50]"),
    )
    _perform_non_lin_delin_test(sdfg, e)


def test_non_lin_delin_3():
    sdfg, state, a, b = _make_non_lin_delin_sdfg((100, 100), (100, 100))
    e = state.add_nedge(
        a,
        b,
        dace.Memlet("a[1:11, 20:30] -> [50:60, 40:50]"),
    )
    _perform_non_lin_delin_test(sdfg, e)


def test_non_lin_delin_4():
    sdfg, state, a, b = _make_non_lin_delin_sdfg((100, 4, 100), (100, 100))
    e = state.add_nedge(
        a,
        b,
        dace.Memlet("a[1:11, 2, 20:30] -> [50:60, 40:50]"),
    )
    _perform_non_lin_delin_test(sdfg, e)


def test_non_lin_delin_5():
    sdfg, state, a, b = _make_non_lin_delin_sdfg((100, 4, 100), (100, 10, 100))
    e = state.add_nedge(
        a,
        b,
        dace.Memlet("a[1:11, 2, 20:30] -> [50:60, 4, 40:50]"),
    )
    _perform_non_lin_delin_test(sdfg, e)


def test_non_lin_delin_6():
    sdfg, state, a, b = _make_non_lin_delin_sdfg((100, 100), (100, 10, 100))
    e = state.add_nedge(
        a,
        b,
        dace.Memlet("a[1:11, 20:30] -> [50:60, 4, 40:50]"),
    )
    _perform_non_lin_delin_test(sdfg, e)


def test_non_lin_delin_7():
    sdfg, state, a, b = _make_non_lin_delin_sdfg((10, 10), (20, 20))
    e = state.add_nedge(
        a,
        b,
        dace.Memlet("b[5:15, 6:16]"),
    )
    _perform_non_lin_delin_test(sdfg, e)


def test_non_lin_delin_8():
    sdfg, state, a, b = _make_non_lin_delin_sdfg((20, 20), (10, 10))
    e = state.add_nedge(
        a,
        b,
        dace.Memlet("a[5:15, 6:16]"),
    )
    _perform_non_lin_delin_test(sdfg, e)


def test_memlet_set() -> None:
    empty_set = mu.MemletSet()
    assert len(empty_set) == 0

    memlet_set = mu.MemletSet([dace.Memlet("A[0:5]")])
    covered_set = mu.MemletSet([dace.Memlet("A[0:5]")], intersection_is_contained=False)

    assert dace.Memlet("A[0:2]") in memlet_set
    assert dace.Memlet("A[0:2]") in covered_set
    assert dace.Memlet("A[2:7]") in memlet_set
    assert dace.Memlet("A[2:7]") not in covered_set

    assert dace.Memlet("B[0:2]") not in memlet_set

    before = copy.deepcopy(covered_set.internal_set)
    covered_set.add(dace.Memlet("A[0:2]"))
    assert covered_set.internal_set == before

    covered_set.add(dace.Memlet("A[4:9]"))
    assert dace.Memlet("A[2:7]") in covered_set
    assert covered_set.internal_set != before

    union = empty_set.union(dace.Memlet("A[0:3]"), dace.Memlet("A[2:10]"))
    assert dace.Memlet("A[5:7]") not in empty_set
    assert dace.Memlet("A[5:7]") in union
    assert len(union.internal_set["A"]) == 1
    internal_memlet = list(union.internal_set["A"])[0]
    assert internal_memlet.subset == dace.subsets.Range.from_string("0:10")


def test_memlet_set_union() -> None:
    first = mu.MemletSet([dace.Memlet("A[0:5]")])
    second = mu.MemletSet([dace.Memlet("A[3:8]"), dace.Memlet("B[0]")])

    # Arguments may be memlet sets, other iterables of memlets, and single memlets
    result = first.union(second, [dace.Memlet("C[1]")], dace.Memlet("D[2]"))
    assert {(m.data, str(m.subset)) for m in result} == {("A", "0:8"), ("B", "0"), ("C", "1"), ("D", "2")}

    # The original sets do not change
    assert [str(m.subset) for m in first] == ["0:5"]
    assert len(first.union()) == 1


def test_memlet_dict() -> None:
    A_01 = dace.Memlet("A[0:1]")
    A_02 = dace.Memlet("A[0:2]")
    A_34 = dace.Memlet("A[3:4]")
    memlet_dict: mu.Memlet[list[int]] = mu.MemletDict()
    assert len(memlet_dict) == 0
    assert A_02 not in memlet_dict

    memlet_dict[A_02] = [42]
    assert A_02 in memlet_dict
    assert A_01 in memlet_dict
    assert A_34 not in memlet_dict
    assert dace.Memlet("B[0:2]") not in memlet_dict

    memlet_dict[A_01].append(43)
    assert memlet_dict[A_02] == [42, 43]

    memlet_dict.update({A_34: [0], A_01: [44]})
    assert A_34 in memlet_dict
    assert memlet_dict[A_02] == [44]  # @Tal this is expected, right?
    assert memlet_dict[A_34] == [0]

    memlet_dict.clear()
    assert len(memlet_dict) == 0


if __name__ == "__main__":
    test_replace_memlet("none")
    test_replace_memlet("same_array")
    test_replace_memlet("different_array")

    test_non_lin_delin_1()
    test_non_lin_delin_2()
    test_non_lin_delin_3()
    test_non_lin_delin_4()
    test_non_lin_delin_5()
    test_non_lin_delin_6()
    test_non_lin_delin_7()
    test_non_lin_delin_8()

    test_memlet_set()
    test_memlet_set_union()
    test_memlet_dict()
