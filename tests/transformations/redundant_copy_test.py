# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import copy

import numpy as np
import pytest

import dace
from dace import data as dace_data
from dace import graphlib as nx
from dace import nodes
from dace.libraries.linalg import Transpose
from dace.libraries.standard.nodes.merge_node import MergeLibraryNode
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion
from dace.transformation.dataflow import (
    MapFusionVertical,
    RedundantArray,
    RedundantArrayCopying,
    RedundantArrayCopyingIn,
    RedundantSecondArray,
)
from dace.transformation.interstate import LoopToMap

from . import utility


def test_reshaping_with_redundant_arrays():

    def make_sdfg() -> tuple[dace.SDFG, dace.nodes.AccessNode, dace.nodes.AccessNode, dace.nodes.AccessNode]:
        sdfg = dace.SDFG("slicing_sdfg")
        _, input_desc = sdfg.add_array(
            "input",
            shape=(6, 6, 6),
            transient=False,
            strides=None,
            dtype=dace.float64,
        )
        _, a_desc = sdfg.add_array(
            "a",
            shape=(6, 6, 6),
            transient=True,
            strides=None,
            dtype=dace.float64,
        )
        _, b_desc = sdfg.add_array(
            "b",
            shape=(36, 1, 6),
            transient=True,
            strides=None,
            dtype=dace.float64,
        )
        _, output_desc = sdfg.add_array(
            "output",
            shape=(36, 1, 6),
            transient=False,
            strides=None,
            dtype=dace.float64,
        )
        state = sdfg.add_state("state", is_start_block=True)
        input_an = state.add_access("input")
        a_an = state.add_access("a")
        b_an = state.add_access("b")
        output_an = state.add_access("output")

        state.add_edge(
            input_an,
            None,
            a_an,
            None,
            dace.Memlet.from_array("input", input_desc),
        )
        state.add_edge(
            a_an,
            None,
            b_an,
            None,
            dace.Memlet.simple(
                "a",
                subset_str="0:6, 0:6, 0:6",
                other_subset_str="0:36, 0, 0:6",
            ),
        )
        state.add_edge(
            b_an,
            None,
            output_an,
            None,
            dace.Memlet.from_array("b", b_desc),
        )
        sdfg.validate()
        assert state.number_of_nodes() == 4
        assert len(sdfg.arrays) == 4
        return sdfg, a_an, b_an, output_an

    def apply_trafo(
        sdfg: dace.SDFG,
        in_array: dace.nodes.AccessNode,
        out_array: dace.nodes.AccessNode,
        will_not_apply: bool = False,
        will_create_view: bool = False,
    ) -> dace.SDFG:
        trafo = RedundantArray()

        candidate = {type(trafo).in_array: in_array, type(trafo).out_array: out_array}
        state = sdfg.start_block
        state_id = sdfg.node_id(state)
        initial_arrays = len(sdfg.arrays)
        initial_access_nodes = state.number_of_nodes()

        trafo.setup_match(sdfg, sdfg.cfg_id, state_id, candidate, 0, override=True)
        if trafo.can_be_applied(state, 0, sdfg):
            ret = trafo.apply(state, sdfg)
            if ret is not None:  # A view was created
                if will_create_view:
                    return sdfg
                assert False, f"A view was created instead removing '{in_array.data}'."
            sdfg.validate()
            assert state.number_of_nodes() == initial_access_nodes - 1
            assert len(sdfg.arrays) == initial_arrays - 1
            assert in_array.data not in sdfg.arrays
            return sdfg

        if will_not_apply:
            return sdfg
        assert False, "Could not apply the transformation."

    input_array = np.array(np.random.rand(6, 6, 6), dtype=np.float64, order="C")
    ref = input_array.reshape((36, 1, 6)).copy()
    output_step1 = np.zeros_like(ref)
    output_step2 = np.zeros_like(ref)

    # The Memlet between `a` and `b` is a reshaping Memlet, that are not handled.
    sdfg, a_an, b_an, output_an = make_sdfg()
    sdfg = apply_trafo(sdfg, in_array=a_an, out_array=b_an, will_create_view=True)

    sdfg(input=input_array, output=output_step1)
    assert np.all(ref == output_step1)

    # The Memlet between `b` and `output` is not reshaping, and thus `b` should be removed.
    sdfg = apply_trafo(sdfg, in_array=b_an, out_array=output_an)

    sdfg(input=input_array, output=output_step2)
    assert np.all(ref == output_step2)


def test_ordering_edge_is_not_a_redundant_copy():
    """An empty memlet between two AccessNodes is happens-before ordering, not a copy.

    ``_validate_subsets`` has no subsets to read on such an edge and raises; the transformations used to
    reach it and swallow the raise behind a ``validate_subsets failed`` warning. CloudSC canon_cpu emitted
    that warning on every ordering edge in the graph.
    """
    import warnings as _warnings

    sdfg = dace.SDFG("ordering_edge_not_a_copy")
    sdfg.add_array("a", [4], dace.float64)
    sdfg.add_transient("t", [4], dace.float64)
    state = sdfg.add_state("s", is_start_block=True)
    tasklet = state.add_tasklet("w", {}, {"o"}, "o = 1.0")
    t_access, a_access = state.add_access("t"), state.add_access("a")
    state.add_edge(tasklet, "o", t_access, None, dace.Memlet("t[0]"))
    state.add_edge(t_access, None, a_access, None, dace.Memlet())  # ordering only, no data

    with _warnings.catch_warnings(record=True) as caught:
        _warnings.simplefilter("always")
        sdfg.apply_transformations_repeated([RedundantArray, RedundantSecondArray])
        noisy = [str(w.message) for w in caught if "validate_subsets failed" in str(w.message)]

    assert not noisy, f"ordering edge treated as a copy candidate: {noisy}"
    assert state.edges_between(t_access, a_access), "the ordering edge must survive"


@pytest.mark.parametrize("shape", [[1], [1, 1]])
def test_redundant_scalar_copy_is_removed(shape):
    """An all-size-1 buffer copied into another must still be recognized as redundant.

    Both transformations compare a ``squeeze``d subset against a hand-squeezed shape. ``Range.squeeze``
    keeps one dimension rather than going to zero, so dropping every size-1 entry from the shape made
    the two disagree and the copy that scalar fission emits was never removed.
    """
    for trafo, survivor in ((RedundantArray, "s"), (RedundantSecondArray, "q")):
        sdfg = dace.SDFG(f"redundant_scalar_{trafo.__name__}_{len(shape)}")
        sdfg.add_array("a", [4], dace.float64)
        sdfg.add_array("b", [4], dace.float64)
        sdfg.add_transient("q", shape, dace.float64)
        sdfg.add_transient("s", shape, dace.float64)
        state = sdfg.add_state("s", is_start_block=True)

        index = ", ".join("0" for _ in shape)
        producer = state.add_tasklet("w", {"i"}, {"o"}, "o = i * 2.0")
        q_access, s_access = state.add_access("q"), state.add_access("s")
        state.add_edge(state.add_access("a"), None, producer, "i", dace.Memlet("a[0]"))
        state.add_edge(producer, "o", q_access, None, dace.Memlet(f"q[{index}]"))
        state.add_edge(q_access, None, s_access, None, dace.Memlet(f"q[{index}] -> [{index}]"))
        consumer = state.add_tasklet("r", {"i"}, {"o"}, "o = i + 1.0")
        state.add_edge(s_access, None, consumer, "i", dace.Memlet(f"s[{index}]"))
        state.add_edge(consumer, "o", state.add_access("b"), None, dace.Memlet("b[0]"))
        sdfg.validate()

        assert sdfg.apply_transformations_repeated(trafo, validate_all=True) == 1, trafo.__name__
        assert sorted({n.data for n in state.data_nodes()}) == ["a", "b", survivor]

        a = np.arange(1, 5, dtype=np.float64)
        b = np.zeros(4, dtype=np.float64)
        sdfg(a=a, b=b)
        assert b[0] == 3.0, f"{trafo.__name__} changed the result: {b[0]}"


def test_out():
    sdfg = dace.SDFG("test_redundant_copy_out")
    state = sdfg.add_state()
    sdfg.add_array("A", [3, 3], dace.float32)
    sdfg.add_transient("B", [3, 3], dace.float32, storage=dace.StorageType.GPU_Global)
    sdfg.add_transient("C", [3, 3], dace.float32)
    sdfg.add_array("D", [3, 3], dace.float32)

    A = state.add_access("A")
    B = state.add_access("B")
    C = state.add_access("C")
    trans = Transpose("transpose", dtype=dace.float32)
    D = state.add_access("D")

    state.add_edge(A, None, B, None, sdfg.make_array_memlet("A"))
    state.add_edge(B, None, C, None, sdfg.make_array_memlet("B"))
    state.add_edge(C, None, trans, "_inp", sdfg.make_array_memlet("C"))
    state.add_edge(trans, "_out", D, None, sdfg.make_array_memlet("D"))

    sdfg.simplify()
    sdfg.apply_transformations_repeated(RedundantArrayCopying)
    assert len(state.nodes()) == 3
    assert B not in state.nodes()
    sdfg.validate()

    A_arr = np.copy(np.arange(9, dtype=np.float32).reshape(3, 3))
    D_arr = np.zeros_like(A_arr)
    sdfg(A=A_arr, D=D_arr)
    assert np.allclose(A_arr, D_arr.T)


def test_out_success():
    sdfg = dace.SDFG("test_redundant_copy_out_success")
    state = sdfg.add_state()

    sdfg.add_array("A", [5, 5, 5], dace.float32)
    sdfg.add_transient("B", [3, 3], dace.float32)
    sdfg.add_array("C", [5, 5, 5, 5], dace.float32)

    A = state.add_access("A")
    B = state.add_access("B")
    C = state.add_access("C")

    state.add_nedge(A, B, dace.Memlet.simple("A", "0, 0:3, 2:5"))
    state.add_nedge(B, C, dace.Memlet.simple("B", "0:3, 2", other_subset_str="1, 2, 0:3, 4"))

    sdfg.add_scalar("D", dace.float32, transient=True)
    sdfg.add_array("E", [3, 3, 3], dace.float32)

    me, mx = state.add_map("Map", dict(i="0:3", j="0:3", k="0:3"))
    t = state.add_tasklet("Tasklet", {"__in1", "__in2"}, {"__out"}, "__out = __in1 + __in2")
    D = state.add_access("D")
    E = state.add_access("E")

    state.add_memlet_path(B, me, t, memlet=dace.Memlet.simple("B", "i, j"), dst_conn="__in1")
    state.add_memlet_path(B, me, D, memlet=dace.Memlet.simple("B", "j, k"))
    state.add_edge(D, None, t, "__in2", dace.Memlet.simple("D", "0"))
    state.add_memlet_path(t, mx, E, memlet=dace.Memlet.simple("E", "i, j, k"), src_conn="__out")

    sdfg.validate()
    sdfg.simplify()
    arrays, views = 0, 0
    for n in state.nodes():
        if isinstance(n, dace.nodes.AccessNode):
            if isinstance(n.desc(sdfg), dace.data.View):
                views += 1
            else:
                arrays += 1
    assert views == 0
    assert arrays == 4
    sdfg.validate()

    A_arr = np.copy(np.arange(125, dtype=np.float32).reshape(5, 5, 5))
    C_arr = np.zeros([5, 5, 5, 5], dtype=np.float32)
    E_arr = np.zeros([3, 3, 3], dtype=np.float32)

    E_ref = np.zeros([3, 3, 3], dtype=np.float32)
    for i in range(3):
        for j in range(3):
            for k in range(3):
                E_ref[i, j, k] = A_arr[0, i, 2 + j] + A_arr[0, j, 2 + k]

    sdfg(A=A_arr, C=C_arr, E=E_arr)
    assert np.array_equal(A_arr[0, 0:3, 4], C_arr[1, 2, 0:3, 4])


def test_out_failure_subset_mismatch():
    sdfg = dace.SDFG("test_rco_failure_subset_mismatch")
    state = sdfg.add_state()

    sdfg.add_array("A", [5, 5, 5], dace.float32)
    sdfg.add_transient("B", [8, 8], dace.float32)
    sdfg.add_array("C", [5, 5, 5, 5], dace.float32)

    A = state.add_access("A")
    B = state.add_access("B")
    C = state.add_access("C")

    state.add_nedge(A, B, dace.Memlet.simple("A", "0, 0:3, 2:5"))
    state.add_nedge(B, C, dace.Memlet.simple("B", "0:3, 2", other_subset_str="1, 2, 0:3, 4"))

    sdfg.validate()
    sdfg.simplify()
    assert len(state.nodes()) == 3
    assert B in state.nodes()


def test_out_failure_no_overlap():
    sdfg = dace.SDFG("test_rco_failure_no_overlap")
    state = sdfg.add_state()

    sdfg.add_array("A", [5, 5, 5], dace.float32)
    sdfg.add_transient("B", [8, 8], dace.float32)
    sdfg.add_array("C", [5, 5, 5, 5], dace.float32)

    A = state.add_access("A")
    B = state.add_access("B")
    C = state.add_access("C")

    state.add_nedge(A, B, dace.Memlet.simple("A", "0, 0:3, 2:5", other_subset_str="5:8, 5:8"))
    state.add_nedge(B, C, dace.Memlet.simple("B", "0:3, 2", other_subset_str="1, 2, 0:3, 4"))

    sdfg.validate()
    # Not simplify(): dead dataflow elimination drops the write of B, which no read of B overlaps
    sdfg.apply_transformations_repeated([RedundantArray, RedundantSecondArray])
    assert len(state.nodes()) == 3
    assert B in state.nodes()


def test_out_failure_partial_overlap():
    sdfg = dace.SDFG("test_rco_failure_partial_overlap")
    state = sdfg.add_state()

    sdfg.add_array("A", [5, 5, 5], dace.float32)
    sdfg.add_transient("B", [8, 8], dace.float32)
    sdfg.add_array("C", [5, 5, 5, 5], dace.float32)

    A = state.add_access("A")
    B = state.add_access("B")
    C = state.add_access("C")

    state.add_nedge(A, B, dace.Memlet.simple("A", "0, 0:3, 2:5", other_subset_str="5:8, 5:8"))
    state.add_nedge(B, C, dace.Memlet.simple("B", "4:7, 6", other_subset_str="1, 2, 0:3, 4"))

    sdfg.validate()
    sdfg.simplify()
    assert len(state.nodes()) == 3
    assert B in state.nodes()


def test_in():
    sdfg = dace.SDFG("test_redundant_copy_in")
    state = sdfg.add_state()
    sdfg.add_array("A", [3, 3], dace.float32)
    sdfg.add_transient("B", [3, 3], dace.float32)
    sdfg.add_transient("C", [3, 3], dace.float32, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("D", [3, 3], dace.float32)

    A = state.add_access("A")
    trans = Transpose("transpose", dtype=dace.float32)
    state.add_node(trans)
    B = state.add_access("B")
    C = state.add_access("C")
    D = state.add_access("D")

    state.add_edge(A, None, trans, "_inp", sdfg.make_array_memlet("A"))
    state.add_edge(trans, "_out", B, None, sdfg.make_array_memlet("B"))
    state.add_edge(B, None, C, None, sdfg.make_array_memlet("B"))
    state.add_edge(C, None, D, None, sdfg.make_array_memlet("C"))

    sdfg.simplify()
    sdfg.apply_transformations_repeated(RedundantArrayCopyingIn)
    assert len(state.nodes()) == 3
    assert C not in state.nodes()
    sdfg.validate()

    A_arr = np.copy(np.arange(9, dtype=np.float32).reshape(3, 3))
    D_arr = np.zeros_like(A_arr)
    sdfg(A=A_arr, D=D_arr)
    assert np.allclose(A_arr, D_arr.T)


def test_in_failure_partial_copy():
    """RedundantArrayCopyingIn must refuse a chain whose copies are not full
    identity copies: ``A -> B -> C -> D`` where only ``B[0:2]`` flows through.
    Collapsing the writers of ``B`` straight onto ``D`` would silently widen the
    partial copy to a full one and corrupt the region the chain never wrote."""

    def build():
        sdfg = dace.SDFG("rcin_failure_partial_copy")
        state = sdfg.add_state()
        sdfg.add_array("A", [4], dace.float64)
        sdfg.add_transient("B", [4], dace.float64)
        sdfg.add_transient("C", [4], dace.float64)
        sdfg.add_array("D", [4], dace.float64)
        A, B, C, D = (state.add_access(x) for x in "ABCD")
        state.add_nedge(A, B, dace.Memlet("A[0:4] -> [0:4]"))  # B = A (full)
        state.add_nedge(B, C, dace.Memlet("B[0:2] -> [0:2]"))  # C[0:2] = B[0:2] (partial)
        state.add_nedge(C, D, dace.Memlet("C[0:2] -> [0:2]"))  # D[0:2] = C[0:2] (partial)
        sdfg.validate()
        return sdfg

    sdfg = build()
    applied = sdfg.apply_transformations_repeated(RedundantArrayCopyingIn)
    assert applied == 0

    A_arr = np.arange(1, 5, dtype=np.float64)
    D_arr = np.zeros(4, dtype=np.float64)
    sdfg(A=A_arr, D=D_arr)
    assert np.allclose(D_arr, [1.0, 2.0, 0.0, 0.0])


def test_in_failure_extra_consumer():
    """RedundantArrayCopyingIn must refuse when the middle array feeds a second
    consumer: ``apply`` removes the middle node, which would orphan that
    consumer's source."""
    sdfg = dace.SDFG("rcin_failure_extra_consumer")
    state = sdfg.add_state()
    sdfg.add_array("A", [4], dace.float64)
    sdfg.add_transient("B", [4], dace.float64)
    sdfg.add_transient("C", [4], dace.float64)
    sdfg.add_array("D", [4], dace.float64)
    sdfg.add_array("E", [4], dace.float64)
    A, B, C, D, E = (state.add_access(x) for x in "ABCDE")
    state.add_nedge(A, B, dace.Memlet("A[0:4] -> [0:4]"))
    state.add_nedge(B, C, dace.Memlet("B[0:4] -> [0:4]"))
    state.add_nedge(C, D, dace.Memlet("C[0:4] -> [0:4]"))
    state.add_nedge(C, E, dace.Memlet("C[0:4] -> [0:4]"))  # second consumer of C
    sdfg.validate()

    assert sdfg.apply_transformations_repeated(RedundantArrayCopyingIn) == 0
    assert C in state.nodes()


def test_view_array_array():
    sdfg = dace.SDFG("redarrtest")
    sdfg.add_view("v", [2, 10], dace.float64)
    sdfg.add_array("A", [20], dace.float64)
    sdfg.add_transient("tmp", [20], dace.float64)

    state = sdfg.add_state()
    t = state.add_tasklet("something", {}, {"out"}, "out[1, 1] = 6")
    v = state.add_access("v")
    tmp = state.add_access("tmp")
    w = state.add_write("A")
    state.add_edge(t, "out", v, None, dace.Memlet("v[0:2, 0:10]"))
    state.add_nedge(v, tmp, dace.Memlet("tmp[0:20]"))
    state.add_nedge(tmp, w, dace.Memlet("A[0:20]"))

    assert sdfg.apply_transformations_repeated(RedundantArray) == 1
    sdfg.validate()


def test_array_array_view():
    sdfg = dace.SDFG("redarrtest")
    sdfg.add_view("v", [2, 10], dace.float64)
    sdfg.add_array("A", [20], dace.float64)
    sdfg.add_transient("tmp", [20], dace.float64)

    state = sdfg.add_state()
    a = state.add_read("A")
    tmp = state.add_access("tmp")
    v = state.add_access("v")
    t = state.add_tasklet("something", {"inp"}, {}, "inp[1, 1] + 6")
    state.add_nedge(a, tmp, dace.Memlet("A[0:20]"))
    state.add_nedge(tmp, v, dace.Memlet("tmp[0:20]"))
    state.add_edge(v, None, t, "inp", dace.Memlet("v[0:2, 0:10]"))

    assert sdfg.apply_transformations_repeated(RedundantSecondArray) == 1
    sdfg.validate()


def test_reverse_copy():

    @dace.program
    def redarrtest(p: dace.float64[20, 20]):
        p[-1, :] = p[-2, :]

    p = np.random.rand(20, 20)
    pp = np.copy(p)
    pp[-1, :] = pp[-2, :]
    redarrtest(p)
    assert np.allclose(p, pp)


def test_self_copy_through_transient():
    """Removing ``tmp`` from ``p[:, 2] -> tmp -> p[:, 3]`` leaves a self-copy, which must keep its direction."""
    sdfg = dace.SDFG("redarr_self_copy")
    sdfg.add_array("p", [4, 4], dace.float64)
    sdfg.add_transient("tmp", [4], dace.float64)
    state = sdfg.add_state()
    r = state.add_read("p")
    tmp = state.add_access("tmp")
    w = state.add_write("p")
    state.add_nedge(r, tmp, dace.Memlet("[0:4, 2] -> tmp[0:4]"))
    state.add_nedge(tmp, w, dace.Memlet("tmp[0:4] -> [0:4, 3]"))

    assert sdfg.apply_transformations(RedundantArray) == 1
    (e,) = state.edges()
    assert str(e.data.src_subset) == "0:4, 2"
    assert str(e.data.dst_subset) == "0:4, 3"

    p = np.random.rand(4, 4)
    pp = np.copy(p)
    pp[:, 3] = pp[:, 2]
    sdfg(p=p)
    assert np.allclose(p, pp)


def test_reverse_copy_nested_symbolic():
    """A symbolic self-copy inlined into a concrete program, where ``R - 1`` and ``R - 2`` become constants."""
    R = dace.symbol("R", dace.int64)

    @dace.program
    def inner(p: dace.float64[R, R]):
        p[:, -1] = p[:, -2]

    @dace.program
    def redarrtest_nested(p: dace.float64[4, 4]):
        inner(p)

    # ``R - 1`` and ``R - 2`` are disjoint regardless of how each side's ``R`` is typed: no intermediate copy needed
    assert not any(s.label.startswith("copy_from_view") for s in inner.to_sdfg(simplify=False).states())

    p = np.random.rand(4, 4)
    pp = np.copy(p)
    pp[:, -1] = pp[:, -2]
    redarrtest_nested(p)
    assert np.allclose(p, pp)


C_in, C_out, H, K, N, W = (dace.symbol(s, dace.int64) for s in ("C_in", "C_out", "H", "K", "N", "W"))


# Deep learning convolutional operator (stride = 1)
@dace.program
def conv2d(input: dace.float64[N, H, W, C_in], weights: dace.float64[K, K, C_in, C_out]):
    output = np.ndarray((N, H - K + 1, W - K + 1, C_out), dtype=np.float64)

    # Loop structure adapted from https://github.com/SkalskiP/ILearnDeepLearning.py/blob/ba0b5ba589d4e656141995e8d1a06d44db6ce58d/01_mysteries_of_neural_networks/06_numpy_convolutional_neural_net/src/layers/convolutional.py#L88
    for i in range(H - K + 1):
        for j in range(W - K + 1):
            output[:, i, j, :] = np.sum(
                input[:, i : i + K, j : j + K, :, np.newaxis] * weights[np.newaxis, :, :, :],
                axis=(1, 2, 3),
            )

    return output


def conv2d_py(input, weights):
    output = np.ndarray(
        (
            input.shape[0],
            input.shape[1] - weights.shape[0] + 1,
            input.shape[2] - weights.shape[1] + 1,
            weights.shape[3],
        ),
        dtype=np.float64,
    )
    K = weights.shape[0]
    # Loop structure adapted from https://github.com/SkalskiP/ILearnDeepLearning.py/blob/ba0b5ba589d4e656141995e8d1a06d44db6ce58d/01_mysteries_of_neural_networks/06_numpy_convolutional_neural_net/src/layers/convolutional.py#L88
    for i in range(output.shape[1]):
        for j in range(output.shape[2]):
            output[:, i, j, :] = np.sum(
                input[:, i : i + K, j : j + K, :, np.newaxis] * weights[np.newaxis, :, :, :],
                axis=(1, 2, 3),
            )

    return output


def test_conv2d():
    sdfg = conv2d.to_sdfg(simplify=True)
    access_nodes = [
        n
        for n, _ in sdfg.all_nodes_recursive()
        if isinstance(n, nodes.AccessNode) and not isinstance(sdfg.arrays[n.data], dace.data.View)
    ]
    assert len(access_nodes) == 4


@dace.program
def padded_conv2d(input: dace.float64[N, H, W, C_in], weights: dace.float64[1, 1, C_in, C_out]):
    padded = np.zeros((N, H + 2, W + 2, C_out), dtype=np.float64)
    padded[:, 1:-1, 1:-1, :] = conv2d(input, weights)
    return padded


def test_padded_conv2d():
    """Tests for issues regarding redundant arrays with views in nested SDFGs."""
    input = np.random.rand(8, 32, 32, 3)
    weights = np.random.rand(1, 1, 3, 16)
    reference = np.zeros((8, 34, 34, 16), dtype=np.float64)
    reference[:, 1:-1, 1:-1, :] = conv2d_py(input, weights)

    output = padded_conv2d(input, weights)
    assert np.allclose(output, reference)


def test_redundant_second_copy_isolated():
    sdfg = dace.SDFG("rsc")
    sdfg.add_array("A", [20], dace.float64)
    sdfg.add_transient("tmp", [20], dace.float64)
    state = sdfg.add_state()
    state.add_nedge(state.add_read("A"), state.add_write("tmp"), dace.Memlet("tmp"))

    assert sdfg.apply_transformations(RedundantSecondArray) == 1
    sdfg.validate()
    assert state.number_of_nodes() == 0


@pytest.mark.parametrize("order", ["C", "F"])
def test_invalid_redundant_array_strided(order):

    @dace.program
    def flip_and_flatten(a, b):
        tmp = np.flip(a, 0)
        b[:] = tmp.flatten(order=order)

    a = np.asfortranarray(np.random.rand(20, 30))
    b = np.random.rand(20 * 30)
    flip_and_flatten(a, b)

    assert np.allclose(b, np.flip(a, 0).flatten(order=order))


def _make_reshaping_not_zero_started_input_sdfg(
    a_has_larger_rank_than_b: bool,
) -> tuple[dace.SDFG, dace.SDFGState, nodes.AccessNode, nodes.MapEntry]:
    sdfg = dace.SDFG(utility.unique_name("non_zero_offset_reshaping"))
    state = sdfg.add_state(is_start_block=True)

    a_shape = (10, 1, 2, 20) if a_has_larger_rank_than_b else (10, 20)
    sdfg.add_array(
        "a",
        shape=a_shape,
        dtype=dace.float64,
        transient=False,
    )
    sdfg.add_array(
        "b",
        shape=(5, 1, 10),
        dtype=dace.float64,
        transient=True,
    )
    sdfg.add_array(
        "c",
        shape=(
            10,
            20,
        ),
        dtype=dace.float64,
        transient=False,
    )
    a, b, c = (state.add_access(name) for name in "abc")

    state.add_edge(
        a,
        None,
        b,
        None,
        dace.Memlet("a[5:10, 0, 1, 3:13] -> [0:5, 0, 0:10]")
        if a_has_larger_rank_than_b
        else dace.Memlet("a[5:10, 3:13] -> [0:5, 0, 0:10]"),
    )

    _, me, _ = state.add_mapped_tasklet(
        "comp",
        map_ranges={"__i": "5:10", "__j": "3:13"},
        inputs={"__in": dace.Memlet("b[__i - 5, 0, __j - 3]")},
        code="__out = __in + 1.3",
        outputs={"__out": dace.Memlet("c[__i, __j]")},
        external_edges=True,
        input_nodes={b},
        output_nodes={c},
    )
    sdfg.validate()

    return sdfg, state, a, me


@pytest.mark.parametrize("a_has_larger_rank_than_b", [True, False])
def test_reshaping_not_zero_started_input(a_has_larger_rank_than_b: bool):
    sdfg, state, a, me = _make_reshaping_not_zero_started_input_sdfg(a_has_larger_rank_than_b=a_has_larger_rank_than_b)

    assert utility.count_nodes(state, nodes.AccessNode) == 3
    assert utility.count_nodes(state, nodes.MapEntry) == 1

    assert "b" in sdfg.arrays
    assert not isinstance(sdfg.arrays["b"], dace_data.View)
    b_original_strides = copy.deepcopy(sdfg.arrays["b"].strides)

    ref, res = utility.make_sdfg_args(sdfg)
    utility.compile_and_run_sdfg(sdfg, **ref)

    nb_applies = sdfg.apply_transformations_repeated(RedundantSecondArray, validate=True, validate_all=True)
    assert nb_applies == 1

    assert utility.count_nodes(state, nodes.AccessNode) == 3
    assert utility.count_nodes(state, nodes.MapEntry) == 1

    assert "b" in sdfg.arrays
    assert isinstance(sdfg.arrays["b"], dace_data.View)
    assert len(sdfg.arrays["b"].strides) == len(b_original_strides)
    assert not all(ob == cb for ob, cb in zip(b_original_strides, sdfg.arrays["b"].strides))

    utility.compile_and_run_sdfg(sdfg, **res)
    assert all(np.allclose(ref[name], res[name]) for name in ref.keys())


def test_redundant_second_array_across_map_exit():
    """A map-body transient whose consumer is the enclosing map exit must still be removable.

    ``MapExit -> B`` is written in ``B``'s terms and the map range supplies the dimensions the
    ``(1, 1, 1)`` transient does not have, so that edge is not part of the redirection.
    """
    N, tsteps = dace.symbol("N"), dace.symbol("tsteps")

    @dace.program
    def heat3d(A: dace.float64[N, N, N], B: dace.float64[N, N, N]):
        for _ in range(1, tsteps):
            B[1:-1, 1:-1, 1:-1] = (
                0.125 * (A[2:, 1:-1, 1:-1] - 2.0 * A[1:-1, 1:-1, 1:-1] + A[:-2, 1:-1, 1:-1])
                + 0.125 * (A[1:-1, 2:, 1:-1] - 2.0 * A[1:-1, 1:-1, 1:-1] + A[1:-1, :-2, 1:-1])
                + 0.125 * (A[1:-1, 1:-1, 2:] - 2.0 * A[1:-1, 1:-1, 1:-1] + A[1:-1, 1:-1, 0:-2])
                + A[1:-1, 1:-1, 1:-1]
            )
            A[1:-1, 1:-1, 1:-1] = (
                0.125 * (B[2:, 1:-1, 1:-1] - 2.0 * B[1:-1, 1:-1, 1:-1] + B[:-2, 1:-1, 1:-1])
                + 0.125 * (B[1:-1, 2:, 1:-1] - 2.0 * B[1:-1, 1:-1, 1:-1] + B[1:-1, :-2, 1:-1])
                + 0.125 * (B[1:-1, 1:-1, 2:] - 2.0 * B[1:-1, 1:-1, 1:-1] + B[1:-1, 1:-1, 0:-2])
                + B[1:-1, 1:-1, 1:-1]
            )

    def is_unit_transient(sd, name):
        desc = sd.arrays[name]
        return desc.transient and all(str(size) == "1" for size in desc.shape)

    def unit_transients(sdfg):
        return [
            (sd.label, name) for sd in sdfg.all_sdfgs_recursive() for name in sd.arrays if is_unit_transient(sd, name)
        ]

    def unit_transient_copies(sdfg):
        return [
            (e.src.data, e.dst.data)
            for sd in sdfg.all_sdfgs_recursive()
            for st in sd.states()
            for e in st.edges()
            if isinstance(e.src, nodes.AccessNode)
            and isinstance(e.dst, nodes.AccessNode)
            and is_unit_transient(sd, e.src.data)
            and is_unit_transient(sd, e.dst.data)
        ]

    sdfg = heat3d.to_sdfg(simplify=True)
    sdfg.apply_transformations_repeated(LoopToMap)
    sdfg.apply_transformations_repeated(MapFusionVertical)

    before = unit_transients(sdfg)
    # How many such copies fusion leaves depends on the order its matches are applied in, which follows the
    # networkx version's VF2 candidate order; each one must go, and each takes exactly one transient with it.
    copies = unit_transient_copies(sdfg)
    assert copies

    sdfg.simplify()
    sdfg.validate()

    assert unit_transient_copies(sdfg) == []
    assert len(unit_transients(sdfg)) == len(before) - len(copies)

    n, steps = 10, 20
    idx = np.arange(n, dtype=np.float64)
    ref_a = ((idx[:, None, None] + idx[None, :, None] + (n - idx[None, None, :])) * 10) / n
    ref_b = ref_a.copy()
    for _ in range(1, steps):
        ref_b[1:-1, 1:-1, 1:-1] = (
            0.125 * (ref_a[2:, 1:-1, 1:-1] - 2.0 * ref_a[1:-1, 1:-1, 1:-1] + ref_a[:-2, 1:-1, 1:-1])
            + 0.125 * (ref_a[1:-1, 2:, 1:-1] - 2.0 * ref_a[1:-1, 1:-1, 1:-1] + ref_a[1:-1, :-2, 1:-1])
            + 0.125 * (ref_a[1:-1, 1:-1, 2:] - 2.0 * ref_a[1:-1, 1:-1, 1:-1] + ref_a[1:-1, 1:-1, :-2])
            + ref_a[1:-1, 1:-1, 1:-1]
        )
        ref_a[1:-1, 1:-1, 1:-1] = (
            0.125 * (ref_b[2:, 1:-1, 1:-1] - 2.0 * ref_b[1:-1, 1:-1, 1:-1] + ref_b[:-2, 1:-1, 1:-1])
            + 0.125 * (ref_b[1:-1, 2:, 1:-1] - 2.0 * ref_b[1:-1, 1:-1, 1:-1] + ref_b[1:-1, :-2, 1:-1])
            + 0.125 * (ref_b[1:-1, 1:-1, 2:] - 2.0 * ref_b[1:-1, 1:-1, 1:-1] + ref_b[1:-1, 1:-1, :-2])
            + ref_b[1:-1, 1:-1, 1:-1]
        )

    a = ((idx[:, None, None] + idx[None, :, None] + (n - idx[None, None, :])) * 10) / n
    b = a.copy()
    utility.compile_and_run_sdfg(sdfg, A=a, B=b, N=n, tsteps=steps)

    assert np.array_equal(a, ref_a)
    assert np.array_equal(b, ref_b)


@pytest.mark.parametrize("written", ["tmp[0:M]", "tmp[i]"])
def test_redundant_array_integrates_a_nested_sdfg_behind_a_map_exit(written: str):
    """gem: a nested SDFG inside a map writes ``tmp``, which is copied into a window of ``out``. Removing
    ``tmp`` must restate the nested connector as ``out``, though the nested SDFG is not a direct writer. The
    connector is the whole ``tmp`` however narrow the written subset is, so it becomes a view of the whole
    ``tmp`` window of ``out``, not of the one element an iteration writes (gem's tail wrote ``out`` twice offset)."""
    N, M = dace.symbol("N"), dace.symbol("M")
    inner = dace.SDFG("redundant_array_nested_behind_map_exit_inner")
    inner.add_array("t", [M], dace.float64)
    inner.add_symbol("i", dace.int64)
    istate = inner.add_state("w", is_start_block=True)
    tasklet = istate.add_tasklet("w", {}, {"o"}, "o = 2.0 * i")
    istate.add_edge(tasklet, "o", istate.add_write("t"), None, dace.Memlet("t[i]"))

    sdfg = dace.SDFG("redundant_array_nested_behind_map_exit")
    sdfg.add_array("out", [N], dace.float64)
    sdfg.add_transient("tmp", [M], dace.float64)
    state = sdfg.add_state("s", is_start_block=True)
    entry, exit_node = state.add_map("m", {"i": "0:M"})
    nsdfg = state.add_nested_sdfg(inner, {}, {"t": None}, symbol_mapping={"i": "i", "M": "M"})
    state.add_nedge(entry, nsdfg, dace.Memlet())
    tmp = state.add_access("tmp")
    state.add_memlet_path(nsdfg, exit_node, tmp, src_conn="t", memlet=dace.Memlet(written))
    state.add_edge(tmp, None, state.add_write("out"), None, dace.Memlet("tmp[0:M] -> [N - M:N]"))
    sdfg.validate()

    assert sdfg.apply_transformations(RedundantArray, validate=False) == 1
    sdfg.validate()
    assert "tmp" not in sdfg.arrays

    out = np.zeros(10)
    sdfg(out=out, N=10, M=4)
    assert np.array_equal(out, np.concatenate([np.zeros(6), 2.0 * np.arange(4)]))


@dace.program
def update_in_place(A: dace.float64[20], B: dace.float64[20]):
    A[1:20] = A[1:20] - B[1:20]


@dace.program
def update_from_the_left(A: dace.float64[20], B: dace.float64[20]):
    A[1:20] = A[0:19] - B[1:20]


@pytest.mark.parametrize("program, in_place", [(update_in_place, True), (update_from_the_left, False)])
def test_a_map_reading_the_element_it_writes_updates_in_place(program, in_place):
    """householder_qr's ``Q[k:M] = Q[k:M] - X``: the map reads each element of ``A`` it writes, so writing ``A``
    directly drops a full temporary and its copy. Read one element to the left, the temporary must stay: each
    iteration would read an element another one overwrites."""
    sdfg = program.to_sdfg(simplify=True)
    assert sdfg.apply_transformations_repeated(RedundantArray) == int(in_place)
    A, B = np.random.default_rng(0).random(20), np.random.default_rng(1).random(20)
    expected = A.copy()
    expected[1:20] = (A[1:20] if in_place else A[0:19]) - B[1:20]
    sdfg(A=A, B=B)
    assert np.allclose(A, expected)


def test_a_map_ordered_before_the_temporary_by_an_empty_memlet_is_not_an_update():
    """ls3df_scf: the only edge into the temporary is an empty ordering memlet out of a map exit. The map writes no
    element of it, so it is no in-place update -- and the check must say so instead of raising."""
    from dace import subsets
    from dace.transformation.dataflow.redundant_array import updates_in_place

    sdfg = dace.SDFG("empty_memlet_producer")
    sdfg.add_array("A", [8], dace.float64)
    sdfg.add_array("B", [8], dace.float64)
    sdfg.add_transient("tmp", [8], dace.float64)
    state = sdfg.add_state()
    read = state.add_read("A")
    entry, exit_node = state.add_map("m", {"i": "0:8"})
    tasklet = state.add_tasklet("t", {"x"}, {"y"}, "y = x")
    state.add_memlet_path(read, entry, tasklet, dst_conn="x", memlet=dace.Memlet("A[i]"))
    state.add_memlet_path(tasklet, exit_node, state.add_write("B"), src_conn="y", memlet=dace.Memlet("B[i]"))
    tmp = state.add_access("tmp")
    state.add_nedge(exit_node, tmp, dace.Memlet())
    whole = subsets.Range.from_string("0:8")
    assert not updates_in_place(state, read, tmp, whole, whole)


# Reproducer: convt3d_relu_gn, whose sum over (N, 1, C, D, H, W) is copied into the (N, C, D, H, W) it reads
def test_a_temporary_of_another_rank_than_its_target_is_no_update_in_place():
    from dace import subsets
    from dace.transformation.dataflow.redundant_array import updates_in_place

    sdfg = dace.SDFG("update_through_a_reshape")
    sdfg.add_array("A", [4, 6], dace.float64)
    sdfg.add_transient("tmp", [4, 1, 6], dace.float64)
    state = sdfg.add_state()
    read, tmp = state.add_read("A"), state.add_access("tmp")
    state.add_mapped_tasklet(
        "twice",
        {"i": "0:4", "j": "0:6"},
        {"x": dace.Memlet("A[i, j]")},
        "y = 2 * x",
        {"y": dace.Memlet("tmp[i, 0, j]")},
        external_edges=True,
        input_nodes={"A": read},
        output_nodes={"tmp": tmp},
    )
    whole = subsets.Range.from_string
    assert not updates_in_place(state, read, tmp, whole("0:4, 0:1, 0:6"), whole("0:4, 0:6"))


def converting_copy_sdfg(second: bool) -> dace.SDFG:
    """``t = float32(a)`` then ``out = t * 3`` (``second``: the copy feeds a tasklet) or ``out = float32(a)`` through a
    float32 transient written by a tasklet (first)."""
    sdfg = dace.SDFG(f"converting_copy_{second}")
    sdfg.add_array("a", [5], dace.float64)
    sdfg.add_array("out", [5], dace.float64)
    sdfg.add_transient("t", [5], dace.float32)
    state = sdfg.add_state()
    if second:
        t = state.add_access("t")
        state.add_nedge(state.add_read("a"), t, dace.Memlet("a[0:5]"))
        state.add_mapped_tasklet(
            "use",
            {"i": "0:5"},
            {"x": dace.Memlet("t[i]")},
            "y = x * 3.0",
            {"y": dace.Memlet("out[i]")},
            input_nodes={"t": t},
            external_edges=True,
        )
    else:
        t = state.add_access("t")
        state.add_mapped_tasklet(
            "make",
            {"i": "0:5"},
            {"x": dace.Memlet("a[i]")},
            "y = x",
            {"y": dace.Memlet("t[i]")},
            output_nodes={"t": t},
            external_edges=True,
        )
        state.add_nedge(t, state.add_write("out"), dace.Memlet("t[0:5]"))
    sdfg.validate()
    return sdfg


@pytest.mark.parametrize("second", [True, False])
def test_a_copy_that_converts_the_element_type_is_kept(second):
    """mixed_precision_ir: folding ``rhs32 = r`` (float64 -> float32) bound a float32 parameter to float64 bytes."""
    sdfg = converting_copy_sdfg(second)
    assert sdfg.apply_transformations_repeated([RedundantArray, RedundantSecondArray]) == 0
    a, out = np.array([1 / 3, 2 / 3, 1.1, 1e-9, 7.7]), np.zeros(5)
    sdfg(a=a, out=out)
    rounded = a.astype(np.float32).astype(np.float64)
    assert np.array_equal(out, rounded * 3.0 if second else rounded)


def test_a_converting_copy_after_an_exact_store_folds():
    """``t = a * 2.5`` (a ``float64`` value into a ``float64`` transient) then ``out = int64(t)``: the store into ``t``
    is exact, so writing the product straight into ``out`` converts exactly as the copy did."""
    sdfg = dace.SDFG("exact_store_then_convert")
    sdfg.add_array("a", [5], dace.float64)
    sdfg.add_array("out", [5], dace.int64)
    sdfg.add_transient("t", [5], dace.float64)
    state = sdfg.add_state()
    t = state.add_access("t")
    state.add_mapped_tasklet(
        "scale",
        {"i": "0:5"},
        {"x": dace.Memlet("a[i]")},
        "y = x * 2.5",
        {"y": dace.Memlet("t[i]")},
        output_nodes={"t": t},
        external_edges=True,
    )
    state.add_nedge(t, state.add_write("out"), dace.Memlet("t[0:5]"))
    assert sdfg.apply_transformations_repeated([RedundantArray, RedundantSecondArray]) == 1
    a, out = np.array([1.1, -2.3, 3.9, 0.0, 7.7]), np.zeros(5, dtype=np.int64)
    sdfg(a=a, out=out)
    assert np.array_equal(out, (a * 2.5).astype(np.int64))


def test_an_ordering_edge_out_of_the_copied_array_moves_to_its_target():
    """``T`` only feeds the copy into ``B``; an ordering edge out of it makes ``later`` wait, so it waits for ``B``."""
    sdfg = dace.SDFG("redundant_behind_ordering")
    sdfg.add_array("B", [4], dace.float64)
    sdfg.add_array("C", [4], dace.float64)
    sdfg.add_transient("T", [4], dace.float64)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("m", {"i": "0:4"})
    tasklet = state.add_tasklet("w", {}, {"o"}, "o = i + 1.0")
    state.add_nedge(entry, tasklet, dace.Memlet())
    tmp = state.add_access("T")
    state.add_memlet_path(tasklet, exit_, tmp, src_conn="o", memlet=dace.Memlet("T[i]"))
    b = state.add_write("B")
    state.add_nedge(tmp, b, dace.Memlet("T[0:4] -> [0:4]"))
    later = state.add_tasklet("later", {}, {"o"}, "o = 7.0")
    state.add_nedge(tmp, later, dace.Memlet())
    state.add_edge(later, "o", state.add_write("C"), None, dace.Memlet("C[0]"))

    assert sdfg.apply_transformations(RedundantArray) == 1
    assert "T" not in sdfg.arrays
    assert state.edges_between(b, later), "later must still wait for the values T carried"

    b_val, c_val = np.zeros(4), np.zeros(4)
    sdfg(B=b_val, C=c_val)
    assert np.array_equal(b_val, np.arange(4.0) + 1) and c_val[0] == 7.0


def test_an_ordering_edge_into_a_slice_folded_as_a_view_orders_its_producer():
    """icon_aes_graupel: ``A[:, :, :] = 1`` then ``A[1, 2, :] = where(M, T, F)`` through a slice transient that an empty
    memlet orders behind the whole write. A library node writes the slice, so it folds into a view of ``A``: the
    library node then writes ``A`` itself and must still run after the whole write, or that write overwrites the
    slice."""
    sdfg = dace.SDFG("slice_view_behind_ordering")
    sdfg.add_array("A", [2, 3, 8], dace.float64)
    sdfg.add_array("T", [8], dace.float64)
    sdfg.add_array("F", [8], dace.float64)
    sdfg.add_array("M", [8], dace.bool_)
    sdfg.add_transient("slice", [8], dace.float64)
    state = sdfg.add_state()
    whole = state.add_access("A")
    state.add_mapped_tasklet(
        "whole",
        {"i": "0:2", "j": "0:3", "k": "0:8"},
        {},
        "y = 1.0",
        {"y": dace.Memlet("A[i, j, k]")},
        output_nodes={"A": whole},
        external_edges=True,
    )
    tmp = state.add_access("slice")
    where = MergeLibraryNode("where")
    for name, conn in (("T", "_mrg_t"), ("F", "_mrg_f"), ("M", "_mrg_mask")):
        state.add_edge(state.add_read(name), None, where, conn, dace.Memlet(f"{name}[0:8]"))
    state.add_edge(where, "_mrg_out", tmp, None, dace.Memlet("slice[0:8]"))
    state.add_nedge(whole, tmp, dace.Memlet())
    out = state.add_write("A")
    state.add_edge(tmp, None, out, None, dace.Memlet("slice[0:8] -> [1, 2, 0:8]"))
    sdfg.validate()

    RedundantArray.apply_to(sdfg, in_array=tmp, out_array=out)
    sdfg.validate()
    assert isinstance(sdfg.arrays["slice"], dace_data.View), "the library node keeps writing the slice, now a view"
    assert nx.has_path(state.nx, whole, where), "the library node writing the slice must follow the whole write"

    a = np.zeros((2, 3, 8))
    t, f, m = np.full(8, 2.0), np.full(8, 3.0), np.arange(8) % 2 == 0
    sdfg(A=a, T=t, F=f, M=m)
    expected = np.ones((2, 3, 8))
    expected[1, 2, :] = np.where(m, t, f)
    assert np.array_equal(a, expected)


def test_a_copy_ordered_behind_a_write_through_a_view_of_its_target_is_kept():
    """``tmp = 1`` and ``A[0:4] = C`` through a view ``V``, then ``A = tmp``, which an empty memlet orders behind the
    view write. The map writing ``tmp`` already runs before the view write (it also produces ``C``): folded into
    ``A`` it would write ``A`` first and the view write would win, ``A[0:4] = 5`` instead of ``1``."""
    sdfg = dace.SDFG("copy_behind_a_view_write_of_its_target")
    sdfg.add_array("A", [8], dace.float64)
    sdfg.add_transient("tmp", [8], dace.float64)
    sdfg.add_transient("C", [8], dace.float64)
    sdfg.add_view("V", [4], dace.float64)
    state = sdfg.add_state()
    tmp = state.add_access("tmp")
    c = state.add_access("C")
    entry, exit_node = state.add_map("both", {"i": "0:8"})
    both = state.add_tasklet("both", {}, {"o", "c"}, "o = 1.0\nc = 5.0")
    state.add_nedge(entry, both, dace.Memlet())
    state.add_memlet_path(both, exit_node, tmp, src_conn="o", memlet=dace.Memlet("tmp[i]"))
    state.add_memlet_path(both, exit_node, c, src_conn="c", memlet=dace.Memlet("C[i]"))
    view_entry, view_exit = state.add_map("through_view", {"j": "0:4"})
    move = state.add_tasklet("move", {"c"}, {"v"}, "v = c")
    view = state.add_access("V")
    state.add_memlet_path(c, view_entry, move, dst_conn="c", memlet=dace.Memlet("C[j]"))
    state.add_memlet_path(move, view_exit, view, src_conn="v", memlet=dace.Memlet("V[j]"))
    state.add_edge(view, "views", state.add_access("A"), None, dace.Memlet("A[0:4]"))
    state.add_nedge(view_exit, tmp, dace.Memlet())
    out = state.add_write("A")
    state.add_edge(tmp, None, out, None, dace.Memlet("tmp[0:8] -> [0:8]"))
    sdfg.validate()

    assert not RedundantArray.can_be_applied_to(sdfg, in_array=tmp, out_array=out)
    sdfg.apply_transformations_repeated(RedundantArray)
    sdfg.validate()
    a = np.zeros(8)
    sdfg(A=a)
    assert np.array_equal(a, np.ones(8))


@pytest.mark.parametrize("transformation, tested", [(RedundantArray, "first"), (RedundantSecondArray, "second")])
def test_a_scalar_a_branch_condition_reads_is_kept(transformation, tested: str):
    """``first`` is copied to ``second`` and one of them decides a later branch: removing it leaves the condition
    with an undeclared name."""
    sdfg = dace.SDFG(f"redundant_{tested}_in_condition")
    sdfg.add_array("source", [1], dace.float64)
    sdfg.add_array("out", [2], dace.float64)
    sdfg.add_scalar("first", dace.float64, transient=True)
    sdfg.add_scalar("second", dace.float64, transient=True)
    load = sdfg.add_state("load", is_start_block=True)
    first, second = load.add_access("first"), load.add_access("second")
    load.add_nedge(load.add_read("source"), first, dace.Memlet("source[0]"))
    load.add_nedge(first, second, dace.Memlet("first[0]"))
    load.add_nedge(second, load.add_write("out"), dace.Memlet("second[0] -> [0]"))
    guard = ConditionalBlock("guard")
    sdfg.add_node(guard)
    sdfg.add_edge(load, guard, dace.InterstateEdge())
    branch = ControlFlowRegion("then", sdfg=sdfg)
    guard.add_branch(CodeBlock(f"{tested} > 0"), branch)
    store = branch.add_state("store", is_start_block=True)
    tasklet = store.add_tasklet("one", {}, {"__out"}, "__out = 1.0")
    store.add_edge(tasklet, "__out", store.add_write("out"), None, dace.Memlet("out[1]"))

    sdfg.apply_transformations_repeated(transformation)

    assert tested in sdfg.arrays
    out = np.zeros(2)
    sdfg(source=np.array([3.0]), out=out)
    np.testing.assert_array_equal(out, [3.0, 1.0])


if __name__ == "__main__":
    test_reshaping_with_redundant_arrays()
    test_a_converting_copy_after_an_exact_store_folds()
    test_ordering_edge_is_not_a_redundant_copy()
    test_redundant_scalar_copy_is_removed([1])
    test_redundant_scalar_copy_is_removed([1, 1])
    test_in_failure_partial_copy()
    test_in_failure_extra_consumer()
    test_in()
    test_out()
    test_out_success()
    test_out_failure_subset_mismatch()
    test_out_failure_no_overlap()
    test_out_failure_partial_overlap()
    test_view_array_array()
    test_array_array_view()
    test_reverse_copy()
    test_self_copy_through_transient()
    test_reverse_copy_nested_symbolic()
    test_conv2d()
    test_padded_conv2d()
    test_redundant_second_copy_isolated()
    test_invalid_redundant_array_strided("C")
    test_invalid_redundant_array_strided("F")
    test_reshaping_not_zero_started_input(True)
    test_reshaping_not_zero_started_input(False)
    test_redundant_second_array_across_map_exit()
    test_redundant_array_integrates_a_nested_sdfg_behind_a_map_exit("tmp[0:M]")
    test_redundant_array_integrates_a_nested_sdfg_behind_a_map_exit("tmp[i]")
    test_a_map_reading_the_element_it_writes_updates_in_place(update_in_place, True)
    test_a_map_reading_the_element_it_writes_updates_in_place(update_from_the_left, False)
    test_a_temporary_of_another_rank_than_its_target_is_no_update_in_place()
    test_a_copy_that_converts_the_element_type_is_kept(True)
    test_a_copy_that_converts_the_element_type_is_kept(False)
    test_an_ordering_edge_out_of_the_copied_array_moves_to_its_target()
    test_an_ordering_edge_into_a_slice_folded_as_a_view_orders_its_producer()
    test_a_copy_ordered_behind_a_write_through_a_view_of_its_target_is_kept()
    test_a_scalar_a_branch_condition_reads_is_kept(RedundantArray, "first")
    test_a_scalar_a_branch_condition_reads_is_kept(RedundantSecondArray, "second")
