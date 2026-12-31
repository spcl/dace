# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""SplitBlockingComm: a blocking send, receive or collective becomes its nonblocking start and a wait."""

import pytest

import dace
from dace.libraries.comm import nodes as comm_nodes
from dace.sdfg import nodes
from dace.transformation.passes.split_blocking_comm import SplitBlockingComm


def send_sdfg(name: str):
    sdfg = dace.SDFG(name)
    sdfg.add_array("x", [8], dace.float64)
    sdfg.add_array("dest", [1], dace.int32)
    sdfg.add_array("tag", [1], dace.int32)
    state = sdfg.add_state("dataflow", is_start_block=True)
    send = comm_nodes.Send("send")
    state.add_edge(state.add_read("x"), None, send, "_buffer", dace.Memlet("x[0:8]"))
    state.add_edge(state.add_read("dest"), None, send, "_dest", dace.Memlet("dest[0]"))
    state.add_edge(state.add_read("tag"), None, send, "_tag", dace.Memlet("tag[0]"))
    return sdfg, state, send


def allreduce_sdfg(name: str, op: str):
    sdfg = dace.SDFG(name)
    sdfg.add_array("inbuf", [8], dace.float64)
    sdfg.add_array("outbuf", [8], dace.float64)
    state = sdfg.add_state("dataflow", is_start_block=True)
    reduce = comm_nodes.Allreduce("allreduce", op=op)
    state.add_edge(state.add_read("inbuf"), None, reduce, "_inbuffer", dace.Memlet("inbuf[0:8]"))
    state.add_edge(reduce, "_outbuffer", state.add_write("outbuf"), None, dace.Memlet("outbuf[0:8]"))
    return sdfg, state, reduce


def waits_in(sdfg: dace.SDFG) -> list[nodes.Node]:
    return [pair[0] for pair in sdfg.all_nodes_recursive() if isinstance(pair[0], comm_nodes.Wait)]


def test_a_send_becomes_an_isend_and_a_wait_in_the_next_state():
    sdfg, state, send = send_sdfg("split_send")
    start = SplitBlockingComm(state, send).apply_pass(sdfg, {})
    sdfg.validate()
    assert isinstance(start, comm_nodes.Isend) and send not in state.nodes() and start in state.nodes()
    assert len(waits_in(sdfg)) == 1
    request = [e.dst.data for e in state.out_edges(start) if e.src_conn == "_request"][0]
    assert sdfg.arrays[request].transient


def test_a_collective_becomes_nonblocking_in_place():
    sdfg, state, reduce = allreduce_sdfg("split_allreduce", "MPI_SUM")
    start = SplitBlockingComm(state, reduce).apply_pass(sdfg, {})
    sdfg.validate()
    assert start is reduce and reduce.nonblocking and len(waits_in(sdfg)) == 1


def test_an_averaging_collective_is_refused():
    sdfg, state, reduce = allreduce_sdfg("split_average", "avg")
    with pytest.raises(ValueError, match="averages"):
        SplitBlockingComm(state, reduce).apply_pass(sdfg, {})
    assert not reduce.nonblocking and not waits_in(sdfg)


def test_a_node_that_does_not_communicate_is_refused():
    sdfg = dace.SDFG("split_tasklet")
    state = sdfg.add_state(is_start_block=True)
    tasklet = state.add_tasklet("t", {}, {}, "pass")
    split = SplitBlockingComm(state, tasklet)
    assert "no blocking communication node" in split.refusal()
    with pytest.raises(ValueError, match="no blocking communication node"):
        split.apply_pass(sdfg, {})


if __name__ == "__main__":
    test_a_send_becomes_an_isend_and_a_wait_in_the_next_state()
    test_a_collective_becomes_nonblocking_in_place()
    test_an_averaging_collective_is_refused()
    test_a_node_that_does_not_communicate_is_refused()
