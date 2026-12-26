# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Split a blocking communication node into its nonblocking start and a wait in the state right after it."""

import copy
from typing import Any

from dace import SDFG, Memlet, SDFGState, dtypes
from dace.libraries.comm import classes
from dace.libraries.comm import nodes as comm_nodes
from dace.libraries.comm import utils as comm_utils
from dace.libraries.comm.nodes import node as comm_node
from dace.sdfg import nodes
from dace.transformation import pass_pipeline as ppl

#: The buffer connectors of a collective.
BUFFERS = ("_inbuffer", "_outbuffer")


def started(state: SDFGState, node: nodes.Node) -> nodes.LibraryNode:
    """The node that starts what ``node`` does: ``node`` itself made nonblocking, or an ``Isend`` (``Irecv``) wired as the
    ``Send`` (``Recv``) was, in its place. A node that already writes a ``_request`` is returned as it is."""
    if "_request" in node.out_connectors:
        assert isinstance(node, nodes.LibraryNode), "only a started node holds a request"
        return node
    if isinstance(node, comm_node.NonblockingCommNode):
        node.nonblocking = True
        node.add_out_connector("_request")
        return node
    assert isinstance(node, (comm_nodes.Send, comm_nodes.Recv)), "SplitBlockingComm.refusal lets only these through"
    start: nodes.LibraryNode = (comm_nodes.Isend if isinstance(node, comm_nodes.Send) else comm_nodes.Irecv)(node.label)
    start.implementation = node.implementation
    state.add_node(start)
    for edge in state.in_edges(node):
        state.add_edge(edge.src, edge.src_conn, start, edge.dst_conn, copy.deepcopy(edge.data))
    for edge in state.out_edges(node):
        state.add_edge(start, edge.src_conn, edge.dst, edge.dst_conn, copy.deepcopy(edge.data))
    state.remove_node(node)
    return start


class SplitBlockingComm(ppl.Pass):
    """``Send`` becomes ``Isend``, ``Recv`` ``Irecv``, a collective its nonblocking form. Each writes a fresh request
    that a ``Wait`` in a new state right after reads, so nothing runs between the two and the program is the same
    until a motion separates them. The pass returns the start node.

    :param state: The state that holds the node.
    :param node: The blocking communication node.
    """

    CATEGORY: str = "Restructuring"

    def __init__(self, state: SDFGState, node: nodes.Node) -> None:
        super().__init__()
        self.state = state
        self.node = node

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def refusal(self) -> str | None:
        """Why the node has no start-and-wait form here, or ``None``; nothing changes."""
        state, node = self.state, self.node
        label = node.label
        if classes.comm_class(node) is not classes.CommClass.BLOCKING:
            return f"{label} is no blocking communication node."
        if state.entry_node(node) is not None:
            return f"{label} is inside a map; a communication node stays out of maps."
        if isinstance(node, (comm_nodes.Send, comm_nodes.Recv)):
            return None
        if not isinstance(node, comm_node.NonblockingCommNode):
            return f"{label} ({type(node).__name__}) has no nonblocking form to split into."
        if isinstance(node, (comm_nodes.Allreduce, comm_nodes.ReduceScatter)) and comm_utils.is_average(node.op):
            return f"{label} averages, which MPI cannot start without blocking: reduce the sum and divide after."
        buffers = [e for e in state.all_edges(node) if (e.dst_conn if e.dst is node else e.src_conn) in BUFFERS]
        if any(not comm_node.in_place(state.sdfg, state, e, node) for e in buffers):
            return f"{label} has a strided buffer; a started collective needs contiguous ones."
        return None

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> nodes.LibraryNode:
        """:raises ValueError: The node has no start-and-wait form here (:meth:`refusal`)."""
        why = self.refusal()
        if why is not None:
            raise ValueError(f"SplitBlockingComm: {why}")
        state = self.state
        request = state.sdfg.add_array(
            "split_request", [1], dtypes.opaque("MPI_Request"), transient=True, find_new_name=True
        )[0]
        start = started(state, self.node)
        state.add_edge(start, "_request", state.add_write(request), None, Memlet(f"{request}[0]"))
        waits = state.parent_graph.add_state_after(state, f"{start.label}_wait")
        wait = comm_nodes.Wait(f"{start.label}_wait")
        for status in ("_stat_tag", "_stat_source"):  # the receive's status: optional, and nothing reads it
            wait.remove_out_connector(status)
        waits.add_edge(waits.add_read(request), None, wait, "_request", Memlet(f"{request}[0]"))
        return start
