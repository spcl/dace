# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""How a communication node may move: its class decides which rules a reordering must keep."""

import enum

from dace.libraries.comm import nodes as comm_nodes
from dace.libraries.comm.nodes import node as comm_node
from dace.sdfg import nodes


class CommClass(enum.Enum):
    """How a communication node may move."""

    QUERY = "query"  # reads the communicator, sends nothing
    START = "start"  # starts an operation and writes a request
    WAIT = "wait"  # completes the operations whose requests it reads
    BLOCKING = "blocking"  # starts and completes in one call
    FIXED = "fixed"  # changes the communicator, synchronizes every rank, or holds state of the MPI runtime


QUERIES = (comm_nodes.CommRank, comm_nodes.CommSize, comm_nodes.CommF2c)
WAITS = (comm_nodes.Wait, comm_nodes.Waitall)
FIXED_NODES = (
    comm_nodes.Barrier,
    comm_nodes.Abort,
    comm_nodes.CommSplit,
    comm_nodes.CommFree,
    comm_nodes.Dummy,
)
POINT_TO_POINT_STARTS = (comm_nodes.Isend, comm_nodes.Irecv)
#: The classes that start communication: they keep their order.
STARTING = frozenset({CommClass.START, CommClass.BLOCKING})


def comm_class(node: nodes.Node) -> CommClass | None:
    """The class of ``node``; ``None`` when it is no communication node."""
    if not isinstance(node, comm_node.CommNode):
        return None
    if isinstance(node, QUERIES):
        return CommClass.QUERY
    if isinstance(node, WAITS):
        return CommClass.WAIT
    if isinstance(node, FIXED_NODES):
        return CommClass.FIXED
    if isinstance(node, POINT_TO_POINT_STARTS) or (
        isinstance(node, comm_node.NonblockingCommNode) and node.nonblocking
    ):
        return CommClass.START
    return CommClass.BLOCKING
