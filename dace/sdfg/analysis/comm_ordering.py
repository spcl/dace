# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""What a token-ordering pass would do: find the communication nodes of a state and the
pairs that need an explicit order edge.

Two communication nodes with disjoint buffers have no SDFG dependency, so nothing obliges
a transformation or scheduler to keep their issue order. This module only *analyses*:
:func:`communication_sequence` returns the nodes in the state's topological order,
:func:`token_chain` returns the consecutive pairs that are not already ordered by a path,
and :func:`needs_token` is the conservative predicate the pass uses. Adding the token
edges (and the ``__dace_comm_token`` transient) is the pass's job; see
``doc/design/mpi_token_ordering.md``.
"""

from collections import deque

from dace import nodes
from dace.sdfg.state import SDFGState
from dace.sdfg.utils import dfs_topological_sort

__all__ = [
    "communication_sequence",
    "has_path",
    "is_communication",
    "needs_token",
    "token_chain",
]

#: Class-name tokens that identify a communication or its completion.
COMMUNICATION_TOKENS = (
    "alltoall",
    "allgather",
    "allreduce",
    "reduce",
    "bcast",
    "barrier",
    "isend",
    "irecv",
    "send",
    "recv",
    "wait",
)


def is_communication(node: nodes.Node) -> bool:
    """Whether ``node`` is a communication or a wait (matched by class name, branch-agnostic)."""
    lowered = type(node).__name__.lower()
    return any(token in lowered for token in COMMUNICATION_TOKENS)


def communication_sequence(state: SDFGState) -> list[nodes.Node]:
    """The communication nodes of ``state`` in topological order.

    The topological order is the code generation order: a node without dependencies keeps
    its graph position, which is exactly what the token chain has to make explicit.
    """
    return [node for node in dfs_topological_sort(state) if is_communication(node)]


def has_path(state: SDFGState, source: nodes.Node, target: nodes.Node) -> bool:
    """Whether ``target`` is reachable from ``source`` through ``state``'s edges."""
    seen = {source}
    queue = deque([source])
    while queue:
        current = queue.popleft()
        for edge in state.out_edges(current):
            if edge.dst is target:
                return True
            if edge.dst not in seen:
                seen.add(edge.dst)
                queue.append(edge.dst)
    return False


def needs_token(state: SDFGState, previous: nodes.Node, current: nodes.Node) -> bool:
    """Whether the pair needs an explicit order edge.

    Conservative: every consecutive pair needs one unless a path from ``previous`` to
    ``current`` already exists (the graph already orders them). A pass can refine this to
    skip operations that provably target different communicators and disjoint buffers.
    """
    return not has_path(state, previous, current)


def token_chain(state: SDFGState) -> list[tuple[nodes.Node, nodes.Node]]:
    """Consecutive communication pairs a token pass would connect, in program order."""
    sequence = communication_sequence(state)
    return [
        (previous, current)
        for previous, current in zip(sequence, sequence[1:])
        if needs_token(state, previous, current)
    ]
