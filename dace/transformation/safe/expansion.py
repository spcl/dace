# Copyright 2019-2027 ETH Zurich and the DaCe authors. All rights reserved.
"""
The dataflow contract of library node expansions.

An expansion puts an implementation in the place of a library node. What the implementation computes is its own
business: it is as correct as it was written, and nothing here looks into the nested SDFG or tasklet that it
creates. What can be checked is that the expansion leaves the program around the node as it was:

* Every node that was in the state is still there, with the same connectors, and the edges between these nodes are
  the same edges with the same memlets. An access node that was only connected to the library node may go, with
  its edge: the implementation does not use it.
* The nodes that the expansion adds are only connected to nodes that the library node was connected to, through
  the same connector of that node and with a memlet of the same container. An input or output that the
  implementation does not use may be left out.
* Two access nodes of one container that were ordered by a path through the library node are still ordered: the
  order of a write and another use of the same data is what the state computes (the contract that
  :func:`~dace.transformation.safe.states.merge_states` keeps when it moves computations).
* Nothing else of the SDFG changes: the descriptors, symbols and constants that were there, its global, init and
  exit code, and its other blocks and the edges between them. Containers, symbols and constants may be added. Code
  that the implementation needs belongs on the tasklet or nested SDFG that it creates.

The side effects of what an expansion creates are not judged.
"""

import contextlib
import contextvars
from collections.abc import Iterator
from typing import Any

import networkx

from dace import SDFG, SDFGState, serialize
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, ControlFlowBlock, ControlFlowRegion
from dace.transformation.refusal import Refusal

#: The list that receives the violations of the contract, while expansions are checked.
violations: contextvars.ContextVar[list[tuple[str, Refusal]] | None] = contextvars.ContextVar(
    "expansion_contract_violations", default=None
)


#: Whether a violation raises an error.
violations_are_errors: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "expansion_contract_violations_are_errors", default=False
)


class ExpansionContractError(Exception):
    """Raised for an expansion that changes the program around its library node, in strict checking."""


@contextlib.contextmanager
def checking_expansions(strict: bool = False) -> Iterator[list[tuple[str, Refusal]]]:
    """
    Checks every library node expansion inside the ``with`` block against the dataflow contract of this module.

    :param strict: If True, an expansion that breaks the contract raises :class:`ExpansionContractError`.
    :return: A list that receives the name of each expansion that broke the contract, with the reason.
    """
    found: list[tuple[str, Refusal]] = []
    token = violations.set(found)
    strict_token = violations_are_errors.set(strict)
    try:
        yield found
    finally:
        violations_are_errors.reset(strict_token)
        violations.reset(token)


def edge_record(state: SDFGState, edge: Any) -> tuple[int, str | None, int, str | None, int, str]:
    """Describes an edge of a state by its ends, its connectors and its memlet."""
    return (id(edge.src), edge.src_conn, id(edge.dst), edge.dst_conn, id(edge.data), str(edge.data))


def block_record(block: ControlFlowBlock, expanded: SDFGState) -> Any:
    """
    Describes a control flow block by what it contains, without looking into nested SDFGs.

    :param block: The block.
    :param expanded: The state of the library node, wherever it is inside of the block: its contents are left out.
    :return: A value that is equal for a block that did not change.
    """
    if block is expanded:
        return (id(block), [], [])
    if isinstance(block, SDFGState):
        return (
            id(block),
            [id(node) for node in block.nodes()],
            [edge_record(block, edge) for edge in block.edges()],
        )
    if isinstance(block, ConditionalBlock):
        return (
            id(block),
            [
                (None if condition is None else condition.as_string, block_record(branch, expanded))
                for condition, branch in block.branches
            ],
            [],
        )
    if isinstance(block, ControlFlowRegion):
        contained = [block_record(inner, expanded) for inner in block.nodes()]
        between = [
            (id(edge.src), id(edge.dst), id(edge.data), edge.data.condition.as_string, str(edge.data.assignments))
            for edge in block.edges()
        ]
        return (id(block), contained, between)
    return (id(block), [], [])


class Snapshot:
    """What an expansion must leave as it is: the program around a library node, before the node is expanded."""

    def __init__(self, sdfg: SDFG, state: SDFGState, node: nodes.LibraryNode) -> None:
        """
        Records the program around a library node.

        :param sdfg: The SDFG that contains the state.
        :param state: The state that contains the library node.
        :param node: The library node that is about to be expanded.
        """
        self.sdfg = sdfg
        self.state = state
        self.label = node.label
        self.kept = {id(other): other for other in state.nodes() if other is not node}
        self.connectors = {
            key: (dict(other.in_connectors), dict(other.out_connectors)) for key, other in self.kept.items()
        }
        self.inner_edges = {
            edge_record(state, edge) for edge in state.edges() if edge.src is not node and edge.dst is not node
        }
        # Edges at the library node: the other end, its connector, the direction and the container of the memlet
        self.boundary = set()
        self.only_at_node = set()
        for edge in state.all_edges(node):
            reads = edge.dst is node
            other = edge.src if reads else edge.dst
            self.boundary.add((id(other), edge.src_conn if reads else edge.dst_conn, reads, edge.data.data))
            if isinstance(other, nodes.AccessNode) and state.degree(other) == 1:
                self.only_at_node.add(id(other))
        access_nodes = [other for other in self.kept.values() if isinstance(other, nodes.AccessNode)]
        self.ordered = {
            (id(first), id(second))
            for first in access_nodes
            for second in access_nodes
            if first is not second
            and first.data.split(".")[0] == second.data.split(".")[0]
            and networkx.has_path(state.nx, first, second)
        }
        self.descriptors = {name: (id(desc), serialize.dumps(desc.to_json())) for name, desc in sdfg.arrays.items()}
        self.symbols = dict(sdfg.symbols)
        self.constants = {name: id(value) for name, value in sdfg.constants_prop.items()}
        self.code = (str(sdfg.global_code), str(sdfg.init_code), str(sdfg.exit_code))
        self.blocks = block_record(sdfg, state)

    def refusal(self) -> Refusal | None:
        """
        Compares the program with what was recorded.

        :return: None if the expansion kept the contract, else the first reason for which it did not.
        """
        sdfg, state = self.sdfg, self.state
        present = {id(node): node for node in state.nodes()}
        for key, node in self.kept.items():
            if key not in present:
                if key in self.only_at_node:
                    continue
                return Refusal("A node of the state around the library node was removed", node)
            if (dict(node.in_connectors), dict(node.out_connectors)) != self.connectors[key]:
                return Refusal("The connectors of a node around the library node were changed", node)
        added = {key for key in present if key not in self.kept}
        inner_edges = set()
        for edge in state.edges():
            source_added, destination_added = id(edge.src) in added, id(edge.dst) in added
            if not source_added and not destination_added:
                record = edge_record(state, edge)
                if record not in self.inner_edges:
                    return Refusal("An edge between nodes around the library node was added or changed", edge)
                inner_edges.add(record)
            elif source_added != destination_added:
                reads = destination_added
                other = edge.src if reads else edge.dst
                record = (id(other), edge.src_conn if reads else edge.dst_conn, reads, edge.data.data)
                if record not in self.boundary:
                    return Refusal("The expansion uses a node in a way in which the library node did not", edge)
        for record in self.inner_edges - inner_edges:
            if record[0] in present and record[2] in present:
                return Refusal("An edge between nodes around the library node was removed or changed", record[5])
        for first, second in sorted(self.ordered):
            if first in present and second in present:
                if not networkx.has_path(state.nx, present[first], present[second]):
                    return Refusal(
                        "Two uses of a container were ordered through the library node and no longer are",
                        present[first],
                        present[second],
                    )

        for name, (identity, text) in self.descriptors.items():
            if name not in sdfg.arrays or id(sdfg.arrays[name]) != identity:
                return Refusal("A container of the SDFG was removed or replaced", name)
            if serialize.dumps(sdfg.arrays[name].to_json()) != text:
                return Refusal("The descriptor of a container of the SDFG was changed", name)
        for name, dtype in self.symbols.items():
            if name not in sdfg.symbols or sdfg.symbols[name] != dtype:
                return Refusal("A symbol of the SDFG was removed or changed", name)
        for name, identity in self.constants.items():
            if name not in sdfg.constants_prop or id(sdfg.constants_prop[name]) != identity:
                return Refusal("A constant of the SDFG was removed or changed", name)
        if (str(sdfg.global_code), str(sdfg.init_code), str(sdfg.exit_code)) != self.code:
            return Refusal("The global, init or exit code of the SDFG was changed")
        if block_record(sdfg, state) != self.blocks:
            return Refusal("Another block of the SDFG, or an edge between its blocks, was changed")
        return None


def begin(sdfg: SDFG, state: SDFGState, node: nodes.LibraryNode) -> Snapshot | None:
    """
    Records the program around a library node, if expansions are being checked.

    :param sdfg: The SDFG that contains the state.
    :param state: The state that contains the library node.
    :param node: The library node that is about to be expanded.
    :return: The record to hand to :func:`finish`, or None if nothing is checked.
    """
    if violations.get() is None:
        return None
    return Snapshot(sdfg, state, node)


def finish(name: str, snapshot: Snapshot | None) -> None:
    """
    Checks an expansion that has been applied against the record that was made before it.

    :param name: The name of the expansion.
    :param snapshot: The record of :func:`begin`.
    :raises ExpansionContractError: In strict checking, if the expansion broke the contract.
    """
    found = violations.get()
    if snapshot is None or found is None:
        return
    refusal = snapshot.refusal()
    if refusal is None:
        return
    refusal = Refusal(refusal.reason, snapshot.label, *refusal.elements).described()
    found.append((name, refusal))
    if violations_are_errors.get():
        raise ExpansionContractError(f"{name}: {refusal}")
