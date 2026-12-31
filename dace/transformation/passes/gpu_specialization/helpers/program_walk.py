# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The control-flow walk that decides where to place waits.

Problem: a wait is needed where code touches data that earlier work may not have finished. Loops, branches and jumps
decide which work is "earlier".

Idea: :class:`ProgramWalk` visits the code in execution order and keeps the *pending* work. At each block, the
subclass says whether the accesses of the block conflict with the pending work. A conflict places a wait, and a wait
clears pending work. A loop repeats until the pending work stops growing::

    for k in range(K):
        x = A[0]        # conflicts with the write of the previous iteration: wait here
        A[0] = work(x)  # pending after this line

:class:`InsertHostWaits` and :class:`InsertKernelBarriers` use this walk.
"""

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from ordered_set import OrderedSet

from dace import SDFG, Memlet, SDFGState, data
from dace.libraries.standard.nodes.sync import SyncScope
from dace.sdfg import InterstateEdge, nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import (
    AbstractControlFlowRegion,
    BreakBlock,
    ConditionalBlock,
    ContinueBlock,
    ControlFlowBlock,
    LoopRegion,
    ReturnBlock,
)
from dace.transformation.passes.gpu_shared_memory import is_dynamic_shared_memory_buffer
from dace.transformation.passes.memlet_access_policies.helpers import enclosing_loops

#: A container as (owning SDFG, name). ``UNKNOWN`` may be any container.
Container = tuple[SDFG, str] | None
UNKNOWN: Container = None
Pending = OrderedSet


@dataclass
class RegionWaits:
    """The waits of a region: before the start block, on edges, and after blocks."""

    at_start: SyncScope | None = None
    edges: dict[Any, SyncScope] = field(default_factory=dict)
    after: dict[ControlFlowBlock, SyncScope] = field(default_factory=dict)


class Containers:
    """Resolves a name to its container, through views and nested SDFG connectors."""

    def __init__(self):
        self.known: dict[tuple[SDFG, SDFGState | None, str], Container] = {}

    def __call__(self, sdfg: SDFG, name: str, state: SDFGState | None = None) -> Container:
        key = (sdfg, state, name)
        if key not in self.known:
            self.known[key] = self.find(sdfg, name.split(".")[0], state)
        return self.known[key]

    def find(self, sdfg: SDFG, name: str, state: SDFGState | None) -> Container:
        desc = sdfg.arrays[name]
        if isinstance(desc, data.Reference):
            return UNKNOWN
        if isinstance(desc, data.View):
            views = [node for node in state.data_nodes() if node.data == name] if state is not None else []
            viewed = OrderedSet(sdutil.get_view_node(state, view) for view in views)
            names = OrderedSet(node.data for node in viewed if node is not None)
            if len(names) != 1 or None in viewed:
                return UNKNOWN
            if is_dynamic_shared_memory_buffer(sdfg.arrays[names[0]]):
                return (sdfg, name)  # Each view of the dynamic shared memory buffer is separate memory
            return self(sdfg, names[0], state)
        if desc.transient or sdfg.parent_nsdfg_node is None:
            return (sdfg, name)
        call = sdfg.parent_nsdfg_node
        outer = [e.data.data for e in sdfg.parent.edges_by_connector(call, name)]
        return self(sdfg.parent_sdfg, outer[0], sdfg.parent) if outer else UNKNOWN


class ProgramWalk(ABC):
    """The walk over regions, loops, branches and jumps. A subclass picks its type of accesses, joined with ``|``."""

    def __init__(self):
        self.container = Containers()
        self.region_waits: dict[AbstractControlFlowRegion, RegionWaits] = {}
        #: The pending work at each break, continue and return, by jump type and target
        self.at_jumps: dict[tuple[type, AbstractControlFlowRegion], Pending] = {}

    @abstractmethod
    def reads_of(self, names: Iterable[str], sdfg: SDFG) -> Any:
        """The accesses of an expression in ``sdfg`` that uses ``names``."""

    @abstractmethod
    def needs(self, block: ControlFlowBlock) -> Any:
        """The accesses to check against pending work before ``block`` starts."""

    @abstractmethod
    def conflict(self, accesses: Any, pending: Pending) -> SyncScope | None:
        """Returns the wait that ``accesses`` need after ``pending``, or ``None``."""

    @abstractmethod
    def walk_scope(self, state: SDFGState, scope: nodes.EntryNode | None, pending: Pending) -> Pending:
        """Walks the direct nodes of ``scope`` once and returns the pending work after them."""

    def after_return(self, sdfg: SDFG) -> Any:
        """The accesses that may follow the return of ``sdfg``."""
        return self.reads_of((), sdfg)

    def after_wait(self, pending: Pending, scope: SyncScope | None) -> Pending:
        return pending if scope is None else OrderedSet()

    def remains(self, accesses: Any) -> Pending:
        """The work that the ``accesses`` of a condition or transition leave pending."""
        return OrderedSet()

    def control_code(self, block: ControlFlowBlock) -> Any:
        """The reads of the conditions of ``block``, and of the init and update of a loop."""
        return self.reads_of(control_names(block), block.sdfg)

    def repeat(self, body: Callable[[Pending], Pending], pending: Pending) -> Pending:
        """The pending work after any number of iterations of ``body``."""
        while True:
            after = pending | body(pending)
            if after == pending:
                return pending
            pending = after

    def walk_sdfg(self, sdfg: SDFG, pending: Pending) -> Pending:
        return self.walk_region(sdfg, pending) | self.at_jumps.pop((ReturnBlock, sdfg), OrderedSet())

    def walk_block(self, block: ControlFlowBlock, pending: Pending) -> Pending:
        """Returns the pending work after ``block``."""
        if isinstance(block, (BreakBlock, ContinueBlock, ReturnBlock)):
            target = block.sdfg if isinstance(block, ReturnBlock) else enclosing_loops(block)[0]
            jump = (type(block), target)
            self.at_jumps[jump] = self.at_jumps.get(jump, OrderedSet()) | pending
            return OrderedSet()
        if isinstance(block, SDFGState):
            return self.walk_scope(block, None, pending)
        if isinstance(block, ConditionalBlock):
            after = OrderedSet() if any(condition is None for condition, _ in block.branches) else pending
            for _, branch in block.branches:
                after = after | self.walk_region(branch, pending)
            return after
        if isinstance(block, LoopRegion):
            evaluated = self.remains(self.control_code(block))

            def iteration(entering: Pending) -> Pending:
                after = self.walk_region(block, entering) | self.at_jumps.get((ContinueBlock, block), OrderedSet())
                return after | evaluated

            return self.repeat(iteration, pending) | self.at_jumps.pop((BreakBlock, block), OrderedSet())
        return self.walk_region(block, pending)

    def walk_region(self, region: AbstractControlFlowRegion, pending: Pending) -> Pending:
        """Walks the blocks of ``region`` in order and returns the pending work at the end."""
        if region.number_of_nodes() == 0:
            return pending
        blocks = OrderedSet(sdutil.dfs_topological_sort(region, sources=[region.start_block])) | region.nodes()
        at_end = self.reads_of((), region.sdfg)
        if isinstance(region, SDFG):
            at_end = self.after_return(region)
        elif isinstance(region, LoopRegion):
            at_end = self.control_code(region)

        on_edge: dict[Any, Pending] = {}
        while True:
            known = dict(on_edge)
            waits = self.region_waits[region] = RegionWaits()
            result = OrderedSet()
            for block in blocks:
                needs = self.needs(block)
                entering = self.remains(self.control_code(block))
                if block is region.start_block:
                    waits.at_start = self.conflict(needs, pending)
                    entering = entering | self.after_wait(pending, waits.at_start)
                for edge in region.in_edges(block):
                    arriving = on_edge.get(edge, OrderedSet())
                    scope = self.conflict(needs, arriving)
                    if scope is not None:
                        waits.edges[edge] = scope
                    entering = entering | self.after_wait(arriving, scope)

                after = self.walk_block(block, entering)
                evaluated = self.reads_of((), region.sdfg)
                for edge in region.out_edges(block):
                    evaluated = evaluated | self.reads_of(edge.data.read_symbols(), region.sdfg)
                scope = self.conflict(evaluated if region.out_degree(block) > 0 else at_end, after)
                if scope is not None:
                    waits.after[block] = scope
                after = self.after_wait(after, scope) | self.remains(evaluated)

                for edge in region.out_edges(block):
                    on_edge[edge] = on_edge.get(edge, OrderedSet()) | after
                if region.out_degree(block) == 0:
                    result = result | after
            # A cycle without a loop region can add work on an already visited edge. Walk again.
            if on_edge == known or not region.has_cycles():
                break
        return result


def control_names(block: ControlFlowBlock) -> OrderedSet:
    """The names in the conditions of ``block``, and in the init and update of a loop."""
    return OrderedSet(str(s) for code in block.get_meta_codeblocks() for s in code.get_free_symbols())


def access_node_edges(
    state: SDFGState, node: nodes.AccessNode
) -> Iterable[tuple[MultiConnectorEdge[Memlet], nodes.AccessNode, nodes.AccessNode]]:
    """The copies between access nodes at ``node``, each as (edge, source, target)."""
    for edge in state.all_edges(node):
        path = state.memlet_path(edge)
        source, target = path[0].src, path[-1].dst
        if edge.data.is_empty() or not (isinstance(source, nodes.AccessNode) and isinstance(target, nodes.AccessNode)):
            continue
        views = [end for end in (source, target) if isinstance(end.desc(state), data.View)]
        if path[-1].dst_conn != "set" and not any(sdutil.get_view_edge(state, view) in path for view in views):
            yield edge, source, target


def children(state: SDFGState, scope: nodes.EntryNode | None) -> list[nodes.Node]:
    return [node for node in state.scope_children()[scope] if not isinstance(node, nodes.ExitNode)]


def ordered_children(state: SDFGState, scope: nodes.EntryNode | None) -> list[nodes.Node]:
    """:func:`children` in topological order."""
    inside = OrderedSet(children(state, scope))
    return [node for node in sdutil.dfs_topological_sort(state) if node in inside]


def last_node(state: SDFGState, node: nodes.Node) -> nodes.Node:
    """The exit node of a scope entry, else ``node``."""
    return state.exit_node(node) if isinstance(node, nodes.EntryNode) else node


def add_region_waits(
    region: AbstractControlFlowRegion, waits: RegionWaits, add_wait: Callable[[SDFGState, SyncScope], Any]
) -> int:
    """Adds a wait state for each entry of ``waits`` and returns the number of states."""
    for edge, scope in waits.edges.items():
        state = region.add_state(f"__gpu_sync_before_{edge.dst.label}")
        add_wait(state, scope)
        region.remove_edge(edge)
        region.add_edge(edge.src, state, edge.data)
        region.add_edge(state, edge.dst, InterstateEdge())
    for block, scope in waits.after.items():
        add_wait(region.add_state_after(block, f"__gpu_sync_after_{block.label}"), scope)
    if waits.at_start is not None:
        start = region.start_block
        state = region.add_state(f"__gpu_sync_before_{start.label}", is_start_block=True)
        add_wait(state, waits.at_start)
        region.add_edge(state, start, InterstateEdge())
    return len(waits.edges) + len(waits.after) + (waits.at_start is not None)
