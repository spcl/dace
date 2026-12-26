# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Move a library call, or a host ``Sync``, out of its state into a state of its own before or after another block of
the same or an enclosing region, or into an existing state there.

The node must be the whole of its effect through its memlets. It moves only where no block it crosses touches what it
reads and writes, and a loop it leaves must run it once with the effect of every iteration.
"""

import copy
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from ordered_set import OrderedSet

from dace import SDFG, InterstateEdge, Memlet, SDFGState, data, dtypes
from dace.libraries.comm import classes
from dace.libraries.standard.nodes import external_call, sync
from dace.sdfg import nodes
from dace.sdfg import state as sdstate
from dace.sdfg import utils as sdutil
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.gpu_specialization.helpers.gpu_helpers import is_gpu_relevant_node
from dace.transformation.passes.split_state_at_map import dataflow_reach

#: The barriers that wait on the host, outside any kernel, for the device work issued before them.
HOST_SYNCS = (sync.SyncScope.DEVICE, sync.SyncScope.STREAM)
PLACES = ("before", "after", "into")


@dataclass(frozen=True, slots=True)
class Effect:
    """What a node reads and writes (container names), and the symbols its memlets and properties read."""

    reads: OrderedSet[str]
    writes: OrderedSet[str]
    symbols: OrderedSet[str]
    #: A host barrier: it may not cross, nor join ahead of, a block that issues device work.
    device: bool = False

    @property
    def touched(self) -> OrderedSet[str]:
        return self.reads | self.writes


@dataclass(frozen=True, slots=True)
class Joint:
    """Where a node joins a state: the access nodes it reads from and writes to there, by container (new ones for the
    rest), and the nodes ordered before and after it by empty edges."""

    state: SDFGState
    sources: dict[str, nodes.AccessNode]
    sinks: dict[str, nodes.AccessNode]
    before: list[nodes.Node]
    after: list[nodes.Node]


def container(state: SDFGState, node: nodes.Node, name: str) -> str:
    """The container ``name`` stands for at ``node``: what a view there views, else ``name`` itself."""
    if isinstance(node, nodes.AccessNode) and isinstance(node.desc(state.sdfg), data.View):
        root = sdutil.get_last_view_node(state, node)
        if root is not None:
            return str(root.data)
    return name


def block_states(block: sdstate.ControlFlowBlock) -> list[SDFGState]:
    return [block] if isinstance(block, SDFGState) else list(block.states())


def with_viewed(block: sdstate.ControlFlowBlock, names: Iterable[str]) -> OrderedSet[str]:
    """``names`` and the containers that the views among them view in ``block``."""
    names = OrderedSet(names)
    viewed = OrderedSet(
        container(state, node, node.data)
        for state in block_states(block)
        for node in state.data_nodes()
        if node.data in names
    )
    return names | viewed


def accessed(block: sdstate.ControlFlowBlock) -> tuple[OrderedSet[str], OrderedSet[str]]:
    """The containers ``block`` reads and writes, through views too."""
    reads, writes = block.read_and_write_sets()
    return with_viewed(block, reads), with_viewed(block, writes)


def assigned_symbols(block: sdstate.ControlFlowBlock) -> OrderedSet[str]:
    """The symbols ``block`` assigns: on its transitions and as loop variables, nested regions included."""
    if not isinstance(block, sdstate.ControlFlowRegion):
        return OrderedSet()
    names = OrderedSet(str(k) for e in block.all_interstate_edges() for k in e.data.assignments)
    loops = [block, *block.all_control_flow_blocks(recursive=True)]
    return names | OrderedSet(b.loop_variable for b in loops if isinstance(b, sdstate.LoopRegion) and b.loop_variable)


def reaching(graph: Any, start: Any, forward: bool) -> OrderedSet[Any]:
    """The nodes reachable from ``start`` (exclusive) along the graph's edges, or against them."""
    seen: OrderedSet[Any] = OrderedSet()
    stack = [start]
    while stack:
        node = stack.pop()
        for other in graph.successors(node) if forward else graph.predecessors(node):
            if other not in seen:
                seen.add(other)
                stack.append(other)
    return seen


def device_work(state: SDFGState) -> list[nodes.Node]:
    """The nodes of ``state`` that issue or touch device work: kernel launches, GPU copies and fills, GPU arrays, and
    calls scheduled on the GPU."""
    return [
        n
        for n in state.nodes()
        if is_gpu_relevant_node(n, state.sdfg, state)
        or (isinstance(n, nodes.LibraryNode) and n.schedule in dtypes.GPU_SCHEDULES)
        or (isinstance(n, nodes.MapEntry) and n.map.schedule in dtypes.GPU_SCHEDULES)
    ]


def block_device_work(block: sdstate.ControlFlowBlock) -> bool:
    return any(device_work(state) for state in block_states(block))


def device_containers(sdfg: SDFG) -> OrderedSet[str]:
    """The containers device work reads or writes anywhere in ``sdfg``: what a host ``Sync`` makes safe to touch."""
    names: OrderedSet[str] = OrderedSet()
    for state in sdfg.states():
        for node in device_work(state):
            ends = [node, state.exit_node(node)] if isinstance(node, nodes.EntryNode) else [node]
            for end in ends:
                for edge in state.all_edges(end):
                    names |= OrderedSet(n.data for n in (edge.src, edge.dst) if isinstance(n, nodes.AccessNode))
    return names


def effect_refusal(state: SDFGState, node: nodes.CodeNode) -> str | None:
    """Why ``node``'s memlets are not its whole effect, or ``None`` when they are."""
    sdfg = state.sdfg
    if isinstance(node, nodes.NestedSDFG) or not isinstance(node, (nodes.LibraryNode, nodes.Tasklet)):
        return f"{node.label} is a {type(node).__name__}, not a library call or a tasklet."
    if state.entry_node(node) is not None:
        return f"{node.label} runs inside a map; only a node at the top of a state moves."
    if isinstance(node, external_call.ExternalCall):
        return f"{node.label} is an external call whose effects its memlets do not show."
    if classes.comm_class(node) not in (None, classes.CommClass.QUERY):
        return (
            f"{node.label} ({type(node).__name__}) communicates: moving it must keep the order of operations that "
            "start communication and the buffers in flight, which this pass does not check."
        )
    if isinstance(node, sync.Sync):
        if node.scope not in HOST_SYNCS or any(not e.data.is_empty() for e in state.all_edges(node)):
            return f"{node.label} is a {node.scope.value} barrier tied to a kernel or a named stream; it stays."
        return None
    if node.has_side_effects(sdfg) and classes.comm_class(node) is None:
        return (
            f"{node.label} ({type(node).__name__}) has side effects its memlets do not show (a barrier, a "
            "communication, a stateful call); it stays where it is."
        )
    for edge in state.all_edges(node):
        other = edge.src if edge.dst is node else edge.dst
        if edge.data.is_empty():
            continue
        if not isinstance(other, nodes.AccessNode):
            return f"{node.label} is wired to a {type(other).__name__}, not to arrays alone."
        desc = sdfg.arrays[other.data]
        if isinstance(desc, data.View) or (isinstance(desc, data.Array) and desc.may_alias):
            return f"{node.label} touches {other.data}, a view or an array that may alias another."
        if edge.data.wcr is not None:
            return f"{node.label} accumulates into {other.data}; an accumulation is not moved."
    return None


def effect_of(state: SDFGState, node: nodes.CodeNode) -> Effect:
    if isinstance(node, sync.Sync):  # it reads and writes, in effect, what the device work it waits for touches
        touched = device_containers(state.sdfg)
        return Effect(touched, touched, OrderedSet(), device=True)
    reads = OrderedSet(container(state, e.src, str(e.data.data)) for e in state.in_edges(node) if not e.data.is_empty())
    writes = OrderedSet(
        container(state, e.dst, str(e.data.data)) for e in state.out_edges(node) if not e.data.is_empty()
    )
    symbols = OrderedSet(str(s) for s in node.free_symbols)
    for edge in state.all_edges(node):
        symbols |= OrderedSet(str(s) for s in edge.data.free_symbols)
    return Effect(reads, writes, symbols - OrderedSet(state.sdfg.arrays.keys()))


def is_written(state: SDFGState, access: nodes.AccessNode) -> bool:
    return any(not e.data.is_empty() for e in state.in_edges(access))


def is_read(state: SDFGState, access: nodes.AccessNode) -> bool:
    return any(not e.data.is_empty() for e in state.out_edges(access))


def in_state_refusal(state: SDFGState, node: nodes.CodeNode, effect: Effect, earlier: bool) -> str | None:
    """Whether ``node`` may leave ``state`` toward an earlier (``earlier``) or a later point: nothing it waits for, or
    nothing waiting for it, stays behind, and every other access that conflicts with it stays on the same side."""
    ordered = state.in_edges(node) if earlier else state.out_edges(node)
    if any(e.data.is_empty() for e in ordered):
        order = "after" if earlier else "before"
        return f"{node.label} is ordered {order} other nodes of {state.label} by empty edges."
    inputs = [e.src for e in state.in_edges(node) if not e.data.is_empty()]
    outputs = [e.dst for e in state.out_edges(node) if not e.data.is_empty()]
    if any(state.in_degree(n) != 1 for n in outputs):
        return f"something else in {state.label} writes the access node {node.label} writes."
    if earlier and any(state.in_degree(n) for n in inputs):
        return f"what {node.label} reads is computed (or ordered) in {state.label} first."
    if not earlier and any(state.out_degree(n) for n in outputs):
        return f"what {node.label} writes is read (or ordered) in {state.label} after it."
    kept = OrderedSet([node, *inputs, *outputs]) | dataflow_reach(state, node, earlier)
    for other in state.data_nodes():
        if other in kept:
            continue
        if (is_written(state, other) and other.data in effect.touched) or (
            is_read(state, other) and other.data in effect.writes
        ):
            return f"{state.label} accesses {other.data} out of order with {node.label}."
    return None


def accessed_beside(state: SDFGState, node: nodes.CodeNode, names: OrderedSet[str], writes: bool) -> str | None:
    """A container of ``names`` that a node of ``state`` other than ``node``'s outputs writes (``writes``) or reads."""
    outputs = OrderedSet(e.dst for e in state.out_edges(node))
    for other in state.data_nodes():
        edges = state.in_edges(other) if writes else state.out_edges(other)
        if other.data in names and other not in outputs and any(not e.data.is_empty() for e in edges):
            return str(other.data)
    return None


def loop_state_refusal(
    state: SDFGState, node: nodes.CodeNode, effect: Effect, loop: sdstate.LoopRegion, earlier: bool
) -> str | None:
    """What the node's own state does every iteration of ``loop``: it may not change what the node touches, nor, when
    the node sinks after ``loop``, read what it writes."""
    changed = accessed_beside(state, node, effect.touched, writes=True)
    if changed is not None:
        return f"{state.label} in {loop.label} writes {changed}, which {node.label} touches."
    stale = None if earlier else accessed_beside(state, node, effect.writes, writes=False)
    if stale is not None:
        return f"{state.label} reads {stale} every iteration; after {loop.label}, those reads would see the old value."
    return None


def interstate_refusal(edge_data: InterstateEdge, effect: Effect, where: str) -> str | None:
    read = edge_data.read_symbols()
    clash = OrderedSet(read) & effect.writes
    if clash:
        return f"a transition in {where} reads {min(clash)}, which the node writes."
    assigned = sorted(OrderedSet(edge_data.assignments) & effect.symbols)
    if assigned:
        return f"a transition in {where} assigns {assigned[0]}, which the node reads."
    return None


def crossed_refusal(block: sdstate.ControlFlowBlock, effect: Effect) -> str | None:
    if effect.device and block_device_work(block):
        return f"{block.label} issues device work, which the barrier would no longer wait for (or wait for too early)."
    reads, writes = accessed(block)
    if writes & effect.touched:
        return f"{block.label} writes {min(writes & effect.touched)}, which the node touches."
    if reads & effect.writes:
        return f"{block.label} reads {min(reads & effect.writes)}, which the node writes."
    if assigned_symbols(block) & effect.symbols:
        return f"{block.label} assigns {min(assigned_symbols(block) & effect.symbols)}, which the node reads."
    return None


def loop_refusal(
    loop: sdstate.LoopRegion, child: sdstate.ControlFlowBlock, effect: Effect, earlier: bool
) -> str | None:
    """Whether the node, in ``child`` of ``loop``, runs once before (``earlier``) or after ``loop`` with the effect of
    every iteration: it reads nothing the loop changes and nothing reads its writes ahead of it."""
    if not loop_analysis.provably_runs(loop, 1, loop.sdfg.facts()):
        return (
            f"{loop.label} is not proven to run once (its trip count may be zero); the node would run when it did not."
        )
    if effect.reads & effect.writes:
        return "the node reads what it writes, so running it once is not running it every iteration."
    jumps = (sdstate.BreakBlock, sdstate.ContinueBlock, sdstate.ReturnBlock)
    if any(isinstance(b, jumps) for b in loop.all_control_flow_blocks(True)):
        return f"{loop.label} breaks, continues or returns, so the node does not run every iteration."
    if effect.symbols & (OrderedSet([loop.loop_variable]) | assigned_symbols(loop)):
        return f"the node reads a symbol {loop.label} changes."
    meta = OrderedSet(s for c in loop.get_meta_codeblocks() for s in c.get_free_symbols())
    if meta & effect.writes:
        return f"{loop.label}'s bounds read what the node writes."
    return body_refusal(loop, child, effect, earlier)


def body_refusal(
    loop: sdstate.LoopRegion, child: sdstate.ControlFlowBlock, effect: Effect, earlier: bool
) -> str | None:
    """Whether a block or transition of ``loop`` besides ``child`` (the node's) writes what the node touches, or reads
    what it writes ahead of it."""
    after = reaching(loop, child, forward=True)
    for block in loop.nodes():
        if block is child:
            continue
        reads, writes = accessed(block)
        if writes & effect.touched:
            return f"{block.label} in {loop.label} writes {min(writes & effect.touched)}, which the node touches."
        if reads & effect.writes and not (earlier and block in after):
            return f"{block.label} in {loop.label} reads {min(reads & effect.writes)}, which the node writes."
    for edge in loop.edges():
        if (OrderedSet(edge.data.read_symbols()) & effect.writes) and not (
            earlier and (edge.src is child or edge.src in after)
        ):
            return f"a transition in {loop.label} reads what the node writes."
    return None


def exit_chain(
    state: SDFGState, target: sdstate.ControlFlowBlock
) -> tuple[list[sdstate.LoopRegion], sdstate.ControlFlowBlock] | str:
    """The loops the node leaves to reach ``target``'s region, innermost first, and the block of that region that
    holds it; or why ``target``'s region does not enclose the node."""
    if target.sdfg is not state.sdfg:
        return f"{target.label} is in another SDFG than the node."
    region, anchor, loops = target.parent_graph, state, []
    while anchor.parent_graph is not region:
        parent = anchor.parent_graph
        if parent is None or isinstance(parent, SDFG):
            return f"{target.label} is not in a region enclosing the node; a node moves only out, never into a block."
        if not isinstance(parent, sdstate.LoopRegion):
            return f"the node would leave {parent.label}, which runs under a condition; it would run speculatively."
        loops.append(parent)
        anchor = parent
    return loops, anchor


def path_refusal(
    state: SDFGState, node: nodes.CodeNode, effect: Effect, loops: list[sdstate.LoopRegion], earlier: bool
) -> str | None:
    """Whether the node may leave its state and the ``loops`` around it toward an earlier or a later point."""
    why = in_state_refusal(state, node, effect, earlier)
    if why is None and loops:
        why = loop_state_refusal(state, node, effect, loops[0], earlier)
    child: sdstate.ControlFlowBlock = state
    for loop in loops:
        why = why or loop_refusal(loop, child, effect, earlier)
        child = loop
    return why


def span_refusal(
    effect: Effect,
    region: sdstate.ControlFlowRegion,
    anchor: sdstate.ControlFlowBlock,
    target: sdstate.ControlFlowBlock,
    earlier: bool,
    place: str,
) -> str | None:
    """Whether the node may cross every block and interstate edge of ``region`` between ``anchor`` (the block it
    leaves) and ``target``."""
    first, last = (target, anchor) if earlier else (anchor, target)
    span = (reaching(region, first, forward=True) & reaching(region, last, forward=False)) | OrderedSet([first, last])
    # the target is crossed only when the node lands on its far side
    crossed = span - OrderedSet([anchor])
    if place == "into" or earlier == (place == "after"):
        crossed = crossed - OrderedSet([target])
    for block in crossed:
        why = crossed_refusal(block, effect)
        if why is not None:
            return why
    for edge in region.edges():
        if edge.src in span and edge.dst in span:
            why = interstate_refusal(edge.data, effect, region.label)
            if why is not None:
                return why
    return None


def last_writer(state: SDFGState, name: str) -> nodes.AccessNode | None | str:
    """The access node of ``name`` that every other writer of it in ``state`` comes before; ``None`` when nothing
    writes it; why not, when two writers are unordered."""
    writers = [a for a in state.data_nodes() if a.data == name and is_written(state, a)]
    last = [w for w in writers if not dataflow_reach(state, w, True) & OrderedSet(writers)]
    if len(last) > 1 or any(w is not last[0] and last[0] not in dataflow_reach(state, w, True) for w in writers):
        return f"{state.label} writes {name} twice with no order between the writes."
    return last[0] if last else None


def producers(state: SDFGState, access: nodes.AccessNode) -> list[nodes.Node]:
    """The nodes that write ``access``: a map is ordered by its entry."""
    return [
        state.entry_node(e.src) if isinstance(e.src, nodes.ExitNode) else e.src
        for e in state.in_edges(access)
        if not e.data.is_empty()
    ]


def join_refusal(target: SDFGState, clashing: list[nodes.AccessNode], effect: Effect, earlier: bool) -> str | None:
    """Why the node cannot join ``target``, whose ``clashing`` accesses conflict with it: one accumulates, two of them
    write unordered, or a barrier would come before device work."""
    for access in clashing:
        if any(e.data.wcr is not None for e in target.in_edges(access)):
            return f"{target.label} accumulates into {access.data}; the node does not join an accumulation."
    for name in sorted({a.data for a in clashing if is_written(target, a)}):
        last = last_writer(target, name)
        if isinstance(last, str):
            return last
    if effect.device and not earlier and device_work(target):
        return f"{target.label} issues device work the barrier would come before; it joins only after such work."
    return None


def joint_for(target: SDFGState, clashing: list[nodes.AccessNode], effect: Effect, earlier: bool) -> Joint:
    """The node joins ``target`` after every ``clashing`` access when from a later point (``earlier``), reading each
    input from its last writer there, or before them when from an earlier one, writing into the access nodes there
    that nothing writes yet."""
    if earlier:
        sources = {}
        for name in () if effect.device else effect.reads:  # a barrier has no input to wire
            last = last_writer(target, name)
            if isinstance(last, nodes.AccessNode):
                sources[name] = last
        work = [target.exit_node(n) if isinstance(n, nodes.EntryNode) else n for n in device_work(target)]
        before = [a for a in clashing if a not in sources.values()] + (work if effect.device else [])
        return Joint(target, sources, {}, before, [])
    sinks = {}
    for name in effect.writes:
        fresh = [a for a in target.data_nodes() if a.data == name and target.in_degree(a) == 0]
        if fresh:
            sinks[name] = fresh[0]
    after: list[nodes.Node] = []
    for access in clashing:
        if access in sinks.values():
            continue
        after += producers(target, access) if is_written(target, access) else [access]
    return Joint(target, {}, sinks, [], after)


def joint_of(target: SDFGState, effect: Effect, earlier: bool) -> Joint | str:
    """How the node joins ``target``: after every access there that conflicts with it, when it comes from a later point
    (``earlier``), else before every one, so no cycle can form; refused for an accumulation or unordered writers."""
    clashing = [
        a
        for a in target.data_nodes()
        if (is_written(target, a) and a.data in effect.touched) or (is_read(target, a) and a.data in effect.writes)
    ]
    why = join_refusal(target, clashing, effect, earlier)
    if why is not None:
        return why
    return joint_for(target, clashing, effect, earlier)


def detach_node(state: SDFGState, node: nodes.CodeNode) -> list[Any]:
    """Remove ``node`` from ``state`` with the access nodes only it used; returns its data edges."""
    edges = list(state.all_edges(node))
    state.remove_node(node)
    for edge in edges:
        for end in (edge.src, edge.dst):
            if (
                end is not node
                and end in state.nodes()
                and state.degree(end) == 0
                and isinstance(end, nodes.AccessNode)
            ):
                state.remove_node(end)
    return [e for e in edges if not e.data.is_empty()]


def join_node(state: SDFGState, node: nodes.CodeNode, joint: Joint) -> SDFGState:
    """Take ``node`` out of ``state`` into ``joint.state``, wired and ordered as ``joint`` says."""
    target = joint.state
    edges = detach_node(state, node)
    target.add_node(node)
    for edge in edges:
        if edge.dst is node:
            source = joint.sources.get(edge.src.data) or target.add_access(edge.src.data)
            target.add_edge(source, edge.src_conn, node, edge.dst_conn, copy.deepcopy(edge.data))
        else:
            sink = joint.sinks.get(edge.dst.data) or target.add_access(edge.dst.data)
            target.add_edge(node, edge.src_conn, sink, edge.dst_conn, copy.deepcopy(edge.data))
    for other in dict.fromkeys(joint.before):
        target.add_nedge(other, node, Memlet())
    for other in dict.fromkeys(joint.after):
        target.add_nedge(node, other, Memlet())
    return target


class MoveNodeAcrossBlocks(ppl.Pass):
    """Move ``node`` out of ``state`` into a new state before or after ``target`` (``place`` ``before`` or ``after``),
    or into the state ``target`` (``into``, which orders it by empty edges after or before what it conflicts with
    there). The pass returns the state that now holds the node.

    Communication nodes other than queries are refused: their motion also keeps the order of operations that start
    communication and the buffers in flight, which this pass does not check.

    :param state: The state that holds the node.
    :param node: A library node or tasklet at the top of ``state``, or a host ``Sync``.
    :param target: A block of the region of ``state`` or of a loop around it, other than ``state``.
    :param place: ``before``, ``after`` or ``into``.
    """

    CATEGORY: str = "Restructuring"

    def __init__(self, state: SDFGState, node: nodes.CodeNode, target: sdstate.ControlFlowBlock, place: str) -> None:
        super().__init__()
        self.state = state
        self.node = node
        self.target = target
        self.place = place

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def plan(self) -> Joint | str | None:
        """The state the node joins when ``place`` is ``into``, ``None`` for a new state, or why the move is illegal;
        nothing changes."""
        state, node, target, place = self.state, self.node, self.target, self.place
        if place not in PLACES:
            return f"place is {place!r}: one of {PLACES}."
        if node not in state.nodes():
            return f"{node.label} is not in {state.label}."
        why = effect_refusal(state, node)
        if why is not None:
            return why
        if target is state:
            return f"{node.label} is in {state.label} already; name another block."
        if place == "into" and not isinstance(target, SDFGState):
            return f"{target.label} is not a state; a node joins only a state."
        chain = exit_chain(state, target)
        if isinstance(chain, str):
            return chain
        loops, anchor = chain
        region = target.parent_graph
        earlier = target in reaching(region, anchor, forward=False) or (target is anchor and place == "before")
        if not earlier and target is not anchor and target not in reaching(region, anchor, forward=True):
            return f"{target.label} is neither before nor after the node on any path."
        effect = effect_of(state, node)
        why = path_refusal(state, node, effect, loops, earlier) or span_refusal(
            effect, region, anchor, target, earlier, place
        )
        if why is not None:
            return why
        if place != "into":
            return None
        assert isinstance(target, SDFGState), "an into target is a state"
        return joint_of(target, effect, earlier)

    def refusal(self) -> str | None:
        """Why the node cannot move there, or ``None``; nothing changes."""
        planned = self.plan()
        return planned if isinstance(planned, str) else None

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> SDFGState:
        """:raises ValueError: The node cannot move there (:meth:`refusal`)."""
        planned = self.plan()
        if isinstance(planned, str):
            raise ValueError(f"MoveNodeAcrossBlocks: {planned}")
        if planned is not None:
            return join_node(self.state, self.node, planned)
        region = self.target.parent_graph
        label = f"{self.node.label}_moved"
        if self.place == "after":
            moved = region.add_state_after(self.target, label)
        else:
            moved = region.add_state_before(self.target, label, is_start_block=region.start_block is self.target)
        return join_node(self.state, self.node, Joint(moved, {}, {}, [], []))
