# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Loop Invariant Code Motion (LICM).

Hoists invariant computations out of ``LoopRegion`` bodies to a preheader state,
and out of ``Map`` scopes to the enclosing ``SDFGState``.

A tasklet is invariant w.r.t. a loop iff
  1. its code has no free symbol that is a loop induction variable or a symbol
     written on an interstate edge inside the loop,
  2. every in-edge memlet subset has no such free symbol, and every in-edge
     source is an ``AccessNode`` whose data container is not written anywhere
     inside the loop (conservative alias check),
  3. it is unconditionally executed each iteration, has no side effects, no
     WCR output, and is not an integer div/mod by a possibly-zero invariant
     divisor.

A loop may make no trip, and a ``break``, ``continue`` or ``return`` may come first. Work is hoisted there only if
running it is unobservable: it stores into transients nothing outside the loop accesses, and cannot trap.
Floating-point operations are assumed non-trapping.
"""

import ast
import copy
import re
from collections.abc import Iterator
from typing import Any

from dace import SDFG, Memlet, SDFGState, data, dtypes, properties, subsets, symbolic
from dace import graphlib as nx
from dace.optionals import required
from dace.sdfg import InterstateEdge, nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import (
    AbstractControlFlowRegion,
    ConditionalBlock,
    ControlFlowBlock,
    ControlFlowRegion,
    LoopRegion,
    ReturnBlock,
    SymbolResolver,
    is_read,
    is_written,
)
from dace.symbolic_facts import Relation, RelationKind
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.analysis import loop_analysis


@properties.make_properties
class LoopInvariantCodeMotion(ppl.Pass):
    """Hoist loop-invariant computations out of ``LoopRegion`` bodies and ``Map`` scopes."""

    CATEGORY: str = "Optimization Preparation"

    def modifies(self) -> ppl.Modifies:
        return (
            ppl.Modifies.States
            | ppl.Modifies.Nodes
            | ppl.Modifies.Memlets
            | ppl.Modifies.Descriptors
            | ppl.Modifies.InterstateEdges
        )

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(
            modified & (ppl.Modifies.States | ppl.Modifies.Nodes | ppl.Modifies.Memlets | ppl.Modifies.InterstateEdges)
        )

    def apply_pass(self, sdfg: SDFG, _: dict[str, Any]) -> int | None:
        total = 0
        while True:
            made = 0
            # LoopRegions, innermost first.
            loops = [n for n, _p in sdfg.all_nodes_recursive() if isinstance(n, LoopRegion)]
            loops.sort(key=_loop_nesting_depth, reverse=True)
            for loop in loops:
                made += hoist_loop_region(loop)

            # Maps, innermost first per state.
            for sd in sdfg.all_sdfgs_recursive():
                for state in list(sd.states()):
                    map_entries = [n for n in state.nodes() if isinstance(n, nodes.MapEntry)]
                    map_entries.sort(key=lambda me: _map_scope_depth(state, me), reverse=True)
                    for me in map_entries:
                        if me not in state.nodes():  # may have been removed
                            continue
                        made += hoist_map_scope(state, me, self.variant_root(state, me))

            total += made
            if made == 0:
                break
        return total or None

    def may_split_nest(self, state: SDFGState, inner: nodes.MapEntry) -> bool:
        """Whether a tasklet invariant in ``inner`` alone may land between ``inner`` and its enclosing map. Never
        in the canonical form: that would break a perfect map nest a GPU runs as one multi-dimensional kernel.
        A target specialization overrides this (CPU, where the enclosing map alone can feed every thread)."""
        return False

    def variant_root(self, state: SDFGState, me: nodes.MapEntry) -> nodes.MapEntry:
        """The map whose scope decides invariance for a hoist out of ``me``: ``me`` itself when a split nest is
        allowed, else the outermost map around it, so a hoisted tasklet leaves the whole nest or stays."""
        root = me
        while not self.may_split_nest(state, root) and isinstance(state.entry_node(root), nodes.MapEntry):
            root = state.entry_node(root)
        return root


# Depth helpers (innermost-first ordering)


def _loop_nesting_depth(loop: LoopRegion) -> int:
    depth = 0
    p = loop.parent_graph
    while p is not None:
        if isinstance(p, LoopRegion):
            depth += 1
        p = p.parent_graph
    return depth


def _map_scope_depth(state: SDFGState, me: nodes.MapEntry) -> int:
    depth = 0
    sdict = state.scope_dict()
    p = sdict.get(me)
    while p is not None:
        depth += 1
        p = sdict.get(p)
    return depth


# LoopRegion path


def hoist_loop_region(loop: LoopRegion) -> int:
    """Hoist invariant tasklets and whole sub-regions out of one LoopRegion."""
    count = 0

    # (1) Sub-region hoist: a nested LoopRegion or SDFGState inside the body
    # that never references any variant symbol can be lifted to the outer
    # region's parent graph, executed exactly once before the outer loop.
    count += _hoist_invariant_child_regions(loop)

    # (2) A body the hoist above emptied gets its "hull" state here, before anything asks for the
    # region's start block -- an empty region has none, and the query raises rather than answering.
    if len(loop.nodes()) == 0:
        loop.add_state(f"{loop.label}_licm_hull", is_start_block=True)

    # (3) Tasklet hoist in the body's start state. ConditionalBlocks and
    # deeper-nested states are skipped (unconditional-execution gate).
    variant_syms = _variant_symbols_of_loop(loop)
    variant_data = _written_data_in_region(loop)
    region_writers = _region_writer_counts(loop)
    start = loop.start_block
    if isinstance(start, SDFGState):
        while True:
            tasklet = _find_start_tasklet(loop, start, variant_syms, variant_data, region_writers)
            if tasklet is None:
                break
            preheader = _get_or_create_preheader(loop)
            if not _hoist_tasklet_to_preheader(start, tasklet, preheader):
                break
            count += 1

    # (4) Speculative hoist out of the body's other states, conditional branches included: only a tasklet computing
    # a transient scalar nothing outside the loop touches, so running it once whether or not its branch is taken
    # is unobservable (warpx's ``xmin * dinvx`` under ``if rz_modes`` kept the particle loop from mapping).
    for state in _speculation_states(loop):
        while True:
            tasklet = _find_one_invariant_tasklet(state, variant_syms, variant_data, region_writers)
            if tasklet is None or not _speculable_scalar(loop, state, tasklet):
                break
            preheader = _get_or_create_preheader(loop)
            if not _hoist_tasklet_to_preheader(state, tasklet, preheader):
                break
            count += 1

    return count


def _speculation_states(loop: LoopRegion) -> list[SDFGState]:
    """The states of ``loop``'s body other than its start, through conditional branches but not nested loops."""
    found: list[SDFGState] = []

    def walk(region: ControlFlowRegion) -> None:
        for block in region.nodes():
            if isinstance(block, SDFGState):
                found.append(block)
            elif isinstance(block, ConditionalBlock):
                for _condition, branch in block.branches:
                    walk(branch)
            elif isinstance(block, ControlFlowRegion) and not isinstance(block, LoopRegion):
                walk(block)

    walk(loop)
    return [state for state in found if state is not loop.start_block]


def facts_before(loop: LoopRegion) -> symbolic.Facts:
    """What holds ahead of ``loop``, where hoisted work runs: the loops around it are running, ``loop`` may not."""
    return SymbolResolver().facts_at(loop.parent_graph)


def makes_a_trip(loop: LoopRegion) -> bool:
    """Whether ``loop`` provably runs its body at least once."""
    return loop.inverted or loop_analysis.provably_runs(loop, 1, loop.sdfg.facts())


def private_to_loop(loop: LoopRegion, names: set[str]) -> bool:
    """Whether ``names`` are transients that neither the header of ``loop`` nor anything outside it accesses."""
    return (
        all(loop.sdfg.arrays[name].transient for name in names)
        and names.isdisjoint(loop_analysis.loop_header_names(loop))
        and not loop_analysis.read_outside(loop.sdfg, loop, names, names)
    )


def _speculable_scalar(loop: LoopRegion, state: SDFGState, tasklet: nodes.Tasklet) -> bool:
    """Whether ``tasklet`` writes a scalar private to ``loop`` and can run where its branch would not have run it.

    Reads count as in bounds under the SDFG's facts alone. The ranges of the enclosing loops would also move table
    loads out of the branches of a step, which the state-scan and einsum lifts read where they stand.
    """
    (edge,) = state.out_edges(tasklet)
    return (
        isinstance(state.sdfg.arrays[edge.dst.data], data.Scalar)
        and private_to_loop(loop, {edge.dst.data})
        and _reads_in_bounds(state, tasklet, loop.sdfg.facts())
    )


def _find_start_tasklet(
    loop: LoopRegion,
    start: SDFGState,
    variant_syms: set[str],
    variant_data: set[str],
    region_writers: dict[str, int],
) -> nodes.Tasklet | None:
    """An invariant tasklet of the body's start state that may run ahead of ``loop``."""
    trips = None
    header = loop_analysis.loop_header_names(loop)
    scope = start.scope_dict()
    for tasklet in start.nodes():
        if not isinstance(tasklet, nodes.Tasklet) or scope[tasklet] is not None:
            continue
        if not _is_tasklet_invariant(start, tasklet, variant_syms, variant_data, region_writers):
            continue
        (edge,) = start.out_edges(tasklet)
        if edge.dst.data in header:
            continue
        trips = makes_a_trip(loop) if trips is None else trips
        if trips:
            return tasklet
        if private_to_loop(loop, {edge.dst.data}):
            facts = facts_before(loop)
            if _reads_in_bounds(start, tasklet, facts, ahead_of=loop) and subset_in_bounds(
                edge.data.subset, start.sdfg.arrays[edge.dst.data], facts
            ):
                return tasklet
    return None


def _assigned_in(region: ControlFlowBlock) -> set[str]:
    """The symbols that may take another value while ``region`` runs, or from one trip of it to the next."""
    assigned = {name for edge in region.all_interstate_edges() for name in edge.data.assignments}
    inner = [block for block in region.all_control_flow_blocks() if isinstance(block, LoopRegion)]
    if isinstance(region, LoopRegion):
        inner.append(region)
    return assigned | {loop.loop_variable for loop in inner}


def _written_interval(state: SDFGState, edge: MultiConnectorEdge) -> subsets.Range | None:
    """The elements the write along ``edge`` into an access node surely stores, or ``None`` when that is not
    plain from it: a direct copy, or a map whose body stores at its own parameters, each shifted by a constant of
    the map's scope."""
    if isinstance(edge.src, (nodes.Tasklet, nodes.AccessNode)):
        return edge.data.get_dst_subset(edge, state)
    if not isinstance(edge.src, nodes.ExitNode):
        return None  # a nest or a library node may store less than its memlet names
    entry = state.entry_node(edge.src)
    leaves = state.memlet_tree(edge).leaves()
    if (
        len(leaves) != 1
        or not isinstance(leaves[0].src, (nodes.Tasklet, nodes.AccessNode))
        or state.entry_node(leaves[0].src) is not entry
        or leaves[0].data.dynamic
    ):
        return None
    stored = leaves[0].data.get_dst_subset(leaves[0], state)
    if stored is None:
        return None
    swept = {
        symbolic.pystr_to_symbolic(param): (begin, end)
        for param, (begin, end, step) in zip(entry.map.params, entry.map.range.ranges)
        if step == 1
    }
    used: set[Any] = set()
    ranges = []
    for begin, end, _ in stored.ranges:
        if begin != end:
            return None
        index = symbolic.pystr_to_symbolic(begin)
        named = [free for free in index.free_symbols if str(free) in entry.map.params]
        if not named:
            ranges.append((index, index, 1))
            continue
        (param, *others) = named
        offset = symbolic.simplify(index - param)
        if others or param not in swept or param in used or param in offset.free_symbols:
            return None
        used.add(param)
        low, high = swept[param]
        ranges.append((low + offset, high + offset, 1))
    # A parameter the index leaves out may sweep nothing, and then the map stores nothing
    return subsets.Range(ranges) if len(used) == len(entry.map.params) else None


def _accessed_intervals(state: SDFGState, name: str) -> Iterator[subsets.Subset]:
    """The elements of ``name`` that every run of ``state`` reads or writes, through its top-level access nodes."""
    scope = state.scope_dict()
    for edge in state.edges():
        if edge.data.is_empty() or edge.data.dynamic:
            continue
        if isinstance(edge.src, nodes.AccessNode) and edge.src.data == name and scope[edge.src] is None:
            if isinstance(edge.dst, (nodes.Tasklet, nodes.AccessNode)):
                subset = edge.data.get_src_subset(edge, state)
                if subset is not None:
                    yield subset
        if isinstance(edge.dst, nodes.AccessNode) and edge.dst.data == name and scope[edge.dst] is None:
            subset = _written_interval(state, edge)
            if subset is not None:
                yield subset


def _joined(intervals: list[subsets.Subset]) -> list[subsets.Subset]:
    """``intervals`` and the run two adjacent one-dimensional ones form, as ``x[0]`` and ``x[1:k + 1]`` do.

    With ``b`` starting right behind ``a``, ``a``'s start to ``b``'s end lies in the two however empty either is.
    """
    ends = [interval.ndrange()[0] for interval in intervals if interval.dims() == 1]
    return intervals + [
        subsets.Range([(low, end, 1)])
        for low, high, step in ends
        for start, end, stride in ends
        if step == stride == 1 and symbolic.equal(start, high + 1)
    ]


def _covers(outer: subsets.Subset, inner: subsets.Subset, facts: symbolic.Facts) -> bool:
    """Whether every index of ``inner`` provably lies in ``outer``, a range without gaps."""
    return outer.dims() == inner.dims() and all(
        step == 1 and symbolic.provably_le(low, begin, facts) and symbolic.provably_le(end, high, facts)
        for (low, high, step), (begin, end, _) in zip(outer.ndrange(), inner.ndrange())
    )


def _accessed_before(site: ControlFlowBlock, name: str, subset, facts: symbolic.Facts) -> bool:
    """Whether every path to ``site`` has already read or written ``name[subset]``, at the indices it has there, or
    ``site`` is a state whose every run does.

    An earlier access of a range proves the elements ``facts`` places inside it. Only accesses in dataflow count: an
    interstate expression may skip its own, as in ``k < n and a[k] > 0``.
    """
    if isinstance(site, SDFGState) and any(
        _covers(other, subset, facts) for other in _joined(list(_accessed_intervals(site, name)))
    ):
        return True
    moved: set[str] = set()
    block: Any = site
    while (parent := block.parent_graph) is not None:
        if not isinstance(parent, ConditionalBlock):
            while block is not parent.start_block and len(edges := parent.in_edges(block)) == 1:
                moved |= edges[0].data.assignments.keys()
                block = edges[0].src
                if not isinstance(block, SDFGState):
                    moved |= _assigned_in(block)  # passed on the way, whatever it did
                elif any(
                    moved.isdisjoint(str(free) for free in earlier.free_symbols) and _covers(earlier, subset, facts)
                    for earlier in _joined(list(_accessed_intervals(block, name)))
                ):
                    return True
            if block is not parent.start_block:
                return False
            if isinstance(parent, LoopRegion):
                moved |= _assigned_in(parent)
        block = parent
    return False


def _reads_in_bounds(
    state: SDFGState, tasklet: nodes.Tasklet, facts: symbolic.Facts, ahead_of: ControlFlowBlock | None = None
) -> bool:
    """Whether every array ``tasklet`` reads is read inside its extents under ``facts``, which hold where it lands:
    hoisted, the read also runs where a branch or a loop bound (``if n > 0: s = a[n - 1]``) would have kept it out.
    An element every path to ``ahead_of`` has accessed already is in bounds as well."""
    for edge in state.in_edges(tasklet):
        if edge.data.is_empty():
            continue
        desc = state.sdfg.arrays[edge.data.data]
        if isinstance(desc, data.Scalar):
            continue
        if edge.data.dynamic:
            return False
        if not subset_in_bounds(edge.data.subset, desc, facts) and (
            ahead_of is None or not _accessed_before(ahead_of, edge.data.data, edge.data.subset, facts)
        ):
            return False
    return True


def subset_in_bounds(subset, desc: data.Data, facts) -> bool:
    """Whether every index of ``subset`` provably lies inside the extents of ``desc`` under ``facts``."""
    if subset is None:
        return False
    for (begin, end, _), extent in zip(subset.ndrange(), desc.shape):
        begin, end = symbolic.pystr_to_symbolic(begin), symbolic.pystr_to_symbolic(end)
        if not symbolic.provably_nonnegative(begin, facts):
            return False
        if not symbolic.provably_le(end, symbolic.pystr_to_symbolic(extent) - 1, facts):
            return False
    return True


def _hoist_invariant_child_regions(loop: LoopRegion) -> int:
    """Move direct children of ``loop`` that do not reference any variant
    symbol of the loop and whose reads are alias-free against other siblings'
    writes to the parent region, placing them before ``loop``.
    """
    parent = loop.parent_graph
    hoistable = hoistable_child_regions(loop)
    if parent is None or not hoistable:
        return 0

    # Determine the insertion order: preserve the order in which the children
    # appear along the start-to-end path of ``loop``.
    order_map = {n: i for i, n in enumerate(loop.bfs_nodes(loop.start_block))}
    hoistable.sort(key=lambda n: order_map.get(n, 0))

    # Surgery: splice each hoistable child out of ``loop`` and insert it as a
    # new node in ``parent`` before ``loop``. The chain becomes:
    #   ... -> h1 -> h2 -> ... -> loop -> ...
    moved = 0
    for child in hoistable:
        moved += _move_region_before(parent, loop, child)

    return moved


def hoistable_child_regions(loop: LoopRegion) -> list[Any]:
    """The direct children of ``loop`` :func:`_hoist_invariant_child_regions` moves before it; nothing is changed."""
    if loop.parent_graph is None:
        return []

    variant_syms = _variant_symbols_of_loop(loop)

    children = list(loop.nodes())
    if not children:
        return []

    # Build a per-sibling write-set so we can alias-check one child against
    # the others that will remain in the body.
    child_reads: dict[Any, set[str]] = {}
    child_writes: dict[Any, set[str]] = {}
    for ch in children:
        r, w = _region_rw_sets(ch)
        child_reads[ch] = r
        child_writes[ch] = w

    header = loop_analysis.loop_header_names(loop)
    leaving = _leaving_blocks(loop)
    # Asked only for a child that passes every other test: the facts walk the whole SDFG
    trips: bool | None = None

    # A child is hoistable if (a) it has no free symbol in variant_syms, and
    # (b) its read-set does not intersect any OTHER child's write-set, and
    # (c) its write-set does not intersect any OTHER child's read-or-write
    # (so order w.r.t. other children is irrelevant).
    hoistable: list[Any] = []
    for ch in children:
        others = [o for o in children if o is not ch]
        r, w = child_reads[ch], child_writes[ch]
        conflict = False
        for o in others:
            if r & child_writes[o]:
                conflict = True
                break
            if w & (child_reads[o] | child_writes[o]):
                conflict = True
                break
        if conflict:
            continue
        # After the set lookups above: (a) is a whole-region symbol walk, and vacuous anyway when
        # the loop varies nothing.
        if variant_syms and (_region_free_symbols(ch) & variant_syms):
            continue
        # A region that reads from a container it also writes to is not
        # idempotent across outer iterations — running it K times is not
        # equivalent to running it once (each pass uses the previous result).
        # This mirrors LLVM's "in-scope write must not alias an in-scope read"
        # clause extended over the whole region.
        if r & w:
            continue
        # Reject regions with side effects (non-idempotent); also reject
        # empty / hull regions that do no useful work (prevents an infinite
        # hoist-then-add-hull loop).
        if _region_has_side_effect(ch):
            continue
        if not _region_has_work(ch):
            continue
        # The header is evaluated first, and a jump out of the body cannot leave it
        if w & header or ch in leaving:
            continue
        if trips is None:
            trips = makes_a_trip(loop)
        runs = trips and not any(nx.has_path(loop.nx, block, ch) for block in leaving)
        if not runs and not _speculable_region(loop, ch, w):
            continue
        hoistable.append(ch)
    return hoistable


def _move_region_before(parent: ControlFlowRegion, loop: Any, child: Any) -> int:
    """Splice ``child`` out of ``loop``'s body and re-insert it in ``parent``, chained right
    before ``loop``. Incoming edges to ``loop`` now go to ``child`` first, and a new
    unconditional edge ``child -> loop`` is added.

    :returns: 1 if the child was moved, 0 if the hoist was refused.
    """
    in_edges = loop.in_edges(child)
    out_edges = loop.out_edges(child)
    successor = out_edges[0].dst if out_edges else None
    start_before = loop.start_block
    was_start = start_before is child

    # Only a child on a plain unconditional chain can be lifted out. Branching predecessors or
    # successors have no single replacement edge; a condition means the child does not run every
    # iteration (so hoisting changes semantics anyway); and an assignment on either edge would be
    # lost with the edge that carries it.
    if len(in_edges) > 1 or len(out_edges) > 1:
        return 0
    if any(not e.data.is_unconditional() or e.data.assignments for e in in_edges + out_edges):
        return 0
    # A self-looping child is its own cycle, so it does not run exactly once per iteration.
    if successor is child:
        return 0
    # An entry-less child is already dead code; leave it to dead-state elimination.
    if not in_edges and not was_start:
        return 0
    # Removing the body's entry with nothing to take its place orphans everything after it.
    if was_start and successor is None and loop.number_of_nodes() > 1:
        return 0

    for e in in_edges + out_edges:
        loop.remove_edge(e)
    # Close the gap the child leaves behind, or the rest of the body becomes unreachable.
    if in_edges and successor is not None:
        loop.add_edge(in_edges[0].src, successor, InterstateEdge())
    new_start = successor if was_start else start_before
    loop.remove_node(child)
    # Removing the body's entry clears the region's start block, so name its replacement.
    if loop.number_of_nodes() > 0:
        loop.start_block = loop.node_id(new_start)

    parent.add_node(child, ensure_unique_name=True)  # reparented into shared CFG; wired by object ref
    # Reroute parent's incoming edges into loop through child.
    for e in list(parent.in_edges(loop)):
        parent.remove_edge(e)
        parent.add_edge(e.src, child, e.data)
    parent.add_edge(child, loop, InterstateEdge())
    return 1


def _leaving_blocks(loop: LoopRegion) -> list[Any]:
    """The direct children of ``loop`` holding a jump that leaves the iteration."""
    jumps = loop_analysis.loop_jumps(loop) + [b for b in loop.all_control_flow_blocks() if isinstance(b, ReturnBlock)]
    children: dict[Any, None] = {}
    for block in jumps:
        while block.parent_graph is not loop:
            block = block.parent_graph
        children[block] = None
    return list(children)


def _speculable_region(loop: LoopRegion, child: Any, writes: set[str]) -> bool:
    """Whether running ``child`` when ``loop`` would not have is unobservable: it writes what is private to ``loop``,
    ends, and neither leaves an array nor divides by zero."""
    if not private_to_loop(loop, writes):
        return False
    arrays = loop.sdfg.arrays
    if not isinstance(child, SDFGState):
        named = child.used_symbols(all_symbols=True) & arrays.keys()
        if any(not isinstance(arrays[name], data.Scalar) for name in named):
            return False
    before = facts_before(loop)
    for state in [child] if isinstance(child, SDFGState) else child.states():
        facts = before
        region = state
        while region is not child:
            region = region.parent_graph
            if not isinstance(region, LoopRegion):
                continue
            first, last = loop_analysis.get_init_assignment(region), loop_analysis.get_loop_end(region)
            if first is None or last is None or loop_analysis.get_loop_stride(region) != 1:
                return False
            var = symbolic.pystr_to_symbolic(region.loop_variable)
            facts = facts.with_relations([Relation(RelationKind.LE, first, var), Relation(RelationKind.LE, var, last)])
        for edge in state.edges():
            if edge.data.is_empty():
                continue
            for node, subset in (
                (edge.src, edge.data.get_src_subset(edge, state)),
                (edge.dst, edge.data.get_dst_subset(edge, state)),
            ):
                if not isinstance(node, nodes.AccessNode) or isinstance(node.desc(state), data.Scalar):
                    continue
                if edge.data.dynamic or not subset_in_bounds(subset, node.desc(state), facts):
                    return False
        for node in state.nodes():
            if isinstance(node, nodes.Tasklet) and _has_integer_div_mod_by_possibly_zero(node):
                return False
    return True


def _region_free_symbols(region: Any) -> set[str]:
    return {str(s) for s in region.free_symbols}


def _region_rw_sets(region: Any) -> tuple[set[str], set[str]]:
    reads: set[str] = set()
    writes: set[str] = set()
    if isinstance(region, SDFGState):
        for n in region.data_nodes():
            if is_written(region, n):
                writes.add(n.data)
            if is_read(region, n):
                reads.add(n.data)
        return reads, writes
    if isinstance(region, AbstractControlFlowRegion):
        for s in region.states():
            for n in s.data_nodes():
                if is_written(s, n):
                    writes.add(n.data)
                if is_read(s, n):
                    reads.add(n.data)
        # A container read only on an interstate edge, a loop header or a branch condition is still read: missing
        # the first hoisted ls3df's argmax loop above the state that computes the array it scans, missing the last
        # hoisted velocity_tendencies' ``if cfl_clip_1_0_index`` above the loop that computes its guard.
        reads |= region.used_symbols(all_symbols=True) & region.sdfg.arrays.keys()
    return reads, writes


def _region_has_work(region: Any) -> bool:
    """True iff ``region`` contains at least one compute / dataflow node."""
    if isinstance(region, SDFGState):
        for n in region.nodes():
            if isinstance(n, (nodes.Tasklet, nodes.NestedSDFG, nodes.LibraryNode, nodes.MapEntry)):
                return True
        return False
    if isinstance(region, AbstractControlFlowRegion):
        for s in region.states():
            if _region_has_work(s):
                return True
    return False


def _region_has_side_effect(region: Any) -> bool:
    if isinstance(region, SDFGState):
        for n in region.nodes():
            if (
                isinstance(n, nodes.CodeNode)
                and not isinstance(n, nodes.NestedSDFG)
                and n.has_side_effects(region.sdfg)
            ):
                return True
            for oe in region.out_edges(n):
                if oe.data is not None and oe.data.wcr is not None:
                    return True
        return False
    if isinstance(region, AbstractControlFlowRegion):
        for s in region.states():
            if _region_has_side_effect(s):
                return True
    return False


def _variant_symbols_of_loop(loop: LoopRegion) -> set[str]:
    syms: set[str] = set()
    if loop.loop_variable:
        syms.add(loop.loop_variable)
    for e in loop.all_interstate_edges():
        syms.update(e.data.assignments.keys())
    return syms


def _written_data_in_region(region: ControlFlowRegion) -> set[str]:
    """Names of data containers written in ``region`` (any state, any depth)."""
    written: set[str] = set()
    for state in region.states():
        for n in state.data_nodes():
            if is_written(state, n):
                written.add(n.data)
    return written


def write_edge_count(state: SDFGState, node: nodes.AccessNode) -> int:
    """Number of value-carrying in-edges of ``node`` (empty memlets are ordering, not writes);
    counts edges, not nodes, since several producers can write one AccessNode."""
    return sum(1 for e in state.in_edges(node) if e.data is not None and not e.data.is_empty())


def _region_writer_counts(region: ControlFlowRegion) -> dict[str, int]:
    """Per-data count of writes across every state of ``region``.

    Used to reject hoisting an invariant assignment (e.g. ``s = 0.0``) whose
    target is *also* written elsewhere in the loop (e.g. an inner-loop
    accumulation ``s = s + a[i, j]``, or a ``Reduce`` node accumulating into the
    same scalar): moving the init to the preheader would stop it re-running per
    iteration, so later iterations would see the carried value instead of the
    constant.
    """
    counts: dict[str, int] = {}
    for state in region.states():
        for n in state.data_nodes():
            counts[n.data] = counts.get(n.data, 0) + write_edge_count(state, n)
    return counts


def _get_or_create_preheader(loop: LoopRegion) -> SDFGState:
    parent = loop.parent_graph
    if parent is None:
        raise RuntimeError("LoopRegion has no parent graph")
    # Reuse an existing dedicated preheader from a prior LICM invocation.
    for e in parent.in_edges(loop):
        if isinstance(e.src, SDFGState) and e.src.label.startswith(f"{loop.label}_licm_preheader"):
            return e.src
    return parent.add_state_before(loop, label=f"{loop.label}_licm_preheader")


def _find_one_invariant_tasklet(
    state: SDFGState,
    variant_syms: set[str],
    variant_data: set[str],
    region_writers: dict[str, int],
) -> nodes.Tasklet | None:
    # Only top-level tasklets: one inside a map leaves it through ``hoist_map_scope``, and moved to the preheader
    # it would leave the map's nodes it feeds without a producer
    scope = state.scope_dict()
    for n in state.nodes():
        if not isinstance(n, nodes.Tasklet) or scope[n] is not None:
            continue
        if _is_tasklet_invariant(state, n, variant_syms, variant_data, region_writers):
            return n
    return None


def touches_order(state: SDFGState, tasklet: nodes.Tasklet) -> bool:
    """Whether an empty edge orders ``tasklet`` against another code node of its state: a hoist into another state or
    scope would split that order."""
    return any(e.data.is_empty() and isinstance(e.src, nodes.CodeNode) for e in state.in_edges(tasklet)) or any(
        e.data.is_empty() and isinstance(e.dst, nodes.CodeNode) for e in state.out_edges(tasklet)
    )


def _is_tasklet_invariant(
    state: SDFGState,
    tasklet: nodes.Tasklet,
    variant_syms: set[str],
    variant_data: set[str],
    region_writers: dict[str, int],
) -> bool:
    # Side effects / WCR
    try:
        if tasklet.side_effects:
            return False
    except AttributeError:
        pass
    if touches_order(state, tasklet):
        return False
    for oe in state.out_edges(tasklet):
        if oe.data is not None and oe.data.wcr is not None:
            return False

    # Code symbols must not touch any variant symbol.
    code_syms = _code_free_symbols(tasklet)
    if code_syms & variant_syms:
        return False

    # Must have inputs (else there is nothing to analyze — and a no-input
    # tasklet producing a constant is already loop-invariant trivially, so
    # we still hoist it if it satisfies the output shape).
    in_edges = list(state.in_edges(tasklet))

    # Every in-edge must come from an AccessNode reading non-variant data,
    # with a subset whose free symbols do not touch variant_syms. An empty-memlet ordering edge carries no value: a
    # tasklet whose inputs are invariant computes the same value wherever it is ordered.
    for ie in in_edges:
        if ie.data.is_empty():
            continue
        if not isinstance(ie.src, nodes.AccessNode):
            return False
        if ie.src.data in variant_data:
            return False
        if ie.data is not None and ie.data.subset is not None:
            if _subset_uses_any(ie.data.subset, variant_syms):
                return False
        # The AccessNode itself must be a pure read: nothing writes it in the state (an empty-memlet ordering edge
        # is not a write).
        if is_written(state, ie.src):
            return False

    # Output must go to a single AccessNode write, whose data is written only
    # by this tasklet in the state (so we can pre-populate it safely).
    out_edges = list(state.out_edges(tasklet))
    if len(out_edges) != 1:
        return False
    oe = out_edges[0]
    # An empty out-edge writes nothing: the tasklet only orders its predecessors before that node, an order hoisting
    # would drop.
    if not isinstance(oe.dst, nodes.AccessNode) or oe.data.is_empty():
        return False
    # Output memlet subset must be loop-invariant too (otherwise writing in
    # the preheader to a loop-index-dependent slot would be wrong).
    if oe.data is not None and oe.data.subset is not None:
        if _subset_uses_any(oe.data.subset, variant_syms):
            return False

    out_data = oe.dst.data
    # Count writes to this data in the whole state.
    writers = sum(write_edge_count(state, n) for n in state.data_nodes() if n.data == out_data)
    if writers != 1:
        return False
    # ...and across the whole loop region: if ``out_data`` is written anywhere
    # else in the loop (e.g. an inner-loop accumulation into the same scalar),
    # hoisting this assignment to the preheader would stop it re-running each
    # iteration -- later iterations would observe the carried value, not the
    # constant. Only this tasklet's single write may exist region-wide.
    if region_writers.get(out_data, 0) != 1:
        return False

    # Integer div / mod by a possibly-zero invariant divisor.
    if _has_integer_div_mod_by_possibly_zero(tasklet):
        return False

    return True


def _code_free_symbols(tasklet: nodes.Tasklet) -> set[str]:
    """Free symbols that appear in the tasklet code, minus its connectors.

    Non-Python code has no AST, so fall back to a plain identifier scan (an over-approximation,
    safe since the caller only refuses to hoist); an empty set would instead let a C++ tasklet
    reading its own map parameter get hoisted out of the map that defines it.
    """
    syms: set[str] = set()
    code = tasklet.code
    if code is None:
        return syms
    stmts = code.code
    if tasklet.language != dtypes.Language.Python:
        text = stmts if isinstance(stmts, str) else str(stmts)
        connectors = set(tasklet.in_connectors.keys()) | set(tasklet.out_connectors.keys())
        return set(re.findall(r"[A-Za-z_]\w*", text)) - connectors
    if isinstance(stmts, str):
        try:
            stmts = [ast.parse(stmts)]
        except SyntaxError:
            return syms
    if not isinstance(stmts, list):
        stmts = [stmts]
    names: set[str] = set()
    for s in stmts:
        if not isinstance(s, ast.AST):
            continue
        for node in ast.walk(s):
            if isinstance(node, ast.Name):
                names.add(node.id)
    # Exclude tasklet connectors and Python builtins we do not care about.
    connectors = set(tasklet.in_connectors.keys()) | set(tasklet.out_connectors.keys())
    return (names - connectors) - {"True", "False", "None"}


def _subset_uses_any(subset, syms: set[str]) -> bool:
    try:
        fs = subset.free_symbols
    except AttributeError:
        return False
    if not syms:
        return False
    sym_strs = {str(s) for s in fs}
    return bool(sym_strs & syms)


def _has_integer_div_mod_by_possibly_zero(tasklet: nodes.Tasklet) -> bool:
    """Heuristic: block hoist if the tasklet AST contains FloorDiv/Mod with a
    non-literal, non-positive-symbol RHS. True Div is assumed fp and safe."""
    code = tasklet.code
    if code is None:
        return False
    stmts = code.code if not isinstance(code.code, str) else None
    if stmts is None:
        try:
            stmts = [ast.parse(code.code)]
        except SyntaxError:
            return False
    if not isinstance(stmts, list):
        stmts = [stmts]
    for s in stmts:
        if not isinstance(s, ast.AST):
            continue
        for node in ast.walk(s):
            if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.FloorDiv, ast.Mod)):
                rhs = node.right
                if isinstance(rhs, ast.Constant) and isinstance(rhs.value, (int, float)) and rhs.value != 0:
                    continue
                if isinstance(rhs, ast.Name):
                    sym = symbolic.symbol(rhs.id)
                    if sym.is_positive:
                        continue
                return True
    return False


def _written_access_in_state(state: SDFGState, data: str) -> nodes.AccessNode | None:
    """An AccessNode for ``data`` in ``state`` that is written (has an in-edge).

    Used to find an already-hoisted producer's output node so a subsequently
    hoisted consumer can connect to it, rather than reading a fresh, unwritten
    node for the same data.
    """
    for n in state.nodes():
        if isinstance(n, nodes.AccessNode) and n.data == data and is_written(state, n):
            return n
    return None


def _hoist_tasklet_to_preheader(
    body: SDFGState,
    tasklet: nodes.Tasklet,
    preheader: SDFGState,
) -> bool:
    """Move ``tasklet`` and its input read chain from ``body`` into ``preheader``.

    The output AccessNode stays in ``body`` as a pure read feeding the existing
    consumers; its in-edges are removed since the value is now written in
    ``preheader``.
    """
    in_edges = list(body.in_edges(tasklet))
    out_edges = list(body.out_edges(tasklet))
    if len(out_edges) != 1:
        return False
    out_edge = out_edges[0]
    out_access = out_edge.dst
    if not isinstance(out_access, nodes.AccessNode):
        return False

    # Clone source reads in preheader (one per unique data name). Reuse an
    # already-hoisted producer's output node for the same data if one exists,
    # so a hoisted consumer connects to that producer (W -> D -> T) instead of
    # reading a fresh, unwritten D node. A disconnected read node would leave D
    # writerless in the preheader once dead-code elimination drops the
    # producer's now-orphaned write -- an uninitialized read (npbench
    # channel_flow hoists a split-tasklet chain ``__t0_split_N`` piecemeal, the
    # producer landing in the preheader on an earlier LICM pass than the
    # consumer).
    # Ordering edges stay behind: the hoisted value is computed before the loop.
    value_edges = [ie for ie in in_edges if not ie.data.is_empty()]
    new_reads: dict[str, nodes.AccessNode] = {}
    for ie in value_edges:
        d = ie.src.data
        if d not in new_reads:
            existing = _written_access_in_state(preheader, d)
            new_reads[d] = existing if existing is not None else preheader.add_access(d)

    # Clone the tasklet in preheader.
    new_tasklet = preheader.add_tasklet(
        name=tasklet.label + "_licm",
        inputs=tasklet.in_connectors.keys(),
        outputs=tasklet.out_connectors.keys(),
        code=tasklet.code.as_string if tasklet.code is not None else "",
        language=tasklet.language,
    )
    # Preserve connector dtypes.
    for c, t in tasklet.in_connectors.items():
        new_tasklet.in_connectors[c] = t
    for c, t in tasklet.out_connectors.items():
        new_tasklet.out_connectors[c] = t

    for ie in value_edges:
        preheader.add_edge(
            new_reads[ie.src.data],
            None,
            new_tasklet,
            ie.dst_conn,
            copy.deepcopy(ie.data),
        )

    new_out_access = preheader.add_access(out_access.data)
    preheader.add_edge(
        new_tasklet,
        out_edge.src_conn,
        new_out_access,
        None,
        copy.deepcopy(out_edge.data),
    )

    # Surgically remove the old tasklet + its edges from the body.
    for ie in in_edges:
        body.remove_edge(ie)
    body.remove_edge(out_edge)
    # Remove orphaned source reads.
    orphans = [ie.src for ie in in_edges]
    body.remove_node(tasklet)
    for src in orphans:
        if src in body.nodes() and body.degree(src) == 0:
            body.remove_node(src)
    # The output access node stays only if something in ``body`` still reads
    # it; with no remaining consumers it is now fully produced in the
    # preheader and would otherwise be left isolated (invalid SDFG).
    if out_access in body.nodes() and body.degree(out_access) == 0:
        body.remove_node(out_access)

    return True


# Map scope path


def map_variance(state: SDFGState, me: nodes.MapEntry, root: nodes.MapEntry) -> tuple[set[str], set[str]] | None:
    """The symbols and data that are variant for a hoist out of ``me`` judged against ``root``'s scope, or ``None``
    when that scope has no body."""
    variant_syms: set[str] = set(me.map.params)
    scope = me
    while scope is not root:
        scope = state.entry_node(scope)
        variant_syms |= set(scope.map.params)

    mx = state.exit_node(root)
    inside_nodes = state.all_nodes_between(root, required(mx))
    if inside_nodes is None:
        return None

    # Conservative alias seed: any data written anywhere in this scope, PLUS the
    # arrays the map itself writes. The map's outputs (e.g. ``a[i]``) flow out
    # through the map exit to AccessNodes OUTSIDE ``[me, mx]``, so
    # ``all_nodes_between`` does not see them; without this, a read of an array
    # the map also writes (e.g. the invariant ``a[0]`` in ``a[i] = a[0] + b[i]``)
    # would be wrongly treated as invariant and hoisted -- producing a malformed
    # whole-array-to-scalar copy. Matches the loop-region criterion (a written
    # container makes its reads variant).
    variant_data: set[str] = set()
    for n in inside_nodes:
        if isinstance(n, nodes.AccessNode) and is_written(state, n):
            variant_data.add(n.data)
    for e in state.out_edges(mx):
        if e.data is not None and e.data.data is not None:
            variant_data.add(e.data.data)
    return variant_syms, variant_data


def hoist_map_scope(state: SDFGState, me: nodes.MapEntry, root: nodes.MapEntry) -> int:
    """Hoist invariant tasklets out of a Map scope to its enclosing scope. Invariance is judged against ``root``'s
    scope (``me`` or a map around it): the params of every map from ``me`` up to ``root`` and the data written in
    ``root``'s scope are variant."""
    variance = map_variance(state, me, root)
    if variance is None:
        return 0
    variant_syms, variant_data = variance

    count = 0
    while True:
        tasklet = _find_one_map_invariant_tasklet(state, me, variant_syms, variant_data)
        if tasklet is None:
            break
        if not _hoist_tasklet_out_of_map(state, me, tasklet, state.sdfg):
            break
        count += 1
    return count


def map_has_invariant_code(state: SDFGState, me: nodes.MapEntry, root: nodes.MapEntry) -> bool:
    """Whether :func:`hoist_map_scope` finds a tasklet to hoist out of ``me``; nothing is changed."""
    variance = map_variance(state, me, root)
    return variance is not None and _find_one_map_invariant_tasklet(state, me, *variance) is not None


def loop_has_invariant_code(loop: LoopRegion) -> bool:
    """Whether :func:`hoist_loop_region` finds a sub-region or a tasklet to hoist out of ``loop``; nothing is
    changed."""
    if hoistable_child_regions(loop):
        return True
    if not loop.nodes():
        return False
    variant_syms = _variant_symbols_of_loop(loop)
    variant_data = _written_data_in_region(loop)
    region_writers = _region_writer_counts(loop)
    start = loop.start_block
    if isinstance(start, SDFGState) and (
        _find_start_tasklet(loop, start, variant_syms, variant_data, region_writers) is not None
    ):
        return True
    for state in _speculation_states(loop):
        tasklet = _find_one_invariant_tasklet(state, variant_syms, variant_data, region_writers)
        if tasklet is not None and _speculable_scalar(loop, state, tasklet):
            return True
    return False


def _find_one_map_invariant_tasklet(
    state: SDFGState,
    me: nodes.MapEntry,
    variant_syms: set[str],
    variant_data: set[str],
) -> nodes.Tasklet | None:
    mx = state.exit_node(me)
    inside = state.all_nodes_between(me, required(mx)) or set()
    scope_dict = state.scope_dict()
    # State order: iterating the between-set follows node addresses and picks a run-dependent first hoist.
    for n in state.nodes():
        if n not in inside or not isinstance(n, nodes.Tasklet):
            continue
        # Must be directly in this scope, not in a nested sub-scope.
        if scope_dict.get(n) is not me:
            continue
        if _is_map_tasklet_invariant(state, me, n, variant_syms, variant_data):
            return n
    return None


def _is_map_tasklet_invariant(
    state: SDFGState,
    me: nodes.MapEntry,
    tasklet: nodes.Tasklet,
    variant_syms: set[str],
    variant_data: set[str],
) -> bool:
    try:
        if tasklet.side_effects:
            return False
    except AttributeError:
        pass
    if touches_order(state, tasklet):
        return False
    for oe in state.out_edges(tasklet):
        if oe.data is not None and oe.data.wcr is not None:
            return False

    # Code
    if _code_free_symbols(tasklet) & variant_syms:
        return False

    # Inputs must all arrive through MapEntry (connectors IN_x / OUT_x pairs).
    # Each in-edge to the tasklet must come from MapEntry, with a memlet whose
    # subset has no variant symbol; that memlet's outer subset (on the in-edge
    # to MapEntry) must also read only non-variant data.
    in_edges = list(state.in_edges(tasklet))
    for ie in in_edges:
        if ie.src is not me:
            return False
        if ie.data is not None and ie.data.subset is not None:
            if _subset_uses_any(ie.data.subset, variant_syms):
                return False
        # Find the matching outer edge to MapEntry (IN_x → OUT_x).
        if not ie.dst_conn:
            return False
        outer_conn = _matching_outer_conn(ie.src_conn)
        if outer_conn is None:
            return False
        outer = list(state.in_edges_by_connector(me, outer_conn))
        if not outer:
            return False
        outer_edge = outer[0]
        # From an access node outside ``me``, or through the map around it (a nested map).
        if not isinstance(outer_edge.src, (nodes.AccessNode, nodes.MapEntry)):
            return False
        source = state.memlet_path(outer_edge)[0].src
        if not isinstance(source, nodes.AccessNode) or source.data in variant_data:
            return False

    # Output must go to a single AccessNode inside the scope, and that
    # AccessNode must be written only by this tasklet (so we can rewire).
    out_edges = list(state.out_edges(tasklet))
    if len(out_edges) != 1:
        return False
    oe = out_edges[0]
    # An empty out-edge writes nothing: the tasklet only orders, see ``_is_tasklet_invariant``.
    if not isinstance(oe.dst, nodes.AccessNode) or oe.data.is_empty():
        return False
    if oe.data is not None and oe.data.subset is not None:
        if _subset_uses_any(oe.data.subset, variant_syms):
            return False
    # A copy routed into a nested scope through its map entry reads the value; it is not another writer.
    writers = sum(
        1
        for n in state.data_nodes()
        if n.data == oe.dst.data
        and any(not e.data.is_empty() and not isinstance(e.src, nodes.EntryNode) for e in state.in_edges(n))
    )
    if writers != 1:
        return False

    if _has_integer_div_mod_by_possibly_zero(tasklet):
        return False

    # A map over an empty range runs nothing, so what is hoisted out of it must not be seen and must not trap
    if _map_makes_a_trip(state, me):
        return True
    before = SymbolResolver().facts_in_scope(state, state.entry_node(me))
    return (
        _private_to_map(state, me, oe.dst.data)
        and _reads_in_bounds(state, tasklet, before, ahead_of=state)
        and subset_in_bounds(oe.data.subset, state.sdfg.arrays[oe.dst.data], before)
    )


def _map_makes_a_trip(state: SDFGState, me: nodes.MapEntry) -> bool:
    """Whether the map of ``me`` provably runs its body at least once."""
    facts = SymbolResolver().facts_in_scope(state, state.entry_node(me))
    return all(
        symbolic.provably_nonnegative(step - 1, facts) and symbolic.provably_le(begin, end, facts)
        for begin, end, step in me.map.range.ranges
    )


def _private_to_map(state: SDFGState, me: nodes.MapEntry, name: str) -> bool:
    """Whether ``name`` is a transient that only the scope of ``me`` accesses."""
    sdfg = state.sdfg
    if not sdfg.arrays[name].transient or name in loop_analysis.control_reads(sdfg):
        return False
    inside = state.all_nodes_between(me, required(state.exit_node(me))) or set()
    return all(
        other is state and node in inside for other in sdfg.states() for node in other.data_nodes() if node.data == name
    )


def _matching_outer_conn(src_conn: str | None) -> str | None:
    """MapEntry's internal OUT_x connector pairs with the external IN_x."""
    if not src_conn or not src_conn.startswith("OUT_"):
        return None
    return "IN_" + src_conn[len("OUT_") :]


def _hoist_tasklet_out_of_map(
    state: SDFGState,
    me: nodes.MapEntry,
    tasklet: nodes.Tasklet,
    sdfg: SDFG,
) -> bool:
    in_edges = list(state.in_edges(tasklet))
    out_edges = list(state.out_edges(tasklet))
    if len(out_edges) != 1:
        return False
    oe = out_edges[0]
    out_access = oe.dst
    if not isinstance(out_access, nodes.AccessNode):
        return False

    # The inner out_access's data descriptor is shared with the SDFG-level
    # arrays dict, so just reading from it outside works once we pre-populate.
    # Build the hoisted subgraph in the enclosing state (same state, outside
    # the map scope).

    # The tasklet reads the node the map read, which follows the writes of the data: a fresh node would follow nothing.
    # An input through an enclosing map keeps that map's connector, which places the tasklet in the enclosing scope.
    outer_sources: list[MultiConnectorEdge[Memlet]] = []
    for ie in in_edges:
        outer_conn = _matching_outer_conn(ie.src_conn)
        outer_edge = next(iter(state.in_edges_by_connector(me, outer_conn)), None) if outer_conn is not None else None
        if outer_edge is None or not isinstance(outer_edge.src, (nodes.AccessNode, nodes.MapEntry)):
            return False
        outer_sources.append(outer_edge)

    # Clone the tasklet outside the scope.
    new_tasklet = state.add_tasklet(
        name=tasklet.label + "_licm",
        inputs=tasklet.in_connectors.keys(),
        outputs=tasklet.out_connectors.keys(),
        code=tasklet.code.as_string if tasklet.code is not None else "",
        language=tasklet.language,
    )
    for c, t in tasklet.in_connectors.items():
        new_tasklet.in_connectors[c] = t
    for c, t in tasklet.out_connectors.items():
        new_tasklet.out_connectors[c] = t

    for ie, outer_edge in zip(in_edges, outer_sources):
        # Use the inner edge's memlet -- the exact element the tasklet reads
        # (e.g. ``c[j]``). It is the right subset because the tasklet is
        # map-invariant: the subset carries no map parameter, so reading that
        # same element directly from the outer AccessNode (outside the scope)
        # is valid. The outer edge's memlet is MapEntry's over-approximated bulk
        # movement into the whole map (e.g. ``c[0:LEN_1D]``); feeding that
        # whole-array subset to the scalar-copy tasklet produced a malformed
        # pointer-to-scalar assignment (``_out = _in`` with ``_in`` a pointer).
        source_conn = outer_edge.src_conn if isinstance(outer_edge.src, nodes.MapEntry) else None
        state.add_edge(outer_edge.src, source_conn, new_tasklet, ie.dst_conn, copy.deepcopy(ie.data))

    # Output: write to an outer AccessNode of the same transient, then feed
    # it back into the map scope through a new connector pair.
    outer_out_access = state.add_access(out_access.data)
    state.add_edge(
        new_tasklet,
        oe.src_conn,
        outer_out_access,
        None,
        copy.deepcopy(oe.data),
    )

    # Surgically remove the old tasklet and its input fan-in from the scope,
    # then route the hoisted value back in through MapEntry BEFORE we prune
    # unused connector pairs. Order matters: while the inner consumer
    # (``out_access``) has no producer we'd have an inconsistent scope, and
    # any scope-dict recomputation would fail.
    for ie in in_edges:
        state.remove_edge(ie)
    state.remove_edge(oe)
    state.remove_node(tasklet)

    _route_into_scope(state, me, outer_out_access, out_access, sdfg)
    _prune_unused_map_connectors(state, me)

    # Invalidate any cached scope-dict since we mutated node/edge structure.
    state._scope_dict_toparent_cached = None

    return True


def _prune_unused_map_connectors(state: SDFGState, me: nodes.MapEntry) -> None:
    # Find IN_x connectors whose OUT_x has no outgoing edges to scope; drop
    # the pair + the outer feeding edge. Any AccessNodes that become isolated
    # after the cut are removed too.
    freed_sources: list[nodes.Node] = []
    for in_conn in list(me.in_connectors.keys()):
        if not in_conn.startswith("IN_"):
            continue
        out_conn = "OUT_" + in_conn[len("IN_") :]
        internal_edges = list(state.out_edges_by_connector(me, out_conn))
        if internal_edges:
            continue
        # No internal consumer — remove outer feed and connector pair.
        for oe in list(state.in_edges_by_connector(me, in_conn)):
            freed_sources.append(oe.src)
            state.remove_edge(oe)
        me.remove_in_connector(in_conn)
        if out_conn in me.out_connectors:
            me.remove_out_connector(out_conn)

    # Remove any now-isolated outer AccessNodes that were feeding the pruned
    # connector. AccessNodes with other uses stay.
    for src in freed_sources:
        if src in state.nodes() and state.degree(src) == 0 and isinstance(src, nodes.AccessNode):
            state.remove_node(src)


def _route_into_scope(
    state: SDFGState,
    me: nodes.MapEntry,
    outer_access: nodes.AccessNode,
    inner_access: nodes.AccessNode,
    sdfg: SDFG,
) -> None:
    """Add an outer→MapEntry→inner edge carrying ``outer_access``'s data.

    ``inner_access`` stays in place so existing consumers keep their edges.
    """
    data_name = outer_access.data
    # Pick a fresh connector name.
    base = data_name
    idx = 0
    in_conn = f"IN_{base}"
    while in_conn in me.in_connectors:
        idx += 1
        in_conn = f"IN_{base}_{idx}"
    out_conn = "OUT_" + in_conn[len("IN_") :]
    me.add_in_connector(in_conn)
    me.add_out_connector(out_conn)

    desc = sdfg.arrays[data_name]
    state.add_edge(outer_access, None, me, in_conn, Memlet.from_array(data_name, desc))
    state.add_edge(me, out_conn, inner_access, None, Memlet.from_array(data_name, desc))
