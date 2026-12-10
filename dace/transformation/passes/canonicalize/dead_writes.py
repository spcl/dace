# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Drop the writes nothing reads before a later write replaces them.

:class:`DeadWriteElimination` is the one pass: the covered writes of this module (:class:`DeadOverwrittenWrites`),
the dataflow that only fed them, then the dead fills
:class:`~dace.transformation.passes.canonicalize.dead_stores.EliminateDeadStores` drops (a partial fill, a fill
map, a fill the control flow after it or every loop iteration overwrites).

**Covered writes.** Drop a write that later writes in its state overwrite whole before anything reads it.

``tmp[:] = a * 3; tmp[1:] = a[1:] + 1; tmp[0] = 7.0; b[:] = tmp`` keeps the first map once state fusion has put the
three statements in one state: its access node of ``tmp`` passes nothing on (only ordering edges leave it), and the
access node after it takes ``tmp[1:N]`` and ``tmp[0]``, which together cover ``tmp[0:N]``.
:class:`~dace.transformation.passes.canonicalize.dead_stores.EliminateDeadStores` drops such a write only when it is a
fill overwritten by one map.

The write into access node ``w`` of array ``X`` (a transient or a program argument, which DaCe takes for unaliased) is
dead when, in its state:

* ``w`` passes no data on: every edge out of it is an empty ordering edge;
* one access node ``k`` of ``X`` reachable from ``w`` takes writes, none of them WCR, dynamic or from a library node
  (a ``Reduce`` without identity folds onto its output), that together cover every subset written into ``w`` (:func:`~dace.transformation.passes.scalar_fission.subsets_cover`);
* every other access node of ``X`` in the state is upstream of ``w`` or reachable from ``k``.

Inside a map body the writes reach the map's exit with no access node between them (``t[:] = 2 * a[i];
t[0:2] = ...; t[2:4] = ...; b[i] = t`` once ``t`` is forwarded into ``b``): there a direct child ``w`` of the body, an
inner map or a tasklet, writes ``X`` through the exit, and goes when a direct child ``v`` reachable from ``w`` writes
elements of ``X`` that cover it, the body reads ``X`` nowhere, and ``w`` writes nothing else and only computes
(tasklets without side effects and maps). ``v``'s elements are taken exactly from its leaf memlets, not from the
propagated memlet, which may span more than ``v`` writes.

The dead write moves to a fresh transient nothing reads, which
:class:`~dace.transformation.passes.dead_dataflow_elimination.DeadDataflowElimination` then removes with the dataflow
that only fed it. The ordering edges out of ``w`` stay, so every order they gave still holds.
"""

from typing import Any

from dace import SDFG, data, subsets, symbolic
from dace.memlet import Memlet
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import SDFGState
from dace.sdfg.utils import data_in_edges, data_out_edges
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.passes.canonicalize.value_forwarding import reachable_nodes
from dace.transformation.passes.dead_dataflow_elimination import DeadDataflowElimination
from dace.transformation.passes.scalar_fission import subsets_cover

__all__ = [
    "DeadOverwrittenWrites",
    "DeadWriteElimination",
    "computes_only",
    "dead_overwritten_writes",
    "dead_scope_writes",
    "drop_writer",
    "exact_writes",
    "overwriter",
    "overwritten_in_scope",
]


def overwriter(state: SDFGState, written: nodes.AccessNode) -> nodes.AccessNode | None:
    """The access node whose writes overwrite all ``written`` takes before anything reads it, or ``None``."""
    name = written.data
    if any(not edge.data.is_empty() for edge in state.out_edges(written)):
        return None
    incoming = [edge for edge in state.in_edges(written) if not edge.data.is_empty()]
    # A nested SDFG's write goes only with the nest's own stores, which this rule does not reach: dropping its output
    # connector alone leaves the nest writing a container it was given as input only (CloudSC's zfrzmax)
    if any(isinstance(state.memlet_path(edge)[0].src, nodes.NestedSDFG) for edge in incoming):
        return None
    writes = [edge.data.get_dst_subset(edge, state) for edge in incoming]
    if not writes or any(subset is None for subset in writes):
        return None
    after = reachable_nodes(state, written)
    before = reachable_nodes(state, written, forward=False)
    others = [n for n in state.data_nodes() if n.data == name and n is not written]
    for node in others:
        if node not in after:
            continue
        edges = [edge for edge in state.in_edges(node) if not edge.data.is_empty()]
        if any(edge.data.wcr is not None or edge.data.dynamic for edge in edges):
            continue
        # A library node may read its output with no edge saying so: a Reduce without identity folds onto it
        if any(isinstance(state.memlet_path(edge)[0].src, nodes.LibraryNode) for edge in edges):
            continue
        # What the writes cover for sure: a map's propagated memlet only bounds them (``aa[i, i]`` under ``map[i]``
        # propagates to ``aa[0:N, 0:N]``), so a map counts by its leaf memlets (``exact_writes``)
        cover: list[subsets.Range] = []
        for edge in edges:
            if isinstance(edge.src, nodes.MapExit):
                boxes = exact_writes(state, edge.src, name)
                cover += boxes or []
            elif isinstance(edge.src, nodes.Tasklet):
                cover += exact_writes(state, edge.src, name) or []
            elif isinstance(edge.src, nodes.AccessNode):
                subset = edge.data.get_dst_subset(edge, state)
                if isinstance(subset, subsets.Range):
                    cover.append(subset)
        if not cover or not all(subsets_cover(cover, subset, symbolic.Facts.none()) for subset in writes):
            continue
        later = reachable_nodes(state, node)
        if all(other is node or other in before or other in later for other in others):
            return node
    return None


def exact_writes(state: SDFGState, writer: nodes.Node, name: str) -> list[subsets.Range] | None:
    """The elements of ``name`` ``writer`` (a tasklet, or the exit of a one-level map of tasklets) writes for sure,
    as boxes, or ``None`` when its memlets do not say exactly."""
    if isinstance(writer, nodes.Tasklet):
        leaves = [edge for edge in state.out_edges(writer) if edge.data.data == name]
        params: dict[str, Any] = {}
    else:
        entry = state.entry_node(writer)
        leaves = [edge for edge in state.in_edges(writer) if edge.data.data == name]
        if any(not isinstance(edge.src, nodes.Tasklet) for edge in leaves):
            return None
        params = {p: r for p, r in zip(entry.map.params, entry.map.range) if r[2] == 1}
        if len(params) != len(entry.map.params):
            return None
    boxes = []
    for edge in leaves:
        if edge.data.dynamic or edge.data.wcr is not None or not isinstance(edge.data.subset, subsets.Range):
            return None
        # A store through an index array (``x[idx[i]]``) takes all of ``x`` with volume 1: it only bounds the store
        if edge.data.volume != edge.data.subset.num_elements():
            return None
        ranges = []
        used: list[str] = []
        for begin, end, step in edge.data.subset.ranges:
            named = [
                str(s) for s in symbolic.free_symbols_and_functions(begin) | symbolic.free_symbols_and_functions(end)
            ]
            inner = [p for p in named if p in params]
            if not inner:
                ranges.append((begin, end, step))
                continue
            if len(inner) != 1 or begin != end or inner[0] in used:
                return None
            param = inner[0]
            offset = symbolic.simplify(begin - symbolic.pystr_to_symbolic(param))
            if param in {str(s) for s in symbolic.free_symbols_and_functions(offset)}:
                return None
            low, high, _ = params[param]
            used.append(param)
            ranges.append((low + offset, high + offset, 1))
        boxes.append(subsets.Range(ranges))
    return boxes or None


def computes_only(state: SDFGState, writer: nodes.Node) -> list[nodes.Node] | None:
    """The nodes of ``writer``'s computation (the tasklet, or its map scope) when they are side-effect free
    tasklets and maps only, else ``None``."""
    if isinstance(writer, nodes.Tasklet):
        found: list[nodes.Node] = [writer]
    else:
        found = list(state.scope_subgraph(state.entry_node(writer)).nodes())
    for node in found:
        if isinstance(node, nodes.Tasklet):
            if node.has_side_effects(state.sdfg):
                return None
        elif not isinstance(node, (nodes.MapEntry, nodes.MapExit)):
            return None
    return found


def overwritten_in_scope(state: SDFGState, entry: nodes.MapEntry, writer: nodes.Node) -> bool:
    """Whether a direct child of ``entry``'s body reachable from ``writer`` covers what ``writer`` writes through the
    body's exit (module docstring)."""
    exit_node = state.exit_node(entry)
    outs = [edge for edge in state.out_edges(writer) if not edge.data.is_empty()]
    if not outs or any(edge.dst is not exit_node for edge in outs):
        return False
    names = {edge.data.data for edge in outs}
    if len(names) != 1:
        return False
    (name,) = names
    if any(edge.data.data == name for edge in state.in_edges(entry)):
        return False
    body = state.scope_subgraph(entry).nodes()
    if any(isinstance(node, nodes.AccessNode) and node.data == name for node in body):
        return False
    if computes_only(state, writer) is None:
        return False
    written = [edge.data.subset for edge in outs]
    scope = state.scope_dict()
    after = reachable_nodes(state, writer)
    for other in state.in_edges(exit_node):
        later = other.src
        if (
            later is writer
            or later not in after
            or scope.get(later) is not entry
            and not (isinstance(later, nodes.MapExit) and scope.get(state.entry_node(later)) is entry)
        ):
            continue
        boxes = exact_writes(state, later, name)
        if boxes is not None and all(subsets_cover(boxes, subset, symbolic.Facts.none()) for subset in written):
            return True
    return False


def drop_writer(state: SDFGState, writer: nodes.Node) -> None:
    """Remove ``writer``'s computation, keeping every order it gave and pruning the connectors it alone used."""
    found = computes_only(state, writer)
    head = writer if isinstance(writer, nodes.Tasklet) else state.entry_node(writer)
    state.keep_order_through(found)
    edges: list[MultiConnectorEdge[Memlet]] = data_in_edges(state, head)
    edges += data_out_edges(state, writer)
    for edge in edges:
        sdutil.remove_edge_and_dangling_path(state, edge)
    state.remove_nodes_from([node for node in found if node in state.nodes()])


def dead_scope_writes(state: SDFGState) -> int:
    """Drop every map-body write a later write of the same body covers (module docstring); returns how many."""
    dropped = 0
    changed = True
    while changed:
        changed = False
        for entry in [n for n in state.nodes() if isinstance(n, nodes.MapEntry)]:
            exit_node = state.exit_node(entry)
            for edge in list(state.in_edges(exit_node)):
                writer = edge.src
                if not isinstance(writer, (nodes.Tasklet, nodes.MapExit)) or writer is exit_node:
                    continue
                if overwritten_in_scope(state, entry, writer):
                    drop_writer(state, writer)
                    dropped += 1
                    changed = True
                    break
            if changed:
                break
    return dropped


def dead_overwritten_writes(sdfg: SDFG, state: SDFGState) -> int:
    """Move every dead write of ``state`` (module docstring) to a fresh transient; returns how many moved."""
    moved = 0
    for written in list(state.data_nodes()):
        desc = sdfg.arrays[written.data]
        # A program argument too: the later writes are the ones the caller sees, and DaCe arguments do not alias
        if isinstance(desc, data.View) or type(desc) is not data.Array:
            continue
        if overwriter(state, written) is None:
            continue
        name = written.data
        clone = desc.clone()
        clone.transient = True
        dead = sdfg.add_datadesc(f"{name}_overwritten", clone, find_new_name=True)
        for edge in state.in_edges(written):
            for tree_edge in state.memlet_tree(edge):
                if tree_edge.data.data == name:
                    tree_edge.data.data = dead
        written.data = dead
        moved += 1
    return moved


@transformation.explicit_cf_compatible
class DeadOverwrittenWrites(ppl.Pass):
    """Move each write a later write of its state overwrites whole, unread, to a transient nothing reads."""

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes | ppl.Modifies.Memlets | ppl.Modifies.Descriptors

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & (ppl.Modifies.AccessNodes | ppl.Modifies.Memlets | ppl.Modifies.States))

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        moved = 0
        for nested in sdfg.all_sdfgs_recursive():
            for state in nested.states():
                moved += dead_overwritten_writes(nested, state) + dead_scope_writes(state)
        return moved or None


@transformation.explicit_cf_compatible
class DeadWriteElimination(ppl.Pass):
    """Drop every dead write (module docstring): covered writes and the dataflow that fed them, then dead fills."""

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & (ppl.Modifies.Nodes | ppl.Modifies.Memlets | ppl.Modifies.States))

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        # WHY lazy: dead_stores reuses this module's overwritten-write matchers (overwriter,
        # overwritten_in_scope, drop_writer) until 11-S1 moves them, so a top-level import would cycle.
        from dace.transformation.passes.canonicalize.dead_stores import EliminateDeadStores

        # A Pipeline: DeadDataflowElimination's reachability dependency resolves only there
        covered = ppl.Pipeline([DeadOverwrittenWrites(), DeadDataflowElimination()]).apply_pass(sdfg, {})
        fills = EliminateDeadStores().apply_pass(sdfg, {})
        dropped = len(covered or {}) + (fills or 0)
        return dropped or None
