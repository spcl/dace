# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Common subexpressions of one state: duplicate scalar values and duplicate element reads become one."""

import ast
import copy
from typing import Any

from dace import SDFG, Memlet, data, dtypes, graphlib, properties, symbolic
from dace.frontend.python import astutils
from dace.sdfg import nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import SDFGState, is_written
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation as xf
from dace.transformation.passes.canonicalize.value_forwarding import reachable_nodes

# Duplicate values: two single-assignment transient scalars one state computes alike


def write_counts(sdfg: SDFG) -> dict[str, int]:
    """How many access nodes of each container of ``sdfg`` are written."""
    counts: dict[str, int] = {}
    for state in sdfg.states():
        for node in state.data_nodes():
            if is_written(state, node):
                counts[node.data] = counts.get(node.data, 0) + 1
    return counts


def scalar_result(state: SDFGState, tasklet: nodes.Tasklet) -> nodes.AccessNode | None:
    """The access node of the one transient one-element container ``tasklet`` writes, if that is all it writes."""
    outs = state.out_edges(tasklet)
    if len(outs) != 1 or not isinstance(outs[0].dst, nodes.AccessNode) or outs[0].data.is_empty():
        return None
    node = outs[0].dst
    desc = state.sdfg.arrays[node.data]
    if not desc.transient or not isinstance(desc, (data.Scalar, data.Array)) or desc.total_size != 1:
        return None
    if state.in_degree(node) != 1:
        return None
    return node


def code_of_value(tasklet: nodes.Tasklet, connector: str) -> str:
    """The code of ``tasklet``, in Python with its output ``connector`` under one name for every tasklet."""
    if tasklet.language != dtypes.Language.Python:
        return tasklet.code.as_string
    named = astutils.ASTFindReplace({connector: ast.Name(id="<value>")})
    return "\n".join(astutils.unparse(named.visit(astutils.copy_tree(line))) for line in tasklet.code.code)


def computation_key(state: SDFGState, tasklet: nodes.Tasklet, written: set[str]) -> tuple | None:
    """What identifies the value ``tasklet`` computes: its code and its inputs; ``None`` if an input does not come straight from an access node.

    An input the state also writes is identified by its access node: two nodes of it may hold two values.
    """
    inputs = []
    for edge in state.in_edges(tasklet):
        if edge.data.is_empty():
            continue
        if not isinstance(edge.src, nodes.AccessNode):
            return None
        source = edge.src if edge.src.data in written else edge.src.data
        inputs.append((edge.dst_conn, source, str(edge.data.subset), str(edge.data.other_subset)))
    result = state.out_edges(tasklet)[0]
    desc = state.sdfg.arrays[result.dst.data]
    code = code_of_value(tasklet, result.src_conn)
    # A call without any input, ``rand()``, computes no value of its inputs: each one is its own
    if not inputs and "(" in code:
        return None
    return (
        tasklet.language,
        code,
        tuple(sorted(inputs)),
        desc.dtype,
        type(desc).__name__,
    )


def redirect_readers(state: SDFGState, old: nodes.AccessNode, new: nodes.AccessNode) -> None:
    """Every reader of ``old`` reads ``new`` instead, through the same connectors, the memlets renamed."""
    for edge in list(state.out_edges(old)):
        for hop in state.memlet_tree(edge):
            if hop.data.data == old.data:
                hop.data.data = new.data
        state.add_edge(new, edge.src_conn, edge.dst, edge.dst_conn, edge.data)
        state.remove_edge(edge)


def names_read_by_control_flow(sdfg: SDFG) -> set[str]:
    """The names the interstate edges and region conditions of ``sdfg`` read."""
    names: set[str] = set()
    for edge in sdfg.all_interstate_edges():
        names |= edge.data.free_symbols
    for region in sdfg.all_control_flow_regions():
        names |= region.used_symbols(all_symbols=True, with_contents=False)
    return names


def read_only_after_a_store(sdfg: SDFG, name: str) -> bool:
    """Whether every read of ``name`` takes the value a tasklet stores, always, into the node it reads."""
    for state in sdfg.states():
        for node in state.data_nodes():
            if node.data != name or all(e.data.is_empty() for e in state.out_edges(node)):
                continue
            stores = [e for e in state.in_edges(node) if not e.data.is_empty()]
            if len(stores) != 1 or not isinstance(stores[0].src, nodes.Tasklet):
                return False
            if stores[0].data.dynamic or stores[0].data.wcr is not None:
                return False
    return True


def drop_unread_constants(sdfg: SDFG, writes: dict[str, int]) -> int:
    """Remove the constants stored into a transient scalar that no read can see; returns how many."""
    control = names_read_by_control_flow(sdfg)
    scalars = {
        name
        for name, count in writes.items()
        if count > 1 and name not in control and sdfg.arrays[name].transient and sdfg.arrays[name].total_size == 1
    }
    scalars = {name for name in sorted(scalars) if read_only_after_a_store(sdfg, name)}
    dropped = 0
    for state in sdfg.states():
        for node in list(state.data_nodes()):
            if node.data not in scalars or state.in_degree(node) != 1:
                continue
            if any(not e.data.is_empty() for e in state.out_edges(node)):
                continue
            tasklet = state.in_edges(node)[0].src
            if not isinstance(tasklet, nodes.Tasklet) or state.out_degree(tasklet) != 1:
                continue
            if tasklet.has_side_effects(sdfg) or any(not e.data.is_empty() for e in state.in_edges(tasklet)):
                continue
            # What ran before the constant still runs before what followed it
            for before in state.in_edges(tasklet):
                for after in state.out_edges(node):
                    state.add_nedge(before.src, after.dst, Memlet())
            state.remove_node(tasklet)
            state.remove_node(node)
            writes[node.data] -= 1
            dropped += 1
    return dropped


def reads_follow_write(state: SDFGState, written: nodes.AccessNode) -> bool:
    """Whether every other access node of ``written``'s container in ``state`` runs after it: none reads an older value."""
    return all(
        graphlib.has_path(state.nx, written, node)
        for node in state.data_nodes()
        if node.data == written.data and node is not written
    )


def merge_duplicate_values(sdfg: SDFG, state: SDFGState, writes: dict[str, int]) -> dict[str, str]:
    """Merge the duplicate scalar computations of ``state``; returns the kept container of each one that went.

    Other states, conditions and interstate edges may still name a merged container: the caller renames those.
    """
    written = {n.data for n in state.data_nodes() if is_written(state, n)}
    scope = state.scope_dict()
    first: dict[tuple, tuple[nodes.Tasklet, nodes.AccessNode]] = {}
    merged: dict[str, str] = {}
    for tasklet in [n for n in state.nodes() if isinstance(n, nodes.Tasklet)]:
        result = scalar_result(state, tasklet)
        if result is None or writes.get(result.data, 0) != 1:
            continue
        key = computation_key(state, tasklet, written - {result.data})
        if key is None:
            continue
        key = (scope[tasklet], *key)
        if key not in first:
            first[key] = (tasklet, result)
            continue
        kept_tasklet, kept = first[key]
        # A read ahead of either write sees the older value, which the other container need not hold by then
        if not (reads_follow_write(state, kept) and reads_follow_write(state, result)):
            continue
        # The kept value must be ready no later than the merged one was: its ordering predecessors join the kept one
        extra = {e.src for e in state.in_edges(tasklet) if e.data.is_empty()} - {
            e.src for e in state.in_edges(kept_tasklet) if e.data.is_empty()
        }
        if any(graphlib.has_path(state.nx, kept_tasklet, source) for source in extra):
            continue
        for source in extra:
            state.add_nedge(source, kept_tasklet, Memlet())
        redirect_readers(state, result, kept)
        inputs = [e.src for e in state.in_edges(tasklet)]
        state.remove_node(tasklet)
        state.remove_node(result)
        for node in dict.fromkeys(inputs):
            if state.degree(node) == 0:
                state.remove_node(node)
        sdfg.remove_data(result.data, validate=False)
        merged[result.data] = kept.data
    return merged


# Duplicate reads: tasklets reading one element through one connector share one scalar copy


def mergeable(sdfg: SDFG, edge: MultiConnectorEdge[Memlet]) -> bool:
    """Whether ``edge`` is a plain read of one element of a non-view array by a tasklet."""
    memlet = edge.data
    if not isinstance(edge.dst, nodes.Tasklet) or memlet.is_empty() or memlet.dynamic or memlet.wcr is not None:
        return False
    desc = sdfg.arrays[memlet.data]
    if not isinstance(desc, data.Array) or isinstance(desc, data.View):
        return False
    return symbolic.equal(memlet.subset.num_elements(), 1) is True


def in_scope(scopes: dict, node: nodes.Node, scope: nodes.EntryNode | None) -> bool:
    """Whether ``node`` lies in ``scope`` or a scope nested in it (``None`` is the whole state)."""
    parent = scopes[node]
    while parent is not None and parent is not scope:
        parent = scopes[parent]
    return parent is scope


def reads_precede_writes(
    state: SDFGState, source: nodes.Node, reads: list[MultiConnectorEdge[Memlet]], scopes: dict
) -> bool:
    """Whether every write of the read container in the readers' scope runs before ``source`` or after every reader (a reader that also writes it counts as after): then one read before all readers sees what each of them saw."""
    name = reads[0].data.data
    scope = source if isinstance(source, nodes.EntryNode) else scopes[source]
    before = reachable_nodes(state, source, forward=False) | {source}
    after = [reachable_nodes(state, edge.dst) | {edge.dst} for edge in reads]
    for node in state.nodes():
        if node is source or node in before or not in_scope(scopes, node, scope):
            continue
        for edge in state.out_edges(node):
            if edge.data.is_empty():
                continue
            path = state.memlet_path(edge)
            target, origin = path[-1].dst, path[0].src
            # The container passed through a scope entry into an access node of its own is read, not written
            if len(path) > 1 and isinstance(origin, nodes.AccessNode) and origin.data == name:
                continue
            if isinstance(target, nodes.AccessNode) and target.data == name:
                if not all(node in later for later in after):
                    return False
    return True


def copied_scalar(sdfg: SDFG, state: SDFGState, edge: MultiConnectorEdge[Memlet]) -> nodes.AccessNode | None:
    """The transient scalar ``edge``'s reader copies the element into, when the reader is a copy tasklet (``out = in``) whose one output is that scalar, of the element's type, written nowhere else in ``state``."""
    tasklet = edge.dst
    code = tasklet.code.code if tasklet.code.language == dtypes.Language.Python else None
    if not isinstance(code, list) or len(code) != 1 or not isinstance(code[0], ast.Assign):
        return None
    target, value = code[0].targets, code[0].value
    if len(target) != 1 or not isinstance(target[0], ast.Name) or not isinstance(value, ast.Name):
        return None
    if value.id != edge.dst_conn or len(tasklet.in_connectors) != 1 or state.out_degree(tasklet) != 1:
        return None
    out = state.out_edges(tasklet)[0]
    scalar = out.dst
    if out.src_conn != target[0].id or not isinstance(scalar, nodes.AccessNode) or state.in_degree(scalar) != 1:
        return None
    desc = sdfg.arrays[scalar.data]
    if not desc.transient or desc.total_size != 1 or desc.dtype != sdfg.arrays[edge.data.data].dtype:
        return None
    if any(n.data == scalar.data and n is not scalar and is_written(state, n) for n in state.data_nodes()):
        return None
    return scalar


def merge_reads(sdfg: SDFG, state: SDFGState, reads: list[MultiConnectorEdge[Memlet]]) -> None:
    """Copy the element ``reads`` share into a fresh scalar once, by a tasklet, and point every reader at the scalar."""
    for edge in reads:
        scalar = copied_scalar(sdfg, state, edge)
        if scalar is None or any(edge.dst in reachable_nodes(state, other.dst) for other in reads if other is not edge):
            continue
        for other in reads:
            if other is not edge:
                state.add_edge(scalar, None, other.dst, other.dst_conn, Memlet(data=scalar.data, subset="0"))
                state.remove_edge(other)
        return
    first = reads[0]
    desc = sdfg.arrays[first.data.data]
    name = sdfg.add_scalar(f"{first.data.data}_read", desc.dtype, transient=True, find_new_name=True)[0]
    scalar = state.add_access(name)
    load = state.add_tasklet(f"read_{first.data.data}", {"__in"}, {"__out"}, "__out = __in")
    state.add_edge(
        first.src, first.src_conn, load, "__in", Memlet(data=first.data.data, subset=copy.deepcopy(first.data.subset))
    )
    state.add_edge(load, "__out", scalar, None, Memlet(data=name, subset="0"))
    for edge in reads:
        state.add_edge(scalar, None, edge.dst, edge.dst_conn, Memlet(data=name, subset="0"))
        state.remove_edge(edge)


def merge_duplicate_reads(sdfg: SDFG, state: SDFGState) -> int:
    """Merge the duplicate element reads out of every map entry and access node of ``state``; returns the count."""
    merged = 0
    scopes = state.scope_dict()
    for source in list(state.nodes()):
        if not isinstance(source, (nodes.MapEntry, nodes.AccessNode)):
            continue
        groups: dict[tuple[str | None, str, str], list[MultiConnectorEdge[Memlet]]] = {}
        for edge in state.out_edges(source):
            if mergeable(sdfg, edge):
                groups.setdefault((edge.src_conn, edge.data.data, str(edge.data.subset)), []).append(edge)
        for reads in groups.values():
            if len(reads) > 1 and reads_precede_writes(state, source, reads, scopes):
                merge_reads(sdfg, state, reads)
                scopes = state.scope_dict()
                merged += 1
    return merged


@properties.make_properties
@xf.explicit_cf_compatible
class EliminateCommonSubexpressions(ppl.Pass):
    """Merge what one state computes or reads twice.

    ``values``: two single-assignment transient scalars computed alike from the same input values become one.
    ``reads``: tasklets reading one array element through one map-entry connector or one access node share one scalar
    copy of it, unless a write of the container in the readers' scope may land between the reads.
    """

    CATEGORY: str = "Canonicalization"

    values = properties.Property(dtype=bool, default=True, desc="Merge duplicate scalar values")
    reads = properties.Property(dtype=bool, default=True, desc="Merge duplicate element reads")

    def __init__(self, values: bool = True, reads: bool = True):
        super().__init__()
        self.values = values
        self.reads = reads

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes | ppl.Modifies.Edges | ppl.Modifies.Descriptors | ppl.Modifies.Memlets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return self.reads and bool(modified & (ppl.Modifies.AccessNodes | ppl.Modifies.Memlets))

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        merged = 0
        for sd in sdfg.all_sdfgs_recursive():
            writes = write_counts(sd) if self.values else {}
            renames: dict[str, str] = {}
            if self.values:
                merged += drop_unread_constants(sd, writes)
            for state in sd.states():
                # Cheapest test first: a value merge needs two tasklets
                if self.values and sum(isinstance(n, nodes.Tasklet) for n in state.nodes()) >= 2:
                    renames.update(merge_duplicate_values(sd, state, writes))
                if self.reads:
                    merged += merge_duplicate_reads(sd, state)
            if renames:
                sd.replace_dict(renames, replace_keys=False)
                merged += len(renames)
        return merged or None
