# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""One read per element: tasklets that read one array element through one map-entry connector or one access node
read it from a scalar the element is copied into once.

Fusion joins maps that each read ``A[i, j]``, so the fused body reads the element once per former map (cloudsc_tidy's
``zqx_l`` four times). :class:`~dace.transformation.dataflow.DeduplicateAccess` buffers overlapping stencil windows and
checks no write, so it does not fit here."""

import ast
import copy
from typing import Any

from dace import SDFG, Memlet, data, dtypes, symbolic
from dace.sdfg import nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import SDFGState
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.passes.canonicalize.value_forwarding import reachable_nodes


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
    """Whether every write of the read container in the readers' scope runs before ``source`` or after every reader
    (a reader that also writes it counts as after): then one read before all readers sees what each of them saw."""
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
    """The transient scalar ``edge``'s reader copies the element into, when the reader is a copy tasklet
    (``out = in``) whose one output is that scalar, of the element's type, written nowhere else in ``state``."""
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
    return scalar


def merge(sdfg: SDFG, state: SDFGState, reads: list[MultiConnectorEdge[Memlet]]) -> None:
    """Copy the element ``reads`` share into a fresh scalar once, by a tasklet, and point every reader at the scalar.
    A reader that already copies the element into a scalar (a guard's ``y_index = y[i]``) is that copy: the others
    read its scalar, so no copy of a copy is left. A copy that another reader reaches is not reused: that reader
    would read the copy's scalar in a cycle.

    A tasklet, not an access-node copy: a single-element copy stays a tasklet in the canonical form."""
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


def merge_in_state(sdfg: SDFG, state: SDFGState) -> int:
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
                merge(sdfg, state, reads)
                scopes = state.scope_dict()
                merged += 1
    return merged


@transformation.explicit_cf_compatible
class MergeDuplicateReads(ppl.Pass):
    """Read each array element once per state and map iteration: tasklets reading one element through one map-entry
    connector or one access node share one scalar copy of it, unless a write of the container in the readers' scope
    may land between the reads."""

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.AccessNodes | ppl.Modifies.Memlets | ppl.Modifies.Descriptors

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & (ppl.Modifies.AccessNodes | ppl.Modifies.Memlets))

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        merged = 0
        for nested in sdfg.all_sdfgs_recursive():
            for state in nested.states():
                merged += merge_in_state(nested, state)
        return merged or None
