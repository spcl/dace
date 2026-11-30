# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Common-subexpression elimination of loop-invariant scalars: two tasklets of one state that compute the same code
from the same unwritten inputs into two single-assignment transient scalars compute the same value, so the second
scalar's readers read the first one and the second computation goes.

A kernel that repeats a statement for a remainder block (``-kappa`` once per block and once for the tail) leaves one
such scalar per copy; merged, the copies of the block body that read them become equal, and a join can fuse them.
"""

from typing import Any

from dace import SDFG, data, graphlib, properties
from dace.memlet import Memlet
from dace.sdfg import nodes
from dace.sdfg.state import SDFGState
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation as xf


def access_counts(sdfg: SDFG) -> tuple[dict[str, int], set[str]]:
    """How many access nodes each container of ``sdfg`` has, and the names its interstate edges and regions read."""
    counts: dict[str, int] = {}
    for state in sdfg.states():
        for node in state.data_nodes():
            counts[node.data] = counts.get(node.data, 0) + 1
    names: set[str] = set()
    for edge in sdfg.all_interstate_edges():
        names |= edge.data.free_symbols
    for region in sdfg.all_control_flow_regions():
        names |= region.used_symbols(all_symbols=True, with_contents=False)
    return counts, names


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


def computation_key(state: SDFGState, tasklet: nodes.Tasklet, written: set[str]) -> tuple | None:
    """What identifies the value ``tasklet`` computes: its code and its inputs, none of them written in the state;
    ``None`` if an input is written in the state or does not come straight from an access node."""
    inputs = []
    for edge in state.in_edges(tasklet):
        if edge.data.is_empty():
            continue
        if not isinstance(edge.src, nodes.AccessNode) or edge.data.data in written:
            return None
        inputs.append((edge.dst_conn, edge.data.data, str(edge.data.subset), str(edge.data.other_subset)))
    desc = state.sdfg.arrays[state.out_edges(tasklet)[0].dst.data]
    return (tasklet.language, tasklet.code.as_string, tuple(sorted(inputs)), desc.dtype, type(desc).__name__)


def redirect_readers(state: SDFGState, old: nodes.AccessNode, new: nodes.AccessNode) -> None:
    """Every reader of ``old`` reads ``new`` instead, through the same connectors, the memlets renamed."""
    for edge in list(state.out_edges(old)):
        for hop in state.memlet_tree(edge):
            if hop.data.data == old.data:
                hop.data.data = new.data
        state.add_edge(new, edge.src_conn, edge.dst, edge.dst_conn, edge.data)
        state.remove_edge(edge)


def merge_state(sdfg: SDFG, state: SDFGState, counts: dict[str, int], interstate: set[str]) -> int:
    """Merge the duplicate scalar computations of ``state``; returns how many went."""
    written = {n.data for n in state.data_nodes() if state.in_degree(n) > 0}
    scope = state.scope_dict()
    first: dict[tuple, tuple[nodes.Tasklet, nodes.AccessNode]] = {}
    merged = 0
    for tasklet in [n for n in state.nodes() if isinstance(n, nodes.Tasklet)]:
        result = scalar_result(state, tasklet)
        if result is None or counts.get(result.data, 0) != 1 or result.data in interstate:
            continue
        key = computation_key(state, tasklet, written - {result.data})
        if key is None:
            continue
        key = (scope[tasklet], *key)
        if key not in first:
            first[key] = (tasklet, result)
            continue
        kept_tasklet, kept = first[key]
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
        merged += 1
    return merged


@properties.make_properties
@xf.explicit_cf_compatible
class MergeDuplicateScalars(ppl.Pass):
    """Merge two single-assignment transient scalars one state computes alike from the same unwritten inputs."""

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes | ppl.Modifies.Edges | ppl.Modifies.Descriptors | ppl.Modifies.Memlets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, _: dict[str, Any]) -> int | None:
        """Merge in every state of every SDFG."""
        total = 0
        for sd in sdfg.all_sdfgs_recursive():
            counts, interstate = access_counts(sd)
            for state in sd.states():
                # Cheapest test first: a merge needs two tasklets
                if sum(isinstance(n, nodes.Tasklet) for n in state.nodes()) < 2:
                    continue
                total += merge_state(sd, state, counts, interstate)
        return total or None


__all__ = ["MergeDuplicateScalars"]
