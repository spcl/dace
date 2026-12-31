# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A transient that lives inside one map scope and leaves it only through one copy into a slice of an outer array
becomes that slice: every access inside the scope indexes the outer array, strided where the slice is.

``for jk: acc = zeros(NB, NP); acc += ...; zeta[:, jk, :] = acc`` then accumulates into ``zeta[:, jk, :]`` itself,
with no per-iteration transient and no copy. A nested SDFG fed by the transient is restated over the outer array,
its memlets indexed in the outer array's space. The copy is a copy edge or, as canonicalize keeps copies, a copy map
(:func:`copy_map_input`); folding it leaves the slice written out through the scope's exit as any other write.
"""

from dataclasses import dataclass

from dace import SDFG, SDFGState, data, subsets, symbolic
from dace.memlet import Memlet
from dace.sdfg import nodes
from dace.sdfg.dealias import rebase_connector
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.utils import data_in_edges, data_out_edges


def copy_map_input(
    state: SDFGState, exit_node: nodes.MapExit, ordered: bool = False
) -> MultiConnectorEdge[Memlet] | None:
    """The one edge into the copy map that ``exit_node`` closes, from an access node of the data it names, when the
    map's body is one copy tasklet (``_out = _in``, as ``ExpandFillCopy`` leaves a copy) with one input and one
    output; else ``None``. A copy an empty memlet orders is refused, as a caller that removes the map would lose the
    order; ``ordered`` admits it, for a caller that only reads the map."""
    entry = state.entry_node(exit_node)
    body = state.scope_children()[entry]
    tasklets = [n for n in body if isinstance(n, nodes.Tasklet)]
    if len(body) != 2 or len(tasklets) != 1 or tasklets[0].code.as_string.strip() != "_out = _in":
        return None
    if ordered:
        ins, outs = data_in_edges(state, entry), data_out_edges(state, exit_node)
    else:
        ins, outs = state.in_edges(entry), state.out_edges(exit_node)
    if len(ins) != 1 or len(outs) != 1 or outs[0].data.wcr is not None:
        return None
    if not isinstance(ins[0].src, nodes.AccessNode) or ins[0].data.data != ins[0].src.data:
        return None
    return ins[0]


def copies_in_order(
    state: SDFGState, entry: nodes.MapEntry, kept: list[int], shift: list[symbolic.SymbolicType]
) -> bool:
    """Whether the copy map ``entry`` copies element ``e`` of its source to ``e + shift`` in the kept dimensions
    ``kept`` of its destination: each read index plus its shift is the write index of the matching kept dimension."""
    (tasklet,) = [n for n in state.scope_children()[entry] if isinstance(n, nodes.Tasklet)]
    (read,), (write,) = data_in_edges(state, tasklet), data_out_edges(state, tasklet)
    read_at, write_at = read.data.get_src_subset(read, state), write.data.get_dst_subset(write, state)
    if not isinstance(read_at, subsets.Range) or not isinstance(write_at, subsets.Range) or read_at.dims() != len(kept):
        return False
    return all(
        symbolic.simplify(write_at.ranges[dim][0] - read_at.ranges[index][0] - offset) == 0
        and symbolic.simplify(write_at.ranges[dim][1] - read_at.ranges[index][1] - offset) == 0
        for index, (dim, offset) in enumerate(zip(kept, shift, strict=True))
    )


@dataclass
class ScopeCopy:
    """``transient -> exit -> target[subset]``: the one way ``transient`` leaves the scope of ``exit``."""

    transient: str
    edge: MultiConnectorEdge[Memlet]
    exit: nodes.MapExit
    target: nodes.AccessNode
    subset: subsets.Range
    #: The dimensions of ``subset`` the transient spans, in order; the others are single indices.
    kept: list[int]
    #: Where the copied part of the transient begins, per dimension.
    origin: list[symbolic.SymbolicType]
    #: The copy map ``edge`` enters, when the copy is a map and not an edge into ``exit``.
    copy_entry: nodes.MapEntry | None = None


def lift(rng: subsets.Range, found: ScopeCopy) -> subsets.Range:
    """``rng`` of the transient, restated in the target's index space."""
    ranges = list(found.subset.ranges)
    for dim, origin, (begin, end, step) in zip(found.kept, found.origin, rng.ranges, strict=True):
        base = ranges[dim][0]
        ranges[dim] = (base + begin - origin, base + end - origin, step)
    return subsets.Range(ranges)


def rebase_arguments(found: ScopeCopy) -> tuple[subsets.Range | None, dict[int, symbolic.SymbolicType]]:
    """What ``rebase_connector`` needs to restate the transient as the target: where the target's origin sits in the
    transient's coordinates, and the fixed index of every target dimension the transient lacks."""
    shift = [origin - found.subset.ranges[dim][0] for dim, origin in zip(found.kept, found.origin, strict=True)]
    offset = None
    if any(symbolic.simplify(value) != 0 for value in shift):
        offset = subsets.Range([(value, value, 1) for value in shift])
    insert = {dim: found.subset.ranges[dim][0] for dim in range(found.subset.dims()) if dim not in found.kept}
    return offset, insert


def distinct_per_iteration(found: ScopeCopy, entry: nodes.MapEntry) -> bool:
    """Whether every iteration of ``entry`` copies into its own slice: each map parameter is, up to a constant, the
    index of a dimension the copy fixes."""
    fixed = [found.subset.ranges[dim][0] for dim in range(found.subset.dims()) if dim not in found.kept]
    for param in entry.map.params:
        sym = symbolic.pystr_to_symbolic(param)
        if not any(
            (symbolic.pystr_to_symbolic(index) - sym).free_symbols.isdisjoint({sym})
            and sym in symbolic.pystr_to_symbolic(index).free_symbols
            for index in fixed
        ):
            return False
    return True


def scope_copy(state: SDFGState, sdfg: SDFG, name: str, anodes: list[nodes.AccessNode]) -> ScopeCopy | None:
    """The one copy that carries transient ``name`` out of the map scope holding all its access nodes, or ``None``."""
    desc = sdfg.arrays[name]
    if not desc.transient or not isinstance(desc, data.Array) or isinstance(desc, data.View):
        return None
    leaving = [
        e
        for n in anodes
        for e in state.out_edges(n)
        if isinstance(e.dst, (nodes.MapExit, nodes.MapEntry)) and not e.data.is_empty()
    ]
    if len(leaving) != 1:
        return None
    (edge,) = leaving
    # A copy map leaves through the exit its own exit writes into: it stands for an edge into that exit
    copy_entry, into_exit = None, edge
    if isinstance(edge.dst, nodes.MapEntry):
        copy_entry = edge.dst
        copy_exit = state.exit_node(copy_entry)
        if copy_map_input(state, copy_exit) is not edge or not isinstance(
            state.out_edges(copy_exit)[0].dst, nodes.MapExit
        ):
            return None
        into_exit = state.out_edges(copy_exit)[0]
    exit_node = into_exit.dst
    entry = state.entry_node(exit_node)
    # Every access node of the transient sits inside the scope, and only ``edge`` leaves it.
    inner = set(state.scope_subgraph(entry, include_entry=False, include_exit=False).nodes())
    if any(n not in inner for n in anodes) or (copy_entry is not None and copy_entry not in inner):
        return None
    outs = [e for e in state.out_edges(exit_node) if e.src_conn == "OUT_" + into_exit.dst_conn[3:]]
    if len(outs) != 1 or not isinstance(outs[0].dst, nodes.AccessNode) or outs[0].data.wcr is not None:
        return None
    target = outs[0].dst
    tdesc = sdfg.arrays[target.data]
    if target.data == name or isinstance(tdesc, data.View) or not isinstance(tdesc, data.Array):
        return None
    if edge.data.wcr is not None:
        return None
    whole = edge.data.get_src_subset(edge, state)
    subset = into_exit.data.get_dst_subset(into_exit, state) if copy_entry else edge.data.get_dst_subset(edge, state)
    if not isinstance(whole, subsets.Range) or not isinstance(subset, subsets.Range):
        return None
    if any(rng[2] != 1 for rng in (*whole.ranges, *subset.ranges)):
        return None
    if [symbolic.simplify(s) for s in whole.size()] != [symbolic.simplify(s) for s in desc.shape]:
        return None
    kept = [dim for dim, rng in enumerate(subset.ranges) if symbolic.pystr_to_symbolic(rng[1] - rng[0]) != 0]
    if len(kept) != len(desc.shape):
        return None
    if any(symbolic.simplify(subset.size()[dim] - extent) != 0 for dim, extent in zip(kept, desc.shape, strict=True)):
        return None
    found = ScopeCopy(name, edge, exit_node, target, subset, kept, [rng[0] for rng in whole.ranges], copy_entry)
    if not distinct_per_iteration(found, entry):
        return None
    shift = [subset.ranges[dim][0] - origin for dim, origin in zip(kept, found.origin, strict=True)]
    if copy_entry is not None and not copies_in_order(state, copy_entry, kept, shift):
        return None
    # The target is not read or written anywhere else inside the scope, nor read into it
    if any(isinstance(n, nodes.AccessNode) and n.data == target.data for n in inner):
        return None
    if any(not e.data.is_empty() and e.data.data == target.data for e in state.in_edges(entry)):
        return None
    if not restatable(state, found, inner):
        return None
    return found


def nested_uses(state: SDFGState, name: str, inner: set[nodes.Node]) -> list[tuple[nodes.NestedSDFG, str]]:
    """The nested SDFGs in the scope and the connector through which each sees ``name``, each pair once (an in-out
    connector is both an input and an output)."""
    found: list[tuple[nodes.NestedSDFG, str]] = []
    for node in inner:
        if not isinstance(node, nodes.NestedSDFG):
            continue
        found.extend(
            (node, edge.dst_conn)
            for edge in state.in_edges(node)
            if not edge.data.is_empty() and edge.data.data == name
        )
        found.extend(
            (node, edge.src_conn)
            for edge in state.out_edges(node)
            if not edge.data.is_empty() and edge.data.data == name
        )
    return list(dict.fromkeys(found))


def restatable(state: SDFGState, found: ScopeCopy, inner: set[nodes.Node]) -> bool:
    """Whether every nested SDFG fed by the transient can be restated over the target (``rebase_connector``): its
    connector is an array no interstate edge reads, and no symbol the restatement brings in means something else
    inside."""
    for node, conn in nested_uses(state, found.transient, inner):
        desc = node.sdfg.arrays.get(conn)
        if not isinstance(desc, data.Array) or isinstance(desc, data.View):
            return False
        if any(conn in edge.data.free_symbols for edge in node.sdfg.all_interstate_edges()):
            return False
        # rebase_connector brings the target's and the slice's symbols in: none may mean something else inside
        offset, insert = rebase_arguments(found)
        passed = {str(sym) for sym in state.sdfg.arrays[found.target.data].free_symbols}
        passed |= {str(sym) for sym in (offset.free_symbols if offset is not None else ())}
        passed |= {str(sym) for index in insert.values() for sym in symbolic.pystr_to_symbolic(index).free_symbols}
        if any(sym in node.sdfg.arrays or sym in node.sdfg.constants_prop for sym in passed):
            return False
        if any(sym in node.sdfg.symbols and str(node.symbol_mapping.get(sym, sym)) != sym for sym in passed):
            return False
    return True


def drop_copy_map(state: SDFGState, found: ScopeCopy) -> None:
    """Replace the copy map of ``found`` by the edge it stands for: the transient straight into ``found.exit``."""
    copy_exit = state.exit_node(found.copy_entry)
    into_exit = state.out_edges(copy_exit)[0]
    found.edge = state.add_edge(
        found.edge.src,
        found.edge.src_conn,
        found.exit,
        into_exit.dst_conn,
        Memlet(data=found.target.data, subset=found.subset),
    )
    tasklet = next(n for n in state.scope_children()[found.copy_entry] if isinstance(n, nodes.Tasklet))
    state.remove_nodes_from([found.copy_entry, tasklet, copy_exit])
    found.copy_entry = None


def write_through(state: SDFGState, sdfg: SDFG, found: ScopeCopy) -> None:
    """Replace the transient by the target slice inside the scope of ``found.exit``."""
    if found.copy_entry is not None:
        drop_copy_map(state, found)
    entry = state.entry_node(found.exit)
    inner = set(state.scope_subgraph(entry, include_entry=False, include_exit=False).nodes())
    target = found.target.data
    restated = nested_uses(state, found.transient, inner)
    edges = {e for n in inner for e in (*state.in_edges(n), *state.out_edges(n))}
    for edge in edges:
        memlet = edge.data
        if edge is found.edge:
            edge.data = Memlet(data=target, subset=found.subset)
            continue
        if memlet.is_empty():
            continue
        if memlet.data == found.transient:
            memlet.data = target
            memlet.subset = lift(memlet.subset, found)
        elif memlet.other_subset is not None and any(
            isinstance(end, nodes.AccessNode) and end.data == found.transient for end in (edge.src, edge.dst)
        ):
            memlet.other_subset = lift(memlet.other_subset, found)
    for node in inner:
        if isinstance(node, nodes.AccessNode) and node.data == found.transient:
            node.data = target
    # The connectors now hang off the target; restate each as it, its memlets moved into the target's coordinates
    offset, insert = rebase_arguments(found)
    for node, conn in restated:
        if not rebase_connector(node, conn, offset, insert=insert):
            raise RuntimeError(f"connector {conn} of {node.label} could not be restated as {target}")


def write_through_scope_copies(state: SDFGState, sdfg: SDFG, candidates: list[str]) -> list[str]:
    """Fold every candidate transient that :func:`scope_copy` admits into its target slice; the names folded."""
    folded: list[str] = []
    for name in candidates:
        anodes = [n for n in state.data_nodes() if n.data == name]
        if not anodes:
            continue
        found = scope_copy(state, sdfg, name, anodes)
        if found is None:
            continue
        write_through(state, sdfg, found)
        folded.append(name)
    return folded
