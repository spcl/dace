# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Shrink a transient that only ever lives inside one map body down to the box that body touches.

A transient a map only hands to the nested SDFG of its body, one element per iteration (``on[lane]`` under
``map[lane]``), is private to each iteration: it moves into that nested SDFG as a one-element transient. One slice
per iteration (``t[b, 0:K, 0:N]`` under a host ``map[b]``) moves in the same way as the body's ``(K, N)`` descriptor:
each thread keeps one block's slice, not every block's (cloudsc_monolith's temporaries)."""

import re
from typing import Any

from dace import SDFG, SDFGState, data, dtypes, properties, subsets, symbolic
from dace.memlet import Memlet
from dace.optionals import required
from dace.ordered import OrderedSet
from dace.sdfg import graph as gr
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.scope import is_devicelevel_gpu
from dace.sdfg.state import LoopRegion
from dace.sdfg.utils import enclosing_loops
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.dataflow.redundant_array import same_extent

#: Storages whose buffer is a plain allocation this pass may resize.
RESIZABLE_STORAGE: tuple[dtypes.StorageType, ...] = (
    dtypes.StorageType.Default,
    dtypes.StorageType.CPU_Heap,
    dtypes.StorageType.Register,
)


def code_text(block: Any) -> str:
    """Every code string a CodeBlock-like property can carry, concatenated."""
    if block is None:
        return ""
    if isinstance(block, properties.CodeBlock):
        # A Python block holds an AST, whose ``str`` abbreviates every nested name to ``Name(...)``
        return block.as_string
    code = block
    if isinstance(code, str):
        return code
    if isinstance(code, (list, tuple)):
        return "\n".join(str(c) for c in code)
    return str(code)


def named_in_text(sdfg: SDFG, name: str, code: dict[int, str]) -> bool:
    """Whether ``name`` appears as a word in code a structural walk cannot see."""
    if id(sdfg) not in code:
        texts = [code_text(sdfg.init_code), code_text(sdfg.exit_code)]
        for state in sdfg.states():
            texts += [code_text(n.code) for n in state.nodes() if isinstance(n, nodes.Tasklet)]
        for edge in sdfg.all_interstate_edges():
            texts.append(code_text(edge.data.condition))
            texts += [code_text(a) for a in edge.data.assignments.values()]
        code[id(sdfg)] = "\n".join(texts)
    return re.search(rf"\b{re.escape(name)}\b", code[id(sdfg)]) is not None


#: Per descriptor name, each state naming it with the edges and the access nodes that do.
Uses = dict[str, list[tuple[SDFGState, list[gr.MultiConnectorEdge[Memlet]], list[nodes.AccessNode]]]]


def uses_by_name(sdfg: SDFG) -> Uses:
    """Every state of ``sdfg`` per descriptor it names, read once: the pass renames nothing."""
    uses: Uses = {}
    for state in sdfg.states():
        here: dict[str, tuple[list[gr.MultiConnectorEdge[Memlet]], list[nodes.AccessNode]]] = {}
        for edge in state.edges():
            if edge.data.data is not None:
                here.setdefault(edge.data.data, ([], []))[0].append(edge)
        for node in state.data_nodes():
            here.setdefault(node.data, ([], []))[1].append(node)
        for name, (edges, nodes_here) in here.items():
            uses.setdefault(name, []).append((state, edges, nodes_here))
    return uses


def map_local_accesses(uses: Uses, name: str) -> tuple[SDFGState, list[gr.MultiConnectorEdge[Memlet]]] | None:
    """The state and edges of ``name`` when every access to it sits strictly inside ONE map body."""
    if len(uses.get(name, ())) != 1:
        return None
    ((state, edges, nodes_here),) = uses[name]
    sdict = state.scope_dict()
    scopes = {sdict[n] for n in nodes_here}
    scopes.update(sdict[e.src] for e in edges)
    scopes.update(sdict[e.dst] for e in edges)
    if len(scopes) != 1 or not isinstance(next(iter(scopes)), nodes.MapEntry):
        return None
    if named_by_other_side(state, name):
        return None
    return state, edges


def named_by_other_side(state: SDFGState, name: str) -> bool:
    """Whether an edge at an access node of ``name`` in ``state`` is a copy whose memlet names the other container: its
    subset of ``name`` is implicit or an ``other_subset``, out of what the box is read from and what is rewritten."""
    return any(
        e.data.data != name and not e.data.is_empty()
        for node in state.data_nodes()
        if node.data == name
        for e in state.all_edges(node)
    )


def uniform_subset(edges: list[gr.MultiConnectorEdge[Memlet]], name: str | None = None) -> subsets.Range | None:
    """The one subset every edge in ``edges`` reads or writes, or ``None`` when they disagree. With ``name``, a copy
    named by the other container contributes its other subset, the one of ``name``."""
    shared: subsets.Range | None = None
    for edge in edges:
        memlet = edge.data
        subset = memlet.subset
        if name is not None and memlet.data != name:
            subset = memlet.other_subset
        # A dynamic memlet names the box all the same: only how often it is touched is unknown.
        elif memlet.other_subset is not None:
            return None
        if memlet.wcr is not None or not isinstance(subset, subsets.Range):
            return None
        if shared is None:
            shared = subset
        elif not same_extent(subset, shared):
            return None
    return shared


def map_body_accesses(
    uses: Uses, name: str
) -> tuple[SDFGState, list[gr.MultiConnectorEdge[Memlet]], OrderedSet[str]] | None:
    """The state and edges of ``name`` when its access nodes sit in ONE map body and every edge naming it lies in that
    body or in a map nested in it, with the symbols those nested maps define."""
    if len(uses.get(name, ())) != 1:
        return None
    ((state, edges, nodes_here),) = uses[name]
    sdict = state.scope_dict()
    body = sdict[nodes_here[0]] if nodes_here else None
    if not isinstance(body, nodes.MapEntry) or any(sdict[n] is not body for n in nodes_here):
        return None
    if named_by_other_side(state, name):
        return None

    def inside(node: nodes.Node) -> bool:
        scope = sdict[node]
        while scope is not None and scope is not body:
            scope = sdict[scope]
        return scope is body

    body_exit = state.exit_node(body)
    for edge in edges:
        for node in (edge.src, edge.dst):
            if node is body_exit or isinstance(node, nodes.NestedSDFG) or not inside(node):
                return None
            # A View keeps the strides it was given, which a resized buffer no longer has
            if isinstance(node, nodes.AccessNode) and isinstance(node.desc(state.sdfg), data.View):
                return None
    defined: OrderedSet[str] = OrderedSet()
    for node in state.nodes():
        if isinstance(node, nodes.EntryNode) and node is not body and inside(node):
            if not isinstance(node, nodes.MapEntry):
                return None
            defined.update(node.map.params)
            defined.update(c for c in node.in_connectors if not c.startswith("IN_"))
    return state, edges, defined


def shared_dimensions(
    edges: list[gr.MultiConnectorEdge[Memlet]], defined: OrderedSet[str]
) -> list[tuple | None] | None:
    """Per dimension, the range every edge names when it is one unit-step range through symbols outside ``defined``,
    else ``None`` (the dimension stays whole); ``None`` overall when an edge is a copy or no dimension is shared."""
    shared: list[tuple | None] | None = None
    for edge in edges:
        memlet = edge.data
        if memlet.other_subset is not None or not isinstance(memlet.subset, subsets.Range):
            return None
        ranges = memlet.subset.ranges
        if shared is None:
            shared = list(ranges)
        elif len(ranges) != len(shared):
            return None
        for dim, (mine, kept) in enumerate(zip(ranges, shared)):
            if kept is not None and not same_extent(mine, kept):
                shared[dim] = None
    if shared is None:
        return None
    for dim, kept in enumerate(shared):
        if kept is None:
            continue
        if kept[2] != 1 or any(symbolic.free_symbols_and_functions(b) & defined for b in kept[:2]):
            shared[dim] = None
    return shared if any(kept is not None for kept in shared) else None


def device_level_accesses(sdfg: SDFG, accesses: list[tuple[SDFGState, gr.MultiConnectorEdge[Memlet]]]) -> bool:
    """Whether every access in ``accesses`` runs in device code, under a ``GPU_Device`` map."""
    return all(is_devicelevel_gpu(sdfg, state, edge.dst) for state, edge in accesses)


def nest_invariant_accesses(
    sdfg: SDFG, uses: Uses, name: str
) -> list[tuple[SDFGState, gr.MultiConnectorEdge[Memlet]]] | None:
    """Every access to ``name`` when ``sdfg`` is a nested SDFG and all of them sit outside any map."""
    if sdfg.parent_nsdfg_node is None:
        return None
    found: list[tuple[SDFGState, gr.MultiConnectorEdge[Memlet]]] = []
    for state, edges, nodes_here in uses.get(name, ()):
        sdict = state.scope_dict()
        if any(sdict[n] is not None for n in nodes_here):
            return None
        # A copy named by the other container names the subset of ``name`` as its other subset
        copies = [e for n in nodes_here for e in state.all_edges(n) if e.data.data != name and not e.data.is_empty()]
        if any(e.data.other_subset is None for e in copies):
            return None
        for edge in [*edges, *copies]:
            if sdict[edge.src] is not None or sdict[edge.dst] is not None:
                return None
            found.append((state, edge))
    return found or None


def box_is_invariant(sdfg: SDFG, box: subsets.Range) -> bool:
    """Whether the symbols ``box`` names keep one value for a whole execution of ``sdfg``."""
    assigned = set()
    for edge in sdfg.all_interstate_edges():
        assigned.update(edge.data.assignments.keys())
    for region in sdfg.all_control_flow_regions():
        if isinstance(region, LoopRegion) and region.loop_variable:
            assigned.add(region.loop_variable)
    return not ({str(sym) for sym in box.free_symbols} & assigned)


def bound_in_nests(
    accesses: list[tuple[SDFGState, gr.MultiConnectorEdge[Memlet]]], box: subsets.Range, code: dict[int, str]
) -> list[tuple[SDFG, str, list[gr.MultiConnectorEdge[Memlet]]]] | None:
    """The descriptors nested SDFGs bind to a buffer whose ``accesses`` all name ``box``, each with its own accesses."""
    found: list[tuple[SDFG, str, list[gr.MultiConnectorEdge[Memlet]]]] = []
    for _, outer in accesses:
        for node, name in ((outer.dst, outer.dst_conn), (outer.src, outer.src_conn)):
            if not isinstance(node, nodes.NestedSDFG) or any(sd is node.sdfg and name == n for sd, n, _ in found):
                continue
            if named_in_text(node.sdfg, name, code):
                return None
            inner: list[tuple[SDFGState, gr.MultiConnectorEdge[Memlet]]] = []
            for state in node.sdfg.states():
                if named_by_other_side(state, name):
                    return None
                inner += [(state, edge) for edge in state.edges() if edge.data.data == name]
            for _, edge in inner:
                named = uniform_subset([edge])
                if named is None or not box_is_invariant(node.sdfg, named):
                    return None
                if not names_the_box(named, node.symbol_mapping, box):
                    return None
            deeper = bound_in_nests(inner, inner[0][1].data.subset, code) if inner else []
            if deeper is None:
                return None
            found.append((node.sdfg, name, [edge for _, edge in inner]))
            found += deeper
    return found


def names_the_box(inner: subsets.Range, mapping: dict[str, Any], box: subsets.Range) -> bool:
    """Whether ``inner``, a subset in a nested SDFG's symbols, is ``box`` once ``mapping`` binds those symbols."""
    if len(inner.ranges) != len(box.ranges):
        return False
    for mine, theirs in zip(inner.ranges, box.ranges):
        for bound, expected in zip(mine, theirs):
            bound = symbolic.pystr_to_symbolic(bound)
            # A symbol the nest defines itself may share its name with one of the box.
            if any(s.name not in mapping for s in bound.free_symbols):
                return False
            bound = bound.subs({s: mapping[s.name] for s in bound.free_symbols}, simultaneous=True)
            if symbolic.simplify(bound - expected) != 0 and not same_extent(bound, expected):
                return False
    return True


#: The state, the edges binding a transient to a nested SDFG, that nested SDFG, its connector, and the edges inside.
LaneBinding = tuple[SDFGState, list[gr.MultiConnectorEdge[Memlet]], nodes.NestedSDFG, str, list[gr.MultiConnectorEdge]]


#: The state, the edges binding a transient to a nested SDFG, that nested SDFG and its connector.
NestBinding = tuple[SDFGState, list[gr.MultiConnectorEdge[Memlet]], nodes.NestedSDFG, str]


def map_bound_nest(sdfg: SDFG, uses: Uses, name: str) -> NestBinding | None:
    """How ``name`` is bound to the nested SDFG of one top-level map through one connector, when that is its only
    use: not written before the map in a loop and not read after it."""
    if len(uses.get(name, ())) != 1:
        return None
    ((state, _, nodes_here),) = uses[name]
    sdict = state.scope_dict()
    bound: list[gr.MultiConnectorEdge[Memlet]] = []
    for node in nodes_here:
        if sdict[node] is not None or (state.in_degree(node) > 0 and state.out_degree(node) > 0):
            return None
        for edge in state.all_edges(node):
            if edge.data.is_empty():
                return None
            for inner in state.memlet_tree(edge).leaves():
                # Straight from the map into the body: a nested map would split the iterations further
                if (inner.src is not edge.dst) if edge.src is node else (inner.dst is not edge.src):
                    return None
                bound.append(inner)
    nests = list(OrderedSet(e.dst if isinstance(e.dst, nodes.NestedSDFG) else e.src for e in bound))
    if len(nests) != 1 or not isinstance(nests[0], nodes.NestedSDFG):
        return None
    nest = nests[0]
    entry = sdict[nest]
    connectors = list(OrderedSet(e.dst_conn if e.dst is nest else e.src_conn for e in bound))
    if not isinstance(entry, nodes.MapEntry) or sdict[entry] is not None or len(connectors) != 1:
        return None
    # A value read from outside may come from an earlier iteration of a loop around the map
    if any(e.dst is nest for e in bound) and enclosing_loops(state):
        return None
    return state, bound, nest, connectors[0]


def lane_private_binding(sdfg: SDFG, uses: Uses, name: str, code: dict[int, str]) -> LaneBinding | None:
    """How ``name`` is bound to the nested SDFG of one top-level map (:func:`map_bound_nest`): one element per
    iteration, indexed by every map parameter."""
    found = map_bound_nest(sdfg, uses, name)
    if found is None:
        return None
    state, bound, nest, inner = found
    params = state.entry_node(nest).map.params
    for edge in bound:
        memlet = edge.data
        if memlet.data != name or memlet.wcr is not None or not isinstance(memlet.subset, subsets.Range):
            return None
        index = [str(b) for b, e, _ in memlet.subset.ranges if b == e]
        if len(index) != len(memlet.subset.ranges) or sorted(index) != sorted(params):
            return None
    if named_in_text(nest.sdfg, inner, code):
        return None
    edges: list[gr.MultiConnectorEdge] = []
    for inner_state in nest.sdfg.states():
        if named_by_other_side(inner_state, inner):
            return None
        for edge in inner_state.edges():
            if edge.data.data != inner:
                continue
            if any(isinstance(n, nodes.NestedSDFG) for n in (edge.src, edge.dst)) or edge.data.wcr is not None:
                return None
            if not isinstance(edge.data.subset, subsets.Range) or not box_is_invariant(nest.sdfg, edge.data.subset):
                return None
            if not names_the_box(edge.data.subset, nest.symbol_mapping, bound[0].data.subset):
                return None
            edges.append(edge)
    return state, bound, nest, inner, edges


#: Per descriptor a slice binding reshapes: its SDFG, its name, and each edge naming it with the sides of its memlet
#: that hold a subset of the descriptor (``False`` the ``subset``, ``True`` the ``other_subset``).
SliceUses = list[tuple[SDFG, str, list[tuple[gr.MultiConnectorEdge[Memlet], tuple[bool, ...]]]]]

#: A slice binding: the nest binding, the dimensions the map parameters index, and every descriptor to reshape.
SliceBinding = tuple[NestBinding, list[int], SliceUses]

#: Names that hold one value, the block index, in one SDFG or state.
Names = OrderedSet[str]


def aliases_in(nest: nodes.NestedSDFG, names: Names) -> Names:
    """The symbols of ``nest`` its symbol mapping binds to one of ``names`` of the parent."""
    return OrderedSet(inner for inner, bound in nest.symbol_mapping.items() if str(bound) in names)


def subset_sides(state: SDFGState, edge: gr.MultiConnectorEdge[Memlet], name: str) -> tuple[bool, ...] | None:
    """The sides of ``edge``'s memlet holding a subset of ``name`` (``True`` the ``other_subset``), read at the ends of
    its memlet path; empty when one is implicit or a View, which a reshape cannot rewrite, and ``None`` when the edge
    does not name ``name``."""
    memlet = edge.data
    if memlet.is_empty():
        return None
    path = state.memlet_path(edge)
    path_ends = [path[0].src, path[-1].dst]
    ends = [n for n in path_ends if isinstance(n, nodes.AccessNode) and n.data == name]
    if memlet.data != name and not ends:
        return None
    if any(isinstance(n, nodes.AccessNode) and isinstance(n.desc(state.sdfg), data.View) for n in path_ends):
        return ()
    if memlet.data == name and (len(ends) < 2 or memlet.other_subset is None):
        return (False,)
    # A copy names the other end in ``other_subset``; a copy within ``name`` holds it on both sides
    if memlet.other_subset is None:
        return ()
    return (False, True) if memlet.data == name else (True,)


def names_of(state: SDFGState, names: Names) -> Names:
    """``names`` and each parameter in ``state`` of a map ranging over one of them alone (``map[__i0=__i0_lane_0]``),
    unless another map of ``state`` gives the same parameter another range."""
    ranges: dict[str, OrderedSet[str]] = {}
    for node in state.nodes():
        if isinstance(node, nodes.MapEntry):
            for param, (begin, end, step) in zip(node.map.params, node.map.range):
                ranges.setdefault(param, OrderedSet()).add(f"{begin}:{end}")
    held = OrderedSet(names)
    grown = True
    while grown:
        grown = False
        for param, spans in ranges.items():
            if param in held or len(spans) != 1:
                continue
            begin, end = next(iter(spans)).split(":")
            if begin == end and begin in held:
                held.add(param)
                grown = True
    return held


def summarizes(edge: gr.MultiConnectorEdge[Memlet]) -> bool:
    """Whether ``edge`` carries a summary of accesses checked elsewhere: into a map scope, out of one, or to a nest."""
    return isinstance(edge.dst, (nodes.MapEntry, nodes.NestedSDFG)) or isinstance(
        edge.src, (nodes.MapExit, nodes.NestedSDFG)
    )


def block_indexed_uses(
    sdfg: SDFG, name: str, dims: list[int], index: list[Names], code: dict[int, str], found: SliceUses
) -> bool:
    """Collect into ``found`` every edge naming ``name`` in ``sdfg`` and the nests it is bound into, when each access
    indexes dimension ``dims[k]`` at one of ``index[k]`` alone (:func:`names_of`), names no assignment of ``sdfg``
    changes. An edge summarizing accesses (:func:`summarizes`) may name a wider range there."""
    if any(sd is sdfg and n == name for sd, n, uses in found) or named_in_text(sdfg, name, code):
        return False
    if not box_is_invariant(sdfg, subsets.Range([(a, a, 1) for names in index for a in names])):
        return False
    edges: list[tuple[gr.MultiConnectorEdge[Memlet], tuple[bool, ...]]] = []
    found.append((sdfg, name, edges))
    for state in sdfg.states():
        held: list[Names] | None = None
        for edge in state.edges():
            sides = subset_sides(state, edge, name)
            if sides is None:
                continue
            if not sides:
                return False
            if held is None:
                held = [names_of(state, names) for names in index]
            for other in sides:
                subset = edge.data.other_subset if other else edge.data.subset
                if not isinstance(subset, subsets.Range):
                    return False
                for dim, names in zip(dims, held):
                    begin, end, step = subset.ranges[dim]
                    # The same name is the same symbol of ``sdfg``: no simplification on a hot path
                    if not (begin == end and str(begin) in names) and not summarizes(edge):
                        return False
            edges.append((edge, sides))
            for node, conn in ((edge.dst, edge.dst_conn), (edge.src, edge.src_conn)):
                if not isinstance(node, nodes.NestedSDFG) or any(
                    sd is node.sdfg and n == conn for sd, n, uses in found
                ):
                    continue
                deeper = [aliases_in(node, names) for names in held]
                if not all(deeper) or not block_indexed_uses(node.sdfg, conn, dims, deeper, code, found):
                    return False
    return True


def slice_private_binding(sdfg: SDFG, uses: Uses, name: str, code: dict[int, str]) -> SliceBinding | None:
    """How ``name`` is bound to the nested SDFG of one top-level host map (:func:`map_bound_nest`): one block per
    iteration, each map parameter indexing one dimension (``t[i, 0:K, 0:N]`` under ``map[i]``) in every access of
    the body, its nests included."""
    found = map_bound_nest(sdfg, uses, name)
    if found is None:
        return None
    state, bound, nest, inner = found
    entry = state.entry_node(nest)
    desc = sdfg.arrays[name]
    if entry.map.schedule in dtypes.ALL_GPU_SCHEDULES or desc.storage == dtypes.StorageType.GPU_Global:
        return None
    if any(o != 0 for o in desc.offset) or not desc.is_packed_c_strides():
        return None
    # An allocation zeroes the buffer once, not once per iteration
    if any(node.setzero for node in state.data_nodes() if node.data == name):
        return None
    if any(e.data.wcr is not None or not isinstance(e.data.subset, subsets.Range) for e in bound):
        return None
    dims: list[int] = []
    index: list[Names] = []
    for param in entry.map.params:
        names = aliases_in(nest, OrderedSet([param]))
        if not names:
            return None
        named = [
            d
            for d in range(len(desc.shape))
            if all(str(e.data.subset.ranges[d][0]) == str(e.data.subset.ranges[d][1]) == param for e in bound)
        ]
        # A memlet propagation widened to the whole array names no block: the body's accesses decide
        for dim in [d for d in named or range(len(desc.shape)) if d not in dims]:
            if block_indexed_uses(nest.sdfg, inner, [dim], [names], code, []):
                dims.append(dim)
                index.append(names)
                break
        else:
            return None
    reshaped: SliceUses = []
    if not block_indexed_uses(nest.sdfg, inner, dims, index, code, reshaped):
        return None
    return (state, bound, nest, inner), dims, reshaped


def localize_slice(sdfg: SDFG, name: str, binding: SliceBinding) -> None:
    """Move ``name`` into the nested SDFG of ``binding`` as one block: the block dimensions become extent one in the
    body and every nest it is bound into, so each iteration allocates its own block."""
    (state, bound, nest, inner), dims, reshaped = binding
    for sd, conn, edges in reshaped:
        desc = sd.arrays[conn]
        desc.set_shape(tuple(1 if d in dims else extent for d, extent in enumerate(desc.shape)))
        for edge, sides in edges:
            for other in sides:
                named = edge.data.other_subset if other else edge.data.subset
                block = subsets.Range([(0, 0, 1) if d in dims else r for d, r in enumerate(named.ranges)])
                if other:
                    edge.data.other_subset = block
                else:
                    edge.data.subset = block
    desc = nest.sdfg.arrays[inner]
    desc.transient = True
    desc.lifetime = dtypes.AllocationLifetime.Scope
    unbind(sdfg, name, state, bound, nest, inner)


def localize(sdfg: SDFG, name: str, binding: LaneBinding) -> None:
    """Move ``name`` into the nested SDFG of ``binding`` as a one-element transient."""
    state, bound, nest, inner, edges = binding
    desc = nest.sdfg.arrays[inner]
    nest.sdfg.remove_data(inner, validate=False)
    nest.sdfg.add_transient(inner, [1], desc.dtype, storage=dtypes.StorageType.Register)
    for edge in edges:
        edge.data.subset = subsets.Range([(0, 0, 1)])
    unbind(sdfg, name, state, bound, nest, inner)


def unbind(
    sdfg: SDFG,
    name: str,
    state: SDFGState,
    bound: list[gr.MultiConnectorEdge[Memlet]],
    nest: nodes.NestedSDFG,
    inner: str,
) -> None:
    """Remove the edges binding ``name`` to ``nest``'s connector ``inner``, then ``name`` itself."""
    for edge in bound:
        sdutil.remove_edge_and_dangling_path(state, edge)
    for conns, remove in (
        (nest.in_connectors, nest.remove_in_connector),
        (nest.out_connectors, nest.remove_out_connector),
    ):
        if inner in conns:
            remove(inner)
    for node in [n for n in state.data_nodes() if n.data == name]:
        if state.degree(node) == 0:
            state.remove_node(node)
    sdfg.remove_data(name, validate=False)


def shrinks_the_buffer(desc: data.Array, size: tuple[Any, ...]) -> bool:
    """Whether a descriptor of extent ``size`` is provably smaller than ``desc``."""
    smaller = desc.total_size
    for dim in size:
        smaller = smaller / dim
    return symbolic.simplify(smaller) != 1 and bool(symbolic.equal(desc.total_size, 1) is not True)


@properties.make_properties
@transformation.explicit_cf_compatible
class ShrinkMapLocalTransients(ppl.Pass):
    """Resize a map-body-local transient to the single box its accesses name."""

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Descriptors | ppl.Modifies.Memlets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & (ppl.Modifies.Descriptors | ppl.Modifies.Memlets | ppl.Modifies.Nodes))

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """Shrink every map-body-local transient that names one box."""
        shrunk = 0
        code: dict[int, str] = {}
        for sd in sdfg.all_sdfgs_recursive():
            uses = uses_by_name(sd)
            for name, desc in list(sd.arrays.items()):
                if not self.is_candidate(sd, name, desc):
                    continue
                binding = lane_private_binding(sd, uses, name, code)
                sliced = None if binding is not None else slice_private_binding(sd, uses, name, code)
                if binding is not None:
                    localize(sd, name, binding)
                    shrunk += 1
                elif sliced is not None:
                    # One slice per iteration lives in the iteration, in its thread: not all slices in memory
                    localize_slice(sd, name, sliced)
                    shrunk += 1
                elif self.shrink_to_one_box(sd, uses, name, desc, code) or self.shrink_shared_dimensions(
                    sd, uses, name, desc, code
                ):
                    shrunk += 1
        return shrunk or None

    @staticmethod
    def shrink_to_one_box(sdfg: SDFG, uses: Uses, name: str, desc: data.Array, code: dict[int, str]) -> bool:
        """Resize ``name`` to the one box all its accesses name, in ``sdfg`` and the nests it is bound into."""
        in_map = map_local_accesses(uses, name)
        if in_map is not None:
            accesses = [(in_map[0], edge) for edge in in_map[1]]
        else:
            accesses = nest_invariant_accesses(sdfg, uses, name)
            if accesses is None:
                return False
        on_device = desc.storage == dtypes.StorageType.GPU_Global
        if on_device and not device_level_accesses(sdfg, accesses):
            return False
        shared = uniform_subset([edge for state, edge in accesses], name)
        if shared is None:
            return False
        if in_map is None and not box_is_invariant(sdfg, shared):
            return False
        size = tuple(shared.size())
        if len(size) != len(desc.shape) or not shrinks_the_buffer(desc, size):
            return False
        if named_in_text(sdfg, name, code):
            return False
        nested = bound_in_nests(accesses, shared, code)
        if nested is None:
            return False
        desc.set_shape(size)
        if on_device:
            # Thread-private by construction: every access sits under a kernel and names one iteration's box.
            desc.storage = dtypes.StorageType.Register(force=True)
        for inner, inner_name, _ in nested:
            inner.arrays[inner_name].set_shape(size)
            if on_device:
                inner.arrays[inner_name].storage = desc.storage
        for edge in [edge for _, edge in accesses] + [edge for _, _, edges in nested for edge in edges]:
            box = subsets.Range([(0, dim - 1, 1) for dim in size])
            if edge.data.data != name and any(edge is e for state, e in accesses):
                edge.data.other_subset = box
                continue
            edge.data.subset = box
            edge.data.volume = required(edge.data.subset).num_elements()
        return True

    @staticmethod
    def shrink_shared_dimensions(sdfg: SDFG, uses: Uses, name: str, desc: data.Array, code: dict[int, str]) -> bool:
        """Resize ``name`` in the dimensions every access names alike (``t[i, 0:K]`` written, ``t[i, k]`` read under
        ``map[i]``: the ``i`` dimension), keeping the others whole."""
        if desc.storage == dtypes.StorageType.GPU_Global or any(o != 0 for o in desc.offset):
            return False
        # The kept dimensions keep their layout: a packed row- or column-major buffer stays one
        fortran = len(desc.shape) > 1 and not desc.is_packed_c_strides()
        if fortran and not desc.is_packed_fortran_strides():
            return False
        found = map_body_accesses(uses, name)
        if found is None:
            return False
        _, edges, defined = found
        shared = shared_dimensions(edges, defined)
        if shared is None or len(shared) != len(desc.shape):
            return False
        size = tuple(extent if kept is None else kept[1] - kept[0] + 1 for extent, kept in zip(desc.shape, shared))
        if not shrinks_the_buffer(desc, size) or named_in_text(sdfg, name, code):
            return False
        desc.set_shape(size)
        if fortran:
            desc.set_strides_from_layout(*range(len(size)))
        for edge in edges:
            edge.data.subset = subsets.Range(
                [
                    mine if kept is None else (0, mine[1] - mine[0], 1)
                    for mine, kept in zip(edge.data.subset.ranges, shared)
                ]
            )
        return True

    def is_candidate(self, sdfg: SDFG, name: str, desc: data.Data) -> bool:
        """Whether ``name`` is a plain resizable transient array of ``sdfg``."""
        if type(desc) is not data.Array or not desc.transient:
            return False
        if name in sdfg.constants_prop:
            return False
        if desc.lifetime != dtypes.AllocationLifetime.Scope:
            return False
        return desc.storage in RESIZABLE_STORAGE or desc.storage == dtypes.StorageType.GPU_Global
