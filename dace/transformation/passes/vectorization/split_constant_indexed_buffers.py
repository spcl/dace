# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Split a small transient buffer whose every access is a constant element into one scalar per element.

A fused map keeps a per-iteration buffer such as CloudSC's ``__map_fusion_zpfplsx[2, 1, 1]``: tasklets write and
read single elements (``B[k, 0, 0]``) and one copy moves a range of them out (``B[0:2, 0, 0] -> A[2:4, k, i]``).
Vectorized, every element holds one value per lane, so the buffer would have to grow a lane axis and every
consumer would have to slice it. As one scalar per element it is the per-lane temporary the tile pipeline already
widens, and the range copy becomes one element copy per scalar::

    B[0, 0, 0] = x; B[1, 0, 0] = y; A[2:4, k, i] <- B[0:2, 0, 0]
    ->  B_0 = x;  B_1 = y;  A[2, k, i] <- B_0;  A[3, k, i] <- B_1

Only exact cases are split: a transient ``Array`` of constant shape (at most :data:`MAX_ELEMENTS` elements) whose
accesses are all access nodes connected to tasklets or to other access nodes, every edge naming constant elements
of it and, for a range, a matching range of the other array (the same extents once unit dimensions are dropped).
Anything else -- a map, nested SDFG or library node neighbour, a WCR, an ordering edge, an interstate read, a
compile-time constant (its values live in ``constants_prop``) -- leaves the buffer as it is. With ``nested``, a nested SDFG that takes the whole buffer through a connector is split with it:
the connector becomes one per element, and the buffer it names inside is split the same way.
"""

from itertools import product
from typing import Any

import sympy

from dace import data, properties, subsets
from dace.memlet import Memlet
from dace.optionals import required
from dace.ordered import OrderedSet
from dace.sdfg import SDFG, SDFGState, nodes, propagation
from dace.symbolic import as_expr
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation

#: The largest buffer split: one scalar per element.
MAX_ELEMENTS = 32


def _constant_ranges(subset: subsets.Range | None) -> list[tuple[int, int, int]] | None:
    """``subset`` as integer ``(begin, end, step)`` triples, or ``None`` if any bound is not a constant."""
    if not isinstance(subset, subsets.Range):
        return None
    ranges = []
    for begin, end, step in subset.ranges:
        values = [as_expr(v) for v in (begin, end, step)]
        if not all(isinstance(v, sympy.Integer) for v in values):
            return None
        ranges.append(tuple(int(v) for v in values))
    return ranges


def _elements(ranges: list[tuple[int, int, int]]) -> list[tuple[int, ...]]:
    """The element indices ``ranges`` covers, row-major."""
    return list(product(*(range(b, e + 1, s) for b, e, s in ranges)))


def _extents(subset: subsets.Range) -> list:
    """The extent of every non-unit dimension of ``subset`` with constant bounds: a dimension with symbolic bounds (the
    lane axis of a vectorized copy) is kept whole on every element, so it is not one the elements walk."""
    extents = []
    for begin, end, step in subset.ranges:
        if as_expr(end - begin) == 0:
            continue
        if _constant_ranges(subsets.Range([(begin, end, step)])) is not None:
            extents.append(as_expr((end - begin) // step + 1))
    return extents


def _other_elements(other: subsets.Range, count: int) -> list[subsets.Range] | None:
    """The single-element subsets of ``other`` in row-major order over its non-unit dimensions; ``None`` unless it has
    ``count`` of them. A non-constant dimension of extent one (a lane index) is kept as it is."""
    axes = []
    for begin, end, step in other.ranges:
        if as_expr(end - begin) == 0:
            axes.append([(begin, end, step)])
            continue
        ranges = _constant_ranges(subsets.Range([(begin, end, step)]))
        if ranges is None:
            # A non-constant extent: the lane axis a vectorized copy spans keeps its whole range on every element.
            axes.append([(begin, end, step)])
            continue
        ((b, e, s),) = ranges
        axes.append([(v, v, 1) for v in range(b, e + 1, s)])
    picks = [list(choice) for choice in product(*axes)]
    if len(picks) != count:
        return None
    return [subsets.Range(pick) for pick in picks]


def buffer_accesses(
    sdfg: SDFG, name: str, scopes: bool = False, nested: bool = False
) -> list[tuple[SDFGState, nodes.AccessNode]] | None:
    """Every access node of ``name`` in ``sdfg``, or ``None`` if an access is not splittable (see the module).
    ``scopes`` also admits accumulations (WCR), ordering edges and the edges of map exits and entries
    (:func:`scope_edge_ok`); ``nested`` the connectors of nested SDFGs (:func:`connector_splits`)."""
    if name in {str(s) for e in sdfg.all_interstate_edges() for s in e.data.free_symbols}:
        return None
    found = []
    for state in sdfg.states():
        for node in state.data_nodes():
            if node.data != name:
                continue
            for edge in state.all_edges(node):
                other = edge.dst if edge.src is node else edge.src
                if scopes and (edge.data.is_empty() or isinstance(other, (nodes.MapEntry, nodes.MapExit))):
                    if not scope_edge_ok(state, edge, node):
                        return None
                    continue
                if nested and isinstance(other, nodes.NestedSDFG):
                    if not connector_splits(sdfg, edge, node, scopes):
                        return None
                    continue
                if not isinstance(other, (nodes.Tasklet, nodes.AccessNode)):
                    return None
                if (
                    edge.data.is_empty()
                    or edge.data.wcr is not None
                    and not (scopes and isinstance(other, nodes.Tasklet))
                ):
                    return None
            found.append((state, node))
    return found


def scope_edge_ok(state: SDFGState, edge, node: nodes.AccessNode) -> bool:
    """An ordering edge; a map exit writing one constant element through a connector of its own; the buffer
    copied out through a map exit into one access node; or read into a map whose every read in it is one constant
    element (:func:`entry_reads`)."""
    if edge.data.is_empty():
        return True
    if isinstance(edge.dst, nodes.MapEntry):
        return entry_reads(state, edge, node.data) is not None
    if isinstance(edge.src, nodes.MapExit):
        element = _constant_ranges(edge.data.subset if edge.data.data == node.data else None)
        if element is None or len(_elements(element)) != 1:
            return False
        tree = list(state.memlet_tree(edge))
        return all(e.data.data == node.data and _constant_ranges(e.data.subset) == element for e in tree)
    if isinstance(edge.dst, nodes.MapExit):
        outer = [e for e in state.out_edges(edge.dst) if e.src_conn == "OUT_" + edge.dst_conn[3:]]
        return (
            len(list(state.in_edges_by_connector(edge.dst, edge.dst_conn))) == 1
            and len(outer) == 1
            and isinstance(outer[0].dst, nodes.AccessNode)
        )
    return False


def entry_reads(state: SDFGState, edge, name: str) -> list[tuple[int, ...]] | None:
    """The one constant element of ``name`` each edge out of the map entry ``edge`` enters through reads, or
    ``None`` if one reads another way."""
    conn = "OUT_" + edge.dst_conn[3:]
    elements = []
    for inner in state.out_edges_by_connector(edge.dst, conn):
        element = _constant_ranges(inner.data.subset if inner.data.data == name else None)
        if element is None or len(_elements(element)) != 1 or isinstance(inner.dst, nodes.EntryNode):
            return None
        elements.extend(_elements(element))
    return elements


def connector_splits(sdfg: SDFG, edge, node: nodes.AccessNode, scopes: bool) -> bool:
    """Whether ``edge`` moves the whole buffer of ``node`` through a connector of a nested SDFG whose own buffer of
    that name, of the same shape, splits too."""
    nsdfg = edge.dst if edge.src is node else edge.src
    conn = edge.dst_conn if edge.src is node else edge.src_conn
    inner = nsdfg.sdfg.arrays[conn]
    shape = [as_expr(extent) for extent in sdfg.arrays[node.data].shape]
    whole = [(0, int(extent) - 1, 1) for extent in shape]
    if edge.data.wcr is not None or _constant_ranges(_side(edge.data, node.data)[0]) != whole:
        return False
    if not isinstance(inner, data.Array) or [as_expr(extent) for extent in inner.shape] != shape:
        return False
    accesses = buffer_accesses(nsdfg.sdfg, conn, scopes, True)
    return bool(accesses) and SplitConstantIndexedBuffers.plan_edges(nsdfg.sdfg, conn, accesses) is not None


def _side(memlet: Memlet, name: str) -> tuple[subsets.Range | None, subsets.Range | None]:
    """``(subset of name, subset of the other end)`` of ``memlet``."""
    if memlet.data == name:
        return memlet.subset, memlet.other_subset
    return memlet.other_subset, memlet.subset


@properties.make_properties
@transformation.explicit_cf_compatible
class SplitConstantIndexedBuffers(ppl.Pass):
    """Split each small transient buffer accessed only at constant elements into one scalar per element."""

    CATEGORY: str = "Vectorization"

    scopes = properties.Property(
        dtype=bool,
        default=False,
        desc="Also split accumulations (WCR), ordering edges, and buffers a map exit writes or copies out",
    )

    def __init__(self, scopes: bool = False):
        super().__init__()
        self.scopes = scopes

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Descriptors | ppl.Modifies.AccessNodes | ppl.Modifies.Memlets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return modified & ppl.Modifies.AccessNodes

    def apply_pass(self, sdfg: SDFG, _: dict[str, Any]) -> int | None:
        split = 0
        for nested in list(sdfg.all_sdfgs_recursive()):
            for name, desc in list(nested.arrays.items()):
                if self._split(nested, name, desc):
                    split += 1
        return split or None

    @staticmethod
    def plan_edges(sdfg: SDFG, name: str, accesses) -> list | None:
        """Per edge, ``(state, edge, buffer elements, other-end element subsets or None)``; ``None`` if any edge is
        not exact. An ordering edge has no elements."""
        plan = []
        for state, node in accesses:
            for edge in state.all_edges(node):
                if edge.data.is_empty():
                    plan.append((state, edge, [], None))
                    continue
                own, other = _side(edge.data, name)
                ranges = _constant_ranges(own)
                if ranges is None:
                    return None
                elements = _elements(ranges)
                if isinstance(edge.src, nodes.NestedSDFG) or isinstance(edge.dst, (nodes.NestedSDFG, nodes.MapEntry)):
                    plan.append((state, edge, elements, None))
                    continue
                if isinstance(edge.src, (nodes.Tasklet, nodes.MapExit)) or isinstance(edge.dst, nodes.Tasklet):
                    if len(elements) != 1:
                        return None
                    plan.append((state, edge, elements, None))
                    continue
                if other is None or _extents(other) and len(_extents(other)) != len(_extents(own)):
                    return None
                others = _other_elements(other, len(elements))
                if others is None:
                    return None
                plan.append((state, edge, elements, others))
        return plan

    def _split(self, sdfg: SDFG, name: str, desc: data.Data) -> bool:
        return split_constant_indexed_buffer(sdfg, name, desc, self.scopes)


def split_constant_indexed_buffer(
    sdfg: SDFG, name: str, desc: data.Data | None = None, scopes: bool = False, nested: bool = False
) -> bool:
    """Split the buffer ``name`` of ``sdfg`` into one scalar per element if it qualifies (see the module)."""
    desc = sdfg.arrays[name] if desc is None else desc
    if not isinstance(desc, data.Array) or isinstance(desc, data.View) or not desc.transient:
        return False
    return split_buffer(sdfg, name, desc, scopes, nested) is not None


def split_buffer(
    sdfg: SDFG, name: str, desc: data.Array, scopes: bool, nested: bool
) -> dict[tuple[int, ...], str] | None:
    """Split the buffer ``name`` of ``sdfg``, a transient or the connector of a nested SDFG, into one scalar per
    element if it qualifies; return the scalar of each element, or ``None``."""
    # A compile-time constant's values live in ``constants_prop``, never in its accesses: its scalars would hold none.
    if name in sdfg.constants_prop:
        return None
    shape = [as_expr(s) for s in desc.shape]
    if not all(isinstance(s, sympy.Integer) for s in shape) or len(shape) == 0:
        return None
    if int(sympy.prod(shape)) <= 1 or int(sympy.prod(shape)) > MAX_ELEMENTS:
        return None
    accesses = buffer_accesses(sdfg, name, scopes, nested)
    if not accesses:
        return None
    plan = SplitConstantIndexedBuffers.plan_edges(sdfg, name, accesses)
    if plan is None:
        return None
    scalars: dict[tuple[int, ...], str] = {}

    def scalar(element: tuple[int, ...]) -> str:
        if element not in scalars:
            scalars[element] = sdfg.add_scalar(
                f"{name}_{'_'.join(map(str, element))}",
                desc.dtype,
                storage=desc.storage,
                transient=desc.transient,
                find_new_name=True,
            )[0]
        return scalars[element]

    # One access node per element and original node, so each keeps its node's position in the state.
    per_node: dict[tuple[int, tuple[int, ...]], nodes.AccessNode] = {}

    def element_node(state: SDFGState, node: nodes.AccessNode, element: tuple[int, ...]) -> nodes.AccessNode:
        key = (id(node), element)
        if key not in per_node:
            per_node[key] = state.add_access(scalar(element))
        return per_node[key]

    def element_memlet(old: Memlet, element: tuple[int, ...]) -> Memlet:
        return Memlet(data=scalar(element), subset="0", wcr=old.wcr, wcr_nonatomic=old.wcr_nonatomic)

    # The buffer each nested SDFG connector names inside, split once: its scalars are the new connectors
    inner_scalars: dict[tuple[int, str], dict[tuple[int, ...], str]] = {}

    def connector_scalars(nsdfg: nodes.NestedSDFG, conn: str) -> dict[tuple[int, ...], str]:
        key = (id(nsdfg), conn)
        if key not in inner_scalars:
            inner = nsdfg.sdfg
            inner_scalars[key] = required(split_buffer(inner, conn, inner.arrays[conn], scopes, True))
        return inner_scalars[key]

    # The scope of each original node, read before any edge moves: an element nothing reads keeps it below
    scope_of = {id(node): state.scope_dict()[node] for state, node in accesses}
    # Each copy out through an exit, lifted before any edge moves: a half-rewired exit has no scope
    lifted: dict[int, list[tuple[Memlet, Memlet]]] = {}
    for st, e, elements, others in plan:
        if elements and isinstance(e.dst, nodes.MapExit):
            (outer,) = [o for o in st.out_edges(e.dst) if o.src_conn == "OUT_" + e.dst_conn[3:]]
            pieces = [Memlet(data=outer.dst.data, subset=o, other_subset="0", wcr=e.data.wcr) for o in others]
            entry = st.entry_node(e.dst)
            lifted[id(e)] = [(m, propagation.propagate_memlet(st, m, entry, False)) for m in pieces]
    ordering = []
    for state, edge, elements, others in plan:
        on_src = isinstance(edge.src, nodes.AccessNode) and edge.src.data == name
        node = edge.src if on_src else edge.dst
        if not elements:
            ordering.append((state, edge, node, on_src))
            continue
        if isinstance(edge.src, nodes.MapExit):
            # The exit's connector pair carries this one element: every memlet inside names the scalar
            for inner in state.memlet_tree(edge):
                inner.data = element_memlet(inner.data, elements[0])
            state.add_edge(edge.src, edge.src_conn, element_node(state, node, elements[0]), edge.dst_conn, edge.data)
            state.remove_edge(edge)
            continue
        if isinstance(edge.dst, nodes.MapExit):
            # Copied out through the exit: one connector pair per element
            (outer,) = [e for e in state.out_edges(edge.dst) if e.src_conn == "OUT_" + edge.dst_conn[3:]]
            for element, (memlet, outer_memlet) in zip(elements, lifted[id(edge)]):
                conn = edge.dst.next_connector(outer.dst.data)
                edge.dst.add_in_connector("IN_" + conn)
                edge.dst.add_out_connector("OUT_" + conn)
                state.add_edge(element_node(state, node, element), None, edge.dst, "IN_" + conn, memlet)
                state.add_edge(edge.dst, "OUT_" + conn, outer.dst, outer.dst_conn, outer_memlet)
            state.remove_edge(outer)
            state.remove_edge(edge)
            edge.dst.remove_in_connector(edge.dst_conn)
            edge.dst.remove_out_connector(outer.src_conn)
            continue
        if isinstance(edge.dst, nodes.MapEntry):
            # Read into the map: one connector pair per element, each read in the map from its own
            entry, inner_edges = edge.dst, list(state.out_edges_by_connector(edge.dst, "OUT_" + edge.dst_conn[3:]))
            conns: dict[tuple[int, ...], str] = {}
            for inner, element in zip(inner_edges, required(entry_reads(state, edge, name))):
                if element not in conns:
                    conns[element] = entry.next_connector(scalar(element))
                    entry.add_in_connector("IN_" + conns[element])
                    entry.add_out_connector("OUT_" + conns[element])
                    state.add_edge(
                        element_node(state, node, element),
                        None,
                        entry,
                        "IN_" + conns[element],
                        element_memlet(edge.data, element),
                    )
                memlet = element_memlet(inner.data, element)
                state.add_edge(entry, "OUT_" + conns[element], inner.dst, inner.dst_conn, memlet)
                state.remove_edge(inner)
            state.remove_edge(edge)
            entry.remove_in_connector(edge.dst_conn)
            entry.remove_out_connector("OUT_" + edge.dst_conn[3:])
            continue
        nsdfg = edge.dst if on_src else edge.src
        if isinstance(nsdfg, nodes.NestedSDFG):
            # One connector per element, named after the scalar the nested SDFG splits its buffer into
            conn = edge.dst_conn if on_src else edge.src_conn
            for element, inner_name in connector_scalars(nsdfg, conn).items():
                piece = element_node(state, node, element)
                if on_src:
                    nsdfg.add_in_connector(inner_name)
                    state.add_edge(piece, None, nsdfg, inner_name, element_memlet(edge.data, element))
                else:
                    nsdfg.add_out_connector(inner_name)
                    state.add_edge(nsdfg, inner_name, piece, None, element_memlet(edge.data, element))
            state.remove_edge(edge)
            if on_src:
                nsdfg.remove_in_connector(conn)
            else:
                nsdfg.remove_out_connector(conn)
            continue
        for index, element in enumerate(elements):
            piece = element_node(state, node, element)
            if others is None:
                memlet = element_memlet(edge.data, element)
            else:
                other_node = edge.dst if on_src else edge.src
                memlet = Memlet(data=other_node.data, subset=others[index], other_subset="0")
            if on_src:
                state.add_edge(piece, edge.src_conn, edge.dst, edge.dst_conn, memlet)
            else:
                state.add_edge(edge.src, edge.src_conn, piece, edge.dst_conn, memlet)
        state.remove_edge(edge)

    # An ordering edge orders every element of its node; one between two nodes of the buffer is planned at both ends
    # and orders every element of the one before every element of the other
    def ends(end: nodes.Node) -> list[nodes.Node]:
        if isinstance(end, nodes.AccessNode) and end.data == name:
            return [piece for (key, element), piece in per_node.items() if key == id(end)]
        return [end]

    ordered: OrderedSet[int] = OrderedSet()
    for state, edge, node, on_src in ordering:
        if id(edge) in ordered:
            continue
        ordered.add(id(edge))
        for src in ends(edge.src):
            for dst in ends(edge.dst):
                state.add_edge(src, None, dst, None, Memlet())
        state.remove_edge(edge)
    # An element nothing reads (an unrolled copy whose value is dead) is a sink: tied to its map's exit, it stays in
    # the map, or codegen emits it after the map with the map's parameter undefined
    for state, node in accesses:
        entry = scope_of[id(node)]
        if entry is None:
            continue
        for (key, element), piece in per_node.items():
            if key == id(node) and state.out_degree(piece) == 0:
                state.add_nedge(piece, state.exit_node(entry), Memlet())
    for state, node in accesses:
        state.remove_node(node)
    del sdfg.arrays[name]
    return scalars
