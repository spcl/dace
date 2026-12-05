# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Fold the elementwise scaling around a contraction library node onto its ``alpha`` and ``beta``.

- ``X = b * X + a * T`` after the node that writes ``T``: the node writes ``X`` with ``alpha * a`` and ``beta = b``.
- ``T = a * Y`` feeding one operand: the node reads ``Y`` with ``alpha * a``.

``a`` and ``b`` are numbers, or a runtime scalar a GEMM reads through its ``_alpha`` / ``_beta`` connector.
"""

import copy
from dataclasses import dataclass
from typing import Any

import sympy

from dace import SDFG, data, symbolic
from dace.memlet import Memlet
from dace.sdfg import nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import SDFGState
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.canonicalize.loop_to_einsum import _tasklet_expr
from dace.transformation.transformation import explicit_cf_compatible


@dataclass(slots=True)
class Coefficient:
    """``number * scalar``: ``scalar`` is the outer edge of a runtime scalar read, or ``None``."""

    number: Any
    scalar: MultiConnectorEdge | None


@dataclass(slots=True)
class ScopeValue:
    """What a map chain down to its tasklets stores: ``value`` over one symbol per read container, the reads by
    name (inner edges at the innermost entry), and the one write edge into the innermost exit."""

    params: list[str]
    ranges: list
    value: Any
    reads: dict[str, MultiConnectorEdge]
    write: MultiConnectorEdge


@dataclass(slots=True)
class AddMap:
    """The elementwise ``X = b * X + a * T`` map: its outermost scope, the ``X`` access nodes, ``a`` and ``b``."""

    entry: nodes.MapEntry
    read: nodes.AccessNode | None
    write: nodes.AccessNode
    scale: Coefficient
    keep: Coefficient


def foldable_types() -> tuple[type, ...]:
    from dace.libraries.blas import nodes as blas  # Avoid import loop

    return (blas.Einsum, blas.MatMul, blas.Gemm, blas.BatchedMatMul, blas.Gemv)


def innermost_entry(state: SDFGState, entry: nodes.MapEntry) -> tuple[list[str], list, nodes.MapEntry]:
    """The parameters and ranges of a chain of maps from ``entry``, each holding only the next, and the innermost."""
    children = state.scope_children()
    params, ranges = [], []
    while True:
        params += entry.map.params
        ranges += list(entry.map.range)
        level = [n for n in children[entry] if n is not state.exit_node(entry)]
        if len(level) == 1 and isinstance(level[0], nodes.MapEntry):
            entry = level[0]
            continue
        return params, ranges, entry


def scope_value(state: SDFGState, outer: nodes.MapEntry) -> ScopeValue | None:
    """The value the map chain from ``outer`` stores, composed over its tasklets and the scalars between them."""
    params, ranges, entry = innermost_entry(state, outer)
    exit_node = state.exit_node(entry)
    body = [n for n in state.scope_children()[entry] if n is not exit_node]
    if not body or any(not isinstance(n, (nodes.Tasklet, nodes.AccessNode)) for n in body):
        return None
    writes = [e for e in state.in_edges(exit_node) if not e.data.is_empty()]
    if len(writes) != 1 or len(state.in_edges(exit_node)) != 1 or writes[0].data.wcr is not None:
        return None
    values: dict[nodes.Node, Any] = {}
    reads: dict[str, MultiConnectorEdge] = {}
    pending = [n for n in body if isinstance(n, nodes.Tasklet)]
    while pending:
        ready = [t for t in pending if all(e.src is entry or e.src in values for e in state.in_edges(t))]
        if not ready:
            return None
        for tasklet in ready:
            pending.remove(tasklet)
            expr = _tasklet_expr(tasklet)
            if expr is None or len(state.out_edges(tasklet)) != 1:
                return None
            subs = {}
            for edge in state.in_edges(tasklet):
                if edge.data.is_empty():
                    return None
                if edge.src is entry:
                    known = reads.setdefault(edge.data.data, edge)
                    if known.data.subset != edge.data.subset:
                        return None
                    subs[symbolic.pystr_to_symbolic(edge.dst_conn)] = sympy.Symbol(edge.data.data)
                else:
                    subs[symbolic.pystr_to_symbolic(edge.dst_conn)] = values[edge.src]
            value = expr.xreplace(subs)
            out = state.out_edges(tasklet)[0]
            values[tasklet] = value
            if isinstance(out.dst, nodes.AccessNode):
                if state.in_degree(out.dst) != 1 or not isinstance(out.dst.desc(state.sdfg), data.Scalar):
                    return None
                values[out.dst] = value
    if writes[0].src not in values:
        return None
    return ScopeValue(params, ranges, values[writes[0].src], reads, writes[0])


def at_point(memlet: Memlet, params: list[str]) -> bool:
    """``memlet`` addresses one element at exactly the map point ``params``."""
    return [str(b) for b, end, step in memlet.subset] == params and all(
        str(b) == str(e) for b, e, step in memlet.subset
    )


def coefficient(expr: Any, scalars: dict[str, MultiConnectorEdge]) -> Coefficient | None:
    """``expr`` as ``number * scalar``, ``scalar`` one of ``scalars`` (outer edges by name), else ``None``."""
    number, rest = expr.as_coeff_Mul()
    if not number.is_Number:
        return None
    number = int(number) if number.is_Integer else complex(number) if not number.is_real else float(number)
    if rest == 1:
        return Coefficient(number, None)
    if isinstance(rest, sympy.Symbol) and rest.name in scalars:
        return Coefficient(number, scalars[rest.name])
    return None


def scalar_reads(state: SDFGState, value: ScopeValue, exclude: tuple[str, ...]) -> dict[str, MultiConnectorEdge] | None:
    """The outer edges of the single-element reads of ``value`` other than ``exclude``, by name; ``None`` when a
    read is neither."""
    scalars: dict[str, MultiConnectorEdge] = {}
    for name, edge in value.reads.items():
        if name in exclude:
            continue
        desc = state.sdfg.arrays[name]
        outer = state.memlet_path(edge)[0]
        if desc.total_size != 1 or not isinstance(outer.src, nodes.AccessNode) or outer.src.desc(state.sdfg).transient:
            return None
        scalars[name] = outer
    return scalars


def linear_parts(value: Any, names: tuple[str, ...]) -> list[Any] | None:
    """The coefficients of ``value``, linear in the symbols ``names`` with no constant part."""
    symbols = [sympy.Symbol(n) for n in names]
    expanded = sympy.expand(value)
    parts = [sympy.expand(sympy.diff(expanded, s)) for s in symbols]
    if any(p.has(*symbols) for p in parts):
        return None
    if sympy.expand(expanded - sum(p * s for p, s in zip(parts, symbols))) != 0:
        return None
    return parts


def whole_scope(ranges: list, shape: Any) -> bool:
    """``ranges`` cover every element of ``shape`` once, from 0."""
    return len(ranges) == len(shape) and not any(
        not symbolic.equal_valued(0, b) or not symbolic.equal_valued(1, s) or symbolic.inequal_symbols(e, n - 1)
        for (b, e, s), n in zip(ranges, shape)
    )


def add_map(state: SDFGState, temp: nodes.AccessNode) -> AddMap | None:
    """The elementwise ``X = b * X + a * temp`` map ``temp`` feeds, over all of ``temp``."""
    outs = state.out_edges(temp)
    if len(outs) != 1 or not isinstance(outs[0].dst, nodes.MapEntry):
        return None
    outer = outs[0].dst
    value = scope_value(state, outer)
    if value is None or not whole_scope(value.ranges, temp.desc(state.sdfg).shape):
        return None
    target = value.write.data.data
    if temp.data not in value.reads or not at_point(value.write.data, value.params):
        return None
    if not at_point(value.reads[temp.data].data, value.params):
        return None
    if target in value.reads and not at_point(value.reads[target].data, value.params):
        return None
    scalars = scalar_reads(state, value, (temp.data, target))
    if scalars is None:
        return None
    parts = linear_parts(value.value, (temp.data, target))
    if parts is None:
        return None
    scale, keep = coefficient(parts[0], scalars), coefficient(parts[1], scalars)
    if scale is None or keep is None or scale.number == 0:
        return None
    read = state.memlet_path(value.reads[target])[0].src if target in value.reads else None
    written = state.memlet_path(value.write)[-1].dst
    if read is not None and (not isinstance(read, nodes.AccessNode) or read.data != target or state.in_degree(read)):
        return None
    if not isinstance(written, nodes.AccessNode) or written.data != target:
        return None
    if any(e.data.is_empty() for e in state.in_edges(outer)) or any(
        e.data.is_empty() for e in state.out_edges(state.exit_node(outer))
    ):
        return None
    return AddMap(outer, read, written, scale, keep)


def operand_names(state: SDFGState, node: nodes.LibraryNode) -> dict[str, None]:
    """Every container ``node`` reads, a view's viewed array included."""
    names: dict[str, None] = {}
    for edge in state.in_edges(node):
        names[edge.data.data] = None
        if isinstance(edge.src, nodes.AccessNode):
            names[edge.src.data] = None
            names.update((e.data.data, None) for e in state.in_edges(edge.src) if e.data.data is not None)
    return names


def same_layout(a: data.Data, b: data.Data) -> bool:
    return (
        a.dtype == b.dtype
        and a.storage == b.storage
        and len(a.shape) == len(b.shape)
        and not any(symbolic.inequal_symbols(x, y) for x, y in zip(a.shape, b.shape))
        and not any(symbolic.inequal_symbols(x, y) for x, y in zip(a.strides, b.strides))
    )


def whole_temp_output(
    sdfg: SDFG, state: SDFGState, node: nodes.LibraryNode, counts: dict[str, int]
) -> tuple[Any, Any, nodes.AccessNode] | None:
    """The edge into ``T``, the view hop (or ``None``) and ``T``, when ``node``'s one output writes the whole of a
    transient ``T`` used in this state alone, directly or through one view."""
    outs = [e for e in state.out_edges(node) if not e.data.is_empty()]
    if len(outs) != 1 or len(state.out_edges(node)) != 1 or not isinstance(outs[0].dst, nodes.AccessNode):
        return None
    view_edge, temp = None, outs[0].dst
    if isinstance(temp.desc(sdfg), data.View):
        hops = state.out_edges(temp)
        if len(hops) != 1 or state.in_degree(temp) != 1 or not isinstance(hops[0].dst, nodes.AccessNode):
            return None
        view_edge, temp = hops[0], hops[0].dst
    desc = temp.desc(sdfg)
    if not desc.transient or isinstance(desc, data.View) or state.in_degree(temp) != 1 or counts.get(temp.data) != 1:
        return None
    if sum(1 for n in state.data_nodes() if n.data == temp.data) != 1:
        return None
    full = Memlet.from_array(temp.data, desc).subset
    written = view_edge.data if view_edge is not None else outs[0].data
    written_subset = written.subset if written.data == temp.data else written.other_subset
    if written_subset is None or written_subset != full:
        return None
    return (view_edge if view_edge is not None else outs[0]), view_edge, temp


def coefficients_fit(node: nodes.LibraryNode, scale: Coefficient, keep: Coefficient | None) -> bool:
    """A runtime coefficient goes onto a GEMM's free ``_alpha`` / ``_beta`` connector only."""
    from dace.libraries.blas import nodes as blas  # Avoid import loop

    runtime = scale.scalar is not None or (keep is not None and keep.scalar is not None)
    if not runtime:
        return True
    if not isinstance(node, blas.Gemm) or node.beta_input:
        return False
    return scale.scalar is None or not node.alpha_input


def wire(state: SDFGState, node: nodes.LibraryNode, conn: str, outer: MultiConnectorEdge) -> None:
    """Read the runtime scalar ``outer`` reads into ``node``'s coefficient connector ``conn``."""
    node.add_in_connector(conn, force=True)
    # One element: the map's outer memlet counted one read per map point
    state.add_edge(
        outer.src, outer.src_conn, node, conn, Memlet(data=outer.data.data, subset=copy.deepcopy(outer.data.subset))
    )


def fold(sdfg: SDFG, state: SDFGState, node: nodes.LibraryNode, counts: dict[str, int]) -> bool:
    """Fold the add map after ``node`` onto it; ``False`` (graph untouched) when the contract does not hold."""
    from dace.libraries.blas import nodes as blas  # Avoid import loop

    if not symbolic.equal_valued(0, node.beta) or isinstance(node, blas.Gemm) and node.beta_input:
        return False
    output = whole_temp_output(sdfg, state, node, counts)
    if output is None:
        return False
    edge, view_edge, temp = output
    desc = temp.desc(sdfg)
    found = add_map(state, temp)
    if found is None or not coefficients_fit(node, found.scale, found.keep):
        return False
    target = found.write.data
    if not same_layout(desc, sdfg.arrays[target]) or target in operand_names(state, node):
        return False
    keeps = found.keep.scalar is not None or found.keep.number != 0
    # Gemm (``cin``) reads the prior output through a connector
    prior = "_c" if keeps and isinstance(node, blas.Gemm) and node.cin else None
    if prior is not None and found.read is None:
        return False

    state.remove_nodes_from(state.scope_subgraph(found.entry, include_entry=True, include_exit=True).nodes())
    state.remove_edge(edge)
    memlet = Memlet(data=target, subset=Memlet.from_array(target, sdfg.arrays[target]).subset)
    if view_edge is not None:
        memlet.other_subset = view_edge.data.subset if view_edge.data.data != temp.data else view_edge.data.other_subset
    state.add_edge(edge.src, edge.src_conn, found.write, None, memlet)
    state.remove_node(temp)
    sdfg.remove_data(temp.data, validate=False)
    if found.scale.number != 1:
        node.alpha = node.alpha * found.scale.number
    if found.scale.scalar is not None:
        node.alpha_input = True
        wire(state, node, "_alpha", found.scale.scalar)
    node.beta = found.keep.number
    if found.keep.scalar is not None:
        node.beta_input = True
        wire(state, node, "_beta", found.keep.scalar)
    if prior is not None:
        node.add_in_connector(prior, force=True)
        state.add_edge(found.read, None, node, prior, Memlet.from_array(target, sdfg.arrays[target]))
    elif found.read is not None and state.degree(found.read) == 0:
        state.remove_node(found.read)
    return True


def fold_operand(sdfg: SDFG, state: SDFGState, node: nodes.LibraryNode, counts: dict[str, int]) -> bool:
    """Fold ``T = a * Y`` feeding a GEMM operand onto its ``alpha``; ``False`` (graph untouched) otherwise."""
    from dace.libraries.blas import nodes as blas  # Avoid import loop

    if not isinstance(node, (blas.MatMul, blas.Gemm)):
        return False
    written = dict.fromkeys(e.data.data for e in state.out_edges(node) if not e.data.is_empty())
    for edge in state.in_edges(node):
        temp = edge.src
        if edge.dst_conn not in ("_a", "_b") or not isinstance(temp, nodes.AccessNode):
            continue
        desc = temp.desc(sdfg)
        if not desc.transient or isinstance(desc, data.View) or counts.get(temp.data) != 1:
            continue
        if state.in_degree(temp) != 1 or state.out_degree(temp) != 1:
            continue
        if sum(1 for n in state.data_nodes() if n.data == temp.data) != 1:
            continue
        producer = state.in_edges(temp)[0].src
        if not isinstance(producer, nodes.MapExit) or state.out_degree(producer) != 1:
            continue
        outer = state.entry_node(producer)
        if state.entry_node(outer) is not None:
            continue
        value = scope_value(state, outer)
        if value is None or not whole_scope(value.ranges, desc.shape) or value.write.data.data != temp.data:
            continue
        if not at_point(value.write.data, value.params):
            continue
        arrays = [n for n, e in value.reads.items() if at_point(e.data, value.params)]
        if len(arrays) != 1 or not same_layout(desc, sdfg.arrays[arrays[0]]) or arrays[0] in written:
            continue
        source = arrays[0]
        scalars = scalar_reads(state, value, (source,))
        parts = linear_parts(value.value, (source,)) if scalars is not None else None
        scale = coefficient(parts[0], scalars) if parts is not None else None
        if scale is None or scale.number == 0 or not coefficients_fit(node, scale, None):
            continue
        if any(e.data.is_empty() for e in state.in_edges(outer)) or any(
            e.data.is_empty() for e in state.out_edges(producer)
        ):
            continue
        read = state.memlet_path(value.reads[source])[0]
        if not isinstance(read.src, nodes.AccessNode):
            continue
        memlet = copy.deepcopy(edge.data)
        memlet.data = source
        state.remove_nodes_from(state.scope_subgraph(outer, include_entry=True, include_exit=True).nodes())
        state.remove_node(temp)
        sdfg.remove_data(temp.data, validate=False)
        state.add_edge(read.src, read.src_conn, node, edge.dst_conn, memlet)
        if scale.number != 1:
            node.alpha = node.alpha * scale.number
        if scale.scalar is not None:
            node.alpha_input = True
            wire(state, node, "_alpha", scale.scalar)
        return True
    return False


@explicit_cf_compatible
class BetaFold(ppl.Pass):
    """Fold the elementwise scaling around a contraction node onto its ``alpha`` and ``beta`` (module docstring)."""

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes | ppl.Modifies.Memlets | ppl.Modifies.Descriptors

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & ppl.Modifies.Nodes)

    def apply_pass(self, sdfg: SDFG, _: dict[str, Any]) -> int | None:
        kinds = foldable_types()
        count = 0
        for sd in sdfg.all_sdfgs_recursive():
            counts: dict[str, int] | None = None
            for state in sd.states():
                for node in [n for n in state.nodes() if isinstance(n, kinds)]:
                    if counts is None:
                        counts = {}
                        for st in sd.states():
                            for name in dict.fromkeys(n.data for n in st.data_nodes()):
                                counts[name] = counts.get(name, 0) + 1
                    while fold_operand(sd, state, node, counts):
                        count += 1
                    if fold(sd, state, node, counts):
                        count += 1
        return count or None


__all__ = ["BetaFold"]
