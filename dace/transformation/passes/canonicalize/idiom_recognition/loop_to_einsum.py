# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Lift a contraction / transpose loop nest to a single library node, and a guarded product of gathered rows to a
batched one."""

import ast
import copy
from typing import Any, NamedTuple, Union

import numpy
import sympy

import dace
from dace import SDFG, data, dtypes, subsets, symbolic
from dace.frontend.operations import detect_reduction_type
from dace.frontend.python import astutils
from dace.libraries.blas.nodes.batched_matmul import BATCH_INDEX, BatchedMatMul
from dace.libraries.blas.nodes.einsum import Einsum
from dace.libraries.blas.nodes.gemm import Gemm
from dace.libraries.blas.nodes.matmul import MatMul
from dace.libraries.linalg.nodes.transpose import Transpose
from dace.memlet import Memlet
from dace.ordered import OrderedSet
from dace.sdfg import nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion, SDFGState
from dace.sdfg.utils import enclosing_loops
from dace.symbolic import as_basic, as_expr, pystr_to_symbolic
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.canonicalize.idiom_recognition.candidates import candidate_loops
from dace.transformation.passes.canonicalize.loop_iteration_value import perfect_nest, replace_loop_with_state
from dace.transformation.passes.canonicalize.split_statements import value_edges
from dace.transformation.passes.canonicalize.zero_prior import zero_before_block
from dace.transformation.transformation import explicit_cf_compatible


class EinsumSpec(NamedTuple):
    """Everything needed to rebuild an ``Einsum`` node on the original arrays."""

    einsum_str: str
    alpha: object
    beta: object
    inputs: list[tuple[str, str, subsets.Subset, object]]  # (connector, array, subset, dtype)
    output: tuple[str, str, subsets.Subset, object]  # (connector, array, subset, dtype)
    #: ``(connector, op, mask)`` for each operand read through ``op`` (``conj``, ``real``, ``imag`` or ``mask``, the
    #: element where ``mask`` holds, zero elsewhere): a copy prepares it.
    prepared: tuple[tuple[str, str, str], ...] = ()


class TransposeSpec(NamedTuple):
    """Everything needed to rebuild a ``Transpose`` node on the original arrays."""

    src: str
    dst: str
    dtype: object
    src_subset: subsets.Subset
    dst_subset: subsets.Subset


def _is_single_element(desc: data.Data) -> bool:
    """A ``Scalar`` or a length-1 ``Array`` -- the frontend's per-read staging shape."""
    return isinstance(desc, data.Scalar) or (isinstance(desc, data.Array) and all(str(s) == "1" for s in desc.shape))


def sweeps_whole_array(order: list[str], ends: dict[str, object], desc: data.Data) -> bool:
    """Whether ``order`` (one parameter per axis, each running ``0 .. ends[param]``) covers all of ``desc``."""
    return all(
        symbolic.simplify(pystr_to_symbolic(ends[p]) - (extent - 1)) == 0 for p, extent in zip(order, desc.shape)
    )


#: Index letters, in the order ``LiftEinsum`` hands them out (kept identical so a
#: directly-matched einsum string is spelled the way the post-LoopToMap lift spells it).
EINSUM_CHARS = "ijklmnopqrstuvwxyzabcdefgh"


class _Axis(NamedTuple):
    """One iteration dimension of a nest: ``param`` runs ``begin .. begin + end`` inclusive, step 1."""

    param: str
    end: object
    #: The first value (a Fortran loop starts at 1); indices read ``param - begin`` as the axis.
    begin: object = 0


class _Nest(NamedTuple):
    """A matched iteration nest: its axes and the innermost scope holding the compute."""

    axes: list[_Axis]
    state: SDFGState
    entry: nodes.MapEntry | None


class _Leaf(NamedTuple):
    """An array read at a single point: ``array`` indexed by one expression per axis."""

    array: str
    idx: list[str]
    #: Whether the value read is the complex conjugate of the element.
    conjugate: bool = False
    #: Per dimension, the loop-invariant offset added to its axis (``A[i + nbase, l]``); empty for none.
    offsets: tuple[str, ...] = ()
    #: ``real`` or ``imag`` when the value read is that part of the element, else empty.
    part: str = ""
    #: The predicate on ``__in`` (the element) under which the element counts, zero elsewhere; empty for none.
    mask: str = ""

    def op(self) -> str:
        """What the operand copy applies to the element, empty for none."""
        return "conj" if self.conjugate else (self.part or ("mask" if self.mask else ""))


class _Product(NamedTuple):
    """A tasklet-level product: ``scale`` (a number) times every term."""

    scale: object
    terms: list[Union[_Leaf, "_Product", "SumTerm"]]


class SumTerm(NamedTuple):
    """A tasklet-level sum of two terms."""

    terms: list[Union[_Leaf, _Product, "SumTerm"]]


#: The casts that keep every value they convert (to the widest real and complex types).
WIDEST_CASTS = ("float64", "complex128")

#: The tasklet codes reading one part of a complex value.
PART_CODES = {"real": "__out = __in.real", "imag": "__out = __in.imag"}


def _loop_axis(loop: LoopRegion) -> _Axis | None:
    """``loop`` as one unit-stride axis, or ``None`` if it is not one."""
    if loop.inverted or not loop.loop_variable:
        return None
    init = loop_analysis.get_init_assignment(loop)
    end = loop_analysis.get_loop_end(loop)
    stride = loop_analysis.get_loop_stride(loop)
    if init is None or end is None or stride is None:
        return None
    if stride != 1 or any(str(free) == loop.loop_variable for free in pystr_to_symbolic(end - init).free_symbols):
        return None
    return _Axis(loop.loop_variable, symbolic.simplify(end - init), init)


def _map_axes(entry: nodes.MapEntry) -> list[_Axis] | None:
    """A map's params as axes -- one MapEntry carries SEVERAL, unlike a LoopRegion."""
    if any(not conn.startswith("IN_") for conn in entry.in_connectors):
        return None  # a dynamic map input can vary across the nest, so no index naming it is invariant
    axes = []
    for param, rng in zip(entry.map.params, entry.map.range):
        if rng[0] != 0 or rng[2] != 1:
            return None
        axes.append(_Axis(param, rng[1]))
    return axes


def _descend_maps(state: SDFGState, axes: list[_Axis], entry: nodes.MapEntry | None) -> _Nest | None:
    """Follow one chain of nested map scopes down from ``entry`` (or from ``state``'s top level when it is ``None``),
    appending each map's params to ``axes``."""
    children = state.scope_children()
    while True:
        if entry is not None:
            more = _map_axes(entry)
            if more is None:
                return None
            axes.extend(more)
        level = [n for n in children[entry] if not isinstance(n, nodes.MapExit)]
        inner = [n for n in level if isinstance(n, nodes.MapEntry)]
        if not inner:
            return _Nest(axes, state, entry)
        if len(inner) != 1 or any(isinstance(n, (nodes.Tasklet, nodes.NestedSDFG, nodes.LibraryNode)) for n in level):
            return None
        # A copy at this level is compute too; only the body's own reads and writes go with the nest
        if any(
            isinstance(n, nodes.AccessNode)
            and (entry is not None or any(isinstance(e.dst, nodes.AccessNode) for e in state.out_edges(n)))
            for n in level
        ):
            return None
        entry = inner[0]


def _nest_of(root: LoopRegion) -> _Nest | None:
    """The iteration nest rooted at a ``LoopRegion``."""
    nest = perfect_nest(root)
    if nest is None:
        return None
    axes = [_loop_axis(loop) for loop in nest[0]]
    return None if None in axes else _descend_maps(nest[1], axes, None)


def _nest_of_map(state: SDFGState, entry: nodes.MapEntry) -> _Nest | None:
    """The iteration nest of a map-form contraction rooted at ``entry``."""
    return _descend_maps(state, [], entry)


def _point_index(memlet: Memlet, expect_data: str | None = None) -> tuple[str, list[str]] | None:
    """``(array, one index expression per axis)`` for a single-element point access, else ``None``."""
    if memlet is None or memlet.is_empty() or memlet.data is None or memlet.dynamic:
        return None
    if expect_data is not None and memlet.data != expect_data:
        return None
    subset = memlet.subset
    if subset is None or subset.num_elements() != 1:
        return None
    idx = []
    for rb, re_, _ in subset.ndrange():
        if rb != re_:
            return None
        idx.append(str(rb).strip())
    return memlet.data, idx


def tasklet_expr(tasklet: nodes.Tasklet) -> symbolic.SymbolicType | None:
    """The tasklet's single assigned expression as a sympy expression, or ``None``."""
    if tasklet.code.language != dtypes.Language.Python:
        return None
    code = tasklet.code.code
    if not isinstance(code, list) or len(code) != 1:
        return None
    stmt = code[0]
    if not isinstance(stmt, (ast.Assign, ast.AnnAssign)) or stmt.value is None:
        return None
    if len(tasklet.out_connectors) != 1:
        return None
    try:
        expr = pystr_to_symbolic(astutils.unparse(stmt.value))
    except (TypeError, ValueError, AttributeError, sympy.SympifyError):
        return None
    # A comparison / logical tasklet (``__out = __in1 > __in2``) parses to a sympy RELATIONAL or BooleanFunction, which
    # cannot be divided or subtracted -- and is never a contraction anyway.
    if expr.is_Relational or isinstance(expr, sympy.logic.boolalg.BooleanFunction):
        return None
    return expr


def _product_scale(tasklet: nodes.Tasklet) -> sympy.Basic | None:
    """The numeric factor of a tasklet that multiplies ALL of its inputs together (``__out = 2.5 * __in2`` -> ``2.5``;
    ``__out = __in1 * __in2`` -> ``1``), else ``None``."""
    expr = tasklet_expr(tasklet)
    if expr is None or not tasklet.in_connectors:
        return None
    # A cast to the widest real or complex type keeps the value: ``complex128(alpha) * c`` is ``alpha * c``
    expr = expr.replace(
        lambda f: isinstance(f, sympy.Function) and str(f.func) in WIDEST_CASTS and len(f.args) == 1,
        lambda f: f.args[0],
    )
    expected = 1
    for conn in tasklet.in_connectors:
        expected *= pystr_to_symbolic(conn)
    try:
        ratio = symbolic.simplify(expr / expected)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    return ratio if as_basic(ratio).is_Number else None


def _minuend(tasklet: nodes.Tasklet) -> str | None:
    """The connector ``__in1`` of ``__out = __in1 - __in2`` -- a ``-=`` read/add/write -- else ``None``."""
    conns = list(tasklet.in_connectors)
    expr = tasklet_expr(tasklet)
    if len(conns) != 2 or expr is None:
        return None
    first, second = (as_expr(pystr_to_symbolic(c)) for c in conns)
    try:
        if symbolic.simplify(expr - first + second) == 0:
            return conns[0]
        return conns[1] if symbolic.simplify(expr - second + first) == 0 else None
    except (TypeError, ValueError):
        return None


def is_conj_tasklet(tasklet: nodes.Tasklet) -> bool:
    """``__out = conj(__in)``: one input, conjugated."""
    if len(tasklet.in_connectors) != 1 or tasklet.code.language != dtypes.Language.Python:
        return False
    code = tasklet.code.code
    if not isinstance(code, list) or len(code) != 1 or not isinstance(code[0], ast.Assign):
        return False
    call = code[0].value
    return (
        isinstance(call, ast.Call)
        and astutils.unparse(call.func) in ("conj", "np.conj", "numpy.conj", "conjugate", "np.conjugate")
        and len(call.args) == 1
        and not call.keywords
        and isinstance(call.args[0], ast.Name)
        and call.args[0].id in tasklet.in_connectors
    )


def part_of_tasklet(tasklet: nodes.Tasklet) -> str:
    """``real`` / ``imag`` for ``__out = __in.real`` / ``__out = __in.imag`` (any connector names), else empty."""
    if len(tasklet.in_connectors) != 1 or tasklet.code.language != dtypes.Language.Python:
        return ""
    code = tasklet.code.code
    if not isinstance(code, list) or len(code) != 1 or not isinstance(code[0], ast.Assign):
        return ""
    value = code[0].value
    if isinstance(value, ast.Attribute) and isinstance(value.value, ast.Name) and value.attr in PART_CODES:
        return value.attr if value.value.id in tasklet.in_connectors else ""
    return ""


def mask_of_tasklet(tasklet: nodes.Tasklet) -> str:
    """The predicate ``P`` of ``__out = __in if P else 0`` (the element where ``P`` holds, zero elsewhere), else
    empty."""
    if list(tasklet.in_connectors) != ["__in"] or tasklet.code.language != dtypes.Language.Python:
        return ""
    code = tasklet.code.code
    if not isinstance(code, list) or len(code) != 1 or not isinstance(code[0], ast.Assign):
        return ""
    value = code[0].value
    if not isinstance(value, ast.IfExp) or not isinstance(value.body, ast.Name) or value.body.id != "__in":
        return ""
    if not isinstance(value.orelse, ast.Constant) or value.orelse.value != 0:
        return ""
    return astutils.unparse(value.test)


def is_sum_tasklet(tasklet: nodes.Tasklet) -> bool:
    """``__out = __in1 + __in2`` -- the read/add/write half of an aug-assign."""
    conns = list(tasklet.in_connectors)
    if len(conns) != 2:
        return False
    expr = tasklet_expr(tasklet)
    if expr is None:
        return False
    try:
        return symbolic.simplify(expr - pystr_to_symbolic(conns[0]) - as_expr(pystr_to_symbolic(conns[1]))) == 0
    except (TypeError, ValueError):
        return False


def _resolve(
    state: SDFGState, sdfg: SDFG, edge: MultiConnectorEdge[Memlet], visited: OrderedSet[nodes.Node]
) -> _Leaf | _Product | None:
    """The value flowing along ``edge``, chasing back through single-element transient staging scalars and product
    tasklets to the leaf array reads."""
    src = edge.src
    if isinstance(src, nodes.MapEntry):  # scope boundary: the inner memlet is the point read
        origin = state.memlet_path(edge)[0].src
        if not isinstance(origin, nodes.AccessNode):
            return None
        got = _point_index(edge.data, origin.data)
        return None if got is None else _Leaf(*got)
    if isinstance(src, nodes.AccessNode):
        desc = sdfg.arrays.get(src.data)
        if desc is None:
            return None
        # A scalar the nest only reads holds a value set before it (``scal_exxalfa``): a coefficient
        if desc.transient and _is_single_element(desc) and state.in_degree(src) == 0:
            visited.add(src)
            got = _point_index(edge.data, src.data)
            return None if got is None else _Leaf(*got)
        if desc.transient and _is_single_element(desc):  # staging scalar: look through it
            if state.in_degree(src) != 1 or state.out_degree(src) != 1:
                return None
            visited.add(src)
            return _resolve(state, sdfg, state.in_edges(src)[0], visited)
        if state.in_degree(src) != 0:
            return None  # not a pure input to this nest
        visited.add(src)
        got = _point_index(edge.data, src.data)
        return None if got is None else _Leaf(*got)
    if isinstance(src, nodes.Tasklet):
        if is_conj_tasklet(src):
            return resolve_conjugate(state, sdfg, src, visited)
        if part_of_tasklet(src) or mask_of_tasklet(src):
            return resolve_part(state, sdfg, src, visited)
        return _resolve_tasklet(state, sdfg, src, visited)
    return None


def resolve_part(state: SDFGState, sdfg: SDFG, tasklet: nodes.Tasklet, visited: OrderedSet[nodes.Node]) -> _Leaf | None:
    """The point read whose real or imaginary part (or masked value) ``tasklet`` takes, marked with it."""
    if tasklet in visited or state.out_degree(tasklet) != 1:
        return None
    edges = value_edges(state.in_edges(tasklet))
    if len(edges) != 1:
        return None
    visited.add(tasklet)
    leaf = _resolve(state, sdfg, edges[0], visited)
    mask = mask_of_tasklet(tasklet)
    # The part of a masked element is the masked part: ``re(merge(c, 0, P)) = merge(re(c), 0, P)``
    if not isinstance(leaf, _Leaf) or leaf.conjugate or leaf.part or (leaf.mask and mask):
        return None
    return leaf._replace(part=part_of_tasklet(tasklet), mask=mask or leaf.mask)


def resolve_conjugate(
    state: SDFGState, sdfg: SDFG, tasklet: nodes.Tasklet, visited: OrderedSet[nodes.Node]
) -> _Leaf | None:
    """The point read ``tasklet`` conjugates, marked conjugated; ``None`` for a conjugated product."""
    if tasklet in visited or state.out_degree(tasklet) != 1:
        return None
    edges = value_edges(state.in_edges(tasklet))
    if len(edges) != 1:
        return None
    visited.add(tasklet)
    leaf = _resolve(state, sdfg, edges[0], visited)
    if not isinstance(leaf, _Leaf) or leaf.part:
        return None
    return leaf._replace(conjugate=not leaf.conjugate)


def _resolve_tasklet(
    state: SDFGState, sdfg: SDFG, tasklet: nodes.Tasklet, visited: OrderedSet[nodes.Node]
) -> _Product | SumTerm | None:
    """``tasklet`` as a product or a sum of its resolved inputs, or ``None``."""
    if tasklet in visited or state.out_degree(tasklet) != 1:
        return None
    scale = _product_scale(tasklet)
    adds = scale is None and is_sum_tasklet(tasklet)
    if scale is None and not adds:
        return None
    visited.add(tasklet)
    terms: list[_Leaf | _Product | SumTerm] = []
    for e in state.in_edges(tasklet):
        if e.data is None or e.data.is_empty():
            return None
        term = _resolve(state, sdfg, e, visited)
        if term is None:
            return None
        terms.append(term)
    if not terms:
        return None
    return SumTerm(terms) if adds else _Product(scale, terms)


def summands(term: _Leaf | _Product | SumTerm) -> list[tuple[object, list[_Leaf]]]:
    """``(numeric coefficient, operand leaves)`` of each product in a resolved term, its products distributed over
    its sums."""
    if isinstance(term, _Leaf):
        return [(sympy.Integer(1), [term])]
    if isinstance(term, SumTerm):
        return [summand for sub in term.terms for summand in summands(sub)]
    expanded = [(term.scale, [])]
    for sub in term.terms:
        expanded = [(c * sc, ls + sls) for c, ls in expanded for sc, sls in summands(sub)]
    return expanded


class _BodyValue(NamedTuple):
    """What the nest's innermost body computes: ``coeff * prod(leaves)`` accumulated
    (or assigned, when ``accumulates`` is False) into ``array`` at ``idx``."""

    array: str
    idx: list[str]
    coeff: object
    leaves: list[_Leaf]
    accumulates: bool
    write_node: nodes.AccessNode | None
    #: The further summands ``(coeff, leaves)`` of a sum of products, each accumulated like the first.
    more: tuple[tuple[object, list[_Leaf]], ...] = ()


def body_write(
    state: SDFGState, sdfg: SDFG, entry: nodes.MapEntry | None, body: list[nodes.Node]
) -> tuple[MultiConnectorEdge[Memlet], nodes.AccessNode | None] | None:
    """The single value edge the body writes out with, and its access node (out of the scope for a map nest)."""
    if entry is not None:
        out_edges = value_edges(state.in_edges(state.exit_node(entry)))
        if len(out_edges) != 1:
            return None
        tail = state.memlet_path(out_edges[0])[-1].dst
        return out_edges[0], tail if isinstance(tail, nodes.AccessNode) else None
    written = [
        n
        for n in body
        if isinstance(n, nodes.AccessNode)
        and state.in_degree(n) > 0
        and not (sdfg.arrays[n.data].transient and _is_single_element(sdfg.arrays[n.data]))
    ]
    if len(written) != 1 or state.out_degree(written[0]) != 0 or state.in_degree(written[0]) != 1:
        return None
    return state.in_edges(written[0])[0], written[0]


def fused_update(
    state: SDFGState, sdfg: SDFG, tasklet: nodes.Tasklet, out_slot: list, visited: OrderedSet[nodes.Node]
) -> _Product | None:
    """The product one tasklet adds to the element it re-reads, ``__out = __prior + s * __a * __b`` (Fortran's
    ``y(i) = y(i) - a * c(k) * x(i, k)`` in one statement), or ``None``."""
    expr = tasklet_expr(tasklet)
    in_edges = value_edges(state.in_edges(tasklet))
    if expr is None or len(in_edges) < 3 or tasklet in visited:
        return None
    prior = [
        e
        for e in in_edges
        if _point_index(e.data) == (out_slot[0], out_slot[1]) and isinstance(e.src, nodes.AccessNode)
    ]
    if len(prior) != 1:
        return None
    others = [e for e in in_edges if e is not prior[0]]
    product = sympy.Integer(1)
    for edge in others:
        product *= pystr_to_symbolic(edge.dst_conn)
    try:
        scale = symbolic.simplify((expr - pystr_to_symbolic(prior[0].dst_conn)) / product)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    if not as_basic(scale).is_Number:
        return None
    visited.add(tasklet)
    visited.add(prior[0].src)
    terms = [_resolve(state, sdfg, edge, visited) for edge in others]
    return None if any(t is None for t in terms) else _Product(scale, terms)


def body_term(
    state: SDFGState, sdfg: SDFG, out_edge: MultiConnectorEdge[Memlet], out_slot: list, visited: OrderedSet[nodes.Node]
) -> tuple[object, bool, bool] | None:
    """``(term, accumulates, negated)`` of the tasklet writing ``out_edge``: a WCR sum, an aug-assign that re-reads
    ``out_slot`` (``[array, idx]``), or a plain assignment."""
    if out_edge.data.wcr is not None:
        # WCR encoding: the producing tasklet IS the product, the sum lives on the edge.
        if detect_reduction_type(out_edge.data.wcr) != dtypes.ReductionType.Sum:
            return None
        term = _resolve_tasklet(state, sdfg, out_edge.src, visited)
        return None if term is None else (term, True, False)
    adder = out_edge.src
    in_edges = value_edges(state.in_edges(adder))
    minuend = _minuend(adder)
    if (minuend is None and not is_sum_tasklet(adder)) or len(in_edges) != 2:
        fused = fused_update(state, sdfg, adder, out_slot, visited)
        if fused is not None:
            return fused, True, False
        # Plain assignment (the pure-copy / transpose shape).
        term = _resolve_tasklet(state, sdfg, adder, visited)
        return None if term is None else (term, False, False)
    # Aug-assign encoding: one input re-reads the output slot, the other is the product.
    visited.add(adder)
    resolved = [_resolve(state, sdfg, e, visited) for e in in_edges]
    if any(r is None for r in resolved):
        return None
    prior = [i for i, r in enumerate(resolved) if isinstance(r, _Leaf) and [r.array, r.idx] == out_slot and not r.op()]
    if len(prior) != 1 or minuend not in (None, in_edges[prior[0]].dst_conn):
        return None
    return resolved[1 - prior[0]], True, minuend is not None


def body_value(nest: _Nest, sdfg: SDFG) -> _BodyValue | None:
    """Read the nest's body as one accumulate-or-assign of a product, or ``None``."""
    state, entry = nest.state, nest.entry
    body = [n for n in state.scope_children()[entry] if not isinstance(n, (nodes.MapEntry, nodes.MapExit))]
    found = body_write(state, sdfg, entry, body)
    if found is None:
        return None
    out_edge, write_node = found
    got = _point_index(out_edge.data, None if write_node is None else write_node.data)
    if got is None:
        return None
    out_array, out_idx = got
    visited: OrderedSet[nodes.Node] = OrderedSet()
    staged = out_edge.src
    # ``acc = acc + t`` writes its sum to a staging scalar first, which is copied to the output: look through it
    if isinstance(staged, nodes.AccessNode) and staged.data in sdfg.arrays:
        desc = sdfg.arrays[staged.data]
        if not (desc.transient and _is_single_element(desc)) or state.in_degree(staged) != 1:
            return None
        if state.out_degree(staged) != 1 or out_edge.data.wcr is not None:
            return None
        visited.add(staged)
        out_edge = state.in_edges(staged)[0]
    if not isinstance(out_edge.src, nodes.Tasklet):
        return None
    decoded = body_term(state, sdfg, out_edge, [out_array, out_idx], visited)
    if decoded is None:
        return None
    term, accumulates, negated = decoded
    if any(n not in visited and not (entry is None and n is write_node) for n in body):
        return None  # the body computes something the lifted node would drop
    sign = -1 if negated else 1
    (coeff, leaves), *more = [(sign * c, ls) for c, ls in summands(term)]
    return _BodyValue(out_array, out_idx, coeff, leaves, accumulates, write_node, tuple(more))


def axis_subset(idx: list[str], axes: dict[str, _Axis], offsets: tuple[str, ...] = ()) -> subsets.Range:
    """The whole-operand range a point access ``idx`` sweeps over the nest -- what
    memlet propagation out of the equivalent map produces, and what ``LiftEinsum``
    hands the ``Einsum`` node -- each dimension shifted by its ``offsets`` entry."""
    shifts = [pystr_to_symbolic(o) for o in offsets] if offsets else [0] * len(idx)
    return subsets.Range(
        [(shift, shift, 1) if i == "0" else (shift, axes[i].end + shift, 1) for i, shift in zip(idx, shifts)]
    )


def split_axis_offset(index: str, axes: dict[str, _Axis]) -> tuple[str, str] | None:
    """``(axis, offset)`` for an index ``axis + offset`` whose offset names no axis (``"0"`` for a plain axis or the
    literal ``0``; axis ``"0"`` for a fixed coordinate such as ``V[k - 1, j, l]``), else ``None``."""
    if index == "0" or index in axes:
        return index, "0" if index == "0" else str(axes[index].begin)
    expr = pystr_to_symbolic(index)
    named = [free for free in expr.free_symbols if str(free) in axes]
    if not named:
        return "0", index
    if len(named) != 1:
        return None
    offset = sympy.expand(expr - named[0])
    if any(str(free) in axes for free in offset.free_symbols):
        return None  # a scaled axis (``2*i``): not an offset
    return str(named[0]), str(offset + pystr_to_symbolic(axes[str(named[0])].begin))


def with_axis_offsets(leaf: _Leaf, axes: dict[str, _Axis]) -> _Leaf | None:
    """``leaf`` indexed by plain axes, the offsets it adds to them recorded, or ``None`` for another index."""
    parts = [split_axis_offset(i, axes) for i in leaf.idx]
    if any(part is None for part in parts):
        return None
    return leaf._replace(idx=[part[0] for part in parts], offsets=tuple(part[1] for part in parts))


def contraction_operands(nest: _Nest, value: _BodyValue, axes: dict) -> tuple[list[_Leaf], list[_Leaf]] | None:
    """The tensor operands and the at most one scalar coefficient of a contraction over every axis, or ``None``."""
    # Rectangular iteration space: a parameter-dependent bound (a triangular syrk-style
    # nest) contracts over less than the full product the einsum expansion assumes.
    for axis in nest.axes:
        bounds = pystr_to_symbolic(axis.end).free_symbols | pystr_to_symbolic(axis.begin).free_symbols
        if any(str(s) in axes for s in bounds):
            return None
    tensors, coeffs = [], []
    for leaf in value.leaves:
        if any(i != "0" and i not in axes for i in leaf.idx):
            return None  # an index that is not an axis parameter
        (tensors if any(i != "0" for i in leaf.idx) else coeffs).append(leaf)
    # >=2 tensor operands: a single one is a copy / transpose / reduction, not a matmul.
    if len(tensors) < 2 or len(coeffs) > 1 or any(c.op() for c in coeffs):
        return None
    if any(i != "0" and i not in axes for i in value.idx):
        return None
    if any(t.array == value.array for t in [*tensors, *coeffs]):
        return None  # the output feeds its own contraction -- a real loop-carried dependence
    out_chars = OrderedSet(i for i in value.idx if i != "0")
    in_chars = OrderedSet(i for t in tensors for i in t.idx if i != "0")
    if not out_chars:
        return None  # scalar output: a dot / full reduction, LoopToReduce's domain
    if not all(c in in_chars for c in out_chars):
        return None  # an output index no operand carries -- a broadcast, not a contraction
    if all(c in out_chars for c in in_chars):
        return None  # no contracted axis: elementwise or an outer product
    if in_chars != OrderedSet(axes):
        return None  # an axis indexes nothing -- lifting would silently drop its repetition
    return tensors, coeffs


def einsum_subscripts(operands: list[list[str]], out_idx: list[str]) -> str:
    """``"ab,bc->ac"`` for the operand and output index lists, letters in order of first use."""
    mapping: dict[str, str] = {}

    def term(idx: list[str]) -> str:
        for i in idx:
            if i != "0" and i not in mapping:
                mapping[i] = EINSUM_CHARS[len(mapping)]
        return "".join(mapping[i] for i in idx if i != "0")

    terms = [term(idx) for idx in operands]
    return f"{','.join(terms)}->{term(out_idx)}"


def direct_einsum(nest: _Nest, sdfg: SDFG, value: _BodyValue, repeats: bool) -> list[EinsumSpec] | None:
    """The ``Einsum`` specs for an accumulated contraction, one per summand in order, or ``None``."""
    if not value.accumulates or (repeats and value.write_node is not None and value.write_node.setzero):
        return None
    axes = {a.param: a for a in nest.axes}
    if len(axes) != len(nest.axes):
        return None  # a repeated parameter -- indices would be ambiguous
    out = with_axis_offsets(_Leaf(value.array, value.idx), axes)
    if out is None:
        return None
    output = ("_out", value.array, axis_subset(out.idx, axes, out.offsets), None)
    beta = _fold_coefficient(sdfg, value.array, value.write_node, repeats)
    specs = []
    for coeff, leaves in [(value.coeff, value.leaves), *value.more]:
        spec = summand_einsum(nest, value._replace(coeff=coeff, leaves=leaves, idx=out.idx), axes, beta, output)
        if spec is None:
            return None
        specs.append(spec)
        beta = 1.0  # every further summand adds onto the first
    return specs


def summand_einsum(nest: _Nest, value: _BodyValue, axes: dict, beta: object, output: tuple) -> EinsumSpec | None:
    """The ``Einsum`` spec of one summand ``value.coeff * prod(value.leaves)``, or ``None``."""
    leaves = [with_axis_offsets(leaf, axes) for leaf in value.leaves]
    if any(leaf is None for leaf in leaves):
        return None
    operands = contraction_operands(nest, value._replace(leaves=leaves), axes)
    if operands is None:
        return None
    tensors, coeffs = operands
    tensors.sort(key=lambda t: (t.array, tuple(t.idx), t.offsets, t.op()))  # canonical operand order
    einsum_str = einsum_subscripts([t.idx for t in tensors], value.idx)
    # Connector names are chosen so SORTED order is operand order: the ``Einsum``
    # expansion feeds ``*sorted(inputs)`` to the contraction, so the two must agree.
    inputs = [(f"_ein{i:02d}", t.array, axis_subset(t.idx, axes, t.offsets), None) for i, t in enumerate(tensors)]
    prepared = tuple((f"_ein{i:02d}", t.op(), t.mask) for i, t in enumerate(tensors) if t.op())
    if coeffs:
        inputs.append(("_alpha", coeffs[0].array, axis_subset(coeffs[0].idx, axes, coeffs[0].offsets), None))
    return EinsumSpec(einsum_str, value.coeff, beta, inputs, output, prepared)


def _fold_coefficient(sdfg: SDFG, array: str, write_node: nodes.AccessNode | None, repeats: bool) -> float:
    """The ``Einsum``'s ``beta``: ``out = alpha*contraction + beta*out_prior``."""
    if write_node is not None and write_node.setzero:
        return 0.0
    # Scoped to THIS sdfg so a same-named array in an unrelated nested SDFG cannot false-positive a prior writer.
    has_prior_writer = any(
        n.data == array
        and n is not write_node
        and any(e.data is not None and not e.data.is_empty() for e in st.in_edges(n))
        for st in sdfg.states()
        for n in st.data_nodes()
    )
    return 1.0 if (has_prior_writer or repeats or not sdfg.arrays[array].transient) else 0.0


def _direct_transpose(nest: _Nest, sdfg: SDFG, value: _BodyValue) -> TransposeSpec | None:
    """The ``Transpose`` spec for a pure 2-D cross-array transposed copy, or ``None``."""
    if value.accumulates or len(nest.axes) != 2 or len(value.leaves) != 1 or value.coeff != 1 or value.more:
        return None
    if any(axis.begin != 0 for axis in nest.axes):
        return None  # the whole-array check below assumes axes from 0
    params = OrderedSet(a.param for a in nest.axes)
    read = value.leaves[0]
    if read.op():
        return None  # a conjugate or real-part transpose is not a ``Transpose``
    if OrderedSet(read.idx) != params or OrderedSet(value.idx) != params:
        return None
    if read.idx != list(reversed(value.idx)):
        return None
    src, dst = read.array, value.array
    if src == dst:
        return None  # in-place symmetrization is LiftSymmetrize's domain
    sdesc, ddesc = sdfg.arrays.get(src), sdfg.arrays.get(dst)
    if sdesc is None or ddesc is None or len(sdesc.shape) != 2 or len(ddesc.shape) != 2:
        return None
    if sdesc.dtype != ddesc.dtype:
        return None
    ends = {a.param: a.end for a in nest.axes}
    if not sweeps_whole_array(read.idx, ends, sdesc) or not sweeps_whole_array(value.idx, ends, ddesc):
        return None  # the node transposes whole arrays; a partial nest would overwrite the rest
    full = lambda desc: subsets.Range([(0, s - 1, 1) for s in desc.shape])
    return TransposeSpec(src, dst, sdesc.dtype, full(sdesc), full(ddesc))


def _scope_boundary_is_ordered(state: SDFGState, entry: nodes.MapEntry) -> bool:
    """Whether an empty memlet crosses the scope boundary -- deleting the scope would lose it."""
    exit_node = state.exit_node(entry)
    return any(e.data.is_empty() for e in state.in_edges(entry)) or any(
        e.data.is_empty() for e in state.out_edges(exit_node)
    )


def _may_hold_map_contraction(state: SDFGState) -> bool:
    """Cheap NECESSARY condition for a map-form contraction, in ONE node walk: the state must hold a map AND a
    multiplication."""
    has_map, has_mul = False, False
    for node in state.nodes():
        if isinstance(node, nodes.MapEntry):
            has_map = True
        elif isinstance(node, nodes.Tasklet) and "*" in node.code.as_string:
            has_mul = True
        if has_map and has_mul:
            return True
    return False


def match_loop_nest(nest: _Nest | None, sdfg: SDFG, repeats: bool) -> list[EinsumSpec] | TransposeSpec | None:
    """The ``EinsumSpec`` list / ``TransposeSpec`` read directly off ``nest``, or ``None``."""
    if nest is None or len(nest.axes) < 2:
        return None
    value = body_value(nest, sdfg)
    if value is None:
        return None
    return direct_einsum(nest, sdfg, value, repeats) or _direct_transpose(nest, sdfg, value)


def operand_code(op: str, mask: str) -> str:
    """The tasklet that prepares one element of an operand read through ``op`` where ``mask`` holds, zero elsewhere."""
    value = {"conj": "conj(__in)", "real": "__in.real", "imag": "__in.imag"}.get(op, "__in")
    return f"__out = {value} if ({mask}) else 0" if mask else f"__out = {value}"


@explicit_cf_compatible
def prepared_copy(
    state: SDFGState, source: nodes.AccessNode, subset: subsets.Range, op: str, mask: str = ""
) -> tuple[nodes.AccessNode, subsets.Range]:
    """A transient holding ``op`` (``conj``, ``real`` or ``imag``) of ``source[subset]``, written by one elementwise
    map in ``state``, and its whole range: BLAS conjugates only together with a transpose and reads no part of a
    complex value, so the operand is prepared once, in ``O(size)``, before the contraction reads it."""
    sdfg = state.sdfg
    desc = sdfg.arrays[source.data]
    sizes = subset.size()
    # The part of a complex element is its real base type
    dtype = (
        desc.dtype
        if op not in PART_CODES
        else dtypes.dtype_to_typeclass(numpy.zeros(1, desc.dtype.type).real.dtype.type)
    )
    name, staged_desc = sdfg.add_transient(f"{source.data}_{op}", sizes, dtype, find_new_name=True)
    params = [f"__conj{d}" for d in range(len(sizes))]
    ranges = {p: f"0:{symbolic.symstr(size)}" for p, size in zip(params, sizes)}
    # A subset object, since a begin can hold a subscript (``ofsbeta[ityp]``) a memlet string cannot
    point = subsets.Range(
        [(begin + symbolic.pystr_to_symbolic(p),) * 2 + (1,) for p, (begin, end, step) in zip(params, subset.ranges)]
    )
    copy_node = state.add_access(name)
    state.add_mapped_tasklet(
        f"{name}_map",
        ranges,
        {"__in": Memlet(data=source.data, subset=point)},
        operand_code(op, mask),
        {"__out": Memlet(f"{name}[{', '.join(params)}]")},
        external_edges=True,
        input_nodes={source.data: source},
        output_nodes={name: copy_node},
    )
    return copy_node, subsets.Range.from_array(sdfg.arrays[name])


class LoopToEinsum(ppl.Pass):
    """Lift a contraction nest to an ``Einsum`` node, or a transpose nest to a ``Transpose`` node.

    With ``gathered=True`` the pass instead turns each guarded product of rows gathered by index into one
    ``BatchedMatMul`` (GPU target). It runs after the guards merge into one per nest, which the plain lift precedes.
    """

    CATEGORY: str = "Canonicalization"

    def __init__(self, gathered: bool = False) -> None:
        super().__init__()
        self.gathered = gathered

    def modifies(self) -> ppl.Modifies:
        if self.gathered:
            return ppl.Modifies.Everything
        return ppl.Modifies.CFG | ppl.Modifies.Nodes | ppl.Modifies.Memlets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & ppl.Modifies.CFG)

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        if self.gathered:
            return batch_gathered_products(sdfg, pipeline_results)
        count = self.lift_loops(sdfg, pipeline_results)
        count += self._lift_maps(sdfg)
        return count or None

    def lift_loops(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int:
        """Lift nests rooted at a ``LoopRegion``: the whole loop is spliced out."""
        # Outermost first: a match lifts the whole nest, a refused loop leaves its inner loops
        # candidates (a time loop around a matvec). Snapshot upfront -- a lift removes the nest.
        candidates: list[tuple[LoopRegion, SDFG]] = [
            (entry.loop, entry.owner) for entry in candidate_loops(sdfg, pipeline_results) if entry.loop.loop_variable
        ]

        lifted: set[LoopRegion] = set()
        for loop, root in candidates:
            parent = loop.parent_graph
            around = set(enclosing_loops(loop, across_nested=True))
            if around & lifted or not isinstance(parent, ControlFlowRegion) or loop not in parent.nodes():
                continue  # already spliced out (defensive)
            spec = match_loop_nest(_nest_of(loop), root, any(outer.sdfg is root for outer in around))
            if spec is None:
                continue
            if isinstance(spec, list):
                self.replace_with_einsum(parent, loop, spec)
            else:
                self._replace_with_transpose(parent, loop, spec)
            lifted.add(loop)
        return len(lifted)

    def _lift_maps(self, sdfg: SDFG) -> int:
        """Lift nests rooted at a top-level ``MapEntry``: the map scope is replaced in
        place, leaving the rest of its state alone."""
        candidates: list[tuple[SDFGState, nodes.MapEntry, SDFG]] = []
        for sd in sdfg.all_sdfgs_recursive():
            for state in sd.states():
                if not _may_hold_map_contraction(state):
                    continue  # cheap screen: no map, or no product to contract (one node walk)
                candidates.extend(
                    (state, node, sd) for node in state.scope_children()[None] if isinstance(node, nodes.MapEntry)
                )

        count = 0
        for state, entry, root in candidates:
            if entry not in state.nodes():
                continue  # swallowed by an earlier lift in the same state (defensive)
            if _scope_boundary_is_ordered(state, entry):
                continue  # an ordering memlet would be dropped with the scope; refuse
            repeats = any(outer.sdfg is root for outer in set(enclosing_loops(state, across_nested=True)))
            specs = match_loop_nest(_nest_of_map(state, entry), root, repeats)
            if not isinstance(specs, list) or len(specs) != 1 or specs[0].prepared:
                continue  # map-form transposes stay maps: no loop scaffold to remove; prepared operands and sums:
                # loop form only
            self._replace_map_with_einsum(state, entry, specs[0])
            count += 1
        return count

    def replace_with_einsum(self, parent: ControlFlowRegion, loop: LoopRegion, specs: list[EinsumSpec]) -> None:
        """One state per summand's ``Einsum``, in order, where the loop was."""
        label = loop.label + "_einsum"
        state = replace_loop_with_state(parent, loop, label)
        for index, spec in enumerate(specs):
            if index:
                state = parent.add_state_after(state, f"{label}_{index}")
            self.add_einsum(state, label, spec, fold_zeros=not index)

    def add_einsum(self, state: SDFGState, label: str, spec: EinsumSpec, fold_zeros: bool) -> None:
        node = Einsum(label)
        node.einsum_str = spec.einsum_str
        node.alpha = spec.alpha
        node.beta = spec.beta
        state.add_node(node)
        for conn, array, subset, dtype in spec.inputs:
            node.add_in_connector(conn, dtype)
            source, read = state.add_read(array), copy.deepcopy(subset)
            for prepared_conn, op, mask in spec.prepared:
                if prepared_conn == conn:
                    source, read = prepared_copy(state, source, subset, op, mask)
            state.add_edge(source, None, node, conn, Memlet(data=source.data, subset=read))
        out_conn, out_array, out_subset, out_dtype = spec.output
        node.add_out_connector(out_conn, out_dtype)
        state.add_edge(
            node, out_conn, state.add_write(out_array), None, Memlet(data=out_array, subset=copy.deepcopy(out_subset))
        )
        # Folding onto zeros stored just before the nest (``C[:] = 0``) is overwriting; covered, they are dead.
        zeros = zero_before_block(state, out_array) if fold_zeros and symbolic.equal_valued(1, node.beta) else None
        if zeros is not None and zeros.subset.covers_precise(out_subset, state.sdfg.facts()):
            node.beta = 0
            if not zeros.observed and out_subset.covers_precise(zeros.subset, state.sdfg.facts()):
                zeros.remove()

    def _replace_map_with_einsum(self, state: SDFGState, entry: nodes.MapEntry, spec: EinsumSpec) -> None:
        """Swap a map scope for an ``Einsum`` node in place, reusing the AccessNodes
        the scope already reads from / writes to (the rest of the state is untouched)."""
        scope = state.scope_subgraph(entry, include_entry=True, include_exit=True)
        node = Einsum(entry.map.label + "_einsum")
        node.einsum_str = spec.einsum_str
        node.alpha = spec.alpha
        node.beta = spec.beta
        state.add_node(node)
        # The operand order the spec fixes is authoritative
        sources = {e.src.data: e.src for e in state.in_edges(entry) if isinstance(e.src, nodes.AccessNode)}
        for conn, array, subset, dtype in spec.inputs:
            node.add_in_connector(conn, dtype)
            src = sources.get(array) or state.add_read(array)
            state.add_edge(src, None, node, conn, Memlet(data=array, subset=copy.deepcopy(subset)))
        out_conn, out_array, out_subset, out_dtype = spec.output
        node.add_out_connector(out_conn, out_dtype)
        exit_node = state.exit_node(entry)
        dst = next((e.dst for e in state.out_edges(exit_node) if isinstance(e.dst, nodes.AccessNode)), None)
        state.add_edge(
            node,
            out_conn,
            dst if dst is not None else state.add_write(out_array),
            None,
            Memlet(data=out_array, subset=copy.deepcopy(out_subset)),
        )
        # A source the einsum does not read (the prior value of an accumulated ``X``) still orders the nest after its
        # producer: beta=1 reads ``X`` in place through the output edge.
        for src in OrderedSet(e.src for e in state.in_edges(entry)):
            if isinstance(src, nodes.AccessNode) and not state.edges_between(src, node):
                state.add_nedge(src, node, Memlet())
        state.remove_nodes_from(scope.nodes())

    def _replace_with_transpose(self, parent: ControlFlowRegion, loop: LoopRegion, spec: TransposeSpec) -> None:
        state = replace_loop_with_state(parent, loop, loop.label + "_transpose")
        node = Transpose(loop.label + "_transpose", dtype=spec.dtype)
        state.add_node(node)
        state.add_edge(
            state.add_read(spec.src), None, node, "_inp", Memlet(data=spec.src, subset=copy.deepcopy(spec.src_subset))
        )
        state.add_edge(
            node, "_out", state.add_write(spec.dst), None, Memlet(data=spec.dst, subset=copy.deepcopy(spec.dst_subset))
        )


class Operand(NamedTuple):
    """An operand pool or shared matrix, with the index expression one iteration reads it at (``None`` if shared)."""

    data: str
    index: Any


class Product(NamedTuple):
    nest: LoopRegion
    branch: ControlFlowRegion
    state: SDFGState
    node: nodes.LibraryNode
    operands: dict[str, Operand]
    result: nodes.AccessNode


def operand(state: SDFGState, node: nodes.LibraryNode, conn: str) -> Operand | None:
    """The pool read at one index, or the whole shared matrix, ``node`` reads on ``conn``."""
    edge = next((e for e in state.in_edges(node) if e.dst_conn == conn), None)
    if edge is None or not isinstance(edge.src, nodes.AccessNode) or edge.data.subset is None:
        return None
    desc = state.sdfg.arrays[edge.data.data]
    ranges = edge.data.subset.ranges
    full = [r == (0, extent - 1, 1) for r, extent in zip(ranges, desc.shape)]
    if len(ranges) == 2 and all(full):
        return Operand(edge.data.data, None)
    if len(ranges) == 3 and all(full[1:]) and ranges[0][0] == ranges[0][1]:
        return Operand(edge.data.data, ranges[0][0])
    return None


def bindings_only(blocks) -> bool:
    """Whether ``blocks`` only bind symbols: copies of them may run again without repeating any work."""
    return all(isinstance(b, SDFGState) and not b.number_of_nodes() for b in blocks)


def written_in(region: ControlFlowRegion) -> set[str]:
    return {n.data for st in region.states() for n in st.data_nodes() if st.in_degree(n) > 0}


def control_reads(nest: LoopRegion) -> OrderedSet[str]:
    """The containers the nest's loop bounds, guards and interstate bindings read."""
    arrays = nest.sdfg.arrays
    regions = list(nest.all_control_flow_regions())
    memlets = [m for r in regions for e in r.edges() for m in e.data.get_read_memlets(arrays, include_scalars=True)]
    memlets += [
        m
        for r in regions
        if isinstance(r, (LoopRegion, ConditionalBlock))
        for m in r.get_meta_read_memlets(arrays, include_scalars=True)
    ]
    return OrderedSet(m.data for m in memlets)


def guarded_work_state(nest: LoopRegion) -> tuple[ControlFlowRegion, SDFGState] | None:
    """The one-branch guard of a compaction-shaped ``nest`` and the first state of that branch doing work, when
    everything else around it only binds symbols."""
    # Avoid import loop: loop_to_stream_compaction reaches this module through the codegen targets
    from dace.transformation.passes.canonicalize.idiom_recognition.loop_to_stream_compaction import (
        LoopToStreamCompaction,
    )

    found = LoopToStreamCompaction().match_nest(nest)
    if found is None:
        return None
    levels, guard = found
    if not all(bindings_only((*level.preamble, *level.tail)) for level in levels):
        return None
    if len(guard.branches) != 1 or guard.branches[0][0] is None:
        return None
    branch = guard.branches[0][1]
    chain = LoopToStreamCompaction().body_chain(branch)
    if chain is None:
        return None
    at = next((i for i, b in enumerate(chain) if isinstance(b, SDFGState) and b.number_of_nodes()), None)
    if at is None or not bindings_only(chain[:at]):
        return None
    return branch, chain[at]


def match(nest: LoopRegion) -> Product | None:
    found = guarded_work_state(nest)
    if found is None:
        return None
    branch, state = found
    libs = [n for n in state.nodes() if not isinstance(n, nodes.AccessNode)]
    if len(libs) != 1 or not isinstance(libs[0], (MatMul, Gemm)):
        return None
    node = libs[0]
    if isinstance(node, Gemm) and (not symbolic.equal_valued(0, node.beta) or "_cin" in node.in_connectors):
        return None
    operands = {conn: operand(state, node, conn) for conn in ("_a", "_b")}
    if any(op is None for op in operands.values()) or all(op.index is None for op in operands.values()):
        return None
    (out,) = state.out_edges(node)
    result = out.dst
    sdfg = state.sdfg
    desc = sdfg.arrays[result.data]
    if not (isinstance(result, nodes.AccessNode) and desc.transient and len(desc.shape) == 2):
        return None
    if out.data.subset.ranges != [(0, extent - 1, 1) for extent in desc.shape]:
        return None
    if {op.data for op in operands.values()} & written_in(nest):
        return None
    # The count and fill copies evaluate the guards and bindings before the nest writes anything, so they pick
    # the iterations the nest picks only when nothing the nest writes is read there.
    if control_reads(nest) & written_in(nest):
        return None
    inside = set(branch.states())
    if any(n.data == result.data for st in sdfg.states() if st not in inside for n in st.data_nodes()):
        return None
    return Product(nest, branch, state, node, operands, result)


def append_into(branch: ControlFlowRegion, state: SDFGState, cursor: str) -> None:
    """Bump ``cursor`` on the way into ``state``, the one path through ``branch``."""
    edges = branch.in_edges(state)
    if not edges:
        branch.add_state_before(state, f"{state.label}_append", is_start_block=True)
        edges = branch.in_edges(state)
    (edge,) = edges
    edge.data.assignments[cursor] = f"{cursor} + 1"


def read_from(branch: ControlFlowRegion, result: str, products: str, cursor: str) -> None:
    """Every access to ``result`` in ``branch`` becomes one to the ``cursor``-th product of ``products``."""
    at = (symbolic.pystr_to_symbolic(cursor),) * 2 + (1,)
    for state in branch.states():
        for edge in state.edges():
            ends = (edge.src, edge.dst)
            if edge.data.data == result:
                edge.data.data = products
                edge.data.subset = subsets.Range([at, *edge.data.subset.ranges])
            elif edge.data.other_subset is not None and any(
                isinstance(n, nodes.AccessNode) and n.data == result for n in ends
            ):
                edge.data.other_subset = subsets.Range([at, *edge.data.other_subset.ranges])
        for access in state.data_nodes():
            if access.data == result:
                access.data = products


def drop_after(branch: ControlFlowRegion, state: SDFGState) -> None:
    after = list(branch.bfs_nodes(state))[1:]
    for block in after:
        branch.remove_node(block)


def clone(product: Product, parent: ControlFlowRegion) -> tuple[LoopRegion, ControlFlowRegion, SDFGState]:
    memo: dict[int, Any] = {}
    nest = copy.deepcopy(product.nest, memo)
    parent.add_node(nest, ensure_unique_name=True)
    return nest, memo[id(product.branch)], memo[id(product.state)]


def rewrite(product: Product) -> None:
    # Avoid import loop: loop_to_stream_compaction reaches this module through the codegen targets
    from dace.transformation.passes.canonicalize.idiom_recognition.loop_to_stream_compaction import COUNT_DTYPE

    sdfg = product.state.sdfg
    parent = product.nest.parent_graph
    node, result = product.node, product.result
    was_start = parent.start_block is product.nest
    names = {}
    for role in ("count", "fill", "use", "npairs"):
        names[role] = sdfg.find_new_symbol(f"batched_{role}")
        sdfg.add_symbol(names[role], COUNT_DTYPE)
    npairs = symbolic.pystr_to_symbolic(names["npairs"])

    # Count the guarded iterations
    counting, branch, state = clone(product, parent)
    drop_after(branch, state)
    state.remove_nodes_from(list(state.nodes()))
    append_into(branch, state, names["count"])

    # Gather the indices of each product's operands
    filling, branch, state = clone(product, parent)
    drop_after(branch, state)
    state.remove_nodes_from(list(state.nodes()))
    append_into(branch, state, names["fill"])
    indices = {}
    for conn, op in product.operands.items():
        if op.index is None:
            continue
        indices[conn], unused = sdfg.add_array(
            f"batched_index{conn}", [npairs], COUNT_DTYPE, transient=True, find_new_name=True
        )
        store = state.add_tasklet(f"store{conn}", {}, {"__out"}, f"__out = {symbolic.symstr(op.index)}")
        state.add_edge(
            store, "__out", state.add_write(indices[conn]), None, Memlet(f"{indices[conn]}[{names['fill']}]")
        )

    # One batched product of them all
    desc = sdfg.arrays[result.data]
    products, unused = sdfg.add_array(
        f"batched_{result.data}", [npairs, *desc.shape], desc.dtype, transient=True, find_new_name=True
    )
    batched_state = parent.add_state(f"{node.label}_batched")
    batched = BatchedMatMul(f"{node.label}_batched")
    batched.transA, batched.transB = (node.transA, node.transB) if isinstance(node, Gemm) else (False, False)
    batched.alpha = node.alpha if isinstance(node, Gemm) else 1
    batched_state.add_node(batched)
    for conn, op in product.operands.items():
        src = sdfg.arrays[op.data]
        batched_state.add_edge(batched_state.add_read(op.data), None, batched, conn, Memlet.from_array(op.data, src))
        if conn in indices:
            batched.add_in_connector(BATCH_INDEX[conn])
            batched_state.add_edge(
                batched_state.add_read(indices[conn]),
                None,
                batched,
                BATCH_INDEX[conn],
                Memlet.from_array(indices[conn], sdfg.arrays[indices[conn]]),
            )
    batched_state.add_edge(
        batched, "_c", batched_state.add_write(products), None, Memlet.from_array(products, sdfg.arrays[products])
    )

    # The original nest reads its product from the batch, in place of its own
    state = product.state
    for edge in state.in_edges(node):
        state.remove_edge(edge)
        if state.degree(edge.src) == 0:
            state.remove_node(edge.src)
    state.remove_node(node)
    if state.degree(result) == 0:
        state.remove_node(result)
    read_from(product.branch, result.data, products, names["use"])
    sdfg.remove_data(result.data, validate=False)
    append_into(product.branch, state, names["use"])

    # count -> fill -> batched product -> use, where the nest was
    entry = parent.add_state_before(product.nest, f"{node.label}_count", is_start_block=was_start)
    parent.remove_edge(next(iter(parent.edges_between(entry, product.nest))))
    parent.add_edge(entry, counting, dace.InterstateEdge(assignments={names["count"]: "-1"}))
    counted = {names["npairs"]: f"{names['count']} + 1", names["fill"]: "-1"}
    parent.add_edge(counting, filling, dace.InterstateEdge(assignments=counted))
    parent.add_edge(filling, batched_state, dace.InterstateEdge())
    parent.add_edge(batched_state, product.nest, dace.InterstateEdge(assignments={names["use"]: "-1"}))


def batch_gathered_products(sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
    """Turn each guarded gathered matrix product of a loop nest into one ``BatchedMatMul`` over the guarded pairs."""
    rewritten = 0
    # Outermost first: a rewritten nest is not revisited, its copies are new blocks
    for entry in candidate_loops(sdfg, pipeline_results):
        region = entry.loop
        if not isinstance(region, LoopRegion) or not region.loop_variable:
            continue
        if isinstance(entry.parent, LoopRegion):
            continue
        product = match(region)
        if product is not None:
            rewrite(product)
            rewritten += 1
    return rewritten or None


__all__ = ["LoopToEinsum"]
