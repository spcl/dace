# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Convert in-body tasklets to ``TileBinop`` / ``TileUnop`` / ``TileITE`` / ``TileReduce``.

After :class:`InsertTileLoadStore` stages non-transient reads through tile transients,
the body still holds raw per-lane scalar tasklets. Walk the tile-tagged body NSDFGs and
replace each with the matching tile lib node, so the expanded loop body operates on
tile-shape register transients. Handles binary/unary/ITE/masked-write/reduction shapes
over Tile/Scalar/Symbol operands.
"""

import ast
import copy
import re
from collections.abc import Iterable, Iterator
from enum import Enum
from typing import Any, NamedTuple

import numpy as np

import dace
import dace.data as dd
from dace import data, dtypes, properties, subsets, symbolic
from dace.frontend.operations import detect_reduction_type
from dace.libraries.tileops import (
    MaskedCopyLibraryNode,
    TileBinop,
    TileFMA,
    TileGather,
    TileITE,
    TileMaskGen,
    TileReduce,
    TileScatter,
    TileUnop,
)
from dace.libraries.tileops.kinds import TILE
from dace.memlet import Memlet
from dace.optionals import required
from dace.sdfg import SDFG
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.nodes import AccessNode, CodeBlock, LibraryNode, Node, Tasklet
from dace.sdfg.state import SDFGState, SymbolResolver
from dace.symbolic import as_basic, as_expr
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.passes import split_tasklets as split_tasklets_mod
from dace.transformation.passes.analysis.map_scope import map_body_nodes
from dace.transformation.passes.relax_integer_powers import exponent_relaxes_to_ipow
from dace.transformation.passes.vectorization.utils.broadcast import is_scalar_or_len1_source, splat_scalar_to_tile
from dace.transformation.passes.vectorization.utils.errors import VectorizeUnsupported
from dace.transformation.passes.vectorization.utils.map_predicates import (
    check_tile_widths,
    map_tile_widths,
    tile_body_nsdfgs,
)
from dace.transformation.passes.vectorization.utils.pass_invariants import (
    assert_invariant,
    innermost_tile_maps,
    logical_binops_are_bool,
    mask_connectors_are_bool,
    no_duplicate_connector_edges,
    no_memlet_dim_mismatch,
)
from dace.transformation.passes.vectorization.utils.tasklets import (
    lane_loop_code,
    materialise_lane_id_index_tile,
    stripped_tasklet_body,
)
from dace.transformation.passes.vectorization.utils.tile_access import affine_coeff_for, affine_offset_for

#: Binary ops -> :class:`TileBinop`. Comparisons produce bool tile outputs -> :class:`TileITE`
#: cond input. ``pow``/``ipow`` are the function-form power spellings; ``**`` stays for any
#: exponent ``PowerOperatorExpansion``/``RelaxIntegerPowers`` did not rewrite.
_SUPPORTED_BINOPS = {
    "+",
    "-",
    "*",
    "/",
    "%",
    "py_mod",
    "c_mod",
    "**",
    "pow",
    "ipow",
    "min",
    "max",
    "atan2",
    "hypot",
    "fmod",
    "<",
    "<=",
    ">",
    ">=",
    "==",
    "!=",
    "&&",
    "||",
    "&",
    "|",
    "^",
    ">>",
    "<<",
}

#: Binops in function-call form ``op(a, b)``, not infix. ``**`` keeps its own infix case below.
FUNCTION_FORM_BINOPS = ("min", "max", "py_mod", "c_mod", "atan2", "hypot", "fmod", "pow", "ipow")

#: Call spellings a function-form binop can carry. The sympy symbolic printer emits the
#: runtime's variadic ``Min``/``Max`` (capitalized); missing this alias left CloudSC's
#: ``Min(1.0, __t0)`` unmatched and forced the orchestrator to refuse the whole SDFG.
_CALL_ALIASES = {"min": ("min", "Min"), "max": ("max", "Max")}


def call_spellings(op: str) -> tuple[str, ...]:
    # Every name ``op`` can appear under in a function-form call body.
    return _CALL_ALIASES.get(op, (op,))


#: Comparison ops: result dtype ``bool`` regardless of operand dtype (``double > double
#: -> bool``). :meth:`_convert_binop`'s mixed-dtype guard excludes output dtype from
#: operand-uniformity for these.
_COMPARISON_BINOPS = {"<", "<=", ">", ">=", "==", "!="}

#: Reduction ops -> :class:`TileReduce`: associative subset of :data:`_SUPPORTED_BINOPS`
#: (excludes non-associative ``-`` / ``/``).
_SUPPORTED_REDUCE_OPS = {"+", "*", "min", "max"}

#: The reduction types ``TileReduce`` folds, one per entry of ``_SUPPORTED_REDUCE_OPS``.
FOLDABLE_REDUCTIONS = {
    dtypes.ReductionType.Sum,
    dtypes.ReductionType.Product,
    dtypes.ReductionType.Min,
    dtypes.ReductionType.Max,
}

#: The conflict resolution each supported reduction op accumulates with.
_REDUCE_OP_WCR = {
    "+": "lambda a, b: a + b",
    "*": "lambda a, b: a * b",
    "min": "lambda a, b: min(a, b)",
    "max": "lambda a, b: max(a, b)",
}

#: ``TileUnop.op`` labels this pass lowers to, matched against the tasklet body
#: (after the DaCe paren wrap is stripped). The leading ``-`` form aliases ``neg``.
SUPPORTED_UNOPS = {
    "neg",
    "not",
    "abs",
    "exp",
    "log",
    "sqrt",
    "sin",
    "cos",
    "tan",
    "asin",
    "acos",
    "atan",
    "sinh",
    "cosh",
    "floor",
    "ceil",
    "tanh",
    # numpy>=2 ``sign``, under the runtime's own function name -- which is what the frontend puts
    # in the tasklet body, so the call-form matcher below finds it without an alias table.
    "sign_numpy_2",
}

#: Registered dtype-cast call names (``float64`` / ``int32`` / ...), from the dtype
#: registry (never hardcoded). A call ``[dace.]<dtype>(<arg>)`` -> ``TileUnop`` whose
#: ``op`` IS the dtype name (an explicit per-lane cast). Set membership (not a regex)
#: excludes non-cast calls like ``int_floor``.
_CAST_OP_NAMES = frozenset(s.split("::")[-1] for s in dace.dtypes.TYPECLASS_TO_STRING.values())


def call_argument(text: str, prefix: str) -> str | None:
    """The argument text of ``text`` when it is one call (or parenthesis) ``prefix...)`` whose ``prefix`` ends in the
    opening parenthesis that the last character closes, else ``None``: ``f(a) * f(b)`` starts with ``f(`` and ends
    with ``)`` but is no call of ``f``."""
    if not (text.startswith(prefix) and text.endswith(")") and prefix.endswith("(")):
        return None
    depth = 0
    for i in range(len(prefix) - 1, len(text)):
        depth += {"(": 1, ")": -1}.get(text[i], 0)
        if depth == 0:
            return text[len(prefix) : -1] if i == len(text) - 1 else None
    return None


def unwrapped(text: str) -> str:
    """``text`` without one pair of parentheses that encloses all of it."""
    inner = call_argument(text, "(")
    return text if inner is None else inner.strip()


def _cast_call_inner(rhs: str) -> tuple[str, str] | None:
    # If ``rhs`` is a dtype-cast call ``[dace.]<dtype>(<arg>)``, return ``(dtype_name, arg)`` (``dtype_name`` a
    # registered cast op); else ``None``.
    rhs = rhs.strip()
    open_idx = rhs.find("(")
    if open_idx < 0:
        return None
    name = rhs[:open_idx].strip()
    name = name.removeprefix("dace.")
    if name not in _CAST_OP_NAMES:
        return None
    inner = call_argument(rhs, rhs[: open_idx + 1])
    return (name, inner.strip()) if inner is not None and inner.strip() else None


def numeric_constant_domain(rhs: str) -> str | None:
    """Numeric domain of a bare compile-time literal ``rhs``: ``"int"`` for an integer
    literal, ``"float"`` for a floating-point literal, ``None`` when ``rhs`` is not a pure
    numeric constant (a symbol, an expression with free symbols, or unparseable).

    Drives the "constant stays a single-element broadcast" decision: a scalar produced by
    a pure ``out = <literal>`` (or a same-domain ``out = TYPE(<literal>)`` cast) is a
    narrowed compile-time constant that the consuming tile op splats across lanes, so it
    must NOT be materialised as a per-lane fill tile. Domain is read off the sympy literal
    type (``Integer`` vs ``Float``), never a hardcoded dtype.
    """
    try:
        expr = dace.symbolic.pystr_to_symbolic(rhs)
    except Exception:  # noqa: BLE001 -- unparseable RHS is not a numeric constant
        return None
    if expr is None or expr.free_symbols or not bool(expr.is_number):
        return None
    if expr.is_Integer:
        return "int"
    if expr.is_Float:
        return "float"
    return None  # bare Rational / complex / unrecognised literal -- treat as non-simple


def dtype_numeric_domain(dtype: dtypes.typeclass) -> str | None:
    """Numeric domain of a DaCe descriptor ``dtype``: ``"int"`` (signed/unsigned integer),
    ``"float"`` (floating point), else ``None`` (bool / complex / no numpy mapping).

    Inferred from the numpy dtype kind so no specific dtype is hardcoded; the classifier
    only ever compares the *kind* (int vs fp) of a constant against its target descriptor.
    """
    if dtype is None:
        return None
    try:
        npdt = np.dtype(dtype.as_numpy_dtype())
    except Exception:  # noqa: BLE001 -- exotic dtype without a numpy mapping
        return None
    if np.issubdtype(npdt, np.integer):
        return "int"
    if np.issubdtype(npdt, np.floating):
        return "float"
    return None


def is_same_domain_constant(rhs: str, target_dtype: dtypes.typeclass) -> bool:
    """True iff ``rhs`` is a pure compile-time numeric constant whose domain matches
    ``target_dtype``'s domain -- an integer literal into an integer dtype, or a
    floating-point literal into a floating-point dtype. Sees THROUGH one dtype-cast layer,
    so both a bare literal (``0.125``) and a cast-of-literal (``dace.float16(0.125)``) are
    matched against the target descriptor's domain.

    Such a constant is a same-domain narrowing (``dace.float16(0.125)`` into a float16
    tile): value-preserving in kind, so it stays a single-element broadcast operand fed
    straight to the tile intrinsic. A CROSS-domain literal (fp -> int, int -> fp) is a
    genuine numeric conversion (truncation / promotion) and is deliberately excluded --
    those keep the real, materialised lowering, matching the frontend's conversion
    semantics. Symbols / free-symbol expressions are not constants and return False.
    """
    lit = rhs.strip()
    hit = _cast_call_inner(lit)
    if hit is not None:
        lit = hit[1]  # peel one dtype-cast layer: TYPE(<literal>) -> <literal>
    lit_domain = numeric_constant_domain(lit)
    return lit_domain is not None and lit_domain == dtype_numeric_domain(target_dtype)


def ordering_edge(edge: MultiConnectorEdge[Memlet], tokens: list[Node]) -> bool:
    """Whether ``edge`` only orders: an empty memlet, or one to or from an ordering token of ``tokens``."""
    return (edge.data is not None and edge.data.is_empty()) or edge.src in tokens or edge.dst in tokens


def data_in_edges(state: SDFGState, node: Node) -> dict[str | None, Any]:
    """In-edges of ``node`` keyed by destination connector, EXCLUDING ordering edges (:func:`ordering_edge`).

    An empty memlet carries no data -- it is a happens-before ORDERING edge minted by
    ``StateFusionExtended`` for a WAR/WAW hazard. It has no connector, so it lands under the
    ``None`` key and then flows into the bulk ``in_edges.values()`` removal at the end of
    every conversion, silently deleting a dependency the rest of the pipeline still needs.
    """
    tokens = state.adjacent_tokens(node)
    return {e.dst_conn: e for e in state.in_edges(node) if not ordering_edge(e, tokens)}


def data_out_edges(state: SDFGState, node: Node) -> list[MultiConnectorEdge[Memlet]]:
    """Out-edges of ``node`` carrying data, in order, EXCLUDING empty ordering memlets.

    Every conversion resolves the produced value as ``out_edges[0]``; an ordering edge
    sorting first would wire the lib node's result connector to a connector-less endpoint
    and drop the real output (``s1251``: ``TileBinop`` validation fails on a ``None``
    output). See :func:`data_in_edges`.
    """
    tokens = state.adjacent_tokens(node)
    return [e for e in state.out_edges(node) if not ordering_edge(e, tokens)]


def reanchor_order_edges(state: SDFGState, tasklet: Tasklet, replacement: Node) -> None:
    """Move ``tasklet``'s happens-before order onto the node that replaces it.

    Called just before the tasklet is removed. ``replacement`` is the new lib node, or -- for
    a conversion that lowers to a plain AN->AN copy -- the copy's DESTINATION AccessNode:
    anchoring an incoming ordering edge on the node the tasklet wrote preserves
    "predecessor before this write", and an outgoing one preserves "this write before
    successor", with no new reachability either way.

    An order is an empty edge or a token pair (:meth:`~dace.sdfg.state.SDFGState.add_order`): the tasklet's tokens
    go with it, since the order they carried now runs through ``replacement``.
    """
    before, after = state.ordering_neighbors(tasklet)
    tokens = state.adjacent_tokens(tasklet)
    state.carry_order(before, after, [replacement], [replacement])
    for token in tokens:
        state.remove_node(token)
        if not any(n.data == token.data for other in state.sdfg.states() for n in other.data_nodes()):
            state.sdfg.remove_data(token.data, validate=False)


def normalize_python_tasklet_body(body: str) -> str | None:
    # Rewrite Python boolean syntax (``or`` / ``and``) to the C forms (``||`` / ``&&``) the binop detectors match.
    if "@" in body:
        return None
    out = re.sub(r"\bor\b", "||", body)
    out = re.sub(r"\band\b", "&&", out)
    return out


def free_symbol_names(expr: str) -> list[str]:
    """Free-symbol names of ``expr``, empty when it does not parse. Sorted: the caller reports
    the first hit in a message, and a set of strings iterates by ``PYTHONHASHSEED``."""
    try:
        return sorted(str(s) for s in dace.symbolic.pystr_to_symbolic(expr).free_symbols)
    except Exception:  # noqa: BLE001
        return []


def lane_dependent_through_interstate_assignment(
    inner_state: SDFGState, expr: str, iter_vars: tuple[str, ...]
) -> str | None:
    """Name of the symbol in ``expr`` whose interstate definition ties it to a tile iter_var,
    or ``None`` when every symbol in ``expr`` is genuinely tile-invariant.

    :meth:`ConvertTaskletsToTileOps._is_lane_id_dependent` only sees the names SPELLED in
    ``expr``. The frontend routes an array element into a tasklet through an interstate
    assignment (``b_index = b[i]``), so the body reads a bare ``b_index`` that names no
    iter_var yet holds a different value in every lane. "Does not mention an iter_var" is
    not "is loop-invariant": resolve the assignment chain before believing it.
    """
    names = free_symbol_names(expr)
    if not names:
        return None  # a literal operand -- no need to walk the edges
    assignments = {
        sym: rhs for edge in inner_state.sdfg.all_interstate_edges() for sym, rhs in edge.data.assignments.items()
    }
    pending = [s for s in names if s in assignments]
    seen = set()
    while pending:
        name = pending.pop(0)
        if name in seen:
            continue
        seen.add(name)
        for sym in free_symbol_names(assignments[name]):
            if sym in iter_vars:
                return name
            if sym in assignments:
                pending.append(sym)
    return None


class SymbolSide(Enum):
    """Which operand of a binary operation is the symbol or literal; the other one is the in-connector."""

    LEFT = "a"
    RIGHT = "b"


class BinopMatch(NamedTuple):
    """A binary-operation tasklet ``out_conn = a_conn op b_conn``."""

    out_conn: str
    a_conn: str
    b_conn: str
    op: str


class FmaMatch(NamedTuple):
    """A fused multiply-add tasklet ``out_conn = a_conn * b_conn + c_conn``."""

    out_conn: str
    a_conn: str
    b_conn: str
    c_conn: str


class SymbolBinopMatch(NamedTuple):
    """A binary-operation tasklet with one in-connector and one symbolic operand on ``symbol_side``."""

    out_conn: str
    a_conn: str
    op: str
    symbol_side: SymbolSide
    symbol_expr: str


class TwoSymbolsBinopMatch(NamedTuple):
    """A binary-operation tasklet whose two operands are both symbolic expressions."""

    out_conn: str
    op: str
    expr_a: str
    expr_b: str


class ConditionalWriteMatch(NamedTuple):
    """A tasklet writing ``val_arg`` to ``out_conn`` when ``cond_arg`` holds."""

    out_conn: str
    cond_arg: str
    val_arg: str


def lane_id_dependent(expr: str, iter_vars: tuple[str, ...]) -> bool:
    """Whether ``expr`` references any tile iter_var (a lane-id-dependent Symbol)."""
    try:
        tokens = set(as_basic(dace.symbolic.SymExpr(expr)).free_symbols)
    except Exception:  # noqa: BLE001
        tokens = set()
    return any(str(s) in iter_vars for s in tokens)


def detect_const_assign(tasklet: Tasklet) -> tuple[str, str] | None:
    """``(out_conn, expr)`` for a 0-in-connector ``_o = <literal or Symbol>``; else ``None``."""
    if len(tasklet.in_connectors) != 0 or len(tasklet.out_connectors) != 1:
        return None
    body = stripped_tasklet_body(tasklet)
    out_conn = next(iter(tasklet.out_connectors))
    if not body.startswith(f"{out_conn} = "):
        return None
    rhs = body[len(f"{out_conn} = ") :].strip()
    rhs = unwrapped(rhs)
    if not rhs:
        return None
    # Reject op shapes (handled by other detectors): no top-level binary operator,
    # no function-call with comma-separated args.
    for op_token in (
        " + ",
        " - ",
        " * ",
        " / ",
        " % ",
        " ** ",
        " < ",
        " > ",
        " == ",
        " != ",
        " <= ",
        " >= ",
        " and ",
        " or ",
    ):
        if op_token in rhs:
            return None
    # Reject function-form binops / ITE.
    for fn in ("min(", "max(", "pow(", "ipow(", "ITE("):
        if rhs.startswith(fn):
            return None
    return out_conn, rhs


def tile_body_tasklets(
    sdfg: dace.SDFG, widths: tuple[int, ...]
) -> Iterator[tuple[SDFGState, Tasklet, dace.nodes.MapEntry, tuple[str, ...]]]:
    """Every tasklet in the body of an innermost tile map, nested SDFGs included, as ``(state, tasklet, map entry,
    tile iter-vars)``."""
    for _, state, entry, iter_vars in innermost_tile_maps(sdfg, widths):
        body = map_body_nodes(state, entry)
        pairs = [(state, node) for node in body if isinstance(node, Tasklet)]
        for nested in body:
            if isinstance(nested, dace.nodes.NestedSDFG):
                pairs += [
                    (parent, node) for node, parent in nested.sdfg.all_nodes_recursive() if isinstance(node, Tasklet)
                ]
        for owner, tasklet in pairs:
            yield owner, tasklet, entry, iter_vars


def lane_id_const_assign_violations(sdfg: dace.SDFG, widths: tuple[int, ...]) -> Iterator[tuple[str, str]]:
    """Every ``_o = <expr>`` zero-input assign in an innermost tile map whose ``expr`` differs per lane, as
    ``(message, map label)``: :meth:`ConvertTaskletsToTileOps.convert_const_assign` would splat lane 0's value."""
    converter = ConvertTaskletsToTileOps(widths)
    for owner, tasklet, entry, iter_vars in tile_body_tasklets(sdfg, widths):
        detected = converter.reaches_const_assign(owner, tasklet)
        if detected is None or not data_out_edges(owner, tasklet):
            continue
        expr = str(detected[1])
        hidden = lane_dependent_through_interstate_assignment(owner, expr, iter_vars)
        if lane_id_dependent(expr, iter_vars) or hidden is not None:
            yield (
                (
                    f"{owner.sdfg.name}.{owner.label}: broadcast source {expr!r} of tasklet {tasklet.label!r} varies "
                    f"per lane of the tile {iter_vars}; splatting it across the tile would write lane 0's value"
                ),
                entry.map.label,
            )


def pair_part_read(state: SDFGState, tasklet: Tasklet) -> bool:
    """Whether ``tasklet`` is ``r = x[0]`` or ``r = x[1]`` on a read of a whole complex pair (``ComplexToRealPairs``):
    tiling widens the read into the pair tile whose part :meth:`ConvertTaskletsToTileOps.detect_pair_part` lowers."""
    if len(tasklet.in_connectors) != 1 or len(tasklet.out_connectors) != 1:
        return False
    out_conn, a_conn = next(iter(tasklet.out_connectors)), next(iter(tasklet.in_connectors))
    if stripped_tasklet_body(tasklet) not in (f"{out_conn} = {a_conn}[0]", f"{out_conn} = {a_conn}[1]"):
        return False
    edge = data_in_edges(state, tasklet).get(a_conn)
    return edge is not None and edge.data.data is not None and tuple(edge.data.subset.size())[-1:] == (2,)


def unlowerable_indexed_read_violations(sdfg: dace.SDFG, widths: tuple[int, ...]) -> Iterator[tuple[str, str]]:
    """Every tasklet of an innermost tile map that subscripts an array connector in a form other than the plain
    per-lane gather ``_o = _arr[_idx]``, as ``(message, map label)``: no tile op lowers it, so its operands would
    be widened around a scalar body."""
    converter = ConvertTaskletsToTileOps(widths)
    for owner, tasklet, entry, _ in tile_body_tasklets(sdfg, widths):
        if tasklet.language != dace.dtypes.Language.Python or converter._detect_indirection(tasklet) is not None:
            continue
        if pair_part_read(owner, tasklet):
            continue
        subscripted = {
            node.value.id
            for statement in tasklet.code.code
            for node in ast.walk(statement)
            if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)
        } & set(tasklet.in_connectors)
        if subscripted:
            yield (
                (
                    f"{owner.sdfg.name}.{owner.label}: tasklet {tasklet.label!r} indexes {sorted(subscripted)} inside "
                    f"``{stripped_tasklet_body(tasklet)}``, which no tile op lowers"
                ),
                entry.map.label,
            )


def lane_invariant_source(state: SDFGState, edge: MultiConnectorEdge[Memlet], iter_vars: tuple[str, ...]) -> bool:
    """Whether everything ``edge`` is computed from is provably the same for every lane of the tile: no memlet reads
    at a tile iter-var and no tasklet names one. A nested SDFG upstream is not looked into, so it counts as varying."""
    seen = set()
    pending = [edge]
    while pending:
        current = pending.pop()
        if current.data.subset is not None and {str(s) for s in current.data.subset.free_symbols} & set(iter_vars):
            return False
        source = current.src
        if source in seen:
            continue
        seen.add(source)
        if isinstance(source, dace.nodes.NestedSDFG):
            return False
        if isinstance(source, Tasklet):
            if source.language != dace.dtypes.Language.Python or lane_id_dependent(
                stripped_tasklet_body(source).split("=", 1)[-1], iter_vars
            ):
                return False
        if not isinstance(source, dace.nodes.MapEntry):
            pending.extend(state.in_edges(source))
    return True


def invariant_reduction_addend_violations(sdfg: dace.SDFG, widths: tuple[int, ...]) -> Iterator[tuple[str, str]]:
    """Every reduction of an innermost tile map, a WCR into a destination that no tile iter-var indexes, whose
    addend is the same for every lane, as ``(message, map label)``: the addend never widens to a tile, so no tile-op
    fold expresses it (``WidenAccesses`` lowers the copyback to a ``reduce_accum`` tasklet that
    :meth:`ConvertTaskletsToTileOps._convert_one` refuses once tiling has begun; TSVC s317 ``q *= 0.99``)."""
    for _, state, entry, iter_vars in innermost_tile_maps(sdfg, widths):
        for edge in state.in_edges(state.exit_node(entry)):
            reduces = edge.data.wcr is not None and edge.data.subset is not None
            if reduces and not {str(s) for s in edge.data.subset.free_symbols} & set(iter_vars):
                if lane_invariant_source(state, edge, iter_vars):
                    yield (
                        (
                            f"{state.sdfg.name}.{state.label}: the reduction ``{edge.data.wcr}`` into {edge.data.data} "
                            f"adds the same value on every lane of the tile {iter_vars}, so no tile-op fold expresses it"
                        ),
                        entry.map.label,
                    )


def unfoldable_reduction_violations(sdfg: dace.SDFG, widths: tuple[int, ...]) -> Iterator[tuple[str, str]]:
    """Every reduction of an innermost tile map, a WCR into a destination that no tile iter-var indexes, whose
    combiner is none of ``+``, ``*``, ``min``, ``max``, as ``(message, map label)``: ``TileReduce`` folds no other
    (``and``, ``or``, ``^``), so its ``reduce_accum`` tasklet matches no tile-op shape once tiling has begun."""
    for _, state, entry, iter_vars in innermost_tile_maps(sdfg, widths):
        for edge in state.in_edges(state.exit_node(entry)):
            reduces = edge.data.wcr is not None and edge.data.subset is not None
            if not reduces or {str(s) for s in edge.data.subset.free_symbols} & set(iter_vars):
                continue
            if detect_reduction_type(edge.data.wcr) not in FOLDABLE_REDUCTIONS:
                yield (
                    (
                        f"{state.sdfg.name}.{state.label}: the reduction ``{edge.data.wcr}`` into {edge.data.data} has "
                        f"no tile-op fold (only +, *, min, max fold)"
                    ),
                    entry.map.label,
                )


def python_ternary(rhs: str) -> tuple[str, str, str] | None:
    """``(cond, then, else)`` of a right-hand side that is one Python ``then if cond else else``, else ``None``."""
    try:
        value = ast.parse(rhs, mode="eval").body
    except SyntaxError:
        return None
    if not isinstance(value, ast.IfExp):
        return None
    return ast.unparse(value.test), ast.unparse(value.body), ast.unparse(value.orelse)


def expression_names(expr: str) -> set[str]:
    """The identifiers an expression reads."""
    return {node.id for node in ast.walk(ast.parse(expr, mode="eval")) if isinstance(node, ast.Name)}


def match_binary_forms(
    body: str, out_conn: str, a: str, b: str, ops: Iterable[str], allow_function_form: bool = True
) -> tuple[str, str, str] | None:
    """Match ``body`` against infix or function-form ``out_conn = lhs <op> rhs``; returns ``(lhs, rhs, op)``."""
    pairs = ((a, b), (b, a)) if a != b else ((a, b),)
    for op in ops:
        for lhs, rhs in pairs:
            if op in FUNCTION_FORM_BINOPS:
                if not allow_function_form:
                    continue
                forms = tuple(
                    form
                    for name in call_spellings(op)
                    for form in (f"{out_conn} = {name}({lhs}, {rhs})", f"{out_conn} = ({name}({lhs}, {rhs}))")
                )
            else:
                forms = (f"{out_conn} = {lhs} {op} {rhs}", f"{out_conn} = ({lhs} {op} {rhs})")
            if body in forms:
                return lhs, rhs, op
    return None


def split_top_level(text: str, sep: str) -> tuple[str, str] | None:
    """Split ``text`` at the first occurrence of ``sep`` outside parentheses; ``None`` if absent or either side empty."""
    depth = 0
    step = len(sep)
    for i in range(len(text) - step + 1):
        ch = text[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif depth == 0 and text[i : i + step] == sep:
            left, right = text[:i].strip(), text[i + step :].strip()
            return (left, right) if left and right else None
    return None


def parse_unary_rhs(rhs: str, allow_not: bool = False) -> tuple[str, str] | None:
    """Parse unary RHS ``cast(e)``, ``-e``, optional ``not e``, or ``op(e)`` into ``(op, operand)``."""
    rhs = unwrapped(rhs.strip())
    hit = _cast_call_inner(rhs)
    if hit is not None:
        return hit[0], hit[1]
    if rhs.startswith("-"):
        expr = unwrapped(rhs[1:].strip())
        if expr:
            return "neg", expr
    if allow_not and rhs.startswith("not "):
        expr = unwrapped(rhs[4:].strip())
        if expr:
            return "not", expr
    for op in SUPPORTED_UNOPS:
        if op in ("neg", "not"):
            continue
        for pref in (op, f"math.{op}", f"std::{op}"):
            argument = call_argument(rhs, f"{pref}(")
            if argument is not None:
                expr = unwrapped(argument.strip())
                if expr:
                    return op, expr
    return None


class IteMatch(NamedTuple):
    """A ternary if-then-else tasklet: ``out_conn = cond ? then_arg : else_arg``.

    The ``*_is_symbol`` flags tell an argument that is a symbol or literal from one that is an in-connector.
    """

    out_conn: str
    cond: str
    then_arg: str
    else_arg: str
    then_is_symbol: bool
    else_is_symbol: bool
    cond_is_symbol: bool


@properties.make_properties
@transformation.explicit_cf_compatible
class ConvertTaskletsToTileOps(ppl.Pass):
    """Convert in-body tasklets to tile lib nodes (first slice: binary Tile+Tile only).

    :ivar widths: Per-tile-dim widths; mirrors :class:`InsertTileLoadStore`.
    """

    CATEGORY: str = "Vectorization"

    widths = properties.Property(
        dtype=tuple,
        default=(8,),
        desc="Per-dim tile widths, innermost-last; length in {1, 2, 3}.",
    )
    body_widths = properties.Property(
        dtype=tuple,
        default=(8,),
        desc="Widths of the body being converted: a map tiles only its params that index no reduction target.",
    )
    as_tile_iota = properties.Property(
        dtype=bool,
        default=False,
        desc="Produce lane-dependent symbol tiles as TileIota nodes instead of CPP tasklets.",
    )

    def __init__(self, widths: tuple[int, ...] = (8,), as_tile_iota: bool = False) -> None:
        """Build the pass.

        :param widths: Per-tile-dim widths.
        :param as_tile_iota: Produce lane-dependent symbol tiles as ``TileIota`` nodes.
        :raises ValueError: If ``widths`` length is not in ``{1, 2, 3}``.
        """
        super().__init__()
        check_tile_widths("ConvertTaskletsToTileOps", widths)
        self.widths = tuple(widths)
        self.body_widths = self.widths
        self.as_tile_iota = as_tile_iota

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes | ppl.Modifies.Memlets | ppl.Modifies.Tasklets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self) -> list[type[ppl.Pass] | ppl.Pass]:
        return []

    def _resolve_symbol_operand(
        self, inner_state: SDFGState, expr: str, iter_vars: tuple[str, ...]
    ) -> tuple[str, str | None, str | None]:
        # Resolve a Symbol-shaped operand into either:
        if not iter_vars or not lane_id_dependent(expr, iter_vars):
            if iter_vars:
                hidden = lane_dependent_through_interstate_assignment(inner_state, expr, iter_vars)
                if hidden is not None:
                    raise VectorizeUnsupported(
                        f"symbol operand {expr!r} varies per lane through the interstate "
                        f"assignment defining {hidden!r}; inlining it as an invariant Symbol "
                        f"would broadcast lane 0 across the tile"
                    )
            return "Symbol", expr, None
        an_name = self.materialise_lane_id_tile(inner_state, expr, iter_vars)
        return "Tile", None, an_name

    def materialise_lane_id_tile(
        self, inner_state: SDFGState, expr: str, iter_vars: tuple[str, ...], dtype: dace.typeclass = dace.int64
    ) -> str:
        # Mint a per-lane tile of ``dtype`` (an index: int64) = ``expr`` at ``(iter_var_k -> iter_var_k + __l_k)``.

        return materialise_lane_id_index_tile(
            inner_state, expr, iter_vars, tuple(self.body_widths), as_tile_iota=self.as_tile_iota, dtype=dtype
        ).data

    def _find_mask_an(self, inner_state: SDFGState) -> AccessNode | None:
        # Find the AccessNode that :class:`TileMaskGen` WRITES to (its ``_o`` target).
        for n in inner_state.nodes():
            if not isinstance(n, TileMaskGen):
                continue
            for out_edge in inner_state.out_edges(n):
                if out_edge.src_conn == "_o" and isinstance(out_edge.dst, AccessNode):
                    return out_edge.dst
        # Cross-state fallback: the mask may come from a TileMaskGen in an earlier state. Lowering the op
        # unmasked is benign for elementwise ops but folds past-the-tail lanes into a TileReduce.
        sdfg = inner_state.sdfg
        mask_names = {
            e.dst.data
            for s in sdfg.states()
            for n in s.nodes()
            if isinstance(n, TileMaskGen)
            for e in s.out_edges(n)
            if e.src_conn == "_o" and isinstance(e.dst, AccessNode)
        }
        if len(mask_names) == 1:
            mask_name = next(iter(mask_names))
            existing = next((n for n in inner_state.nodes() if isinstance(n, AccessNode) and n.data == mask_name), None)
            return existing if existing is not None else inner_state.add_access(mask_name)
        return None

    def _wire_mask(self, inner_state: SDFGState, lib_node: LibraryNode, mask_an: AccessNode) -> None:
        # Wire ``mask_an -> lib_node._mask`` with a full-tile subset memlet.
        if mask_an is None:
            return
        subset = ", ".join(f"0:{w}" for w in self.body_widths)
        existing = [e for e in inner_state.in_edges(lib_node) if e.dst_conn == "_mask"]
        if existing:
            # AND-combine: a ``_mask`` edge is already wired (e.g. a masked-write ``cond``
            # on a store already carrying the tile iteration mask). Emit ``TileBinop(op='&')``
            # over the two bool tiles and rewire -- the new condition gates in addition.
            existing_edge = existing[0]
            combined = self._and_mask_tiles(inner_state, existing_edge.src, mask_an)
            inner_state.remove_edge(existing_edge)
            self._lock_mask_storage(inner_state.sdfg, combined.data)
            inner_state.add_edge(combined, None, lib_node, "_mask", dace.Memlet(f"{combined.data}[{subset}]"))
            return
        self._lock_mask_storage(inner_state.sdfg, mask_an.data)
        inner_state.add_edge(mask_an, None, lib_node, "_mask", dace.Memlet(f"{mask_an.data}[{subset}]"))

    def _lock_mask_storage(self, sdfg: SDFG, name: str) -> None:
        # Give a mask tile the ``Register`` storage the section 10.2 descriptor lock demands.
        desc = sdfg.arrays.get(name)
        if not isinstance(desc, dace.data.Array) or not desc.transient:
            return
        if desc.dtype != dace.bool_ or tuple(desc.shape) != tuple(self.body_widths):
            return
        desc.storage = dace.dtypes.StorageType.Register

    def _and_mask_tiles(self, inner_state: SDFGState, an_a: AccessNode, an_b: AccessNode) -> AccessNode:
        # Mint a bool tile ``= an_a && an_b`` via :class:`TileBinop`, return its output AccessNode.
        sdfg = inner_state.sdfg
        widths = tuple(self.body_widths)
        name, _ = sdfg.add_array(
            "_mask_and",
            shape=widths,
            dtype=dace.bool_,
            transient=True,
            storage=dace.dtypes.StorageType.Register,
            find_new_name=True,
        )
        binop = TileBinop(name="mask_and", widths=widths, op="&&", kind_a="Tile", kind_b="Tile")
        inner_state.add_node(binop)
        subset = ", ".join(f"0:{w}" for w in widths)
        inner_state.add_edge(an_a, None, binop, "_a", dace.Memlet(f"{an_a.data}[{subset}]"))
        inner_state.add_edge(an_b, None, binop, "_b", dace.Memlet(f"{an_b.data}[{subset}]"))
        combined = inner_state.add_access(name)
        inner_state.add_edge(binop, "_c", combined, None, dace.Memlet(f"{name}[{subset}]"))
        return combined

    def _detect_binop(self, tasklet: Tasklet) -> BinopMatch | None:
        # If ``tasklet`` is a simple binary ``_out = _a <op> _b`` body, return ``(out_conn, a_conn, b_conn, op)``.
        if len(tasklet.out_connectors) != 1 or len(tasklet.in_connectors) not in (1, 2):
            return None
        body = normalize_python_tasklet_body(stripped_tasklet_body(tasklet))
        if body is None:
            return None
        out_conn = next(iter(tasklet.out_connectors))
        in_conns = list(tasklet.in_connectors)
        a_conn, b_conn = (in_conns[0], in_conns[0]) if len(in_conns) == 1 else (in_conns[0], in_conns[1])
        hit = match_binary_forms(
            body, out_conn, a_conn, b_conn, _SUPPORTED_BINOPS, allow_function_form=len(in_conns) == 2
        )
        return BinopMatch(out_conn, hit[0], hit[1], hit[2]) if hit is not None else None

    def _detect_fma(self, tasklet: Tasklet) -> FmaMatch | None:
        # If ``tasklet`` is a fused multiply-add ``__out = fma(__a, __b, __c)`` over three data connectors, return
        # ``(out_conn, a_conn, b_conn, c_conn)`` (``a*b + c``); else ``None``.
        if len(tasklet.out_connectors) != 1 or len(tasklet.in_connectors) != 3:
            return None
        if tasklet.language is not dace.dtypes.Language.Python:
            return None
        body = normalize_python_tasklet_body(stripped_tasklet_body(tasklet))
        if body is None:
            return None
        out_conn = next(iter(tasklet.out_connectors))
        m = re.match(r"^(\w+)\s*=\s*\(?\s*fma\(\s*(\w+)\s*,\s*(\w+)\s*,\s*(\w+)\s*\)\s*\)?$", body)
        if m is None:
            return None
        o, a, b, c = m.groups()
        if o != out_conn or {a, b, c} != set(tasklet.in_connectors):
            return None
        return FmaMatch(out_conn, a, b, c)

    def _detect_binop_with_symbol(self, tasklet: Tasklet) -> SymbolBinopMatch | None:
        # Detect a binop with ONE Tile/Scalar operand and ONE Symbol operand.
        if len(tasklet.in_connectors) != 1 or len(tasklet.out_connectors) != 1:
            return None
        body = stripped_tasklet_body(tasklet)
        out_conn = next(iter(tasklet.out_connectors))
        a_conn = next(iter(tasklet.in_connectors))
        body = normalize_python_tasklet_body(body)
        if body is None:
            return None
        # Strip outer parens (DaCe wraps the RHS).
        rhs = body[len(f"{out_conn} = ") :]
        rhs = unwrapped(rhs)
        # For each op, split the rhs into ``<a_conn> <op> <expr>`` or ``<expr> <op> <a_conn>``.
        for op in _SUPPORTED_BINOPS:
            if op in FUNCTION_FORM_BINOPS:
                # min(_a, expr) / min(expr, _a) -- both orderings, every accepted spelling.
                for name in call_spellings(op):
                    for sym_side in (SymbolSide.RIGHT, SymbolSide.LEFT):
                        if sym_side is SymbolSide.RIGHT:
                            prefix, sep = f"{name}({a_conn}, ", ")"
                        else:
                            prefix, sep = f"{name}(", f", {a_conn})"
                        if rhs.startswith(prefix) and rhs.endswith(sep):
                            expr = rhs[len(prefix) : -len(sep)] if sep else rhs[len(prefix) :]
                            expr = expr.strip()
                            if expr and a_conn not in expr.split():
                                return SymbolBinopMatch(out_conn, a_conn, op, sym_side, expr)
            else:
                sep = f" {op} "
                if sep not in rhs:
                    continue
                lhs_part, rhs_part = rhs.split(sep, 1)
                if lhs_part.strip() == a_conn:
                    # Form ``_a <op> <expr>``; symbol on side b.
                    expr = rhs_part.strip()
                    if expr and a_conn not in expr.split():
                        return SymbolBinopMatch(out_conn, a_conn, op, SymbolSide.RIGHT, expr)
                if rhs_part.strip() == a_conn:
                    # Form ``<expr> <op> _a``; symbol on side a.
                    expr = lhs_part.strip()
                    if expr and a_conn not in expr.split():
                        return SymbolBinopMatch(out_conn, a_conn, op, SymbolSide.LEFT, expr)
        return None

    def _detect_affine_unit_with_symbol(self, tasklet: Tasklet) -> SymbolBinopMatch | None:
        # Detect a 1-tile-operand body AFFINE in that operand with unit coefficient.
        if len(tasklet.in_connectors) != 1 or len(tasklet.out_connectors) != 1:
            return None
        out_conn = next(iter(tasklet.out_connectors))
        a_conn = next(iter(tasklet.in_connectors))
        body = normalize_python_tasklet_body(stripped_tasklet_body(tasklet))
        if body is None or not body.startswith(f"{out_conn} = "):
            return None
        rhs = body[len(f"{out_conn} = ") :].strip()

        try:
            expr = symbolic.pystr_to_symbolic(rhs)
        except Exception:  # noqa: BLE001 -- unparseable RHS: not an affine body
            return None
        # Poly-based affine helpers return None for non-affine / degree>1 / relational.
        # Only |coeff| == 1 maps to a single-symbol binop; others need a multiply too.
        coeff = affine_coeff_for(as_expr(expr), a_conn)
        offset = affine_offset_for(as_expr(expr), a_conn)
        if coeff is None or offset is None:
            return None
        if coeff == 1:
            return SymbolBinopMatch(out_conn, a_conn, "+", SymbolSide.RIGHT, str(offset))
        if coeff == -1:
            return SymbolBinopMatch(out_conn, a_conn, "-", SymbolSide.LEFT, str(offset))
        return None  # |coeff| != 1 needs a multiply too -- deferred

    def _reads_scalar_operand_inline(self, node: Node) -> bool:
        # True if ``node`` is a compute tasklet that reads a Scalar operand as an INLINE broadcast when converted -- a
        # plain binop (``_o = _a <op> _b``), a binop with an inline symbol operand, a unary op / dtype cast, or a
        # trivial assign.
        if not isinstance(node, Tasklet):
            return False
        # An ITE / masked-write consumer must NOT keep a scalar arm (it would fill per lane).
        if self._detect_ite(node) is not None or self._detect_conditional_write(node) is not None:
            return False
        return (
            self._detect_binop(node) is not None
            or self._detect_binop_with_symbol(node) is not None
            or self._detect_unop(node) is not None
            or self._detect_assign(node) is not None
        )

    def _convert_const_assign(
        self, inner_state: SDFGState, tasklet: Tasklet, detected: tuple[str, str], iter_vars: tuple[str, ...]
    ) -> bool:
        # Replace ``_o = <const_expr>`` (loop-invariant literal / symbol store) with a ``TileGather(src_kind='Symbol')``
        # broadcast writing the value to every lane -- no CPP fill, no intermediate transient, no AN->AN copy.
        out_conn, expr = detected
        out_edges = data_out_edges(inner_state, tasklet)
        if not out_edges:
            return False
        if iter_vars:
            if lane_id_dependent(str(expr), iter_vars):
                raise VectorizeUnsupported(
                    f"broadcast source {expr!r} names a tile iter_var, so it differs per "
                    f"lane; splatting it across the tile would write lane 0's value"
                )
            hidden = lane_dependent_through_interstate_assignment(inner_state, str(expr), iter_vars)
            if hidden is not None:
                raise VectorizeUnsupported(
                    f"broadcast source {expr!r} varies per lane through the interstate "
                    f"assignment defining {hidden!r}; splatting it across the tile would "
                    f"write lane 0's value"
                )
        out_edge = out_edges[0]
        # Keep a same-domain compile-time constant (fp literal into fp scalar, int into int) a Scalar so
        # the consumer splats it, matching the inline-literal shape; cross-domain literals are conversions.
        # Only when every consumer is a plain binop / unop / assign that broadcasts a Scalar inline; ITE,
        # masked-write, reduction and store consumers need the widened tile.
        const_dst = out_edge.dst
        if out_edge.data is not None and isinstance(const_dst, dace.nodes.AccessNode):
            const_desc = inner_state.sdfg.arrays.get(const_dst.data)
            # Only when the output is still single-element: a reduction seed whose accumulator is already a
            # ``(W,)`` tile falls through to the Symbol broadcast fill.
            out_is_tile = isinstance(const_desc, dace.data.Array) and tuple(const_desc.shape) == tuple(self.body_widths)
            # An ordering edge's dst is not a consumer; counting it only ever loses the shortcut.
            consumers = [e.dst for e in data_out_edges(inner_state, const_dst)]
            if (
                const_desc is not None
                and not out_is_tile
                and is_same_domain_constant(str(expr), const_desc.dtype)
                and consumers
                and all(self._reads_scalar_operand_inline(c) for c in consumers)
            ):
                return False  # same-domain constant -> stays a scalar broadcast operand
        # Widen the output transient to tile shape when widenable; a genuinely
        # scalar (non-widenable) output stays the python scalar assign.
        self._ensure_output_widened(inner_state, out_edge)
        # Tile broadcast ONLY when the output writes a tile-shape AccessNode transient. A
        # const feeding directly into another tasklet (``__t = 0`` -> an ITE-select operand)
        # has a Tasklet (no ``.data``) as ``out_edge.dst``; leave it as the scalar tasklet
        # the downstream tile op reads as a Symbol/Scalar broadcast.
        out_dst = out_edge.dst
        out_desc = (
            inner_state.sdfg.arrays.get(out_dst.data)
            if out_edge.data is not None and isinstance(out_dst, dace.nodes.AccessNode)
            else None
        )
        is_tile_out = (
            out_desc is not None
            and isinstance(out_desc, dace.data.Array)
            and tuple(out_desc.shape) == tuple(self.body_widths)
        )
        if not is_tile_out:
            return False  # scalar const store -- keep the single-statement python tasklet
        tl = TileGather(
            name=f"{tasklet.label}_const_bcast",
            widths=tuple(self.body_widths),
            src_kind="Symbol",
            src_expr=str(expr),
        )
        inner_state.add_node(tl)
        subset = ", ".join(f"0:{w}" for w in self.body_widths)
        inner_state.add_edge(tl, "_dst", out_edge.dst, out_edge.dst_conn, dace.Memlet(f"{out_edge.dst.data}[{subset}]"))
        inner_state.remove_edge(out_edge)
        reanchor_order_edges(inner_state, tasklet, tl)
        inner_state.remove_node(tasklet)
        return True

    def _detect_unop_with_symbol(self, tasklet: Tasklet) -> tuple[str, str, str] | None:
        # If ``tasklet`` is a 0-in-connector unary symbol body (``_o = <op>(<expr>)`` or ``_o = -<expr>``), return
        # ``(out_conn, op_label, expr)``; else ``None``.
        if len(tasklet.in_connectors) != 0 or len(tasklet.out_connectors) != 1:
            return None
        body = stripped_tasklet_body(tasklet)
        out_conn = next(iter(tasklet.out_connectors))
        hit = parse_unary_rhs(body[len(f"{out_conn} = ") :], allow_not=False)
        return (out_conn, hit[0], hit[1]) if hit is not None else None

    def _detect_binop_with_two_symbols(self, tasklet: Tasklet) -> TwoSymbolsBinopMatch | None:
        # If ``tasklet`` is a 0-in-connector binary symbol body (``_o = <expr_a> <op> <expr_b>`` or ``_o =
        # <op>(<expr_a>, <expr_b>)``), return ``(out_conn, op, expr_a, expr_b)``; else ``None``.
        if len(tasklet.in_connectors) != 0 or len(tasklet.out_connectors) != 1:
            return None
        body = stripped_tasklet_body(tasklet)
        out_conn = next(iter(tasklet.out_connectors))
        rhs = unwrapped(body[len(f"{out_conn} = ") :])
        for op in _SUPPORTED_BINOPS:
            if op in FUNCTION_FORM_BINOPS:
                for prefix in tuple(f"{name}(" for name in call_spellings(op)):
                    argument = call_argument(rhs, prefix)
                    if argument is None:
                        continue
                    parts = split_top_level(argument, ",")
                    if parts is not None:
                        return TwoSymbolsBinopMatch(out_conn, op, parts[0], parts[1])
            else:
                parts = split_top_level(rhs, f" {op} ")
                if parts is not None:
                    return TwoSymbolsBinopMatch(out_conn, op, parts[0], parts[1])
        return None

    def _detect_unop(self, tasklet: Tasklet) -> tuple[str, str, str] | None:
        # If ``tasklet`` is a simple unary ``_out = <op>(_a)`` body (or ``_out = -_a``), return ``(out_conn, a_conn,
        # op_label)``.
        if len(tasklet.in_connectors) != 1 or len(tasklet.out_connectors) != 1:
            return None
        body = stripped_tasklet_body(tasklet)
        out_conn = next(iter(tasklet.out_connectors))
        a_conn = next(iter(tasklet.in_connectors))
        prefix = f"{out_conn} = "
        if not body.startswith(prefix):
            return None
        hit = parse_unary_rhs(body[len(prefix) :], allow_not=True)
        return (out_conn, a_conn, hit[0]) if hit is not None and hit[1] == a_conn else None

    def _operand_kind(self, inner_state: SDFGState, edge: MultiConnectorEdge[Memlet]) -> str:
        # Classify the lib-node operand kind from the source descriptor (design 6.5): Scalar / length-1 Array source ->
        # ``"Scalar"`` (hardware splat across lanes); tile-shape source (LINEAR / AFFINE / REPLICATE / MODULAR / GATHER)
        # -> ``"Tile"``.

        if edge.data is None or edge.data.data is None:
            return "Tile"
        try:
            desc = inner_state.sdfg.arrays[edge.data.data]
        except KeyError:
            return "Tile"
        if isinstance(desc, dd.Scalar):
            return "Scalar"
        if isinstance(desc, dd.Array):
            shape = tuple(desc.shape)
            # Single-element Array (shape == (1,) or all 1s) is treated as Scalar broadcast.
            if all(bool(dace.symbolic.simplify(s - 1) == 0) for s in shape):
                return "Scalar"
        return "Tile"

    def _detect_reduction(self, tasklet: Tasklet) -> tuple[str, str, str] | None:
        # If ``tasklet`` is an in-place RMW reduction ``_acc = _acc <op> _val`` (or the commutative ``_acc = _val <op>
        # _acc``), return ``(acc_conn, val_conn, op)``; else ``None``.
        if len(tasklet.in_connectors) != 2 or len(tasklet.out_connectors) != 1:
            return None
        out_conn = next(iter(tasklet.out_connectors))
        if out_conn not in tasklet.in_connectors:
            return None
        other_conns = [c for c in tasklet.in_connectors if c != out_conn]
        if len(other_conns) != 1:
            return None
        hit = match_binary_forms(
            stripped_tasklet_body(tasklet), out_conn, out_conn, other_conns[0], _SUPPORTED_REDUCE_OPS
        )
        return (out_conn, other_conns[0], hit[2]) if hit is not None else None

    def _detect_augassign_reduction(self, inner_state: SDFGState, tasklet: Tasklet) -> tuple[str, str, str] | None:
        # Recognize the standard ``WCRToAugAssign`` reduction ``__out = __in1 op __in2``.
        if len(tasklet.in_connectors) != 2 or len(tasklet.out_connectors) != 1:
            return None
        out_conn = next(iter(tasklet.out_connectors))
        if out_conn in tasklet.in_connectors:
            return None  # same-connector RMW -> _detect_reduction owns it
        a, b = list(tasklet.in_connectors)
        hit = match_binary_forms(stripped_tasklet_body(tasklet), out_conn, a, b, _SUPPORTED_REDUCE_OPS)
        if hit is None:
            return None
        matched_op = hit[2]
        out_edges = data_out_edges(inner_state, tasklet)
        in_edges = data_in_edges(inner_state, tasklet)
        if len(out_edges) != 1 or a not in in_edges or b not in in_edges:
            return None

        def _elems(edge: MultiConnectorEdge[Memlet]) -> int | None:
            # Element count of an edge's memlet subset (the widened tile / scalar).
            desc = inner_state.sdfg.arrays.get(edge.data.data)
            if desc is None:
                return None
            sub = edge.data.subset
            n = sub.num_elements() if sub is not None else desc.total_size
            try:
                return int(as_expr(n))
            except (TypeError, ValueError):
                return None

        out_n = _elems(out_edges[0])
        if out_n != 1:  # the accumulator sink must be a scalar / length-1
            return None
        a_n, b_n = _elems(in_edges[a]), _elems(in_edges[b])
        # Exactly one input is the tile addend (>1 lanes); the other is the scalar
        # accumulator read-back. A tile input with a scalar output is a fold, not a binop.
        if a_n is not None and a_n > 1 and b_n == 1:
            return b, a, matched_op
        if b_n is not None and b_n > 1 and a_n == 1:
            return a, b, matched_op
        return None

    def _detect_ite(self, tasklet: Tasklet) -> IteMatch | None:
        # If ``tasklet`` is a ternary if-then-else, return ``(out_conn, cond, t, e, has_t_sym, has_e_sym,
        # has_cond_sym)``; else ``None``.
        n_in = len(tasklet.in_connectors)
        # n_in == 1: ``ITE(cond, <sym>, <sym>)`` -- only cond is a connector, both arms
        # Symbols/literals (find-first phi ``ITE(pred, _loop_it_0, LEN_1D)``). n_in in
        # (2, 3): one or zero Symbol arms.
        if n_in not in (1, 2, 3) or len(tasklet.out_connectors) != 1:
            return None
        body = stripped_tasklet_body(tasklet)
        out_conn = next(iter(tasklet.out_connectors))
        in_conns = list(tasklet.in_connectors)
        # Python ternary form -- 3 in-conn only.
        if n_in == 3:
            from itertools import permutations

            for t, cond, e in permutations(in_conns, 3):
                for form in (f"{out_conn} = {t} if {cond} else {e}", f"{out_conn} = ({t} if {cond} else {e})"):
                    if body == form:
                        return IteMatch(out_conn, cond, t, e, False, False, False)
        # Python ternary over a Symbol condition (``numpy.where`` on a scalar promoted to a symbol): both arms are
        # connectors, the condition is an identifier that is not.
        if n_in == 2:
            from itertools import permutations

            for t, e in permutations(in_conns, 2):
                for pattern in (rf"{out_conn} = {t} if (\w+) else {e}", rf"{out_conn} = \({t} if (\w+) else {e}\)"):
                    match = re.fullmatch(pattern, body)
                    if match is not None and match.group(1) not in in_conns:
                        return IteMatch(out_conn, match.group(1), t, e, False, False, True)
        # ITE(cond, t, e) function form: 3-in-conn and the 2-in-conn-with-symbol cases.
        rhs = body[len(f"{out_conn} = ") :].strip()
        ternary = python_ternary(rhs)
        if ternary is not None:
            # ``x if c else <literal>``: a Python ternary with a literal or Symbol arm (numpy.where with a Python number
            # branch), weighed like the ITE form. An arm reading a connector inside an expression is not an operand.
            if any(arg not in in_conns and set(in_conns) & expression_names(arg) for arg in ternary):
                return None
            cond_arg, t_arg, e_arg = ternary
            return IteMatch(
                out_conn, cond_arg, t_arg, e_arg, t_arg not in in_conns, e_arg not in in_conns, cond_arg not in in_conns
            )
        rhs = unwrapped(rhs)
        prefix = "ITE("
        argument = call_argument(rhs, prefix)
        if argument is not None:
            inner = argument
            # Split on top-level commas (3 parts).
            parts = self._split_top_level_commas(inner, 3)
            if parts is not None and len(parts) == 3:
                cond_arg, t_arg, e_arg = (p.strip() for p in parts)
                # Each arg is either an in-connector (Tile/Scalar) or a literal/Symbol expression.
                is_cond_conn = cond_arg in in_conns
                is_t_conn = t_arg in in_conns
                is_e_conn = e_arg in in_conns
                # cond may be a loop-invariant Symbol (CloudSC ``ITE(llfall_index_2_0, _new, _old)``); TileITE
                # inlines it via ``kind_mask='Symbol'``. ``_convert_ite`` still refuses a per-lane symbol.
                return IteMatch(out_conn, cond_arg, t_arg, e_arg, not is_t_conn, not is_e_conn, not is_cond_conn)
        return None

    def _split_top_level_commas(self, s: str, expected_parts: int) -> list[str] | None:
        # Split ``s`` on top-level commas (skipping commas inside parentheses).
        parts = []
        depth = 0
        current = []
        for ch in s:
            if ch == "(":
                depth += 1
                current.append(ch)
            elif ch == ")":
                depth -= 1
                current.append(ch)
            elif ch == "," and depth == 0:
                parts.append("".join(current))
                current = []
            else:
                current.append(ch)
        if current:
            parts.append("".join(current))
        return parts if len(parts) == expected_parts else None

    def _detect_assign(self, tasklet: Tasklet) -> tuple[str, str] | None:
        # If ``tasklet`` body is exactly ``_o = _a`` (a trivial assign), return ``(out_conn, a_conn)``.
        if len(tasklet.in_connectors) != 1 or len(tasklet.out_connectors) != 1:
            return None
        body = stripped_tasklet_body(tasklet)
        out_conn = next(iter(tasklet.out_connectors))
        a_conn = next(iter(tasklet.in_connectors))
        if body in (f"{out_conn} = {a_conn}", f"{out_conn} = ({a_conn})"):
            return out_conn, a_conn
        return None

    def _convert_assign(self, inner_state: SDFGState, tasklet: Tasklet, detected: tuple[str, str]) -> bool:
        # Replace a trivial ``_o = _a`` tasklet with a direct AN->AN edge (DaCe copies array-to-array natively).
        out_conn, a_conn = detected
        in_edges = data_in_edges(inner_state, tasklet)
        out_edges = data_out_edges(inner_state, tasklet)
        if a_conn not in in_edges or not out_edges:
            return False
        a_edge = in_edges[a_conn]
        out_edge = out_edges[0]
        # Scalar src -> tile dst is a BROADCAST (e.g. ``c[jk, jc] = a[0]``): lower to
        # ``TileGather(src_kind="Scalar")`` (per-lane splat), not a rank-mismatched AN->AN
        # copy.
        if self._maybe_emit_scalar_broadcast(inner_state, tasklet, a_edge, out_edge):
            return True
        # Use the input-side memlet so the new edge's memlet.data matches its source, and keep the
        # element the tasklet wrote as the destination side: ``zvqx[1] = rvice`` must not land in
        # ``zvqx[0]``.
        copy_memlet = dace.Memlet.from_memlet(a_edge.data)
        if isinstance(a_edge.src, dace.nodes.AccessNode) and isinstance(out_edge.dst, dace.nodes.AccessNode):
            copy_memlet.other_subset = copy.deepcopy(out_edge.data.get_dst_subset(out_edge, inner_state))
        inner_state.add_edge(a_edge.src, a_edge.src_conn, out_edge.dst, out_edge.dst_conn, copy_memlet)
        for edge in list(in_edges.values()) + out_edges:
            inner_state.remove_edge(edge)
        reanchor_order_edges(inner_state, tasklet, out_edge.dst)
        inner_state.remove_node(tasklet)
        return True

    def _maybe_emit_scalar_broadcast(
        self,
        inner_state: SDFGState,
        tasklet: Tasklet,
        a_edge: MultiConnectorEdge[Memlet],
        out_edge: MultiConnectorEdge[Memlet],
    ) -> bool:
        # Lower a trivial assign with a scalar SOURCE and ``widths``-shaped tile DEST to a
        # ``TileGather(src_kind="Scalar")`` broadcast (single value splat across lanes).
        sdfg = inner_state.sdfg
        src_desc = sdfg.arrays.get(a_edge.data.data) if a_edge.data is not None else None
        dst_desc = sdfg.arrays.get(out_edge.data.data) if out_edge.data is not None else None
        if src_desc is None or dst_desc is None:
            return False
        widths = tuple(self.body_widths)
        src_is_scalar = isinstance(src_desc, dace.data.Scalar) or (
            isinstance(src_desc, dace.data.Array) and tuple(src_desc.shape) == (1,)
        )
        dst_is_tile = isinstance(dst_desc, dace.data.Array) and tuple(dst_desc.shape) == widths
        if not (src_is_scalar and dst_is_tile):
            return False
        # ``_src`` <- the scalar source (keep its scalar memlet); ``_dst`` -> the full tile.
        tl = splat_scalar_to_tile(
            inner_state,
            f"{tasklet.label}_bcast",
            a_edge.src,
            a_edge.src_conn,
            a_edge.data,
            out_edge.dst,
            out_edge.dst_conn,
            out_edge.data.data,
            widths,
        )
        inner_state.remove_edge(a_edge)
        inner_state.remove_edge(out_edge)
        reanchor_order_edges(inner_state, tasklet, tl)
        inner_state.remove_node(tasklet)
        return True

    def _detect_indirection(self, tasklet: Tasklet) -> tuple[str, str, str] | None:
        # If ``tasklet`` is a per-lane gather ``_out = _arr[_idx]`` (the frontend's ``x[idx[i]]`` indirection shape),
        # return ``(out_conn, arr_conn, idx_conn)``; else ``None``.
        if len(tasklet.in_connectors) != 2 or len(tasklet.out_connectors) != 1:
            return None
        body = stripped_tasklet_body(tasklet)
        out_conn = next(iter(tasklet.out_connectors))
        in_conns = list(tasklet.in_connectors)
        for arr, idx in (in_conns, list(reversed(in_conns))):
            for form in (f"{out_conn} = {arr}[{idx}]", f"{out_conn} = ({arr}[{idx}])"):
                if body == form:
                    return out_conn, arr, idx
        return None

    def _convert_indirection(self, inner_state: SDFGState, tasklet: Tasklet, detected: tuple[str, str, str]) -> bool:
        # Lower a per-lane gather ``_out = _arr[_idx]`` to a ``TileGather(gather_dims=(0,))``.
        out_conn, arr_conn, idx_conn = detected
        in_edges = data_in_edges(inner_state, tasklet)
        out_edges = data_out_edges(inner_state, tasklet)
        if arr_conn not in in_edges or idx_conn not in in_edges or not out_edges:
            return False
        arr_edge, idx_edge, out_edge = in_edges[arr_conn], in_edges[idx_conn], out_edges[0]
        if arr_edge.data is None or idx_edge.data is None or out_edge.data is None:
            return False
        sdfg = inner_state.sdfg
        widths = tuple(self.body_widths)
        arr_desc = sdfg.arrays.get(arr_edge.data.data)
        idx_desc = sdfg.arrays.get(idx_edge.data.data)
        out_desc = sdfg.arrays.get(out_edge.data.data)
        if not (isinstance(arr_desc, dace.data.Array) and len(arr_desc.shape) == 1):
            return False  # multi-dim indirection base: not a 1-D per-lane gather
        if not (isinstance(idx_desc, dace.data.Array) and tuple(idx_desc.shape) == widths):
            return False  # index not widened to a full-lane tile
        if not (isinstance(out_desc, dace.data.Array) and tuple(out_desc.shape) == widths):
            return False  # result not widened to a full-lane tile
        mask_an = self._find_mask_an(inner_state)
        load = TileGather(
            name=f"{tasklet.label}_gather",
            widths=widths,
            src_kind="Tile",
            gather_dims=(0,),
            has_mask=mask_an is not None,
        )
        inner_state.add_node(load)
        # ``_src`` <- the whole base array: the gather dim spans full extent, the per-lane
        # ``_idx_0`` supplies the position (lib-node-boundary memlet -- data + subset only).
        src_full = ", ".join(f"0:{s}" for s in arr_desc.shape)
        inner_state.add_edge(
            arr_edge.src, arr_edge.src_conn, load, "_src", dace.Memlet(data=arr_edge.data.data, subset=src_full)
        )
        idx_subset = ", ".join(f"0:{s}" for s in idx_desc.shape)
        inner_state.add_edge(
            idx_edge.src, idx_edge.src_conn, load, "_idx_0", dace.Memlet(data=idx_edge.data.data, subset=idx_subset)
        )
        dst_subset = ", ".join(f"0:{w}" for w in widths)
        inner_state.add_edge(
            load, "_dst", out_edge.dst, out_edge.dst_conn, dace.Memlet(data=out_edge.data.data, subset=dst_subset)
        )
        self._wire_mask(inner_state, load, mask_an)
        for edge in list(in_edges.values()) + out_edges:
            inner_state.remove_edge(edge)
        reanchor_order_edges(inner_state, tasklet, load)
        inner_state.remove_node(tasklet)
        return True

    def pair_tile_input(self, inner_state: SDFGState, tasklet: Tasklet, conn: str) -> bool:
        """Whether ``conn`` of ``tasklet`` reads a whole pair tile ``(widths..., 2)``."""
        edge = data_in_edges(inner_state, tasklet).get(conn)
        if edge is None or edge.data.data is None:
            return False
        shape = (*self.body_widths, 2)
        desc = inner_state.sdfg.arrays[edge.data.data]
        return tuple(desc.shape) == shape and tuple(edge.data.subset.size()) == shape

    def detect_pair_part(self, inner_state: SDFGState, tasklet: Tasklet) -> tuple[str, str, str] | None:
        """``r = x[0]`` or ``r = x[1]`` on a pair tile ``x``: its first or second part."""
        if len(tasklet.in_connectors) != 1 or len(tasklet.out_connectors) != 1:
            return None
        out_conn, a_conn = next(iter(tasklet.out_connectors)), next(iter(tasklet.in_connectors))
        body = stripped_tasklet_body(tasklet)
        for part, op in enumerate(("pair_first", "pair_second")):
            if body == f"{out_conn} = {a_conn}[{part}]" and self.pair_tile_input(inner_state, tasklet, a_conn):
                return out_conn, a_conn, op
        return None

    def detect_pair_join(self, tasklet: Tasklet) -> BinopMatch | None:
        """``o[0] = p`` then ``o[1] = q``: the pair tile of the tiles ``p`` and ``q``."""
        if len(tasklet.in_connectors) != 2 or len(tasklet.out_connectors) != 1:
            return None
        out_conn = next(iter(tasklet.out_connectors))
        statements = ast.parse(stripped_tasklet_body(tasklet)).body
        parts: list[str] = []
        for part, statement in enumerate(statements):
            if not (
                isinstance(statement, ast.Assign)
                and len(statement.targets) == 1
                and ast.unparse(statement.targets[0]) == f"{out_conn}[{part}]"
                and isinstance(statement.value, ast.Name)
                and statement.value.id in tasklet.in_connectors
            ):
                return None
            parts.append(statement.value.id)
        if len(parts) != 2:
            return None
        return BinopMatch(out_conn, parts[0], parts[1], "pair_join")

    def _convert_one(self, inner_state: SDFGState, tasklet: Tasklet, iter_vars: tuple[str, ...]) -> bool:
        # Only Python tasklets carry the scalar op shapes; CPP tasklets are lowered tile loops or intrinsics
        # and re-parsing them misreads a ``<`` loop bound as a comparison.
        if tasklet.language != dace.dtypes.Language.Python:
            return False
        # Masked conditional write ``_o = IT(cond, val)`` -- detect FIRST (``IT(`` prefix
        # unambiguous vs every op shape and vs ``ITE(``). Lowers to a masked ``TileScatter``,
        # then re-dispatches the stripped ``_o = val`` through the normal path.
        cond_write = self._detect_conditional_write(tasklet)
        if cond_write is not None:
            return self._convert_conditional_write(inner_state, tasklet, cond_write, iter_vars)
        # The parts of a pair tile and the join of two tiles into one (``ComplexToRealPairs``)
        pair_part = self.detect_pair_part(inner_state, tasklet)
        if pair_part is not None:
            return self._convert_unop(inner_state, tasklet, pair_part)
        pair_join = self.detect_pair_join(tasklet)
        if pair_join is not None:
            return self._convert_binop(inner_state, tasklet, pair_join)
        # Per-lane gather ``_out = _arr[_idx]`` (the frontend ``x[idx[i]]`` indirection) --
        # detect FIRST among the 2-in shapes: the ``_arr[_idx]`` subscript is unambiguous vs
        # every arithmetic op form, and it lowers to a TileGather gather, not a binop.
        indirection = self._detect_indirection(tasklet)
        if indirection is not None:
            return self._convert_indirection(inner_state, tasklet, indirection)
        # 0-in-conn (purely Symbol-driven) tasklets first.
        unop_sym = self._detect_unop_with_symbol(tasklet)
        if unop_sym is not None:
            return self._convert_unop_with_symbol(inner_state, tasklet, unop_sym, iter_vars)
        binop_two_sym = self._detect_binop_with_two_symbols(tasklet)
        if binop_two_sym is not None:
            return self._convert_binop_with_two_symbols(inner_state, tasklet, binop_two_sym, iter_vars)
        const_assign = detect_const_assign(tasklet)
        if const_assign is not None:
            return self._convert_const_assign(inner_state, tasklet, const_assign, iter_vars)
        # 1 in-conn tasklets.
        assign = self._detect_assign(tasklet)
        if assign is not None:
            return self._convert_assign(inner_state, tasklet, assign)
        unop = self._detect_unop(tasklet)
        if unop is not None:
            return self._convert_unop(inner_state, tasklet, unop)
        symbol_binop = self._detect_binop_with_symbol(tasklet)
        if symbol_binop is not None:
            return self._convert_binop_with_symbol(inner_state, tasklet, symbol_binop, iter_vars)
        # Affine-in-one-operand, operand buried among symbolic terms (e.g. reverse
        # gather ``(LEN_1D - _in0) - 1``); reuses the symbol-binop converter.
        affine_sym = self._detect_affine_unit_with_symbol(tasklet)
        if affine_sym is not None:
            return self._convert_binop_with_symbol(inner_state, tasklet, affine_sym, iter_vars)
        # Fused multiply-add ``_o = fma(_a, _b, _c)`` (minted by FuseMultiplyAdd). Detect before
        # ITE (also 3-in-conn) -- the ``fma(`` head is unambiguous vs every other op shape.
        fma_detected = self._detect_fma(tasklet)
        if fma_detected is not None:
            return self._convert_fma(inner_state, tasklet, fma_detected)
        # ITE (``if..else`` or ``ITE(...)``) -- detect before binop/reduction so the
        # 2-in-conn ``ITE(_cond, _t, <symbol>)`` isn't miscaptured. Precise body match
        # keeps binop fall-through safe.
        ite = self._detect_ite(tasklet)
        if ite is not None:
            return self._convert_ite(inner_state, tasklet, ite, iter_vars)
        # 2 in-conn tasklets (reduction before plain binop so accumulators aren't miscaptured).
        reduction = self._detect_reduction(tasklet)
        if reduction is not None:
            return self._convert_reduction(inner_state, tasklet, reduction)
        # ``WCRToAugAssign`` reduction ``__out = __in1 op __in2`` uses DISTINCT connector
        # names (accumulator read-back + write), which :meth:`_detect_reduction` (same-conn
        # RMW) misses. Recognize by shape signature (tile-in + scalar-out) so it folds to a
        # TileReduce, BEFORE the binop check.
        aug_reduction = self._detect_augassign_reduction(inner_state, tasklet)
        if aug_reduction is not None:
            return self._convert_reduction(inner_state, tasklet, aug_reduction)
        # A ``reduce_accum`` no detector recognised would collapse every lane to its seed (TSVC s4115 /
        # s4116 returned 0.0); refuse. :func:`invariant_reduction_addend_violations` leaves the maps with an
        # invariant addend scalar before tiling, so this is reached only by a shape that gate misses.
        if tasklet.label.startswith("reduce_accum"):
            raise VectorizeUnsupported(
                f"reduction tasklet {tasklet.label!r} ({tasklet.code.as_string.strip()!r}) matches no tile-op "
                "reduction shape -- the addend never widened to a tile, so the fold cannot be expressed"
            )
        binop = self._detect_binop(tasklet)
        if binop is not None:
            return self._convert_binop(inner_state, tasklet, binop)
        return False

    def _convert_reduction(self, inner_state: SDFGState, tasklet: Tasklet, detected: tuple[str, str, str]) -> bool:
        acc_conn, val_conn, op = detected
        in_edges = data_in_edges(inner_state, tasklet)
        out_edge_list = data_out_edges(inner_state, tasklet)
        # Resolve the accumulator write by the single out edge: in the WCRToAugAssign form the out
        # connector differs from the accumulator read-back connector.
        if acc_conn not in in_edges or val_conn not in in_edges or len(out_edge_list) != 1:
            return False
        val_edge = in_edges[val_conn]
        out_edge = out_edge_list[0]
        acc_in_edge = in_edges[acc_conn]
        mask_an = self._find_mask_an(inner_state)
        reduce_node = TileReduce(
            name=f"{tasklet.label}_reduce", widths=tuple(self.body_widths), op=op, has_mask=mask_an is not None
        )
        inner_state.add_node(reduce_node)
        self._wire_mask(inner_state, reduce_node, mask_an)
        # TileReduce connectors: _src (tile input) -> _dst (scalar accumulator). The acc-input
        # edge dangles -- TileReduce folds the whole tile in one shot, reading no separate
        # scalar accumulator; the new _dst edge writes the result on top.
        inner_state.add_edge(
            val_edge.src, val_edge.src_conn, reduce_node, "_src", dace.Memlet.from_memlet(val_edge.data)
        )
        dst_memlet = dace.Memlet.from_memlet(out_edge.data)
        # The dropped read-back is what accumulated across tiles; a No-View body writes a whole-container connector's
        # element in place (its WCR sits on the boundary edge, which a pointer never applies), so the write carries
        # the reduction itself.
        read = acc_in_edge.data
        staged = acc_in_edge.src
        if isinstance(staged, AccessNode) and inner_state.in_degree(staged) == 1:
            # A loop-invariant read-back is staged once (``y[i] -> y_const -> fold``).
            copy_edge = inner_state.in_edges(staged)[0]
            if isinstance(copy_edge.src, AccessNode) and copy_edge.src.data == out_edge.data.data:
                read = dace.Memlet(
                    data=copy_edge.src.data, subset=copy_edge.data.get_src_subset(copy_edge, inner_state)
                )
        reads_back = read.data == out_edge.data.data and read.subset == out_edge.data.subset
        # A single-element accumulator leaves the body by value, and the boundary WCR accumulates it there.
        in_place = dace.symbolic.equal(inner_state.sdfg.arrays[out_edge.data.data].total_size, 1) is not True
        if dst_memlet.wcr is None and reads_back and in_place:
            dst_memlet.wcr = _REDUCE_OP_WCR[op]
        inner_state.add_edge(reduce_node, "_dst", out_edge.dst, out_edge.dst_conn, dst_memlet)
        acc_src = acc_in_edge.src
        for edge in list(in_edges.values()) + list(out_edge_list):
            inner_state.remove_edge(edge)
        reanchor_order_edges(inner_state, tasklet, reduce_node)
        inner_state.remove_node(tasklet)
        # The dangled accumulator read-back may leave its source AccessNode isolated -- drop
        # it (a shared accumulator AN still carrying other edges is left intact).
        if isinstance(acc_src, AccessNode) and inner_state.degree(acc_src) == 0:
            inner_state.remove_node(acc_src)
        return True

    def _convert_ite(
        self, inner_state: SDFGState, tasklet: Tasklet, detected: IteMatch, iter_vars: tuple[str, ...]
    ) -> bool:
        # Convert a ternary tasklet to a TileITE lib node.
        cond_arg, t_arg, e_arg = detected.cond, detected.then_arg, detected.else_arg
        t_is_sym, e_is_sym, cond_is_sym = detected.then_is_symbol, detected.else_is_symbol, detected.cond_is_symbol
        in_edges = data_in_edges(inner_state, tasklet)
        out_edges = data_out_edges(inner_state, tasklet)
        if not out_edges:
            return False
        if not cond_is_sym and cond_arg not in in_edges:
            return False
        if cond_is_sym:
            # Inlining a per-lane predicate would splat lane 0's answer across the tile. The
            # spelled-out iter_var case and the one an interstate assignment hides both count.
            if lane_id_dependent(cond_arg, iter_vars):
                return False
            hidden = lane_dependent_through_interstate_assignment(inner_state, cond_arg, iter_vars)
            if hidden is not None:
                raise VectorizeUnsupported(
                    f"ITE condition {cond_arg!r} varies per lane through the interstate "
                    f"assignment defining {hidden!r}; inlining it as an invariant "
                    f"predicate would broadcast lane 0 across the tile"
                )
        if not t_is_sym and t_arg not in in_edges:
            return False
        if not e_is_sym and e_arg not in in_edges:
            return False
        out_edge = out_edges[0]
        out_dtype = required(inner_state.sdfg.arrays[required(out_edge.data.data)]).dtype
        subset = ", ".join(f"0:{w}" for w in self.body_widths)

        def _plan_arm(arg: str, is_sym: bool) -> tuple[str, str | None, tuple[AccessNode, str | None, Memlet] | None]:
            # Decide an arm's lowering.
            if is_sym and not lane_id_dependent(arg, iter_vars):
                return "Symbol", arg, None  # inline -- no connector, no CPP fill
            if is_sym:
                an = self._materialise_symbol_to_tile(inner_state, arg, iter_vars, out_edge)
                return "Tile", None, (an, None, dace.Memlet(f"{an.data}[{subset}]"))
            edge = in_edges[arg]
            if is_scalar_or_len1_source(inner_state, edge):
                bname = self._broadcast_scalar_to_tile(inner_state, edge, dtype=out_dtype)
                ban = next(n for n in inner_state.nodes() if isinstance(n, AccessNode) and n.data == bname)
                return "Tile", None, (ban, None, dace.Memlet(f"{bname}[{subset}]"))
            return "Tile", None, (edge.src, edge.src_conn, dace.Memlet.from_memlet(edge.data))

        kind_t, expr_t, wire_t = _plan_arm(t_arg, t_is_sym)
        kind_e, expr_e, wire_e = _plan_arm(e_arg, e_is_sym)
        # TileITE select-arm predicate wired via the unified ``_mask`` connector. Downstream global TileScatter gates the iter-mask; no separate one.
        ite = TileITE(
            name=f"{tasklet.label}_ite",
            widths=tuple(self.body_widths),
            kind_t=kind_t,
            kind_e=kind_e,
            expr_t=expr_t,
            expr_e=expr_e,
            kind_mask="Symbol" if cond_is_sym else "Tile",
            expr_mask=cond_arg if cond_is_sym else None,
        )
        inner_state.add_node(ite)
        # A Symbol condition carries no ``_mask`` connector -- the predicate is embedded in the
        # rendered select -- so there is nothing to wire for it.
        if not cond_is_sym:
            # A connector cond (the upstream comparison result). A Scalar cond (from an all-Symbol
            # comparison like ``FLAG > 0``) is broadcast to a full bool tile (design 7.5) --
            # TileITE's pure expansion expects one.
            cond_edge = in_edges[cond_arg]
            if is_scalar_or_len1_source(inner_state, cond_edge):
                broadcast_name = self._broadcast_scalar_to_tile(inner_state, cond_edge, dtype=dace.bool_)
                existing = next(
                    (n for n in inner_state.nodes() if isinstance(n, AccessNode) and n.data == broadcast_name), None
                )
                cond_an = existing if existing is not None else inner_state.add_access(broadcast_name)
                self._lock_mask_storage(inner_state.sdfg, broadcast_name)
                inner_state.add_edge(cond_an, None, ite, "_mask", dace.Memlet(f"{broadcast_name}[{subset}]"))
            else:
                if cond_edge.data is not None and cond_edge.data.data:
                    self._lock_mask_storage(inner_state.sdfg, cond_edge.data.data)
                inner_state.add_edge(
                    cond_edge.src, cond_edge.src_conn, ite, "_mask", dace.Memlet.from_memlet(cond_edge.data)
                )
        # Wire the materialised arms (an inline Symbol arm carries no connector).
        if wire_t is not None:
            inner_state.add_edge(wire_t[0], wire_t[1], ite, "_t", wire_t[2])
        if wire_e is not None:
            inner_state.add_edge(wire_e[0], wire_e[1], ite, "_e", wire_e[2])
        if self._ensure_output_widened(inner_state, out_edge, ite):
            subset_str = ", ".join(f"0:{w}" for w in self.body_widths)
            _out_memlet = dace.Memlet(f"{out_edge.dst.data}[{subset_str}]")
        else:
            _out_memlet = dace.Memlet.from_memlet(out_edge.data)
        inner_state.add_edge(ite, "_o", out_edge.dst, out_edge.dst_conn, _out_memlet)
        for edge in list(in_edges.values()) + out_edges:
            inner_state.remove_edge(edge)
        reanchor_order_edges(inner_state, tasklet, ite)
        inner_state.remove_node(tasklet)
        return True

    def _detect_conditional_write(self, tasklet: Tasklet) -> ConditionalWriteMatch | None:
        # If ``tasklet`` is a masked write ``_o = IT(cond, val)``, return ``(out_conn, cond_conn, val_arg)``;
        # else ``None``.
        if len(tasklet.out_connectors) != 1:
            return None
        body = stripped_tasklet_body(tasklet)
        out_conn = next(iter(tasklet.out_connectors))
        if not body.startswith(f"{out_conn} = "):
            return None
        rhs = body[len(f"{out_conn} = ") :].strip()
        rhs = unwrapped(rhs)
        prefix = "IT("
        argument = call_argument(rhs, prefix)
        if argument is None:
            return None
        parts = self._split_top_level_commas(argument, 2)
        if parts is None or len(parts) != 2:
            return None
        cond_arg, val_arg = (p.strip() for p in parts)
        in_conns = list(tasklet.in_connectors)
        if cond_arg not in in_conns:
            return None
        return ConditionalWriteMatch(out_conn, cond_arg, val_arg)

    def _convert_conditional_write(
        self, inner_state: SDFGState, tasklet: Tasklet, detected: ConditionalWriteMatch, iter_vars: tuple[str, ...]
    ) -> bool:
        # Lower ``_o = IT(cond, val)`` to a masked store + a plain value copy.
        out_conn, cond_conn, val_arg = detected
        in_edges = data_in_edges(inner_state, tasklet)
        out_edges = data_out_edges(inner_state, tasklet)
        if cond_conn not in in_edges or not out_edges:
            return False
        out_edge = out_edges[0]
        store = self._find_downstream_store(inner_state, out_edge)
        if store is None:
            raise VectorizeUnsupported(
                f"{tasklet.label}: masked write ``_o = IT(cond, val)`` whose output "
                f"{out_edge.dst!r} does not feed a single downstream store. The "
                f"masked-store lowering needs exactly one store to gate on ``cond``; this shape "
                f"(no store / fan-out to several stores) is not yet handled."
            )
        cond_edge = in_edges[cond_conn]
        cond_an = self._resolve_cond_tile(inner_state, cond_edge)
        self._apply_cond_mask_to_store(inner_state, store, cond_an)
        # Strip ``IT``: leave a plain ``_o = val`` copy / const, drop the cond input, and
        # re-dispatch so ``_convert_assign`` / ``_convert_const_assign`` lowers the value.
        inner_state.remove_edge(cond_edge)
        if cond_conn in tasklet.in_connectors:
            tasklet.remove_in_connector(cond_conn)
        tasklet.code = CodeBlock(f"{out_conn} = {val_arg}", language=dace.dtypes.Language.Python)
        return self._convert_one(inner_state, tasklet, iter_vars)

    def _find_downstream_store(self, inner_state: SDFGState, out_edge: MultiConnectorEdge[Memlet]) -> Node | None:
        # Return the single downstream store (a ``TileScatter`` or a storing ``MaskedCopyLibraryNode``) this tasklet's
        # output tile feeds, or ``None`` when there is not exactly one.

        def feeds_a_store(edge: MultiConnectorEdge[Memlet]) -> bool:
            if isinstance(edge.dst, TileScatter):
                return edge.dst_conn == edge.dst.INPUT_CONNECTOR_NAME
            return (
                isinstance(edge.dst, MaskedCopyLibraryNode)
                and edge.dst_conn == edge.dst.INPUT_CONNECTOR_NAME
                and edge.dst.stores(inner_state)
            )

        dst = out_edge.dst
        if feeds_a_store(out_edge):
            return dst
        # Through plain tile copies (``stage -> tile_out -> store``): each moves every lane unchanged and is the only
        # reader of a transient it alone writes, so gating the store gates what the copies carry.
        while isinstance(dst, AccessNode):
            stores = [e.dst for e in inner_state.out_edges(dst) if feeds_a_store(e)]
            if stores:
                return stores[0] if len(stores) == 1 else None
            out_edges = inner_state.out_edges(dst)
            if len(out_edges) != 1 or not isinstance(out_edges[0].dst, AccessNode):
                return None
            nxt = out_edges[0].dst
            if (
                not inner_state.sdfg.arrays[nxt.data].transient
                or inner_state.in_degree(nxt) != 1
                or out_edges[0].data.wcr is not None
            ):
                return None
            dst = nxt
        return None

    def _resolve_cond_tile(self, inner_state: SDFGState, cond_edge: MultiConnectorEdge[Memlet]) -> AccessNode:
        # Resolve the masked-write condition to a ``widths``-shaped bool tile AccessNode.
        if is_scalar_or_len1_source(inner_state, cond_edge):
            bname = self._broadcast_scalar_to_tile(inner_state, cond_edge, dtype=dace.bool_)
            existing = next((n for n in inner_state.nodes() if isinstance(n, AccessNode) and n.data == bname), None)
            return existing if existing is not None else inner_state.add_access(bname)
        return cond_edge.src

    def _apply_cond_mask_to_store(self, inner_state: SDFGState, store: Node, cond_an: AccessNode) -> None:
        # Gate ``store`` on ``cond_an``.
        if not store.has_mask:
            store.has_mask = True
            store.add_in_connector("_mask")
        self._wire_mask(inner_state, store, cond_an)

    def _broadcast_scalar_to_tile(
        self, inner_state: SDFGState, src_edge: MultiConnectorEdge[Memlet], dtype: dtypes.typeclass
    ) -> str:
        # Mint a FULL-TILE transient with element type ``dtype`` and splat the Scalar / length-1 source ``src_edge``
        # reads into every lane through a tile node, which every tile backend lowers.
        sdfg = inner_state.sdfg
        widths = tuple(int(w) for w in self.body_widths)
        arr_name, _ = sdfg.add_array(
            "_cond_bcast",
            shape=widths,
            dtype=dtype,
            transient=True,
            storage=dtypes.StorageType.Register,
            find_new_name=True,
        )
        out_an = inner_state.add_access(arr_name)
        splat_scalar_to_tile(
            inner_state,
            f"bcast_to_tile_{arr_name}",
            src_edge.src,
            src_edge.src_conn,
            src_edge.data,
            out_an,
            None,
            arr_name,
            widths,
        )
        return arr_name

    def _materialise_symbol_to_tile(
        self, inner_state: SDFGState, expr: str, iter_vars: tuple[str, ...], out_edge: MultiConnectorEdge[Memlet]
    ) -> AccessNode:
        # Materialise a Symbol / literal expr as a FULL-TILE transient (design 7.5), in the OUTPUT-edge dtype: the
        # explicit narrowing of an int64 lane index into an int32 result is the tile's own cast. Lane-id-dependent
        # (references an iter_var) -> :meth:`materialise_lane_id_tile`; loop-invariant -> constant-fill broadcast.
        if lane_id_dependent(expr, iter_vars):
            out_desc = inner_state.sdfg.arrays[out_edge.data.data]
            an_name = self.materialise_lane_id_tile(inner_state, expr, iter_vars, out_desc.dtype)
        else:
            an_name = self._materialise_invariant_to_tile(inner_state, expr, out_edge)
        existing = next((n for n in inner_state.nodes() if isinstance(n, AccessNode) and n.data == an_name), None)
        return existing if existing is not None else inner_state.add_access(an_name)

    def _materialise_invariant_to_tile(
        self, inner_state: SDFGState, expr: str, out_edge: MultiConnectorEdge[Memlet]
    ) -> str:
        # Mint a FULL-TILE transient = ``expr`` broadcast across every lane.
        import dace.dtypes as dtypes

        sdfg = inner_state.sdfg
        widths = tuple(int(w) for w in self.body_widths)
        # Pick element dtype from the OUTPUT edge's array (the ITE's output dtype).
        out_desc = sdfg.arrays.get(out_edge.data.data)
        dtype = out_desc.dtype if out_desc is not None else dace.float64
        arr_name, _ = sdfg.add_array(
            "_ite_sym_tile",
            shape=widths,
            dtype=dtype,
            transient=True,
            storage=dtypes.StorageType.Register,
            find_new_name=True,
        )
        # No C-style cast: the destination tile's element type drives the conversion.
        tasklet = inner_state.add_tasklet(
            name=f"sym_broadcast_{arr_name}",
            inputs=set(),
            outputs={"_out"},
            code=lane_loop_code(widths, f"({expr})"),
            language=dtypes.Language.CPP,
        )
        out_an = inner_state.add_access(arr_name)
        out_subset = ", ".join(f"0:{w}" for w in widths)
        inner_state.add_edge(tasklet, "_out", out_an, None, Memlet(f"{arr_name}[{out_subset}]"))
        return arr_name

    def finish_tasklet_conversion(
        self,
        inner_state: SDFGState,
        tasklet: Tasklet,
        lib_node: LibraryNode,
        out_conn: str,
        in_edges: dict[str, MultiConnectorEdge[Memlet]],
        out_edges: list[MultiConnectorEdge[Memlet]],
        mask_an: AccessNode | None,
    ) -> bool:
        """Wire ``lib_node``'s mask and output, remove ``tasklet`` and its edges, and reanchor order edges."""
        out_edge = out_edges[0]
        self._wire_mask(inner_state, lib_node, mask_an)
        if self._ensure_output_widened(inner_state, out_edge, lib_node):
            subset_str = ", ".join(f"0:{w}" for w in self.body_widths)
            out_memlet = dace.Memlet(f"{out_edge.dst.data}[{subset_str}]")
        else:
            out_memlet = dace.Memlet.from_memlet(out_edge.data)
        inner_state.add_edge(lib_node, out_conn, out_edge.dst, out_edge.dst_conn, out_memlet)
        for edge in list(in_edges.values()) + out_edges:
            inner_state.remove_edge(edge)
        reanchor_order_edges(inner_state, tasklet, lib_node)
        inner_state.remove_node(tasklet)
        return True

    def _convert_binop(self, inner_state: SDFGState, tasklet: Tasklet, detected: BinopMatch) -> bool:
        out_conn, a_conn, b_conn, op = detected
        # A two-tile power ``a ** b`` has a per-lane (runtime) exponent -- not a provable
        # integer -- so it lowers to ``std::pow``. (``pow(a, b)`` call form likewise.)
        if op in ("**", "pow"):
            op = "pow"
        in_edges = data_in_edges(inner_state, tasklet)
        out_edges = data_out_edges(inner_state, tasklet)
        if a_conn not in in_edges or b_conn not in in_edges or not out_edges:
            return False
        out_edge = out_edges[0]
        a_edge = in_edges[a_conn]
        b_edge = in_edges[b_conn]
        # Mixed-dtype operands are refused (one dtype per lib node); comparisons only need uniform
        # operands, their output is ``bool``.
        sdfg = inner_state.sdfg
        a_dtype = sdfg.arrays[a_edge.data.data].dtype if a_edge.data and a_edge.data.data else None
        b_dtype = sdfg.arrays[b_edge.data.data].dtype if b_edge.data and b_edge.data.data else None
        c_dtype = sdfg.arrays[out_edge.data.data].dtype if out_edge.data and out_edge.data.data else None
        if op in _COMPARISON_BINOPS:
            checked_dtypes = {d for d in (a_dtype, b_dtype) if d is not None}
        else:
            checked_dtypes = {d for d in (a_dtype, b_dtype, c_dtype) if d is not None}
        if len(checked_dtypes) > 1:
            raise NotImplementedError(
                f"vec(K-dim): mixed-dtype binop NOT supported. Tasklet {tasklet.label!r} body "
                f"{tasklet.code.as_string!r} mixes dtypes {checked_dtypes}. Per design 6.2 + user "
                f"direction the walker-primary path locks a single dtype per lib node. Rewrite the "
                f"kernel with an explicit cast tasklet upstream OR widen the destination dtype."
            )
        # Operand kind from the source descriptor: Scalar / length-1 Array -> Scalar
        # broadcast operand (design 6.5).
        kind_a = self._operand_kind(inner_state, a_edge)
        kind_b = self._operand_kind(inner_state, b_edge)
        # Output shape is preset by WidenAccesses. Under an iteration mask, mask the op so inactive lanes
        # cannot trap (div-by-0, log of negative) or produce NaN; the divisible main map stays unmasked.
        mask_an = self._find_mask_an(inner_state)
        binop = TileBinop(
            name=f"{tasklet.label}_binop",
            widths=tuple(self.body_widths),
            op=op,
            kind_a=kind_a,
            kind_b=kind_b,
            has_mask=mask_an is not None,
        )
        inner_state.add_node(binop)
        inner_state.add_edge(a_edge.src, a_edge.src_conn, binop, "_a", dace.Memlet.from_memlet(a_edge.data))
        inner_state.add_edge(b_edge.src, b_edge.src_conn, binop, "_b", dace.Memlet.from_memlet(b_edge.data))
        return self.finish_tasklet_conversion(inner_state, tasklet, binop, "_c", in_edges, out_edges, mask_an)

    def _convert_fma(self, inner_state: SDFGState, tasklet: Tasklet, detected: FmaMatch) -> bool:
        # Replace a ``__out = fma(__a, __b, __c)`` tasklet with a :class:`TileFMA` node (``a*b + c``).

        out_conn, a_conn, b_conn, c_conn = detected
        in_edges = data_in_edges(inner_state, tasklet)
        out_edges = data_out_edges(inner_state, tasklet)
        if a_conn not in in_edges or b_conn not in in_edges or c_conn not in in_edges or not out_edges:
            return False
        out_edge = out_edges[0]
        a_edge, b_edge, c_edge = in_edges[a_conn], in_edges[b_conn], in_edges[c_conn]
        # One dtype per lib node (design 6.2): refuse a mixed-dtype fma so callers cast upstream.
        sdfg = inner_state.sdfg
        dtypes_seen = {
            sdfg.arrays[e.data.data].dtype
            for e in (a_edge, b_edge, c_edge, out_edge)
            if e.data is not None and e.data.data is not None
        }
        if len(dtypes_seen) > 1:
            raise NotImplementedError(
                f"vec(K-dim): mixed-dtype fma NOT supported. Tasklet {tasklet.label!r} body "
                f"{tasklet.code.as_string!r} mixes dtypes {dtypes_seen}. Add an explicit cast tasklet "
                f"upstream OR widen the destination dtype."
            )
        kind_a = self._operand_kind(inner_state, a_edge)
        kind_b = self._operand_kind(inner_state, b_edge)
        kind_c = self._operand_kind(inner_state, c_edge)
        mask_an = self._find_mask_an(inner_state)
        fma = TileFMA(
            name=f"{tasklet.label}_fma",
            widths=tuple(self.body_widths),
            kind_a=kind_a,
            kind_b=kind_b,
            kind_c=kind_c,
            has_mask=mask_an is not None,
        )
        inner_state.add_node(fma)
        inner_state.add_edge(a_edge.src, a_edge.src_conn, fma, "_a", dace.Memlet.from_memlet(a_edge.data))
        inner_state.add_edge(b_edge.src, b_edge.src_conn, fma, "_b", dace.Memlet.from_memlet(b_edge.data))
        inner_state.add_edge(c_edge.src, c_edge.src_conn, fma, "_c", dace.Memlet.from_memlet(c_edge.data))
        return self.finish_tasklet_conversion(inner_state, tasklet, fma, "_o", in_edges, out_edges, mask_an)

    def _classify_power_op(
        self,
        inner_state: SDFGState,
        op: str,
        symbol_side: SymbolSide,
        exponent_expr: str,
        base_edge: MultiConnectorEdge[Memlet],
    ) -> str:
        # Resolve a power operator to its concrete tile op from the base dtype and exponent.
        if op not in ("**", "pow"):
            return op
        # The tile operand must be the BASE (symbol on side b = exponent); otherwise the
        # exponent is the runtime tile -> std::pow.
        if symbol_side is not SymbolSide.RIGHT:
            return "pow"
        base_dtype = (
            inner_state.sdfg.arrays[base_edge.data.data].dtype
            if base_edge.data is not None and base_edge.data.data is not None
            else None
        )
        if base_dtype is None or not np.issubdtype(base_dtype.type, np.integer):
            return "pow"  # float base -> libm pow (NumPy semantics); ipow would not be bit-exact

        try:
            exponent = symbolic.pystr_to_symbolic(exponent_expr)
        except Exception:  # noqa: BLE001 -- unparseable exponent: fall back to std::pow
            return "pow"
        return "ipow" if exponent_relaxes_to_ipow(exponent, SymbolResolver().facts_at(inner_state)) else "pow"

    def _convert_binop_with_symbol(
        self, inner_state: SDFGState, tasklet: Tasklet, detected: SymbolBinopMatch, iter_vars: tuple[str, ...]
    ) -> bool:
        # Emit a TileBinop whose second operand is a Symbol expr: loop-invariant -> ``kind=Symbol`` + ``expr_*`` (no
        # connector, broadcast at expansion); lane-id-dependent -> per-lane tile (:meth:`materialise_lane_id_tile`),
        # ``kind=Tile``.
        out_conn, a_conn, op, symbol_side, symbol_expr = detected
        in_edges = data_in_edges(inner_state, tasklet)
        out_edges = data_out_edges(inner_state, tasklet)
        if a_conn not in in_edges or not out_edges:
            return False
        a_edge = in_edges[a_conn]
        # A power keeps its ``**`` (or ``pow``) form until here; classify it per operand from
        # the base dtype + exponent -- integer base & integer exponent -> ``ipow`` (exact
        # repeated multiply), else ``pow`` (``std::pow``).
        op = self._classify_power_op(inner_state, op, symbol_side, symbol_expr, a_edge)
        kind_tile_side = self._operand_kind(inner_state, a_edge)
        sym_kind, sym_expr, sym_an_name = self._resolve_symbol_operand(inner_state, symbol_expr, iter_vars)
        # Mask-when-partial.
        mask_an = self._find_mask_an(inner_state)
        if symbol_side is SymbolSide.RIGHT:
            binop = TileBinop(
                name=f"{tasklet.label}_binop_sym",
                widths=tuple(self.body_widths),
                op=op,
                kind_a=kind_tile_side,
                kind_b=sym_kind,
                expr_b=sym_expr,
                has_mask=mask_an is not None,
            )
            inner_state.add_node(binop)
            inner_state.add_edge(a_edge.src, a_edge.src_conn, binop, "_a", dace.Memlet.from_memlet(a_edge.data))
            if sym_kind == "Tile":
                self._wire_materialised_tile(inner_state, binop, "_b", sym_an_name)
        else:
            binop = TileBinop(
                name=f"{tasklet.label}_binop_sym",
                widths=tuple(self.body_widths),
                op=op,
                kind_a=sym_kind,
                kind_b=kind_tile_side,
                expr_a=sym_expr,
                has_mask=mask_an is not None,
            )
            inner_state.add_node(binop)
            inner_state.add_edge(a_edge.src, a_edge.src_conn, binop, "_b", dace.Memlet.from_memlet(a_edge.data))
            if sym_kind == "Tile":
                self._wire_materialised_tile(inner_state, binop, "_a", sym_an_name)
        return self.finish_tasklet_conversion(inner_state, tasklet, binop, "_c", in_edges, out_edges, mask_an)

    def _wire_materialised_tile(
        self, inner_state: SDFGState, lib_node: LibraryNode, dst_conn: str, tile_name: str
    ) -> None:
        # Wire ``<materialised_tile_an> -> lib_node.<dst_conn>`` with the full tile subset.
        # Find or create the AN. The materialiser already adds it; reuse to keep scheduling.
        existing = next((n for n in inner_state.nodes() if isinstance(n, AccessNode) and n.data == tile_name), None)
        an = existing if existing is not None else inner_state.add_access(tile_name)
        subset = ", ".join(f"0:{w}" for w in self.body_widths)
        inner_state.add_edge(an, None, lib_node, dst_conn, dace.Memlet(f"{tile_name}[{subset}]"))

    def _ensure_output_widened(
        self, inner_state: SDFGState, out_edge: MultiConnectorEdge[Memlet], lib_node: LibraryNode | None = None
    ) -> bool:
        # Widen the destination transient + memlets to ``(W_0, ..., W_{K-1})``.

        if not isinstance(out_edge.dst, AccessNode):
            return False
        sdfg = inner_state.sdfg
        desc = sdfg.arrays.get(out_edge.dst.data)
        if desc is None or not desc.transient:
            return False
        widths = tuple(self.body_widths)
        if lib_node is not None:
            any_tile_in = False
            for e in inner_state.in_edges(lib_node):
                # The gating predicate (``_mask``) is always tile-shape by construction and
                # carries no data-operand kind -- counting it here widens a Scalar/Symbol-only
                # op (e.g. a masked constant broadcast) just because it happens to be masked.
                # A select's ``_mask`` is its condition, an operand: a tile condition makes a tile result.
                if e.dst_conn == "_mask" and not (isinstance(lib_node, TileITE) and lib_node.kind_mask == TILE):
                    continue
                if not isinstance(e.src, AccessNode):
                    continue
                src_desc = sdfg.arrays.get(e.src.data)
                if src_desc is None or isinstance(src_desc, data.Scalar):
                    continue
                if isinstance(src_desc, data.Array) and tuple(src_desc.shape) == widths:
                    any_tile_in = True
                    break
            if not any_tile_in:
                return False
        is_widenable = False
        if isinstance(desc, data.Scalar):
            is_widenable = True
        elif isinstance(desc, data.Array):
            shape = tuple(desc.shape)
            if shape:
                if tuple(shape) == widths:
                    return True
                try:
                    is_widenable = all(bool(dace.symbolic.simplify(s - 1) == 0) for s in shape)
                except Exception:  # noqa: BLE001
                    is_widenable = False
        if not is_widenable:
            return False
        new_desc = data.Array(dtype=desc.dtype, shape=widths, transient=True, storage=desc.storage)
        sdfg.arrays[out_edge.dst.data] = new_desc
        target_subset = ", ".join(f"0:{w}" for w in widths)
        target_range = subsets.Range.from_string(target_subset)
        for state in sdfg.states():
            for edge in state.edges():
                if edge.data is None or edge.data.data != out_edge.dst.data:
                    continue
                new_sub = subsets.Range(list(target_range.ranges))
                edge.data.subset = new_sub
                edge.data.volume = new_sub.num_elements()
                # Widen ``other_subset`` symmetrically so the AN->AN
                # bridge ``a[0:W] -> b[0:W]`` is well-formed.
                if edge.data.other_subset is not None:
                    edge.data.other_subset = subsets.Range(list(target_range.ranges))
        return True

    def _convert_unop_with_symbol(
        self, inner_state: SDFGState, tasklet: Tasklet, detected: tuple[str, str, str], iter_vars: tuple[str, ...]
    ) -> bool:
        # 0-in-conn unary: ``_o = <op>(<expr>)`` or ``_o = -<expr>``.
        out_conn, op, symbol_expr = detected
        out_edges = data_out_edges(inner_state, tasklet)
        if not out_edges:
            return False
        sym_kind, sym_expr, sym_an_name = self._resolve_symbol_operand(inner_state, symbol_expr, iter_vars)
        # Mask-when-partial.
        mask_an = self._find_mask_an(inner_state)
        unop = TileUnop(
            name=f"{tasklet.label}_unop_sym",
            widths=tuple(self.body_widths),
            op=op,
            kind_a=sym_kind,
            expr_a=sym_expr,
            has_mask=mask_an is not None,
        )
        inner_state.add_node(unop)
        if sym_kind == "Tile":
            self._wire_materialised_tile(inner_state, unop, "_a", sym_an_name)
        return self.finish_tasklet_conversion(inner_state, tasklet, unop, "_c", {}, out_edges, mask_an)

    def _convert_binop_with_two_symbols(
        self, inner_state: SDFGState, tasklet: Tasklet, detected: TwoSymbolsBinopMatch, iter_vars: tuple[str, ...]
    ) -> bool:
        # 0-in-conn binary: ``_o = <expr_a> <op> <expr_b>``.
        out_conn, op, expr_a_str, expr_b_str = detected
        out_edges = data_out_edges(inner_state, tasklet)
        if not out_edges:
            return False
        kind_a, sym_expr_a, an_a = self._resolve_symbol_operand(inner_state, expr_a_str, iter_vars)
        kind_b, sym_expr_b, an_b = self._resolve_symbol_operand(inner_state, expr_b_str, iter_vars)
        # Mask-when-partial.
        mask_an = self._find_mask_an(inner_state)
        binop = TileBinop(
            name=f"{tasklet.label}_binop_two_sym",
            widths=tuple(self.body_widths),
            op=op,
            kind_a=kind_a,
            kind_b=kind_b,
            expr_a=sym_expr_a,
            expr_b=sym_expr_b,
            has_mask=mask_an is not None,
        )
        inner_state.add_node(binop)
        if kind_a == "Tile":
            self._wire_materialised_tile(inner_state, binop, "_a", an_a)
        if kind_b == "Tile":
            self._wire_materialised_tile(inner_state, binop, "_b", an_b)
        return self.finish_tasklet_conversion(inner_state, tasklet, binop, "_c", {}, out_edges, mask_an)

    def _convert_unop(self, inner_state: SDFGState, tasklet: Tasklet, detected: tuple[str, str, str]) -> bool:
        out_conn, a_conn, op = detected
        in_edges = data_in_edges(inner_state, tasklet)
        out_edges = data_out_edges(inner_state, tasklet)
        if a_conn not in in_edges or not out_edges:
            return False
        a_edge = in_edges[a_conn]
        kind_a = self._operand_kind(inner_state, a_edge)
        # Output transient shape is pre-determined by WidenAccesses.
        # Mask-when-partial.
        mask_an = self._find_mask_an(inner_state)
        unop = TileUnop(
            name=f"{tasklet.label}_unop",
            widths=tuple(self.body_widths),
            op=op,
            kind_a=kind_a,
            has_mask=mask_an is not None,
        )
        inner_state.add_node(unop)
        inner_state.add_edge(a_edge.src, a_edge.src_conn, unop, "_a", dace.Memlet.from_memlet(a_edge.data))
        return self.finish_tasklet_conversion(inner_state, tasklet, unop, "_c", in_edges, out_edges, mask_an)

    def reaches_const_assign(self, inner_state: SDFGState, tasklet: Tasklet) -> tuple[str, str] | None:
        # ``(out_conn, expr)`` when ``_convert_one`` dispatches ``tasklet`` to ``_convert_const_assign``: no detector
        # it tries first matches, and the body is a zero-input ``_o = <expr>``; else ``None``. Mirrors its dispatch.
        if (
            self._detect_conditional_write(tasklet) is not None
            or self.detect_pair_part(inner_state, tasklet) is not None
            or self.detect_pair_join(tasklet) is not None
            or self._detect_indirection(tasklet) is not None
            or self._detect_unop_with_symbol(tasklet) is not None
            or self._detect_binop_with_two_symbols(tasklet) is not None
        ):
            return None
        return detect_const_assign(tasklet)

    def _unclassified_by_any_detector(self, inner_state: SDFGState, tasklet: Tasklet) -> bool:
        # True if no tile-op detector matches ``tasklet``; mirrors ``_convert_one`` dispatch.
        if self._detect_conditional_write(tasklet) is not None:
            return False
        if self.detect_pair_part(inner_state, tasklet) is not None:
            return False
        if self.detect_pair_join(tasklet) is not None:
            return False
        if self._detect_indirection(tasklet) is not None:
            return False
        if self._detect_unop_with_symbol(tasklet) is not None:
            return False
        if self._detect_binop_with_two_symbols(tasklet) is not None:
            return False
        if detect_const_assign(tasklet) is not None:
            return False
        if self._detect_assign(tasklet) is not None:
            return False
        if self._detect_unop(tasklet) is not None:
            return False
        if self._detect_binop_with_symbol(tasklet) is not None:
            return False
        if self._detect_affine_unit_with_symbol(tasklet) is not None:
            return False
        if self._detect_fma(tasklet) is not None:
            return False
        if self._detect_ite(tasklet) is not None:
            return False
        if self._detect_reduction(tasklet) is not None:
            return False
        if self._detect_augassign_reduction(inner_state, tasklet) is not None:
            return False
        if self._detect_binop(tasklet) is not None:
            return False
        return True

    def _composite_shape(self, inner_state: SDFGState, tasklet: Tasklet) -> dict | None:
        # Describe a pure-arithmetic straight-line tasklet, else None. One AST parse.
        # Multi-output is allowed only as an order-respecting output DAG: every
        # out-connector assigned exactly once, and an out-connector read only after
        # its assignment (a read-before-write would observe an undefined value).
        if tasklet.language is not dace.dtypes.Language.Python or not tasklet.out_connectors:
            return None
        body = stripped_tasklet_body(tasklet)
        try:
            tree = ast.parse(body).body
        except (SyntaxError, ValueError):
            return None
        if not tree or any(not isinstance(stmt, ast.Assign) for stmt in tree):
            return None
        out_conns = set(tasklet.out_connectors)
        allowed_ops = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Mod, ast.Pow)
        allowed_unary = (ast.USub, ast.UAdd)
        stmts: list[tuple[str, object, list[str]]] = []
        defined: set[str] = set()
        assigned: dict[str, int] = {}
        op_count = 0
        all_leaves: list[str] = []
        for stmt in tree:
            if len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
                return None
            target = stmt.targets[0].id
            if target not in out_conns or target in assigned:
                return None
            assigned[target] = len(stmts)
            leaves: list[str] = []
            for node in ast.walk(stmt.value):
                if isinstance(node, ast.BinOp):
                    if not isinstance(node.op, allowed_ops):
                        return None
                    op_count += 1
                elif isinstance(node, ast.UnaryOp):
                    if not isinstance(node.op, allowed_unary):
                        return None
                    if not isinstance(node.operand, ast.Constant):
                        op_count += 1
                elif isinstance(node, ast.Name):
                    if node.id in out_conns and node.id not in defined:
                        return None
                    leaves.append(node.id)
                elif isinstance(node, ast.Constant):
                    continue
                elif isinstance(node, (ast.Load, ast.Expression, ast.operator, ast.unaryop, ast.expr_context)):
                    continue
                else:
                    return None
            defined.add(target)
            all_leaves.extend(leaves)
            stmts.append((target, stmt.value, leaves))
        if op_count < 2:
            return None
        in_edges = data_in_edges(inner_state, tasklet)
        out_edges = data_out_edges(inner_state, tasklet)
        out_by_conn: dict[str, object] = {}
        for edge in out_edges:
            if edge.src_conn is None or edge.data is None or edge.data.data is None or edge.data.wcr is not None:
                continue
            if edge.src_conn in out_by_conn:
                return None
            out_by_conn[edge.src_conn] = edge
        if set(out_by_conn) != out_conns:
            return None
        connectors = set(tasklet.in_connectors)
        if set(connectors) - set(all_leaves):
            return None
        data_leaves = [name for name in all_leaves if name in connectors]
        if not data_leaves:
            return None
        out_refs = [name for name in all_leaves if name in out_conns]
        symbols = [name for name in all_leaves if name not in connectors and name not in out_conns]
        if any(name in inner_state.sdfg.arrays or name not in tasklet.free_symbols for name in symbols):
            return None
        per_conn: dict[str, list] = {}
        for edge in inner_state.in_edges(tasklet):
            if edge.dst_conn is None or edge.data is None or edge.data.data is None:
                continue
            if edge.data.wcr is not None:
                return None
            per_conn.setdefault(edge.dst_conn, []).append(edge)
        for name in set(data_leaves):
            edges = per_conn.get(name, [])
            if len(edges) != 1:
                return None
        if not self._unclassified_by_any_detector(inner_state, tasklet):
            return None
        return {
            "body": body,
            "stmts": stmts,
            "out_conns": out_conns,
            "out_edges": out_by_conn,
            "in_edges": {name: per_conn[name][0] for name in set(data_leaves)},
            "leaves": all_leaves,
            "read_later": set(out_refs),
        }

    def _decompose_state_composites(self, inner_state: SDFGState) -> int:
        # Replace every decomposable composite of one state by single-op tasklets sharing
        # identical subexpressions through one tile temp. All-or-nothing per state.
        cands: list[tuple[Tasklet, dict]] = []
        for node in [n for n in inner_state.nodes() if isinstance(n, Tasklet)]:
            shape = self._composite_shape(inner_state, node)
            if shape is not None:
                cands.append((node, shape))
        if not cands:
            return 0
        out_arrays = [edge.data.data for _, shape in cands for edge in shape["out_edges"].values()]
        if len(set(out_arrays)) != len(out_arrays):
            return 0
        all_out_conns: set[str] = set()
        for _, shape in cands:
            all_out_conns |= shape["out_conns"]
        sources: dict[str, tuple] = {}
        for node, shape in cands:
            if any(name in all_out_conns and name not in shape["out_conns"] for name in shape["leaves"]):
                return 0
            for name, edge in shape["in_edges"].items():
                sig = (id(edge.src), edge.src_conn, str(edge.data.subset), edge.data.data)
                if name in sources and sources[name] != sig:
                    return 0
                sources[name] = sig
            for other, _ in cands:
                if other is not node and any(e.src is node for e in inner_state.in_edges(other) if e.data is not None):
                    return 0
        chains: list[list[str]] = []
        for _, shape in cands:
            units: list[tuple[str, str]] = []
            for target, value, _ in shape["stmts"]:
                units.append((target, ast.unparse(value)))
            for out_conn in shape["read_later"]:
                temp = f"__oc_{out_conn}"
                if any(temp in unit_rhs for _, unit_rhs in units) or temp in shape["in_edges"]:
                    return 0
            rewritten: list[tuple[str, str]] = []
            oc_map: dict[str, str] = {}
            for target, rhs in units:
                for out_c, temp in oc_map.items():
                    rhs = re.sub(r"\b" + re.escape(out_c) + r"\b", temp, rhs)
                if target in shape["read_later"]:
                    temp = f"__oc_{target}"
                    oc_map[target] = temp
                    rewritten.append((temp, rhs))
                    rewritten.append((target, temp))
                else:
                    rewritten.append((target, rhs))
            flat: list[str] = []
            for ui, (target, rhs) in enumerate(rewritten):
                try:
                    stmts = split_tasklets_mod.to_ssa(f"{target} = {rhs}")
                except Exception:  # noqa: BLE001 - unparseable unit declines the batch
                    return 0
                if not stmts:
                    return 0
                flat.extend(re.sub(r"\b__t(\d+)\b", f"__t\\1_u{ui}", stmt) for stmt in stmts)
            if len(flat) < 2:
                return 0
            chains.append(flat)
        plan = self._plan_shared_emission(inner_state, cands, chains)
        if plan is None:
            return 0
        for spec in plan["tasklets"]:
            probe = Tasklet("verify_decomp", dict.fromkeys(spec["inputs"]), {spec["output"]: None}, spec["code"])
            if not self._classifies_single_op(probe):
                return 0
        self._apply_shared_plan(inner_state, cands, plan)
        return len(cands)

    def _classifies_single_op(self, tasklet: Tasklet) -> bool:
        # True if a planned single-op statement matches a stateless detector. Stateful detectors
        # (pair parts, augassign reductions) need graph edges, so standalone probes cannot reach
        # them -- and a single arithmetic op over data connectors never matches them anyway.
        return (
            self._detect_conditional_write(tasklet) is not None
            or self._detect_indirection(tasklet) is not None
            or self._detect_unop_with_symbol(tasklet) is not None
            or self._detect_binop_with_two_symbols(tasklet) is not None
            or detect_const_assign(tasklet) is not None
            or self._detect_assign(tasklet) is not None
            or self._detect_unop(tasklet) is not None
            or self._detect_binop_with_symbol(tasklet) is not None
            or self._detect_affine_unit_with_symbol(tasklet) is not None
            or self._detect_fma(tasklet) is not None
            or self._detect_ite(tasklet) is not None
            or self._detect_reduction(tasklet) is not None
            or self._detect_binop(tasklet) is not None
        )

    def _plan_shared_emission(
        self, inner_state: SDFGState, cands: list[tuple[Tasklet, dict]], chains: list[list[str]]
    ) -> dict | None:
        # Canonical temp for every SSA statement: identical computations share one temp even
        # across tasklets. Keys use source signatures, so different connector spellings of the
        # same source still share; emission keeps first-seen spellings. Finals stay per-output.
        signatures: dict[tuple[Tasklet, str], tuple] = {}
        for node, shape in cands:
            for name, edge in shape["in_edges"].items():
                signatures[(node, name)] = (id(edge.src), edge.src_conn, str(edge.data.subset), edge.data.data)
        canon_for_key: dict[tuple, str] = {}
        emit_info: dict[str, tuple[str, list[str]]] = {}
        final_specs: list[dict] = []
        counter = 0
        # Minted temp names must not shadow user names: a colliding connector
        # would be rewired to the temp instead of its own edge (silent wrong
        # numerics). Decline instead, as for the __oc_ temps above.
        taken: set[str] = set()
        for _, shape in cands:
            taken.update(shape["in_edges"])
            taken.update(shape["out_conns"])
            taken.update(n for n in shape["leaves"] if n not in shape["in_edges"] and n not in shape["out_conns"])
        renamed = {m.group(0) for chain in chains for stmt in chain for m in re.finditer(r"\b__t\d+_u\d+\b", stmt)}
        if renamed & taken:
            return None
        for (node, shape), stmts in zip(cands, chains, strict=True):
            local: dict[str, str] = {}
            in_conns = set(shape["in_edges"])
            for stmt in stmts:
                try:
                    lhs, rhs = stmt.split(" = ", 1)
                except ValueError:
                    return None
                lhs, rhs = lhs.strip(), rhs.strip()
                try:
                    names = [n.id for n in ast.walk(ast.parse(rhs, mode="eval")) if isinstance(n, ast.Name)]
                except (SyntaxError, ValueError):
                    return None
                key_sub: dict[str, str] = {}
                emit_sub: dict[str, str] = {}
                data_inputs: list[str] = []
                temp_refs: list[str] = []
                for name in dict.fromkeys(names):
                    if name in local:
                        key_sub[name] = f"T{local[name]}"
                        emit_sub[name] = local[name]
                        temp_refs.append(local[name])
                    elif name in in_conns:
                        key_sub[name] = f"S{signatures[(node, name)]}"
                        emit_sub[name] = name
                        data_inputs.append(name)
                    else:
                        key_sub[name] = f"V{name}"
                        emit_sub[name] = name
                if not data_inputs and not temp_refs:
                    return None
                key_rhs = rhs
                emit_rhs = rhs
                for name in sorted(key_sub, key=len, reverse=True):
                    key_rhs = re.sub(r"\b" + re.escape(name) + r"\b", key_sub[name], key_rhs)
                    emit_rhs = re.sub(r"\b" + re.escape(name) + r"\b", f"@@{emit_sub[name]}@@", emit_rhs)
                key = (key_rhs, tuple(sorted(str(signatures[(node, n)]) for n in data_inputs)))
                if lhs in shape["out_conns"]:
                    final_specs.append(
                        {
                            "node": node,
                            "shape": shape,
                            "conn": lhs,
                            "rhs": emit_rhs,
                            "data": data_inputs,
                            "temps": temp_refs,
                        }
                    )
                    local[lhs] = lhs
                    continue
                if key in canon_for_key:
                    local[lhs] = canon_for_key[key]
                    continue
                canon = f"sht{counter}"
                if canon in taken:
                    return None
                counter += 1
                canon_for_key[key] = canon
                emit_info[canon] = (emit_rhs, data_inputs + [t for t in temp_refs if t not in data_inputs])
                local[lhs] = canon
            if any(local.get(conn) != conn for conn in shape["out_conns"]):
                return None
        specs: list[dict] = []
        specs.extend(
            {"output": canon, "inputs": inputs, "code": None, "rhs": emit_rhs, "final": None}
            for canon, (emit_rhs, inputs) in emit_info.items()
        )
        specs.extend(
            {
                "output": entry["conn"],
                "inputs": entry["data"] + [t for t in entry["temps"] if t not in entry["data"]],
                "code": None,
                "rhs": entry["rhs"],
                "final": (entry["node"], entry["shape"], entry["conn"]),
            }
            for entry in final_specs
        )
        for spec in specs:
            code = spec["rhs"]
            for token in sorted(set(re.findall(r"@@(.*?)@@", spec["rhs"])), key=len, reverse=True):
                code = code.replace(f"@@{token}@@", token)
            spec["code"] = f"{spec['output']} = {code}"
        dtypes = self._shared_temp_dtypes(inner_state, cands, specs)
        if dtypes is None:
            return None
        return {"tasklets": specs, "dtypes": dtypes}

    def _shared_temp_dtypes(
        self, inner_state: SDFGState, cands: list[tuple[Tasklet, dict]], specs: list[dict]
    ) -> dict | None:
        # Dtype per canonical temp via the rigorous SSA inference; symbols fall back as SplitTasklets does.
        leaf_types: dict[str, object] = {}
        for _, shape in cands:
            for name, edge in shape["in_edges"].items():
                dtype = inner_state.sdfg.arrays[edge.data.data].dtype
                if name in leaf_types and leaf_types[name] != dtype:
                    return None
                leaf_types[name] = dtype
        for _, shape in cands:
            for name in shape["leaves"]:
                if name not in leaf_types:
                    leaf_types[name] = (
                        inner_state.sdfg.symbols[name] if name in inner_state.sdfg.symbols else dace.int64
                    )
        try:
            inferred = split_tasklets_mod._infer_ssa_intermediate_types(
                [spec["code"] for spec in specs if spec["final"] is None], leaf_types, dace.float64
            )
        except Exception:  # noqa: BLE001 - inference failure declines the decomposition
            return None
        return inferred

    def _apply_shared_plan(self, inner_state: SDFGState, cands: list[tuple[Tasklet, dict]], plan: dict) -> None:
        # Materialize the verified plan: shared tile temps, single-op tasklets, rewired edges.
        widths = tuple(int(w) for w in self.body_widths)
        subset = ", ".join(f"0:{w}" for w in widths)
        temp_names = {spec["output"] for spec in plan["tasklets"] if spec["final"] is None}
        temp_ans: dict[str, tuple] = {}
        for spec in plan["tasklets"]:
            name = spec["output"]
            if name not in temp_names or name in temp_ans:
                continue
            dtype = plan["dtypes"].get(name, dace.float64)
            arr_name, _ = inner_state.sdfg.add_array(
                "sht",
                shape=widths,
                dtype=dtype,
                transient=True,
                storage=dace.dtypes.StorageType.Register,
                find_new_name=True,
            )
            temp_ans[spec["output"]] = (arr_name, inner_state.add_access(arr_name))
        order_in: list[tuple] = []
        order_out: list[tuple] = []
        for node, _ in cands:
            order_in.extend(
                (edge.src, None)
                for edge in list(inner_state.in_edges(node))
                if edge.data is not None and edge.data.is_empty()
            )
            order_out.extend(
                (None, edge.dst)
                for edge in list(inner_state.out_edges(node))
                if edge.data is not None and edge.data.is_empty()
            )
        finals: list = []
        emitted: list = []
        for spec in plan["tasklets"]:
            inputs = dict.fromkeys(spec["inputs"])
            is_final = spec["final"] is not None
            tasklet = inner_state.add_tasklet(f"decomp_{spec['output']}", inputs, {spec["output"]: None}, spec["code"])
            emitted.append(tasklet)
            if is_final:
                finals.append(tasklet)
            for conn in spec["inputs"]:
                if conn in temp_names:
                    arr_name, an = temp_ans[conn]
                    inner_state.add_edge(an, None, tasklet, conn, dace.Memlet(f"{arr_name}[{subset}]"))
                else:
                    edge = next(shape["in_edges"][conn] for _, shape in cands if conn in shape["in_edges"])
                    inner_state.add_edge(edge.src, edge.src_conn, tasklet, conn, copy.deepcopy(edge.data))
            if is_final:
                _, shape, conn = spec["final"]
                out_edge = shape["out_edges"][conn]
                inner_state.add_edge(
                    tasklet, spec["output"], out_edge.dst, out_edge.dst_conn, copy.deepcopy(out_edge.data)
                )
            else:
                arr_name, an = temp_ans[spec["output"]]
                inner_state.add_edge(tasklet, spec["output"], an, None, dace.Memlet(f"{arr_name}[{subset}]"))
        for node, _ in cands:
            inner_state.remove_node(node)
        # Chain the emitted tasklets in emission (statement) order: splitting one sequential
        # body drops its read-before-write order on arrays both read and written here (the
        # deriche shift registers). Later conversions carry these edges onto what they produce.
        seen_pairs: set[tuple[int, int]] = set()
        for first, second in zip(emitted, emitted[1:]):
            if (id(first), id(second)) not in seen_pairs:
                seen_pairs.add((id(first), id(second)))
                inner_state.add_order(first, second)
        first_node = emitted[0] if emitted else None
        for src, _ in order_in:
            if first_node is not None and (id(src), id(first_node)) not in seen_pairs:
                seen_pairs.add((id(src), id(first_node)))
                inner_state.add_order(src, first_node)
        for _, dst in order_out:
            for final in finals:
                if (id(final), id(dst)) not in seen_pairs:
                    seen_pairs.add((id(final), id(dst)))
                    inner_state.add_order(final, dst)

    def _decompose_shared_composites(self, inner_sdfg: SDFG) -> int:
        # Decompose the decomposable composites of every body state.
        return sum(self._decompose_state_composites(inner_state) for inner_state in inner_sdfg.states())

    def _convert_inner(self, inner_sdfg: SDFG, iter_vars: tuple[str, ...]) -> int:
        # Walk every state of ``inner_sdfg`` and convert recognised tasklets.
        converted = 0
        # Two phases over all states: lower every non-ITE tasklet first so ITE arm sources already have
        # their final tile shape; merge lowering puts producer and ITE in separate states.
        for want_ite in (False, True):
            for inner_state in inner_sdfg.states():
                for node in [n for n in inner_state.nodes() if isinstance(n, Tasklet)]:
                    if (self._detect_ite(node) is not None) != want_ite:
                        continue
                    if node not in inner_state.nodes():
                        continue  # already removed/replaced by an earlier conversion
                    if self._convert_one(inner_state, node, iter_vars):
                        converted += 1
        return converted

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """Walk every tile-tagged body NSDFG; convert recognised tasklets to tile lib nodes.

        :param sdfg: Top-level SDFG.
        :param pipeline_results: Pipeline results (unused).
        :returns: Number of tasklets converted, or ``None`` if zero.
        """
        total = 0
        for state, nsdfg_node, map_entry in tile_body_nsdfgs(sdfg, self.widths):
            self.body_widths = map_tile_widths(state, map_entry, self.widths)
            params = map_entry.map.params
            iter_vars = tuple(params[len(params) - len(self.body_widths) :])
            try:
                self._decompose_shared_composites(nsdfg_node.sdfg)
                total += self._convert_inner(nsdfg_node.sdfg, iter_vars)
            except VectorizeUnsupported as unsupported:
                # A body shape no tile op expresses leaves this map scalar, not the whole kernel.
                if unsupported.maps:
                    raise
                raise VectorizeUnsupported(str(unsupported), maps=(map_entry.map.label,)) from unsupported
            finally:
                self.body_widths = self.widths
        # Post-conditions.
        assert_invariant(
            no_memlet_dim_mismatch(sdfg),
            "ConvertTaskletsToTileOps",
            "memlet subset and other_subset have matching dimensionality",
        )
        assert_invariant(
            no_duplicate_connector_edges(sdfg), "ConvertTaskletsToTileOps", "no duplicate connector edges on lib nodes"
        )
        assert_invariant(
            mask_connectors_are_bool(sdfg),
            "ConvertTaskletsToTileOps",
            "every tile-op _mask connector is fed by a bool array",
        )
        assert_invariant(
            logical_binops_are_bool(sdfg),
            "ConvertTaskletsToTileOps",
            "every logical (&& / ||) TileBinop has bool inputs and bool output",
        )
        return total or None
