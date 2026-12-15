# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""K-dim tile access classifier for the vectorization tile pipeline."""

import ast
import enum
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TypeAlias

import sympy

from dace import data as dt
from dace import dtypes, symbolic
from dace.optionals import required
from dace.sdfg import SDFG, SDFGState, nodes
from dace.sdfg.state import AbstractControlFlowRegion
from dace.subsets import Range, Subset, as_range
from dace.symbolic import as_expr, free_symbol_names
from dace.transformation.passes.vectorization.utils.subsets import an_side_subset


class PerDimKind(enum.Enum):
    """Per-dim classification of a memlet subset for tile lowering."""

    #: No tile iter-var -- loop-invariant. All W lanes share one source element (codegen splats).
    CONSTANT = "constant"

    #: ``iter_var + c`` -- stride 1, constant offset. Lane ``l`` reads index ``l`` more.
    LINEAR = "linear"

    #: ``py_floor(c * iter_var + c0, k)`` / ``int_ceil(...)`` with ``1 < k < W`` -- group-broadcast
    #: within the dim, factor ``k`` (codegen loads ``W/k``, replicates each ``k`` times).
    REPLICATE = "replicate"

    #: ``s * iter_var + c``, ``s`` outer-scope constant, ``s >= 1``. Strided load. Multiple iter-vars
    #: sharing a dim → GATHER.
    AFFINE = "affine"

    #: ``(c * iter_var + c0) % N``, ``N`` outer-scope constant. Cyclic wrap. When ``N | c * W_p``
    #: (tile-aligned), reduces to LINEAR with a per-tile constant offset.
    MODULAR = "modular"

    #: Data-dependent / unsupported. Tile-dependent symbols force GATHER (section 4.2 join rule).
    GATHER = "gather"

    # Aliases of CONSTANT and LINEAR, the names the classifier docstring and its callers use.
    BROADCAST = "constant"
    STRUCTURED_1 = "linear"


class TileAccessKind(enum.Enum):
    """Whole-subset kind (strongest per-dim kind wins)."""

    BROADCAST = "broadcast"
    STRUCTURED = "structured"
    AFFINE = "affine"
    GATHER = "gather"


@dataclass(frozen=True, slots=True)
class TileAccess:
    """Result of classify_tile_access (data only)."""

    #: Whole-subset kind (strongest per-dim kind).
    kind: TileAccessKind

    #: Per-dim classification, one entry per subset dim (in subset order).
    per_dim_kind: tuple[PerDimKind, ...]

    #: Per-dim stride. ``0`` = broadcast; ``1`` = identity; ``c > 1`` = affine coeff. ``None`` for
    #: GATHER dims (stride lives in the gather-index expr). Same length as ``per_dim_kind``.
    dim_strides: tuple[int | None, ...]

    #: STRUCTURED_1 / AFFINE dims: which tile iter-var drives the dim's per-lane stride. ``None`` for
    #: BROADCAST / GATHER dims. Same length as ``per_dim_kind``.
    dim_iter_var: tuple[str | None, ...]

    #: GATHER dims: the in-scope :class:`AccessNode` of the index array, when resolvable. ``None``
    #: for non-GATHER dims OR when the index source isn't a direct array read. Same length as
    #: ``per_dim_kind``.
    gather_index_per_dim: tuple[nodes.AccessNode | None, ...]

    #: STRUCTURED_1 / AFFINE dims: the constant offset (``c`` in ``iter_var + c``). ``None`` for
    #: BROADCAST / GATHER dims.
    dim_offset: tuple[sympy.Expr | None, ...]

    #: Per-dim replicate factor (lanes-per-distinct-value within the dim); unifies BROADCAST /
    #: STRUCTURED_1 / REPLICATE. Same length as :attr:`per_dim_kind`:
    #:
    #: * ``None`` BROADCAST -- one element splat to dim's full W lanes (factor = W, but W invisible
    #:   to classifier → ``None`` = "all lanes" sentinel).
    #: * ``1`` STRUCTURED_1 -- each lane reads a distinct consecutive element, no replication.
    #: * ``k > 1`` REPLICATE (``py_floor`` / ``int_ceil`` of affine arg) -- ``k`` consecutive lanes
    #:   share each element; codegen loads ``W / k``, group-broadcasts each ``k`` times.
    #: * ``None`` AFFINE / GATHER -- N/A.
    replicate_factor_per_dim: tuple[int | None, ...]

    #: Diagonal composition: tile iter-var name → tuple of subset dims it appears in directly. Only
    #: populated when one iter-var spans multiple dims. Empty dict when no diagonal.
    diagonal: dict[str, tuple[int, ...]] = field(default_factory=dict)

    #: Transpose composition: permutation of tile iter-vars across subset dims as
    #: ``(perm_0, ..., perm_{K-1})``, ``perm_d`` = iter-var INDEX in ``spec.iter_vars`` driving dim
    #: ``d``. ``None`` when the dim order is canonical or the subset isn't a pure permutation.
    transpose: tuple[int, ...] | None = None


#: Everything :func:`build_symbol_definition_map` derives from ``inner_sdfg`` alone, in the order it
#: unpacks them: interstate RHS strings, scalar-write defs, unreadable writes, unique interstate
#: defs, the sympify memo, the recurrence symbols, and the free-symbol names of each definition.
ScanCache: TypeAlias = tuple[
    dict[str, set[str]],
    dict[str, set[sympy.Expr]],
    set[str],
    dict[str, sympy.Expr],
    dict[str, sympy.Expr | None],
    set[str],
    dict[sympy.Expr, frozenset[str]],
]

# internal helpers


def _safe_sympify(expr: object) -> sympy.Expr | None:
    """Best-effort sympify; ``None`` on failure."""
    try:
        return symbolic.pystr_to_symbolic(str(expr))
    except Exception:
        return None


def _memo_sympify(text: str, memo: dict[str, sympy.Expr | None]) -> sympy.Expr | None:
    """String-keyed memoised sympify."""
    if text in memo:
        return memo[text]
    expr = _safe_sympify(text)
    memo[text] = expr
    return expr


def _direct_symbols(expr: sympy.Expr) -> set[str]:
    """Symbol names appearing outside any gather Subscript in ``expr``."""
    if expr is None:
        return set()
    if isinstance(expr, sympy.Symbol):
        return {str(expr)}
    # Subscript = gather stop boundary: inner symbols are gather-index inputs, not address arithmetic
    if isinstance(expr, symbolic.Subscript):
        return set()
    args = expr.args if isinstance(expr, sympy.Basic) else ()
    if not args:
        return set()
    result: set[str] = set()
    for arg in args:
        result |= _direct_symbols(as_expr(arg))
    return result


#: DaCe / numpy dtype names appearing as cast *functions* in tasklet bodies (``int64(i)``,
#: ``float64(x)``), LONGEST FIRST so a name can never be shadowed by one it starts with
#: (``float`` ahead of ``float64``). Taken from the dtype registry, not written out: the hand list
#: this replaced predated ``bfloat16`` / the fp8 pair and never held ``complex*`` or bare
#: ``int`` / ``float``, so a cast in any of those kept its Function node and hid the affine
#: structure underneath it.
_CAST_NAMES_LONGEST_FIRST: tuple[str, ...] = tuple(sorted(dtypes.TYPECLASS_STRINGS, key=lambda n: (-len(n), n)))

#: Membership form of the same names, for :func:`_strip_casts`.
_CAST_NAMES: frozenset[str] = frozenset(_CAST_NAMES_LONGEST_FIRST)

#: Strip ``dace.`` / ``np.`` / ``numpy.`` prefix before a cast name so the remainder parses
#: (``dace.int64(`` -> ``int64(``). Attribute form ``dace.int64`` is what
#: :func:`dace.symbolic.pystr_to_symbolic` can't parse; this minimal strip = only text fixup.
_CAST_PREFIX_RE = re.compile(
    r"\b(?:dace|np|numpy)\.(?=(?:" + "|".join(re.escape(n) for n in _CAST_NAMES_LONGEST_FIRST) + r")\b)"
)


def _strip_casts(expr: sympy.Expr) -> sympy.Expr:
    """Collapse dtype-cast Function nodes in ``expr``."""
    if expr is None:
        return expr
    try:
        return expr.replace(
            lambda e: isinstance(e, sympy.Function) and e.func.__name__ in _CAST_NAMES, lambda e: e.args[0]
        )
    except Exception:  # noqa: BLE001
        return expr


def _sympify_tasklet_rhs(text: str) -> sympy.Expr | None:
    """Parse a tasklet/interstate RHS to sympy, casts collapsed."""
    return _strip_casts(_safe_sympify(_CAST_PREFIX_RE.sub("", text)))


def reaching_ise_assignment(state: SDFGState, symbol: str) -> str | None:
    """Nearest interstate-edge assignment of ``symbol`` reaching ``state``."""
    region = state.parent_graph
    if region is None:
        return None
    visited = set()
    frontier = [state]
    while frontier:
        nxt = []
        for blk in frontier:
            for e in region.in_edges(blk):
                assigns = e.data.assignments if e.data is not None else {}
                if symbol in assigns:
                    return str(assigns[symbol])
                if isinstance(e.src, AbstractControlFlowRegion) and any(
                    symbol in inner.data.assignments for inner in e.src.all_interstate_edges(recursive=True)
                ):
                    return None  # a branch inside ``e.src`` may reassign ``symbol``: which value reaches is unknown
                if id(e.src) not in visited:
                    visited.add(id(e.src))
                    nxt.append(e.src)
        frontier = nxt
    return None


def build_symbol_definition_map(
    inner_sdfg: SDFG | None, state: SDFGState | None = None, scan_cache: dict[int, ScanCache] | None = None
) -> dict[str, sympy.Expr]:
    """Map ``symbol -> defining sympy expr`` resolvable within ``inner_sdfg``."""
    if inner_sdfg is None:
        return {}

    # Both raw scans below (source 1 = interstate-edge assignments, source 2 = single-tasklet scalar
    # writes) are a function of ``inner_sdfg`` ALONE: ``state`` is consulted only afterwards, to
    # disambiguate a multiply-assigned symbol. ``scan_cache`` -- a dict the caller keeps for the span
    # of an UNMUTATED SDFG -- memoizes them by SDFG identity, together with every value DERIVED from
    # them alone, so a hit re-parses nothing. Omitting it reproduces the original scan exactly.
    cache_key = id(inner_sdfg)
    cached = scan_cache.get(cache_key) if scan_cache is not None else None
    if cached is not None:
        ise_rhs, scalar_defs, unreadable_writes, unique_ise_defs, sympify_memo, recurrence_syms, free_names = cached
    else:
        # source 1: interstate-edge symbol assignments
        ise_rhs: dict[str, set[str]] = {}
        for edge in inner_sdfg.all_interstate_edges():
            assigns = edge.data.assignments if edge.data is not None else {}
            for k, v in assigns.items():
                ise_rhs.setdefault(k, set()).add(str(v))

        # source 2: scalars written by a single tasklet ``__out = <body>``
        # name -> set of resolved exprs; keep only unambiguous singletons. Keyed on the EXPRESSION,
        # not its printed form: sympy expressions hash structurally, so they dedupe just as well, and
        # printing one is expensive -- the round trip (print here, re-parse below, print again for
        # the recurrence scan) made this the single most costly step of the tile pipeline on a large
        # body. The loop state is ``scan_state`` (not ``state``): this scan must not touch the param.
        scalar_defs: dict[str, set[sympy.Expr]] = {}
        # Names with an unreadable write (WCR, multi-edge, non-``__out = <body>`` producer): must
        # be excluded below, or a later readable write alone would look like the whole definition.
        unreadable_writes: set[str] = set()
        for sd in inner_sdfg.all_sdfgs_recursive():
            for scan_state in sd.states():
                for node in scan_state.nodes():
                    if not isinstance(node, nodes.AccessNode):
                        continue
                    in_edges = scan_state.in_edges(node)
                    if not in_edges:
                        continue  # pure read -- says nothing about the definition
                    producer = in_edges[0].src
                    if (
                        len(in_edges) != 1
                        or in_edges[0].data is None
                        or in_edges[0].data.wcr is not None
                        or not isinstance(producer, nodes.Tasklet)
                        or len(producer.out_connectors) != 1
                    ):
                        unreadable_writes.add(node.data)
                        continue
                    out_conn = next(iter(producer.out_connectors))
                    body = producer.code.as_string if producer.code is not None else ""
                    body = body.strip().rstrip(";").strip()
                    prefix = f"{out_conn} = "
                    if not body.startswith(prefix):
                        unreadable_writes.add(node.data)
                        continue
                    rhs_expr = _sympify_tasklet_rhs(body[len(prefix) :].strip())
                    if rhs_expr is None:
                        unreadable_writes.add(node.data)
                        continue
                    # Rewrite input connectors -> source data names
                    rename = {}
                    for ie in scan_state.in_edges(producer):
                        if ie.dst_conn and ie.data is not None and ie.data.data is not None:
                            source = ie.data.data
                            if required(
                                ie.data.subset
                            ).free_symbols:  # keep ``idx[i]``: a bare ``idx`` looks lane-invariant
                                source += f"[{', '.join(map(str, as_range(ie.data.subset).min_element()))}]"
                            rename[symbolic.pystr_to_symbolic(ie.dst_conn)] = symbolic.pystr_to_symbolic(source)
                    if rename:
                        # ``xreplace``, not ``subs``: every key is a plain symbol being renamed to
                        # another plain symbol, which is exact structural replacement. ``subs`` sorts
                        # the keys and re-sympifies them to handle expression patterns none of these
                        # are.
                        rhs_expr = rhs_expr.xreplace(rename)
                    scalar_defs.setdefault(node.data, set()).add(rhs_expr)

        # Uniquely-assigned symbol: the RHS is fixed, so its parse is state-free too.
        sympify_memo: dict[str, sympy.Expr | None] = {}
        unique_ise_defs: dict[str, sympy.Expr] = {}
        for k, rhs_set in ise_rhs.items():
            if len(rhs_set) != 1:
                continue
            uexpr = _memo_sympify(next(iter(rhs_set)), sympify_memo)
            if uexpr is not None:
                unique_ise_defs[k] = uexpr

        # A symbol whose own definition references itself (``j = j + 1``) is a loop-carried RECURRENCE:
        # its value changes between program points. Such a loop is never a tiled parallel map (LoopToMap
        # refuses recurrences) → access stays in scalar control flow, so leave the symbol UNRESOLVED,
        # preserving the subset (``a[j]``) verbatim. Substituting would run ``resolve_index_expr``'s
        # fixpoint to the cap (``j`` -> ``j + _max_depth``) and corrupt the subset (TSVC s123). The same
        # instability propagates transitively: an index DEFINED from a recurrence symbol (``k = j + 1``,
        # snapshotted at loop-top while ``j`` is bumped before the ``b[k]``/``c[k]`` use -- TSVC s128) is
        # equally unstable, because the substituted ``j`` would read its post-update value at the use
        # site. Collect every recurrence symbol from the raw assignment RHSs and drop both the
        # self-referential defs AND any def whose RHS depends on one. (Tiled access carrying such an
        # index is refused downstream by the tile-index builder, not rewritten -- see InsertTileLoadStore.)
        recurrence_syms: set[str] = set()
        for sym, rhs_set in ise_rhs.items():
            for rhs in rhs_set:
                rexpr = _memo_sympify(rhs, sympify_memo)
                if rexpr is not None and sym in {str(s) for s in rexpr.free_symbols}:
                    recurrence_syms.add(sym)
                    break
        for name, rhs_set in scalar_defs.items():
            if any(name in {str(s) for s in rhs.free_symbols} for rhs in rhs_set):
                recurrence_syms.add(name)

        # Printing a symbol is the costly part of naming it, and the taint walk below names every
        # definition once per state: equal expressions print alike, so one entry per expression.
        free_names: dict[sympy.Expr, frozenset[str]] = {}
        if scan_cache is not None:
            scan_cache[cache_key] = (
                ise_rhs,
                scalar_defs,
                unreadable_writes,
                unique_ise_defs,
                sympify_memo,
                recurrence_syms,
                free_names,
            )

    defs: dict[str, sympy.Expr] = {}
    for k, rhs_set in ise_rhs.items():
        if len(rhs_set) == 1:
            expr = unique_ise_defs.get(k)
        elif state is not None:
            chosen = reaching_ise_assignment(state, k)  # reaching def disambiguates
            if chosen is None:
                continue
            expr = _memo_sympify(chosen, sympify_memo)
        else:
            continue  # ambiguous, no state -> unresolved
        if expr is not None:
            defs[k] = expr

    for name, rhs_set in scalar_defs.items():
        if name in defs or name in unreadable_writes or len(rhs_set) != 1:
            continue  # ISE def wins / partially-readable or ambiguous scalar def -> skip
        defs[name] = next(iter(rhs_set))
    # Taint every def transitively reaching a recurrence symbol, to a fixpoint. A def that
    # references a recurrence symbol is itself unstable (``LEN_1D_minus_k = LEN_1D - k``, ``k``
    # carried; ``k = j + 1``, ``j`` carried), and so is any def that references such a tainted mint
    # in turn (``__sym_LEN_1D_minus_k = LEN_1D_minus_k`` -- the frontend's promoted subset symbol).
    # Propagating the taint UP the whole chain is essential: dropping only the leaf ``LEN_1D - k``
    # link while keeping ``__sym_LEN_1D_minus_k -> LEN_1D_minus_k`` leaves resolution stranded at the
    # dropped intermediate ``LEN_1D_minus_k`` -- a scalar the frontend already promoted away and no
    # longer declares in the tiled scope, so the subset ``b[LEN_1D_minus_k]`` compiles to an
    # undeclared reference (TSVC s122). Dropping the whole chain instead leaves the ORIGINAL promoted
    # subset symbol unresolved (matching s128's fully-unresolved ``b[k]``), which the downstream
    # tile-index builder refuses cleanly.
    tainted: set[str] = set(recurrence_syms)
    changed = True
    while changed:
        changed = False
        for k, v in defs.items():
            if k in tainted:
                continue
            v_syms = free_names.get(v)
            if v_syms is None:
                v_syms = frozenset(str(s) for s in v.free_symbols)
                free_names[v] = v_syms
            if k in v_syms or not v_syms.isdisjoint(tainted):  # self-ref, or reaches a tainted symbol
                tainted.add(k)
                changed = True
    filtered = {k: v for k, v in defs.items() if k not in tainted}
    return filtered


def resolve_index_expr(
    expr: sympy.Expr, inner_sdfg: SDFG | None, _defs: dict[str, sympy.Expr] | None = None, _max_depth: int = 16
) -> sympy.Expr:
    """Resolve promoted index symbols in ``expr`` back to defining arithmetic."""
    if expr is None:
        return expr
    defs = build_symbol_definition_map(inner_sdfg) if _defs is None else _defs
    if not defs:
        return expr
    cur = expr
    for _ in range(_max_depth):
        free = {str(s) for s in cur.free_symbols}
        applicable = {s: defs[s] for s in free if s in defs}
        if not applicable:
            break
        subs = {symbolic.pystr_to_symbolic(s): rhs for s, rhs in applicable.items()}
        nxt = cur.subs(subs)
        if nxt == cur:
            break  # fixpoint (or self-referential def)
        cur = nxt
    return cur


def _scalar_loaded_from_array(sdfg: SDFG, name: str, memo: dict[str, bool] | None = None) -> bool:
    """True if ``name`` is a transient Scalar loaded from a non-Scalar Array."""
    if memo is not None:
        hit = memo.get(name)
        if hit is not None:
            return hit
    result = _scan_scalar_loaded_from_array(sdfg, name)
    if memo is not None:
        memo[name] = result
    return result


def _scan_scalar_loaded_from_array(sdfg: SDFG, name: str) -> bool:
    """Uncached body of _scalar_loaded_from_array."""
    import dace.data as dt

    desc = sdfg.arrays.get(name)
    if not (isinstance(desc, dt.Scalar) and desc.transient):
        return False
    for state in sdfg.states():
        for node in state.nodes():
            if not (isinstance(node, nodes.AccessNode) and node.data == name):
                continue
            for edge in state.in_edges(node):
                src = edge.src
                if isinstance(src, nodes.AccessNode):
                    sources = [src.data]
                elif isinstance(src, nodes.Tasklet):
                    sources = [
                        e.data.data for e in state.in_edges(src) if e.data is not None and e.data.data is not None
                    ]
                else:
                    sources = []
                for sname in sources:
                    sdesc = sdfg.arrays.get(sname)
                    if isinstance(sdesc, dt.Array) and not isinstance(sdesc, dt.Scalar):
                        return True
    return False


def expr_is_data_dependent(expr: sympy.Expr, sdfg: SDFG, memo: dict[str, bool] | None = None) -> bool:
    """True if ``expr`` is a data-dependent index (gather)."""
    if expr is None:
        return False
    import dace.data as dt

    try:
        if expr.atoms(symbolic.Subscript):
            return True
    except Exception:  # noqa: BLE001
        pass
    for s in expr.free_symbols:
        desc = sdfg.arrays.get(str(s))
        if isinstance(desc, dt.Array) and not isinstance(desc, dt.Scalar):
            return True
        if _scalar_loaded_from_array(sdfg, str(s), memo):  # gather-index scalar (copy-defined)
            return True
    return False


def propagate_subset(
    subset: Subset | None,
    inner_sdfg: SDFG | None,
    state: SDFGState | None = None,
    defs: dict[str, sympy.Expr] | None = None,
    data_dep_memo: dict[str, bool] | None = None,
) -> Range | None:
    """Rewrite a memlet subset by inlining promoted index symbols."""
    if inner_sdfg is None or not isinstance(subset, Range):
        return None
    if defs is None:
        defs = build_symbol_definition_map(inner_sdfg, state)
    if not defs:
        return None
    if data_dep_memo is None:
        data_dep_memo = {}

    def _rewrite(bound: symbolic.SymbolicType) -> tuple[symbolic.SymbolicType, bool]:
        e = _safe_sympify(bound)
        if e is None:
            return bound, False
        resolved = resolve_index_expr(e, inner_sdfg, _defs=defs)
        if resolved == e:
            return bound, False
        # A memlet subset may name symbols only. A resolved form that names a data CONTAINER
        # (``_exit_i_0 = _exit_i_buf_0``, the library-node-written exit buffer) survives CPU codegen
        # by accident but is a device pointer on GPU, so the subscript does not compile.
        # Membership, not ``arrays.keys()``: NestedDict rebuilds that set on every call.
        names = {str(s) for s in resolved.free_symbols}
        if expr_is_data_dependent(resolved, inner_sdfg, data_dep_memo) or any(n in inner_sdfg.arrays for n in names):
            return bound, False  # gather / container-valued index -> keep
        return resolved, True

    new_ranges = []
    changed = False
    for lo, hi, step in subset.ranges:
        nlo, c1 = _rewrite(lo)
        nhi, c2 = _rewrite(hi)
        new_ranges.append((nlo, nhi, step))
        changed = changed or c1 or c2
    if not changed:
        return None
    return Range(new_ranges)


def is_tile_dependent(
    symbol: str, iter_vars: set[str], inner_sdfg: SDFG | None, memo: dict[str, bool] | None = None
) -> bool:
    """True if ``symbol`` transitively depends on a tile iter-var."""
    if symbol in iter_vars:
        return True
    if inner_sdfg is None:
        return False
    if memo is None:
        memo = {}
    if symbol in memo:
        return memo[symbol]
    memo[symbol] = False  # tentative no -- cycle guard
    for edge in inner_sdfg.all_interstate_edges():
        assigns = edge.data.assignments if edge.data is not None else {}
        if symbol not in assigns:
            continue
        rhs_expr = _safe_sympify(assigns[symbol])
        if rhs_expr is None:
            continue
        for fs in rhs_expr.free_symbols:
            if is_tile_dependent(str(fs), iter_vars, inner_sdfg, memo):
                memo[symbol] = True
                return True
    return memo[symbol]


def _gather_subscripts(expr: sympy.Expr) -> list[symbolic.Subscript]:
    """Every Subscript node in ``expr``."""
    if expr is None:
        return []
    result: list[symbolic.Subscript] = []
    if isinstance(expr, symbolic.Subscript):
        result.append(expr)
    args = expr.args if isinstance(expr, sympy.Basic) else ()
    if args:
        for arg in args:
            result.extend(_gather_subscripts(as_expr(arg)))
    return result


def affine_coeff_for(expr: sympy.Expr, var_name: str) -> sympy.Expr | None:
    """Coefficient of ``var_name`` if ``expr`` is affine in it, else ``None``."""
    split = None if expr is None else symbolic.affine_coefficients(expr, var_name)
    return None if split is None else split[0]


def affine_offset_for(expr: sympy.Expr, var_name: str) -> sympy.Expr | None:
    """Constant term of ``expr`` in ``var_name`` if affine, else ``None``."""
    split = None if expr is None else symbolic.affine_coefficients(expr, var_name)
    return None if split is None else split[1]


def detect_replicate_factor(expr: sympy.Expr, var_name: str) -> int | None:
    """Divisor ``k`` for ``py_floor(var + c0, k)`` replication, else ``None``."""
    if expr is None:
        return None
    fname = type(expr).__name__
    # ``py_floor`` (Python's ``i // 4``) floors, which the replicated lane groups need. ``int_floor`` is C's
    # truncation: it equals the floor only for a nonnegative dividend, which nothing here proves, so it is no group.
    if fname not in ("py_floor", "int_ceil", "__int_ceil"):
        return None
    if len(expr.args) != 2:
        return None
    dividend, divisor = expr.args
    # Divisor: positive integer OR symbolic (e.g. ``DV`` in ``i // DV``).
    # The tile dim must be a multiple of the replicate factor:
    # * Static: TileGather construction validates ``W % k == 0``, ValueError on violation.
    # * Symbolic: not statically verifiable; codegen emits ``__l / DV``, CORRECT only when
    #   ``W % DV == 0`` at runtime (user responsibility, documented on TileGather property).
    #   Non-dividing symbolic divisors (e.g. ``test_div_index_symbol[3]``: DV=3, W=8) give wrong
    #   results -- by-design refusal, not a codegen bug.
    # Refuse floats: access exprs integer-valued; float divisor = upstream pass leaked a numeric
    # type. Fall to AFFINE/GATHER rather than truncating to int.
    if isinstance(divisor, (sympy.Float, float)):
        return None
    try:
        k = int(as_expr(divisor))
        if k <= 1:
            return None
    except (TypeError, ValueError):
        if divisor is None:
            return None
        k = divisor  # symbolic -- runtime check (W % k == 0) at codegen per 2c7b88e26
    # Dividend must be affine in ``var_name`` (regular replication -- ``py_floor(idx[i], 2)`` is
    # data-dependent → GATHER, not REPLICATE).
    # The contracted-box load is exact only for ``py_floor(var + c0, k)`` with ``c0 % k == 0``.
    coeff = affine_coeff_for(as_expr(dividend), var_name)
    offset = affine_offset_for(as_expr(dividend), var_name)
    if fname != "py_floor" or coeff != 1 or offset is None or sympy.Mod(offset, k) != 0:
        return None
    return k


def detect_modular_factor(expr: sympy.Expr, var_name: str) -> int | None:
    """Modulus ``N`` for ``(c*var + c0) % N``, else ``None``."""
    if expr is None:
        return None
    fname = type(expr).__name__
    if fname not in ("Mod", "__mod__"):
        return None
    if len(expr.args) != 2:
        return None
    dividend, divisor = expr.args
    try:
        N = int(as_expr(divisor))
    except (TypeError, ValueError):
        return None
    if N <= 1:
        return None
    if affine_coeff_for(as_expr(dividend), var_name) is None:
        return None
    return N


def _resolve_gather_index_an(inner_sdfg: SDFG | None, expr: sympy.Expr) -> nodes.AccessNode | None:
    """AccessNode for the single-Subscript base array in ``expr``, if resolvable."""
    if inner_sdfg is None or expr is None:
        return None
    subs = _gather_subscripts(expr)
    if len(subs) != 1:
        return None
    base = subs[0].args[0]
    base_name = str(base)
    if base_name not in inner_sdfg.arrays:
        return None
    for st in inner_sdfg.states():
        for n in st.nodes():
            if isinstance(n, nodes.AccessNode) and n.data == base_name:
                return n
    return None


def index_symbol_subscripts(sdfg: SDFG, state: SDFGState, begin_str: str) -> dict[str, symbolic.Subscript]:
    """Map each data-dependent index symbol in ``begin_str`` to the pure array-read :class:`~dace.symbolic.Subscript`
    defining it, following bare-symbol aliases."""
    defs = build_symbol_definition_map(sdfg, state=state)

    def chase(name: str, seen: set[str]) -> symbolic.Subscript | None:
        if name in seen:
            return None
        seen.add(name)
        d = defs.get(name)
        if d is None:
            return None
        if isinstance(d, symbolic.Subscript):
            return d
        if d.is_Symbol:  # bare-symbol alias -> follow the chain
            return chase(str(d), seen)
        return None  # arithmetic definition -> not a pure array read

    out: dict[str, symbolic.Subscript] = {}
    for s in symbolic.pystr_to_symbolic(begin_str).free_symbols:
        sub = chase(str(s), set())
        if sub is not None:
            out[str(s)] = sub
    return out


def index_reads(sdfg: SDFG, state: SDFGState, begin_str: str) -> tuple[sympy.Expr, dict[str, symbolic.Subscript]]:
    """The gather/scatter index ``begin_str`` as ``(expression, array reads it is built from)``.

    A symbol defined as arithmetic over an array read stands for that arithmetic: SymbolSSA's ``j_0 = rank[i] - 1``
    makes TSVC s342's ``j_0 + 1`` gather read ``rank[i]``. A bare array read is the index itself (no reads left to
    name). Otherwise the reads are the symbols defined by one, and each inline subscript of a compound index
    (``LEN_1D - ip[i] - 1``, s4114) under a fresh symbol ``__gidx_inl<n>`` substituted into the expression.
    """
    parsed = symbolic.pystr_to_symbolic(begin_str)
    defs = build_symbol_definition_map(sdfg, state=state)
    arithmetic = {}
    for s in parsed.free_symbols:
        d = defs.get(str(s))
        if d is not None and not isinstance(d, symbolic.Subscript) and not d.is_Symbol and d.atoms(symbolic.Subscript):
            arithmetic[s] = d
    if arithmetic:
        parsed = parsed.xreplace(arithmetic)
    if isinstance(parsed, symbolic.Subscript):
        return parsed, {}
    reads = index_symbol_subscripts(sdfg, state, str(parsed))
    for i, sub in enumerate(sorted(set(parsed.atoms(symbolic.Subscript)), key=str)):
        fresh = f"__gidx_inl{i}"
        parsed = parsed.xreplace({sub: symbolic.symbol(fresh)})
        reads[fresh] = sub
    return parsed, reads


def jointly_indexed_dims(record: TileAccess) -> tuple[int, ...]:
    """The dims of ``record`` indexed JOINTLY by several tile iter-vars.

    Stop 4 of :func:`classify_tile_access` is the only site pairing AFFINE with a ``None`` stride: jointly affine in
    more than one tile iter-var (``flat[N*i + j]`` under an ``(i, j)`` tile).
    """
    return tuple(
        d for d, kind in enumerate(record.per_dim_kind) if kind == PerDimKind.AFFINE and record.dim_strides[d] is None
    )


# public API


def classify_tile_access(
    subset: Range,
    iter_vars: Sequence[str],
    inner_sdfg: SDFG | None = None,
    state: SDFGState | None = None,
    sym_defs: dict[str, sympy.Expr] | None = None,
) -> TileAccess:
    """Classify a memlet subset for tile lib-node dispatch (never raises; GATHER fallback)."""
    iter_var_set: set[str] = set(iter_vars)

    per_dim_kind: list[PerDimKind] = []
    dim_strides: list[int | None] = []
    dim_iter_var: list[str | None] = []
    gather_index_per_dim: list[nodes.AccessNode | None] = []
    dim_offset: list[sympy.Expr | None] = []
    replicate_factor_per_dim: list[int | None] = []

    # Per-iter-var tracking for diagonal / transpose detection.
    iter_var_in_dim: dict[str, list[int]] = {v: [] for v in iter_vars}
    dim_to_canonical_iter_var: list[int | None] = []

    # Resolve promoted index symbols (``__sym_i_plus_offset1`` -> ``i + offset1``) once per subset so
    # each dim's iter-var dependence is visible. Empty/unresolvable leaves exprs untouched. ``state``
    # disambiguates multiply-assigned interstate symbols by reaching def.
    _sym_defs = build_symbol_definition_map(inner_sdfg, state) if sym_defs is None else sym_defs

    for d, (lo, _hi, _stp) in enumerate(subset.ranges):
        lo_sym = _safe_sympify(lo)
        if lo_sym is not None and _sym_defs:
            lo_sym = resolve_index_expr(lo_sym, inner_sdfg, _defs=_sym_defs)
        direct = _direct_symbols(lo_sym) if lo_sym is not None else set()
        direct_tile_vars = direct & iter_var_set

        # Stop 1: any tile iter-var inside a Subscript -> GATHER dim.
        gather_dim = False
        if lo_sym is not None:
            for sub in _gather_subscripts(lo_sym):
                # Subscript args = (container, idx0, idx1, ...); iter-var nested if in any idx arg's
                # free symbols.
                for sub_arg in sub.args[1:]:
                    fs = {str(s) for s in sub_arg.free_symbols}
                    if fs & iter_var_set:
                        gather_dim = True
                        break
                if gather_dim:
                    break
        if gather_dim:
            per_dim_kind.append(PerDimKind.GATHER)
            dim_strides.append(None)
            dim_iter_var.append(None)
            gather_index_per_dim.append(_resolve_gather_index_an(inner_sdfg, lo_sym))
            dim_offset.append(None)
            replicate_factor_per_dim.append(None)
            dim_to_canonical_iter_var.append(None)
            continue

        # Section 4.2 join rule: any non-iter-var symbol that is transitively tile-dependent
        # (defined by an interstate edge whose RHS touches a tile iter-var) forces GATHER. Catches
        # ``a[2*sym + 1]`` (sym <- i + 3), which would else look CONSTANT to the direct-symbol check.
        if lo_sym is not None and inner_sdfg is not None:
            non_tile_syms = direct - iter_var_set
            if any(is_tile_dependent(s, iter_var_set, inner_sdfg) for s in non_tile_syms):
                per_dim_kind.append(PerDimKind.GATHER)
                dim_strides.append(None)
                dim_iter_var.append(None)
                gather_index_per_dim.append(None)
                dim_offset.append(None)
                replicate_factor_per_dim.append(None)
                dim_to_canonical_iter_var.append(None)
                continue

        # Stop 2: no tile iter-var as direct symbol -> BROADCAST dim (replicate_factor = None: all W
        # lanes share one element).
        if not direct_tile_vars:
            per_dim_kind.append(PerDimKind.BROADCAST)
            dim_strides.append(0)
            dim_iter_var.append(None)
            gather_index_per_dim.append(None)
            dim_offset.append(_safe_sympify(lo))
            replicate_factor_per_dim.append(None)
            dim_to_canonical_iter_var.append(None)
            continue

        # Stop 3: exactly one tile iter-var directly -> STRUCTURED_1, REPLICATE, or AFFINE.
        if len(direct_tile_vars) == 1:
            tvar = next(iter(direct_tile_vars))
            # Stop 3a: ``py_floor(c*tvar + c0, k)`` / ``int_ceil(...)`` -> REPLICATE factor k.
            # Before the affine check so the function call doesn't fall through to AFFINE.
            replicate_k = detect_replicate_factor(lo_sym, tvar)
            if replicate_k is not None:
                per_dim_kind.append(PerDimKind.REPLICATE)
                dim_strides.append(1)  # contracted-box stride
                dim_iter_var.append(tvar)
                gather_index_per_dim.append(None)
                dim_offset.append(None)
                replicate_factor_per_dim.append(replicate_k)
                iter_var_in_dim[tvar].append(d)
                dim_to_canonical_iter_var.append(list(iter_vars).index(tvar))
                continue
            # Stop 3b: ``(c * tvar + c0) % N`` (a tile iter-var nested inside ``mod``) -> GATHER.
            # The value ``a[(c*l+c0) mod N]`` is single-element but NOT contiguous across lanes
            # (it wraps), so it cannot be a structured contiguous-widened tile. The emitter builds
            # a per-lane index tile ``[f(l+0), .., f(l+W-1)]`` (expand the modulus per lane, then
            # gather). Recorded as GATHER so the shared emit dispatch routes it to the gather
            # path; the per-lane expression is recovered from the subset-begin text.
            modular_N = detect_modular_factor(lo_sym, tvar)
            if modular_N is not None:
                per_dim_kind.append(PerDimKind.GATHER)
                dim_strides.append(None)
                dim_iter_var.append(None)
                gather_index_per_dim.append(None)
                dim_offset.append(None)
                replicate_factor_per_dim.append(None)
                dim_to_canonical_iter_var.append(None)
                continue
            coeff = affine_coeff_for(lo_sym, tvar)
            offset = affine_offset_for(lo_sym, tvar)
            if coeff is not None and coeff == 1:
                per_dim_kind.append(PerDimKind.STRUCTURED_1)
                dim_strides.append(1)
                dim_iter_var.append(tvar)
                gather_index_per_dim.append(None)
                dim_offset.append(offset)
                replicate_factor_per_dim.append(1)
                iter_var_in_dim[tvar].append(d)
                dim_to_canonical_iter_var.append(list(iter_vars).index(tvar))
                continue
            if coeff is not None:
                # G6 (design section 4.2 join rule): AFFINE coefficient must be tile-independent.
                # ``a[N*i]`` with N outer-constant = AFFINE stride N; with N tile-dependent (defined
                # by an interstate edge whose RHS touches a tile iter-var) → GATHER. Forces GATHER for
                # symbolic coefficients whose tile-independence we can't prove.
                tile_dep_coeff = False
                if inner_sdfg is not None:
                    coeff_syms = free_symbol_names(coeff)
                    if any(is_tile_dependent(s, iter_var_set, inner_sdfg) for s in coeff_syms):
                        tile_dep_coeff = True
                if tile_dep_coeff:
                    per_dim_kind.append(PerDimKind.GATHER)
                    dim_strides.append(None)
                    dim_iter_var.append(None)
                    gather_index_per_dim.append(None)
                    dim_offset.append(None)
                    replicate_factor_per_dim.append(None)
                    dim_to_canonical_iter_var.append(None)
                    continue
                # Affine in one iter-var. Coerce to int when possible (emitter prefers concrete
                # strides). Symbolic tile-independent coefficient: keep the sympy expr so the lib
                # node's ListProperty (element_type=pystr_to_symbolic) serialises it and codegen
                # inlines it as a C++ variable.
                try:
                    stride_value = int(coeff)
                except (TypeError, ValueError):
                    stride_value = coeff
                per_dim_kind.append(PerDimKind.AFFINE)
                dim_strides.append(stride_value)
                dim_iter_var.append(tvar)
                gather_index_per_dim.append(None)
                dim_offset.append(offset)
                replicate_factor_per_dim.append(None)
                iter_var_in_dim[tvar].append(d)
                dim_to_canonical_iter_var.append(list(iter_vars).index(tvar))
                continue
            # Non-affine, not py_floor/int_ceil (e.g. ``i**2`` or ``py_mod(i, K)`` whose modulus
            # is symbolic / whose name ``detect_modular_factor`` doesn't match): a tile iter-var
            # nested inside a function with no resolvable integer stride. NOT contiguous across
            # lanes -> GATHER with the per-lane expression, evaluated ``f(l+0), .., f(l+W-1)`` and
            # gathered (matches the Stop-3b modular case; the emitter recovers the expression from
            # the subset-begin text).
            per_dim_kind.append(PerDimKind.GATHER)
            dim_strides.append(None)
            dim_iter_var.append(None)
            gather_index_per_dim.append(None)
            dim_offset.append(None)
            replicate_factor_per_dim.append(None)
            dim_to_canonical_iter_var.append(None)
            continue

        # Stop 4: multiple tile iter-vars in the dim. AFFINE only if JOINTLY affine -- each tile
        # var's coefficient must be tile-independent (e.g. ``i + j``, a diagonal). Cross-term like
        # ``i*j`` (or resolved ``syma*i`` with ``syma <- j``) makes one var's coefficient depend on
        # another tile var -> non-linear in tile vars -> GATHER (G6 join rule, section 4.2). Mirrors
        # the single-var check at Stop 3.
        multi_var_gather = False
        for tv in direct_tile_vars:
            c = affine_coeff_for(lo_sym, tv)
            if c is None:  # non-affine in tv (e.g. i**2)
                multi_var_gather = True
                break
            c_syms = free_symbol_names(c).keys()
            if (c_syms & iter_var_set) or (
                inner_sdfg is not None and any(is_tile_dependent(s, iter_var_set, inner_sdfg) for s in c_syms)
            ):
                multi_var_gather = True
                break
        if multi_var_gather:
            per_dim_kind.append(PerDimKind.GATHER)
            dim_strides.append(None)
            dim_iter_var.append(None)
            gather_index_per_dim.append(None)
            dim_offset.append(None)
            replicate_factor_per_dim.append(None)
            dim_to_canonical_iter_var.append(None)
            continue
        # Jointly affine in multiple tile vars (e.g. ``i + j``) -> AFFINE (multi-var).
        per_dim_kind.append(PerDimKind.AFFINE)
        dim_strides.append(None)
        # No single representative iter-var; report the first alphabetically for consistency.
        rep = sorted(direct_tile_vars)[0]
        dim_iter_var.append(rep)
        gather_index_per_dim.append(None)
        dim_offset.append(None)
        replicate_factor_per_dim.append(None)
        for tv in direct_tile_vars:
            iter_var_in_dim[tv].append(d)
        dim_to_canonical_iter_var.append(list(iter_vars).index(rep))

    # Diagonal: any tile iter-var that DIRECTLY drives >= 2 subset dims (``a[i, i]``, ``a[2i, i]``).
    diagonal = {v: tuple(dims) for v, dims in iter_var_in_dim.items() if len(dims) >= 2}
    # A coupled access like this is NOT per-dim contiguously widenable: widening each dim to
    # ``[beg : beg + W]`` reads a W×W block, not the W diagonal elements ``a[f(i+l), g(i+l)]``.
    # Route the coupled dims to GATHER so the emitter builds a per-lane index per dim (from the
    # subset-begin expression) and gathers / scatters the coupled position -- the same treatment as
    # a modular / non-affine single-dim index. Only DIRECT-index dims reach ``diagonal`` (a GATHER /
    # BROADCAST dim never appends to ``iter_var_in_dim``), so this only re-marks structured dims.
    for _coupled_dims in diagonal.values():
        for d in _coupled_dims:
            # Clear ALL per-dim fields (matching every other GATHER site) so a re-marked diagonal
            # dim carries no stale STRUCTURED/AFFINE ``dim_offset`` / ``replicate_factor`` that a
            # gather-emit consumer could later read for a GATHER dim.
            per_dim_kind[d] = PerDimKind.GATHER
            dim_strides[d] = None
            dim_iter_var[d] = None
            gather_index_per_dim[d] = None
            dim_offset[d] = None
            replicate_factor_per_dim[d] = None
            dim_to_canonical_iter_var[d] = None

    # Whole-subset kind: strongest per-dim kind. MODULAR / REPLICATE share the STRUCTURED bucket
    # (both perfectly regular; codegen picks the intrinsic from the per-dim records).
    kinds = set(per_dim_kind)
    if PerDimKind.GATHER in kinds or PerDimKind.MODULAR in kinds:
        # MODULAR routes to GATHER until the tile-aligned reduction lands (section 4.2 future work).
        kind = TileAccessKind.GATHER
    elif PerDimKind.AFFINE in kinds:
        kind = TileAccessKind.AFFINE
    elif kinds & {PerDimKind.LINEAR, PerDimKind.REPLICATE}:
        kind = TileAccessKind.STRUCTURED
    else:
        kind = TileAccessKind.BROADCAST

    # Transpose: STRUCTURED with iter-vars in non-canonical order (canonical: dim ``d`` carries
    # ``iter_vars[d]``).
    transpose: tuple[int, ...] | None = None
    if kind == TileAccessKind.STRUCTURED and len(per_dim_kind) == len(iter_vars):
        perm = tuple(dim_to_canonical_iter_var)  # type: ignore[arg-type]
        if all(p is not None for p in perm) and tuple(perm) != tuple(range(len(iter_vars))):
            transpose = perm  # type: ignore[assignment]

    return TileAccess(
        kind=kind,
        per_dim_kind=tuple(per_dim_kind),
        dim_strides=tuple(dim_strides),
        dim_iter_var=tuple(dim_iter_var),
        gather_index_per_dim=tuple(gather_index_per_dim),
        dim_offset=tuple(dim_offset),
        replicate_factor_per_dim=tuple(replicate_factor_per_dim),
        diagonal=diagonal,
        transpose=transpose,
    )


def _holds_one_value(desc: dt.Data) -> bool:
    """Whether ``desc`` holds exactly one element."""
    if isinstance(desc, dt.Scalar):
        return True
    if isinstance(desc, dt.Array):
        shape = tuple(desc.shape)
        if not shape:
            return False
        try:
            return all(bool(symbolic.simplify(s - 1) == 0) for s in shape)
        except Exception:  # noqa: BLE001 -- symbolic simplification may refuse
            return False
    return False


def pair_window(desc: dt.Data, window: Subset) -> bool:
    """Whether ``window`` takes the whole trailing size-2 dim of ``desc``."""
    ranges = as_range(window).ranges
    if not isinstance(desc, dt.Array) or len(ranges) < 2 or len(ranges) != len(desc.shape):
        return False
    begin, end, step = ranges[-1]
    return all(symbolic.equal(a, b) is True for a, b in ((desc.shape[-1], 2), (begin, 0), (end, 1), (step, 1)))


def indexes_connector(node: nodes.Node, conn: str | None) -> bool:
    """Whether ``node``, if a tasklet, subscripts its connector ``conn``."""
    if not isinstance(node, nodes.Tasklet):
        return True
    return node.language is dtypes.Language.Python and any(
        isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name) and n.value.id == conn
        for n in ast.walk(ast.parse(node.code.as_string))
    )


def pair_buffer(sdfg: SDFG, name: str) -> bool:
    """Whether transient ``name`` holds one float pair widened per lane to ``(widths, 2)``."""
    desc = sdfg.arrays[name]
    if not (isinstance(desc, dt.Array) and desc.transient and len(desc.shape) >= 1 and desc.shape[-1] == 2):
        return False
    if any(symbolic.equal(extent, 1) is not True for extent in desc.shape[:-1]):
        return False
    for state in sdfg.states():
        for edge in state.edges():
            ends = [n for n in (edge.src, edge.dst) if isinstance(n, nodes.AccessNode) and n.data == name]
            if not ends or edge.data.is_empty():
                continue
            # A copy that leaves this end implicit takes all of it
            subset = edge.data.subset if edge.data.data == name else edge.data.other_subset
            if subset is not None and tuple(subset.size()) != tuple(desc.shape):
                return False
            if not (indexes_connector(edge.src, edge.src_conn) and indexes_connector(edge.dst, edge.dst_conn)):
                return False
    return True


def data_is_lane_indexed(inner_sdfg: SDFG, name: str, iter_vars: Sequence[str]) -> bool:
    """True if some memlet indexes ``name`` by a tile iter-var."""
    desc = inner_sdfg.arrays.get(name)
    if desc is None:
        return False
    # A scalar-like buffer has no lane axis to carry: it holds ONE value, so whatever its memlets
    # say it is a per-lane buffer whose DESCRIPTOR must be swapped for a ``(W,)`` tile, never an
    # array already spanning the lane dimension. Answering True for one seeds it for in-place
    # widening instead: its memlets go to ``[0:W]`` while the descriptor stays ``(1,)``, which is
    # the "Memlet subset out-of-bounds" TSVC-2.5 ``scan_conditional`` hits on ``_then__scan_in_out``.
    # Two of the three callers ask only after their own widenable check; this keeps the answer
    # right for the one that does not, and for anyone who asks later.
    if _holds_one_value(desc):
        return False
    only = set(iter_vars)
    for state in inner_sdfg.states():
        for edge in state.edges():
            if edge.data is None or edge.data.subset is None:
                continue
            if edge.data.data == name:
                sub = edge.data.subset
            else:
                # An AN-to-AN copy holds one endpoint's region in ``subset`` and the other's in
                # ``other_subset``, and WHICH end ``subset`` names is the memlet's orientation, not
                # the endpoint being asked about. A copy built from the source names the SOURCE, so
                # matching on ``edge.data.data`` alone finds no access at all to a lane-indexed
                # transient that a source-oriented copy writes -- ``WidenAccesses`` then refuses it
                # as an unwidenable per-lane buffer (CloudSC's ``loop_body_zsolqa``, shape
                # ``(5, 5, klon)``, written by exactly such a copy). ``an_side_subset`` resolves the
                # orientation and returns this name's own side.
                sub = None
                for endpoint in (edge.src, edge.dst):
                    if isinstance(endpoint, nodes.AccessNode) and endpoint.data == name:
                        try:
                            sub = an_side_subset(edge, endpoint, inner_sdfg, state)
                        except Exception:  # noqa: BLE001 -- helper may refuse exotic edges
                            sub = None
                        break
                if sub is None:
                    continue
            if only & {str(s) for s in sub.free_symbols}:
                return True
    return False
