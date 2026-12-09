# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Recognize symmetric accesses in loop nests: lift a triangular matrix-symmetrization nest to a ``Symmetrize`` node,
and (``pairs=True``) fold a sum over index pairs ``(i, j)`` that reads a container through a table symmetric in its
last two axes onto ``j >= i``.

The pair fold reads the declared or checked ``SYMMETRIC_LAST_TWO_AXES`` fact of the table. It needs each pair sum as
its source nest, so the pipeline runs it at ingest and the lift after normalization.

Quantum ESPRESSO packs the augmentation charges ``Q_ij`` of a species by unordered pair: ``ijtoh(ih, jh, nt)`` and
``ijtoh(jh, ih, nt)`` name the same row of ``qgm`` (``upflib/init_us_1.f90``). With ``T`` symmetric,
``X[T[c, j, i], g]`` takes the same value at ``(i, j)`` and at ``(j, i)``, so the factor of the summand that does
not read ``X`` folds onto the triangle.

Bilinear form (``addusxx_g``), the pair nest inside a loop over ``g``::

    for g:                                  # host
        for i in range(n):
            a = 0
            for j in range(n):
                s = T[c, j, i]
                a = a + E                   # E = X(s, g) * y
            acc = acc + a * z

becomes, with ``W[i, j] = y z + y z|(i <-> j)`` for ``j > i`` and ``W[i, i] = y z|(j = i)``, built before the host::

    for i in range(n): for j in range(i, n): W[i, j] = ...
    for g:
        for i in range(n):
            for j in range(i, n):
                s = T[c, j, i]
                acc = acc + X(s, g) * W[i, j]

Contraction (``newdxx_g``), a loop over ``g`` between the pair loops::

    for i in range(n):                      # host
        for g:
            a = 0
            for j in range(n):
                s = T[c, j, i]
                a = a + E                   # E = X(s, g) * y, y free of g
            acc = acc + a * F               # F free of i and j

becomes, with ``M[i, j] = sum_g X(T[c, j, i], g) F`` built for ``j >= i`` before the host::

    for i in range(n):
        for j in range(n):
            acc = acc + y * M[min(i, j), max(i, j)]

Legality: ``T`` is not written and ``T[..., p, q] == T[..., q, p]`` holds, by a declared fact or by a run-time check
before the program (O(size of ``T``)) that versions the host; the two loop bounds are one value; every factor moved
out of a loop reads only containers that loop does not write, at indices free of the names it binds. The rewrite
reassociates the sums, so results agree with the original to rounding, not bitwise.
"""

import ast
import copy
from typing import Any, NamedTuple

import sympy

import dace
from dace import SDFG, InterstateEdge, Memlet, dtypes, subsets, symbolic
from dace.config import Config
from dace.libraries.standard.nodes import Symmetrize
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.narrowing import as_basic, as_expr
from dace.sdfg.state import (
    ConditionalBlock,
    ControlFlowBlock,
    ControlFlowRegion,
    LoopRegion,
    SDFGState,
    SymbolResolver,
)
from dace.sdfg.tasklet_utils import tasklet_assignment
from dace.sdfg.utils import data_in_edges
from dace.subsets import Subset
from dace.symbolic_facts import DataFactKind
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.analysis import array_facts, loop_analysis
from dace.transformation.passes.canonicalize.idiom_recognition.candidates import candidate_loops
from dace.transformation.passes.canonicalize.idiom_recognition.loop_to_transpose import match_copy_chain
from dace.transformation.passes.canonicalize.loop_iteration_value import perfect_nest, unit_stride
from dace.transformation.passes.loop_specialization import specialize_loop_under_condition
from dace.transformation.transformation import explicit_cf_compatible


def const_nonneg_int(value: object) -> int | None:
    """``value`` as a nonnegative Python ``int`` if constant, else ``None``."""
    try:
        s = symbolic.pystr_to_symbolic(str(value))
    except Exception:
        return None
    return int(as_expr(s)) if s.is_Integer and int(as_expr(s)) >= 0 else None


def _point_indices(subset: Subset | None, outer: str, inner: str) -> list[str] | None:
    """If ``subset`` is a 2-D single point over exactly ``{outer, inner}``,
    return the ordered list of which variable each axis is (``[outer, inner]``
    or ``[inner, outer]``); else ``None``."""
    if subset is None or len(subset) != 2:
        return None
    order = []
    for rb, re_, _ in subset.ndrange():
        if rb != re_:
            return None
        s = str(rb).strip()
        if s == outer:
            order.append(outer)
        elif s == inner:
            order.append(inner)
        else:
            return None
    return order if dict.fromkeys(order) == dict.fromkeys([outer, inner]) else None


@explicit_cf_compatible
class LoopToSymmetrize(ppl.Pass):
    """Lift a triangular in-place symmetrization loop nest to a ``Symmetrize`` node."""

    CATEGORY: str = "Canonicalization"

    def __init__(self, pairs: bool = False) -> None:
        super().__init__()
        self.pairs = pairs

    def modifies(self) -> ppl.Modifies:
        if self.pairs:
            return ppl.Modifies.Everything
        return ppl.Modifies.CFG | ppl.Modifies.Nodes | ppl.Modifies.Memlets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: dace.SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """Lift every matching symmetrization nest in ``sdfg`` and its nested SDFGs (``pairs``: fold pair sums)."""
        if self.pairs:
            return fold_pair_sums(sdfg, pipeline_results)
        count = 0
        for entry in candidate_loops(sdfg, pipeline_results):
            if isinstance(entry.loop, LoopRegion) and self._try_lift(entry.parent, entry.loop, entry.owner):
                count += 1
        return count or None

    def _try_lift(self, cfg: ControlFlowRegion, outer: LoopRegion, sdfg: dace.SDFG) -> bool:
        if not outer.loop_variable or not unit_stride(outer):
            return False
        nest = perfect_nest(outer)
        if nest is None or len(nest[0]) != 2:
            return False
        (_, inner), state = nest
        if not inner.loop_variable or not unit_stride(inner):
            return False
        outer_var, inner_var = outer.loop_variable, inner.loop_variable

        # Inner lower bound must be ``outer_var + const_offset`` (triangular).
        inner_init = loop_analysis.get_init_assignment(inner)
        if inner_init is None:
            return False
        try:
            offset = symbolic.simplify(
                as_expr(symbolic.pystr_to_symbolic(inner_init)) - as_expr(symbolic.pystr_to_symbolic(outer_var))
            )
        except Exception:
            return False
        col_offset = const_nonneg_int(offset)
        if col_offset is None:
            return False

        # Inner body: a single state doing an in-place transposed copy of ONE 2-D array
        extracted = self._extract_symmetric_copy(state, outer_var, inner_var)
        if extracted is None:
            return False
        array, read_order, write_order = extracted
        desc = sdfg.arrays.get(array)
        if desc is None or len(desc.shape) != 2:
            return False

        # source_upper: the READ (source, preserved) triangle is the upper one iff
        # the read subset is [outer, inner] (inner >= outer + offset >= outer).
        source_upper = read_order == [outer_var, inner_var]

        row_lo = str(loop_analysis.get_init_assignment(outer))
        row_hi = str(symbolic.simplify(as_expr(symbolic.pystr_to_symbolic(loop_analysis.get_loop_end(outer))) + 1))
        col_end = symbolic.simplify(as_expr(symbolic.pystr_to_symbolic(loop_analysis.get_loop_end(inner))) + 1)
        # A band: the node takes one column bound for every row
        if outer_var in {str(s) for s in as_basic(col_end).free_symbols}:
            return False
        col_hi = str(col_end)

        self._replace(cfg, outer, array, desc, row_lo, row_hi, col_offset, col_hi, source_upper)
        return True

    def _extract_symmetric_copy(
        self, state: SDFGState, outer_var: str, inner_var: str
    ) -> tuple[str, list[str], list[str]] | None:
        """Match an in-place transposed copy of one 2-D array in ``state``."""
        m = match_copy_chain(state)
        if m is None or m[0].data != m[1].data:
            return None
        array, read_subset, write_subset = m[0].data, m[2], m[3]
        read_order = _point_indices(read_subset, outer_var, inner_var)
        write_order = _point_indices(write_subset, outer_var, inner_var)
        if read_order is None or write_order is None or read_order != list(reversed(write_order)):
            return None
        return array, read_order, write_order

    def _replace(
        self,
        cfg: ControlFlowRegion,
        outer: LoopRegion,
        array: str,
        desc: dace.data.Data,
        row_lo: str,
        row_hi: str,
        col_offset: int,
        col_hi: str,
        source_upper: bool,
    ) -> None:
        """Replace the ``outer`` loop nest with a state holding a ``Symmetrize`` node."""
        was_start = cfg.start_block is outer
        in_edges = list(cfg.in_edges(outer))
        out_edges = list(cfg.out_edges(outer))

        sym_state = cfg.add_state(outer.label + "_symmetrize", is_start_block=was_start)
        node = Symmetrize(
            outer.label + "_sym",
            row_lo=row_lo,
            row_hi=row_hi,
            col_offset=col_offset,
            col_hi=col_hi,
            source_upper=source_upper,
        )
        sym_state.add_node(node)

        def _full() -> dace.Memlet:
            # Fresh subset object per edge -- DaCe forbids two memlets sharing one subset instance.
            return dace.Memlet(data=array, subset=dace.subsets.Range([(0, s - 1, 1) for s in desc.shape]))

        sym_state.add_edge(sym_state.add_read(array), None, node, "_in", _full())
        sym_state.add_edge(node, "_out", sym_state.add_write(array), None, _full())

        for e in in_edges:
            cfg.add_edge(e.src, sym_state, e.data)
        for e in out_edges:
            cfg.add_edge(sym_state, e.dst, e.data)
        cfg.remove_node(outer)


#: Casts a tasklet may apply to a factor without changing its value.
CASTS = frozenset({"complex128", "complex64", "float64", "float32"})


class StateValue(NamedTuple):
    """What a state writes: ``(container, subset text) -> value``, each value a sympy expression over leaf symbols, and
    the memlet each leaf reads."""

    writes: dict[str, tuple[str, sympy.Expr]]
    leaves: dict[sympy.Symbol, Memlet]


class Summand(NamedTuple):
    """One term of a pair sum: ``x`` (the factor reading through the table) times ``rest``, over ``leaves``."""

    x: sympy.Expr
    rest: sympy.Expr
    leaves: dict[sympy.Symbol, Memlet]


def expression(node: ast.expr, inputs: dict[str, sympy.Expr]) -> sympy.Expr | None:
    """``node`` (a tasklet right-hand side) as a sympy expression of ``inputs``; ``None`` for anything else than
    ``+``, ``-``, ``*``, unary ``-``, ``conj`` and value-preserving casts of constants and inputs."""
    if isinstance(node, ast.Name):
        return inputs.get(node.id)
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float, complex))
        and not isinstance(node.value, bool)
    ):
        value = complex(node.value)
        return sympy.nsimplify(value.real) + sympy.I * sympy.nsimplify(value.imag)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = expression(node.operand, inputs)
        return None if inner is None else -inner
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
        left, right = expression(node.left, inputs), expression(node.right, inputs)
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.Add):
            return left + right
        return left - right if isinstance(node.op, ast.Sub) else left * right
    if isinstance(node, ast.Call) and len(node.args) == 1 and not node.keywords:
        name = node.func.id if isinstance(node.func, ast.Name) else None
        if isinstance(node.func, ast.Attribute):
            name = node.func.attr
        inner = expression(node.args[0], inputs)
        if inner is None:
            return None
        if name == "conj":
            return sympy.conjugate(inner)
        if name in CASTS:
            return inner
    return None


def state_value(state: SDFGState, counter: list[int]) -> StateValue | None:
    """The values ``state`` writes, if it is a dataflow of single-output arithmetic tasklets and copies."""
    leaves: dict[sympy.Symbol, Memlet] = {}
    by_read: dict[str, sympy.Symbol] = {}
    values: dict[nodes.Node, sympy.Expr] = {}
    writes: dict[str, tuple[str, sympy.Expr]] = {}

    def edge_value(edge: Any) -> sympy.Expr | None:
        if edge.src in values:
            return values[edge.src]
        if not isinstance(edge.src, nodes.AccessNode) or edge.data.data != edge.src.data:
            return None
        key = f"{edge.data.data}[{edge.data.subset}]"
        if key not in by_read:
            symbol = sympy.Symbol(f"__leaf{counter[0]}", complex=True)
            counter[0] += 1
            by_read[key] = symbol
            leaves[symbol] = Memlet(data=edge.data.data, subset=copy.deepcopy(edge.data.subset))
        return by_read[key]

    for node in sdutil.dfs_topological_sort(state):
        incoming = data_in_edges(state, node)
        if isinstance(node, nodes.Tasklet):
            if node.language is not dtypes.Language.Python or len(node.out_connectors) != 1:
                return None
            assign = tasklet_assignment(node)
            if assign is None:
                return None
            body = [assign]
            target = assign.targets[0]
            if not isinstance(target, ast.Name) or target.id not in node.out_connectors:
                return None
            inputs = {}
            for edge in incoming:
                value = edge_value(edge)
                if value is None:
                    return None
                inputs[edge.dst_conn] = value
            value = expression(body[0].value, inputs)
            if value is None:
                return None
            values[node] = value
        elif isinstance(node, nodes.AccessNode):
            if not incoming:
                continue
            if len(incoming) != 1:
                return None
            edge = incoming[0]
            value = edge_value(edge)
            if value is None:
                return None
            target = edge.data.subset if edge.data.data == node.data else edge.data.other_subset
            if target is None:
                return None
            values[node] = value
            writes[node.data] = (str(target), value)
        else:
            return None
    return StateValue(writes, leaves)


def chain(region: ControlFlowRegion) -> list[tuple[ControlFlowBlock, dict[str, str]]] | None:
    """The blocks of ``region`` as one unconditional path from its start, each with the assignments of its out-edge;
    ``None`` if the region branches."""
    blocks = []
    block = region.start_block
    while block is not None:
        out = region.out_edges(block)
        if len(out) > 1 or (out and not out[0].data.is_unconditional()):
            return None
        blocks.append((block, dict(out[0].data.assignments) if out else {}))
        block = out[0].dst if out else None
    return blocks if len(blocks) == region.number_of_nodes() else None


def counted(loop: Any, start: Any = 0) -> Any:
    """The exclusive end of ``loop`` if it counts by one from ``start``, else ``None``."""
    if not isinstance(loop, LoopRegion) or not loop.loop_variable:
        return None
    first, last = loop_analysis.get_init_assignment(loop), loop_analysis.get_loop_end(loop)
    if first is None or last is None or loop_analysis.get_loop_stride(loop) != 1:
        return None
    if symbolic.simplify(first - symbolic.pystr_to_symbolic(str(start))) != 0:
        return None
    return symbolic.simplify(last + 1)


def table_read(text: str) -> tuple[str, list[str]] | None:
    """``(table, index texts)`` of an assignment right-hand side ``T[e0, ..., ek]``."""
    try:
        node = ast.parse(text.strip(), mode="eval").body
    except SyntaxError:
        return None
    if not isinstance(node, ast.Subscript) or not isinstance(node.value, ast.Name):
        return None
    items = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
    return node.value.id, [ast.unparse(item) for item in items]


def names_of(expr: Any) -> set[str]:
    return {str(s) for s in symbolic.pystr_to_symbolic(str(expr)).free_symbols}


def subset_names(memlet: Memlet) -> set[str]:
    return {str(s) for s in memlet.subset.free_symbols}


def bound_inside(region: ControlFlowRegion) -> set[str]:
    """The names ``region`` binds: its loop variable and those of nested loops, and every interstate assignment."""
    names = set(array_facts.assigned_in(region))
    for block in [region, *region.all_control_flow_regions()]:
        if isinstance(block, LoopRegion) and block.loop_variable:
            names.add(block.loop_variable)
    return names


def assignment_of(host: ControlFlowRegion, name: str) -> str | None:
    """The right-hand side of the one interstate assignment of ``name`` in the outermost loop around ``host`` (a
    versioned arm's copy is another loop)."""
    scope = outermost_loop(host)
    regions = [scope, *scope.all_control_flow_regions()] if isinstance(scope, ControlFlowRegion) else []
    found = [e.data.assignments[name] for r in regions for e in r.edges() if name in e.data.assignments]
    return found[0] if len(found) == 1 else None


def read_only(sdfg: SDFG, text: str) -> bool:
    """Whether every container the expression ``text`` reads is one ``sdfg`` takes and never writes."""
    try:
        tree = ast.parse(text.strip(), mode="eval")
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        name = node.value.id if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) else None
        if name is None and isinstance(node, ast.Name) and node.id in sdfg.arrays:
            name = node.id
        if name is not None:
            desc = sdfg.arrays.get(name)
            if desc is None or desc.transient or array_facts.writes(sdfg, name):
                return False
    return True


def same_value(sdfg: SDFG, first: Any, second: Any, host: ControlFlowRegion) -> bool:
    """Whether the loop ends ``first`` and ``second`` are one value: equal, or two names each assigned once from one
    expression that reads only unwritten containers and names ``host`` does not bind."""
    if symbolic.simplify(first - second) == 0:
        return True
    texts = []
    for end in (first, second):
        if not isinstance(end, sympy.Symbol):
            return False
        found = assignment_of(host, str(end))
        if found is None:
            return False
        texts.append(found.strip())
    return texts[0] == texts[1] and read_only(sdfg, texts[0]) and not names_of_text(texts[0]) & bound_inside(host)


def names_of_text(text: str) -> set[str]:
    """The names an interstate right-hand side reads, containers included."""
    return {node.id for node in ast.walk(ast.parse(text.strip(), mode="eval")) if isinstance(node, ast.Name)}


def end_outside(sdfg: SDFG, end: Any, host: ControlFlowRegion) -> tuple[Any, dict[str, str]] | None:
    """The loop end ``end`` as a value before ``host``: itself when ``host`` binds none of its names, else the one
    expression it is assigned from inside ``host``, to assign again before it."""
    if not names_of(end) & bound_inside(host):
        return end, {}
    if not isinstance(end, sympy.Symbol):
        return None
    found = assignment_of(host, str(end))
    if found is None or not read_only(sdfg, found) or names_of_text(found) & bound_inside(host):
        return None
    name = sdfg.find_new_symbol(f"__fold_{end}")
    return symbolic.symbol(name), {name: found}


def summand(state: SDFGState, value: StateValue | None, accumulator: str, invariant: set[str]) -> sympy.Expr | None:
    """``E`` of ``state`` (whose ``value`` is given) computing ``accumulator = accumulator + E``, at an element free
    of ``invariant``, and otherwise writing only transients no other state accesses."""
    if value is None or accumulator not in value.writes:
        return None
    reads = [s for s, m in value.leaves.items() if m.data == accumulator]
    if len(reads) != 1 or str(value.leaves[reads[0]].subset) != value.writes[accumulator][0]:
        return None
    if subset_names(value.leaves[reads[0]]) & invariant:
        return None
    term = sympy.expand(value.writes[accumulator][1] - reads[0])
    if reads[0] in term.free_symbols or not only_local(state, value, accumulator):
        return None
    return term


def only_local(state: SDFGState, value: StateValue, keep: str) -> bool:
    """Whether every container ``state`` writes other than ``keep`` is a transient no other state accesses."""
    sdfg = state.sdfg
    for name in value.writes:
        if name == keep:
            continue
        if not sdfg.arrays[name].transient:
            return False
        if any(other is not state and any(n.data == name for n in other.data_nodes()) for other in sdfg.states()):
            return False
    return True


def split(term: sympy.Expr, leaves: dict[sympy.Symbol, Memlet], index: str) -> Summand | None:
    """``term`` as ``x * rest``: ``x`` the one leaf reading at an index that names ``index`` (or its conjugate),
    ``rest`` the factors reading elsewhere."""
    if not isinstance(term, (sympy.Mul, sympy.Symbol, sympy.conjugate)):
        return None
    x, rest = [], []
    for factor in sympy.Mul.make_args(term):
        named = [s for s in factor.free_symbols if index in subset_names(leaves[s])]
        (x if named else rest).append(factor)
    if len(x) != 1:
        return None
    inner = x[0].args[0] if isinstance(x[0], sympy.conjugate) else x[0]
    if not isinstance(inner, sympy.Symbol):
        return None
    return Summand(x[0], sympy.Mul(*rest), leaves)


def reads_outside(
    term: sympy.Expr, leaves: dict[sympy.Symbol, Memlet], host: ControlFlowRegion, keep: set[str]
) -> bool:
    """Whether every leaf of ``term`` reads a container ``host`` does not write, at an index naming only ``keep`` of
    the names ``host`` binds."""
    bound = bound_inside(host) - keep
    return not any(
        subset_names(leaves[s]) & bound or array_facts.writes(host, leaves[s].data) for s in term.free_symbols
    )


def code_of(expr: sympy.Expr, names: dict[sympy.Symbol, str]) -> str:
    """Tasklet code for ``expr`` (sums, products, conjugates and numbers of leaves)."""
    if isinstance(expr, sympy.Symbol):
        return names[expr]
    if isinstance(expr, sympy.conjugate):
        return f"conj({code_of(expr.args[0], names)})"
    if isinstance(expr, sympy.Add):
        return "(" + " + ".join(code_of(a, names) for a in expr.args) + ")"
    if isinstance(expr, sympy.Mul):
        return "(" + " * ".join(code_of(a, names) for a in expr.args) + ")"
    value = complex(expr)
    return repr(value.real) if value.imag == 0 else repr(value)


def emit(state: SDFGState, expr: sympy.Expr, leaves: dict[sympy.Symbol, Memlet], out: Memlet, label: str) -> None:
    """One tasklet in ``state`` computing ``expr`` from ``leaves`` into ``out``."""
    symbols = sorted(expr.free_symbols, key=str)
    names = {s: f"__in{k}" for k, s in enumerate(symbols)}
    tasklet = state.add_tasklet(
        label, dict.fromkeys(names.values()), {"__out": None}, f"__out = {code_of(expr, names)}"
    )
    for symbol in symbols:
        memlet = leaves[symbol]
        state.add_edge(state.add_read(memlet.data), None, tasklet, names[symbol], copy.deepcopy(memlet))
    state.add_edge(tasklet, "__out", state.add_write(out.data), None, out)


def renamed(leaves: dict[sympy.Symbol, Memlet], mapping: dict[str, str]) -> dict[sympy.Symbol, Memlet]:
    """``leaves`` with their indices renamed by ``mapping``, simultaneously."""
    result = {}
    for symbol, memlet in leaves.items():
        moved = copy.deepcopy(memlet)
        moved.subset.replace({symbolic.symbol(k): symbolic.symbol(f"__tmp_{k}") for k in mapping})
        moved.subset.replace({symbolic.symbol(f"__tmp_{k}"): symbolic.symbol(v) for k, v in mapping.items()})
        result[symbol] = moved
    return result


def loop(label: str, var: str, start: Any, end: Any, sdfg: SDFG) -> LoopRegion:
    return LoopRegion(label, f"{var} < {end}", var, f"{var} = {start}", f"{var} = {var} + 1", sdfg=sdfg)


def pair_loops(outer: LoopRegion, inner: LoopRegion) -> tuple[str, str, str] | None:
    """``(table, s, rhs)`` when ``inner`` (inside ``outer``) is an empty state assigning ``s = T[c, j, i]`` (or
    ``T[c, i, j]``) followed by one state, ``T`` a container the SDFG takes and never writes."""
    blocks = chain(inner)
    if blocks is None or len(blocks) != 2 or not all(isinstance(entry[0], SDFGState) for entry in blocks):
        return None
    head, assigned = blocks[0]
    if head.number_of_nodes() or len(assigned) != 1:
        return None
    name, rhs = next(iter(assigned.items()))
    read = table_read(rhs)
    sdfg = inner.sdfg
    if read is None or read[0] not in sdfg.arrays:
        return None
    table, index = read
    i, j = outer.loop_variable, inner.loop_variable
    if len(index) < 2 or {index[-1].strip(), index[-2].strip()} != {i, j}:
        return None
    if any({i, j} & names_of_text(e) for e in index[:-2]):
        return None
    if sdfg.arrays[table].transient or array_facts.writes(sdfg, table):
        return None
    return table, name, rhs


class Fold(NamedTuple):
    """A pair nest to fold: ``host`` is the loop the rewritten code hoists out of (and the run-time check versions),
    ``outer`` the loop over ``i``, ``middle`` the loop over ``g`` of a contraction (else ``None``)."""

    host: LoopRegion
    outer: LoopRegion
    middle: LoopRegion | None
    inner: LoopRegion
    table: str
    s: str
    rhs: str
    term: Summand
    scalar: str
    acc: str


def match(outer: LoopRegion) -> Fold | None:
    """The fold whose loop over ``i`` is ``outer``, of either kind."""
    blocks = chain(outer)
    if blocks is None or not outer.loop_variable:
        return None
    kinds = [entry[0] for entry in blocks]
    loops = [b for b in kinds if isinstance(b, LoopRegion)]
    if len(loops) != 1 or not all(isinstance(b, (SDFGState, LoopRegion)) for b in kinds):
        return None
    if len(blocks) == 3 and blocks[1][0] is loops[0] and isinstance(outer.parent_graph, LoopRegion):
        found = match_bilinear(outer, loops[0])
        if found is not None:
            return found
    return match_contraction(outer, loops[0])


def nest(region: LoopRegion) -> tuple[SDFGState, LoopRegion, SDFGState] | None:
    """``(init, loop, post)`` of a region that is exactly those three blocks."""
    blocks = chain(region)
    if blocks is None or len(blocks) != 3:
        return None
    init, inner, post = (entry[0] for entry in blocks)
    if not (isinstance(init, SDFGState) and isinstance(inner, LoopRegion) and isinstance(post, SDFGState)):
        return None
    return init, inner, post


def match_bilinear(outer: LoopRegion, inner: LoopRegion) -> Fold | None:
    host = outer.parent_graph
    init, post = (nest(outer) or (None, None, None))[::2]
    ends = counted(outer), counted(inner)
    if init is None or not host.loop_variable or ends[0] is None or ends[1] is None:
        return None
    if not same_value(outer.sdfg, ends[0], ends[1], host) or end_outside(outer.sdfg, ends[0], host) is None:
        return None
    pair = pair_loops(outer, inner)
    if pair is None:
        return None
    i, j = outer.loop_variable, inner.loop_variable
    found = scalar_sum(init, chain(inner)[1][0], post, {i, j})
    if found is None:
        return None
    term, scalar, leaves, acc = found
    parts = split(term, leaves, pair[1])
    if parts is None or not reads_outside(parts.rest, leaves, host, {i, j}):
        return None
    return Fold(host, outer, None, inner, pair[0], pair[1], pair[2], parts, scalar, acc)


def match_contraction(outer: LoopRegion, middle: LoopRegion) -> Fold | None:
    found_nest = nest(middle)
    if found_nest is None:
        return None
    init, inner, post = found_nest
    start = loop_analysis.get_init_assignment(middle)
    ends = counted(outer), counted(inner)
    if start is None or counted(middle, start) is None or ends[0] is None or ends[1] is None:
        return None
    if not same_value(outer.sdfg, ends[0], ends[1], outer) or end_outside(outer.sdfg, ends[0], outer) is None:
        return None
    pair = pair_loops(outer, inner)
    if pair is None:
        return None
    i, j, g = outer.loop_variable, inner.loop_variable, middle.loop_variable
    bound = bound_inside(outer)
    if (names_of(start) | names_of(counted(middle, start))) & bound or names_of_text(pair[2]) & (bound - {i, j}):
        return None
    found = scalar_sum(init, chain(inner)[1][0], post, {g, j})
    if found is None:
        return None
    term, scalar, leaves, acc = found
    parts = split(term, leaves, pair[1])
    if parts is None:
        return None
    # Factors reading at ``g`` move out with ``x`` into the matrix; the others stay, and must not read at ``g``
    stay, move = [], [parts.x]
    for factor in sympy.Mul.make_args(parts.rest):
        names = set().union(*(subset_names(leaves[s]) for s in factor.free_symbols))
        (move if g in names else stay).append(factor)
    moved = sympy.Mul(*move)
    if not reads_outside(moved, leaves, outer, {g, pair[1]}):
        return None
    if any({i, j} & subset_names(leaves[s]) for s in moved.free_symbols):
        return None
    return Fold(
        outer, outer, middle, inner, pair[0], pair[1], pair[2], Summand(moved, sympy.Mul(*stay), leaves), scalar, acc
    )


def scalar_sum(
    init: SDFGState, update: SDFGState, post: SDFGState, invariant: set[str]
) -> tuple[sympy.Expr, str, dict[sympy.Symbol, Memlet], str] | None:
    """For ``a = 0`` (``init``), ``a = a + E`` (``update``), ``acc = acc + a * F`` (``post``, ``acc`` at an element free
    of ``invariant``): ``E * F`` over the leaves of both, the scalar ``a``, and ``acc``."""
    counter = [0]
    first = state_value(init, counter)
    if first is None or len(first.writes) != 1:
        return None
    scalar = next(iter(first.writes))
    if first.writes[scalar][1] != 0 or not init.sdfg.arrays[scalar].transient:
        return None
    inner = state_value(update, counter)
    term = summand(update, inner, scalar, invariant)
    outer = state_value(post, counter)
    if term is None or outer is None or scalar in outer.writes:
        return None
    reads = [s for s, m in outer.leaves.items() if m.data == scalar]
    targets = [n for n in outer.writes if not only_temporary(post, n)]
    if len(reads) != 1 or len(targets) != 1:
        return None
    acc = targets[0]
    total = summand(post, outer, acc, invariant)
    if total is None:
        return None
    factor, rest = total.as_independent(reads[0], as_Add=False)
    if rest != reads[0]:
        return None
    # ``a`` lives in these three states only
    users = [s for s in init.sdfg.states() if any(n.data == scalar for n in s.data_nodes())]
    if set(users) != {init, update, post}:
        return None
    return sympy.expand(term * factor), scalar, {**inner.leaves, **outer.leaves}, acc


def only_temporary(state: SDFGState, name: str) -> bool:
    """Whether ``name`` is a transient only ``state`` accesses."""
    sdfg = state.sdfg
    return sdfg.arrays[name].transient and all(
        other is state or all(n.data != name for n in other.data_nodes()) for other in sdfg.states()
    )


def symmetric_note(table: str, provenance: str) -> str:
    return (
        f"algebraic premise: {table} symmetric in its last two axes ({provenance}); "
        "the pair sum over (i, j) runs over j >= i"
    )


def add_matrix(sdfg: SDFG, fold: Fold, label: str) -> str:
    shape = sdfg.arrays[fold.table].shape[-2:]
    return sdfg.add_array(label, shape, sdfg.arrays[fold.scalar].dtype, transient=True, find_new_name=True)[0]


def hoisted_rows(fold: Fold, label: str, provenance: str) -> tuple[LoopRegion, Any]:
    """An empty loop over the rows of the folded matrix, run before the host; returns it and the pair count."""
    sdfg, region = fold.host.sdfg, fold.host.parent_graph
    end, assignments = end_outside(sdfg, counted(fold.outer), fold.host)
    for name in assignments:
        sdfg.add_symbol(name, dtypes.int64)
    head = region.add_state_before(fold.host, f"{label}_init", is_start_block=region.start_block is fold.host)
    for edge in region.out_edges(head):
        region.remove_edge(edge)
    rows = loop(label, f"__fold_i_{label}", 0, end, sdfg)
    rows.specialization_hint = symmetric_note(fold.table, provenance)
    region.add_node(rows)
    region.add_edge(head, rows, InterstateEdge(assignments=assignments))
    region.add_edge(rows, fold.host, InterstateEdge())
    return rows, end


def contains(ancestor: ControlFlowBlock, block: ControlFlowBlock) -> bool:
    """Whether ``block`` is ``ancestor`` or lies inside it (in the same SDFG)."""
    while block is not None:
        if block is ancestor:
            return True
        block = block.parent_graph
    return False


def emptied(region: ControlFlowRegion, block: ControlFlowBlock) -> SDFGState:
    """Put an empty state in the place of ``block``, keeping its edges."""
    state = region.add_state(f"{block.label}_hoisted_away", is_start_block=region.start_block is block)
    for edge in region.in_edges(block):
        region.add_edge(edge.src, state, copy.deepcopy(edge.data))
    for edge in region.out_edges(block):
        region.add_edge(state, edge.dst, copy.deepcopy(edge.data))
    region.remove_node(block)
    return state


def strip(region: ControlFlowRegion, keep: ControlFlowBlock, removed: set[str]) -> None:
    """Keep of ``region`` only the control flow down to ``keep`` and ``keep`` itself: every other state loses its
    dataflow, every other block becomes an empty state; ``removed`` collects the names assigned in what is dropped."""
    for block in list(region.nodes()):
        if block is keep:
            continue
        if isinstance(block, SDFGState):
            block.remove_nodes_from(list(block.nodes()))
        elif not contains(block, keep):
            removed.update(array_facts.assigned_in(block))
            emptied(region, block)
        elif isinstance(block, ConditionalBlock):
            for branch in [entry[1] for entry in block.branches]:
                if contains(branch, keep):
                    strip(branch, keep, removed)
                else:
                    removed.update(array_facts.assigned_in(branch))
                    for inner in list(branch.nodes()):
                        if inner is not branch.start_block:
                            branch.remove_node(inner)
                    if not isinstance(branch.start_block, SDFGState):
                        emptied(branch, branch.start_block)
                    branch.start_block.remove_nodes_from(list(branch.start_block.nodes()))
        else:
            strip(block, keep, removed)


def header_texts(block: ControlFlowBlock) -> list[str]:
    """The conditions, loop headers and interstate assignments inside ``block`` (``block``'s own header included)."""
    texts = []
    for region in [block, *block.all_control_flow_regions()] if isinstance(block, ControlFlowRegion) else []:
        if isinstance(region, LoopRegion):
            starts = (loop_analysis.get_init_assignment(region), loop_analysis.get_update_assignment(region))
            texts += [region.loop_condition.as_string, *(str(s) for s in starts if s is not None)]
        if isinstance(region, ConditionalBlock):
            texts += [entry[0].as_string for entry in region.branches if entry[0] is not None]
        for edge in region.edges():
            texts += [*edge.data.assignments.values(), edge.data.condition.as_string]
    return texts


def fission_prologue(rows: LoopRegion, host: LoopRegion) -> list[str]:
    """Move ``rows`` (computing a matrix before ``host``) out of every loop around ``host`` its values do not depend on
    through data: the loops are cloned with only their control flow and ``rows``, and the matrix gains one leading
    axis per cloned loop. Returns those loop variables (outermost first), empty when nothing moved."""
    sdfg = rows.sdfg
    matrix = next(
        e.data.data
        for s in array_facts.states_of(rows)
        for e in s.edges()
        if e.data.data and sdfg.arrays[e.data.data].transient
    )
    loops, block = [], rows.parent_graph
    while block is not None and not isinstance(block, SDFG):
        if isinstance(block, LoopRegion):
            loops.append(block)
        block = block.parent_graph
    usable = []
    for candidate in loops:
        if counted(candidate) is None or names_of(counted(candidate)) & bound_inside(candidate):
            break
        reads = {e.data.data for s in array_facts.states_of(rows) for e in s.edges() if e.data.data != matrix}
        if any(array_facts.writes(candidate, name) for name in reads):
            break
        if not all(read_only(sdfg, text) for text in header_texts(candidate) if text and text != "1"):
            break
        usable.append(candidate)
    if not usable:
        return []
    top = usable[-1]
    marker = rows.label
    clone = copy.deepcopy(top)
    found = [b for b in clone.all_control_flow_blocks() if isinstance(b, LoopRegion) and b.label == marker]
    if len(found) != 1:
        return []
    removed: set[str] = set()
    strip(clone, found[0], removed)
    if removed & set().union(*(names_of_text(text) for text in header_texts(clone) if text)):
        return []
    variables = [loop_var.loop_variable for loop_var in reversed(usable)]
    desc = sdfg.arrays[matrix]
    desc.set_shape([counted(loop_var) for loop_var in reversed(usable)] + list(desc.shape))
    for state in array_facts.states_of(found[0]):
        for edge in state.edges():
            if edge.data.data == matrix:
                edge.data.subset = subsets.Range(
                    [(symbolic.pystr_to_symbolic(v), symbolic.pystr_to_symbolic(v), 1) for v in variables]
                    + list(edge.data.subset.ndrange())
                )
    region = top.parent_graph
    region.add_node(clone, is_start_block=region.start_block is top, ensure_unique_name=True)
    for edge in list(region.in_edges(top)):
        region.add_edge(edge.src, clone, copy.deepcopy(edge.data))
        region.remove_edge(edge)
    region.add_edge(clone, top, InterstateEdge())
    # The original no longer computes the matrix
    parent = rows.parent_graph
    for edge in parent.in_edges(rows):
        for out in parent.out_edges(rows):
            parent.add_edge(edge.src, out.dst, copy.deepcopy(edge.data))
    parent.remove_node(rows)
    return variables


def rewrite_bilinear(fold: Fold, provenance: str) -> None:
    """``W`` on the triangle before the host; the nest runs ``j`` from ``i`` and adds ``x * W[i, j]``."""
    sdfg, leaves, rest = fold.outer.sdfg, fold.term.leaves, fold.term.rest
    i, j = fold.outer.loop_variable, fold.inner.loop_variable
    weights = add_matrix(sdfg, fold, f"__fold_w_{fold.table}")
    rows, end = hoisted_rows(fold, f"fold_{weights}", provenance)
    fi, fj = rows.loop_variable, f"__fold_j_{weights}"
    diagonal = rows.add_state("fold_w_diagonal", is_start_block=True)
    emit(diagonal, rest, renamed(leaves, {i: fi, j: fi}), Memlet(f"{weights}[{fi}, {fi}]"), "fold_w_diagonal")
    cols = loop(f"fold_{weights}_cols", fj, f"{fi} + 1", end, sdfg)
    rows.add_node(cols)
    rows.add_edge(diagonal, cols, InterstateEdge())
    pair = cols.add_state("fold_w_pair", is_start_block=True)
    flip = {s: sympy.Symbol(f"{s}_swap", complex=True) for s in rest.free_symbols}
    straight, swapped = renamed(leaves, {i: fi, j: fj}), renamed(leaves, {i: fj, j: fi})
    both = {**straight, **{flip[s]: swapped[s] for s in flip}}
    emit(pair, rest + rest.xreplace(flip), both, Memlet(f"{weights}[{fi}, {fj}]"), "fold_w_pair")
    expanded = fission_prologue(rows, fold.host)

    init, post = [entry[0] for entry in chain(fold.outer)][::2]
    update = chain(fold.inner)[1][0]
    fold.inner.init_statement = CodeBlock(f"{j} = {i}")
    for state in (init, post, update):
        state.remove_nodes_from(list(state.nodes()))
    acc = next(s for s, m in leaves.items() if m.data == fold.acc)
    weight = sympy.Symbol("__fold_weight", complex=True)
    emit(
        update,
        acc + fold.term.x * weight,
        {**leaves, weight: Memlet(f"{weights}[{', '.join([*expanded, i, j])}]")},
        copy.deepcopy(leaves[acc]),
        "fold_update",
    )
    fold.outer.specialization_hint = symmetric_note(fold.table, provenance)


def rewrite_contraction(fold: Fold, provenance: str) -> None:
    """``M = M^T`` summed over ``g`` on the triangle before the host; the loop over ``g`` becomes one over ``j``
    adding ``y * M[i, j]``."""
    sdfg, leaves, middle = fold.outer.sdfg, fold.term.leaves, fold.middle
    i, j, g = fold.outer.loop_variable, fold.inner.loop_variable, middle.loop_variable
    matrix = add_matrix(sdfg, fold, f"__fold_m_{fold.table}")
    partial = sdfg.add_scalar(f"{matrix}_sum", sdfg.arrays[fold.scalar].dtype, transient=True, find_new_name=True)[0]
    rows, end = hoisted_rows(fold, f"fold_{matrix}", provenance)
    fi, fj, fg = rows.loop_variable, f"__fold_j_{matrix}", f"__fold_g_{matrix}"
    s_new = sdfg.find_new_symbol(f"__fold_{fold.s}")
    sdfg.add_symbol(s_new, sdfg.symbols.get(fold.s, dtypes.int64))
    # A rectangle masked to j >= i: the pairs stay one rectangular parallel space (a triangle collapses no further
    # than its rows, 19 in QE)
    cols = loop(f"fold_{matrix}_cols", fj, 0, end, sdfg)
    rows.add_node(cols, is_start_block=True)
    upper = ControlFlowRegion(f"fold_{matrix}_upper", sdfg=sdfg)
    mask = ConditionalBlock(f"fold_{matrix}_mask", sdfg=sdfg)
    mask.add_branch(CodeBlock(f"{fj} >= {fi}"), upper)
    cols.add_node(mask, is_start_block=True)
    zero = upper.add_state("fold_m_zero", is_start_block=True)
    clear = zero.add_tasklet("fold_m_zero", {}, {"__out": None}, "__out = 0")
    zero.add_edge(clear, "__out", zero.add_write(partial), None, Memlet(f"{partial}[0]"))
    start = loop_analysis.get_init_assignment(middle)
    sums = loop(f"fold_{matrix}_sum", fg, start, counted(middle, start), sdfg)
    upper.add_node(sums)
    tree = ast.parse(fold.rhs.strip(), mode="eval")
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in (i, j):
            node.id = fi if node.id == i else fj
    upper.add_edge(zero, sums, InterstateEdge(assignments={s_new: ast.unparse(tree)}))
    total = sympy.Symbol("__fold_total", complex=True)
    step = sums.add_state("fold_m_step", is_start_block=True)
    moved = {**renamed(leaves, {g: fg, fold.s: s_new}), total: Memlet(f"{partial}[0]")}
    emit(step, total + fold.term.x, moved, Memlet(f"{partial}[0]"), "fold_m_step")
    store = upper.add_state("fold_m_store")
    upper.add_edge(sums, store, InterstateEdge())
    store.add_edge(
        store.add_read(partial),
        None,
        store.add_write(matrix),
        None,
        Memlet(data=partial, subset="0", other_subset=f"{fi}, {fj}"),
    )

    acc = next(s for s, m in leaves.items() if m.data == fold.acc)
    fk = f"__fold_k_{matrix}"
    apply_loop = loop(f"fold_{matrix}_apply", fk, 0, counted(fold.outer), sdfg)
    apply_loop.specialization_hint = symmetric_note(fold.table, provenance)
    apply_state = apply_loop.add_state("fold_apply", is_start_block=True)
    entry = sympy.Symbol("__fold_entry", complex=True)
    kept = {**renamed(leaves, {j: fk}), acc: leaves[acc], entry: Memlet(f"{matrix}[Min({i}, {fk}), Max({i}, {fk})]")}
    emit(apply_state, acc + fold.term.rest * entry, kept, copy.deepcopy(leaves[acc]), "fold_apply")
    outer = fold.outer
    in_edges, out_edges = list(outer.in_edges(middle)), list(outer.out_edges(middle))
    outer.add_node(apply_loop, is_start_block=outer.start_block is middle)
    for edge in in_edges:
        outer.add_edge(edge.src, apply_loop, copy.deepcopy(edge.data))
    for edge in out_edges:
        outer.add_edge(apply_loop, edge.dst, copy.deepcopy(edge.data))
    outer.remove_node(middle)


def rewrite(fold: Fold, provenance: str) -> None:
    """Apply ``fold``, recording its premise and provenance on the loops it builds."""
    if fold.middle is None:
        rewrite_bilinear(fold, provenance)
    else:
        rewrite_contraction(fold, provenance)
    sdfg = fold.outer.sdfg
    if all(n.data != fold.scalar for s in sdfg.states() for n in s.data_nodes()):
        sdfg.remove_data(fold.scalar, validate=False)


def add_symmetry_check(sdfg: SDFG, table: str) -> str:
    """Count once, at ``sdfg``'s entry, the entries of ``table`` that differ from their mirror across its last two
    axes (one parallel pass, O(size of ``table``)). Returns the condition under which the table is symmetric; a second
    call for ``table`` returns the same condition."""
    count = f"__symmetric_bad_{table}"
    condition = f"{count} == 0"
    if count in sdfg.symbols:
        return condition
    sdfg.add_symbol(count, dtypes.int64)
    total = sdfg.add_array(f"{count}_total", [1], dtypes.int64, transient=True, find_new_name=True)[0]
    first = sdfg.start_block
    scan = sdfg.add_state_before(first, f"{count}_check", is_start_block=True, assignments={count: f"{total}[0]"})
    zero = sdfg.add_state_before(scan, f"{count}_zero", is_start_block=True)
    init = zero.add_tasklet(f"{count}_zero", {}, {"__out": None}, "__out = 0")
    zero.add_edge(init, "__out", zero.add_write(total), None, Memlet(f"{total}[0]"))
    shape = sdfg.arrays[table].shape
    params = [f"{count}_d{k}" for k in range(len(shape))]
    entry, exit_ = scan.add_map(f"{count}_scan", {p: f"0:{n}" for p, n in zip(params, shape)})
    entry.specialization_hint = (
        f"runtime check: one pass over {table} counts the entries that differ from their mirror across the last two "
        f"axes into {count}; the folded pair sums run only when it is 0"
    )
    step = scan.add_tasklet(
        f"{count}_step", {"__a": None, "__b": None}, {"__out": None}, "__out = 1 if __a != __b else 0"
    )
    source = scan.add_read(table)
    mirror = [*params[:-2], params[-1], params[-2]]
    scan.add_memlet_path(source, entry, step, dst_conn="__a", memlet=Memlet(f"{table}[{', '.join(params)}]"))
    scan.add_memlet_path(source, entry, step, dst_conn="__b", memlet=Memlet(f"{table}[{', '.join(mirror)}]"))
    scan.add_memlet_path(
        step, exit_, scan.add_write(total), src_conn="__out", memlet=Memlet(f"{total}[0]", wcr="lambda a, b: a + b")
    )
    return condition


def in_clone(clone: LoopRegion, label: str) -> Fold | None:
    """The fold of a versioned clone, at the loop over ``i`` labelled ``label``."""
    return next(
        (
            fold
            for block in [clone, *clone.all_control_flow_regions()]
            if isinstance(block, LoopRegion) and block.label == label
            for fold in [match(block)]
            if fold is not None
        ),
        None,
    )


def attached(block: ControlFlowBlock) -> bool:
    """Whether ``block`` is still in its SDFG: every region on the way up holds the block below it."""
    while not isinstance(block, SDFG):
        parent = block.parent_graph
        if parent is None:
            return False
        held = [entry[1] for entry in parent.branches] if isinstance(parent, ConditionalBlock) else parent.nodes()
        if not any(b is block for b in held):
            return False
        block = parent
    return True


def outermost_loop(block: ControlFlowBlock) -> LoopRegion:
    """The outermost loop of ``block``'s SDFG around ``block`` (``block`` itself if none)."""
    found, region = block, block.parent_graph
    while region is not None and not isinstance(region, SDFG):
        if isinstance(region, LoopRegion):
            found = region
        region = region.parent_graph
    return found


def fold_pair_sums(sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
    """Fold pair sums read through symmetric tables onto ``j >= i`` (module docstring).

    :returns: How many pair nests were folded, or ``None``.
    """
    guards = Config.get_bool("optimizer", "canonicalization", "guards")
    found = [
        fold
        for entry in candidate_loops(sdfg, pipeline_results)
        if isinstance(entry.loop, LoopRegion)
        for fold in [match(entry.loop)]
        if fold is not None
    ]
    folded = 0
    for fold in found:
        host = fold.host
        if not attached(host):
            continue
        facts = SymbolResolver().data_facts_at(host, fold.table)
        if any(f.kind is DataFactKind.SYMMETRIC_LAST_TWO_AXES for f in facts):
            rewrite(fold, "declared")
        elif guards:

            def fold_clone(
                par: LoopRegion, region: ControlFlowRegion, top: SDFG, label: str = fold.outer.label
            ) -> None:
                del region, top
                again = in_clone(par, label)
                if again is not None:
                    rewrite(again, "guarded")

            # The check runs once at entry, so the version is of the whole loop nest: each arm stays one nest
            condition = add_symmetry_check(host.sdfg, fold.table)
            specialize_loop_under_condition(outermost_loop(host), condition, fold_clone, pin=False)
        else:
            continue
        folded += 1
    return folded or None


__all__ = ["LoopToSymmetrize"]
