# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Replace a map axis whose body runs only where the axis equals a loaded value by that value.

QE ``addusxx_g`` walks every species ``nt`` for every atom ``na`` and keeps the one the atom has::

    for nt, na, ig in map(0:ntyp, 0:nat, 0:ngms):
        if tvanp[nt] and ityp[na] == nt:
            body(nt, na, ig)

Of the ``ntyp`` iterations over ``nt`` at most one does any work. The axis is a lookup: ``nt = ityp[na]``. The map
keeps the other axes, and its body binds the axis to the loaded value before it runs::

    for na, ig in map(0:nat, 0:ngms):
        nt = ityp[na]
        if 0 <= nt < ntyp:
            if tvanp[nt]:
                body(nt, na, ig)

The range guard is dropped when a fact bounds the loaded array within the axis range.

Legality: the body is one nested SDFG whose last block is a single-branch conditional; the blocks before it are states
writing only transients (they run once per remaining iteration instead of once per axis value, and nothing outside
sees them); the guard is a conjunction with a term ``x == p``, ``x`` a transient scalar loaded once from an array
the body does not write, at an index free of ``p``. Each remaining iteration then ran the guarded body for at most
the one ``p`` equal to the loaded value, which is the iteration the rewrite runs.
"""

import ast
import copy
from typing import Any

from dace import SDFG, InterstateEdge, dtypes, subsets, symbolic
from dace.memlet import Memlet
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, SDFGState, SymbolResolver, is_written
from dace.symbolic_facts import DataFactKind
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.cpu_specialization.interchange_loops_into_lane_maps import move_blocks


def equality_term(term: ast.expr, param: str) -> str | None:
    """The name ``x`` of a guard term ``x == param``, ``param == x`` or ``not (x != param)``, else ``None``."""
    if isinstance(term, ast.UnaryOp) and isinstance(term.op, ast.Not):
        inner = term.operand
        wanted: type[ast.cmpop] = ast.NotEq
    else:
        inner, wanted = term, ast.Eq
    if not (isinstance(inner, ast.Compare) and len(inner.ops) == 1 and isinstance(inner.ops[0], wanted)):
        return None
    left, right = inner.left, inner.comparators[0]
    if not (isinstance(left, ast.Name) and isinstance(right, ast.Name)):
        return None
    if right.id == param and left.id != param:
        return left.id
    if left.id == param and right.id != param:
        return right.id
    return None


def conjuncts(condition: str) -> list[ast.expr] | None:
    """The top-level ``and`` terms of ``condition``, or ``None`` if it does not parse as one expression."""
    try:
        tree = ast.parse(condition, mode="eval").body
    except SyntaxError:
        return None
    return list(tree.values) if isinstance(tree, ast.BoolOp) and isinstance(tree.op, ast.And) else [tree]


def scalar_load(inner: SDFG, name: str, param: str) -> tuple[str, subsets.Subset] | None:
    """The ``(array, index)`` the transient scalar ``name`` is loaded from, the one write of ``name`` in ``inner``:
    a copy from an array ``inner`` never writes, at an index free of ``param``. ``None`` otherwise."""
    desc = inner.arrays.get(name)
    if desc is None or not desc.transient or desc.total_size != 1:
        return None
    loads = [
        (state, edge)
        for state in inner.states()
        for node in state.data_nodes()
        if node.data == name
        for edge in state.in_edges(node)
        if not edge.data.is_empty()
    ]
    if len(loads) != 1:
        return None
    edge = loads[0][1]
    if not isinstance(edge.src, nodes.AccessNode):
        return None
    source = edge.src.data
    # A copy's memlet names either end: the source's index is its subset, or the other subset when it names ``name``.
    index = edge.data.subset if edge.data.data == source else edge.data.other_subset
    if index is None or inner.arrays[source].transient or param in {str(s) for s in index.free_symbols}:
        return None
    if any(n.data == source and is_written(st, n) for st in inner.states() for n in st.data_nodes()):
        return None
    return source, index


def bounded_within(inner: SDFG, array: str, low: Any, high: Any) -> bool:
    """Whether a fact on ``array`` puts every entry in ``[low, high]``."""
    for fact in SymbolResolver().data_facts_at(inner.start_block, array):
        if fact.kind not in (DataFactKind.BOUNDED, DataFactKind.INJECTIVE) or fact.sentinel is not None:
            continue
        if fact.lo is None or fact.hi is None:
            continue
        if symbolic.simplify(fact.lo - low).is_nonnegative and symbolic.simplify(high - fact.hi).is_nonnegative:
            return True
    return False


def widen(memlet: Any, param: str, low: Any, high: Any, shape: Any) -> None:
    """``memlet`` over every value ``param`` takes in ``[low, high]``: a dimension indexed by ``param`` alone spans that
    range, any other dimension naming it the whole extent; dynamic, as the body reads one of them."""
    ranges = []
    for (start, stop, step), extent in zip(memlet.subset.ndrange(), shape):
        named = {str(s) for s in symbolic.pystr_to_symbolic(str(start)).free_symbols} | {
            str(s) for s in symbolic.pystr_to_symbolic(str(stop)).free_symbols
        }
        if param not in named:
            ranges.append((start, stop, step))
        elif start == stop and str(start) == param:
            ranges.append((low, high, 1))
        else:
            ranges.append((0, extent - 1, 1))
    memlet.subset = subsets.Range(ranges)
    memlet.dynamic = True


class EqualityGuardedAxisToIndex(ppl.Pass):
    """Bind a map axis to the value its body's guard compares it with (module docstring)."""

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Scopes | ppl.Modifies.Memlets | ppl.Modifies.CFG | ppl.Modifies.Descriptors

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & (ppl.Modifies.Scopes | ppl.Modifies.CFG))

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        applied = 0
        for state in [s for sd in sdfg.all_sdfgs_recursive() for s in sd.states()]:
            for entry in [n for n in state.nodes() if isinstance(n, nodes.MapEntry)]:
                applied += self.rewrite(state, entry)
        if applied:
            sdfg.reset_cfg_list()
        return applied or None

    def rewrite(self, state: SDFGState, entry: nodes.MapEntry) -> bool:
        """Rewrite the first axis of ``entry`` that qualifies; whether one did."""
        # Cheapest first: a map of at least two axes whose whole body is one nested SDFG.
        if len(entry.map.params) < 2:
            return False
        body = [n for n in state.scope_children()[entry] if n is not state.exit_node(entry)]
        if len(body) != 1 or not isinstance(body[0], nodes.NestedSDFG):
            return False
        nsdfg = body[0]
        inner = nsdfg.sdfg
        sinks = inner.sink_nodes()
        if len(sinks) != 1 or not isinstance(sinks[0], ConditionalBlock):
            return False
        guard = sinks[0]
        if len(guard.branches) != 1 or guard.branches[0][0] is None:
            return False
        prelude = [b for b in inner.nodes() if b is not guard]
        if not all(isinstance(b, SDFGState) for b in prelude):
            return False
        for block in prelude:
            for node in block.data_nodes():
                if is_written(block, node) and not inner.arrays[node.data].transient:
                    return False
        terms = conjuncts(guard.branches[0][0].as_string)
        if terms is None:
            return False
        for index, (param, (low, high, step)) in enumerate(zip(entry.map.params, entry.map.range)):
            if step != 1 or str(nsdfg.symbol_mapping.get(param)) != param:
                continue
            for term in terms:
                name = equality_term(term, param)
                load = scalar_load(inner, name, param) if name else None
                if load is None:
                    continue
                rest = [t for t in terms if t is not term]
                self.bind(state, entry, nsdfg, index, (low, high), load, guard, rest)
                return True
        return False

    def bind(
        self,
        state: SDFGState,
        entry: nodes.MapEntry,
        nsdfg: nodes.NestedSDFG,
        index: int,
        bounds: tuple[Any, Any],
        load: tuple[str, subsets.Subset],
        guard: ConditionalBlock,
        rest: list[ast.expr],
    ) -> None:
        """Drop axis ``index`` of ``entry`` and bind its parameter in ``nsdfg`` to the loaded value."""
        param = entry.map.params[index]
        low, high = bounds
        inner = nsdfg.sdfg
        source, subset = load
        # The guard keeps its other terms; the equality now holds by construction.
        condition = ast.unparse(ast.BoolOp(op=ast.And(), values=rest)) if len(rest) > 1 else None
        condition = condition or (ast.unparse(rest[0]) if rest else "1")
        guard.branches[0] = (CodeBlock(condition), guard.branches[0][1])
        # The value loaded once, before anything that reads the parameter.
        value = inner.add_scalar(f"{param}_value", inner.arrays[source].dtype, transient=True, find_new_name=True)[0]
        if bounded_within(inner, source, low, high):
            start = inner.start_block
            head = inner.add_state(f"{param}_bind", is_start_block=True)
            inner.add_edge(head, start, InterstateEdge(assignments={param: value}))
        else:
            region = ControlFlowRegion(f"{param}_bound_body", inner)
            move_blocks(inner, region, inner.start_block)
            in_range = ConditionalBlock(f"{param}_in_range", inner)
            in_range.add_branch(CodeBlock(f"({low} <= {param}) and ({param} <= {high})"), region)
            # The check reads the axis bounds: their symbols (QE's ``NTYP``) enter the nest
            for name, bound in symbolic.symlist([low, high]).items():
                if name not in nsdfg.symbol_mapping:
                    nsdfg.symbol_mapping[name] = bound
                    if name not in inner.symbols:
                        inner.add_symbol(name, bound.dtype)
            head = inner.add_state(f"{param}_bind", is_start_block=True)
            inner.add_node(in_range)
            inner.add_edge(head, in_range, InterstateEdge(assignments={param: value}))
        head.add_nedge(head.add_read(source), head.add_write(value), Memlet(data=source, subset=copy.deepcopy(subset)))
        if param not in inner.symbols:
            inner.add_symbol(param, dtypes.int64)
        del nsdfg.symbol_mapping[param]
        # The map loses the axis; the body's memlets that named it span its range.
        entry.map.params = [p for i, p in enumerate(entry.map.params) if i != index]
        entry.map.range = subsets.Range([r for i, r in enumerate(entry.map.range) if i != index])
        parent = state.sdfg
        for edge in state.in_edges(nsdfg) + state.out_edges(nsdfg):
            if not edge.data.is_empty() and param in {str(s) for s in edge.data.subset.free_symbols}:
                widen(edge.data, param, low, high, parent.arrays[edge.data.data].shape)


__all__ = ["EqualityGuardedAxisToIndex"]
