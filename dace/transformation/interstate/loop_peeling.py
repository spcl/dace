# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Loop peeling transformation"""

import ast
import copy
from collections.abc import Iterable

import sympy as sp
from ordered_set import OrderedSet

from dace import SDFG, symbolic
from dace import sdfg as sd
from dace.frontend.python.astutils import ASTFindReplace
from dace.properties import CodeBlock, Property, make_properties
from dace.sdfg import propagation
from dace.sdfg.nodes import NestedSDFG
from dace.sdfg.state import ConditionalBlock, ControlFlowBlock, ControlFlowRegion, LoopRegion, SDFGState, SymbolResolver
from dace.symbolic import pystr_to_symbolic
from dace.transformation.interstate.loop_unroll import LoopUnroll, own_sizes, per_iteration_sizes
from dace.transformation.passes.analysis import loop_analysis


def propagate_memlets_of_states(states: Iterable[SDFGState]) -> None:
    """Propagate memlets in ``states`` only, then the state annotations of their SDFGs: what ``propagate_memlets_sdfg``
    of those SDFGs changes after a rewrite confined to these states (and their control flow)."""
    symbols = SymbolResolver()
    owners: OrderedSet[SDFG] = OrderedSet()
    for state in states:
        propagation.propagate_memlets_state(state.sdfg, state, symbols)
        owners.add(state.sdfg)
    for owner in owners:
        propagation.reset_state_annotations(owner)
        propagation.propagate_states(owner)


def peeled_sizes(loop: LoopRegion, sdfg: sd.SDFG) -> tuple[OrderedSet[str], OrderedSet[str]] | None:
    """:func:`per_iteration_sizes` of ``loop``, and None too if what follows the loop reads a size symbol: the peeled
    iterations take symbols of their own, so it would miss the value one of them assigns."""
    sized = per_iteration_sizes(loop, sdfg)
    if sized is None or not sized[1]:
        return sized
    body = set(loop.states())
    inside = set(loop.all_interstate_edges())
    read = OrderedSet(
        str(symbol) for edge in sdfg.all_interstate_edges() if edge not in inside for symbol in edge.data.free_symbols
    )
    for state in sdfg.states():
        if state not in body:
            read |= OrderedSet(sorted(state.used_symbols(all_symbols=True)))
    return None if sized[1] & read else sized


def trip_count(
    start: symbolic.SymbolicType, end: symbolic.SymbolicType, stride: symbolic.SymbolicType, facts: symbolic.Facts
) -> sp.Expr:
    """The number of iterations from ``start`` to the inclusive bound ``end``.

    :raises ValueError: When the direction of ``stride`` is unknown.
    """
    step = symbolic.pystr_to_symbolic(stride)
    if symbolic.provably_nonnegative(step - 1, facts):
        direction = 1
    elif symbolic.provably_nonnegative(-step - 1, facts):
        direction = -1
    else:
        raise ValueError(f"The direction of the loop stride {stride} is unknown")
    return symbolic.int_floor(sp.Max(0, (end - start + stride) * direction), stride * direction)


@make_properties
class LoopPeeling(LoopUnroll):
    """
    Splits the first `count` iterations of loop into multiple, separate control flow regions (one per iteration).
    """

    begin = Property(
        dtype=bool,
        default=True,
        category="Parameters",
        desc="If True, peels loop from beginning (first `count` iterations), otherwise peels last `count` iterations.",
    )

    guarded = Property(
        dtype=bool,
        default=False,
        category="Parameters",
        desc="If True, a peeled iteration the loop is not proven to run sits behind its own loop-range check.",
    )

    @staticmethod
    def annotates_memlets() -> bool:
        # ``apply`` propagates the peeled iterations itself: the rest of the SDFG keeps its memlets
        return True

    def can_be_applied(self, graph, expr_index, sdfg, permissive=False):
        if not super().can_be_applied(graph, expr_index, sdfg, permissive):
            return False
        try:
            self.peel_plan(self.loop, sdfg)
        except (TypeError, ValueError):
            return False
        # An unguarded peeled iteration runs even where the loop does not
        if not self.guarded and not loop_analysis.provably_runs(self.loop, self.count, sdfg.facts()):
            return False
        return peeled_sizes(self.loop, sdfg) is not None

    def _modify_cond(self, condition, var, step):
        condition = pystr_to_symbolic(condition.as_string)
        itersym = pystr_to_symbolic(var)
        # Find condition by matching expressions
        end: sp.Expr | None = None
        a = sp.Wild("a")
        op = ""
        match = condition.match(itersym < a)
        if match:
            op = "<"
            end = match[a] - self.count * step
        if end is None:
            match = condition.match(itersym <= a)
            if match:
                op = "<="
                end = match[a] - self.count * step
        if end is None:
            match = condition.match(itersym > a)
            if match:
                op = ">"
                end = match[a] - self.count * step
        if end is None:
            match = condition.match(itersym >= a)
            if match:
                op = ">="
                end = match[a] - self.count * step
        if len(op) == 0:
            raise ValueError("Cannot match loop condition for peeling")

        res = str(itersym) + op + str(end)
        return res

    def _instantiate_peeled_iteration(
        self, graph: ControlFlowRegion, value: symbolic.SymbolicType, label_suffix: str | None
    ) -> ControlFlowBlock:
        """Instantiate one peeled iteration of ``self.loop`` directly into
        ``graph``, choosing the FLATTEST representation that still preserves
        the body's control flow:

        - **Single-state body** -> clone the body's nodes/edges into a fresh
          ``SDFGState`` added directly to ``graph`` (no wrapping
          ``ControlFlowRegion``). Downstream ``StateFusionExtended`` then
          owns ordering between the peeled state and the next block via
          interstate edges, the same way it handles any other adjacent
          ``SDFGState`` pair.

        - **Multi-state body** -> clone the body's blocks into a fresh
          ``ControlFlowRegion`` in ``graph`` (the previous behavior). The
          body's internal interstate edges must move as a unit because
          flattening them into the parent would lose the body-local
          control flow.

        In both cases the loop variable is substituted by ``value`` (the
        concrete iteration value) on tasklets, memlets, interstate-edge
        conditions/assignments, and NestedSDFG ``symbol_mapping`` entries.
        Cloning uses ``copy.deepcopy`` on each node and an
        ``{old_node: new_node}`` map to remap edge endpoints, so symbolic
        references inside memlets are preserved exactly.

        :param graph: The parent control-flow region (the loop's container).
        :param value: The concrete iteration value for this peeled iter.
        :param label_suffix: A disambiguator appended to the peeled-iter
                             label (the iteration index when symbolic).
        :returns: The new ``SDFGState`` (single-state body) or
                  ``ControlFlowRegion`` (multi-state body) added to
                  ``graph``.
        """
        loop = self.loop
        loop_var = loop.loop_variable
        suffix = label_suffix if label_suffix is not None else str(value)
        it_label = f"{loop.label}_{loop_var}{suffix}"

        body_blocks = list(loop.nodes())
        single_state = len(body_blocks) == 1 and isinstance(body_blocks[0], SDFGState)

        if single_state:
            src_state: SDFGState = body_blocks[0]
            new_state = graph.add_state(it_label)
            node_map = {}
            # ONE memo across every node: a scope's entry and exit share a single ``Map`` object, and
            # copying each node against its own memo hands them two, silently breaking the
            # ``entry.map is exit.map`` invariant that codegen keys its map-scope bookkeeping on.
            memo = {}
            for n in src_state.nodes():
                nn = copy.deepcopy(n, memo)
                node_map[n] = nn
                new_state.add_node(nn)
            for e in src_state.edges():
                new_state.add_edge(node_map[e.src], e.src_conn, node_map[e.dst], e.dst_conn, copy.deepcopy(e.data))
            self._replace_loop_var_in_block(new_state, loop_var, value)
            return new_state

        # Multi-state body: keep the CFR wrapping so internal interstate
        # edges live with the iter, but use the same deepcopy-and-remap
        # pattern as the single-state case.
        new_cfr = ControlFlowRegion(it_label, graph.sdfg, graph)
        graph.add_node(new_cfr, ensure_unique_name=True)
        block_map = {}
        for b in body_blocks:
            nb = copy.deepcopy(b)
            block_map[b] = nb
            new_cfr.add_node(nb, is_start_block=(b is loop.start_block))
        for e in loop.edges():
            new_cfr.add_edge(block_map[e.src], block_map[e.dst], copy.deepcopy(e.data))
        for b in new_cfr.nodes():
            self._replace_loop_var_in_block(b, loop_var, value)
        for e, _parent in new_cfr.all_edges_recursive():
            if isinstance(e.data, sd.InterstateEdge):
                self._replace_loop_var_in_iedge(e.data, loop_var, value)
        return new_cfr

    def guard_iteration(self, graph: ControlFlowRegion, block: ControlFlowBlock, value, start, end, stride):
        """Move the peeled ``block`` of iterate ``value`` into a conditional testing that the loop reaches ``value``."""
        ascending = symbolic.pystr_to_symbolic(stride).is_negative is not True
        bound = end if self.begin else start
        condition = f"({value}) {'<=' if ascending == self.begin else '>='} ({bound})"
        guard = ConditionalBlock(f"{block.label}_runs")
        graph.add_node(guard, ensure_unique_name=True)
        graph.remove_node(block)
        region = ControlFlowRegion(f"{block.label}_region", graph.sdfg)
        region.add_node(block, is_start_block=True)
        guard.add_branch(CodeBlock(condition), region)
        return guard

    @staticmethod
    def _replace_loop_var_in_block(block: ControlFlowBlock, loop_var: str, value: symbolic.SymbolicType) -> None:
        """Substitute ``loop_var`` for ``value`` inside ``block`` (state-level
        ``replace_dict`` covers tasklets/memlets/connectors, and walks any
        nested SDFGs' ``symbol_mapping``)."""
        block.replace_dict({loop_var: value})
        for n in block.all_nodes_recursive() if hasattr(block, "all_nodes_recursive") else []:
            if isinstance(n, NestedSDFG):
                if loop_var in n.symbol_mapping:
                    n.symbol_mapping[loop_var] = ASTFindReplace({loop_var: str(value)}).visit(
                        n.symbol_mapping[loop_var]
                    )
                if loop_var in n.symbol_mapping:
                    del n.symbol_mapping[loop_var]

    @staticmethod
    def _replace_loop_var_in_iedge(iedge: sd.InterstateEdge, loop_var: str, value: symbolic.SymbolicType) -> None:
        """Substitute ``loop_var`` for ``value`` on an interstate edge
        (condition + assignments)."""
        if not iedge.is_unconditional():
            ASTFindReplace({loop_var: str(value)}).visit(iedge.condition)
        new_assignments = {}
        for k, v in iedge.assignments.items():
            k_ast = ast.parse(k)
            v_ast = ast.parse(v)
            ASTFindReplace({loop_var: str(value)}).visit(k_ast)
            ASTFindReplace({loop_var: str(value)}).visit(v_ast)
            new_assignments[ast.unparse(k_ast)] = ast.unparse(v_ast)
        iedge.assignments = new_assignments

    def peel_plan(
        self, loop: LoopRegion, sdfg: sd.SDFG
    ) -> tuple[list[tuple[int, symbolic.SymbolicType]], str | None, str | None]:
        """What peeling ``count`` iterations off ``loop`` makes, without making it.

        :returns: ``(iterations, init, condition)``: the peeled ``(index, iterate value)`` pairs in the order
                  ``apply`` instantiates them, and the init statement / loop condition the remaining loop gets
                  (``None`` keeps its own).
        :raises ValueError: When the loop checks its condition after the body, or its condition is not a comparison
                            the back peel can shorten.
        """
        if loop.inverted:
            raise ValueError("A loop that checks its condition after the body runs once more than the peel counts")
        start = loop_analysis.get_init_assignment(loop)
        end = loop_analysis.get_loop_end(loop)
        stride = loop_analysis.get_loop_stride(loop)
        if self.begin:
            iterations = [(i, start + (i * stride)) for i in range(self.count)]
            if not iterations:
                return iterations, None, None
            new_start = start + (self.count * stride)
            if symbolic.issymbolic(new_start, sdfg.constants):
                raise ValueError(f"The new start {new_start} of the remaining loop is not a constant")
            new_start = symbolic.evaluate(new_start, sdfg.constants)
            return iterations, f"{loop.loop_variable} = {new_start}", None
        if any(loop_analysis.body_writes(loop, value) for value in (end, stride)):
            raise ValueError("The body changes the bound that the last iterations depend on")
        condition = None
        if stride not in (1, -1):
            # The bound need not be an iterate: ``range(0, 9, 3)`` ends at 6
            end = start + (trip_count(start, end, stride, sdfg.facts()) - 1) * stride
            comparison = "<=" if symbolic.provably_nonnegative(stride - 1, sdfg.facts()) else ">="
            condition = f"{loop.loop_variable} {comparison} {symbolic.symstr(end - self.count * stride)}"
        # Anchor the iterate value on the loop end (never the loop variable) so back-peeled iterations don't leak a
        # loop-defined symbol past the loop. ``i`` counts down, so ``end - (count - 1 - i) * stride`` yields ascending
        # values that pick up where the shortened loop stops.
        iterations = [(i, end - (self.count - 1 - i) * stride) for i in reversed(range(self.count))]
        if not iterations:
            return iterations, None, None
        return iterations, None, condition or self._modify_cond(loop.loop_condition, loop.loop_variable, stride)

    def apply(self, graph: ControlFlowRegion, sdfg: sd.SDFG):
        # Obtain loop information
        start = loop_analysis.get_init_assignment(self.loop)
        end = loop_analysis.get_loop_end(self.loop)
        # A symbolic bound makes every iterate value symbolic too, so the label falls back to the
        # iteration index. Upstream dropped this in favour of always indexing; extended still needs
        # it because _instantiate_peeled_iteration takes the suffix rather than an index.
        is_symbolic = any(symbolic.issymbolic(r) for r in (start, end))
        iterations, init, condition = self.peel_plan(self.loop, sdfg)
        sized = peeled_sizes(self.loop, sdfg)
        if sized is None:
            raise ValueError(f"{self.loop.label}: its iterations share a container whose size they change")

        guard = self.guarded and not loop_analysis.provably_runs(self.loop, self.count, sdfg.facts())
        stride = loop_analysis.get_loop_stride(self.loop)
        # What reads the loop variable after the loop gets the first value that fails the condition. A guarded or back
        # peel leaves another one in the loop
        itervar = self.loop.loop_variable
        final = None
        if (guard or not self.begin) and loop_analysis.read_outside(sdfg, self.loop, {itervar}, set()):
            final = start + trip_count(start, end, stride, sdfg.facts()) * stride
        peeled_iterations: list[ControlFlowBlock] = []
        for i, current_index in iterations:
            is_symbolic |= symbolic.issymbolic(current_index)
            it = self._instantiate_peeled_iteration(graph, current_index, str(i) if is_symbolic else None)
            own_sizes(it, sdfg, *sized, self.loop.loop_variable, current_index)
            if guard:
                it = self.guard_iteration(graph, it, current_index, start, end, stride)
            if len(peeled_iterations) > 0:
                if self.begin:
                    graph.add_edge(peeled_iterations[-1], it, sd.InterstateEdge())
                else:
                    graph.add_edge(it, peeled_iterations[-1], sd.InterstateEdge())
            peeled_iterations.append(it)
        if not peeled_iterations:
            return

        if self.begin:
            for ie in graph.in_edges(self.loop):
                graph.add_edge(ie.src, peeled_iterations[0], ie.data)
                graph.remove_edge(ie)
            graph.add_edge(peeled_iterations[-1], self.loop, sd.InterstateEdge())
            self.loop.init_statement = CodeBlock(init)
        else:
            for oe in graph.out_edges(self.loop):
                graph.add_edge(peeled_iterations[0], oe.dst, oe.data)
                graph.remove_edge(oe)
            graph.add_edge(self.loop, peeled_iterations[-1], sd.InterstateEdge())
            self.loop.loop_condition = CodeBlock(condition)
        if final is not None:
            last = self.loop if self.begin else peeled_iterations[0]
            post = graph.add_state(f"{self.loop.label}_peel_post")
            for oe in graph.out_edges(last):
                graph.add_edge(post, oe.dst, oe.data)
                graph.remove_edge(oe)
            graph.add_edge(last, post, sd.InterstateEdge(assignments={itervar: symbolic.symstr(final)}))
        propagate_memlets_of_states(
            [s for block in peeled_iterations for s in ([block] if isinstance(block, SDFGState) else block.states())]
        )
