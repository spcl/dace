# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The facts analysis on top of the core ``SymbolResolver``: see :class:`FactsAnalysis`."""

import dataclasses
from typing import Any, NamedTuple, Optional

import sympy

import dace
from dace import dtypes, symbolic
from dace.sdfg import nodes as nd
from dace.sdfg.sdfg import SDFG
from dace.sdfg.state import (
    AbstractControlFlowRegion,
    ConditionalBlock,
    ControlFlowBlock,
    ControlFlowRegion,
    LoopRegion,
    SDFGState,
    SymbolResolver,
    is_written,
    numeric_expression,
    written_containers,
)
from dace.subsets import Range


class AssignmentFact(NamedTuple):
    """A relation an interstate edge or a branch condition establishes, the names and containers it reads, and its
    integer names."""

    relation: symbolic.Relation
    reads: frozenset[str]
    integers: frozenset[str]


def whole_binding(state: SDFGState, node: nd.NestedSDFG, conn: str) -> str | None:
    """The caller's container ``node`` reads whole through ``conn``, when nothing else in ``state`` writes it."""
    edges = [e for e in state.in_edges(node) if e.dst_conn == conn]
    if len(edges) != 1 or edges[0].data.data is None:
        return None
    outer = edges[0].data.data
    desc = state.sdfg.arrays.get(outer)
    if desc is None or edges[0].data.subset != Range.from_array(desc):
        return None
    if any(dn.data == outer and any(e.src is not node for e in state.in_edges(dn)) for dn in state.data_nodes()):
        return None
    return outer


def partial_binding(state: SDFGState, node: nd.NestedSDFG, conn: str) -> str | None:
    """The caller's container ``node`` reads through ``conn`` (not necessarily whole). Only per-entry premises
    translate through it (:meth:`SymbolResolver.derive_data_facts`), which decide there whether a same-state write
    allows it."""
    edges = [e for e in state.in_edges(node) if e.dst_conn == conn]
    if len(edges) != 1 or edges[0].data.data is None:
        return None
    outer = edges[0].data.data
    if outer not in state.sdfg.arrays:
        return None
    return outer


class FactsAnalysis(SymbolResolver):
    """The core resolver extended with the facts interstate assignments, branch conditions, loop conditions and
    symbolic steps establish, the facts about container elements, and the caches one pass run reuses.

    Registered as ``SymbolResolver.extension``, so every ``SymbolResolver()`` builds one. It is valid while the SDFG is
    unchanged; after a mutation, ``forget``, ``forget_within`` or ``forget_scope`` drop what it changed.
    """

    def __init__(self, sdfg: Optional["SDFG"] = None, sdfg_symbols: dict[str, dtypes.typeclass] | None = None) -> None:
        """``sdfg_symbols``: ``sdfg_symbols()`` of ``sdfg``, when the caller already holds it."""
        self._per_sdfg: dict[SDFG, dict[str, dtypes.typeclass]] = {}
        #: Per SDFG, the state resolved last and the symbols every node of it sees.
        self._per_state: dict[SDFG, tuple[SDFGState, dict[str, dtypes.typeclass]]] = {}
        if sdfg is not None and sdfg_symbols is not None:
            self._per_sdfg[sdfg] = sdfg_symbols
        self._region_updates: dict[
            tuple[ControlFlowBlock, ControlFlowBlock | None], list[dict[str, dtypes.typeclass]]
        ] = {}
        self._facts: dict[tuple[ControlFlowBlock, nd.EntryNode | None], symbolic.Facts] = {}
        #: Facts by what they state, so scopes that state the same (a map and the nest its expansion leaves) share one
        #: solve
        self._interned: dict[tuple, symbolic.Facts] = {}
        #: Per loop, what ``derive_facts`` reads of it: the loop, the names it binds and its range, if that holds.
        self._loop_scopes: dict[LoopRegion, tuple[Any, dict[str, Any], list[tuple[str, Any, Any, Any]]]] = {}
        self._data_facts: dict[tuple[ControlFlowBlock, str], tuple[symbolic.Premise, ...]] = {}
        #: Per SDFG, the scope resolved last and the symbols every node directly inside it sees.
        self._per_scope: dict[SDFG, tuple[SDFGState, nd.EntryNode, dict[str, dtypes.typeclass]]] = {}
        self._sdfg_facts: dict[SDFG, tuple[symbolic.Facts, tuple[list[symbolic.Relation], set[str]]]] = {}
        #: Per block, the relations interstate assignments establish on entry to it (``assignment_facts``).
        self._assignment_facts: dict[ControlFlowBlock, tuple[AssignmentFact, ...]] = {}
        #: Per block, the names it assigns and the containers it writes (``changes``).
        self._changes: dict[ControlFlowBlock, frozenset[str]] = {}
        #: Per block, the containers a state in it writes (``written_in``).
        self._written: dict[ControlFlowBlock, frozenset[str]] = {}

    def forget_scope(self, state: "SDFGState", entry: nd.EntryNode) -> None:
        """Drops what was resolved for the scope ``entry`` opens, after its parameters or ranges changed in place (a map
        expanded into a nest keeps its entry node). Everything outside the scope stays valid."""
        self._facts.pop((state, entry), None)
        last = self._per_scope.get(state.sdfg)
        if last is not None and last[1] is entry:
            del self._per_scope[state.sdfg]

    def fuse_states(self, first: "SDFGState", second: "SDFGState") -> None:
        super().fuse_states(first, second)
        # Handed on, not derived again: ``first``'s in-edges gather the assignments of every fusion into it
        assigned = self._assignment_facts.pop(second, None)
        if assigned is None:
            self._assignment_facts.pop(first, None)
        else:
            self._assignment_facts[first] = assigned
        for table in (self._changes, self._written):
            table.pop(first, None)
            table.pop(second, None)

    def facts_at(self, block: "ControlFlowBlock", node: nd.Node | None = None) -> symbolic.Facts:
        """The facts that hold inside ``block`` (inside the body, for a loop), or at ``node`` of the state ``block``: the
        SDFG's own facts, the ranges of the enclosing loops and maps whose step has a known sign, and the facts of an
        enclosing SDFG, translated through the nested SDFG node's symbol mapping."""
        return self.facts_in_scope(block, block.entry_node(node) if node is not None else None)

    def facts_in_scope(self, block: "ControlFlowBlock", entry: nd.EntryNode | None) -> symbolic.Facts:
        """The facts that hold inside the scope ``entry`` opens in the state ``block``, or inside ``block`` when it is
        None; see ``facts_at``."""
        key = (block, entry)
        if key not in self._facts:
            facts = self.derive_facts(block, entry)
            content = (
                facts.relations,
                facts.integers,
                facts.small,
                facts.parameters,
                # Scopes of two SDFGs that state the same record into their own SDFG's assumptions
                id(facts.assumed),
                facts.fallback,
            )
            self._facts[key] = self._interned.setdefault(content, facts)
        return self._facts[key]

    @staticmethod
    def constant_range_facts(entry: nd.MapEntry) -> symbolic.Facts:
        """The facts about the parameters of ``entry``, whose range is constant: all that ``facts_in_scope`` relates to an
        expression over these parameters alone. Read off the map, without a walk of the SDFG."""
        relations = []
        for param, (low, high, step, *unused) in zip(entry.map.params, entry.map.range.ranges):
            low, high = (low, high) if step > 0 else (high, low)
            if low <= high:
                relations += [
                    symbolic.Relation(symbolic.RelationKind.LE, sympy.sympify(low), symbolic.symbol(param)),
                    symbolic.Relation(symbolic.RelationKind.LE, symbolic.symbol(param), sympy.sympify(high)),
                ]
        return symbolic.Facts(relations, frozenset(entry.map.params))

    def derive_facts(self, block: "ControlFlowBlock", entry: nd.EntryNode | None) -> symbolic.Facts:
        # Avoid cyclic imports
        from dace.sdfg.symbol_repo import scope_facts
        from dace.transformation.passes.analysis import loop_analysis

        sdfg = block.sdfg
        # What holds in every block of the SDFG is derived once
        if sdfg not in self._sdfg_facts:
            self._sdfg_facts[sdfg] = (sdfg.facts(), self.outer_facts(sdfg))
        own, (outer_relations, outer_integers) = self._sdfg_facts[sdfg]
        relations = [*outer_relations, *own.relations]
        integers = outer_integers | own.integers
        small, parameters = own.small, own.parameters
        scopes: list[tuple[Any, dict[str, dtypes.typeclass], list[tuple[str, Any, Any, Any]]]] = []
        from dace.sdfg.sdfg import interstate_bound_names  # Avoid import loop

        region = block
        # A loop's condition holds where its body starts, and below it while each block is its graph's start block and
        # nothing on that chain reassigns a name the condition reads
        held: dict[LoopRegion, list[symbolic.Relation]] = {}
        chain: list[ControlFlowBlock] | None = []
        while region is not None and region is not sdfg:
            if chain and isinstance(region, LoopRegion) and not region.inverted:
                assigned = set().union(*(interstate_bound_names(b) for b in chain if isinstance(b, ControlFlowRegion)))
                held[region] = [
                    relation
                    for relation in self.loop_condition_relations(region)
                    if not symbolic.relation_names(relation) & (assigned | sdfg.arrays.keys())
                ]
                if held[region] and not region.loop_variable:
                    scopes.append((region, {}, []))
            if chain is not None:
                # A branch runs from its condition, a start block that nothing enters again from its graph's start
                parent = region.parent_graph
                entered = isinstance(parent, ConditionalBlock) or (
                    parent is not None and parent.in_degree(region) == 0 and parent.source_nodes() == [region]
                )
                chain = [*chain, region] if entered else None
            if isinstance(region, LoopRegion) and region.loop_variable:
                if region not in self._loop_scopes:
                    bounds = (
                        loop_analysis.get_init_assignment(region),
                        loop_analysis.get_loop_end(region),
                        loop_analysis.get_loop_stride(region),
                    )
                    if None not in bounds and not loop_analysis.range_holds(
                        region, bounds, sdfg, self.step_facts(region, bounds[2], relations, integers)
                    ):
                        bounds = (None, None, None)
                    self._loop_scopes[region] = (
                        region,
                        # Without an init the iterator is still rebound here, so outer facts on it end
                        region.new_symbols(sdfg.symbols) or {region.loop_variable: None},
                        # The body of an inverted loop runs once before its condition is checked
                        [(region.loop_variable, *bounds)] if None not in bounds and not region.inverted else [],
                    )
                scopes.append(self._loop_scopes[region])
            region = region.parent_graph
        scopes.reverse()
        maps = []
        while entry is not None:
            maps.append(entry)
            entry = block.scope_dict()[entry]
        for map_entry in reversed(maps):
            bound = map_entry.new_symbols(sdfg, block, self.defined_at(block, map_entry))
            # A bound with an approximation holds as its exact expression
            ranges = [
                (param, *(b.expr if isinstance(b, symbolic.SymExpr) else b for b in rng[:3]))
                for param, rng in zip(map_entry.map.params, map_entry.map.range.ranges)
            ]
            scopes.append((map_entry, bound, ranges if isinstance(map_entry, nd.MapEntry) else []))
        contingent: list[symbolic.Relation] = []
        for owner, bound, ranges in scopes:
            # A scope rebinds its names: what held for an outer symbol of the same name no longer does
            relations = [relation for relation in relations if not symbolic.relation_names(relation) & bound.keys()]
            small -= bound.keys()
            parameters -= bound.keys()
            integers = (integers - bound.keys()) | {
                name for name, stype in bound.items() if stype in dtypes.INTEGER_TYPES
            }
            relations += held.get(owner, [])
            for name, low, high, step in ranges:
                sign = sympy.sympify(step)
                if sign.free_symbols:
                    # A symbolic step's sign is a fact about its symbols, which hold outside this scope
                    outside = symbolic.Facts(relations, frozenset(integers))
                    positive, negative = (
                        symbolic.ask(symbolic.predicate_relation(predicate, sign), outside) is symbolic.Truth.TRUE
                        for predicate in (symbolic.Predicate.POSITIVE, symbolic.Predicate.NEGATIVE)
                    )
                else:
                    positive, negative = sign.is_positive, sign.is_negative
                low, high = (low, high) if positive else (high, low) if negative else (None, None)
                # The body of a provably empty range never runs, so its bounds, which contradict, are not facts
                if low is not None and not (sympy.sympify(high) - sympy.sympify(low)).is_negative:
                    bounds = [
                        symbolic.Relation(symbolic.RelationKind.LE, sympy.sympify(low), symbolic.symbol(name)),
                        symbolic.Relation(symbolic.RelationKind.LE, symbolic.symbol(name), sympy.sympify(high)),
                    ]
                    relations += bounds
                    contingent += bounds
            # What the scope declares for its names
            if owner in sdfg.symbol_repo.scopes:
                declared = scope_facts(sdfg.symbol_repo.scopes[owner])
                relations.extend(declared.relations)
                integers |= declared.integers
        # What the interstate assignments before ``block`` established, unless ``block`` or a map around the node
        # changes what it reads
        assigned = self.assignment_facts(block)
        rebound = (
            self.changes(block).union(*(scope[1].keys() for scope in scopes if isinstance(scope[0], nd.Node)))
            if assigned
            else frozenset()
        )
        for fact in assigned:
            if not fact.reads & rebound:
                relations.append(fact.relation)
                integers |= fact.integers
                contingent.append(fact.relation)
        unconfirmed = set(contingent)
        # Solved by the first proof that needs them: most scopes are never asked. A range the facts prove empty has a
        # body that never runs, as has a branch whose condition they contradict, so it is sound to know less there:
        # without its bounds and the assignments and conditions before it.
        return symbolic.Facts(
            tuple(relations),
            frozenset(integers),
            frozenset(small),
            frozenset(parameters),
            own.assumed,
            check=False,
            fallback=tuple(relation for relation in relations if relation not in unconfirmed),
        )

    def changes(self, block: "ControlFlowBlock") -> frozenset[str]:
        """The names ``block`` assigns (on its interstate edges and loop headers) and the containers it writes."""
        found = self._changes.get(block)
        if found is None:
            from dace.sdfg.sdfg import interstate_bound_names  # Avoid import loop

            regional = isinstance(block, AbstractControlFlowRegion)
            states = list(block.states()) if regional else [block] if isinstance(block, SDFGState) else []
            found = frozenset(dn.data for st in states for dn in st.data_nodes() if is_written(st, dn))
            if regional:
                found |= interstate_bound_names(block)
            self._changes[block] = found
        return found

    def assignment_facts(self, block: "ControlFlowBlock") -> tuple["AssignmentFact", ...]:
        """The relations the interstate assignments that run before ``block`` on every path to it establish on entry to
        it: ``name == value`` for each ``name = value``, what the edge declares of the names it binds, and inside a
        branch what its condition establishes (``guard_facts``), while nothing since changes a name or container they
        read. A merge, or the entry of the SDFG, knows none."""
        if isinstance(block, dace.SDFG):
            return ()
        path: list[tuple[ControlFlowBlock, ControlFlowBlock | None, dace.sdfg.InterstateEdge | None]] = []
        current: ControlFlowBlock | None = block
        seen: set[ControlFlowBlock] = set()
        # A cycle of single-entry blocks (unstructured control flow) has no first assignment to start from
        while current is not None and current not in self._assignment_facts:
            if current in seen:
                current = None
                break
            seen.add(current)
            region = current.parent_graph
            previous: ControlFlowBlock | None = None
            edge = None
            if isinstance(region, ConditionalBlock):
                # A branch runs right after its conditional block, whose conditions assign nothing
                previous = region
            elif region is not None and not isinstance(current, dace.SDFG):
                edges = region.in_edges(current)
                # A start block with an incoming edge is also entered without it, where its region starts
                if len(edges) == 1 and not self.starts(region, current):
                    previous, edge = edges[0].src, edges[0].data
                elif not edges and region.source_nodes() == [current] and not isinstance(region, dace.SDFG):
                    # A body starts where its loop does, any other region's start block where the region does
                    previous = region
            path.append((current, previous, edge))
            current = previous
        found = self._assignment_facts.get(current, ()) if current is not None else ()
        for target, previous, edge in reversed(path):
            # Past ``previous`` itself, and into a loop's body, which every iteration but the first enters after the
            # body's own assignments and stores
            if found and (edge is not None or isinstance(previous, LoopRegion)):
                changed = self.changes(previous)
                found = tuple(fact for fact in found if not fact.reads & changed)
            if edge is not None:
                found = self.edge_facts(target.sdfg, edge, found)
            elif isinstance(previous, ConditionalBlock):
                found = found + self.guard_facts(previous, target)
            self._assignment_facts[target] = found
        return found

    @staticmethod
    def guard_facts(conditional: "ConditionalBlock", branch: "ControlFlowRegion") -> tuple["AssignmentFact", ...]:
        """The relations that hold where ``branch`` of ``conditional`` starts: the order comparisons its condition
        conjoins and, for each earlier branch, those its negation conjoins when the condition reads only names whose
        type resolves to an integer (``integer_name``; a NaN fails a comparison and its negation alike)."""
        found: list[AssignmentFact] = []
        for condition, region in conditional.branches:
            if condition is None:
                break
            try:
                expr = symbolic.pystr_to_symbolic(condition.as_string)
            except (TypeError, ValueError, SyntaxError, sympy.SympifyError):
                expr = None
            if isinstance(expr, sympy.Basic):
                names = frozenset(symbolic.free_symbols_and_functions(expr))
                reads = names | symbolic.arrays(expr)
                negated = region is not branch
                # A function's value, as a name of unknown type, may be a NaN
                integral = not negated or (
                    names <= {str(s) for s in expr.free_symbols}
                    and all(FactsAnalysis.integer_name(conditional, name) for name in reads)
                )
                if integral:
                    found += [AssignmentFact(r, reads, frozenset()) for r in FactsAnalysis.conjoined(expr, negated)]
            if region is branch:
                break
        return tuple(found)

    @staticmethod
    def integer_name(block: "ControlFlowBlock", name: str) -> bool:
        """Whether ``name`` is a container or symbol visible at ``block`` whose type resolves to an integer: declared on
        the SDFG, of the container, of an enclosing loop's iterator, or inferred on every interstate edge assigning
        it. A name whose type does not resolve is not an integer."""
        sdfg = block.sdfg
        if name in sdfg.arrays:
            return sdfg.arrays[name].dtype in dtypes.INTEGER_TYPES
        if name in sdfg.symbols:
            return sdfg.symbols[name] in dtypes.INTEGER_TYPES
        region = block.parent_graph
        while region is not None and not isinstance(region, dace.SDFG):
            if isinstance(region, LoopRegion) and region.loop_variable == name:
                return region.new_symbols(sdfg.symbols).get(name) in dtypes.INTEGER_TYPES
            region = region.parent_graph
        types = [
            edge.data.new_symbols(sdfg, sdfg.symbols).get(name)
            for edge in sdfg.all_interstate_edges()
            if name in edge.data.assignments
        ]
        return bool(types) and all(dtype in dtypes.INTEGER_TYPES for dtype in types)

    @staticmethod
    def conjoined(condition: Any, negated: bool) -> list[symbolic.Relation]:
        """The order comparisons ``condition``, or its negation, conjoins: through ``and``, ``not``, and the ``or`` a
        negation turns into an ``and``."""
        if isinstance(condition, sympy.Not):
            return FactsAnalysis.conjoined(condition.args[0], not negated)
        if isinstance(condition, (symbolic.OR, sympy.Or) if negated else (symbolic.AND, sympy.And)):
            return [r for arg in condition.args for r in FactsAnalysis.conjoined(arg, negated)]
        if not isinstance(condition, sympy.core.relational.Relational):
            return []
        relation = symbolic.comparison_relation(condition.negated if negated else condition)
        return [] if relation is None else [relation]

    @staticmethod
    def starts(region: "ControlFlowRegion", block: "ControlFlowBlock") -> bool:
        """Whether ``block`` is where ``region`` starts, or ``region``'s start is ambiguous."""
        try:
            return region.start_block is block
        except ValueError:
            return True

    @staticmethod
    def edge_facts(
        sdfg: "SDFG", edge: "dace.sdfg.InterstateEdge", before: tuple["AssignmentFact", ...]
    ) -> tuple["AssignmentFact", ...]:
        """``before`` past ``edge``: without what reads a name it assigns, with what its assignments establish."""
        from dace.sdfg.symbol_repo import scope_facts  # Avoid cyclic imports

        assigned = edge.assignments.keys()
        found = [fact for fact in before if not fact.reads & assigned]
        declared = sdfg.symbol_repo.scopes.get(edge)
        types = declared.types if declared is not None else {}
        for name, text in edge.assignments.items():
            value = numeric_expression(text)
            if value is None:
                continue
            # The value reads the names before the edge assigns them
            reads = frozenset(symbolic.free_symbols_and_functions(value)) | symbolic.arrays(value)
            if reads & assigned:
                continue
            dtype = types.get(name) or sdfg.symbols.get(name)
            integer = frozenset({name}) if dtype in dtypes.INTEGER_TYPES else frozenset()
            relation = symbolic.Relation(symbolic.RelationKind.EQ, symbolic.symbol(name), value)
            found.append(AssignmentFact(relation, reads | {name}, integer))
        # What the edge's scope declares of the names it binds
        if declared is not None:
            own = scope_facts(declared)
            found += [AssignmentFact(r, symbolic.relation_names(r), own.integers) for r in own.relations]
        return tuple(found)

    @staticmethod
    def step_facts(
        loop: "LoopRegion", step: Any, relations: list[symbolic.Relation], integers: set[str]
    ) -> symbolic.Facts | None:
        """The SDFG's facts, which decide the direction of ``loop``'s symbolic ``step``, unless an enclosing loop
        rebinds a name the step reads; None for a numeric step."""
        if sympy.sympify(step).is_number:
            return None
        rebound = set()
        region = loop.parent_graph
        while isinstance(region, ControlFlowRegion) and not isinstance(region, dace.SDFG):
            if isinstance(region, LoopRegion) and region.loop_variable:
                rebound.add(region.loop_variable)
            region = region.parent_graph
        if rebound.intersection(symbolic.free_symbol_names([step])):
            return None
        return symbolic.Facts(relations, frozenset(integers), check=False)

    @staticmethod
    def loop_condition_relations(loop: "LoopRegion") -> list[symbolic.Relation]:
        """The order comparisons ``loop``'s condition conjoins, each a relation that holds where its body starts."""
        try:
            condition = symbolic.pystr_to_symbolic(loop.loop_condition.as_string)
        except (TypeError, ValueError, SyntaxError, sympy.SympifyError):
            return []
        conjuncts = condition.args if isinstance(condition, sympy.And) else (condition,)
        return [relation for relation in map(symbolic.comparison_relation, conjuncts) if relation is not None]

    def outer_facts(self, sdfg: "SDFG") -> tuple[list[symbolic.Relation], set[str]]:
        """The facts at the node nesting ``sdfg``, over renamed outer symbols, with each mapped symbol equal to its
        renamed expression, and the renamed outer integers. The scales of the mapped symbols are ``sdfg.facts()``'s."""
        nsdfg = sdfg.parent_nsdfg_node
        # A detached copy (no parent state) has no outer facts, as an unnested SDFG
        if nsdfg is None or sdfg.parent is None:
            return [], set()
        outer = self.facts_at(sdfg.parent, nsdfg)
        from dace.sdfg.sdfg import interstate_bound_names  # Avoid import loop

        # A symbol ``sdfg`` assigns equals its mapped value on entry only
        assigned = interstate_bound_names(sdfg)
        # A mapping to a comparison or a ternary (``c = N < 5``, ``c = a ? b : d``) is no number to relate
        mapped = {
            name: expression
            for name, value in nsdfg.symbol_mapping.items()
            if name not in assigned and (expression := numeric_expression(value)) is not None
        }
        # A comparison is no number to relate, and an undefined value (``?``) equals nothing, not even another one
        mapped = {
            name: value
            for name, value in mapped.items()
            if isinstance(value, sympy.Expr) and not value.atoms(symbolic.UndefinedSymbol)
        }
        known = outer.known()
        names = {name for relation in known for name in symbolic.relation_names(relation)}
        names |= {str(free) for value in mapped.values() for free in value.free_symbols}
        # ':' cannot appear in a DaCe name, so a renamed outer symbol never meets an inner one
        renamed = {name: sympy.Symbol(f"outer:{name}") for name in names}
        relations = [relation.replaced(renamed) for relation in known]
        relations += [
            symbolic.Relation(symbolic.RelationKind.EQ, symbolic.symbol(name), symbolic.replace_symbols(value, renamed))
            for name, value in mapped.items()
        ]
        return relations, {f"outer:{name}" for name in outer.integers}

    def data_facts_at(self, block: "ControlFlowBlock", name: str) -> tuple[symbolic.Premise, ...]:
        """The facts assumed of container ``name`` on entry to ``block``: those declared on entry to its SDFG, while
        no block that runs before ``block`` writes ``name`` (an ``INFERRED`` sign premise holds at every point, so it
        survives the write), the ``CHECKED`` premises the enclosing region scopes record (a run-time test established
        them for one arm only, so they hold inside that arm even where entry facts do not), and, for a connector a
        nested SDFG reads from a caller's container, that container's facts at the nesting state, in the nested
        SDFG's names (a per-entry premise through any read, any other premise only through a whole one)."""
        key = (block, name)
        found = self._data_facts.get(key)
        if found is None:
            found = self._data_facts[key] = self.derive_data_facts(block, name)
        return found

    def scoped_data_facts(self, block: "ControlFlowBlock", name: str) -> list[symbolic.Premise]:
        """The data premises the region scopes enclosing ``block`` record (``CHECKED`` claims a run-time test
        established for one arm only), innermost first, without those a store in the scope may have ended before
        ``block``."""
        sdfg = block.sdfg
        repo = sdfg.premise_repo
        if not repo.scopes:
            return []
        found: list[symbolic.Premise] = []
        current: ControlFlowBlock | None = block
        while current is not None:
            if isinstance(current, ControlFlowRegion):
                for fact in repo.get(name, at=current):
                    if fact not in found and self.holds_since(current, block, name, fact):
                        found.append(fact)
            parent = current.parent_graph
            if parent is None or parent is sdfg:
                break
            current = parent
        return found

    @staticmethod
    def keep_stronger(found: list[symbolic.Premise], fact: symbolic.Premise) -> None:
        """Adds ``fact`` to ``found``, keeping the stronger source when the same claim is already there (by ``PremiseSource``
        order)."""
        for index, known in enumerate(found):
            if known == fact:
                if fact.source.value < known.source.value:
                    found[index] = fact
                return
        found.append(fact)

    def derive_data_facts(self, block: "ControlFlowBlock", name: str) -> tuple[symbolic.Premise, ...]:
        """:meth:`data_facts_at`, uncached. A premise the program itself establishes holds at every
        point its proof covers, so a write does not kill it; a declared one holds on entry only. A per-entry premise
        (a sign or bound) translates through any nested SDFG read of its container; any other premise only through a
        whole one."""
        from dace.transformation.passes.analysis.infer_premises import is_sign_premise

        sdfg = block.sdfg
        inferred = tuple(fact for fact in sdfg.premises(name) if fact.source.by_program and is_sign_premise(fact))
        if not self.unwritten_since(sdfg, block, name):
            found = list(inferred)
        else:
            found = [fact for fact in sdfg.premises(name) if self.holds_since(sdfg, block, name, fact)]
        for fact in self.scoped_data_facts(block, name):
            self.keep_stronger(found, fact)
        node, state = sdfg.parent_nsdfg_node, sdfg.parent
        if node is None or not isinstance(state, SDFGState):
            return tuple(found)
        outer = whole_binding(state, node, name)
        elementwise = False
        if outer is None:
            outer = partial_binding(state, node, name)
            if outer is None:
                return tuple(found)
            elementwise = True
        # A declared premise holds the entry value: another write in the same state may already have replaced it. A
        # premise the program itself establishes holds for every store, so it translates regardless.
        written = elementwise and any(
            dn.data == outer and any(e.src is not node for e in state.in_edges(dn)) for dn in state.data_nodes()
        )
        inverse = {}
        for inner, value in node.symbol_mapping.items():
            expr = numeric_expression(value)
            if expr is not None and expr.is_Symbol:
                inverse[str(expr)] = symbolic.symbol(inner)
        for fact in self.data_facts_at(state, outer):
            # Partner containers are named in the caller's SDFG; the HERMITIAN premise is read there only
            if not fact.names() <= inverse.keys() or fact.partners is not None:
                continue
            if elementwise:
                if fact.kind is not symbolic.FactKind.BOUND or fact.segments is not None:
                    continue
                if written and not fact.source.by_program:
                    continue
            segments = None
            if fact.segments is not None:
                segments = next(
                    (
                        e.dst_conn
                        for e in state.in_edges(node)
                        if e.dst_conn and whole_binding(state, node, e.dst_conn) == fact.segments
                    ),
                    None,
                )
                if segments is None:
                    continue
            translated = dataclasses.replace(fact.replaced(inverse), segments=segments)
            self.keep_stronger(found, translated)
        return tuple(found)

    def written_in(self, block: ControlFlowBlock) -> frozenset[str]:
        found = self._written.get(block)
        if found is None:
            found = self._written[block] = written_containers(block)
        return found

    def holds_since(self, scope: ControlFlowRegion, block: ControlFlowBlock, name: str, fact: symbolic.Premise) -> bool:
        """Whether ``fact`` of ``name``, true where ``scope`` starts, still is on entry to ``block`` in it: neither
        ``name`` nor another container the fact speaks of was written."""
        return all(self.unwritten_since(scope, block, container) for container in (name, *fact.containers()))

    def unwritten_since(self, scope: ControlFlowRegion, block: ControlFlowBlock, name: str) -> bool:
        """Whether every path from the start of ``scope`` to ``block`` runs the same blocks, none of which writes
        ``name``: the walk back from ``block`` reaches the start through single predecessors, out of branches and plain
        regions, and never through the body of a loop. A container no block of ``scope`` writes is unwritten on every
        path."""
        if block is scope or name not in self.written_in(scope):
            return True
        current = block
        while True:
            region = current.parent_graph
            preds = region.predecessors(current)
            if len(preds) > 1:
                return False
            if preds:
                current = preds[0]
                if name in self.written_in(current):
                    return False
                continue
            if isinstance(region, LoopRegion):
                return False
            if region is scope:
                return True
            owner = region.parent_graph
            current = owner if isinstance(owner, ConditionalBlock) else region

    def forget(self, sdfg: "SDFG") -> None:
        """Drops what was resolved for the states of an SDFG, after its symbols or data descriptors changed.

        :param sdfg: The SDFG that changed. The SDFGs nested in it are resolved separately and kept.
        """
        # Nested SDFGs derive their facts from the enclosing ones, so none of them is kept
        self._facts.clear()
        self._data_facts.clear()
        self._sdfg_facts.clear()
        self._written.clear()
        self._loop_scopes.clear()
        if self._per_sdfg.pop(sdfg, None) is None:
            return
        self._per_state.pop(sdfg, None)
        self._per_scope.pop(sdfg, None)

    def forget_within(self, sdfg: "SDFG") -> None:
        """Drops what was resolved inside ``sdfg`` and every SDFG nested in it, after a change to ``sdfg``'s graph.
        What an enclosing or unrelated SDFG resolved reads neither, and is kept."""
        if sdfg.parent_sdfg is None:
            # Every SDFG is within the root: drop all, without walking the tree
            for table in (self._facts, self._data_facts, self._region_updates, self._per_sdfg, self._per_state):
                table.clear()
            self._loop_scopes.clear()
            self._per_scope.clear()
            self._written.clear()
            return
        # Up the nesting chain of each resolved SDFG, not down the whole tree below ``sdfg``
        inside: dict[SDFG, bool] = {}

        def within(owner: "SDFG") -> bool:
            if owner not in inside:
                cursor = owner
                while cursor is not None and cursor is not sdfg:
                    cursor = cursor.parent_sdfg
                inside[owner] = cursor is sdfg
            return inside[owner]

        self._facts = {key: facts for key, facts in self._facts.items() if not within(key[0].sdfg)}
        self._data_facts = {key: facts for key, facts in self._data_facts.items() if not within(key[0].sdfg)}
        self._loop_scopes = {key: scope for key, scope in self._loop_scopes.items() if not within(key.sdfg)}
        self._written = {key: names for key, names in self._written.items() if not within(key.sdfg)}
        self._region_updates = {
            key: updates for key, updates in self._region_updates.items() if not within(key[0].sdfg)
        }
        for table in (self._per_sdfg, self._per_state, self._per_scope):
            for nested in [owner for owner in table if within(owner)]:
                del table[nested]


SymbolResolver.extension = FactsAnalysis
