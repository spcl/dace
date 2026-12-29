# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The facts analysis on top of the core ``SymbolResolver``: see :class:`FactsAnalysis`."""

import dataclasses
from typing import Any, NamedTuple

import sympy

import dace
from dace import dtypes, symbolic
from dace.properties import CodeBlock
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
    exact_value,
    is_written,
    written_containers,
)
from dace.sdfg.type_inference import infer_expr_type
from dace.subsets import Range


class AssignmentFact(NamedTuple):
    """A relation an interstate edge or a branch condition establishes, and the names and containers it reads."""

    relation: symbolic.Relation
    reads: frozenset[str]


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
    """The core resolver extended with the facts interstate assignments, branch conditions and loop conditions
    establish, the facts about container elements, and the caches one pass run reuses.

    Registered as ``SymbolResolver.extension``, so every ``SymbolResolver()`` builds one. It is valid while the SDFG is
    unchanged; after a mutation, ``forget``, ``forget_within`` or ``forget_scope`` drop what it changed.
    """

    def __init__(self) -> None:
        super().__init__()
        #: What holds inside a block, or inside a scope of a state, with what was established before it
        self._established: dict[tuple[ControlFlowBlock, nd.EntryNode | None], symbolic.Facts] = {}
        self._data_facts: dict[tuple[ControlFlowBlock, str], tuple[symbolic.Premise, ...]] = {}
        #: Per block, the relations interstate assignments establish on entry to it (``assignment_facts``).
        self._assignment_facts: dict[ControlFlowBlock, tuple[AssignmentFact, ...]] = {}
        #: Per block, the names it assigns and the containers it writes (``changes``).
        self._changes: dict[ControlFlowBlock, frozenset[str]] = {}
        #: Per block, the containers a state in it writes (``written_in``).
        self._written: dict[ControlFlowBlock, frozenset[str]] = {}

    def forget_scope(self, state: "SDFGState", entry: nd.EntryNode) -> None:
        """Drops what was resolved for the scope ``entry`` opens, after its parameters or ranges changed in place (a map
        expanded into a nest keeps its entry node). Everything outside the scope stays valid."""
        self._facts.pop(entry, None)
        self._established.pop((state, entry), None)
        last = self._per_scope.get(state.sdfg)
        if last is not None and last[1] is entry:
            del self._per_scope[state.sdfg]

    def fuse_states(self, first: "SDFGState", second: "SDFGState") -> None:
        super().fuse_states(first, second)
        self._established = {key: facts for key, facts in self._established.items() if key[0] not in (first, second)}
        # Handed on, not derived again: ``first``'s in-edges gather the assignments of every fusion into it
        assigned = self._assignment_facts.pop(second, None)
        if assigned is None:
            self._assignment_facts.pop(first, None)
        else:
            self._assignment_facts[first] = assigned
        for table in (self._changes, self._written):
            table.pop(first, None)
            table.pop(second, None)

    def facts_in_scope(self, block: "ControlFlowBlock", entry: nd.EntryNode | None) -> symbolic.Facts:
        """The facts of the core resolver, and what the conditions and assignments before ``block`` established."""
        key = (block, entry)
        if key not in self._established:
            facts = super().facts_in_scope(block, entry)
            gained = self.established(block, entry)
            self._established[key] = facts.with_relations(gained) if gained else facts
        return self._established[key]

    def established(self, block: "ControlFlowBlock", entry: nd.EntryNode | None) -> list[symbolic.Relation]:
        """What the assignments and conditions before ``block`` established and nothing at ``entry`` hides or changes."""
        hidden: set[str] = set()
        while entry is not None:
            hidden |= entry.bound_names()
            entry = block.entry_node(entry)
        gained = self.loop_conditions(block, hidden)
        assigned = self.assignment_facts(block)
        if assigned:
            changed = self.changes(block) | hidden
            gained += [fact.relation for fact in assigned if not fact.reads & changed]
        return gained

    def loop_conditions(self, block: "ControlFlowBlock", hidden: set[str]) -> list[symbolic.Relation]:
        """The conditions of the loops around ``block`` whose bodies start with it: a condition holds there while each
        block on the way is its graph's start block and nothing on the way reassigns a name it reads.

        :param block: The block.
        :param hidden: The names that scopes inside ``block`` bind.
        """
        from dace.sdfg.symbol_scopes import interstate_bound_names  # Avoid import loop

        found: list[symbolic.Relation] = []
        sdfg = block.sdfg
        changed = hidden | sdfg.arrays.keys()
        region = block
        while region is not None and region is not sdfg:
            if region is not block and isinstance(region, LoopRegion) and not region.inverted:
                found += [r for r in self.loop_condition_relations(region) if not symbolic.relation_names(r) & changed]
            # A branch runs from its condition, a start block that nothing enters again from its graph's start
            parent = region.parent_graph
            if not isinstance(parent, ConditionalBlock) and not (
                parent is not None and parent.in_degree(region) == 0 and parent.source_nodes() == [region]
            ):
                break
            if isinstance(region, ControlFlowRegion):
                changed |= interstate_bound_names(region)
            region = parent
        return found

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
        return symbolic.Facts(relations, frozenset(entry.map.params), check=False)

    def changes(self, block: "ControlFlowBlock") -> frozenset[str]:
        """The names ``block`` assigns (on its interstate edges and loop headers) and the containers it writes."""
        found = self._changes.get(block)
        if found is None:
            from dace.sdfg.symbol_scopes import interstate_bound_names  # Avoid import loop

            regional = isinstance(block, AbstractControlFlowRegion)
            states = list(block.states()) if regional else [block] if isinstance(block, SDFGState) else []
            found = frozenset(dn.data for st in states for dn in st.data_nodes() if is_written(st, dn))
            if regional:
                found |= interstate_bound_names(block)
            self._changes[block] = found
        return found

    def assignment_facts(self, block: "ControlFlowBlock") -> tuple["AssignmentFact", ...]:
        """The relations the interstate assignments that run before ``block`` on every path to it establish on entry to
        it: ``name == value`` for each ``name = value``, and inside a branch what its condition establishes
        (``guard_facts``), while nothing since changes a name or container they read. A merge, or the entry of the SDFG,
        knows none."""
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
                found = self.edge_facts(target, edge, found)
            elif isinstance(previous, ConditionalBlock):
                found = found + self.guard_facts(previous, target)
            self._assignment_facts[target] = found
        return found

    @staticmethod
    def exact_condition(condition: CodeBlock) -> sympy.Basic | None:
        """``condition`` as an expression, or None if it is none or the program truncates a division in it."""
        try:
            if symbolic.has_true_division(condition.as_string):
                return None
            expression = symbolic.pystr_to_symbolic(condition.as_string)
        except (TypeError, ValueError, SyntaxError, sympy.SympifyError):
            return None
        return expression if isinstance(expression, sympy.Basic) else None

    @staticmethod
    def guard_facts(conditional: "ConditionalBlock", branch: "ControlFlowRegion") -> tuple["AssignmentFact", ...]:
        """The relations that hold where ``branch`` of ``conditional`` starts: the order comparisons its condition
        conjoins and, for each earlier branch, those its negation conjoins when the condition reads only names whose
        type resolves to an integer (``integer_name``; a NaN fails a comparison and its negation alike)."""
        found: list[AssignmentFact] = []
        for condition, region in conditional.branches:
            if condition is None:
                break
            expr = FactsAnalysis.exact_condition(condition)
            if expr is not None:
                names = frozenset(symbolic.free_symbols_and_functions(expr))
                reads = names | symbolic.arrays(expr)
                negated = region is not branch
                # A function's value, as a name of unknown type, may be a NaN
                integral = not negated or (
                    names <= {str(s) for s in expr.free_symbols}
                    and all(FactsAnalysis.integer_name(conditional, name) for name in reads)
                )
                if integral:
                    found += [AssignmentFact(r, reads) for r in FactsAnalysis.conjoined(expr, negated)]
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
        known = {**sdfg.symbols, **{container: desc.dtype for container, desc in sdfg.arrays.items()}}
        types = [
            infer_expr_type(edge.data.assignments[name], known)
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

    def edge_facts(
        self, target: "ControlFlowBlock", edge: "dace.sdfg.InterstateEdge", before: tuple["AssignmentFact", ...]
    ) -> tuple["AssignmentFact", ...]:
        """``before`` past ``edge``, which leads to ``target``: without what reads a name it assigns, with what its
        assignments establish."""
        if not edge.assignments:
            return before
        assigned = edge.assignments.keys()
        found = [fact for fact in before if not fact.reads & assigned]
        containers = {name: desc.dtype for name, desc in target.sdfg.arrays.items()}
        types = {**containers, **self.symbols_at_block(target)}
        for name, text in edge.assignments.items():
            value = exact_value(text, types.get(name), types, reads=True)
            if value is None:
                continue
            # The value reads the names before the edge assigns them
            reads = frozenset(symbolic.free_symbols_and_functions(value)) | symbolic.arrays(value)
            if not reads & assigned:
                relation = symbolic.Relation(symbolic.RelationKind.EQ, symbolic.symbol(name), value)
                found.append(AssignmentFact(relation, reads | {name}))
        return tuple(found)

    @staticmethod
    def loop_condition_relations(loop: "LoopRegion") -> list[symbolic.Relation]:
        """The order comparisons ``loop``'s condition conjoins, each a relation that holds where its body starts."""
        condition = FactsAnalysis.exact_condition(loop.loop_condition)
        if condition is None:
            return []
        conjuncts = condition.args if isinstance(condition, sympy.And) else (condition,)
        return [relation for relation in map(symbolic.comparison_relation, conjuncts) if relation is not None]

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
            expr = symbolic.provable_expression(value)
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
        super().forget(sdfg)
        for table in (self._established, self._data_facts, self._assignment_facts, self._changes, self._written):
            table.clear()

    def forget_within(self, sdfg: "SDFG") -> None:
        """Drops what was resolved inside ``sdfg`` and every SDFG nested in it, after a change to ``sdfg``'s graph.
        What an enclosing or unrelated SDFG resolved reads neither, and is kept."""
        if sdfg.parent_sdfg is None:
            # Every SDFG is within the root: drop all, without walking the tree
            for table in (self._region_updates, self._per_sdfg, self._per_state, self._per_scope):
                table.clear()
            self.forget(sdfg)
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

        # The facts of a scope entry do not name its SDFG
        self._facts = {
            key: facts
            for key, facts in self._facts.items()
            if isinstance(key, ControlFlowBlock) and not within(key.sdfg)
        }
        self._established = {key: facts for key, facts in self._established.items() if not within(key[0].sdfg)}
        self._data_facts = {key: facts for key, facts in self._data_facts.items() if not within(key[0].sdfg)}
        self._assignment_facts = {key: facts for key, facts in self._assignment_facts.items() if not within(key.sdfg)}
        self._changes = {key: names for key, names in self._changes.items() if not within(key.sdfg)}
        self._written = {key: names for key, names in self._written.items() if not within(key.sdfg)}
        self._region_updates = {
            key: updates for key, updates in self._region_updates.items() if not within(key[0].sdfg)
        }
        for table in (self._per_sdfg, self._per_state, self._per_scope):
            for nested in [owner for owner in table if within(owner)]:
                del table[nested]


SymbolResolver.extension = FactsAnalysis
