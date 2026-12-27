# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Pass that shrinks a loop's iteration range from a conditional that guards its whole body."""

import ast
import copy
import itertools
from collections.abc import Callable
from functools import cmp_to_key
from typing import Any, NamedTuple

import numpy as np

from dace import SDFG, symbolic
from dace import data as dt
from dace.frontend.python import astutils
from dace.properties import CodeBlock, Property, make_properties
from dace.sdfg import InterstateEdge
from dace.sdfg import nodes as nd
from dace.sdfg.analysis.intervals import UNBOUNDED, Interval
from dace.sdfg.propagation import connector_offset_shift
from dace.sdfg.state import ConditionalBlock, ControlFlowBlock, ControlFlowRegion, LoopRegion, SDFGState
from dace.sdfg.utils import point_nested_sdfgs_at_their_parents
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.helpers import is_symbol_unused, move_branch_cfg_up_discard_conditions, replicate_scope
from dace.transformation.passes.analysis.iteration_space import (
    IterationSpace,
    atom_intervals,
    loop_iteration_space,
    map_iteration_space,
    reduced_loop_header,
    reduced_map_range,
)
from dace.transformation.passes.symbol_propagation import assign_targets


class ReducedRange(NamedTuple):
    """One reduced loop: its iterate interval plus the guard atoms that could not be folded into the range."""

    interval: Interval
    residual: list[ast.expr]
    clause: int
    position: int


class _Guard(NamedTuple):
    """The conditional guarding a loop body (or a nested SDFG in a map), as found by ``_find_guard``."""

    block: ConditionalBlock
    branch: ControlFlowRegion  # The single branch that has any effect
    condition: ast.expr  # Effective condition of that branch, with the prologue assignments substituted in
    prologue: list[Any]  # Inter-state edges on the path from the region start to the conditional, in order
    prologue_symbols: set[str]  # Symbols assigned on those edges


def _names(node: ast.AST) -> set[str]:
    """Names read in ``node`` (function names excluded)."""
    return set(symbolic.symbols_in_ast(node))


def _code_block(expr: ast.expr) -> CodeBlock:
    return CodeBlock([ast.fix_missing_locations(ast.Expr(value=astutils.copy_tree(expr)))])


# ----------------------------------------------------------------------------------------------------------------------
# Loop / structure analysis
# ----------------------------------------------------------------------------------------------------------------------


def _is_empty_state(block: ControlFlowBlock) -> bool:
    """Whether a block is a state without nodes (``break``, ``continue`` and ``return`` blocks are not states)."""
    return isinstance(block, SDFGState) and block.is_empty()


def _is_empty_region(region: ControlFlowRegion) -> bool:
    """Whether executing ``region`` has no effect: only empty states and unconditional, assignment-free edges."""
    for block in region.nodes():
        if _is_empty_state(block):
            continue
        if type(block) is ControlFlowRegion and _is_empty_region(block):
            continue
        return False
    return all(e.data.is_unconditional() and not e.data.assignments for e in region.edges())


def _symbols_defined_in_body(loop: LoopRegion) -> set[str]:
    """
    Symbols assigned in the body of a loop: on its inter-state edges, and by the headers of loops nested in it.

    The symbols that the header of ``loop`` itself assigns (its iteration variable) are deliberately left out: the result
    tells what makes the iteration space of ``loop`` change while it runs other than its own update statement, e.g., a
    body that assigns the iteration variable or a symbol of the loop bounds.
    """
    defined = {name for edge in loop.all_interstate_edges() for name in edge.data.assignments}
    for region in loop.all_control_flow_regions():
        if region is loop or not isinstance(region, LoopRegion):
            continue
        if region.loop_variable:
            defined.add(region.loop_variable)
        defined |= assign_targets(region.init_statement) | assign_targets(region.update_statement)
    return defined


def _loop_info(loop: LoopRegion) -> IterationSpace | None:
    if loop.sdfg is None:
        return None
    return loop_iteration_space(loop, loop.sdfg, _symbols_defined_in_body(loop))


def _map_dim_info(state: SDFGState, entry: nd.MapEntry, dim: int) -> IterationSpace | None:
    return map_iteration_space(entry.map, dim, state.sdfg)


def _find_guard(region: ControlFlowRegion) -> _Guard | None:
    """The conditional that guards a whole region (a loop body or a nested SDFG), its single live branch and that
    branch's effective condition.

    The region must consist of exactly one ``ConditionalBlock`` plus, possibly, empty states connected by
    unconditional edges. Edges on the path from the region start to the conditional may carry symbol assignments (a
    guard prologue, e.g. ``cstarr_index = cstarr[i]`` as produced by the Python frontend); those are substituted into
    the condition. Exactly one branch of the conditional may have any effect.
    """
    conditionals = [n for n in region.nodes() if isinstance(n, ConditionalBlock)]
    if len(conditionals) != 1:
        return None
    guard = conditionals[0]
    if any(n is not guard and not _is_empty_state(n) for n in region.nodes()):
        return None
    if any(not e.data.is_unconditional() for e in region.edges()):
        return None
    if any(cond is not None and cond.as_expression is None for cond, _ in guard.branches):
        return None

    # The linear path from the region start to the conditional.
    try:
        node = region.start_block
    except ValueError:
        return None
    prologue = []
    seen = set()
    while node is not guard:
        if id(node) in seen:
            return None
        seen.add(id(node))
        out_edges = region.out_edges(node)
        if len(out_edges) != 1:
            return None
        prologue.append(out_edges[0])
        node = out_edges[0].dst
    prologue_ids = {id(e) for e in prologue}
    if any(e.data.assignments and id(e) not in prologue_ids for e in region.edges()):
        return None

    live = [(k, cond, branch) for k, (cond, branch) in enumerate(guard.branches) if not _is_empty_region(branch)]
    if len(live) != 1:
        return None
    index, cond, branch = live[0]
    # An if/elif/else chain: the live branch runs iff its condition holds and no earlier condition does.
    atoms: list[ast.expr] = [astutils.negate_expr(c).value for c, _ in guard.branches[:index] if c is not None]
    if cond is not None:
        atoms.append(astutils.copy_tree(cond.as_expression))
    elif not atoms:
        return None
    condition = astutils.conjunction(atoms)

    # Fold the prologue assignments into the condition, last assignment first (assignments of one edge are applied
    # in order), so that the condition is expressed in terms of the values at the start of the iteration.
    prologue_symbols: set[str] = set()
    for edge in reversed(prologue):
        for name, rhs in reversed(list(edge.data.assignments.items())):
            try:
                condition = astutils.ASTFindReplace({name: rhs}).visit(condition)
            except SyntaxError:
                return None
            prologue_symbols.add(name)
    return _Guard(guard, branch, condition, prologue, prologue_symbols)


def _map_body(state: SDFGState, entry: nd.MapEntry) -> nd.NestedSDFG | None:
    """The nested SDFG that makes up the entire body of a map scope, or ``None``."""
    exit_node = state.exit_node(entry)
    children = [n for n in state.scope_children()[entry] if n is not exit_node]
    if len(children) != 1 or not isinstance(children[0], nd.NestedSDFG) or children[0].sdfg is None:
        return None
    return children[0]


def _map_translation(state: SDFGState, entry: nd.MapEntry, nsdfg: nd.NestedSDFG) -> dict[str, str]:
    """How names inside the nested SDFG of a map body read from the outside: inner symbols through the symbol
    mapping, and inputs that are fed from a compile-time constant. An input array is the constant array (the inner
    descriptor of a connector is equivalent to the outer one), indexed the same way; an input scalar is the constant
    scalar, or the one element of a constant array that its memlet selects.
    The replacement expressions are strings, the currency of ``ASTFindReplace`` (see ``LoopUnroll``)."""
    inner = nsdfg.sdfg
    containers = state.sdfg.arrays
    constants = state.sdfg.constants
    translation = {name: symbolic.symstr(expr) for name, expr in nsdfg.symbol_mapping.items()}
    _, written = inner.read_and_write_sets()
    for edge in state.in_edges(nsdfg):
        name, memlet = edge.dst_conn, edge.data
        if (
            edge.src is not entry
            or name is None
            or name in nsdfg.out_connectors
            or name in written
            or memlet.data not in constants
            or memlet.subset is None
        ):
            continue
        constant = constants[memlet.data]
        # A scalar is read by name; only arrays have elements to index
        is_scalar = isinstance(containers[memlet.data], dt.Scalar) or not isinstance(constant, np.ndarray)
        inner_desc = inner.arrays.get(name, None)
        if isinstance(inner_desc, dt.Scalar):
            if is_scalar:
                translation[name] = memlet.data
                continue
            indices = memlet.subset.min_element()
            if memlet.subset.num_elements() == 1 and len(indices) == constant.ndim:
                translation[name] = f"{memlet.data}[{', '.join(symbolic.symstr(index) for index in indices)}]"
        elif isinstance(inner_desc, dt.Array) and not isinstance(inner_desc, dt.View) and not is_scalar:
            # Only the name is swapped, so both descriptors must count from the same origin
            shift = connector_offset_shift(inner_desc, containers[memlet.data], nsdfg.symbol_mapping)
            if shift is not None and not any(shift):
                translation[name] = memlet.data
    # Constants are shared with the parent SDFG; names that are not shadowed inside read the same from outside.
    for name in constants:
        if name not in translation and name not in inner.arrays and name not in inner.symbols:
            translation[name] = name
    return translation


def _translate_atom(atom: ast.expr, translation: dict[str, str]) -> ast.expr | None:
    """``atom`` rewritten in terms of the enclosing state, or ``None`` if it reads something only visible inside."""
    if not _names(atom) <= translation.keys():
        return None
    return astutils.ASTFindReplace(translation).visit(astutils.copy_tree(atom))


def _symbol_used_outside(loop: LoopRegion, symbol: str) -> bool:
    """Whether ``symbol`` (the loop variable or a symbol assigned in the loop) is read anywhere outside the loop,
    where the reduced loops would leave a different final value."""
    sdfg = loop.sdfg
    for desc in sdfg.arrays.values():
        if any(s.name == symbol for s in desc.free_symbols):
            return True
    child = loop
    graph = loop.parent_graph
    while graph is not None:
        if not isinstance(graph, SDFG):
            # Headers of enclosing loops / conditions of enclosing conditionals.
            if symbol in graph.used_symbols(all_symbols=True, with_contents=False):
                return True
        for node in graph.nodes():
            if node is child:
                continue
            if symbol in node.used_symbols(all_symbols=True):
                return True
        for edge in graph.edges():
            if symbol in edge.data.free_symbols:
                return True
        if isinstance(graph, SDFG):
            break
        child, graph = graph, graph.parent_graph
    return False


# ----------------------------------------------------------------------------------------------------------------------
# Rewriting
# ----------------------------------------------------------------------------------------------------------------------


def residual_guard(rng: ReducedRange) -> CodeBlock | None:
    """The condition that must still guard the body within ``rng``, or ``None`` if the guard was folded entirely."""
    return _code_block(astutils.conjunction(rng.residual)) if rng.residual else None


def _specialize_guard(region: ControlFlowRegion, rng: ReducedRange) -> None:
    """Strip the folded guard of ``region`` (a loop body or nested SDFG), leaving only the residual condition."""
    guard = next(n for n in region.nodes() if isinstance(n, ConditionalBlock))
    live_branch = next(b for _, b in guard.branches if not _is_empty_region(b))
    residual = residual_guard(rng)
    if residual is not None:
        # Keep the conditional, guarded only by what could not be folded into the range.
        guard._branches = [(residual, live_branch)]
        return
    existing = {n.label for n in region.nodes()}
    before = {id(n) for n in region.nodes()}
    move_branch_cfg_up_discard_conditions(guard, live_branch)
    for moved in [n for n in region.nodes() if id(n) not in before]:
        if moved.label in existing:
            moved.label = region._ensure_unique_block_name(moved.label)
        existing.add(moved.label)
    point_nested_sdfgs_at_their_parents(region)


def _specialize_loop(new_loop: LoopRegion, info: IterationSpace, rng: ReducedRange) -> None:
    """Restrict ``new_loop`` (the original or a deep copy of it) to one range and strip the folded guard."""
    init, condition = reduced_loop_header(info, rng.interval)
    if init is not None:
        new_loop.init_statement = CodeBlock(init)
    if condition is not None:
        new_loop.loop_condition = CodeBlock(condition)
    _specialize_guard(new_loop, rng)


def _drop_dead_prologue_assignments(guard: _Guard, sdfg: SDFG) -> None:
    """Remove prologue assignments that only fed the guard condition, which has been folded into the range, and
    the symbols that thereby fall out of use (a nested SDFG treats every declared symbol as one it must be given)."""
    needed = set(guard.branch.used_symbols(all_symbols=True))
    remaining = [(edge, name, rhs) for edge in guard.prologue for name, rhs in edge.data.assignments.items()]
    dropped: set[str] = set()
    while True:
        referenced = set(needed)
        for _, _, rhs in remaining:
            referenced |= _names(ast.parse(rhs))
        dead = [entry for entry in remaining if entry[1] not in referenced]
        if not dead:
            break
        for edge, name, _ in dead:
            edge.data.assignments = {k: v for k, v in edge.data.assignments.items() if k != name}
            dropped.add(name)
        remaining = [entry for entry in remaining if entry[1] in referenced]
    for name in dropped:
        if name in sdfg.symbols and is_symbol_unused(sdfg, name):
            sdfg.remove_symbol(name)


def _rewrite_loop(loop: LoopRegion, info: IterationSpace, guard: _Guard, ranges: list[ReducedRange]) -> None:
    parent = loop.parent_graph
    sdfg = loop.sdfg
    try:
        was_start = parent.start_block is loop
    except ValueError:
        was_start = False

    if not ranges:
        # The body never runs: the loop degenerates to an empty state.
        replacement = parent.add_state(loop.label + "_empty", is_start_block=was_start)
        for ie in list(parent.in_edges(loop)):
            parent.add_edge(ie.src, replacement, ie.data)
        for oe in list(parent.out_edges(loop)):
            parent.add_edge(replacement, oe.dst, oe.data)
        parent.remove_node(loop)
        return

    # The residual guards are expressed in terms of the iteration start (prologue assignments substituted), so a
    # prologue assignment is only still needed if the branch body reads it.
    _drop_dead_prologue_assignments(guard, sdfg)

    # The original loop object becomes the first loop of the chain (keeping its incoming edges and start-block
    # status); the remaining ranges get deep copies, taken before the original is modified.
    loops: list[LoopRegion] = [loop]
    for k in range(1, len(ranges)):
        new_loop = copy.deepcopy(loop)
        new_loop.label = f"{loop.label}_{k}"
        parent.add_node(new_loop, ensure_unique_name=True)
        point_nested_sdfgs_at_their_parents(new_loop)
        loops.append(new_loop)

    for new_loop, rng in zip(loops, ranges):
        _specialize_loop(new_loop, info, rng)

    if len(loops) > 1:
        for oe in list(parent.out_edges(loop)):
            parent.add_edge(loops[-1], oe.dst, oe.data)
            parent.remove_edge(oe)
        for pred, succ in zip(loops, loops[1:]):
            parent.add_edge(pred, succ, InterstateEdge())


def _rewrite_map(
    state: SDFGState,
    entry: nd.MapEntry,
    nsdfg: nd.NestedSDFG,
    dim: int,
    info: IterationSpace,
    guard: _Guard,
    ranges: list[ReducedRange],
) -> None:
    sdfg = state.sdfg
    scope = state.scope_subgraph(entry)
    if not ranges:
        # The body never runs: drop the whole scope, and the access nodes that only served it.
        exit_node = state.exit_node(entry)
        neighbors = {e.src for e in state.in_edges(entry)} | {e.dst for e in state.out_edges(exit_node)}
        state.remove_nodes_from(scope.nodes())
        state.remove_nodes_from([n for n in neighbors if state.in_degree(n) == 0 and state.out_degree(n) == 0])
        return

    _drop_dead_prologue_assignments(guard, nsdfg.sdfg)

    # One scope per range: the original keeps the first, replicas (taken before the original is modified) the rest. The
    # copies of a nested SDFG get distinct names, as the map unroller gives them.
    scopes = [scope]
    for k in range(1, len(ranges)):
        replica = replicate_scope(sdfg, state, scope)
        for node in replica.nodes():
            if isinstance(node, nd.NestedSDFG):
                node.sdfg.name = f"{node.sdfg.name}_{k}"
                node.label = f"{node.label}_{k}"
        scopes.append(replica)

    for new_scope, rng in zip(scopes, ranges):
        new_entry: nd.MapEntry = new_scope.entry
        new_entry.map.range = reduced_map_range(new_entry.map.range, dim, info, rng.interval)
        nsdfg = next(n for n in new_scope.nodes() if isinstance(n, nd.NestedSDFG))
        _specialize_guard(nsdfg.sdfg, rng)


def reduced_ranges(
    condition: ast.expr,
    info: IterationSpace,
    translate: Callable[[ast.expr], ast.expr | None] | None = None,
    max_ranges: int = 32,
    max_enumeration: int = 1 << 20,
) -> list[ReducedRange] | None:
    """The reduced ranges implied by guard ``condition``, in iteration order, or ``None`` if the iteration space must
    be left alone (nothing to gain, or ranges that cannot be proven disjoint). An empty list means the guard never
    holds.

    :param condition: The guard, as a Python expression over the names of ``info.repository`` (after ``translate``).
    :param info: The iteration space the guard restricts.
    :param translate: Optional rewriting of an atom into the names ``info`` is expressed in (``None`` if the atom
                      cannot be expressed there). Residual guards keep the original atoms.
    :param max_ranges: Give up if the guard splits the space into more than this many ranges.
    :param max_enumeration: Upper bound on the iterates evaluated for an atom over compile-time constant data.
    """
    clauses = astutils.disjunctive_normal_form(condition)
    if clauses is None:
        return None
    ranges: list[ReducedRange] = []
    changed = False
    for clause_index, clause in enumerate(clauses):
        intervals = [UNBOUNDED]
        residual: list[ast.expr] = []
        if not clause:
            changed = True  # A literal tautology: the guard can go.
        for atom in clause:
            analyzed = translate(atom) if translate is not None else atom
            atom_ivs = None if analyzed is None else atom_intervals(analyzed, info, max_enumeration)
            if atom_ivs is None:
                residual.append(atom)
                continue
            changed = True
            intersections = [a.intersect(b) for a in intervals for b in atom_ivs]
            intervals = [interval for interval in intersections if not interval.provably_empty()]
            if not intervals:
                break
        if not intervals:
            changed = True  # A clause that never holds is dropped.
            continue
        for position, interval in enumerate(intervals):
            if interval.intersect(info.iteration_range).provably_empty():
                changed = True
                continue
            ranges.append(ReducedRange(interval, residual, clause_index, position))
        if len(ranges) > max_ranges:
            return None
    if not changed:
        return None

    # Ranges of different clauses may only be emitted as separate loops if they are provably disjoint (else the
    # body could run twice for one iterate); within a clause they are disjoint and ordered by construction.
    for a, b in itertools.combinations(ranges, 2):
        if a.clause != b.clause and not (
            a.interval.provably_before(b.interval) or b.interval.provably_before(a.interval)
        ):
            return None

    def compare(a: ReducedRange, b: ReducedRange) -> int:
        if a.clause == b.clause:
            return a.position - b.position
        return -1 if a.interval.provably_before(b.interval) else 1

    ranges.sort(key=cmp_to_key(compare))
    if not info.ascending:
        ranges.reverse()
    return ranges


# ----------------------------------------------------------------------------------------------------------------------
# The pass
# ----------------------------------------------------------------------------------------------------------------------

# Upper bound on the number of times the pass repeats
_MAX_REPETITIONS = 64


@make_properties
@transformation.explicit_cf_compatible
class LoopRangeReduction(ppl.Pass):
    """Turn a conditional that guards an entire loop or map body into a reduced iteration range.

    For a loop whose body is a single ``ConditionalBlock``, or a map whose body is a nested SDFG consisting of a
    single ``ConditionalBlock``, the pass computes the set of iterates on which the guarding condition holds and
    replaces the loop (map) by one loop (map) per contiguous run of such iterates, without the conditional. The
    condition may restrict the iteration variable

    * symbolically (``i >= 1 and i < M`` turns ``for i in range(N)`` into ``for i in range(1, min(N, M))``), or
    * through compile-time constant data in ``sdfg.constants`` (``cstarr[i] > 0`` with ``cstarr = [0,0,0,1,1,0,0,2]``
      turns ``for i in range(8)`` into ``for i in range(3, 5)`` followed by ``for i in range(7, 8)``).

    Atoms of the condition that cannot be analyzed (e.g., reads of runtime data) are kept as a residual guard inside
    the reduced loop. Symbol assignments on the path from the loop start to the conditional (such as the
    ``cstarr_index = cstarr[i]`` prologue the Python frontend emits for ``if cstarr[i] > 0``) are folded into the
    condition first, and dropped once nothing else reads them. An array that is also registered in
    ``sdfg.constants`` is analyzed through its constant value. Inside a map body, inner symbols are read through the
    nested SDFG's symbol mapping and input scalars fed one element of a constant array through that element; a map
    is split into copies of its scope, which is safe because the ranges are provably disjoint. The transformation is
    only applied when it is provably value-preserving: the loop must be a canonical for-loop with a constant stride,
    its iteration variable must not be modified inside the body nor be read after the loop, and a body containing a
    ``break`` is only split when a single range results.
    """

    CATEGORY: str = "Optimization Preparation"

    max_ranges = Property(
        dtype=int, default=32, desc="Do not apply if the guard splits the loop into more than this many loops."
    )
    max_enumeration = Property(
        dtype=int,
        default=1 << 20,
        desc="Upper bound on the number of iterates evaluated when analyzing a guard that "
        "reads compile-time constant data.",
    )

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.CFG | ppl.Modifies.Scopes | ppl.Modifies.NestedSDFGs

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & (ppl.Modifies.CFG | ppl.Modifies.Scopes))

    def depends_on(self) -> list[type[ppl.Pass] | ppl.Pass]:
        return []

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> dict[str, int] | None:
        """
        Reduce the range of every guarded loop and map in ``sdfg`` (and its nested SDFGs), innermost loops first.
        Repeats until nothing changes, so a map guarded on several of its parameters is reduced in all of them.

        :param sdfg: The SDFG to modify in place.
        :param pipeline_results: Results of prior passes in the pipeline (unused).
        :return: ``{'reduced_loops': <loops>, 'reduced_maps': <maps>}``, or ``None`` if nothing changed.
        """
        reduced_loops = reduced_maps = 0
        # Every application strictly shrinks the guard, so this converges; the cap only bounds a bug.
        for _ in range(_MAX_REPETITIONS):
            loops = [
                region
                for region in sdfg.all_control_flow_regions(recursive=True, parent_first=False)
                if isinstance(region, LoopRegion)
            ]
            loops_now = sum(1 for loop in loops if self._reduce_loop(loop))
            maps = [
                (state, node)
                for sd in sdfg.all_sdfgs_recursive()
                for state in sd.states()
                for node in state.nodes()
                if isinstance(node, nd.MapEntry)
            ]
            maps_now = sum(1 for state, entry in maps if entry in state.nodes() and self._reduce_map(state, entry))
            reduced_loops += loops_now
            reduced_maps += maps_now
            if loops_now == 0 and maps_now == 0:
                break
        if reduced_loops == 0 and reduced_maps == 0:
            return None
        sdfg.reset_cfg_list()
        return {"reduced_loops": reduced_loops, "reduced_maps": reduced_maps}

    def report(self, pass_retval: dict[str, int] | None) -> str:
        if not pass_retval:
            return "No loop ranges reduced."
        return f"Reduced the range of {pass_retval['reduced_loops']} loops and {pass_retval['reduced_maps']} maps."

    def _reduce_loop(self, loop: LoopRegion) -> bool:
        if loop.parent_graph is None:
            return False
        guard = _find_guard(loop)
        if guard is None:
            return False
        info = _loop_info(loop)
        if info is None:
            return False
        ranges = self._analyze(guard.condition, info)
        if ranges is None:
            return False
        if len(ranges) != 1 and loop.has_break:
            return False  # A break would also have to skip the remaining loops.
        if not self._can_specialize(guard, ranges):
            return False
        if any(_symbol_used_outside(loop, symbol) for symbol in {info.itervar} | guard.prologue_symbols):
            return False
        _rewrite_loop(loop, info, guard, ranges)
        return True

    def _reduce_map(self, state: SDFGState, entry: nd.MapEntry) -> bool:
        nsdfg = _map_body(state, entry)
        if nsdfg is None:
            return False
        guard = _find_guard(nsdfg.sdfg)
        if guard is None:
            return False
        translation = _map_translation(state, entry, nsdfg)
        for dim in range(len(entry.map.params)):
            info = _map_dim_info(state, entry, dim)
            if info is None:
                continue
            ranges = self._analyze(guard.condition, info, lambda atom: _translate_atom(atom, translation))
            if ranges is None or not self._can_specialize(guard, ranges):
                continue
            _rewrite_map(state, entry, nsdfg, dim, info, guard, ranges)
            return True
        return False

    @staticmethod
    def _can_specialize(guard: _Guard, ranges: list[ReducedRange]) -> bool:
        # Splicing the branch body into the enclosing region needs a unique exit block.
        if any(not r.residual for r in ranges):
            return len([n for n in guard.branch.nodes() if guard.branch.out_degree(n) == 0]) == 1
        return True

    def _analyze(
        self, condition: ast.expr, info: IterationSpace, translate: Callable[[ast.expr], ast.expr | None] | None = None
    ) -> list[ReducedRange] | None:
        return reduced_ranges(condition, info, translate, self.max_ranges, self.max_enumeration)
