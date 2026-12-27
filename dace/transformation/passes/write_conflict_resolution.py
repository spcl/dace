# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Write-conflict detection and resolution over the dataflow graph.

A write emitted inside a parallel scope runs concurrently in every iteration of
the enclosing map (or consume) scope. It is correct only if it provably cannot
collide — distinct iterations touch distinct elements — or if it carries a
conflict-resolution function. Deciding that is a property of the *graph*: which
memlet writes where, and what the value being written was computed from.

Frontends have historically decided it from their own syntax instead, which has
a floor they cannot rise above: a Python-level marker cannot see a read that
was hoisted into a separate statement, cannot see through a call whose body is
built by a library implementation, and does not exist at all for graphs that
were not produced by that frontend. This pass asks the question of the graph,
of every write, so every producer of parallel dataflow benefits.

Each conflicting write falls into one of four classes:

- **partitioned** — the write subset varies with every enclosing parallel
  parameter, so iterations touch disjoint elements. Nothing to do.
- **read-modify-write** — the written value is computed from the same element.
  The region feeding the write is composed into a single update expression over
  the element and one contribution, the self-read is dropped, and the write
  carries the equivalent conflict resolution (``b[i] (CR: Sum) = x``), which
  the code generator applies atomically. Composition sees the WHOLE region, so
  a self-read sitting in an earlier tasklet — invisible to a per-statement
  marker, and the cause of conflict resolutions that silently fold a stale
  value — is folded in rather than dropped.
- **order-dependent read-modify-write** — the composed update is race-free but
  its combiner does not commute (``b[i] = a[j] - b[i]``, or a chained
  ``b[i] += b[i] + a[j]``, whose update is ``2x + y``). It is still resolved,
  because an atomic update is strictly better than a racing one, and reported:
  the PROGRAM is order-dependent and no lowering can give it one answer.
- **conflicting overwrite** — concurrent iterations write the same element with
  values that do not depend on it (``out[0] = f(A[i])``). No conflict
  resolution can express "last writer wins"; reported.
- **neighboring writes** — two writes of an iteration are partitioned on their
  own, but an iteration writes an element that another iteration writes with
  the other one (``b[i] += 1; b[i + 1] += 2``). If both are read-modify-writes,
  both are resolved. Otherwise they are reported.
- **undecidable** — the graph does not say which element an iteration writes,
  so a collision can be neither proved nor ruled out. Two sources: a scatter
  through a whole-array pointer connector, where the index lives in the
  tasklet's code (``__arr[__ind] = __val``); and anything involving a
  :class:`~dace.data.Reference`, which points wherever it was last set at
  runtime. References matter beyond their own writes: everything here matches
  reads to writes BY CONTAINER NAME, and that stops holding as soon as another
  container can alias one, so writes to a referenced container are left alone
  rather than resolved on a name basis. Reported, but not warned about by
  default — a warning that fires on every scatter teaches people to ignore
  warnings.

The order-independence policy lives in :data:`WCR_OPERATORS` and
:data:`WCR_CALL_COMBINERS`: a combiner is order-independent only when
``f(f(x, a), b) == f(f(x, b), a)``, because conflict resolution applies it in
arbitrary thread order. Note that ``%`` is deliberately absent — it is in the
classic Python frontend's table, which is why that frontend miscompiles it.
"""

import ast
import copy
import functools
import warnings
from collections.abc import Sequence
from dataclasses import dataclass

from dace import SDFG, SDFGState, data, dtypes, properties, symbolic
from dace.frontend.python import astutils
from dace.memlet import Memlet
from dace.sdfg import nodes, type_inference
from dace.sdfg.analysis.intervals import Ranges, SignFacts, proven_nonnegative
from dace.sdfg.graph import MultiConnectorEdge
from dace.subsets import Range, Subset
from dace.transformation import pass_pipeline as ppl
from dace.transformation.interstate import loop_to_map
from dace.transformation.transformation import explicit_cf_compatible

#: Binary operators that may become a conflict-resolution lambda.
#:
#: This is the classic Python frontend's ``augassign_ops`` table MINUS ``%``,
#: which is not order-independent (``(30 % 17) % 27 == 13`` but
#: ``(30 % 27) % 17 == 3``). ``/`` is kept: it reorders only within
#: floating-point rounding, the same tolerance already accepted for ``+``
#: and ``*``.
WCR_OPERATORS: dict[type, str] = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.Div: "/",
    ast.FloorDiv: "//",
    ast.Pow: "**",
    ast.LShift: "<<",
    ast.RShift: ">>",
    ast.BitOr: "|",
    ast.BitXor: "^",
    ast.BitAnd: "&",
}

#: Two-argument functions that fold their accumulator order-independently, and
#: so may become a conflict-resolution lambda just like :data:`WCR_OPERATORS`.
WCR_CALL_COMBINERS: tuple[str, ...] = ("min", "max", "fmin", "fmax")


@dataclass
class ConflictReport:
    """One conflicting write, and what the pass did about it."""

    state: str
    data: str
    subset: str
    reason: str
    resolved: bool = False
    """Whether the write now carries a conflict resolution (is race-free)."""
    order_independent: bool = True
    """Whether the result is independent of the order iterations apply the
    update. A resolved write that is NOT order-independent is race-free, but
    its result depends on thread order — the program itself is order-dependent
    and no lowering can change that."""
    decidable: bool = True
    """Whether the graph says which element each iteration writes. A scatter
    through a data-dependent index does not: it may or may not collide, and
    only the values of the index array decide. Reported, but not warned about
    by default — a warning that fires on every scatter teaches people to ignore
    warnings."""
    updates_element: bool = False
    """For an undecidable write, whether the new value depends on the container,
    as in ``a[k[i]] = a[k[i]] * 2 + b[i]``. Unlike a scatter, such an update is
    wrong if an index occurs twice, so it is always warned about."""

    def __str__(self) -> str:
        return f'{self.data}[{self.subset}] in state "{self.state}": {self.reason}'


@properties.make_properties
@explicit_cf_compatible
class ResolveWriteConflicts(ppl.Pass):
    """
    Find writes that concurrent iterations of a parallel scope may aim at the
    same element, resolve the ones that are order-independent
    read-modify-writes into conflict-resolution edges, and report the rest.

    See the module docstring for the classification and the policy tables.
    """

    CATEGORY: str = "Correctness"

    warn = properties.Property(
        dtype=bool, default=True, desc="Emit a UserWarning for each conflicting write that could not be resolved"
    )

    warn_undecidable = properties.Property(
        dtype=bool,
        default=False,
        desc="Also warn about writes whose target element the graph does not determine (a scatter "
        "through a data-dependent index), which may or may not collide depending on runtime values",
    )

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Memlets | ppl.Modifies.Nodes

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & (ppl.Modifies.Memlets | ppl.Modifies.Nodes | ppl.Modifies.Scopes))

    def apply_pass(self, sdfg: SDFG, _) -> dict[str, list[ConflictReport]] | None:
        """
        :return: ``{'resolved': [...], 'unresolved': [...]}`` describing the
                 conflicting writes found, or None if there were none.
        """
        # The scopes in a nested SDFG can conflict in their own right, for example on containers of the nested SDFG
        return self.resolve(list(sdfg.all_sdfgs_recursive()))

    def resolve(self, sdfgs: Sequence[SDFG]) -> dict[str, list[ConflictReport]] | None:
        """
        Resolves the conflicts of the scopes in the given SDFGs.

        :param sdfgs: The SDFGs. Writes in the SDFGs nested in them are considered for the scopes around these SDFGs,
                      but not for the scopes that they contain.
        :return: See :meth:`apply_pass`.
        """
        modified = list(sdfgs)
        resolved: list[ConflictReport] = []
        unresolved: list[ConflictReport] = []
        undecidable: list[ConflictReport] = []

        reference_targets: dict[SDFG, set[str]] = {}
        for nested_sdfg in sdfgs:
            aliased = _reference_targets(nested_sdfg, reference_targets)
            for state in nested_sdfg.states():
                conflicting = _conflicting_writes(state, nested_sdfg)
                updates, reports = _neighboring_writes(state, nested_sdfg, conflicting, aliased)
                reports += [_classify_and_resolve(state, edge, nested_sdfg, aliased) for edge in conflicting]
                for write in updates:
                    # The resolution of another write may have replaced the edge
                    if write.edge in write.state.edges():
                        reports.append(_classify_and_resolve(write.state, write.edge, write.state.sdfg, aliased))
                        modified.append(write.state.sdfg)
                for report in reports:
                    if report is None:
                        continue
                    if not report.decidable:
                        undecidable.append(report)
                    else:
                        (resolved if report.resolved else unresolved).append(report)
        if resolved:
            for nested_sdfg in dict.fromkeys(modified):
                for state in nested_sdfg.states():
                    _connect_updates_to_exit(state)

        if self.warn:
            for report in unresolved:
                warnings.warn(
                    f"Possible write conflict: {report}. Concurrent iterations of the enclosing "
                    f"parallel scope write the same element, and the update has no conflict-resolution "
                    f"equivalent. The generated code contains a data race.",
                    UserWarning,
                )
            for report in (item for item in resolved if not item.order_independent):
                # Race-free now, but the program itself is order-dependent: no
                # lowering can give it a single well-defined answer, so say so
                # rather than let it look settled.
                warnings.warn(
                    f"Order-dependent update: {report}. The write is now applied atomically, but the "
                    f"combiner does not commute, so the result depends on the order in which the "
                    f"iterations of the enclosing parallel scope apply it.",
                    UserWarning,
                )

        for report in undecidable:
            if self.warn and report.updates_element:
                warnings.warn(
                    f"Possible write conflict: {report}. If two concurrent iterations of the enclosing parallel scope "
                    f"use the same index, the generated code contains a data race.",
                    UserWarning,
                )
            elif self.warn_undecidable:
                warnings.warn(f"Possibly conflicting write: {report}.", UserWarning)

        if not resolved and not unresolved and not undecidable:
            return None
        return {"resolved": resolved, "unresolved": unresolved, "undecidable": undecidable}

    def report(self, pass_retval: dict[str, list[ConflictReport]]) -> str:
        return (
            f"Resolved {len(pass_retval['resolved'])} write conflict(s), "
            f"{len(pass_retval['unresolved'])} left unresolved."
        )


def enclosing_parallel_ranges(
    state: SDFGState, node: nodes.Node, until: nodes.EntryNode | None = None
) -> dict[str, tuple | None]:
    """
    The parameters of every parallel scope enclosing a node, mapped to the
    ``(begin, end, step)`` range each iterates over.

    A consume scope's processing-element index has no such range (the number of
    processing elements is a runtime property), so it maps to None.

    :param state: The state holding the node.
    :param node: The node whose enclosing scopes to walk.
    :param until: If given, only the scopes within this one are considered.
    :return: Parameter name to its range, outermost scope last.
    """
    ranges: dict[str, tuple | None] = {}
    entry = state.entry_node(node)
    while entry is not None and entry is not until:
        if isinstance(entry, nodes.MapEntry):
            ranges.update(zip(entry.map.params, entry.map.range))
        elif isinstance(entry, nodes.ConsumeEntry):
            if entry.consume.pe_index:
                ranges[entry.consume.pe_index] = None
        entry = state.entry_node(entry)
    return ranges


def _conflicting_writes(state: SDFGState, sdfg: SDFG) -> list[MultiConnectorEdge[Memlet]]:
    """
    The innermost write edges whose subset does not partition across the
    enclosing parallel scopes.

    The innermost edge of a write path carries the per-iteration subset; the
    outer edges of the same path have already been widened to the whole scope
    range, which would make every write look like a collision.
    """
    result: list[MultiConnectorEdge[Memlet]] = []
    for node in state.data_nodes():
        for edge in state.in_edges(node):
            if edge.data.is_empty():
                continue
            inner = state.memlet_path(edge)[0]
            if isinstance(inner.src, nodes.EntryNode):
                continue  # A pass-through read, not a write produced in this scope
            if isinstance(inner.src, nodes.AccessNode) and inner.src.data == node.data:
                continue  # The writes to this access node within the scope are checked instead
            ranges = enclosing_parallel_ranges(state, inner.src)
            params = set(ranges.keys())
            if not params:
                continue
            # A write arriving from a view carries the view's whole window, so
            # the per-iteration subset has to be read off the writes into it.
            written = _write_subsets(inner, state)
            if not written:
                continue
            if all(_partitions(subset, params, ranges) for subset in written):
                continue  # Partitioned: iterations write disjoint elements
            # Iterations of the scope that owns a transient, and of those around it, have their own copy
            owner = _owning_scope(sdfg, node.data)
            if owner is not None:
                ranges = enclosing_parallel_ranges(state, inner.src, until=owner)
                params = set(ranges.keys())
                if all(_partitions(subset, params, ranges) for subset in written):
                    continue
            # A nested SDFG's connector memlet covers the whole container until
            # propagation narrows it, so the per-iteration subset is only
            # visible inside. Ask there before calling it a collision.
            if isinstance(inner.src, nodes.NestedSDFG):
                nested = _nested_write_subsets(inner.src, inner.src_conn)
                if nested and all(_partitions(nested_subset, params, ranges) for nested_subset in nested):
                    continue
            if isinstance(sdfg.arrays.get(node.data), data.Stream):
                # A stream is concurrent by construction: every push appends,
                # so "the same element" is not a collision but the whole point.
                continue
            if _is_scope_private(state, sdfg, node.data, inner.src):
                continue  # Per-iteration storage: every instance has its own copy
            result.append(inner)
    return result


@dataclass(eq=False)
class _ScopeWrite:
    """A write within a parallel scope, for the comparison with other writes in the same scope."""

    state: SDFGState
    """The state of the write, which can be in a nested SDFG."""
    edge: MultiConnectorEdge[Memlet]
    """The innermost edge of the write."""
    subset: Subset
    """The elements it writes, with the symbols of the SDFG that contains the scope."""
    scopes: list[nodes.EntryNode]
    """The scopes around the write in the SDFG that contains the scope, from the outermost to the innermost."""
    local_ranges: Ranges
    """The bounds of symbols in the subset that are defined in a nested SDFG."""

    @functools.cached_property
    def elements(self) -> tuple:
        """What identifies the written elements: the subset, and the ranges of the symbols in it."""
        return str(self.subset), tuple(self.scopes), str(self.local_ranges)

    def is_update(self) -> bool:
        """Whether the written value depends on the element, or is accumulated into it."""
        if self.edge.data.wcr is not None:
            return True
        subset = self.edge.data.get_dst_subset(self.edge, self.state) or self.edge.data.subset
        return bool(_self_reads(self.state, self.edge, self.edge.data.data, str(subset)))


def _writes_to(state: SDFGState, access: nodes.AccessNode) -> list[_ScopeWrite]:
    """
    The innermost writes to an access node. Looks into nested SDFGs.

    :param state: The state.
    :param access: The access node.
    """
    result: list[_ScopeWrite] = []
    for edge in state.in_edges(access):
        if edge.data.is_empty():
            continue
        inner = state.memlet_path(edge)[0]
        if isinstance(inner.src, nodes.EntryNode):
            continue
        if isinstance(inner.src, nodes.AccessNode) and inner.src.data == access.data:
            continue
        scopes: list[nodes.EntryNode] = []
        entry = state.entry_node(inner.src)
        while entry is not None:
            scopes.insert(0, entry)
            entry = state.entry_node(entry)
        nested = _writes_in_nested_sdfg(state, inner, scopes) if isinstance(inner.src, nodes.NestedSDFG) else []
        result += nested or [_ScopeWrite(state, inner, each, scopes, {}) for each in _write_subsets(inner, state)]
    return result


def _writes_in_nested_sdfg(
    state: SDFGState, edge: MultiConnectorEdge[Memlet], scopes: list[nodes.EntryNode]
) -> list[_ScopeWrite]:
    """
    The writes of a nested SDFG that leave it through an edge, or an empty list if the subsets within the nested SDFG
    are relative to the subset of the edge.

    :param state: The state that contains the nested SDFG.
    :param edge: The outgoing edge of the nested SDFG.
    :param scopes: The scopes around the nested SDFG, from the outermost to the innermost.
    """
    node = edge.src
    if edge.data.subset != Range.from_array(state.sdfg.arrays[edge.data.data]):
        return []
    result: list[_ScopeWrite] = []
    for inner_state in node.sdfg.states():
        for access in inner_state.data_nodes():
            if access.data != edge.src_conn:
                continue
            for write in _writes_to(inner_state, access):
                bounds = dict(write.local_ranges)
                for scope in write.scopes:
                    bounds.update(_scope_bounds(scope))
                for symbol in write.subset.free_symbols:
                    if symbol not in node.symbol_mapping:
                        bounds.setdefault(symbol, (None, None))  # For example, the variable of a loop
                subset = loop_to_map.through_symbol_mapping(write.subset, node)
                result.append(_ScopeWrite(write.state, write.edge, subset, scopes, bounds))
    return result


def _scope_bounds(scope: nodes.EntryNode) -> Ranges:
    """The bounds of each parameter of a scope."""
    if isinstance(scope, nodes.MapEntry):
        return {param: (begin, end) for param, (begin, end, _) in zip(scope.map.params, scope.map.range)}
    return {scope.consume.pe_index: (None, None)}


def _neighboring_writes(
    state: SDFGState, sdfg: SDFG, conflicting: list[MultiConnectorEdge[Memlet]], aliased: set[str]
) -> tuple[list[_ScopeWrite], list[ConflictReport]]:
    """
    Finds pairs of writes to the same container, of which one writes an element that the other one writes in another
    iteration of a surrounding parallel scope, such as ``a[i] += 1; a[i + 1] += 2``.

    :param state: The state that contains the scopes.
    :param sdfg: The SDFG of the state.
    :param conflicting: The writes that conflict with themselves, which are resolved in any case.
    :param aliased: The containers that a reference may point to.
    :return: The updates that need a conflict resolution, and reports for the pairs that cannot be resolved.
    """
    writes: dict[str, list[_ScopeWrite]] = {}
    for node in state.data_nodes():
        if node.data in aliased or isinstance(sdfg.arrays.get(node.data), (data.Stream, data.Reference)):
            continue
        writes.setdefault(node.data, []).extend(write for write in _writes_to(state, node) if write.scopes)

    updates: list[_ScopeWrite] = []
    reports: list[ConflictReport] = []
    facts: SignFacts | None = None
    collisions: dict[tuple, bool | None] = {}  # Many writes in the same scopes write the same elements
    for data_name, candidates in writes.items():
        if len(candidates) < 2:
            continue
        # Iterations of the scope that owns a transient, and of those around it, have their own copy
        owner = _owning_scope(sdfg, data_name)
        for index, first in enumerate(candidates):
            for second in candidates[index + 1 :]:
                shared = [scope for scope in first.scopes if scope in second.scopes]
                if owner in shared:
                    shared = shared[shared.index(owner) + 1 :]
                if not shared or (first.edge in conflicting and second.edge in conflicting):
                    continue
                if first in updates and second in updates:
                    continue
                key = (first.elements, second.elements, len(shared))
                if key not in collisions:
                    facts = facts or SignFacts.of_sdfg(sdfg)
                    collisions[key] = _iterations_collide(first, second, shared, facts)
                collide = collisions[key]
                if collide is False or _write_same_constant(first.edge, second.edge):
                    continue
                if first.is_update() and second.is_update():
                    updates += [write for write in (first, second) if write not in updates]
                    continue
                reason = f"another iteration can write the same element as {data_name}[{second.subset}]"
                reports.append(
                    ConflictReport(state.label, data_name, str(first.subset), reason, decidable=collide is not None)
                )
    return updates, reports


def _iterations_collide(
    first: _ScopeWrite, second: _ScopeWrite, shared: list[nodes.EntryNode], facts: SignFacts
) -> bool | None:
    """
    Whether two writes access the same element in different iterations of the scopes around both.

    :param first: The first write.
    :param second: The second write.
    :param shared: The parallel scopes around both writes, from the outermost to the innermost.
    :param facts: What is known about the signs of symbols.
    :return: True if the subsets have a constant distance, so that they collide unless a scope has too few iterations.
             False if they never collide. None if this is not known.
    """
    if first.subset.dims() != second.subset.dims():
        return None
    # Many programs write constant positions, for example the corners of a domain. They do not need a symbolic analysis
    for (begin, end, _), (other_begin, other_end, _) in zip(first.subset.ndrange(), second.subset.ndrange()):
        bounds = [symbolic.as_integer(each) for each in (begin, end, other_begin, other_end)]
        if None not in bounds and (bounds[1] < bounds[2] or bounds[3] < bounds[0]):
            return False
    # Parse the subsets again, since symbols of the same name but different types are not equal
    subsets = [Range.from_string(str(write.subset)) for write in (first, second)]

    # A dimension in which no iteration of one write accesses the elements of the other one
    bounds: Ranges = {}
    renamed = []
    for position, (write, subset) in enumerate(zip((first, second), subsets)):
        ranges: Ranges = {}
        for scope in write.scopes:
            ranges.update(_scope_bounds(scope))
        ranges.update(write.local_ranges)
        names = {name: symbolic.pystr_to_symbolic(f"__write{position}_{name}") for name in ranges}
        for name, limits in ranges.items():
            bounds[str(names[name])] = tuple(
                None if limit is None else symbolic.pystr_to_symbolic(str(limit)).subs(names) for limit in limits
            )
        renamed.append([[symbolic.pystr_to_symbolic(str(x)).subs(names) for x in dim[:2]] for dim in subset.ndrange()])
    for (begin, end), (other_begin, other_end) in zip(*renamed):
        if proven_nonnegative(other_begin - end - 1, bounds, facts):
            return False
        if proven_nonnegative(begin - other_end - 1, bounds, facts):
            return False

    # Otherwise, a collision must imply that the parameters of the shared scopes are equal, one after the other
    parameters = [(name, scope) for scope in shared for name in _scope_bounds(scope)]
    names = {str(symbol) for subset in subsets for symbol in subset.free_symbols}
    shared_names = {name for name, _ in parameters}
    outer_names = {
        name for scope in first.scopes[: first.scopes.index(shared[0])] for name in _scope_bounds(scope)
    } | shared_names
    varying = {
        name
        for write in (first, second)
        for name in [*write.local_ranges, *(name for scope in write.scopes for name in _scope_bounds(scope))]
        if name not in outer_names
    }
    for index, (name, scope) in enumerate(parameters):
        if isinstance(scope, nodes.MapEntry):
            start, _, step = scope.map.range[scope.map.params.index(name)]
        else:
            start, step = 0, 1
        symbol = symbolic.pystr_to_symbolic(name)
        changing = varying | {other for other, _ in parameters[index + 1 :]}
        if loop_to_map.read_write_dims_ordered(*subsets, symbol, step, start, changing):
            continue
        if loop_to_map.collision_forces_same_iteration(*subsets, symbol, changing):
            continue
        break
    else:
        return False

    if names & varying:
        return None
    distances = [
        symbolic.simplify(a - b) for dim, other in zip(*(s.ndrange() for s in subsets)) for a, b in zip(dim[:2], other)
    ]
    return True if all(distance.is_Integer for distance in distances) else None


def _write_same_constant(first: MultiConnectorEdge[Memlet], second: MultiConnectorEdge[Memlet]) -> bool:
    """Whether both edges write the same literal."""
    if not _writes_constant(first) or not _writes_constant(second):
        return False
    values = [ast.dump(_single_output_expression(edge.src)) for edge in (first, second)]
    return values[0] == values[1]


def _owning_scope(sdfg: SDFG, data_name: str) -> nodes.EntryNode | None:
    """
    The innermost scope that contains all uses of a transient, or None if there is none.

    A transient is allocated in this scope, so that each of its iterations has its own copy. Only the scopes within can
    write the same element concurrently.
    """
    descriptor = sdfg.arrays.get(data_name)
    if descriptor is None or not descriptor.transient or not descriptor.lifetime.is_automatic:
        return None
    common: list[nodes.EntryNode] | None = None
    for state in sdfg.states():
        for node in state.data_nodes():
            if node.data != data_name:
                continue
            scopes = []
            entry = state.entry_node(node)
            while entry is not None:
                scopes.append(entry)
                entry = state.entry_node(entry)
            common = scopes if common is None else [scope for scope in common if scope in scopes]
            if not common:
                return None
    if common and not any(data_name in edge.data.free_symbols for edge in sdfg.all_interstate_edges()):
        return common[0]
    return None


def _connect_updates_to_exit(state: SDFGState) -> None:
    """
    Connects writes to the exit of their scope if the access node in between is no longer read.

    An update reads the access node of the update before it (``x[0] += a; x[0] += b``). Once the updates have a conflict
    resolution, the access node has no purpose other than to connect the first update to the exit.

    :param state: The state to modify.
    """
    for node in state.data_nodes():
        writes, outputs = state.in_edges(node), state.out_edges(node)
        if writes and not outputs and state.entry_node(node) is not None:
            _connect_unread_node(state, node)
            continue
        if not outputs or len(writes) != len(outputs):
            continue
        if any(write.data.data != node.data or isinstance(write.src, nodes.EntryNode) for write in writes):
            continue
        if any(not isinstance(edge.dst, nodes.ExitNode) or edge.data.data != node.data for edge in outputs):
            continue
        if any(state.memlet_path(edge)[-1].dst.data != node.data for edge in outputs):
            continue
        output_of = {str(edge.data.subset): edge for edge in outputs}
        if output_of.keys() != {str(write.data.subset) for write in writes}:
            continue
        for write in writes:
            output = output_of[str(write.data.subset)]
            for edge in state.memlet_path(output):
                edge.data.wcr = write.data.wcr
            state.add_edge(write.src, write.src_conn, output.dst, output.dst_conn, write.data)
        state.remove_node(node)


def _connect_unread_node(state: SDFGState, node: nodes.AccessNode) -> None:
    """
    Connects an access node without outgoing edges to the exit of its scope.

    If other writes to the container leave the scope, the writes to the node leave it as well, and the node is removed.

    :param state: The state to modify.
    :param node: An access node within a scope.
    """
    exits = [state.exit_node(state.entry_node(node))]
    others = [edge for edge in state.in_edges(exits[0]) if edge.data.data == node.data]
    if not others:
        state.add_nedge(node, exits[0], Memlet())
        return
    path = state.memlet_path(others[0])
    exits += [edge.dst for edge in path[path.index(others[0]) + 1 : -1]]
    for write in state.in_edges(node):
        memlet = copy.deepcopy(write.data)
        state.add_memlet_path(write.src, *exits, path[-1].dst, src_conn=write.src_conn, memlet=memlet)
        connection = next(edge for edge in state.in_edges(exits[0]) if edge.data is memlet)
        for edge in state.memlet_path(connection):
            edge.data.wcr = write.data.wcr
    state.remove_node(node)


def _is_scope_private(state: SDFGState, sdfg: SDFG, data_name: str, writer: nodes.Node) -> bool:
    """
    Whether a container is per-iteration storage rather than shared memory.

    A transient with the default ``AllocationLifetime.Automatic`` is allocated in
    the innermost scope that uses it (see
    ``codegen/targets/framecode.py``), so if every access lies inside the
    writer's own innermost parallel scope, each iteration gets its own copy and
    concurrent writes cannot collide. Staging temporaries a frontend emits
    inside a map body are all of this kind, and reporting them would bury the
    real conflicts in noise.
    """
    descriptor = sdfg.arrays.get(data_name)
    if descriptor is None or not descriptor.transient:
        return False
    if not descriptor.lifetime.is_automatic:
        return False
    scope = state.entry_node(writer)
    if scope is None:
        return False
    for other_state in sdfg.states():
        for node in other_state.data_nodes():
            if node.data != data_name:
                continue
            if other_state is not state:
                return False
            if _inside_scope(other_state, node, scope):
                continue
            # An access node outside the scope is only harmless if nothing
            # reads it: the value never leaves the iteration that wrote it, so
            # concurrent writes are unobservable. (Frontends route staging
            # temporaries out through the scope exit even when the value is
            # consumed only inside; that outward write is dead.)
            if other_state.out_degree(node) > 0:
                return False
    for edge in sdfg.all_interstate_edges():
        if data_name in edge.data.free_symbols:
            return False
    return True


def _inside_scope(state: SDFGState, node: nodes.Node, scope: nodes.EntryNode) -> bool:
    """Whether a node lies (transitively) inside a scope."""
    entry = state.entry_node(node)
    while entry is not None:
        if entry is scope:
            return True
        entry = state.entry_node(entry)
    return False


def _classify_and_resolve(
    state: SDFGState, edge: MultiConnectorEdge[Memlet], sdfg: SDFG, aliased: set[str]
) -> ConflictReport | None:
    """Classify one conflicting write and resolve it if possible."""
    data_name = edge.data.data
    subset = edge.data.get_dst_subset(edge, state) or edge.data.subset
    location = ConflictReport(state=state.label, data=data_name, subset=str(subset), reason="")

    # References break the assumption every step below relies on -- that a read
    # and a write of the same element name the same container. A reference
    # points wherever it was last set, at runtime, so a write THROUGH one has
    # an unknown target, and a write TO a container some reference points at
    # may be aliased by writes that never mention its name. Neither can be
    # decided here, and resolving them by name could attach conflict
    # resolution to the wrong update.
    if isinstance(sdfg.arrays.get(data_name), data.Reference):
        location.reason = (
            "the write goes through a reference, whose target is set at runtime, so the element it lands on is unknown"
        )
        location.decidable = False
        return location
    if data_name in aliased:
        location.reason = (
            f'"{data_name}" is the target of a reference, so reads and writes of it cannot be matched by container name'
        )
        location.decidable = False
        return location

    if _writes_through_pointer(edge) or _writes_somewhere_in(edge, state):
        location.reason = (
            "the written element is chosen at runtime (a data-dependent index), so a "
            "collision can be neither proved nor ruled out"
        )
        location.decidable = False
        has_resolution = (edge.data.wcr or _nested_write_wcr(edge.src, edge.src_conn)) is not None
        location.updates_element = not has_resolution and bool(_self_reads(state, edge, data_name, str(subset)))
        return location

    self_reads = _self_reads(state, edge, data_name, str(subset))

    # A write produced inside a nested SDFG (a map body) carries its conflict
    # resolution on the INNER edge; the connector edge only gains it once
    # memlet propagation runs, which is after this pass. Ask the inner graph
    # rather than depending on that ordering.
    resolution = edge.data.wcr or _nested_write_wcr(edge.src, edge.src_conn)

    if resolution is not None and not self_reads:
        return None  # Resolved and sound

    if isinstance(edge.src, nodes.NestedSDFG):
        # The write is produced inside a nested SDFG -- a map body, typically.
        # The COLLISION was decided out here, where the enclosing scopes are
        # visible; the read-modify-write itself is in there, where the region
        # feeding it can be seen. Descend and resolve it at its own level.
        return _resolve_inside(edge.src, edge.src_conn, location, aliased)

    if not self_reads and _writes_constant(edge):
        return None  # Every iteration writes the same value

    if not self_reads:
        location.reason = (
            "concurrent iterations overwrite the same element with values that do not depend "
            "on it; no conflict resolution can express this"
        )
        return location

    # A read-modify-write. The single-tasklet fold is the common case and keeps
    # the graph closest to what it was; anything longer (a chain the frontend's
    # ANF left behind, possibly with a conflict resolution ALREADY on the write
    # that silently folds a stale value) goes through region composition.
    if resolution is None:
        combiner = _extract_combiner(edge, self_reads)
        if combiner is not None:
            _apply_conflict_resolution(state, edge, combiner, self_reads)
            location.reason = f'resolved into conflict resolution "{combiner}"'
            location.resolved = True
            return location

    composed = _compose_region(state, edge, self_reads)
    if composed is None:
        location.reason = (
            "the read-modify-write does not reduce to a combiner over the element and a single contribution"
        )
        return location

    _apply_composed_resolution(state, edge, composed)
    location.reason = f'resolved into conflict resolution "{composed.combiner}"'
    location.resolved = True
    location.order_independent = composed.order_independent
    return location


def _writes_constant(edge: MultiConnectorEdge[Memlet]) -> bool:
    """Whether a tasklet writes a literal, so that all iterations write the same value."""
    if not isinstance(edge.src, nodes.Tasklet) or edge.src.in_connectors:
        return False
    expression = _single_output_expression(edge.src)
    return expression is not None and not _names(expression)


def _self_reads(
    state: SDFGState, edge: MultiConnectorEdge[Memlet], data_name: str, subset: str
) -> list[MultiConnectorEdge[Memlet]]:
    """
    The edges that read the same element this write targets and feed the value
    being written, within the same parallel scope.

    This is the "dependent region" of the write: following the dataflow
    backwards from the writer catches a self-read wherever it sits, including
    one hoisted into an earlier tasklet of the same scope.
    """
    reads: list[MultiConnectorEdge[Memlet]] = []
    visited: set[int] = set()
    frontier: list[nodes.Node] = [edge.src]
    while frontier:
        node = frontier.pop()
        if id(node) in visited:
            continue
        visited.add(id(node))
        if isinstance(node, nodes.NestedSDFG) and node is edge.src:
            # A nested SDFG is not opaque: it reads and writes whole
            # containers through connectors, but only some of its outputs
            # actually depend on a given input. Asking the inner graph avoids
            # reporting a read that merely sits in the same body as the write
            # (a dead self-read the frontend leaves for DCE, for instance).
            for in_edge in state.in_edges(node):
                if in_edge.data.data != data_name or in_edge.dst_conn is None:
                    continue
                read_subset = in_edge.data.get_src_subset(in_edge, state) or in_edge.data.subset
                if read_subset is None or str(read_subset) != subset:
                    continue
                if _depends_within(node.sdfg, in_edge.dst_conn, edge.src_conn):
                    reads.append(in_edge)
            continue
        for in_edge in state.in_edges(node):
            if isinstance(in_edge.src, nodes.EntryNode):
                # Reads entering the scope from outside: follow the memlet to
                # its origin to see what container it names.
                path = state.memlet_path(in_edge)
                source = path[0].src
                if isinstance(source, nodes.AccessNode) and source.data == data_name:
                    read_subset = in_edge.data.get_src_subset(in_edge, state) or in_edge.data.subset
                    if read_subset is not None and str(read_subset) == subset:
                        reads.append(in_edge)
                continue
            if isinstance(in_edge.src, nodes.AccessNode):
                if in_edge.src.data == data_name:
                    read_subset = in_edge.data.get_src_subset(in_edge, state) or in_edge.data.subset
                    if read_subset is not None and str(read_subset) == subset:
                        reads.append(in_edge)
                    continue
                frontier.append(in_edge.src)
                continue
            frontier.append(in_edge.src)
    return reads


def _resolve_inside(
    node: nodes.NestedSDFG, connector: str | None, location: ConflictReport, aliased: set[str]
) -> ConflictReport | None:
    """
    Resolve a conflicting write that a nested SDFG produces, from inside it.

    Whether the write collides is a question about the ENCLOSING scopes, which
    are only visible outside; what the write actually is — a plain overwrite, a
    fold, a chain with a hoisted self-read — is only visible inside. So the
    caller decides the first and delegates the second here, running the same
    classification on the inner write edges. The conflict resolution installed
    inside reaches the outer edges through memlet propagation.

    A frontend's accumulation lands in exactly this shape whenever the map body
    became a nested SDFG, which is why resolving it here is the prerequisite
    for a frontend not having to decide conflicts itself.
    """
    if connector is None:
        return location
    inner_sdfg = node.sdfg
    reports: list[ConflictReport] = []
    writes_constants = False
    for inner_state in inner_sdfg.states():
        for access in inner_state.data_nodes():
            if access.data != connector:
                continue
            for in_edge in list(inner_state.in_edges(access)):
                if in_edge.data.is_empty():
                    continue
                inner = inner_state.memlet_path(in_edge)[0]
                if isinstance(inner.src, nodes.EntryNode):
                    continue
                report = _classify_and_resolve(inner_state, inner, inner_sdfg, aliased)
                if report is not None:
                    reports.append(report)
                elif _writes_constant(inner):
                    writes_constants = True
    if not reports and writes_constants:
        return None
    if not reports:
        # Nothing recognizable in there: report the write as the caller saw it.
        location.reason = (
            "concurrent iterations write the same element from inside a nested SDFG, and "
            "the update was not recognizable there"
        )
        return location
    if all(report.resolved for report in reports):
        location.resolved = True
        location.order_independent = all(report.order_independent for report in reports)
        location.reason = "; ".join(sorted({report.reason for report in reports}))
        return location
    unresolved = [report for report in reports if not report.resolved]
    location.reason = "; ".join(sorted({report.reason for report in unresolved}))
    location.decidable = all(report.decidable for report in unresolved)
    location.updates_element = any(report.updates_element for report in unresolved)
    return location


def _reference_targets(sdfg: SDFG, known: dict[SDFG, set[str]]) -> set[str]:
    """
    Containers that some :class:`~dace.data.Reference` in the SDFG is pointed
    at (the source of an edge into a ``'set'`` connector).

    A write to one of these may be aliased by a write through the reference,
    which names a different container entirely -- so name-based matching, which
    everything in this pass relies on, does not hold for them.

    :param sdfg: The SDFG, whose nested SDFGs are included.
    :param known: The results for other SDFGs, to which this function adds the ones it computes.
    :return: The names of the containers.
    """
    if sdfg in known:
        return known[sdfg]
    targets: set[str] = set()
    for state in sdfg.states():
        for edge in state.edges():
            if edge.dst_conn == "set" and edge.data.data is not None:
                targets.add(edge.data.data)
        for node in state.nodes():
            if isinstance(node, nodes.NestedSDFG) and node.sdfg:
                targets |= _reference_targets(node.sdfg, known)
    known[sdfg] = targets
    return targets


def _partitions(subset, params: set[str], ranges: dict[str, tuple | None] | None = None) -> bool:
    """
    Whether a write subset touches a distinct element in every iteration of the
    enclosing parallel scopes.

    Varying with every parameter is necessary but not sufficient: the index
    expression has to be injective over the COMBINED iteration domain.
    ``A[2*i:2*i+3] += 1`` lowers to the single-element write ``A[__i0 + 2*i]``
    over ``i`` and the inner ``__i0`` in [0,3); each parameter separates on its
    own, yet ``(i=0, __i0=2)`` and ``(i=1, __i0=0)`` both write index 2. Where
    the parameters' ranges are known and each of them indexes exactly one
    dimension, that dimension is checked for injectivity outright
    (:func:`_separates`); otherwise -- a parameter spread over several
    dimensions (``A[i, i]``), or a range that is not available -- only the
    necessary condition is checked, as before.

    :param subset: The subset written.
    :param params: The enclosing parallel scopes' parameters.
    :param ranges: Those parameters' ranges, where known.
    :return: True if distinct iterations are known to write distinct elements.
    """
    free_symbols = {str(symbol) for symbol in subset.free_symbols}
    if not all(param in free_symbols for param in params):
        return False
    if not ranges:
        return True

    # Which dimension each parameter indexes. A parameter that reaches more than
    # one dimension is left to the caller's necessary condition above.
    dimensions: dict[str, list[int]] = {param: [] for param in params}
    for index, dimension in enumerate(subset):
        names = {str(symbol) for element in dimension for symbol in symbolic.pystr_to_symbolic(element).free_symbols}
        for param in names & params:
            dimensions[param].append(index)
    if any(len(indices) != 1 for indices in dimensions.values()):
        return True

    per_dimension: dict[int, set[str]] = {}
    for param, (index,) in ((param, indices) for param, indices in dimensions.items()):
        per_dimension.setdefault(index, set()).add(param)
    return all(_separates(subset[index], together, ranges) for index, together in per_dimension.items())


def _separates(dimension, params: set[str], ranges: dict[str, tuple | None]) -> bool:
    """
    Whether one dimension of a write subset takes a distinct value in every
    iteration of the parameters indexing it.

    The written extent of the dimension is affine in those parameters,
    ``base + sum(coefficient * param)``. Ordering the terms by the granularity
    at which they move (``|coefficient| * step``), each term separates the
    iterations the finer terms cannot only if it moves further than everything
    below it spans in total -- the same reason a positional number system does
    not alias. ``__i0 + 2*i`` fails it: ``i`` moves by 2, while ``__i0`` already
    spans 2.

    Anything not decidable this way -- a non-affine index, a symbolic
    coefficient or bound, an unknown range -- answers False, which costs a
    conflict resolution that may not have been needed rather than missing one
    that was.

    :param dimension: The dimension's ``(begin, end, step)`` range.
    :param params: The parameters indexing it.
    :param ranges: Every parameter's own ``(begin, end, step)`` range.
    :return: True if the dimension is known to separate the iterations.
    """
    begin, end, _ = dimension
    try:
        begin, end = symbolic.equalize_symbols(symbolic.pystr_to_symbolic(begin), symbolic.pystr_to_symbolic(end))
        if symbolic.simplify(end - begin) != 0:
            return False  # Writes a whole window per iteration, not one element

        # Symbols of the same name but different types are not equal, so use the ones of the expression
        symbols = {symbol.name: symbol for symbol in begin.free_symbols}
        terms = []
        for param in params:
            parameter_range = ranges.get(param)
            if parameter_range is None:
                return False
            symbol = symbols[param]
            coefficient = symbolic.simplify(begin.diff(symbol))
            if coefficient.free_symbols or symbolic.simplify(begin.diff(symbol, 2)) != 0:
                return False  # Not affine in this parameter, or a symbolic weight
            lower, upper, step = (symbolic.simplify(value) for value in parameter_range)
            span = symbolic.simplify(abs(coefficient) * (upper - lower))
            granularity = symbolic.simplify(abs(coefficient) * step)
            if granularity == 0:
                return False
            terms.append((granularity, span))
    except (AttributeError, TypeError, ValueError):
        # An index sympy will not do arithmetic on: a runtime negative index
        # carries a comparison (``py_mod``'s ``i < 0``) into the subset, and a
        # relational has no derivative. Undecidable, which answers False.
        return False

    covered = 0
    for granularity, span in sorted(terms, key=lambda term: (symbolic.issymbolic(term[0]), str(term[0]))):
        if not (symbolic.simplify(granularity - covered) > 0) == True:  # noqa: E712 -- sympy tri-state
            return False
        covered = symbolic.simplify(covered + span)
    return True


def _nested_write_subsets(node: nodes.Node, connector: str | None) -> list:
    """
    The subsets a nested SDFG writes to the container behind one of its output
    connectors, as seen from the inside — where the enclosing map's parameters
    are in scope, so a per-iteration write is recognizable as one.

    Read off the INNERMOST edge of each write path, for the same reason
    :func:`_conflicting_writes` does: the edge arriving at the access node has
    already been widened to the inner scope's whole range (or is still a
    whole-array placeholder), which is exactly the information this function
    exists to look past.
    """
    if not isinstance(node, nodes.NestedSDFG) or connector is None:
        return []
    result = []
    for state in node.sdfg.states():
        for access in state.data_nodes():
            if access.data != connector:
                continue
            for in_edge in state.in_edges(access):
                if in_edge.data.is_empty():
                    continue
                result.extend(_write_subsets(state.memlet_path(in_edge)[0], state))
    return result


def _write_subsets(edge: MultiConnectorEdge[Memlet], state: SDFGState) -> list:
    """
    The subsets one write edge actually touches, in the written container's
    coordinates.

    Normally that is just the edge's own destination subset. The exception is a
    write arriving from a VIEW: the edge out of a view carries the view's whole
    window (``y -> a`` is ``a[0:10]`` no matter which element was written), so
    the per-iteration subset lives on the writes INTO the view and has to be
    composed back through the window to be comparable.
    """
    if isinstance(edge.src, nodes.AccessNode) and isinstance(state.sdfg.arrays.get(edge.src.data), data.View):
        through_view = _view_write_subsets(state, edge.src)
        if through_view:
            return through_view
    subset = edge.data.get_dst_subset(edge, state) or edge.data.subset
    return [subset] if subset is not None else []


def _view_write_subsets(state: SDFGState, view: nodes.AccessNode) -> list:
    """
    The subsets written through a view, expressed in the viewed container's
    coordinates.

    A view node has two kinds of incoming edge: the one naming another
    container is the window it looks through, and the ones naming the view
    itself are the writes into it. Composing the second through the first gives
    the element the write really lands on (``y[__i0]`` through ``a[0:10]`` is
    ``a[__i0]``). Views may chain, so a window that is itself a view recurses.
    """
    window = None
    writes = []
    for edge in state.in_edges(view):
        if edge.data.is_empty():
            continue
        if edge.data.data is not None and edge.data.data != view.data:
            window = edge.data.get_src_subset(edge, state) or edge.data.subset
            if isinstance(edge.src, nodes.AccessNode) and isinstance(state.sdfg.arrays.get(edge.src.data), data.View):
                # A chained view: resolve this window in ITS source first.
                outer = _view_write_subsets(state, edge.src)
                if len(outer) == 1:
                    window = outer[0]
        else:
            subset = edge.data.get_dst_subset(edge, state) or edge.data.subset
            if subset is not None:
                writes.append(subset)
    if window is None:
        return writes
    result = []
    for subset in writes:
        try:
            result.append(window.compose(subset))
        except (TypeError, ValueError, NotImplementedError):
            # Not composable (mismatched dimensionality, a non-Range subset):
            # the write subset alone still names every symbol the composition
            # would, which is all the partition test reads.
            result.append(subset)
    return result


def _writes_through_pointer(edge: MultiConnectorEdge[Memlet]) -> bool:
    """
    Whether a write goes through a whole-array POINTER connector, which means
    the element it targets is chosen by the tasklet's own code
    (``__arr[__ind0] = __val0``, the shape a frontend emits for a scatter).

    The memlet then names the whole container, so nothing in the graph says
    which element each iteration writes: a collision can be neither proved nor
    ruled out.
    """
    if not isinstance(edge.src, nodes.Tasklet) or edge.src_conn is None:
        return False
    return isinstance(edge.src.out_connectors.get(edge.src_conn), dtypes.pointer)


def _writes_somewhere_in(edge: MultiConnectorEdge[Memlet], state: SDFGState) -> bool:
    """
    Whether a write touches FEWER elements than its subset spans — the
    signature of "somewhere in here", which is how a scatter through an index
    array is expressed (subset ``A[0:N]``, volume 1).

    Such a memlet deliberately does not say which element is written, so a
    collision depends on the index values and cannot be settled statically.
    """
    subset = edge.data.get_dst_subset(edge, state) or edge.data.subset
    if subset is None or edge.data.volume is None:
        return False
    try:
        return bool(subset.num_elements() > edge.data.volume > 0)
    except TypeError:
        return False  # Symbolic comparison with no definite answer


def _nested_write_wcr(node: nodes.Node, connector: str | None) -> str | None:
    """
    The conflict resolution a nested SDFG applies to the container behind one
    of its output connectors, or None when it applies none.

    A write inside a map body emitted as a nested SDFG carries its conflict
    resolution on the inner edge. The connector edge only gains it when memlet
    propagation runs, so reading it from the inside makes this pass independent
    of whether propagation has happened yet.
    """
    if not isinstance(node, nodes.NestedSDFG) or connector is None:
        return None
    resolutions = {
        in_edge.data.wcr
        for state in node.sdfg.states()
        for access in state.data_nodes()
        if access.data == connector
        for in_edge in state.in_edges(access)
    }
    if len(resolutions) != 1:
        return None  # No writes, or an inconsistent mix: do not assume
    return next(iter(resolutions))


def _depends_within(sdfg: SDFG, source: str, target: str) -> bool:
    """
    Whether the value written to ``target`` inside an SDFG depends on the value
    read from ``source``.

    Asking plain container reachability is not enough when the two names are
    the same one (an input and an output connector for the same container, the
    read-modify-write shape this pass exists for). So the question is asked of
    what the writers of ``target`` actually consume: their direct inputs, and
    whether ``source`` reaches any of those.

    The traversal ignores state order, which over-approximates dependence — the
    safe direction, since missing one would let a genuine race pass unreported.
    """
    dependencies: dict[str, set[str]] = {}
    consumed_by_writers: set[str] = set()
    for state in sdfg.states():
        for node in state.nodes():
            if isinstance(node, nodes.AccessNode):
                for edge in state.out_edges(node):
                    if isinstance(edge.dst, nodes.AccessNode):
                        dependencies.setdefault(node.data, set()).add(edge.dst.data)
                        if edge.dst.data == target:
                            consumed_by_writers.add(node.data)
                continue
            written = {edge.data.data for edge in state.out_edges(node) if edge.data.data is not None}
            read = {edge.data.data for edge in state.in_edges(node) if edge.data.data is not None}
            for name in read:
                dependencies.setdefault(name, set()).update(written)
            if target in written:
                consumed_by_writers.update(read)

    if source in consumed_by_writers:
        return True  # A direct read-modify-write of the same container

    frontier = [source]
    seen: set[str] = set()
    while frontier:
        name = frontier.pop()
        if name in seen:
            continue
        seen.add(name)
        if name in consumed_by_writers:
            return True
        frontier.extend(dependencies.get(name, ()))
    return False


#: Placeholder names used while composing a read-modify-write region: the
#: element's current value, and the value each iteration contributes.
_ACCUMULATOR = "__wcr_x"
_CONTRIBUTION = "__wcr_y"


@dataclass
class ComposedUpdate:
    """A read-modify-write region reduced to a single conflict resolution."""

    combiner: str
    """The conflict-resolution lambda, over (element value, contribution)."""
    contribution: str
    """Tasklet expression computing what one iteration contributes."""
    inputs: list[tuple[str, MultiConnectorEdge[Memlet]]]
    """(connector name, edge) for each value the contribution reads."""
    region: list[nodes.Node]
    """The nodes the region occupied, to be replaced."""
    order_independent: bool
    """Whether applying the combiner in any order gives the same result."""


def _compose_region(
    state: SDFGState, edge: MultiConnectorEdge[Memlet], self_reads: list[MultiConnectorEdge[Memlet]]
) -> ComposedUpdate | None:
    """
    Reduce a whole read-modify-write region to one conflict resolution.

    The region is the chain of tasklets feeding the write. Inlining it gives
    the new value as an expression over the element's current value and the
    iteration's other inputs; folding the write's EXISTING conflict resolution
    into that expression (if it has one) gives the total update. Rewriting the
    total as ``f(element, contribution)`` is what makes it expressible as a
    single atomic update.

    This is what a per-statement marker cannot do: after ANF the self-read sits
    in an earlier tasklet, so the frontend sees a plain accumulation and emits
    a conflict resolution that folds a STALE value — correct-looking and
    silently wrong. Here the whole region is visible at once.

    :return: The composed update, or None if the region is not a chain of
             single-expression tasklets, or its total does not factor into a
             combiner over one contribution.
    """
    if not isinstance(edge.src, nodes.Tasklet):
        return None
    region: list[nodes.Node] = []
    inputs: list[tuple[str, MultiConnectorEdge[Memlet]]] = []
    consumed: set[int] = set()
    value = _inline_producer(state, edge.src, self_reads, region, inputs, consumed)
    if value is None:
        return None

    # Safety: every self-read must have been inlined into the expression. If
    # one is still out there -- feeding a node the inliner could not absorb --
    # the composed update would silently omit it, which is exactly the
    # miscompilation this pass exists to catch. Report instead.
    if len(consumed) != len(self_reads) or _ACCUMULATOR not in _names(value):
        return None

    total = value
    if edge.data.wcr is not None:
        total = _fold_existing_wcr(edge.data.wcr, value)
        if total is None:
            return None

    symbol_types = state.symbols_defined_at(edge.src)
    symbol_types |= {name: state.sdfg.arrays[source.data.data].dtype for name, source in inputs}
    symbol_types[_ACCUMULATOR] = state.sdfg.arrays[edge.data.data].dtype
    factored = _factor_contribution(_regroup_chain(total, symbol_types))
    if factored is None:
        return None
    total, contribution = factored

    total = _canonical_operand_order(total)
    renamed = _substitute(total, {_ACCUMULATOR: ast.Name("x"), _CONTRIBUTION: ast.Name("y")})
    combiner = f"lambda x, y: {ast.unparse(renamed)}"
    return ComposedUpdate(
        combiner=combiner,
        contribution=ast.unparse(contribution),
        inputs=inputs,
        region=region,
        order_independent=_is_order_independent(total),
    )


def _inline_producer(
    state: SDFGState,
    tasklet: nodes.Tasklet,
    self_reads: list[MultiConnectorEdge[Memlet]],
    region: list[nodes.Node],
    inputs: list[tuple[str, MultiConnectorEdge[Memlet]]],
    consumed: set[int],
) -> ast.expr | None:
    """
    The expression a tasklet produces, with its inputs inlined: the element's
    own value becomes :data:`_ACCUMULATOR`, a value produced by another tasklet
    of the region is inlined recursively, and anything else becomes an input of
    the composed contribution.
    """
    expression = _single_output_expression(tasklet)
    if expression is None:
        return None
    region.append(tasklet)

    substitutions: dict[str, ast.expr] = {}
    for in_edge in state.in_edges(tasklet):
        if in_edge.dst_conn is None:
            continue
        if any(read is in_edge for read in self_reads):
            consumed.add(id(in_edge))
            substitutions[in_edge.dst_conn] = ast.Name(id=_ACCUMULATOR, ctx=ast.Load())
            continue
        producer = _region_producer(state, in_edge)
        if producer is not None:
            inlined = _inline_producer(state, producer, self_reads, region, inputs, consumed)
            if inlined is None:
                return None
            substitutions[in_edge.dst_conn] = inlined
            continue
        name = f"__wcr_in{len(inputs)}"
        inputs.append((name, in_edge))
        substitutions[in_edge.dst_conn] = ast.Name(id=name, ctx=ast.Load())
    return _substitute(expression, substitutions)


def _region_producer(state: SDFGState, in_edge: MultiConnectorEdge[Memlet]) -> nodes.Tasklet | None:
    """
    The tasklet that produced this input, when it belongs to the same region: a
    transient access node written by exactly one tasklet in the same scope, and
    read only here.

    Requiring a single reader keeps the rewrite local — inlining a value that
    something else also consumes would leave that consumer without a producer.
    """
    if not isinstance(in_edge.src, nodes.AccessNode):
        return None
    access = in_edge.src
    if state.in_degree(access) != 1:
        return None
    # Other consumers are tolerated only when they are the scope exit: a
    # frontend routes a staging temporary out of the scope even when nothing
    # outside reads it, and that dead write must not block the rewrite.
    others = [out for out in state.out_edges(access) if out is not in_edge]
    if any(not isinstance(out.dst, nodes.ExitNode) for out in others):
        return None
    producer_edge = next(iter(state.in_edges(access)))
    if not isinstance(producer_edge.src, nodes.Tasklet):
        return None
    if state.entry_node(producer_edge.src) is not state.entry_node(in_edge.dst):
        return None
    return producer_edge.src


def _fold_existing_wcr(wcr: str, value: ast.expr) -> ast.expr | None:
    """
    Apply a write's existing conflict resolution to the value the region
    produces: the memory already holds the element, so the effective update is
    ``wcr(element, value)``.
    """
    try:
        parsed = ast.parse(wcr, mode="eval").body
    except SyntaxError:
        return None
    if not isinstance(parsed, ast.Lambda) or len(parsed.args.args) != 2:
        return None
    accumulator, contribution = (argument.arg for argument in parsed.args.args)
    return _substitute(
        parsed.body,
        {
            accumulator: ast.Name(id=_ACCUMULATOR, ctx=ast.Load()),
            contribution: value,
        },
    )


def _regroup_chain(total: ast.expr, symbol_types: dict[str, dtypes.typeclass]) -> ast.expr:
    """
    Collects the operands of a chain of one associative operation, so that they become a single contribution:
    ``(x + a) - b`` becomes ``x + (a - b)``, and ``max(max(x, a), b)`` becomes ``max(x, max(a, b))``.

    Every operand is converted to the type of the entire expression, in which Python would compute the chain. Otherwise,
    ``a + b`` could overflow if the element has a larger type.

    :param total: The new value of the element.
    :param symbol_types: The types of all names in the expression.
    :return: The regrouped expression, or the same expression if it is not such a chain.
    """
    result_type = type_inference.infer_expr_type(total, symbol_types)
    element_type = symbol_types[_ACCUMULATOR]
    if not isinstance(result_type, dtypes.typeclass):
        return total

    def _without_cast(node: ast.expr) -> ast.expr:
        """Removes conversions of the element, which only affect rounding if the kind of number stays the same."""
        if isinstance(node, ast.Call) and len(node.args) == 1 and _ACCUMULATOR in _names(node):
            is_cast = isinstance(node.func, ast.Attribute) and node.func.attr in dtypes.TYPECLASS_STRINGS
            if is_cast and _is_integral(result_type) == _is_integral(element_type):
                return _without_cast(node.args[0])
        return node

    def _operands(node: ast.expr, is_added: bool = True) -> list[tuple[ast.expr, bool]]:
        """The operands of the chain, and whether each one is added (or multiplied, etc.) or subtracted."""
        node = _without_cast(node)
        if _ACCUMULATOR in _names(node):
            if isinstance(node, ast.Call) and _function_name(node) == function and function is not None:
                return [operand for argument in node.args for operand in _operands(argument)]
            if isinstance(node, ast.BinOp) and isinstance(node.op, operators):
                right_is_added = is_added != isinstance(node.op, ast.Sub)
                return _operands(node.left, is_added) + _operands(node.right, right_is_added)
        return [(node, is_added)]

    def _combine(left: ast.expr, right: ast.expr, is_added: bool = True) -> ast.expr:
        if function is not None:
            return ast.Call(func=ast.Name(id=function, ctx=ast.Load()), args=[left, right], keywords=[])
        return ast.BinOp(left=left, op=operators[0]() if is_added else ast.Sub(), right=right)

    def _converted(node: ast.expr) -> ast.expr:
        if type_inference.infer_expr_type(node, symbol_types) == result_type:
            return node
        return ast.Call(func=ast.parse(f"dace.{result_type.to_string()}", mode="eval").body, args=[node], keywords=[])

    total = _without_cast(total)
    function, operators = None, ()
    if isinstance(total, ast.Call) and _function_name(total) in WCR_CALL_COMBINERS and not total.keywords:
        function = _function_name(total)
    elif isinstance(total, ast.BinOp) and isinstance(total.op, (ast.Add, ast.Sub)):
        operators = (ast.Add, ast.Sub)
    elif isinstance(total, ast.BinOp) and isinstance(total.op, astutils.COMMUTATIVE_OPERATORS):
        operators = (type(total.op),)
    else:
        return total

    operands = _operands(total)
    elements = [node for node, is_added in operands if is_added and ast.unparse(node) == _ACCUMULATOR]
    others = [(node, is_added) for node, is_added in operands if _ACCUMULATOR not in _names(node)]
    if len(elements) != 1 or len(operands) != len(others) + 1 or not others:
        return total
    others.sort(key=lambda operand: not operand[1])  # Begin with an operand that is added
    contribution, is_added = _converted(others[0][0]), others[0][1]
    for node, other_is_added in others[1:]:
        contribution = _combine(contribution, _converted(node), other_is_added == is_added)
    return ast.fix_missing_locations(_combine(elements[0], contribution, is_added))


def _function_name(call: ast.Call) -> str | None:
    return call.func.id if isinstance(call.func, ast.Name) else None


def _is_integral(dtype: dtypes.typeclass) -> bool:
    return dtype in dtypes.INTEGER_TYPES


def _factor_contribution(total: ast.expr) -> tuple[ast.expr, ast.expr] | None:
    """
    Rewrite an update expression as a combiner over the element and ONE
    contribution: every maximal subexpression that does not read the element
    must be the same one, which then becomes :data:`_CONTRIBUTION`.

    ``x + (x + a)`` factors (the only element-free subexpression is ``a``);
    ``x * a + b`` does not, since a single contribution cannot stand for both.
    """
    subtrees: list[ast.expr] = []

    def collect(node: ast.expr) -> None:
        if _ACCUMULATOR not in _names(node):
            subtrees.append(node)
            return
        if isinstance(node, ast.Call):
            # Only the arguments are operands: the callee is part of the
            # combiner itself, and counting ``max`` as a contribution would
            # make ``max(x, a)`` look like it had two of them.
            children = list(node.args) + [keyword.value for keyword in node.keywords]
        else:
            children = [child for child in ast.iter_child_nodes(node) if isinstance(child, ast.expr)]
        for child in children:
            collect(child)

    collect(total)
    distinct = {ast.unparse(subtree) for subtree in subtrees}
    if len(distinct) != 1:
        return None
    contribution = subtrees[0]
    replacement = ast.Name(id=_CONTRIBUTION, ctx=ast.Load())
    source = ast.unparse(contribution)

    class _Replacer(ast.NodeTransformer):
        def visit(self, node):
            if isinstance(node, ast.expr) and ast.unparse(node) == source:
                return replacement
            return super().generic_visit(node)

    return ast.fix_missing_locations(_Replacer().visit(total)), contribution


def _canonical_operand_order(total: ast.expr) -> ast.expr:
    """
    Put the element first in a commutative combiner, so that ``min(A[i], b[0])``
    and ``min(b[0], A[i])`` produce the same conflict resolution rather than
    two spellings of it. Only reorders where the operator commutes, so the
    meaning is untouched.
    """
    if isinstance(total, ast.Call) and isinstance(total.func, ast.Name):
        if total.func.id in WCR_CALL_COMBINERS and len(total.args) == 2:
            if ast.unparse(total.args[0]) == _CONTRIBUTION and ast.unparse(total.args[1]) == _ACCUMULATOR:
                total.args.reverse()
    elif isinstance(total, ast.BinOp) and isinstance(total.op, astutils.COMMUTATIVE_OPERATORS):
        if ast.unparse(total.left) == _CONTRIBUTION and ast.unparse(total.right) == _ACCUMULATOR:
            total.left, total.right = total.right, total.left
    return total


def _is_order_independent(total: ast.expr) -> bool:
    """
    Whether applying an update in any order yields the same result:
    ``f(f(x, a), b) == f(f(x, b), a)``.

    Only the shapes the policy tables vouch for qualify. Everything else is
    still emitted — an atomic update is strictly better than a racing one — but
    the caller says out loud that the result depends on the order.
    """
    if isinstance(total, ast.BinOp) and type(total.op) in WCR_OPERATORS:
        left, right = ast.unparse(total.left), ast.unparse(total.right)
        if left == _ACCUMULATOR and right == _CONTRIBUTION:
            # Folding the accumulator on the left is what the table vouches
            # for: (x OP a) OP b == (x OP b) OP a.
            return True
        # The other order only folds for a commutative operator: ``y - x`` is
        # "contribution minus element", which does not accumulate at all.
        return left == _CONTRIBUTION and right == _ACCUMULATOR and isinstance(total.op, astutils.COMMUTATIVE_OPERATORS)
    if isinstance(total, ast.Call) and isinstance(total.func, ast.Name):
        if total.func.id not in WCR_CALL_COMBINERS or len(total.args) != 2:
            return False
        return {ast.unparse(argument) for argument in total.args} == {_ACCUMULATOR, _CONTRIBUTION}
    return False


def _substitute(expression: ast.expr, substitutions: dict[str, ast.expr]) -> ast.expr:
    """Returns a copy of an expression, in which names are replaced by expressions."""
    return astutils.ASTFindReplace(substitutions).visit(astutils.copy_tree(expression))


def _apply_composed_resolution(state: SDFGState, edge: MultiConnectorEdge[Memlet], composed: ComposedUpdate) -> None:
    """
    Turn a read-modify-write region into a conflict-resolved write: the writing
    tasklet computes only the contribution, and the composed combiner goes on
    the write path.

    The rest of the region is left in place rather than deleted. It no longer
    feeds the write, so it is dead code that dead-dataflow elimination removes
    — and leaving it avoids surgery on scope connectivity, which is easy to get
    subtly wrong and impossible to notice until code generation.
    """
    writer: nodes.Tasklet = edge.src
    scope = state.entry_node(writer)
    # Sources the contribution still needs must survive the teardown below,
    # connectors included -- pruning one and re-attaching to it would leave the
    # edge pointing at a connector that no longer exists.
    reused = {(id(source_edge.src), source_edge.src_conn) for _, source_edge in composed.inputs}
    # Drop what the contribution does not need first, while the edges it does
    # need still hold the writer inside its scope: pruning walks the scope dict
    # outwards, and a writer with no incoming edge at all is exactly what makes
    # that dict underivable.
    keep = [in_edge for in_edge in state.in_edges(writer) if (id(in_edge.src), in_edge.src_conn) in reused]
    for in_edge in list(state.in_edges(writer)):
        if (id(in_edge.src), in_edge.src_conn) in reused:
            continue
        state.remove_edge(in_edge)
        _prune_dangling_read(state, in_edge)
    for in_edge in keep:
        state.remove_edge(in_edge)
    for connector in list(writer.in_connectors):
        writer.remove_in_connector(connector)

    for name, source_edge in composed.inputs:
        writer.add_in_connector(name)
        state.add_edge(source_edge.src, source_edge.src_conn, writer, name, copy.deepcopy(source_edge.data))

    output = next(iter(writer.out_connectors))
    writer.code.code = ast.parse(f"{output} = {composed.contribution}").body

    for path_edge in state.memlet_path(edge):
        path_edge.data.wcr = composed.combiner

    _keep_inside_scope(state, writer, scope)


def _keep_inside_scope(state: SDFGState, node: nodes.Node, scope: nodes.EntryNode | None) -> None:
    """
    Re-attach a node that dropping its self-read left with no incoming edge.

    A node inside a scope must be reachable from the scope entry. With
    in-degree zero it is a graph-level source node instead, so ``scope_dict()``
    never places it inside the scope and gives up ("Leftover nodes in queue"),
    taking memlet propagation and code generation down with it. This is not
    hypothetical for an accumulation whose only input was the accumulator:
    ``A[0] += 1`` inside a map contributes a constant, so folding the read into
    the conflict resolution leaves the tasklet with nothing feeding it.

    An empty (control-only) edge restores the containment without reintroducing
    the read the resolution just removed.

    :param state: The state holding the node.
    :param node: The node whose reads were dropped.
    :param scope: The node's enclosing scope entry, read BEFORE the edges were
                  removed, or None if it was at state level (nothing to do).
    """
    if scope is None or state.in_degree(node) > 0:
        return
    state.add_nedge(scope, node, Memlet())


def _extract_combiner(edge: MultiConnectorEdge[Memlet], self_reads: list[MultiConnectorEdge[Memlet]]) -> str | None:
    """
    The conflict-resolution lambda equivalent to a read-modify-write, or None
    when the region does not reduce to one.

    Recognized shape: a single tasklet computing ``__out = <self> OP <other>``
    (or ``__out = f(<self>, <other>)`` for an order-independent ``f``), reading
    the element exactly once. Anything else — several self-reads, a longer
    chain of tasklets, a non-single-expression body — is left to the caller to
    report, since silently guessing a combiner would be a miscompilation.
    """
    writer = edge.src
    if not isinstance(writer, nodes.Tasklet) or len(self_reads) != 1:
        return None
    read = self_reads[0]
    if read.dst is not writer or read.dst_conn is None:
        return None  # The self-read feeds an earlier node, not this tasklet
    expression = _single_output_expression(writer)
    if expression is None:
        return None
    return _combiner_of(expression, read.dst_conn)


def _single_output_expression(tasklet: nodes.Tasklet) -> ast.expr | None:
    """The right-hand side of a tasklet whose body is one assignment to its one
    output connector, or None."""
    if tasklet.language != dtypes.Language.Python or len(tasklet.out_connectors) != 1:
        return None
    try:
        body = ast.parse(tasklet.code.as_string).body
    except SyntaxError:
        return None
    if len(body) != 1 or not isinstance(body[0], ast.Assign) or len(body[0].targets) != 1:
        return None
    target = body[0].targets[0]
    if not isinstance(target, ast.Name) or target.id not in tasklet.out_connectors:
        return None
    return body[0].value


def _combiner_of(expression: ast.expr, accumulator: str) -> str | None:
    """
    The conflict-resolution lambda for ``expression``, where ``accumulator``
    names the connector holding the element's current value.

    Both operand orders are accepted for a commutative operator; for a
    non-commutative one the accumulator must be on the left, which is the only
    position that folds (``x = x - a`` accumulates, ``x = a - x`` does not).
    """
    if isinstance(expression, ast.BinOp):
        symbol = WCR_OPERATORS.get(type(expression.op))
        if symbol is None:
            return None
        if _names(expression.left) == {accumulator} and accumulator not in _names(expression.right):
            return f"lambda x, y: x {symbol} y"
        commutative = isinstance(expression.op, astutils.COMMUTATIVE_OPERATORS)
        if commutative and _names(expression.right) == {accumulator} and accumulator not in _names(expression.left):
            return f"lambda x, y: x {symbol} y"
        return None
    if isinstance(expression, ast.Call) and isinstance(expression.func, ast.Name):
        if expression.func.id not in WCR_CALL_COMBINERS or len(expression.args) != 2 or expression.keywords:
            return None
        left, right = expression.args
        if _names(left) == {accumulator} and accumulator not in _names(right):
            return f"lambda x, y: {expression.func.id}(x, y)"
        if _names(right) == {accumulator} and accumulator not in _names(left):
            return f"lambda x, y: {expression.func.id}(x, y)"
    return None


def _names(expression: ast.expr) -> set[str]:
    """Every name read by an expression."""
    return {node.id for node in ast.walk(expression) if isinstance(node, ast.Name)}


def _apply_conflict_resolution(
    state: SDFGState, edge: MultiConnectorEdge[Memlet], combiner: str, self_reads: list[MultiConnectorEdge[Memlet]]
) -> None:
    """
    Rewrite a read-modify-write into a conflict-resolved write: the whole write
    path carries the combiner, the self-read is dropped, and the tasklet
    computes only the contribution.
    """
    read = self_reads[0]
    writer = edge.src
    accumulator = read.dst_conn
    # Captured before the teardown below: entry_node() reads the scope dict,
    # which an orphaned node is exactly what breaks.
    scope = state.entry_node(writer)

    for path_edge in state.memlet_path(edge):
        path_edge.data.wcr = combiner

    expression = _single_output_expression(writer)
    output = next(iter(writer.out_connectors))
    contribution = _contribution_of(expression, accumulator)
    writer.code.code = ast.parse(f"{output} = {contribution}").body

    # Drop the self-read: its connector is gone, and so is the path feeding it
    # (up to the scope entry, where other consumers may still need it).
    state.remove_edge(read)
    writer.remove_in_connector(accumulator)
    # Before pruning, which reads the scope dict as it unwinds and so needs the
    # graph well-formed again.
    _keep_inside_scope(state, writer, scope)
    _prune_dangling_read(state, read)


def _contribution_of(expression: ast.expr, accumulator: str) -> str:
    """The operand of a combiner expression that is NOT the accumulator: the
    value each iteration contributes."""
    if isinstance(expression, ast.BinOp):
        other = expression.right if _names(expression.left) == {accumulator} else expression.left
    else:  # Call form, validated by _combiner_of
        left, right = expression.args
        other = right if _names(left) == {accumulator} else left
    return ast.unparse(other)


def _prune_dangling_read(state: SDFGState, read: MultiConnectorEdge[Memlet]) -> None:
    """Remove the nodes and connectors that only existed to feed a self-read
    that conflict resolution made unnecessary."""
    source = read.src
    if isinstance(source, nodes.EntryNode):
        if read.src_conn is None:
            return
        if any(out.src_conn == read.src_conn for out in state.out_edges(source)):
            return  # Still feeding something else inside the scope
        incoming = [e for e in state.in_edges(source) if e.dst_conn == "IN_" + read.src_conn[4:]]
        scope = state.entry_node(source)
        source.remove_out_connector(read.src_conn)
        for in_edge in incoming:
            state.remove_edge(in_edge)
            source.remove_in_connector(in_edge.dst_conn)
            # Nested scopes unwind together: dropping the read can leave THIS
            # entry with nothing feeding it, and the recursion below reads the
            # scope dict, so repair it before descending.
            _keep_inside_scope(state, source, scope)
            # The read may have been routed through several enclosing scopes;
            # each one now has a connector pair with nothing behind it, which
            # memlet propagation trips over ("no internal edge for this
            # external connector"). Keep unwinding outwards.
            _prune_dangling_read(state, in_edge)
            _preserve_initialization_order(state, in_edge.src, source)
        return
    if isinstance(source, nodes.AccessNode) and state.degree(source) == 0:
        state.remove_node(source)


def _preserve_initialization_order(state: SDFGState, source: nodes.Node, entry: nodes.EntryNode) -> None:
    """
    Keep an accumulator's initialization ordered before the conflict-resolved
    write that now folds into it.

    Dropping the self-read removes the only path from the write that produced
    the element's starting value (``b[:] = 0`` before a ``+=`` map) to the scope
    that updates it. Both writes then sit in the same state with nothing
    ordering them, which is wrong twice over: the update may be scheduled before
    the initialization, and dead-dataflow elimination sees an access node no one
    reads and removes the initialization outright -- leaving the accumulation to
    fold into uninitialized memory, which reads as a nondeterministic garbage
    result rather than as a compile-time error.

    An empty (control-only) edge re-establishes the dependency without
    reintroducing the read: it carries no data, so the conflict resolution stays
    the sole updater of the element.
    """
    if not isinstance(source, nodes.AccessNode) or source not in state.nodes():
        return  # Already pruned as a node that only fed the self-read
    if state.in_degree(source) == 0:
        return  # Nothing wrote it here, so there is no order to preserve
    if any(edge.dst is entry and edge.data.is_empty() for edge in state.out_edges(source)):
        return  # Already ordered
    if source in state.bfs_nodes(entry):
        # The scope itself feeds this node (the conflict-resolved write lands on
        # the very node holding the initial value). It is already ordered, and
        # an edge back into the scope would close a cycle.
        return
    state.add_nedge(source, entry, Memlet())
