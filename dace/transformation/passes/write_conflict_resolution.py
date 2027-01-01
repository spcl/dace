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
- **reduction** — the written value combines the same element with one
  contribution, in an order that does not matter. The region feeding the write
  is composed into a single update expression, the self-read is dropped, and
  the write carries the equivalent conflict resolution
  (``b[i] (CR: Sum) = x``), which the code generator applies atomically.
  Composition sees the WHOLE region, so a self-read sitting in an earlier
  tasklet is folded in rather than dropped. An element is only reduced if all
  its concurrent updates use the same operation and nothing else in the scope
  reads it.
- **order-dependent write** — everything else: an overwrite
  (``out[0] = f(A[i])``), an update that does not commute
  (``b[0] = a[i] - b[0]``), or a write to an element that another iteration
  writes with another statement (``b[i] = x; b[i + 1] = y``). The innermost map
  whose iterations conflict becomes sequential, so that the result is the one
  of the equivalent loop.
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

Maps with a sequential schedule have no concurrent iterations, so their writes
are left alone.

The order-independence policy lives in :data:`WCR_OPERATORS` and
:data:`WCR_CALL_COMBINERS`: a combiner is order-independent only when
``f(f(x, a), b) == f(f(x, b), a)`` (apart from rounding), because conflict
resolution applies it in arbitrary thread order.
"""

import ast
import copy
import functools
import warnings
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import sympy

from dace import SDFG, SDFGState, data, dtypes, properties, symbolic
from dace.frontend import operations
from dace.frontend.python import astutils
from dace.memlet import Memlet
from dace.sdfg import nodes, type_inference
from dace.sdfg.analysis.intervals import Ranges, SignFacts, proven_nonnegative
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import LoopRegion
from dace.subsets import Range, Subset
from dace.transformation import pass_pipeline as ppl
from dace.transformation.interstate import loop_to_map
from dace.transformation.passes.analysis import loop_analysis

#: Binary operators that may become a conflict-resolution lambda, which applies updates in any order. ``-`` and ``/`` are
#: sums and products of the inverse. Other operators are not order-independent: ``(30 % 17) % 27 != (30 % 27) % 17`` and
#: ``5.0 // 0.4 // 1.5 != 5.0 // 1.5 // 0.4``.
WCR_OPERATORS: dict[type, str] = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.Div: "/",
    ast.BitOr: "|",
    ast.BitXor: "^",
    ast.BitAnd: "&",
}

#: The schedules of maps that can become sequential
_HOST_SCHEDULES = (dtypes.ScheduleType.Default, dtypes.ScheduleType.CPU_Multicore, dtypes.ScheduleType.CPU_Persistent)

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
    sequential: bool = False
    """Whether maps became sequential, so that the write happens in the order of the equivalent loop."""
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
class ResolveWriteConflicts(ppl.Pass):
    """
    Find writes that concurrent iterations of a parallel scope may aim at the
    same element, resolve the ones that are order-independent
    read-modify-writes into conflict-resolution edges, and run the maps around
    the others sequentially.

    See the module docstring for the classification and the policy tables.
    """

    CATEGORY: str = "Correctness"

    warn = properties.Property(
        dtype=bool, default=True, desc="Emit a UserWarning for each conflicting write without a conflict resolution"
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
                updates, reports = _related_accesses(state, nested_sdfg, conflicting, aliased)
                reports += [conflict.resolve(aliased) for conflict in conflicting]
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

        for report in unresolved + undecidable:
            if self.warn and report.sequential:
                warnings.warn(
                    f"Possible write conflict: {report}. The surrounding map runs sequentially, in the order of the "
                    f"equivalent loop, because its iterations cannot run in parallel.",
                    UserWarning,
                )
            elif self.warn and (report.decidable or report.updates_element):
                warnings.warn(
                    f"Possible write conflict: {report}. Concurrent iterations of the enclosing parallel scope can write "
                    f"the same element, so the generated code contains a data race.",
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


def _scopes_around(state: SDFGState, node: nodes.Node, until: nodes.EntryNode | None = None) -> list[nodes.EntryNode]:
    """The scopes around a node, from the innermost to the outermost, or to the one within ``until``."""
    scopes: list[nodes.EntryNode] = []
    entry = state.entry_node(node)
    while entry is not None and entry is not until:
        scopes.append(entry)
        entry = state.entry_node(entry)
    return scopes


def _concurrent(scopes: Sequence[nodes.EntryNode]) -> list[nodes.EntryNode]:
    """The scopes whose iterations may run at the same time."""
    return [
        scope
        for scope in scopes
        if scope.schedule != dtypes.ScheduleType.Sequential
        and not (isinstance(scope, nodes.MapEntry) and all(_is_single(each) for each in scope.map.range))
    ]


def _symbols_in(expressions: Iterable[symbolic.SymbolicType | None]) -> set[str]:
    """The names of all symbols in expressions."""
    return {str(symbol) for each in expressions for symbol in symbolic.free_symbols_and_functions(each)}


def _is_single(dimension: tuple) -> bool:
    """Whether a range has one element."""
    return symbolic.is_zero(dimension[1] - dimension[0])


def _run_in_order(scopes: Sequence[nodes.EntryNode], conflict: Callable[[list[nodes.EntryNode]], bool]) -> bool:
    """
    Gives maps a sequential schedule, such that no conflict remains: the innermost map if this is enough, or all.

    :param scopes: The scopes around the conflict, from the innermost to the outermost.
    :param conflict: Whether there is a conflict if only the given scopes are concurrent.
    :return: False if a scope cannot be sequential, in which case nothing changes.
    """
    concurrent = _concurrent(scopes)
    selected = concurrent
    for scope in concurrent:
        if not conflict([other for other in concurrent if other is not scope]):
            selected = [scope]
            break
    # The storage of a map body on a device depends on the schedule
    if any(not isinstance(each, nodes.MapEntry) or each.schedule not in _HOST_SCHEDULES for each in selected):
        return False
    for scope in selected:
        scope.map.schedule = dtypes.ScheduleType.Sequential
    return True


@dataclass(eq=False)
class _Conflict:
    """A write that concurrent iterations may aim at the same element."""

    state: SDFGState
    edge: MultiConnectorEdge[Memlet]
    """The innermost edge of the write."""
    subsets: list[tuple[Subset, Ranges]]
    """What an iteration writes, with the bounds of symbols that are defined in a nested SDFG."""
    scopes: list[nodes.EntryNode]
    """The scopes around the write that share the container, from the innermost to the outermost."""

    def collides(self, concurrent: Sequence[nodes.EntryNode]) -> bool | None:
        """Whether iterations of the given scopes write the same element. None if this is not known."""
        if not concurrent:
            return False
        parameters: set[str] = set()
        ranges: dict[str, tuple | None] = {}
        # The parameters of sequential maps around all concurrent ones do not vary
        for scope in self.scopes[: max(self.scopes.index(each) for each in concurrent) + 1]:
            if isinstance(scope, nodes.MapEntry):
                own = {name: each for name, each in zip(scope.map.params, scope.map.range) if not _is_single(each)}
                # Bounds that depend on data can differ in every iteration of the scopes around this one
                own |= {name: None for name, each in own.items() if _symbols_in(each) & scope.in_connectors.keys()}
            else:
                # The number of processing elements is only known at runtime
                own = {scope.consume.pe_index: None} if scope.consume.pe_index else {}
            ranges.update(own)
            if scope in concurrent:
                parameters.update(own)
        results = []
        for subset, bounds in self.subsets:
            local = {name: None if None in limits else (*limits, 1) for name, limits in bounds.items()}
            results.append(_partitions(subset, parameters, {**ranges, **local}, self.state.sdfg))
        if all(results):
            return False
        return True if False in results else None

    def resolve(self, aliased: set[str]) -> ConflictReport | None:
        """Adds a conflict resolution, or runs the maps around the write sequentially."""
        collides = self.collides(_concurrent(self.scopes))
        if collides is False:
            return None  # A map became sequential because of another write
        report = _classify_and_resolve(self.state, self.edge, self.state.sdfg, aliased)
        if report is not None and not report.resolved:
            report.decidable = report.decidable and collides is True
            if report.decidable or report.updates_element:
                report.sequential = _run_in_order(self.scopes, lambda scopes: self.collides(scopes) is not False)
        return report


def _conflicting_writes(state: SDFGState, sdfg: SDFG) -> list[_Conflict]:
    """
    The innermost write edges whose subset does not partition across the
    enclosing parallel scopes.

    The innermost edge of a write path carries the per-iteration subset; the
    outer edges of the same path have already been widened to the whole scope
    range, which would make every write look like a collision.
    """
    result: list[_Conflict] = []
    for node in state.data_nodes():
        for edge in state.in_edges(node):
            if edge.data.is_empty():
                continue
            inner = state.memlet_path(edge)[0]
            if isinstance(inner.src, nodes.EntryNode):
                continue  # A pass-through read, not a write produced in this scope
            if isinstance(inner.src, nodes.AccessNode) and inner.src.data == node.data:
                continue  # The writes to this access node within the scope are checked instead
            scopes = _scopes_around(state, inner.src)
            if not _concurrent(scopes):
                continue
            # A write arriving from a view carries the view's whole window, so
            # the per-iteration subset has to be read off the writes into it.
            conflict = _Conflict(state, inner, _written_elements(state, inner), scopes)
            if not conflict.subsets:
                continue
            if conflict.collides(_concurrent(scopes)) is False:
                continue  # Partitioned: iterations write disjoint elements
            # Iterations of the scope that owns a transient, and of those around it, have their own copy
            owner = _owning_scope(sdfg, node.data)
            if owner is not None:
                conflict.scopes = _scopes_around(state, inner.src, until=owner)
            # A nested SDFG's connector memlet covers the whole container until
            # propagation narrows it, so the per-iteration subset is only
            # visible inside. Ask there before calling it a collision.
            if isinstance(inner.src, nodes.NestedSDFG):
                nested = [(write.subset, write.local_ranges) for write in _writes_in_nested_sdfg(state, inner, [])]
                conflict.subsets = nested or conflict.subsets
            if conflict.collides(_concurrent(conflict.scopes)) is False:
                continue
            if isinstance(sdfg.arrays.get(node.data), data.Stream):
                # A stream is concurrent by construction: every push appends,
                # so "the same element" is not a collision but the whole point.
                continue
            if _is_scope_private(state, sdfg, node.data, inner.src):
                continue  # Per-iteration storage: every instance has its own copy
            result.append(conflict)
    return result


@dataclass(eq=False)
class _Access:
    """A write or read within a parallel scope, for the comparison with other accesses in the same scope."""

    state: SDFGState
    """The state of the access, which can be in a nested SDFG."""
    edge: MultiConnectorEdge[Memlet]
    """The innermost edge of the access."""
    subset: Subset
    """The elements it accesses, with the symbols of the SDFG that contains the scope."""
    scopes: list[nodes.EntryNode]
    """The scopes around the access in the SDFG that contains the scope, from the outermost to the innermost."""
    local_ranges: Ranges
    """The bounds of symbols in the subset that are defined in a nested SDFG."""

    @functools.cached_property
    def elements(self) -> tuple:
        """What identifies the accessed elements: the subset, and the ranges of the symbols in it."""
        return str(self.subset), tuple(self.scopes), str(self.local_ranges)

    @functools.cached_property
    def operation(self) -> str | None:
        """What the write does to the element, if the order of several such writes does not matter. None otherwise."""
        return _operation_of(self.state, self.edge)

    @functools.cached_property
    def is_update(self) -> bool:
        """Whether the written value depends on the element, or is accumulated into it."""
        if self.edge.data.wcr is not None:
            return True
        return bool(_self_reads(self.state, self.edge, self.edge.data.data, _written(self.state, self.edge)))


def _may_use_old_value(edge: MultiConnectorEdge[Memlet]) -> bool:
    """
    Whether an edge is an atomic update with an old value that the tasklet passes on (see ``dace.atomic``). Programs use
    such updates to synchronize iterations, so they are correct in any order by themselves.
    """
    return edge.data.wcr is not None and isinstance(edge.src, nodes.Tasklet) and len(edge.src.out_connectors) > 1


def _written(state: SDFGState, edge: MultiConnectorEdge[Memlet]) -> str:
    """The subset that an edge writes."""
    return str(edge.data.get_dst_subset(edge, state) or edge.data.subset)


def _operation_of(state: SDFGState, edge: MultiConnectorEdge[Memlet]) -> str | None:
    """See :attr:`_Access.operation`."""
    if isinstance(edge.src, nodes.NestedSDFG):
        operations_inside = {
            _operation_of(inner_state, inner) for inner_state, inner in _edges_to(edge.src.sdfg, edge.src_conn)
        }
        return operations_inside.pop() if len(operations_inside) == 1 else None
    wcr = edge.data.wcr
    self_reads = _self_reads(state, edge, edge.data.data, _written(state, edge))
    if self_reads:
        composed = _compose_region(state, edge, self_reads)
        wcr = composed.combiner if composed is not None else None
    elif wcr is None and _writes_constant(state, edge):
        return f"= {ast.unparse(_single_output_expression(edge.src))}"
    if wcr is None:
        return None
    reduction = operations.detect_reduction_type(wcr, openmp=True)
    inverse = {
        dtypes.ReductionType.Sub: dtypes.ReductionType.Sum,
        dtypes.ReductionType.Div: dtypes.ReductionType.Product,
    }
    return wcr if reduction == dtypes.ReductionType.Custom else inverse.get(reduction, reduction).name


def _edges_to(sdfg: SDFG, data_name: str | None) -> list[tuple[SDFGState, MultiConnectorEdge[Memlet]]]:
    """The innermost edges of all writes to a container in an SDFG, except for those in nested SDFGs."""
    result = []
    for state in sdfg.states():
        for access in state.data_nodes():
            if access.data == data_name:
                paths = [state.memlet_path(edge)[0] for edge in state.in_edges(access) if not edge.data.is_empty()]
                result += [(state, inner) for inner in paths if not isinstance(inner.src, nodes.EntryNode)]
    return result


def _writes_to(state: SDFGState, access: nodes.AccessNode) -> list[_Access]:
    """
    The innermost writes to an access node. Looks into nested SDFGs.

    :param state: The state.
    :param access: The access node.
    """
    result: list[_Access] = []
    for edge in state.in_edges(access):
        if edge.data.is_empty():
            continue
        inner = state.memlet_path(edge)[0]
        if isinstance(inner.src, nodes.EntryNode):
            continue
        if isinstance(inner.src, nodes.AccessNode) and inner.src.data == access.data:
            continue
        scopes = _scopes_around(state, inner.src)[::-1]
        nested = _writes_in_nested_sdfg(state, inner, scopes) if isinstance(inner.src, nodes.NestedSDFG) else []
        result += nested or [
            _Access(state, inner, subset, scopes, bounds) for subset, bounds in _written_elements(state, inner)
        ]
    return result


def _writes_in_nested_sdfg(
    state: SDFGState, edge: MultiConnectorEdge[Memlet], scopes: list[nodes.EntryNode]
) -> list[_Access]:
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
    return [
        _in_parent(write, node, scopes)
        for inner_state in node.sdfg.states()
        for access in inner_state.data_nodes()
        if access.data == edge.src_conn
        for write in _writes_to(inner_state, access)
    ]


def _in_parent(access: _Access, node: nodes.NestedSDFG, scopes: list[nodes.EntryNode]) -> _Access:
    """
    An access in a nested SDFG, with the symbols of the SDFG around it.

    :param access: The access.
    :param node: The nested SDFG.
    :param scopes: The scopes around the nested SDFG, from the outermost to the innermost.
    """
    bounds = dict(access.local_ranges)
    for scope in access.scopes:
        bounds.update(_scope_bounds(scope))
    unknown = {str(symbol) for symbol in access.subset.free_symbols} - node.symbol_mapping.keys() - bounds.keys()
    if unknown:
        bounds.update(_loop_bounds(node.sdfg, unknown))
    # Bounds that depend on symbols of the nested SDFG can differ in every iteration of the scopes around it
    for name, limits in bounds.items():
        if _symbols_in(limits) - node.symbol_mapping.keys() - bounds.keys():
            bounds[name] = (None, None)
    subset = loop_to_map.through_symbol_mapping(access.subset, node)
    return _Access(access.state, access.edge, subset, scopes, bounds)


def _loop_bounds(sdfg: SDFG, names: set[str]) -> Ranges:
    """The bounds of symbols that an SDFG defines. They are only known for the variables of loops."""
    result: Ranges = dict.fromkeys(names, (None, None))
    for loop in sdfg.all_control_flow_regions():
        if isinstance(loop, LoopRegion) and loop.loop_variable in names:
            first, last = loop_analysis.get_init_assignment(loop), loop_analysis.get_loop_end(loop)
            stride = loop_analysis.get_loop_stride(loop)
            stride = symbolic.as_integer(stride) if stride is not None else None
            if first is None or last is None or not stride:
                return dict.fromkeys(names, (None, None))
            bounds = (first, last) if stride > 0 else (last, first)
            # Several loops can have the same variable
            if result[loop.loop_variable] not in ((None, None), bounds):
                return dict.fromkeys(names, (None, None))
            result[loop.loop_variable] = bounds
    return result


def _other_reads(state: SDFGState, data_name: str) -> list[_Access]:
    """
    The reads of a container that are not a part of an update of the same element, and whose values are used. Looks into
    nested SDFGs.

    :param state: The state.
    :param data_name: The container.
    """
    accesses = [node for node in state.data_nodes() if node.data == data_name]
    of_updates: set[int] = set()
    for access in accesses:
        for edge in state.in_edges(access):
            inner = state.memlet_path(edge)[0]
            if not edge.data.is_empty() and not isinstance(inner.src, nodes.EntryNode):
                of_updates.update(id(read) for read in _self_reads(state, inner, data_name, _written(state, inner)))
    result: list[_Access] = []
    for access in accesses:
        for root in state.out_edges(access):
            if root.data.is_empty() or isinstance(root.dst, nodes.ExitNode):
                continue
            for edge in state.memlet_tree(root).leaves():
                subset = edge.data.get_src_subset(edge, state) or edge.data.subset
                read = _Access(state, edge, subset, _scopes_around(state, edge.dst)[::-1], {})
                if isinstance(edge.dst, nodes.NestedSDFG):
                    inside = _reads_in_nested_sdfg(read, edge.dst, edge.dst_conn)
                    is_entire = subset == Range.from_array(state.sdfg.arrays[data_name])
                    result += inside if is_entire else [read] * bool(inside)
                elif id(edge) not in of_updates and _is_used(state, edge.dst, set()):
                    result.append(read)
    return result


def _is_used(state: SDFGState, node: nodes.Node, visited: set[str]) -> bool:
    """Whether the outputs of a node have an effect. Tasklets that only write transients nobody reads have none."""
    if not isinstance(node, nodes.Tasklet) or node.has_side_effects(state.sdfg):
        return not isinstance(node, nodes.EntryNode)
    for output in state.out_edges(node):
        name = output.data.data
        if name in visited:
            continue
        if name is None or not state.sdfg.arrays[name].transient or name in _names_in_control_flow(state.sdfg):
            return True
        visited.add(name)
        readers = [
            (other, edge.dst)
            for other in state.sdfg.states()
            for access in other.data_nodes()
            if access.data == name
            for edge in other.out_edges(access)
            if not isinstance(edge.dst, nodes.ExitNode)  # The access node outside of the scope shows whether it is read
        ]
        if any(_is_used(other, reader, visited) or isinstance(reader, nodes.EntryNode) for other, reader in readers):
            return True
    return False


def _names_in_control_flow(sdfg: SDFG) -> set[str]:
    """The names that interstate edges, conditions, and loops of an SDFG use."""
    names = {name for edge in sdfg.all_interstate_edges() for name in edge.data.free_symbols}
    for block in sdfg.all_control_flow_blocks():
        names.update(name for code in block.get_meta_codeblocks() for name in code.get_free_symbols())
    return names


def _reads_in_nested_sdfg(read: _Access, node: nodes.NestedSDFG, connector: str) -> list[_Access]:
    """The reads of :func:`_other_reads` in a nested SDFG, which include those of its control flow."""
    result = [
        _in_parent(inner, node, read.scopes)
        for inner_state in node.sdfg.states()
        for inner in _other_reads(inner_state, connector)
    ]
    return [*result, read] if connector in _names_in_control_flow(node.sdfg) else result


def _scope_bounds(scope: nodes.EntryNode) -> Ranges:
    """The bounds of each parameter of a scope."""
    if isinstance(scope, nodes.MapEntry):
        return {param: (begin, end) for param, (begin, end, _) in zip(scope.map.params, scope.map.range)}
    return {scope.consume.pe_index: (None, None)}


def _related_accesses(
    state: SDFGState, sdfg: SDFG, conflicting: list[_Conflict], aliased: set[str]
) -> tuple[list[_Access], list[ConflictReport]]:
    """
    Compares the accesses to the same container in concurrent iterations: writes to an element that another iteration
    writes with another statement (``a[i] += 1; a[i + 1] += 2``), different updates of one element, and other reads of
    an element that is updated (``s[0] += a[i]; b[i] = s[0]``). Maps become sequential if the order matters.

    :param state: The state that contains the scopes.
    :param sdfg: The SDFG of the state.
    :param conflicting: The writes that conflict with themselves, which are resolved in any case.
    :param aliased: The containers that a reference may point to.
    :return: The updates that need a conflict resolution, and reports for the pairs that cannot be resolved.
    """
    accesses: dict[str, list[_Access]] = {}
    for node in state.data_nodes():
        if node.data in aliased or isinstance(sdfg.arrays.get(node.data), (data.Stream, data.Reference)):
            continue
        accesses.setdefault(node.data, []).extend(write for write in _writes_to(state, node) if write.scopes)

    conflicts = {id(conflict.edge): conflict for conflict in conflicting}
    reports: list[ConflictReport] = []
    facts: SignFacts | None = None
    collisions: dict[tuple, bool | None] = {}  # Many writes in the same scopes write the same elements

    def is_conflicting(write: _Access) -> bool:
        """Whether a write conflicts with itself. Edges in a nested SDFG belong to the edge that leaves it."""
        if id(write.edge) in conflicts:
            return True
        return any(
            isinstance(conflict.edge.src, nodes.NestedSDFG) and _is_within(write.state.sdfg, conflict.edge.src.sdfg)
            for conflict in conflicting
            if conflict.edge.data.data == data_name
        )

    def collide(first: _Access, second: _Access, concurrent: Sequence[nodes.EntryNode]) -> bool | None:
        nonlocal facts
        shared = [scope for scope in first.scopes if scope in second.scopes and scope in concurrent]
        if not shared:
            return False
        key = (first.elements, second.elements, tuple(shared))
        if key not in collisions:
            facts = facts or SignFacts.of_sdfg(sdfg)
            collisions[key] = _iterations_collide(first, second, shared, facts)
        return collisions[key]

    def scopes_of(first: _Access, second: _Access) -> list[nodes.EntryNode]:
        """The scopes around both accesses that share the container, from the innermost to the outermost."""
        shared = [scope for scope in first.scopes if scope in second.scopes]
        return shared[shared.index(owner) + 1 :][::-1] if owner in shared else shared[::-1]

    def run_in_order(first: _Access, second: _Access, reason: str) -> None:
        scopes = scopes_of(first, second)
        is_known = collide(first, second, _concurrent(scopes)) is not None
        report = ConflictReport(state.label, data_name, str(first.subset), reason, decidable=is_known)
        report.updates_element = first.is_update and second.is_update
        if is_known or report.updates_element:
            report.sequential = _run_in_order(scopes, lambda rest: collide(first, second, rest) is not False)
        reports.append(report)

    reductions: list[tuple[str, nodes.EntryNode | None, _Access, _Access]] = []
    for data_name, writes in accesses.items():
        if len(writes) < 2 and not any(is_conflicting(write) for write in writes):
            continue
        if any(_may_use_old_value(write.edge) for write in writes):
            continue
        # Iterations of the scope that owns a transient, and of those around it, have their own copy
        owner = _owning_scope(sdfg, data_name)
        with_itself = {id(write): write for write in writes if is_conflicting(write)}
        reduced = dict(with_itself)
        for index, first in enumerate(writes):
            for second in writes[index + 1 :]:
                concurrent = _concurrent(scopes_of(first, second))
                if not concurrent:
                    continue
                if (
                    id(first) in with_itself
                    and id(second) in with_itself
                    and None in (first.operation, second.operation)
                ):
                    continue  # One of them needs a sequential map in any case
                if collide(first, second, concurrent) is False:
                    continue
                if first.operation is None or first.operation != second.operation:
                    reason = f"another iteration can write the same element as {data_name}[{second.subset}]"
                    run_in_order(first, second, reason)
                elif first.is_update:
                    reductions.append((data_name, owner, first, second))
                    reduced.update({id(first): first, id(second): second})

        # The value that another statement reads depends on the order of the updates
        updates = [write for write in reduced.values() if write.operation is not None and write.is_update]
        others = _other_reads(state, data_name) if updates else []
        for write in updates:
            for read in others:
                if collide(write, read, _concurrent(scopes_of(write, read))) is not False:
                    run_in_order(write, read, f"another iteration can read the element as {data_name}[{read.subset}]")

    updates = []
    for data_name, owner, first, second in reductions:
        # Maps may have become sequential in the meantime
        if collide(first, second, _concurrent(scopes_of(first, second))) is not False:
            updates += [write for write in (first, second) if write not in updates and id(write.edge) not in conflicts]
    return updates, reports


def _is_within(sdfg: SDFG, parent: SDFG) -> bool:
    """Whether an SDFG is the given one, or nested in it."""
    while sdfg is not None and sdfg is not parent:
        sdfg = sdfg.parent_sdfg
    return sdfg is parent


def _iterations_collide(
    first: _Access, second: _Access, shared: list[nodes.EntryNode], facts: SignFacts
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
            dimension = scope.map.range[scope.map.params.index(name)]
            if _is_single(dimension):
                continue
            start, _, step = dimension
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
    if _may_use_old_value(edge):
        return None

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

    if _writes_somewhere_in(edge, state):
        location.reason = (
            "the written element is chosen at runtime (a data-dependent index), so a "
            "collision can be neither proved nor ruled out"
        )
        location.decidable = False
        has_resolution = _resolution_of(state, edge) is not None
        location.updates_element = not has_resolution and bool(_self_reads(state, edge, data_name, str(subset)))
        return location

    self_reads = _self_reads(state, edge, data_name, str(subset))

    # A write produced inside a nested SDFG (a map body) carries its conflict
    # resolution on the INNER edge; the connector edge only gains it once
    # memlet propagation runs, which is after this pass. Ask the inner graph
    # rather than depending on that ordering.
    resolution = _resolution_of(state, edge)

    if resolution is not None and not self_reads:
        return None  # Resolved and sound

    if isinstance(edge.src, nodes.NestedSDFG):
        # The write is produced inside a nested SDFG -- a map body, typically.
        # The COLLISION was decided out here, where the enclosing scopes are
        # visible; the read-modify-write itself is in there, where the region
        # feeding it can be seen. Descend and resolve it at its own level.
        return _resolve_inside(edge.src, edge.src_conn, location, aliased)

    if not self_reads and _writes_constant(state, edge):
        return None  # Every iteration writes the same value

    if not self_reads:
        location.reason = (
            "concurrent iterations overwrite the same element with values that do not depend "
            "on it; no conflict resolution can express this"
        )
        return location

    composed = _compose_region(state, edge, self_reads)
    if composed is None:
        location.reason = (
            "the update does not reduce to an order-independent combination of the element and a single contribution"
        )
        location.updates_element = True
        return location

    _apply_composed_resolution(state, edge, composed)
    location.reason = f'resolved into conflict resolution "{composed.combiner}"'
    location.resolved = True
    return location


def _writes_constant(state: SDFGState, edge: MultiConnectorEdge[Memlet]) -> bool:
    """
    Whether all iterations write the same value: a tasklet writes a literal, or an expression of symbols that have the
    same value in every iteration (``a[0] = N``).
    """
    if not isinstance(edge.src, nodes.Tasklet) or edge.src.in_connectors:
        return False
    expression = _single_output_expression(edge.src)
    return expression is not None and all(_is_invariant(state, edge.src, name) for name in _names(expression))


def _is_invariant(state: SDFGState, node: nodes.Node, name: str) -> bool:
    """
    Whether a name in the code of a node is a symbol with the same value in all iterations of the scopes around the node,
    including the scopes around the nested SDFG that contains it. Symbols do not change while a state runs.
    """
    sdfg = state.sdfg
    if name not in sdfg.symbols or any(name in _scope_bounds(scope) for scope in _scopes_around(state, node)):
        return False
    nested = sdfg.parent_nsdfg_node
    if nested is None:
        return True
    # Each iteration around a nested SDFG runs it again
    loops = (region for region in sdfg.all_control_flow_regions() if isinstance(region, LoopRegion))
    if name in {loop.loop_variable for loop in loops}:
        return False
    if any(name in transition.data.assignments for transition in sdfg.all_interstate_edges()):
        return False
    mapped = nested.symbol_mapping.get(name)
    if mapped is None:
        return False
    names = (str(symbol) for symbol in symbolic.free_symbols_and_functions(mapped))
    return all(_is_invariant(sdfg.parent, nested, each) for each in names)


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
                elif isinstance(source, nodes.AccessNode) and state.entry_node(source) is not None:
                    frontier.append(source)  # Computed by another map in the same scope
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
    is_harmless = False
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
                else:
                    is_harmless = True
    if not reports and is_harmless:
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


def _partitions(subset: Subset, params: set[str], ranges: dict[str, tuple | None], sdfg: SDFG) -> bool | None:
    """
    Whether a write subset touches a distinct element in every iteration of the
    enclosing parallel scopes.

    Varying with every parameter is necessary but not sufficient: the index
    expression has to be injective over the COMBINED iteration domain.
    ``A[2*i:2*i+3] += 1`` lowers to the single-element write ``A[__i0 + 2*i]``
    over ``i`` and the inner ``__i0`` in [0,3); each parameter separates on its
    own, yet ``(i=0, __i0=2)`` and ``(i=1, __i0=0)`` both write index 2. Where
    each parameter indexes exactly one dimension, that dimension is checked for
    injectivity outright (:func:`_separates`); otherwise -- a parameter spread
    over several dimensions (``A[i, i]``) -- only the necessary condition is
    checked.

    :param subset: The subset written.
    :param params: The enclosing parallel scopes' parameters.
    :param ranges: The ``(begin, end, step)`` range of every name that varies within these scopes, which includes the
                   parameters, those of sequential maps, and loop variables. None if a range is not known.
    :param sdfg: The SDFG that declares the symbols.
    :return: True if distinct iterations are known to write distinct elements, False if they are known not to, and None
             if neither is known.
    """
    dimensions = [
        {str(symbol) for element in dimension for symbol in symbolic.pystr_to_symbolic(element).free_symbols}
        & ranges.keys()
        for dimension in subset.ndrange()
    ]
    used = set().union(*dimensions)
    if not params <= used:
        # Names with unknown ranges may depend on the parameter
        return None if any(ranges[name] is None for name in used) else False
    if any(sum(param in names for names in dimensions) != 1 for param in params):
        return True
    results = [
        _separates(dimension, names, ranges, sdfg)
        for dimension, names in zip(subset.ndrange(), dimensions)
        if names & params
    ]
    if all(results):
        return True
    return False if False in results else None


def _separates(dimension: tuple, params: set[str], ranges: dict[str, tuple | None], sdfg: SDFG) -> bool | None:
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

    :param dimension: The dimension's ``(begin, end, step)`` range.
    :param params: The parameters indexing it.
    :param ranges: Every parameter's own ``(begin, end, step)`` range.
    :param sdfg: The SDFG that declares the symbols.
    :return: True if the dimension is known to separate the iterations, False if it does not, and None if this is not
             decidable this way: a non-affine index, or a bound or coefficient of unknown value.
    """
    begin, end, _ = dimension
    facts: SignFacts | None = None

    def is_nonnegative(value: symbolic.SymbolicType) -> bool:
        nonlocal facts
        number = symbolic.as_number(value)
        if number is not None:
            return bool(number >= 0)
        facts = facts or SignFacts.of_sdfg(sdfg)
        return proven_nonnegative(value, {}, facts)

    try:
        begin, end = symbolic.equalize_symbols(symbolic.pystr_to_symbolic(begin), symbolic.pystr_to_symbolic(end))
        window = symbolic.simplify(end - begin)

        # Symbols of the same name but different types are not equal, so use the ones of the expression
        symbols = {symbol.name: symbol for symbol in begin.free_symbols}
        terms = []
        for param in params:
            parameter_range = ranges[param]
            if parameter_range is None or param not in symbols:
                return None
            coefficient = symbolic.simplify(begin.diff(symbols[param]))
            if params & {symbol.name for symbol in coefficient.free_symbols}:
                return None  # Not affine
            if not is_nonnegative(coefficient):
                coefficient = -coefficient
                if not is_nonnegative(coefficient):
                    return None
            lower, upper, step = (symbolic.pystr_to_symbolic(value) for value in parameter_range)
            terms.append((symbolic.simplify(coefficient * step), symbolic.simplify(coefficient * (upper - lower))))
    except (AttributeError, TypeError, ValueError):
        # An index sympy will not do arithmetic on: a runtime negative index
        # carries a comparison (``py_mod``'s ``i < 0``) into the subset, and a
        # relational has no derivative.
        return None

    def order(term: tuple) -> tuple:
        number = symbolic.as_number(term[0])
        return (0, number, "") if number is not None else (1, sympy.count_ops(term[0]), str(term[0]))

    covered = window  # An iteration can write a range of elements
    for granularity, span in sorted(terms, key=order):
        difference = granularity - covered - 1
        if not is_nonnegative(difference):
            return False if symbolic.as_number(symbolic.simplify(difference)) is not None else None
        covered += span
    return True


def _written_elements(state: SDFGState, edge: MultiConnectorEdge[Memlet]) -> list[tuple[Subset, Ranges]]:
    """
    The subsets one write edge actually touches, with the bounds of the parameters of scopes that do not surround it.

    Normally that is just the edge's own destination subset. The exception is a
    write arriving from a VIEW: the edge out of a view carries the view's whole
    window (``y -> a`` is ``a[0:10]`` no matter which element was written), so
    the per-iteration subset lives on the writes INTO the view. Views may chain.
    """
    window = edge.data.get_dst_subset(edge, state) or edge.data.subset
    if window is None:
        return []
    view = edge.src
    if not isinstance(view, nodes.AccessNode) or not isinstance(state.sdfg.arrays.get(view.data), data.View):
        return [(window, {})]
    result: list[tuple[Subset, Ranges]] = []
    for into_view in state.in_edges(view):
        if into_view.data.is_empty() or into_view.data.data != view.data:
            continue  # The viewed container
        inner = state.memlet_path(into_view)[0]
        if isinstance(inner.src, nodes.EntryNode):
            continue
        around_view = _scopes_around(state, view)
        bounds: Ranges = {}
        for scope in _scopes_around(state, inner.src):
            if scope not in around_view:
                bounds.update(_scope_bounds(scope))
        written = []
        if isinstance(inner.src, nodes.NestedSDFG):
            written = [(write.subset, write.local_ranges) for write in _writes_in_nested_sdfg(state, inner, [])]
        for subset, inner_bounds in written or _written_elements(state, inner):
            result.append((_in_window(state.sdfg, edge.data.data, window, view.data, subset), bounds | inner_bounds))
    return result or [(window, {})]


def _in_window(sdfg: SDFG, viewed_name: str, window: Subset, view_name: str, subset: Subset) -> Subset:
    """
    The elements of a viewed container behind a subset of the view. If the view has another layout than its window, this
    is the window followed by the subset, which still tells apart different elements.
    """
    view, viewed = sdfg.arrays[view_name], sdfg.arrays[viewed_name]
    ranges = window.ndrange()
    if isinstance(viewed, data.Array) and view.dtype == viewed.dtype:
        extended = [dim for dim, (begin, end, _) in enumerate(ranges) if symbolic.as_number(end - begin) != 0]
        dimensions = list(range(len(ranges))) if len(view.shape) == len(ranges) else extended
        if len(view.shape) == len(dimensions) == subset.dims() and all(
            symbolic.is_zero(stride - viewed.strides[dim] * ranges[dim][2]) or symbolic.is_zero(size - 1)
            for stride, size, dim in zip(view.strides, view.shape, dimensions)
        ):
            elements = [(begin, begin, 1) for begin, _, _ in ranges]
            for dim, (begin, end, step) in zip(dimensions, subset.ndrange()):
                start, _, stride = ranges[dim]
                elements[dim] = (start + stride * begin, start + stride * end, stride * step)
            return Range(elements)
    return Range([*ranges, *subset.ndrange()])


def _writes_somewhere_in(edge: MultiConnectorEdge[Memlet], state: SDFGState) -> bool:
    """
    Whether the graph does not say which elements of the subset a write
    touches, so that a collision can be neither proved nor ruled out.

    A tasklet that writes to a subset with several elements chooses one in its
    own code (``__arr[__ind0] = __val0``, the shape a frontend emits for a
    scatter). Other nodes write FEWER elements than the subset spans (subset
    ``A[0:N]``, volume 1).
    """
    subset = edge.data.get_dst_subset(edge, state) or edge.data.subset
    if isinstance(edge.src, nodes.Tasklet):
        is_pointer = isinstance(edge.src.out_connectors.get(edge.src_conn), dtypes.pointer)
        return is_pointer or (subset is not None and symbolic.as_number(subset.num_elements()) != 1)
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


def _view_write_wcr(state: SDFGState, edge: MultiConnectorEdge[Memlet]) -> str | None:
    """
    The conflict resolution of the writes into a view, for the edge from the view to the container that it views, or
    None if they have none, or not all the same one. As the subset of one iteration (see :func:`_written_elements`),
    the conflict resolution of a write through a view is on the edges into the view. Views may chain.
    """
    view = edge.src
    if not isinstance(view, nodes.AccessNode) or not isinstance(state.sdfg.arrays.get(view.data), data.View):
        return None
    resolutions = set()
    for into_view in state.in_edges(view):
        if into_view.data.is_empty() or into_view.data.data != view.data:
            continue  # The viewed container
        inner = state.memlet_path(into_view)[0]
        resolutions.add(_resolution_of(state, inner))
    return next(iter(resolutions)) if len(resolutions) == 1 else None


def _resolution_of(state: SDFGState, edge: MultiConnectorEdge[Memlet]) -> str | None:
    """The conflict resolution of a write: of its edge, of the nested SDFG that writes, or of the writes into a view."""
    return edge.data.wcr or _nested_write_wcr(edge.src, edge.src_conn) or _view_write_wcr(state, edge)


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
             single-expression tasklets, or its total does not factor into an
             order-independent combiner over one contribution.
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
    if not _is_order_independent(total):
        return None
    renamed = _substitute(total, {_ACCUMULATOR: ast.Name("x"), _CONTRIBUTION: ast.Name("y")})
    combiner = f"lambda x, y: {ast.unparse(renamed)}"
    return ComposedUpdate(
        combiner=combiner,
        contribution=ast.unparse(contribution),
        inputs=inputs,
        region=region,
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

    Only the shapes the policy tables vouch for qualify.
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
    previous = state.in_edges(writer)
    for in_edge in previous:
        state.remove_edge(in_edge)
    for connector in list(writer.in_connectors):
        writer.remove_in_connector(connector)

    for name, source_edge in composed.inputs:
        writer.add_in_connector(name)
        state.add_edge(source_edge.src, source_edge.src_conn, writer, name, copy.deepcopy(source_edge.data))

    output = next(iter(writer.out_connectors))
    writer.code.code = ast.parse(f"{output} = {composed.contribution}").body

    # Before asking for a memlet path or pruning, which need every node to be in its scope
    _keep_inside_scope(state, writer, scope)
    for path_edge in state.memlet_path(edge):
        path_edge.data.wcr = composed.combiner
    for in_edge in previous:
        _prune_dangling_read(state, in_edge)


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


def _names(expression: ast.expr) -> set[str]:
    """Every name read by an expression."""
    return {node.id for node in ast.walk(expression) if isinstance(node, ast.Name)}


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
