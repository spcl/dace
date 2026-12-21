# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Data access planner for flattening maps: finds the sets of map dimensions that traverse memory contiguously.

Let ``p_k = begin_k + step_k * t_k`` be the parameters of a map, ``t_k`` in ``[0, n_k)``. The physical element offset of
an access in the map scope is ``sum_k(c_k * t_k) + rest``, where ``c_k`` follows from the memlet and the strides of the
container. An outer dimension ``x`` can be merged onto an inner dimension ``y`` if for every access in the scope, either

* ``c_x == c_y == 0`` (the access is invariant to both), or
* ``c_x == n_y * c_y`` (a full traversal of ``y`` ends where the next iteration of ``x`` begins).

With ``t = n_y * t_x + t_y``, the offset is then ``c_y * t + rest`` and no index has to be recovered with divisions.
Chains of such pairs form the *groups* of the plan. Since the test is on physical offsets, it covers symbolic sizes,
padded and Fortran-ordered arrays, runs with a stride, and offsets in outer dimensions, and rejects accesses that leave
gaps (e.g., a map over the interior of an array).

At least one access has to depend on a merged pair. Apart from being the reason to flatten, this means that the merged
index spans no more values than the offsets that the original program computed, so it needs no wider integer type.
"""

import copy
import re
from dataclasses import dataclass, field

import sympy

from dace import data, dtypes, subsets, symbolic
from dace.memlet import Memlet
from dace.sdfg import SDFG, SDFGState, nodes
from dace.sdfg.graph import MultiConnectorEdge


@dataclass
class ContainerAccess:
    """One use of a data container by a memlet in a map scope."""

    edge: MultiConnectorEdge[Memlet]
    uses_other_subset: bool  #: Whether the container is indexed by ``other_subset`` rather than ``subset``.
    is_leaf: bool  #: Whether the memlet produces an address, rather than leading to an inner scope.

    @property
    def subset(self) -> subsets.Subset:
        return self.edge.data.other_subset if self.uses_other_subset else self.edge.data.subset

    @subset.setter
    def subset(self, value: subsets.Subset):
        if self.uses_other_subset:
            self.edge.data.other_subset = value
        else:
            self.edge.data.subset = value


@dataclass
class DimensionGroup:
    """A set of map dimensions to merge into one, outermost first."""

    params: list[str]
    begins: list[symbolic.SymbolicType]
    steps: list[symbolic.SymbolicType]
    sizes: list[symbolic.SymbolicType]

    @property
    def size(self) -> symbolic.SymbolicType:
        """The number of iterations of the merged dimension."""
        return sympy.Mul(*self.sizes)

    def multipliers(self) -> list[symbolic.SymbolicType]:
        """For each parameter, the distance in the merged dimension between two of its consecutive iterations."""
        return [sympy.Mul(*self.sizes[k + 1 :]) for k in range(len(self.sizes))]


@dataclass
class MergedDimensions:
    """Dimensions of a data container that a view merges into one."""

    #: Merged dimension -> the factor of its index in the index of the merged dimension.
    factors: dict[int, symbolic.SymbolicType]
    base: int  #: The dimension with the smallest stride, which the merged dimension replaces.


@dataclass
class ContainerPlan:
    """How the accesses to one container change."""

    accesses: list[ContainerAccess] = field(default_factory=list)
    merged: list[MergedDimensions] = field(default_factory=list)

    @property
    def needs_view(self) -> bool:
        return len(self.merged) > 0


@dataclass
class MapFlatteningPlan:
    """The result of :func:`plan_map_flattening`."""

    groups: list[DimensionGroup] = field(default_factory=list)  #: Sets of at least two dimensions to merge.
    containers: dict[str, ContainerPlan] = field(default_factory=dict)  #: Plans of the containers in the scope.
    refusals: dict[tuple[str, ...], str] = field(default_factory=dict)  #: Map parameters -> why they stay separate.

    @property
    def applicable(self) -> bool:
        return len(self.groups) > 0


# ---------------------------------------------------------------------------------------------------------------------
# Symbolic helpers
# ---------------------------------------------------------------------------------------------------------------------
def _names(expr) -> set[str]:
    """Names of the symbols in an expression, subset or over-approximated expression."""
    if isinstance(expr, symbolic.SymExpr):
        return _names(expr.expr) | _names(expr.approx)
    if isinstance(expr, (sympy.Basic, subsets.Subset)):
        return {str(s) for s in expr.free_symbols}
    return set()  # A number


def _unified(expr) -> sympy.Basic | None:
    """The expression with one plain integer symbol per name, so that symbols whose assumptions differ still cancel.
    ``None`` for over-approximated expressions."""
    if isinstance(expr, symbolic.SymExpr):
        return None
    expr = symbolic.pystr_to_symbolic(expr)
    return expr.xreplace({s: sympy.Symbol(str(s), integer=True, positive=True) for s in expr.free_symbols})


def _is_equal(a, b) -> bool:
    """Whether two expressions are provably equal."""
    a, b = _unified(a), _unified(b)
    if a is None or b is None:
        return False
    difference = sympy.expand(a - b)
    return difference == 0 or (bool(difference.has(sympy.Function, sympy.Pow)) and symbolic.is_zero(difference))


def _integer_ratio(numerator, denominator) -> symbolic.SymbolicType | None:
    """``numerator / denominator`` if it is a polynomial with integer coefficients, otherwise ``None``."""
    if _is_equal(numerator, denominator):
        return sympy.Integer(1)
    ratio = sympy.cancel(symbolic.equalize_symbol(sympy.sympify(numerator) / sympy.sympify(denominator)))
    return sympy.expand(ratio) if sympy.fraction(ratio)[1] == 1 else None


def _coefficient(expr: sympy.Basic, name: str, params: set[str]) -> sympy.Basic | None:
    """The factor of a map parameter in an expression, or ``None`` if the expression is not linear in it."""
    symbols = [s for s in expr.free_symbols if str(s) == name]
    if not symbols:
        return sympy.Integer(0)
    expr = sympy.expand(expr)
    result = sympy.Integer(0)
    for term in sympy.Add.make_args(expr):
        if name not in _names(term):
            continue
        for s in symbols:
            factor = term / s
            if name not in _names(factor):
                break
        else:
            return None
        if _names(factor) & params:
            return None
        result += factor
    return result


# ---------------------------------------------------------------------------------------------------------------------
# Accesses and other uses of map parameters
# ---------------------------------------------------------------------------------------------------------------------
def _scope_tree(state: SDFGState, edge: MultiConnectorEdge[Memlet]) -> list[tuple[MultiConnectorEdge[Memlet], bool]]:
    """The edges that carry the data of ``edge`` from a map entry (or to a map exit) further into its scope, and whether
    each of them is a leaf."""
    result, pending = [], [edge]
    into_scope = isinstance(edge.src, nodes.EntryNode)
    while pending:
        e = pending.pop()
        children = []
        if into_scope and isinstance(e.dst, nodes.EntryNode) and e.dst_conn and e.dst_conn.startswith("IN_"):
            children = list(state.out_edges_by_connector(e.dst, "OUT_" + e.dst_conn[3:]))
        elif not into_scope and isinstance(e.src, nodes.ExitNode):
            children = list(state.in_edges_by_connector(e.src, "IN_" + e.src_conn[4:]))
        result.append((e, not children))
        pending.extend(children)
    return result


def outer_container(state: SDFGState, edge: MultiConnectorEdge[Memlet]) -> str | None:
    """The container at the outer end of an edge in the scope of a map entry or exit (``None`` if there is none)."""
    path = state.memlet_path(edge)
    end = path[0].src if isinstance(edge.src, nodes.EntryNode) else path[-1].dst
    return end.data if isinstance(end, nodes.AccessNode) else None


class _ScopeAnalysis:
    """Collects the accesses in a map scope and the parameters that are used for anything but indexing."""

    def __init__(self, sdfg: SDFG, state: SDFGState, map_entry: nodes.MapEntry):
        self.sdfg = sdfg
        self.state = state
        self.map_entry = map_entry
        self.params = set(map_entry.map.params)
        self.containers: dict[str, ContainerPlan] = {}
        self.pinned: dict[str, str] = {}  #: Map parameter -> why it has to remain a parameter.
        self.fixed: dict[str, str] = {}  #: Container -> why a view cannot replace it.
        self._collect()

    def _pin(self, names: set[str], reason: str):
        for name in names & self.params:
            self.pinned.setdefault(name, reason)

    def _collect(self):
        state, entry = self.state, self.map_entry
        map_exit = state.exit_node(entry)
        for bounds in entry.map.range.ranges:
            for bound in bounds:
                self._pin(_names(bound), "it defines the range of another dimension")

        tracked: set[tuple[int, bool]] = set()
        boundary = [e for e in state.out_edges(entry) if e.src_conn and not e.data.is_empty()]
        boundary += [e for e in state.in_edges(map_exit) if e.dst_conn and not e.data.is_empty()]
        for edge in boundary:
            self._collect_tree(edge, tracked)

        scope = state.scope_subgraph(entry, include_entry=False, include_exit=False)
        for node in scope.nodes():
            self._collect_node(node)
        for edge in state.scope_subgraph(entry).edges():
            memlet = edge.data
            for subset, is_other in ((memlet.subset, False), (memlet.other_subset, True)):
                if subset is not None and (id(edge), is_other) not in tracked:
                    self._pin(_names(subset), f'it indexes "{memlet.data}" within the scope')

    def _collect_tree(self, boundary_edge: MultiConnectorEdge[Memlet], tracked: set[tuple[int, bool]]):
        name = outer_container(self.state, boundary_edge)
        desc = self.sdfg.arrays[name] if name is not None else None
        if not isinstance(desc, data.Array):
            return  # Nothing to view in scalars, streams and structures; parameters in their memlets are pinned
        plan = self.containers.setdefault(name, ContainerPlan())
        for edge, is_leaf in _scope_tree(self.state, boundary_edge):
            uses_other_subset = edge.data.data != name
            access = ContainerAccess(edge, uses_other_subset, is_leaf)
            inner = edge.dst if isinstance(boundary_edge.src, nodes.EntryNode) else edge.src
            if isinstance(inner, nodes.AccessNode) and inner.data == name:
                self.fixed.setdefault(name, "the scope copies the container to itself")
            elif isinstance(inner, nodes.NestedSDFG):
                self.fixed.setdefault(name, "a nested SDFG uses the container")
            if access.subset is None:
                self.fixed.setdefault(name, "a memlet does not specify which part of the container it moves")
                continue
            tracked.add((id(edge), uses_other_subset))
            plan.accesses.append(access)

    def _collect_node(self, node: nodes.Node):
        if isinstance(node, nodes.AccessNode):
            symbols = {str(s) for s in node.desc(self.sdfg).used_symbols(all_symbols=True)}
            self._pin(symbols, f'the size of "{node.data}" depends on it')
        elif isinstance(node, nodes.Tasklet):
            if node.language == dtypes.Language.Python:
                symbols = set(node.free_symbols)
            else:  # Free symbols are only available for Python code
                symbols = set(re.findall(r"\b[A-Za-z_]\w*\b", node.code.as_string or ""))
                symbols -= node.in_connectors.keys() | node.out_connectors.keys()
            self._pin(symbols, f'tasklet "{node.label}" uses it')
        elif isinstance(node, nodes.NestedSDFG):
            symbols = {
                name for value in node.symbol_mapping.values() for name in _names(symbolic.pystr_to_symbolic(value))
            }
            self._pin(symbols, f'nested SDFG "{node.label}" uses it')
        else:
            self._pin({str(s) for s in node.free_symbols}, f'node "{node.label}" uses it')


# ---------------------------------------------------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------------------------------------------------
def _merge_dimensions(
    desc: data.Array, plan: ContainerPlan, groups: list[DimensionGroup]
) -> tuple[list[MergedDimensions], tuple[DimensionGroup, str] | None]:
    """
    Finds which dimensions of a container a view has to merge for the given groups of map dimensions.

    :return: The merged dimensions, and the group that does not work out and why (or ``None``).
    """
    # The dimensions that the parameters of a group index become one (transitively, if groups share dimensions)
    components: list[tuple[set[int], DimensionGroup]] = []
    for access in plan.accesses:
        if not access.is_leaf:
            continue
        for group in groups:
            touched = {d for d, bounds in enumerate(access.subset.ndrange()) if _names(bounds[0]) & set(group.params)}
            if len(touched) < 2:
                continue
            for other in [c for c in components if c[0] & touched]:
                touched |= other[0]
                components.remove(other)
            components.append((touched, group))

    result = []
    for dims, group in components:
        if any(not symbolic.is_zero(o) for o in desc.offset):
            return [], (group, "the container has a nonzero offset")
        for base in sorted(dims, reverse=True):
            factors = {d: _integer_ratio(desc.strides[d], desc.strides[base]) for d in sorted(dims)}
            if all(f is not None for f in factors.values()):
                break
        else:
            return [], (group, "strides are not multiples of each other")
        for access in plan.accesses:
            if access.is_leaf and any(not _is_equal(access.subset.size()[d], 1) for d in dims):
                return [], (group, "a memlet moves a range of a dimension that would be merged")
        result.append(MergedDimensions(factors, base))
    return result, None


def plan_map_flattening(sdfg: SDFG, state: SDFGState, map_entry: nodes.MapEntry) -> MapFlatteningPlan:
    """
    Finds the sets of dimensions of a map that can be merged because all accesses in its scope traverse them
    contiguously. Does not modify the SDFG. See the module documentation for the conditions.

    :param sdfg: The SDFG that contains the map.
    :param state: The state that contains the map.
    :param map_entry: The entry node of the map.
    :return: The plan, which has no groups if there is nothing to flatten.
    """
    plan = MapFlatteningPlan()
    params = list(map_entry.map.params)
    if len(params) < 2:
        return plan
    map_range = map_entry.map.range
    if any(tile != 1 for tile in map_range.tile_sizes):
        plan.refusals[tuple(params)] = "the map has tiled dimensions"
        return plan

    scope = _ScopeAnalysis(sdfg, state, map_entry)
    plan.containers = scope.containers
    for param, reason in scope.pinned.items():
        plan.refusals[(param,)] = reason
    candidates = [p for p in params if p not in scope.pinned]
    bounds = dict(zip(params, map_range.ranges))
    sizes = dict(zip(params, map_range.size()))
    for param in list(candidates):
        if any(isinstance(b, symbolic.SymExpr) for b in (*bounds[param], sizes[param])):
            plan.refusals[(param,)] = "its range is over-approximated"
            candidates.remove(param)
    if len(candidates) < 2:
        return plan

    # How far one iteration of each dimension moves each access
    all_params = set(params)
    movements: list[tuple[str, dict[str, sympy.Basic]]] = []
    for name, container in scope.containers.items():
        strides = sdfg.arrays[name].strides
        for access in container.accesses:
            if not access.is_leaf:
                continue
            used = _names(access.subset) & all_params
            if not isinstance(access.subset, subsets.Range) or any(
                isinstance(b, symbolic.SymExpr) for r in access.subset.ranges for b in r
            ):
                movement = dict.fromkeys(used)
            else:
                offset = sum(
                    (_unified(r[0]) * _unified(s) for r, s in zip(access.subset.ranges, strides)), sympy.Integer(0)
                )
                movement = {p: _coefficient(offset, p, all_params) for p in used}
                # The parameters may only move the memlet, not change its size
                varying = {n for size in access.subset.size() for n in _names(size)}
                movement.update(dict.fromkeys(varying & used))
            for param in used:
                if movement[param] is None:
                    reason = f'"{name}[{access.subset}]" is not linear in it'
                    plan.refusals.setdefault((param,), reason)
                    if param in candidates:
                        candidates.remove(param)
                else:
                    movement[param] = movement[param] * _unified(bounds[param][2])
            movements.append((name, movement))

    def refusal(outer: str, inner: str) -> str | None:
        """Why the outer dimension cannot be merged onto the inner one."""
        depends = False
        for name, movement in movements:
            outer_step, inner_step = movement.get(outer, 0), movement.get(inner, 0)
            if outer_step == 0 and inner_step == 0:
                continue
            depends = True
            if outer_step == 0 or inner_step == 0:
                return f'"{name}" is indexed by only one of them'
            if not _is_equal(outer_step, _unified(sizes[inner]) * inner_step):
                return f'accesses to "{name}" are not contiguous'
        return None if depends else "no access depends on them"

    def chains(forbidden: set[frozenset[str]]) -> list[list[str]]:
        """Maximal chains of dimensions that merge onto each other, outermost first."""
        result = [[p] for p in candidates]
        for inner in reversed(candidates):
            # Prefer the closest dimension outside of the inner one, then dimensions that need reordering
            position = params.index(inner)
            before = [p for p in reversed(candidates) if params.index(p) < position]
            after = [p for p in candidates if params.index(p) > position]
            for outer in before + after:
                inner_chain = next(c for c in result if inner in c)
                outer_chain = next(c for c in result if outer in c)
                if inner_chain is outer_chain or inner_chain[0] != inner or outer_chain[-1] != outer:
                    continue
                reason = refusal(outer, inner)
                if reason is not None:
                    if outer in before:
                        plan.refusals.setdefault((outer, inner), reason)
                    continue
                if frozenset(outer_chain + inner_chain) in forbidden:
                    continue
                result.remove(inner_chain)
                outer_chain.extend(inner_chain)
                break
        return [c for c in result if len(c) > 1]

    forbidden: set[frozenset[str]] = set()
    while True:
        plan.groups = [
            DimensionGroup(
                chain, [bounds[p][0] for p in chain], [bounds[p][2] for p in chain], [sizes[p] for p in chain]
            )
            for chain in chains(forbidden)
        ]
        failure = None
        for name, container in scope.containers.items():
            container.merged, failure = _merge_dimensions(sdfg.arrays[name], container, plan.groups)
            if failure is None and container.merged and name in scope.fixed:
                touching = next(
                    g for g in plan.groups if any(_names(a.subset) & set(g.params) for a in container.accesses)
                )
                failure = touching, scope.fixed[name]
            if failure is not None:
                break
        if failure is None:
            return plan
        group, reason = failure
        plan.refusals[tuple(group.params)] = f'{reason} ("{name}")'
        forbidden.add(frozenset(group.params))


# ---------------------------------------------------------------------------------------------------------------------
# Restating accesses
# ---------------------------------------------------------------------------------------------------------------------
def flattened_subset(
    access: ContainerAccess,
    merged: list[MergedDimensions],
    groups: list[DimensionGroup],
    flat_params: list[symbolic.symbol],
    shape: list[symbolic.SymbolicType],
) -> subsets.Range:
    """
    Restates the subset of an access in the parameters and the container dimensions of a flattened map.

    :param access: The access to the original container in the original map.
    :param merged: The dimensions that the view of the container merges.
    :param groups: The groups of map dimensions.
    :param flat_params: The parameter that replaces each group.
    :param shape: The shape of the view, or of the container if there are no merged dimensions.
    :return: The subset in the view (or in the container).
    """
    ranges = {d: tuple(r) for d, r in enumerate(access.subset.ndrange())}
    for m in merged:
        begin = sum((factor * ranges[d][0] for d, factor in m.factors.items()), sympy.Integer(0))
        end = sum((factor * ranges[d][1] for d, factor in m.factors.items()), sympy.Integer(0))
        for d in m.factors:
            del ranges[d]
        ranges[m.base] = (begin, end, 1)
    result = []
    for d, size in zip(sorted(ranges), shape):
        begin, end, step = ranges[d]
        flat_begin = _flattened_index(begin, groups, flat_params)
        flat_end = flat_begin if begin is end else _flattened_index(end, groups, flat_params)
        if flat_begin is None or flat_end is None:
            if access.is_leaf:
                raise ValueError(f"Cannot restate {access.subset} in the parameters of the flattened map")
            # A memlet that leads to an inner scope only has to contain what the scope accesses
            flat_begin, flat_end, step = 0, size - 1, 1
        result.append((flat_begin, flat_end, step))
    return subsets.Range(result)


def _flattened_index(
    expr: symbolic.SymbolicType | symbolic.SymExpr | int,
    groups: list[DimensionGroup],
    flat_params: list[symbolic.symbol],
) -> symbolic.SymbolicType | symbolic.SymExpr | int | None:
    """Restates an index in the parameters of the flattened map, or returns ``None`` if it is not linear in them."""
    for group, flat_param in zip(groups, flat_params):
        if not _names(expr) & set(group.params):
            continue
        if isinstance(expr, symbolic.SymExpr):
            return None
        expr = symbolic.equalize_symbol(expr)
        factors = [_coefficient(expr, p, set(group.params)) for p in group.params]
        if any(f is None for f in factors):
            return None
        factors = [f * step for f, step in zip(factors, group.steps)]
        # The innermost dimension moves the index by as much as the flat dimension does
        if any(not _is_equal(f, m * factors[-1]) for f, m in zip(factors, group.multipliers())):
            return None
        first = symbolic.pystr_to_symbolic(expr).subs(
            {s: b for p, b in zip(group.params, group.begins) for s in expr.free_symbols if str(s) == p}
        )
        expr = sympy.expand(factors[-1] * flat_param + first)
    return expr


def flattened_descriptor(desc: data.Array, merged: list[MergedDimensions]) -> data.View:
    """
    Creates the descriptor of a view that merges dimensions of a container. The view covers the entire container and
    begins at its first element.

    :param desc: The descriptor of the container.
    :param merged: The dimensions to merge.
    :return: The descriptor of the view.
    """
    shape = dict(enumerate(desc.shape))
    for m in merged:
        extent = sum((factor * (shape[d] - 1) for d, factor in m.factors.items()), sympy.Integer(1))
        for d in m.factors:
            del shape[d]
        shape[m.base] = sympy.expand(symbolic.equalize_symbol(sympy.sympify(extent)))
    kept = sorted(shape)
    view = data.View.view(copy.deepcopy(desc))
    view.shape = [shape[d] for d in kept]
    view.strides = [desc.strides[d] for d in kept]
    view.offset = [desc.offset[d] for d in kept]
    return view
