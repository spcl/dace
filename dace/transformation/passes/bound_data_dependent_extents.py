# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Size a transient whose extent names a symbol read from data by the largest extent that symbol allows.

``cum_x[order - dil_index - diu_index + 2]``, with ``dil_index = dil[p]`` assigned per particle, has a new extent
every iteration: it is allocated per iteration, and no kernel can own it. When every such symbol is nonnegative (every
store into what it is read from is, :func:`~dace.transformation.passes.analysis.array_facts.nonnegative_containers`)
and enters the extent linearly with a nonpositive coefficient, the extent is at most its value with those symbols at
zero (``order + 2``). The transient takes that extent; every access keeps its subset.

A transient no such extent fits may still have a capacity. An out-of-bounds access is undefined, so a subset of a
literal-shaped array bounds the symbols it names: ``pol[0:nlp, rel[i] + 2]`` with ``rel[i] = i - span`` and ``pol`` of
shape ``(5, 5)`` gives ``nlp <= 5`` and ``span <= 2``. Shape and strides stay exact, the packed views need them, and
only ``total_size`` becomes a literal, the most any iteration needs, so a thread can own the array. A site counts when
its trip counts are literals or extents of the arrays being sized, which are taken to be nonzero: an extent that is zero
runs no access, so it proves nothing about another one.

The same rule bounds a symbol by an extent of the arguments: ``nl[l, 0:count]``, with ``count = counts[l]`` and ``nl``
of shape ``(n, w)``, gives ``count <= w`` on every path that runs the access. A transient ``pointers[1 + count]`` whose
extent grows with ``count`` then takes the extent ``1 + w``, set once for the whole call, so a kernel that owns it needs
no fold of ``count`` before the launch.
"""

import re
from typing import Any

import sympy

from dace import SDFG, dtypes, symbolic
from dace import data as dt
from dace.sdfg import nodes
from dace.sdfg.sdfg import interstate_bound_names
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion, SDFGState
from dace.sdfg.utils import THREAD_CAPACITY
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.passes.analysis import array_facts, loop_analysis
from dace.transformation.passes.scope_write_through import copy_map_input
from dace.utils import prod

Interval = tuple[Any, Any]


def parsed(text: Any) -> Any:
    return symbolic.pystr_to_symbolic(re.sub(r"\bint64_t\b", "", str(text)))


def stored_value(state: SDFGState, edge: Any) -> tuple[Any, nodes.Tasklet] | None:
    """The value a chain of one-assignment tasklets leaves on ``edge``, and the first of them."""
    source, _ = array_facts.producer(state, edge)
    if isinstance(source, nodes.AccessNode) and state.in_degree(source) == 1:
        return stored_value(state, state.in_edges(source)[0])
    if not isinstance(source, nodes.Tasklet) or array_facts.assignment_value(source) is None:
        return None
    value = parsed(array_facts.assignment_value(source))
    for inner in state.in_edges(source):
        if inner.data.is_empty():
            continue
        # Through the scope entry a fission left between the tasklet and the array it reads
        origin = state.memlet_path(inner)[0].src
        if not isinstance(origin, nodes.AccessNode) or state.in_degree(origin) != 1:
            return None
        operand = stored_value(state, state.in_edges(origin)[0])
        if operand is None:
            return None
        value = value.subs(symbolic.symbol(inner.dst_conn), operand[0])
    return value, source


def bound_outer_range(sdfg: SDFG, name: str) -> Interval | None:
    """The values of the argument ``name`` of a nested SDFG that its parent passes whole, in names the nest shares
    with the parent (:func:`element_range` of the parent's array); ``None`` otherwise."""
    node, state = sdfg.parent_nsdfg_node, sdfg.parent
    if node is None or sdfg.arrays[name].transient:
        return None
    edges = [edge for edge in state.in_edges(node) if edge.dst_conn == name]
    if len(edges) != 1:
        return None
    memlet = state.memlet_path(edges[0])[0].data
    outer = sdfg.parent_sdfg.arrays[memlet.data]
    if symbolic.equal(memlet.subset.num_elements(), outer.total_size) is not True:
        return None
    found = element_range(sdfg.parent_sdfg, memlet.data)
    names = {str(s) for bound in found or () for s in symbolic.pystr_to_symbolic(bound).free_symbols}
    return found if all(str(node.symbol_mapping.get(n)) == n for n in names) else None


def element_range(sdfg: SDFG, name: str) -> Interval | None:
    """The values of the array ``name``, stored by one map as an affine function of its parameter."""
    edges = array_facts.write_edges(sdfg, name)
    if not edges:
        return bound_outer_range(sdfg, name)
    stored = stored_value(*edges[0]) if len(edges) == 1 else None
    if stored is None:
        return None
    state, value = edges[0][0], stored[0]
    entry = state.entry_node(stored[1])
    if not isinstance(entry, nodes.MapEntry) or entry.map.get_param_num() != 1:
        return None
    param, (low, high, _) = entry.map.params[0], entry.map.range[0]
    coefficients = symbolic.affine_coefficients(value, param)
    if coefficients is None or not coefficients[0].is_number:
        return None
    ends = [coefficients[0] * end + coefficients[1] for end in (low, high)]
    return (ends[0], ends[1]) if coefficients[0] >= 0 else (ends[1], ends[0])


def extreme(expr: Any, ranges: dict[str, Interval], upper: bool) -> Any:
    """The largest (or smallest) value of ``expr``, linear in the names ``ranges`` holds."""
    expr = parsed(expr)
    for name in sorted({str(s) for s in expr.free_symbols} & ranges.keys()):
        coefficients = symbolic.affine_coefficients(expr, name)
        if coefficients is not None and coefficients[0].is_number:
            expr = coefficients[0] * ranges[name][int(upper == (coefficients[0] >= 0))] + coefficients[1]
    return expr


def within(low: Any, high: Any, first: Any, last: Any, ranges: dict[str, Interval]) -> list[symbolic.Relation]:
    """``first <= [low, high] <= last``, with the names of ``ranges`` at their extremes."""
    return [
        symbolic.Relation(symbolic.RelationKind.LE, parsed(first), extreme(low, ranges, False)),
        symbolic.Relation(symbolic.RelationKind.LE, extreme(high, ranges, True), parsed(last)),
    ]


def nonzero_trips(size: Any, nonempty: set[str]) -> bool:
    """Whether a trip count ``size`` is a positive literal or one of the extents taken to be nonzero."""
    return bool(size.is_number and size > 0) or str(size) in nonempty


def copy_map_edge(state: SDFGState, edge: Any) -> bool:
    """Whether ``edge`` feeds or leaves a copy map (:func:`copy_map_input`): its outer memlet is exactly the elements
    the copy accesses, as a copy edge's is."""
    if isinstance(edge.dst, nodes.MapEntry):
        return copy_map_input(state, state.exit_node(edge.dst)) is edge
    return isinstance(edge.src, nodes.MapExit) and copy_map_input(state, edge.src) is not None


def state_relations(
    state: SDFGState, ranges: dict[str, Interval], nonempty: set[str], assigned: set[str]
) -> list[symbolic.Relation]:
    """What the in-bounds accesses of ``state`` imply, to arrays whose shape names no symbol of ``assigned``; only
    exact leaf memlets count."""
    sdfg, scopes, relations = state.sdfg, state.scope_dict(), []
    known: dict[nodes.EntryNode | None, bool] = {None: True}

    def runs(scope: nodes.EntryNode | None) -> bool:
        if scope not in known:
            sizes = [parsed(size) for size in scope.map.range.size()]
            known[scope] = all(nonzero_trips(size, nonempty) for size in sizes) and runs(scopes[scope])
        return known[scope]

    for node in state.nodes():
        # ``__arr[__inp0]``, a gather: the row its one memlet names bounds the index array read on the other.
        if (
            isinstance(node, nodes.Tasklet)
            and array_facts.assignment_value(node) == "__arr[__inp0]"
            and runs(scopes[node])
        ):
            memlets = {edge.dst_conn: edge.data for edge in state.in_edges(node)}
            values = element_range(sdfg, memlets["__inp0"].data)
            if values is not None and memlets["__arr"].subset[-1][0].is_number:
                first, last, _ = memlets["__arr"].subset[-1]
                relations += within(*values, first, last, ranges)
            continue
        if not isinstance(node, nodes.AccessNode) or {str(s) for s in node.desc(sdfg).free_symbols} & assigned:
            continue
        for edge in state.all_edges(node):
            if edge.data.is_empty() or edge.data.dynamic or not runs(scopes[node]):
                continue
            other = edge.dst if edge.src is node else edge.src
            if isinstance(other, (nodes.NestedSDFG, nodes.EntryNode, nodes.ExitNode)) and not copy_map_edge(
                state, edge
            ):
                continue
            memlet = edge.data
            subset = memlet.get_src_subset(edge, state) if edge.src is node else memlet.get_dst_subset(edge, state)
            for (low, high, _), extent in zip(subset or (), node.desc(sdfg).shape):
                relations += within(low, high, 0, parsed(extent) - 1, ranges)
    return relations


def guaranteed_relations(
    region: ControlFlowRegion,
    ranges: dict[str, Interval],
    nonempty: set[str],
    assigned: set[str],
    conditional_names: set[str] | None = None,
) -> list[symbolic.Relation]:
    """What holds on every path through ``region``: a conditional gives what all its arms, an ``else`` among them, do.

    When ``conditional_names`` is given, a possibly empty loop also gives relations about those of its names assigned
    inside it: no iteration assigns such a name, so no per-iteration extent depending on it needs a bound then.
    """
    if not array_facts.straight(region):
        return []
    relations = []
    for block in region.nodes():
        if isinstance(block, SDFGState):
            relations += state_relations(block, ranges, nonempty, assigned)
        elif isinstance(block, LoopRegion):
            bounds = loop_analysis.loop_range(block)
            size = None if bounds is None else parsed(bounds[1]) - parsed(bounds[0]) + 1
            if size is not None and nonzero_trips(size, nonempty):
                relations += guaranteed_relations(block, ranges, nonempty, assigned, conditional_names)
            elif size is not None and conditional_names:
                bound_here = {
                    name
                    for inner in [block, *block.all_control_flow_regions(recursive=True)]
                    for edge in inner.edges()
                    for name in edge.data.assignments
                }
                relations += [
                    relation
                    for relation in guaranteed_relations(block, ranges, nonempty, assigned, conditional_names)
                    if (names := symbolic.relation_names(relation) & conditional_names) and names <= bound_here
                ]
        elif isinstance(block, ConditionalBlock) and block.branches[-1][0] is None:
            arms = [
                guaranteed_relations(body, ranges, nonempty, assigned, conditional_names) for _, body in block.branches
            ]
            shared = {str(relation) for relation in arms[0]}
            for arm in arms[1:]:
                shared &= {str(relation) for relation in arm}
            relations += [relation for relation in arms[0] if str(relation) in shared]
    return relations


def one_value_per_path(sdfg: SDFG) -> tuple[dict[str, Interval], dict[str, Any], set[str]]:
    """Over ``sdfg``'s interstate assignments: the ranges of symbols read from an index array, the values of those
    assigned one expression once, and the names assigned at most once on any path."""
    sites: dict[str, list[tuple[ControlFlowRegion, str]]] = {}
    for region in sdfg.all_control_flow_regions():
        for edge in region.edges():
            for name, value in edge.data.assignments.items():
                sites.setdefault(name, []).append((region, value))
    ranges, values, single = {}, {}, set()
    for name, assigned in sites.items():
        owners = {region.parent_graph for region, _ in assigned}
        # One assignment per arm of one conditional: two in one arm run on one path
        regions = {id(region): None for region, _ in assigned}
        if len(assigned) == 1 or (
            len(owners) == 1 and isinstance(next(iter(owners)), ConditionalBlock) and len(regions) == len(assigned)
        ):
            single.add(name)
        if len(assigned) != 1:
            continue
        read = re.fullmatch(r"\(?(\w+)\[.*\]\)?", assigned[0][1].strip())
        if read is not None and read[1] in sdfg.arrays:
            found = element_range(sdfg, read[1])
            if found is not None:
                ranges[name] = found
        elif not {str(s) for s in parsed(assigned[0][1]).free_symbols} & sdfg.arrays.keys():
            value = parsed(assigned[0][1])
            # A truth value (a branch flag ``f = a != 0``) bounds no extent, and as a side of a relation it is no number
            if not isinstance(value, sympy.logic.boolalg.Boolean):
                values[name] = value
    return ranges, values, single


def capacity(extent: Any, facts: symbolic.Facts, known: dict[Any, int | None]) -> int | None:
    """The smallest literal the ``facts`` show ``extent`` stays under, up to :data:`THREAD_CAPACITY`; a product, of
    nonnegative extents, by its factors. ``known`` holds the answers so far."""
    extent = parsed(extent)
    if extent.is_number:
        return int(extent)
    if extent in known:
        return known[extent]
    factors = [factor.as_base_exp() for factor in sympy.Mul.make_args(extent)]
    if len(factors) > 1 or factors[0][1] != 1:
        sizes = [capacity(base, facts, known) for base, _ in factors]
        result = None if None in sizes else prod(size**exponent for size, (_, exponent) in zip(sizes, factors))
    else:

        def fits(limit: int) -> symbolic.Truth:
            return symbolic.ask(symbolic.Relation(symbolic.RelationKind.LE, extent, sympy.Integer(limit)), facts)

        result = None
        if fits(THREAD_CAPACITY) is symbolic.Truth.TRUE:
            low, high = 0, THREAD_CAPACITY
            while high - low > 1:
                middle = (low + high) // 2
                low, high = (low, middle) if fits(middle) is symbolic.Truth.TRUE else (middle, high)
            result = high
    known[extent] = result
    return result


def sized_arrays(sdfg: SDFG, assigned: set[str]) -> dict[str, dt.Array]:
    """The transients of ``sdfg`` whose extent names a symbol of ``assigned``: sized per iteration."""
    return {
        name: desc
        for name, desc in sdfg.arrays.items()
        if isinstance(desc, dt.Array) and desc.transient and {str(s) for s in desc.free_symbols} & assigned
    }


def local_relations(sdfg: SDFG, assigned: set[str], nonempty: set[str]) -> tuple[list[symbolic.Relation], set[str]]:
    """What the accesses and single assignments of ``sdfg`` alone imply, and the names it assigns once per path."""
    ranges, values, single = one_value_per_path(sdfg)
    nonempty = nonempty | {str(value) for name, value in values.items() if name in nonempty}
    relations = guaranteed_relations(sdfg, ranges, nonempty, assigned)
    for name, value in values.items():
        target = symbolic.symbol(name)
        relations += [
            symbolic.Relation(symbolic.RelationKind.LE, target, value),
            symbolic.Relation(symbolic.RelationKind.LE, value, target),
        ]
    return relations, single


def ancestry(sdfg: SDFG) -> list[SDFG]:
    """``sdfg`` and the SDFGs around it, innermost first."""
    chain = [sdfg]
    while chain[-1].parent_sdfg is not None:
        chain.append(chain[-1].parent_sdfg)
    return chain


def same_meaning(sdfg: SDFG, other: SDFG, names: set[str], assigned_of: dict[SDFG, set[str]]) -> bool:
    """Whether ``names`` are the same values in ``sdfg`` and ``other``, one nested in the other: each nest between
    them maps every name to itself and assigns none of them."""
    up, down = ancestry(sdfg), ancestry(other)
    if other in up:
        hops = up[: up.index(other)]
    elif sdfg in down:
        hops = down[: down.index(sdfg)]
    else:
        return False
    return all(
        str(hop.parent_nsdfg_node.symbol_mapping.get(name)) == name and name not in assigned_of[hop]
        for hop in hops
        for name in names
    )


def set_capacities(
    sdfg: SDFG,
    assigned: set[str],
    pool: dict[SDFG, tuple[list[symbolic.Relation], set[str]]] | None = None,
    assigned_of: dict[SDFG, set[str]] | None = None,
) -> int:
    """Give every per-iteration transient of ``sdfg`` the capacity the facts show, when it has one. The facts are
    those of ``sdfg`` and of the SDFGs around and inside it (``pool``, each with the names it assigns,
    ``assigned_of``): a copy in a nest of ``pol[0:n, rel[i] + 2]`` bounds the ``span`` its parent sizes ``rel`` by."""
    sized = sized_arrays(sdfg, assigned)
    if not sized:
        return 0
    if pool is None or assigned_of is None:
        nonempty = {str(parsed(extent)) for desc in sized.values() for extent in desc.shape}
        pool, assigned_of = {sdfg: local_relations(sdfg, assigned, nonempty)}, {sdfg: assigned}
    relations, single = pool[sdfg]
    relations = list(relations)
    for other, (others, _) in pool.items():
        if other is not sdfg:
            relations += [r for r in others if same_meaning(sdfg, other, symbolic.relation_names(r), assigned_of)]
    relations = [
        relation
        for relation in dict.fromkeys(relations)
        if symbolic.relation_names(relation) and symbolic.relation_names(relation) & assigned <= single
    ]
    integers = frozenset(n for r in relations for n in symbolic.relation_names(r))
    facts = symbolic.Facts(relations, integers)
    known: dict[Any, int | None] = {}
    sizes = {name: [capacity(extent, facts, known) for extent in desc.shape] for name, desc in sized.items()}
    # An array with no capacity keeps its extent: ``MoveArrayOutOfKernel`` folds the bound of its symbols before the
    # launch
    resized = 0
    for name, extents in sizes.items():
        owned = not isinstance(sized[name], dt.View)
        if None in extents or (owned and prod(extents) > THREAD_CAPACITY):
            continue
        sized[name].total_size = prod(extents)
        if owned:
            sized[name].lifetime = dtypes.AllocationLifetime.SDFG
        resized += 1
    return resized


def extent_upper_bound(extent: Any, assigned: set[str], nonnegative: set[str]) -> Any | None:
    """``extent`` with every name of ``assigned`` it holds set to zero, when each is in ``nonnegative`` and enters
    linearly with a nonpositive constant coefficient (so zero maximizes it); ``None`` otherwise."""
    expr = symbolic.pystr_to_symbolic(extent)
    for name in sorted({str(s) for s in expr.free_symbols} & assigned):
        coefficients = symbolic.affine_coefficients(expr, name)
        if name not in nonnegative or coefficients is None:
            return None
        lead, rest = coefficients
        if not lead.is_number or lead > 0:
            return None
        expr = rest
    return expr


def argument_extents(sdfg: SDFG) -> set[str]:
    """The symbols in the shapes of ``sdfg``'s arguments: fixed for the whole call, and nonnegative."""
    return {str(s) for desc in sdfg.arrays.values() if not desc.transient for s in desc.free_symbols}


def chain(region: ControlFlowRegion) -> list:
    """The blocks of a straight ``region`` in execution order."""
    blocks = [region.start_block]
    while region.out_degree(blocks[-1]) == 1:
        blocks.append(region.out_edges(blocks[-1])[0].dst)
    return blocks


def mentions(block: Any, name: str) -> bool:
    """Whether anything in ``block`` reads ``name``, a read after an assignment inside it included."""
    if isinstance(block, SDFGState):
        return name in block.used_symbols(all_symbols=True)
    regions = [block, *block.all_control_flow_regions(recursive=True)]
    return any(
        name in region.used_symbols(all_symbols=True, with_contents=False)
        or any(name in edge.data.read_symbols() for edge in region.edges())
        or any(isinstance(inner, SDFGState) and mentions(inner, name) for inner in region.nodes())
        for region in regions
    )


def assigns(block: Any, name: str) -> bool:
    regions = [] if isinstance(block, SDFGState) else [block, *block.all_control_flow_regions(recursive=True)]
    return any(name in edge.data.assignments for region in regions for edge in region.edges())


def settled_before_read(sdfg: SDFG, assigned: set[str]) -> set[str]:
    """The names of ``assigned`` that ``sdfg``'s top-level chain assigns only before it first reads them (ICON's
    ``get_indices``: a branch sets ``i_endidx``, the last block overwrites it): one value wherever they are read."""
    if not array_facts.straight(sdfg):
        return set()
    blocks = chain(sdfg)
    settled = set()
    for name in assigned:
        # Block ``i`` at ``2 * i``, the edge after it at ``2 * i + 1``: an edge reads before it assigns.
        writes, reads = [], []
        for index, block in enumerate(blocks):
            writes += [2 * index] if assigns(block, name) else []
            reads += [2 * index] if mentions(block, name) else []
            for edge in sdfg.out_edges(block):
                writes += [2 * index + 1] if name in edge.data.assignments else []
                reads += [2 * index + 1] if name in edge.data.read_symbols() else []
        if writes and reads and max(writes) < min(reads):
            settled.add(name)
    return settled


def access_bounds(sdfg: SDFG, assigned: set[str], desc: dt.Array) -> tuple[dict[str, Any], dict[str, Any]]:
    """For each symbol of ``assigned`` that has one value wherever ``sdfg`` reads it, an upper and a lower bound in
    symbols it does not assign, from an in-bounds access every path runs: ``nl[l, lo - 1:count]``, of ``nl`` shaped
    ``(n, w)``, gives ``count <= w`` and ``1 <= lo``. A trip count among ``desc``'s own extents counts as nonzero, as
    one that is zero leaves ``desc`` empty; another transient's extent proves nothing about ``desc``."""
    ranges, _, single = one_value_per_path(sdfg)
    single = single | settled_before_read(sdfg, assigned)
    nonempty = {str(parsed(extent)) for extent in desc.shape}
    extents = argument_extents(sdfg)
    upper: dict[str, Any] = {}
    lower: dict[str, Any] = {}
    conditional_names = {str(symbol) for symbol in desc.free_symbols} & assigned
    for relation in guaranteed_relations(sdfg, ranges, nonempty, assigned, conditional_names):
        if relation.kind is not symbolic.RelationKind.LE:
            continue
        difference = sympy.expand(relation.lhs - relation.rhs)
        names = {str(s) for s in difference.free_symbols} & assigned
        if len(names) != 1 or not names <= single:
            continue
        name = next(iter(names))
        coefficients = symbolic.affine_coefficients(difference, name)
        if coefficients is None or not {str(s) for s in coefficients[1].free_symbols} <= extents:
            continue
        # ``name + c <= 0`` bounds it from above, ``c - name <= 0`` from below
        if coefficients[0] == 1:
            upper.setdefault(name, -coefficients[1])
        elif coefficients[0] == -1:
            lower.setdefault(name, coefficients[1])
    return upper, lower


def extent_access_bound(
    extent: Any, assigned: set[str], bounds: tuple[dict[str, Any], dict[str, Any]], extents: set[str]
) -> Any | None:
    """``extent`` with every name of ``assigned`` it holds replaced by the bound in ``bounds`` (upper, lower) that
    maximizes it: the upper one when the name enters linearly with a nonnegative coefficient, a constant or a product
    of ``extents``, the lower one under a negative constant: ``(1 + count) * ppb`` takes ``(1 + w) * ppb``,
    ``hi - lo + 1`` takes ``w``. A ``Max`` is bounded by its arguments. ``None`` otherwise."""
    expr = symbolic.pystr_to_symbolic(extent)
    if isinstance(expr, sympy.Max):
        arguments = [extent_access_bound(argument, assigned, bounds, extents) for argument in expr.args]
        return None if None in arguments else sympy.Max(*arguments)
    upper, lower = bounds
    for name in sorted({str(s) for s in expr.free_symbols} & assigned):
        coefficients = symbolic.affine_coefficients(expr, name)
        if coefficients is None:
            return None
        lead = coefficients[0]
        if lead.is_number and lead < 0:
            if name not in lower:
                return None
            expr = lead * lower[name] + coefficients[1]
            continue
        if name not in upper:
            return None
        if not lead.is_number and not (
            {str(s) for s in lead.free_symbols} <= extents
            and all(f.is_number and f > 0 or f.is_Symbol for f in sympy.Mul.make_args(lead))
        ):
            return None
        expr = coefficients[0] * upper[name] + coefficients[1]
    return expr


def keeps_strides(desc: dt.Array, shape: list) -> bool:
    """Whether ``desc`` is packed row-major and ``shape`` changes at most its leading extent, so no stride moves."""
    packed = dt.Array(desc.dtype, desc.shape).strides
    return all(symbolic.equal(a, b) is True for a, b in zip(desc.strides, packed)) and all(
        symbolic.equal(a, b) is True for a, b in zip(desc.shape[1:], shape[1:])
    )


def resize_plan(sdfg: SDFG, name: str, shape: list) -> list[tuple[SDFG, str, list]] | None:
    """Every descriptor that must take ``shape`` with ``sdfg``'s ``name``: the nested SDFG connectors it binds,
    restated in their own symbols; ``None`` if a view or a connector cannot follow without moving a stride, or a
    symbol of ``shape`` the nest does not bind means something else there."""
    desc = sdfg.arrays[name]
    plan = [(sdfg, name, shape)]
    strides_kept = keeps_strides(desc, shape)
    for state in sdfg.states():
        for node in state.data_nodes():
            if node.data != name:
                continue
            # Through the scopes in between: the far end of each memlet path is what reads the descriptor
            ends = [
                (leaf.dst, leaf.dst_conn) if edge.src is node else (leaf.src, leaf.src_conn)
                for edge in state.all_edges(node)
                for leaf in state.memlet_tree(edge).leaves()
            ]
            for other, conn in ends:
                if isinstance(other, nodes.AccessNode) and isinstance(other.desc(sdfg), dt.View) and not strides_kept:
                    return None
                if not isinstance(other, nodes.NestedSDFG):
                    continue
                inner = other.sdfg.arrays[conn]
                if not strides_kept or not keeps_strides(inner, shape):
                    return None
                inverse = {str(value): key for key, value in other.symbol_mapping.items()}
                names = {str(s) for extent in shape for s in symbolic.pystr_to_symbolic(extent).free_symbols}
                unbound = names - inverse.keys()
                taken = {*other.symbol_mapping, *other.sdfg.symbols, *other.sdfg.arrays}
                if unbound - sdfg.symbols.keys() or unbound & taken:
                    return None
                rename = {symbolic.symbol(n): symbolic.symbol(inverse.get(n, n)) for n in names}
                inner_shape = [symbolic.pystr_to_symbolic(extent).subs(rename) for extent in shape]
                if any(entry[0] is other.sdfg and entry[1] == conn for entry in plan):
                    continue
                deeper = resize_plan(other.sdfg, conn, inner_shape)
                if deeper is None:
                    return None
                plan += deeper
    return plan


@transformation.explicit_cf_compatible
class BoundDataDependentExtents(ppl.Pass):
    """Give each transient sized by a data-read symbol the extent that bounds it (module docstring)."""

    CATEGORY: str = "Optimization Preparation"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Descriptors

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self) -> set[type[ppl.Pass] | ppl.Pass]:
        return set()

    def nonnegative(self, sdfg: SDFG, known: dict[SDFG, set[str]]) -> set[str]:
        """The containers and symbols of ``sdfg`` provably nonnegative, given those of the SDFGs around it."""
        if sdfg in known:
            return known[sdfg]
        assumed: set[str] = set()
        node = sdfg.parent_nsdfg_node
        if node is not None:
            outer = self.nonnegative(sdfg.parent_sdfg, known)
            assumed = {e.dst_conn for e in sdfg.parent.in_edges(node) if e.dst_conn and e.data.data in outer}
            assumed |= {k for k, v in node.symbol_mapping.items() if array_facts.parses_nonnegative(str(v), outer)}
        known[sdfg] = array_facts.nonnegative_containers(sdfg, frozenset(assumed))
        return known[sdfg]

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """Bound every transient extent the module docstring describes, in ``sdfg`` and its nested SDFGs.

        :returns: How many transients were resized, or ``None`` if none.
        """
        known: dict[SDFG, set[str]] = {}
        resized = 0
        for nested in sdfg.all_sdfgs_recursive():
            assigned = interstate_bound_names(nested)
            if not assigned:
                continue
            for name, desc in nested.arrays.items():
                if (
                    not desc.transient
                    or not isinstance(desc, dt.Array)
                    or isinstance(desc, dt.View)
                    or not {str(s) for s in desc.free_symbols} & assigned
                ):
                    continue
                nonnegative = self.nonnegative(nested, known)
                shape = [extent_upper_bound(extent, assigned, nonnegative) for extent in desc.shape]
                if any(extent is None for extent in shape):
                    bounds = access_bounds(nested, assigned, desc)
                    shape = [
                        extent_access_bound(extent, assigned, bounds, argument_extents(nested))
                        if bound is None
                        else bound
                        for extent, bound in zip(desc.shape, shape, strict=True)
                    ]
                if any(extent is None for extent in shape):
                    continue
                plan = resize_plan(nested, name, shape)
                if plan is None:
                    continue
                for owner, resized_name, resized_shape in plan:
                    owner.arrays[resized_name].set_shape(resized_shape)
                    if owner is not nested:
                        for symbol in {str(s) for s in owner.arrays[resized_name].free_symbols} - owner.symbols.keys():
                            owner.add_symbol(symbol, owner.parent_sdfg.symbols[symbol])
                            owner.parent_nsdfg_node.symbol_mapping[symbol] = symbol
                resized += 1
        nests = [nested for nested in sdfg.all_sdfgs_recursive() if nested.parent_nsdfg_node is not None]
        assigned_of = {nested: interstate_bound_names(nested) for nested in nests}
        nonempty = {
            str(parsed(extent))
            for nested in nests
            for desc in sized_arrays(nested, assigned_of[nested]).values()
            for extent in desc.shape
        }
        pool = {nested: local_relations(nested, assigned_of[nested], nonempty) for nested in nests}
        for nested in nests:
            resized += set_capacities(nested, assigned_of[nested], pool, assigned_of)
        return resized or None
