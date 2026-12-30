# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Lowering of nested ``GPU_Device`` maps into a single kernel guarded by bound checks."""

import copy
import typing
import warnings
from collections.abc import Iterator
from typing import Any

from ordered_set import OrderedSet

import dace
from dace import SDFG, dtypes, subsets, symbolic
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import SubgraphView
from dace.sdfg.state import SDFGState, StateSubgraphView, SymbolResolver
from dace.transformation import helpers, transformation
from dace.transformation import pass_pipeline as ppl
from dace.transformation.dataflow.map_fission import MapFission
from dace.transformation.passes.lower_dynamic_thread_block_maps import guard_block

InnerMap = tuple[SDFGState, nodes.MapEntry]


class Access(typing.NamedTuple):
    """One innermost access of a map to a container; ``owned``: whether the subset names every param of the map."""

    subset: subsets.Subset
    write: bool
    wcr: str | None
    owned: bool


def is_gpu_device_map(node: nodes.Node) -> typing.TypeGuard[nodes.MapEntry]:
    """Whether ``node`` opens a ``GPU_Device`` map."""
    return isinstance(node, nodes.MapEntry) and node.map.schedule == dtypes.ScheduleType.GPU_Device


def gpu_maps_below(state: SDFGState, scope: nodes.EntryNode | None) -> Iterator[InnerMap]:
    """Outermost ``GPU_Device`` maps inside ``scope`` (``None``: the whole state), through scopes and NestedSDFGs."""
    for node in state.scope_children()[scope]:
        if is_gpu_device_map(node):
            yield state, node
        elif isinstance(node, nodes.EntryNode):
            yield from gpu_maps_below(state, node)
        elif isinstance(node, nodes.NestedSDFG):
            for nested_state in node.sdfg.states():
                yield from gpu_maps_below(nested_state, None)


def nested_sdfg_chain(inner: SDFG, outer: SDFG) -> list[SDFG]:
    """SDFGs from ``inner`` up to, but excluding, its ancestor ``outer``, innermost first."""
    chain = []
    while inner is not outer:
        chain.append(inner)
        inner = inner.parent_sdfg
    return chain


def has_map(nodes_: typing.Iterable[nodes.Node], schedules: tuple[dtypes.ScheduleType, ...]) -> bool:
    """Whether a map of one of ``schedules`` is among ``nodes_``, also through NestedSDFGs."""
    for node in nodes_:
        if isinstance(node, nodes.MapEntry) and node.map.schedule in schedules:
            return True
        if isinstance(node, nodes.NestedSDFG) and any(
            has_map(state.nodes(), schedules) for state in node.sdfg.states()
        ):
            return True
    return False


def inner_accesses(state: SDFGState, entry: nodes.MapEntry) -> dict[str, list[Access]]:
    """The innermost accesses of the map ``entry`` to each container it reads or writes."""
    params = OrderedSet(entry.map.params)
    accesses: dict[str, list[Access]] = {}
    for outer, write in [(e, False) for e in state.in_edges(entry)] + [
        (e, True) for e in state.out_edges(state.exit_node(entry))
    ]:
        if outer.data.is_empty():
            continue
        for leaf in state.memlet_tree(outer).leaves():
            owned = params <= OrderedSet(str(s) for s in leaf.data.subset.free_symbols)
            accesses.setdefault(outer.data.data, []).append(Access(leaf.data.subset, write, leaf.data.wcr, owned))
    return accesses


def same_iteration(inner_maps: list[InnerMap]) -> bool:
    """Whether each iteration of the merged kernel touches only its own elements of what the maps write: every access
    of a written container, by any of the maps or within one, has one subset that names all the params of its map, or
    every access of it only accumulates. Maps in different SDFGs that share a container cannot be compared."""
    by_container: dict[str, list[tuple[SDFG, Access]]] = {}
    for map_state, entry in inner_maps:
        for name, accesses in inner_accesses(map_state, entry).items():
            by_container.setdefault(name, []).extend((map_state.sdfg, a) for a in accesses)
    for found in by_container.values():
        accesses = [a for _, a in found]
        if not any(a.write for a in accesses):
            continue
        if any(sdfg is not found[0][0] for sdfg, _ in found):
            return False
        if all(a.write and a.wcr is not None for a in accesses):
            continue
        if any(a.subset != accesses[0].subset or a.wcr is not None or not a.owned for a in accesses):
            return False
    return True


def writes_beside(state: SDFGState, scope: nodes.EntryNode | None, inner_maps: OrderedSet[nodes.MapEntry]) -> bool:
    """Whether code in ``scope`` that is not in one of ``inner_maps`` writes memory that threads share. A kernel that
    absorbs the maps would run this code once per iteration of them, and beside threads that still write its inputs."""
    for node in state.scope_children()[scope]:
        if isinstance(node, nodes.EntryNode):
            if node not in inner_maps and writes_beside(state, node, inner_maps):
                return True
        elif isinstance(node, nodes.NestedSDFG):
            if any(writes_beside(nested, None, inner_maps) for nested in node.sdfg.states()):
                return True
        elif not isinstance(node, nodes.ExitNode):
            for edge in state.out_edges(node):
                target = state.memlet_path(edge)[-1].dst
                if edge.data.is_empty() or not isinstance(target, nodes.AccessNode):
                    continue
                if isinstance(node, nodes.AccessNode) and sdutil.get_view_edge(state, target) is edge:
                    continue
                if target.desc(state).storage in dtypes.GPU_KERNEL_ACCESSIBLE_STORAGES:
                    return True
    return False


def separate_device_maps(sdfg: SDFG) -> None:
    """Moves each top-level ``GPU_Device`` map of a state of ``sdfg``, with what it needs, into a state of its own."""
    for state in list(sdfg.states()):
        while True:
            entries = [
                n for n in sdutil.dfs_topological_sort(state) if is_gpu_device_map(n) and state.entry_node(n) is None
            ]
            if len(entries) < 2:
                break
            first = entries[0]
            exit_ = state.exit_node(first)
            part = OrderedSet(state.scope_subgraph(first).nodes())
            part.update(n for n in sdutil.find_upstream_nodes(first, state) if not isinstance(n, nodes.ExitNode))
            part.update(e.dst for e in state.out_edges(exit_) if isinstance(e.dst, nodes.AccessNode))
            helpers.state_fission(SubgraphView(state, list(part)))


def bound_check(map_entry: nodes.MapEntry) -> str:
    """Condition selecting the iterations of ``map_entry``'s range; maps never have a negative step."""
    terms = []
    for param, (begin, end, step) in zip(map_entry.map.params, map_entry.map.range, strict=True):
        terms.append(f"({param} >= {begin} and {param} <= {end})")
        if step != 1:
            terms.append(f"(({param} - ({begin})) % ({step}) == 0)")
    return " and ".join(terms)


@transformation.explicit_cf_compatible
class LowerNestedGPUDeviceMaps(ppl.Pass):
    """Lowers ``GPU_Device`` maps nested in a ``GPU_Device`` kernel, directly or behind NestedSDFGs, into one kernel.

    ``map i (GPU_Device) { map j in [a:b] (GPU_Device) { body(i, j) } }`` becomes::

        map i, j in [a:b] (GPU_Device):
            nested SDFG:
                if a <= j <= b:
                    body(i, j)

    The kernel absorbs the parameters of the maps below it; siblings sharing a parameter get the bounding box of
    their ranges, and each guard keeps the iterations its body owns. Bounds must be evaluable where the kernel is
    launched. Siblings that touch the same elements in different iterations cannot share a kernel, nor can other code
    of the kernel that writes shared or global memory: the kernel is split into one kernel per part, or, if it cannot be split, they stay nested and code generation synchronizes the grid
    between them. ``GPU_Device`` maps in a ``GPU_Persistent`` kernel are :class:`LowerPersistentGPUMaps`' work.
    """

    CATEGORY: str = "Code Generation"

    def modifies(self) -> ppl.Modifies:
        return (
            ppl.Modifies.Scopes
            | ppl.Modifies.Nodes
            | ppl.Modifies.Edges
            | ppl.Modifies.Descriptors
            | ppl.Modifies.Symbols
            | ppl.Modifies.NestedSDFGs
        )

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & (ppl.Modifies.Scopes | ppl.Modifies.Nodes))

    def apply_pass(self, sdfg: SDFG, _: dict[str, Any]) -> int | None:
        """Lower every nested ``GPU_Device`` map; returns how many, or ``None`` if there were none.

        :raises NotImplementedError: A bound cannot be evaluated at the kernel launch.
        """
        lowered = 0
        for nsdfg in list(sdfg.all_sdfgs_recursive()):
            for state in nsdfg.states():
                lowered += lower_state(state)
        return lowered or None


def move_map_to_if(state: SDFGState, map_entry: nodes.MapEntry, defined: dict[str, dtypes.typeclass]) -> None:
    """Replace a map scope with a bound-checked nested SDFG holding its body; ``defined``: the symbols the map
    sees, resolved before any map of its kernel was moved."""
    map_exit = typing.cast(nodes.MapExit, state.exit_node(map_entry))
    before = [edge for edge in state.in_edges(map_entry) if edge.data.is_empty()]
    after = [edge for edge in state.out_edges(map_exit) if edge.data.is_empty()]
    nsdfg_node = helpers.nest_state_subgraph(
        state.sdfg,
        state,
        StateSubgraphView(state, list(state.all_nodes_between(map_entry, map_exit))),
        name=f"if_of_nested_{map_entry.map.label}",
    )
    inner = nsdfg_node.sdfg
    body_state = inner.start_block
    guard_block(inner, body_state, bound_check(map_entry))

    for sym in sorted(inner.free_symbols & defined.keys()):
        if sym not in inner.symbols:
            inner.add_symbol(sym, defined[sym])
        nsdfg_node.symbol_mapping.setdefault(sym, sym)

    dissolve_map_scope(state, map_entry, map_exit)
    # The old scope's ordering edges also constrain the guarded body that replaces it.
    for edge in before:
        if not any(e.data.is_empty() for e in state.edges_between(edge.src, nsdfg_node)):
            state.add_edge(edge.src, edge.src_conn, nsdfg_node, None, dace.Memlet())
    for edge in after:
        if not any(e.data.is_empty() for e in state.edges_between(nsdfg_node, edge.dst)):
            state.add_edge(nsdfg_node, None, edge.dst, edge.dst_conn, dace.Memlet())


def dissolve_map_scope(state: SDFGState, map_entry: nodes.MapEntry, map_exit: nodes.MapExit) -> None:
    """Remove a map scope, reconnecting its contents to the scope's outer neighbors."""
    enclosing = state.entry_node(map_entry)
    for edge in state.out_edges(map_entry):
        if edge.data.is_empty():
            # An ordering edge has no memlet path.
            if enclosing is not None:
                state.add_edge(enclosing, None, edge.dst, None, dace.Memlet())
            continue
        path = state.memlet_path(edge)
        outer = path[path.index(edge) - 1]
        state.add_edge(outer.src, outer.src_conn, edge.dst, edge.dst_conn, edge.data)
    for edge in state.in_edges(map_exit):
        path = state.memlet_path(edge)
        index = path.index(edge)
        if len(path) > index + 1:
            state.add_edge(edge.src, edge.src_conn, path[index + 1].dst, path[index + 1].dst_conn, edge.data)
    state.remove_nodes_from([map_entry, map_exit])


def hoisted_ranges(state: SDFGState, kernel: nodes.MapEntry, inner_maps: list[InnerMap]) -> list[subsets.Range]:
    """Each inner map's range in the kernel SDFG's symbols; refuses a bound the host cannot evaluate."""
    host_symbols = OrderedSet(state.symbols_defined_at_state()).union(state.sdfg.constants.keys())
    hoisted = []
    for map_state, inner_map in inner_maps:
        rng = copy.deepcopy(inner_map.map.range)
        for sdfg in nested_sdfg_chain(map_state.sdfg, state.sdfg):
            symbolic.safe_replace(sdfg.parent_nsdfg_node.symbol_mapping, rng.replace)
        unavailable = sorted(s for s in rng.free_symbols if s not in host_symbols)
        if unavailable:
            raise NotImplementedError(
                f"Cannot absorb {inner_map.map.label} into {kernel.map.label}: its "
                f"range {rng} names {unavailable}, undefined where the grid is sized"
            )
        hoisted.append(rng)
    return hoisted


def fresh_param_names(state: SDFGState, kernel: nodes.MapEntry, inner_maps: list[InnerMap]) -> dict[str, str]:
    """New names for inner params clashing with a kernel param or a symbol on the way down; siblings share."""
    scope_sdfgs = OrderedSet(sdfg for s, _ in inner_maps for sdfg in nested_sdfg_chain(s.sdfg, state.sdfg))
    scope_sdfgs.add(state.sdfg)
    inner_params = OrderedSet(p for _, m in inner_maps for p in m.map.params)
    clashing = OrderedSet(kernel.map.params).union(*(sdfg.symbols.keys() for sdfg in scope_sdfgs))
    taken = clashing.union(inner_params, *(sdfg.arrays.keys() for sdfg in scope_sdfgs))
    fresh: dict[str, str] = {}
    for param in inner_params & clashing:
        fresh[param] = dace.utils.find_new_name(param, taken)
        taken.add(fresh[param])
    return fresh


def rename_params(inner_maps: list[InnerMap], fresh: dict[str, str]) -> None:
    for map_state, inner_map in inner_maps:
        repl = {p: fresh[p] for p in inner_map.map.params if p in fresh}
        if not repl:
            continue
        # The range is evaluated outside the scope, where the old names keep their meaning.
        outer_range = copy.deepcopy(inner_map.map.range)
        symbolic.safe_replace(repl, map_state.scope_subgraph(inner_map).replace_dict)
        inner_map.map.params = [fresh.get(p, p) for p in inner_map.map.params]
        inner_map.map.range = outer_range


def split(state: SDFGState, kernel: nodes.MapEntry) -> None:
    """Splits ``kernel`` into one kernel per part, or leaves it whole with a warning if the parts depend on each
    other across iterations."""
    children = [n for n in state.scope_children()[kernel] if n is not state.exit_node(kernel)]
    matched = {"map_entry": kernel}
    if len(children) == 1 and isinstance(children[0], nodes.NestedSDFG):
        # Fission splits a nested SDFG at its states
        matched["nested_sdfg"] = children[0]
        separate_device_maps(children[0].sdfg)
    # Fission cannot order its parts by an edge without data
    scopes = [(state, kernel)] if len(matched) == 1 else [(part, None) for part in children[0].sdfg.states()]
    ordered = any(
        edge.data.is_empty() and isinstance(edge.dst, (nodes.CodeNode, nodes.EntryNode))
        for part, scope in scopes
        for node in part.scope_children()[scope]
        if isinstance(node, (nodes.CodeNode, nodes.ExitNode)) and node is not state.exit_node(kernel)
        for edge in part.out_edges(node)
    )
    try:
        if ordered:
            raise ValueError("The parts are ordered by edges without data")
        MapFission.apply_to(state.sdfg, expr_index=len(matched) - 1, verify=True, **matched)
    except ValueError:
        warnings.warn(
            f"The device maps nested in {kernel.map.label} depend on each other across iterations and the "
            "kernel cannot be split; they stay nested, and code generation synchronizes the grid between them"
        )


def absorb(state: SDFGState, kernel: nodes.MapEntry, inner_maps: list[InnerMap]) -> int:
    """Absorbs independent ``inner_maps`` into ``kernel``; returns how many."""
    hoisted = hoisted_ranges(state, kernel, inner_maps)
    rename_params(inner_maps, fresh_param_names(state, kernel, inner_maps))

    # Siblings sharing a param get a bounding box; each guard drops what its body does not own.
    ranges: dict[str, subsets.Range] = {}
    param_types: dict[str, dtypes.typeclass] = {}
    for (map_state, inner_map), rng in zip(inner_maps, hoisted, strict=True):
        param_types.update(inner_map.new_symbols(map_state.sdfg, map_state, {}))
        for dim, param in enumerate(inner_map.map.params):
            one = subsets.Range([rng[dim]])
            merged = one if param not in ranges else subsets.union(ranges[param], one)
            if not isinstance(merged, subsets.Range):
                raise NotImplementedError(f"Cannot bound the union of the ranges of {param}")
            ranges[param] = merged

    kernel.map.params.extend(ranges)
    kernel.map.range = subsets.Range(list(kernel.map.range) + [merged[0] for merged in ranges.values()])

    # Every NestedSDFG on the way down binds the absorbed params.
    for map_state, _ in inner_maps:
        for sdfg in nested_sdfg_chain(map_state.sdfg, state.sdfg):
            for param in ranges:
                if param not in sdfg.symbols:
                    sdfg.add_symbol(param, param_types[param])
                sdfg.parent_nsdfg_node.symbol_mapping.setdefault(param, param)

    # Resolved before the first move rewrites the scopes; each map's own params are defined by the map it
    resolver = SymbolResolver()
    defined = []
    for map_state, inner_map in inner_maps:
        symbols = resolver.defined_at(map_state, inner_map)
        symbols.update(inner_map.new_symbols(map_state.sdfg, map_state, symbols))
        defined.append(symbols)
    for (map_state, inner_map), symbols in zip(inner_maps, defined, strict=True):
        move_map_to_if(map_state, inner_map, symbols)
    return len(inner_maps)


def lower_state(state: SDFGState) -> int:
    """Lowers the kernels of ``state``, including the ones a split leaves; returns how many maps were absorbed."""
    lowered = 0
    done: OrderedSet[nodes.MapEntry] = OrderedSet()
    while True:
        pending = [n for n in state.scope_children()[None] if is_gpu_device_map(n) and n not in done]
        if not pending:
            return lowered
        done.add(pending[0])
        lowered += lower_kernel(state, pending[0])


def lower_kernel(state: SDFGState, kernel: nodes.MapEntry) -> int:
    """Absorbs the device maps below ``kernel`` one layer at a time; a layer that cannot share it splits it."""
    lowered = 0
    while inner_maps := list(gpu_maps_below(state, kernel)):
        if not same_iteration(inner_maps) or writes_beside(state, kernel, OrderedSet(m for _, m in inner_maps)):
            split(state, kernel)
            return lowered
        lowered += absorb(state, kernel, inner_maps)
    return lowered
