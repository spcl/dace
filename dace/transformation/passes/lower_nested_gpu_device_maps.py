# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Removes ``GPU_Device`` maps nested in a ``GPU_Device`` kernel. See :class:`LowerNestedGPUDeviceMaps`."""

import copy
import typing
import warnings
from collections.abc import Iterable, Iterator
from typing import Any

from ordered_set import OrderedSet

import dace
from dace import SDFG, data, dtypes, subsets, symbolic
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import SubgraphView
from dace.sdfg.scope import is_devicelevel_gpu
from dace.sdfg.state import (
    AbstractControlFlowRegion,
    ConditionalBlock,
    ControlFlowBlock,
    SDFGState,
    StateSubgraphView,
    SymbolResolver,
)
from dace.transformation import helpers
from dace.transformation import pass_pipeline as ppl
from dace.transformation.dataflow.map_fission import MapFission
from dace.transformation.dataflow.trivial_map_elimination import TrivialMapElimination
from dace.transformation.gpu_helpers import gpu_kernels
from dace.transformation.passes.gpu_specialization.helpers.kernel_accesses import READ, Access, KernelAccesses
from dace.transformation.passes.gpu_specialization.helpers.program_walk import (
    UNKNOWN,
    Containers,
    children,
    control_names,
)
from dace.transformation.passes.lower_dynamic_thread_block_maps import guard_block
from dace.transformation.passes.scalar_promotion import written_by_gpu_map_exit

InnerMap = tuple[SDFGState, nodes.MapEntry]


class InnerAccess(typing.NamedTuple):
    """An innermost access of a map. ``owned``: the element identifies the map iteration."""

    subset: subsets.Subset
    write: bool
    wcr: str | None
    owned: bool


def is_gpu_device_map(node: nodes.Node) -> typing.TypeGuard[nodes.MapEntry]:
    """Whether ``node`` opens a ``GPU_Device`` map."""
    return isinstance(node, nodes.MapEntry) and node.map.schedule == dtypes.ScheduleType.GPU_Device


def gpu_maps_below(state: SDFGState, scope: nodes.EntryNode | None) -> Iterator[InnerMap]:
    """The outermost ``GPU_Device`` maps in ``scope`` (``None``: the state), also in scopes and nested SDFGs."""
    for node in state.scope_children()[scope]:
        if is_gpu_device_map(node):
            yield state, node
        elif isinstance(node, nodes.EntryNode):
            yield from gpu_maps_below(state, node)
        elif isinstance(node, nodes.NestedSDFG):
            for nested_state in node.sdfg.states():
                yield from gpu_maps_below(nested_state, None)


def nested_sdfg_chain(inner: SDFG, outer: SDFG) -> list[SDFG]:
    """The SDFGs from ``inner`` up to but without ``outer``, innermost first."""
    chain = []
    while inner is not outer:
        chain.append(inner)
        inner = inner.parent_sdfg
    return chain


def has_map(graph: SDFG | SDFGState | StateSubgraphView, schedules: Iterable[dtypes.ScheduleType]) -> bool:
    """Whether ``graph`` or its nested SDFGs contain a map with one of the ``schedules``."""
    return any(isinstance(n, nodes.MapEntry) and n.map.schedule in schedules for n, _ in graph.all_nodes_recursive())


def inner_accesses(state: SDFGState, entry: nodes.MapEntry, varying: OrderedSet) -> dict[str, list[InnerAccess]]:
    """The innermost accesses of map ``entry``, by container name. ``varying``: see :class:`KernelAccesses`."""
    params = OrderedSet(entry.map.params)
    accesses: dict[str, list[InnerAccess]] = {}
    for outer, write in [(e, False) for e in state.in_edges(entry)] + [
        (e, True) for e in state.out_edges(state.exit_node(entry))
    ]:
        if outer.data.is_empty():
            continue
        for leaf in state.memlet_tree(outer).leaves():
            dims = [
                OrderedSet(str(symbol) for bound in dim for symbol in symbolic.symlist(bound).values())
                for dim in leaf.data.subset.ndrange()
            ]
            deciding = OrderedSet(name for names in dims if names & params for name in names)
            owned = params <= deciding and not any((state.sdfg, name) in varying for name in deciding - params)
            accesses.setdefault(outer.data.data, []).append(InnerAccess(leaf.data.subset, write, leaf.data.wcr, owned))
    return accesses


def accesses_beside(
    accesses: KernelAccesses, state: SDFGState, scope: nodes.EntryNode | None, inner_maps: OrderedSet[nodes.MapEntry]
) -> OrderedSet[Access]:
    """The accesses of the code in ``scope`` outside of ``inner_maps``, including control flow."""
    found = OrderedSet()
    for node in children(state, scope):
        if node in inner_maps:
            continue
        if isinstance(node, nodes.EntryNode):
            found |= accesses.to_enter(state, node) | accesses_beside(accesses, state, node, inner_maps)
        elif isinstance(node, nodes.NestedSDFG):
            found |= accesses.to_enter(state, node)
            for region in node.sdfg.all_control_flow_regions():
                found |= accesses.reads(node.sdfg, control_names(region), region.label)
                for edge in region.edges() if not isinstance(region, ConditionalBlock) else []:
                    found |= accesses.reads(node.sdfg, edge.data.read_symbols(), region.label)
            for nested in node.sdfg.states():
                found |= accesses_beside(accesses, nested, None, inner_maps)
        else:
            found |= accesses.of(state, node)
    return found


def can_share_kernel(state: SDFGState, kernel: nodes.MapEntry, inner_maps: list[InnerMap]) -> bool:
    """Whether the iterations of the merged kernel would be independent.

    After a merge, each thread block runs one (kernel, inner) iteration pair. That is safe only if:

    * all inner maps have the same parameters, else some maps repeat,
    * the code beside the maps writes no shared memory and does not touch what the maps write,
    * each written container has one subset that identifies the iteration, or only updates with one WCR.
    """
    if len({frozenset(entry.map.params) for _, entry in inner_maps}) > 1:
        return False
    accesses = KernelAccesses(state, kernel, Containers(), with_private=True)
    beside = accesses_beside(accesses, state, kernel, OrderedSet(entry for _, entry in inner_maps))
    if any(access.kind != READ and accesses.is_common(access.container) for access in beside):
        return False
    inside = OrderedSet(access for map_state, entry in inner_maps for access in accesses.of(map_state, entry))
    written = OrderedSet(access.container for access in inside if access.kind != READ)
    if any(access.container in written for access in beside):
        return False
    written = OrderedSet(container for container in written if accesses.is_common(container))
    if written and (UNKNOWN in written or any(access.container is UNKNOWN for access in beside)):
        return False
    by_container: dict[Any, list[tuple[tuple[SDFG, str], InnerAccess]]] = {}
    for map_state, entry in inner_maps:
        for name, found in inner_accesses(map_state, entry, accesses.varying).items():
            container = accesses.container(map_state.sdfg, name, map_state)
            by_container.setdefault(container, []).extend(((map_state.sdfg, name), access) for access in found)
    if written and UNKNOWN in by_container:
        return False
    for found in by_container.values():
        names, inner = zip(*found, strict=True)
        if not any(access.write for access in inner):
            continue
        if any(name != names[0] for name in names):
            return False  # Cannot compare subsets of different names
        if all(access.write and access.wcr is not None and access.wcr == inner[0].wcr for access in inner):
            continue
        if any(a.subset != inner[0].subset or a.wcr is not None or not a.owned for a in inner):
            return False
    return True


def separate_device_maps(sdfg: SDFG) -> None:
    """Gives each top-level ``GPU_Device`` map of ``sdfg`` a state of its own, so that fission can separate them."""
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
    """The condition that selects the iterations of ``map_entry``. Map steps are positive."""
    terms = []
    for param, (begin, end, step) in zip(map_entry.map.params, map_entry.map.range, strict=True):
        terms.append(f"({param} >= {begin} and {param} <= {end})")
        if step != 1:
            terms.append(f"(({param} - ({begin})) % ({step}) == 0)")
    return " and ".join(terms)


class LowerNestedGPUDeviceMaps(ppl.Pass):
    """Removes ``GPU_Device`` maps nested in a ``GPU_Device`` kernel, also behind nested SDFGs.

    A kernel cannot launch a grid, so the new code generator has no nested device maps. The pass tries, in order:

    1. **Merge**, if the merged iterations are independent (:func:`can_share_kernel`). The inner parameters join the
       kernel range, and a guard selects the iterations of each body::

           map i:                        map i, j in [a:b]:
               map j in [a:b]:    ->         if a <= j <= b:
                   body(i, j)                    body(i, j)

       Inner maps with the same parameter share the bounding box of their ranges.

    2. **Split** the kernel into one kernel per part, with map fission::

           map i:                        map i: tmp[i] = f(i)
               tmp = f(i)         ->     map i, j: g(tmp[i], j)
               map j: g(tmp, j)

    3. Otherwise, leave the maps nested and warn. Only the old code generator supports that.

    :class:`LowerPersistentGPUMaps` handles device maps in ``GPU_Persistent`` kernels.
    """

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
        """:returns: the number of maps merged plus kernels split, or ``None``.

        :raises NotImplementedError: The kernel launch cannot evaluate the range of an inner map.
        """
        lowered = 0
        done: OrderedSet[nodes.MapEntry] = OrderedSet()
        isolated: OrderedSet[ControlFlowBlock] = OrderedSet()
        # A split creates new kernels, so search again
        while kernels := [(state, k) for _, state, k in gpu_kernels(sdfg) if is_gpu_device_map(k) and k not in done]:
            for state, kernel in kernels:
                done.add(kernel)
                lowered += lower_kernel(state, kernel, isolated)
        return lowered or None


def move_map_to_if(state: SDFGState, map_entry: nodes.MapEntry, defined: dict[str, dtypes.typeclass]) -> None:
    """Replaces a map with a guarded nested SDFG. ``defined``: the symbols of the map, from before any move."""
    map_exit = typing.cast(nodes.MapExit, state.exit_node(map_entry))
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

    elimination = TrivialMapElimination()
    elimination.setup_match(
        state.sdfg,
        state.parent_graph.cfg_id,
        state.block_id,
        {TrivialMapElimination.map_entry: state.node_id(map_entry)},
        0,
    )
    elimination.remove_empty_map(state, state.sdfg)


def hoisted_ranges(state: SDFGState, kernel: nodes.MapEntry, inner_maps: list[InnerMap]) -> list[subsets.Range]:
    """The range of each inner map, in symbols of the kernel SDFG. Raises if the host cannot evaluate a bound."""
    host_symbols = OrderedSet(state.symbols_defined_at(kernel)).union(state.sdfg.constants.keys())
    hoisted = []
    for map_state, inner_map in inner_maps:
        rng = copy.deepcopy(inner_map.map.range)
        for sdfg in nested_sdfg_chain(map_state.sdfg, state.sdfg):
            symbolic.safe_replace(sdfg.parent_nsdfg_node.symbol_mapping, rng.replace)
        unavailable = sorted(s for s in rng.free_symbols if s not in host_symbols)
        if unavailable:
            raise NotImplementedError(
                f"Cannot merge map {inner_map.map.label} into kernel {kernel.map.label}: its range {rng} uses {unavailable}, "
                "which the host does not know at the launch"
            )
        hoisted.append(rng)
    return hoisted


def fresh_param_names(state: SDFGState, kernel: nodes.MapEntry, inner_maps: list[InnerMap]) -> dict[str, str]:
    """New names for inner parameters that clash with a name in use. Sibling maps share the new name."""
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
        # Keep the range: it uses the outer names
        outer_range = copy.deepcopy(inner_map.map.range)
        symbolic.safe_replace(repl, map_state.scope_subgraph(inner_map).replace_dict)
        inner_map.map.params = [fresh.get(p, p) for p in inner_map.map.params]
        inner_map.map.range = outer_range


def check_fission(body: SDFG, isolated: OrderedSet[ControlFlowBlock]) -> None:
    """Raises ``ValueError`` for cases that map fission does not check.

    ``isolated`` collects the loops and branches with device maps. A second split of one of these cannot help.
    """
    regions = [
        block
        for block in body.nodes()
        if isinstance(block, AbstractControlFlowRegion) and has_map(block, (dtypes.ScheduleType.GPU_Device,))
    ]
    if len(regions) == body.number_of_nodes() or any(region in isolated for region in regions):
        raise ValueError("Fission does not look into loops and branches")
    isolated.update(regions)
    control = OrderedSet(name for region in body.all_control_flow_regions() for name in control_names(region))
    control.update(name for edge in body.all_interstate_edges() for name in edge.data.free_symbols)
    if any(name in body.arrays and body.arrays[name].transient for name in control):
        raise ValueError("Fission gives a transient an element per iteration, but not where control flow reads it")


def split(state: SDFGState, kernel: nodes.MapEntry, isolated: OrderedSet[ControlFlowBlock]) -> bool:
    """Splits ``kernel`` into one kernel per part and returns ``True``. Warns and returns ``False`` if that fails."""
    parts = children(state, kernel)
    matched = {"map_entry": kernel}
    if len(parts) == 1 and isinstance(parts[0], nodes.NestedSDFG):
        # Fission splits a nested SDFG between states
        matched["nested_sdfg"] = parts[0]
        whole = copy.deepcopy(parts[0].sdfg)
        separate_device_maps(parts[0].sdfg)
    try:
        if len(matched) == 2:
            check_fission(parts[0].sdfg, isolated)
        MapFission.apply_to(state.sdfg, expr_index=len(matched) - 1, verify=True, **matched)
    except ValueError:
        warnings.warn(
            f"The device maps nested in {kernel.map.label} depend on each other across iterations and the "
            "kernel cannot be split; they stay nested, which only the old GPU code generator supports"
        )
        if len(matched) == 2:  # Restore the original body: the old generator needs the maps in one state
            parts[0].sdfg = whole
            whole.parent_nsdfg_node, whole.parent, whole.parent_sdfg = parts[0], state, state.sdfg
            state.sdfg.reset_cfg_list()
        return False
    # Data passed between the new kernels must be in global memory. A scalar that kernels only read stays an argument.
    for node, parent in state.all_nodes_recursive():
        if (
            isinstance(node, nodes.AccessNode)
            and node.desc(parent).storage in (dtypes.StorageType.Register, dtypes.StorageType.GPU_Shared)
            and not is_devicelevel_gpu(parent.sdfg, parent, node)
        ):
            read = any(is_gpu_device_map(e.dst) for e in parent.out_edges(node))
            if (read and isinstance(node.desc(parent), data.Array)) or written_by_gpu_map_exit(parent.sdfg, node.data):
                node.desc(parent).storage = dtypes.StorageType.GPU_Global
    return True


def absorb(state: SDFGState, kernel: nodes.MapEntry, inner_maps: list[InnerMap]) -> int:
    """Merges ``inner_maps`` into ``kernel`` and returns their number."""
    hoisted = hoisted_ranges(state, kernel, inner_maps)
    rename_params(inner_maps, fresh_param_names(state, kernel, inner_maps))

    # Maps with the same parameter share a bounding box. Each guard skips the iterations of other maps.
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

    for map_state, _ in inner_maps:
        for sdfg in nested_sdfg_chain(map_state.sdfg, state.sdfg):
            for param in ranges:
                if param not in sdfg.symbols:
                    sdfg.add_symbol(param, param_types[param])
                sdfg.parent_nsdfg_node.symbol_mapping.setdefault(param, param)

    # Collect the symbols of each map before the first move changes the scopes
    resolver = SymbolResolver()
    defined = []
    for map_state, inner_map in inner_maps:
        symbols = resolver.defined_at(map_state, inner_map)
        symbols.update(inner_map.new_symbols(map_state.sdfg, map_state, symbols))
        defined.append(symbols)
    for (map_state, inner_map), symbols in zip(inner_maps, defined, strict=True):
        move_map_to_if(map_state, inner_map, symbols)
    return len(inner_maps)


def lower_kernel(state: SDFGState, kernel: nodes.MapEntry, isolated: OrderedSet[ControlFlowBlock]) -> int:
    """Merges the device maps below ``kernel`` layer by layer. Splits the kernel at a layer that cannot merge."""
    lowered = 0
    while inner_maps := list(gpu_maps_below(state, kernel)):
        if not can_share_kernel(state, kernel, inner_maps):
            return lowered + split(state, kernel, isolated)
        lowered += absorb(state, kernel, inner_maps)
    return lowered
