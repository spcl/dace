# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Lowering of nested ``GPU_Device`` maps into a single kernel guarded by bound checks."""

import copy
import typing
import warnings
from collections.abc import Iterator

from ordered_set import OrderedSet

import dace
from dace import SDFG, data, dtypes, properties, subsets, symbolic
from dace import graphlib as nx
from dace.libraries.standard.nodes.copy import CopyLibraryNode
from dace.libraries.standard.nodes.sync import Sync, SyncScope, has_grid_sync
from dace.optionals import required
from dace.sdfg import nodes, propagation
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import SubgraphView
from dace.sdfg.nodes import CodeBlock
from dace.sdfg.scope import is_in_scope
from dace.sdfg.state import (
    ConditionalBlock,
    ControlFlowBlock,
    ControlFlowRegion,
    LoopRegion,
    SDFGState,
    StateSubgraphView,
    is_written,
)
from dace.sdfg.symbol_scopes import widen_mapped_symbols
from dace.transformation import helpers
from dace.transformation import pass_pipeline as ppl
from dace.transformation.dataflow.map_fission import MapFission
from dace.transformation.passes.lower_dynamic_thread_block_maps import guard_block
from dace.transformation.passes.move_array_out_of_kernel import (
    MoveArrayOutOfKernel,
    array_limit,
    fits_registers,
    is_move_candidate,
)
from dace.transformation.passes.scalar_promotion import promote_scalar_to_array

InnerMap = tuple[SDFGState, nodes.MapEntry]

#: The maps of a lowered persistent kernel: the threads spread over them
MAPS_IN_KERNEL = (dtypes.ScheduleType.Sequential, dtypes.ScheduleType.GPU_ThreadBlock)

#: A thread's position in the one-dimensional grid of a persistent kernel, its block linearized, by the key of the
#: symbol that holds each
GRID_POSITION = {
    "blk": "blockIdx.x",
    "nblk": "gridDim.x",
    "tid": "threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z)",
    "nthr": "blockDim.x * blockDim.y * blockDim.z",
}


#: How the code beside the maps of a kernel uses a container. All but an update, of an accumulation or a stream, may repeat.
READ, STORE, UPDATE = "read", "store", "update"


class Access(typing.NamedTuple):
    """One innermost access of a map to a container; ``owned``: whether the subset names every param of the map."""

    subset: str
    write: bool
    wcr: object
    owned: bool


def is_gpu_device_map(node: nodes.Node) -> typing.TypeGuard[nodes.MapEntry]:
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


def bound_names(sdfg: SDFG, skipped: OrderedSet[nodes.EntryNode]) -> OrderedSet[str]:
    """Names that maps other than ``skipped``, loops and interstate edges of ``sdfg`` itself bind."""
    names = OrderedSet(
        param
        for state in sdfg.states()
        for node in state.nodes()
        if isinstance(node, nodes.MapEntry) and node not in skipped
        for param in node.map.params
    )
    names.update(r.loop_variable for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion))
    names.update(name for edge in sdfg.all_interstate_edges() for name in edge.data.assignments)
    return names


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


def who_needs(sdfg: SDFG, name: str) -> str | None:
    """Which threads of a persistent kernel need a write to ``name``: every ``thread``, one of each ``block``, or one of
    the ``grid``."""
    desc = sdfg.arrays[name]
    if desc.storage == dtypes.StorageType.Register:
        return "thread"
    if desc.storage == dtypes.StorageType.GPU_Shared:
        return "block"
    if desc.storage not in (dtypes.StorageType.GPU_Global, dtypes.StorageType.CPU_Pinned):
        return None
    if not is_move_candidate(desc, 0):
        return "grid"
    # MoveArrayOutOfKernel gives each thread a small array of the kernel, and each block a part of a large one
    is_updated = any(e.data.data == name and e.data.wcr is not None for s in sdfg.states() for e in s.edges())
    limit = array_limit(sdfg, MoveArrayOutOfKernel().register_limit)
    return "thread" if fits_registers(desc, limit) and not is_updated else "block"


def updates_global_memory(state: SDFGState, component: list[nodes.Node]) -> bool:
    """Whether ``component`` pushes to or pops from a stream, accumulates into global or pinned memory, or writes what
    it reads there of the program."""
    if uses_stream(state, component):
        return True
    part = StateSubgraphView(state, component)
    read, written = part.read_and_write_sets()
    accumulated = OrderedSet(e.data.data for e in part.edges() if e.data.wcr is not None)
    shared = (dtypes.StorageType.GPU_Global, dtypes.StorageType.CPU_Pinned)
    return any(
        state.sdfg.arrays[name].storage in shared and (name in accumulated or not state.sdfg.arrays[name].transient)
        for name in accumulated | (read & written)
    )


def uses_stream(state: SDFGState, component: list[nodes.Node]) -> bool:
    return any(isinstance(n, nodes.AccessNode) and isinstance(n.desc(state), data.Stream) for n in component)


def write_scope(sdfg: SDFG, state: SDFGState, component: list[nodes.Node]) -> str:
    """Who runs a map-free part of a persistent kernel, by what it writes for others (see :func:`who_needs`): one thread
    of the ``grid``, one of each ``block``, or every ``thread``.

    :raises NotImplementedError: Several threads need a value of a part that updates global memory, which may run once.
    """
    written = OrderedSet(n.data for n in component if isinstance(n, nodes.AccessNode) and is_written(state, n))
    beside = OrderedSet(n.data for n in state.data_nodes() if n not in component)
    shared = sdfg.shared_transients()
    results = [n for n in written if not sdfg.arrays[n].transient or n in shared or n in beside]
    needed = OrderedSet(who_needs(sdfg, name) for name in results or written) - {None}
    if uses_stream(state, component):
        # The grid shares a stream
        needed.add("grid")
    if len(needed) > 1 and updates_global_memory(state, component):
        raise NotImplementedError(
            f"State {state.label} of a persistent kernel updates global memory, which happens once, and computes a value "
            f"that several threads need, in the part that writes {list(written)}. Put them into states of their own."
        )
    return next((scope for scope in ("thread", "block", "grid") if scope in needed), "thread")


def copies_with_the_block(state: SDFGState, component: list[nodes.Node]) -> bool:
    """Whether all threads of a block must run ``component``: a copy from or to shared memory is divided among them.

    :raises NotImplementedError: Another part of it must run once."""
    copies: list[bool] = []
    for node, parent in StateSubgraphView(state, component).all_nodes_recursive():
        if isinstance(node, (nodes.Tasklet, nodes.LibraryNode)):
            ends = [edge.data.data for edge in parent.all_edges(node) if not edge.data.is_empty()]
        elif isinstance(node, nodes.AccessNode):
            # Copies that are no library nodes yet
            into = [e.dst for e in parent.out_edges(node) if isinstance(e.dst, nodes.AccessNode)]
            ends = [end.data for end in (node, *into)] if into else []
        else:
            continue
        shared = any(parent.sdfg.arrays[name].storage == dtypes.StorageType.GPU_Shared for name in ends)
        if ends:
            copies.append(shared and isinstance(node, (CopyLibraryNode, nodes.AccessNode)))
    if any(copies) and not all(copies):
        raise NotImplementedError(
            f"State {state.label} of a persistent kernel holds a copy of shared memory, which every thread of the block "
            "runs, and code that one thread runs. Put them into states of their own."
        )
    return any(copies)


def bind_grid_position(call: nodes.NestedSDFG, ids: dict[str, str]) -> None:
    """Passes the symbols ``ids``, which hold the grid position of the thread, on to ``call``."""
    for name in ids.values():
        if name not in call.sdfg.symbols:
            call.sdfg.add_symbol(name, dtypes.int64)
        call.symbol_mapping.setdefault(name, name)


def share_among_threads(sdfg: SDFG, written: list[str]) -> None:
    """Declare that the containers ``written`` of ``sdfg`` may alias. The threads of a persistent kernel read across a
    barrier what others wrote, each through its own pointer: a restrict-qualified one lets the compiler keep a value
    read before the barrier."""
    for name in OrderedSet(written):
        desc = sdfg.arrays[name]
        if isinstance(desc, data.Scalar) and desc.storage == dtypes.StorageType.GPU_Global:
            # A pointer to one element in the kernel, and only an array may alias
            promote_scalar_to_array(sdfg, name)
            desc = sdfg.arrays[name]
        if isinstance(desc, data.Array):
            desc.may_alias = True


def add_sync_after(region: ControlFlowRegion, block: ControlFlowBlock, scope: SyncScope) -> SDFGState:
    """A state of ``region`` that holds a barrier of ``scope`` and runs right after ``block``."""
    sync = region.add_state(f"{block.label}_sync")
    sync.add_node(Sync(sync.label, scope=scope))
    for edge in region.out_edges(block):
        region.add_edge(sync, edge.dst, edge.data)
        region.remove_edge(edge)
    region.add_edge(block, sync, dace.InterstateEdge())
    return sync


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
            owned = params <= OrderedSet(str(symbol) for symbol in leaf.data.subset.free_symbols)
            accesses.setdefault(outer.data.data, []).append(Access(str(leaf.data.subset), write, leaf.data.wcr, owned))
    return accesses


def same_iteration(inner_maps: list[InnerMap]) -> bool:
    """Whether each iteration of the merged kernel touches only its own elements of what the maps write: every access
    of a written container, by any of the maps or within one, has one subset that names all the params of its map, or
    every access of it only accumulates. Maps in different SDFGs that share a container cannot be compared."""
    by_container: dict[str, list[tuple[SDFG, Access]]] = {}
    for map_state, entry in inner_maps:
        for name, found in inner_accesses(map_state, entry).items():
            by_container.setdefault(name, []).extend((map_state.sdfg, access) for access in found)
    for found in by_container.values():
        accesses = [access for _, access in found]
        if not any(access.write for access in accesses):
            continue
        if any(sdfg is not found[0][0] for sdfg, _ in found):
            return False
        if all(access.write and access.wcr is not None for access in accesses):
            continue
        if any(a.subset != accesses[0].subset or a.wcr is not None or not a.owned for a in accesses):
            return False
    return True


def owner(sdfg: SDFG, name: str, outer: SDFG) -> tuple[SDFG, str]:
    """The SDFG that holds the memory of ``name`` in ``sdfg``, seen through connectors up to ``outer``, and its name there."""
    while sdfg is not outer and not sdfg.arrays[name].transient:
        call, state = sdfg.parent_nsdfg_node, sdfg.parent
        edges = [*state.in_edges_by_connector(call, name), *state.out_edges_by_connector(call, name)]
        sdfg, name = state.sdfg, edges[0].data.data
    return sdfg, name


def accesses_beside(
    state: SDFGState, scope: nodes.EntryNode | None, inner: OrderedSet[nodes.MapEntry], outer: SDFG
) -> Iterator[tuple[tuple[SDFG, str], str]]:
    """The :func:`owner` and the kind of each access of the code in ``scope`` outside of the maps ``inner``, control flow
    included."""
    sdfg = state.sdfg

    def read(name: str) -> tuple[tuple[SDFG, str], str]:
        # A read pops a stream
        return owner(sdfg, name, outer), UPDATE if isinstance(sdfg.arrays[name], data.Stream) else READ

    def written(name: str, memlet: dace.Memlet) -> tuple[tuple[SDFG, str], str]:
        is_update = memlet.wcr is not None or isinstance(sdfg.arrays[name], data.Stream)
        return owner(sdfg, name, outer), UPDATE if is_update else STORE

    for node in state.scope_children()[scope]:
        if node in inner:
            continue
        if isinstance(node, nodes.EntryNode):
            yield from accesses_beside(state, node, inner, outer)
        elif isinstance(node, nodes.NestedSDFG):
            for region in node.sdfg.all_control_flow_regions():
                names = OrderedSet(name for edge in region.edges() for name in edge.data.read_symbols())
                names.update(name for code in region.get_meta_codeblocks() for name in code.get_free_symbols())
                yield from ((owner(node.sdfg, name, outer), READ) for name in names if name in node.sdfg.arrays)
            for nested_state in node.sdfg.states():
                yield from accesses_beside(nested_state, None, inner, outer)
        elif isinstance(node, nodes.CodeNode):
            yield from (read(e.data.data) for e in state.in_edges(node) if not e.data.is_empty())
            yield from (written(e.data.data, e.data) for e in state.out_edges(node) if not e.data.is_empty())
        elif isinstance(node, nodes.AccessNode):
            for edge in state.all_edges(node):
                if edge.data.is_empty():
                    continue
                # A copy may pass through map scopes
                path = state.memlet_path(edge)
                source, target = path[0].src, path[-1].dst
                if isinstance(source, nodes.AccessNode) and isinstance(target, nodes.AccessNode):
                    yield read(source.data)
                    yield written(target.data, edge.data)


def allocated_in(state: SDFGState, scope: nodes.EntryNode, name: str) -> bool:
    """Whether the container ``name`` of the SDFG of ``state`` is allocated anew in each ``scope``."""
    desc = state.sdfg.arrays[name]
    if not (desc.transient and desc.lifetime.is_automatic) or name in state.sdfg.shared_transients():
        return False
    inside = OrderedSet(state.all_nodes_between(scope, state.exit_node(scope)))
    return all(node in inside for node in state.data_nodes() if node.data == name)


def is_private(state: SDFGState, kernel: nodes.MapEntry, container: tuple[SDFG, str]) -> bool:
    """Whether each thread of ``kernel`` has its own ``container``."""
    sdfg, name = container
    desc = sdfg.arrays[name]
    if sdfg is not state.sdfg:
        return desc.storage == dtypes.StorageType.Register
    # The default storage of a scalar in a kernel is a register
    registers = (dtypes.StorageType.Register, dtypes.StorageType.Default)
    return isinstance(desc, data.Scalar) and desc.storage in registers and allocated_in(state, kernel, name)


def range_outside(map_state: SDFGState, entry: nodes.MapEntry, outer: SDFG) -> subsets.Range:
    """The range of ``entry`` in the symbols of ``outer``."""
    rng = copy.deepcopy(entry.map.range)
    for sdfg in nested_sdfg_chain(map_state.sdfg, outer):
        symbolic.safe_replace(sdfg.parent_nsdfg_node.symbol_mapping, rng.replace)
    return rng


def can_repeat_the_rest(state: SDFGState, kernel: nodes.MapEntry, inner_maps: list[InnerMap]) -> bool:
    """Whether each iteration of the merged kernel, which runs one iteration of ``inner_maps``, may also run the code
    beside them. That code may not access what the maps write, of which each iteration has a part. What it writes in
    memory that threads share must be plain stores that nothing else in the kernel accesses, and the maps must provably
    run, or the stores are lost. What a View or Reference accesses is unknown. A parameter that only some of the maps
    have would repeat the others."""
    if len({frozenset(entry.map.params) for _, entry in inner_maps}) > 1:
        return False
    outer = state.sdfg
    read, written = (
        OrderedSet(
            owner(map_state.sdfg, edge.data.data, outer)
            for map_state, entry in inner_maps
            for edge in edges(map_state, entry)
            if not edge.data.is_empty()
        )
        for edges in (lambda s, entry: s.in_edges(entry), lambda s, entry: s.out_edges(s.exit_node(entry)))
    )
    beside: dict[tuple[SDFG, str], OrderedSet[str]] = {}
    for container, kind in accesses_beside(state, kernel, OrderedSet(entry for _, entry in inner_maps), outer):
        beside.setdefault(container, OrderedSet()).add(kind)
    if not beside:
        return True
    if any(isinstance(sdfg.arrays[name], data.View | data.Reference) for sdfg, name in [*beside, *read, *written]):
        return False
    shared = {c: kinds for c, kinds in beside.items() if not is_private(state, kernel, c)}
    if any(c in written for c in beside) or any(
        kinds != {READ} and (kinds != {STORE} or c in read) for c, kinds in shared.items()
    ):
        return False
    if not any(STORE in kinds for kinds in shared.values()):
        return True
    facts = outer.facts()
    return any(
        all(symbolic.provably_le(begin, end, facts) for begin, end, _ in range_outside(map_state, entry, outer))
        for map_state, entry in inner_maps
    )


def reset_streams(sdfg: SDFG, id_state: SDFGState | None, state: SDFGState, kernel: nodes.MapEntry) -> None:
    """Empties, once at the start of ``sdfg``, the streams that live no longer than the persistent ``kernel``: the host
    allocates them once. ``sdfg`` is the kernel body if it has an ``id_state``, else an SDFG nested in it, which empties
    only its own streams."""
    streams = []
    for name in OrderedSet(node.data for block in sdfg.states() for node in block.data_nodes()):
        if not isinstance(sdfg.arrays[name], data.Stream):
            continue
        holder, held = owner(sdfg, name, state.sdfg)
        if holder is state.sdfg:
            short_lived = id_state is not None and allocated_in(state, kernel, held)
        else:
            short_lived = holder is sdfg and holder.arrays[held].lifetime.is_automatic
        if short_lived:
            streams.append(name)
    if not streams:
        return
    if id_state is None:
        before = sdfg.add_state_before(sdfg.start_block, "reset_streams", is_start_block=True)
    else:
        before = sdfg.add_state_after(id_state, "reset_streams")
    add_resets(before, streams)


def add_resets(state: SDFGState, streams: list[str]) -> None:
    """Empties ``streams`` in the empty ``state``."""
    for name in streams:
        tasklet = state.add_tasklet(f"reset_{name}", {}, {"__stream": None}, "__stream.reset();", dtypes.Language.CPP)
        state.add_edge(
            tasklet, "__stream", state.add_write(name), None, dace.Memlet(data=name, subset="0", dynamic=True)
        )
    # A block that comes late would empty the stream after others have pushed
    add_sync_after(state.parent_graph, state, SyncScope.GRID)


def collected_streams(state: SDFGState) -> list[str]:
    """The streams of the SDFG of ``state`` that lie over an array which ``state`` collects them into, and that a later
    state may push to again. Nothing pops their elements, so they are still counted after ``state``."""
    sdfg, region = state.sdfg, state.parent_graph
    repeats = region is not sdfg or any(nx.has_path(region.nx, e.dst, state) for e in region.out_edges(state))
    streams = []
    for node in state.data_nodes():
        desc = node.desc(sdfg)
        if not (isinstance(desc, data.Stream) and desc.transient and desc.lifetime.is_automatic):
            continue
        used_elsewhere = any(n.data == node.data for s in sdfg.states() if s is not state for n in s.data_nodes())
        if (repeats or used_elsewhere) and sdutil.is_array_stream_view(sdfg, state, node):
            streams.append(node.data)
    return streams


def split_off(state: SDFGState, first: nodes.Node) -> None:
    """Moves the top-level ``first``, with what it needs, into a state of its own ahead of the rest of ``state``."""
    is_map = isinstance(first, nodes.MapEntry)
    last = state.exit_node(first) if is_map else first
    part = OrderedSet(state.scope_subgraph(first).nodes() if is_map else [first])
    part.update(n for n in sdutil.find_upstream_nodes(first, state) if not isinstance(n, nodes.ExitNode))
    part.update(e.dst for e in state.out_edges(last) if isinstance(e.dst, nodes.AccessNode))
    helpers.state_fission(SubgraphView(state, list(part)))


def separate_device_maps(sdfg: SDFG) -> bool:
    """Moves each top-level ``GPU_Device`` map of a state of ``sdfg``, with what it needs, into a state of its own
    ahead of the rest; returns whether any state was split."""
    split = False
    for state in list(sdfg.states()):
        while True:
            entries = [
                n for n in sdutil.dfs_topological_sort(state) if is_gpu_device_map(n) and state.entry_node(n) is None
            ]
            if len(entries) < 2:
                break
            split_off(state, entries[0])
            split = True
    return split


def runs_code(state: SDFGState, node: nodes.Node) -> bool:
    """Whether the top-level ``node`` is a map, a code node, or the target of an array copy."""
    if isinstance(node, nodes.AccessNode):
        plain = lambda n: not isinstance(n.desc(state.sdfg), data.Stream | data.View)
        return plain(node) and any(isinstance(e.src, nodes.AccessNode) and plain(e.src) for e in state.in_edges(node))
    return isinstance(node, nodes.MapEntry | nodes.CodeNode)


def separate_mapped_code(state: SDFGState) -> None:
    """Gives everything that runs code in a part of ``state`` that holds a map its own state, in dataflow order: a
    persistent kernel runs such a part in every thread, and only states end in a grid barrier."""
    while True:
        top = [n for n in sdutil.dfs_topological_sort(state) if state.entry_node(n) is None and runs_code(state, n)]
        for component in dace.sdfg.concurrent_subgraphs(state):
            members = set(component.nodes())
            ordered = [n for n in top if n in members]
            if len(ordered) > 1 and has_map(members, MAPS_IN_KERNEL):
                split_off(state, ordered[0])
                break
        else:
            return


def only_code_in_sequential_maps(state: SDFGState, node: nodes.Node, in_sequential: bool) -> bool:
    """Whether ``node`` is in no scope, or in a chain of sequential maps that hold nothing else. ``in_sequential``: the
    SDFG of ``state`` is itself below a sequential map, so it may hold nothing but that chain."""
    while (parent := state.entry_node(node)) is not None:
        if not isinstance(parent, nodes.MapEntry) or parent.map.schedule != dtypes.ScheduleType.Sequential:
            return False
        if OrderedSet(state.scope_children()[parent]) != OrderedSet((node, state.exit_node(parent))):
            return False
        node = parent
    if not in_sequential:
        return True
    code = [n for n in state.scope_children()[None] if isinstance(n, nodes.EntryNode | nodes.CodeNode)]
    copies = any(isinstance(e.src, nodes.AccessNode) and isinstance(e.dst, nodes.AccessNode) for e in state.edges())
    return state.sdfg.nodes() == [state] and code == [node] and not copies


def bound_check(map_entry: nodes.MapEntry) -> str:
    """Condition selecting the iterations of ``map_entry``'s range; maps never have a negative step."""
    terms = []
    for param, (begin, end, step) in zip(map_entry.map.params, map_entry.map.range, strict=True):
        begin, end = symbolic.symstr(begin), symbolic.symstr(end)
        terms.append(f"({param} >= {begin} and {param} <= {end})")
        if step != 1:
            terms.append(f"(({param} - ({begin})) % ({step}) == 0)")
    return " and ".join(terms)


@properties.make_properties
class NestedGPUDeviceMapLowering(ppl.Pass):
    """Lower nested ``GPU_Device`` maps, directly or behind NestedSDFGs, into one bound-checked kernel.

    The outermost map absorbs the parameters of the maps below it, merging sibling ranges into a bounding box.
    Each absorbed body becomes a nested SDFG guarded by the condition selecting the iterations it owns.
    Bounds must be evaluable where the kernel is launched.

    In a ``GPU_Persistent`` kernel, whose blocks run its whole body, every one-dimensional ``GPU_Device`` map becomes a
    sequential grid-stride loop: over the threads of the grid, or over its blocks if the map has thread-block maps of
    its own. The parts without maps run where codegen would run them (one thread of the grid if they write global
    memory, one thread of each block if they write shared memory, else every thread), and a grid ``Sync`` follows
    every state of the body.
    """

    validate = properties.Property(
        dtype=bool,
        default=True,
        desc="Validate the SDFG once after the pass changed it. Canonicalization turns it off and validates its own "
        "result once, when asked.",
    )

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

    def move_map_to_if(self, state: SDFGState, map_entry: nodes.MapEntry) -> None:
        """Replace a map scope with a bound-checked nested SDFG holding its body."""
        map_exit = required(state.exit_node(map_entry))
        before = [edge for edge in state.in_edges(map_entry) if edge.data.is_empty()]
        after = [edge for edge in state.out_edges(map_exit) if edge.data.is_empty()]
        # The map's own params are defined by the map itself.
        defined = state.symbols_defined_at(map_entry)
        defined.update(map_entry.new_symbols(state.sdfg, state, defined))
        nsdfg_node = helpers.nest_state_subgraph(
            state.sdfg,
            state,
            StateSubgraphView(state, list(state.all_nodes_between(map_entry, map_exit))),
            name=f"if_of_nested_{map_entry.label}",
        )
        inner = nsdfg_node.sdfg
        for sym, sym_type in defined.items():
            if sym not in inner.symbols:
                inner.add_symbol(sym, sym_type)
            nsdfg_node.symbol_mapping.setdefault(sym, sym)

        body_state = inner.nodes()[0]
        guard = ConditionalBlock(f"bound_check_{map_entry.label}", sdfg=inner, parent=inner)
        branch = ControlFlowRegion(f"body_{map_entry.label}", sdfg=inner, parent=guard)
        inner.remove_node(body_state)
        branch.add_node(body_state, is_start_block=True)
        guard.add_branch(condition=CodeBlock(bound_check(map_entry)), branch=branch)
        inner.add_node(guard, is_start_block=True)

        self.dissolve_map_scope(state, map_entry, map_exit)
        # The ordering edges of the old scope also constrain the guarded body that replaces it
        for edge in before:
            if not any(e.data.is_empty() for e in state.edges_between(edge.src, nsdfg_node)):
                state.add_edge(edge.src, edge.src_conn, nsdfg_node, None, dace.Memlet())
        for edge in after:
            if not any(e.data.is_empty() for e in state.edges_between(nsdfg_node, edge.dst)):
                state.add_edge(nsdfg_node, None, edge.dst, edge.dst_conn, dace.Memlet())
        sdutil.set_nested_sdfg_parent_references(state.sdfg)

    def dissolve_map_scope(self, state: SDFGState, map_entry: nodes.MapEntry, map_exit: nodes.MapExit) -> None:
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

    def hoisted_ranges(
        self, state: SDFGState, kernel: nodes.MapEntry, inner_maps: list[InnerMap]
    ) -> list[subsets.Range]:
        """Each inner map's range in the kernel SDFG's symbols; refuses a bound the host cannot evaluate."""
        host_symbols = OrderedSet(state.symbols_defined_at_state()).union(state.sdfg.constants)
        hoisted = []
        for map_state, inner_map in inner_maps:
            rng = range_outside(map_state, inner_map, state.sdfg)
            unavailable = sorted(str(s) for s in rng.free_symbols if str(s) not in host_symbols)
            if unavailable:
                raise NotImplementedError(
                    f"Cannot absorb {inner_map.map.label} into {kernel.map.label}: its "
                    f"range {rng} names {unavailable}, undefined where the grid is sized"
                )
            hoisted.append(rng)
        return hoisted

    def fresh_param_names(self, state: SDFGState, kernel: nodes.MapEntry, inner_maps: list[InnerMap]) -> dict[str, str]:
        """New names for inner params clashing with a kernel param, or with a symbol or a binding on the way down,
        where an absorbed param becomes a symbol; siblings share."""
        scope_sdfgs = OrderedSet(sdfg for s, _ in inner_maps for sdfg in nested_sdfg_chain(s.sdfg, state.sdfg))
        scope_sdfgs.add(state.sdfg)
        inner_params = OrderedSet(p for _, m in inner_maps for p in m.map.params)
        clashing = OrderedSet(kernel.map.params).union(*(sdfg.symbols for sdfg in scope_sdfgs))
        absorbed = OrderedSet(entry for _, entry in inner_maps)
        for sdfg in scope_sdfgs - {state.sdfg}:
            clashing |= bound_names(sdfg, absorbed)
        taken = clashing.union(inner_params, *(sdfg.arrays for sdfg in scope_sdfgs))
        fresh: dict[str, str] = {}
        for param in inner_params & clashing:
            fresh[param] = dace.utils.find_new_name(param, taken)
            taken.add(fresh[param])
        return fresh

    def rename_params(self, inner_maps: list[InnerMap], fresh: dict[str, str]) -> None:
        for map_state, inner_map in inner_maps:
            repl = {p: fresh[p] for p in inner_map.map.params if p in fresh}
            if not repl:
                continue
            # Range of the outer scope, with the names of the outer scope
            outer_range = copy.deepcopy(inner_map.map.range)
            symbolic.safe_replace(repl, map_state.scope_subgraph(inner_map).replace_dict)
            inner_map.map.params = [fresh.get(p, p) for p in inner_map.map.params]
            inner_map.map.range = outer_range

    def align_params(self, state: SDFGState, inner_maps: list[InnerMap]) -> None:
        """Gives maps with equal ranges the params of the first one, so that they can share the kernel."""
        if len({frozenset(entry.map.params) for _, entry in inner_maps}) == 1:
            return
        if len({str(range_outside(map_state, entry, state.sdfg)) for map_state, entry in inner_maps}) != 1:
            return
        params = inner_maps[0][1].map.params
        for map_state, entry in inner_maps[1:]:
            used = OrderedSet(map_state.scope_subgraph(entry).free_symbols)
            used |= OrderedSet(map_state.sdfg.symbols) | OrderedSet(map_state.sdfg.arrays)
            if used & (OrderedSet(params) - OrderedSet(entry.map.params)):
                return
        for map_state, entry in inner_maps[1:]:
            self.rename_params([(map_state, entry)], dict(zip(entry.map.params, params, strict=True)))

    def split(self, state: SDFGState, kernel: nodes.MapEntry, may_stay_whole: bool) -> None:
        """Splits ``kernel``, which would need a grid barrier between its maps, into one kernel per part, or leaves
        it whole with a warning if the parts depend on each other across iterations.

        :param may_stay_whole: Whether the code beside the maps is right in a kernel that keeps them nested.
        :raises NotImplementedError: The kernel cannot be split and may not stay whole.
        """
        children = [n for n in state.scope_children()[kernel] if n is not state.exit_node(kernel)]
        matched = {"map_entry": kernel}
        if len(children) == 1 and isinstance(children[0], nodes.NestedSDFG):
            # Fission splits a nested SDFG at its states
            matched["nested_sdfg"] = children[0]
            separate_device_maps(children[0].sdfg)
        try:
            MapFission.apply_to(state.sdfg, expr_index=len(matched) - 1, verify=True, annotate=False, **matched)
        except ValueError as error:
            if not may_stay_whole:
                raise NotImplementedError(
                    f"The kernel {kernel.map.label} runs code beside its nested device maps that needs their whole result "
                    "or may run only once, and it cannot be split. Put that code into a map of its own"
                ) from error
            warnings.warn(
                f"The device maps nested in {kernel.map.label} depend on each other across iterations and the "
                "kernel cannot be split; they stay nested"
            )
            return
        # Only this state changed, and absorbing the new kernels reads the memlets of their nested SDFGs
        propagation.propagate_memlets_state(state.sdfg, state)

    def absorb(self, state: SDFGState, kernel: nodes.MapEntry) -> int:
        """Absorb the outermost ``GPU_Device`` maps below ``kernel`` one layer at a time; a layer that cannot share
        it splits it. Returns how many were absorbed."""
        absorbed = 0
        while inner_maps := list(gpu_maps_below(state, kernel)):
            self.align_params(state, inner_maps)
            can_repeat = can_repeat_the_rest(state, kernel, inner_maps)
            if not can_repeat or not same_iteration(inner_maps):
                self.split(state, kernel, may_stay_whole=can_repeat)
                break
            absorbed += self.merge(state, kernel, inner_maps)
        return absorbed

    def merge(self, state: SDFGState, kernel: nodes.MapEntry, inner_maps: list[InnerMap]) -> int:
        """Merge the independent ``inner_maps`` into ``kernel``; returns how many."""
        hoisted = self.hoisted_ranges(state, kernel, inner_maps)
        self.rename_params(inner_maps, self.fresh_param_names(state, kernel, inner_maps))

        # Siblings sharing a param get a bounding box; each guard drops what its body does not own.
        ranges: dict[str, subsets.Range] = {}
        param_types: dict[str, dtypes.typeclass] = {}
        for (map_state, inner_map), rng in zip(inner_maps, hoisted, strict=True):
            param_types.update(inner_map.new_symbols(map_state.sdfg, map_state, {}))
            for dim, param in enumerate(inner_map.map.params):
                one = subsets.Range([rng[dim]])
                ranges[param] = one if param not in ranges else subsets.union(ranges[param], one, state.sdfg.facts())
                if ranges[param] is None:
                    raise NotImplementedError(f"Cannot bound the union of the ranges of {param}")

        kernel.map.params.extend(ranges)
        kernel.map.range = subsets.Range(list(kernel.map.range) + [merged[0] for merged in ranges.values()])

        for map_state, inner_map in inner_maps:
            self.move_map_to_if(map_state, inner_map)

        # Every NestedSDFG on the way down binds the absorbed params, which no inner map binds any more.
        for map_state, _ in inner_maps:
            for sdfg in nested_sdfg_chain(map_state.sdfg, state.sdfg):
                for param in ranges:
                    if param not in sdfg.symbols:
                        sdfg.add_symbol(param, param_types[param])
                    sdfg.parent_nsdfg_node.symbol_mapping.setdefault(param, param)
        return len(inner_maps)

    def lower_persistent(self, state: SDFGState, kernel: nodes.MapEntry) -> int:
        """Lower the ``GPU_Device`` maps and the grid barriers of the persistent kernel ``kernel``; returns how many
        maps."""
        # Lowered already: its grid barriers are Sync nodes
        if has_grid_sync(state, kernel):
            return 0
        kernel_exit = state.exit_node(kernel)
        inside = list(state.all_nodes_between(kernel, kernel_exit))
        if len(inside) == 1 and isinstance(inside[0], nodes.NestedSDFG):
            body_node = inside[0]
        else:
            body_node = helpers.nest_state_subgraph(
                state.sdfg, state, StateSubgraphView(state, inside), name=f"{kernel.map.label}_body"
            )
        body = body_node.sdfg

        id_state, ids = self.add_grid_position(body)
        lowered = self.stride_device_maps(body, id_state, ids)
        if has_map([n for s in body.states() for n in s.nodes()], (dtypes.ScheduleType.GPU_Device,)):
            raise NotImplementedError(f"The persistent kernel {kernel.map.label} has device maps nested in others")

        self.synchronize(body, id_state, ids, state, kernel)
        share_among_threads(state.sdfg, [e.data.data for e in state.out_edges(kernel_exit) if not e.data.is_empty()])
        for inner in list(body.all_sdfgs_recursive()):
            share_among_threads(inner, [n.data for s in inner.states() for n in s.data_nodes() if is_written(s, n)])
        return lowered

    def add_grid_position(self, body: SDFG) -> tuple[SDFGState, dict[str, str]]:
        """A start state of ``body`` that reads the grid position of the thread once; returns it and the symbols that
        hold the block, the number of blocks, the thread and the number of threads of a block."""
        taken = OrderedSet(body.symbols) | OrderedSet(body.arrays) | OrderedSet(body.free_symbols)
        ids = {}
        for key in GRID_POSITION:
            ids[key] = dace.utils.find_new_name(f"__dace_{key}", taken)
            taken.add(ids[key])
        start = body.start_block
        id_state = body.add_state("persistent_ids", is_start_block=True)
        body.add_edge(id_state, start, dace.InterstateEdge(assignments={ids[k]: f"{ids[k]}_value" for k in ids}))
        tasklet = id_state.add_tasklet(
            "persistent_ids",
            {},
            {f"__{k}": None for k in ids},
            "\n".join(f"__{k} = {GRID_POSITION[k]};" for k in ids),
            language=dtypes.Language.CPP,
        )
        for key, name in ids.items():
            # 64 bits, so that grid-stride products such as ``(blk * nthr + tid) * step`` cannot overflow
            body.add_scalar(f"{name}_value", dtypes.int64, storage=dtypes.StorageType.Register, transient=True)
            id_state.add_edge(
                tasklet, f"__{key}", id_state.add_write(f"{name}_value"), None, dace.Memlet(f"{name}_value[0]")
            )
            body.add_symbol(name, dtypes.int64)
        return id_state, ids

    def run_dynamic_thread_block_maps_per_thread(self, state: SDFGState, entry: nodes.MapEntry) -> bool:
        """Makes the thread-block maps with a dynamic range below the device map ``entry`` sequential, as codegen runs
        them in each thread; returns whether thread-block maps remain, which spread each iteration over a block.

        :raises NotImplementedError: Both kinds are below ``entry``: the block-strided loop the static ones need would
                                     run each dynamic one in every thread of the block.
        """
        tblock = []
        for node, parent in state.scope_subgraph(entry).all_nodes_recursive():
            if isinstance(node, nodes.MapEntry) and dtypes.is_static_thread_block(node.map.schedule):
                tblock.append((node, sdutil.has_dynamic_map_inputs(parent, node)))
        dynamic = [node for node, is_dynamic in tblock if is_dynamic]
        if dynamic and len(dynamic) != len(tblock):
            raise NotImplementedError(
                f"The device map {entry.map.label} of a persistent kernel mixes thread-block maps with static and "
                "dynamic ranges"
            )
        for node in dynamic:
            node.map.schedule = dtypes.ScheduleType.Sequential
        return bool(tblock) and not dynamic

    def stride_device_maps(
        self, body: SDFG, id_state: SDFGState | None, ids: dict[str, str], in_sequential: bool = False
    ) -> int:
        """Turns the device maps of ``body``, also those below sequential maps and NestedSDFGs, which every thread runs,
        into sequential grid-stride loops; returns how many. No barrier or guard is emitted below a sequential map, so
        a device map there must be the only code.

        :raises NotImplementedError: A device map below a sequential map has other code beside it.
        """
        blk, nblk, tid, nthr = (symbolic.pystr_to_symbolic(ids[k]) for k in ("blk", "nblk", "tid", "nthr"))
        lowered = 0
        for region_state in [s for s in body.states() if s is not id_state]:
            outermost = [
                node
                for node in region_state.nodes()
                if not is_in_scope(body, region_state, node, [dtypes.ScheduleType.GPU_Device])
            ]
            holders = [n for n in outermost if has_map([n], (dtypes.ScheduleType.GPU_Device,))]
            for node in holders:
                if not only_code_in_sequential_maps(region_state, node, in_sequential):
                    raise NotImplementedError(
                        f"A persistent kernel has device maps nested in others: {node} is not the only code below a "
                        "sequential map"
                    )
            for call in [n for n in holders if isinstance(n, nodes.NestedSDFG)]:
                bind_grid_position(call, ids)
                below = in_sequential or region_state.entry_node(call) is not None
                lowered += self.stride_device_maps(call.sdfg, None, ids, below)
            for entry in [n for n in holders if is_gpu_device_map(n)]:
                if len(entry.map.params) != 1:
                    raise NotImplementedError(f"The device map {entry.map.label} of a persistent kernel is not 1D")
                begin, end, step = entry.map.range[0]
                if self.run_dynamic_thread_block_maps_per_thread(region_state, entry):
                    # The thread-block maps of the map spread each iteration over the threads of a block
                    first, stride = begin + blk * step, nblk * step
                else:
                    first, stride = begin + (blk * nthr + tid) * step, nblk * nthr * step
                entry.map.range = subsets.Range([(first, end, stride)])
                entry.map.schedule = dtypes.ScheduleType.Sequential
                lowered += 1
            propagation.propagate_memlets_state(body, region_state)
        return lowered

    def synchronize(
        self,
        sdfg: SDFG,
        id_state: SDFGState | None,
        ids: dict[str, str],
        kernel_state: SDFGState,
        kernel: nodes.MapEntry,
    ) -> None:
        """Runs the map-free parts of the states of ``sdfg`` where codegen would and puts a grid barrier after every
        state, also in the NestedSDFGs that hold maps."""
        first_block = f"{ids['blk']} == 0"
        conditions = {"grid": f"{first_block} and {ids['tid']} == 0", "block": f"{ids['tid']} == 0"}
        for state in [s for s in sdfg.states() if s is not id_state]:
            separate_mapped_code(state)
        states = [s for s in sdfg.states() if s is not id_state]
        collected = {state: collected_streams(state) for state in states}
        for state in states:
            region = state.parent_graph
            # The block of ``region`` the barrier follows
            last = state
            for component in dace.sdfg.concurrent_subgraphs(state):
                component_nodes = list(component.nodes())
                if has_map(component_nodes, MAPS_IN_KERNEL):
                    for node in component_nodes:
                        if isinstance(node, nodes.NestedSDFG) and state.entry_node(node) is None:
                            bind_grid_position(node, ids)
                            self.synchronize(node.sdfg, None, ids, kernel_state, kernel)
                    continue
                scope = write_scope(sdfg, state, component_nodes)
                together = copies_with_the_block(state, component_nodes)
                if scope == "thread" or (together and scope == "block"):
                    continue
                # Guarded ahead of the rest of the state, which it does not depend on
                whole = len(component_nodes) == state.number_of_nodes()
                part = state if whole else helpers.state_fission(SubgraphView(state, component_nodes))
                guard = guard_block(region, part, first_block if together else conditions[scope])
                if whole:
                    last = guard
                    break
            sync = add_sync_after(region, last, SyncScope.GRID)
            if collected[state]:
                add_resets(region.add_state_after(sync, "reset_collected"), collected[state])
        reset_streams(sdfg, id_state, kernel_state, kernel)

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, object]) -> int | None:
        """Lower every nested ``GPU_Device`` map; returns how many, or ``None`` if there were none.

        :raises NotImplementedError: A bound cannot be evaluated at the kernel launch.
        """
        lowered = 0
        for nsdfg in sdfg.all_sdfgs_recursive():
            for state in nsdfg.states():
                # A split leaves new kernels in the state
                done: OrderedSet[nodes.MapEntry] = OrderedSet()
                while pending := [n for n in state.scope_children()[None] if is_gpu_device_map(n) and n not in done]:
                    done.add(pending[0])
                    lowered += self.absorb(state, pending[0])
                for kernel in [
                    n
                    for n in state.scope_children()[None]
                    if isinstance(n, nodes.MapEntry) and n.map.schedule == dtypes.ScheduleType.GPU_Persistent
                ]:
                    lowered += self.lower_persistent(state, kernel)
        if lowered:
            # The index of a thread in the grid has 64 bits
            for nsdfg in sdfg.all_sdfgs_recursive():
                for state in nsdfg.states():
                    widen_mapped_symbols(state)
        if lowered and self.validate:
            sdfg.validate()
        return lowered or None
