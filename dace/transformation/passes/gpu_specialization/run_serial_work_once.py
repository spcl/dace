# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Runs the serial parts of a persistent kernel only once.

Problem: all threads of a persistent kernel run its whole body. Code outside of maps therefore runs once per thread.
That is wrong for a write to memory that threads share::

    map blk (GPU_Persistent):
        total[0] += 1           # global memory: added once per thread

Idea: guard each such part, depending on who needs the write::

    map blk (GPU_Persistent):
        if blk == 0:            # global memory: one block ...
            map once (GPU_ThreadBlock, 1 iteration):   # ... and one thread of it
                total[0] += 1

Shared memory and per-block arrays need one thread of each block. Registers need every thread.
"""

from collections.abc import Iterable
from typing import Any

from ordered_set import OrderedSet

from dace import Memlet, data, dtypes, properties, symbolic
from dace.libraries.standard.environments.cuda import BlockBarrier, BlockCollective, BlockShare, QueueReset
from dace.sdfg import SDFG, SDFGState, nodes
from dace.sdfg.state import StateSubgraphView
from dace.sdfg.utils import concurrent_subgraphs, is_array_stream_view
from dace.transformation import gpu_helpers, helpers
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.gpu_specialization.helpers.kernel_accesses import Level, declares
from dace.transformation.passes.gpu_specialization.helpers.program_walk import Container, Containers
from dace.transformation.passes.gpu_strided_maps import _wrap_in_map
from dace.transformation.passes.lower_dynamic_thread_block_maps import forward_symbols, guard_block
from dace.transformation.passes.lower_persistent_gpu_maps import (
    is_run_by_every_thread,
    is_shared_out,
    is_spread_over_threads,
)
from dace.transformation.passes.move_array_out_of_kernel import MoveArrayOutOfKernel, fits_registers

NUM_POPPED = data.Stream.NUM_POPPED_CONNECTOR

#: The symbol that holds the block of the grid, in the body of a persistent kernel and below
BLOCK = "__dace_blk"

#: The memory that all threads of the grid share
GRID_STORAGES = (dtypes.StorageType.GPU_Global, dtypes.StorageType.CPU_Pinned)


def restrict_threads(state: SDFGState, component: OrderedSet, one_thread: bool, one_block: bool) -> None:
    """Lets one thread of each block (``one_thread``), or only the first block (``one_block``), run ``component``."""
    ends = OrderedSet(n for n in component if isinstance(n, nodes.AccessNode) and state.in_degree(n) == 0)
    ends |= OrderedSet(n for n in component if isinstance(n, nodes.AccessNode) and state.out_degree(n) == 0)
    # A plain copy has only end nodes, so keep them all
    part = StateSubgraphView(state, list(component - ends or component))
    call = helpers.nest_state_subgraph(state.sdfg, state, part, name=f"once_{state.label}")
    guarded = call
    if one_thread:
        entry = _wrap_in_map(state, call, ["__dace_once"], ["0:1"], dtypes.ScheduleType.GPU_ThreadBlock)
    if one_thread and one_block:
        scope = state.scope_subgraph(entry)
        guarded = helpers.nest_state_subgraph(state.sdfg, state, scope, name=f"first_block_{state.label}")
    if one_block:
        guard_block(guarded.sdfg, guarded.sdfg.start_block, f"{BLOCK} == 0")
        forward_symbols(state, guarded, [BLOCK])


def written_containers(state: SDFGState, node: nodes.CodeNode) -> set[str]:
    return {edge.data.data for edge in state.out_edges(node) if not edge.data.is_empty()}


def is_used_outside(state: SDFGState, component: OrderedSet, name: str) -> bool:
    """Whether code outside of ``component`` uses ``name``."""
    return (
        not state.sdfg.arrays[name].transient
        or name in state.sdfg.shared_transients()
        or any(node.data == name and node not in component for node in state.data_nodes())
    )


def who_needs(state: SDFGState, name: str) -> Level | None:
    """Which threads must write ``name``: each thread, one per block, or one per grid. ``None`` for other storage."""
    desc = state.sdfg.arrays[name]
    if desc.storage == dtypes.StorageType.Register:
        return Level.THREAD
    if desc.storage == dtypes.StorageType.GPU_Shared:
        return Level.BLOCK
    if desc.storage not in GRID_STORAGES:
        return None
    if not desc.transient or isinstance(desc, (data.View, data.Reference, data.Stream)):
        return Level.GRID
    # MoveArrayOutOfKernel gives a small array to each thread, and a large array to each block
    is_updated = any(
        edge.data.wcr is not None and edge.data.data == name for s in state.sdfg.states() for edge in s.edges()
    )
    is_small = not is_updated and fits_registers(desc, MoveArrayOutOfKernel().register_limit)
    return Level.THREAD if is_small else Level.BLOCK


def updates_global_memory(part: StateSubgraphView, state: SDFGState) -> bool:
    """Whether ``part`` must not run twice: it uses a stream, or updates or rewrites global or pinned memory."""
    edges = OrderedSet(edge for node in part.nodes() for edge in state.all_edges(node) if not edge.data.is_empty())
    inside = [
        (edge.data, parent.sdfg)
        for edge, parent in part.all_edges_recursive()
        if parent is not part and isinstance(edge.data, Memlet) and not edge.data.is_empty()
    ]
    for memlet, sdfg in [*((edge.data, state.sdfg) for edge in edges), *inside]:
        desc = sdfg.arrays[memlet.data]
        if isinstance(desc, data.Stream) or (memlet.wcr is not None and desc.storage in GRID_STORAGES):
            return True
    if any(isinstance(node, nodes.NestedSDFG) for node in part.nodes()):
        return False  # Equal connector names do not show that an element changes
    read = {edge.src.data for edge in edges if isinstance(edge.src, nodes.AccessNode)}
    written = {edge.dst.data for edge in edges if isinstance(edge.dst, nodes.AccessNode)}
    descs = [state.sdfg.arrays[name] for name in read & written]
    return any(desc.storage in GRID_STORAGES and not desc.transient for desc in descs)


def guard_part(state: SDFGState, component: OrderedSet, written: set[str]) -> bool:
    """Guards ``component`` if its writes need it, and returns whether it did."""
    part = StateSubgraphView(state, list(component))
    counted = [n.data for n in component if isinstance(n, nodes.AccessNode) and NUM_POPPED in n.out_connectors]
    if any(state.sdfg.arrays[name].storage == dtypes.StorageType.GPU_Shared for name in written if counted):
        raise NotImplementedError(
            f"State {state.label} of a persistent kernel counts what it pops from {counted[0]} into shared memory. Let each "
            "thread pop an element"
        )
    inside = [node for node, _ in part.all_nodes_recursive() if isinstance(node, nodes.Tasklet)]
    if any(declares(tasklet, BlockBarrier, BlockCollective, QueueReset) for tasklet in inside):
        return False  # A whole block runs this part together
    results = [name for name in written if is_used_outside(state, component, name)]
    needed = OrderedSet(who_needs(state, name) for name in results or written) - {None}
    if not needed:
        return False
    if len(needed) > 1 and updates_global_memory(part, state):
        raise NotImplementedError(
            f"State {state.label} of a persistent kernel pushes to a stream or updates memory once and computes a value that several "
            f"threads need, both in the part that writes {sorted(written)}. Put the two into states of their own"
        )
    level = min(needed)
    one_thread = not any(declares(tasklet, BlockShare) for tasklet in inside)
    if level == Level.THREAD or (level == Level.BLOCK and not one_thread):
        return False
    restrict_threads(state, component, one_thread, one_block=level == Level.GRID)
    return True


def give_updates_a_tasklet(state: SDFGState, component: OrderedSet) -> list[nodes.Tasklet]:
    """Turns each WCR copy between access nodes outside of maps into a tasklet, which can be guarded."""
    tasklets = []
    for source in [n for n in component if isinstance(n, nodes.AccessNode) and is_run_by_every_thread(state, n)]:
        for edge in state.out_edges(source):
            if not isinstance(edge.dst, nodes.AccessNode) or edge.data.wcr is None:
                continue
            taken, given = edge.data.get_src_subset(edge, state), edge.data.get_dst_subset(edge, state)
            if given.num_elements() != 1:
                raise NotImplementedError(
                    f"State {state.label} of a persistent kernel updates {edge.dst.data} from {source.data} beside a map. "
                    "Put the update into a state of its own"
                )
            tasklet = state.add_tasklet(f"update_{edge.dst.data}", {"i"}, {"o"}, "o = i")
            state.add_edge(source, edge.src_conn, tasklet, "i", Memlet(data=source.data, subset=taken))
            state.add_edge(
                tasklet, "o", edge.dst, edge.dst_conn, Memlet(data=edge.dst.data, subset=given, wcr=edge.data.wcr)
            )
            state.remove_edge(edge)
            tasklets.append(tasklet)
    return tasklets


def pushes_beside_arrays(sdfg: SDFG, containers: Containers) -> set[Container]:
    """The streams that get pushes in a state that does not collect them into an array."""
    return {
        containers(state.sdfg, node.data, state)
        for node, state in sdfg.all_nodes_recursive()
        if isinstance(node, nodes.AccessNode)
        and isinstance(node.desc(state), data.Stream)
        and not is_array_stream_view(state.sdfg, state, node)
        and any(not isinstance(state.memlet_path(e)[0].src, nodes.NestedSDFG) for e in state.in_edges(node))
    }


def add_resets(before: SDFGState, streams: Iterable[str]) -> None:
    for stream in streams:
        tasklet = before.add_tasklet(f"reset_{stream}", {}, {"__stream"}, "__stream.reset();", dtypes.Language.CPP)
        tasklet.environments = {QueueReset.full_class_path()}
        before.add_edge(
            tasklet, "__stream", before.add_write(stream), None, Memlet(data=stream, subset="0", dynamic=True)
        )


def reset_collected(state: SDFGState, containers: Containers, pushed_beside: set[Container]) -> int:
    """Resets, before ``state``, the streams that ``state`` collects into an array. Nothing else pops them."""
    streams = OrderedSet(
        node.data
        for node in state.data_nodes()
        if isinstance(node.desc(state), data.Stream)
        and state.in_degree(node) > 0
        and is_array_stream_view(state.sdfg, state, node)
    )
    for stream in streams:
        if containers(state.sdfg, stream, state) in pushed_beside:
            raise NotImplementedError(
                f"State {state.label} of a persistent kernel collects the elements of {stream} in an array, and another "
                "state pushes to it as well. Push and collect in one state"
            )
    if streams:
        is_start = state.parent_graph.start_block is state
        label = f"reset_streams_of_{state.label}"
        add_resets(state.parent_graph.add_state_before(state, label, is_start_block=is_start), streams)
    return len(streams)


def reset_own_streams(body: SDFG) -> int:
    """Resets the streams of a nested SDFG at its start, because the host allocates them only once."""
    streams = [
        name
        for name, desc in body.arrays.items()
        if isinstance(desc, data.Stream) and desc.transient and desc.lifetime.is_automatic
    ]
    if streams:
        add_resets(body.add_state_before(body.start_block, "reset_streams", is_start_block=True), streams)
    return len(streams)


@properties.make_properties
class RunSerialWorkOnce(ppl.Pass):
    """Guards the serial parts of persistent kernels (see the module docstring) and resets their streams.

    Runs after :class:`~dace.transformation.passes.lower_persistent_gpu_maps.LowerPersistentGPUMaps`.
    """

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, _: dict[str, Any]) -> int | None:
        """:returns: the number of parts guarded and streams emptied, or ``None``."""
        changed = 0
        containers = Containers()
        pushed_beside = pushes_beside_arrays(sdfg, containers)
        for _, state, kernel in gpu_helpers.gpu_kernels(sdfg):
            if kernel.map.schedule != dtypes.ScheduleType.GPU_Persistent or kernel.map.schedule.grid_strided:
                continue  # A grid-strided kernel has no serial parts
            # Read the block size now. The one-iteration maps added below would hide it.
            dimensions = gpu_helpers.kernel_dimensions(kernel, state.scope_subgraph(kernel))
            found = 0
            for call in [node for node in state.scope_children()[kernel] if isinstance(node, nodes.NestedSDFG)]:
                if BLOCK not in call.sdfg.symbols:
                    call.sdfg.add_symbol(BLOCK, dtypes.int64)
                call.symbol_mapping[BLOCK] = symbolic.pystr_to_symbolic(kernel.map.params[0])
                found += self.run_once(call.sdfg, containers, pushed_beside)
            if found and not dimensions.has_tbmap and kernel.map.schedule.block_size is None:
                kernel.map.schedule = kernel.map.schedule.replace(block_size=dimensions.block_size)
            changed += found
        return changed or None

    def run_once(self, body: SDFG, containers: Containers, pushed_beside: set[Container]) -> int:
        """Guards the serial parts of ``body``, and of nested SDFGs that share work between threads."""
        changed = 0
        for state in list(body.states()):
            for view in concurrent_subgraphs(state):
                component = OrderedSet(view.nodes())
                has_map = any(isinstance(node, nodes.MapEntry) for node in component)
                if has_map or is_spread_over_threads(view) or is_shared_out(view):
                    serial = [node for node in component if is_run_by_every_thread(state, node)]
                    for call in [node for node in serial if isinstance(node, nodes.NestedSDFG)]:
                        if is_spread_over_threads(call.sdfg) or is_shared_out(call.sdfg):
                            forward_symbols(state, call, [BLOCK])
                            changed += self.run_once(call.sdfg, containers, pushed_beside)
                            changed += reset_own_streams(call.sdfg)
                        else:
                            changed += guard_part(state, OrderedSet([call]), written_containers(state, call))
                    updates = give_updates_a_tasklet(state, component)
                    for tasklet in [*(node for node in serial if isinstance(node, nodes.Tasklet)), *updates]:
                        changed += guard_part(state, OrderedSet([tasklet]), written_containers(state, tasklet))
                    continue
                changed += guard_part(state, component, view.read_and_write_sets()[1])
            changed += reset_collected(state, containers, pushed_beside)
        return changed
