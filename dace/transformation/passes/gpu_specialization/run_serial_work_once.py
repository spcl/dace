# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Runs what a persistent kernel does outside of its maps once, and not in every thread."""

from typing import Any

from ordered_set import OrderedSet

from dace import Memlet, data, dtypes, properties, symbolic
from dace.libraries.standard.environments.cuda import BlockBarrier, BlockCollective, BlockShare, QueueReset
from dace.sdfg import SDFG, SDFGState, nodes
from dace.sdfg.state import StateSubgraphView
from dace.sdfg.utils import concurrent_subgraphs
from dace.transformation import gpu_helpers, helpers
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.gpu_specialization.helpers.kernel_accesses import declares
from dace.transformation.passes.gpu_strided_maps import _wrap_in_map
from dace.transformation.passes.lower_dynamic_thread_block_maps import forward_symbols, guard_block
from dace.transformation.passes.lower_persistent_gpu_maps import is_shared_out, is_spread_over_threads

#: The symbol that holds the block of the grid, in the body of a persistent kernel and below
BLOCK = "__dace_blk"


def restrict_threads(state: SDFGState, component: OrderedSet, one_thread: bool, one_block: bool) -> None:
    """Moves ``component`` into a nested SDFG. With ``one_thread``, a thread-block map of one iteration around it lets one
    thread of each block run it. With ``one_block``, a guard lets only the first block run it."""
    ends = OrderedSet(n for n in component if isinstance(n, nodes.AccessNode) and state.in_degree(n) == 0)
    ends |= OrderedSet(n for n in component if isinstance(n, nodes.AccessNode) and state.out_degree(n) == 0)
    # A copy has no other nodes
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


def guard_part(state: SDFGState, component: OrderedSet, written: set[str]) -> bool:
    """Runs ``component`` in one thread, or in the threads of one block if each does a part, if what it writes needs
    that; returns whether it does."""
    storages = {state.sdfg.arrays[name].storage for name in written}
    if dtypes.StorageType.Register in storages:
        return False  # Every thread needs the value
    inside = [
        n for n, _ in StateSubgraphView(state, list(component)).all_nodes_recursive() if isinstance(n, nodes.Tasklet)
    ]
    if any(declares(tasklet, BlockBarrier, BlockCollective, QueueReset) for tasklet in inside):
        return False  # The threads of a block run it together
    one_thread = not any(declares(tasklet, BlockShare) for tasklet in inside)
    if dtypes.StorageType.GPU_Shared in storages:
        if not one_thread:
            return False
        restrict_threads(state, component, one_thread, one_block=False)
    elif storages & {dtypes.StorageType.GPU_Global, dtypes.StorageType.CPU_Pinned}:
        restrict_threads(state, component, one_thread, one_block=True)
    else:
        return False
    return True


def reset_streams(state: SDFGState) -> int:
    """Empties the streams of ``state`` before it, if they live no longer than the kernel: the host allocates them once."""
    streams = OrderedSet(
        node.data
        for node in state.data_nodes()
        if isinstance(node.desc(state), data.Stream) and node.desc(state).lifetime.is_automatic
    )
    # A state that takes elements which it has not pushed itself needs those of the states before it
    streams -= OrderedSet(node.data for node in state.data_nodes() if state.in_degree(node) == 0)
    if not streams:
        return 0
    before = state.parent_graph.add_state_before(
        state, f"reset_streams_of_{state.label}", is_start_block=state.parent_graph.start_block is state
    )
    for stream in streams:
        tasklet = before.add_tasklet(f"reset_{stream}", {}, {"__stream"}, "__stream.reset();", dtypes.Language.CPP)
        tasklet.environments = {QueueReset.full_class_path()}
        before.add_edge(
            tasklet, "__stream", before.add_write(stream), None, Memlet(data=stream, subset="0", dynamic=True)
        )
    return len(streams)


@properties.make_properties
class RunSerialWorkOnce(ppl.Pass):
    """Guards the parts of a persistent kernel that write global or shared memory outside of its maps, so that one thread
    of the grid or of each block runs them, and empties its streams before each state that uses them.

    Runs after :class:`~dace.transformation.passes.lower_persistent_gpu_maps.LowerPersistentGPUMaps`.
    """

    CATEGORY: str = "Code Generation"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, _: dict[str, Any]) -> int | None:
        """:returns: the number of parts guarded and streams emptied, or ``None``."""
        changed = 0
        for _, state, kernel in gpu_helpers.gpu_kernels(sdfg):
            if kernel.map.schedule != dtypes.ScheduleType.GPU_Persistent or kernel.map.schedule.grid_strided:
                continue  # The kernel of a grid-strided map runs only that map
            # The maps of one iteration that this pass adds do not tell how many threads the block has
            dimensions = gpu_helpers.kernel_dimensions(kernel, state.scope_subgraph(kernel))
            found = 0
            for call in [node for node in state.scope_children()[kernel] if isinstance(node, nodes.NestedSDFG)]:
                if BLOCK not in call.sdfg.symbols:
                    call.sdfg.add_symbol(BLOCK, dtypes.int64)
                call.symbol_mapping[BLOCK] = symbolic.pystr_to_symbolic(kernel.map.params[0])
                found += self.run_once(call.sdfg)
            if found and not dimensions.has_tbmap and kernel.map.schedule.block_size is None:
                kernel.map.schedule = kernel.map.schedule.replace(block_size=dimensions.block_size)
            changed += found
        return changed or None

    def run_once(self, body: SDFG) -> int:
        """Handles the states of ``body`` and of the nested SDFGs in it whose maps are spread over the threads."""
        changed = 0
        for state in list(body.states()):
            for view in concurrent_subgraphs(state):
                component = OrderedSet(view.nodes())
                has_map = any(isinstance(node, nodes.MapEntry) for node in component)
                if has_map or is_spread_over_threads(view) or is_shared_out(view):
                    for call in [node for node in component if isinstance(node, nodes.NestedSDFG)]:
                        is_spread = is_spread_over_threads(call.sdfg) or is_shared_out(call.sdfg)
                        if state.entry_node(call) is None and is_spread:
                            forward_symbols(state, call, [BLOCK])
                            changed += self.run_once(call.sdfg)
                        elif state.entry_node(call) is None:
                            changed += guard_part(state, OrderedSet([call]), written_containers(state, call))
                    for tasklet in [node for node in component if isinstance(node, nodes.Tasklet)]:
                        if state.entry_node(tasklet) is None:
                            changed += guard_part(state, OrderedSet([tasklet]), written_containers(state, tasklet))
                    continue
                changed += guard_part(state, component, view.read_and_write_sets()[1])
            changed += reset_streams(state)
        return changed
