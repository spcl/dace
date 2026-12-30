# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Runs what a persistent kernel does outside of its maps once, and not in every thread."""

from typing import Any

from ordered_set import OrderedSet

from dace import Memlet, data, dtypes, properties
from dace.libraries.standard.nodes.sync import Sync, SyncScope
from dace.sdfg import SDFG, SDFGState, nodes
from dace.sdfg.state import StateSubgraphView
from dace.sdfg.utils import concurrent_subgraphs
from dace.transformation import gpu_helpers, helpers
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.lower_dynamic_thread_block_maps import forward_symbols, guard_block
from dace.transformation.passes.lower_persistent_gpu_maps import add_grid_position


def single_thread_condition(state: SDFGState, component: OrderedSet, ids: dict[str, str]) -> str | None:
    """Which thread runs ``component``: one of the grid if it writes global memory, one of each block if it writes
    shared memory, and every thread (``None``) if it writes registers, runs a map, or writes nothing."""
    if any(isinstance(node, nodes.EntryNode) for node in component):
        return None
    written = OrderedSet(
        node.desc(state).storage
        for node in component
        if isinstance(node, nodes.AccessNode) and state.in_degree(node) > 0
    )
    if dtypes.StorageType.Register in written:
        return None
    if dtypes.StorageType.GPU_Shared in written:
        return f"{ids['tid']} == 0"
    if written & {dtypes.StorageType.GPU_Global, dtypes.StorageType.CPU_Pinned}:
        return f"{ids['blk']} == 0 and {ids['tid']} == 0"
    return None


def reset_streams(state: SDFGState) -> int:
    """Empties the streams of ``state`` before it, if they live no longer than the kernel: the host allocates them once.
    The grid waits before and after, or a late block empties a stream that another one has pushed to."""
    streams = OrderedSet(
        node.data
        for node in state.data_nodes()
        if isinstance(node.desc(state), data.Stream) and node.desc(state).lifetime.is_automatic
    )
    if not streams:
        return 0
    before = state.parent_graph.add_state_before(
        state, f"reset_streams_of_{state.label}", is_start_block=state.parent_graph.start_block is state
    )
    waits = [Sync(f"{when}_reset", scope=SyncScope.GRID) for when in ("before", "after")]
    before.add_nodes_from(waits)
    for stream in streams:
        tasklet = before.add_tasklet(f"reset_{stream}", {}, {"__stream"}, "__stream.reset();", dtypes.Language.CPP)
        written = before.add_write(stream)
        before.add_nedge(waits[0], tasklet, Memlet())
        before.add_edge(tasklet, "__stream", written, None, Memlet(data=stream, subset="0", dynamic=True))
        before.add_nedge(written, waits[1], Memlet())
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
            inside = state.scope_children()[kernel]
            if kernel.map.schedule != dtypes.ScheduleType.GPU_Persistent or kernel.map.gpu_grid_strided:
                continue  # The kernel of a grid-strided map runs only that map
            for call in [node for node in inside if isinstance(node, nodes.NestedSDFG)]:
                changed += self.run_once(call, kernel.map)
        return changed or None

    @staticmethod
    def run_once(call: nodes.NestedSDFG, kernel: nodes.Map) -> int:
        body = call.sdfg
        states = list(body.states())
        # Only the names matter here: the state that defines them is added if there is something to guard
        names = {key: key for key in ("blk", "tid")}
        serial = [
            (state, component)
            for state in states
            for component in (OrderedSet(view.nodes()) for view in concurrent_subgraphs(state))
            if single_thread_condition(state, component, names) is not None
        ]
        if serial:
            _, ids = add_grid_position(call, kernel)
        for state, component in serial:
            condition = single_thread_condition(state, component, ids)
            ends = OrderedSet(n for n in component if isinstance(n, nodes.AccessNode) and state.in_degree(n) == 0)
            ends |= OrderedSet(n for n in component if isinstance(n, nodes.AccessNode) and state.out_degree(n) == 0)
            # A copy has no other nodes
            part = StateSubgraphView(state, list(component - ends or component))
            guarded = helpers.nest_state_subgraph(body, state, part, name=f"once_{state.label}")
            guard_block(guarded.sdfg, guarded.sdfg.start_block, condition)
            forward_symbols(state, guarded, [ids[key] for key in ("blk", "tid") if ids[key] in condition])
        return len(serial) + sum(reset_streams(state) for state in states)
