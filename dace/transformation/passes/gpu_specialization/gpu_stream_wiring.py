# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Puts the GPU work of a program on one stream, which runs it in order."""

from typing import Any

from ordered_set import OrderedSet

from dace import SDFG, SDFGState, dtypes
from dace.memlet import Memlet
from dace.sdfg import nodes
from dace.sdfg.scope import is_in_scope
from dace.sdfg.utils import dfs_topological_sort
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.gpu_specialization.helpers.gpu_helpers import (
    GPU_STREAM_ARRAY,
    STREAM_CONNECTOR,
    has_stream_connector,
    is_gpu_stream_consumer,
    is_stream_wiring_applied,
)
from dace.transformation.passes.gpu_specialization.read_range_elements_on_host import ReadRangeElementsOnHost
from dace.transformation.passes.insert_explicit_copies import InsertExplicitCopies


class GPUStreamWiring(ppl.Pass):
    """Adds the array ``gpu_streams`` of the one stream, and connects it to every node that queues GPU work."""

    def depends_on(self) -> set[type[ppl.Pass] | ppl.Pass]:
        # Both add copies, which need the stream
        return {ReadRangeElementsOnHost, InsertExplicitCopies}

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.AccessNodes | ppl.Modifies.Memlets | ppl.Modifies.Tasklets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """Returns the number of nodes it connected; ``None`` if there is none or the SDFG is wired already."""
        if sdfg.parent_sdfg is not None:
            raise ValueError(
                f"GPUStreamWiring: must run on the root SDFG. Got nested SDFG "
                f"'{sdfg.name}' (parent '{sdfg.parent_sdfg.name}')."
            )
        elsewhere = [
            node.label for node, _ in sdfg.all_nodes_recursive() if isinstance(node, nodes.Node) and node.gpu_stream_id
        ]
        if elsewhere:
            raise NotImplementedError(
                f"All GPU work runs on stream 0, but `gpu_stream_id` asks for another one: {', '.join(elsewhere)}"
            )
        consumers = [(state, node) for state, node in host_level_consumers(sdfg) if not has_stream_connector(node)]
        if is_stream_wiring_applied(sdfg) and sdfg.arrays[GPU_STREAM_ARRAY].dtype == dtypes.gpuStream_t:
            if consumers:
                raise ValueError(
                    f"GPU work was added to SDFG {sdfg.name} after its stream was wired, so the host would not wait for "
                    f"it: {', '.join(node.label for _, node in consumers)}. Wire the stream after the last change"
                )
            return None
        if not consumers:
            return None

        allocate_stream_array(sdfg)
        # The access node that the consumer before wrote, which orders the consumers of a state
        previous: dict[SDFGState, nodes.AccessNode] = {}
        for state, node in consumers:
            node.add_in_connector(STREAM_CONNECTOR, dtypes.gpuStream_t)
            if state.entry_node(node) is not None:
                connect_through_scopes(state, node, STREAM_CONNECTOR)
                continue
            source = previous[state] if state in previous else state.add_access(GPU_STREAM_ARRAY)
            state.add_edge(source, None, node, STREAM_CONNECTOR, Memlet(f"{GPU_STREAM_ARRAY}[0]"))
            previous[state] = state.add_access(GPU_STREAM_ARRAY)
            last = state.exit_node(node) if isinstance(node, nodes.MapEntry) else node
            state.add_nedge(last, previous[state], Memlet())
        return len(consumers)


def host_level_consumers(sdfg: SDFG) -> list[tuple[SDFGState, nodes.Node]]:
    """The nodes that queue GPU work, in the order of each state. The body of a kernel is part of the kernel."""
    return [
        (state, node)
        for nested in sdfg.all_sdfgs_recursive()
        for state in nested.states()
        for node in dfs_topological_sort(state, sources=state.source_nodes())
        if is_gpu_stream_consumer(node, nested, state)
        and not is_in_scope(nested, state, node, dtypes.GPU_KERNEL_SCHEDULES)
    ]


def allocate_stream_array(sdfg: SDFG) -> None:
    """Adds ``gpu_streams`` to the root, and passes it to every nested SDFG that queues GPU work."""
    if GPU_STREAM_ARRAY not in sdfg.arrays:
        add_stream_array(sdfg, transient=True)
    elif sdfg.arrays[GPU_STREAM_ARRAY].dtype is not dtypes.gpuStream_t:
        raise NameError(f'Data descriptor name "{GPU_STREAM_ARRAY}" is reserved for GPU stream scheduling.')

    for level in OrderedSet(state.sdfg for state, _ in host_level_consumers(sdfg)):
        while GPU_STREAM_ARRAY not in level.arrays:
            add_stream_array(level, transient=False)
            level.parent_nsdfg_node.add_in_connector(GPU_STREAM_ARRAY, dtypes.pointer(dtypes.gpuStream_t))
            connect_through_scopes(level.parent, level.parent_nsdfg_node, GPU_STREAM_ARRAY)
            level = level.parent_sdfg


def add_stream_array(sdfg: SDFG, *, transient: bool) -> None:
    sdfg.add_array(GPU_STREAM_ARRAY, [1], dtypes.gpuStream_t, storage=dtypes.StorageType.Register, transient=transient)


def connect_through_scopes(state: SDFGState, node: nodes.Node, connector: str) -> None:
    """Connects ``connector`` of ``node`` to ``gpu_streams``, through every scope around it."""
    scopes = []
    entry = state.entry_node(node)
    while entry is not None:
        scopes.append(entry)
        entry = state.entry_node(entry)

    source, source_connector = None, None
    passed_in, passed_on = f"IN_{STREAM_CONNECTOR}", f"OUT_{STREAM_CONNECTOR}"
    for entry in reversed(scopes):
        if passed_in not in entry.in_connectors:  # Another node of the scope may use the stream too
            entry.add_in_connector(passed_in)
            entry.add_out_connector(passed_on)
            source = source or state.add_access(GPU_STREAM_ARRAY)
            state.add_edge(source, source_connector, entry, passed_in, Memlet(f"{GPU_STREAM_ARRAY}[0]"))
        source, source_connector = entry, passed_on
    source = source or state.add_access(GPU_STREAM_ARRAY)
    state.add_edge(source, source_connector, node, connector, Memlet(f"{GPU_STREAM_ARRAY}[0]"))
