# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Let a kernel that waits for many independent loads use the registers of a whole processor.

``__launch_bounds__`` tells the compiler the threads of a block and, second, how many blocks a processor must hold at
least. Without the second number, the compiler saves registers to fit more blocks. A thread that reduces a row whose
length is read from memory (``for k in range(ptr[i], ptr[i + 1])``, a map over ``k``) spends its time waiting for
loads. Its iterations are independent, so with enough registers the loads of several go out together. Such a kernel
gets a minimum of one block. A row that is a sequential loop gains nothing: each iteration waits for the one before.
Neither does a kernel whose inner maps all have a fixed length.

A thread that reads many values ahead of its arithmetic waits the same way (CloudSC's implicit solver reads 65 numbers per
grid point). If the values it can load together need more registers than a thread has while two blocks share the
processor, the compiler issues the loads in small groups, each waiting for memory. Such a kernel gets one block, too: on
an RTX 3090 the solver then has the schedule that took 13.4 instead of 19.1 ms.

The lanes of a block that fold one long sum together wait as well: each takes every 256th term, so no two of its loads
share a cache line, and the terms are independent. With one block per processor the compiler issues 32
loads before the first product instead of 10: on an RTX 3090 ``tsvc_2_s176`` then has the schedule that took 17.7 instead
of 23.5 ms.

For HIP the second number is the least warps per execution unit, whose default is one: nothing changes.
"""

from typing import Any

from dace import SDFG, data, dtypes, symbolic
from dace.sdfg import nodes
from dace.sdfg.state import SDFGState
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.analysis.uneven_loops import data_bound_names, reads_data


def reduces_data_dependent_rows(state: SDFGState, kernel: nodes.MapEntry, data_bound: set[str]) -> bool:
    """Whether ``kernel`` holds, at any depth, a map whose bounds are read from data, directly or through a symbol of
    ``data_bound`` (:func:`data_bound_names` of its SDFG)."""
    scope = state.scope_subgraph(kernel, include_entry=False, include_exit=False)
    return any(
        any(not connector.startswith("IN_") for connector in node.in_connectors)
        or any(reads_data(bound, data_bound) for dimension in node.map.range.ranges for bound in dimension[:2])
        for node, parent in scope.all_nodes_recursive()
        if isinstance(node, nodes.MapEntry)
    )


#: The 32-bit registers of one processor (256 KiB on every NVIDIA architecture since Volta).
REGISTERS_PER_PROCESSOR = 65536


def registers_loaded_together(state: SDFGState, kernel: nodes.MapEntry) -> int:
    """The 32-bit registers that hold what one thread of ``kernel`` can load before it computes: the distinct elements of
    global arrays the kernel does not write that the tasklets of one scope read, for the scope that reads most. Loads of
    two scopes are apart: a loop or a branch is between them."""
    scope: list[tuple[nodes.Node, SDFGState]] = []
    for node in state.scope_subgraph(kernel, include_entry=False, include_exit=False).nodes():
        scope.append((node, state))
        if isinstance(node, nodes.NestedSDFG):
            scope += [
                (inner, parent) for inner, parent in node.sdfg.all_nodes_recursive() if isinstance(inner, nodes.Node)
            ]
    written = {
        (parent.sdfg, node.data)
        for node, parent in scope
        if isinstance(node, nodes.AccessNode) and parent.in_degree(node)
    }
    written |= {(state.sdfg, edge.data.data) for edge in state.out_edges(state.exit_node(kernel))}
    loads: dict[tuple[SDFGState, nodes.Node | None], dict[tuple[str, str], int]] = {}
    for node, parent in scope:
        if not isinstance(node, nodes.Tasklet):
            continue
        for edge in parent.in_edges(node):
            name = edge.data.data
            if name is None or (parent.sdfg, name) in written:
                continue
            desc = parent.sdfg.arrays[name]
            elements = edge.data.subset.num_elements()
            if not isinstance(desc, data.Array) or desc.storage != dtypes.StorageType.GPU_Global:
                continue
            if edge.data.dynamic or symbolic.issymbolic(elements):
                continue
            words = int(elements) * -(-desc.dtype.bytes // 4)
            loads.setdefault((parent, parent.entry_node(node)), {})[name, str(edge.data.subset)] = words
    return max((sum(found.values()) for found in loads.values()), default=0)


def fills_registers_with_loads(state: SDFGState, kernel: nodes.MapEntry) -> bool:
    """Whether what a thread of ``kernel`` loads together does not fit the registers it has when two of its blocks share a
    processor. A kernel without a block size of its own is not judged."""
    if not kernel.map.schedule.block_size:
        return False
    threads = 1
    for size in kernel.map.schedule.block_size:
        threads *= int(size)
    return registers_loaded_together(state, kernel) > REGISTERS_PER_PROCESSOR // (2 * threads)


def folds_across_lanes(state: SDFGState, kernel: nodes.MapEntry) -> bool:
    """Whether the lanes of one block of ``kernel`` share a loop (:func:`stride_over_lanes`): a map below a thread-block
    map that starts at the lane's index and advances by the number of lanes."""
    scope = state.scope_subgraph(kernel, include_entry=False, include_exit=False)
    for node in scope.nodes():
        lanes = state.entry_node(node) if isinstance(node, nodes.MapEntry) else None
        if lanes is None or not dtypes.is_static_thread_block(lanes.map.schedule):
            continue
        lane, width = lanes.map.params[0], lanes.map.range.num_elements()
        if any(
            lane in {str(symbol) for symbol in symbolic.free_symbols_and_functions(begin)}
            and symbolic.equal(step, width) is True
            for begin, _, step in node.map.range.ranges
        ):
            return True
    return False


class DecideLaunchBounds(ppl.Pass):
    """Ask for a minimum of one block per processor for the kernels that wait for many independent loads (module
    docstring)."""

    CATEGORY: str = "Device Specialization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """:returns: The number of kernels given the minimum, or ``None`` if none was. One whose launch bounds or
        registers are set keeps them."""
        decided = 0
        names: dict[int, set[str]] = {}  # per SDFG: the names cost a walk over all of its edges
        for node, state in sdfg.all_nodes_recursive():
            if not isinstance(node, nodes.MapEntry) or node.map.schedule != dtypes.ScheduleType.GPU_Device:
                continue
            launch = node.map.schedule
            if launch.launch_bounds != "0" or launch.min_warps_per_eu or launch.maxnreg:
                continue
            owner = state.sdfg
            if id(owner) not in names:
                names[id(owner)] = data_bound_names(owner)
            if (
                reduces_data_dependent_rows(state, node, names[id(owner)])
                or folds_across_lanes(state, node)
                or fills_registers_with_loads(state, node)
            ):
                node.map.schedule = launch.replace(min_warps_per_eu=1)
                decided += 1
        return decided or None
