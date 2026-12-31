# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Which containers of host-level code a GPU kernel can address."""

from ordered_set import OrderedSet

from dace import data, dtypes
from dace.sdfg import nodes
from dace.sdfg.scope import is_devicelevel_gpu
from dace.sdfg.sdfg import SDFG
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.analysis import loop_analysis

HOST_HEAP = (dtypes.StorageType.Default, dtypes.StorageType.CPU_Heap)


def is_kernel_scope(node: nodes.Node | None) -> bool:
    return isinstance(node, (nodes.MapEntry, nodes.MapExit)) and node.map.schedule in dtypes.GPU_SCHEDULES


def host_touched(sdfg: SDFG, moving: nodes.MapEntry | LoopRegion | None = None) -> OrderedSet[str]:
    """The containers host code of ``sdfg`` itself reads or writes other than by a copy, control flow included.
    ``moving`` counts as device code: the map or loop about to become a kernel."""
    names: OrderedSet[str] = OrderedSet()
    inside = OrderedSet([moving, *moving.all_control_flow_blocks()]) if isinstance(moving, LoopRegion) else OrderedSet()
    for region in sdfg.all_control_flow_regions():
        if region not in inside:
            names |= loop_analysis.control_reads(region, nested=False, edges=False)
            names.update(name for edge in region.edges() for name in edge.data.free_symbols)
    names = OrderedSet(name for name in names if name in sdfg.arrays)
    for state in sdfg.states():
        if state in inside:
            continue
        for node in state.data_nodes():
            for edge in state.all_edges(node):
                if edge.data.is_empty() or node.data in names:
                    continue
                # Through the host scopes around it, to the node at the far end of the memlet path
                path = state.memlet_path(edge)
                far = path[-1].dst if edge.src is node else path[0].src
                scopes = [
                    end
                    for step in path
                    for end in (step.src, step.dst)
                    if isinstance(end, (nodes.MapEntry, nodes.MapExit))
                ]
                if isinstance(far, nodes.AccessNode) or any(
                    is_kernel_scope(end) or (isinstance(moving, nodes.MapEntry) and end.map is moving.map)
                    for end in scopes
                ):
                    continue
                if not is_devicelevel_gpu(sdfg, state, far):
                    names.add(node.data)
    return names


def kernel_can_address(sdfg: SDFG, name: str, moving: nodes.MapEntry | LoopRegion) -> bool:
    """Whether ``moving``, once a kernel, can access container ``name`` of ``sdfg``: a scalar goes in by value, a
    constant into the code, a view as its container. An array must lie in memory the device addresses, or be a host
    transient no other host code touches, which ``place_kernel_buffers_on_device`` moves there. A nested SDFG's
    argument without storage of its own lies where its caller's does."""
    desc = sdfg.arrays[name]
    if isinstance(desc, (data.Scalar, data.View)) or name in sdfg.constants:
        return True
    if desc.storage in dtypes.GPU_KERNEL_ACCESSIBLE_STORAGES:
        return True
    if desc.transient:
        return type(desc) is data.Array and desc.storage in HOST_HEAP and name not in host_touched(sdfg, moving)
    node, state = sdfg.parent_nsdfg_node, sdfg.parent
    if desc.storage != dtypes.StorageType.Default or node is None:
        return False
    outer = {e.data.data for e in state.all_edges(node) if (e.dst_conn if e.dst is node else e.src_conn) == name}
    return all(state.sdfg.arrays[caller].storage in dtypes.GPU_KERNEL_ACCESSIBLE_STORAGES for caller in outer)
