# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""What device code reads and writes, and what of it reaches the host."""

from ordered_set import OrderedSet

from dace import data, dtypes
from dace.libraries.standard.helper import GPU_RESIDENT_STORAGES
from dace.sdfg import SDFG, nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.state import SDFGState, is_read, is_written
from dace.transformation.passes.analysis.analysis import has_wcr_in_edge, writes_whole_array
from dace.transformation.passes.offloading.host_code import HostCode
from dace.transformation.passes.offloading.offloading_helpers import (
    control_flow_reads,
    enclosing_kernel,
    get_data_used_by_access_nodes,
    has_GPU_schedule,
    host_connector_data,
    is_array,
    is_length1_array,
    is_scalar,
)
from dace.transformation.passes.offloading.paths import in_sequential_specialization_arm, runs_on_every_path


def data_sides(host_code: HostCode, sdfg: SDFG) -> tuple[OrderedSet[str], OrderedSet[str], OrderedSet[str]]:
    """Which side touches each top-level container and what is written, read off the graph rather than the
    IR (whose hybrid resolution has already rewritten the answer)."""
    host: OrderedSet[str] = OrderedSet()
    device: OrderedSet[str] = OrderedSet()
    written: OrderedSet[str] = OrderedSet()
    for state in sdfg.states():
        scopes = state.scope_dict()
        # A fallback arm's conditional host reads stay out: the arm copies inside itself and must not force
        # a copy on every execution.
        fallback = in_sequential_specialization_arm(state)
        # Host means code that STAYS host; a free tasklet beside device code gets wrapped in a len-1 map,
        # so its use does not make a container host-resident.
        hybrid = any(host_code.touches_device_code(scopes, node) for node in state.nodes())
        for node in state.data_nodes():
            if node.data not in sdfg.arrays:
                continue
            if is_written(state, node):
                written.add(node.data)
            for edge in state.all_edges(node):
                other = edge.dst if edge.src is node else edge.src
                if host_code.touches_device_code(scopes, other):
                    device.add(node.data)
                elif is_container_copy(sdfg, state, node, other):
                    continue
                elif not fallback and not hybrid:
                    host.add(node.data)
    return host, device, written


def scalars_staging_device_data(host_code: HostCode, sdfg: SDFG, gpu_written: OrderedSet[str]) -> OrderedSet[str]:
    """Device-only scalars whose writes copy device data into them; staging on the device avoids an
    asynchronous host copy-back and by-value kernel argument."""
    host, device = data_sides(host_code, sdfg)[:2]
    sources: dict[str, OrderedSet[str]] = {}
    for state in sdfg.states():
        for node in state.data_nodes():
            if node.data in sdfg.arrays:
                sources.setdefault(node.data, OrderedSet()).update(
                    edge.src.data if isinstance(edge.src, nodes.AccessNode) else ""
                    for edge in state.in_edges(node)
                    if not edge.data.is_empty()
                )

    def on_device(name: str) -> bool:
        return name in gpu_written or (
            name in sdfg.arrays and sdfg.arrays[name].storage == dtypes.StorageType.GPU_Global
        )

    return OrderedSet(
        name
        for name in device - host
        if isinstance(sdfg.arrays[name], data.Scalar)
        and sdfg.arrays[name].transient
        and sources.get(name)
        and all(on_device(source) for source in sources[name])
    )


def is_container_copy(sdfg: SDFG, state: SDFGState, node: nodes.AccessNode, other: nodes.Node) -> bool:
    """Whether the edge copies one container into another with no code on either side (a view is an alias)."""
    seen, pending = {node}, [other]
    while pending:
        current = pending.pop()
        if not isinstance(current, nodes.AccessNode):
            return False
        seen.add(current)
        if isinstance(sdfg.arrays.get(current.data), data.View):
            pending.extend(n for e in state.all_edges(current) for n in (e.src, e.dst) if n not in seen)
    return True


def data_written_by_device_code(sdfg: SDFG) -> OrderedSet[str]:
    """Descriptors written by a GPU-scheduled scope whose value must outlive it.

    Includes writes to accesses inside the scope (a size-1 wrapper may leave nothing at its exit) and to
    accesses outside it. Whether an inside write counts is decided by whether anything outside that kernel
    (same or another launch) accesses it; scope, not storage, separates kernel locals from escaping values.
    """
    through_the_exit: OrderedSet[str] = OrderedSet()
    written_inside: OrderedSet[str] = OrderedSet()
    kernels_per_data: dict[str, OrderedSet[nodes.MapEntry | None]] = {}
    accumulations: list[tuple[str, nodes.Node]] = []
    for state in sdfg.states():
        scopes = state.scope_dict()
        for node in state.nodes():
            if isinstance(node, (nodes.MapExit, nodes.LibraryNode)) and has_GPU_schedule(node):
                # A device call writes the results on its host connectors from host code
                through_the_exit |= get_data_used_by_access_nodes(
                    sdfg, state, node, downstream=True, include_scalars=True, ordering=False, through_copies=False
                ) - host_connector_data(state)
                # A kernel inside a host map writes through that map's exit to the scalar.
                for edge in state.out_edges(node):
                    if isinstance(edge.dst, nodes.MapExit) and not edge.data.is_empty():
                        through_the_exit |= get_data_used_by_access_nodes(
                            sdfg,
                            state,
                            state.memlet_path(edge)[-1].dst,
                            downstream=True,
                            include_scalars=True,
                            ordering=False,
                            through_copies=False,
                        )
            if not isinstance(node, nodes.AccessNode) or node.data not in sdfg.arrays:
                continue
            kernel = enclosing_kernel(scopes, node)
            kernels_per_data.setdefault(node.data, OrderedSet()).add(kernel)
            if kernel is not None and is_written(state, node):
                written_inside.add(node.data)
            accumulations += [
                (node.data, state.memlet_path(edge)[-1].dst) for edge in state.out_edges(node) if edge.data.wcr
            ]
    for name in control_flow_reads(sdfg):
        kernels_per_data.setdefault(name, OrderedSet()).add(None)
    written = through_the_exit | OrderedSet(name for name in written_inside if len(kernels_per_data[name]) > 1)
    # No transfer accumulates (:func:`lift_accumulating_copies`), nor does anything accumulating its data.
    return written | OrderedSet(
        dst.data for src, dst in accumulations if src in written and isinstance(dst, nodes.AccessNode)
    )


def kernel_local_len1_arrays(sdfg: SDFG) -> OrderedSet[str]:
    """Length-1 transients written inside a trivial sequential map that a kernel encloses.

    Only that shape is device-local: a real-extent map has distinct writes, and a host or GPU-scheduled map
    needs the array to avoid a by-value scalar losing the write.
    """
    found: OrderedSet[str] = OrderedSet()
    for nested in sdfg.all_sdfgs_recursive():
        for state in nested.states():
            scopes = state.scope_dict()
            for entry in state.nodes():
                if not isinstance(entry, nodes.MapEntry) or entry.map.schedule in dtypes.GPU_SCHEDULES:
                    continue
                if not all(begin == end for begin, end, step in entry.map.range):
                    continue
                if not enclosing_kernel(scopes, entry):
                    continue
                for node in state.scope_subgraph(entry).nodes():
                    if not isinstance(node, nodes.AccessNode) or node.data not in nested.arrays:
                        continue
                    desc = nested.arrays[node.data]
                    if (
                        desc.transient
                        and is_length1_array(node.data, nested)
                        and desc.storage not in GPU_RESIDENT_STORAGES
                    ):
                        found.add(node.data)
    return found


def refuse_structures_in_kernels(sdfg: SDFG) -> None:
    """Raise if device code uses a member of a structure in host memory: only arrays are copied, so it would get a host
    pointer."""
    for state in (state for nested in sdfg.all_sdfgs_recursive() for state in nested.states()):
        for node in state.data_nodes():
            origin = sdutil.get_last_view_node(state, node) or node
            if not isinstance(origin.desc(state.sdfg), (data.Structure, data.ContainerArray)):
                continue
            members = OrderedSet(edge.data.data for edge in state.all_edges(origin) if not edge.data.is_empty())
            if any(state.sdfg.arrays[member].storage not in GPU_RESIDENT_STORAGES for member in members) and any(
                isinstance(other, (nodes.MapEntry, nodes.MapExit, nodes.LibraryNode)) and has_GPU_schedule(other)
                for other in state.neighbors(node)
            ):
                raise NotImplementedError(
                    f"device code in state {state} uses {origin.data!r}, a structure in host memory, and the offloading "
                    f"only copies arrays: copy the members {list(members)} into arrays before, or keep the map on the host "
                    "with host_maps"
                )


def refuse_host_data_the_device_writes(sdfg: SDFG) -> None:
    """Raise if device code writes a container in host memory. A kernel takes a host Scalar by value and drops the write.
    A host Array of one element is no better: finalization turns it into such a Scalar. An Array that only kernels
    access is no host data: code generation still chooses its storage."""
    outside: OrderedSet[str] = OrderedSet()
    for state in sdfg.states():
        scopes = state.scope_dict()
        outside |= OrderedSet(node.data for node in state.data_nodes() if enclosing_kernel(scopes, node) is None)
    offenders = [
        (name, sdfg.arrays[name].storage.name)
        for name in data_written_by_device_code(sdfg)
        if (isinstance(sdfg.arrays[name], data.Scalar) or (name in outside and is_array(name, sdfg)))
        and sdfg.arrays[name].storage not in dtypes.GPU_KERNEL_ACCESSIBLE_STORAGES
    ]
    if offenders:
        raise ValueError(
            f"device code writes {offenders} in host memory, so the writes would be lost. If a copy with a WCR adds the "
            "value of a kernel to one of them, add it in a tasklet instead: a transfer cannot accumulate"
        )


def device_resident(sdfg: SDFG) -> OrderedSet[str]:
    """Device-resident containers qualified by holding SDFG; a Pipeline reads nonempty result as a change."""
    placed: OrderedSet[str] = OrderedSet()
    for nested in sdfg.all_sdfgs_recursive():
        for name, desc in nested.arrays.items():
            if desc.storage in GPU_RESIDENT_STORAGES:
                placed.add(f"{nested.cfg_id}.{name}")
    return placed


def overwritten_before_any_read(sdfg: SDFG) -> OrderedSet[str]:
    """Signature arrays whose entry value is never read, so staging them down is dead work.

    Dead only if a single device write covers the whole descriptor: a partial write would copy out
    uninitialized device memory in place of the values the copy-in would have preserved.

    :param sdfg: SDFG to analyse.
    :returns: Names for which no host-to-device copy is needed.
    """
    dead: OrderedSet[str] = OrderedSet()
    for name, desc in sdfg.arrays.items():
        if desc.transient or isinstance(desc, (data.View, data.Stream)) or is_scalar(name, sdfg):
            continue
        if read_anywhere(sdfg, name) or not written_in_full(sdfg, name):
            continue
        dead.add(name)
    return dead


def read_anywhere(sdfg: SDFG, name: str) -> bool:
    """Whether anything reads ``name`` through an access-node out-edge, an interstate edge
    (condition/assignment), a loop header or a branch condition, or a write that folds onto the prior value (:func:`~.analysis.has_wcr_in_edge`)."""
    for nested in sdfg.all_sdfgs_recursive():
        for state in nested.states():
            if any(
                node.data == name and (is_read(state, node) or has_wcr_in_edge(state, node))
                for node in state.data_nodes()
            ):
                return True
        if any(name in edge.data.used_arrays(nested.arrays) for edge in nested.all_interstate_edges()):
            return True
        if any(
            memlet.data == name
            for region in nested.all_control_flow_regions()
            for memlet in region.get_meta_read_memlets()
        ):
            return True
    return False


def written_in_full(sdfg: SDFG, name: str) -> bool:
    """Whether one write provably covers every element of ``name``.

    A covering subset is not enough: an indirect write may carry the whole array as its subset
    (:func:`~.analysis.writes_whole_array`). Decline when unsure; partial writes are not combined.
    """
    desc = sdfg.arrays[name]
    # A write on only some paths leaves the others to copy out what the allocation held
    return any(
        node.data == name and any(writes_whole_array(state, edge, desc) for edge in state.in_edges(node))
        for state in sdfg.states()
        if runs_on_every_path(state)
        for node in state.data_nodes()
    )
