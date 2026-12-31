# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Rewrites an SDFG so that each of its states runs either on the host or on the device."""

from collections.abc import Sequence
from typing import Any

from ordered_set import OrderedSet

import dace.transformation.passes.offloading.offloading_helpers as helpers
from dace import dtypes, properties
from dace.sdfg import SDFG, nodes
from dace.sdfg.propagation import propagate_memlets_scope
from dace.sdfg.state import ControlFlowBlock, ControlFlowRegion, UnstructuredControlFlow
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.fold_constant_tables import FoldConstantTables
from dace.transformation.passes.full_map_fusion import FullMapFusion
from dace.transformation.passes.fusion_inline import InlineSDFGs
from dace.transformation.passes.offloading.host_code import (
    accumulating_copies_to_code,
    isolate_host_nodes,
    nodes_kept_on_host,
    wrap_host_tasklets,
)
from dace.transformation.passes.offloading.launching_maps import launching_maps_to_loops
from dace.transformation.passes.offloading.private_data import separate_private_data
from dace.transformation.passes.offloading.single_element import (
    device_scalars_to_arrays,
    read_elements_in_kernels,
)
from dace.transformation.passes.offloading.viewed_arguments import inline_nested_sdfgs
from dace.transformation.passes.simplification.control_flow_raising import ControlFlowRaising


@properties.make_properties
class PrepareForOffloading(ppl.Pass):
    """Schedules the kernels and separates them from host code, so that ``OffloadToGPU`` can place the data.

    Each map and library node outside every other map becomes a kernel, except what the options and callbacks keep on
    the host. Maps that only launch kernels become loops. Tasklets that share data with a kernel of their state become
    size-1 kernels.
    """

    host_maps = properties.ListProperty(element_type=str, default=[], desc="GUIDs of maps that are not offloaded.")
    host_data = properties.ListProperty(
        element_type=str,
        default=[],
        desc="Names of data that stays on the host, and with it all code that accesses it.",
    )
    small_map_size = properties.Property(
        dtype=int,
        default=128,
        desc="A map with fewer iterations becomes a loop if a map in it has this many or a symbolic number.",
    )

    def __init__(
        self, host_maps: Sequence[str] | None = None, host_data: Sequence[str] | None = None, small_map_size: int = 128
    ) -> None:
        super().__init__()
        self.host_maps = list(host_maps or [])
        self.host_data = list(host_data or [])
        self.small_map_size = small_map_size

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False  # Offloading cannot be repeated

    def depends_on(self) -> list[type[ppl.Pass]]:
        return [InlineSDFGs, ControlFlowRaising]

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """
        :return: the number of kernels, or None if there is none.
        """
        guids = OrderedSet(node.guid for node, _ in sdfg.all_nodes_recursive() if isinstance(node, nodes.MapEntry))
        if unknown := [guid for guid in self.host_maps if guid not in guids]:
            raise ValueError(f"host_maps takes the GUIDs of maps, and no map has {unknown}")
        if unknown := [name for name in self.host_data if name not in sdfg.arrays]:
            raise ValueError(f"host_data names {unknown}, which {sdfg.label} does not have")
        if consumes := [node.label for node, _ in sdfg.all_nodes_recursive() if isinstance(node, nodes.ConsumeEntry)]:
            raise NotImplementedError(f"offloading does not support the consume scopes {consumes}")
        host_maps = OrderedSet(self.host_maps)

        inlined = inline_nested_sdfgs(sdfg)
        if launching_maps_to_loops(sdfg, host_maps, self.small_map_size) or inlined:
            ControlFlowRaising().apply_pass(sdfg, {})  # inlining lowers the returns of a body
        refuse_unsupported_control_flow(sdfg)
        folded = FoldConstantTables().apply_pass(sdfg, {}) or {}
        host_data = OrderedSet(folded.get(name, name) for name in self.host_data)
        accumulating_copies_to_code(sdfg)

        host_nodes = nodes_kept_on_host(sdfg, host_maps, host_data)
        schedule_kernels(sdfg, host_nodes)
        isolate_host_nodes(sdfg, host_nodes)
        wrapped = wrap_host_tasklets(sdfg, host_nodes)
        read_elements_in_kernels(sdfg)
        for state in sdfg.states():  # a memlet wider than the accesses hides which elements an iteration uses
            propagate_memlets_scope(sdfg, state, state.scope_leaves())
        separate_private_data(sdfg)
        if wrapped:
            # No validation: host code may still read an array that the caller stored on the device.
            ppl.Pipeline([FullMapFusion(validate=False)]).apply_pass(sdfg, {})
        device_scalars_to_arrays(sdfg)
        return sum(len(helpers.kernels_of(state)) for state in sdfg.states()) or None


def refuse_unsupported_control_flow(sdfg: SDFG) -> None:
    """Raise for a nested SDFG outside every map that was not inlined, and for unstructured control flow."""
    nested = [
        node.label
        for state in sdfg.states()
        for node in state.scope_children()[None]
        if isinstance(node, nodes.NestedSDFG)
    ]
    if nested:
        raise NotImplementedError(
            f"InlineSDFGs could not inline {nested}: offloading supports nested SDFGs only inside maps"
        )
    offending = [block.label for block in unstructured_control_flow(sdfg)]
    if offending:
        raise NotImplementedError(
            "offloading requires structured control flow, which ControlFlowRaising could not produce: these blocks "
            f"branch through interstate edges: {offending}"
        )


def unstructured_control_flow(sdfg: SDFG) -> list[ControlFlowBlock]:
    """The ``UnstructuredControlFlow`` regions in ``sdfg`` and the SDFGs nested in it, and the blocks leaving
    through several interstate edges or a conditional one."""
    found: list[ControlFlowBlock] = []
    for region in sdfg.all_control_flow_regions(recursive=True):
        if isinstance(region, UnstructuredControlFlow):
            found.append(region)
        elif isinstance(region, ControlFlowRegion):
            for block in region.nodes():
                out_edges = region.out_edges(block)
                if len(out_edges) > 1 or (out_edges and not out_edges[0].data.is_unconditional()):
                    found.append(block)
    return found


def schedule_kernels(sdfg: SDFG, host_nodes: OrderedSet[nodes.Node]) -> None:
    """Schedules the maps and library nodes outside every map ``GPU_Device`` unless they are in ``host_nodes``, and
    those below them ``Sequential``."""
    if scheduled := [node.label for node in host_nodes if helpers.is_kernel(node)]:
        raise ValueError(f"host_maps or host_data keep {scheduled} on the host, but they have a GPU schedule")
    for state in sdfg.states():
        for node, scope in state.scope_dict().items():
            if scope is not None:
                sequentialize(node)
            elif isinstance(node, (nodes.MapEntry, nodes.LibraryNode)) and node not in host_nodes:
                node.schedule = dtypes.ScheduleType.GPU_Device


def sequentialize(node: nodes.Node) -> None:
    """Schedules a node below a map ``Sequential``, nested SDFGs included, except the thread-block maps."""
    inner = node.sdfg.all_nodes_recursive() if isinstance(node, nodes.NestedSDFG) else [(node, None)]
    for found, _ in inner:
        if isinstance(found, (nodes.MapEntry, nodes.LibraryNode)) and found.schedule not in dtypes.GPU_THREAD_SCHEDULES:
            found.schedule = dtypes.ScheduleType.Sequential
