# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Creates the kernels of an SDFG and separates them from host code."""

from collections.abc import Sequence
from typing import Any

from ordered_set import OrderedSet

import dace.transformation.passes.offloading.offloading_helpers as helpers
from dace import dtypes, properties
from dace.sdfg import SDFG, nodes
from dace.sdfg.propagation import propagate_memlets_scope
from dace.sdfg.state import UnstructuredControlFlow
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
    """Creates the kernels and separates them from host code. ``OffloadToGPU`` can then place the data.

    * Each outermost map and library node becomes a kernel, unless an option or a callback keeps it on the host.
    * A launching map becomes a loop, see ``launching_maps.py``.
    * A tasklet that shares data with a kernel of its state becomes a kernel with one iteration. In a loop, sharing
      an array that the loop writes with any kernel of the outermost loop is enough. A tasklet that uses a scalar written
      by a kernel also becomes a kernel.
    """

    host_maps = properties.ListProperty(element_type=str, default=[], desc="GUIDs of maps that stay on the host.")
    host_data = properties.ListProperty(
        element_type=str,
        default=[],
        desc="Names of data that stays on the host. All code that uses this data stays there too.",
    )
    small_map_size = properties.Property(
        dtype=int,
        default=128,
        desc="A map with fewer iterations becomes a loop if a map in it has at least this many or a symbolic number.",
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
        :return: The number of kernels, or None if there are none.
        """
        guids = OrderedSet(node.guid for node, _ in sdfg.all_nodes_recursive() if isinstance(node, nodes.MapEntry))
        if unknown := [guid for guid in self.host_maps if guid not in guids]:
            raise ValueError(f"no map has these GUIDs of host_maps: {unknown}")
        if unknown := [name for name in self.host_data if name not in sdfg.arrays]:
            raise ValueError(f"host_data names {unknown}, which {sdfg.label} does not have")
        if consumes := [node.label for node, _ in sdfg.all_nodes_recursive() if isinstance(node, nodes.ConsumeEntry)]:
            raise NotImplementedError(f"offloading does not support the consume scopes {consumes}")
        host_maps = OrderedSet(self.host_maps)

        inlined = inline_nested_sdfgs(sdfg)
        if launching_maps_to_loops(sdfg, host_maps, self.small_map_size) or inlined:
            ControlFlowRaising().apply_pass(sdfg, {})  # inlining turns returns into conditional edges
        refuse_unsupported_control_flow(sdfg)
        folded = FoldConstantTables().apply_pass(sdfg, {}) or {}
        host_data = OrderedSet(folded.get(name, name) for name in self.host_data)
        accumulating_copies_to_code(sdfg)

        host_nodes = nodes_kept_on_host(sdfg, host_maps, host_data)
        schedule_kernels(sdfg, host_nodes, host_maps)
        isolate_host_nodes(sdfg, host_nodes)
        wrapped = wrap_host_tasklets(sdfg, host_nodes)
        read_elements_in_kernels(sdfg)
        for state in sdfg.states():  # show which elements each iteration uses
            propagate_memlets_scope(sdfg, state, state.scope_leaves())
        separate_private_data(sdfg)
        if wrapped:
            # Host code may still read an array on the device, so the SDFG is not valid yet.
            ppl.Pipeline([FullMapFusion(validate=False)]).apply_pass(sdfg, {})
        device_scalars_to_arrays(sdfg)
        return sum(len(helpers.kernels_of(state)) for state in sdfg.states()) or None


def refuse_unsupported_control_flow(sdfg: SDFG) -> None:
    """Raises for a nested SDFG that remains outside every map and for unstructured control flow."""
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
    offending = [
        block.label
        for region in sdfg.all_control_flow_regions(recursive=True)
        for block in region.nodes()
        if isinstance(region, UnstructuredControlFlow)
        or len(region.out_edges(block)) > 1
        or any(not edge.data.is_unconditional() for edge in region.out_edges(block))
    ]
    if offending:
        raise NotImplementedError(
            f"offloading needs loops and conditionals: ControlFlowRaising left unstructured control flow at {offending}"
        )


def schedule_kernels(sdfg: SDFG, host_nodes: OrderedSet[nodes.Node], host_maps: OrderedSet[str]) -> None:
    """Schedules the outermost maps and library nodes as ``GPU_Device``, except ``host_nodes``. The nodes inside a map
    become sequential, except thread-block maps."""
    if scheduled := [node.label for node in host_nodes if helpers.is_kernel(node)]:
        raise ValueError(f"host_maps or host_data keep {scheduled} on the host, but they have a GPU schedule")
    for state in sdfg.states():
        for node in state.scope_children()[None]:
            if isinstance(node, (nodes.MapEntry, nodes.LibraryNode)) and node not in host_nodes:
                node.schedule = dtypes.ScheduleType.GPU_Device
            if isinstance(node, nodes.MapEntry):
                for inner, _ in state.scope_subgraph(node, False, False).all_nodes_recursive():
                    if node not in host_nodes and isinstance(inner, nodes.MapEntry) and inner.guid in host_maps:
                        raise ValueError(f"host_maps names {inner.label}, but not {node.label} around it")
                    if (
                        isinstance(inner, (nodes.MapEntry, nodes.LibraryNode))
                        and inner.schedule not in dtypes.GPU_THREAD_SCHEDULES
                    ):
                        inner.schedule = dtypes.ScheduleType.Sequential
