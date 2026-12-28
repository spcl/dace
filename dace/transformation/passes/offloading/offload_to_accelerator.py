# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
from typing import Any

from ordered_set import OrderedSet

import dace.transformation.passes.offloading.offloading_helpers as helpers
from dace import Memlet, dtypes, properties, subsets
from dace.sdfg import SDFG, SDFGState, nodes
from dace.sdfg.memlet_utils import memlet_to_map
from dace.sdfg.state import ControlFlowBlock, ControlFlowRegion, UnstructuredControlFlow
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes import FoldConstantTables, FullMapFusion
from dace.transformation.passes.offloading.launching_maps_to_loops import LaunchingMapsToLoops
from dace.transformation.passes.offloading.locations import Locations, Wants
from dace.transformation.passes.offloading.nested_bodies import prepare_body
from dace.transformation.passes.offloading.placement import Placement
from dace.transformation.passes.offloading.single_element import (
    retype_single_elements,
    single_element_copies_into_map,
    stage_kernel_ranges_on_host,
)
from dace.transformation.passes.offloading.size1_wrappers import wrap_host_code
from dace.transformation.passes.simplification.control_flow_raising import ControlFlowRaising
from dace.transformation.transformation import explicit_cf_compatible

#: Bound on the placement fixpoint of :meth:`OffloadToAccelerator.settle`; reaching it is a bug.
MAX_ITERATIONS = 1000


@properties.make_properties
@explicit_cf_compatible
class OffloadToAccelerator(ppl.Pass):
    """Turns top-level maps and library nodes into kernels and copies a container where it changes side.

    Supports loops, conditionals, ``break``, ``continue`` and ``return``. Does not support unstructured control
    flow that ``ControlFlowRaising`` cannot raise: raises ``NotImplementedError``.
    """

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self) -> OrderedSet[type[ppl.Pass]]:
        return OrderedSet([ControlFlowRaising, LaunchingMapsToLoops])

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> OrderedSet[str] | None:
        """
        :return: every container left in a GPU storage, qualified by its SDFG's id, or None if there is none.
        """
        offending = [block.label for block in unstructured_control_flow(sdfg)]
        if offending:
            raise NotImplementedError(
                "OffloadToAccelerator requires structured control flow, which ControlFlowRaising "
                f"could not produce: these blocks branch through interstate edges: {offending}"
            )
        assign_schedules(sdfg)

        placed_on_gpu = self.offload_level(sdfg)
        helpers.register_kernel_local_transients(sdfg, placed_on_gpu)
        helpers.refuse_by_value_scalars_the_device_writes(sdfg)
        return helpers.device_resident(sdfg) or None

    def offload_level(self, sdfg: SDFG) -> OrderedSet[str]:
        """Places the data of one host level, then of every nested SDFG at it; returns the transients put on the
        device."""
        # Host code and each kernel declare a constant locally, so it is a register on either side.
        for name in sdfg.constants:
            if name in sdfg.arrays:
                sdfg.arrays[name].storage = dtypes.StorageType.Register
        accumulating_copies_to_code(sdfg)
        wants, wrapped = self.settle(sdfg)
        placed_on_gpu = Placement(sdfg, wants).apply()
        if wrapped:
            ppl.Pipeline(
                [
                    FullMapFusion(
                        strict_dataflow=True, perform_vertical_map_fusion=True, perform_horizontal_map_fusion=True
                    )
                ]
            ).apply_pass(sdfg, {})
        single_element_copies_into_map(sdfg)
        stage_kernel_ranges_on_host(sdfg)

        for state in sdfg.states():
            for node in helpers.host_level_nested_sdfgs(state):
                prepare_body(sdfg, state, node)
                placed_on_gpu |= self.offload_level(node.sdfg)
        return placed_on_gpu

    def settle(self, sdfg: SDFG) -> tuple[dict[SDFGState, Wants], bool]:
        """Re-types single elements and wraps the host code of hybrid states until no state wants a container on
        both sides; returns what the states want and whether anything was wrapped."""
        retyped: OrderedSet[tuple[str, bool]] = OrderedSet()
        wrapped = False
        for iteration in range(MAX_ITERATIONS):
            locations = Locations(sdfg)
            wants = {state: locations.of_state(state) for state in sdfg.states()}
            changed = retype_single_elements(sdfg, retyped)
            retyped |= changed
            for state in locations.hybrid_states:
                wrap_host_code(sdfg, state)
            if not locations.hybrid_states and not changed:
                return wants, wrapped
            wrapped = wrapped or bool(locations.hybrid_states)
        raise RuntimeError(f"OffloadToAccelerator did not reach a fixpoint in {MAX_ITERATIONS} iterations")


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


def accumulating_copies_to_code(sdfg: SDFG) -> None:
    """Turns each copy with a WCR outside every map into a kernel, or a tasklet for one element: no transfer adds."""
    for state in sdfg.states():
        top_level = state.scope_children()[None]
        for edge in state.edges():
            if edge.data.wcr is None or not all(
                isinstance(node, nodes.AccessNode) and node in top_level for node in (edge.src, edge.dst)
            ):
                continue
            if edge.data.num_elements() != 1:
                entry, _ = memlet_to_map(edge, state, sdfg)
                entry.map.schedule = dtypes.ScheduleType.GPU_Device
                continue
            # A side without a subset starts at its first element.
            source, target = (
                subset or subsets.Range([(0, 0, 1)] * len(node.desc(sdfg).shape))
                for node, subset in (
                    (edge.src, edge.data.get_src_subset(edge, state)),
                    (edge.dst, edge.data.get_dst_subset(edge, state)),
                )
            )
            add = state.add_tasklet(f"accumulate_{edge.dst.data}", ["__in"], ["__out"], "__out = __in")
            state.remove_edge(edge)
            state.add_edge(edge.src, edge.src_conn, add, "__in", Memlet(data=edge.src.data, subset=source))
            state.add_edge(
                add, "__out", edge.dst, edge.dst_conn, Memlet(data=edge.dst.data, subset=target, wcr=edge.data.wcr)
            )


def assign_schedules(sdfg: SDFG, host_level: bool = True) -> None:
    """Schedules the maps and library nodes of a host level ``GPU_Device`` and those below one ``Sequential``, except
    the thread-block maps."""
    for state in sdfg.states():
        for node, scope in state.scope_dict().items():
            on_device = host_level and scope is None
            if isinstance(node, (nodes.MapEntry, nodes.LibraryNode)):
                if on_device:
                    node.schedule = dtypes.ScheduleType.GPU_Device
                elif node.schedule not in dtypes.GPU_THREAD_SCHEDULES:
                    node.schedule = dtypes.ScheduleType.Sequential
            elif isinstance(node, nodes.NestedSDFG):
                assign_schedules(node.sdfg, on_device)


def fold_constant_tables(sdfg: SDFG) -> None:
    """Runs ``FoldConstantTables`` on ``sdfg`` and every SDFG nested at one of its host levels, after
    ``ControlFlowRaising``."""
    ControlFlowRaising().apply_pass(sdfg, {})

    def fold(level: SDFG) -> None:
        FoldConstantTables().apply_pass(level, {})
        for state in level.states():
            for node in helpers.host_level_nested_sdfgs(state):
                fold(node.sdfg)

    fold(sdfg)
