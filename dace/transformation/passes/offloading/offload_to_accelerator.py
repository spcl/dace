# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
from typing import Any

from ordered_set import OrderedSet

import dace.transformation.passes.offloading.offloading_helpers as helpers
from dace import dtypes, properties
from dace.sdfg import SDFG, SDFGState, nodes
from dace.sdfg.state import ControlFlowBlock, ControlFlowRegion, UnstructuredControlFlow
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes import FoldConstantTables, FullMapFusion
from dace.transformation.passes.offloading.accumulating_copies_to_code import AccumulatingCopiesToCode
from dace.transformation.passes.offloading.isolate_callbacks import IsolateCallbacks
from dace.transformation.passes.offloading.kernel_locals_to_registers import KernelLocalsToRegisters
from dace.transformation.passes.offloading.launching_maps_to_loops import LaunchingMapsToLoops
from dace.transformation.passes.offloading.locations import Locations, Wants
from dace.transformation.passes.offloading.nested_bodies import prepare_body
from dace.transformation.passes.offloading.placement import Placement
from dace.transformation.passes.offloading.read_elements_in_kernels import ReadElementsInKernels
from dace.transformation.passes.offloading.single_element import retype_single_elements, stage_kernel_ranges_on_host
from dace.transformation.passes.offloading.size1_wrappers import wrap_host_code
from dace.transformation.passes.simplification.control_flow_raising import ControlFlowRaising
from dace.transformation.transformation import explicit_cf_compatible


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
        return OrderedSet([ControlFlowRaising, LaunchingMapsToLoops, IsolateCallbacks, AccumulatingCopiesToCode])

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

        self.offload_level(sdfg)
        ReadElementsInKernels().apply_pass(sdfg, {})
        KernelLocalsToRegisters().apply_pass(sdfg, {})
        helpers.refuse_by_value_scalars_the_device_writes(sdfg)
        return helpers.device_resident(sdfg) or None

    def offload_level(self, sdfg: SDFG) -> None:
        """Places the data of one host level, then of every nested SDFG at it."""
        # Host code and each kernel declare a constant locally, so it is a register on either side.
        for name in sdfg.constants:
            if name in sdfg.arrays:
                sdfg.arrays[name].storage = dtypes.StorageType.Register
        Placement(sdfg, self.settle(sdfg)).apply()
        stage_kernel_ranges_on_host(sdfg)

        for state in sdfg.states():
            for node in helpers.host_level_nested_sdfgs(state):
                prepare_body(sdfg, state, node)
                self.offload_level(node.sdfg)

    def settle(self, sdfg: SDFG) -> dict[SDFGState, Wants]:
        """Re-types single elements and wraps the host code of hybrid states until no state wants a container on
        both sides; returns what the states want."""
        retyped: OrderedSet[tuple[str, bool]] = OrderedSet()
        # A round asks a new question about a container's form, or wraps host code that then is a kernel.
        for _ in range(2 * len(sdfg.arrays) + 2):
            locations = Locations(sdfg)
            wants = {state: locations.of_state(state) for state in sdfg.states()}
            changed = retype_single_elements(sdfg, retyped)
            retyped |= changed
            for state in locations.hybrid_states:
                wrap_host_code(sdfg, state)
            if locations.hybrid_states:
                # No validation: host code may still read an array that the caller stored on the device.
                fusion = FullMapFusion(
                    strict_dataflow=True,
                    perform_vertical_map_fusion=True,
                    perform_horizontal_map_fusion=True,
                    validate=False,
                )
                ppl.Pipeline([fusion]).apply_pass(sdfg, {})
            elif not changed:
                return wants
        raise RuntimeError(f"These states still want a container on both sides: {list(locations.hybrid_states)}")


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
    for level in helpers.host_levels(sdfg):
        FoldConstantTables().apply_pass(level, {})
