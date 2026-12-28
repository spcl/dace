# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
from typing import Any

from ordered_set import OrderedSet

import dace.transformation.passes.offloading.offloading_helpers as helpers
from dace import dtypes, properties
from dace.sdfg import SDFG, SDFGState, nodes
from dace.sdfg.state import ControlFlowBlock, ControlFlowRegion, UnstructuredControlFlow
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes import FoldConstantTables, FullMapFusion
from dace.transformation.passes.offloading.host_maps import HostMapSpec, find_host_maps
from dace.transformation.passes.offloading.locations import Locations, Wants
from dace.transformation.passes.offloading.nested_bodies import host_level_nested_sdfgs, prepare_body
from dace.transformation.passes.offloading.placement import Placement
from dace.transformation.passes.offloading.single_element import retype_single_elements, single_element_copies_into_map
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

    def __init__(self, host_maps: HostMapSpec = None, **kwargs: Any) -> None:
        """
        :param host_maps: maps that keep a host schedule, see
            :data:`~dace.transformation.passes.offloading.host_maps.HostMapSpec`. Not a ``Property``: a
            ``MapEntry`` does not serialize.
        """
        super().__init__(**kwargs)
        # make_properties admits a plain attribute only with a leading underscore.
        self._host_maps = host_maps

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self) -> OrderedSet[type[ppl.Pass]]:
        return OrderedSet([ControlFlowRaising])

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
        host_map_entries = find_host_maps(sdfg, self._host_maps)
        assign_schedules(sdfg, host_map_entries)

        placed_on_gpu = self.offload_level(sdfg, host_map_entries)
        helpers.register_kernel_local_transients(sdfg, placed_on_gpu)
        helpers.refuse_by_value_scalars_the_device_writes(sdfg)
        return helpers.device_resident(sdfg) or None

    def offload_level(self, sdfg: SDFG, host_map_entries: OrderedSet[nodes.MapEntry]) -> OrderedSet[str]:
        """Places the data of one host level, then of every nested SDFG at it; returns the transients put on the
        device."""
        # Host code and each kernel declare a constant locally, so it is a register on either side.
        for name in sdfg.constants:
            if name in sdfg.arrays:
                sdfg.arrays[name].storage = dtypes.StorageType.Register
        wants, wrapped = self.settle(sdfg, host_map_entries)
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

        for state in sdfg.states():
            for node in list(host_level_nested_sdfgs(state, host_map_entries)):
                prepare_body(sdfg, state, node)
                placed_on_gpu |= self.offload_level(node.sdfg, host_map_entries)
        return placed_on_gpu

    def settle(self, sdfg: SDFG, host_map_entries: OrderedSet[nodes.MapEntry]) -> tuple[dict[SDFGState, Wants], bool]:
        """Re-types single elements and wraps the host code of hybrid states until no state wants a container on
        both sides; returns what the states want and whether anything was wrapped."""
        retyped: OrderedSet[tuple[str, bool]] = OrderedSet()
        wrapped = False
        for iteration in range(MAX_ITERATIONS):
            locations = Locations(sdfg, host_map_entries)
            wants = {state: locations.of_state(state) for state in sdfg.states()}
            changed = retype_single_elements(sdfg, retyped)
            retyped |= changed
            for state in locations.hybrid_states:
                wrap_host_code(sdfg, state, host_map_entries)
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


def assign_schedules(sdfg: SDFG, host_map_entries: OrderedSet[nodes.MapEntry], host_level: bool = True) -> None:
    """Schedules the maps and library nodes of a host level ``GPU_Device`` and those below one ``Sequential``. A host
    map keeps its body a host level, and so does a nested SDFG at one."""

    def walk(
        children: dict[nodes.Node | None, list[nodes.Node]], entry: nodes.MapEntry | None, host_level: bool
    ) -> None:
        for node in children[entry]:
            if isinstance(node, (nodes.MapEntry, nodes.LibraryNode)):
                on_device = host_level and node not in host_map_entries
                node.schedule = dtypes.ScheduleType.GPU_Device if on_device else dtypes.ScheduleType.Sequential
            if isinstance(node, nodes.MapEntry):
                walk(children, node, host_level and node in host_map_entries)
            elif isinstance(node, nodes.NestedSDFG):
                assign_schedules(node.sdfg, host_map_entries, host_level)

    for state in sdfg.states():
        walk(state.scope_children(), None, host_level)


def fold_constant_tables(sdfg: SDFG, host_maps: HostMapSpec = None) -> None:
    """Runs ``FoldConstantTables`` on ``sdfg`` and every SDFG nested at one of its host levels, after
    ``ControlFlowRaising``."""
    ControlFlowRaising().apply_pass(sdfg, {})
    host_map_entries = find_host_maps(sdfg, host_maps)

    def fold(level: SDFG) -> None:
        FoldConstantTables().apply_pass(level, {})
        for state in level.states():
            for node in host_level_nested_sdfgs(state, host_map_entries):
                fold(node.sdfg)

    fold(sdfg)
