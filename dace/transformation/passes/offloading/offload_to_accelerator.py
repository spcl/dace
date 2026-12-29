# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
from typing import Any

from ordered_set import OrderedSet

import dace.transformation.passes.offloading.offloading_helpers as helpers
from dace import Memlet, data, dtypes, properties, subsets
from dace.sdfg import SDFG, SDFGState, nodes
from dace.sdfg.memlet_utils import memlet_to_map
from dace.sdfg.state import ControlFlowBlock, ControlFlowRegion, UnstructuredControlFlow
from dace.transformation import pass_pipeline as ppl
from dace.transformation.helpers import isolate_nested_sdfg
from dace.transformation.passes import FoldConstantTables, FullMapFusion
from dace.transformation.passes.offloading.launching_maps_to_loops import LaunchingMapsToLoops
from dace.transformation.passes.offloading.locations import Locations, Wants
from dace.transformation.passes.offloading.placement import Placement
from dace.transformation.passes.offloading.single_element import (
    bind_body,
    device_written_scalars_to_arrays,
    overlapping_connectors,
    read_elements_in_kernels,
    stage_kernel_ranges_on_host,
)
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
        callbacks = helpers.callback_symbol_names(sdfg)
        for level in helpers.host_levels(sdfg):
            refuse_references(level)
            FoldConstantTables().apply_pass(level, {})
            isolate_callbacks(level, callbacks)
            accumulating_copies_to_code(level)
        assign_schedules(sdfg)
        self.offload_level(sdfg, OrderedSet())
        helpers.refuse_by_value_scalars_the_device_writes(sdfg)
        return (
            OrderedSet(
                f"{level.cfg_id}.{name}"
                for level in sdfg.all_sdfgs_recursive()
                for name in level.arrays
                if helpers.is_array_stored_on_GPU(level, name)
            )
            or None
        )

    def offload_level(self, sdfg: SDFG, overlapping: OrderedSet[str]) -> None:
        """Places the data of one host level, then of every nested SDFG at it.

        :param overlapping: arguments of ``sdfg`` that are overlapping parts of one container.
        """
        # Host code and each kernel declare a constant locally, so it is a register on either side.
        for name in sdfg.constants:
            if name in sdfg.arrays:
                sdfg.arrays[name].storage = dtypes.StorageType.Register
        Placement(sdfg, self.settle(sdfg), overlapping).apply()
        stage_kernel_ranges_on_host(sdfg)

        for state in sdfg.states():
            for node in helpers.host_level_nested_sdfgs(state):
                bind_body(sdfg, state, node)
                self.offload_level(node.sdfg, overlapping_connectors(state, node))

    def settle(self, sdfg: SDFG) -> dict[SDFGState, Wants]:
        """Re-types single elements and wraps the host code of hybrid states until no state wants a container on
        both sides; returns what the states want."""
        # A round makes arrays of scalars, wraps host code that then is a kernel, or gives a nested SDFG its own state.
        bodies = sum(len(helpers.host_level_nested_sdfgs(state)) for state in sdfg.states())
        for _ in range(2 * len(sdfg.arrays) + bodies + 2):
            read_elements_in_kernels(sdfg)
            locations = Locations(sdfg)
            wants = {state: locations.of_state(state) for state in sdfg.states()}
            changed = device_written_scalars_to_arrays(sdfg)
            for state in locations.hybrid_states:
                if not isolate_body(state):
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


def isolate_callbacks(sdfg: SDFG, callbacks: OrderedSet[str]) -> None:
    """Splits each state so that no callback shares it with a map, a library node or a nested SDFG. A copy between
    host and device then fits between the callback and the kernels."""
    pending = list(sdfg.states())
    while pending:
        state = pending.pop()
        top_level = state.scope_children()[None]
        callback = next((node for node in top_level if helpers.is_callback_tasklet(node, callbacks)), None)
        if callback is None or not any(
            isinstance(node, (nodes.EntryNode, nodes.LibraryNode, nodes.NestedSDFG)) for node in top_level
        ):
            continue
        if not isolate_nested_sdfg(state, callback, test_if_applicable=True):
            raise NotImplementedError(f"State {state} cannot be split around the callback {callback}")
        before, _, after = isolate_nested_sdfg(state, callback)
        pending += [before, after]


def isolate_body(state: SDFGState) -> bool:
    """Splits ``state`` around a nested SDFG that launches kernels, if other code shares the state: that code cannot be
    wrapped with it, and a copy fits in between. Returns whether it did."""
    if sum(isinstance(node, (nodes.CodeNode, nodes.EntryNode)) for node in state.scope_children()[None]) == 1:
        return False
    for node in helpers.host_level_nested_sdfgs(state):
        if helpers.is_device_work(node) and isolate_nested_sdfg(state, node, test_if_applicable=True):
            isolate_nested_sdfg(state, node)
            return True
    return False


def refuse_references(sdfg: SDFG) -> None:
    """Raise if a map or library node accesses a reference: no copy can follow the container it is set to."""
    for state in sdfg.states():
        for node in state.data_nodes():
            if isinstance(node.desc(sdfg), data.Reference) and any(
                isinstance(end, (nodes.EntryNode, nodes.ExitNode, nodes.LibraryNode))
                for edge in state.all_edges(node)
                for end in (edge.src, edge.dst)
            ):
                raise NotImplementedError(
                    f"kernels cannot access the reference {node.data!r}: access its container instead"
                )


def accumulating_copies_to_code(sdfg: SDFG) -> None:
    """Turns each copy with a WCR outside every map into a map, or a tasklet for one element: no transfer adds."""
    for state in sdfg.states():
        top_sdfg = state.scope_children()[None]
        for edge in state.edges():
            if edge.data.wcr is None or not all(
                isinstance(node, nodes.AccessNode) and node in top_sdfg for node in (edge.src, edge.dst)
            ):
                continue
            if edge.data.num_elements() != 1:
                memlet_to_map(edge, state, sdfg)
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
                add,
                "__out",
                edge.dst,
                edge.dst_conn,
                Memlet(data=edge.dst.data, subset=target, wcr=edge.data.wcr),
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
