# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
from collections.abc import Sequence
from typing import Any

from ordered_set import OrderedSet

import dace.transformation.passes.offloading.offloading_helpers as helpers
from dace import Memlet, data, dtypes, properties, subsets
from dace.sdfg import SDFG, SDFGState, nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.memlet_utils import memlet_to_map
from dace.sdfg.state import ControlFlowBlock, ControlFlowRegion, UnstructuredControlFlow
from dace.transformation import pass_pipeline as ppl
from dace.transformation.helpers import isolate_nested_sdfg, nest_state_subgraph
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


@properties.make_properties
class OffloadToAccelerator(ppl.Pass):
    """Turns top-level maps and library nodes into kernels and copies a container where it changes side.

    Supports loops, conditionals, ``break``, ``continue`` and ``return``. Does not support unstructured control
    flow that ``ControlFlowRaising`` cannot raise: raises ``NotImplementedError``.
    """

    host_maps = properties.ListProperty(element_type=str, default=[], desc="GUIDs of maps that are not offloaded.")
    host_data = properties.ListProperty(
        element_type=str,
        default=[],
        desc="Names of data that stays on the host, and with it all code that accesses it.",
    )

    def __init__(self, host_maps: Sequence[str] | None = None, host_data: Sequence[str] | None = None) -> None:
        super().__init__()
        self.host_maps = list(host_maps or [])
        self.host_data = list(host_data or [])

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
        unknown = [name for name in self.host_data if name not in sdfg.arrays]
        if unknown:
            raise ValueError(f"host_data names {unknown}, which {sdfg.label} does not have")
        self.schedule_level(sdfg, OrderedSet(self.host_data), helpers.callback_symbol_names(sdfg))
        self.offload_level(sdfg, OrderedSet())
        return (
            OrderedSet(
                f"{level.cfg_id}.{name}"
                for level in sdfg.all_sdfgs_recursive()
                for name in level.arrays
                if helpers.is_array_stored_on_GPU(level, name)
            )
            or None
        )

    def schedule_level(self, sdfg: SDFG, host_data: OrderedSet[str], callbacks: OrderedSet[str]) -> None:
        """Schedules the maps and library nodes of a host level ``GPU_Device`` unless they stay on the host, those below
        them ``Sequential``, then does the same in every nested SDFG at it. Host code that stays gets states of its own."""
        FoldConstantTables().apply_pass(sdfg, {})
        accumulating_copies_to_code(sdfg)
        host_nodes = self.nodes_kept_on_host(sdfg, host_data, callbacks)
        for state in sdfg.states():
            for node, scope in state.scope_dict().items():
                if scope is not None:
                    sequentialize(node)
                elif isinstance(node, (nodes.MapEntry, nodes.LibraryNode)) and node not in host_nodes:
                    node.schedule = dtypes.ScheduleType.GPU_Device
        isolate_host_nodes(sdfg, host_nodes)
        for state in sdfg.states():
            for node in helpers.host_level_nested_sdfgs(state):
                names = with_views(state, host_data)
                bound = OrderedSet(
                    edge.dst_conn if edge.dst is node else edge.src_conn
                    for edge in state.all_edges(node)
                    if edge.data.data in names
                )
                self.schedule_level(node.sdfg, bound, callbacks)

    def nodes_kept_on_host(
        self, sdfg: SDFG, host_data: OrderedSet[str], callbacks: OrderedSet[str]
    ) -> OrderedSet[nodes.Node]:
        """The nodes outside every map of ``sdfg`` that no kernel may hold: callbacks, the maps of ``host_maps``, what
        accesses ``host_data``, and nested SDFGs with one of them."""
        locations = Locations(sdfg)
        kept: OrderedSet[nodes.Node] = OrderedSet()
        for state in sdfg.states():
            names = with_views(state, host_data)
            for node in state.scope_children()[None]:
                if not isinstance(node, (nodes.CodeNode, nodes.MapEntry)):
                    continue
                used = locations.used_by_node(state, node)
                edges = state.all_edges(node)
                if isinstance(node, nodes.MapEntry):
                    used = locations.used_by_map(state, node)
                    edges = [*state.in_edges(node), *state.out_edges(state.exit_node(node))]
                used |= OrderedSet(edge.data.data for edge in edges if not edge.data.is_empty())
                if used & names or helpers.holds(
                    node,
                    lambda n: (
                        helpers.is_callback_tasklet(n, callbacks)
                        or (isinstance(n, nodes.MapEntry) and n.guid in self.host_maps)
                    ),
                ):
                    kept.add(node)
        return kept

    def offload_level(self, sdfg: SDFG, overlapping: OrderedSet[str]) -> None:
        """Places the data of one host level, then of every nested SDFG at it.

        :param overlapping: arguments of ``sdfg`` that are overlapping parts of one container.
        """
        # Host code and each kernel declare a constant locally, so it is a register on either side.
        for name in sdfg.constants:
            if name in sdfg.arrays:
                sdfg.arrays[name].storage = dtypes.StorageType.Register
        wants = self.settle(sdfg)
        refuse_references(sdfg, OrderedSet(name for state_wants in wants.values() for name in state_wants.gpu))
        refuse_structures(sdfg)
        Placement(sdfg, wants, overlapping).apply()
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


def with_views(state: SDFGState, names: OrderedSet[str]) -> OrderedSet[str]:
    """``names``, the views of them in ``state``, and the containers behind those that are views."""
    found = OrderedSet(names)
    for node in state.data_nodes():
        if isinstance(node.desc(state.sdfg), data.View):
            origin = sdutil.get_last_view_node(state, node)
            if origin is not None and (node.data in names or origin.data in names):
                found |= [node.data, origin.data]
    return found


def isolate_host_nodes(sdfg: SDFG, host_nodes: OrderedSet[nodes.Node]) -> None:
    """Splits each state so that no node of ``host_nodes`` shares it with a map, a library node or a nested SDFG that may
    run on the device. A copy between host and device then fits between them."""
    pending = list(sdfg.states())
    while pending:
        state = pending.pop()
        top_level = state.scope_children()[None]
        kept = next((node for node in top_level if node in host_nodes), None)
        if kept is None or not any(
            (isinstance(node, (nodes.EntryNode, nodes.LibraryNode)) and node not in host_nodes)
            or (isinstance(node, nodes.NestedSDFG) and node is not kept)
            for node in top_level
        ):
            continue
        if isinstance(kept, nodes.MapEntry):
            kept = nest_state_subgraph(sdfg, state, state.scope_subgraph(kept))
        if not isolate_nested_sdfg(state, kept, test_if_applicable=True):
            raise NotImplementedError(f"State {state} cannot be split around {kept}, which stays on the host")
        before, _, after = isolate_nested_sdfg(state, kept)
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


def refuse_references(sdfg: SDFG, on_device: OrderedSet[str]) -> None:
    """Raise if device code accesses a reference, or if one is set to a container of ``on_device``: no copy can follow
    the container it is set to."""
    for state in sdfg.states():
        for node in state.data_nodes():
            if not isinstance(node.desc(sdfg), data.Reference):
                continue
            if node.data in on_device or any(
                with_views(state, OrderedSet([edge.data.data])) & on_device
                for edge in state.in_edges_by_connector(node, "set")
            ):
                raise NotImplementedError(
                    f"kernels cannot access the reference {node.data!r} or what it is set to: use the container instead"
                )


def refuse_structures(sdfg: SDFG) -> None:
    """Raise if a kernel accesses a structure or a container of containers in host memory: only arrays are copied."""
    for state in sdfg.states():
        for node in state.data_nodes():
            origin = sdutil.get_last_view_node(state, node) if isinstance(node.desc(sdfg), data.View) else node
            if (
                origin is not None
                and isinstance(origin.desc(sdfg), (data.Structure, data.ContainerArray))
                and not helpers.is_array_stored_on_GPU(sdfg, origin.data)
                and any(
                    isinstance(neighbor, (nodes.EntryNode, nodes.ExitNode, nodes.LibraryNode))
                    and neighbor.schedule in dtypes.GPU_SCHEDULES
                    for neighbor in state.neighbors(node)
                )
            ):
                raise NotImplementedError(f"kernels cannot access {origin.data!r}, a structure in host memory")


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


def sequentialize(node: nodes.Node) -> None:
    """Schedules a node below a map ``Sequential``, nested SDFGs included, except the thread-block maps."""
    inner = node.sdfg.all_nodes_recursive() if isinstance(node, nodes.NestedSDFG) else [(node, None)]
    for found, _ in inner:
        if isinstance(found, (nodes.MapEntry, nodes.LibraryNode)) and found.schedule not in dtypes.GPU_THREAD_SCHEDULES:
            found.schedule = dtypes.ScheduleType.Sequential
