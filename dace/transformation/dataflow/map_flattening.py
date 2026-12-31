# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Contains classes that implement the map-flattening transformation."""

import math

import sympy

from dace import data, dtypes, subsets, symbolic
from dace.memlet import Memlet
from dace.properties import Property, make_properties
from dace.sdfg import SDFG, SDFGState, nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.replace import replace_properties_dict
from dace.transformation import gpu_helpers, transformation
from dace.transformation.passes.analysis import map_flattening_plan as planner
from dace.utils import find_new_name

# Schedules whose dimensions have no meaning beyond the iterations they enumerate
_SUPPORTED_SCHEDULES = (
    dtypes.ScheduleType.Default,
    dtypes.ScheduleType.Sequential,
    dtypes.ScheduleType.CPU_Multicore,
    dtypes.ScheduleType.GPU_Device,
    dtypes.ScheduleType.GPU_ThreadBlock,
)


@make_properties
class MapFlattening(transformation.SingleStateTransformation):
    """
    Merges sets of map dimensions that traverse memory contiguously into one dimension each.

    For example, a map over ``i, j, k`` in ``0:M, 0:N, 0:K`` that computes ``B[i, j, k] = A[i, j, k] + c[k]`` becomes a
    map over ``i_j, k`` in ``0:M*N, 0:K`` that computes ``flat_B[i_j, k] = flat_A[i_j, k] + c[k]``, where
    ``flat_A`` and ``flat_B`` are views of the original containers around the map. Fewer dimensions mean less loop logic and index
    computation, longer contiguous loops to vectorize, and fewer occupied grid and block dimensions on GPUs.

    A map may have several such sets, which are all merged at once. All accesses in the scope have to agree on a set:
    each of them either traverses it contiguously (considering strides, for symbolic sizes as well), or does not depend
    on it. Containers that are not indexed by more than one merged dimension, such as scalars, need no view. The order of
    the map dimensions may change if that makes the accesses contiguous, e.g., for Fortran-ordered arrays, but only if
    the entire map becomes one dimension and the schedule permits reordering.
    See :mod:`~dace.transformation.passes.analysis.map_flattening_plan` for the exact conditions.

    :note: Views always cover the entire container and begin at its first element; the offset of every access remains in
           its memlet. A tasklet that uses a connector as a pointer (e.g., to call a runtime library) thus receives the
           same address as before, and dimensions that are not merged keep their strides. The transformation does not
           apply if a memlet moves a range of a merged dimension, because the tasklet may rely on its stride.
    """

    map_entry = transformation.PatternNode(nodes.MapEntry)

    allow_index_recovery = Property(
        dtype=bool,
        default=False,
        category="Applicability",
        desc="Merge dimensions even if only some of the accesses traverse them contiguously, and recover the original "
        "indices with integer divisions for the others.",
    )

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.map_entry)]

    @staticmethod
    def annotates_memlets() -> bool:
        # Memlets outside of the map do not change, and those inside are restated exactly
        return True

    def can_be_applied(self, graph: SDFGState, expr_index: int, sdfg: SDFG, permissive: bool = False) -> bool:
        if self.map_entry.map.get_param_num() < 2 or not _is_schedule_supported(sdfg, graph, self.map_entry):
            return False
        return planner.plan_map_flattening(sdfg, graph, self.map_entry, self.allow_index_recovery).applicable

    def apply(self, graph: SDFGState, sdfg: SDFG) -> nodes.MapEntry:
        """
        Flattens the map.

        :param graph: The state that contains the map.
        :param sdfg: The SDFG that contains the map.
        :return: The entry node of the flattened map.
        """
        entry = self.map_entry
        plan = planner.plan_map_flattening(sdfg, graph, entry, self.allow_index_recovery)

        # Name the new dimensions
        taken = sdfg.arrays.keys() | sdfg.symbols.keys() | sdfg.constants_prop.keys() | plan.tasklet_names
        taken.update(str(s) for s in sdfg.free_symbols)
        for node in graph.nodes():
            if isinstance(node, nodes.MapEntry):
                taken |= set(node.map.params) | node.in_connectors.keys()
            elif isinstance(node, nodes.CodeNode):
                taken |= node.in_connectors.keys() | node.out_connectors.keys()
        flat_names = []
        for group in plan.groups:
            flat_names.append(find_new_name("_".join(group.params), taken))
            taken.add(flat_names[-1])
        param_types = entry.new_symbols(sdfg, graph, graph.symbols_defined_at(entry))
        flat_params = [
            symbolic.symbol(name, dtypes.result_type_of(*(param_types[p] for p in group.params)))
            for name, group in zip(flat_names, plan.groups)
        ]

        # Restate the accesses, and place views between the map and the containers that need them
        for name, container in plan.containers.items():
            desc = sdfg.arrays[name]
            view = None
            if container.needs_view:
                desc = data.View.view(planner.flattened_descriptor(desc, container.merged))
                # The name begins differently, because names that begin with ``__return`` are reserved for return values
                view = find_new_name(f"flat_{name.replace('.', '_')}", taken)
                sdfg.add_datadesc(view, desc)
                taken.add(view)
                for edge in _boundary_edges(graph, entry, name):
                    _add_view_node(graph, edge, name, view, container.merged, desc)
            active = [(g, p) for g, p in zip(plan.groups, flat_params) if g not in container.recovering]
            for access in container.accesses:
                subset = planner.flattened_subset(
                    access, container.merged, [g for g, _ in active], [p for _, p in active], desc.shape
                )
                access.set_subset(subset, view or name)
            if container.needs_view:
                for frame, connector in container.connectors:
                    arrays = frame.node.sdfg.arrays
                    arrays[connector] = planner.flattened_descriptor(arrays[connector], container.merged, frame)

        if plan.recovered:
            _recover_indices(sdfg, graph, entry, plan.groups, flat_params)
        _flatten_map(sdfg, graph, entry, plan.groups, flat_names)
        merged_params = {p for group in plan.groups for p in group.params}
        for frame in reversed(plan.frames):
            frame.remove_symbols(merged_params, plan.recovered)
        return entry


def _boundary_edges(state: SDFGState, entry: nodes.MapEntry, name: str) -> list[MultiConnectorEdge[Memlet]]:
    """The edges outside of a map that carry a container into or out of its scope."""
    into_scope = [e for e in state.in_edges(entry) if e.dst_conn and e.dst_conn.startswith("IN_")]
    out_of_scope = [e for e in state.out_edges(state.exit_node(entry)) if e.src_conn]
    return [e for e in into_scope if state.memlet_path(e)[0].src.data == name] + [
        e for e in out_of_scope if state.memlet_path(e)[-1].dst.data == name
    ]


def _add_view_node(
    state: SDFGState,
    edge: MultiConnectorEdge[Memlet],
    name: str,
    view: str,
    merged: list[planner.MergedDimensions],
    view_desc,
):
    """Splits an edge between a map and a container (or an outer map) with a view of the entire container."""
    is_read = isinstance(edge.dst, nodes.MapEntry)
    memlet = edge.data
    # What the map as a whole accesses, in the dimensions of the view
    access = planner.MemletAccess(edge, memlet.data != name, planner.SymbolFrame(), is_leaf=False)
    subset = subsets.Range.from_array(view_desc)
    if isinstance(access.subset, subsets.Range):
        subset = planner.flattened_subset(access, merged, [], [], view_desc.shape)
    whole = Memlet.from_array(name, state.sdfg.arrays[name])
    inner = Memlet(data=view, subset=subset, volume=memlet.volume, dynamic=memlet.dynamic, wcr=memlet.wcr)
    node = state.add_access(view)
    if is_read:
        node.add_in_connector("views")
        state.add_edge(edge.src, edge.src_conn, node, "views", whole)
        state.add_edge(node, None, edge.dst, edge.dst_conn, inner)
    else:
        node.add_out_connector("views")
        state.add_edge(edge.src, edge.src_conn, node, None, inner)
        state.add_edge(node, "views", edge.dst, edge.dst_conn, whole)
    state.remove_edge(edge)


def _recover_indices(
    sdfg: SDFG,
    state: SDFGState,
    entry: nodes.MapEntry,
    groups: list[planner.DimensionGroup],
    flat_params: list[symbolic.symbol],
):
    """Replaces the remaining uses of merged map parameters in a scope with their values."""
    values = {}
    for group, flat_param in zip(groups, flat_params):
        for k, (param, multiplier) in enumerate(zip(group.params, group.multipliers())):
            index = flat_param if multiplier == 1 else symbolic.int_floor(flat_param, multiplier)
            if k > 0:
                index = sympy.Mod(index, group.sizes[k])
            values[param] = group.begins[k] + group.steps[k] * index
    code = {param: symbolic.symstr(value) for param, value in values.items()}
    symbols = {symbolic.symbol(param): value for param, value in values.items()}
    for node in state.scope_subgraph(entry, include_entry=False, include_exit=False).nodes():
        replace_properties_dict(node, code, symbols, sdfg)
    for edge in state.scope_subgraph(entry).edges():
        edge.data.replace(values)


def _flatten_map(
    sdfg: SDFG, state: SDFGState, entry: nodes.MapEntry, groups: list[planner.DimensionGroup], names: list[str]
):
    """Replaces groups of map dimensions with one dimension each, at the position of the innermost of the group."""
    params = list(entry.map.params)
    group_of = {p: k for k, group in enumerate(groups) for p in group.params}
    members: list[list[str]] = []  #: Per new dimension, the original parameters
    new_params, new_ranges = [], []
    for position, param in enumerate(params):
        if param not in group_of:
            members.append([param])
            new_params.append(param)
            new_ranges.append(entry.map.range.ranges[position])
            continue
        group = groups[group_of[param]]
        if position == max(params.index(p) for p in group.params):
            members.append(group.params)
            new_params.append(names[group_of[param]])
            new_ranges.append((0, group.size - 1, 1))
    _restate_schedule(sdfg, state, entry, members)
    entry.map.params = new_params
    entry.map.range = subsets.Range(new_ranges)


# ---------------------------------------------------------------------------------------------------------------------
# Schedules
# ---------------------------------------------------------------------------------------------------------------------
def _enclosing_kernel(sdfg: SDFG, state: SDFGState, entry: nodes.MapEntry) -> tuple[SDFGState, nodes.MapEntry] | None:
    """The GPU kernel map around a map (possibly in a parent SDFG) and its state, or ``None``."""
    node = entry
    while state is not None:
        node = state.entry_node(node)
        if node is None:
            node, state = state.sdfg.parent_nsdfg_node, state.sdfg.parent
        elif isinstance(node, nodes.MapEntry) and node.map.schedule in dtypes.GPU_KERNEL_SCHEDULES:
            return state, node
    return None


def _is_schedule_supported(sdfg: SDFG, state: SDFGState, entry: nodes.MapEntry) -> bool:
    """Whether the schedule of a map allows changing its dimensions."""
    if entry.map.schedule not in _SUPPORTED_SCHEDULES:
        return False
    if entry.map.schedule not in dtypes.GPU_SCHEDULES:
        return True
    if entry.map.schedule == dtypes.ScheduleType.GPU_ThreadBlock and (
        entry.map.schedule.dynamic or entry.map.schedule.strided
    ):
        return False  # The dimensions of a strided map refer to those of the thread block
    kernel = _enclosing_kernel(sdfg, state, entry)
    if kernel is None:
        return True
    if entry.map.schedule == dtypes.ScheduleType.GPU_Device:
        return False  # Device maps nested in a kernel share grid dimensions
    # The thread block is the maximum over the thread-block maps and the block size of the kernel in each dimension, so
    # the map is only free to change its shape if it alone defines the thread block
    kernel_state, kernel_entry = kernel
    if kernel_entry.map.schedule.block_size is not None:
        return False
    scope_maps = gpu_helpers.gpu_scope_maps(kernel_state.scope_subgraph(kernel_entry))
    return all(m is entry.map or m is kernel_entry.map for m, _ in scope_maps)


def _restate_schedule(sdfg: SDFG, state: SDFGState, entry: nodes.MapEntry, members: list[list[str]]):
    """
    Restates the schedule attributes that refer to individual map dimensions.

    :param members: The original parameters that make up each of the new dimensions, before changing the map.
    """
    schedule = entry.map.schedule
    if schedule == dtypes.ScheduleType.CPU_Multicore and schedule.collapse > len(members):
        # The number of parallel loops cannot exceed the number of loops
        entry.map.schedule = schedule.replace(collapse=len(members))
    if schedule not in dtypes.GPU_KERNEL_SCHEDULES or schedule.block_size is None:
        return
    scope_maps = gpu_helpers.gpu_scope_maps(state.scope_subgraph(entry))
    if any(dtypes.is_static_thread_block(m.schedule) for m, _ in scope_maps):
        return  # The block size refers to the dimensions of the thread-block maps

    # Block sizes begin at the innermost dimension, and the third one covers all remaining dimensions. A merged dimension
    # has as many threads as the dimensions it consists of.
    block_size = [*schedule.block_size, 1, 1, 1]
    block_size = [block_size[0], block_size[1], math.prod(block_size[2:])]
    threads = dict(zip(reversed(entry.map.params), block_size))
    merged = [math.prod(threads.get(p, 1) for p in params) for params in reversed(members)] + [1, 1, 1]
    entry.map.schedule = schedule.replace(block_size=(merged[0], merged[1], math.prod(merged[2:])))
