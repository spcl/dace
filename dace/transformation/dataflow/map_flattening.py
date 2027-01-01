# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Contains classes that implement the map-flattening transformation."""

import copy
import math
from collections.abc import Callable

from dace import data, dtypes, subsets, symbolic
from dace.memlet import Memlet
from dace.properties import Property, make_properties
from dace.sdfg import SDFG, SDFGState, dealias, nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.replace import replace_properties_dict
from dace.transformation import gpu_helpers, helpers, transformation
from dace.transformation.passes.analysis import map_flattening_plan as planner
from dace.transformation.refusal import Refusal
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
    Merges neighboring map dimensions that traverse memory contiguously into one dimension.

    For example, a map over ``i, j, k`` in ``0:M, 0:N, 0:K`` that computes ``B[i, j, k] = A[i, j, k] * c[k]`` becomes a
    map over ``i_j, k`` in ``0:M*N, 0:K`` that computes ``flat_B[i_j, k] = flat_A[i_j, k] * c[k]``, where ``flat_A`` and
    ``flat_B`` are views of the original containers. Fewer dimensions mean less loop logic and index computation, longer
    contiguous loops to vectorize, and fewer occupied grid and block dimensions on GPUs. See
    :mod:`~dace.transformation.passes.analysis.map_flattening_plan` for the complete example and the conditions.

    The order of the iterations remains the same, except if the entire map can become one dimension in the opposite order
    (e.g., for Fortran-ordered arrays).

    :note: Nested SDFGs in the map have to use the symbol names of their parent, i.e., map parameters must not be renamed
           by their symbol mapping. The :class:`~dace.transformation.passes.flatten_maps.FlattenMaps` pass ensures this
           with :func:`~dace.sdfg.dealias.integrate_nested_sdfg`.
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
        desc="Merge dimensions even if only some of the containers are traversed contiguously, and recover the original "
        "indices with integer divisions for the others.",
    )

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.map_entry)]

    @staticmethod
    def annotates_memlets() -> bool:
        # Memlets outside of the map do not change, and those inside are restated exactly
        return True

    def can_be_applied(self, graph: SDFGState, expr_index: int, sdfg: SDFG, permissive: bool = False) -> bool | Refusal:
        if self.map_entry.map.get_param_num() < 2:
            return Refusal("The map has only one dimension", self.map_entry)
        supported = _is_schedule_supported(graph, self.map_entry)
        if not supported:
            return supported
        plan = planner.plan_map_flattening(sdfg, graph, self.map_entry, self.allow_index_recovery)
        if not plan.groups:
            return Refusal("No dimensions of the map can be merged", self.map_entry, plan.refusals)
        return True

    def apply(self, graph: SDFGState, sdfg: SDFG) -> nodes.MapEntry:
        """
        Flattens the map.

        :param graph: The state that contains the map.
        :param sdfg: The SDFG that contains the map.
        :return: The entry node of the flattened map.
        """
        entry = self.map_entry
        plan = planner.plan_map_flattening(sdfg, graph, entry, self.allow_index_recovery)
        scope = graph.scope_subgraph(entry)

        # Create the new dimensions
        symbol_types = graph.symbols_defined_at(entry)
        param_types = entry.new_symbols(sdfg, graph, symbol_types)
        taken = dealias.names_in_subtree(scope) | symbol_types.keys() | sdfg.arrays.keys() | sdfg.constants_prop.keys()
        flat_params = []
        for group in plan.groups:
            name = find_new_name("_".join(group.params), taken)
            taken.add(name)
            symbol_types[name] = dtypes.result_type_of(*(param_types[p] for p in group.params))
            flat_params.append(symbolic.symbol(name, symbol_types[name]))

        # Restate the accesses, and place views between the map and the containers that need them
        for name, container in plan.containers.items():
            if container.recovers_indices:
                continue
            desc = flat_desc = container.desc
            view = None
            if container.merged:
                flat_desc = desc.create_flat_view(container.merged)
                # Two leading underscores are reserved in C++, so variables in tasklets do not hide the view
                view = sdfg.add_datadesc(f"__flat_{name}", flat_desc, find_new_name=True)
            boundary = _boundary_edges(graph, entry, name)
            mover = _flattening_mover(container.merged, plan.groups, flat_params)
            used_symbols = {str(symbol) for symbol in flat_desc.used_symbols(all_symbols=True)}
            for group, flat_param in zip(plan.groups, flat_params):
                used_symbols |= {flat_param.name}.union(*map(planner.names_in, (*group.begins, *group.steps)))
            dealias.restate_accesses(scope, name, desc, flat_desc, mover, used_symbols, symbol_types, new_name=view)
            if view is not None:
                for edge in boundary:
                    _add_view_node(graph, edge, name, view, container.merged)

        if plan.recovered:
            _recover_indices(sdfg, graph, entry, plan.groups, flat_params)
        _flatten_map(graph, entry, plan.groups, [p.name for p in flat_params])

        # Nested SDFGs do not receive the original parameters anymore
        for param in {p for group in plan.groups for p in group.params} - plan.recovered:
            for node in plan.nested:
                if param in node.sdfg.symbols:
                    node.sdfg.remove_symbol(param)
                node.symbol_mapping.pop(param, None)
        return entry


def _boundary_edges(state: SDFGState, entry: nodes.MapEntry, name: str) -> list[MultiConnectorEdge[Memlet]]:
    """The edges outside of a map that carry a container into or out of its scope."""
    into_scope = [e for e in state.in_edges(entry) if e.dst_conn and e.dst_conn.startswith("IN_")]
    out_of_scope = [e for e in state.out_edges(state.exit_node(entry)) if e.src_conn]
    return [e for e in into_scope if state.memlet_path(e)[0].src.data == name] + [
        e for e in out_of_scope if state.memlet_path(e)[-1].dst.data == name
    ]


def _flattening_mover(
    merged: list[set[int]], groups: list[planner.DimensionGroup], flat_params: list[symbolic.symbol]
) -> Callable[[str, data.Array, data.Array], Callable[[Memlet], Memlet]]:
    """Creates the function that defines how the memlets of a container change (see ``dealias.restate_container``)."""
    params = {p for group in groups for p in group.params}

    def mover(name: str, desc: data.Array, flat_desc: data.Array) -> Callable[[Memlet], Memlet]:
        def move(memlet: Memlet) -> Memlet:
            result = copy.deepcopy(memlet)
            result.data = name
            result.subset = planner.flattened_subset(memlet.subset, desc, flat_desc, merged, groups, flat_params)
            if planner.names_in(memlet.volume) & params:
                result.volume = result.subset.num_elements()
            return result

        return move

    return mover


def _add_view_node(state: SDFGState, edge: MultiConnectorEdge[Memlet], name: str, view: str, merged: list[set[int]]):
    """Splits an edge between a map and a container (or an outer map) with a view of the entire container."""
    desc, view_desc = state.sdfg.arrays[name], state.sdfg.arrays[view]
    memlet = edge.data
    # What the map as a whole accesses, in the dimensions of the view
    subset = memlet.subset if memlet.data == name else memlet.other_subset
    if isinstance(subset, subsets.Range):
        subset = planner.flattened_subset(subset, desc, view_desc, merged, [], [])
    else:
        subset = subsets.Range.from_array(view_desc)
    whole = Memlet.from_array(name, desc)
    inner = Memlet(data=view, subset=subset, volume=memlet.volume, dynamic=memlet.dynamic, wcr=memlet.wcr)
    node = state.add_access(view)
    if isinstance(edge.dst, nodes.MapEntry):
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
        values |= group.recovered_indices(flat_param)
    code = {param: symbolic.symstr(value) for param, value in values.items()}
    symbols = {symbolic.symbol(param): value for param, value in values.items()}
    for node in state.scope_subgraph(entry, include_entry=False, include_exit=False).nodes():
        replace_properties_dict(node, code, symbols, sdfg)
    for edge in state.scope_subgraph(entry).edges():
        edge.data.replace(values)


def _flatten_map(state: SDFGState, entry: nodes.MapEntry, groups: list[planner.DimensionGroup], names: list[str]):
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
    _restate_schedule(state, entry, members)
    entry.map.params = new_params
    entry.map.range = subsets.Range(new_ranges)


def _is_schedule_supported(state: SDFGState, entry: nodes.MapEntry) -> bool | Refusal:
    """Whether the schedule of a map allows changing its dimensions."""
    schedule = entry.map.schedule
    if schedule not in _SUPPORTED_SCHEDULES:
        return Refusal("The dimensions of maps with this schedule have a meaning of their own", entry, schedule)
    if schedule not in dtypes.GPU_SCHEDULES:
        return True
    kernel = helpers.get_parent_map(state, entry, dtypes.GPU_KERNEL_SCHEDULES)
    if kernel is None:
        return True
    if schedule == dtypes.ScheduleType.GPU_Device:
        return Refusal("The map shares the grid dimensions of the kernel that contains it", entry, kernel[0])
    # The thread block is the maximum over the thread-block maps and the block size of the kernel in each dimension, so
    # the map is only free to change its shape if it alone defines the thread block. The dimensions of a strided map
    # refer to those of the thread block.
    if schedule.dynamic:
        return Refusal("The thread-block map is scheduled dynamically", entry)
    if schedule.strided:
        return Refusal("The dimensions of the strided map refer to those of the thread block", entry)
    if kernel[0].map.schedule.block_size is not None:
        return Refusal("The kernel that contains the map sets the thread-block size", entry, kernel[0])
    for other, _ in gpu_helpers.gpu_scope_maps(kernel[1].scope_subgraph(kernel[0])):
        if other is not entry.map and other is not kernel[0].map:
            return Refusal("Another map in the kernel also defines the thread block", entry, other)
    return True


def _restate_schedule(state: SDFGState, entry: nodes.MapEntry, members: list[list[str]]):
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
