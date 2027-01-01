# Copyright 2019-2027 ETH Zurich and the DaCe authors. All rights reserved.
"""
Where schedules and storage types can be used.

The schedule of a scope and the storage type of a container are not part of what a program computes, so code that
is written from safe changes may set them directly. But not every schedule can be used inside of every other, and
not every storage type can be reached from every schedule: a program in which they do not fit cannot be run at all.
:func:`placement_refusal` checks this for the scopes and containers that were changed, and nothing else.
"""

from typing import Any

from dace import SDFG, SDFGState, dtypes
from dace.sdfg import graph, nodes
from dace.transformation.refusal import Refusal


def schedule_of(node: nodes.Node) -> dtypes.ScheduleType | None:
    """
    Returns the schedule that a node gives to what it contains.

    :param node: A node.
    :return: The schedule of a scope entry node or library node; None for every other node.
    """
    if isinstance(node, nodes.MapEntry):
        return node.map.schedule
    if isinstance(node, nodes.ConsumeEntry):
        return node.consume.schedule
    if isinstance(node, nodes.LibraryNode):
        return node.schedule
    return None


def enclosing_schedules(state: SDFGState, node: nodes.Node) -> list[dtypes.ScheduleType]:
    """
    Lists the schedules of everything that a node is inside of: the scopes of its state, the nested SDFG node that
    holds its SDFG, the scopes around that node, and so on.

    :param state: The state that contains the node.
    :param node: The node.
    :return: The schedules, outermost first. The schedule of the node itself is not among them.
    """
    schedules: list[dtypes.ScheduleType] = []
    while True:
        entry = state.entry_node(node)
        while entry is not None:
            schedules.append(schedule_of(entry))
            entry = state.entry_node(entry)
        parent_node = state.sdfg.parent_nsdfg_node
        if parent_node is None:
            break
        state, node = state.sdfg.parent, parent_node
    return [schedule for schedule in reversed(schedules) if schedule is not None]


def effective_schedule(schedules: list[dtypes.ScheduleType]) -> dtypes.ScheduleType | None:
    """
    Returns the schedule that says how the code inside of given scopes is run.

    :param schedules: The schedules of the scopes, outermost first.
    :return: The innermost schedule that is not sequential or default, or None if there is none.
    """
    for schedule in reversed(schedules):
        if schedule not in (dtypes.ScheduleType.Sequential, dtypes.ScheduleType.Default):
            return schedule
    return None


def access_refusal(state: SDFGState, edge: graph.MultiConnectorEdge) -> Refusal | None:
    """
    Gives the reason for which the code at the ends of an edge cannot reach the container of its memlet.

    :param state: The state that contains the edge.
    :param edge: The edge.
    :return: None if the container can be reached or nothing is known about it, else the reason.
    """
    if edge.data.is_empty() or edge.data.data is None:
        return None
    storage = state.sdfg.arrays[edge.data.data.split(".")[0]].storage
    if storage == dtypes.StorageType.Default:
        return None
    for end in (edge.src, edge.dst):
        schedule = effective_schedule(enclosing_schedules(state, end))
        if schedule is not None and dtypes.can_access(schedule, storage) is False:
            return Refusal("A container cannot be accessed from the schedule around its use", edge, storage, schedule)
    return None


def scope_refusal(state: SDFGState, node: nodes.Node) -> Refusal | None:
    """
    Gives the reason for which a scope or library node cannot have its schedule where it is, or for
    which something inside of the scope no longer fits.

    :param state: The state that contains the node.
    :param node: A scope entry node or library node.
    :return: None if the schedules fit, else the reason.
    """
    schedules = enclosing_schedules(state, node)
    schedule = schedule_of(node)
    if not dtypes.can_nest_schedule(schedules, schedule):
        return Refusal("The schedule cannot be used inside of the schedules around it", node, schedule, schedules)
    if not isinstance(node, nodes.EntryNode):
        return None
    for inner in state.scope_subgraph(node, include_entry=False, include_exit=False).nodes():
        around = enclosing_schedules(state, inner)
        inner_schedule = schedule_of(inner)
        if inner_schedule is not None and not dtypes.can_nest_schedule(around, inner_schedule):
            return Refusal(
                "A schedule inside of the scope cannot be used there any more", inner, inner_schedule, around
            )
    for edge in state.scope_subgraph(node).edges():
        refusal = access_refusal(state, edge)
        if refusal is not None:
            return refusal
    return None


def storage_refusal(sdfg: SDFG, name: str) -> Refusal | None:
    """
    Gives the reason for which a container cannot have its storage type: code that uses it cannot reach it, or it
    cannot be allocated where it is allocated.

    :param sdfg: The SDFG of the container.
    :param name: The name of the container.
    :return: None if the storage type fits or nothing is known against it, else the reason.
    """
    descriptor = sdfg.arrays[name]
    uses: list[list[dtypes.ScheduleType]] = []
    for state in sdfg.states():
        for edge in state.edges():
            if edge.data.data is not None and edge.data.data.split(".")[0] == name:
                refusal = access_refusal(state, edge)
                if refusal is not None:
                    return refusal
        uses.extend(enclosing_schedules(state, node) for node in state.data_nodes() if node.data.split(".")[0] == name)
    if not descriptor.transient or not uses or descriptor.storage == dtypes.StorageType.Default:
        return None
    # A transient is allocated in the innermost scope that all of its uses are inside of
    shared = uses[0]
    for schedules in uses[1:]:
        length = 0
        while length < min(len(shared), len(schedules)) and shared[length] is schedules[length]:
            length += 1
        shared = shared[:length]
    allocating = effective_schedule(shared) or dtypes.ScheduleType.Sequential
    if dtypes.can_allocate(descriptor.storage, allocating) is False:
        return Refusal(
            "A container cannot be allocated in the schedule around its uses", name, descriptor.storage, allocating
        )
    return None


def placement_refusal(sdfg: SDFG, changed: list[Any]) -> Refusal | None:
    """
    Gives the reason for which a schedule or a storage type that was set does not fit the place at which it is
    used. Only what was changed is looked at, with what it contains.

    :param sdfg: An SDFG of the program that was changed.
    :param changed: Maps, consume scopes, nodes and data descriptors whose schedule or storage type was set.
    :return: None if everything fits, else the first reason found.
    """
    if not changed:
        return None
    while sdfg.parent_sdfg is not None:
        sdfg = sdfg.parent_sdfg
    identities = {id(element) for element in changed}
    for nested in sdfg.all_sdfgs_recursive():
        for name, descriptor in nested.arrays.items():
            if id(descriptor) in identities:
                refusal = storage_refusal(nested, name)
                if refusal is not None:
                    return refusal
        for state in nested.states():
            for node in state.nodes():
                scope = node.map if isinstance(node, nodes.MapEntry) else None
                scope = node.consume if isinstance(node, nodes.ConsumeEntry) else scope
                if id(node) in identities or (scope is not None and id(scope) in identities):
                    refusal = scope_refusal(state, node)
                    if refusal is not None:
                        return refusal
    return None
