# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Finds the statement of a program that is responsible for an error after lowering.

Some limits of a function in the replacement registry only become visible once its SDFG is converted, validated, or
expanded. The nodes of the schedule tree and of the SDFG refer to the location of their statement, so that the program
can be lowered again with a callback for it (see ``DaceProgram._retry_with_callbacks``).
"""

from collections.abc import Iterator
from typing import Any

from dace import dtypes
from dace.config import Config
from dace.frontend.python.nextgen.common import CanonicalViolationError
from dace.frontend.python.nextgen.lowering.registry import PROGRAM_ERRORS, location_key
from dace.sdfg import SDFG, SDFGState, nodes
from dace.sdfg.analysis.schedule_tree import treenodes as tn
from dace.sdfg.validation import InvalidSDFGEdgeError, InvalidSDFGError, InvalidSDFGNodeError

#: How many times a program is lowered again
MAXIMUM_RETRIES = 8


def statement_locations(root: tn.ScheduleTreeRoot) -> set[tuple[Any, ...]]:
    """Returns the locations of all statements that created a node of a schedule tree."""
    locations = (getattr(node, "program_location", None) for node in root.preorder_traversal())
    return {location_key(location) for location in locations if location is not None}


def responsible_statement(error: Exception, statements: set[tuple[Any, ...]]) -> tuple[Any, ...] | None:
    """
    Finds the statement that is responsible for an error.

    :param error: The error, which was raised after lowering and before the program started to run.
    :param statements: The locations of the statements of the program.
    :return: The location, or None if the error is not known to belong to a statement, or must be raised.
    """
    if isinstance(error, (*PROGRAM_ERRORS, CanonicalViolationError)) or Config.get_bool("frontend", "strict_fallback"):
        return None
    for location in _locations(error):
        if location is not None and location_key(location) in statements:
            return location_key(location)
    return None


def _locations(error: Exception) -> Iterator[dtypes.DebugInfo | None]:
    """The locations of an error, starting with the most precise one."""
    yield getattr(error, "program_location", None)
    if not isinstance(error, InvalidSDFGError) or not isinstance(getattr(error, "state_id", None), int):
        return
    state = error.sdfg.node(error.state_id)
    if not isinstance(state, SDFGState):
        return
    if isinstance(error, InvalidSDFGNodeError) and error.node_id is not None:
        node = state.node(error.node_id)
        neighbors = [node, *state.predecessors(node), *state.successors(node)]
        yield from (_location_of(each) for each in neighbors)
    elif isinstance(error, InvalidSDFGEdgeError) and error.edge_id is not None:
        edge = state.edges()[error.edge_id]
        path = state.memlet_path(edge)
        yield from (_location_of(node) for each in path for node in (each.src, each.dst))
    # The nodes of a nested SDFG can come from the implementation of a function
    sdfg: SDFG | None = state.sdfg
    while sdfg is not None and sdfg.parent_nsdfg_node is not None:
        yield sdfg.parent_nsdfg_node.debuginfo
        sdfg = sdfg.parent_sdfg


def _location_of(node: nodes.Node) -> dtypes.DebugInfo | None:
    """The location of a node. Scopes store it in their map."""
    for scope in ("map", "consume"):
        location = getattr(getattr(node, scope, None), "debuginfo", None)
        if location is not None:
            return location
    return getattr(node, "debuginfo", None)
