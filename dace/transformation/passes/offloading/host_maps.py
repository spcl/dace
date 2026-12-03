# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Maps that keep a host schedule, so the maps under them become the kernels."""

from collections.abc import Sequence

from ordered_set import OrderedSet

import dace.transformation.passes.offloading.offloading_helpers as helpers
from dace import symbolic
from dace.sdfg import SDFG, nodes
from dace.sdfg.state import SDFGState

#: Map labels or ``MapEntry`` nodes; ``None`` names none.
HostMapSpec = Sequence[str | nodes.MapEntry] | None


def body_extents_depend_on_entry(state: SDFGState, entry: nodes.MapEntry) -> bool:
    """An inner map's extent names a parameter of ``entry``, which a host launch cannot pass."""
    params = OrderedSet(entry.map.params)
    for node in state.scope_children()[entry]:
        if not isinstance(node, nodes.MapEntry):
            continue
        extent_names = OrderedSet(
            name for rng in node.map.range for bound in rng for name in symbolic.free_symbols_and_functions(bound)
        )
        if params & extent_names or body_extents_depend_on_entry(state, node):
            return True
    return False


def is_host_map(
    state: SDFGState,
    entry: nodes.MapEntry,
    labels: OrderedSet[str],
    entries: OrderedSet[nodes.MapEntry],
    callbacks: OrderedSet[str],
) -> bool:
    """A named map whose body extents do not depend on it, or a map holding a callback or a host-issued library
    call."""
    if entry in entries or entry.map.label in labels:
        return not body_extents_depend_on_entry(state, entry)
    if helpers.scope_holds_callback(state, entry, callbacks):
        return True
    scope = state.scope_subgraph(entry, include_entry=False, include_exit=False).nodes()
    return any(helpers.holds(node, helpers.is_device_wide_libnode) for node in scope)


def find_host_maps(sdfg: SDFG, spec: HostMapSpec = None) -> OrderedSet[nodes.MapEntry]:
    """The map entries in ``sdfg`` and its nested SDFGs that keep a host schedule.

    :param sdfg: the SDFG to scan.
    :param spec: see :data:`HostMapSpec`. A map holding a callback or a host-issued library call is returned
        whatever ``spec`` says.
    """
    spec = [] if spec is None else spec
    if (
        not isinstance(spec, Sequence)
        or isinstance(spec, str)
        or any(not isinstance(item, (str, nodes.MapEntry)) for item in spec)
    ):
        raise TypeError(f"host_maps takes a list of map labels or MapEntry nodes, got {spec!r}")
    labels = OrderedSet(item for item in spec if isinstance(item, str))
    entries = OrderedSet(item for item in spec if isinstance(item, nodes.MapEntry))
    callbacks = helpers.callback_symbol_names(sdfg)
    return OrderedSet(
        node
        for nested in sdfg.all_sdfgs_recursive()
        for state in nested.states()
        for node in state.nodes()
        if isinstance(node, nodes.MapEntry) and is_host_map(state, node, labels, entries, callbacks)
    )
