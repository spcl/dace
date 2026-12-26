# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared scaffolding for tile iteration-mask emission."""

from collections.abc import Callable, Iterable

import dace
from dace.sdfg import SDFG, SDFGState
from dace.sdfg.nodes import NestedSDFG
from dace.transformation.passes.analysis import scopes


def prepend_dominating_init_state(sdfg: SDFG, label: str, build_producer: Callable[[SDFGState], None]) -> SDFGState:
    """Prepend a dominating start state populated via ``build_producer``.

    :param sdfg: SDFG to prepend the start state to.
    :param label: Label for the new start state.
    :param build_producer: Callback ``(init_state) -> None`` populating the state.
    :returns: The new start state.
    """
    # Capture the former entry BEFORE adding the new state -- the new state would
    # itself become a source node and make start_block / source_nodes ambiguous.
    # start_block raises when the entry is already ambiguous (several disjoint
    # sources); fall back to source_nodes() so we wire every former source (or
    # none, for an empty SDFG) instead of crashing.
    try:
        former_entries = [sdfg.start_block]
    except ValueError:
        former_entries = list(sdfg.source_nodes())
    init_state = sdfg.add_state(label, is_start_block=True)
    build_producer(init_state)
    for entry in former_entries:
        sdfg.add_edge(init_state, entry, dace.InterstateEdge())
    return init_state


def thread_symbols_into_nsdfg(
    inner_sdfg: SDFG,
    nsdfg_node: NestedSDFG,
    symbol_names: Iterable[str],
    parent_sdfg: SDFG,
    parent_state: SDFGState,
    resolver: scopes.ScopedSymbolResolver,
) -> None:
    """Thread ``symbol_names`` into ``inner_sdfg`` (declare + identity-map).

    The dtype is resolved at the nested node's scope so map params resolve.

    :param inner_sdfg: The body NestedSDFG's inner SDFG.
    :param nsdfg_node: The NestedSDFG node wrapping ``inner_sdfg``.
    :param symbol_names: Symbol-name strings to thread through.
    :param parent_sdfg: SDFG owning ``nsdfg_node``.
    :param parent_state: State holding ``nsdfg_node``.
    :param resolver: The pass run's shared symbol resolver.
    :raises UndeterminedSymbolDType: when no rung of the ladder declares a threaded name.
    """
    for sname in symbol_names:
        if sname not in inner_sdfg.symbols:
            inner_sdfg.add_symbol(
                sname, resolver.resolve_dtype(sname, parent_sdfg, state=parent_state, node=nsdfg_node)
            )
        if sname not in nsdfg_node.symbol_mapping:
            nsdfg_node.symbol_mapping[sname] = dace.symbolic.pystr_to_symbolic(sname)
