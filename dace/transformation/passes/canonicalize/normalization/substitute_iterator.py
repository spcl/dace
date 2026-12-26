# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""One iterator substitution shared by the iteration-domain normalizers."""

import sympy

from dace import SDFG, subsets, symbolic
from dace.sdfg import nodes
from dace.sdfg.replace import replace_in_codeblock, replace_properties_dict
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion, SDFGState
from dace.symbolic import pystr_to_symbolic, symstr


def replace_node_properties(
    node: nodes.Node,
    repl: dict[str, str],
    symrepl: dict[symbolic.SymbolicType, symbolic.SymbolicType],
    sdfg: SDFG | None,
    old: str,
    new_value: sympy.Basic,
    descend_into_nested_sdfgs: bool = True,
) -> None:
    """``replace_properties_dict`` on ``node``, except a nested symbol mapping that binds ``old`` itself."""
    saved: sympy.Basic | None = None
    binds_old = (
        descend_into_nested_sdfgs
        and isinstance(node, nodes.NestedSDFG)
        and old in node.symbol_mapping
        and any(str(sym) == old for sym in new_value.free_symbols)
    )
    if binds_old:
        saved = node.symbol_mapping[old]
    replace_properties_dict(node, repl, symrepl, sdfg=sdfg)
    if binds_old and saved is not None:
        node.symbol_mapping[old] = saved


def replace_iterator(
    scope: LoopRegion | nodes.MapEntry,
    state: SDFGState | None,
    old: str,
    new_value: sympy.Basic,
    descend_into_nested_sdfgs: bool = True,
) -> None:
    """Replace iterator ``old`` by ``new_value`` everywhere the body of ``scope`` reads it."""
    repl = {old: symstr(new_value)}
    symrepl = {pystr_to_symbolic(old): new_value}
    if isinstance(scope, LoopRegion):
        replace_in_region_body(scope, repl, symrepl, old, new_value, descend_into_nested_sdfgs)
    elif isinstance(scope, nodes.MapEntry):
        if state is None:
            raise ValueError("Replacing a map iterator needs the state that holds the map.")
        body = list(state.scope_subgraph(scope, include_entry=False, include_exit=False).nodes())
        for node in body:
            replace_node_properties(node, repl, symrepl, state.sdfg, old, new_value, descend_into_nested_sdfgs)
        # ``all_edges`` reaches the boundary memlets too: each is incident to a body node.
        for edge in state.all_edges(*body):
            if edge.data is not None:
                edge.data.replace({old: new_value})
        for node in body:
            if descend_into_nested_sdfgs and isinstance(node, nodes.NestedSDFG) and node.sdfg is not None:
                replace_in_region_body(node.sdfg, repl, symrepl, old, new_value, descend_into_nested_sdfgs)
    else:
        raise TypeError(f"Cannot replace an iterator over {type(scope).__name__}: need a LoopRegion or MapEntry.")


def replace_in_region_body(
    cfg: ControlFlowRegion,
    repl: dict[str, str],
    symrepl: dict[symbolic.SymbolicType, symbolic.SymbolicType],
    old: str,
    new_value: sympy.Basic,
    descend_into_nested_sdfgs: bool = True,
) -> None:
    """Substitute ``old`` by ``new_value`` in the body of ``cfg``, never in ``cfg``'s own header or descriptors."""
    for edge in cfg.all_interstate_edges(recursive=True):
        edge.data.replace_dict(repl, replace_keys=False)
    for region in cfg.all_control_flow_regions(recursive=True):
        region.sdfg.premise_repo.replace_at(region, {old: new_value}, {})
        if region is cfg or isinstance(region, SDFG):
            continue
        if isinstance(region, LoopRegion):
            replace_properties_dict(region, repl, symrepl, sdfg=region.sdfg)
        elif isinstance(region, ConditionalBlock):
            for branch in region.branches:
                if branch[0] is not None:
                    replace_in_codeblock(branch[0], repl)
    for sdfg in cfg.all_sdfgs_recursive():
        if sdfg is cfg or not descend_into_nested_sdfgs:
            continue
        replace_in_sdfg_states(sdfg, repl, symrepl, old, new_value)
    for block in cfg.states():
        replace_in_state_nodes(block, repl, symrepl, old, new_value, descend_into_nested_sdfgs)


def replace_in_sdfg_states(
    sdfg: SDFG,
    repl: dict[str, str],
    symrepl: dict[symbolic.SymbolicType, symbolic.SymbolicType],
    old: str,
    new_value: sympy.Basic,
) -> None:
    """Substitute ``old`` by ``new_value`` in every state of ``sdfg``, its descriptors untouched."""
    for block in sdfg.states():
        replace_in_state_nodes(block, repl, symrepl, old, new_value)


def replace_in_state_nodes(
    block: SDFGState,
    repl: dict[str, str],
    symrepl: dict[symbolic.SymbolicType, symbolic.SymbolicType],
    old: str,
    new_value: sympy.Basic,
    descend_into_nested_sdfgs: bool = True,
) -> None:
    """Substitute ``old`` by ``new_value`` in the nodes and memlets of one state."""
    for node in block.nodes():
        replace_node_properties(node, repl, symrepl, block.sdfg, old, new_value, descend_into_nested_sdfgs)
    for edge in block.edges():
        if edge.data is not None:
            edge.data.replace({old: new_value})


def replace_subset_expressions(
    state: SDFGState,
    repl: dict[sympy.Basic, sympy.Basic],
    saved: list[tuple[subsets.Range, list, list]] | None = None,
) -> None:
    """Replace whole expressions in the ``Range`` memlet subsets of ``state`` by ``repl``."""
    if not repl:
        return
    for edge in state.edges():
        if edge.data is None:
            continue
        for subset in (edge.data.subset, edge.data.other_subset):
            if not isinstance(subset, subsets.Range):
                continue
            if saved is not None:
                saved.append((subset, list(subset.ranges), list(subset.tile_sizes)))
            subset.replace(repl)


__all__ = ["replace_iterator", "replace_subset_expressions"]
