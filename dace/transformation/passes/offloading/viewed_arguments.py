# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Inlines nested SDFGs that take a view, such as the slice in ``f(A[:, c])``."""

from copy import deepcopy

from ordered_set import OrderedSet

import dace.transformation.passes.offloading.offloading_helpers as helpers
from dace import data, subsets, symbolic
from dace.memlet import Memlet
from dace.sdfg import SDFG, SDFGState, nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.replace import replace_properties_dict
from dace.transformation.passes.fusion_inline import InlineSDFGs


def inline_nested_sdfgs(sdfg: SDFG) -> int:
    """Inlines the nested SDFGs outside every map and returns their number.

    ``InlineSDFGs`` refuses a nested SDFG with several states if it takes a view. This function first passes the whole
    container and creates the view inside.
    """
    inlined = InlineSDFGs().apply_pass(sdfg, {}) or 0
    while any(
        pass_viewed_container(state, node, connector)
        for state in sdfg.states()
        for node in state.scope_children()[None]
        if isinstance(node, nodes.NestedSDFG) and not node.no_inline
        for connector in OrderedSet([*node.in_connectors, *node.out_connectors])
    ):
        inlined += InlineSDFGs().apply_pass(sdfg, {}) or 0
    return inlined


def pass_viewed_container(state: SDFGState, nested: nodes.NestedSDFG, connector: str) -> bool:
    """Passes the container behind the view at ``connector`` to ``nested``. Each state inside then creates the view.
    Returns False and changes nothing if there is no view or if a map in ``nested`` uses it."""
    sdfg, inner = state.sdfg, nested.sdfg
    edges = [*state.in_edges_by_connector(nested, connector), *state.out_edges_by_connector(nested, connector)]
    views = [edge.src if edge.dst is nested else edge.dst for edge in edges]
    if not all(isinstance(view, nodes.AccessNode) and isinstance(view.desc(sdfg), data.View) for view in views):
        return False
    view_edges = [sdutil.get_view_edge(state, view) for view in views]
    # The container must come before an input view and after an output view.
    if any(
        found is None or (found.dst if edge.dst is nested else found.src) is not view
        for edge, view, found in zip(edges, views, view_edges)
    ):
        return False
    if any(s.entry_node(node) is not None for s in inner.states() for node in s.data_nodes() if node.data == connector):
        return False
    if connector in helpers.control_flow_reads(inner) and not any(
        node.data == connector for s in inner.states() for node in s.data_nodes()
    ):
        raise NotImplementedError(
            f"only control flow of {nested.label} reads the view {connector!r}: copy the value to a scalar"
        )

    viewed = [found.src if edge.dst is nested else found.dst for edge, found in zip(edges, view_edges)]
    container = viewed[0].data
    view_edge = view_edges[0]
    of_container = view_edge.data.get_src_subset if view_edge.src is viewed[0] else view_edge.data.get_dst_subset
    elements = deepcopy(of_container(view_edge, state) or subsets.Range.from_array(sdfg.arrays[container]))
    desc = sdfg.arrays[container].clone()
    desc.transient = False
    # The nested SDFG may use the same symbol names for other values, so the outer symbols get new names.
    used = OrderedSet(str(symbol) for symbol in [*desc.free_symbols, *elements.free_symbols])
    types = state.symbols_defined_at(nested)
    renamed: dict[str, str] = {}
    for name in used:
        renamed[name] = inner.find_new_symbol(f"outer_{name}")
        inner.add_symbol(renamed[name], types[name])
        nested.symbol_mapping[renamed[name]] = symbolic.symbol(name, types[name])
    symbolic.safe_replace(renamed, lambda names: replace_properties_dict(desc, names))
    symbolic.safe_replace(renamed, elements.replace)
    argument = inner.add_datadesc(f"viewed_{connector}", desc, find_new_name=True)

    sdutil.convert_to_view(inner, connector, argument, elements)

    for edge, view, target in zip(edges, views, viewed):
        memlet = Memlet.from_array(container, sdfg.arrays[container])
        if edge.dst is nested:
            nested.add_in_connector(argument)
            state.add_edge(target, None, nested, argument, memlet)
        else:
            nested.add_out_connector(argument)
            state.add_edge(nested, argument, target, None, memlet)
        state.remove_edge_and_connectors(edge)
        if len(state.all_edges(view)) == 1:  # nothing else uses the view
            state.remove_node(view)
    return True
