# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Inline nested SDFGs that get a view, such as the slice in ``f(A[:, c])``."""

from copy import deepcopy

from ordered_set import OrderedSet

from dace import data, subsets, symbolic
from dace.memlet import Memlet
from dace.sdfg import SDFG, SDFGState, nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.replace import replace_properties_dict
from dace.transformation.passes.fusion_inline import InlineSDFGs


def inline_nested_sdfgs(sdfg: SDFG) -> int:
    """Inlines the nested SDFGs outside every map. ``InlineSDFGs`` refuses one with several states that gets a view, so
    such a nested SDFG gets the viewed container first. Returns how many were inlined."""
    inlined = InlineSDFGs().apply_pass(sdfg, {}) or 0
    while any(
        [
            pass_viewed_container(state, node, connector)
            for state in sdfg.states()
            for node in state.scope_children()[None]
            if isinstance(node, nodes.NestedSDFG) and not node.no_inline
            for connector in list(OrderedSet([*node.in_connectors, *node.out_connectors]))
        ]
    ):
        inlined += InlineSDFGs().apply_pass(sdfg, {}) or 0
    return inlined


def pass_viewed_container(state: SDFGState, nested: nodes.NestedSDFG, connector: str) -> bool:
    """Connects ``nested`` to the container behind the view at ``connector``, and forms the view in each of its states.
    Returns False, without a change, if there is no view at the connector or if a map in ``nested`` accesses it."""
    sdfg, inner = state.sdfg, nested.sdfg
    edges = [*state.in_edges_by_connector(nested, connector), *state.out_edges_by_connector(nested, connector)]
    views = [edge.src if edge.dst is nested else edge.dst for edge in edges]
    if not all(isinstance(view, nodes.AccessNode) and isinstance(view.desc(sdfg), data.View) for view in views):
        return False
    view_edges = [sdutil.get_view_edge(state, view) for view in views]
    # The view is formed on the far side of the nested SDFG: before it for an input, after it for an output
    if any(
        found is None or (found.dst if edge.dst is nested else found.src) is not view
        for edge, view, found in zip(edges, views, view_edges)
    ):
        return False
    accesses = [(inside, node) for inside in inner.states() for node in inside.data_nodes() if node.data == connector]
    if any(inside.entry_node(node) is not None for inside, node in accesses):
        return False

    viewed = [found.src if edge.dst is nested else found.dst for edge, found in zip(edges, view_edges)]
    container = viewed[0].data
    whole, part = window(state, view_edges[0], viewed[0], views[0])
    desc = sdfg.arrays[container].clone()
    desc.transient = False
    # Names of their own for the symbols of the parent: the nested SDFG may use the same names for other values
    used = OrderedSet(str(symbol) for symbol in [*desc.free_symbols, *whole.free_symbols, *part.free_symbols])
    types = state.symbols_defined_at(nested)
    renamed: dict[str, str] = {}
    for name in used:
        renamed[name] = inner.find_new_symbol(f"outer_{name}")
        inner.add_symbol(renamed[name], types[name])
        nested.symbol_mapping[renamed[name]] = symbolic.symbol(name, types[name])
    symbolic.safe_replace(renamed, lambda names: replace_properties_dict(desc, names))
    for subset in (whole, part):
        symbolic.safe_replace(renamed, subset.replace)
    argument = inner.add_datadesc(f"viewed_{connector}", desc, find_new_name=True)

    view_desc = data.View.view(inner.arrays[connector])
    view_desc.transient = True
    inner.arrays[connector] = view_desc
    for inside, node in accesses:
        memlet = Memlet(data=argument, subset=whole, other_subset=part)
        reads = inside.out_edges(node)
        if node.has_writes(inside):
            source = inside.add_access(argument)
            inside.add_edge(node, "views", source, None, deepcopy(memlet))
            if not reads:
                continue
            # A view has one edge to its container, so the reads get a node of their own
            node = inside.add_access(connector)
            for edge in reads:
                inside.remove_edge(edge)
                inside.add_edge(node, edge.src_conn, edge.dst, edge.dst_conn, edge.data)
        else:
            source = inside.add_read(argument)
        inside.add_edge(source, None, node, "views", deepcopy(memlet))

    for edge, view, target in zip(edges, views, viewed):
        memlet = Memlet.from_array(container, sdfg.arrays[container])
        if edge.dst is nested:
            nested.add_in_connector(argument)
            state.add_edge(target, None, nested, argument, memlet)
        else:
            nested.add_out_connector(argument)
            state.add_edge(nested, argument, target, None, memlet)
        state.remove_edge_and_connectors(edge)
        if len(state.all_edges(view)) == 1:  # only the edge that formed the view
            state.remove_node(view)
    return True


def window(
    state: SDFGState, edge: MultiConnectorEdge, viewed: nodes.AccessNode, view: nodes.AccessNode
) -> tuple[subsets.Range, subsets.Range]:
    """The elements of the viewed container that ``edge`` maps to ``view``, and their place in the view."""
    of_source, of_target = edge.data.get_src_subset(edge, state), edge.data.get_dst_subset(edge, state)
    of_viewed, of_view = (of_source, of_target) if edge.src is viewed else (of_target, of_source)
    sdfg = state.sdfg
    return (
        deepcopy(of_viewed or subsets.Range.from_array(viewed.desc(sdfg))),
        deepcopy(of_view or subsets.Range.from_array(view.desc(sdfg))),
    )
