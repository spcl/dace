# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""
This module contains functions for ensuring SDFGs and nested SDFGs share the same data descriptors.
"""

import ast
import copy
from collections.abc import Callable, Collection, Iterable

from dace import data, dtypes, subsets, symbolic, utils
from dace.frontend.python import astutils
from dace.memlet import Memlet
from dace.sdfg import nodes as nd
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.memlet_utils import MemletReplacer
from dace.sdfg.replace import replace_datadesc_names
from dace.sdfg.sdfg import SDFG
from dace.sdfg.state import SDFGState, SymbolResolver
from dace.sdfg.symbol_repo import declare_parent_symbols, interstate_bound_names, scope_bound_names
from dace.transformation.helpers import unsqueeze_memlet, window_as_counted

#: Restates what a node at an edge of a container addresses by the container's dims, when the container is restated:
#: given the state, the edge, the old and new dimension counts and the dim mapping (``None`` when the container keeps
#: its dimensions). Library node modules register their own (``Reduce`` axes, tile gather and scatter dims).
DimRestater = Callable[[SDFGState, MultiConnectorEdge, int, int, Callable[[list[int]], list[int]] | None], None]
DIM_RESTATERS: list[DimRestater] = []


def names_in_subtree(sdfg: SDFG) -> set[str]:
    """
    Collects every name that means something in an SDFG or in the SDFGs nested within it.

    A name minted for a container has to avoid all of them. Scope parameters and the symbols that
    control flow defines share a namespace with the containers once code is generated, and under
    the nested SDFG contract a descendant's non-transient names are the parent's names, so a name
    that is free here but taken further down still collides.

    :param sdfg: The SDFG at the root of the subtree to inspect.
    :return: The set of names that are already spoken for.
    """
    names: set[str] = set()
    for nsdfg in sdfg.all_sdfgs_recursive():
        names |= set(nsdfg.arrays.keys())
        names |= set(nsdfg.symbols.keys())
        names |= set(nsdfg.constants_prop.keys())
        for state in nsdfg.states():
            for node in state.nodes():
                names.update(map(str, node.new_symbols(nsdfg, state, {}).keys()))
        for edge in nsdfg.all_interstate_edges():
            names |= set(edge.data.assignments.keys())
        for region in nsdfg.all_control_flow_regions():
            names.update(map(str, region.new_symbols({}).keys()))
    return names


def dealias_sdfg_recursive(sdfg: SDFG):
    """
    Renames all data containers in an SDFG tree (i.e., nested SDFGs) to use the same data descriptors
    as the top-level SDFG. This function takes care of offsetting memlets and internal
    uses of arrays such that there is one naming system, and no aliasing of managed memory.

    :param sdfg: The SDFG to operate on.
    """
    symbols = SymbolResolver()
    for nsdfg in sdfg.all_sdfgs_recursive():
        dealias_sdfg(nsdfg, symbols)


def _covers_whole(node, connector: str | None, window: data.Data) -> bool:
    """
    Says whether a nested SDFG's connector stands for the whole of a container, not a window of it.

    Such a connector shares the container's coordinate system, so when the container is re-based the
    memlet reaching it has to name the container rather than the part that is touched -- the nested
    SDFG's own dealiasing reads the new origin off it.

    :param node: The node at the far end of the memlet path.
    :param connector: The connector the path reaches it through.
    :param window: The descriptor the container had before it was re-based.
    :return: True if the connector describes the container as a whole.
    """
    if not isinstance(node, nd.NestedSDFG) or connector is None:
        return False
    inner = node.sdfg.arrays.get(connector)
    return inner is not None and inner.is_equivalent(window, symbol_mapping=node.symbol_mapping)


def dealias_sdfg(sdfg: SDFG, symbols: SymbolResolver | None = None):
    """
    Renames all data containers in an SDFG to match the same data descriptors
    as its parent SDFG, if exists. This function takes care of offsetting memlets and internal
    uses of arrays such that there is one naming system, and no aliasing of managed memory.

    This function operates in-place.

    :param sdfg: The SDFG to operate on.
    :param symbols: A resolver for the symbols defined in the parent, shared by callers that dealias many nested
                    SDFGs; one is made if not given.
    """
    if sdfg.parent is None:
        return
    if symbols is None:
        symbols = SymbolResolver()

    parent_sdfg = sdfg.parent_sdfg
    parent_state = sdfg.parent
    parent_node = sdfg.parent_nsdfg_node

    # Rename nested arrays that happen to have the same name with an unrelated parent array connected to the node
    parent_names = set()
    for edge in parent_state.all_edges(parent_node):
        if edge.data.data in parent_sdfg.arrays:
            parent_names.add(edge.data.data)
    inner_replacements: dict[str, str] = {}
    taken_names: set[str] | None = None
    for name, desc in sdfg.arrays.items():
        if name in parent_names:
            replace = False
            if desc.transient:
                replace = True
            else:
                for edge in parent_state.edges_by_connector(parent_node, name):
                    parent_name = edge.data.data
                    assert parent_name in parent_sdfg.arrays
                    if name != parent_name:
                        replace = True
                        break
            if replace:
                # Scope parameters, symbols that control flow defines and names used further down share the
                # namespace of the containers, so the new name has to avoid all of them
                if taken_names is None:
                    taken_names = names_in_subtree(sdfg) | parent_names
                new_name = utils.find_new_name(name, taken_names)
                taken_names.add(new_name)
                inner_replacements[name] = new_name

    if inner_replacements:
        symbolic.safe_replace(inner_replacements, lambda d: replace_datadesc_names(sdfg, d), value_as_string=True)
        parent_node.in_connectors = {
            inner_replacements[c] if c in inner_replacements else c: t for c, t in parent_node.in_connectors.items()
        }
        parent_node.out_connectors = {
            inner_replacements[c] if c in inner_replacements else c: t for c, t in parent_node.out_connectors.items()
        }
        for e in parent_state.all_edges(parent_node):
            if e.src_conn in inner_replacements:
                e._src_conn = inner_replacements[e.src_conn]
            elif e.dst_conn in inner_replacements:
                e._dst_conn = inner_replacements[e.dst_conn]

    replacements: dict[str, str] = {}
    inv_replacements: dict[str, list[str]] = {}
    parent_edges: dict[str, Memlet] = {}
    to_unsqueeze: set[str] = set()

    for name, desc in sdfg.arrays.items():
        if desc.transient:
            continue
        for edge in parent_state.edges_by_connector(parent_node, name):
            parent_name = edge.data.data
            assert parent_name in parent_sdfg.arrays
            # The names coinciding does not mean there is nothing to do: a connector can carry
            # the container's name while still describing a narrower window of it, in which case
            # the memlets inside are in the window's coordinates and still have to be unsqueezed.
            equivalent = sdfg.arrays[name].is_equivalent(
                parent_sdfg.arrays[parent_name], symbol_mapping=parent_node.symbol_mapping
            )
            if name != parent_name or not equivalent:
                if name != parent_name:
                    replacements[name] = parent_name
                # A connector whose descriptor is the container itself -- what the nested SDFG
                # contract asks for -- already has its memlets in the container's coordinates, so
                # only its name changes. One that describes a narrower window has them in the
                # window's coordinates and has to be unsqueezed into the container's.
                if not equivalent:
                    parent_edges[name] = edge
                    to_unsqueeze.add(parent_name)
                    if parent_name in inv_replacements:
                        inv_replacements[parent_name].append(name)
                    else:
                        inv_replacements[parent_name] = [name]
                break

    if to_unsqueeze:
        # Symbols used by the parent's data descriptors may be defined by an enclosing scope (e.g., map
        # parameters or dynamic map inputs) rather than by the parent SDFG's symbol repository, so the
        # scope-aware set of defined symbols is the correct source of truth here. It includes the
        # parent SDFG's own symbols.
        defined_symbols = symbols.defined_at(parent_state, parent_node)

        for parent_name in to_unsqueeze:
            parent_arr = parent_sdfg.arrays[parent_name]

            # Add new symbols from the parent data descriptor to the symbol mapping.
            previous_syms = set()
            for name in inv_replacements[parent_name]:
                child_arr = sdfg.arrays[name]
                previous_syms |= child_arr.used_symbols(all_symbols=True)
            new_syms = parent_arr.used_symbols(all_symbols=True) - previous_syms
            for sym in new_syms:
                if str(sym) not in sdfg.symbols:
                    symtype = defined_symbols.get(str(sym))
                    sdfg.add_symbol(str(sym), symtype or symbolic.DEFAULT_SYMBOL_TYPE)
                    parent_node.symbol_mapping[str(sym)] = symbolic.pystr_to_symbolic(str(sym))

            if isinstance(parent_arr, data.ArrayView):
                parent_arr = parent_arr.as_array()
            elif isinstance(parent_arr, data.StructureView):
                parent_arr = parent_arr.as_structure()
            elif isinstance(parent_arr, data.ContainerView):
                parent_arr = parent_arr.as_array()
            child_names = inv_replacements[parent_name]
            # What the connectors described before adopting the parent's descriptor. A nested SDFG
            # below that is connected to the whole of one of them keeps its coordinates, so it has to
            # be told where the container now begins rather than where the memlet does.
            windows = {name: sdfg.arrays[name] for name in child_names}
            counted = {
                name: window_as_counted(parent_edges[name].data, windows[name], parent_arr) for name in child_names
            }
            # The container's own extent in the parent's coordinates, which is what such a nested
            # SDFG's memlet has to name.
            whole_subsets = {
                name: unsqueeze_memlet(Memlet.from_array(name, windows[name]), counted[name]).subset
                for name in child_names
            }
            for name in child_names:
                child_arr = copy.deepcopy(parent_arr)
                child_arr.transient = False
                sdfg.arrays[name] = child_arr
            for state in sdfg.states():
                for e in state.edges():
                    if e.data.is_empty():
                        continue
                    if not state.is_leaf_memlet(e):
                        continue

                    mpath = state.memlet_path(e)
                    src, dst = mpath[0].src, mpath[-1].dst

                    # We need to take directionality of the memlet into account and unsqueeze either to source or
                    # destination subset
                    if isinstance(src, nd.AccessNode) and src.data in child_names:
                        src_data = src.data
                        try:
                            new_src_memlet = unsqueeze_memlet(e.data, counted[src.data], use_src_subset=True)
                        except (ValueError, NotImplementedError):
                            # The access has no expression in the parent's coordinates -- a reshape,
                            # say. Leaving it names the same data through the container it already
                            # refers to, which is sound if less direct.
                            src_data = None
                            new_src_memlet = None
                    else:
                        src_data = None
                        new_src_memlet = None
                        # We need to take directionality of the memlet into account
                    if isinstance(dst, nd.AccessNode) and dst.data in child_names:
                        dst_data = dst.data
                        try:
                            new_dst_memlet = unsqueeze_memlet(e.data, counted[dst.data], use_dst_subset=True)
                        except (ValueError, NotImplementedError):
                            dst_data = None
                            new_dst_memlet = None
                    else:
                        dst_data = None
                        new_dst_memlet = None

                    # NOTE: If new symbols appear in the Memlet, we need to add them to the symbol mapping.
                    # NOTE: We assume that these symbols are defined (in any sense) in the immediate parent scope.
                    # NOTE: Since these symbols appear in Memlets, we assume that they are integers.
                    previous_syms = e.data.used_symbols(all_symbols=True)
                    if new_src_memlet is not None:
                        new_syms = new_src_memlet.used_symbols(all_symbols=True) - previous_syms
                        for sym in new_syms:
                            if str(sym) not in sdfg.symbols:
                                sdfg.add_symbol(str(sym), symbolic.DEFAULT_SYMBOL_TYPE)
                                parent_node.symbol_mapping[str(sym)] = symbolic.pystr_to_symbolic(str(sym))
                        if _covers_whole(mpath[-1].dst, mpath[-1].dst_conn, windows[src_data]):
                            new_src_memlet.subset = copy.deepcopy(whole_subsets[src_data])
                        e.data.src_subset = new_src_memlet.subset
                    if new_dst_memlet is not None:
                        new_syms = new_dst_memlet.used_symbols(all_symbols=True) - previous_syms
                        for sym in new_syms:
                            if str(sym) not in sdfg.symbols:
                                sdfg.add_symbol(str(sym), symbolic.DEFAULT_SYMBOL_TYPE)
                                parent_node.symbol_mapping[str(sym)] = symbolic.pystr_to_symbolic(str(sym))
                        if _covers_whole(mpath[0].src, mpath[0].src_conn, windows[dst_data]):
                            new_dst_memlet.subset = copy.deepcopy(whole_subsets[dst_data])
                        e.data.dst_subset = new_dst_memlet.subset
                    if e.data.data == src_data:
                        e.data.data = new_src_memlet.data
                    elif e.data.data == dst_data:
                        e.data.data = new_dst_memlet.data

            for e in sdfg.all_interstate_edges():
                repl_dict = dict()
                syms = e.data.read_symbols()
                for memlet in e.data.get_read_memlets(sdfg.arrays):
                    if memlet.data in child_names:
                        repl_dict[str(memlet)] = unsqueeze_memlet(memlet, counted[memlet.data])
                        if memlet.data in syms:
                            syms.remove(memlet.data)
                for s in syms:
                    if s in parent_edges:
                        if s in sdfg.arrays:
                            repl_dict[s] = parent_edges[s].data.data
                        else:
                            repl_dict[s] = str(parent_edges[s].data)
                e.data.replace_dict(repl_dict)
            for name in child_names:
                edge = parent_edges[name]
                for e in parent_state.memlet_tree(edge):
                    if e.data.data == parent_name:
                        e.data.subset = subsets.Range.from_array(parent_arr)
                    else:
                        e.data.other_subset = subsets.Range.from_array(parent_arr)

    if replacements:
        symbolic.safe_replace(replacements, lambda d: replace_datadesc_names(sdfg, d), value_as_string=True)
        parent_node.in_connectors = {
            replacements[c] if c in replacements else c: t for c, t in parent_node.in_connectors.items()
        }
        parent_node.out_connectors = {
            replacements[c] if c in replacements else c: t for c, t in parent_node.out_connectors.items()
        }
        for e in parent_state.all_edges(parent_node):
            if e.src_conn in replacements:
                e._src_conn = replacements[e.src_conn]
            elif e.dst_conn in replacements:
                e._dst_conn = replacements[e.dst_conn]

        # Remove multiple edges to the same connectors
        for name in replacements.values():
            in_edges = list(parent_state.in_edges_by_connector(parent_node, name))
            out_edges = list(parent_state.out_edges_by_connector(parent_node, name))
            if len(in_edges) > 1:
                for edge in in_edges[1:]:
                    parent_state.remove_memlet_path(edge)
            if len(out_edges) > 1:
                for edge in out_edges[1:]:
                    parent_state.remove_memlet_path(edge)

    # The symbols and containers of this SDFG changed
    symbols.forget(sdfg)


def _same_container(
    parent_desc: data.Data, inner_desc: data.Data, available_symbols: Collection[str], parent_node: nd.NestedSDFG
) -> bool:
    """
    Says whether a connector's descriptor already describes the container it is connected to.

    A connector's shape and strides are written in the nested SDFG's own symbols, which the symbol
    mapping binds to expressions of the parent's. Read as written, ``(M, K)`` is not ``(20, 20)``
    even when ``M`` and ``K`` are mapped to exactly that, and the connector would be replaced by a
    view of a window it does not describe -- the memlets inside address the whole container, not the
    part the outer memlet selects.

    :param parent_desc: The descriptor of the container the connector is connected to.
    :param inner_desc: The connector's descriptor, in the nested SDFG's symbols.
    :param available_symbols: The symbols the nested SDFG has, or will be given by integration.
    :param parent_node: The nested SDFG node, for its symbol mapping.
    :return: True if the two describe the same container.
    """
    renamed = {str(k) for k, v in parent_node.symbol_mapping.items() if str(k) != str(v)}
    if not any(str(s) in renamed for s in inner_desc.free_symbols):
        # Every symbol the connector is written in means the same inside and outside
        return parent_desc.is_equivalent(inner_desc)

    # Adopting the parent's descriptor is only possible when the nested SDFG knows the symbols it is
    # written in; otherwise it would be left referring to names that mean nothing inside.
    if any(str(s) not in available_symbols for s in parent_desc.free_symbols):
        return False

    return inner_desc.is_equivalent(parent_desc, symbol_mapping=parent_node.symbol_mapping)


def _view_strides(
    container_strides: tuple[symbolic.SymbolicType, ...], subset: subsets.Subset
) -> list[symbolic.SymbolicType] | None:
    """
    Derives the strides a view of a container has from the part of it the view covers.

    A view keeps a stride per dimension it still has: the ones the subset takes a single element of
    are gone, and a dimension that is taken with a step advances by that many elements at a time.

    :param container_strides: The strides of the container behind the view.
    :param subset: The part of the container the view covers, in the container's coordinates.
    :return: One stride per remaining dimension, or None if the subset does not fit the container.
    """
    if subset is None or len(subset) != len(container_strides):
        return None
    strides = []
    for stride, (_, _, step), size in zip(container_strides, subset.ndrange(), subset.size()):
        if size == 1:
            continue
        strides.append(stride * step)
    return strides


def _as_container(desc: data.Data) -> data.Data:
    """
    Describes what a view covers as a container in its own right.

    A connector stands for a container of the parent, and what the parent has there may well be a
    view of something else. What follows down is what the view covers; being a view is the parent's
    business, and a nested SDFG makes views of its own where it needs them.

    :param desc: The descriptor to describe as a container.
    :return: The same descriptor, or a copy of it that is not a view.
    """
    if isinstance(desc, data.ArrayView):
        return desc.as_array()
    if isinstance(desc, data.StructureView):
        return desc.as_structure()
    if isinstance(desc, data.ContainerView):
        result = copy.deepcopy(desc)
        result.__class__ = data.ContainerArray
        return result
    return desc


def _rebase_views(
    sdfg: SDFG, name: str, old_desc: data.Data, new_desc: data.Data
) -> list[tuple[str, data.Data, data.Data]]:
    """
    Restates every view of a container that was restated, so that it still covers the same elements.

    A view is written in the strides of what it views. Once the container is laid out as the caller
    lays it out, a view left in the old layout walks the wrong elements.

    :param sdfg: The SDFG the container and its views belong to.
    :param name: The name of the container that was restated.
    :param old_desc: How the container was described before.
    :param new_desc: How it is described now.
    :return: One entry per view that followed, with its name and its descriptions before and after.
    :note: This function operates in-place.
    """
    followed: list[tuple[str, data.Data, data.Data]] = []
    for state in sdfg.states():
        for node in state.data_nodes():
            desc = sdfg.arrays[node.data]
            if not isinstance(desc, data.View):
                continue
            viewed = sdutil.get_view_node(state, node)
            if not isinstance(viewed, nd.AccessNode) or viewed.data != name:
                continue
            memlet = sdutil.get_view_edge(state, node).data
            subset = memlet.subset if memlet.data == name else memlet.other_subset
            strides = _view_strides(old_desc.strides, subset)
            # Only a view whose strides say exactly what the subset says about the container it had
            # is following that container; anything else was written to mean something of its own.
            if strides is None or tuple(strides) != tuple(desc.strides):
                continue
            restated = _view_strides(new_desc.strides, subset)
            if restated is None:
                continue
            replacement = copy.deepcopy(desc)
            replacement._strides = restated
            sdfg.arrays[node.data] = replacement
            followed.append((node.data, desc, replacement))
    return followed


def restate_bare_reads(sdfg: SDFG, name: str, old_desc: data.Data, new_desc: data.Data) -> None:
    """
    Rewrites the bare reads of ``name`` in the meta code of ``sdfg`` when its descriptor turns from a scalar into an
    array or back: ``_same_container`` takes a scalar and a length-one array for one container, but a bare name reads
    the value of the first and the address of the second.

    :param sdfg: The SDFG that holds the container.
    :param name: The name of the container.
    :param old_desc: How the container was described before.
    :param new_desc: How it is described now.
    :note: This function operates in-place, and does not descend into nested SDFGs.
    """
    # Avoid import loop
    from dace.transformation.passes.length_one_array_scalar_conversion import (
        rewrite_code_slots,
        rewrite_refs,
        rewrite_refs_to_element,
    )

    was_scalar, is_scalar = isinstance(old_desc, data.Scalar), isinstance(new_desc, data.Scalar)
    if was_scalar and not is_scalar:
        rewrite_code_slots(sdfg, lambda text: rewrite_refs_to_element(text, {name: name}))
    elif is_scalar and not was_scalar:
        rewrite_code_slots(sdfg, lambda text: rewrite_refs(text, {name: name}))


def rebase_descendants(sdfg: SDFG, name: str, old_desc: data.Data, new_desc: data.Data) -> None:
    """
    Restates the descriptor of every connector below that stands for one of this SDFG's containers.

    A connector that described the container as it was written before describes the same container
    still: only the symbols the shape is written in have changed. Leaving it as it was would make it
    disagree with the container it is connected to, which the nested SDFG contract does not allow.

    :param sdfg: The SDFG whose container was restated.
    :param name: The name of that container.
    :param old_desc: How the container was described before.
    :param new_desc: How it is described now.
    :note: This function operates in-place, and recurses into the whole subtree.
    """
    for view_name, old_view, new_view in _rebase_views(sdfg, name, old_desc, new_desc):
        rebase_descendants(sdfg, view_name, old_view, new_view)

    symbols = SymbolResolver()
    for state in sdfg.states():
        for node in state.nodes():
            if not isinstance(node, nd.NestedSDFG):
                continue
            for edge in state.all_edges(node):
                far = edge.src if edge.dst is node else edge.dst
                names = {edge.data.data, far.data if isinstance(far, nd.AccessNode) else None}
                if name not in names:
                    continue
                connector = edge.dst_conn if edge.dst is node else edge.src_conn
                if connector is None or "." in connector or connector not in node.sdfg.arrays:
                    continue
                inner_desc = node.sdfg.arrays[connector]
                # Literally the same descriptor: the replacement below is written in this SDFG's symbols, which a
                # connector written in symbols of its own (mapped to these) would not know
                if not inner_desc.is_equivalent(old_desc):
                    continue
                replacement = copy.deepcopy(_as_container(new_desc))
                replacement.transient = False
                # ``offset`` names the origin of the index space the memlets below are written in --
                # the Fortran frontend uses it to keep one-based indices -- and equivalence
                # deliberately does not compare it. Adopting the one from above would silently move
                # every one of those memlets by the difference. Only arrays carry a settable one.
                if isinstance(inner_desc, data.Array) and isinstance(replacement, data.Array):
                    replacement.offset = copy.deepcopy(inner_desc.offset)
                    replacement.may_alias = replacement.may_alias or inner_desc.may_alias
                node.sdfg.arrays[connector] = replacement
                restate_bare_reads(node.sdfg, connector, inner_desc, replacement)

                # Add any symbol the replacement uses that the nested SDFG does not have, binding
                # it to the parent's of the same name.
                defined_here = symbols.defined_at(state, node)
                for sym in replacement.free_symbols:
                    sym_name = str(sym)
                    if sym_name not in node.sdfg.symbols:
                        sym_type = defined_here.get(sym_name) or symbolic.DEFAULT_SYMBOL_TYPE
                        node.sdfg.add_symbol(sym_name, sym_type)
                        if sym_name not in node.symbol_mapping:
                            node.symbol_mapping[sym_name] = symbolic.pystr_to_symbolic(sym_name)

                rebase_descendants(node.sdfg, connector, inner_desc, replacement)


def _strides_after_squeeze(
    strides: tuple[symbolic.SymbolicType, ...], window: subsets.Range, kept: int
) -> list[symbolic.SymbolicType] | None:
    """
    Selects the strides of a container that a window of it keeps.

    A window that takes a single element of a dimension squeezes that dimension away, unless the
    connector kept it. Which unit dimensions are kept follows ``unsqueeze_memlet``, which is what
    restates the memlets against this window: when there are more unit dimensions than the
    connector lacks, the ones taken at index zero are the ones it kept.

    :param strides: The strides of the container.
    :param window: The part of the container the window covers, in the container's coordinates.
    :param kept: The number of dimensions the connector describes.
    :return: One stride per kept dimension, or None if the window cannot be squeezed to that many.
    """
    if kept == len(strides):
        return list(strides)
    ranges = window.ndrange()
    units = [i for i, sz in enumerate(window.size()) if (sz == 1) == True]
    squeezed = units
    if kept + len(units) > len(strides):
        squeezed = [i for i in units if ranges[i] != (0, 0, 1)]
    if kept + len(squeezed) != len(strides):
        return None
    return [st for i, st in enumerate(strides) if i not in squeezed]


def _plain_window(memlet: Memlet, outer: data.Data, inner: data.Data, parent_node: nd.NestedSDFG) -> bool:
    """
    Says whether a connector describes a plain slice of the container its edge memlet selects.

    A plain slice takes one range per dimension of the container, stepping by one, and describes
    what it covers with the container's own strides -- dimensions the window squeezes away
    excepted. Anything else (a strided window, a reshape, a structure) is not a window that can be
    removed by offsetting memlets.

    :param memlet: The memlet on the edge connecting the connector, in the parent's coordinates.
    :param outer: The descriptor of the container in the parent.
    :param inner: The descriptor of the connector.
    :param parent_node: The nested SDFG node, for its symbol mapping.
    :return: True if the connector is a plain slice of the container.
    """
    if not isinstance(inner, data.Array) or isinstance(inner, data.View) or isinstance(outer, data.Structure):
        return False
    outer = _as_container(outer)
    if not isinstance(outer, data.Array) or type(inner) is not type(outer):
        return False
    subset = memlet.subset
    if not isinstance(subset, subsets.Range) or len(subset) != len(outer.shape):
        return False
    if len(inner.shape) > len(subset):
        return False
    if any((step == 1) != True for _, _, step in subset.ndrange()):
        return False
    if inner.dtype != outer.dtype:
        return False
    expected = _strides_after_squeeze(outer.strides, subset, len(inner.shape))
    if expected is None:
        return False
    # The connector's strides are written in the nested SDFG's symbols, all replaced at once (e.g., ``{N: M, M: N}``)
    strides = list(inner.strides)
    replacements = symbolic.symbol_replacements(parent_node.symbol_mapping)
    strides = [symbolic.replace_symbols(s, replacements) for s in strides]
    return all((a == b) == True for a, b in zip(strides, expected))


def _widening_feasible(sdfg: SDFG, name: str, desc: data.Data, passed_symbols: set[str]) -> bool:
    """
    Checks that every nested SDFG below describing container ``name`` can have its memlets offset.

    A memlet offset by the window is written in the window's symbols, and the descriptor adopted is
    written in the container's. A nested SDFG below has to be able to name each of them: either it
    already has the symbol, mapped to itself, or the name is free in its whole subtree so that the
    symbol can be passed down.

    :param sdfg: The SDFG whose container is being widened.
    :param name: The name of the container.
    :param desc: The container's descriptor as written before widening.
    :param passed_symbols: The free symbols of the window and of the descriptor adopted.
    :return: True if the whole subtree can follow the widening.
    """
    for state in sdfg.states():
        for node in state.nodes():
            if not isinstance(node, nd.NestedSDFG) or node.sdfg is None:
                continue
            for edge in state.all_edges(node):
                if edge.data.data != name:
                    continue
                conn = edge.dst_conn if edge.dst is node else edge.src_conn
                if conn is None or "." in conn or conn not in node.sdfg.arrays:
                    continue
                inner = node.sdfg.arrays[conn]
                if inner.transient or not _same_container(desc, inner, set(node.sdfg.symbols.keys()), node):
                    continue
                if passed_symbols:
                    taken = names_in_subtree(node.sdfg)
                    for sym in passed_symbols:
                        if sym in node.sdfg.symbols and str(node.symbol_mapping.get(sym, sym)) == sym:
                            continue
                        if sym in taken or sym in node.symbol_mapping:
                            return False
                if not _widening_feasible(node.sdfg, conn, inner, passed_symbols):
                    return False
    return True


class SubscriptReplacer(MemletReplacer):
    """Moves only subscripts: a tasklet body naming a container whole hands its pointer on, no access to move."""

    def visit_Name(self, node: ast.Name) -> ast.Name:
        return node


def far_end_is(state: SDFGState, edge, name: str) -> bool:
    """Whether the end of ``edge``'s memlet path that its ``other_subset`` describes is an access node of ``name``."""
    path = state.memlet_path(edge)
    data_is_src = edge.data._is_data_src
    if data_is_src is None:
        data_is_src = isinstance(path[0].src, nd.AccessNode) and path[0].src.data == name
    far = path[-1].dst if data_is_src else path[0].src
    return isinstance(far, nd.AccessNode) and far.data == name


def _restate_container(
    sdfg: SDFG,
    name: str,
    old_desc: data.Data,
    new_desc: data.Data,
    mover: Callable[[str, data.Data, data.Data], Callable[[Memlet], Memlet]],
    passed_symbols: set[str],
    symbol_types: dict[str, dtypes.typeclass],
    reduce_axes: Callable[[list[int]], list[int]] | None = None,
) -> None:
    """
    Restates container ``name`` as ``new_desc`` and moves every access of it accordingly.

    Memlets on edges, memlets in meta code (conditions, assignments, loop headers), subscripts in
    Python tasklet bodies and the connectors of the nested SDFGs below that describe the same
    container all follow; the latter recursively.

    :param sdfg: The SDFG the container belongs to.
    :param name: The name of the container.
    :param old_desc: The descriptor of the container as written before the change.
    :param new_desc: The descriptor it is restated as.
    :param mover: Given a container name and its old and new descriptors, returns the function that
                  moves a memlet of that container.
    :param passed_symbols: The parent's symbols the moved memlets and the new descriptor are written in.
    :param symbol_types: The types of those symbols.
    :param reduce_axes: Given the axes a ``Reduce`` of the container folds, or the dims a tile gather or scatter
                        addresses, the ones of the restated container, or None when the container keeps its dimensions.
    :note: This function operates in-place.
    """
    move = mover(name, old_desc, new_desc)

    # Meta accesses are parsed against the descriptor they were written for, so they go first
    replacer = MemletReplacer(sdfg.arrays, move, {name})
    for edge in sdfg.all_interstate_edges():
        if not edge.data.is_unconditional():
            for stmt in edge.data.condition.code:
                replacer.visit(stmt)
        for aname, assignment in list(edge.data.assignments.items()):
            edge.data.assignments[aname] = astutils.unparse(replacer.visit(ast.parse(assignment)))
    for region in sdfg.all_control_flow_regions():
        for code in region.get_meta_codeblocks():
            if code.code is None or isinstance(code.code, str):
                continue
            for stmt in code.code:
                replacer.visit(stmt)
    # A Python tasklet may subscript the container in its body rather than through a connector (the frontend's
    # indirections, ``InlineTaskletConnectors``); those subscripts move like memlets
    subscripts = SubscriptReplacer(sdfg.arrays, move, {name})
    for state in sdfg.states():
        for node in state.nodes():
            if isinstance(node, nd.Tasklet) and node.language is dtypes.Language.Python:
                if name not in node.in_connectors and name not in node.out_connectors:
                    for stmt in node.code.code:
                        subscripts.visit(stmt)
            if not isinstance(node, nd.NestedSDFG):
                continue
            for sym, value in list(node.symbol_mapping.items()):
                if name in str(value):
                    node.symbol_mapping[sym] = astutils.unparse(replacer.visit(ast.parse(str(value))))

    for state in sdfg.states():
        for edge in state.edges():
            memlet = edge.data
            if memlet.data == name:
                for restate in DIM_RESTATERS:
                    restate(state, edge, len(old_desc.shape), len(new_desc.shape), reduce_axes)
                if memlet.subset is not None:
                    other = memlet.other_subset
                    # A copy within the container names it on both sides: the other side's subset moves too
                    if other is not None and far_end_is(state, edge, name):
                        other = move(Memlet(data=name, subset=copy.deepcopy(other))).subset
                    edge.data = move(memlet)
                    edge.data.other_subset = other
            elif not memlet.is_empty() and any(
                # A copy into or out of a scope names the container only at the far end of its path
                isinstance(n, nd.AccessNode) and n.data == name
                for n in (state.memlet_path(edge)[0].src, state.memlet_path(edge)[-1].dst)
            ):
                # An edge on the far side of the scope that holds the container unites many copies: it names no subset
                if memlet.other_subset is None and (
                    isinstance(edge.src, nd.ExitNode) or isinstance(edge.dst, nd.EntryNode)
                ):
                    path = state.memlet_path(edge)
                    end = path[0].src if isinstance(edge.src, nd.ExitNode) else path[-1].dst
                    if isinstance(end, nd.AccessNode) and end.data == name:
                        continue
                # No other subset means the whole old container, which is no longer the whole new one
                other = memlet.other_subset or subsets.Range.from_array(old_desc)
                memlet.other_subset = move(Memlet(data=name, subset=copy.deepcopy(other))).subset

    sdfg.arrays[name] = new_desc

    for state in sdfg.states():
        for node in state.nodes():
            if not isinstance(node, nd.NestedSDFG) or node.sdfg is None:
                continue
            seen: set[str] = set()
            for edge in state.all_edges(node):
                if edge.data.data != name:
                    continue
                conn = edge.dst_conn if edge.dst is node else edge.src_conn
                if conn is None or "." in conn or conn not in node.sdfg.arrays or conn in seen:
                    continue
                inner = node.sdfg.arrays[conn]
                if inner.transient or not _same_container(old_desc, inner, set(node.sdfg.symbols.keys()), node):
                    continue
                seen.add(conn)
                # The nested SDFG has to know the parent's symbols, which are passed down unchanged
                for sym in passed_symbols:
                    if sym not in node.sdfg.symbols:
                        node.sdfg.add_symbol(sym, symbol_types.get(sym, symbolic.DEFAULT_SYMBOL_TYPE))
                    if sym not in node.symbol_mapping:
                        node.symbol_mapping[sym] = symbolic.pystr_to_symbolic(sym)
                replacement = copy.deepcopy(new_desc)
                replacement.transient = False
                _restate_container(
                    node.sdfg, conn, inner, replacement, mover, passed_symbols, symbol_types, reduce_axes
                )


def _widen_container(
    sdfg: SDFG,
    name: str,
    old_desc: data.Data,
    new_desc: data.Data,
    window: Memlet,
    symbol_types: dict[str, dtypes.typeclass],
) -> None:
    """
    Restates container ``name`` as ``new_desc`` and adds the window's origin to every access of it
    (see ``_restate_container``).

    :param sdfg: The SDFG the container belongs to.
    :param name: The name of the container.
    :param old_desc: The descriptor of the container as written before widening.
    :param new_desc: The descriptor it is restated as.
    :param window: The part of the wider container the old descriptor covered, named after ``name``.
    :param symbol_types: The types of the symbols the window is written in.
    :note: This function operates in-place.
    """

    def mover(cname: str, cold: data.Data, cnew: data.Data) -> Callable[[Memlet], Memlet]:
        cwindow = copy.deepcopy(window)
        cwindow.data = cname
        internal_offset = list(cold.offset) if isinstance(cold, data.Array) else None
        external_offset = list(cnew.offset) if isinstance(cnew, data.Array) else None

        def widen(memlet: Memlet) -> Memlet:
            result = unsqueeze_memlet(memlet, cwindow, internal_offset=internal_offset, external_offset=external_offset)
            result.data = cname
            return result

        return widen

    # The window's dimensions of extent one are the ones the old container lacks: a reduction's axes count the others
    kept = [d for d, size in enumerate(window.subset.size()) if size != 1]
    reduce_axes = None
    if len(new_desc.shape) > len(old_desc.shape) and len(kept) == len(old_desc.shape):

        def reduce_axes(axes: list[int]) -> list[int]:
            return [kept[axis] for axis in axes]

    passed_symbols = set(window.free_symbols) | set(map(str, new_desc.free_symbols))
    _restate_container(sdfg, name, old_desc, new_desc, mover, passed_symbols, symbol_types, reduce_axes)


def _rebase_container(
    sdfg: SDFG,
    name: str,
    old_desc: data.Data,
    new_desc: data.Data,
    offset: subsets.Range | None,
    squeeze: list[int] | None,
    symbol_types: dict[str, dtypes.typeclass],
    insert: dict[int, symbolic.SymbolicType] | None = None,
) -> None:
    """
    Restates container ``name`` as ``new_desc`` and subtracts the new container's origin from every
    access of it (see ``_restate_container``).

    :param sdfg: The SDFG the container belongs to.
    :param name: The name of the container.
    :param old_desc: The descriptor of the container as written before the swap.
    :param new_desc: The descriptor it is restated as.
    :param offset: Where the new container's origin sits in the old container's coordinates, one
                   index per dimension, or None if the two share an origin.
    :param squeeze: The dimensions of the old container the new one does not have, or None if it
                    kept every one of them.
    :param symbol_types: The types of the symbols the offset and the new descriptor are written in.
    :param insert: The dimensions of the new container the old one does not have, each at the one index every
                   access of the old container lands on, or None if it adds none.
    :note: This function operates in-place.
    """

    def mover(cname: str, cold: data.Data, cnew: data.Data) -> Callable[[Memlet], Memlet]:

        def rebase(memlet: Memlet) -> Memlet:
            result = copy.deepcopy(memlet)
            result.data = cname
            if offset is not None:
                result.subset.offset(offset, True)
            if squeeze:
                result.subset.pop(squeeze)
                if len(result.subset) == 0:
                    # Every dimension is gone: the container is a scalar, addressed as its only element
                    result.subset = subsets.Range.from_string("0")
            if insert:
                ranges = list(result.subset.ranges)
                for dim in sorted(insert):
                    ranges.insert(dim, (insert[dim], insert[dim], 1))
                result.subset = subsets.Range(ranges)
            return result

        return rebase

    passed_symbols = set(map(str, new_desc.free_symbols))
    if offset is not None:
        passed_symbols |= set(map(str, offset.free_symbols))
    for index in (insert or {}).values():
        passed_symbols |= set(map(str, symbolic.pystr_to_symbolic(index).free_symbols))
    _restate_container(sdfg, name, old_desc, new_desc, mover, passed_symbols, symbol_types)


def rebase_connector(
    node: nd.NestedSDFG,
    connector: str,
    offset: subsets.Range | None = None,
    squeeze: list[int] | None = None,
    insert: dict[int, symbolic.SymbolicType] | None = None,
) -> bool:
    """
    Restates a connector as the container it is now connected to, moving the memlets inside with it.

    A transformation may put a different container behind a connector: a copy of the part the edge
    selects (local storage, a copy on a device), or the same data laid out differently (one block of
    a distributed array). Under the nested SDFG contract (see ``integrate_nested_sdfg``) a connector
    is the container it is connected to and the memlets inside are written in that container's
    coordinates, so both have to follow the swap -- the connector adopts the new descriptor, and
    every memlet on it, here and in the nested SDFGs below, moves to the new container's origin.

    Use this where the new container holds the same elements as the part of the old one the edge
    selected. Where it holds more -- a container the connector only reads a window of -- the
    connector becomes a view of it instead; that is ``integrate_nested_sdfg``.

    :param node: The nested SDFG node whose connector was reconnected.
    :param connector: The name of the connector.
    :param offset: Where the new container's origin sits in the old container's coordinates, one
                   index per dimension of the old container; None if the two share an origin.
    :param squeeze: The dimensions of the old container the new one does not have -- a copy of one
                    row of a matrix is a vector -- or None if it kept every one of them.
    :param insert: The dimensions of the new container the old one does not have, each at the one
                   index every access lands on -- a vector written into one row of a matrix -- or
                   None if it adds none.
    :return: True if the connector was restated, False if it already describes the container it is
             connected to or cannot be restated this way.
    :note: This function operates in-place.
    """
    sdfg = node.sdfg
    if sdfg is None or sdfg.parent is None:
        return False
    if "." in connector or connector not in sdfg.arrays:
        return False
    old_desc = sdfg.arrays[connector]
    if old_desc.transient:
        return False

    parent_sdfg = sdfg.parent_sdfg
    parent_state = sdfg.parent
    outer_name: str | None = None
    for edge in parent_state.all_edges(node):
        conn = edge.dst_conn if edge.dst is node else edge.src_conn
        if conn != connector or edge.data.data not in parent_sdfg.arrays:
            continue
        if outer_name is not None and edge.data.data != outer_name:
            # Read and written through different containers: not one container to adopt
            return False
        outer_name = edge.data.data
    if outer_name is None:
        return False

    symbol_types = parent_state.symbols_defined_at(node)
    available_symbols = set(sdfg.symbols.keys()) | set(symbol_types.keys())
    outer_desc = parent_sdfg.arrays[outer_name]
    if _same_container(outer_desc, old_desc, available_symbols, node):
        return False
    new_desc = copy.deepcopy(_as_container(outer_desc))
    new_desc.transient = False
    if len(new_desc.shape) != len(old_desc.shape) - len(squeeze or []) + len(insert or {}):
        # A container of a different rank is a reinterpretation, not a swap: leave it to integration
        return False
    if offset is not None and len(offset) != len(old_desc.shape):
        return False

    # The offset and the adopted descriptor are written in the parent's symbols, which the nested
    # SDFG has to be able to name: a symbol that means something else inside -- a container, a
    # constant, or a symbol of its own bound to a different expression -- cannot be brought in.
    passed_symbols = set(map(str, new_desc.free_symbols))
    if offset is not None:
        passed_symbols |= set(map(str, offset.free_symbols))
    for index in (insert or {}).values():
        passed_symbols |= set(map(str, symbolic.pystr_to_symbolic(index).free_symbols))
    if any(sym in sdfg.arrays or sym in sdfg.constants_prop for sym in passed_symbols):
        return False
    if any(sym in sdfg.symbols and str(node.symbol_mapping.get(sym, sym)) != sym for sym in passed_symbols):
        return False
    for sym in passed_symbols:
        if sym not in sdfg.symbols:
            sdfg.add_symbol(sym, symbol_types.get(sym, symbolic.DEFAULT_SYMBOL_TYPE))
        if sym not in node.symbol_mapping:
            node.symbol_mapping[sym] = symbolic.pystr_to_symbolic(sym)

    _rebase_container(sdfg, connector, old_desc, new_desc, offset, squeeze, symbol_types, insert)
    return True


def reduce_connector(
    nsdfg: SDFG,
    connector: str,
    reduced_desc: data.Data,
    offset: subsets.Range | None = None,
    squeeze: list[int] | None = None,
) -> None:
    """
    Restates a connector as the smaller container a transformation put behind it.

    A transformation that replaces a container with a smaller one -- a per-iteration buffer, a
    compressed intermediate, the union of what is actually accessed -- has to repeat the reduction
    in the nested SDFGs connected to it: the connector adopts the reduced descriptor, and every access
    of it (memlets on edges, meta code, views, and the connectors below) moves to the reduced
    container's origin. Unlike ``rebase_connector``, the reduced descriptor is given rather than read
    off the parent edge, so it can be called before the edge is reconnected.

    :param nsdfg: The nested SDFG whose connector is reduced.
    :param connector: The name of the connector.
    :param reduced_desc: The descriptor of the reduced container. A ``Scalar`` squeezes every
                         dimension, and its accesses become ``[0]``.
    :param offset: Where the reduced container's origin sits in the old container's coordinates.
    :param squeeze: The dimensions of the old container the reduced one does not have.
    :note: This function operates in-place.
    """
    old_desc = nsdfg.arrays[connector]
    new_desc = copy.deepcopy(_as_container(reduced_desc))
    new_desc.transient = False
    if isinstance(new_desc, data.Scalar):
        squeeze = list(range(len(old_desc.shape)))
    if offset is not None and not isinstance(offset, subsets.Subset):
        offset = subsets.Range.from_indices(list(offset))

    parent_node = nsdfg.parent_nsdfg_node
    symbol_types: dict[str, dtypes.typeclass] = {}
    if parent_node is not None and nsdfg.parent is not None:
        symbol_types = nsdfg.parent.symbols_defined_at(parent_node)
        # The offset and the reduced descriptor are written in the parent's symbols
        passed = set(map(str, new_desc.free_symbols))
        if offset is not None:
            passed |= set(map(str, offset.free_symbols))
        # A name this SDFG binds itself -- an inner map's ``__i0`` beside the outer map parameter ``__i0`` the
        # reduced buffer is offset by -- would capture the parent's symbol once the memlets move in.
        remove_symbol_aliases(nsdfg, {sym: sym for sym in passed if sym not in nsdfg.arrays})
        for sym in passed:
            if sym in nsdfg.arrays or sym in nsdfg.constants_prop:
                continue
            if sym not in nsdfg.symbols:
                nsdfg.add_symbol(sym, symbol_types.get(sym, symbolic.DEFAULT_SYMBOL_TYPE))
            if sym not in parent_node.symbol_mapping:
                parent_node.symbol_mapping[sym] = symbolic.pystr_to_symbolic(sym)

    # Views of the connector walk its memory: remember the ones that follow its layout
    views = []
    for state in nsdfg.states():
        for node in state.data_nodes():
            desc = nsdfg.arrays[node.data]
            if not isinstance(desc, data.View):
                continue
            viewed = sdutil.get_view_node(state, node)
            if not isinstance(viewed, nd.AccessNode) or viewed.data != connector:
                continue
            vedge = sdutil.get_view_edge(state, node)
            views.append((state, node, vedge))

    _rebase_container(nsdfg, connector, old_desc, new_desc, offset, squeeze, symbol_types)

    for state, node, vedge in views:
        memlet = vedge.data
        subset = memlet.subset if memlet.data == connector else memlet.other_subset
        desc = nsdfg.arrays[node.data]
        if subset is not None and len(desc.shape) == len(subset) == len(new_desc.strides):
            # A view that keeps every dimension, degenerate ones included
            strides = [st * step for st, (_, _, step) in zip(new_desc.strides, subset.ndrange())]
        else:
            strides = _view_strides(new_desc.strides, subset)
        if strides is not None and len(strides) == len(desc.shape):
            desc.set_shape(new_shape=tuple(desc.shape), strides=tuple(strides))


def rebase_reconnected_edges(edges, offset: subsets.Range | None = None, squeeze: list[int] | None = None):
    """
    Restates the connectors of the nested SDFGs the given edges reach, after their container changed.

    A transformation that puts a different container behind part of a memlet tree reconnects the
    edges of that tree; the ones that end on a nested SDFG carry the swap into it (see
    ``rebase_connector``).

    :param edges: The edges whose memlets were re-pointed at the new container.
    :param offset: Where the new container's origin sits in the old container's coordinates.
    :param squeeze: The dimensions of the old container the new one does not have.
    :note: This function operates in-place.
    """
    for edge in edges:
        for node, connector in ((edge.dst, edge.dst_conn), (edge.src, edge.src_conn)):
            if isinstance(node, nd.NestedSDFG) and connector:
                rebase_connector(node, connector, offset, squeeze)


class SymbolsAtNestedSDFG:
    """Membership view over a nested SDFG's symbols and those defined at its node in the parent. That is a walk over
    the parent, which only a connector written in a renamed symbol needs, so it runs on the first question."""

    __slots__ = ("sdfg", "symbols", "names")

    def __init__(self, sdfg: SDFG, symbols: SymbolResolver) -> None:
        self.sdfg = sdfg
        self.symbols = symbols
        self.names: set[str] | None = None

    def __contains__(self, name: str) -> bool:
        if self.names is None:
            defined = self.symbols.defined_at(self.sdfg.parent, self.sdfg.parent_nsdfg_node)
            self.names = set(self.sdfg.symbols.keys()) | set(defined.keys())
        return name in self.names


def _windowed_edges(sdfg: SDFG, symbols: SymbolResolver):
    """
    Yields the parent edges whose connector describes something other than the container they connect.

    :param sdfg: The nested SDFG to inspect.
    :param symbols: Resolves the symbols defined at the nested SDFG node in the parent.
    :return: A generator of (connector, edge, outer descriptor) tuples.
    """
    parent_sdfg = sdfg.parent_sdfg
    parent_state = sdfg.parent
    parent_node = sdfg.parent_nsdfg_node

    available_symbols = SymbolsAtNestedSDFG(sdfg, symbols)
    for edge in parent_state.all_edges(parent_node):
        if edge.data.data not in parent_sdfg.arrays:
            continue
        connector = edge.dst_conn if edge.dst is parent_node else edge.src_conn
        if not connector or "." in connector or connector not in sdfg.arrays:
            continue
        inner = sdfg.arrays[connector]
        outer = parent_sdfg.arrays[edge.data.data]
        if inner.transient or _same_container(outer, inner, available_symbols, parent_node):
            continue
        yield connector, edge, outer


def windowed_connectors(sdfg: SDFG, symbols: SymbolResolver | None = None) -> dict[str, str]:
    """
    Collects the connectors of a nested SDFG that describe a window of the container they are
    connected to rather than the container itself, as legacy nested SDFGs do.

    :param sdfg: The nested SDFG to inspect. A top-level SDFG has no connectors, and yields nothing.
    :param symbols: A resolver for the symbols defined in the parent; one is made if not given.
    :return: A mapping from connector name to the name of the container in the parent it is
             connected to, for every connector that does not follow the contract.
    """
    if sdfg.parent is None:
        return {}
    if symbols is None:
        symbols = SymbolResolver()
    return {connector: edge.data.data for connector, edge, _ in _windowed_edges(sdfg, symbols)}


def widen_windowed_connectors(sdfg: SDFG, symbols: SymbolResolver | None = None) -> set[str]:
    """
    Restates connectors that describe only the window their edge memlet selects as the whole
    container they are connected to, offsetting the memlets inside to match.

    Integration keeps such a window as a view; this function removes it instead when the window is
    a plain slice (one range per dimension, stepping by one, taken whole or squeezed away). A
    connector whose window cannot be removed this way is left for integration.

    Precondition: The nested SDFG node must already be connected within the parent SDFG state.

    :param sdfg: The nested SDFG to operate on.
    :param symbols: A resolver for the symbols defined in the parent; one is made if not given.
    :return: The names of the connectors that were restated.
    :note: This function operates in-place.
    """
    if sdfg.parent is None:
        return set()
    if symbols is None:
        symbols = SymbolResolver()

    parent_node = sdfg.parent_nsdfg_node
    symbol_types = symbols.defined_at(sdfg.parent, parent_node)

    windows: dict[str, tuple[data.Data, Memlet]] = {}
    rejected: set[str] = set()
    for connector, edge, outer in _windowed_edges(sdfg, symbols):
        if connector in rejected:
            continue
        inner = sdfg.arrays[connector]
        if connector in windows:
            # Read and written through different windows: not one window to remove
            prev = windows[connector][1]
            if prev.data != edge.data.data or prev.subset != edge.data.subset:
                del windows[connector]
                rejected.add(connector)
            continue
        if not _plain_window(edge.data, outer, inner, parent_node):
            rejected.add(connector)
            continue
        windows[connector] = (outer, edge.data)

    widened: set[str] = set()
    for connector, (outer, memlet) in windows.items():
        old_desc = sdfg.arrays[connector]
        new_desc = copy.deepcopy(_as_container(outer))
        new_desc.transient = False
        # The window and the adopted descriptor are written in the parent's symbols, which the
        # nested SDFG has to be able to name: a symbol that means something else inside -- a
        # container, a constant, or a symbol of its own bound to a different expression -- cannot
        # be brought in.
        passed_symbols = set(memlet.subset.free_symbols) | set(map(str, new_desc.free_symbols))
        if any(sym in sdfg.arrays or sym in sdfg.constants_prop for sym in passed_symbols):
            continue
        if any(sym in sdfg.symbols and str(parent_node.symbol_mapping.get(sym, sym)) != sym for sym in passed_symbols):
            continue
        if not _widening_feasible(sdfg, connector, old_desc, passed_symbols):
            continue
        # The window's symbols are the parent's. A name this SDFG defines itself -- a map parameter or a loop
        # variable shadowing the parent's map parameter, say -- would capture them once the memlets move in.
        remove_symbol_aliases(sdfg, {sym: sym for sym in passed_symbols})
        window = Memlet(data=connector, subset=copy.deepcopy(memlet.subset))
        for sym in passed_symbols:
            if sym not in sdfg.symbols:
                sdfg.add_symbol(sym, symbol_types.get(sym, symbolic.DEFAULT_SYMBOL_TYPE))
            if sym not in parent_node.symbol_mapping:
                parent_node.symbol_mapping[sym] = symbolic.pystr_to_symbolic(sym)
        _widen_container(sdfg, connector, old_desc, new_desc, window, symbol_types)
        widened.add(connector)
    if widened:
        # The symbols and containers of this SDFG changed
        symbols.forget(sdfg)
    return widened


def adopt_parent_predicates(sdfg: SDFG, names: Iterable[str]) -> None:
    """Declares the parent's sign predicates of ``names``, which its node maps to themselves, for the nested ``sdfg``.

    A parent declares a predicate of the value on entry, so a name that a scope or interstate edge of the parent
    rebinds adopts nothing."""
    declared = sdfg.parent_sdfg.symbol_repo.params.predicates
    own = sdfg.symbol_repo.params.predicates
    adopted = {
        name: declared[name]
        for name in names
        if name in sdfg.symbols and declared.get(name, frozenset()) - own.get(name, frozenset())
    }
    if not adopted:
        return  # The walks below visit the whole parent
    rebound = scope_bound_names(sdfg.parent_sdfg) | interstate_bound_names(sdfg.parent_sdfg)
    for name, predicates in adopted.items():
        if name not in rebound:
            sdfg.set_symbol_predicates(name, own.get(name, frozenset()) | predicates)


def fold_symbol_mapping(sdfg: SDFG, symbols: SymbolResolver | None = None) -> dict[str, str]:
    """
    Folds the entries of a nested SDFG's symbol mapping that map one of its symbols to a symbol of the parent into
    the nested SDFG, renaming the inner symbol to the parent's.

    Under the nested SDFG contract, a connector's descriptor is the parent's container, written in the parent's
    symbols. Folding makes the nested SDFG use the same names, so that the descriptors, the memlets inside, and the
    parent agree on one name per value. For example, a nested SDFG with an array ``a[N]`` and the mapping
    ``{'N': 'M'}`` becomes a nested SDFG with ``a[M]`` and the mapping ``{'M': 'M'}``. Entries that map to other
    expressions (e.g., ``{'N': 'M + 1'}``) or to a parent data container are kept as they are.

    Internal names that would clash with the parent symbols are renamed first (see ``remove_symbol_aliases``).

    :param sdfg: The nested SDFG whose parent node's symbol mapping is folded.
    :param symbols: A resolver for the symbols defined in the parent, for their types; one is made if not given.
    :return: The folded entries, mapping inner symbol names to the parent symbol names that replaced them.
    :note: This function operates in-place, on the nested SDFG and on the symbol mapping of its node.
    """
    parent_node = sdfg.parent_nsdfg_node
    if parent_node is None:
        return {}
    parent_arrays = sdfg.parent_sdfg.arrays if sdfg.parent_sdfg is not None else {}

    def foldable() -> dict[str, str]:
        used = set(map(str, sdfg.free_symbols))
        return {
            str(k): str(v)
            for k, v in parent_node.symbol_mapping.items()
            if str(k) != str(v) and str(k) in used and dtypes.validate_name(str(v)) and str(v) not in parent_arrays
        }

    folded = foldable()
    if not folded:
        return {}
    if remove_symbol_aliases(sdfg, folded):
        # Internal names that clashed were renamed, possibly along with entries of the mapping
        folded = foldable()
    # The inner symbols become the parent's, with the type and the facts the parent declares
    if symbols is None:
        symbols = SymbolResolver()
    parent_types = symbols.defined_at(sdfg.parent, parent_node)
    replacements = {}
    for inner, outer in folded.items():
        outer_expr = parent_node.symbol_mapping[inner]
        if outer in parent_types and not isinstance(parent_types[outer], dtypes.callback):
            replacements[outer] = symbolic.symbol(outer, parent_types[outer])
        else:  # Callbacks (and symbols of unknown type) are passed along unchanged
            replacements[outer] = outer_expr
    typed = {inner: replacements[outer] for inner, outer in folded.items()}
    symbolic.safe_replace(typed, lambda m: sdfg.replace_dict(m))

    for inner in folded:
        del parent_node.symbol_mapping[inner]
    for outer, replacement in replacements.items():
        parent_node.symbol_mapping[outer] = replacement
        if outer in parent_types and outer in sdfg.symbols:
            sdfg.set_symbol_type(outer, parent_types[outer])
    adopt_parent_predicates(sdfg, replacements)

    # The nested SDFGs below are connected to containers whose descriptors were just restated
    integrate_nested_sdfgs_within(sdfg)
    return folded


def integrate_nested_sdfgs_within(sdfg: SDFG, symbols: SymbolResolver | None = None) -> None:
    """
    Integrates every nested SDFG directly within ``sdfg`` (see ``integrate_nested_sdfg``).

    Replacing symbols in an SDFG restates its descriptors and the symbol mappings of the nested SDFG nodes in it,
    but not the connector descriptors inside those nested SDFGs. For example, replacing ``M`` with ``20`` turns a
    container ``X[M, K]`` into ``X[20, K]`` and a mapping ``{'M': 'M'}`` into ``{'M': 20}``, while a connector
    connected to ``X`` still reads ``[M, K]``. Integrating the nested SDFGs again restates such connectors as the
    containers they are connected to.

    :param sdfg: The SDFG whose nested SDFGs are integrated.
    :param symbols: A resolver for the symbols defined in ``sdfg``; one is made if not given.
    :note: This function operates in-place.
    """
    if symbols is None:
        symbols = SymbolResolver()
    for state in sdfg.states():
        for node in state.nodes():
            if isinstance(node, nd.NestedSDFG) and node.sdfg is not None:
                integrate_nested_sdfg(node.sdfg, symbols)


def integrate_nested_sdfg(sdfg: SDFG, symbols: SymbolResolver | None = None):
    """
    Integrates a nested SDFG into its parent SDFG, ensuring that all data descriptors that are connected to
    the nested SDFG are shared with the parent SDFG. This function adds data containers to the nested
    SDFG based on the edges connected to it, which match the data descriptors of the parent SDFG exactly.
    It then changes the data descriptors that are not transient to become ``View`` data descriptors (i.e., with the same
    properties that they had before, such as shape, dtype, and strides) using the ``View.view`` static function,
    and connects the views to the newly-added data descriptors. That is, for every access node that uses the newly
    redefined views, add a new access node that uses the newly-added data descriptor, and connect the two.
    After this operation, the nested SDFG is valid in the context of the parent SDFG, and subsequent transformations
    may be applied to remove the resultant views, if possible (not the responsibility of this function).

    Precondition: The nested SDFG node must already be connected within the parent SDFG state.

    :param sdfg: The SDFG to operate on.
    :param symbols: A resolver for the symbols defined in the parent, shared by callers that integrate many nested
                    SDFGs; one is made if not given.
    :raises ValueError: If a connector is read and written through different windows of its container.
    :note: This function operates in-place.
    """
    if sdfg.parent is None:
        return
    # Import cycle: the pass loads the library nodes, which register their DIM_RESTATERS in this module
    from dace.transformation.passes.cast_nested_sdfg_arguments import CastNestedSDFGArguments

    # A dtype-only mismatch becomes a converting copy before a connector is retyped into a view of the parent's
    # descriptor; only this call's edges are rewired, so integrating many calls stays linear.
    CastNestedSDFGArguments().cast_arguments(sdfg.parent, sdfg.parent_nsdfg_node)
    if symbols is None:
        symbols = SymbolResolver()

    fold_symbol_mapping(sdfg, symbols)

    parent_sdfg = sdfg.parent_sdfg
    parent_state = sdfg.parent
    parent_node = sdfg.parent_nsdfg_node

    # The parent's descriptors adopted below are written in the parent's symbols. An inner symbol of the same name
    # that the node binds to something else (e.g., ``{'N': 'N - 5'}``) is a different symbol, so it is renamed first
    parent_desc_symbols: set[str] = set()
    for edge in parent_state.all_edges(parent_node):
        if edge.data.data in parent_sdfg.arrays:
            parent_desc_symbols |= set(map(str, parent_sdfg.arrays[edge.data.data].used_symbols(all_symbols=True)))
    shadowed = {
        sym
        for sym in parent_desc_symbols
        if sym in parent_node.symbol_mapping and str(parent_node.symbol_mapping[sym]) != sym
    }
    if shadowed:
        remove_symbol_aliases(sdfg, {sym: sym for sym in shadowed})

    # Track which data containers need to be added and converted to views
    to_add_and_view: dict[
        str, tuple[str, data.Data]
    ] = {}  # Maps connector name -> (parent data name, parent data descriptor)
    parent_mapping: dict[str, str] = {}  # Maps connector name to parent data name

    # A descriptor adopted from the parent may be written in symbols the nested SDFG does not hold
    # yet; the loop at the end of this function gives it the ones the parent defines here.
    symbol_types = symbols.defined_at(parent_state, parent_node)
    available_symbols = set(sdfg.symbols.keys()) | set(symbol_types.keys())

    # Collect all edges connected to the nested SDFG node
    for edge in parent_state.all_edges(parent_node):
        if edge.data.data in parent_sdfg.arrays:
            connector = edge.dst_conn if edge.dst == parent_node else edge.src_conn
            # A dotted connector names a member of a structure. The member's descriptor is owned by
            # the structure that declares it rather than by ``arrays``, so it cannot be replaced or
            # shadowed by a view of its own; the structure holding it is what gets integrated.
            if connector and "." not in connector and connector in sdfg.arrays:
                # Only process non-transient arrays
                if not sdfg.arrays[connector].transient:
                    # If the parent data descriptor is equivalent to the inner data descriptor, simply copy it
                    if _same_container(
                        parent_sdfg.arrays[edge.data.data], sdfg.arrays[connector], available_symbols, parent_node
                    ):
                        # ``offset`` names the origin of the index space the memlets inside are
                        # written in -- the Fortran frontend uses it to keep one-based indices --
                        # and equivalence deliberately does not compare it. Adopting the parent's
                        # would silently move every one of those memlets by the difference.
                        # Only arrays carry a settable one; a scalar or a structure has no index
                        # space of its own to preserve.
                        old_desc = sdfg.arrays[connector]
                        inner_offset = copy.deepcopy(old_desc.offset) if isinstance(old_desc, data.Array) else None
                        sdfg.arrays[connector] = copy.deepcopy(parent_sdfg.arrays[edge.data.data])
                        if inner_offset is not None and isinstance(sdfg.arrays[connector], data.Array):
                            sdfg.arrays[connector].offset = inner_offset
                            # Aliasing is a fact of the connector as well: a pointer handed in twice
                            if old_desc.may_alias:
                                sdfg.arrays[connector].may_alias = True

                        # Make non-reference descriptor
                        if isinstance(
                            sdfg.arrays[connector],
                            (data.ArrayView, data.ContainerView, data.ArrayReference, data.ContainerArrayReference),
                        ):
                            sdfg.arrays[connector] = sdfg.arrays[connector].as_array()
                        elif isinstance(sdfg.arrays[connector], (data.StructureView, data.StructureReference)):
                            sdfg.arrays[connector] = sdfg.arrays[connector].as_structure()

                        sdfg.arrays[connector].transient = False
                        restate_bare_reads(sdfg, connector, old_desc, sdfg.arrays[connector])

                        # A nested SDFG below is connected to this container and described it the way
                        # it was written before. Nothing about the container changed -- the shape is
                        # only stated in the parent's symbols now -- so those connectors adopt it as
                        # well, or they are left describing something the contract says they are not.
                        rebase_descendants(sdfg, connector, old_desc, sdfg.arrays[connector])
                        continue
                    if connector in to_add_and_view:
                        # One view stands for the connector, reads and writes alike. Two different windows
                        # cannot both be it, and picking one would silently move the other's accesses.
                        _, _, other = to_add_and_view[connector]
                        if other.data != edge.data.data or other.subset != edge.data.subset:
                            raise ValueError(
                                f'Connector "{connector}" of nested SDFG "{sdfg.label}" describes a '
                                f"window of its container, but is read through {other} and written "
                                f"through {edge.data}. Use one window, or separate connectors."
                            )
                    to_add_and_view[connector] = (edge.data.data, parent_sdfg.arrays[edge.data.data], edge.data)

    parent_names: set[str] = set()  # The names of the parent containers being integrated
    parent_symbols: set[str] = set()  # The symbols their descriptors and memlets are written in
    for parent_name, parent_desc, parent_memlet in to_add_and_view.values():
        # The parent data name itself may not alias internally-defined names
        parent_names.add(parent_name)
        parent_symbols.update(str(sym) for sym in parent_desc.used_symbols(all_symbols=True))
        parent_symbols.update(str(sym) for sym in parent_memlet.used_symbols(all_symbols=True))

    if parent_names or parent_symbols:
        # Rename internal names that would clash with the symbols introduced from the parent. Since the mapping is
        # the identity, free symbols used inside are considered the same symbol and are not renamed. A connector
        # about to be integrated keeps its name for the view that replaces it, so a fresh name only has to be
        # minted for the container behind it -- but a connector named like one of the symbols still shadows that
        # symbol, and is renamed like any other container that clashes with it.
        introduced = (parent_names - set(to_add_and_view.keys())) | parent_symbols
        renamed = remove_symbol_aliases(sdfg, {sym: sym for sym in introduced})

        # ``remove_symbol_aliases`` renames the containers inside the nested SDFG. A connector among
        # them is also the name of a connector on the node and of the edges reaching it, so those
        # have to follow it. Every connector counts, not only the ones about to be replaced by a
        # view: a connector whose descriptor was adopted from the parent above still names the
        # container that was just renamed under it.
        connectors = set(parent_node.in_connectors) | set(parent_node.out_connectors)
        conn_renames = {old: new for old, new in renamed.items() if old in to_add_and_view or old in connectors}
        if conn_renames:
            for old, new in conn_renames.items():
                if old in to_add_and_view:
                    to_add_and_view[new] = to_add_and_view.pop(old)
            parent_node.in_connectors = {conn_renames.get(c, c): t for c, t in parent_node.in_connectors.items()}
            parent_node.out_connectors = {conn_renames.get(c, c): t for c, t in parent_node.out_connectors.items()}
            for edge in parent_state.all_edges(parent_node):
                if edge.dst is parent_node and edge.dst_conn in conn_renames:
                    edge._dst_conn = conn_renames[edge.dst_conn]
                if edge.src is parent_node and edge.src_conn in conn_renames:
                    edge._src_conn = conn_renames[edge.src_conn]

    # Process each data container that needs to be integrated. The names already spoken for in the
    # subtree are collected once and extended as names are minted, rather than re-walking the tree
    # for every container. Scope-bound names are collected once here too and reused below.
    scope_names = scope_bound_names(sdfg)
    taken_names = names_in_subtree(sdfg)
    visited: set[str] = set()
    adopted_symbols: set[str] = set()
    for inner_name, (parent_name, parent_desc, parent_memlet) in to_add_and_view.items():
        if inner_name in visited:
            continue
        visited.add(inner_name)

        # If the parent data descriptor is a view, we need to convert it to a regular data descriptor
        # so that it can be used as a non-transient data descriptor in the nested SDFG.
        if isinstance(parent_desc, data.View):
            if isinstance(parent_desc, data.Structure):
                parent_desc = parent_desc.as_structure()
            else:
                parent_desc = parent_desc.as_array()
        else:
            parent_desc = copy.deepcopy(parent_desc)
        parent_desc.transient = False

        # Add the parent data descriptor to the nested SDFG. ``find_new_name`` would only avoid
        # this SDFG's own containers, symbols and constants, so a fallback name could still land
        # on a map parameter or on a name a descendant already uses.
        new_parent_name = utils.find_new_name(parent_name, taken_names)
        declare_parent_symbols(sdfg, parent_sdfg, [parent_desc.shape, parent_desc.strides], parent_state, parent_node)
        adopted_symbols.update(str(sym) for sym in parent_desc.used_symbols(all_symbols=True))
        new_parent_name = sdfg.add_datadesc(new_parent_name, parent_desc, find_new_name=True)
        taken_names.add(new_parent_name)
        parent_mapping[inner_name] = new_parent_name
        if new_parent_name != parent_name:
            new_memlet = copy.deepcopy(parent_memlet)
            new_memlet.data = new_parent_name
            to_add_and_view[inner_name] = (new_parent_name, parent_desc, new_memlet)

        # Get the original data descriptor
        original_desc = sdfg.arrays[inner_name]

        # Create a view of the parent data with the same properties as the original
        view_desc = data.View.view(original_desc)

        # If there is a shape mismatch, try to adjust the view descriptor
        # using ND array program squeeze semantics.
        if len(view_desc.shape) < len(parent_desc.shape):
            try:
                unsqueezed_dims = unsqueeze_memlet(
                    Memlet.from_array(inner_name, view_desc), parent_memlet, return_dims=True
                )
                # Every dimension that was squeezed should be removed from the view shape. A
                # dimension the parent memlet walks with a step covers that many elements of the
                # parent per element of the view, so the step multiplies the stride -- without it
                # a view of ``A[..., 1:N-1:2]`` reads consecutive elements instead of every other.
                steps = [r[2] for r in parent_memlet.subset.ranges]
                kept = [i for i in range(len(parent_desc.shape)) if i not in unsqueezed_dims]
                # A connector with strides of its own keeps them: the GEMM of ``ijk,k->ij`` reads ``x[0, j, k]`` as a
                # matrix over ``(k, j)``
                if (
                    not isinstance(view_desc, data.Array)
                    or view_desc.is_packed_c_strides()
                    or all(
                        symbolic.equal(own, parent_desc.strides[i]) is True for own, i in zip(view_desc.strides, kept)
                    )
                ):
                    view_desc.strides = [parent_desc.strides[i] * steps[i] for i in kept]
            except (ValueError, NotImplementedError):
                # If unsqueezing fails, we keep the original view descriptor
                pass
        elif len(view_desc.shape) > len(parent_desc.shape):
            # View has more dimensions than parent, let passes try to eliminate the view
            pass

        # Replace the original descriptor with the view
        sdfg.arrays[inner_name] = view_desc

    # For each state, add access nodes and connections
    for state in sdfg.states():
        # Find relevant access nodes
        for view_node in state.data_nodes():
            if view_node.data not in to_add_and_view:
                continue

            parent_name, parent_desc, parent_memlet = to_add_and_view[view_node.data]

            # Collect existing edges
            in_edges = list(state.in_edges(view_node))
            out_edges = list(state.out_edges(view_node))

            # Skip if no edges (isolated node)
            if not in_edges and not out_edges:
                continue

            # Create a new access node for the parent data
            parent_access = state.add_access(parent_name)

            # An empty ordering edge writes nothing: it orders the parent access the read goes through
            if out_edges and in_edges and all(e.data.is_empty() for e in in_edges):
                for e in in_edges:
                    state.add_edge(e.src, e.src_conn, parent_access, None, e.data)
                    state.remove_edge(e)
                in_edges = []

            # Rewire the graph based on access pattern
            if in_edges and out_edges:
                # Both read and write: need two view nodes
                # Create a new view node for the write path
                view_node_write = state.add_access(view_node.data)

                # Rewire: predecessors -> view_write -> parent -> view_read -> successors
                # Move all incoming edges to the write view node
                for e in in_edges:
                    state.add_edge(e.src, e.src_conn, view_node_write, e.dst_conn, e.data)
                    state.remove_edge(e)

                # Connect view_write -> parent
                state.add_edge(view_node_write, "views", parent_access, None, copy.deepcopy(parent_memlet))

                # Connect parent -> view_read (original view_node)
                state.add_edge(parent_access, None, view_node, "views", copy.deepcopy(parent_memlet))

            elif out_edges:
                # Read only: parent -> view -> successors
                state.add_edge(parent_access, None, view_node, "views", copy.deepcopy(parent_memlet))

            else:  # in_edges only
                # Write only: predecessors -> view -> parent
                state.add_edge(view_node, "views", parent_access, None, copy.deepcopy(parent_memlet))

    # Modify connector names on the nested SDFG node to match the parent SDFG
    parent_node.in_connectors = {
        parent_mapping[c] if c in parent_mapping else c: t for c, t in parent_node.in_connectors.items()
    }
    parent_node.out_connectors = {
        parent_mapping[c] if c in parent_mapping else c: t for c, t in parent_node.out_connectors.items()
    }

    # Update edges to use the new parent data names
    for edge in parent_state.all_edges(parent_node):
        if edge.dst is parent_node:
            if edge.dst_conn in parent_mapping:
                edge.dst_conn = parent_mapping[edge.dst_conn]
        elif edge.src is parent_node:
            if edge.src_conn in parent_mapping:
                edge.src_conn = parent_mapping[edge.src_conn]

    # Add remaining symbols to symbol mapping using the symbols defined at the node, which integration did not change.
    # Only the ones the nested SDFG reads: a mapping entry is a read, so mapping a symbol the parent assigns further
    # down would make it free in the parent.
    needed = {str(s) for s in sdfg.free_symbols} | adopted_symbols
    shadowed = scope_names
    for sym_name, sym_type in symbol_types.items():
        # Skips parent symbols shadowed by inner containers, constants, or loop and map scopes
        if sym_name not in needed or sym_name in sdfg.arrays or sym_name in shadowed:
            continue
        # A constant the nested SDFG copied from the parent still names the symbol the adopted descriptor is written in
        if sym_name in sdfg.constants_prop and sym_name not in adopted_symbols:
            continue
        if sym_name not in sdfg.symbols:
            # Add the symbol to the SDFG and the parent node's symbol mapping
            sdfg.add_symbol(sym_name, sym_type)
        # A symbol the mapping already binds carries a meaning of its own -- the parent may have
        # renamed the symbol this one stands for, for instance -- so only the ones with no entry
        # yet are bound to the parent's symbol of the same name.
        if sym_name not in parent_node.symbol_mapping:
            parent_node.symbol_mapping[sym_name] = symbolic.pystr_to_symbolic(sym_name)

    # Containers read only by meta code never receive a ``views`` edge above, so redirect those
    # accesses to the parent container they alias.
    redirect_meta_accesses(sdfg, to_add_and_view)

    # The symbols and containers of this SDFG changed
    symbols.forget(sdfg)


def convert_legacy_nested_sdfgs(sdfg: SDFG, symbols: SymbolResolver | None = None) -> list[tuple[nd.NestedSDFG, str]]:
    """
    Restates the nested SDFGs below ``sdfg`` that were assembled under the earlier semantics so that
    they follow the nested SDFG contract.

    Under the earlier (DaCe 1.x) semantics a connector described the window its edge memlet selects
    out of the parent's container, and the memlets inside were written relative to that window. Under
    the contract (see ``integrate_nested_sdfg``) a connector's descriptor is the parent's container
    itself, and the memlets inside address it the way the parent does. A window that is a plain slice
    is removed by offsetting the memlets inside by its origin (``widen_windowed_connectors``); any
    other window is kept as a view of the parent's container (``integrate_nested_sdfg``).

    The whole tree below ``sdfg`` is processed top-down: widening a connector pushes the parent's
    container down into the nested SDFGs that describe the same container, and a nested SDFG that is
    windowed relative to its own parent is then handled when that parent is reached. A tree that
    already follows the contract is left unchanged.

    External tools that still assemble nested SDFGs under the earlier semantics should call this once
    on the SDFG before inlining or simplifying it -- both take the memlets inside at their word and
    would otherwise lose the window.

    :param sdfg: The SDFG at the root of the tree to convert.
    :param symbols: A resolver for the symbols defined in the tree, shared by the recursion; one is made if not given.
    :return: The ``(nested SDFG node, connector)`` pairs that did not follow the contract.
    :raises ValueError: If a windowed connector is read and written through different windows of its container.
    :note: This function operates in-place.
    """
    if symbols is None:
        symbols = SymbolResolver()
    converted: list[tuple[nd.NestedSDFG, str]] = []
    for state in sdfg.states():
        for node in state.nodes():
            if not isinstance(node, nd.NestedSDFG) or node.sdfg is None:
                continue
            before = windowed_connectors(node.sdfg, symbols)
            widen_windowed_connectors(node.sdfg, symbols)
            integrate_nested_sdfg(node.sdfg, symbols)
            converted.extend((node, connector) for connector in before)
            converted.extend(convert_legacy_nested_sdfgs(node.sdfg, symbols))
    return converted


def redirect_meta_accesses(sdfg: SDFG, integrated: dict[str, tuple[str, data.Data, Memlet]]) -> set[str]:
    """
    Rewrites meta accesses of freshly integrated containers so that they address the parent container.

    Integration expresses the narrowing of a connector as a ``View``, and a view only takes effect
    through the ``views`` edge of an access node. A container that is read solely by meta code -- a
    branch condition, a loop condition, an interstate-edge condition or assignment -- never gets such
    an edge, so code generation has no pointer to emit for it and the generated program does not even
    compile. Those accesses are therefore rewritten to address the parent container directly, with
    the accessed subset composed into the parent's.

    :param sdfg: The nested SDFG being integrated.
    :param integrated: The containers that were integrated, mapping the inner name to the parent
                       name, the parent descriptor and the memlet connecting the two.
    :return: The names of the inner containers whose meta accesses were rewritten.
    :note: This function operates in-place.
    """
    if not integrated:
        return set()

    rewritten: set[str] = set()

    def process(memlet: Memlet) -> Memlet | None:
        entry = integrated.get(memlet.data)
        if entry is None:
            return None
        parent_name, parent_desc, parent_memlet = entry
        window = window_as_counted(parent_memlet, sdfg.arrays[memlet.data], parent_desc)
        try:
            new_memlet = unsqueeze_memlet(memlet, window)
        except (ValueError, NotImplementedError):
            # The access cannot be expressed in the parent's coordinate system; leave it alone so
            # that the resulting SDFG fails loudly rather than silently addressing the wrong data.
            return None
        new_memlet.data = parent_name
        rewritten.add(memlet.data)
        return new_memlet

    replacer = MemletReplacer(sdfg.arrays, process, set(integrated.keys()))

    for edge in sdfg.all_interstate_edges():
        if not edge.data.is_unconditional():
            for stmt in edge.data.condition.code:
                replacer.visit(stmt)
        for name, assignment in list(edge.data.assignments.items()):
            edge.data.assignments[name] = astutils.unparse(replacer.visit(ast.parse(assignment)))

    for region in sdfg.all_control_flow_regions():
        for code in region.get_meta_codeblocks():
            if code.code is None or isinstance(code.code, str):
                continue
            for stmt in code.code:
                replacer.visit(stmt)

    # Views that only existed for the sake of a meta access are now unused
    for name in rewritten:
        if any(node.data == name for state in sdfg.states() for node in state.data_nodes()):
            continue
        try:
            sdfg.remove_data(name, validate=True)
        except ValueError:
            # Still referenced somewhere; keeping it is harmless
            pass

    return rewritten


def remove_symbol_aliases(sdfg: SDFG, symbol_mapping: dict[str, str]) -> dict[str, str]:
    """
    Ensures that symbols introduced into the SDFG through the values of ``symbol_mapping`` will not
    alias unrelated names inside the SDFG. Only names that genuinely clash are renamed:

      * Symbols that are (re)defined inside the SDFG (e.g., map parameters, interstate edge
        assignments, loop variables) and match an introduced symbol.
      * Data container or constant names that match an introduced symbol.
      * Symbols used inside the SDFG that match an introduced symbol but are not keys of the
        mapping. Keys are either identity-mapped (i.e., the same symbol as the parent's) or
        replaced separately by the caller, so they do not alias.
      * Free symbols that match an introduced symbol, but that the nested SDFG node maps to something
        else (e.g., ``{'i': 42}``), unless the caller replaces them.

    :param sdfg: The SDFG to operate on.
    :param symbol_mapping: A dictionary mapping SDFG symbols to symbolic expressions in the parent scope.
    :return: A dictionary mapping original names to their new names, if any renaming was necessary.
    """
    if not symbol_mapping:
        return {}
    # The following symbols will be introduced into the SDFG and are at risk of aliasing internal names.
    target_symbols = {
        str(s) for s in set().union(*(symbolic.free_symbols_and_functions(v) for v in symbol_mapping.values()))
    }
    if not target_symbols:
        return {}

    # Names that are (re)defined inside the SDFG always clash with introduced symbols
    defined_symbols: set[str] = set()
    for state in sdfg.states():
        for node in state.nodes():
            defined_symbols.update(map(str, node.new_symbols(sdfg, state, {}).keys()))
    for edge in sdfg.all_interstate_edges():
        defined_symbols.update(edge.data.assignments.keys())
    for region in sdfg.all_control_flow_regions():
        defined_symbols.update(map(str, region.new_symbols({}).keys()))

    used_symbols = set(map(str, sdfg.used_symbols(all_symbols=True)))
    # Free symbols of this SDFG are resolved through the parent node's symbol mapping, and any of them
    # that the mapping does not list is implicitly identity-mapped (see ``SDFGState.add_nested_sdfg``).
    # Such a symbol therefore *is* the parent's symbol of the same name and must never be renamed away.
    free_symbols = set(map(str, sdfg.free_symbols))

    # A free symbol that the nested SDFG node binds to something else (e.g., ``{'i': 42}``) is not the parent's
    # symbol of the same name, unless the caller is about to replace it
    node_mapping = sdfg.parent_nsdfg_node.symbol_mapping if sdfg.parent_nsdfg_node is not None else {}
    replaced = {str(k) for k, v in symbol_mapping.items() if str(k) != str(v)}

    # A declared symbol the node maps to itself and a constant pins (``specialize``) is the parent's symbol too
    pinned = {sym for sym in sdfg.symbols.keys() & sdfg.constants_prop.keys() if str(node_mapping.get(sym)) == sym}

    clashing: set[str] = set()
    for sym in target_symbols:
        if sym in defined_symbols or sym in sdfg.arrays or (sym in sdfg.constants_prop and sym not in pinned):
            clashing.add(sym)
        elif sym in used_symbols and sym not in symbol_mapping and sym not in free_symbols:
            clashing.add(sym)
        elif sym in free_symbols and sym not in replaced and str(node_mapping.get(sym, sym)) != sym:
            clashing.add(sym)

    if not clashing:
        return {}

    # A rename target must also avoid every name that is spoken for further down the tree: a
    # grandchild's map parameter is as much of a clash as one in this SDFG.
    taken_names = (
        used_symbols
        | defined_symbols
        | target_symbols
        | set(sdfg.arrays.keys())
        | set(sdfg.constants_prop.keys())
        | set(symbol_mapping.keys())
        | names_in_subtree(sdfg)
    )
    repl_dict: dict[str, str] = {}
    for sym in sorted(clashing):
        new_name = utils.find_new_name(sym, taken_names)
        repl_dict[sym] = new_name
        taken_names.add(new_name)

    sdfg.replace_dict(repl_dict)
    symbolic.safe_replace(repl_dict, lambda d: _replace_dict_keys(symbol_mapping, d))
    if sdfg.parent_nsdfg_node is not None:
        symbolic.safe_replace(repl_dict, lambda d: _replace_dict_keys(sdfg.parent_nsdfg_node.symbol_mapping, d))
    return repl_dict


def _replace_dict_keys(target_dict: dict[str, symbolic.SymbolicType], d: dict[str, str]):
    """
    Helper function to replace keys in a dictionary with other keys.

    :param d: The dictionary to replace keys in.
    :return: A new dictionary with keys replaced by the new keys in the input dictionary.
    """
    tmp: dict[str, symbolic.SymbolicType] = copy.copy(target_dict)
    target_dict.clear()
    for key, value in tmp.items():
        new_key = d.get(key, key)  # Replace key if it exists in d, otherwise keep original
        target_dict[str(new_key)] = value
