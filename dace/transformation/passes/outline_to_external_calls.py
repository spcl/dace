# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Turn every top-level loop nest of the root SDFG into an ``ExternalCall`` library node.

Each top-level map nest, loop region and nest-holding conditional block is first wrapped in a
``no_inline`` nested SDFG; each of those becomes an ``ExternalCall`` whose default ``DaceReference`` expansion is the nest itself, so the
program is unchanged until a caller points a node at a compiled library and selects ``ExternCall``. A nest
whose symbol mapping is not the identity stays a nested SDFG: an expansion re-binds symbols by name. With
``library_nodes``, each top-level library node becomes one too, rendered in its region with its own implementation.
"""

import copy
from typing import Any

from dace import SDFG, dtypes
from dace.libraries.standard.nodes import external_call
from dace.properties import Property, make_properties
from dace.sdfg import nodes
from dace.sdfg.graph import SubgraphView
from dace.sdfg.state import ConditionalBlock, LoopRegion, SDFGState
from dace.transformation import helpers
from dace.transformation import pass_pipeline as ppl

__all__ = [
    "OutlineToExternalCalls",
    "identity_mapping",
    "outline_to_external_calls",
    "reference_sdfg",
    "replace_with_external_call",
]


def identity_mapping(nsdfg: nodes.NestedSDFG) -> bool:
    return all(str(value) == name for name, value in nsdfg.symbol_mapping.items())


def reference_sdfg(nsdfg: nodes.NestedSDFG) -> SDFG:
    """A detached copy of the nest with each boundary container renamed to its connector; a container both read
    and written keeps its body on ``_out_`` and gets an ``_in_`` twin descriptor."""
    ref = copy.deepcopy(nsdfg.sdfg)
    # detached, the copy is a root: it keeps the reduction codegen its program opted into
    ref.openmp_array_reductions = nsdfg.sdfg.openmp_array_reductions or nsdfg.sdfg.root_sdfg.openmp_array_reductions
    ref.parent = None
    ref.parent_sdfg = None
    ref.parent_nsdfg_node = None
    ref.reset_cfg_list()
    inputs, outputs = list(nsdfg.in_connectors), list(nsdfg.out_connectors)
    for name in inputs:
        if name not in outputs:
            ref.replace(name, external_call.in_conn(name))
    for name in outputs:
        ref.replace(name, external_call.out_conn(name))
    for name in sorted(n for n in inputs if n in outputs):
        ref.add_datadesc(external_call.in_conn(name), copy.deepcopy(ref.arrays[external_call.out_conn(name)]))
    return ref


def replace_with_external_call(state: SDFGState, nsdfg: nodes.NestedSDFG, name: str) -> external_call.ExternalCall:
    """An ``ExternalCall`` in place of ``nsdfg``, calling ``name`` in DaCe's nested-SDFG argument order."""
    node = external_call.ExternalCall(
        name,
        inputs=[external_call.in_conn(i) for i in nsdfg.in_connectors],
        outputs=[external_call.out_conn(o) for o in nsdfg.out_connectors],
        standalone_sdfg=reference_sdfg(nsdfg),
    )
    state.add_node(node)
    for edge in state.in_edges(nsdfg):
        conn = None if edge.dst_conn is None else external_call.in_conn(edge.dst_conn)
        state.add_edge(edge.src, edge.src_conn, node, conn, copy.deepcopy(edge.data))
    for edge in state.out_edges(nsdfg):
        conn = None if edge.src_conn is None else external_call.out_conn(edge.src_conn)
        state.add_edge(node, conn, edge.dst, edge.dst_conn, copy.deepcopy(edge.data))
    # reserved symbols (__dace_num_threads) are defined by the region's frame code, never passed (SDFG.arglist's rule)
    # the kernel's entry takes what its body uses and what its arguments' shapes name, not all the program's symbols
    shapes = {str(s) for desc in nsdfg.sdfg.arrays.values() if not desc.transient for s in desc.free_symbols}
    # a library node's memlets count whole: its expansion reads the full range, strides included (CPF renders it expanded)
    library = {
        str(s)
        for st in nsdfg.sdfg.states()
        for n in st.nodes()
        if isinstance(n, nodes.LibraryNode)
        for e in st.all_edges(n)
        for s in e.data.used_symbols(all_symbols=True)
    }
    used = {str(s) for s in nsdfg.sdfg.used_symbols(all_symbols=False)} | (
        (shapes | library) & set(nsdfg.sdfg.free_symbols)
    )
    symbols = [s for s in sorted(used) if not s.startswith("__dace")]
    state.remove_node(nsdfg)
    node.symbol = name
    site = external_call.call_site(node, state)
    node.abi_order = external_call.nested_sdfg_order(node, state, symbols, site)
    node.signature = external_call.derive_signature(node, state, site)
    return node


NestRegion = LoopRegion | ConditionalBlock


def loop_defined_symbols(loop: NestRegion) -> set[str]:
    """Symbols DEFINED inside a loop region or conditional block: loop variables plus interstate assignments."""
    syms: set[str] = set()
    for block in [loop, *loop.all_control_flow_blocks()]:
        if isinstance(block, LoopRegion) and block.loop_variable and block.init_statement:
            syms.add(block.loop_variable)
    for edge in loop.all_interstate_edges():
        syms.update(edge.data.assignments.keys())
    return syms


def holds_nest(block: ConditionalBlock) -> bool:
    """Whether a branch of ``block`` holds a map, a loop region or a library node (a guard around scalar work alone is no nest)."""
    if any(isinstance(b, LoopRegion) for b in block.all_control_flow_blocks(recursive=True)):
        return True
    return any(isinstance(n, nodes.MapEntry | nodes.LibraryNode) for n, parent in block.all_nodes_recursive())


def mark_nest(nsdfg: nodes.NestedSDFG, name: str) -> None:
    nsdfg.no_inline = True
    nsdfg.unique_name = name


def outline_nests(sdfg: SDFG, library_nodes: bool = False) -> int:
    """Outline the root SDFG's top-level loop nests (and, with ``library_nodes``, library nodes) into
    ``no_inline`` nested SDFGs in place; returns the number outlined."""
    # Snapshot the top-level nests BEFORE mutating: each outline rewrites the graph in place, so
    # collecting refs up front avoids iterating a mutating container. Top-level nests are disjoint scopes,
    # so sibling node objects stay valid across an extraction as long as map subgraphs are recomputed now.
    loop_refs: list[NestRegion] = []
    map_refs: list[tuple[SDFGState, nodes.MapEntry]] = []
    library_refs: list[tuple[SDFGState, nodes.LibraryNode]] = []
    for block in sdfg.nodes():
        if isinstance(block, LoopRegion) or isinstance(block, ConditionalBlock) and holds_nest(block):
            loop_refs.append(block)
        elif isinstance(block, SDFGState):
            top = block.scope_children()[None]
            map_refs.extend((block, node) for node in top if isinstance(node, nodes.MapEntry))
            if library_nodes:
                library_refs.extend(
                    (block, node)
                    for node in top
                    if isinstance(node, nodes.LibraryNode) and not isinstance(node, external_call.ExternalCall)
                )

    count = 0
    for state, entry in map_refs:
        # Recompute the scope subgraph now: a sibling map extracted earlier in this same state
        # changed the node set, but this MapEntry object is still present and its scope intact.
        subgraph = state.scope_subgraph(entry, include_entry=True, include_exit=True)
        name = f"{sdfg.label}_nest_{count}"
        mark_nest(helpers.nest_state_subgraph(sdfg, state, subgraph, name=name), name)
        count += 1

    for state, libnode in library_refs:
        name = f"{sdfg.label}_nest_{count}"
        mark_nest(helpers.nest_state_subgraph(sdfg, state, SubgraphView(state, [libnode]), name=name), name)
        count += 1

    for loop in loop_refs:
        loop_vars = {
            block.loop_variable
            for block in [loop, *loop.all_control_flow_blocks()]
            if isinstance(block, LoopRegion) and block.loop_variable and block.init_statement
        }
        # nest_sdfg_subgraph needs every nest-defined symbol registered on the parent to type its
        # symbolic outputs; a loop's own iterator is bound by the loop, never declared.
        for symbol in loop_defined_symbols(loop):
            if symbol not in sdfg.symbols and symbol not in loop_vars:
                sdfg.add_symbol(symbol, dtypes.int64)
        inner_state = helpers.nest_sdfg_subgraph(sdfg, SubgraphView(sdfg, [loop]))
        nsdfg = next(n for n in inner_state.nodes() if isinstance(n, nodes.NestedSDFG))
        # A loop variable the nest re-initialises internally needs no INBOUND value. A counter that
        # nothing outside the loop observes is already classified strictly-internal by
        # nest_sdfg_subgraph and never mapped; one that IS observed outside stays mapped, and only
        # its outbound ``sym = __sym_out_sym`` assignment carries the value. Drop the inbound
        # mapping in that case too, or it leaks as a REQUIRED free-symbol argument of the root SDFG.
        for var in loop_vars:
            nsdfg.symbol_mapping.pop(var, None)
        mark_nest(nsdfg, f"{sdfg.label}_nest_{count}")
        count += 1

    return count


@make_properties
class OutlineToExternalCalls(ppl.Pass):
    """Replace each top-level loop nest of the root SDFG with an ``ExternalCall``. See the module docstring."""

    CATEGORY: str = "Optimization Preparation"

    library_nodes = Property(dtype=bool, default=False, desc="Also outline each top-level library node.")

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes | ppl.Modifies.States | ppl.Modifies.Memlets | ppl.Modifies.Symbols

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, _: dict[str, Any]) -> list[external_call.ExternalCall] | None:
        """Outline and replace; returns the new nodes, or ``None`` if there were none."""
        outline_nests(sdfg, self.library_nodes)
        created: list[external_call.ExternalCall] = []
        for state in [block for block in sdfg.nodes() if isinstance(block, SDFGState)]:
            nests = [n for n in state.nodes() if isinstance(n, nodes.NestedSDFG) and n.no_inline]
            created.extend(
                replace_with_external_call(state, nsdfg, nsdfg.unique_name or nsdfg.label)
                for nsdfg in nests
                if identity_mapping(nsdfg)
            )
        return created or None


def outline_to_external_calls(sdfg: SDFG, library_nodes: bool = False) -> list[external_call.ExternalCall]:
    """Replace the root SDFG's top-level loop nests (and, with ``library_nodes``, library nodes) with
    ``ExternalCall`` nodes in place; returns them."""
    outliner = OutlineToExternalCalls()
    outliner.library_nodes = library_nodes
    return outliner.apply_pass(sdfg, {}) or []


__all__ = ["OutlineToExternalCalls", "outline_to_external_calls", "outline_nests", "replace_with_external_call"]
