# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Give the array reads in a nested SDFG's symbol mapping an edge, before code generation.

``s = offs[lv] + j`` in a symbol mapping reads ``offs``, and no edge shows it. The code generators print the mapping
where they call the nested SDFG, under the container's plain name: a persistent array can have another name there, and a
kernel is not handed an array no edge brings in. This pass turns the read into what every generator knows, an input of
the nested SDFG and an interstate assignment on its first edge. The element is read when the nested SDFG runs, so it
stays behind the writes the nested SDFG is ordered after.
"""

import copy
from typing import Any

import sympy

from dace import SDFG, InterstateEdge, Memlet, data, dtypes, properties, symbolic
from dace.sdfg import nodes
from dace.sdfg.graph import SubgraphView
from dace.sdfg.propagation import connector_offset_shift
from dace.sdfg.replace import replace_properties_dict
from dace.sdfg.state import SDFGState, is_written
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.helpers import nest_state_subgraph
from dace.utils import find_new_name


def reads_an_element(value: Any) -> bool:
    """Whether a mapped ``value`` reads an array element. Most name symbols only, and a text without a bracket is not
    parsed for that."""
    return (not isinstance(value, str) or "[" in value) and bool(symbolic.arrays(value))


def sizes_of(sdfg: SDFG, name: str) -> set[str]:
    """The symbols in the descriptor of ``name``."""
    return {str(sym) for sym in sdfg.arrays[name].free_symbols}


def retype(sdfg: SDFG, name: str, dtype: dtypes.typeclass) -> None:
    """Give the symbol ``name`` of ``sdfg``, and every symbol mapped straight from it further in, ``dtype``."""
    nest = sdfg.parent_nsdfg_node
    mapped = None if nest is None else nest.symbol_mapping.get(name)
    # Removing a symbol also removes its mapping
    sdfg.remove_symbol(name)
    sdfg.add_symbol(name, dtype)
    if mapped is not None:
        nest.symbol_mapping[name] = mapped
    for state in sdfg.states():
        for node in state.nodes():
            if isinstance(node, nodes.NestedSDFG):
                for inner in [inner for inner, value in node.symbol_mapping.items() if str(value) == name]:
                    retype(node.sdfg, inner, dtype)


def last_store(state: SDFGState, node: nodes.NestedSDFG, name: str) -> nodes.AccessNode | None:
    """The access node of ``name`` that holds what ``state`` stored there last ahead of ``node``."""
    ahead = [
        access
        for access in state.data_nodes()
        if access.data == name and any(not edge.data.is_empty() for edge in state.in_edges(access))
    ]
    # A scope is entered through its entry: what is ahead of that is ahead of the node
    goals = [node]
    while (entry := state.entry_node(goals[-1])) is not None:
        goals.append(entry)
    ahead = [access for access in ahead if any(goal in set(state.bfs_nodes(access)) for goal in goals)]
    for access in ahead:
        if not any(other is not access and other in set(state.bfs_nodes(access)) for other in ahead):
            return access
    return None


@properties.make_properties
@transformation.explicit_cf_compatible
class LowerSymbolMappingReads(ppl.Pass):
    """Replace every array element read in a symbol mapping by an input of the nested SDFG (module docstring)."""

    CATEGORY: str = "Lowering"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """:returns: the number of mapped symbols lowered, or ``None`` if there was none."""
        nests = [
            (node, state)
            for node, state in sdfg.all_nodes_recursive()
            if isinstance(node, nodes.NestedSDFG) and isinstance(state, SDFGState)
        ]
        return sum(self.lower(state, node) for node, state in nests) or None

    def reads(self, value: Any, sdfg: SDFG) -> bool:
        """Whether a ``value`` mapped in ``sdfg`` reads data this pass gives an edge."""
        return reads_an_element(value)

    def lower(self, state: SDFGState, node: nodes.NestedSDFG) -> int:
        mapped = [name for name, value in node.symbol_mapping.items() if self.reads(value, state.sdfg)]
        if not mapped:
            return 0
        inner = node.sdfg
        if any(sym in mapped for conn in {*node.in_connectors, *node.out_connectors} for sym in sizes_of(inner, conn)):
            # The size of an argument is part of the call: the value has to exist ahead of it, one level up
            around = nest_state_subgraph(state.sdfg, state, SubgraphView(state, [node]), f"{node.label}_sized")
            for name in mapped:
                known = find_new_name(name, around.sdfg.arrays.keys() | around.sdfg.symbols.keys())
                around.sdfg.add_symbol(known, inner.symbols[name])
                around.symbol_mapping[known] = node.symbol_mapping[name]
                node.symbol_mapping[name] = symbolic.pystr_to_symbolic(known)
            return self.lower(state, around)
        assignments: dict[str, str] = {}
        for name in mapped:
            value = symbolic.pystr_to_symbolic(node.symbol_mapping.pop(name))
            # The frontend types a mapped scalar as an integer: assigning it would truncate
            desc = state.sdfg.arrays.get(str(value))
            if isinstance(desc, data.Scalar):
                retype(inner, name, desc.dtype)
            assignments[name] = symbolic.symstr(self.inside(state, node, value))
        # A loop may lead back to the first block: its edges stay there, the values are read once
        first = inner.start_block
        entered = inner.add_state("read_mapped_values", is_start_block=True)
        inner.add_edge(entered, first, InterstateEdge(assignments=assignments))
        return len(mapped)

    def inside(self, state: SDFGState, node: nodes.NestedSDFG, value: sympy.Basic) -> sympy.Basic:
        """``value`` in names of the nested SDFG."""
        if isinstance(value, symbolic.Subscript):
            array, *indices = value.args
            conn = self.array_inside(state, node, str(array))
            return symbolic.Subscript(symbolic.symbol(conn), *(self.inside(state, node, index) for index in indices))
        if isinstance(value, sympy.Symbol):
            if str(value) in state.sdfg.arrays:
                return symbolic.symbol(self.array_inside(state, node, str(value)))
            return self.symbol_inside(state, node, value)
        if not value.args:
            return value
        return value.func(*(self.inside(state, node, arg) for arg in value.args))

    def array_inside(self, state: SDFGState, node: nodes.NestedSDFG, name: str) -> str:
        """The connector of ``node`` that hands in all of the caller's array ``name``, new if there is none."""
        desc = state.sdfg.arrays[name]
        whole = Memlet.from_array(name, desc)

        def as_outside(conn: str) -> bool:
            # The indices are the caller's, so the connector must count from the same origin
            shift = connector_offset_shift(node.sdfg.arrays[conn], desc, node.symbol_mapping)
            return shift is not None and not any(shift)

        for edge in state.in_edges(node):
            if edge.data.data == name and edge.data.subset == whole.subset and as_outside(edge.dst_conn):
                return edge.dst_conn
        written = [
            edge
            for edge in state.out_edges(node)
            if edge.data.data == name and edge.data.subset == whole.subset and as_outside(edge.src_conn)
        ]
        if written:
            conn = written[0].src_conn
        else:
            described = desc.as_array() if isinstance(desc, data.View) else copy.deepcopy(desc)
            described.transient = False
            described.lifetime = dtypes.AllocationLifetime.Automatic
            renamed = {
                str(sym): str(self.symbol_inside(state, node, sym)) for sym in sorted(desc.free_symbols, key=str)
            }
            replace_properties_dict(described, {old: new for old, new in renamed.items() if old != new})
            conn = node.sdfg.add_datadesc(name, described, find_new_name=True)
        self.connect(state, node, conn, whole)
        return conn

    def symbol_inside(self, state: SDFGState, node: nodes.NestedSDFG, sym: sympy.Symbol) -> sympy.Symbol:
        """The symbol of the nested SDFG with the value of the caller's ``sym``, mapped if none is."""
        outer = str(sym)
        inside = next((name for name, value in node.symbol_mapping.items() if str(value) == outer), None)
        if inside is None:
            inner = node.sdfg
            inside = find_new_name(outer, inner.arrays.keys() | inner.symbols.keys() | node.symbol_mapping.keys())
            inner.add_symbol(inside, state.symbols_defined_at(node)[outer])
            node.symbol_mapping[inside] = symbolic.pystr_to_symbolic(outer)
        return symbolic.symbol(inside, node.sdfg.symbols[inside])

    def connect(self, state: SDFGState, node: nodes.NestedSDFG, conn: str, memlet: Memlet) -> None:
        """Bring ``memlet`` into the input ``conn`` through the scopes around ``node``."""
        node.add_in_connector(conn)
        source = last_store(state, node, memlet.data) or state.add_read(memlet.data)
        entries: list[nodes.Node] = []
        scope = state.entry_node(node)
        while scope is not state.entry_node(source):
            entries.insert(0, scope)
            scope = state.entry_node(scope)
        state.add_memlet_path(source, *entries, node, dst_conn=conn, memlet=memlet)


@properties.make_properties
@transformation.explicit_cf_compatible
class LowerSymbolMappingScalarReads(LowerSymbolMappingReads):
    """Give every Scalar that a symbol mapping names and its SDFG writes an edge, for simplification.

    The frontend maps a scalar that a condition inside a map body tests, with no connector or memlet, so state fusion
    ordered nothing after that read and scalar fission renamed the writes away from it. A Scalar nothing writes has no
    order to keep and stays mapped, where a guard on it is seen to be the same for the whole map.
    """

    CATEGORY: str = "Simplification"

    def reads(self, value: Any, sdfg: SDFG) -> bool:
        scalars = {
            str(s)
            for s in symbolic.pystr_to_symbolic(value).free_symbols
            if isinstance(sdfg.arrays.get(str(s)), data.Scalar)
        }
        return bool(scalars) and any(
            node.data in scalars and is_written(state, node) for state in sdfg.states() for node in state.data_nodes()
        )

    def lower(self, state: SDFGState, node: nodes.NestedSDFG) -> int:
        lowered = super().lower(state, node)
        for name, value in list(node.symbol_mapping.items()):
            desc = state.sdfg.arrays.get(str(value))
            if isinstance(desc, data.Scalar) and node.sdfg.symbols[name] != desc.dtype:
                retype(node.sdfg, name, desc.dtype)
                lowered += 1
        return lowered
