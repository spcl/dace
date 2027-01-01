# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Turns tables of literals into SDFG constants."""

import ast
from typing import Any

import numpy as np

from dace import data, dtypes, properties, symbolic, utils
from dace.sdfg import SDFG, nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import ConditionalBlock, LoopRegion, SDFGState
from dace.transformation import pass_pipeline as ppl

#: The state that fills a table, and the index and value that each of its tasklets writes.
Fill = tuple[SDFGState, dict[nodes.Tasklet, tuple[tuple[int, ...], int | float | complex]]]


@properties.make_properties
class FoldConstantTables(ppl.Pass):
    """Turns each table of literals, such as ``imelt[0:5] = 2, 3, 4, 3, -99``, into an SDFG constant.

    * A table is a transient array of constant shape with boolean, integer, ``float32`` or ``float64`` elements. Its
      lifetime is not ``External``, because the caller owns such memory.
    * Python tasklets without inputs assign one literal to each element, in one state outside every loop and branch.
    * No other code writes the table or can take it as a mutable pointer. Such code is a library node, a tasklet in
      another language, a reference or a view outside every map.

    A read before the fill has an undefined value, so the constant is correct there too. The pass skips nested SDFGs.
    The constant is called ``const_<table>``. The generated code declares it at file scope, where a name like ``exp``
    would clash with the C library.
    """

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Descriptors | ppl.Modifies.Nodes | ppl.Modifies.Memlets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return modified & ppl.Modifies.Nodes

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> dict[str, str] | None:
        """
        :return: The name of the constant for each folded table, or None if the pass folded none.
        """
        folded: dict[str, str] = {}
        for name, (state, writes) in literal_fills(sdfg).items():
            desc = sdfg.arrays[name]
            values = np.zeros(tuple(int(extent) for extent in desc.shape), dtype=desc.dtype.as_numpy_dtype())
            for index, value in writes.values():
                # Convert like C++: -1 wraps around in an unsigned integer
                values[index] = np.asarray(value).astype(values.dtype)
            for tasklet in writes:
                targets = [edge.dst for edge in state.out_edges(tasklet)]
                state.remove_node(tasklet)
                state.remove_nodes_from([target for target in targets if state.degree(target) == 0])
            taken = sdfg.arrays.keys() | sdfg.symbols.keys() | sdfg.constants_prop.keys()
            constant = utils.find_new_name(f"const_{name}", taken)
            sdfg.replace_dict({name: constant})
            # Generated code looks for persistent data in the state struct, which holds no constants
            desc.lifetime = dtypes.AllocationLifetime.Scope
            sdfg.add_constant(constant, values, desc)
            folded[name] = constant
        return folded or None


def literal_fills(sdfg: SDFG) -> dict[str, Fill]:
    """Finds the tables that the pass can fold and the tasklets that fill them."""
    fills: dict[str, Fill] = {}
    refused: set[str] = set()
    for state in sdfg.states():
        for node in state.data_nodes():
            desc = sdfg.arrays[node.data]
            if not is_table(desc):
                continue
            for edge in state.in_edges(node):
                if edge.data.is_empty():
                    continue
                write = literal_write(state, edge)
                owner, writes = fills.setdefault(node.data, (state, {}))
                if write is None or owner is not state or in_a_loop_or_branch(state):
                    refused.add(node.data)
                else:
                    writes[edge.src] = write
    return {
        name: (state, writes)
        for name, (state, writes) in fills.items()
        if name not in refused
        and sorted(index for index, _ in writes.values())
        == list(np.ndindex(*(int(extent) for extent in sdfg.arrays[name].shape)))
        and not may_be_written_through_a_pointer(sdfg, name)
    }


def is_table(desc: data.Data) -> bool:
    """Checks whether a ``constexpr`` array can replace the container."""
    return (
        type(desc) is data.Array
        and desc.transient
        and desc.lifetime != dtypes.AllocationLifetime.External
        # These types have constexpr constructors on the host and on the GPU
        and type(desc.dtype) is dtypes.typeclass
        and (desc.dtype in (dtypes.float32, dtypes.float64) or desc.dtype.as_numpy_dtype().kind in "biu")
        and not any(symbolic.issymbolic(extent) for extent in (*desc.shape, *desc.strides, desc.total_size))
    )


def literal_write(state: SDFGState, edge: MultiConnectorEdge) -> tuple[tuple[int, ...], int | float | complex] | None:
    """The index and the value if ``edge`` writes a literal to one element, else None."""
    tasklet = edge.src
    if (
        not isinstance(tasklet, nodes.Tasklet)
        or state.in_degree(tasklet)
        or state.out_degree(tasklet) != 1
        or edge.data.wcr is not None
    ):
        return None
    # None for a tasklet that is not a single Python assignment
    assignment = tasklet.as_assignment()
    if assignment is None or assignment[0] != edge.src_conn:
        return None
    try:
        value = ast.literal_eval(assignment[1])
    except ValueError:
        return None
    desc = state.sdfg.arrays[edge.dst.data]
    subset = edge.data.get_dst_subset(edge, state).offset_new(desc.offset, False)
    index = subset.min_element()
    if (
        not isinstance(value, (int, float, complex))
        or subset.num_elements() != 1
        or any(symbolic.issymbolic(i) for i in index)
    ):
        return None
    return tuple(int(i) for i in index), value


def in_a_loop_or_branch(block: SDFGState) -> bool:
    """Checks whether a loop or a branch in the same SDFG contains ``block``."""
    region = block.parent_graph
    while region is not block.sdfg:
        if isinstance(region, (LoopRegion, ConditionalBlock)):
            return True
        region = region.parent_graph
    return False


def may_be_written_through_a_pointer(sdfg: SDFG, name: str) -> bool:
    """Checks whether other code can take ``name`` as a mutable pointer. A ``constexpr`` array does not allow that."""
    for state in sdfg.states():
        for node in state.data_nodes():
            if node.data != name:
                continue
            for edge in state.out_edges(node):
                if edge.data.is_empty():
                    continue
                for leaf in state.memlet_tree(edge):
                    reader, connector = leaf.dst, leaf.dst_conn
                    if connector == "set" or isinstance(reader, nodes.LibraryNode):
                        return True
                    if isinstance(reader, nodes.Tasklet) and reader.language != dtypes.Language.Python:
                        return True
                    if isinstance(reader, nodes.NestedSDFG) and may_be_written_through_a_pointer(
                        reader.sdfg, connector
                    ):
                        return True
                    if isinstance(reader, nodes.AccessNode) and isinstance(reader.desc(sdfg), data.View):
                        # A view outside every map is a pointer to host memory. A kernel could receive it
                        if state.entry_node(reader) is None or may_be_written_through_a_pointer(sdfg, reader.data):
                            return True
    return False
