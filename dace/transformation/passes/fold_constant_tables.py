# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Fold literal-filled tables into SDFG constants."""

import ast
from typing import Any

import numpy as np

from dace import data, dtypes, properties, symbolic, utils
from dace.frontend.python import astutils
from dace.sdfg import SDFG, nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import ConditionalBlock, LoopRegion, SDFGState
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation

#: Per table: the state that fills it, and the fill tasklets with the index and value each writes.
Fill = tuple[SDFGState, dict[nodes.Tasklet, tuple[tuple[int, ...], int | float | complex]]]


@properties.make_properties
@transformation.explicit_cf_compatible
class FoldConstantTables(ppl.Pass):
    """Turns each table filled once with literals (``imelt[0:5] = 2, 3, 4, 3, -99``) into an SDFG constant.

    A table is a transient array of constant shape with boolean, integer, float32 or float64 elements whose every element
    is written exactly once, by a Python tasklet without inputs that assigns a literal, in one state outside every loop
    and branch, and that nothing else writes. A read that the fill does not precede reads uninitialized memory, so the constant holds there too.

    A table that code may take as a mutable pointer (a library node, a non-Python tasklet, a reference) stays, and so
    does one of External lifetime, whose memory the caller owns. Only the tables of the given SDFG are folded, not
    those of nested SDFGs.

    The constant is named ``const_<table>``: constants are declared at file scope, where a table named ``exp`` or
    ``index`` would collide with the C library.
    """

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Descriptors | ppl.Modifies.Nodes | ppl.Modifies.Memlets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return modified & ppl.Modifies.Nodes

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> dict[str, str] | None:
        """
        :return: the name of each folded table with the name of its constant, or None if there is none.
        """
        folded: dict[str, str] = {}
        for name, (state, writes) in literal_fills(sdfg).items():
            desc = sdfg.arrays[name]
            values = np.zeros(tuple(int(extent) for extent in desc.shape), dtype=desc.dtype.as_numpy_dtype())
            for index, value in writes.values():
                # Converts as the assignment in the tasklet does: -1 stored in an unsigned integer wraps around
                values[index] = np.asarray(value).astype(values.dtype)
            for tasklet in writes:
                targets = [edge.dst for edge in state.out_edges(tasklet)]
                state.remove_node(tasklet)
                state.remove_nodes_from([target for target in targets if state.degree(target) == 0])
            taken = sdfg.arrays.keys() | sdfg.symbols.keys() | sdfg.constants_prop.keys()
            constant = utils.find_new_name(f"const_{name}", taken)
            sdfg.replace_dict({name: constant})
            # A constant is allocated nowhere: a persistent lifetime would look for its pointer in the state struct
            desc.lifetime = dtypes.AllocationLifetime.Scope
            sdfg.add_constant(constant, values, desc)
            folded[name] = constant
        return folded or None


def literal_fills(sdfg: SDFG) -> dict[str, Fill]:
    """The tables of ``sdfg`` that ``FoldConstantTables`` folds."""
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
    """A transient array of this SDFG's own that a ``constexpr`` array can stand for."""
    return (
        type(desc) is data.Array
        and desc.transient
        and desc.lifetime != dtypes.AllocationLifetime.External
        # The types with constexpr constructors on the host and on the GPU
        and type(desc.dtype) is dtypes.typeclass
        and (desc.dtype in (dtypes.float32, dtypes.float64) or desc.dtype.as_numpy_dtype().kind in "biu")
        and not any(symbolic.issymbolic(extent) for extent in (*desc.shape, *desc.strides, desc.total_size))
    )


def literal_write(state: SDFGState, edge: MultiConnectorEdge) -> tuple[tuple[int, ...], int | float | complex] | None:
    """``(index, value)`` when ``edge`` stores a literal into one element, from a Python tasklet without inputs."""
    tasklet = edge.src
    if (
        not isinstance(tasklet, nodes.Tasklet)
        or tasklet.language != dtypes.Language.Python
        or state.in_degree(tasklet)
        or state.out_degree(tasklet) != 1
        or edge.data.wcr is not None
        or len(tasklet.code.code) != 1
    ):
        return None
    statement = tasklet.code.code[0]
    if not isinstance(statement, ast.Assign) or astutils.rname(statement.targets[0]) != edge.src_conn:
        return None
    try:
        value = ast.literal_eval(statement.value)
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
    """A loop or a branch of the block's own SDFG encloses it."""
    region = block.parent_graph
    while region is not block.sdfg:
        if isinstance(region, (LoopRegion, ConditionalBlock)):
            return True
        region = region.parent_graph
    return False


def may_be_written_through_a_pointer(sdfg: SDFG, name: str) -> bool:
    """Whether code that reads ``name`` may also write it: a ``constexpr`` array is no mutable pointer."""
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
                    if (
                        isinstance(reader, nodes.AccessNode)
                        and isinstance(reader.desc(sdfg), data.View)
                        and may_be_written_through_a_pointer(sdfg, reader.data)
                    ):
                        return True
    return False
