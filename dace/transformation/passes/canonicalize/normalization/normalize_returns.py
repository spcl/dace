# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A return slot that only copies a non-transient argument whole returns that argument, with no container of its own."""

from typing import Any

from dace import SDFG, SDFGState, data, subsets, symbolic
from dace.ordered import OrderedSet
from dace.sdfg import nodes
from dace.sdfg.state import AbstractControlFlowRegion
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.canonicalize.value_forwarding import reachable_nodes, writers
from dace.transformation.passes.unique_names import rename_connector


def is_return_slot(name: str) -> bool:
    return name == "__return" or name.startswith("__return_")


def same_array(a: data.Data, b: data.Data) -> bool:
    return (
        type(a) is data.Array
        and type(b) is data.Array
        and a.dtype == b.dtype
        and a.storage == b.storage
        and len(a.shape) == len(b.shape)
        and all(symbolic.equal(x, y) is True for x, y in zip(a.shape, b.shape, strict=True))
    )


def written_after(sdfg: SDFG, state: SDFGState, source: nodes.AccessNode) -> bool:
    """Whether ``source.data`` may be written after ``source`` is read, in ``state`` or in a block after it."""
    if state.parent_graph is not sdfg:
        return True
    before = reachable_nodes(state, source, forward=False)
    if any(node is not source and node not in before for node in writers(state, source.data)):
        return True
    for block in sdfg.bfs_nodes(state):
        if block is state:
            continue
        states = block.states() if isinstance(block, AbstractControlFlowRegion) else [block]
        if any(writers(later, source.data) for later in states):
            return True
    return False


def returned_argument(sdfg: SDFG, state: SDFGState, node: nodes.AccessNode) -> nodes.AccessNode | None:
    """The argument ``node``, the only access of a return slot, copies whole and unchanged since, if it does."""
    if state.out_degree(node) != 0 or state.in_degree(node) != 1:
        return None
    copy = state.in_edges(node)[0]
    source = copy.src
    if not isinstance(source, nodes.AccessNode) or is_return_slot(source.data) or copy.data.wcr is not None:
        return None
    argument = sdfg.arrays[source.data]
    if argument.transient or not same_array(argument, node.desc(sdfg)):
        return None
    if copy.data.get_src_subset(copy, state) != subsets.Range.from_array(argument):
        return None
    if copy.data.get_dst_subset(copy, state) != subsets.Range.from_array(node.desc(sdfg)):
        return None
    return None if written_after(sdfg, state, source) else source


def rename_nested_returns(sdfg: SDFG) -> int:
    """Give every nested SDFG's return slot an ordinary name: it is only an out-connector there."""
    renamed = 0
    nested_sdfgs = [(node, state) for node, state in sdfg.all_nodes_recursive() if isinstance(node, nodes.NestedSDFG)]
    for node, state in nested_sdfgs:
        for old in [name for name in node.sdfg.arrays if is_return_slot(name)]:
            new = node.sdfg.find_new_name_avoiding_connectors("returned")
            node.sdfg.replace_dict({old: new})
            rename_connector(state, node, old, new)
            renamed += 1
    return renamed


class NormalizeReturnedArguments(ppl.Pass):
    """``return b`` of a non-transient argument ``b`` hands back ``b`` itself.

    The frontend spells it as a whole copy ``b -> __return``; the native entry point returns nothing, so that copy is
    pure waste. The slot loses its container and the copy, and ``SDFG.returned_arguments`` records the argument the
    Python call path hands back. A returned expression keeps its container. A nested SDFG's slot is renamed.
    """

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return (
            ppl.Modifies.AccessNodes
            | ppl.Modifies.Memlets
            | ppl.Modifies.Descriptors
            | ppl.Modifies.NestedSDFGs
            | ppl.Modifies.InterstateEdges
        )

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """:returns: The number of return slots renamed or now naming an argument, or ``None`` if none is."""
        count = rename_nested_returns(sdfg)
        # Only the outermost SDFG returns through its entry point
        slots = [name for name, desc in sdfg.arrays.items() if is_return_slot(name) and type(desc) is data.Array]
        if sdfg.parent is not None or not slots:
            return count or None
        accesses: dict[str, list[tuple[SDFGState, nodes.AccessNode]]] = {name: [] for name in slots}
        for state in sdfg.states():
            for node in state.data_nodes():
                if node.data in accesses:
                    accesses[node.data].append((state, node))
        named_by_control_flow: OrderedSet[str] = OrderedSet()
        for region in sdfg.all_control_flow_regions():
            named_by_control_flow.update(region.used_symbols(all_symbols=True, with_contents=False))
            for edge in region.edges():
                named_by_control_flow.update(edge.data.free_symbols)
        for slot in slots:
            if len(accesses[slot]) != 1 or slot in named_by_control_flow:
                continue
            state, node = accesses[slot][0]
            source = returned_argument(sdfg, state, node)
            if source is None:
                continue
            state.remove_node(node)
            if state.degree(source) == 0:
                state.remove_node(source)
            sdfg.remove_data(slot, validate=False)
            sdfg.returned_arguments[slot] = source.data
            count += 1
        return count or None
