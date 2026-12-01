# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Drop the writes into the rows of a transient that nothing reads.

``sink = np.zeros((n + 1, b)); sink[0:n] = c; pos = np.where(ok, x, n); sink[pos[i]] += v[i]; c[:] = sink[0:n]`` sends
every update it does not want into a dump row ``n``. Nothing reads row ``n``: its fill and every update that lands
there are dead. They are not harmless either: the dump row is one more row each scatter thread may write, so a
range-private copy spans from the thread's own rows to row ``n``, and no write of the scatter is confined to the
rows of its own iteration.

The rows a transient's readers observe are the first axis of every subset read out of its access nodes; a write-
conflict-resolved store reads only the element it updates, which no one else sees through it. Where every read
names one first-axis range ``[lo, hi]`` of fewer rows than the array has:

* a write whose rows all lie outside ``[lo, hi]`` (the dump row's fill) is removed;
* a nested SDFG's state that only stores into the array at one row ``r`` read at run time is guarded by
  ``lo <= r <= hi``: the select ``where(ok, x, n)`` becomes the guard ``if ok`` on the store.

Anything else -- a read in control flow, through a View or at an index a scope rebinds, reads of different rows, a
nested SDFG reading what it writes -- keeps every write.
"""

from typing import Any

from dace import SDFG, data, properties, subsets, symbolic
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, SDFGState
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.dead_fill_elimination import Reads, control_reads

#: First-axis rows ``(lo, hi)``, inclusive.
Rows = tuple[Any, Any]


def observed_rows(sdfg: SDFG, name: str, bound: set[str]) -> Rows | None:
    """The one first-axis range every read of ``name`` in ``sdfg`` names, when there is one; else ``None``."""
    if any(name in control_reads(region) for region in sdfg.all_control_flow_regions()):
        return None
    rows: Rows | None = None
    for state in sdfg.states():
        for node in state.data_nodes():
            desc = node.desc(sdfg)
            if isinstance(desc, data.View) and any(e.data.data == name for e in state.all_edges(node)):
                return None
            if node.data != name:
                continue
            for edge in state.out_edges(node):
                if edge.data.is_empty():
                    continue
                subset = edge.data.get_src_subset(edge, state)
                if not isinstance(subset, subsets.Range) or subset.free_symbols & bound:
                    return None
                begin, end, _ = subset[0]
                if rows is None:
                    rows = (begin, end)
                # Row bounds are values, not lengths: a first row of 0 assumed positive makes the solver raise
                elif not (
                    symbolic.equal(rows[0], begin, is_length=False) is True
                    and symbolic.equal(rows[1], end, is_length=False) is True
                ):
                    return None
    return rows


def positive(expr: Any) -> bool:
    """Whether ``expr`` simplifies to a positive constant."""
    value = symbolic.simplify(expr)
    return not symbolic.issymbolic(value) and value > 0


def outside(begin: Any, end: Any, rows: Rows) -> bool:
    """Whether ``[begin, end]`` provably misses ``rows``: a positive constant gap on either side."""
    return positive(begin - rows[1]) or positive(rows[0] - end)


def single_row_store_state(state: SDFGState, name: str) -> Any | None:
    """The row ``r`` at which ``state`` stores into ``name``, when that is all it writes; else ``None``."""
    row = None
    for node in state.data_nodes():
        written = [e for e in state.in_edges(node) if not e.data.is_empty()]
        if not written:
            continue
        if node.data != name or state.out_degree(node) > 0:
            return None
        for edge in written:
            subset = edge.data.get_dst_subset(edge, state)
            if not isinstance(subset, subsets.Range) or subset[0][0] != subset[0][1]:
                return None
            if row is not None and symbolic.equal(row, subset[0][0]) is not True:
                return None
            row = subset[0][0]
    return row


def guard(state: SDFGState, condition: str) -> None:
    """Run ``state`` only where ``condition`` holds: move it into the one branch of a new conditional block."""
    parent = state.parent_graph
    block = ConditionalBlock(f"{state.label}_rows", sdfg=state.sdfg, parent=parent)
    branch = ControlFlowRegion(f"{state.label}_rows_branch", sdfg=state.sdfg, parent=block)
    incoming, outgoing = parent.in_edges(state), parent.out_edges(state)
    start = parent.start_block is state
    parent.add_node(block, ensure_unique_name=True, is_start_block=start)
    for edge in incoming:
        parent.add_edge(edge.src, block, edge.data)
    for edge in outgoing:
        parent.add_edge(block, edge.dst, edge.data)
    parent.remove_node(state)
    state.parent_graph = branch
    branch.add_node(state, is_start_block=True)
    block.add_branch(CodeBlock(condition), branch)


def guarded(state: SDFGState, condition: str) -> bool:
    """Whether ``state`` already runs under ``condition`` alone."""
    branch = state.parent_graph
    block = branch.parent_graph if isinstance(branch, ControlFlowRegion) else None
    return (
        isinstance(block, ConditionalBlock)
        and len(block.branches) == 1
        and block.branches[0][1] is branch
        and block.branches[0][0] is not None
        and block.branches[0][0].as_string == CodeBlock(condition).as_string
    )


def spelled_alike(nested: nodes.NestedSDFG, rows: Rows) -> bool:
    """Whether ``rows`` mean the same inside ``nested``: each of their symbols is mapped to itself."""
    names = {str(s) for bound in rows for s in symbolic.pystr_to_symbolic(str(bound)).free_symbols}
    return all(str(nested.symbol_mapping.get(name)) == name for name in names)


def guard_nested_stores(state: SDFGState, nested: nodes.NestedSDFG, inner: str, rows: Rows) -> int:
    """Guard every state of ``nested`` that only stores into ``inner`` at one row by ``rows``; how many it guarded."""
    if nested.sdfg is None or not spelled_alike(nested, rows):
        return 0
    if any(e.dst_conn == inner for e in state.in_edges(nested)):
        return 0
    body = nested.sdfg
    stores = []
    for inner_state in body.states():
        for node in inner_state.data_nodes():
            if node.data != inner:
                continue
            if inner_state.out_degree(node) > 0:
                return 0  # the nested SDFG reads what it writes
            if inner_state.in_degree(node) > 0:
                row = single_row_store_state(inner_state, inner)
                if row is None:
                    return 0
                stores.append((inner_state, row))
    count = 0
    for inner_state, row in stores:
        condition = f"(({rows[0]}) <= ({row})) and (({row}) <= ({rows[1]}))"
        if not guarded(inner_state, condition):
            guard(inner_state, condition)
            count += 1
    return count


def remove_write(state: SDFGState, edge: Any) -> None:
    """Remove the write ``edge`` ends, and the tasklet and map that only produced it."""
    source = state.memlet_path(edge)[0].src
    state.remove_memlet_path(edge, remove_orphans=True)
    if not isinstance(source, nodes.Tasklet) or any(not e.data.is_empty() for e in state.out_edges(source)):
        return
    scope = state.entry_node(source)
    scope_exit = state.exit_node(scope) if scope is not None else None
    for incoming in state.in_edges(source):
        if incoming.data.is_empty():
            state.remove_edge(incoming)
        else:
            state.remove_memlet_path(incoming, remove_orphans=True)
    state.remove_node(source)  # with the empty edge that kept the scope connected
    # A map left with nothing in it goes too
    if scope is not None and all(e.dst is scope_exit for e in state.out_edges(scope)):
        if all(e.src is scope for e in state.in_edges(scope_exit)):
            state.remove_nodes_from([scope, scope_exit])
    state.remove_nodes_from([n for n in state.data_nodes() if state.degree(n) == 0])


@properties.make_properties
class DropUnobservedRowWrites(ppl.Pass):
    """Remove or guard the writes into rows of a transient that no read observes (module docstring)."""

    CATEGORY: str = "Simplification"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes | ppl.Modifies.Edges | ppl.Modifies.CFG

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & (ppl.Modifies.Nodes | ppl.Modifies.Edges))

    def depends_on(self):
        return set()

    def apply_pass(self, sdfg: SDFG, _pipeline_results: dict[str, Any]) -> int | None:
        """Drop or guard the unobserved row writes of ``sdfg`` and its nested SDFGs.

        :returns: how many writes were removed or guarded, or ``None`` if none were.
        """
        changed = 0
        for sd in sdfg.all_sdfgs_recursive():
            reads = Reads(sd)
            reads.gather()
            for name, desc in list(sd.arrays.items()):
                if type(desc) is not data.Array or not desc.transient or not desc.shape:
                    continue
                rows = observed_rows(sd, name, reads.bound)
                # Some row must go unobserved: past the last read row or before the first
                if rows is None or not (positive(desc.shape[0] - 1 - rows[1]) or positive(rows[0])):
                    continue
                for state in list(sd.states()):
                    for node in [n for n in state.data_nodes() if n.data == name]:
                        for edge in list(state.in_edges(node)):
                            if edge.data.is_empty():
                                continue
                            if isinstance(edge.src, nodes.NestedSDFG) or (
                                isinstance(edge.src, nodes.MapExit)
                                and isinstance(state.memlet_path(edge)[0].src, nodes.NestedSDFG)
                            ):
                                source = state.memlet_path(edge)[0]
                                changed += guard_nested_stores(state, source.src, source.src_conn, rows)
                                continue
                            subset = edge.data.get_dst_subset(edge, state)
                            if edge.data.dynamic or not isinstance(subset, subsets.Range):
                                continue
                            if outside(subset[0][0], subset[0][1], rows):
                                remove_write(state, edge)
                                changed += 1
        return changed or None
