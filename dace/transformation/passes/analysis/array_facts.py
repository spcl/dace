# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Array facts: what an index array holds where a loop reads it, and the write-uniqueness proofs they admit.

A fact is a property of an array's contents at one program point:

* ``DISTINCT``, group ``ALL``: the entries other than ``sentinel`` are pairwise distinct, each within ``[lo, hi]``
  (a permutation, the output of a counting-sort scatter); group ``ROW``: the entries of each row along the last axis
  are pairwise distinct (declared only); group ``COLUMN``: the entries of each column along the first axis are
  pairwise distinct (declared or checked);
* ``ORDER``: ``A[x] + width <= A[y]`` for ``lo <= x < y <= hi``: nondecreasing at width 0 (a prefix sum, CSR row
  pointers), disjoint segments at a larger width (box offsets, a prefix sum of sizes);
* ``BOUND``: every entry lies in ``[lo, hi]`` (an index array every store into which is in range); ``lo = 0`` is
  nonnegative;
* ``ZERO_TAIL``: along the last axis the zero entries form a suffix (band occupations that end in exact zeros).

Facts are derived from the producer blocks preceding the reading loop (:func:`facts_at`), and enter the
consumer's conflict query as axioms instantiated over the array reads the query contains
(:func:`unique_write_under_facts`).
"""

import ast
import itertools
from collections import Counter
from collections.abc import Collection, Iterable
from typing import Any, NamedTuple

import numpy as np
import sympy
import z3

from dace import data as dt
from dace import dtypes, graphlib, subsets, symbolic
from dace.frontend.operations import detect_reduction_type
from dace.libraries.standard.nodes.fill.node import FillLibraryNode
from dace.libraries.standard.nodes.reduce import Reduce
from dace.libraries.standard.nodes.scan import Scan, ScanOp, segmented
from dace.sdfg import nodes
from dace.sdfg.analysis.cfg import collect_enclosing_conditions
from dace.sdfg.sdfg import SDFG, interstate_bound_names
from dace.sdfg.state import (
    ConditionalBlock,
    ControlFlowBlock,
    ControlFlowRegion,
    LoopRegion,
    SDFGState,
    SymbolResolver,
    block_writes,
    is_written,
)
from dace.sdfg.tasklet_utils import tasklet_assignment
from dace.sdfg.utils import data_in_edges
from dace.symbolic import DistinctGroup, FactKind, as_expr
from dace.transformation.passes import parse_or_none
from dace.transformation.passes.analysis import canon_stats, loop_analysis, smt_dependence
from dace.transformation.passes.analysis.analysis import covers_full_extent
from dace.transformation.passes.analysis.loop_analysis import enclosing_loops

#: What :func:`collect_enclosing_conditions` returns for an unguarded block.
UNGUARDED = symbolic.pystr_to_symbolic("True")

#: Rounds of bound-symbol substitution before a subset counts as not expressible over the iterator.
SUBSTITUTION_DEPTH = 8


#: The bound variable of :func:`bounded_sum`, a name no program symbol has.
BOUND = "__s0"

#: An inferred fact with the container it holds of: the former ``ArrayFact.array`` is the tuple's first element.
Fact = tuple[str, symbolic.Premise]


def describe(array: str, fact: symbolic.Premise) -> str:
    """The fact as a sentence about ``array``: its text, and the blocks that establish it, or which source does."""
    return f"{fact.text(array)} ({fact.origin or fact.source.name.lower()})"


# ---------------------------------------------------------------------------------------------------------------------
# Producer side


def states_of(block: ControlFlowBlock) -> list[SDFGState]:
    if isinstance(block, SDFGState):
        return [block]
    return [b for b in block.all_control_flow_blocks() if isinstance(b, SDFGState)]


def write_edges(block: ControlFlowBlock | SDFG, name: str) -> list[tuple[SDFGState, Any]]:
    """Every non-empty edge into an access node of ``name`` in ``block``."""
    return [
        (st, e)
        for st in states_of(block)
        for dn in st.data_nodes()
        if dn.data == name
        for e in st.in_edges(dn)
        if e.data is not None and not e.data.is_empty()
    ]


# True duplicate of dace.sdfg.state.block_writes; kept as an alias for in-module callers.
writes = block_writes


def written_containers(sdfg: SDFG) -> set[str]:
    """The containers a state of ``sdfg`` writes. An empty memlet into an access node only orders it: no write."""
    return {
        dn.data
        for state in sdfg.states()
        for dn in state.data_nodes()
        if any(not edge.data.is_empty() for edge in state.in_edges(dn))
    }


def assigns(block: ControlFlowBlock, name: str) -> bool:
    """Whether an interstate edge inside ``block``, or leaving it, assigns ``name``."""
    region = block.parent_graph
    if any(name in e.data.assignments for e in region.out_edges(block)):
        return True
    return not isinstance(block, SDFGState) and name in assigned_in(block)


def preceding_chain(block: ControlFlowBlock, stop: LoopRegion | None = None) -> tuple[list[ControlFlowBlock], bool]:
    """The blocks that run before ``block`` on every path to it, nearest first, and whether the walk reached the
    SDFG's entry. It stops at a merge and at the start of an enclosing loop's body: what ran before either is not
    known at ``block``. With ``stop``, a loop inside ``stop`` does not stop the walk: what runs before such a loop in
    an iteration of ``stop`` runs before each of its iterations too."""
    chain: list[ControlFlowBlock] = []
    current = block
    while True:
        region = current.parent_graph
        preds = region.predecessors(current)
        if len(preds) > 1:
            return chain, False
        if preds:
            current = preds[0]
            chain.append(current)
            continue
        if isinstance(region, SDFG):
            return chain, True
        if isinstance(region, LoopRegion):
            inside = region.parent_graph
            while inside is not None and inside is not stop and not isinstance(inside, SDFG):
                inside = inside.parent_graph
            if stop is None or region is stop or inside is not stop:
                return chain, False
            current = region
            continue
        owner = region.parent_graph
        current = owner if isinstance(owner, ConditionalBlock) else region


def inner_iterators(state: SDFGState, stop: ControlFlowRegion) -> set[str]:
    """The iterators of the loops other than ``stop`` that enclose ``state`` below ``stop``."""
    names: set[str] = set()
    region = state.parent_graph
    while region is not None and region is not stop:
        if isinstance(region, LoopRegion):
            names.add(region.loop_variable)
        region = region.parent_graph
    return names


def runs_once(state: SDFGState, top: ControlFlowRegion) -> bool:
    """Whether ``state`` runs exactly once each time ``top`` does: every region between them is an unconditional
    chain, neither a loop nor a branch."""
    region = state.parent_graph
    while region is not top:
        if region is None or isinstance(region, LoopRegion) or isinstance(region.parent_graph, ConditionalBlock):
            return False
        if not straight(region):
            return False
        region = region.parent_graph
    return straight(top)


def straight(region: ControlFlowRegion) -> bool:
    """Whether ``region``'s blocks form one chain of unconditional edges."""
    return all(region.in_degree(b) <= 1 and region.out_degree(b) <= 1 for b in region.nodes()) and all(
        e.data.is_unconditional() for e in region.edges()
    )


def assignment_value(tasklet: nodes.Tasklet) -> str | None:
    """The right-hand side of a tasklet that is one assignment to its single output, else ``None``."""
    if len(tasklet.out_connectors) != 1:
        return None
    assign = tasklet_assignment(tasklet)
    if assign is None:
        return None
    body = [assign]
    target = assign.targets[0]
    if not isinstance(target, ast.Name) or target.id not in tasklet.out_connectors:
        return None
    return ast.unparse(body[0].value)


def integer_constant(text: str) -> int | None:
    try:
        value = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return None
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def producer(state: SDFGState, edge: Any) -> tuple[Any, Any]:
    """The node computing the value ``edge`` stores, looking through map exits, and the edge leaving it."""
    if isinstance(edge.src, nodes.MapExit):
        inner = [e for e in state.in_edges(edge.src) if e.dst_conn == "IN_" + edge.src_conn[len("OUT_") :]]
        if len(inner) != 1:
            return None, None
        return producer(state, inner[0])
    return edge.src, edge


def assigned_in(region: ControlFlowRegion) -> Counter:
    """How many interstate edges inside ``region`` assign each name."""
    counts: Counter = Counter()
    for edge in region.all_interstate_edges():
        counts.update(edge.data.assignments.keys())
    return counts


def covers_whole(subset: Any, desc: dt.Data) -> bool:
    return covers_full_extent(subset, desc)


class Store(NamedTuple):
    """The one store into an array a loop or map iteration performs: its element, and what it stores, either
    ``value`` (an expression of the iterator and of names the iteration does not assign) or the unchanged contents
    of the single-element container ``source``."""

    itervar: str
    bounds: tuple[Any, Any, Any]
    index: Any
    value: Any
    source: str | None
    once: bool


def stored(state: SDFGState, edge: Any, reads: bool = False) -> tuple[Any, str | None] | None:
    """``(value, source)`` of the tasklet or copy feeding ``edge``, see :class:`Store`. With ``reads``, a tasklet's
    inputs that each read one element ``A[e]`` enter ``value`` as the read ``A[e]``."""
    node = edge.src
    if isinstance(node, nodes.AccessNode):
        return None, node.data
    if not isinstance(node, nodes.Tasklet):
        return None
    text = assignment_value(node)
    if text is None:
        return None
    if not node.in_connectors:
        value = symbolic.pystr_to_symbolic(text)
        return (None if value.atoms(symbolic.Subscript) else value), None
    if reads and text not in node.in_connectors:
        feeds = {e.dst_conn: e.data for e in state.in_edges(node) if not e.data.is_empty()}
        if set(feeds) != set(node.in_connectors) or any(
            m.data is None or m.subset.num_elements() != 1 for m in feeds.values()
        ):
            return None
        loads = {
            conn: symbolic.pystr_to_symbolic(f"{m.data}[{', '.join(str(r[0]) for r in m.subset.ndrange())}]")
            for conn, m in feeds.items()
        }
        return symbolic.replace_symbols(symbolic.pystr_to_symbolic(text), loads), None
    conn = next(iter(node.in_connectors))
    # ``0 + x``, what a lift leaves of a sum that starts at 0, stores ``x`` too
    if len(node.in_connectors) != 1 or symbolic.pystr_to_symbolic(text) != symbolic.symbol(conn):
        return None
    sources = [e for e in state.in_edges(node) if e.dst_conn == conn]
    if len(sources) != 1 or sources[0].data.subset.num_elements() != 1:
        return None
    return None, sources[0].data.data


def bounded_sum(summand: Any, name: str, lo: Any, hi: Any) -> sympy.Sum:
    """The sum of ``summand`` over ``name`` from ``lo`` to ``hi``, 0 for an empty range, in one spelling: over
    :data:`BOUND`, to the end that ``max(0, hi - lo + 1)`` terms reach."""
    bound = symbolic.pystr_to_symbolic(BOUND)
    lo, hi = (symbolic.pystr_to_symbolic(str(end)) for end in (lo, hi))
    count = sympy.Max(0, sympy.expand(hi - lo + 1))
    return sympy.Sum(symbolic.replace_symbols(summand, {name: bound}), (bound, lo, lo + count - 1))


def accumulated_value(before: SDFGState, name: str) -> Any | None:
    """What the single-element transient ``name`` of the SDFG of ``before`` holds when ``before`` runs: a constant ``c``
    stored first, plus, possibly under a one-armed guard, what a map reduces into it by a sum (``s = c; if g: for k: s +=
    v(k)``): ``c + Sum(v)`` or ``IfExpr(g, c + Sum(v), c)``, over names the SDFG is given and arrays it does not
    write."""
    sdfg = before.sdfg
    desc = sdfg.arrays[name]
    edges = write_edges(sdfg, name)
    single = desc.transient and desc.total_size == 1 and desc.dtype in dtypes.INTEGER_TYPES
    if not single or len(edges) != 2 or not runs_once(before, sdfg):
        return None
    first = [pair for pair in edges if pair[1].data.wcr is None]
    added = [pair for pair in edges if pair[1].data.wcr is not None]
    if len(first) != 1 or len(added) != 1:
        return None
    (init, constant), (state, edge) = first[0], added[0]
    start = stored(init, constant)
    if start is None or start[0] is None or not start[0].is_Integer or not runs_once(init, sdfg):
        return None
    guard, block = None, state
    if isinstance(state.parent_graph.parent_graph, ConditionalBlock):
        block = state.parent_graph.parent_graph
        if len(block.branches) != 1 or block.branches[0][0] is None or not runs_once(state, state.parent_graph):
            return None
        guard = symbolic.pystr_to_symbolic(block.branches[0][0].as_string)
    if block.parent_graph is not sdfg or init.parent_graph is not sdfg or before.parent_graph is not sdfg:
        return None
    ahead = graphlib.ancestors(sdfg.nx, block)
    if init not in ahead or block not in graphlib.ancestors(sdfg.nx, before):
        return None
    if detect_reduction_type(edge.data.wcr) != dtypes.ReductionType.Sum or not isinstance(edge.src, nodes.MapExit):
        return None
    summand = reduced_summand(state, edge)
    entry = state.entry_node(edge.src)
    if summand is None or state.entry_node(entry) is not None or len(entry.map.params) != 1:
        return None
    lo, hi, step = entry.map.range[0]
    if step != 1 or summand.has(sympy.Sum):
        return None
    # A name the SDFG binds once to an element of an array it does not write is that element
    bindings, assigned = loop_bindings(sdfg)
    given = {str(symbol) for symbol in sdfg.free_symbols}
    written = written_containers(sdfg)
    copies = loop_copies(sdfg, sorted(written)).items()
    names = {name: load for name, (writer, load) in copies if writer in ahead and runs_once(writer, sdfg)}
    names |= {name: value for name, value in bindings.items() if name not in given}
    total = start[0] + bounded_sum(summand, entry.map.params[0], lo, hi)
    value = total if guard is None else symbolic.IfExpr(guard, total, start[0])
    value = bound_expression(value, names, assigned)
    if value is None or {str(load.args[0]) for load in value.atoms(symbolic.Subscript)} & written:
        return None
    return value


def reduced_summand(state: SDFGState, edge: Any) -> Any | None:
    """The value one iteration of a map reduces through ``edge``, an edge leaving the map's exit, in the names of
    ``state``'s SDFG and the map's parameter."""
    node, inner = producer(state, edge)
    # The iteration may stage its value in a transient of its own
    if isinstance(node, nodes.AccessNode):
        desc = state.sdfg.arrays[node.data]
        if not desc.transient or desc.total_size != 1 or len(write_edges(state.sdfg, node.data)) != 1:
            return None
        node, inner = producer(state, data_in_edges(state, node)[0])
    if inner is None or state.entry_node(node) is not state.entry_node(edge.src):
        return None
    if isinstance(node, nodes.NestedSDFG):
        found = nested_store(state, node, inner.src_conn, reads=True)
        return found[1] if found is not None and found[2] else None
    what = stored(state, inner, reads=True)
    return None if what is None else what[0]


def nested_store(
    outer: SDFGState, node: nodes.NestedSDFG, conn: str, reads: bool = False
) -> tuple[Any, Any, bool] | None:
    """``(index, value, once)`` of the one store ``node``'s body performs into ``conn``, in the caller's names;
    ``reads`` as :func:`stored` takes it, each read an element of the container ``outer`` binds to its connector."""
    edges = write_edges(node.sdfg, conn)
    if len(edges) != 1:
        return None
    state, edge = edges[0]
    target = accessed(edge, conn)
    if state.entry_node(edge.src) is not None or edge.data.wcr is not None:
        return None
    if target is None or target.num_elements() != 1:
        return None
    if enclosing_loops(state, node.sdfg):
        return None
    what = stored(state, edge, reads)
    if reads and what is not None and what[1] is not None:
        what = accumulated_value(state, what[1]), None
    if what is None or what[0] is None:
        return None
    mapping = {symbolic.symbol(k): symbolic.pystr_to_symbolic(str(v)) for k, v in node.symbol_mapping.items()}
    index = symbolic.pystr_to_symbolic(str(target[0][0]))
    value = what[0]
    loads = value.atoms(symbolic.Subscript)
    names = {str(s) for s in index.free_symbols | value.free_symbols} - {str(load.args[0]) for load in loads}
    if any(name not in node.symbol_mapping for name in names):
        return None
    bound = {load: outer_element(outer, node, load, mapping) for load in loads}
    if None in bound.values():
        return None
    # The loads leave before the symbols are renamed: an outer element is in the caller's names already
    held = {load: symbolic.symbol(f"__load_{position}") for position, load in enumerate(bound)}
    value = value.xreplace(held).subs(mapping).xreplace({held[load]: element for load, element in bound.items()})
    return index.subs(mapping), value, runs_once(state, node.sdfg)


def outer_element(outer: SDFGState, node: nodes.NestedSDFG, load: Any, mapping: dict[Any, Any]) -> Any | None:
    """The element of the caller's container that ``load``, a read of a connector of ``node``, reads. A connector of the
    container's own shape is the whole container, so the memlet into it is no offset; a smaller one is the window the
    memlet starts."""
    conn = str(load.args[0])
    edges = [e for e in outer.in_edges(node) if e.dst_conn == conn]
    if len(edges) != 1 or edges[0].data.is_empty() or any(writes(state, conn) for state in node.sdfg.states()):
        return None
    memlet = edges[0].data
    inner, desc = node.sdfg.arrays[conn], outer.sdfg.arrays[memlet.data]
    begins = [r[0] for r in memlet.subset.ndrange()]
    strides = [symbolic.pystr_to_symbolic(str(stride)).subs(mapping) for stride in inner.strides]
    if len(begins) != len(load.args) - 1 or len(strides) != len(desc.strides):
        return None
    if any(symbolic.simplify(a - b) != 0 for a, b in zip(strides, desc.strides, strict=True)):
        return None
    if len(inner.shape) == len(desc.shape) and all(
        symbolic.simplify(symbolic.pystr_to_symbolic(str(a)).subs(mapping) - b) == 0
        for a, b in zip(inner.shape, desc.shape, strict=True)
    ):
        begins = [sympy.Integer(0)] * len(begins)
    index = [symbolic.simplify(b + i.subs(mapping)) for b, i in zip(begins, load.args[1:], strict=True)]
    return symbolic.pystr_to_symbolic(f"{memlet.data}[{', '.join(str(i) for i in index)}]")


def constant_element(chain: list[ControlFlowBlock], state: SDFGState, name: str) -> Any | None:
    """The integer the single-element transient ``name`` holds once ``state`` runs: its one store in the SDFG writes
    that constant, in ``state``, in a state of ``chain``, which runs before it on every path, or before a loop around
    ``state``. An input of a nested SDFG nothing in it writes holds what the caller's container holds there."""
    desc = state.sdfg.arrays.get(name)
    node = state.sdfg.parent_nsdfg_node
    if desc is not None and not desc.transient and node is not None and not writes(state.sdfg, name):
        outer = state.sdfg.parent
        inputs = [edge for edge in outer.in_edges(node) if edge.dst_conn == name and not edge.data.is_empty()]
        if len(inputs) != 1 or name in node.out_connectors:
            return None
        return constant_element(preceding_chain(outer)[0], outer, inputs[0].data.data)
    if desc is None or not desc.transient or desc.total_size != 1:
        return None
    edges = write_edges(state.sdfg, name)
    if len(edges) != 1 or edges[0][1].data.wcr is not None:
        return None
    before = [state, *chain, *(block for loop in enclosing_loops(state) for block in preceding_chain(loop)[0])]
    if edges[0][0] not in before:
        return None
    what = stored(*edges[0])
    return what[0] if what is not None and what[0] is not None and what[0].is_Integer else None


def with_constants(value: Any, chain: list[ControlFlowBlock], state: SDFGState) -> Any:
    """``value`` with each read of a container that holds one constant when ``state`` runs
    (:func:`constant_element`) replaced by it."""
    found = {load: constant_element(chain, state, str(load.args[0])) for load in value.atoms(symbolic.Subscript)}
    return value.xreplace({load: constant for load, constant in found.items() if constant is not None})


def iteration_store(block: ControlFlowBlock, name: str, reads: bool = False) -> Store | None:
    """The :class:`Store` of ``block`` into ``name``: a loop whose body, or a state whose one-dimensional map,
    stores into ``name`` through one edge, at most once per iteration; ``reads`` as :func:`stored` takes it."""
    edges = write_edges(block, name)
    if len(edges) == 2 and isinstance(block, LoopRegion):
        return guarded_store(block, edges, reads)
    if len(edges) != 1:
        return None
    state, edge = edges[0]
    if edge.data.wcr is not None:
        return None
    if isinstance(block, LoopRegion):
        bounds = loop_analysis.loop_range(block)
        if bounds is None or enclosing_loops(state, block) or state.entry_node(edge.src) is not None:
            return None
        target = accessed(edge, name)
        if target is None or target.num_elements() != 1:
            return None
        what = stored(state, edge, reads)
        if what is None:
            return None
        index = symbolic.pystr_to_symbolic(str(target[0][0]))
        return Store(block.loop_variable, bounds, index, what[0], what[1], runs_once(state, block))
    if not isinstance(block, SDFGState) or not isinstance(edge.src, nodes.MapExit):
        return None
    node, inner = producer(state, edge)
    entry = state.entry_node(node) if node is not None else None
    if entry is None or state.entry_node(entry) is not None or len(entry.map.params) != 1:
        return None
    param = entry.map.params[0]
    bounds = entry.map.range[0]
    if isinstance(node, nodes.NestedSDFG):
        found = nested_store(state, node, inner.src_conn, reads)
        if found is None:
            return None
        index, value, once = found
        return Store(param, bounds, index, value, None, once)
    target = accessed(inner, name)
    if target is None or target.num_elements() != 1:
        return None
    what = stored(state, inner, reads)
    if what is None:
        return None
    index = symbolic.pystr_to_symbolic(str(target[0][0]))
    return Store(param, bounds, index, what[0], what[1], True)


def guarded_store(loop: LoopRegion, edges: list[tuple[SDFGState, Any]], reads: bool) -> Store | None:
    """The :class:`Store` of a loop iteration that sets an element to a constant, then overwrites it under a one-armed
    guard at the top of the body (``w[k] = 0; if c: w[k] = v``, a lifted counter's increments): ``IfExpr(c, v, 0)``."""
    bounds = loop_analysis.loop_range(loop)
    if bounds is None or any(e.data.wcr is not None or e.data.subset.num_elements() != 1 for _, e in edges):
        return None
    if len({str(e.data.subset) for _, e in edges}) != 1:
        return None
    for (plain, plain_edge), (kept, kept_edge) in (edges, edges[::-1]):
        guard = kept.parent_graph.parent_graph if kept.parent_graph is not None else None
        if (
            not runs_once(plain, loop)
            or not isinstance(guard, ConditionalBlock)
            or guard.parent_graph is not loop
            or len(guard.branches) != 1
            or guard.branches[0][0] is None
            or not runs_once(kept, guard.branches[0][1])
            or enclosing_loops(kept, loop)
        ):
            continue
        # The constant store runs first: the top-level block holding it precedes the guard in the body
        top = plain
        while top.parent_graph is not loop:
            top = top.parent_graph
        if top not in graphlib.ancestors(loop.nx, guard):
            return None
        default, value = stored(plain, plain_edge, reads), stored(kept, kept_edge, reads)
        if default is None or value is None or default[0] is None or value[0] is None or not default[0].is_Number:
            return None
        condition = symbolic.pystr_to_symbolic(guard.branches[0][0].as_string)
        index = symbolic.pystr_to_symbolic(str(kept_edge.data.subset[0][0]))
        return Store(loop.loop_variable, bounds, index, symbolic.IfExpr(condition, value[0], default[0]), None, True)
    return None


def fill_value(block: ControlFlowBlock, name: str, desc: dt.Data) -> int | None:
    """The constant ``block`` sets every element of the one-dimensional ``name`` to, when that is all it stores."""
    if len(desc.shape) != 1:
        return None
    edges = write_edges(block, name)
    if len(edges) == 1 and isinstance(edges[0][1].src, FillLibraryNode):
        state, edge = edges[0]
        node = edge.src
        if node.value_edge(state) is not None or not covers_whole(edge.data.subset, desc):
            return None
        return integer_constant(repr(node.value))
    store = iteration_store(block, name)
    if store is None or not store.once or store.value is None or not store.value.is_Integer:
        return None
    if str(store.index) != store.itervar or not covers_whole(subsets.Range([store.bounds]), desc):
        return None
    return int(store.value)


def scatter_store(block: ControlFlowBlock, name: str) -> Store | None:
    """The :class:`Store` of a loop or map storing into ``name``, at most once per iteration and at any element, a
    value of its iterator and of names it does not assign."""
    store = iteration_store(block, name)
    if store is None or store.value is None:
        return None
    assigned = assigned_in(block) if isinstance(block, LoopRegion) else Counter()
    if any(str(s) in assigned for s in store.value.free_symbols):
        return None
    return store


def injective_fact(chain: list[ControlFlowBlock], name: str, desc: dt.Data) -> symbolic.Premise | None:
    """``DISTINCT`` from the nearest writers of ``name``: a scatter after a constant fill.

    Each surviving non-sentinel entry was stored by a distinct iteration, since every iteration stores at most one
    entry and the value names its iteration; overwrites only drop values. The solver proves that the value is
    injective in the iterator and never equals the fill constant."""
    writers = [b for b in chain if writes(b, name)]
    if len(writers) < 2:
        return None
    store = scatter_store(writers[0], name)
    sentinel = fill_value(writers[1], name, desc)
    if store is None or sentinel is None:
        return None
    start, end, step = store.bounds
    if smt_dependence.prove_injective_write(store.value, store.itervar, start, end, step) is not True:
        return None
    if prove_never_equal(store.value, sentinel, store.itervar, start, end, step) is not True:
        return None
    lo, hi = value_range(store.value, store.itervar, start, end)
    origin = f"scatter {writers[0].label} after fill {writers[1].label}"
    return symbolic.Premise(FactKind.DISTINCT, lo, hi, sentinel, source=symbolic.PremiseSource.INFERRED, origin=origin)


def writer_chain(block: ControlFlowBlock, name: str) -> list[ControlFlowBlock]:
    """:func:`preceding_chain` of ``block``, continued past the start of each enclosing loop that does not write
    ``name`` until a block writing ``name`` is in it: what ran before such a loop still holds ``name`` inside it."""
    chain = preceding_chain(block)[0]
    start = chain[-1] if chain else block
    while not any(writes(b, name) for b in chain):
        region = start.parent_graph
        if not isinstance(region, LoopRegion) or writes(region, name) or assigns(region, name):
            break
        outer = preceding_chain(region)[0]
        chain += outer
        start = outer[-1] if outer else region
    return chain


def row_copy_source(block: ControlFlowBlock, name: str, desc: dt.Data) -> str | None:
    """The container whose single row the one-dimensional ``name`` is a whole copy of on entry to ``block``, stored
    by the nearest writer before it (:func:`writer_chain`), one state: ``name[:] = src[r, a:b]``, or a map storing
    ``src[r, c*i + b]`` (``c != 0``) unchanged on iteration ``i``, with ``r`` the same on every iteration (one
    k-point's G-to-grid map); else ``None``."""
    writers = [b for b in writer_chain(block, name) if writes(b, name)]
    if len(desc.shape) != 1 or not writers or not isinstance(writers[0], SDFGState):
        return None
    state = writers[0]
    edges = write_edges(state, name)
    if len(edges) != 1 or edges[0][1].data.wcr is not None or not covers_whole(accessed(edges[0][1], name), desc):
        return None
    edge = edges[0][1]
    param = None
    if isinstance(edge.src, nodes.AccessNode):
        read, source = edge, edge.src.data
    else:
        node, inner = producer(state, edge)
        entry = state.entry_node(node) if node is not None else None
        if not isinstance(node, (nodes.Tasklet, nodes.NestedSDFG)) or entry is None or len(entry.map.params) != 1:
            return None
        if state.entry_node(entry) is not None or accessed(inner, name).num_elements() != 1:
            return None
        read = copied_connector(node, state, inner.src_conn, desc.dtype)
        if read is None or not isinstance(read.src, (nodes.AccessNode, nodes.MapEntry)):
            return None
        source, param = read.data.data, entry.map.params[0]
    src = state.sdfg.arrays.get(source)
    row = accessed(read, source)
    if src is None or row is None or len(row) != len(src.shape) or src.dtype != desc.dtype:
        return None
    # Every axis but the last is one element no iteration moves; the last moves with the iteration when mapped
    *fixed, (first, last, step) = row.ndrange()
    if any(lo != hi or param in map(str, symbolic.pystr_to_symbolic(str(lo)).free_symbols) for lo, hi, unit in fixed):
        return None
    if param is not None:
        coefficients = symbolic.affine_coefficients(str(first), param)
        if first != last or coefficients is None or not coefficients[0].is_Integer or coefficients[0] == 0:
            return None
    return source


def row_copy_fact(block: ControlFlowBlock, name: str, desc: dt.Data) -> symbolic.Premise | None:
    """``DISTINCT`` of ``name`` on entry to ``block`` when it is a whole copy of one row (:func:`row_copy_source`) of
    a container declared ``DISTINCT`` by row."""
    source = row_copy_source(block, name, desc)
    writer = next((b for b in writer_chain(block, name) if writes(b, name)), None)
    if source is None or writer is None:
        return None
    if not any(f.is_distinct(symbolic.DistinctGroup.ROW) for f in declared_facts(writer, source)):
        return None
    return symbolic.Premise(
        FactKind.DISTINCT, source=symbolic.PremiseSource.INFERRED, origin=f"copy {writer.label} of one row of {source}"
    )


def prove_never_equal(value: Any, constant: int, itervar: str, start: Any, end: Any, step: Any) -> bool | None:
    """Whether ``value`` differs from ``constant`` on every iteration of ``[start, end]`` by ``step``."""
    i = z3.Int(itervar)
    term = smt_dependence._sympy_to_z3(value, {itervar: i}, {})
    domain = smt_dependence._iter_bounds(i, start, end, step)
    if term is None or not domain or not z3.is_int(term):
        return None
    return smt_dependence.prove_unsat(z3.And(*domain), term != constant)


def value_range(value: Any, itervar: str, start: Any, end: Any) -> tuple[Any, Any]:
    """``(lo, hi)`` of an affine ``value`` over ``[start, end]`` with a constant slope, else ``(None, None)``."""
    itersym = symbolic.symbol(itervar)
    expr = symbolic.pystr_to_symbolic(str(value))
    slope = symbolic.simplify(expr.diff(itersym))
    if not slope.is_Integer or slope == 0:
        return None, None
    first, last = expr.subs(itersym, start), expr.subs(itersym, end)
    return (first, last) if slope > 0 else (last, first)


def accumulator(store: Store) -> str | None:
    """The container or symbol whose current value ``store`` stores unchanged."""
    if store.source is not None:
        return store.source
    if store.value is not None and store.value.is_Symbol:
        return str(store.value)
    return None


def staged_increment(state: SDFGState, edge: Any, depth: int = SUBSTITUTION_DEPTH) -> Any | None:
    """The value ``edge`` stores, following one-element staged transients and pure-copy tasklets back to the tasklet
    that computes it; its input connectors are renamed to the containers they read, so ``__in1 + W`` over ``acc[0]``
    becomes ``acc + W``. ``None`` when the chain is ambiguous or reads more than one element."""
    if depth == 0:
        return None
    node = edge.src
    if isinstance(node, nodes.AccessNode):
        desc = state.sdfg.arrays[node.data]
        into = state.in_edges(node)
        if not (desc.transient and desc.total_size == 1) or len(into) != 1:
            return None
        return staged_increment(state, into[0], depth - 1)
    if not isinstance(node, nodes.Tasklet):
        return None
    text = assignment_value(node)
    if text is None:
        return None
    inputs = [e for e in state.in_edges(node) if e.dst_conn]
    # A container enters the value by its name, so only a single-element one may: ``W[i]`` would read as ``W``
    if any(
        e.data.data is None or e.data.subset is None or state.sdfg.arrays[e.data.data].total_size != 1 for e in inputs
    ):
        return None
    if text in node.in_connectors and len(inputs) == 1:
        return staged_increment(state, inputs[0], depth - 1)
    expr = symbolic.pystr_to_symbolic(text)
    return expr.subs({symbolic.symbol(e.dst_conn): symbolic.symbol(e.data.data) for e in inputs})


def loop_accumulator_width(loop: LoopRegion, acc: str, assigned: Counter) -> Any | None:
    """The amount ``loop`` adds to its accumulator ``acc`` once per iteration: the interstate assignment
    ``acc = acc + w``, or a state store of ``acc + w`` through staged one-element transients."""
    edges = [e for e in loop.all_interstate_edges() if acc in e.data.assignments]
    if edges:
        if assigned[acc] != 1 or acc in loop.sdfg.arrays or edges[0] not in loop.edges():
            return None
        value = symbolic.pystr_to_symbolic(edges[0].data.assignments[acc])
    else:
        written = write_edges(loop, acc)
        if assigned[acc] or len(written) != 1 or written[0][1].data.wcr is not None:
            return None
        state, edge = written[0]
        if state.entry_node(edge.src) is not None:
            return None
        value = staged_increment(state, edge)
        if value is None:
            return None
    own = next((x for x in value.free_symbols if str(x) == acc), None)
    width = None if own is None else symbolic.simplify(value - own)
    # A container the loop writes changes between iterations, though it reads as a name
    if width is None or any(writes(loop, str(x)) for x in width.free_symbols):
        return None
    return width


def real_connectors(state: SDFGState, node: nodes.Tasklet) -> set[str]:
    """The input connectors of ``node`` reading a container whose dtype is not complex: squaring them is
    nonnegative."""
    arrays = state.sdfg.arrays
    return {
        e.dst_conn
        for e in state.in_edges(node)
        if e.dst_conn and e.data.data in arrays and not arrays[e.data.data].dtype.is_complex()
    }


class _SameElementRenamer(ast.NodeTransformer):
    """Renames input connectors to the first connector reading the same element (see :func:`same_element_renames`)."""

    def __init__(self, renames: dict[str, str]) -> None:
        self.renames = renames

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id in self.renames:
            return ast.copy_location(ast.Name(id=self.renames[node.id], ctx=node.ctx), node)
        return node


def same_element_renames(state: SDFGState, node: nodes.Tasklet) -> dict[str, str]:
    """Maps each input connector of ``node`` reading the same element of a real-dtype container as an earlier
    connector to that earlier connector: ``__in1 * __in2`` over ``X[__i0]`` twice is the value ``__in1 * __in1``."""
    renames: dict[str, str] = {}
    seen: dict[tuple[str, str], str] = {}
    for edge in state.in_edges(node):
        conn = edge.dst_conn
        if not conn or edge.data.data is None or edge.data.subset is None:
            continue
        desc = state.sdfg.arrays.get(edge.data.data)
        if desc is None or desc.dtype.is_complex():
            continue
        key = (edge.data.data, str(edge.data.subset))
        if key in seen:
            renames[conn] = seen[key]
        else:
            seen[key] = conn
    return renames


def canonical_squares(value: str, state: SDFGState, node: nodes.Tasklet) -> str:
    """``value`` with same-element connector reads renamed to one connector (see :func:`same_element_renames`), so a
    square over two connectors proves like an explicit one. Unparseable text passes through."""
    renames = same_element_renames(state, node)
    if not renames:
        return value
    try:
        return ast.unparse(_SameElementRenamer(renames).visit(ast.parse(value, mode="eval").body))
    except SyntaxError:
        return value


def adds_nonnegative(expr: ast.AST, own: set[str], names: set[str], real: Collection[str] = ()) -> bool:
    """Whether ``expr`` is ``x + d`` (either order) with ``x`` one of ``own`` and ``d`` nonnegative."""
    if not (isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add)):
        return False
    for x, d in ((expr.left, expr.right), (expr.right, expr.left)):
        if isinstance(x, ast.Name) and x.id in own and nonnegative_expr(d, names, real):
            return True
    return False


def only_grows(loop: LoopRegion, acc: str, nonneg: set[str]) -> bool:
    """Whether every update of the container or symbol ``acc`` inside ``loop`` adds a nonnegative value to it."""
    bindings, assigned = loop_bindings(loop)
    for edge in loop.all_interstate_edges():
        value = edge.data.assignments.get(acc)
        if value is None:
            continue
        try:
            expr = ast.parse(value, mode="eval").body
        except SyntaxError:
            return False
        if not adds_nonnegative(expr, {acc}, nonneg):
            return False
    for state, edge in write_edges(loop, acc):
        node = edge.src
        if not isinstance(node, nodes.Tasklet) or edge.data.wcr is not None:
            return False
        value = assignment_value(node)
        if value is None:
            return False
        sources = {e.dst_conn: e.data.data for e in state.in_edges(node) if e.dst_conn}
        own = {c for c, d in sources.items() if d == acc} | {acc}
        names = {c for c, d in sources.items() if d in nonneg} | (nonneg - set(sources))
        try:
            tree = ast.parse(value, mode="eval").body
            if any(isinstance(n, ast.Name) and n.id in bindings for n in ast.walk(tree)):
                resolved = bound_expression(symbolic.pystr_to_symbolic(value), bindings, assigned)
                if resolved is None:
                    return False
                value = str(resolved)
            if not adds_nonnegative(
                ast.parse(canonical_squares(value, state, node), mode="eval").body,
                own,
                names,
                real_connectors(state, node),
            ):
                return False
        except SyntaxError:
            return False
    return True


def scan_fact(state: SDFGState, name: str, nonneg: set[str]) -> symbolic.Premise | None:
    """nondecreasing ``ORDER`` over the elements a prefix ``Scan``, ``state``'s one store into ``name``, writes: a running
    maximum, or a running sum of nonnegative values (a seed or an exclusive scan's identity only shifts it)."""
    edges = write_edges(state, name)
    if len(edges) != 1 or not isinstance(edges[0][1].src, Scan):
        return None
    edge = edges[0][1]
    node = edge.src
    if node.chains != 1 or segmented(node) or not symbolic.equal_valued(1, node.stride):
        return None
    if node.op is ScanOp.SUM:
        inputs = [e.data.data for e in state.in_edges(node) if e.dst_conn == Scan.INPUT_CONNECTOR_NAME]
        if len(inputs) != 1 or not (
            inputs[0] in nonneg or any(f.is_nonnegative() for f in declared_facts(state, inputs[0]))
        ):
            return None
    elif node.op is not ScanOp.MAX:
        return None
    subset = edge.data.dst_subset or edge.data.subset
    if subset.dims() != 1 or subset[0][2] != 1:
        return None
    return symbolic.Premise(
        FactKind.ORDER,
        subset[0][0],
        subset[0][1],
        source=symbolic.PremiseSource.INFERRED,
        origin=f"prefix {node.op.value} {node.label}",
    )


def nonnegative_width(value: Any, facts: symbolic.Facts) -> bool:
    """Whether ``value`` is ``>= 0`` under ``facts``, each branch of a select on its own, and a sum by its summand."""
    if isinstance(value, sympy.Sum):
        return nonnegative_width(value.function, facts)
    if isinstance(value, SELECTS):
        return all(nonnegative_width(branch, facts) for branch in value.args[1:])
    zero = symbolic.pystr_to_symbolic("0")
    return symbolic.holds(symbolic.Relation(symbolic.RelationKind.LE, zero, value), facts)


def staged_scalars(loop: LoopRegion, name: str, value: Any) -> dict[str, Any]:
    """The transient scalars of ``value``, stored into ``name``, that each iteration of ``loop`` computes once, before
    its last store into ``name``: their value, over the elements it reads (``c = keep[i]; if c: w[i] = v``)."""
    order = list(graphlib.topological_sort(loop.nx))

    def position(state: SDFGState) -> int:
        top = state
        while top.parent_graph is not loop:
            top = top.parent_graph
        return order.index(top)

    last = max(position(state) for state, _ in write_edges(loop, name))
    copies = loop_copies(loop, loop.read_and_write_sets()[1])
    found = {}
    for scalar in sorted(str(s) for s in value.free_symbols):
        desc = loop.sdfg.arrays.get(scalar)
        if not isinstance(desc, dt.Scalar) or not desc.transient:
            continue
        edges = write_edges(loop, scalar)
        if len(edges) != 1:
            continue
        state, edge = edges[0]
        if edge.data.wcr is not None or not runs_once(state, loop) or position(state) >= last:
            continue
        what = stored(state, edge, reads=True)
        if scalar in copies:
            found[scalar] = copies[scalar][1]
        elif what is not None and what[0] is not None:
            found[scalar] = what[0]
    return found


def scan_segments(
    chain: list[ControlFlowBlock], state: SDFGState, name: str, checked: str | None = None
) -> symbolic.Premise | None:
    """The disjoint-segments ``ORDER`` an exclusive prefix sum ``name``, ``state``'s one store into it, starts: the
    nearest writer of the summed widths stores a nonnegative closed form of its iterator at ``i + b``, so
    ``name[x] + w(x) <= name[y]`` for ``x < y``, with ``w`` that closed form at the width read with ``name[x]``.
    ``checked`` names a widths array a run-time check proved nonnegative where the fact is used."""
    edges = write_edges(state, name)
    if len(edges) != 1 or not isinstance(edges[0][1].src, Scan):
        return None
    edge = edges[0][1]
    node = edge.src
    inputs = [e for e in state.in_edges(node) if e.dst_conn == Scan.INPUT_CONNECTOR_NAME]
    if (
        node.op is not ScanOp.SUM
        or not node.exclusive
        or len(inputs) != 1
        or node.chains != 1
        or segmented(node)
        or not symbolic.equal_valued(1, node.stride)
    ):
        return None
    widths = inputs[0].data.data
    source, target = inputs[0].data.src_subset or inputs[0].data.subset, edge.data.dst_subset or edge.data.subset
    # The map storing the widths may run in the scan's own state, upstream of it
    writers = [b for b in chain if writes(b, widths)]
    store = iteration_store(writers[0], widths, reads=True) if writers else None
    if (
        store is None
        or not store.once
        or store.value is None
        or store.source is not None
        or source.dims() != 1
        or target.dims() != 1
        or target[0][2] != 1
    ):
        return None
    itervar = symbolic.symbol(store.itervar)
    shift = symbolic.simplify(store.index - itervar)
    start, end, step = store.bounds
    # A width the scan sums outside of the stores is what an earlier writer left there
    reach = start + shift + sympy.Max(0, end - start + 1) - 1
    inside = (source[0][0] - start - shift, reach - source[0][1])
    if step != 1 or any(sign(symbolic.simplify(e), state.sdfg.facts()) != 1 for e in inside):
        return None
    assigned = assigned_in(writers[0]) if isinstance(writers[0], LoopRegion) else Counter()
    if isinstance(writers[0], LoopRegion):
        # A symbol the iteration binds once from an array it does not write (``c_index = c[i]``) stands for that read
        bindings, _ = loop_bindings(writers[0])
        # and a scalar it computes once stands for its value
        bindings |= staged_scalars(writers[0], widths, store.value)
        value = bound_expression(store.value, bindings, assigned)
        if value is None:
            return None
        store = store._replace(value=value)
    # A step an iteration starts from may be one constant hoisted out of the loop
    store = store._replace(value=with_constants(store.value, chain, state))
    # A width reads only containers nothing in the SDFG writes, so it means the same wherever the fact is used
    loads = {str(load.args[0]) for load in store.value.atoms(symbolic.Subscript)}
    sdfg = state.sdfg
    if (
        any(writes(other, array) for array in loads for other in sdfg.states())
        or any(not isinstance(sdfg.arrays.get(array), dt.Array) for array in loads)
        or {str(x) for x in shift.free_symbols} & {store.itervar, *assigned}
        or {str(x) for x in store.value.free_symbols} & set(assigned)
        # The widths were stored under the values their symbols had then
        or {str(x) for x in store.value.free_symbols} & reassigned_since(state, preceding_chain(state)[0], widths)
        # A bare container name is a data read, which a fact cannot name as a symbol
        or ({str(x) for x in store.value.free_symbols} - loads) & set(sdfg.arrays)
    ):
        return None
    # A stored comparison counts 1 where it holds (a compaction's keep flag)
    value = symbolic.IfExpr(store.value, 1, 0) if isinstance(store.value, sympy.logic.boolalg.Boolean) else store.value
    if not isinstance(value, sympy.Expr) or (widths != checked and not nonnegative_width(value, sdfg.facts())):
        return None
    # Element x of ``name`` sums the widths before element x - start(target) + start(source)
    at = itervar + symbolic.simplify(source[0][0] - target[0][0] - shift)
    return symbolic.Premise(
        FactKind.ORDER,
        target[0][0],
        target[0][1],
        width=symbolic.replace_symbols(value, {store.itervar: at})
        if value.has(sympy.Sum)
        else symbolic.simplify(symbolic.replace_symbols(value, {store.itervar: at})),
        element=store.itervar,
        source=symbolic.PremiseSource.INFERRED,
        origin=f"exclusive prefix sum {node.label} of widths {widths}",
    )


def accessed(edge: Any, name: str) -> Any:
    """The subset of ``name`` the memlet of ``edge`` accesses."""
    return edge.data.subset if edge.data.data == name else edge.data.other_subset


def copied_read(state: SDFGState, edge: Any, dtype: dtypes.typeclass, depth: int = SUBSTITUTION_DEPTH) -> Any | None:
    """The edge reading the one element ``edge`` stores unchanged: through copies, tasklets storing their one input
    (``x``, ``0 + x``) and single-element transients of ``dtype``, to a read of ``edge.data.data`` from a scope entry
    or of another container."""
    node = edge.src
    if depth == 0 or edge.data.subset is None or edge.data.subset.num_elements() != 1:
        return None
    if isinstance(node, nodes.EntryNode):
        return edge
    if isinstance(node, nodes.AccessNode):
        desc = state.sdfg.arrays[node.data]
        if not (desc.transient and desc.total_size == 1):
            return edge
        into = state.in_edges(node)
        return copied_read(state, into[0], dtype, depth - 1) if len(into) == 1 and desc.dtype == dtype else None
    if not isinstance(node, nodes.Tasklet) or len(node.in_connectors) != 1:
        return None
    text = assignment_value(node)
    conn = next(iter(node.in_connectors))
    if text is None or symbolic.pystr_to_symbolic(text) != symbolic.symbol(conn):
        return None
    reads = [e for e in state.in_edges(node) if e.dst_conn == conn]
    return copied_read(state, reads[0], dtype, depth - 1) if len(reads) == 1 else None


def copied_connector(
    node: nodes.Tasklet | nodes.NestedSDFG, state: SDFGState, conn: str, dtype: dtypes.typeclass
) -> Any | None:
    """The edge into ``node`` whose element ``node`` stores unchanged through its output ``conn``."""
    if isinstance(node, nodes.Tasklet):
        return copied_read(state, next(e for e in state.out_edges(node) if e.src_conn == conn), dtype)
    edges = write_edges(node.sdfg, conn)
    if len(edges) != 1:
        return None
    inner_state, edge = edges[0]
    if edge.data.wcr is not None or inner_state.entry_node(edge.src) is not None:
        return None
    if enclosing_loops(inner_state, node.sdfg) or not runs_once(inner_state, node.sdfg):
        return None
    read = copied_read(inner_state, edge, dtype)
    if read is None or not isinstance(read.src, nodes.AccessNode):
        return None
    source = read.src.data
    # The same element of both connectors is the same element of both outer containers
    if (
        accessed(read, source) != accessed(edge, conn)
        or node.sdfg.arrays[source].strides != node.sdfg.arrays[conn].strides
    ):
        return None
    outer = [e for e in state.in_edges(node) if e.dst_conn == source]
    return outer[0] if len(outer) == 1 else None


def copy_store(state: SDFGState, name: str) -> tuple[str, Any, Any] | None:
    """``(source, lo, hi)`` when ``state`` stores into ``name`` only through a one-dimensional map copying
    ``source[i + b]`` into ``name[i + b]`` for every ``i + b`` in ``[lo, hi]``, the two of one type."""
    edges = write_edges(state, name)
    if len(edges) != 1 or edges[0][1].data.wcr is not None or not isinstance(edges[0][1].src, nodes.MapExit):
        return None
    node, inner = producer(state, edges[0][1])
    written = None if inner is None else accessed(inner, name)
    if not isinstance(node, (nodes.Tasklet, nodes.NestedSDFG)) or written is None or written.num_elements() != 1:
        return None
    entry = state.entry_node(node)
    if entry is None or state.entry_node(entry) is not None or len(entry.map.params) != 1:
        return None
    start, end, step = entry.map.range[0]
    arrays = state.sdfg.arrays
    read = copied_connector(node, state, inner.src_conn, arrays[name].dtype)
    if read is None or step != 1 or accessed(read, read.data.data) != written:
        return None
    if arrays[read.data.data].dtype != arrays[name].dtype:
        return None
    param = symbolic.symbol(entry.map.params[0])
    offset = symbolic.simplify(symbolic.pystr_to_symbolic(str(written[0][0])) - param)
    if param in offset.free_symbols:
        return None
    return read.data.data, start + offset, end + offset


def zero_or_none(value: Any) -> bool:
    """Whether a library node's ``identity`` is unset or zero (a number or its text)."""
    return value is None or symbolic.pystr_to_symbolic(str(value)) == 0


def scan_total(state: SDFGState, name: str, nonneg: set[str]) -> str | None:
    """The single-element container a ``Reduce`` in ``state`` sums the input of the unseeded prefix-sum ``Scan`` of
    nonnegative values storing into ``name`` into: the scan's total, no smaller than any of its outputs."""
    edges = write_edges(state, name)
    if len(edges) != 1 or not isinstance(edges[0][1].src, Scan) or scan_fact(state, name, nonneg) is None:
        return None
    scan = edges[0][1].src
    if scan.op is not ScanOp.SUM or not zero_or_none(scan.identity):
        return None
    inputs = list(state.in_edges(scan))
    if len(inputs) != 1 or inputs[0].dst_conn != Scan.INPUT_CONNECTOR_NAME:
        return None
    scanned = inputs[0]
    for edge in state.out_edges(scanned.src):
        node = edge.dst
        if not isinstance(node, Reduce) or edge.data.subset != scanned.data.subset:
            continue
        if detect_reduction_type(node.wcr) is not dtypes.ReductionType.Sum or not zero_or_none(node.identity):
            continue
        outs = state.out_edges(node)
        if len(outs) == 1 and outs[0].data.subset.num_elements() == 1 and isinstance(outs[0].dst, nodes.AccessNode):
            return outs[0].dst.data
    return None


def copied_nondecreasing(
    chain: list[ControlFlowBlock], copy: SDFGState, tail: SDFGState | None, name: str, nonneg: set[str]
) -> symbolic.Premise | None:
    """nondecreasing ``ORDER`` of ``name`` from ``copy``, a state copying a nondecreasing range of another container into
    it (:func:`copy_store`), optionally followed by ``tail``, one store of that container's prefix-sum total right
    after the copied range (:func:`scan_total`): CSR row pointers built from an exclusive scan and its total."""
    found = copy_store(copy, name)
    if found is None:
        return None
    source, lo, hi = found
    rest = chain[chain.index(copy) + 1 :]
    fact = nondecreasing_fact(rest, source, copy.sdfg.arrays[source], nonneg)
    if fact is None or symbolic.simplify(fact.lo - lo) != 0 or symbolic.simplify(fact.hi - hi) != 0:
        return None
    origin = f"copy {copy.label} of {fact.origin}"
    if tail is None:
        return symbolic.Premise(FactKind.ORDER, lo, hi, source=symbolic.PremiseSource.INFERRED, origin=origin)
    scans = [b for b in rest if writes(b, source)]
    total = scan_total(scans[0], source, nonneg) if isinstance(scans[0], SDFGState) else None
    edges = write_edges(tail, name)
    if total is None or len(edges) != 1 or edges[0][1].data.wcr is not None:
        return None
    state, edge = edges[0]
    element = accessed(edge, name)
    if element is None or element.num_elements() != 1 or symbolic.simplify(element[0][0] - (hi + 1)) != 0:
        return None
    what = stored(state, edge)
    if what is None:
        return None
    value = what[1] or (str(what[0]) if what[0] is not None and what[0].is_Symbol else None)
    # A symbol holds the total when the one edge into ``tail`` assigns it from there
    into = tail.parent_graph.in_edges(tail)
    assigned = into[0].data.assignments.get(value) if len(into) == 1 else None
    if value != total and (assigned is None or symbolic.pystr_to_symbolic(assigned) != symbolic.symbol(total)):
        return None
    between = chain[chain.index(tail) + 1 : chain.index(scans[0])]
    if any(writes(b, total) for b in between):
        return None
    return symbolic.Premise(
        FactKind.ORDER,
        lo,
        hi + 1,
        source=symbolic.PremiseSource.INFERRED,
        origin=f"{origin} and its total in {tail.label}",
    )


def nondecreasing_fact(
    chain: list[ControlFlowBlock], name: str, desc: dt.Data, nonneg: set[str]
) -> symbolic.Premise | None:
    """nondecreasing ``ORDER`` from the nearest writers of ``name``: a prefix ``Scan`` (:func:`scan_fact`), a copy of a
    nondecreasing range (:func:`copied_nondecreasing`), or a running-sum loop storing the sum at ``i + b`` on every
    iteration, optionally followed by one store of the final sum at ``end + b + 1``."""
    if len(desc.shape) != 1:
        return None
    writers = [b for b in chain if writes(b, name)]
    if writers and isinstance(writers[0], SDFGState) and (fact := scan_segments(chain, writers[0], name)) is not None:
        return fact
    if writers and isinstance(writers[0], SDFGState) and (fact := scan_fact(writers[0], name, nonneg)) is not None:
        return fact
    if (
        writers
        and isinstance(writers[0], SDFGState)
        and (fact := copied_nondecreasing(chain, writers[0], None, name, nonneg))
    ):
        return fact
    tail = writers[0] if writers and isinstance(writers[0], SDFGState) else None
    if tail is not None:
        writers = writers[1:]
    if tail is not None and writers and isinstance(writers[0], SDFGState):
        return copied_nondecreasing(chain, writers[0], tail, name, nonneg)
    if not writers or not isinstance(writers[0], LoopRegion):
        return None
    loop = writers[0]
    store = iteration_store(loop, name)
    if store is None or not store.once or store.bounds[2] != 1:
        return None
    start, end, _ = store.bounds
    offset = symbolic.simplify(store.index - symbolic.symbol(store.itervar))
    if any(str(s) == store.itervar or str(s) in assigned_in(loop) for s in offset.free_symbols):
        return None
    acc = accumulator(store)
    if acc is None or not only_grows(loop, acc, nonneg):
        return None
    lo, hi = start + offset, end + offset
    origin = f"running sum {loop.label}"
    if tail is not None:
        edges = write_edges(tail, name)
        if len(edges) != 1 or edges[0][1].data.subset.num_elements() != 1 or edges[0][1].data.wcr is not None:
            return None
        state, edge = edges[0]
        what = stored(state, edge)
        source = (
            None if what is None else (what[1] or (str(what[0]) if what[0] is not None and what[0].is_Symbol else None))
        )
        between = chain[chain.index(tail) + 1 : chain.index(loop) + 1]
        if source != acc or any(writes(b, acc) or assigns(b, acc) for b in between if b is not loop):
            return None
        if assigns(loop, acc) and any(acc in e.data.assignments for e in loop.parent_graph.out_edges(loop)):
            return None
        index = symbolic.pystr_to_symbolic(str(edge.data.subset[0][0]))
        if symbolic.simplify(index - (hi + 1)) != 0:
            return None
        hi = hi + 1
        origin += f" and its total in {tail.label}"
    return symbolic.Premise(FactKind.ORDER, lo, hi, source=symbolic.PremiseSource.INFERRED, origin=origin)


def segments_fact(chain: list[ControlFlowBlock], name: str, desc: dt.Data) -> symbolic.Premise | None:
    """disjoint-segments ``ORDER`` of width ``w`` from the nearest writer of ``name`` in ``chain``, a loop or map that stores
    at ``i + b`` once per iteration the cumulative sum of a width ``w >= 0`` it does not change: its closed form
    ``w * i + c``, or a running sum the iteration adds ``w`` to once (``offs[i] = pos; pos = pos + w``)."""
    writers = [b for b in chain if writes(b, name)]
    if len(desc.shape) != 1 or not writers:
        return None
    block = writers[0]
    store = iteration_store(block, name)
    if store is None and (store := iteration_store(block, name, reads=True)) is not None and store.value is not None:
        # The sum may start at a constant a scalar holds (``offs[i] = W * i + pos``, a lifted running sum)
        start = with_constants(store.value, chain, write_edges(block, name)[0][0])
        store = None if start.atoms(symbolic.Subscript) else store._replace(value=start)
    if store is None or not store.once or store.bounds[2] != 1:
        return None
    assigned = assigned_in(block) if isinstance(block, LoopRegion) else Counter()
    counter = next((x for x in store.index.free_symbols if str(x) == store.itervar), None)
    if counter is None:
        return None
    offset = symbolic.simplify(store.index - counter)
    if {str(s) for s in offset.free_symbols} & {store.itervar, *assigned}:
        return None
    width = None
    stepped = (
        next((x for x in store.value.free_symbols if str(x) == store.itervar), None)
        if store.value is not None
        else None
    )
    if stepped is not None and store.source is None:
        width = symbolic.simplify(store.value.diff(stepped))
        if stepped in symbolic.simplify(store.value - width * stepped).free_symbols:
            return None
    elif isinstance(block, LoopRegion) and (acc := accumulator(store)) is not None:
        width = loop_accumulator_width(block, acc, assigned)
        if width is None:
            return None
        assigned[store.itervar] += 1
        assigned[acc] += 1
    if (
        width is None
        or width.atoms(symbolic.Subscript)
        or {str(x) for x in width.free_symbols}
        & {
            store.itervar,
            *assigned,
        }
    ):
        return None
    zero = symbolic.pystr_to_symbolic("0")
    if not symbolic.holds(symbolic.Relation(symbolic.RelationKind.LE, zero, width), block.sdfg.facts()):
        return None
    start, end = store.bounds[:2]
    return symbolic.Premise(
        FactKind.ORDER,
        start + offset,
        end + offset,
        width=width,
        source=symbolic.PremiseSource.INFERRED,
        origin=f"cumulative sum {block.label}",
    )


def checked_fact(block: ControlFlowBlock, name: str) -> symbolic.Premise | None:
    """The disjoint-segments ``ORDER`` fact of ``name`` a segment check establishes where ``block`` runs (the check
    the ``VersionUnder*Premises`` passes emit): ``block`` lies in the branch a conditional takes on the check's flag, and
    neither the conditional nor anything between the check and it writes ``name``."""
    current = block
    while isinstance(current.parent_graph, ControlFlowRegion) and not isinstance(current.parent_graph, SDFG):
        region = current.parent_graph
        conditional = region.parent_graph
        if isinstance(conditional, ConditionalBlock) and not writes(conditional, name):
            condition = next((c for c, branch in conditional.branches if branch is region), None)
            fact = None if condition is None else flag_fact(conditional, condition.as_string.strip(), name)
            if fact is not None:
                return fact
        current = region if conditional is None else conditional
    return None


def min_checked_segments(block: ControlFlowBlock, name: str) -> symbolic.Premise | None:
    """The disjoint-segments ``ORDER`` of the exclusive prefix sum ``name`` where ``block`` runs under ``m >= 0``, ``m``
    the minimum the scan's state reduces from the same widths (a lifted counter's check of a negative step)."""
    current = block
    while isinstance(current.parent_graph, ControlFlowRegion) and not isinstance(current.parent_graph, SDFG):
        region = current.parent_graph
        conditional = region.parent_graph
        if isinstance(conditional, ConditionalBlock) and not writes(conditional, name):
            condition = next((c for c, branch in conditional.branches if branch is region), None)
            test = None if condition is None else ast.parse(condition.as_string.strip(), mode="eval").body
            if (
                isinstance(test, ast.Compare)
                and isinstance(test.left, ast.Name)
                and len(test.ops) == 1
                and isinstance(test.ops[0], ast.GtE)
                and isinstance(test.comparators[0], ast.Constant)
                and test.comparators[0].value == 0
            ):
                chain = preceding_chain(conditional)[0]
                writer = next((b for b in chain if writes(b, name)), None)
                lowest = next((b for b in chain if writes(b, test.left.id)), None)
                widths = None if writer is not lowest else minimum_of(writer, test.left.id)
                if widths is not None and isinstance(writer, SDFGState):
                    return scan_segments(chain, writer, name, checked=widths)
        current = region if conditional is None else conditional
    return None


def minimum_of(state: SDFGState, name: str) -> str | None:
    """The array whose every element ``state``'s one write of ``name``, a min ``Reduce`` over all of it, bounds."""
    edges = write_edges(state, name)
    if len(edges) != 1 or not isinstance(edges[0][1].src, Reduce):
        return None
    node = edges[0][1].src
    if detect_reduction_type(node.wcr) != dtypes.ReductionType.Min:
        return None
    inputs = [e for e in state.in_edges(node) if not e.data.is_empty()]
    if len(inputs) != 1:
        return None
    source = inputs[0].data
    desc = state.sdfg.arrays[source.data]
    return source.data if covers_full_extent(source.subset, desc) else None


def flag_fact(conditional: ConditionalBlock, condition: str, name: str) -> symbolic.Premise | None:
    """The fact a segment check before ``conditional`` establishes under ``condition``, ``count == 0 and (w) >= 0``:
    ``count`` takes the sum a map over ``c`` in ``[lo, hi)`` reduces from ``1 if name[c + 1] < name[c] + (w)``,
    into a total zeroed right before it."""
    test = ast.parse(condition, mode="eval").body
    if not (isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And) and len(test.values) == 2):
        return None
    counted, positive = test.values
    if not (isinstance(counted, ast.Compare) and isinstance(counted.left, ast.Name)):
        return None
    count = counted.left.id
    if not (isinstance(positive, ast.Compare) and isinstance(positive.ops[0], ast.GtE)):
        return None
    width = ast.unparse(positive.left)
    if ast.unparse(test) != ast.unparse(ast.parse(f"({count} == 0) and (({width}) >= 0)", mode="eval").body):
        return None
    chain = preceding_chain(conditional)[0]
    for position, block in enumerate(chain):
        if not assigns(block, count):
            if writes(block, name):
                return None
            continue
        sets = [e.data.assignments[count] for e in block.parent_graph.out_edges(block) if count in e.data.assignments]
        if not isinstance(block, SDFGState) or len(sets) != 1:
            return None
        bounds = overlap_count(block, chain[min(position + 1, len(chain) - 1)], name, width, sets[0])
        if bounds is None:
            return None
        lo, hi = bounds
        width_expr = symbolic.pystr_to_symbolic(width)
        return symbolic.Premise(
            FactKind.ORDER,
            lo,
            hi,
            width=width_expr,
            source=symbolic.PremiseSource.INFERRED,
            origin=f"checked by {block.label}",
        )
    return None


def overlap_count(scan: SDFGState, zero: ControlFlowBlock, name: str, width: str, total: str) -> tuple[Any, Any] | None:
    """The range ``[lo, hi]`` of ``name`` whose adjacent segments ``scan`` counts overlapping into ``total`` (a
    container ``t`` or ``t[0]``, zeroed in ``scan`` or ``zero``): one map over ``c`` in ``[lo, hi)`` with a tasklet
    ``1 if __hi < __lo + (width) else 0`` on ``name[c]``, ``name[c + 1]`` that reaches ``t``, and every other store
    to ``t`` in ``scan`` a sum (canonicalization may privatize and scalarize the reduction)."""
    acc = total.removesuffix("[0]")
    expected = ast.unparse(ast.parse(f"__out = 1 if __hi < __lo + ({width}) else 0"))
    steps = [
        n for n in scan.nodes() if isinstance(n, nodes.Tasklet) and ast.unparse(ast.parse(n.code.as_string)) == expected
    ]
    if len(steps) != 1 or not isinstance(scan.entry_node(steps[0]), nodes.MapEntry):
        return None
    step, entry = steps[0], scan.entry_node(steps[0])
    if len(entry.map.params) != 1 or entry.map.range[0][2] != 1:
        return None
    var = symbolic.pystr_to_symbolic(entry.map.params[0])
    reads = {e.dst_conn: e.data for e in scan.in_edges(step)}
    if set(reads) != {"__lo", "__hi"} or any(m.data != name or m.subset.num_elements() != 1 for m in reads.values()):
        return None
    if reads["__lo"].subset[0][0] != var or symbolic.simplify(reads["__hi"].subset[0][0] - var - 1) != 0:
        return None
    reached = {e.dst for e in scan.edge_bfs(step)}
    if not any(isinstance(n, nodes.AccessNode) and n.data == acc for n in reached):
        return None
    zeroed = 0
    for st in dict.fromkeys((scan, zero)):
        if not isinstance(st, SDFGState):
            continue
        for e in st.edges():
            if not (isinstance(e.dst, nodes.AccessNode) and e.dst.data == acc) or e.data.is_empty():
                continue
            if isinstance(e.src, nodes.Tasklet) and e.src.code.as_string.strip() == "__out = 0" and e.data.wcr is None:
                zeroed += 1
            elif e.data.wcr is None or detect_reduction_type(e.data.wcr) is not dtypes.ReductionType.Sum:
                return None
    if zeroed != 1:
        return None
    begin, end, unused = entry.map.range[0]
    return begin, end + 1


def real_operand(expr: ast.AST, real: Collection[str]) -> bool:
    """Whether ``expr`` reads only ``real``: one of those names or an element of one, whose dtype is not complex, so
    squaring it is nonnegative."""
    if isinstance(expr, ast.Name):
        return expr.id in real
    if isinstance(expr, ast.Subscript):
        return isinstance(expr.value, ast.Name) and expr.value.id in real
    return False


def nonnegative_expr(expr: ast.AST, names: set[str], real: Collection[str] = ()) -> bool:
    """Whether ``expr`` is a nonnegative constant, one of ``names`` or an element of one, a sum, product,
    ``min``, ``max`` or conditional choice of those, or a square (``x * x``, ``x ** 2``) of a ``real`` operand."""
    if isinstance(expr, ast.Constant):
        return isinstance(expr.value, (int, float)) and not isinstance(expr.value, bool) and expr.value >= 0
    if isinstance(expr, ast.Name):
        return expr.id in names
    if isinstance(expr, ast.Subscript):
        return isinstance(expr.value, ast.Name) and expr.value.id in names
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Mult):
        if ast.dump(expr.left) == ast.dump(expr.right) and real_operand(expr.left, real):
            return True
        return nonnegative_expr(expr.left, names, real) and nonnegative_expr(expr.right, names, real)
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
        return nonnegative_expr(expr.left, names, real) and nonnegative_expr(expr.right, names, real)
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Pow):
        return (
            isinstance(expr.right, ast.Constant)
            and type(expr.right.value) is int
            and expr.right.value == 2
            and real_operand(expr.left, real)
        )
    if isinstance(expr, ast.IfExp):
        return nonnegative_expr(expr.body, names, real) and nonnegative_expr(expr.orelse, names, real)
    if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name) and expr.func.id in ("min", "max") and expr.args:
        verdicts = [nonnegative_expr(a, names, real) for a in expr.args]
        return all(verdicts) if expr.func.id == "min" else any(verdicts)
    return False


def parses_nonnegative(text: str, names: set[str], real: Collection[str] = ()) -> bool:
    try:
        return nonnegative_expr(ast.parse(text, mode="eval").body, names, real)
    except SyntaxError:
        return False


def nonnegative_containers(
    sdfg: SDFG, assumed: frozenset[str] = frozenset(), outputs: frozenset[str] = frozenset()
) -> set[str]:
    """The transients and interstate symbols of ``sdfg`` (and ``outputs``) every store into or assignment of which
    is nonnegative, assuming the same of what it reads and of ``assumed``.

    The largest such set: it starts from every candidate and drops each one with a store or assignment that is not
    provably nonnegative under the current set, until none drops. A loop iterator counts when it starts nonnegative
    and only grows. Holds for every store the program performs, so at every point. A nested SDFG's store is followed
    inside it; a library node other than a constant fill drops the target.
    """
    containers = {name for name, desc in sdfg.arrays.items() if desc.transient} | set(outputs)
    stores: dict[str, list[tuple[SDFGState, Any]]] = {name: [] for name in containers}
    for state in sdfg.states():
        for dn in state.data_nodes():
            if dn.data in stores:
                stores[dn.data].extend((state, e) for e in state.in_edges(dn) if not e.data.is_empty())
    assignments: dict[str, list[str]] = {}
    for edge in sdfg.all_interstate_edges():
        for name, value in edge.data.assignments.items():
            assignments.setdefault(name, []).append(value)
    for loop in sdfg.all_control_flow_regions():
        if isinstance(loop, LoopRegion) and loop.loop_variable:
            start = loop_analysis.get_init_assignment(loop)
            step = loop_analysis.get_loop_stride(loop)
            ok = start is not None and step is not None and step.is_Integer and step > 0
            assignments.setdefault(loop.loop_variable, []).append(str(start) if ok else "-1")
    candidates = containers | set(assignments)

    def stores_nonnegative(state: SDFGState, edge: Any, known: set[str]) -> bool:
        if edge.data.wcr is not None and "+" not in edge.data.wcr:
            return False
        node, inner = producer(state, edge)
        if isinstance(node, nodes.AccessNode):
            return node.data in known
        if isinstance(node, FillLibraryNode):
            constant = integer_constant(repr(node.value))
            return node.value_edge(state) is None and constant is not None and constant >= 0
        if isinstance(node, Scan):
            # Sums, products, minima and maxima of nonnegative values, from a nonnegative seed, are nonnegative
            seeded = not node.exclusive or node.identity is None or parses_nonnegative(str(node.identity), known)
            reads = [e.data.data for e in state.in_edges(node) if not e.data.is_empty()]
            return (
                node.op not in (ScanOp.AFFINE, ScanOp.LINEAR2, ScanOp.MOEBIUS)
                and seeded
                and all(data in known for data in reads)
            )
        if isinstance(node, nodes.NestedSDFG):
            inputs = {e.dst_conn for e in state.in_edges(node) if e.dst_conn and e.data.data in known}
            inputs |= {k for k, v in node.symbol_mapping.items() if parses_nonnegative(str(v), known)}
            conn = inner.src_conn
            return conn in nonnegative_containers(node.sdfg, frozenset(inputs), frozenset({conn}))
        if not isinstance(node, nodes.Tasklet):
            return False
        value = assignment_value(node)
        if value is None:
            return False
        conns = {e.dst_conn: e.data.data for e in state.in_edges(node) if e.dst_conn}
        names = {c for c, d in conns.items() if d in known} | (known - set(conns))
        return parses_nonnegative(canonical_squares(value, state, node), names, real_connectors(state, node))

    known = candidates | set(assumed)
    changed = True
    while changed:
        changed = False
        for name in sorted(candidates & known):
            ok = all(parses_nonnegative(v, known) for v in assignments.get(name, ())) and all(
                stores_nonnegative(st, e, known) for st, e in stores.get(name, ())
            )
            if not ok:
                known.discard(name)
                changed = True
    return known - (set(assumed) - candidates)


def extreme(
    value: Any, ranges: list[tuple[str, Any, Any]], upper: bool, facts: symbolic.Facts | None = None
) -> Any | None:
    """The largest (``upper``) or smallest value of ``value`` while each ``(name, lo, hi)`` of ``ranges``, innermost
    first, ranges over ``[lo, hi]`` (which may read the names of the ranges after it); None unless ``value`` is
    affine in each of them with an integer slope, or with a slope whose sign ``facts`` prove (``2 * nc``)."""
    for name, lo, hi in ranges:
        sym = next((s for s in value.free_symbols if str(s) == name), None)
        if sym is None:
            continue
        slope = symbolic.simplify(value.diff(sym))
        if slope.is_Integer:
            rising = slope > 0
        elif facts is not None and sym not in slope.free_symbols:
            direction = sign(slope, facts)
            if direction is not None:
                rising = direction > 0
            else:
                # Sign unknown: the extreme is at whichever end is further
                pick = sympy.Max if upper else sympy.Min
                value = value.subs(sym, 0) + pick(slope * lo, slope * hi)
                continue
        else:
            return None
        value = value.subs(sym, hi if rising == upper else lo)
    return value


def sign(value: Any, facts: symbolic.Facts) -> int | None:
    """``1`` when ``value`` is provably nonnegative, ``-1`` when nonpositive, else ``None``; a product by the signs of
    its factors and an even power as nonnegative (``4 * nc**2``), which the facts alone do not order."""
    value = sympy.sympify(value)
    if value.is_number:
        return None if not value.is_real else 1 if value >= 0 else -1
    if isinstance(value, sympy.Mul):
        signs = [sign(factor, facts) for factor in value.args]
        if None in signs:
            return None
        return 1 if signs.count(-1) % 2 == 0 else -1
    if isinstance(value, sympy.Pow) and value.exp.is_Integer and value.exp > 0:
        return 1 if value.exp % 2 == 0 else sign(value.base, facts)
    zero = sympy.Integer(0)
    if symbolic.holds(symbolic.Relation(symbolic.RelationKind.LE, zero, value), facts):
        return 1
    if symbolic.holds(symbolic.Relation(symbolic.RelationKind.LE, value, zero), facts):
        return -1
    return None


#: The conditional expressions a tasklet's right-hand side spells a select with: ``(condition, then, else)``.
SELECTS = (symbolic.IfExpr, symbolic.ITE)


def integer_polynomial(value: Any, clamps: bool) -> bool:
    """Whether ``value`` is a polynomial with integer constants, or (``clamps``) a ``Min``, ``Max`` or select of such."""
    if clamps and isinstance(value, (sympy.Min, sympy.Max)):
        return all(integer_polynomial(a, clamps) for a in value.args)
    if clamps and isinstance(value, SELECTS):
        return all(integer_polynomial(a, clamps) for a in value.args[1:])
    # A boolean (a select of ``True`` and ``False``) is not a number: nothing to bound
    return (
        isinstance(value, sympy.Expr)
        and value.is_polynomial()
        and all(number.is_Integer for number in value.atoms(sympy.Number))
    )


def stored_value(state: SDFGState, edge: Any, clamps: bool = False) -> Any | None:
    """What ``edge`` stores, when it is the same integer polynomial every time: a constant fill, or the expression a
    tasklet without inputs (or a nested SDFG's one store, see :func:`nested_store`) assigns. A stored float would be
    truncated, a ``Mod`` or ``floor`` has no slope. With ``clamps``, a ``Min``, ``Max`` or select of polynomials
    also counts."""
    node, inner = producer(state, edge)
    if node is None or edge.data.wcr is not None or inner.data.wcr is not None:
        return None
    if isinstance(node, FillLibraryNode):
        constant = integer_constant(repr(node.value))
        return None if node.value_edge(state) is not None or constant is None else sympy.Integer(constant)
    if isinstance(node, nodes.NestedSDFG):
        nested = nested_store(state, node, inner.src_conn)
        value = None if nested is None else nested[1]
    else:
        text = assignment_value(node) if isinstance(node, nodes.Tasklet) and not node.in_connectors else None
        value = None if text is None else symbolic.pystr_to_symbolic(text)
    return value if isinstance(value, sympy.Expr) and integer_polynomial(value, clamps) else None


def clamped_range(value: Any, ranges: list[tuple[str, Any, Any]]) -> tuple[Any, Any] | None:
    """The smallest and largest value of ``value``, a polynomial or a ``Min``, ``Max`` or select of them, while each of
    ``ranges`` ranges over its bounds (:func:`extreme`); None unless every polynomial in it is affine."""
    if not isinstance(value, (sympy.Min, sympy.Max, *SELECTS)):
        lo, hi = extreme(value, ranges, False), extreme(value, ranges, True)
        return None if lo is None or hi is None else (lo, hi)
    select = isinstance(value, SELECTS)
    parts = [clamped_range(a, ranges) for a in (value.args[1:] if select else value.args)]
    if None in parts:
        return None
    # A select takes either branch; Min and Max are monotone in each argument
    low, high = (sympy.Min, sympy.Max) if select else (type(value), type(value))
    return low(*(p[0] for p in parts)), high(*(p[1] for p in parts))


def scope_ranges(sdfg: SDFG, state: SDFGState, node: nodes.Node) -> list[tuple[str, Any, Any]] | None:
    """``(name, lo, hi)`` of each map parameter and loop iterator around ``node``, innermost first, whose range holds
    and whose step is positive (a negative loop step swaps the bounds); None for a loop whose step sign is
    unknown."""
    ranges = []
    entry = state.entry_node(node)
    while entry is not None:
        if isinstance(entry, nodes.MapEntry):
            for name, (lo, hi, step) in zip(entry.map.params, entry.map.range.ranges, strict=True):
                if as_expr(step).is_positive:
                    ranges.append((name, lo, hi))
        entry = state.entry_node(entry)
    region = state.parent_graph
    while isinstance(region, ControlFlowRegion) and not isinstance(region, SDFG):
        resolver = SymbolResolver()
        bounds = None
        if isinstance(region, LoopRegion) and region.loop_variable:
            types, facts = resolver.symbols_at_block(region), resolver.facts_at(region.parent_graph)
            bounds = loop_analysis.iterator_range(region, types, facts)
        if bounds is not None:
            start, end, step = bounds
            if step.is_positive is None:
                return None
            ranges.append((region.loop_variable, *((start, end) if step.is_positive else (end, start))))
        region = region.parent_graph
    return ranges


def store_bounds(sdfg: SDFG, state: SDFGState, edge: Any, invariant: set[str]) -> tuple[Any, Any] | None:
    """``(lo, hi)`` of every value ``edge`` stores (:func:`stored_value`), affine in the enclosing map parameters and
    loop iterators (:func:`scope_ranges`), at their extremes; None unless both read only ``invariant`` names."""
    value = stored_value(state, edge, clamps=True)
    ranges = None if value is None else scope_ranges(sdfg, state, producer(state, edge)[0])
    bounds = None if ranges is None else clamped_range(value, ranges)
    if bounds is None or any(b.atoms(symbolic.Subscript) for b in bounds):
        return None
    lo, hi = bounds
    return (lo, hi) if {str(s) for b in (lo, hi) for s in b.free_symbols} <= invariant else None


def widest(bounds: list[Any], upper: bool, facts: symbolic.Facts) -> Any | None:
    """The one of ``bounds`` that ``facts`` prove at least (``upper``), or at most, every other one."""
    for c in bounds:
        if all(
            symbolic.ask(symbolic.Relation(symbolic.RelationKind.LE, *((b, c) if upper else (c, b))), facts)
            is symbolic.Truth.TRUE
            for b in bounds
            if b != c
        ):
            return c
    return None


def bounded_facts(sdfg: SDFG) -> dict[str, symbolic.Premise]:
    """``BOUND`` of each one-dimensional integer transient of ``sdfg`` every store into which is bounded
    (:func:`store_bounds`): over the smallest of their lower bounds and the largest of their upper bounds, if the
    SDFG's facts order them. Holds for every value the program stores, so at every point. Derived in one walk over
    the SDFG's states, for the span of one :func:`facts_at` caller, as :func:`nonnegative_containers` is."""
    candidates = {
        name
        for name, desc in sdfg.arrays.items()
        if desc.transient and len(desc.shape) == 1 and desc.dtype in dtypes.INTEGER_TYPES
    }
    # A view or reference stores into a container under another name
    if not candidates or any(isinstance(d, (dt.View, dt.Reference)) for d in sdfg.arrays.values()):
        return {}
    invariant = sdfg.symbols.keys() - interstate_bound_names(sdfg)
    stores: dict[str, list[tuple[Any, Any] | None]] = {}
    for state in sdfg.states():
        for dn in state.data_nodes():
            if dn.data in candidates:
                stores.setdefault(dn.data, []).extend(
                    store_bounds(sdfg, state, e, invariant) for e in state.in_edges(dn) if not e.data.is_empty()
                )
    found: dict[str, symbolic.Premise] = {}
    facts = None
    for name, bounds in stores.items():
        if not bounds or None in bounds:
            continue
        facts = sdfg.facts() if facts is None else facts
        lo, hi = widest([b[0] for b in bounds], False, facts), widest([b[1] for b in bounds], True, facts)
        if lo is not None and hi is not None:
            found[name] = symbolic.Premise(
                FactKind.BOUND, lo, hi, source=symbolic.PremiseSource.INFERRED, origin="every store is bounded"
            )
    return found


def facts_at(
    sdfg: SDFG,
    block: ControlFlowBlock,
    names: Iterable[str],
    nonneg: set[str] | None = None,
    bounded: dict[str, symbolic.Premise] | None = None,
) -> list[symbolic.Premise]:
    """The facts known of each of ``names`` on entry to ``block``: derived from the nearest writers before it, or,
    when nothing before it writes the container, the ones assumed on entry to the SDFG (:func:`declared_facts`).
    ``nonneg`` and ``bounded`` are :func:`nonnegative_containers` and :func:`bounded_facts` of ``sdfg``, when the
    caller holds them while ``sdfg`` is unchanged; derived here on first need otherwise."""
    chain, _ = preceding_chain(block)
    found: list[symbolic.Premise] = []
    for name in names:
        desc = sdfg.arrays.get(name)
        if desc is None:
            continue
        fact = injective_fact(chain, name, desc) or row_copy_fact(block, name, desc)
        if fact is None:
            if nonneg is None:
                nonneg = nonnegative_containers(sdfg)
            fact = nondecreasing_fact(chain, name, desc, nonneg) or min_checked_segments(block, name)
        if fact is not None:
            found.append(fact)
        elif nonneg is not None and name in nonneg:
            found.append(
                symbolic.Premise(
                    FactKind.BOUND,
                    sympy.Integer(0),
                    source=symbolic.PremiseSource.INFERRED,
                    origin="every store is nonnegative",
                )
            )
        segments = segments_fact(chain, name, desc) or checked_fact(block, name)
        if segments is not None:
            found.append(segments)
        if bounded is None:
            bounded = bounded_facts(sdfg)
        if name in bounded:
            found.append(bounded[name])
        found.extend(f for f in declared_facts(block, name) if f not in found)
    return found


def declared_facts(block: ControlFlowBlock, name: str) -> list[symbolic.Premise]:
    """The facts assumed of ``name`` on entry to ``block`` (:meth:`SymbolResolver.data_facts_at`)."""
    return list(SymbolResolver().data_facts_at(block, name))


# ---------------------------------------------------------------------------------------------------------------------
# Consumer side


def sympy_logic(value: Any) -> Any:
    """``value`` with DaCe's ``AND``/``OR`` as sympy's ``And``/``Or``: the same truth value, and one a sympy ``And``
    or ``Not`` guard accepts as an argument (it refuses a DaCe function with a ``TypeError``)."""
    if not isinstance(value, sympy.Basic):
        return value

    def connect(node: sympy.Basic) -> sympy.Basic:
        # sympy's connectives take Booleans only: a flag read from an array leaves its AND or OR opaque
        if not all(isinstance(arg, sympy.logic.boolalg.Boolean) for arg in node.args):
            return node
        return (sympy.And if isinstance(node, symbolic.AND) else sympy.Or)(*node.args)

    # Both heads in one walk from the leaves up: ``a and (b or c)`` needs the inner one first
    return value.replace(lambda node: isinstance(node, (symbolic.AND, symbolic.OR)), connect)


def truth_values(bindings: dict[str, Any]) -> dict[str, Any]:
    """The ``bindings`` whose value is a truth value (``on = kind[i] == 1``), in sympy's logic."""
    logic = {name: sympy_logic(value) for name, value in bindings.items()}
    return {
        name: value
        for name, value in logic.items()
        if isinstance(value, sympy.logic.boolalg.Boolean) and not value.is_Symbol
    }


def compared_flags(expr: Any, flags: dict[str, Any]) -> Any | None:
    """``expr`` with every test ``flag == 0`` or ``flag == 1`` (or ``!=``) of a name of ``flags``, which holds a truth
    value, as that value or its negation; ``None`` if a flag is used as a number elsewhere. sympy keeps truth values and
    numbers apart: it folds ``Eq(x > 0, 1)`` to False."""
    for test in expr.atoms(sympy.Eq, sympy.Ne):
        for flag, number in (test.args, test.args[::-1]):
            if flag.is_Symbol and str(flag) in flags and number in (0, 1):
                holds = flags[str(flag)]
                expr = expr.xreplace({test: holds if (number == 1) == isinstance(test, sympy.Eq) else sympy.Not(holds)})
    as_number = (
        name
        for node in sympy.preorder_traversal(expr)
        if not isinstance(node, sympy.logic.boolalg.BooleanFunction | symbolic.AND | symbolic.OR)
        for name in (node.args[1:] if isinstance(node, symbolic.IfExpr) else node.args)
    )
    return None if any(name.is_Symbol and str(name) in flags for name in as_number) else expr


def bound_expression(expr: Any, bindings: dict[str, Any], assigned: Counter) -> Any | None:
    """``expr`` with every name the loop assigns once replaced by its value, until only the iterator and names the
    loop does not assign remain; ``None`` if a name the loop assigns more than once is left."""
    for _ in range(SUBSTITUTION_DEPTH):
        names = {str(s) for s in expr.free_symbols} | {str(a.args[0]) for a in expr.atoms(symbolic.Subscript)}
        pending = {n: sympy_logic(bindings[n]) for n in names if n in bindings}
        if not pending:
            break
        flags = truth_values(pending)
        if flags and (expr := compared_flags(expr, flags)) is None:
            return None
        try:
            expr = expr.subs({symbolic.symbol(n): v for n, v in pending.items()})
        except TypeError:
            # A guard name bound to a non-boolean value (``if_cond = clipping[i]``, a truth test) inside ``And``
            return None
    names = {str(s) for s in expr.free_symbols}
    if any(n in assigned and n not in bindings for n in names) or names & bindings.keys():
        return None
    return expr


def loop_bindings(loop: LoopRegion) -> tuple[dict[str, Any], Counter]:
    """The names ``loop``'s interstate edges assign exactly once, with their values, and the assignment counts."""
    assigned = assigned_in(loop)
    bindings = {}
    for edge in loop.all_interstate_edges():
        for name, value in edge.data.assignments.items():
            if assigned[name] == 1:
                parsed = parse_or_none.parse_or_none(value)
                if parsed is not None:
                    bindings[name] = parsed
    return bindings, assigned


def loop_copies(loop: LoopRegion, written: Collection[str]) -> dict[str, tuple[SDFGState, Any]]:
    """The single-element transients ``loop`` writes once per iteration, each by a copy of one element of a container it
    does not write (``c_index = c[i]``) or by a tasklet computing an integer or a comparison from such elements
    (``j = rank[i] - 1``):
    the writing state and the value, over the loop's names. Every condition and assignment that reads one runs after
    the write, and so does the write after every assignment its value reads: before it, either is the value of the
    iteration before."""
    sdfg = loop.sdfg
    candidates = {}
    for name in written:
        desc = sdfg.arrays.get(name)
        if desc is not None and desc.transient and desc.total_size == 1:
            candidates[name] = desc
    if not candidates:
        return {}
    edges_of: dict[str, list[tuple[SDFGState, Any]]] = {}
    for state in states_of(loop):
        for dn in state.data_nodes():
            if dn.data not in candidates:
                continue
            for edge in state.in_edges(dn):
                if edge.data is not None and not edge.data.is_empty():
                    edges_of.setdefault(dn.data, []).append((state, edge))
    found: dict[str, tuple[SDFGState, Any]] = {}
    for name, desc in candidates.items():
        edges = edges_of.get(name, [])
        if len(edges) != 1:
            continue
        state, edge = edges[0]
        if edge.data.wcr is not None or state.entry_node(edge.src) is not None or enclosing_loops(state, loop):
            continue
        value = scalar_term(state, edge, desc.dtype)
        if value is None or {str(load.args[0]) for load in value.atoms(symbolic.Subscript)} & set(written):
            continue
        if set(map(str, value.free_symbols)) & set(written):
            continue
        if assigned_before(loop, state, value) and read_after(loop, state, name):
            found[name] = (state, value)
    return found


def scalar_term(state: SDFGState, edge: Any, dtype: dtypes.typeclass) -> Any | None:
    """What ``edge`` stores into a single-element container of ``dtype``: the element ``A[e]`` a copy reads, or the
    integer polynomial a tasklet computes from elements of ``dtype``, or a comparison of integers. A float or a wider
    integer would be converted by the store, so the container would hold another value."""
    source = copied_read(state, edge, dtype)
    if source is not None:
        origin = source.src.data if isinstance(source.src, nodes.AccessNode) else source.data.data
        read = accessed(source, origin)
        if read is None or read.num_elements() != 1:
            return None
        return symbolic.pystr_to_symbolic(f"{origin}[{', '.join(str(r[0]) for r in read.ndrange())}]")
    if not isinstance(edge.src, nodes.Tasklet) or dtype not in dtypes.INTEGER_TYPES:
        return None
    what = stored(state, edge, reads=True)
    if what is None or what[0] is None:
        return None
    read = {state.sdfg.arrays[e.data.data].dtype for e in state.in_edges(edge.src) if not e.data.is_empty()}
    if isinstance(what[0], sympy.logic.boolalg.Boolean):
        # A comparison is 0 or 1 in every type. One of floats is no order: NaN fails both ``x > 0`` and ``x <= 0``
        return what[0] if read <= set(dtypes.INTEGER_TYPES) else None
    if read - {dtype}:
        return None
    loads = sorted(what[0].atoms(symbolic.Subscript), key=str)
    names = {load: symbolic.symbol(f"__load{k}") for k, load in enumerate(loads)}
    return what[0] if integer_polynomial(what[0].xreplace(names), clamps=False) else None


def assigned_before(loop: LoopRegion, state: SDFGState, value: Any) -> bool:
    """Whether every interstate assignment in ``loop`` to a name ``value`` reads runs before ``state`` on every path."""
    names = {str(x) for x in value.free_symbols}
    before, _ = preceding_chain(state, stop=loop)
    return all(
        edge.src in before and (edge.dst is state or edge.dst in before)
        for edge in loop.all_interstate_edges()
        if names & edge.data.assignments.keys()
    )


def read_after(loop: LoopRegion, state: SDFGState, name: str) -> bool:
    """Whether ``state`` runs before every interstate edge, branch condition and loop header in ``loop`` that reads
    ``name``."""
    if any(name in code.get_free_symbols() for code in loop.get_meta_codeblocks()):
        return False
    readers = [edge.src for edge in loop.all_interstate_edges() if name in edge.data.read_symbols()]
    if any(block is not state and state not in preceding_chain(block, stop=loop)[0] for block in readers):
        return False
    headers = [
        block
        for block in loop.all_control_flow_blocks()
        if isinstance(block, (LoopRegion, ConditionalBlock))
        and any(name in code.get_free_symbols() for code in block.get_meta_codeblocks())
    ]
    return all(state in preceding_chain(block, stop=loop)[0] for block in headers)


def bindings_at(
    loop: LoopRegion,
    state: SDFGState,
    bindings: dict[str, Any],
    assigned: Counter,
    copies: dict[str, tuple[SDFGState, Any]],
) -> tuple[dict[str, Any], Counter]:
    """``bindings`` and ``assigned`` with the scalars of ``copies`` (:func:`loop_copies`) written before ``state`` in
    every iteration of ``loop``."""
    if not copies:
        return bindings, assigned
    before, _ = preceding_chain(state, stop=loop)
    copied = {name: value for name, (writer, value) in copies.items() if writer in before and name not in bindings}
    return {**bindings, **copied}, assigned + Counter(dict.fromkeys(copied, 1))


def stored_accesses(
    state: SDFGState, edge: Any, symbols: SymbolResolver | None = None
) -> list[tuple[subsets.Subset | None, Any, str | None, bool]]:
    """What the store ``edge`` really writes, each with the branch conditions inside the nested SDFG it runs under (or
    ``None``), its write-conflict resolution and whether it is a read-modify-write: the accesses of the nested SDFG
    behind a map exit (one box each), else the subset ``edge`` has on the stored container, ``None`` if unknown."""
    from dace.transformation.interstate.loop_to_map import exact_accesses  # avoid an import loop

    point = tasklet_point_store(state, edge)
    return [(a.subset, a.guard, a.wcr, a.update) for a in exact_accesses(state, edge, symbols) or []] or [
        (edge.data.get_dst_subset(edge, state) if point is None else point, None, edge.data.wcr, False)
    ]


def tasklet_point_store(state: SDFGState, edge: Any) -> subsets.Range | None:
    """The element a Python tasklet stores into a one-dimensional container through ``out[k] = ...``, ``k`` an
    input connector that reads one element ``idx[p]``: ``idx[p]``. ``None`` unless every use of ``out`` is such a
    store and ``k`` is never rebound (``facb[nl] = fac``, qe_vexx_k)."""
    tasklet = edge.src
    if (
        not isinstance(tasklet, nodes.Tasklet)
        or tasklet.language is not dtypes.Language.Python
        or edge.data.wcr is not None
        or edge.data.subset.dims() != 1
    ):
        return None
    code = tasklet.code.code
    tree = ast.Module(body=code if isinstance(code, list) else [code], type_ignores=[])
    stores = [t for s in tree.body if isinstance(s, ast.Assign) for t in s.targets]
    subscripted = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name) and n.value.id == edge.src_conn
    ]
    uses = [n for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == edge.src_conn]
    # Every use of ``out`` is a plain store ``out[k] = ...``, all with one ``k``
    if len(uses) != len(subscripted) or not all(
        any(n is t for t in stores) and isinstance(n.slice, ast.Name) for n in subscripted
    ):
        return None
    keys = list(dict.fromkeys(n.slice.id for n in subscripted))
    if len(keys) != 1:
        return None
    key = keys[0]
    rebound = any(isinstance(n, ast.Name) and n.id == key and isinstance(n.ctx, ast.Store) for n in ast.walk(tree))
    feeds = [e for e in state.in_edges_by_connector(tasklet, key) if not e.data.is_empty()]
    if rebound or len(feeds) != 1 or feeds[0].data.subset.num_elements() != 1:
        return None
    element = symbolic.pystr_to_symbolic(f"{feeds[0].data.data}[{feeds[0].data.subset}]")
    return subsets.Range([(element, element, 1)])


def write_bounds(
    loop: LoopRegion,
    state: SDFGState,
    edge: Any,
    bindings: dict[str, Any],
    assigned: Counter,
    subset: subsets.Subset,
    inner: Any = None,
) -> tuple[list[tuple[Any, Any]], Any] | None:
    """``(box, guard)`` of the store of ``subset`` through ``edge``, ``box`` its ``(lo, hi)`` per dimension, over the
    iterator and names ``loop`` does not assign, else ``None``."""
    box = []
    for rb, re_, stride in subset.ndrange():
        lo = bound_expression(symbolic.pystr_to_symbolic(str(rb)), bindings, assigned)
        hi = bound_expression(symbolic.pystr_to_symbolic(str(re_)), bindings, assigned)
        if lo is None or hi is None:
            return None
        box.append((lo, hi))
    guard = collect_enclosing_conditions(state, stop=loop)
    if guard != UNGUARDED:
        guard = bound_expression(guard, bindings, assigned)
        if guard is None:
            return None
    if inner is not None:
        # The branches inside the nested SDFG the access sits in
        inner = bound_expression(inner, bindings, assigned)
        if inner is not None:
            guard = inner if guard == UNGUARDED else symbolic.pystr_to_symbolic(f"({guard}) and ({inner})")
    # An inner loop repeats the access at the same place, or, when the index steps with its iterator, sweeps the
    # index over the iterator's range: the box spans both ends
    if guard != UNGUARDED and inner_iterators(state, loop) & {str(x) for x in guard.free_symbols}:
        return None
    # A map enclosing the access node varies its parameters within an iteration; treat them as unresolved rather than
    # loop-invariant constants
    anchor = edge.dst if isinstance(edge.dst, nodes.AccessNode) else edge.src
    scope_entry = state.entry_node(anchor)
    map_params: set[str] = set()
    while scope_entry is not None:
        if isinstance(scope_entry, nodes.MapEntry):
            map_params.update(scope_entry.map.params)
        scope_entry = state.entry_node(scope_entry)
    if map_params:
        used = {str(x) for lo, hi in box for e in (lo, hi) for x in e.free_symbols}
        if guard != UNGUARDED:
            used |= {str(x) for x in guard.free_symbols}
        if used & map_params:
            return None
    region = state.parent_graph
    while region is not None and region is not loop:
        if isinstance(region, LoopRegion):
            swept = swept_box(box, region, bindings, assigned)
            if swept is None:
                spanned = spanned_box(box, region, loop, bindings, assigned)
                swept = None if spanned is None else swept_box(spanned, region, bindings, assigned)
            if swept is None:
                return None
            box = swept
        region = region.parent_graph
    return (box, None) if guard == UNGUARDED else (box, guard)


def swept_box(
    box: list[tuple[Any, Any]], inner: LoopRegion, bindings: dict[str, Any], assigned: Counter
) -> list[tuple[Any, Any]] | None:
    """``box`` over every iteration of the inner loop ``inner``: each bound linear in its iterator takes the end of
    the iterator's range that makes it lowest or highest."""
    name = inner.loop_variable
    if not any(name in {str(x) for x in (*lo.free_symbols, *hi.free_symbols)} for lo, hi in box):
        return box
    bounds = loop_analysis.loop_range(inner)
    if bounds is None or bounds[2] != 1:
        return None
    first = bound_expression(symbolic.pystr_to_symbolic(str(bounds[0])), bindings, assigned)
    last = bound_expression(symbolic.pystr_to_symbolic(str(bounds[1])), bindings, assigned)
    if first is None or last is None:
        return None
    iterator = next((x for lo, hi in box for x in (*lo.free_symbols, *hi.free_symbols) if str(x) == name), None)
    swept = []
    for lo, hi in box:
        slopes = [sympy.expand(e).coeff(iterator) for e in (lo, hi)]
        if any(not slope.is_number or (e - slope * iterator).has(iterator) for slope, e in zip(slopes, (lo, hi))):
            return None
        low = lo.subs(iterator, first if slopes[0] >= 0 else last)
        high = hi.subs(iterator, last if slopes[1] >= 0 else first)
        swept.append((low, high))
    return swept


def spanned_box(
    box: list[tuple[Any, Any]], inner: LoopRegion, loop: LoopRegion, bindings: dict[str, Any], assigned: Counter
) -> list[tuple[Any, Any]] | None:
    """``box`` without its reads ``R[k + c]`` of the iterator ``k`` of ``inner``, a loop in the body of ``loop``, where
    ``R`` is an exclusive prefix sum of widths ``w >= 0`` the iteration of ``loop`` takes before ``inner``: ``0 <= R[x]``
    and ``R[x] + w(x) <= Sum(w)`` for every element ``x`` of the scan, which the range of ``inner`` has to stay in."""
    iterator = symbolic.symbol(inner.loop_variable)
    loads = {
        load for bound in box for e in bound for load in e.atoms(symbolic.Subscript) if iterator in load.free_symbols
    }
    bounds = loop_analysis.loop_range(inner)
    if not loads or bounds is None or bounds[2] != 1:
        return None
    chain, _ = preceding_chain(inner, stop=loop)
    spans = {}
    for load in sorted(loads, key=str):
        name = str(load.args[0])
        writer = next((block for block in chain if writes(block, name)), None)
        if len(load.args) != 2 or writes(inner, name) or not isinstance(writer, SDFGState):
            return None
        fact = scan_segments(chain[chain.index(writer) :], writer, name)
        if fact is None or not spans_input(writer, name) or fact.names() & reassigned_since(inner, chain, name):
            return None
        at = {fact.element: load.args[1]}
        exprs = [bounds[0], bounds[1], fact.lo, fact.hi, fact.width]
        exprs = [bound_expression(symbolic.pystr_to_symbolic(str(e)), bindings, assigned) for e in exprs]
        if None in exprs or fact.width.has(sympy.Sum):
            return None
        first, last, lo, hi, width = exprs
        inside = [load.args[1].subs(iterator, first) - lo, hi - load.args[1].subs(iterator, last)]
        if load.args[1].diff(iterator) != 1 or any(sign(symbolic.simplify(e), loop.sdfg.facts()) != 1 for e in inside):
            return None
        spans[load] = bounded_sum(width, fact.element, lo, hi), symbolic.replace_symbols(width, at)
    found = []
    for lo, hi in box:
        for load, (total, width) in spans.items():
            # The read as a symbol, linear with coefficient 1 in the ends it is in
            start = symbolic.symbol("__start")
            lo, hi = (sympy.expand(e.xreplace({load: start})) for e in (lo, hi))
            if any(e.has(start) and (e - start).has(start) for e in (lo, hi)):
                return None
            lo = lo.xreplace({start: sympy.Integer(0)})
            if hi.has(start):
                # Each argument of a maximum is at most the width: the one that takes the iterator out of the bound
                parts = width.args if isinstance(width, sympy.Max) else (width,)
                hi = min((sympy.expand(hi - start + total - part) for part in parts), key=lambda end: end.has(iterator))
        found.append((lo, hi))
    return found


def spans_input(state: SDFGState, name: str) -> bool:
    """Whether the scan ``state`` stores into ``name`` from starts at 0 and stores as many elements as it sums."""
    edge = write_edges(state, name)[0][1]
    scan = edge.src
    if scan.identity not in (None, 0) or any(e.dst_conn == Scan.INIT_CONNECTOR_NAME for e in state.in_edges(scan)):
        return False
    source = next(e for e in state.in_edges(scan) if e.dst_conn == Scan.INPUT_CONNECTOR_NAME).data
    source, target = source.src_subset or source.subset, edge.data.dst_subset or edge.data.subset
    return symbolic.simplify(source.num_elements() - target.num_elements()) == 0


def entry_values(loop: LoopRegion) -> dict[str, Any]:
    """The names assigned on the way to ``loop``, each with the value its nearest assignment on every path gives it,
    while nothing between that assignment and the loop changes what the value reads."""
    chain, _ = preceding_chain(loop)
    values: dict[str, Any] = {}
    changed: set[str] = set()
    for block in [loop, *chain]:
        entering = block.parent_graph.in_edges(block)
        for edge in entering:
            changed |= {name for name in edge.data.assignments if name not in values and len(entering) > 1}
            for name, text in edge.data.assignments.items():
                if name in values or name in changed:
                    continue
                value = symbolic.pystr_to_symbolic(text)
                reads = {str(x) for x in value.free_symbols} | {str(a.args[0]) for a in value.atoms(symbolic.Subscript)}
                if not reads & (changed | set(edge.data.assignments)):
                    values[name] = value
            changed |= set(edge.data.assignments)
        if block is not loop:
            changed |= {dn.data for st in states_of(block) for dn in st.data_nodes() if is_written(st, dn)}
            if not isinstance(block, SDFGState):
                changed |= set(assigned_in(block))
    return values


def resolved_range(loop: LoopRegion, values: dict[str, Any] | None = None) -> tuple[Any, Any, Any] | None:
    """``loop``'s range with each name its bounds read replaced by its value on entry (``values``,
    :func:`entry_values` by default)."""
    bounds = loop_analysis.loop_range(loop)
    if bounds is None:
        return None
    start, end, step = bounds
    mapping = {symbolic.symbol(n): v for n, v in (entry_values(loop) if values is None else values).items()}
    return start.subs(mapping), end.subs(mapping), step


def reassigned_since(block: ControlFlowBlock, chain: list[ControlFlowBlock], name: str) -> set[str]:
    """The symbols assigned between the nearest writer of the container ``name`` in ``chain``, the blocks before
    ``block``, and ``block``: a fact derived from that writer means their values from before."""
    found: set[str] = set()
    for current in [block, *chain]:
        if current is not block:
            if writes(current, name):
                break
            if not isinstance(current, SDFGState):
                found |= set(assigned_in(current))
        for edge in current.parent_graph.in_edges(current):
            found |= set(edge.data.assignments)
    return found


def read_bounds(
    loop: LoopRegion,
    name: str,
    bindings: dict[str, Any],
    assigned: Counter,
    copies: dict[str, tuple[SDFGState, Any]],
    accumulating: bool = False,
) -> list[tuple[list[tuple[Any, Any]], Any]] | None:
    """``(box, guard)`` of every read of ``name`` in ``loop``, as :func:`write_bounds` gives them for stores; ``None`` if
    one cannot be written over the iterator and names ``loop`` does not assign, or a read sits in an interstate edge or
    a header, which has no access node to bound."""
    if name in loop_analysis.control_reads(loop):
        return None
    from dace.transformation.interstate.loop_to_map import exact_accesses  # avoid an import loop

    found = []
    for st in states_of(loop):
        reading = [dn for dn in st.data_nodes() if dn.data == name]
        if not reading:
            continue
        names, counts = bindings_at(loop, st, bindings, assigned, copies)
        for dn in reading:
            for e in st.out_edges(dn):
                if e.data is None or e.data.is_empty():
                    continue
                for subset, inner, update in [(a.subset, a.guard, a.update) for a in exact_accesses(st, e) or []] or [
                    (e.data.get_src_subset(e, st), None, False)
                ]:
                    if accumulating and update:
                        continue
                    read = None if subset is None else write_bounds(loop, st, e, names, counts, subset, inner)
                    if read is None:
                        return None
                    found.append(read)
    return found


def constant_table(sdfg: SDFG, name: str) -> tuple[int, ...] | None:
    """The values of the one-dimensional integer constant ``name`` of ``sdfg`` or an SDFG around it, else ``None``."""
    while sdfg is not None:
        if name in sdfg.constants:
            values = np.asarray(sdfg.constants[name])
            return (
                tuple(int(v) for v in values) if values.ndim == 1 and np.issubdtype(values.dtype, np.integer) else None
            )
        sdfg = sdfg.parent_sdfg
    return None


def runs_at_most_once(loop: LoopRegion, bounds: tuple[Any, Any, Any]) -> bool:
    """Whether ``loop``, of unit stride up or down, provably runs at most once. No two of its iterations exist, so any
    proof that none of them store alike holds for nothing, and a solver verdict on it says nothing about the body."""
    start, end, step = bounds
    if step not in (1, -1):
        return False
    low, high = (end, start) if step == 1 else (start, end)
    relation = symbolic.Relation(symbolic.RelationKind.LE, low, high)
    return symbolic.ask(relation, loop.sdfg.facts()) is symbolic.Truth.TRUE


def conflict_free_under_facts(
    sdfg: SDFG,
    loop: LoopRegion,
    name: str,
    accumulating: bool = False,
    assumed: Iterable[Fact] = (),
    symbols: SymbolResolver | None = None,
) -> list[Fact] | None:
    """The facts under which the solver proves that no two iterations of ``loop`` store into one element of
    ``name``, whose reads of other iterations' stores the solver also excludes (:func:`read_bounds`); ``None`` if there are
    none.

    A store's subset may name symbols the loop binds once per iteration from arrays it does not write
    (``row = perm[r]``); they are replaced by their values, as are the names the loop's bounds read
    (:func:`resolved_range`). The branch conditions guarding a store are kept for both iterations, and every array
    read gets the facts known of it on entry to ``loop`` (:func:`facts_at`), each with the container it holds of.
    Every read of ``name`` is shown clear of the stores of the other iterations in the same way. With ``accumulating``,
    the read-modify-writes of ``name`` are reductions (a WCR the caller will make): they may meet one another, and the
    reads they make of their own element are no reads. ``assumed`` are ``(array, fact)`` pairs a runtime check
    establishes before ``loop``.
    """
    values = entry_values(loop)
    bounds = resolved_range(loop, values)
    if bounds is None or runs_at_most_once(loop, bounds):
        return None
    reads, written = loop.read_and_write_sets()
    edges = write_edges(loop, name)
    if not edges:
        return None
    bindings, assigned = loop_bindings(loop)
    copies = loop_copies(loop, written)
    stores, reductions = [], []
    for state, edge in edges:
        # An index or a branch on a scalar reads the value it was given, when that runs before the store in every
        # iteration
        names, counts = bindings_at(loop, state, bindings, assigned, copies)
        for subset, inner, wcr, update in stored_accesses(state, edge, symbols):
            wcr = wcr or ("update" if accumulating and update else None)
            store = None if subset is None else write_bounds(loop, state, edge, names, counts, subset, inner)
            if store is None or len(store[0]) != len(sdfg.arrays[name].shape):
                return None
            stores.append(store)
            reductions.append(wcr)
    # A read meets a store of another iteration unless the solver shows its box clear of it under both guards: a read at
    # the very subset a store writes is no proof, since another iteration may read it without storing
    seen = read_bounds(loop, name, bindings, assigned, copies, accumulating) if name in reads else []
    if seen is None:
        return None
    # The accesses too are read in the values on entry, where the loop changes nothing such a value reads
    changing = {loop.loop_variable, *assigned, *written}
    entry = {
        n: value
        for n, value in values.items()
        if not changing & {n, *map(str, value.free_symbols), *(str(a.args[0]) for a in value.atoms(symbolic.Subscript))}
    }

    def on_entry(expr: Any) -> Any:
        restated = None if expr is None else bound_expression(expr, entry, Counter())
        return expr if restated is None else restated

    stores, seen = (
        [([(on_entry(lo), on_entry(hi)) for lo, hi in box], on_entry(guard)) for box, guard in accesses]
        for accesses in (stores, seen)
    )
    exprs = [e for box, guard in stores + seen for e in [*(x for lh in box for x in lh), guard] if e is not None]
    exprs += list(bounds[:2])
    arrays = {str(a.args[0]) for e in exprs for a in e.atoms(symbolic.Subscript)}
    # A name the loop writes has another value in the other iteration, a scalar one like an array
    if (arrays | {str(x) for e in exprs for x in e.free_symbols}) & set(written):
        return None
    # A table of compile-time constants (``ConstantTables``) is read as it is, not as an array with facts
    tables = {n: table for n in sorted(arrays) if (table := constant_table(sdfg, n)) is not None}
    # The facts of every array read, each with the container it holds of; shared caches, as one call would hold them
    read = sorted(arrays - tables.keys())
    nonneg = nonnegative_containers(sdfg) if read else None
    bounded = bounded_facts(sdfg) if read else None
    # A fact is written in the symbols of its writer, ``bounds`` in their values: one reassigned since then is another
    # value under the same name
    chain, _ = preceding_chain(loop)
    facts = [
        (array, fact.replaced(values))
        for array in read
        for fact in facts_at(sdfg, loop, [array], nonneg=nonneg, bounded=bounded)
        if not fact.names() & reassigned_since(loop, chain, array)
    ] + [(array, fact) for array, fact in assumed if array in arrays]
    start, end, step = bounds
    # Reductions of one operator combine in any order: only a plain store, or another operator, must stay clear of one
    if len({w for w in reductions if w is not None}) > 1:
        return None
    pairs = [
        (first, second)
        for x, first in enumerate(stores)
        for y, second in enumerate(stores[x:], x)
        if reductions[x] is None or reductions[y] is None
    ]
    pairs += [(read, store) for read in seen for store in stores]
    with canon_stats.timed("z3", sdfg):
        for first, second in pairs:
            if (
                prove_disjoint_under_facts(first, second, loop.loop_variable, start, end, step, facts, tables)
                is not True
            ):
                return None
    return facts


def map_writes_conflict_free(
    state: SDFGState, entry: nodes.MapEntry, writes: dict[str, list[tuple[subsets.Subset, Any]]]
) -> bool:
    """Whether the per-container ``writes`` of the map ``entry`` in ``state`` hit pairwise distinct elements across
    iterations, proven under the data facts holding at ``state``.

    Each write is an outer-namespace subset and its branch guard (or ``None``); returns ``False`` when the map has more
    than one parameter or any pair cannot be proven disjoint (the conservative result).
    """
    if len(entry.map.params) != 1 or len(entry.map.range) != 1:
        return False
    if not writes or any(not found for found in writes.values()):
        return False
    sdfg = state.sdfg
    start, end, step = (symbolic.pystr_to_symbolic(str(bound)) for bound in entry.map.range.ranges[0][:3])
    terms: list[Any] = []
    stores: dict[str, list[tuple[list[tuple[Any, Any]], Any]]] = {}
    for name, accesses in writes.items():
        container = []
        for subset, guard in accesses:
            if not isinstance(subset, subsets.Range):
                return False
            box = []
            for low, high, _ in subset.ndrange():
                lo = symbolic.pystr_to_symbolic(str(low))
                hi = symbolic.pystr_to_symbolic(str(high))
                box.append((lo, hi))
                terms.extend((lo, hi))
            cond = None
            if guard is not None and str(guard) != "True":
                cond = guard if isinstance(guard, sympy.Basic) else symbolic.pystr_to_symbolic(str(guard))
                if not isinstance(cond, sympy.Basic):
                    return False
                terms.append(cond)
            container.append((box, cond))
        stores[name] = container
    arrays = {str(a.args[0]) for e in terms for a in e.atoms(symbolic.Subscript)}
    if arrays & set(writes):
        return False
    tables = {name: table for name in sorted(arrays) if (table := constant_table(sdfg, name)) is not None}
    read = sorted(arrays - tables.keys())
    nonneg = nonnegative_containers(sdfg) if read else None
    bounded = bounded_facts(sdfg) if read else None
    facts = [(array, fact) for array in read for fact in facts_at(sdfg, state, [array], nonneg=nonneg, bounded=bounded)]
    with canon_stats.timed("z3", sdfg):
        for container in stores.values():
            for index, first in enumerate(container):
                for second in container[index:]:
                    if (
                        prove_disjoint_under_facts(first, second, entry.map.params[0], start, end, step, facts, tables)
                        is not True
                    ):
                        return False
    return True


def segment_hypotheses(sdfg: SDFG, loop: LoopRegion, name: str, symbols: SymbolResolver | None = None) -> list[Fact]:
    """The disjoint-segments ``ORDER`` facts that would make the stores of ``loop`` into ``name`` own a segment each, each
    with the table it holds of: for a store box ``[T[e] + a, T[e] + b]`` of an iteration, with ``T`` a one-dimensional
    container the loop does not write, segments of width ``b + 1`` over all of ``T``
    (``fv[box_offsets[l] : box_offsets[l] + ppb] += ...``). A width that varies with the iteration, or a point store,
    gives none. Nothing here is proven: the caller proves under the fact and checks it at run time."""
    bindings, assigned = loop_bindings(loop)
    written = set(loop.read_and_write_sets()[1])
    copies = loop_copies(loop, written)
    found: list[Fact] = []
    for state, edge in write_edges(loop, name):
        known, counts = bindings_at(loop, state, bindings, assigned, copies)
        for subset, inner, *unused in stored_accesses(state, edge, symbols):
            store = None if subset is None else write_bounds(loop, state, edge, known, counts, subset, inner)
            for lo, hi in store[0] if store is not None else ():
                for load in sorted(lo.atoms(symbolic.Subscript), key=str):
                    table = str(load.args[0])
                    desc = sdfg.arrays.get(table)
                    if desc is None or table in written or len(desc.shape) != 1 or len(load.args) != 2:
                        continue
                    width = symbolic.simplify(hi - load + 1)
                    names = {str(x) for x in width.free_symbols}
                    # A point store (width 1) is a scatter: the injectivity guards own it, an ascending check would
                    # serialize every unsorted index.
                    if (
                        (width.is_number and width <= 1)
                        or width.atoms(symbolic.Subscript)
                        or loop.loop_variable in names
                        or names & assigned.keys()
                        # A bare container name is a data read, which a fact cannot name as a symbol
                        or names & sdfg.arrays.keys()
                    ):
                        continue
                    last = symbolic.pystr_to_symbolic(f"({desc.shape[0]}) - 1")
                    zero = symbolic.pystr_to_symbolic("0")
                    fact = (
                        table,
                        symbolic.Premise(
                            FactKind.ORDER,
                            zero,
                            last,
                            width=width,
                            source=symbolic.PremiseSource.INFERRED,
                            origin="guarded",
                        ),
                    )
                    if fact not in found:
                        found.append(fact)
    return found


def fact_axioms(facts: Iterable[Fact], arrays: dict[str, Any], terms: list[Any], sym_cache: dict[str, Any]) -> list:
    """The instances of each fact over the array reads appearing in ``terms``."""
    reads: dict[str, list[Any]] = {}
    for term in terms:
        smt_dependence.selects(term, reads)
    axioms = []
    for array, fact in facts:
        if array not in reads:
            continue
        arr = z3.Array(array, z3.IntSort(), z3.IntSort())
        idx = list({x.sexpr(): x for x in reads[array]}.values())
        bound = [
            None if b is None else smt_dependence._sympy_to_z3(symbolic.pystr_to_symbolic(str(b)), sym_cache, arrays)
            for b in (fact.lo, fact.hi, None if fact.element is not None else fact.width)
        ]
        if any(b is not None and not z3.is_int(b) for b in bound):
            continue
        lo, hi, width = bound
        if fact.is_distinct(DistinctGroup.ROW):
            axioms += row_injective_axioms(array, terms)
            continue
        if fact.is_distinct(DistinctGroup.COLUMN):
            axioms += column_injective_axioms(array, terms)
            continue
        if fact.is_distinct(DistinctGroup.SEGMENT):
            if fact.segments not in reads:
                continue
            seg = z3.Array(fact.segments, z3.IntSort(), z3.IntSort())
            rows = list({r.sexpr(): r for r in reads[fact.segments]}.values())
            for x in idx:
                for y in idx:
                    if x is y:
                        continue
                    for r in rows:
                        inside = z3.And(seg[r] <= x, x < seg[r + 1], seg[r] <= y, y < seg[r + 1])
                        axioms.append(z3.Implies(z3.And(x != y, inside), arr[x] != arr[y]))
            continue
        if fact.is_distinct(DistinctGroup.COLOR):
            if fact.segments not in reads:
                continue
            other = z3.Array(fact.segments, z3.IntSort(), z3.IntSort())
            # The fact is universal, so any index term may instantiate it: the reads of either array
            terms_at = list({x.sexpr(): x for x in idx + reads[fact.segments]}.values())
            axioms += [
                z3.Implies(x != y, z3.Or(arr[x] != arr[y], other[x] != other[y]))
                for x in terms_at
                for y in terms_at
                if x is not y
            ]
            continue
        for x in idx:
            ax = arr[x]
            if fact.kind is FactKind.BOUND:
                above = None if lo is None else (lo < ax if fact.strict else lo <= ax)
                axioms += [c for c in (above is None or above, hi is None or ax <= hi) if c is not True]
            elif fact.is_distinct(DistinctGroup.ALL) and lo is not None:
                inside = z3.And(lo <= ax, ax <= hi)
                axioms.append(inside if fact.sentinel is None else z3.Or(ax == fact.sentinel, inside))
            for y in idx:
                if x is y:
                    continue
                ay = arr[y]
                if fact.is_distinct(DistinctGroup.ALL):
                    premise = x != y if fact.sentinel is None else z3.And(x != y, ax != fact.sentinel)
                    axioms.append(z3.Implies(premise, ax != ay))
                elif fact.is_distinct(DistinctGroup.SPAN):
                    axioms.append(z3.Implies(z3.And(lo <= x, x < y, y <= hi), ax != ay))
                elif fact.kind is FactKind.ORDER:
                    span = width if fact.element is None else smt_dependence.segment_width(fact, x, sym_cache, arrays)
                    if span is None:
                        continue
                    ordered = [x < y] + [c for c in (lo is None or lo <= x, hi is None or y <= hi) if c is not True]
                    axioms.append(z3.Implies(z3.And(*ordered), ax + span <= ay))
    return axioms


def element_reads(name: str, terms: list[Any]) -> list[tuple[Any, list[Any]]]:
    """Every read of one element of ``name``, a container of two or more dimensions, in ``terms``, with its indices. A
    read with fewer indices is a row, which no premise compares."""
    reads: dict[str, tuple[Any, list[Any]]] = {}
    pending = list(terms)
    while pending:
        term = pending.pop()
        if z3.is_quantifier(term):
            continue  # the index is bound in the summand, no term of the query
        pending += term.children()
        if not (z3.is_select(term) and z3.is_int(term)):
            continue
        root, indices = term, []
        while z3.is_select(root):
            indices.insert(0, root.arg(1))
            root = root.arg(0)
        if str(root) == name and len(indices) > 1:
            reads.setdefault(term.sexpr(), (term, indices))
    return list(reads.values())


def row_injective_axioms(name: str, terms: list[Any]) -> list:
    """``A[r][x] != A[r][y]`` for ``x != y``, over every pair of reads ``A[r][x]`` in ``terms``; ``r`` stands for all
    indices before the last."""
    return [
        z3.Implies(z3.And(*[r == s for r, s in zip(first[:-1], second[:-1])], first[-1] != second[-1]), a != b)
        for (a, first), (b, second) in itertools.combinations(element_reads(name, terms), 2)
    ]


def column_injective_axioms(name: str, terms: list[Any]) -> list:
    """``A[x][c] != A[y][c]`` for ``x != y``, over every pair of two-dimensional reads ``A[x][c]`` in ``terms``."""
    return [
        z3.Implies(z3.And(first[1] == second[1], first[0] != second[0]), a != b)
        for (a, first), (b, second) in itertools.combinations(element_reads(name, terms), 2)
    ]


def prove_disjoint_under_facts(
    first: tuple[list[tuple[Any, Any]], Any],
    second: tuple[list[tuple[Any, Any]], Any],
    itervar: str,
    start: Any,
    end: Any,
    step: Any,
    facts: Iterable[Fact],
    tables: dict[str, tuple[int, ...]] | None = None,
) -> bool | None:
    """Whether a store ``first`` of one iteration and a store ``second`` of another, each ``(box, guard)`` and each
    passing its guard, write disjoint boxes, given ``facts`` about the arrays they and the loop bounds read and the
    ``tables`` of constants they read, which hold exactly their values."""
    sym_cache: dict[str, Any] = {}
    arrays: dict[str, Any] = {}
    sides = []
    for iteration, (box, guard) in (("1", first), ("2", second)):
        i = smt_dependence.iteration_copy(itervar, iteration)
        sym_cache[itervar] = i
        dims = [
            (smt_dependence._sympy_to_z3(lo, sym_cache, arrays), smt_dependence._sympy_to_z3(hi, sym_cache, arrays))
            for lo, hi in box
        ]
        cond = True if guard is None else smt_dependence._bool_to_z3(guard, sym_cache, arrays)
        domain = smt_dependence._iter_bounds(i, start, end, step)
        if cond is None or not domain or any(x is None or not z3.is_int(x) for lh in dims for x in lh):
            return None
        sides.append((i, dims, cond, domain))
    del sym_cache[itervar]
    (i1, d1, c1, b1), (i2, d2, c2, b2) = sides
    conds = [c for c in (c1, c2) if c is not True]
    terms = [x for lh in d1 + d2 for x in lh] + conds + list(b1) + list(b2)
    axioms = fact_axioms(facts, arrays, terms, sym_cache)
    reads: dict[str, list[Any]] = {}
    for term in terms:
        smt_dependence.selects(term, reads)
    for name, values in (tables or {}).items():
        table = smt_dependence.table_term(values)
        for x in reads.get(name, ()):
            axioms += [0 <= x, x < len(values), z3.Select(arrays[name], x) == z3.Select(table, x)]
    overlap = z3.And(*(z3.And(lo1 <= hi2, lo2 <= hi1) for (lo1, hi1), (lo2, hi2) in zip(d1, d2)))
    antecedent = z3.And(i1 != i2, *b1, *b2, *conds, *axioms)
    return smt_dependence.prove_unsat(antecedent, z3.Not(overlap))


def scalar_like(desc: dt.Data | None) -> bool:
    """Whether ``desc`` is a ``Scalar`` or a one-element ``Array`` of shape ``(1,)``."""
    return isinstance(desc, dt.Scalar) or (isinstance(desc, dt.Array) and tuple(desc.shape) == (1,))
