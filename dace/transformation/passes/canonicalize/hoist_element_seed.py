# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The constant a map body seeds its own output element with is a fill before the map.

``map i: { X[e(i)] = c; ...; X[e(i)] op= f(i, j) }`` becomes ``map i: X[e(i)] = c`` followed by
``map i: { ...; X[e(i)] op= f(i, j) }``: ICON velocity's per-block CFL maximum ``vcflmax(jb) = 0`` before the levels
fold into it. The body then only accumulates into its element, and the seed is one map over the blocks rather than
one store per block, between the body's kernels.

The rewrite keeps every value: the body is a nested SDFG that touches ``X`` in the seed's state only, after the
seed, and runs that state on every path; ``X`` is no input of it, and the map writes ``X`` at ``e(i)`` only, so no
iteration reads another's element.
"""

import ast
import copy
from typing import Any

from dace import SDFG, data, subsets
from dace.memlet import Memlet
from dace.sdfg import nodes
from dace.sdfg.analysis import cfg
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import ConditionalBlock, LoopRegion, SDFGState
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.canonicalize.annotate_loop_kinds import as_outer
from dace.transformation.passes.canonicalize.forward_map_sum_to_element import tasklet_assignment
from dace.transformation.transformation import explicit_cf_compatible


def constant_seed(state: SDFGState, node: nodes.AccessNode) -> str | None:
    """The literal an input-free tasklet stores into ``node``, its only producer, which feeds nothing; else None."""
    if state.in_degree(node) != 1 or any(not e.data.is_empty() for e in state.out_edges(node)):
        return None
    seed = state.in_edges(node)[0].src
    if not isinstance(seed, nodes.Tasklet) or state.out_degree(seed) != 1:
        return None
    if any(not e.data.is_empty() for e in state.in_edges(seed)):
        return None
    value = tasklet_assignment(seed)
    if value is None:
        return None
    try:
        literal = ast.literal_eval(value)
    except ValueError:
        return None
    return repr(literal) if isinstance(literal, (int, float)) else None


def touched_only_in(nested: SDFG, name: str, state: SDFGState) -> bool:
    """Whether ``state`` holds every access of ``name`` in ``nested``, and runs once on every path through it."""
    if state.parent_graph is not nested:
        return False
    if any(n.data == name for s in nested.states() if s is not state for n in s.data_nodes()):
        return False
    for edge in nested.all_interstate_edges(recursive=True):
        if name in edge.data.free_symbols:
            return False
    for block in nested.all_control_flow_blocks(recursive=True):
        if isinstance(block, (ConditionalBlock, LoopRegion)) and any(
            m.data == name for m in block.get_meta_read_memlets()
        ):
            return False
    dominators = cfg.all_dominators(nested)
    return all(sink is state or state in dominators[sink] for sink in nested.sink_nodes())


def hoist(state: SDFGState, entry: nodes.MapEntry, call: nodes.NestedSDFG) -> bool:
    """Hoist one constant seed of ``call``'s outputs out of the map ``entry``; whether it did."""
    nested = call.sdfg
    for out in state.out_edges(call):
        name = out.src_conn
        if out.data.is_empty() or name in call.in_connectors or out.dst is not state.exit_node(entry):
            continue
        outer_name = out.data.data
        inner, outer = nested.arrays[name], state.sdfg.arrays[outer_name]
        if isinstance(inner, data.View) or list(inner.shape) != list(outer.shape):
            continue
        # The map alone writes the container, and every other access of it in the state follows the map
        exit_node = state.exit_node(entry)
        if any(e is not out and e.data.data == outer_name for e in state.in_edges(exit_node)):
            continue
        after = set(state.bfs_nodes(exit_node))
        if any(n.data == outer_name and n not in after for n in state.data_nodes()):
            continue
        for body in nested.states():
            for node in body.data_nodes():
                value = constant_seed(body, node) if node.data == name else None
                if value is None or not touched_only_in(nested, name, body):
                    continue
                # Every other access of the element follows the seed
                if any(n.data == name and n is not node and n not in body.bfs_nodes(node) for n in body.data_nodes()):
                    continue
                write = body.in_edges(node)[0]
                element = as_outer(write.data.get_dst_subset(write, body), call.symbol_mapping)
                if element.num_elements() != 1 or str(element) != str(out.data.subset):
                    continue
                fill(state, entry, outer_name, element, value)
                body.remove_nodes_from([write.src, node])
                accumulate(state, out, body, name)
                return True
    return False


def fill(state: SDFGState, entry: nodes.MapEntry, name: str, element: subsets.Range, value: str) -> None:
    """Store ``value`` into ``name[element]`` over ``entry``'s range, before ``entry``."""
    ranges = {param: copy.deepcopy(rng) for param, rng in zip(entry.map.params, entry.map.range.ranges)}
    fill_exit = state.add_mapped_tasklet(
        f"{name}_seed",
        ranges,
        {},
        f"__out = {value}",
        {"__out": Memlet(data=name, subset=copy.deepcopy(element))},
        external_edges=True,
    )[2]
    filled = state.out_edges(fill_exit)[0].dst
    state.add_nedge(filled, entry, Memlet())


def accumulate(state: SDFGState, out: MultiConnectorEdge[Memlet], body: SDFGState, name: str) -> None:
    """Give the map's write of the element the operator every remaining write in ``body`` accumulates with."""
    writes = [e for n in body.data_nodes() if n.data == name for e in body.in_edges(n) if not e.data.is_empty()]
    operators = {e.data.wcr for e in writes}
    if len(operators) != 1 or None in operators:
        return
    wcr = operators.pop()
    for tree in state.memlet_tree(out).root().traverse_children(include_self=True):
        tree.edge.data.wcr = wcr


class HoistElementSeed(ppl.Pass):
    """Hoist the constant a map's nested body seeds its output element with into a fill map (module docstring)."""

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes | ppl.Modifies.Edges | ppl.Modifies.Memlets | ppl.Modifies.Scopes

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return modified & ppl.Modifies.Nodes

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        hoisted = 0
        for sd in sdfg.all_sdfgs_recursive():
            for state in sd.states():
                scope = state.scope_dict()
                for call in [n for n in state.nodes() if isinstance(n, nodes.NestedSDFG)]:
                    entry = scope[call]
                    if isinstance(entry, nodes.MapEntry) and scope[entry] is None and hoist(state, entry, call):
                        hoisted += 1
        return hoisted or None


explicit_cf_compatible(HoistElementSeed)
