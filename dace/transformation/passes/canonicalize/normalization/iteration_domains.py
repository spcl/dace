# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""One iteration-domain spelling: negative strides flipped positive, hand-unrolled lanes re-rolled, hand tiling
collapsed, and begins rebased to 0 keeping the stride."""

from collections.abc import Iterable
from typing import Any

import dace
from dace import SDFG, properties, subsets
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.replace import replace_properties_dict
from dace.sdfg.state import AbstractControlFlowRegion, LoopRegion
from dace.symbolic import integral_index_expression, pystr_to_symbolic, symstr
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.passes.analysis import loop_analysis, map_scope
from dace.transformation.passes.canonicalize.normalization.normalize_negative_stride import NormalizeNegativeStride
from dace.transformation.passes.canonicalize.normalization.substitute_iterator import replace_iterator
from dace.transformation.passes.canonicalize.reroll_unrolled_loops import RerollUnrolledLoops
from dace.transformation.passes.canonicalize.untile_loops import UntileLoops
from dace.transformation.passes.offset_loop_and_maps import add_to_rhs, tasklets_assign


def rebinds_params(node_list: Iterable[nodes.Node], params: dict[str, None]) -> bool:
    """Whether a NestedSDFG under ``node_list`` binds a shifted parameter to a differently named inner symbol."""
    for node in node_list:
        if not isinstance(node, nodes.NestedSDFG):
            continue
        for inner, outer in node.symbol_mapping.items():
            if str(inner) == str(outer):
                continue
            outer_symbols = (str(s) for s in pystr_to_symbolic(str(outer)).free_symbols)
            if str(inner) in params or any(s in params for s in outer_symbols):
                return True
        # Every binding is the identity, so the same names carry through -- keep checking down.
        if rebinds_params([n for state in node.sdfg.states() for n in state.nodes()], params):
            return True
    return False


def descriptors_are_scope_local(node_list: Iterable[nodes.Node], sdfg: SDFG, repldict: dict[str, str]) -> bool:
    scope_nodes = dict.fromkeys(node_list)
    dependent = dict.fromkeys(
        node.data
        for node in scope_nodes
        if isinstance(node, nodes.AccessNode)
        and sdfg.arrays[node.data].transient
        and not repldict.keys().isdisjoint(str(symbol) for symbol in sdfg.arrays[node.data].free_symbols)
    )
    return all(
        node in scope_nodes
        for block in sdfg.all_control_flow_blocks(recursive=True)
        if isinstance(block, dace.SDFGState)
        for node in block.data_nodes()
        if node.data in dependent
    )


def shift_data_descriptors(node_list: Iterable[nodes.Node], sdfg: SDFG, repldict: dict[str, str]) -> None:
    nodes_in_scope = list(node_list)
    accessed = dict.fromkeys(n.data for n in nodes_in_scope if isinstance(n, nodes.AccessNode))
    for name in accessed:
        desc = sdfg.arrays[name]
        if desc.transient and not repldict.keys().isdisjoint(str(s) for s in desc.free_symbols):
            replace_properties_dict(desc, repldict, sdfg=sdfg)
    for node in nodes_in_scope:
        if isinstance(node, nodes.NestedSDFG):
            shift_data_descriptors([n for state in node.sdfg.states() for n in state.nodes()], node.sdfg, repldict)


def rebase_iteration_origins(sdfg: SDFG) -> int:
    """Rebase every Map/LoopRegion begin to 0 (recursively), keeping stride; return the rebase count."""
    # Every symbol whose value varies in the program: iterators and interstate-assigned symbols
    varying: dict[str, None] = {}
    for region in sdfg.all_control_flow_regions(recursive=True):
        if isinstance(region, LoopRegion) and region.loop_variable:
            varying[region.loop_variable] = None
        for edge in region.edges():
            varying.update(dict.fromkeys(edge.data.assignments))
    for node, owner in sdfg.all_nodes_recursive():
        if isinstance(node, nodes.MapEntry):
            varying.update(dict.fromkeys(node.map.params))
            varying.update(dict.fromkeys(node.in_connectors))
    return visit_region(sdfg, varying)


def visit_region(region: AbstractControlFlowRegion, varying: dict[str, None]) -> int:
    """Visit every block of ``region`` in order, rebasing a LoopRegion before anything it contains."""
    rebased = 0
    for block in region.nodes():
        if isinstance(block, LoopRegion):
            rebased += rebase_loop(block, varying) + visit_region(block, varying)
        elif isinstance(block, AbstractControlFlowRegion):
            # ``ConditionalBlock.nodes()`` are its branch bodies, so this covers both.
            rebased += visit_region(block, varying)
        elif isinstance(block, dace.SDFGState):
            rebased += visit_state(block, varying)
    return rebased


def visit_state(state: dace.SDFGState, varying: dict[str, None]) -> int:
    """Visit one state's Maps outermost scope first, then the SDFGs nested in them."""
    # Materialized once: rebasing re-attaches edges, which invalidates the state's cached
    # scope tree, but node membership (all this walk needs) cannot change under it.
    children = {scope: list(scope_nodes) for scope, scope_nodes in state.scope_children().items()}
    rebased = 0
    level: list[nodes.Node | None] = [None]
    while level:
        deeper: list[nodes.Node] = []
        for scope in level:
            for node in children[scope]:
                if isinstance(node, nodes.MapEntry):
                    rebased += rebase_map(state, node, varying)
                elif isinstance(node, nodes.NestedSDFG):
                    rebased += visit_region(node.sdfg, varying)
                if node in children:  # a scope entry of any kind -- its children come next
                    deeper.append(node)
        level = deeper
    return rebased


def rebase_map(state: dace.SDFGState, entry: nodes.MapEntry, varying: dict[str, None]) -> int:
    """Rebase every non-zero-begin dimension of ``entry``'s map, keeping its stride."""
    new_ranges = list(entry.map.range.ranges)
    repldict: dict[str, str] = {}
    for i, (param, (begin, end, stride)) in enumerate(zip(entry.map.params, entry.map.range.ranges)):
        if begin == 0 or varies(begin, varying):
            continue
        if not all(integral_index_expression(bound) for bound in (begin, end)):
            return 0  # a true division (``(n + 255) / 256``) is no integer bound to shift
        new_ranges[i] = (0, end - begin, stride)
        repldict[str(param)] = f"({param} + ({symstr(begin)}))"
    if not repldict:
        return 0

    # Scope membership, not a reachability walk: ``all_nodes_between`` returns EMPTY as soon as the
    # scope holds one node with no out-edge (a write-only scratch scalar), and the rebase would then
    # shift the map range while substituting the shift into nothing -- every body read off by ``begin``.
    scope_nodes = map_scope.map_body_nodes(state, entry)
    if (
        rebinds_params(scope_nodes, repldict)
        or tasklets_assign(scope_nodes, repldict)
        or not descriptors_are_scope_local(scope_nodes, state.sdfg, repldict)
    ):
        return 0  # refuse before touching anything

    entry.map.range = subsets.Range(new_ranges)
    for param, replacement in repldict.items():
        replace_iterator(entry, state, param, pystr_to_symbolic(replacement))
    shift_data_descriptors(scope_nodes, state.sdfg, repldict)
    return 1


def varies(begin: Any, varying: dict[str, None]) -> bool:
    """Whether an iterator, a dynamic map input or an interstate-assigned symbol appears in ``begin``."""
    return any(str(sym) in varying for sym in pystr_to_symbolic(begin).free_symbols)


def rebase_loop(loop: LoopRegion, varying: dict[str, None]) -> int:
    """Rebase ``loop``'s counter to 0, keeping its stride."""
    var = loop.loop_variable
    if not var or loop.init_statement is None or loop.loop_condition is None or loop.update_statement is None:
        return 0
    start = loop_analysis.get_init_assignment(loop)
    if start is None or start == 0 or varies(start, varying):
        return 0
    end = loop_analysis.get_loop_end(loop)
    if end is None or loop_analysis.get_loop_stride(loop) is None:
        return 0
    # ``i < (n + 255) / 256 + 1`` is C integer division; rewritten, it folds to ``int_floor(n, 256) + 255.0 / 256``
    if not integral_index_expression(pystr_to_symbolic(start)) or not integral_index_expression(end):
        return 0
    # The body would read ``var + start`` with the CURRENT start, not the one the loop began at
    if loop_analysis.body_writes(loop, start):
        return 0
    try:
        new_condition = add_to_rhs(loop.loop_condition.as_string, -start)
    except (ValueError, SyntaxError, TypeError):
        return 0

    repldict = {str(var): f"({var} + ({symstr(start)}))"}
    body_nodes = [n for state in loop.states() for n in state.nodes()]
    if (
        rebinds_params(body_nodes, dict.fromkeys([str(var)]))
        or tasklets_assign(body_nodes, [str(var)])
        or not descriptors_are_scope_local(body_nodes, loop.sdfg, repldict)
    ):
        return 0  # refuse before touching anything

    loop.init_statement = CodeBlock(f"{var} = 0")
    loop.loop_condition = CodeBlock(new_condition)
    # ``replace_iterator`` never touches the rooted region's own header, so the header just set stands.
    replace_iterator(loop, None, str(var), pystr_to_symbolic(repldict[str(var)]))
    shift_data_descriptors(body_nodes, loop.sdfg, repldict)
    return 1


@properties.make_properties
@transformation.explicit_cf_compatible
class NormalizeIterationDomains(ppl.Pass):
    """Negative strides positive, hand-unrolled lanes re-rolled, hand tiling collapsed, begins at 0."""

    CATEGORY: str = "Canonicalization"

    normalize_origin = properties.Property(
        dtype=bool, default=True, desc="Rebase begins to 0 while keeping the stride (the origin unit)."
    )

    def __init__(self, normalize_origin: bool = True) -> None:
        super().__init__()
        self.normalize_origin = normalize_origin

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """Run the iteration-domain units in order; ``None`` when none rewrote."""
        rewritten = 0
        for unit in (NormalizeNegativeStride(), RerollUnrolledLoops(), UntileLoops()):
            rewritten += unit.apply_pass(sdfg, {}) or 0
        if self.normalize_origin:
            rewritten += rebase_iteration_origins(sdfg)
        return rewritten or None
