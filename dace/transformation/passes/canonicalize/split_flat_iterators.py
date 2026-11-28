# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Split the iterator of a flat View so the View takes its array's shape and RemoveViews reads the array affinely."""

from typing import Any

import sympy

from dace import SDFG, SDFGState, data, properties, subsets, symbolic
from dace.ordered import OrderedSet
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.replace import replace_dict
from dace.sdfg.state import ConditionalBlock, LoopRegion
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.passes.analysis import loop_analysis

#: A split iterator: the map entry or loop that binds it, and its name.
Scope = tuple[nodes.MapEntry | LoopRegion, str]
#: A memlet side that names the View: the memlet, whether it is its ``subset`` (else ``other_subset``), and the
#: iterator it is indexed by (None: the whole View).
Access = tuple[Any, bool, Scope | None]


def side(memlet: Any, on_subset: bool) -> subsets.Range | None:
    return memlet.subset if on_subset else memlet.other_subset


def is_whole(subset: subsets.Range | None, shape: tuple) -> bool:
    return subset is not None and all(
        symbolic.equal(b, 0, is_length=False) is True and symbolic.equal(e, n - 1, is_length=False) is True and s == 1
        for (b, e, s), n in zip(subset.ranges, shape)
    )


def enclosing_scope(state: SDFGState, node: nodes.Node, name: str, size: Any) -> Scope | None:
    """The map or loop around ``node`` that binds ``name`` to ``0:size`` in unit steps, or None."""
    sdict = state.scope_dict()
    entry = sdict[node]
    while entry is not None:
        if isinstance(entry, nodes.MapEntry) and name in entry.map.params:
            b, e, s = entry.map.range.ranges[entry.map.params.index(name)]
            whole = (
                symbolic.equal(b, 0, is_length=False) is True
                and symbolic.equal(e, size - 1, is_length=False) is True
                and s == 1
            )
            return (entry, name) if whole else None
        entry = sdict[entry]
    block = state
    while not isinstance(block, SDFG):
        block = block.parent_graph
        if isinstance(block, LoopRegion) and block.loop_variable == name:
            whole = symbolic.equal(loop_analysis.get_init_assignment(block), 0, is_length=False) is True
            whole = whole and symbolic.equal(loop_analysis.get_loop_end(block), size - 1, is_length=False) is True
            whole = whole and symbolic.equal(loop_analysis.get_loop_stride(block), 1, is_length=False) is True
            whole = whole and not block.inverted and loop_analysis.fixed_iteration_space(block)
            ok = whole and not loop_analysis.counter_used_outside_loop(name, block, state.sdfg)
            return (block, name) if ok else None
    return None


def view_accesses(sdfg: SDFG, name: str) -> tuple[Any, Any, list[Access]] | None:
    """``(P, Q, accesses)`` when every access of View ``name`` reads or writes a whole C-contiguous ``(P, Q)`` array
    as ``(P*Q,)``, and is either whole on a map boundary or a single element at a ``0:P*Q`` iterator, else None."""
    vdesc = sdfg.arrays[name]
    if len(vdesc.shape) != 1 or vdesc.strides[0] != 1:
        return None
    size = vdesc.shape[0]
    shape: tuple | None = None
    accesses: list[Access] = []
    for state in sdfg.states():
        for node in state.data_nodes():
            if node.data != name:
                continue
            view_edge = sdutil.get_view_edge(state, node)
            if view_edge is None:
                return None
            reads = view_edge.dst is node
            viewed = view_edge.src if reads else view_edge.dst
            if not isinstance(viewed, nodes.AccessNode) or isinstance(viewed.desc(sdfg), data.View):
                return None
            adesc = viewed.desc(sdfg)
            ashape = tuple(adesc.shape)
            if len(ashape) != 2 or adesc.strides[1] != 1 or symbolic.equal(adesc.strides[0], ashape[1]) is not True:
                return None
            if symbolic.equal(ashape[0] * ashape[1], size) is not True:
                return None
            if shape is not None and any(symbolic.equal(x, y) is not True for x, y in zip(shape, ashape)):
                return None
            shape = ashape
            memlet = view_edge.data
            on_array = memlet.data == viewed.data
            if not is_whole(side(memlet, on_array), ashape):
                return None
            if side(memlet, not on_array) is not None:
                accesses.append((memlet, not on_array, None))
            for edge in state.out_edges(node) if reads else state.in_edges(node):
                if edge is view_edge or edge.data.is_empty():
                    continue
                for tree_edge in state.memlet_tree(edge):
                    access = element_access(state, tree_edge, name, size, reads)
                    if access is None:
                        return None
                    accesses.append(access)
    return (shape[0], shape[1], accesses) if shape is not None else None


def element_access(state: SDFGState, edge: Any, name: str, size: Any, reads: bool) -> Access | None:
    """The View side of ``edge``: whole on a map boundary, or one element at a splittable iterator."""
    memlet = edge.data
    on_subset = memlet.data == name
    subset = side(memlet, on_subset)
    inner = edge.dst if reads else edge.src
    if subset is None:
        return None
    if isinstance(inner, (nodes.MapEntry, nodes.MapExit)) and is_whole(subset, (size,)):
        return (memlet, on_subset, None)
    if not isinstance(inner, (nodes.MapEntry, nodes.MapExit, nodes.Tasklet, nodes.AccessNode)):
        return None
    ((b, e, step),) = subset.ranges
    if b != e or not isinstance(b, sympy.Symbol):
        return None
    scope = enclosing_scope(state, inner, b.name, size)
    return (memlet, on_subset, scope) if scope is not None else None


@properties.make_properties
@transformation.explicit_cf_compatible
class SplitFlatIterators(ppl.Pass):
    """Split an iterator ``it`` over ``0:P*Q`` that indexes a flat View ``V`` of a C-contiguous ``(P, Q)`` array into
    ``p`` over ``0:P`` and ``q`` over ``0:Q`` (``it = p*Q + q``), and give ``V`` the array's shape: RemoveViews then
    reads ``A[p, q]`` where ``A[it // Q, it % Q]`` would divide by a run-time ``Q`` per access."""

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Descriptors | ppl.Modifies.Memlets | ppl.Modifies.Scopes | ppl.Modifies.CFG

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & (ppl.Modifies.Descriptors | ppl.Modifies.Scopes | ppl.Modifies.CFG))

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """:returns: how many Views took their array's shape, or None."""
        done = sum(self.apply_to(sd) for sd in sdfg.all_sdfgs_recursive())
        return done or None

    def apply_to(self, sdfg: SDFG) -> int:
        named = control_flow_names(sdfg)
        plans: dict[str, tuple[Any, Any, list[Access]]] = {}
        for name, desc in sdfg.arrays.items():
            if isinstance(desc, data.View) and name not in named:
                plan = view_accesses(sdfg, name)
                if plan is not None:
                    plans[name] = plan
        # One split per iterator: a View that asks another one's iterator for different factors keeps its shape
        factors: dict[Scope, tuple[Any, Any]] = {}
        clash: dict[str, None] = {}
        for name, (p_size, q_size, accesses) in plans.items():
            for node, edge, scope in accesses:
                if scope is None:
                    continue
                other = factors.setdefault(scope, (p_size, q_size))
                if any(symbolic.equal(x, y) is not True for x, y in zip(other, (p_size, q_size))):
                    clash.update(dict.fromkeys(n for n, plan in plans.items() if any(a[2] == scope for a in plan[2])))
        for name in clash:
            del plans[name]
        splits: dict[Scope, tuple[Any, Any, str, str]] = {}
        for name, (p_size, q_size, accesses) in plans.items():
            for memlet, on_subset, scope in accesses:
                if scope is not None and scope not in splits:
                    it = scope[1]
                    splits[scope] = (p_size, q_size, sdfg.find_new_symbol(f"{it}_p"), sdfg.find_new_symbol(f"{it}_q"))
                if scope is None:
                    index = [(0, p_size - 1, 1), (0, q_size - 1, 1)]
                else:
                    p, q = (symbolic.symbol(n) for n in splits[scope][2:])
                    index = [(p, p, 1), (q, q, 1)]
                if on_subset:
                    memlet.subset = subsets.Range(index)
                else:
                    memlet.other_subset = subsets.Range(index)
            vdesc = sdfg.arrays[name]
            vdesc.set_shape((p_size, q_size), strides=(q_size, 1), total_size=vdesc.total_size, offset=(0, 0))
        for (owner, it), (p_size, q_size, p, q) in splits.items():
            split_iterator(sdfg, owner, it, p_size, q_size, p, q)
        return len(plans)


def control_flow_names(sdfg: SDFG) -> OrderedSet[str]:
    """Every name an interstate edge, loop header or branch condition of ``sdfg`` reads."""
    names: OrderedSet[str] = OrderedSet()
    for cfg in sdfg.all_control_flow_regions():
        for edge in cfg.edges():
            names.update(edge.data.read_symbols())
        if isinstance(cfg, LoopRegion):
            codes = (cfg.init_statement, cfg.loop_condition, cfg.update_statement)
            names.update(n for code in codes if code is not None for n in code.get_free_symbols())
        if isinstance(cfg, ConditionalBlock):
            names.update(n for cond, branch in cfg.branches if cond is not None for n in cond.get_free_symbols())
    return names


def split_iterator(sdfg: SDFG, owner: Any, it: str, p_size: Any, q_size: Any, p: str, q: str) -> None:
    """Rebind ``it`` of ``owner`` (a map entry or loop) to ``p*Q + q``: two map dimensions or a loop nest."""
    value = symbolic.symbol(p) * q_size + symbolic.symbol(q)
    repl, symrepl = {it: symbolic.symstr(value)}, {symbolic.symbol(it): value}
    if isinstance(owner, nodes.MapEntry):
        k = owner.map.params.index(it)
        ranges = list(owner.map.range.ranges)
        owner.map.params = owner.map.params[:k] + [p, q] + owner.map.params[k + 1 :]
        owner.map.range = subsets.Range(ranges[:k] + [(0, p_size - 1, 1), (0, q_size - 1, 1)] + ranges[k + 1 :])
        state = next(s for s in sdfg.states() if owner in s.nodes())
        replace_dict(state.scope_subgraph(owner), repl, symrepl)
        return
    parent = owner.parent_graph
    outer = LoopRegion(
        f"{owner.label}_{p}",
        condition_expr=f"{p} < {symbolic.symstr(p_size)}",
        loop_var=p,
        initialize_expr=f"{p} = 0",
        update_expr=f"{p} = {p} + 1",
        sdfg=sdfg,
    )
    parent.add_node(outer, is_start_block=parent.start_block is owner)
    for edge in list(parent.in_edges(owner)):
        parent.add_edge(edge.src, outer, edge.data)
    for edge in list(parent.out_edges(owner)):
        parent.add_edge(outer, edge.dst, edge.data)
    parent.remove_node(owner)
    # The header first, so the substitution below reaches the body only
    owner.loop_variable = q
    owner.init_statement = properties.CodeBlock(f"{q} = 0")
    owner.loop_condition = properties.CodeBlock(f"{q} < {symbolic.symstr(q_size)}")
    owner.update_statement = properties.CodeBlock(f"{q} = {q} + 1")
    outer.add_node(owner, is_start_block=True)
    owner.replace_dict(repl, symrepl=symrepl, replace_keys=False)
