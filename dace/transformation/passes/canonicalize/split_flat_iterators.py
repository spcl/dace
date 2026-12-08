# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Split the iterator of a flat View so the View takes its array's shape and RemoveViews reads the array affinely."""

import math
from typing import Any

import sympy

from dace import SDFG, SDFGState, data, properties, subsets, symbolic
from dace.ordered import OrderedSet
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.replace import replace_dict
from dace.sdfg.sdfg import interstate_bound_names
from dace.sdfg.state import ConditionalBlock, LoopRegion
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.passes.analysis import loop_analysis

#: A split iterator: the map entry or loop that binds it, and its name.
Scope = tuple[nodes.MapEntry | LoopRegion, str]
#: The nested SDFGs an iterator enters to reach the View, innermost first, each with the symbol it is named by inside.
Chain = tuple[tuple[nodes.NestedSDFG, str], ...]
#: A memlet side that names the View: the memlet, whether it is its ``subset`` (else ``other_subset``), the iterator
#: it is indexed by (None: the whole View), and the nested SDFGs between the View and that iterator.
Access = tuple[Any, bool, Scope | None, Chain]


def side(memlet: Any, on_subset: bool) -> subsets.Range | None:
    return memlet.subset if on_subset else memlet.other_subset


def is_whole(subset: subsets.Range | None, shape: tuple) -> bool:
    return subset is not None and all(
        symbolic.equal(b, 0, is_length=False) is True and symbolic.equal(e, n - 1, is_length=False) is True and s == 1
        for (b, e, s), n in zip(subset.ranges, shape)
    )


def to_outer(expr: Any, chain: Chain) -> Any:
    """``expr`` of the innermost SDFG of ``chain`` in the symbols of its outermost parent."""
    for nsdfg, inner in chain:
        if symbolic.issymbolic(expr):
            mapping = nsdfg.symbol_mapping
            expr = expr.subs({s: mapping[s.name] for s in expr.free_symbols if s.name in mapping}, simultaneous=True)
    return expr


def enclosing_scope(state: SDFGState, node: nodes.Node, name: str, size: Any) -> tuple[Scope, Chain] | None:
    """The map or loop around ``node`` that binds ``name`` to ``0:size`` in unit steps, or None; past the SDFG's
    boundary when ``name`` is a symbol its nested SDFG node maps from an enclosing iterator."""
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
            return ((entry, name), ()) if whole else None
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
            return ((block, name), ()) if ok else None
    sdfg = state.sdfg
    nsdfg = sdfg.parent_nsdfg_node
    if nsdfg is None or name not in sdfg.symbols or name in interstate_bound_names(sdfg):
        return None
    outer = nsdfg.symbol_mapping.get(name)
    if not isinstance(outer, sympy.Symbol):
        return None
    found = enclosing_scope(sdfg.parent, nsdfg, outer.name, to_outer(size, ((nsdfg, name),)))
    return (found[0], ((nsdfg, name),) + found[1]) if found is not None else None


def view_accesses(sdfg: SDFG, name: str) -> tuple[tuple, list[Access]] | None:
    """``(shape, accesses)`` when every access of View ``name`` reads or writes a whole C-contiguous N-D array of
    ``shape`` as ``(*lead, prod(rest))``, its leading dimensions kept and the rest flat, and is either whole on a map
    boundary or a single element whose flat index is a ``0:prod(rest)`` iterator, else None."""
    vdesc = sdfg.arrays[name]
    if any(symbolic.equal(x, y) is not True for x, y in zip(vdesc.strides, c_strides(tuple(vdesc.shape)))):
        return None
    lead = tuple(vdesc.shape[:-1])
    size = vdesc.shape[-1]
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
            strides = c_strides(ashape)
            if len(ashape) < len(lead) + 2 or any(
                symbolic.equal(x, y) is not True for x, y in zip(adesc.strides, strides)
            ):
                return None
            if (
                not same_shape(lead, ashape[: len(lead)])
                or symbolic.equal(math.prod(ashape[len(lead) :]), size) is not True
            ):
                return None
            if shape is not None and not same_shape(shape, ashape):
                return None
            shape = ashape
            memlet = view_edge.data
            on_array = memlet.data == viewed.data
            if not is_whole(side(memlet, on_array), ashape):
                return None
            if side(memlet, not on_array) is not None:
                accesses.append((memlet, not on_array, None, ()))
            for edge in state.out_edges(node) if reads else state.in_edges(node):
                if edge is view_edge or edge.data.is_empty():
                    continue
                for tree_edge in state.memlet_tree(edge):
                    access = element_access(state, tree_edge, name, tuple(vdesc.shape), reads)
                    if access is None:
                        return None
                    accesses.append(access)
    return (shape, accesses) if shape is not None else None


def c_strides(shape: tuple) -> tuple:
    return tuple(math.prod(shape[d + 1 :]) for d in range(len(shape)))


def same_shape(first: tuple, second: tuple) -> bool:
    return len(first) == len(second) and all(symbolic.equal(x, y) is True for x, y in zip(first, second))


def element_access(state: SDFGState, edge: Any, name: str, vshape: tuple, reads: bool) -> Access | None:
    """The View side of ``edge``: whole on a map boundary, or one element whose flat index is a splittable
    iterator."""
    memlet = edge.data
    on_subset = memlet.data == name
    subset = side(memlet, on_subset)
    inner = edge.dst if reads else edge.src
    if subset is None:
        return None
    if isinstance(inner, (nodes.MapEntry, nodes.MapExit)) and is_whole(subset, vshape):
        return (memlet, on_subset, None, ())
    if not isinstance(inner, (nodes.MapEntry, nodes.MapExit, nodes.Tasklet, nodes.AccessNode)):
        return None
    # The leading indices carry over as they are; the flat one must be one element at an iterator
    b, e, step = subset.ranges[-1]
    if b != e or not isinstance(b, sympy.Symbol):
        return None
    found = enclosing_scope(state, inner, b.name, vshape[-1])
    return (memlet, on_subset, *found) if found is not None else None


@properties.make_properties
@transformation.explicit_cf_compatible
class SplitFlatIterators(ppl.Pass):
    """Split an iterator ``it`` over ``0:N_0*...*N_k`` that indexes a flat View ``V`` of a C-contiguous
    ``(N_0, ..., N_k)`` array into one iterator ``i_d`` over ``0:N_d`` per dimension (``it = sum(i_d * stride_d)``),
    and give ``V`` the array's shape: RemoveViews then reads ``A[i_0, ..., i_k]`` where the flat index would divide by
    run-time sizes per access. An iterator of an enclosing SDFG that reaches ``V`` as a nested SDFG symbol splits
    there, and its parts enter the nested SDFGs as symbols."""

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
        plans: dict[str, tuple[tuple, list[Access]]] = {}
        for name, desc in sdfg.arrays.items():
            if isinstance(desc, data.View) and name not in named:
                plan = view_accesses(sdfg, name)
                if plan is not None:
                    plans[name] = plan
        # One split per iterator: a View that asks another one's iterator for different factors keeps its shape
        factors: dict[Scope, tuple] = {}
        clash: dict[str, None] = {}
        for name, (shape, accesses) in plans.items():
            flat = shape[len(sdfg.arrays[name].shape) - 1 :]
            for memlet, on_subset, scope, chain in accesses:
                if scope is None:
                    continue
                outer = tuple(to_outer(n, chain) for n in flat)
                if not same_shape(factors.setdefault(scope, outer), outer):
                    clash.update(dict.fromkeys(n for n, plan in plans.items() if any(a[2] == scope for a in plan[1])))
        for name in clash:
            del plans[name]
        splits: dict[Scope, tuple[tuple, list[str], list[Chain]]] = {}
        for name, (shape, accesses) in plans.items():
            nlead = len(sdfg.arrays[name].shape) - 1
            for memlet, on_subset, scope, chain in accesses:
                if scope is None:
                    index = [(0, n - 1, 1) for n in shape]
                else:
                    if scope not in splits:
                        sdfgs = [sdfg] + [nsdfg.sdfg.parent_sdfg for nsdfg, inner in chain]
                        taken = [n for split in splits.values() for n in split[1]]
                        count = len(shape) - nlead
                        names = [fresh_symbol(f"{scope[1]}_{d}", sdfgs, taken) for d in range(count)]
                        splits[scope] = (factors[scope], names, [])
                    splits[scope][2].append(chain)
                    # The leading indices stay; the flat one becomes one index per split dimension
                    kept = list(side(memlet, on_subset).ranges[:nlead])
                    index = kept + [(symbolic.symbol(n), symbolic.symbol(n), 1) for n in splits[scope][1]]
                if on_subset:
                    memlet.subset = subsets.Range(index)
                else:
                    memlet.other_subset = subsets.Range(index)
            vdesc = sdfg.arrays[name]
            vdesc.set_shape(shape, strides=c_strides(shape), total_size=vdesc.total_size, offset=(0,) * len(shape))
        for (owner, it), (shape, names, chains) in splits.items():
            outer_sdfg = chains[0][-1][0].sdfg.parent_sdfg if chains[0] else sdfg
            split_iterator(outer_sdfg, owner, it, shape, names)
            for nsdfg, inner in (link for chain in chains for link in chain):
                dtype = nsdfg.sdfg.symbols[inner]
                for n in names:
                    if n not in nsdfg.sdfg.symbols:
                        nsdfg.sdfg.add_symbol(n, dtype)
                    nsdfg.symbol_mapping[n] = symbolic.symbol(n, dtype)
        return len(plans)


def fresh_symbol(base: str, sdfgs: list[SDFG], taken: list[str]) -> str:
    """A name based on ``base`` that is free in every one of ``sdfgs`` and not in ``taken``."""
    name, k = base, 0
    while name in taken or not all(sd.is_name_free(name) for sd in sdfgs):
        name, k = f"{base}_{k}", k + 1
    return name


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


def split_iterator(sdfg: SDFG, owner: Any, it: str, shape: tuple, names: list[str]) -> None:
    """Rebind ``it`` of ``owner`` (a map entry or loop) to ``sum(i_d * stride_d)``: one map dimension, or one loop of
    a nest, per name."""
    value = sum(symbolic.symbol(n) * st for n, st in zip(names, c_strides(shape)))
    repl, symrepl = {it: symbolic.symstr(value)}, {symbolic.symbol(it): value}
    if isinstance(owner, nodes.MapEntry):
        k = owner.map.params.index(it)
        ranges = list(owner.map.range.ranges)
        owner.map.params = owner.map.params[:k] + names + owner.map.params[k + 1 :]
        owner.map.range = subsets.Range(ranges[:k] + [(0, n - 1, 1) for n in shape] + ranges[k + 1 :])
        state = next(s for s in sdfg.states() if owner in s.nodes())
        replace_dict(state.scope_subgraph(owner), repl, symrepl)
        return
    parent = owner.parent_graph
    container = parent
    for n, size in zip(names[:-1], shape[:-1]):
        loop = LoopRegion(
            f"{owner.label}_{n}",
            condition_expr=f"{n} < {symbolic.symstr(size)}",
            loop_var=n,
            initialize_expr=f"{n} = 0",
            update_expr=f"{n} = {n} + 1",
            sdfg=sdfg,
        )
        if container is parent:
            parent.add_node(loop, is_start_block=parent.start_block is owner)
            for edge in list(parent.in_edges(owner)):
                parent.add_edge(edge.src, loop, edge.data)
            for edge in list(parent.out_edges(owner)):
                parent.add_edge(loop, edge.dst, edge.data)
            parent.remove_node(owner)
        else:
            container.add_node(loop, is_start_block=True)
        container = loop
    # The header first, so the substitution below reaches the body only
    last, size = names[-1], shape[-1]
    owner.loop_variable = last
    owner.init_statement = properties.CodeBlock(f"{last} = 0")
    owner.loop_condition = properties.CodeBlock(f"{last} < {symbolic.symstr(size)}")
    owner.update_statement = properties.CodeBlock(f"{last} = {last} + 1")
    container.add_node(owner, is_start_block=True)
    owner.replace_dict(repl, symrepl=symrepl, replace_keys=False)
