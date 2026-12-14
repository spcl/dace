# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Promote every non-scalar transient array to the root SDFG.

Downstream users: tactics (lift-transient move, ICON VT recipe), noise (ICON VT stage 3).

Each round lifts every non-scalar transient ``Array`` declared in a nested SDFG one level up. If the
``NestedSDFG`` node sits in a map scope, the map parameters extend the descriptor's shape so every map
iteration writes a disjoint slab. The rounds stop when no nested SDFG declares such a transient.

Layout: a C-packed descriptor gets the map dims PREPENDED, any other (Fortran-packed or unknown) gets them
APPENDED, so each slab stays contiguous. The outer strides use the same packed layout. Scalars
(``shape == (1,)``) are thread-local scratch and stay.

A map dim is sized ``end - begin + 1`` and indexed by ``param - begin``. When that size uses a symbol defined
inside the SDFG (an interstate assignment, a loop variable or an enclosing map parameter), it is unknown at
SDFG entry. The dim then takes the declared extent of the argument-array dimension the map parameter indexes
and is indexed like that dimension. This is sound only when every argument-array memlet in the map scope that
uses the parameter indexes exactly one dimension at ``param + offset``, with the same offset and the same extent
for all such arrays: the in-bounds argument accesses bound the slab index. Otherwise the pass refuses with
:class:`LiftRefused` before it changes anything.

``map_range_suggestions`` maps ``(begin_symbol, end_symbol)`` of a map range to a replacement dim size, which
takes precedence. With a suggestion the dim is indexed by ``param - begin``.
"""

import copy
import dataclasses
import math
from typing import Any

from dace import SDFG, Memlet, SDFGState, data, dtypes, subsets, symbolic
from dace.ordered import OrderedSet
from dace.sdfg import dealias, nodes
from dace.sdfg.state import LoopRegion
from dace.transformation import pass_pipeline as ppl

RangeSuggestions = dict[tuple[str, str], str]
#: Lifetimes allocated at program entry, so a lifted array's shape must be known there.
ENTRY_LIFETIMES = (dtypes.AllocationLifetime.SDFG, dtypes.AllocationLifetime.Persistent)


class LiftRefused(NotImplementedError):
    """A lifted dim has no size known at SDFG entry. Raised before the SDFG changes."""


@dataclasses.dataclass
class LiftPlan:
    """The lifted descriptor's shape and one ``(param, slab index)`` axis per added map dim."""

    shape: list
    axes: list[tuple[str, symbolic.SymbolicType]]
    is_fortran: bool


class LiftTransients(ppl.Pass):
    """Lift every non-scalar transient array to the root SDFG (see the module docstring)."""

    CATEGORY: str = "Optimization Preparation"

    def __init__(self, map_range_suggestions: RangeSuggestions | None = None):
        super().__init__()
        self.suggestions: RangeSuggestions = map_range_suggestions or {}

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Descriptors | ppl.Modifies.Edges | ppl.Modifies.Nodes | ppl.Modifies.States

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return modified & (ppl.Modifies.Descriptors | ppl.Modifies.Nodes) != ppl.Modifies.Nothing

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """Lift to a fixed point.

        :returns: the number of one-level promotions, or ``None`` if nothing was lifted.
        """
        total = 0
        while promoted := lift_one_level(sdfg, self.suggestions):
            total += promoted
        verify_postconditions(sdfg)
        return total or None


def lift_transients(sdfg: SDFG, map_range_suggestions: RangeSuggestions | None = None) -> int:
    """Run :class:`LiftTransients` once and return the number of promotions (0 if none)."""
    return LiftTransients(map_range_suggestions=map_range_suggestions).apply_pass(sdfg, {}) or 0


def verify_postconditions(sdfg: SDFG) -> None:
    """Raise ``ValueError`` unless every root transient is allocated at program entry, no nested SDFG declares
    a non-scalar transient, and no root transient's shape uses a symbol assigned on an interstate edge."""
    errors: list[str] = []
    for name, desc in sdfg.arrays.items():
        if desc.transient and desc.lifetime not in ENTRY_LIFETIMES:
            errors.append(
                f"top-level transient {name!r} has lifetime={desc.lifetime}, expected one of "
                f"{[str(lt) for lt in ENTRY_LIFETIMES]}"
            )

    for node, parent in sdfg.all_nodes_recursive():
        if not isinstance(node, nodes.NestedSDFG):
            continue
        for name, desc in node.sdfg.arrays.items():
            if desc.transient and tuple(desc.shape) != (1,):
                errors.append(
                    f"nested SDFG {node.label!r} still declares transient {name!r} (shape={tuple(desc.shape)})"
                )

    assigned = OrderedSet(sym for edge in sdfg.all_interstate_edges(recursive=True) for sym in edge.data.assignments)
    for name, desc in sdfg.arrays.items():
        if not desc.transient:
            continue
        bad = [str(s) for dim in desc.shape for s in symbolic.symlist(dim) if str(s) in assigned]
        if bad:
            errors.append(
                f"top-level transient {name!r} shape {tuple(desc.shape)} depends on internally-assigned symbol(s) {bad}"
            )

    if errors:
        raise ValueError("LiftTransients post-conditions failed:\n  - " + "\n  - ".join(errors))


def lift_one_level(root: SDFG, suggestions: RangeSuggestions) -> int:
    inside = symbols_defined_inside(root)
    # Plan every lift of the round before the first one changes the SDFG
    plans: list[tuple[nodes.NestedSDFG, SDFGState, str, LiftPlan | None]] = []
    for node, parent in root.all_nodes_recursive():
        if isinstance(node, nodes.NestedSDFG) and isinstance(parent, SDFGState):
            plans.extend(
                (node, parent, name, plan_lift(node, parent, name, suggestions, inside))
                for name, desc in node.sdfg.arrays.items()
                if should_lift(desc)
            )
    for nsdfg_node, parent_state, name, plan in plans:
        lift_one(nsdfg_node, parent_state, name, plan)
    return len(plans)


def symbols_defined_inside(sdfg: SDFG) -> OrderedSet[str]:
    """Interstate-edge assignments and loop variables of ``sdfg`` and its nested SDFGs."""
    inside: OrderedSet[str] = OrderedSet()
    for region in sdfg.all_control_flow_regions(recursive=True):
        if isinstance(region, LoopRegion) and region.loop_variable:
            inside.add(region.loop_variable)
        for edge in region.edges():
            inside.update(edge.data.assignments)
    return inside


def should_lift(desc: data.Data) -> bool:
    if not desc.transient or not isinstance(desc, data.Array) or tuple(desc.shape) == (1,):
        return False
    if isinstance(desc, data.View):
        raise NotImplementedError(f"LiftTransients cannot lift view {desc}: RemoveViews must remove it first")
    return True


def is_fortran_layout(desc: data.Array) -> bool:
    """Fortran unless the strides are C-packed and not also Fortran-packed."""
    return not (desc.is_packed_c_strides() and not desc.is_packed_fortran_strides())


def plan_lift(
    nsdfg_node: nodes.NestedSDFG,
    parent_state: SDFGState,
    name: str,
    suggestions: RangeSuggestions,
    inside: OrderedSet[str],
) -> LiftPlan | None:
    """Plan lifting ``name`` out of ``nsdfg_node`` without changing anything.

    :param inside: ``symbols_defined_inside`` of the root SDFG.
    :returns: the plan, or ``None`` if the nested SDFG never accesses ``name`` (lifting removes it).
    :raises LiftRefused: if a lifted dim has no size known at SDFG entry.
    """
    desc = nsdfg_node.sdfg.arrays[name]
    reads, writes = inner_reads_writes(nsdfg_node.sdfg, name)
    if not reads and not writes:
        return None
    is_fortran = is_fortran_layout(desc)
    # The outer descriptor is written in the parent's symbols
    replacements = symbolic.symbol_replacements(nsdfg_node.symbol_mapping)
    orig_shape = [symbolic.replace_symbols(dim, replacements) for dim in desc.shape]
    scope_entry = parent_state.entry_node(nsdfg_node)
    if scope_entry is None:
        return LiftPlan(orig_shape, [], is_fortran)
    extra, axes = map_dims(parent_state, scope_entry, suggestions, inside, name)
    return LiftPlan(orig_shape + extra if is_fortran else extra + orig_shape, axes, is_fortran)


def lift_one(nsdfg_node: nodes.NestedSDFG, parent_state: SDFGState, name: str, plan: LiftPlan | None):
    inner = nsdfg_node.sdfg
    desc = inner.arrays[name]
    if plan is None:
        inner.remove_data(name, validate=False)
        return
    reads, writes = inner_reads_writes(inner, name)
    new_shape, axes, is_fortran = plan.shape, plan.axes, plan.is_fortran
    orig_rank = len(new_shape) - len(axes)
    scope_entry = parent_state.entry_node(nsdfg_node)
    scope_exit = parent_state.exit_node(scope_entry) if scope_entry is not None else None

    new_desc = copy.deepcopy(desc)
    # ``set_shape`` refreshes the cached packed-stride flags, a plain ``.shape`` assignment does not.
    new_desc.set_shape(
        new_shape,
        strides=packed_strides(new_shape, is_fortran),
        total_size=math.prod(new_shape),
        offset=[0] * len(new_shape),
    )
    new_desc.transient = True
    new_desc.lifetime = dtypes.AllocationLifetime.SDFG
    new_name = parent_state.sdfg.add_datadesc(name, new_desc, find_new_name=True)

    desc.transient = False
    # A transient holds no value on entry: pass it in only when the nested SDFG never writes it
    wire(
        parent_state,
        nsdfg_node,
        name,
        new_name,
        new_desc,
        scope_entry,
        scope_exit,
        axes,
        is_fortran,
        reads and not writes,
        writes,
    )

    # Nested SDFG contract: the connector becomes the outer container, accesses inside gain the map dims
    first_map_dim = orig_rank if is_fortran else 0
    insert = {first_map_dim + k: index for k, (param, index) in enumerate(axes)}
    dealias.rebase_connector(nsdfg_node, name, insert=insert or None)
    if not inner.arrays[name].is_equivalent(
        new_desc, symbol_mapping=symbolic.symbol_replacements(nsdfg_node.symbol_mapping)
    ):
        raise NotImplementedError(
            f"LiftTransients cannot restate connector {name!r} of nested SDFG "
            f"{nsdfg_node.label!r} as {new_name!r} {new_desc}: a symbol of its shape or map "
            "index means something else inside the nested SDFG"
        )


def map_dims(
    state: SDFGState, entry: nodes.MapEntry, suggestions: RangeSuggestions, inside: OrderedSet[str], name: str
) -> tuple[list, list[tuple[str, symbolic.SymbolicType]]]:
    """Return the added dim sizes and one ``(param, slab index)`` axis per map parameter of ``entry``."""
    unknown = OrderedSet(inside)
    scope = state.entry_node(entry)
    while scope is not None:
        unknown.update(scope.map.params)
        scope = state.entry_node(scope)
    extra = []
    axes: list[tuple[str, symbolic.SymbolicType]] = []
    for param, (begin, end, step) in zip(entry.map.params, entry.map.range.ndrange()):
        key = range_key(begin, end)
        size = symbolic.simplify(end - begin + 1)
        if key is not None and key in suggestions:
            extra.append(symbolic.pystr_to_symbolic(suggestions[key]))
            axes.append((param, symbolic.pystr_to_symbolic(param) - begin))
        elif any(str(s) in unknown for s in symbolic.symlist(size)):
            extent, index = indexed_extent(state, entry, param, unknown, name)
            extra.append(extent)
            axes.append((param, index))
        else:
            extra.append(size)
            axes.append((param, symbolic.pystr_to_symbolic(param) - begin))
    return extra, axes


def indexed_extent(
    state: SDFGState, entry: nodes.MapEntry, param: str, unknown: OrderedSet[str], name: str
) -> tuple[symbolic.SymbolicType, symbolic.SymbolicType]:
    """Return ``(extent, index)``, in the parent's symbols, of the argument-array dimension that ``param`` indexes in
    every argument access of the map scope and of the nested SDFGs directly in it.

    :raises LiftRefused: if an access uses ``param`` any other way, the extents or indices differ, an extent is
        unknown at SDFG entry, or ``param`` indexes no argument array.
    """
    reason = f"cannot size the dim of {name!r} lifted over map parameter {param!r} of {entry.map.label!r}"
    found: list[tuple[str, symbolic.SymbolicType, symbolic.SymbolicType]] = []
    scope = state.scope_subgraph(entry)
    accesses = [(state.sdfg, OrderedSet([param]), None, edge.data) for edge in scope.edges()]
    for nest in scope.nodes():
        if isinstance(nest, nodes.NestedSDFG):
            names = OrderedSet(k for k, v in nest.symbol_mapping.items() if str(v) == param)
            accesses.extend((nest.sdfg, names, nest.symbol_mapping, m) for m in body_memlets(nest.sdfg))
    for sdfg, names, symbol_mapping, memlet in accesses:
        if memlet.is_empty() or sdfg.arrays[memlet.data].transient:
            continue
        if memlet.other_subset is not None and names & OrderedSet(map(str, memlet.other_subset.free_symbols)):
            raise LiftRefused(f"{reason}: memlet {memlet} uses it in its other subset")
        dims = [k for k, rng in enumerate(memlet.subset.ndrange()) if names & OrderedSet(symbolic.symlist(rng))]
        if not dims:
            continue
        begin, end, step = memlet.subset.ndrange()[dims[0]]
        used = names & OrderedSet(symbolic.symlist(begin))
        if len(dims) != 1 or len(used) != 1 or symbolic.equal(begin, end, is_length=False) is not True:
            raise LiftRefused(f"{reason}: memlet {memlet} does not index one dimension with it")
        extent = sdfg.arrays[memlet.data].shape[dims[0]]
        offset = symbolic.simplify(begin - symbolic.symlist(begin)[used[0]])
        if symbol_mapping is not None:
            local = OrderedSet(str(s) for s in symbolic.symlist((offset, extent)) if str(s) not in symbol_mapping)
            if local:
                raise LiftRefused(f"{reason}: memlet {memlet} uses nested-SDFG symbols {list(local)}")
            replacements = symbolic.symbol_replacements(symbol_mapping)
            offset = symbolic.replace_symbols(offset, replacements)
            extent = symbolic.replace_symbols(extent, replacements)
        if any(str(s) in entry.map.params for s in symbolic.symlist(offset)):
            raise LiftRefused(f"{reason}: memlet {memlet} indexes {begin}, not the parameter plus an offset")
        if any(str(s) in unknown for s in symbolic.symlist(extent)):
            raise LiftRefused(f"{reason}: the extent {extent} of {memlet.data!r} is unknown at SDFG entry")
        found.append((memlet.data, extent, symbolic.pystr_to_symbolic(param) + offset))
    if not found:
        raise LiftRefused(f"{reason}: it indexes no argument array")
    first_data, extent, index = found[0]
    for other_data, other_extent, other_index in found[1:]:
        if (
            symbolic.equal(other_extent, extent) is not True
            or symbolic.equal(other_index, index, is_length=False) is not True
        ):
            raise LiftRefused(
                f"{reason}: {first_data!r} is indexed at {index} of extent {extent} but {other_data!r} at "
                f"{other_index} of extent {other_extent}"
            )
    return extent, index


def body_memlets(sdfg: SDFG) -> list[Memlet]:
    """The dataflow and interstate-edge memlets of ``sdfg``, without those of its nested SDFGs."""
    memlets = [edge.data for state in sdfg.states() for edge in state.edges()]
    for edge in sdfg.all_interstate_edges():
        memlets.extend(edge.data.get_read_memlets(sdfg.arrays))
    return memlets


def range_key(begin, end) -> tuple[str, str] | None:
    begin_syms = list(symbolic.symlist(begin))
    end_syms = list(symbolic.symlist(end))
    if len(begin_syms) != 1 or len(end_syms) != 1:
        return None
    return str(begin_syms[0]), str(end_syms[0])


def packed_strides(shape: list, is_fortran: bool) -> list:
    strides = [1] * len(shape)
    if is_fortran:
        for i in range(1, len(shape)):
            strides[i] = strides[i - 1] * shape[i - 1]
    else:
        for i in range(len(shape) - 2, -1, -1):
            strides[i] = strides[i + 1] * shape[i + 1]
    return strides


def inner_reads_writes(inner: SDFG, name: str) -> tuple[bool, bool]:
    reads = writes = False
    for state in inner.states():
        for node in state.data_nodes():
            if node.data == name:
                writes = writes or state.in_degree(node) > 0
                reads = reads or state.out_degree(node) > 0
    return reads, writes


def wire(
    parent_state: SDFGState,
    nsdfg_node: nodes.NestedSDFG,
    inner_name: str,
    outer_name: str,
    outer_desc: data.Array,
    scope_entry: nodes.MapEntry | None,
    scope_exit: nodes.MapExit | None,
    axes: list[tuple[str, symbolic.SymbolicType]],
    is_fortran: bool,
    reads: bool,
    writes: bool,
):
    if reads:
        nsdfg_node.add_in_connector(inner_name, force=True)
        access = parent_state.add_read(outer_name)
        if scope_entry is None:
            parent_state.add_edge(access, None, nsdfg_node, inner_name, Memlet.from_array(outer_name, outer_desc))
        else:
            parent_state.add_edge_pair(
                scope_entry,
                nsdfg_node,
                access,
                slab_memlet(outer_name, outer_desc, axes, is_fortran),
                Memlet.from_array(outer_name, outer_desc),
                outer_name,
                inner_name,
            )
    if writes:
        nsdfg_node.add_out_connector(inner_name, force=True)
        access = parent_state.add_write(outer_name)
        if scope_exit is None:
            parent_state.add_edge(nsdfg_node, inner_name, access, None, Memlet.from_array(outer_name, outer_desc))
        else:
            parent_state.add_edge_pair(
                scope_exit,
                nsdfg_node,
                access,
                slab_memlet(outer_name, outer_desc, axes, is_fortran),
                Memlet.from_array(outer_name, outer_desc),
                outer_name,
                inner_name,
            )


def slab_memlet(name: str, desc: data.Array, axes: list[tuple[str, symbolic.SymbolicType]], is_fortran: bool) -> Memlet:
    """Per-iteration slab of the outer array: the slab index on each map dim, the full range on the
    original dims."""
    num_extra = len(axes)
    orig = desc.shape[: len(desc.shape) - num_extra] if is_fortran else desc.shape[num_extra:]
    orig_ranges = [(0, symbolic.simplify(d - 1), 1) for d in orig]
    point_ranges = []
    for param, index in axes:
        idx = symbolic.simplify(index)
        point_ranges.append((idx, idx, 1))
    ranges = orig_ranges + point_ranges if is_fortran else point_ranges + orig_ranges
    return Memlet(data=name, subset=subsets.Range(ranges))
