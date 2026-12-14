# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Promote every non-scalar transient array to the root SDFG.

Downstream users: tactics (lift-transient move, ICON VT recipe), noise (ICON VT stage 3).

Each round lifts every non-scalar transient ``Array`` declared in a nested SDFG one level up. If the
``NestedSDFG`` node sits in a map scope, the map parameters extend the descriptor's shape so every map
iteration writes a disjoint slab. The rounds stop when no nested SDFG declares such a transient.

Layout: a C-packed descriptor gets the map dims PREPENDED, any other (Fortran-packed or unknown) gets them
APPENDED, so each slab stays contiguous. The outer strides use the same packed layout. Scalars
(``shape == (1,)``) are thread-local scratch and stay.

``map_range_suggestions`` maps ``(begin_symbol, end_symbol)`` of a map range to a replacement dim size. A map
whose bounds are assigned on interstate edges would otherwise size the lifted dim ``end - begin + 1``, which
is unknown at SDFG entry. With a suggestion the dim takes the suggested size and memlets index it by
``param - begin``.
"""

import copy
import math
from typing import Any

from dace import SDFG, Memlet, SDFGState, data, dtypes, subsets, symbolic
from dace.ordered import OrderedSet
from dace.sdfg import dealias, nodes
from dace.transformation import pass_pipeline as ppl

RangeSuggestions = dict[tuple[str, str], str]
#: Lifetimes allocated at program entry, so a lifted array's shape must be known there.
ENTRY_LIFETIMES = (dtypes.AllocationLifetime.SDFG, dtypes.AllocationLifetime.Persistent)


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
    victims: list[tuple[nodes.NestedSDFG, SDFGState, str]] = []
    for node, parent in root.all_nodes_recursive():
        if isinstance(node, nodes.NestedSDFG) and isinstance(parent, SDFGState):
            victims.extend((node, parent, name) for name, desc in node.sdfg.arrays.items() if should_lift(desc))
    for nsdfg_node, parent_state, name in victims:
        lift_one(nsdfg_node, parent_state, name, suggestions)
    return len(victims)


def should_lift(desc: data.Data) -> bool:
    if not desc.transient or not isinstance(desc, data.Array) or tuple(desc.shape) == (1,):
        return False
    if isinstance(desc, data.View):
        raise NotImplementedError(f"LiftTransients cannot lift view {desc}: RemoveViews must remove it first")
    return True


def is_fortran_layout(desc: data.Array) -> bool:
    """Fortran unless the strides are C-packed and not also Fortran-packed."""
    return not (desc.is_packed_c_strides() and not desc.is_packed_fortran_strides())


def lift_one(nsdfg_node: nodes.NestedSDFG, parent_state: SDFGState, name: str, suggestions: RangeSuggestions):
    inner = nsdfg_node.sdfg
    desc = inner.arrays[name]
    reads, writes = inner_reads_writes(inner, name)
    if not reads and not writes:
        inner.remove_data(name, validate=False)
        return
    is_fortran = is_fortran_layout(desc)

    scope_entry = parent_state.entry_node(nsdfg_node)
    scope_exit = parent_state.exit_node(scope_entry) if scope_entry is not None else None
    # The outer descriptor is written in the parent's symbols
    replacements = symbolic.symbol_replacements(nsdfg_node.symbol_mapping)
    orig_shape = [symbolic.replace_symbols(dim, replacements) for dim in desc.shape]
    new_shape, axes = extend_shape_with_map_dims(orig_shape, scope_entry, suggestions, is_fortran)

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
    first_map_dim = len(orig_shape) if is_fortran else 0
    insert = {first_map_dim + k: symbolic.pystr_to_symbolic(param) - begin for k, (param, begin) in enumerate(axes)}
    dealias.rebase_connector(nsdfg_node, name, insert=insert or None)
    if not inner.arrays[name].is_equivalent(
        new_desc, symbol_mapping=symbolic.symbol_replacements(nsdfg_node.symbol_mapping)
    ):
        raise NotImplementedError(
            f"LiftTransients cannot restate connector {name!r} of nested SDFG "
            f"{nsdfg_node.label!r} as {new_name!r} {new_desc}: a symbol of its shape or map "
            "index means something else inside the nested SDFG"
        )


def extend_shape_with_map_dims(
    orig_shape: list, scope_entry: nodes.MapEntry | None, suggestions: RangeSuggestions, is_fortran: bool
) -> tuple[list, list[tuple[str, symbolic.SymbolicType]]]:
    """Return ``(new_shape, axes)`` with one ``(param, begin)`` axis per added map dim."""
    if scope_entry is None:
        return orig_shape, []
    extra = []
    axes: list[tuple[str, symbolic.SymbolicType]] = []
    for param, (begin, end, step) in zip(scope_entry.map.params, scope_entry.map.range.ndrange()):
        key = range_key(begin, end)
        if key is not None and key in suggestions:
            extra.append(symbolic.pystr_to_symbolic(suggestions[key]))
        else:
            extra.append(symbolic.simplify(end - begin + 1))
        axes.append((param, begin))
    return (orig_shape + extra if is_fortran else extra + orig_shape), axes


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
    """Per-iteration slab of the outer array: the point ``param - begin`` on each map dim, the full range on the
    original dims."""
    num_extra = len(axes)
    orig = desc.shape[: len(desc.shape) - num_extra] if is_fortran else desc.shape[num_extra:]
    orig_ranges = [(0, symbolic.simplify(d - 1), 1) for d in orig]
    point_ranges = []
    for param, begin in axes:
        idx = symbolic.simplify(symbolic.pystr_to_symbolic(param) - begin)
        point_ranges.append((idx, idx, 1))
    ranges = orig_ranges + point_ranges if is_fortran else point_ranges + orig_ranges
    return Memlet(data=name, subset=subsets.Range(ranges))
