# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Read constant lookup tables as the values they hold.

A table of compile-time constants (``FoldConstantTables``) read at a loop's iterator reads as data, so an index taken
from it proves nothing: lulesh's face loop ``for i in range(4): pf[:, corners[i]] += area`` over
``corners = {0, 4, 5, 1}`` stays a sequential loop forking one thread team per corner, and the ``area`` it adds cannot
fuse with the corner updates. Normalization reads every table as its values instead:

1. An affine table (``np.arange(3)``, ``a * k + b`` at every ``k``) reads as that line at any index: the loop stays
   rolled and indexes directly.
2. A loop of a few constant trips reading any other table at its iterator unrolls, and each copy reads its element:
   the corners become the literals ``0, 4, 5, 1``, four independent updates of distinct elements.
3. A top-level map dimension of a few constant trips reading such a table at its parameter unrolls the same way
   (``out[:] = idx[:, None] + offsets[None, :]`` over ``offsets = {0, 4, 5}``): the dimension is split off the map
   and replicated, and each copy reads its element.

What remains holds no table read, so dependence analysis, fusion and LoopToMap see plain indices; a table nothing
reads any more is removed, so the unit declares no dead ``constexpr`` array.
"""

import re
from typing import Any

import numpy as np
from ordered_set import OrderedSet

from dace import SDFG, dtypes, symbolic
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion, SDFGState
from dace.transformation import pass_pipeline as ppl
from dace.transformation.dataflow.map_unroll import MapUnroll
from dace.transformation.helpers import extract_map_dims
from dace.transformation.passes.fold_constant_tables import (
    affine_table,
    read_constant_table_guards,
    read_constant_table_memlets,
    read_constant_tables,
)
from dace.transformation.passes.parallelization_prep import DEFAULT_UNROLL_LIMIT, ShortLoopUnroll
from dace.transformation.transformation import explicit_cf_compatible


def lookup_tables(sdfg: SDFG) -> OrderedSet[str]:
    """The 1-D integer constants of ``sdfg`` that are not affine: reading one at a symbol reads data."""
    return OrderedSet(
        name
        for name, value in sdfg.constants.items()
        if np.ndim(value) == 1
        and np.issubdtype(np.asarray(value).dtype, np.integer)
        and affine_table(np.asarray(value)) is None
    )


def reads_table_at(region: ControlFlowRegion, sdfg: SDFG, names: OrderedSet[str]) -> bool:
    """Whether ``region`` reads a lookup table of ``sdfg`` at an index naming one of ``names``, through an interstate
    assignment, a memlet, or a nested SDFG that receives one of ``names``."""
    tables = lookup_tables(sdfg)
    for edge in region.all_interstate_edges(recursive=True):
        for value in edge.data.assignments.values():
            if any(f"{table}[" in value for table in tables) and names & OrderedSet(
                symbolic.free_symbols_and_functions(value)
            ):
                return True
    for state in (b for b in region.all_control_flow_blocks(recursive=True) if isinstance(b, SDFGState)):
        for edge in state.edges():
            if edge.data.data in tables and names & OrderedSet(str(s) for s in edge.data.subset.free_symbols):
                return True
        for node in state.nodes():
            if isinstance(node, nodes.NestedSDFG):
                inner = OrderedSet(
                    k
                    for k, v in node.symbol_mapping.items()
                    if names & OrderedSet(str(s) for s in symbolic.pystr_to_symbolic(v).free_symbols)
                )
                if inner and reads_table_at(node.sdfg, node.sdfg, inner):
                    return True
    return False


def mentions(sdfg: SDFG, name: str) -> bool:
    """Whether anything in ``sdfg`` or an SDFG it nests names ``name``: an access node, a tasklet, an interstate edge,
    a loop header, a branch condition or a symbol mapping."""
    word = re.compile(rf"\b{re.escape(name)}\b")
    for nested in sdfg.all_sdfgs_recursive():
        for node, owner in nested.all_nodes_recursive():
            if isinstance(node, nodes.AccessNode) and node.data == name:
                return True
            if isinstance(node, nodes.Tasklet) and word.search(node.code.as_string):
                return True
            if isinstance(node, nodes.NestedSDFG) and any(word.search(str(v)) for v in node.symbol_mapping.values()):
                return True
        for edge in nested.all_interstate_edges(recursive=True):
            texts = [edge.data.condition.as_string, *edge.data.assignments.values()]
            if any(word.search(text) for text in texts):
                return True
        for region in nested.all_control_flow_regions(recursive=True):
            if isinstance(region, LoopRegion):
                texts = [region.init_statement, region.loop_condition, region.update_statement]
                if any(code is not None and word.search(code.as_string) for code in texts):
                    return True
            if isinstance(region, ConditionalBlock):
                if any(
                    condition is not None and word.search(condition.as_string) for condition, branch in region.branches
                ):
                    return True
    return False


def drop_unread_tables(sdfg: SDFG) -> int:
    """Remove every 1-D integer constant nothing reads any more, from ``sdfg`` and every SDFG it nests.
    :return: the number of tables removed."""
    names = [
        name
        for name, value in sdfg.constants.items()
        if np.ndim(value) == 1 and np.issubdtype(np.asarray(value).dtype, np.integer)
    ]
    dropped = 0
    for name in names:
        if mentions(sdfg, name):
            continue
        for nested in sdfg.all_sdfgs_recursive():
            nested.constants_prop.pop(name, None)
            if name in nested.arrays:
                nested.remove_data(name, validate=False)
        dropped += 1
    return dropped


class TableLoopUnroll(ShortLoopUnroll):
    """``ShortLoopUnroll`` restricted to loops reading a lookup table at their iterator (module docstring, 2)."""

    def eligible(self, loop: LoopRegion, sdfg: SDFG, trips: dict[LoopRegion, int | None]) -> bool:
        return reads_table_at(loop, loop.sdfg, OrderedSet([loop.loop_variable])) and super().eligible(loop, sdfg, trips)


def table_dims(state: SDFGState, entry: nodes.MapEntry, tables: OrderedSet[str], limit: int) -> list[int]:
    """The dimensions of ``entry``'s map of at most ``limit`` constant trips at whose parameter a memlet in its scope
    reads one of ``tables``."""
    read: OrderedSet[str] = OrderedSet()
    for edge in state.scope_subgraph(entry).edges():
        if edge.data.data in tables:
            read |= OrderedSet(str(s) for s in edge.data.subset.free_symbols)
    dims = []
    for dim, (param, size) in enumerate(zip(entry.map.params, entry.map.range.size_exact())):
        if param not in read:
            continue
        try:
            trips = int(symbolic.evaluate(size, state.sdfg.constants))
        except TypeError:
            continue  # not a constant extent
        if 0 < trips <= limit:
            dims.append(dim)
    return dims


def unroll_table_maps(sdfg: SDFG, limit: int = DEFAULT_UNROLL_LIMIT) -> int:
    """Rule 3 of the module docstring: split off and unroll every top-level map dimension reading a lookup table.
    shortcut: top-level maps only (``MapUnroll``'s pattern); a map nested in another map stays rolled.
    :return: the number of maps unrolled."""
    unrolled = 0
    for nested in sdfg.all_sdfgs_recursive():
        tables = lookup_tables(nested)
        if not tables:
            continue
        for state in nested.states():
            refused: list[nodes.MapEntry] = []
            while True:  # an unroll replaces the scope's nodes, so every round scans the state afresh
                scopes = state.scope_dict()
                candidates = [
                    (n, dims)
                    for n in state.nodes()
                    if isinstance(n, nodes.MapEntry) and scopes[n] is None and n not in refused
                    for dims in [table_dims(state, n, tables, limit)]
                    if dims
                ]
                if not candidates:
                    break
                entry, dims = candidates[0]
                if entry.map.schedule in dtypes.GPU_SCHEDULES:  # MapUnroll's refusal, judged before the split
                    refused.append(entry)
                    continue
                if len(dims) < len(entry.map.params):
                    entry, extracted = extract_map_dims(nested, entry, dims)
                if not MapUnroll.can_be_applied_to(nested, map_entry=entry):
                    refused.append(entry)
                    continue
                MapUnroll.apply_to(nested, map_entry=entry, verify=False, annotate=False)
                unrolled += 1
    return unrolled


@explicit_cf_compatible
class ExpandConstantTables(ppl.Pass):
    """Read every constant lookup table as its values (module docstring)."""

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self) -> set:
        return set()

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """:return: the number of reads rewritten and loops unrolled, or None if there is none."""
        changed = read_constant_tables(sdfg) + read_constant_table_memlets(sdfg)
        unrolled = (TableLoopUnroll().apply_pass(sdfg, {}) or 0) + unroll_table_maps(sdfg)
        if unrolled:
            changed += unrolled + read_constant_tables(sdfg) + read_constant_table_memlets(sdfg)
            changed += read_constant_table_guards(sdfg)
        if changed:
            changed += drop_unread_tables(sdfg)
        return changed or None


__all__ = ["ExpandConstantTables"]
