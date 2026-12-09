# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Per-column scatters: ``for e: for c: T[idx[e, c]] += v[e, c]`` with each column ``idx[:, c]`` injective.

Two iterations of the element loop may meet (two elements share a node through different corners), so the nest maps
only with atomics. When each column of ``idx`` holds distinct entries (``COLUMN_INJECTIVE``, LULESH's corner node
lists), the nest is interchanged: the short corner loop runs outside, sequentially, and each corner's element loop
becomes a map with plain stores, one owner per element of ``T``. The premise is declared, or checked at run time (one
O(n) pass, hoisted out of every loop that leaves ``idx`` unchanged, finds each column strictly increasing, as
upstream LULESH builds it); it is never proven, since ``idx`` is an input.
"""

from typing import Any

from dace import SDFG, InterstateEdge, Memlet, dtypes, symbolic
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion, SDFGState
from dace.transformation import pass_pipeline as ppl
from dace.transformation.dataflow.wcr_conversion import read_only_outward
from dace.transformation.interstate.condition_fusion import ConditionFusion
from dace.transformation.interstate.loop_to_map import Refusal
from dace.transformation.passes.analysis import array_facts, loop_analysis
from dace.transformation.passes.loop_specialization import specialize_loop_under_condition
from dace.transformation.passes.loop_to_reduce import only_read_modify_written
from dace.transformation.passes.parallelization.contracts.under_constraint import attached, pointer_check_host
from dace.transformation.passes.parallelization.parallelize_loops import (
    loop_parallelizes,
    parallelize_loop,
    rescuing_wcr,
)

#: Why the corner loop of an interchanged nest stays a loop.
PINNED_BY = (
    "InjectiveColumnScatters: each pass of this loop scatters through one column of {idx}, whose entries are "
    "distinct, so its inner map stores without atomics; two passes may meet, so they run in order"
)


def corner_nest(outer: LoopRegion) -> LoopRegion | None:
    """The loop ``outer`` holds as its only block, when the two headers are independent and the inner one spans a
    short extent (:func:`~dace.symbolic.is_small_extent`): the loop that may run outside after an interchange."""
    blocks = outer.nodes()
    if len(blocks) != 1 or not isinstance(blocks[0], LoopRegion) or not blocks[0].loop_variable:
        return None
    inner = blocks[0]
    if inner.loop_condition is None or outer.loop_condition is None:
        return None
    header = {*inner.init_statement.get_free_symbols(), *inner.loop_condition.get_free_symbols()}
    if outer.loop_variable in header | inner.update_statement.get_free_symbols():
        return None
    start, end = loop_analysis.get_init_assignment(inner), loop_analysis.get_loop_end(inner)
    if start is None or end is None or loop_analysis.get_loop_stride(inner) != 1:
        return None
    if not symbolic.is_small_extent(end - start + 1, inner.sdfg.facts()):
        return None
    return inner


def interchange(outer: LoopRegion, inner: LoopRegion) -> None:
    """Swap the headers of the perfect nest ``outer``/``inner``; the body stays where it is."""
    outer.loop_variable, inner.loop_variable = inner.loop_variable, outer.loop_variable
    outer.init_statement, inner.init_statement = inner.init_statement, outer.init_statement
    outer.loop_condition, inner.loop_condition = inner.loop_condition, outer.loop_condition
    outer.update_statement, inner.update_statement = inner.update_statement, outer.update_statement
    outer.inverted, inner.inverted = inner.inverted, outer.inverted
    outer.update_before_condition, inner.update_before_condition = (
        inner.update_before_condition,
        outer.update_before_condition,
    )


def scattered(outer: LoopRegion) -> str | None:
    """The one container whose read-modify-writes, as WCR, alone keep ``outer`` from mapping: the iterations of
    ``outer`` then commute up to that reduction, which makes the interchange legal."""
    names = rescuing_wcr(
        outer, lambda r: r.kind is Refusal.NON_UNIQUE_WRITE and only_read_modify_written(outer, r.container)
    )
    return next(iter(names)) if names is not None and len(names) == 1 else None


def column_tables(sdfg: SDFG, loop: LoopRegion) -> list[str]:
    """The two-dimensional integer inputs ``loop`` reads that nothing writes: the candidate ``idx``."""
    reads = loop.read_and_write_sets()[0]
    found = []
    for name in sorted(reads):
        desc = sdfg.arrays.get(name)
        if desc is None or desc.transient or len(desc.shape) != 2 or desc.dtype not in dtypes.INTEGER_TYPES:
            continue
        if read_only_outward(sdfg, name):
            found.append(name)
    return found


def increasing_columns_check(sdfg: SDFG, before: LoopRegion, idx: str) -> str:
    """Count, in one parallel pass right before ``before``, the positions where a column of ``idx`` fails to increase
    (``idx[r + 1, c] <= idx[r, c]``); returns the new symbol holding the count."""
    rows, cols = sdfg.arrays[idx].shape
    count = sdfg.find_new_symbol(f"{idx}_column_repeats")
    sdfg.add_symbol(count, dtypes.int64)
    total = sdfg.add_array(f"{count}_total", [1], dtypes.int64, transient=True, find_new_name=True)[0]
    region = before.parent_graph
    scan = region.add_state_before(
        before, f"{count}_check", is_start_block=region.start_block is before, assignments={count: f"{total}[0]"}
    )
    zero = region.add_state_before(scan, f"{count}_zero", is_start_block=region.start_block is scan)
    init = zero.add_tasklet(f"{count}_zero", {}, {"__out": None}, "__out = 0")
    zero.add_edge(init, "__out", zero.add_write(total), None, Memlet(f"{total}[0]"))
    # One flat dimension: a GPU grid caps its y extent at 65535, below a row count of size L
    flat = f"{count}_k"
    row, col = f"{flat} // {cols}", f"{flat} % {cols}"
    entry, exit_ = scan.add_map(f"{count}_scan", {flat: f"0:({rows} - 1) * {cols}"})
    entry.specialization_hint = (
        f"runtime check: one pass over {idx} (O(n)) counts into {count} the positions where a column of {idx} does "
        f"not increase; the corner loops after it branch on {count}"
    )
    step = scan.add_tasklet(
        f"{count}_step", {"__lo": None, "__hi": None}, {"__out": None}, "__out = 1 if __hi <= __lo else 0"
    )
    source = scan.add_read(idx)
    scan.add_memlet_path(source, entry, step, dst_conn="__lo", memlet=Memlet(f"{idx}[{row}, {col}]"))
    scan.add_memlet_path(source, entry, step, dst_conn="__hi", memlet=Memlet(f"{idx}[{row} + 1, {col}]"))
    scan.add_memlet_path(
        step, exit_, scan.add_write(total), src_conn="__out", memlet=Memlet(f"{total}[0]", wcr="lambda a, b: a + b")
    )
    return count


def fold_into_previous(conditional: ConditionalBlock) -> None:
    """Append each arm of ``conditional`` to the same arm of the conditional on the same check right before it, so
    the nests the check covers stay adjacent, and fusable, on both arms (LULESH scatters ``fx``, ``fy``, ``fz``)."""
    region = conditional.parent_graph
    edges = region.in_edges(conditional)
    if len(edges) != 1 or not isinstance(edges[0].src, ConditionalBlock):
        return
    link, previous = edges[0].data, edges[0].src
    if region.out_degree(previous) != 1 or not link.is_unconditional() or link.assignments:
        return
    if len(previous.branches) != 2 or len(conditional.branches) != 2:
        return
    (check, parallel), (otherwise, fallback) = previous.branches
    (next_check, next_parallel), (next_otherwise, next_fallback) = conditional.branches
    if otherwise is not None or next_otherwise is not None:
        return
    if not ConditionFusion.conditions_are_equal(check, next_check):
        return
    if len(parallel.sink_nodes()) != 1 or len(fallback.sink_nodes()) != 1:
        return
    ConditionFusion.splice_after(parallel, next_parallel, InterstateEdge())
    ConditionFusion.splice_after(fallback, next_fallback, InterstateEdge())
    for edge in region.out_edges(conditional):
        region.add_edge(previous, edge.dst, edge.data)
    region.remove_node(conditional)


def pin_corner_loop(outer: LoopRegion, idx: str) -> None:
    outer.pinned_sequential = True
    outer.pinned_by = PINNED_BY.format(idx=idx)


class InjectiveColumnScatters(ppl.Pass):
    """Interchange every corner nest whose element loop maps without atomics once it runs inside: under a declared
    ``COLUMN_INJECTIVE`` fact, or, with ``guards``, behind a hoisted check that each column of ``idx`` increases."""

    CATEGORY: str = "Optimization Preparation"

    def __init__(self, guards: bool = True):
        super().__init__()
        self.guards = guards

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self) -> set:
        return set()

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """:returns: The number of nests interchanged, or ``None`` if none were."""
        changed = 0
        # (host block, idx) -> the symbol holding that check's count, shared by every nest it covers
        checks: dict[tuple[int, str], str] = {}
        for sd in sdfg.all_sdfgs_recursive():
            owner = sd
            while owner.parent_sdfg is not None:
                owner = owner.parent_sdfg
            for outer in [r for r in sd.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion)]:
                if not outer.loop_variable or outer.pinned_sequential or not attached(outer, sd):
                    continue
                inner = corner_nest(outer)
                name = scattered(outer) if inner is not None else None
                if inner is None or name is None:
                    continue
                interchange(outer, inner)
                if self.declared(sd, outer, inner) or (self.guards and self.guarded(sd, owner, outer, name, checks)):
                    changed += 1
                else:
                    interchange(outer, inner)
        return changed or None

    def declared(self, sdfg: SDFG, outer: LoopRegion, inner: LoopRegion) -> bool:
        """Map the element loop ``inner`` of the interchanged nest when the facts on entry prove it conflict-free."""
        if not parallelize_loop(sdfg, inner):
            return False
        pin_corner_loop(outer, ", ".join(column_tables(sdfg, outer)))
        return True

    def guarded(
        self, sdfg: SDFG, owner: SDFG, outer: LoopRegion, name: str, checks: dict[tuple[int, str], str]
    ) -> bool:
        """Version the interchanged nest on a check that every column of the ``idx`` it scatters through increases,
        when that makes its element loop conflict-free on ``name``; the fallback arm is the nest as it was."""
        inner = outer.nodes()[0]
        for idx in column_tables(sdfg, outer):
            checked = symbolic.DataFact(
                symbolic.DataFactKind.COLUMN_INJECTIVE,
                source=symbolic.PremiseSource.INFERRED,
                origin="runtime check",
            )
            if array_facts.conflict_free_under_facts(sdfg, inner, name, assumed=[(idx, checked)]) is None:
                continue
            vouched = frozenset({name})
            if not self.contract_accepts(inner, vouched):
                continue
            bounds = symbolic.free_symbol_names(
                [loop_analysis.get_init_assignment(r) for r in (outer, inner)]
                + [loop_analysis.get_loop_end(r) for r in (outer, inner)]
            )
            host = pointer_check_host(outer, idx, bounds)
            key = (id(host), idx)
            if key not in checks:
                checks[key] = increasing_columns_check(sdfg, host, idx)
            count = checks[key]

            def parallelize(par_loop: LoopRegion, par_region: ControlFlowRegion, own: SDFG) -> None:
                parallelize_loop(own, par_loop.nodes()[0], contract_arrays=vouched)
                pin_corner_loop(par_loop, idx)
                # The element body runs only on this arm, where the check held: there it assumes the columns distinct
                for state in par_loop.nodes():
                    for node in state.nodes() if isinstance(state, SDFGState) else ():
                        if isinstance(node, nodes.NestedSDFG) and idx in node.in_connectors:
                            node.sdfg.add_data_assumption(
                                idx, symbolic.DataFact(symbolic.DataFactKind.COLUMN_INJECTIVE)
                            )

            labels = (
                f"parallel -- the runtime check found every column of {idx} increasing ({count} == 0), so within "
                f"one pass of the corner loop the elements store into distinct entries of {name}",
                f"in order -- the runtime check found a column of {idx} not increasing ({count} > 0): elements may "
                f"share an entry of {name} within one corner",
            )
            conditional = specialize_loop_under_condition(
                outer, f"{count} == 0", parallelize, owner, pin=False, labels=labels
            )
            if isinstance(conditional, ConditionalBlock):
                fallback = conditional.branches[-1][1].nodes()[0]
                interchange(fallback, fallback.nodes()[0])
                fold_into_previous(conditional)
            return True
        return False

    @staticmethod
    def contract_accepts(inner: LoopRegion, names: frozenset[str]) -> bool:
        """Whether ``inner`` maps once the runtime check vouches for the stores into ``names``."""
        from dace.transformation.interstate.loop_to_map import LoopToMap

        probe = LoopToMap()
        probe.contract_arrays = names
        return loop_parallelizes(inner, probe)


__all__ = ["InjectiveColumnScatters", "corner_nest", "increasing_columns_check", "interchange"]
