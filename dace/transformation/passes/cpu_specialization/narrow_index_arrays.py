# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Read a 64-bit index array the program sweeps many times through a 32-bit copy.

An ``int64`` input array whose entries a premise puts in ``[-2^31, 2^31)`` (a ``BOUND`` or ``DISTINCT`` fact with
literal bounds, as CSR column indices are under SciPy's and cuSPARSE's 32-bit index types) holds the same values as
an ``int32`` copy of it. The copy costs one pass, reading 8 and writing 4 bytes per entry; every later sweep of the
array then moves 4 bytes per entry fewer. It pays after more than three sweeps, so the copy is made only when the
program reads the array inside a sequential loop whose trip count is not provably below four (the iterations of a
Krylov solver, the time steps of a stencil) and never writes it. A single sweep (one SpMV) is left alone.

The copy is a map at program entry; every read of the array, through nested SDFGs too, then reads the copy.

A CPU-target optimization: it runs in :func:`~dace.transformation.passes.cpu_specialization.pipeline.cpu_specialize`,
on the canonical form. 15% rule: the full-sweep gain measurement is pending (no ault from here); the pass stays
until that sweep either confirms the gain or deletes it.
"""

from typing import Any

import sympy

from dace import SDFG, Memlet, data, dtypes, symbolic
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion, is_read
from dace.symbolic_facts import DistinctGroup, FactKind
from dace.transformation import pass_pipeline as ppl
from dace.transformation.helpers import names_in
from dace.transformation.passes.analysis import array_facts, loop_analysis

INT32_RANGE = (-(2**31), 2**31 - 1)

#: Sweeps after which the copy has paid for itself: it moves 8 + 4 bytes per entry, a sweep of the copy saves 4.
BREAK_EVEN_SWEEPS = 3

#: What the copy map states, for a CPF reader: the premise and where it comes from.
NARROW_HINT = (
    "int32 copy of {array}: every entry lies in [{lo}, {hi}] ({provenance}), and loop {loop} sweeps it more than "
    "{sweeps} times, so the 4-byte copy moves less than the 8-byte original"
)


def bounded_by_premise(sdfg: SDFG, name: str) -> tuple[int, int] | None:
    """The literal ``[lo, hi]`` a declared fact puts every entry of ``name`` in, when it fits ``int32``."""
    for fact in sdfg.premises(name):
        if not (fact.kind is FactKind.BOUND or fact.is_distinct(DistinctGroup.ALL)) or fact.sentinel is not None:
            continue
        if fact.lo is None or fact.hi is None or not (fact.lo.is_Integer and fact.hi.is_Integer):
            continue
        if INT32_RANGE[0] <= int(fact.lo) and int(fact.hi) <= INT32_RANGE[1]:
            return int(fact.lo), int(fact.hi)
    return None


def trip_count_below_break_even(loop: LoopRegion) -> bool:
    start, end, step = (
        loop_analysis.get_init_assignment(loop),
        loop_analysis.get_loop_end(loop),
        loop_analysis.get_loop_stride(loop),
    )
    if start is None or end is None or step is None:
        return False
    count = sympy.sympify(symbolic.simplify((end - start) // step + 1))
    return bool(count.is_number and count <= BREAK_EVEN_SWEEPS)


def varying_names(loop: LoopRegion) -> set[str]:
    """The iterator of ``loop`` and every name in it whose value follows the iterator: the iterator of an inner loop
    whose bounds read one (CSR's ``k`` from ``ptr[i]``), an interstate assignment that reads one."""
    varying = {loop.loop_variable}
    changed = True
    while changed:
        changed = False
        for region in loop.all_control_flow_regions():
            if isinstance(region, LoopRegion) and region.loop_variable and region.loop_variable not in varying:
                bounds = (region.init_statement, region.loop_condition, region.update_statement)
                if any(code is not None and names_in(code.as_string) & varying for code in bounds):
                    varying.add(region.loop_variable)
                    changed = True
            for edge in region.edges():
                for target, value in edge.data.assignments.items():
                    if target not in varying and names_in(value) & varying:
                        varying.add(target)
                        changed = True
    return varying


def sweeping_loop(region: Any, subscript: set[str]) -> LoopRegion | None:
    """The outermost sequential loop that is or holds ``region`` (the graph a read is in), reads the same entries on
    every trip (no name of the read's ``subscript`` follows its iterator), and is not provably at most the
    break-even long: every trip sweeps the array again."""
    found = None
    while region is not None and not isinstance(region, SDFG):
        if (
            isinstance(region, LoopRegion)
            and region.loop_variable
            and not subscript & varying_names(region)
            and not trip_count_below_break_even(region)
        ):
            found = region
        region = region.parent_graph
    return found


def retype_nested(edge: Any) -> None:
    """Give the container a nested SDFG reads ``edge``'s data through the copy's ``int32``, recursively."""
    node = edge.dst
    if not isinstance(node, nodes.NestedSDFG):
        return
    inner = node.sdfg.arrays[edge.dst_conn]
    inner.dtype = dtypes.int32
    if node.in_connectors.get(edge.dst_conn) is not None:
        node.in_connectors[edge.dst_conn] = dtypes.pointer(dtypes.int32)
    for inner_state in node.sdfg.states():
        for dn in inner_state.data_nodes():
            if dn.data == edge.dst_conn:
                for out in inner_state.out_edges(dn):
                    for leaf in inner_state.memlet_tree(out).leaves():
                        retype_nested(leaf)


def narrow(sdfg: SDFG, name: str, bounds: tuple[int, int], loop: LoopRegion) -> str:
    """Add the ``int32`` copy of ``name`` at entry and read it everywhere ``name`` was read; returns its name."""
    desc = sdfg.arrays[name]
    copy = sdfg.add_transient(f"{name}_i32", desc.shape, dtypes.int32, find_new_name=True)[0]
    for state in sdfg.states():
        for dn in state.data_nodes():
            if dn.data != name:
                continue
            dn.data = copy
            for out in state.out_edges(dn):
                for edge in state.memlet_tree(out):
                    if edge.data.data == name:
                        edge.data.data = copy
                    retype_nested(edge)
    for edge in sdfg.all_interstate_edges():
        edge.data.replace(name, copy, replace_keys=False)
    entry_state = sdfg.add_state_before(sdfg.start_block, f"narrow_{name}", is_start_block=True)
    params = [f"__n{i}" for i in range(len(desc.shape))]
    index = ", ".join(params)
    map_entry = entry_state.add_mapped_tasklet(
        f"narrow_{name}",
        {p: f"0:{extent}" for p, extent in zip(params, desc.shape)},
        {"__wide": Memlet(f"{name}[{index}]")},
        "__narrow = __wide",
        {"__narrow": Memlet(f"{copy}[{index}]")},
        external_edges=True,
    )[1]
    map_entry.specialization_hint = NARROW_HINT.format(
        array=name, lo=bounds[0], hi=bounds[1], provenance="declared", loop=loop.label, sweeps=BREAK_EVEN_SWEEPS
    )
    return copy


class NarrowIndexArrays(ppl.Pass):
    """Read a premise-bounded ``int64`` input array swept in a loop through an ``int32`` copy (module docstring)."""

    CATEGORY: str = "CPU Specialization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Descriptors | ppl.Modifies.AccessNodes | ppl.Modifies.States

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> dict[str, str] | None:
        """Narrow every qualifying array of the top-level ``sdfg``.

        :returns: The copy of each narrowed array, or ``None`` if none qualifies.
        """
        written = array_facts.written_containers(sdfg)
        narrowed: dict[str, str] = {}
        for name, desc in list(sdfg.arrays.items()):
            if desc.transient or name in written or not isinstance(desc, data.Array) or desc.dtype != dtypes.int64:
                continue
            bounds = bounded_by_premise(sdfg, name)
            if bounds is None:
                continue
            # Each read: the graph it is in and the names its subscript reads
            reads = [
                (
                    st.parent_graph,
                    {str(f) for e in st.out_edges(n) if not e.data.is_empty() for f in e.data.subset.free_symbols},
                )
                for st in sdfg.states()
                for n in st.data_nodes()
                if n.data == name and is_read(st, n)
            ]
            reads += [
                (region, set(e.data.free_symbols) - {name})
                for region in sdfg.all_control_flow_regions()
                for e in region.edges()
                if name in e.data.free_symbols
            ]
            loops = [loop for loop in (sweeping_loop(*read) for read in reads) if loop is not None]
            if loops:
                narrowed[name] = narrow(sdfg, name, bounds, loops[0])
        return narrowed or None
