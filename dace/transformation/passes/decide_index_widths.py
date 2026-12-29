# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Decide which index arrays a program reads with 32 bits.

An ``int64`` input array the program sweeps many times (the column indices of a CSR matrix in a Krylov solver) is read
through an ``int32`` copy if every entry provably fits. The copy costs one pass, reading 8 and writing 4 bytes per
entry; every later sweep then moves 4 bytes per entry fewer. It pays after more than three sweeps, so it is made only
where the program reads the array inside a sequential loop whose trip count is not provably below four, and never
writes it. A single sweep (one SpMV) is left alone.

The proof needs a premise that bounds the entries (``BOUNDED``, or ``INJECTIVE`` with a range). A literal bound decides
alone. A symbolic one, ``BOUNDED(low=0, high='N - 1')``, also needs a premise that bounds its symbols, such as
``LESS_THAN(2**31)`` of ``N``. The premise of the array is trusted, those of the symbols are checked on every call.
Without a proof the array keeps its 64 bits.

Runs once per target, first, on the canonical form: in
:func:`~dace.transformation.passes.cpu_specialization.pipeline.cpu_specialize`, and in
:func:`~dace.transformation.passes.finalize.finalize.offload_to_gpu` before the offload, which makes the map that
fills the copy a kernel. The map is at program entry; every read of the array, through nested SDFGs too, then reads
the copy.
"""

from typing import Any

import sympy

from dace import SDFG, Memlet, data, dtypes, symbolic
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion, is_read
from dace.symbolic_facts import (
    DistinctGroup,
    FactKind,
    Relation,
    RelationKind,
    Truth,
    ask,
    relation_names,
    relation_text,
)
from dace.transformation import pass_pipeline as ppl
from dace.transformation.helpers import names_in
from dace.transformation.passes.analysis import array_facts, loop_analysis

INT32_RANGE = (-(2**31), 2**31 - 1)

#: Sweeps after which the copy has paid for itself: it moves 8 + 4 bytes per entry, a sweep of the copy saves 4.
BREAK_EVEN_SWEEPS = 3

#: What the copy map states, for a CPF reader: the premises and where they come from.
NARROW_HINT = (
    "int32 copy of {array}: {proof}, and loop {loop} sweeps it more than {sweeps} times, so the 4-byte copy moves less "
    "than the 8-byte original"
)


def fits_int32(sdfg: SDFG, name: str) -> str | None:
    """The premises that put every entry of ``name`` in the range of ``int32``, as text, or None without a proof."""
    # From the relations alone: the order of a small symbol and a large one says nothing about 2**31
    facts = sdfg.facts().recording(None)
    for fact in sdfg.premises(name):
        if not (fact.kind is FactKind.BOUND or fact.is_distinct(DistinctGroup.ALL)) or fact.sentinel is not None:
            continue
        if fact.lo is None or fact.hi is None:
            continue
        lowest, highest = (sympy.Integer(end) for end in INT32_RANGE)
        ends = (Relation(RelationKind.LE, lowest, fact.lo), Relation(RelationKind.LE, fact.hi, highest))
        if any(ask(end, facts) is not Truth.TRUE for end in ends):
            continue
        symbols = {str(symbol) for symbol in fact.lo.free_symbols | fact.hi.free_symbols}
        checked = [relation_text(r) for r in sdfg.symbol_repo.relations if relation_names(r) & symbols]
        return f"every entry lies in [{fact.lo}, {fact.hi}] (declared)" + (
            f" with {' and '.join(checked)} (checked on every call)" if checked else ""
        )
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


def narrow(sdfg: SDFG, name: str, proof: str, loop: LoopRegion) -> str:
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
        array=name, proof=proof, loop=loop.label, sweeps=BREAK_EVEN_SWEEPS
    )
    return copy


class DecideIndexWidths(ppl.Pass):
    """Read an ``int64`` input array swept in a loop through an ``int32`` copy where that is proven safe (module
    docstring)."""

    CATEGORY: str = "Specialization"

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
            proof = fits_int32(sdfg, name)
            if proof is None:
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
                narrowed[name] = narrow(sdfg, name, proof, loops[0])
        return narrowed or None
