# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Inline the array loads that scalars hold into the index symbols computed from them.

The per-lane index lowering reads a gather or scatter index off its assignment (``j = idx[i]``). Canonicalization keeps
a value loaded from data as data, so the load may sit in a scalar (``s = idx[i] - 1``, ``j = s + 1``). Its read is staged
as a tile of its own, after which nothing in ``j`` names the iterator and the store looks the same in every lane.
"""

from typing import Any

import dace
from dace import data as dt
from dace import symbolic
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.analysis import array_facts


def held_value(sdfg: dace.SDFG, edge: Any, name: str) -> Any | None:
    """What the transient scalar ``name`` holds on the interstate ``edge``, over the array elements it was
    computed from, or ``None``: its one write runs before ``edge`` on every path, and nothing after
    that write changes what it read. A view counts as written by the edge that defines it, so no load of one passes."""
    desc = sdfg.arrays[name]
    writes = array_facts.write_edges(sdfg, name)
    if not (isinstance(desc, dt.Scalar) and desc.transient) or len(writes) != 1:
        return None
    state, store = writes[0]
    chain = [edge.src, *array_facts.preceding_chain(edge.src)[0]]
    if state not in chain or store.data.wcr is not None or state.entry_node(store.src) is not None:
        return None
    value = array_facts.scalar_value(state, store, desc.dtype)
    if value is None or not value.atoms(symbolic.Subscript):
        return None
    since = chain[: chain.index(state) + 1]
    read = {str(load.args[0]) for load in value.atoms(symbolic.Subscript)}
    names = {str(s) for s in value.free_symbols}
    changed = any(
        any(array_facts.writes(block, array) for array in read)
        or any(array_facts.assigns(block, symbol) for symbol in names)
        for block in since
    )
    return None if changed else value


class InlineHeldIndexLoads(ppl.Pass):
    """Write the assignment of every symbol a memlet is indexed with over the array elements themselves, where it reads
    scalars holding them (:func:`held_value`)."""

    CATEGORY: str = "Vectorization Preparation"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.InterstateEdges

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: dace.SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """:returns: the number of assignments rewritten, or ``None`` if none."""
        return sum(self.inline(nested) for nested in sdfg.all_sdfgs_recursive()) or None

    def inline(self, sdfg: dace.SDFG) -> int:
        indices = {str(s) for state in sdfg.states() for e in state.edges() for s in e.data.free_symbols}
        count = 0
        for edge in sdfg.all_interstate_edges():
            for name in [n for n in edge.data.assignments if n in indices]:
                expr = symbolic.pystr_to_symbolic(edge.data.assignments[name])
                inlined = expr
                while values := {
                    term: value
                    for term in inlined.free_symbols | inlined.atoms(symbolic.Subscript)
                    if (held := str(term.args[0] if isinstance(term, symbolic.Subscript) else term)) in sdfg.arrays
                    and (value := held_value(sdfg, edge, held)) is not None
                }:
                    inlined = inlined.xreplace(values)
                if inlined != expr:
                    edge.data.assignments[name] = symbolic.symstr(inlined)
                    count += 1
        return count
