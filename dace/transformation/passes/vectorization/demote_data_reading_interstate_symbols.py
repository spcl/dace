# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Turn a symbol an interstate edge assigns FROM ARRAY DATA back into data flow.

The frontend spells an array-element read as an interstate assignment
(``b = A[i]``), so the consumer reads a bare symbol with a different value
per lane. The tile converter would splat lane 0 across the tile and refuse
the kernel. Demote the symbol to a Register scalar and re-emit the
assignment as a tasklet reading the arrays through memlets.
"""

from typing import Any

from ordered_set import OrderedSet

from dace import SDFG, properties, symbolic
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.passes.canonicalize.normalization.demote_non_structural_symbols import demote_symbols


def data_reading_assigned_symbols(sd: SDFG) -> OrderedSet[str]:
    """Symbols ``sd``'s own interstate edges assign from one of its arrays, in insertion order."""
    found: OrderedSet[str] = OrderedSet()
    for edge in sd.all_interstate_edges():
        for name, rhs in edge.data.assignments.items():
            try:
                expr = symbolic.pystr_to_symbolic(str(rhs))
            except Exception:  # noqa: BLE001 -- an unparsable RHS is not this pass's business
                continue
            # A subscript ``arr[i]`` carries the array as its head; a whole-array read spells the
            # name directly. Both are reads that no AccessNode records.
            heads = {str(sub.args[0]) for sub in expr.atoms(symbolic.Subscript)}
            heads |= {str(s) for s in expr.free_symbols}
            if heads & set(sd.arrays.keys()):
                found.add(name.strip())
    return found


@properties.make_properties
@transformation.explicit_cf_compatible
class DemoteDataReadingInterstateSymbols(ppl.Pass):
    """Demote every symbol an interstate assignment defines from array data to a scalar transient."""

    CATEGORY: str = "Vectorization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self) -> list[type[ppl.Pass] | ppl.Pass]:
        return []

    def apply_pass(self, sdfg: SDFG, _pipeline_results: dict[str, Any]) -> int | None:
        """:returns: how many symbols were demoted, or ``None`` when none was."""
        return demote_symbols(sdfg, data_reading_assigned_symbols, booleans=True) or None

    def report(self, pass_retval: int) -> str:
        return f"Demoted {pass_retval} data-reading interstate symbols to scalars."
