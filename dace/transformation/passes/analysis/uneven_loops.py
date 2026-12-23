# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Which loops have a trip count that depends on the data they read (a CSR row) or on the iteration around them."""

from typing import Any

from dace import SDFG, symbolic
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.analysis import loop_analysis


def data_bound_names(sdfg: SDFG) -> set[str]:
    """The symbols an interstate edge of ``sdfg`` (or of an SDFG nested in it) sets from a container read."""
    names = set()
    for sd in sdfg.all_sdfgs_recursive():
        for edge in sd.all_interstate_edges():
            for name, value in edge.data.assignments.items():
                if symbolic.pystr_to_symbolic(value).atoms(symbolic.Subscript):
                    names.add(name)
    return names


def reads_data(expr: Any, data_bound: set[str]) -> bool:
    """Whether ``expr`` reads a container directly or through a data-bound symbol."""
    if expr is None:
        return True
    return bool(expr.atoms(symbolic.Subscript)) or any(str(s) in data_bound for s in expr.free_symbols)


def uneven_loop(loop: LoopRegion, data_bound: set[str], iteration: set[str] = frozenset()) -> bool:
    """Whether ``loop``'s trip count can differ between iterations of the map around it: a ``while`` loop, bounds
    that read memory, or a trip count naming one of the ``iteration`` symbols (the map's parameters, as the loop's
    SDFG names them)."""
    if not loop.loop_variable:
        return True
    start, end = loop_analysis.get_init_assignment(loop), loop_analysis.get_loop_end(loop)
    if reads_data(start, data_bound) or reads_data(end, data_bound):
        return True
    return names_any(end - start, iteration)


def names_any(expr: Any, names: set[str]) -> bool:
    """Whether ``expr`` reads a symbol of ``names``."""
    return any(str(s) in names for s in symbolic.pystr_to_symbolic(expr).free_symbols)
