# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The standing facts of canonicalization's contract, for passes and tests that have no SDFG in reach."""

from collections.abc import Set as AbstractSet
from typing import Any

import sympy

from dace.symbolic import UndefinedSymbol, symbol
from dace.symbolic_facts import Facts, Predicate, predicate_relation


def contract_facts(*exprs: Any, positive: AbstractSet[str] = frozenset()) -> Facts:
    """Canonicalization's standing contract, stated as facts: every free symbol of ``exprs`` is a nonnegative integer
    (``positive`` names a positive one). For a caller with no SDFG in reach; a caller that has one asks its facts
    (``sdfg.facts()``, ``SymbolResolver().facts_at(...)``) instead, which is where this contract is meant to end up."""
    names = sorted(
        {
            str(sym)
            for expr in exprs
            if isinstance(expr, sympy.Basic)
            for sym in expr.free_symbols
            if isinstance(sym, sympy.Symbol) and not isinstance(sym, UndefinedSymbol)
        }
        | set(positive)
    )
    return Facts(
        [
            predicate_relation(Predicate.POSITIVE if name in positive else Predicate.NONNEGATIVE, symbol(name))
            for name in names
        ],
        frozenset(names),
    )
