# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Symbol premises for tests that build an SDFG and state what its caller knows."""

from collections.abc import Iterable

import dace
from dace import PremiseKind as P

SIGNED_INTEGERS = (dace.int8, dace.int16, dace.int32, dace.int64)


def nonnegative(sdfg: dace.SDFG, names: Iterable[str]) -> dace.SDFG:
    """``sdfg``, with ``names`` stated nonnegative."""
    for name in names:
        sdfg.add_premise(name, P.NONNEGATIVE)
    return sdfg


def stored_facts(sdfg: dace.SDFG) -> list[dace.symbolic.Premise]:
    """Every fact about a container ``sdfg`` or a nested SDFG stores, on entry or in a region."""
    return [
        fact
        for nested in sdfg.all_sdfgs_recursive()
        for premises in (nested.premise_repo.data, *nested.premise_repo.scopes.values())
        for facts in premises.values()
        for fact in facts
    ]


def known_nonnegative(sdfg: dace.SDFG) -> list[str]:
    """What a caller such as the benchmark knows nonnegative: every integer size symbol and scalar argument."""
    sizes = [name for name in sdfg.free_symbols if sdfg.symbols.get(name) in SIGNED_INTEGERS]
    scalars = [
        name
        for name, desc in sdfg.arrays.items()
        if isinstance(desc, dace.data.Scalar) and not desc.transient and desc.dtype in SIGNED_INTEGERS
    ]
    return sorted([*sizes, *scalars])
