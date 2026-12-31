# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Parse text as SymPy, or learn that it is not an expression."""

import sympy

from dace.symbolic import pystr_to_symbolic

#: What :func:`pystr_to_symbolic` raises on text that is no expression SymPy reads (tasklet code, a chained comparison)
PARSE_ERRORS = (sympy.SympifyError, SyntaxError, TypeError, NotImplementedError)


def parse_or_none(text: str) -> sympy.Basic | None:
    """``text`` as SymPy, or ``None`` when it is not an expression SymPy reads (:data:`PARSE_ERRORS`)."""
    try:
        return pystr_to_symbolic(text)
    except PARSE_ERRORS:
        return None
