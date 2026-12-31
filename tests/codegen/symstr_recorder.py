# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Records ``dace.symbolic.symstr`` calls into the corpus ``symstr_corpus_test.py`` replays.

Load it as a pytest plugin with the target file in ``DACE_RECORD_SYMSTR``::

    DACE_RECORD_SYMSTR=/tmp/raw.jsonl PYTHONPATH=tests/codegen python -m pytest -p symstr_recorder tests/codegen/cpf

It wraps the memoized printer body ``dace.symbolic._symstr``, which every ``symstr`` caller reaches whatever name it
imported, so one line is written per distinct call (a cache hit prints the same text again). Without the variable the
plugin changes nothing.
"""

import json
import os
from typing import Any

import sympy

from dace import cpf_lowering, symbolic

#: Marker ``sympy.Function`` subclasses by dtype name, so a recorded ``srepr`` rebuilds
#: typed constants with ``eval``. A bare ``sympy.srepr`` prints a ``TypedConstant`` as its
#: value, losing its dtype; swapping each one for a call of its dtype's marker before printing
#: keeps the dtype in the text the replay evaluates.
TYPED_CONSTANT_MARKERS: dict[str, type[sympy.Basic]] = {}


def typed_constant_marker(dtype_name: str) -> type[sympy.Basic]:
    """The marker class recording constants of the ``to_string`` dtype ``dtype_name``."""
    marker = TYPED_CONSTANT_MARKERS.get(dtype_name)
    if marker is None:
        marker = type(f"TypedConstant_{dtype_name}", (sympy.Function,), {})
        TYPED_CONSTANT_MARKERS[dtype_name] = marker
    return marker


def expression_srepr(expression: Any) -> str:
    """``sympy.srepr`` of ``expression`` that a replay can rebuild with ``eval``.

    Two repairs over a bare ``sympy.srepr``. A ``SymExpr`` whose approximation differs from
    its main expression is not a SymPy object, so its ``srepr`` is an unparsable ``repr``;
    record the main expression instead, which is what ``symstr`` prints. A ``TypedConstant``
    prints as its bare value, losing its dtype, so each one is first swapped for a call of its
    dtype's marker (``TypedConstant_int32(Integer(-1))``); the replay maps every such name back
    to a ``TypedConstant`` of that dtype.
    """
    if isinstance(expression, symbolic.SymExpr):
        expression = expression.expr
    if isinstance(expression, sympy.Basic):
        markers = {
            dtype_name: typed_constant_marker(dtype_name)
            for dtype_name in sorted(
                {
                    atom.dtype.to_string()
                    for atom in expression.atoms(symbolic.TypedConstant)
                    if isinstance(atom, symbolic.TypedConstant)
                }
            )
        }
        if markers:

            def mark_typed_constant(node: sympy.Basic) -> sympy.Basic:
                """One ``TypedConstant`` swapped for its dtype marker's call."""
                marked = node
                if isinstance(node, symbolic.TypedConstant):
                    marked = markers[node.dtype.to_string()](node.value)
                return marked

            expression = expression.replace(lambda node: isinstance(node, symbolic.TypedConstant), mark_typed_constant)
    return sympy.srepr(expression)


def record_symstr(
    sym: Any,
    arrayexprs: frozenset[str] | None,
    cpp_mode: bool,
    dialect: cpf_lowering.Dialect,
    fp_ctype: str | None,
    reparsed: bool,
    output: str,
) -> None:
    """Append one JSON line for this ``symstr`` call when recording is armed, else do nothing.

    Recording is armed by the ``DACE_RECORD_SYMSTR`` environment variable naming the file. The
    line carries ``srepr`` (so the expression rebuilds with ``eval``), the printer arguments that
    select the spelling (``cpp_mode``, ``dialect``, ``fp_ctype``, ``arrayexprs``, ``reparsed``),
    the effective dtype of every free DaCe symbol (so the replay prints under the same types), and
    the printed ``output``. Never raises: recording must not change what ``symstr`` computes.
    """
    path = os.environ.get("DACE_RECORD_SYMSTR")
    if not path:
        return
    try:
        typenames: dict[str, str] = {}
        if isinstance(sym, sympy.Basic):
            for atom in sym.free_symbols:
                if isinstance(atom, symbolic.symbol):
                    try:
                        typenames[str(atom.name)] = symbolic.symbol_dtype(atom).to_string()
                    except Exception:
                        continue
        record = {
            "srepr": expression_srepr(sym),
            "cpp_mode": bool(cpp_mode),
            "dialect": dialect.name if isinstance(dialect, cpf_lowering.Dialect) else type(dialect).__name__,
            "fp_ctype": fp_ctype,
            "arrayexprs": sorted(arrayexprs) if arrayexprs else None,
            "reparsed": bool(reparsed),
            "dtypes": typenames,
            "output": output,
        }
        line = json.dumps(record, sort_keys=True)
    except Exception:
        return
    try:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")
    except OSError:
        return


def install() -> None:
    """Wrap ``dace.symbolic._symstr`` so every computed spelling is recorded; keeps its cache controls."""
    printer = symbolic._symstr

    def recording(sym, arrayexprs=None, cpp_mode=False, dialect=None, fp_ctype=None, reparsed=False, context=()):
        output = printer(sym, arrayexprs, cpp_mode, dialect, fp_ctype, reparsed, context)
        record_symstr(sym, arrayexprs, cpp_mode, dialect, fp_ctype, reparsed, output)
        return output

    symbolic._symstr = recording


if os.environ.get("DACE_RECORD_SYMSTR"):
    install()
