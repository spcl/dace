# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Replay the recorded ``symstr`` corpus: every stored output must be byte-identical.

The corpus at ``data/symstr_corpus.jsonl`` pins the spellings of the shared SymPy printer
(``dace.symbolic.symstr``): one JSON object per line with the expression in ``srepr`` form, the
printer arguments that select the spelling (``cpp_mode``, ``dialect``, ``fp_ctype``,
``arrayexprs``, ``reparsed``), the effective dtype of every free DaCe symbol, and the ``output``
the printer produced. This test rebuilds each expression with ``eval``, prints it under the
recorded settings, and requires the exact recorded text back. Two spellings need more than a
bare ``sympy.srepr`` to rebuild: a ``TypedConstant`` is recorded as a call of an undefined
function named after its dtype (``TypedConstant_int32(Integer(-1))``), and a ``SymExpr`` with
an approximation is recorded as its main expression, which is what ``symstr`` prints.

How the corpus was made: the pytest plugin ``tests/codegen/symstr_recorder.py``, armed by
``DACE_RECORD_SYMSTR=<file>``, records every ``symstr`` spelling. With it loaded, every
``tests/codegen/cpf`` test file was run one at a time plus
``tests/corpus/cloudsc_regression_test.py``; the raw log was deduplicated and every line was
replayed in a fresh process, keeping only lines that reproduce byte-identically there (lines
that need ambient codegen facts or an unparsable ``srepr`` cannot replay and were dropped),
capped at 5000 unique lines. Targeted lines recorded the same way pin the integer helpers
(``py_mod``/``c_mod``/``py_floor``/``int_floor``) and the fp32/fp64 ``Rational`` spellings,
which the kernel runs rarely reach. Regenerating the corpus the same way must keep this test green:
a diff here is a changed printer spelling, not a stale file.
"""

import json
import pathlib
from typing import Any

import sympy

from dace import cpf_lowering, dtypes
from dace import symbolic as symbolic_module
from dace.libraries.tileops.ops import TYPECLASS_BY_NAME
from dace.symbolic import TypedConstant, serialization_symbol_dtypes, symbol, symstr

#: The recorded corpus, next to this file.
CORPUS_PATH = pathlib.Path(__file__).parent / "data" / "symstr_corpus.jsonl"

#: Hard cap from the ticket that collected the corpus.
MAX_CORPUS_LINES = 5000


def dtype_authority(typenames: dict[str, str]) -> dict[str, dtypes.typeclass]:
    """The recorded dtype names back to typeclasses, dropping names with no typeclass."""
    authority: dict[str, dtypes.typeclass] = {}
    for name, typename in typenames.items():
        typeclass = TYPECLASS_BY_NAME.get(typename)
        if typeclass is not None:
            authority[name] = typeclass
    return authority


def rebuild_expression(srepr: str, typenames: dict[str, str]) -> Any:
    """``eval`` a recorded ``srepr`` with DaCe symbols carrying their recorded dtypes.

    ``sympy.srepr`` does not render a DaCe symbol's dtype, so a bare ``eval`` would rebuild
    every symbol with the default dtype and the replay could infer another ``fp_ctype``. The
    ``symbol`` name therefore resolves to a factory that applies the recorded dtype map.
    """
    authority = dtype_authority(typenames)

    def make_symbol(name: str | None = None, dtype: Any = None, **assumptions: Any) -> Any:
        if name in authority:
            dtype = authority[name]
        return symbol(name, dtype=dtype, **assumptions)

    def make_typed_constant(value: Any, typeclass: dtypes.typeclass) -> Any:
        return TypedConstant(value, typeclass)

    namespace: dict[str, Any] = {}
    namespace.update(vars(sympy))
    namespace.update(vars(symbolic_module))
    namespace["symbol"] = make_symbol
    for typename, typeclass in TYPECLASS_BY_NAME.items():
        namespace[f"TypedConstant_{typename}"] = lambda value, found=typeclass: make_typed_constant(value, found)
    return eval(srepr, {"__builtins__": {}}, namespace)


def replay_record(record: dict[str, Any]) -> str:
    """Rebuild the recorded expression and print it under the recorded settings."""
    typenames: dict[str, str] = dict(record.get("dtypes") or {})
    expression = rebuild_expression(str(record["srepr"]), typenames)
    arrayexprs = record.get("arrayexprs")
    arrays = frozenset(arrayexprs) if arrayexprs else None
    dialect = cpf_lowering.Dialect[str(record["dialect"])]
    with serialization_symbol_dtypes(dtype_authority(typenames)):
        return symstr(
            expression,
            arrays,
            cpp_mode=bool(record["cpp_mode"]),
            dialect=dialect,
            fp_ctype=record.get("fp_ctype"),
            reparsed=bool(record.get("reparsed")),
        )


def test_symstr_corpus_replays_byte_identical() -> None:
    """Every unique corpus line reprints to its recorded output exactly."""
    raw_lines = CORPUS_PATH.read_text(encoding="utf-8").splitlines()
    assert raw_lines, "symstr corpus is empty"
    seen: dict[str, None] = {}
    failures: list[str] = []
    for lineno, line in enumerate(raw_lines, start=1):
        if line in seen:
            continue
        seen[line] = None
        record = json.loads(line)
        try:
            output = replay_record(record)
        except Exception as exc:
            failures.append(f"line {lineno}: replay raised {exc!r}")
            continue
        if output != record["output"]:
            failures.append(f"line {lineno}: {output!r} != recorded {record['output']!r}")
    assert len(seen) <= MAX_CORPUS_LINES, f"corpus holds {len(seen)} unique lines, cap is {MAX_CORPUS_LINES}"
    assert not failures, "corpus replay diverged:\n" + "\n".join(failures)


if __name__ == "__main__":
    test_symstr_corpus_replays_byte_identical()
