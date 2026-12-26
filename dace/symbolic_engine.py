# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""SymPy class heads consumed as ``symbolic.SymbolicBasic/Expr/Boolean``.

Explicitly re-exports the SymPy classes behind those aliases (plus
``Relational`` for the retained API). Static definitions only; no dynamic
backend forwarding.
"""

import sympy
import sympy.core.relational
import sympy.logic.boolalg

Basic: type = sympy.Basic
Expr: type = sympy.Expr
Boolean: type = sympy.logic.boolalg.Boolean
Relational: type = sympy.core.relational.Relational

__all__: list[str] = ["Basic", "Boolean", "Expr", "Relational"]
