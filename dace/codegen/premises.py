# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Checks the premises of a compiled program when Python calls it. The generated code contains no checks."""

import ctypes
import math
import operator
from collections.abc import Sequence
from fractions import Fraction
from numbers import Integral
from typing import TYPE_CHECKING, Any

import sympy
from ordered_set import OrderedSet

from dace.symbolic_facts import Relation, RelationKind, relation_names, relation_order, relation_text

if TYPE_CHECKING:
    from dace.sdfg.sdfg import SDFG


def program_premises(sdfg: "SDFG") -> list[Relation]:
    """The premises on symbols the program takes, with the constants of the SDFG inserted, in a fixed order."""
    free = {str(name) for name in sdfg.free_symbols}
    taken = {name for name in sdfg.used_symbols(all_symbols=False) if name in free and not name.startswith("__dace")}
    constants = {name: value for name, value in sdfg.constants.items() if name not in sdfg.arrays}
    specialized = OrderedSet(relation.replaced(constants) for relation in sdfg.symbol_repo.declared_relations())
    return sorted((relation for relation in specialized if relation_names(relation) <= taken), key=relation_order)


def truncating_quotient(dividend: Any, divisor: Any) -> int:
    """Divides as C++ does."""
    return math.trunc(Fraction(dividend) / Fraction(divisor))


#: The Python meaning of DaCe's symbolic functions
FUNCTIONS = {
    "int_floor": truncating_quotient,
    "int_ceil": lambda x, y: truncating_quotient(x + y - 1, y),
    "py_floor": operator.floordiv,
    "CMod": lambda x, y: x - y * truncating_quotient(x, y),
    "ipow": pow,
    "Fraction": Fraction,
}

COMPARISONS = {
    RelationKind.LT: operator.lt,
    RelationKind.LE: operator.le,
    RelationKind.EQ: operator.eq,
    RelationKind.NE: operator.ne,
    RelationKind.DIVIDES: lambda divisor, multiple: multiple == 0 if divisor == 0 else multiple % divisor == 0,
}


class PremiseCheck:
    """Checks one premise for given symbol values."""

    def __init__(self, premise: Relation) -> None:
        self.premise = premise
        self.compare = COMPARISONS[premise.kind]
        self.names = sorted(relation_names(premise))
        sides = sympy.Tuple(premise.lhs, premise.rhs)
        fractions = {value for value in sides.atoms(sympy.Rational) if not value.is_Integer}
        divides = any(power.exp.is_negative for power in sides.atoms(sympy.Pow))
        # Integers become fractions if the premise divides, so that ``M / 2`` does not round
        self.integer = Fraction if fractions or divides else int
        exact = sides.xreplace({value: sympy.Function("Fraction")(value.p, value.q) for value in fractions})
        self.sides = sympy.lambdify(self.names, tuple(exact), modules=[FUNCTIONS, "math"])

    def holds(self, values: Sequence[Any]) -> bool:
        """Whether the premise holds for the values of ``names``. A division by zero breaks it."""
        if self.integer is not int or {*map(type, values)} != {int}:
            values = [self.integer(int(value)) if isinstance(value, Integral) else value for value in values]
        try:
            return bool(self.compare(*self.sides(*values)))
        except ZeroDivisionError:
            return False


class ProgramPremises:
    """Checks all premises of a program against its arguments, whose names are given in order."""

    def __init__(self, sdfg: "SDFG", argument_names: list[str]) -> None:
        self.program = sdfg.name
        checks = [PremiseCheck(premise) for premise in program_premises(sdfg)]
        self.checks = [(check, [argument_names.index(name) for name in check.names]) for check in checks]

    def check(self, arguments: Sequence[Any]) -> None:
        """Raises ``ValueError`` for the first premise that the arguments break."""
        for check, positions in self.checks:
            given = [arguments[index] for index in positions]
            values = [value.value if isinstance(value, ctypes._SimpleCData) else value for value in given]
            if not check.holds(values):
                texts = ", ".join(f"{name}={value}" for name, value in zip(check.names, values))
                raise ValueError(
                    f'"{self.program}" was optimized assuming {relation_text(check.premise)}, '
                    f"which does not hold for {texts}"
                )
