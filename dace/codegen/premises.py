# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Checks the premises of a compiled program when Python calls it. The generated code contains no checks."""

import ctypes
import math
from collections.abc import Callable, Sequence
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
    specialized = OrderedSet(relation.replaced(constants) for relation in sdfg.symbol_repo.params.declared_relations())
    return sorted((relation for relation in specialized if relation_names(relation) <= taken), key=relation_order)


def truncating_quotient(dividend: int, divisor: int) -> int:
    """Divides as C++ does."""
    return math.trunc(Fraction(dividend) / Fraction(divisor))


def truncating_remainder(dividend: int, divisor: int) -> int:
    """The remainder of ``truncating_quotient``."""
    return dividend - divisor * truncating_quotient(dividend, divisor)


def ceiling_quotient(dividend: int, divisor: int) -> int:
    """Divides as the ``int_ceil`` of the DaCe runtime does."""
    return truncating_quotient(dividend + divisor - 1, divisor)


def divides(divisor: int, multiple: int) -> bool:
    """Whether ``multiple`` is ``divisor`` times an integer."""
    return multiple == 0 if divisor == 0 else multiple % divisor == 0


#: The Python meaning of DaCe's symbolic functions
FUNCTIONS: dict[str, Callable[..., Any]] = {
    "int_floor": truncating_quotient,
    "int_ceil": ceiling_quotient,
    "py_floor": lambda dividend, divisor: dividend // divisor,
    "CMod": truncating_remainder,
    "ipow": pow,
    "divides": divides,
}

#: The SymPy form of each relation kind
CONDITIONS: dict[RelationKind, Callable[..., sympy.Basic]] = {
    RelationKind.LT: sympy.StrictLessThan,
    RelationKind.LE: sympy.LessThan,
    RelationKind.EQ: sympy.Equality,
    RelationKind.NE: sympy.Unequality,
    RelationKind.DIVIDES: sympy.Function("divides"),
}


def python_value(argument: Any) -> Any:
    """The Python value of a call argument."""
    return argument.value if isinstance(argument, ctypes._SimpleCData) else argument


def exact(value: Any) -> Any:
    """An integer as a fraction, so that ``M / 2`` does not round. Other values stay."""
    return Fraction(int(value)) if isinstance(value, Integral) else value


class PremiseCheck:
    """Checks one premise for given symbol values."""

    def __init__(self, premise: Relation) -> None:
        self.premise = premise
        self.names = sorted(relation_names(premise))
        fractions = sorted(
            {atom for side in (premise.lhs, premise.rhs) for atom in side.atoms(sympy.Rational) if not atom.is_Integer}
        )
        placeholders = {value: sympy.Dummy("fraction") for value in fractions}
        self.fractions = [Fraction(int(value.p), int(value.q)) for value in fractions]
        lhs, rhs = (side.xreplace(placeholders) for side in (premise.lhs, premise.rhs))
        # Integers suffice without a division
        self.is_exact = not fractions and not any(power.exp.is_negative for power in (lhs - rhs).atoms(sympy.Pow))
        self.condition = sympy.lambdify(
            [*(sympy.Symbol(name) for name in self.names), *placeholders.values()],
            CONDITIONS[premise.kind](*(with_plain_symbols(side) for side in (lhs, rhs)), evaluate=False),
            modules=[FUNCTIONS, "math"],
        )

    def holds(self, values: Sequence[Any]) -> bool:
        """Whether the premise holds for the values of ``names``. A division by zero breaks it."""
        operands = values if self.is_exact else [exact(value) for value in values]
        try:
            return bool(self.condition(*operands, *self.fractions))
        except ZeroDivisionError:
            return False


def with_plain_symbols(expr: sympy.Expr) -> sympy.Expr:
    """``expr`` over SymPy symbols without assumptions, which match the parameters of a generated function by name."""
    names = (free for free in expr.free_symbols if not isinstance(free, sympy.Dummy))
    return expr.xreplace({free: sympy.Symbol(str(free)) for free in names})


class ProgramPremises:
    """Checks all premises of a program against the arguments of a call."""

    def __init__(self, sdfg: "SDFG", argument_names: Sequence[str]) -> None:
        """Prepares the checks.

        :param sdfg: The SDFG of the program.
        :param argument_names: The names of the arguments that ``check`` receives, in order.
        """
        self.program = sdfg.name
        position = {name: index for index, name in enumerate(argument_names)}
        checks = [PremiseCheck(premise) for premise in program_premises(sdfg)]
        self.checks = [(check, [position[name] for name in check.names]) for check in checks]

    def check(self, arguments: Sequence[Any]) -> None:
        """Raises ``ValueError`` for the first premise that the arguments break."""
        for check, positions in self.checks:
            values = [python_value(arguments[index]) for index in positions]
            if not check.holds(values):
                given = ", ".join(f"{name}={value}" for name, value in zip(check.names, values))
                raise ValueError(
                    f'"{self.program}" was optimized assuming {relation_text(check.premise)}, '
                    f"which does not hold for {given}"
                )
