# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Translates symbolic expressions and relations to Z3 and decides them.

This is the only module that uses Z3. ``dace.symbolic_facts`` provides the interface for the rest of DaCe.
"""

import functools
import os
import threading
from collections.abc import Callable, Iterable

import sympy
import z3

from dace import symbolic
from dace.symbolic_facts import Relation, RelationKind

#: The deterministic amount of work Z3 may spend on one question. Z3 answers "unknown" beyond it.
RESOURCE_LIMIT = 2_000_000

#: The work Z3 may spend in the shared context before the question moves to a context of its own
SHARED_LIMIT = RESOURCE_LIMIT // 10

#: The largest constant exponent that becomes a product.
MAX_EXPANDED_EXPONENT = 8

#: Guards the global Z3 context, which is not thread-safe.
Z3_LOCK = threading.RLock()
if hasattr(os, "register_at_fork"):  # Not on Windows
    # A child must not inherit a lock that another thread of the parent holds
    os.register_at_fork(before=Z3_LOCK.acquire, after_in_parent=Z3_LOCK.release, after_in_child=Z3_LOCK.release)

# Python may free terms while another thread uses Z3
z3.Z3_enable_concurrent_dec_ref(z3.main_ctx().ref())


def as_real(term: z3.ArithRef) -> z3.ArithRef:
    """Converts an integer term to a real one."""
    return z3.ToReal(term) if term.is_int() else term


def same_sort(terms: Iterable[z3.ArithRef]) -> list[z3.ArithRef]:
    """Converts all terms to reals unless all are integers."""
    terms = list(terms)
    return terms if all(term.is_int() for term in terms) else [as_real(term) for term in terms]


def total(terms: list[z3.ArithRef]) -> z3.ArithRef:
    return functools.reduce(lambda left, right: left + right, same_sort(terms))


def product(terms: list[z3.ArithRef]) -> z3.ArithRef:
    return functools.reduce(lambda left, right: left * right, same_sort(terms))


def minimum(terms: list[z3.ArithRef]) -> z3.ArithRef:
    return functools.reduce(lambda left, right: z3.If(left <= right, left, right), same_sort(terms))


def maximum(terms: list[z3.ArithRef]) -> z3.ArithRef:
    return functools.reduce(lambda left, right: z3.If(left >= right, left, right), same_sort(terms))


def absolute(terms: list[z3.ArithRef]) -> z3.ArithRef:
    return z3.If(terms[0] >= 0, terms[0], -terms[0])


def real_floor(terms: list[z3.ArithRef]) -> z3.ArithRef:
    return z3.ToInt(as_real(terms[0]))


def real_ceiling(terms: list[z3.ArithRef]) -> z3.ArithRef:
    return -z3.ToInt(-as_real(terms[0]))


def truncating_quotient(terms: list[z3.ArithRef]) -> z3.ArithRef:
    """Divides integers as C++ does. Z3 truncates for a nonnegative dividend."""
    dividend, divisor = terms
    return z3.If(dividend >= 0, dividend / divisor, -((-dividend) / divisor))


def floor_quotient(terms: list[z3.ArithRef]) -> z3.ArithRef:
    """Divides integers as Python does. Z3 floors for a positive divisor."""
    dividend, divisor = terms
    return z3.If(divisor > 0, dividend / divisor, (-dividend) / (-divisor))


def ceiling_quotient(terms: list[z3.ArithRef]) -> z3.ArithRef:
    """Divides integers as the ``int_ceil`` of the DaCe runtime does, which rounds up for every sign."""
    dividend, divisor = terms
    return -floor_quotient([-dividend, divisor])


def truncating_remainder(terms: list[z3.ArithRef]) -> z3.ArithRef:
    return terms[0] - terms[1] * truncating_quotient(terms)


def floor_remainder(terms: list[z3.ArithRef]) -> z3.ArithRef:
    return terms[0] - terms[1] * floor_quotient(terms)


Operation = Callable[[list[z3.ArithRef]], z3.ArithRef]


#: The translation of each function that accepts integers and reals
REAL_OPERATIONS: dict[type, Operation] = {
    sympy.Add: total,
    sympy.Mul: product,
    sympy.Min: minimum,
    sympy.Max: maximum,
    sympy.Abs: absolute,
    sympy.floor: real_floor,
    sympy.ceiling: real_ceiling,
}

#: The translation of each function that is defined for integers only
INTEGER_OPERATIONS: dict[type, Operation] = {
    symbolic.int_floor: truncating_quotient,
    symbolic.py_floor: floor_quotient,
    symbolic.int_ceil: ceiling_quotient,
    symbolic.CMod: truncating_remainder,
    symbolic.py_mod: floor_remainder,
    sympy.Mod: floor_remainder,
}


class Translator:
    """Translates expressions over one set of integer names to Z3 terms.

    An expression without a translation becomes an unknown: equal expressions share one unknown.
    """

    def __init__(self, integers: frozenset[str]) -> None:
        self.integers = integers
        self.unknowns: dict[sympy.Basic, z3.ArithRef] = {}
        #: What holds for the unknowns. The solver assumes it.
        self.axioms: list[z3.BoolRef] = []
        self.named = 0

    def copy(self) -> "Translator":
        """A translator that knows the same unknowns. New ones stay in the copy."""
        other = Translator(self.integers)
        other.unknowns, other.axioms = dict(self.unknowns), list(self.axioms)
        other.named = self.named
        return other

    def new_name(self, kind: str) -> str:
        """A name no symbol has. ``z3.FreshInt`` counts for the whole process, so its names depend on earlier questions."""
        self.named += 1
        return f"{kind}:{self.named}"

    def expression(self, expr: sympy.Basic) -> z3.ArithRef:
        """Translates an expression."""
        expr = sympy.sympify(expr)
        if isinstance(expr, sympy.Symbol):
            return self.name(expr)
        if isinstance(expr, sympy.logic.boolalg.BooleanAtom):
            return z3.IntVal(int(bool(expr)))
        if isinstance(expr, (sympy.Rational, sympy.Float)):
            return self.number(expr)
        if isinstance(expr, (sympy.Pow, symbolic.ipow)):
            return self.power(expr)
        if isinstance(expr, sympy.log):
            return self.logarithm(expr)
        if isinstance(expr, symbolic.int_sqrt):
            return self.integer_root(expr)
        return self.function(expr)

    def name(self, name: sympy.Symbol) -> z3.ArithRef:
        """Translates a symbol. Every undefined symbol is a different unknown."""
        if isinstance(name, symbolic.UndefinedSymbol):
            return z3.Real(self.new_name("undefined"))
        return z3.Int(name.name) if name.name in self.integers else z3.Real(name.name)

    def number(self, number: sympy.Number) -> z3.ArithRef:
        if number.is_Integer:
            return z3.IntVal(int(number))
        exact = sympy.Rational(number)
        return z3.RealVal(f"{exact.p}/{exact.q}")

    def function(self, expr: sympy.Basic) -> z3.ArithRef:
        """Translates a function whose arguments have a translation."""
        operation = REAL_OPERATIONS.get(expr.func)
        if operation is not None:
            return operation([self.expression(arg) for arg in expr.args])
        operation = INTEGER_OPERATIONS.get(expr.func)
        if operation is not None:
            terms = [self.expression(arg) for arg in expr.args]
            if all(term.is_int() for term in terms):
                return operation(terms)
        return self.unknown(expr, is_integer=bool(expr.is_integer))

    def power(self, expr: sympy.Expr) -> z3.ArithRef:
        """Translates a power. A small constant exponent becomes a product."""
        base, exponent = expr.args
        if not exponent.is_Integer or abs(int(exponent)) > MAX_EXPANDED_EXPONENT:
            return self.symbolic_power(expr)
        if exponent.is_zero:
            return z3.IntVal(1)
        power = product([self.expression(base)] * abs(int(exponent)))
        return power if exponent.is_positive else z3.RealVal(1) / as_real(power)

    def symbolic_power(self, expr: sympy.Expr) -> z3.ArithRef:
        """Translates a power to an unknown with the sign of its base."""
        base, exponent = (self.expression(arg) for arg in expr.args)
        integral = base.is_int() and exponent.is_int()
        is_new = expr not in self.unknowns
        power = self.unknown(expr, is_integer=integral and isinstance(expr, symbolic.ipow))
        if is_new:
            self.axioms.append(z3.Implies(base > 0, power > 0))
            if integral:
                self.axioms.append(z3.Implies(z3.And(base > 0, exponent >= 0), power >= 1))
        return power

    def unknown(self, expr: sympy.Basic, is_integer: bool) -> z3.ArithRef:
        """The unknown that stands for ``expr``. A new one gets the sign that SymPy knows."""
        if expr not in self.unknowns:
            name = self.new_name("unknown")
            unknown = z3.Int(name) if is_integer else z3.Real(name)
            self.unknowns[expr] = unknown
            if expr.is_positive:
                self.axioms.append(unknown > 0)
            elif expr.is_nonnegative:
                self.axioms.append(unknown >= 0)
        return self.unknowns[expr]

    def logarithm(self, expr: sympy.Expr) -> z3.ArithRef:
        """Translates a logarithm to an unknown with the right sign."""
        argument = self.expression(expr.args[0])
        is_new = expr not in self.unknowns
        logarithm = self.unknown(expr, is_integer=False)
        if is_new:
            self.axioms.append(z3.Implies(argument >= 1, logarithm >= 0))
            self.axioms.append(z3.Implies(argument > 1, logarithm > 0))
        return logarithm

    def integer_root(self, expr: sympy.Expr) -> z3.ArithRef:
        """Translates an integer square root to an unknown with the right sign. The root of a negative number is -1."""
        argument = self.expression(expr.args[0])
        is_new = expr not in self.unknowns
        root = self.unknown(expr, is_integer=True)
        if is_new:
            self.axioms.append(root >= -1)
            self.axioms.append(z3.Implies(argument >= 0, root >= 0))
        return root

    def relation(self, relation: Relation) -> z3.BoolRef:
        """Translates a relation."""
        lhs, rhs = same_sort(
            [self.expression(sympy.sympify(relation.lhs)), self.expression(sympy.sympify(relation.rhs))]
        )
        if relation.kind is RelationKind.LT:
            return lhs < rhs
        if relation.kind is RelationKind.LE:
            return lhs <= rhs
        if relation.kind is RelationKind.EQ:
            return lhs == rhs
        if relation.kind is RelationKind.NE:
            return lhs != rhs
        return divides(lhs, rhs)

    def assumption(self, relation: Relation) -> z3.BoolRef:
        """Translates a relation that holds. Names the quotient of a divisibility, which helps Z3."""
        translated = self.relation(relation)
        if relation.kind is not RelationKind.DIVIDES:
            return translated
        divisor, multiple = same_sort([self.expression(relation.lhs), self.expression(relation.rhs)])
        quotient = z3.Int(self.new_name("quotient"))
        return z3.And(translated, multiple == divisor * (quotient if divisor.is_int() else z3.ToReal(quotient)))


def divides(divisor: z3.ArithRef, multiple: z3.ArithRef) -> z3.BoolRef:
    """States that ``multiple`` is ``divisor`` times an integer."""
    is_multiple = multiple % divisor == 0 if divisor.is_int() else z3.IsInt(multiple / divisor)
    return z3.If(divisor == 0, multiple == 0, is_multiple)


def limited_solver(limit: int, context: z3.Context) -> z3.Solver:
    """A solver in ``context`` that may spend ``limit`` units on a question."""
    solver = z3.Solver(ctx=context)
    solver.set("rlimit", limit)
    return solver


def contradictory(terms: list[z3.BoolRef]) -> bool:
    """Whether Z3 proves that ``terms`` contradict each other.

    The work for a question in the shared context depends on the questions before it. A hard question therefore moves
    to a context of its own, where the work is always the same. A new context for every question would cost more than
    most questions do.
    """
    solver = limited_solver(SHARED_LIMIT, z3.main_ctx())
    solver.add(*terms)
    answer = solver.check()
    if answer == z3.unknown:
        context = z3.Context()
        solver = limited_solver(RESOURCE_LIMIT, context)
        solver.add(*(term.translate(context) for term in terms))
        answer = solver.check()
    return answer == z3.unsat


class RelationSolver:
    """Decides questions under a fixed set of relations.

    Every question gets a new Z3 solver, because Z3 proves less in its incremental mode.
    """

    def __init__(self, relations: tuple[Relation, ...], integers: frozenset[str]) -> None:
        self.relations = relations
        with Z3_LOCK:
            self.translator = Translator(integers)
            self.assumed = [self.translator.assumption(relation) for relation in relations]
            self.is_consistent = not self.excludes(z3.BoolVal(True), self.translator)

    def excludes(self, condition: z3.BoolRef, translator: Translator) -> bool:
        """Whether Z3 proves that the relations and ``condition``, translated by ``translator``, contradict each other."""
        return contradictory([*self.assumed, *translator.axioms, condition])

    def proves(self, query: Relation) -> bool:
        """Whether the relations imply ``query``."""
        with Z3_LOCK:
            translator = self.translator.copy()
            return self.excludes(z3.Not(translator.relation(query)), translator)

    def refutes(self, query: Relation) -> bool:
        """Whether the relations exclude ``query``."""
        with Z3_LOCK:
            translator = self.translator.copy()
            return self.excludes(translator.relation(query), translator)

    def conflict(self) -> list[Relation]:
        """Relations that contradict each other. Empty if the relations are consistent."""
        with Z3_LOCK:
            context = z3.Context()
            solver = limited_solver(RESOURCE_LIMIT, context)
            solver.set("core.minimize", True)
            labels = [z3.Bool(f"relation:{index}", context) for index in range(len(self.relations))]
            solver.add(*(axiom.translate(context) for axiom in self.translator.axioms))
            for label, assumed in zip(labels, self.assumed):
                solver.add(z3.Implies(label, assumed.translate(context)))
            if solver.check(*labels) != z3.unsat:
                return list(self.relations)
            core = set(solver.unsat_core())
            return [relation for label, relation in zip(labels, self.relations) if label in core]
