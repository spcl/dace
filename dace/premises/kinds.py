# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The kinds of premise a program can state about its inputs.

A premise is an input contract: a :class:`PremiseKind`, called with arguments where the kind takes any, stated of one
symbol or data container in ``@dace.program(premises=...)`` or :meth:`SDFG.add_premise`. Each kind has a sentence for
a prompt, a check of one call's inputs, a Lean definition in ``Premises.lean`` next to this file that the check
mirrors, and the facts of :mod:`dace.symbolic_facts` it records. Facts about a symbol go to the SDFG's ``SymbolRepo``,
and the program checks them on every call. Facts about a container go to its ``PremiseRepo`` and are trusted.
"""

import dataclasses
import enum
import inspect
import pathlib
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import sympy

from dace import symbolic
from dace.symbolic_facts import DistinctGroup, FactKind, Predicate, Premise, Relation, RelationKind

if TYPE_CHECKING:
    from dace.sdfg import SDFG

#: The Lean definitions, ``Premise.<KindSpec.lean>``.
LEAN = pathlib.Path(__file__).with_name("Premises.lean")

#: The bound below which a ``SMALL`` symbol stays unless its premise sets another: every other size is at least this
#: large, so ``s << N`` is ``s < SMALL_BOUND <= N``.
SMALL_BOUND = 64

#: The default of an argument a kind cannot do without.
REQUIRED = inspect.Parameter.empty


class PremiseKind(enum.Enum):
    """What a premise states of its subject ``A`` (a container) or ``s`` (a symbol). A kind that takes arguments is
    called with them: ``PremiseKind.BOUNDED(low=0, high='N - 1')``. Bounds, widths and divisors are numbers, symbolic
    expressions or their text; an argument that names a container is its name."""

    #: ``1 <= s < below``. An axis of at most 64 iterations is too short to share out.
    SMALL = "small"
    #: The symbol, or every entry, is ``> 0``.
    POSITIVE = "positive"
    #: The symbol, or every entry, is ``>= 0``.
    NONNEGATIVE = "nonnegative"
    #: The symbol, or every entry, lies in ``[low, high]``; a side left out is open.
    BOUNDED = "bounded"
    #: ``s < bound``.
    LESS_THAN = "less_than"
    #: ``s << bound``.
    MUCH_LESS_THAN = "much_less_than"
    #: ``s == value``.
    EQUAL_TO = "equal_to"
    #: ``s != value``.
    NOT_EQUAL_TO = "not_equal_to"
    #: ``s % divisor == 0``.
    DIVISIBLE_BY = "divisible_by"
    #: ``A[x] <= A[y]`` for ``x <= y``.
    NONDECREASING = "nondecreasing"
    #: Every row along the last axis is nondecreasing.
    NONDECREASING_LAST_AXIS = "nondecreasing_last_axis"
    #: The entries, other than ``sentinel``, are pairwise distinct and lie in ``[low, high]`` where that is given.
    INJECTIVE = "injective"
    #: The entries of each column along the first axis are pairwise distinct.
    INJECTIVE_FIRST_AXIS = "injective_first_axis"
    #: The entries of each row along the last axis are pairwise distinct.
    INJECTIVE_LAST_AXIS = "injective_last_axis"
    #: Each of ``0, ..., n - 1`` once, ``n`` the extent.
    PERMUTATION = "permutation"
    #: The entries are pairwise distinct within each segment ``[segments[r], segments[r + 1])``.
    SEGMENT_INJECTIVE = "segment_injective"
    #: The entries at the positions of one value of ``color`` are pairwise distinct. The proofs only compare two colors
    #: for equality, so any integer is a color: the positions of a negative one are a class like any other, and no
    #: value means "no color".
    COLOR_INJECTIVE = "color_injective"
    #: No pair ``(A[x], second[x])`` occurs twice.
    UNIQUE_PAIRS = "unique_pairs"
    #: ``A[x] + width <= A[y]`` for ``x < y``; ``element`` is the name ``width`` gives the segment index ``x``.
    DISJOINT_SEGMENTS = "disjoint_segments"
    #: ``A`` cut at ``levels`` is a valid level schedule of the CSR pattern (``indptr``, ``indices``).
    LEVEL_SCHEDULE = "level_schedule"
    #: ``A`` is a neighbour table ``(degree, *entities)`` in which ``e`` lists ``f`` as often as ``f`` lists ``e``;
    #: ``block`` names the block table of a blocked entity set.
    SYMMETRIC_ADJACENCY = "symmetric_adjacency"
    #: ``A[..., p, q] == A[..., q, p]``.
    SYMMETRIC_LAST_TWO_AXES = "symmetric_last_two_axes"
    #: ``A`` scattered through ``plus``, and conjugated through ``minus``, fills a conjugate-symmetric ``grid``.
    HERMITIAN = "hermitian"
    #: Along the last axis, every entry after a zero is zero.
    ZERO_TAIL = "zero_tail"

    @property
    def spec(self) -> "KindSpec":
        return SPECS[self]

    def __call__(self, *values: object, **named: object) -> "PremiseUse":
        """This kind with arguments, the kind's defaults for those left out.

        :raise TypeError: If the arguments do not fit the kind.
        :raise ValueError: If their values do not.
        """
        position = inspect.Parameter.POSITIONAL_OR_KEYWORD
        params = [inspect.Parameter(name, position, default=default) for name, default in self.spec.params.items()]
        try:
            bound = inspect.Signature(params).bind(*values, **named)
        except TypeError as error:
            raise TypeError(f"PremiseKind.{self.name}: {error}") from None
        bound.apply_defaults()
        if self.spec.problem is not None and (problem := self.spec.problem(bound.arguments)) is not None:
            raise ValueError(f"PremiseKind.{self.name} {problem}")
        return PremiseUse(self, dict(bound.arguments))


Args = Mapping[str, Any]


@dataclasses.dataclass(frozen=True)
class PremiseUse:
    """A premise kind with its arguments."""

    kind: PremiseKind
    args: Args

    def prompt(self, subject: str) -> str:
        """The sentence that states this premise of ``subject``."""
        text = self.kind.spec.prompt
        return (text if isinstance(text, str) else text(self.args)).format(subject, **self.args)

    def holds(self, subject: str, inputs: Mapping[str, object]) -> bool:
        """Whether one call's ``inputs`` (host values by name) satisfy this premise of ``subject``."""
        return bool(self.kind.spec.holds(subject, self.args, inputs))


@dataclasses.dataclass(frozen=True)
class KindSpec:
    """What defines a premise kind."""

    #: The name of its definition in ``Premises.lean``.
    lean: str
    #: ``str.format`` template of the subject ``{0}`` and the arguments, or what gives it for the arguments.
    prompt: str | Callable[[Args], str]
    #: ``holds(subject, args, inputs)``.
    holds: Callable[[str, Args, Mapping[str, object]], object]
    #: Argument names and their defaults.
    params: Args = dataclasses.field(default_factory=dict)
    #: ``problem(args)``: what is wrong with the arguments, or ``None``.
    problem: Callable[[Args], str | None] | None = None
    #: ``symbol(sdfg, name, args)``: record the facts about a symbol; ``None`` for a kind no symbol has.
    symbol: Callable[["SDFG", str, Args], None] | None = None
    #: ``container(sdfg, name, args)``: the facts by the container they are about; ``None`` for a kind no container has.
    container: Callable[["SDFG", str, Args], list[tuple[str, Premise]]] | None = None
    #: ``shape(subject, inputs, rng, violate)``: rewrite generated ``inputs`` so they satisfy, or break, the premise.
    shape: Callable[[str, dict[str, object], np.random.Generator, bool], None] | None = None


class PremiseViolation(ValueError):
    """An input breaks a declared premise."""


#: ``premises=`` of ``@dace.program``: the premises of each symbol and data container, by name.
PremisesSpec = Mapping[str, Sequence[PremiseKind | PremiseUse]]


def as_use(subject: str, premise: PremiseKind | PremiseUse) -> PremiseUse:
    """``premise`` with its arguments.

    :raise TypeError: If it is no premise kind, or lacks a required argument.
    """
    if isinstance(premise, PremiseKind):
        return premise()
    if not isinstance(premise, PremiseUse):
        raise TypeError(
            f"the premise {premise!r} of {subject!r} is a {type(premise).__name__}: state a member of "
            "dace.PremiseKind, such as PremiseKind.INJECTIVE or PremiseKind.BOUNDED(low=0, high='N - 1')"
        )
    return premise


def stated(premises: PremisesSpec) -> list[tuple[str, PremiseUse]]:
    """Every premise of ``premises`` with its subject, in order.

    :raise TypeError: If the premises of a subject are no list of premise kinds.
    """
    for subject, entries in premises.items():
        if not isinstance(entries, (list, tuple)):
            raise TypeError(f"the premises of {subject!r} must be a list of dace.PremiseKind members, got {entries!r}")
    return [(subject, as_use(subject, entry)) for subject, entries in premises.items() for entry in entries]


def check(premises: PremisesSpec, inputs: Mapping[str, object]) -> None:
    """Raise unless one call's ``inputs`` (host values by name) satisfy every premise.

    :raise PremiseViolation: Naming the first premise ``inputs`` break.
    """
    for subject, premise in stated(premises):
        if not premise.holds(subject, inputs):
            raise PremiseViolation(f"premise {premise.kind.name} of {subject} does not hold: {premise.prompt(subject)}")


# Values and expressions


def expression(value: object) -> sympy.Expr:
    return value if isinstance(value, sympy.Expr) else symbolic.pystr_to_symbolic(str(value))


def optional(value: object) -> sympy.Expr | None:
    return None if value is None else expression(value)


def number(value: object, inputs: Mapping[str, object]) -> int | float:
    """The expression ``value`` at one call's inputs."""
    expr = expression(value)
    expr = expr.subs({s: np.asarray(inputs[str(s)]).item() for s in expr.free_symbols})
    return int(expr) if expr.is_integer else float(expr)


def last_index(sdfg: "SDFG", name: str, axis: int = 0) -> sympy.Expr:
    return expression(sdfg.arrays[name].shape[axis] - 1)


ZERO = sympy.Integer(0)


def within(values: np.ndarray, args: Args, inputs: Mapping[str, object]) -> bool:
    """Whether every value lies in ``[low, high]``, a side that is ``None`` open."""
    low, high = args["low"], args["high"]
    return (low is None or bool((values >= number(low, inputs)).all())) and (
        high is None or bool((values <= number(high, inputs)).all())
    )


def distinct(values: np.ndarray) -> bool:
    return np.unique(values).size == values.size


# Facts about a symbol


def sign_of_symbol(predicate: Predicate) -> Callable[["SDFG", str, Args], None]:
    def record(sdfg: "SDFG", name: str, args: Args) -> None:
        held = sdfg.symbol_repo.predicates.get(name, frozenset())
        # A positive symbol is nonnegative
        if predicate is Predicate.NONNEGATIVE and Predicate.POSITIVE in held:
            return
        sdfg.set_symbol_predicates(name, held - {Predicate.NONNEGATIVE} | {predicate})

    return record


def small_symbol(sdfg: "SDFG", name: str, args: Args) -> None:
    sdfg.add_symbol_relation(Relation(RelationKind.LT, symbolic.symbol(name), expression(args["below"])))


def much_smaller_symbol(sdfg: "SDFG", name: str, args: Args) -> None:
    sdfg.add_symbol_relation(Relation(RelationKind.LT, symbolic.symbol(name), sympy.Integer(SMALL_BOUND)))
    sdfg.add_symbol_relation(Relation(RelationKind.LE, sympy.Integer(SMALL_BOUND), expression(args["bound"])))


def bounded_symbol(sdfg: "SDFG", name: str, args: Args) -> None:
    if args["low"] is not None:
        sdfg.add_symbol_relation(Relation(RelationKind.LE, expression(args["low"]), symbolic.symbol(name)))
    if args["high"] is not None:
        sdfg.add_symbol_relation(Relation(RelationKind.LE, symbolic.symbol(name), expression(args["high"])))


def related_symbol(kind: RelationKind, argument: str) -> Callable[["SDFG", str, Args], None]:
    """``s <kind> args[argument]``."""
    return lambda sdfg, name, args: sdfg.add_symbol_relation(
        Relation(kind, symbolic.symbol(name), expression(args[argument]))
    )


def divisible_symbol(sdfg: "SDFG", name: str, args: Args) -> None:
    sdfg.add_symbol_relation(Relation(RelationKind.DIVIDES, expression(args["divisor"]), symbolic.symbol(name)))


# Facts about a container


def grouped(group: DistinctGroup, partner: str | None = None) -> Callable[["SDFG", str, Args], list]:
    """``DISTINCT`` within ``group``, ``partner`` the argument that names the container it is grouped by."""

    def facts(sdfg: "SDFG", name: str, args: Args) -> list[tuple[str, Premise]]:
        # The one row (or column) of a one-dimensional container is all of it
        whole = group in (DistinctGroup.ROW, DistinctGroup.COLUMN) and len(sdfg.arrays[name].shape) == 1
        segments = None if partner is None else args[partner]
        return [
            (name, Premise(FactKind.DISTINCT, group=DistinctGroup.ALL if whole else group, segments=segments)),
        ]

    return facts


def level_schedule_facts(sdfg: "SDFG", name: str, args: Args) -> list[tuple[str, Premise]]:
    return [
        (name, Premise(FactKind.LEVEL_SCHEDULE, segments=args["levels"])),
        (args["indices"], Premise(FactKind.LEVEL_SCHEDULE, segments=args["indptr"])),
    ]


def rows_nondecreasing_facts(sdfg: "SDFG", name: str, args: Args) -> list[tuple[str, Premise]]:
    # The IR states the order of one-dimensional containers only
    return nondecreasing_facts(sdfg, name, args) if len(sdfg.arrays[name].shape) == 1 else []


def nondecreasing_facts(sdfg: "SDFG", name: str, args: Args) -> list[tuple[str, Premise]]:
    return [(name, Premise(FactKind.ORDER, ZERO, last_index(sdfg, name)))]


def disjoint_segments_facts(sdfg: "SDFG", name: str, args: Args) -> list[tuple[str, Premise]]:
    width = expression(args["width"])
    return [(name, symbolic.disjoint_segments(ZERO, last_index(sdfg, name), width, args["element"]))]


# Checks of one call's inputs; an argument that names a container is read from them


def values_of(subject: str, inputs: Mapping[str, object]) -> np.ndarray:
    return np.asarray(inputs[subject])


def injective_holds(subject: str, args: Args, inputs: Mapping[str, object]) -> bool:
    values = values_of(subject, inputs)
    if args["sentinel"] is not None:
        values = values[values != args["sentinel"]]
    return distinct(values) and within(values, args, inputs)


def permutation_holds(subject: str, args: Args, inputs: Mapping[str, object]) -> bool:
    values = values_of(subject, inputs)
    return np.array_equal(np.sort(values, axis=None), np.arange(values.size))


def nondecreasing_rows(subject: str, args: Args, inputs: Mapping[str, object]) -> bool:
    return bool((np.diff(values_of(subject, inputs), axis=-1) >= 0).all())


def distinct_rows(rows: np.ndarray) -> bool:
    """Whether the entries of every row along the last axis are pairwise distinct."""
    return bool((np.diff(np.sort(rows, axis=-1), axis=-1) != 0).all())


def segment(indices: np.ndarray, pointers: np.ndarray, r: int) -> np.ndarray:
    """``indices[pointers[r]:pointers[r + 1]]`` clamped to the array, empty when the pointers do not ascend (Lean's
    ``drop``/``take``)."""
    return indices[max(int(pointers[r]), 0) : max(int(pointers[r + 1]), 0)]


def segment_injective_holds(subject: str, args: Args, inputs: Mapping[str, object]) -> bool:
    indices, pointers = values_of(subject, inputs), values_of(args["segments"], inputs)
    return all(distinct(segment(indices, pointers, r)) for r in range(pointers.size - 1))


def pairs_distinct(partner: str) -> Callable[[str, Args, Mapping[str, object]], bool]:
    """Whether no pair of the subject's entry and that of the container the argument ``partner`` names repeats."""

    def holds(subject: str, args: Args, inputs: Mapping[str, object]) -> bool:
        pairs = np.stack([values_of(subject, inputs), values_of(args[partner], inputs)])
        return np.unique(pairs, axis=1).shape[1] == pairs.shape[1]

    return holds


def disjoint_segments_holds(subject: str, args: Args, inputs: Mapping[str, object]) -> bool:
    reached = None
    for x, start in enumerate(values_of(subject, inputs).tolist()):
        if reached is not None and start < reached:
            return False
        end = start + number(args["width"], {**inputs, args["element"]: x})
        reached = end if reached is None else max(reached, end)
    return True


def level_schedule_holds(subject: str, args: Args, inputs: Mapping[str, object]) -> bool:
    order, levels, indptr, indices = (
        values_of(name, inputs) for name in (subject, args["levels"], args["indptr"], args["indices"])
    )
    rows = indptr.size - 1
    if levels.size == 0 or levels[0] != 0 or levels[-1] != rows or (np.diff(levels) < 0).any():
        return False
    if order.size != rows or not np.array_equal(np.sort(order), np.arange(rows)):
        return False
    level = np.empty(rows, dtype=np.int64)
    level[order] = np.repeat(np.arange(levels.size - 1), np.diff(levels))
    columns = [segment(indices, indptr, r) for r in range(rows)]
    if any(((cols < 0) | (cols >= rows)).any() for cols in columns):
        return False
    return all((level[cols[cols != r]] < level[r]).all() for r, cols in enumerate(columns))


def symmetric_adjacency_holds(subject: str, args: Args, inputs: Mapping[str, object]) -> bool:
    table = values_of(subject, inputs)
    entities, named = table[0].size, table
    if args["block"] is not None:
        if ((table < 0) | (table >= table.shape[-1])).any():
            return False
        named = values_of(args["block"], inputs) * table.shape[-1] + table
    if ((named < 0) | (named >= entities)).any():
        return False
    pairs = np.stack([np.tile(np.arange(entities), table.shape[0]), named.reshape(-1)])
    return np.array_equal(pairs[:, np.lexsort(pairs)], pairs[::-1][:, np.lexsort(pairs[::-1])])


def hermitian_holds(subject: str, args: Args, inputs: Mapping[str, object]) -> bool:
    values, plus, minus = (values_of(name, inputs) for name in (subject, args["plus"], args["minus"]))
    grid = tuple(number(extent, inputs) for extent in args["grid"])
    if plus.size == 0 or plus.shape != minus.shape or min(plus.min(), minus.min()) < 0:
        return False
    if max(plus.max(), minus.max()) >= np.prod(grid):
        return False
    negated = tuple(-at % extent for at, extent in zip(np.unravel_index(plus, grid), grid))
    met = plus == minus
    return (
        np.array_equal(np.ravel_multi_index(negated, grid), minus)
        and distinct(np.concatenate([plus, minus[~met]]))
        and not np.any(np.imag(values[..., met]))
    )


def zero_tail_holds(subject: str, args: Args, inputs: Mapping[str, object]) -> bool:
    zero = values_of(subject, inputs) == 0
    return bool((zero[..., 1:] >= zero[..., :-1]).all())


def divisible_holds(subject: str, args: Args, inputs: Mapping[str, object]) -> bool:
    divisor = number(args["divisor"], inputs)
    return divisor != 0 and int(inputs[subject]) % divisor == 0


# Generated inputs that satisfy, or break, a premise


def nonnegative_shape(subject: str, inputs: dict[str, object], rng: np.random.Generator, violate: bool) -> None:
    magnitudes = np.abs(values_of(subject, inputs))
    inputs[subject] = -magnitudes - 1 if violate else magnitudes


def sort_rows(subject: str, inputs: dict[str, object], rng: np.random.Generator, violate: bool) -> None:
    inputs[subject] = np.sort(values_of(subject, inputs), axis=-1)[..., :: -1 if violate else 1]


def injective_shape(subject: str, inputs: dict[str, object], rng: np.random.Generator, violate: bool) -> None:
    values = values_of(subject, inputs).copy()
    if violate and values.size > 1:
        values.flat[1] = values.flat[0]  # one collision
    elif not violate:
        values.flat[:] = rng.permutation(max(values.size, int(values.max(initial=0)) + 1))[: values.size]
    inputs[subject] = values


def permutation_shape(subject: str, inputs: dict[str, object], rng: np.random.Generator, violate: bool) -> None:
    values = values_of(subject, inputs)
    inputs[subject] = np.zeros_like(values) if violate else rng.permutation(values.size).astype(values.dtype)


# Sentences and argument rules that depend on which arguments are given


def interval(args: Args) -> str:
    if args["low"] is None:
        return "is at most {high}"
    return "is at least {low}" if args["high"] is None else "lies in [{low}, {high}]"


def injective_prompt(args: Args) -> str:
    apart = "" if args["sentinel"] is None else " other than {sentinel}"
    return f"the entries of `{{0}}`{apart} are pairwise distinct" + (
        "" if args["low"] is None else " and lie in [{low}, {high}]"
    )


def adjacency_prompt(args: Args) -> str:
    named = "`{0}[k, e]`" if args["block"] is None else "(`{block}[k, e]`, `{0}[k, e]`)"
    return f"`{{0}}` is a symmetric neighbour table: slot `k` of entity `e` names {named}, and `e` lists `f` as often as `f` lists `e`"


def bounded_problem(args: Args) -> str | None:
    return "needs low, high or both" if args["low"] is None and args["high"] is None else None


def injective_problem(args: Args) -> str | None:
    return "needs both low and high, or neither" if (args["low"] is None) is not (args["high"] is None) else None


def grid_problem(args: Args) -> str | None:
    return None if isinstance(args["grid"], (list, tuple)) and args["grid"] else "needs the grid's extents as a tuple"


SPECS: dict[PremiseKind, KindSpec] = {
    PremiseKind.SMALL: KindSpec(
        "Small",
        "`{0}` is small: 1 <= {0} < {below}, far below every problem size",
        lambda subject, args, inputs: 1 <= int(inputs[subject]) < number(args["below"], inputs),
        params={"below": SMALL_BOUND},
        symbol=small_symbol,
    ),
    PremiseKind.POSITIVE: KindSpec(
        "Positive",
        "`{0}` is positive (every entry > 0)",
        lambda subject, args, inputs: (values_of(subject, inputs) > 0).all(),
        symbol=sign_of_symbol(Predicate.POSITIVE),
        container=lambda sdfg, name, args: [(name, Premise(FactKind.BOUND, ZERO, strict=True))],
    ),
    PremiseKind.NONNEGATIVE: KindSpec(
        "Nonnegative",
        "`{0}` is non-negative (every entry >= 0)",
        lambda subject, args, inputs: (values_of(subject, inputs) >= 0).all(),
        symbol=sign_of_symbol(Predicate.NONNEGATIVE),
        container=lambda sdfg, name, args: [(name, Premise(FactKind.BOUND, ZERO))],
        shape=nonnegative_shape,
    ),
    PremiseKind.BOUNDED: KindSpec(
        "Bounded",
        lambda args: "`{0}` (every entry) " + interval(args),
        lambda subject, args, inputs: within(values_of(subject, inputs), args, inputs),
        params={"low": None, "high": None},
        problem=bounded_problem,
        symbol=bounded_symbol,
        container=lambda sdfg, name, args: [
            (name, Premise(FactKind.BOUND, optional(args["low"]), optional(args["high"])))
        ],
    ),
    PremiseKind.LESS_THAN: KindSpec(
        "LessThan",
        "`{0}` < {bound}",
        lambda subject, args, inputs: int(inputs[subject]) < number(args["bound"], inputs),
        params={"bound": REQUIRED},
        symbol=related_symbol(RelationKind.LT, "bound"),
    ),
    PremiseKind.MUCH_LESS_THAN: KindSpec(
        "MuchLess",
        "`{0}` is much smaller than {bound}",
        lambda subject, args, inputs: int(inputs[subject]) < SMALL_BOUND <= number(args["bound"], inputs),
        params={"bound": REQUIRED},
        symbol=much_smaller_symbol,
    ),
    PremiseKind.EQUAL_TO: KindSpec(
        "EqualTo",
        "`{0}` == {value}",
        lambda subject, args, inputs: int(inputs[subject]) == number(args["value"], inputs),
        params={"value": REQUIRED},
        symbol=related_symbol(RelationKind.EQ, "value"),
    ),
    PremiseKind.NOT_EQUAL_TO: KindSpec(
        "NotEqualTo",
        "`{0}` != {value}",
        lambda subject, args, inputs: int(inputs[subject]) != number(args["value"], inputs),
        params={"value": REQUIRED},
        symbol=related_symbol(RelationKind.NE, "value"),
    ),
    PremiseKind.DIVISIBLE_BY: KindSpec(
        "DivisibleBy",
        "`{0}` is divisible by {divisor}",
        divisible_holds,
        params={"divisor": REQUIRED},
        symbol=divisible_symbol,
    ),
    PremiseKind.NONDECREASING: KindSpec(
        "Nondecreasing",
        "`{0}` is nondecreasing",
        lambda subject, args, inputs: (
            values_of(subject, inputs).ndim <= 1 and nondecreasing_rows(subject, args, inputs)
        ),
        container=nondecreasing_facts,
        shape=sort_rows,
    ),
    PremiseKind.NONDECREASING_LAST_AXIS: KindSpec(
        "NondecreasingRows",
        "every row of `{0}` is nondecreasing along its last axis",
        nondecreasing_rows,
        container=rows_nondecreasing_facts,
        shape=sort_rows,
    ),
    PremiseKind.INJECTIVE: KindSpec(
        "Injective",
        injective_prompt,
        injective_holds,
        params={"low": None, "high": None, "sentinel": None},
        problem=injective_problem,
        container=lambda sdfg, name, args: [
            (name, Premise(FactKind.DISTINCT, optional(args["low"]), optional(args["high"]), args["sentinel"]))
        ],
        shape=injective_shape,
    ),
    PremiseKind.INJECTIVE_FIRST_AXIS: KindSpec(
        "InjectiveColumns",
        "the entries of each column of `{0}` along its first axis are pairwise distinct",
        lambda subject, args, inputs: distinct_rows(np.moveaxis(values_of(subject, inputs), 0, -1)),
        container=grouped(DistinctGroup.COLUMN),
    ),
    PremiseKind.INJECTIVE_LAST_AXIS: KindSpec(
        "InjectiveRows",
        "the entries of each row of `{0}` along its last axis are pairwise distinct",
        lambda subject, args, inputs: distinct_rows(values_of(subject, inputs)),
        container=grouped(DistinctGroup.ROW),
    ),
    PremiseKind.PERMUTATION: KindSpec(
        "Permutation",
        "`{0}` is a permutation: it holds each of 0, ..., n - 1 once, n its extent",
        permutation_holds,
        container=lambda sdfg, name, args: [(name, symbolic.permutation(ZERO, last_index(sdfg, name)))],
        shape=permutation_shape,
    ),
    PremiseKind.SEGMENT_INJECTIVE: KindSpec(
        "SegmentInjective",
        "the entries of `{0}` are pairwise distinct within each segment [{segments}[r], {segments}[r + 1])",
        segment_injective_holds,
        params={"segments": REQUIRED},
        container=grouped(DistinctGroup.SEGMENT, "segments"),
    ),
    PremiseKind.COLOR_INJECTIVE: KindSpec(
        "UniquePairs",
        "`{color}` is a coloring: no two positions of one color hold the same `{0}` value",
        pairs_distinct("color"),
        params={"color": REQUIRED},
        container=grouped(DistinctGroup.COLOR, "color"),
    ),
    PremiseKind.UNIQUE_PAIRS: KindSpec(
        "UniquePairs",
        "no pair (`{0}[x]`, `{second}[x]`) occurs twice",
        pairs_distinct("second"),
        params={"second": REQUIRED},
        container=grouped(DistinctGroup.COLOR, "second"),
    ),
    PremiseKind.DISJOINT_SEGMENTS: KindSpec(
        "DisjointSegments",
        "the segments [{0}[x], {0}[x] + {width}) ascend without overlap",
        disjoint_segments_holds,
        params={"width": REQUIRED, "element": None},
        container=disjoint_segments_facts,
    ),
    PremiseKind.LEVEL_SCHEDULE: KindSpec(
        "LevelSchedule",
        "`{0}` cut at `{levels}` is a level schedule of the CSR pattern (`{indptr}`, `{indices}`): each row appears "
        "once, and every off-diagonal nonzero of a row lies in a column whose row sits in an earlier level",
        level_schedule_holds,
        params={"levels": REQUIRED, "indptr": REQUIRED, "indices": REQUIRED},
        container=level_schedule_facts,
    ),
    PremiseKind.SYMMETRIC_ADJACENCY: KindSpec(
        "SymmetricAdjacency",
        adjacency_prompt,
        symmetric_adjacency_holds,
        params={"block": None},
        container=lambda sdfg, name, args: [(name, Premise(FactKind.SYMMETRIC_ADJACENCY, segments=args["block"]))],
    ),
    PremiseKind.SYMMETRIC_LAST_TWO_AXES: KindSpec(
        "SymmetricMatrix",
        "`{0}` is symmetric in its last two axes: {0}[..., p, q] == {0}[..., q, p]",
        lambda subject, args, inputs: (
            values_of(subject, inputs).ndim >= 2
            and np.array_equal(values_of(subject, inputs), np.swapaxes(values_of(subject, inputs), -1, -2))
        ),
        container=lambda sdfg, name, args: [(name, Premise(FactKind.SYMMETRIC_LAST_TWO_AXES))],
    ),
    PremiseKind.HERMITIAN: KindSpec(
        "Hermitian",
        "`{0}` holds half of a real field's Fourier coefficients on the C-order grid {grid}: `{minus}[x]` is the grid "
        "point of -G for the G at `{plus}[x]`, the two index arrays meet only where G = -G, and `{0}` is real there",
        hermitian_holds,
        params={"plus": REQUIRED, "minus": REQUIRED, "grid": REQUIRED},
        problem=grid_problem,
        container=lambda sdfg, name, args: [
            (
                name,
                Premise(
                    FactKind.HERMITIAN,
                    partners=(args["plus"], args["minus"]),
                    grid=tuple(expression(extent) for extent in args["grid"]),
                ),
            )
        ],
    ),
    PremiseKind.ZERO_TAIL: KindSpec(
        "ZeroTail",
        "along the last axis of `{0}` every entry after a zero is zero",
        zero_tail_holds,
        container=lambda sdfg, name, args: [(name, Premise(FactKind.ZERO_TAIL, ZERO, last_index(sdfg, name, -1)))],
    ),
}
