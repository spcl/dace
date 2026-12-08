# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The premise kinds DaCe defines and proves with. Each one's Lean definition is in ``Premises.lean`` next to this
file, its ``holds`` mirrors that definition on host values, and its ``assume`` records the facts of
:mod:`dace.symbolic_facts` canonicalization reads."""

import enum
import pathlib
import re
from collections.abc import Mapping

import numpy as np
import sympy

from dace import symbolic
from dace.premises.spec import LeanRef, PremiseSpec, PremiseUse, Subject, register
from dace.sdfg import SDFG

LEAN = pathlib.Path(__file__).with_name("Premises.lean")

#: The bound below which a ``small`` symbol stays unless the use sets its own: every normal-size symbol is at least
#: this large, so ``s << N`` is ``s < SMALL_BOUND <= N``.
SMALL_BOUND = 64


class Builtin(str, enum.Enum):
    """The names of the kinds DaCe registers."""

    SMALL = "small"
    POSITIVE = "positive"
    NONNEGATIVE = "nonnegative"
    NONDECREASING = "nondecreasing"
    INJECTIVE = "injective"
    PERMUTATION = "permutation"
    BOUNDED = "bounded"
    SEGMENT_INJECTIVE = "segment_injective"
    CSR = "csr"
    RELATION = "relation"


def lean(name: str) -> LeanRef:
    return LeanRef(f"Premise.{name}", LEAN)


def array(premise: PremiseUse, inputs: Mapping[str, object], role: int = 0) -> np.ndarray:
    return np.asarray(inputs[premise.subjects[role]])


def scalar(premise: PremiseUse, inputs: Mapping[str, object]) -> int:
    return int(inputs[premise.subjects[0]])


def extent_minus_one(sdfg: SDFG, name: str) -> sympy.Expr:
    """``N - 1`` for the one-dimensional container ``name`` of extent ``N``."""
    return symbolic.pystr_to_symbolic(sdfg.arrays[name].shape[0] - 1)


def is_array(sdfg: SDFG, name: str) -> bool:
    return name in sdfg.arrays


# small


def small_holds(premise: PremiseUse, inputs: Mapping[str, object]) -> bool:
    return 1 <= scalar(premise, inputs) < int(premise.args["bound"])


def small_assume(premise: PremiseUse, sdfg: SDFG) -> None:
    name = premise.subjects[0]
    sdfg.set_symbol_scale(name, symbolic.Scale.SMALL)
    bound = sympy.Integer(int(premise.args["bound"]))
    sdfg.add_symbol_relation(symbolic.Relation(symbolic.RelationKind.LT, symbolic.symbol(name), bound))


register(
    PremiseSpec(
        Builtin.SMALL.value,
        Subject.SYMBOL,
        lean("Small"),
        "`{0}` is small: 1 <= {0} < {bound}, far below every problem size",
        small_holds,
        params={"bound": SMALL_BOUND},
        assume=small_assume,
    )
)

# positive, nonnegative: of a symbol or of every entry of an array


def sign_assume(kind: symbolic.RelationKind, data: symbolic.DataFactKind):

    def assume(premise: PremiseUse, sdfg: SDFG) -> None:
        name = premise.subjects[0]
        if is_array(sdfg, name):
            sdfg.add_data_assumption(name, symbolic.DataFact(data))
        else:
            sdfg.add_symbol_relation(symbolic.Relation(kind, sympy.Integer(0), symbolic.symbol(name)))

    return assume


register(
    PremiseSpec(
        Builtin.POSITIVE.value,
        Subject.VALUE,
        lean("Positive"),
        "`{0}` is positive (every entry > 0)",
        lambda premise, inputs: bool((array(premise, inputs) > 0).all()),
        assume=sign_assume(symbolic.RelationKind.LT, symbolic.DataFactKind.POSITIVE),
    )
)
register(
    PremiseSpec(
        Builtin.NONNEGATIVE.value,
        Subject.VALUE,
        lean("Nonnegative"),
        "`{0}` is non-negative (every entry >= 0)",
        lambda premise, inputs: bool((array(premise, inputs) >= 0).all()),
        shape=lambda premise, inputs, rng, violate: inputs.__setitem__(
            premise.subjects[0], -np.abs(array(premise, inputs)) - 1 if violate else np.abs(array(premise, inputs))
        ),
        assume=sign_assume(symbolic.RelationKind.LE, symbolic.DataFactKind.NONNEGATIVE),
    )
)

# nondecreasing: along the last axis


def nondecreasing_assume(premise: PremiseUse, sdfg: SDFG) -> None:
    name = premise.subjects[0]
    # DaCe states the order of one-dimensional containers only; of a higher rank the premise is stated and checked
    if len(sdfg.arrays[name].shape) == 1:
        fact = symbolic.DataFact(symbolic.DataFactKind.NONDECREASING, sympy.Integer(0), extent_minus_one(sdfg, name))
        sdfg.add_data_assumption(name, fact)


register(
    PremiseSpec(
        Builtin.NONDECREASING.value,
        Subject.ARRAY,
        lean("Nondecreasing"),
        "`{0}` is nondecreasing along its last axis",
        lambda premise, inputs: bool((np.diff(array(premise, inputs), axis=-1) >= 0).all()),
        shape=lambda premise, inputs, rng, violate: inputs.__setitem__(
            premise.subjects[0], np.sort(array(premise, inputs), axis=-1)[..., :: -1 if violate else 1]
        ),
        assume=nondecreasing_assume,
    )
)

# injective, permutation


def injective_shape(premise: PremiseUse, inputs: dict[str, object], rng: np.random.Generator, violate: bool) -> None:
    values = array(premise, inputs).copy()
    if violate and values.size > 1:
        values.flat[1] = values.flat[0]  # one collision
    elif not violate:
        values.flat[:] = rng.permutation(max(values.size, int(values.max(initial=0)) + 1))[: values.size]
    inputs[premise.subjects[0]] = values


register(
    PremiseSpec(
        Builtin.INJECTIVE.value,
        Subject.ARRAY,
        lean("Injective"),
        "the entries of `{0}` are pairwise distinct",
        lambda premise, inputs: np.unique(array(premise, inputs)).size == array(premise, inputs).size,
        shape=injective_shape,
        assume=lambda premise, sdfg: sdfg.add_data_assumption(
            premise.subjects[0], symbolic.DataFact(symbolic.DataFactKind.INJECTIVE)
        ),
    )
)
register(
    PremiseSpec(
        Builtin.PERMUTATION.value,
        Subject.ARRAY,
        lean("Permutation"),
        "`{0}` is a permutation: it holds each of 0, ..., n - 1 once, n its extent",
        lambda premise, inputs: np.array_equal(np.sort(array(premise, inputs)), np.arange(array(premise, inputs).size)),
        shape=lambda premise, inputs, rng, violate: inputs.__setitem__(
            premise.subjects[0],
            np.zeros(array(premise, inputs).size, array(premise, inputs).dtype)
            if violate
            else rng.permutation(array(premise, inputs).size).astype(array(premise, inputs).dtype),
        ),
        assume=lambda premise, sdfg: sdfg.add_data_assumption(
            premise.subjects[0], symbolic.permutation(sympy.Integer(0), extent_minus_one(sdfg, premise.subjects[0]))
        ),
    )
)

# bounded


def bounded_assume(premise: PremiseUse, sdfg: SDFG) -> None:
    lo, hi = (symbolic.pystr_to_symbolic(str(premise.args[side])) for side in ("lo", "hi"))
    sdfg.add_data_assumption(premise.subjects[0], symbolic.DataFact(symbolic.DataFactKind.BOUNDED, lo, hi))


def bounded_holds(premise: PremiseUse, inputs: Mapping[str, object]) -> bool:
    values = array(premise, inputs)
    scope = {name: value for name, value in inputs.items() if np.ndim(value) == 0}
    lo, hi = (int(sympy.sympify(str(premise.args[side])).subs(scope)) for side in ("lo", "hi"))
    return bool(((values >= lo) & (values <= hi)).all())


register(
    PremiseSpec(
        Builtin.BOUNDED.value,
        Subject.ARRAY,
        lean("Bounded"),
        "every entry of `{0}` lies in [{lo}, {hi}]",
        bounded_holds,
        params={"lo": None, "hi": None},
        assume=bounded_assume,
    )
)

# segment_injective, csr


def segment_injective_holds(premise: PremiseUse, inputs: Mapping[str, object]) -> bool:
    indices, segments = array(premise, inputs, 0), array(premise, inputs, 1)
    # A segment is ``indices[lo:hi]`` clamped to the array, empty when ``hi <= lo`` (Lean's ``drop``/``take``)
    pieces = (indices[max(lo, 0) : max(hi, 0)] for lo, hi in zip(segments[:-1].tolist(), segments[1:].tolist()))
    return all(np.unique(piece).size == piece.size for piece in pieces)


register(
    PremiseSpec(
        Builtin.SEGMENT_INJECTIVE.value,
        Subject.ARRAYS,
        lean("SegmentInjective"),
        "the entries of `{0}` are pairwise distinct within each segment [{1}[r], {1}[r + 1])",
        segment_injective_holds,
        roles=("indices", "segments"),
        assume=lambda premise, sdfg: sdfg.add_data_assumption(
            premise.subjects[0],
            symbolic.DataFact(symbolic.DataFactKind.SEGMENT_INJECTIVE, segments=premise.subjects[1]),
        ),
    )
)


def csr_holds(premise: PremiseUse, inputs: Mapping[str, object]) -> bool:
    indptr = array(premise, inputs, 0)
    if indptr.size == 0 or indptr[0] != 0 or (np.diff(indptr) < 0).any():
        return False
    swapped = PremiseUse(premise.spec, premise.subjects[1::-1])
    return segment_injective_holds(swapped, inputs)


def csr_assume(premise: PremiseUse, sdfg: SDFG) -> None:
    indptr, indices = premise.subjects
    zero = sympy.Integer(0)
    sdfg.add_data_assumption(
        indptr, symbolic.DataFact(symbolic.DataFactKind.NONDECREASING, zero, extent_minus_one(sdfg, indptr))
    )
    sdfg.add_data_assumption(indices, symbolic.DataFact(symbolic.DataFactKind.SEGMENT_INJECTIVE, segments=indptr))


register(
    PremiseSpec(
        Builtin.CSR.value,
        Subject.ARRAYS,
        lean("Csr"),
        "`{0}` and `{1}` are a CSR matrix's row pointers and column indices: `{0}` starts at 0 and is nondecreasing, "
        "and the column indices within each row are distinct",
        csr_holds,
        roles=("indptr", "indices"),
        assume=csr_assume,
    )
)

# relation: one comparison or divisibility between symbol expressions

COMPARISON = re.compile(r"^(.*?)(<=|>=|==|!=|<<|<|>)(.*)$")
DIVISIBILITY = re.compile(r"^\s*(.+?)\s*%\s*(.+?)\s*==\s*0\s*$")


def relation_of(text: str) -> symbolic.Relation:
    """The :class:`~dace.symbolic_facts.Relation` that ``text`` states: ``a < b``, ``a <= b``, ``a == b``, ``a != b``
    (``>``/``>=`` flipped), ``a << b``, or ``a % b == 0``.

    :raise ValueError: If ``text`` is none of these.
    """
    kinds = symbolic.RelationKind
    if (match := DIVISIBILITY.match(text)) is not None:
        value, divisor = (symbolic.pystr_to_symbolic(side) for side in match.groups())
        return symbolic.Relation(kinds.DIVIDES, divisor, value)
    if (match := COMPARISON.match(text)) is None:
        raise ValueError(f"relation {text!r}: expected a < b, a <= b, a == b, a != b, a << b or a % b == 0")
    left, op, right = match.groups()
    lhs, rhs = symbolic.pystr_to_symbolic(left.strip()), symbolic.pystr_to_symbolic(right.strip())
    if op in (">", ">="):
        lhs, rhs, op = rhs, lhs, op.replace(">", "<")
    kind = {"<": kinds.LT, "<=": kinds.LE, "==": kinds.EQ, "!=": kinds.NE, "<<": kinds.MUCH_LT}[op]
    return symbolic.Relation(kind, lhs, rhs)


def relation_holds(premise: PremiseUse, inputs: Mapping[str, object]) -> bool:
    relation = relation_of(str(premise.args["expr"]))
    scope = {str(s): int(inputs[str(s)]) for s in (relation.lhs.free_symbols | relation.rhs.free_symbols)}
    lhs, rhs = (int(side.subs(scope)) for side in (relation.lhs, relation.rhs))
    kinds = symbolic.RelationKind
    if relation.kind is kinds.DIVIDES:
        return lhs != 0 and rhs % lhs == 0
    if relation.kind is kinds.MUCH_LT:
        return lhs < SMALL_BOUND <= rhs
    return {kinds.LT: lhs < rhs, kinds.LE: lhs <= rhs, kinds.EQ: lhs == rhs, kinds.NE: lhs != rhs}[relation.kind]


register(
    PremiseSpec(
        Builtin.RELATION.value,
        Subject.SYMBOLS,
        lean("Relation"),
        "{expr}",
        relation_holds,
        params={"expr": None},
        assume=lambda premise, sdfg: sdfg.add_symbol_relation(relation_of(str(premise.args["expr"]))),
    )
)
