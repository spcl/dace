# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Is a loop-carried symbol a GF(2)-affine recurrence whose linear part does not read the loop's data?

A CRC chains its word through every byte::

    for b in range(N):
        cur = data[b]
        for bit in range(8):
            if (c ^ cur) & 1:
                c = (c >> 1) ^ poly
            else:
                c >>= 1
            cur >>= 1

The state is a full machine word, so :mod:`~dace.transformation.passes.analysis.finite_state` cannot enumerate it.
It composes cheaply anyway when the step is affine over GF(2)::

    f(s, d) = A s (+) c(d)            (+) is XOR, A s the GF(2) matrix-vector product

with ``A`` independent of the data ``d``. A block of ``l`` iterations is then ``x -> A^l x (+) c_block``: ``A^l``
follows from ``A`` by repeated squaring, and ``c_block`` is the block run from the zero state. CRC and LFSR
feedback networks are this shape: the network is fixed and only the injected word varies.

WHAT IS PROVEN. The step region runs symbolically
(:mod:`~dace.transformation.passes.analysis.smt_region`) with C semantics on the state's own type, its
per-iteration reads as free variables ``d`` and its loop-invariant reads as free parameters ``p``. The resulting
bitvector term is evaluated in the affine domain: every bit becomes a constant plus a linear combination of the
state bits whose coefficients are Boolean functions of ``d`` and ``p``, represented as exact algebraic normal forms.
A product of two state-dependent bits refuses the step (:class:`AffineRefusal`), and so does a comparison that reads
the state beyond one bit. A comparison of anything else is an unknown bit. When no coefficient holds a data atom, the
form is an identity for every state, datum and parameter.
"""

import functools
from dataclasses import dataclass
from typing import Any

from dace.sdfg.state import LoopRegion
from dace.transformation.passes.analysis import canon_stats, smt_body, smt_region
from dace.transformation.passes.analysis.finite_state import StepSlice, step_slices

#: Monomials one proof may produce beyond one per form; a step whose normal forms grow past it is refused.
MAX_WORK = 1_000_000

#: A Boolean function in algebraic normal form: the XOR of its monomials, each the ids of the atoms it multiplies.
Anf = frozenset[frozenset[int]]
#: A constant and, per state bit, its coefficient: ``c XOR a_0 s_0 XOR ... XOR a_n s_n``.
Bit = tuple[Anf, tuple[Anf, ...]]

FALSE_ANF: Anf = frozenset()
TRUE_ANF: Anf = frozenset([frozenset()])


@dataclass(frozen=True, slots=True)
class Gf2State:
    """A loop's GF(2)-affine carried state.

    :ivar step: the state and the slice that computes it.
    :ivar bits: the width of the state's type, the size of the matrix ``A``.
    """

    step: StepSlice
    bits: int


class AffineRefusal(Exception):
    """The step has no affine form the evaluator can find."""


class Gf2Evaluator:
    """Evaluates z3 bitvector terms over the state ``raw`` to one :data:`Bit` per bit, low bit first; a truth value
    is one :data:`Bit`. Every rule is exact: a term outside them raises :class:`AffineRefusal`."""

    def __init__(self, raw: Any, data_variables: list[Any]):
        width = raw.size()
        self.data_ids = {variable.get_id() for variable in data_variables}
        self.no: tuple[Anf, ...] = (FALSE_ANF,) * width
        self.zero: Bit = (FALSE_ANF, self.no)
        self.one: Bit = (TRUE_ANF, self.no)
        self.atom_is_data: list[bool] = []
        self.work = 0
        state = [(FALSE_ANF, (*self.no[:i], TRUE_ANF, *self.no[i + 1 :])) for i in range(width)]
        self.memo: dict[int, Any] = {raw.get_id(): state}

    def spend(self, monomials: int) -> None:
        self.work += monomials
        if self.work > MAX_WORK:
            raise AffineRefusal

    def anf_xor(self, a: Anf, b: Anf) -> Anf:
        self.spend(max(len(a) + len(b) - 2, 0))
        return a ^ b

    def anf_and(self, a: Anf, b: Anf) -> Anf:
        if a == TRUE_ANF:
            return b
        if b == TRUE_ANF:
            return a
        self.spend(max(len(a) * len(b) - 1, 0))
        out: set[frozenset[int]] = set()
        for first in a:
            for second in b:
                out ^= {first | second}
        return frozenset(out)

    def atom(self, is_data: bool) -> Bit:
        """A fresh unknown, independent of the state."""
        self.atom_is_data.append(is_data)
        return frozenset([frozenset([len(self.atom_is_data) - 1])]), self.no

    def independent(self, *bits: Bit) -> bool:
        """Whether no state bit occurs in ``bits``."""
        return all(bit[1] is self.no for bit in bits)

    def has_data(self, *forms: Anf) -> bool:
        return any(self.atom_is_data[atom] for form in forms for monomial in form for atom in monomial)

    def bit(self, constant: Anf, linear: tuple[Anf, ...]) -> Bit:
        """The bit, its linear part the one object ``self.no`` when it is zero."""
        return constant, linear if any(linear) else self.no

    def bit_not(self, a: Bit) -> Bit:
        return self.anf_xor(a[0], TRUE_ANF), a[1]

    def bit_xor(self, a: Bit, b: Bit) -> Bit:
        constant = self.anf_xor(a[0], b[0])
        if self.independent(a):
            return constant, b[1]
        if self.independent(b):
            return constant, a[1]
        return self.bit(constant, tuple(self.anf_xor(x, y) if x or y else x for x, y in zip(a[1], b[1])))

    def bit_and(self, a: Bit, b: Bit) -> Bit:
        if self.zero in (a, b):
            return self.zero
        if not self.independent(a):
            a, b = b, a
        if not self.independent(a):
            raise AffineRefusal  # a product of two state-dependent bits
        return self.bit(self.anf_and(a[0], b[0]), tuple(self.anf_and(a[0], x) if x else x for x in b[1]))

    def bit_or(self, a: Bit, b: Bit) -> Bit:
        return self.bit_not(self.bit_and(self.bit_not(a), self.bit_not(b)))

    def bit_ite(self, cond: Bit, a: Bit, b: Bit) -> Bit:
        return self.bit_xor(b, self.bit_and(cond, self.bit_xor(a, b)))

    def add(self, x: list[Bit], y: list[Bit], carry: Bit) -> list[Bit]:
        out: list[Bit] = []
        for a, b in zip(x, y):
            half = self.bit_xor(a, b)
            out.append(self.bit_xor(half, carry))
            if len(out) < len(x):  # the carry out of the top bit is dropped
                carry = self.bit_xor(self.bit_and(a, b), self.bit_and(carry, half))
        return out

    def multiply(self, x: list[Bit], y: list[Bit]) -> list[Bit]:
        out = [self.zero] * len(x)
        for j, factor in enumerate(y):
            if factor != self.zero:
                shifted = [self.bit_and(bit, factor) for bit in x[: len(x) - j]]
                out = self.add(out, [self.zero] * j + shifted, self.zero)
        return out

    def equal(self, x: list[Bit], y: list[Bit]) -> Bit:
        # a sign extension repeats one bit, and a repeated difference counts once
        delta = [bit for bit in dict.fromkeys(self.bit_xor(a, b) for a, b in zip(x, y)) if bit != self.zero]
        if not delta:
            return self.one
        if len(delta) == 1:
            return self.bit_not(delta[0])
        return self.compared(delta)

    def compared(self, bits: list[Bit]) -> Bit:
        """The unknown result of a comparison that reads ``bits``, none of the state."""
        if not self.independent(*bits):
            raise AffineRefusal
        return self.atom(self.has_data(*(constant for constant, _ in bits)))

    def evaluate(self, term: Any) -> Any:
        """The bits of ``term``. The walk keeps its own stack: an unrolled step is deeper than Python recursion."""
        stack = [term]
        while stack:
            node = stack[-1]
            if node.get_id() not in self.memo:
                pending = [child for child in node.children() if child.get_id() not in self.memo]
                if pending:
                    stack += pending
                    continue
                self.memo[node.get_id()] = self.apply(node, [self.memo[child.get_id()] for child in node.children()])
            stack.pop()
        return self.memo[term.get_id()]

    def apply(self, node: Any, args: list[Any]) -> Any:
        """The bits of ``node`` from those of its children."""
        z3 = smt_body.z3
        kind = node.decl().kind()
        bitwise = {
            z3.Z3_OP_BXOR: self.bit_xor,
            z3.Z3_OP_BAND: self.bit_and,
            z3.Z3_OP_BOR: self.bit_or,
        }.get(kind)
        logical = {z3.Z3_OP_AND: self.bit_and, z3.Z3_OP_OR: self.bit_or}.get(kind)
        if z3.is_bv_value(node):
            return [self.one if node.as_long() >> i & 1 else self.zero for i in range(node.size())]
        if kind == z3.Z3_OP_UNINTERPRETED:
            return [self.atom(node.get_id() in self.data_ids) for _ in range(node.size())]
        if bitwise is not None:
            return [functools.reduce(bitwise, bits) for bits in zip(*args)]
        if logical is not None:
            return functools.reduce(logical, args)
        if kind == z3.Z3_OP_TRUE:
            return self.one
        if kind == z3.Z3_OP_FALSE:
            return self.zero
        if kind == z3.Z3_OP_NOT:
            return self.bit_not(args[0])
        if kind == z3.Z3_OP_BNOT:
            return [self.bit_not(bit) for bit in args[0]]
        if kind == z3.Z3_OP_BNEG:
            return self.add([self.bit_not(bit) for bit in args[0]], [self.zero] * len(args[0]), self.one)
        if kind == z3.Z3_OP_ITE and z3.is_bv(node):
            return [self.bit_ite(args[0], a, b) for a, b in zip(args[1], args[2])]
        if kind == z3.Z3_OP_EXTRACT:
            high, low = node.params()
            return args[0][low : high + 1]
        if kind == z3.Z3_OP_ZERO_EXT:
            return args[0] + [self.zero] * node.params()[0]
        if kind == z3.Z3_OP_SIGN_EXT:
            return args[0] + [args[0][-1]] * node.params()[0]
        if kind in (z3.Z3_OP_BSHL, z3.Z3_OP_BLSHR, z3.Z3_OP_BASHR) and z3.is_bv_value(node.arg(1)):
            bits, count = args[0], min(node.arg(1).as_long(), len(args[0]))
            if kind == z3.Z3_OP_BSHL:
                return [self.zero] * count + bits[: len(bits) - count]
            return bits[count:] + [bits[-1] if kind == z3.Z3_OP_BASHR else self.zero] * count
        if kind == z3.Z3_OP_BADD and len(args) == 2:
            return self.add(*args, self.zero)
        if kind == z3.Z3_OP_BSUB and len(args) == 2:
            return self.add(args[0], [self.bit_not(bit) for bit in args[1]], self.one)
        if kind == z3.Z3_OP_BMUL and len(args) == 2:
            return self.multiply(*args)
        if kind in (z3.Z3_OP_EQ, z3.Z3_OP_DISTINCT) and len(args) == 2 and z3.is_bv(node.arg(0)):
            same = self.equal(*args)
            return same if kind == z3.Z3_OP_EQ else self.bit_not(same)
        if kind in (
            z3.Z3_OP_ULT,
            z3.Z3_OP_ULEQ,
            z3.Z3_OP_UGT,
            z3.Z3_OP_UGEQ,
            z3.Z3_OP_SLT,
            z3.Z3_OP_SLEQ,
            z3.Z3_OP_SGT,
            z3.Z3_OP_SGEQ,
        ):
            return self.compared([*args[0], *args[1]])
        raise AffineRefusal


def proves_gf2_affine(loop: LoopRegion, step: StepSlice) -> int | None:
    """The state's width when ``step`` is GF(2)-affine with a data-independent linear part, else ``None``."""
    if not smt_body.has_z3():
        return None
    sdfg = loop.sdfg
    kind = smt_region.value_type(sdfg.arrays, sdfg.symbols, step.symbol)
    if kind is None:
        return None
    bits, signed = kind
    encoder = smt_region.RegionEncoder(loop, step)
    width = encoder.width
    # No name of the program: a parameter called like the state would be the state
    raw = smt_body.bitvec("<state>", width)
    iterate = smt_body.bitvec("<iterate>", width)
    seed = {
        step.symbol: smt_body.CInt(smt_body.fit(raw, bits, signed, width), bits, signed),
        loop.loop_variable: smt_body.CInt(iterate, width, True),
    }
    after = encoder.region(loop, seed)
    if after is None or step.symbol not in after:
        return None
    evaluator = Gf2Evaluator(raw, [*encoder.data_variables(), iterate])
    with canon_stats.timed("z3", loop):
        try:
            value = evaluator.evaluate(after[step.symbol].term)
        except AffineRefusal:
            return None
    return None if evaluator.has_data(*(form for _, linear in value for form in linear)) else bits


def gf2_state(loop: LoopRegion, steps: list[StepSlice] | None = None) -> Gf2State | None:
    """The GF(2)-affine carried state of ``loop``, or ``None``."""
    for step in step_slices(loop) if steps is None else steps:
        bits = proves_gf2_affine(loop, step)
        if bits is not None:
            return Gf2State(step, bits)
    return None
