# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The premise registry: kinds, uses and the input check.

Premises are input contracts of a program, one registered kind each.

A premise kind has a mathematical definition (a Lean ``def`` over finite arrays and naturals), a sentence that states
it in a prompt, a check of one call's inputs that mirrors the definition, and optionally a way to shape generated
inputs and the facts canonicalization may assume from it. A premise *use* applies a kind to named symbols or arrays.

DaCe registers its built-in kinds (:class:`Builtin`); packages add kinds with :func:`register` or through the
``dace.premises`` entry-point group (each entry point names a module whose import registers its kinds).
"""

import dataclasses
import enum
import pathlib
import re
from collections.abc import Callable, Mapping
from importlib.metadata import entry_points
from typing import TYPE_CHECKING

import numpy as np

from dace import symbolic

if TYPE_CHECKING:
    from dace.sdfg import SDFG

__all__ = [
    "LeanRef",
    "PremiseSpec",
    "PremiseUse",
    "PremiseViolation",
    "PremisesSpec",
    "Subject",
    "assume",
    "check",
    "lookup",
    "parse",
    "register",
    "registered",
    "use",
]


class Subject(enum.Enum):
    """What a premise kind constrains."""

    #: One scalar symbol: ``small``, ``positive``.
    SYMBOL = enum.auto()
    #: One array: ``injective``, ``nondecreasing``.
    ARRAY = enum.auto()
    #: A symbol or an array: ``positive``, ``nonnegative``.
    VALUE = enum.auto()
    #: Several arrays in a fixed role order: ``segment_injective`` (indices, segments).
    ARRAYS = enum.auto()
    #: Symbols related by one expression: ``relation``.
    SYMBOLS = enum.auto()


@dataclasses.dataclass(frozen=True)
class LeanRef:
    """The Lean definition of a premise kind."""

    #: Fully qualified name, ``Premise.Injective``.
    definition: str
    #: The ``.lean`` file that defines it.
    source: pathlib.Path


@dataclasses.dataclass(frozen=True)
class PremiseUse:
    """One premise: a kind applied to named subjects with arguments (``idx: [injective]`` is ``("idx",)``, ``{}``)."""

    spec: "PremiseSpec"
    subjects: tuple[str, ...]
    args: Mapping[str, object] = dataclasses.field(default_factory=dict)

    def prompt(self) -> str:
        """The sentence that states this premise."""
        return self.spec.prompt.format(*self.subjects, **self.args)

    def holds(self, inputs: Mapping[str, object]) -> bool:
        """Whether one call's ``inputs`` (host values by name) satisfy this premise."""
        return self.spec.holds(self, inputs)


#: ``holds(use, inputs)``: whether one call's host inputs satisfy the use.
Check = Callable[[PremiseUse, Mapping[str, object]], bool]
#: ``shape(use, inputs, rng, violate)``: rewrite generated ``inputs`` in place so they satisfy the use, or, with
#: ``violate``, so they break it while it is not declared.
Shape = Callable[[PremiseUse, dict[str, object], np.random.Generator, bool], None]
#: ``assume(use, sdfg)``: record on ``sdfg`` the facts canonicalization may use.
Assume = Callable[[PremiseUse, "SDFG"], None]


@dataclasses.dataclass(frozen=True)
class PremiseSpec:
    """A premise kind."""

    #: The name a manifest or ``@dace.program(premises=...)`` uses.
    name: str
    subject: Subject
    lean: LeanRef
    #: ``str.format`` template: positional fields are the subjects, named fields the arguments.
    prompt: str
    holds: Check
    #: Argument names and their defaults (``None``: required).
    params: Mapping[str, object] = dataclasses.field(default_factory=dict)
    #: Subject count for ``ARRAYS`` and the role names, in order.
    roles: tuple[str, ...] = ()
    shape: Shape | None = None
    #: ``None``: the premise is stated and checked, and canonicalization does not use it.
    assume: Assume | None = None


class PremiseViolation(ValueError):
    """An input breaks a declared premise."""


#: Every registered kind by name.
REGISTRY: dict[str, PremiseSpec] = {}
#: Whether the ``dace.premises`` entry points have been imported.
PLUGINS_LOADED = False


def register(spec: PremiseSpec) -> PremiseSpec:
    """Register ``spec`` under its name.

    :raise ValueError: If another kind already has that name.
    """
    if spec.name in REGISTRY and REGISTRY[spec.name] is not spec:
        raise ValueError(f"premise kind {spec.name!r} is already registered")
    REGISTRY[spec.name] = spec
    return spec


def registered() -> Mapping[str, PremiseSpec]:
    """Every registered kind: the built-ins and those of the ``dace.premises`` entry points."""
    global PLUGINS_LOADED
    if not PLUGINS_LOADED:
        for point in entry_points(group="dace.premises"):
            point.load()
        PLUGINS_LOADED = True
    return dict(REGISTRY)


def lookup(name: str) -> PremiseSpec:
    """The kind named ``name``.

    :raise KeyError: Naming the known kinds, if none is registered under ``name``.
    """
    kinds = registered()
    if name not in kinds:
        raise KeyError(f"unknown premise kind {name!r}; known: {', '.join(sorted(kinds))}")
    return kinds[name]


def use(name: str, *subjects: str, **args: object) -> PremiseUse:
    """A premise use of the kind ``name``, with the kind's defaults for omitted arguments.

    :raise KeyError: If the kind is unknown.
    :raise ValueError: If the subject count or the arguments do not fit the kind.
    """
    spec = lookup(name)
    if spec.subject is Subject.ARRAYS and len(subjects) != len(spec.roles):
        raise ValueError(f"{name} takes {len(spec.roles)} arrays ({', '.join(spec.roles)}), got {subjects}")
    if spec.subject in (Subject.SYMBOL, Subject.ARRAY, Subject.VALUE) and len(subjects) != 1:
        raise ValueError(f"{name} takes one subject, got {subjects}")
    unknown = set(args) - set(spec.params)
    missing = [p for p, default in spec.params.items() if default is None and p not in args]
    if unknown or missing:
        raise ValueError(f"{name}: unknown arguments {sorted(unknown)}, missing {missing}")
    full = {p: args.get(p, default) for p, default in spec.params.items()}
    return PremiseUse(spec, tuple(subjects), full)


def check(uses: list[PremiseUse], inputs: Mapping[str, object]) -> None:
    """Raise unless one call's ``inputs`` satisfy every use.

    :raise PremiseViolation: Naming the first premise ``inputs`` break.
    """
    for premise in uses:
        if not premise.holds(inputs):
            raise PremiseViolation(
                f"premise {premise.spec.name} of {', '.join(premise.subjects)} does not hold: {premise.prompt()}"
            )


#: A program's premises as a manifest or ``@dace.program(premises=...)`` states them: a subject name to a list of
#: kinds, each a name or ``{name: {argument: value}}``; for a kind over several arrays the key is the first role and
#: the other roles are arguments (``col: [{segment_injective: {segments: row_ptr}}]``). The key ``relations`` holds
#: relation texts (``"N % 64 == 0"``, ``"K << N"``).
PremisesSpec = Mapping[str, list[str | Mapping[str, Mapping[str, object]]]]


def parse(spec: PremisesSpec) -> list[PremiseUse]:
    """The uses ``spec`` states, in order.

    :raise KeyError: If a kind is unknown.
    :raise ValueError: If an entry does not fit its kind.
    """
    uses: list[PremiseUse] = []
    for subject, entries in spec.items():
        if subject == "relations":
            for text in entries:
                symbols = (
                    sorted({str(s) for s in symbolic.pystr_to_symbolic(text.replace("<<", "<")).free_symbols})
                    if "%" not in text
                    else sorted(set(re.findall(r"[A-Za-z_]\w*", text)))
                )
                uses.append(use("relation", *symbols, expr=text))
            continue
        for entry in entries:
            if isinstance(entry, str):
                name, args = entry, {}
            elif len(entry) == 1:
                ((name, args),) = entry.items()
            else:
                raise ValueError(f"premise entry of {subject!r} must name exactly one kind, got {dict(entry)}")
            kind = lookup(name)
            if kind.subject is Subject.ARRAYS:
                others = [str(args[role]) for role in kind.roles[1:]]
                rest = {key: value for key, value in args.items() if key not in kind.roles}
                uses.append(use(name, subject, *others, **rest))
            else:
                uses.append(use(name, subject, **args))
    return uses


def assume(uses: list[PremiseUse], sdfg: "SDFG") -> None:
    """Record on ``sdfg`` the facts of every use whose kind has them."""
    for premise in uses:
        if premise.spec.assume is not None:
            premise.spec.assume(premise, sdfg)
