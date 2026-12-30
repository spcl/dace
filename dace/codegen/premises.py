# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Checks the premises of a compiled program when Python calls it. The generated code contains no checks."""

import ctypes
import functools
from collections.abc import Iterable, Mapping
from numbers import Integral
from typing import TYPE_CHECKING, Any

import sympy
from ordered_set import OrderedSet

from dace import symbolic
from dace.sdfg import nodes
from dace.symbolic_facts import Facts, Relation, holds, relation_names, relation_order, relation_text

if TYPE_CHECKING:
    from dace.sdfg.sdfg import SDFG


def runtime_premises(sdfg: "SDFG") -> list[Relation]:
    """What passes relied on without a proof in ``sdfg`` and in every SDFG nested in it, over the symbols of ``sdfg``."""
    premises = OrderedSet(sdfg.symbol_repo.runtime_premises)
    for state in sdfg.states():
        for node in state.nodes():
            if isinstance(node, nodes.NestedSDFG):
                mapped = {name: symbolic.pystr_to_symbolic(value) for name, value in node.symbol_mapping.items()}
                premises.update(relation.replaced(mapped) for relation in runtime_premises(node.sdfg))
    return list(premises)


def program_premises(sdfg: "SDFG") -> list[Relation]:
    """The premises on symbols the program takes, with the constants of the SDFG inserted, in a fixed order.

    :raise ValueError: If a pass relied on a symbol that the program does not take, so that no call can check it.
    """
    free = {str(name) for name in sdfg.free_symbols}
    taken = {name for name in sdfg.used_symbols(all_symbols=False) if name in free and not name.startswith("__dace")}
    constants = {name: value for name, value in sdfg.constants.items() if name not in sdfg.arrays}
    relied_on = [relation.replaced(constants) for relation in runtime_premises(sdfg)]
    for relation in relied_on:
        if not relation_names(relation) <= taken:
            raise ValueError(f'"{sdfg.name}" does not take the symbols of its premise {relation_text(relation)}')
    specialized = OrderedSet(relation.replaced(constants) for relation in sdfg.symbol_repo.declared_relations())
    specialized.update(relied_on)
    # The constants decide a premise without names. Only a broken one is worth a check
    open_premises = (r for r in specialized if relation_names(r) or not holds(r, Facts.none()))
    return sorted((relation for relation in open_premises if relation_names(relation) <= taken), key=relation_order)


@functools.lru_cache(maxsize=4096, typed=True)
def holds_for(premise: Relation, /, **values: Any) -> bool:
    """Whether a premise holds for the values of its names. An undefined value, such as ``1 / 0``, breaks it."""
    return holds(premise.replaced({name: sympy.sympify(value) for name, value in values.items()}), Facts.none())


def check_premises(program: str, premises: Iterable[Relation], arguments: Mapping[str, Any]) -> None:
    """Raises ``ValueError`` for the first premise that the arguments of ``program`` break."""
    for premise in premises:
        values = {}
        for name in sorted(relation_names(premise)):
            value = arguments[name]
            value = value.value if isinstance(value, ctypes._SimpleCData) else value
            values[name] = int(value) if isinstance(value, Integral) else value
        if not holds_for(premise, **values):
            texts = ", ".join(f"{name}={value}" for name, value in values.items()) or "the constants of the program"
            raise ValueError(
                f'"{program}" was optimized assuming {relation_text(premise)}, which does not hold for {texts}'
            )
