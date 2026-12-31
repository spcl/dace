# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Safe changes to the names of a program.

:func:`rename_container` and :func:`rename_symbol` give a name that only the SDFG itself knows a new spelling, in
every place at which it occurs.
"""

from dace import SDFG, dtypes
from dace.transformation.refusal import Refusal
from dace.transformation.safe import occurrences
from dace.transformation.safe.composition import transactional


def rename_everywhere(sdfg: SDFG, name: str, new_name: str) -> bool | Refusal:
    """
    Gives a name a new spelling in every place of an SDFG at which it occurs, and checks that it did.

    :param sdfg: The SDFG.
    :param name: The name.
    :param new_name: The new spelling, which must not be in use.
    :return: True, or the reason for which the name cannot be changed.
    :note: Changes the program also if it refuses; to be called by a safe change, which undoes it.
    """
    if not dtypes.validate_name(new_name) or "." in new_name:
        return Refusal("The new name is not a valid name", new_name)
    places = 0
    for occurrence in occurrences.occurrences(sdfg):
        if occurrence.name == new_name or occurrence.name.startswith(new_name + "."):
            return Refusal("The new name is in use", new_name, occurrence)
        if occurrence.name == name:
            places += 1
    for owner, language in occurrences.unsupported_language_code(sdfg):
        if name in occurrences.names_in_code(owner.code):
            return Refusal("A tasklet that is not written in Python mentions the name", name, owner, language)
    # A connector is a name of its node only, but the code of the node is generated next to the names of the SDFG
    for state in sdfg.states():
        for node in state.nodes():
            if new_name in node.in_connectors or new_name in node.out_connectors:
                return Refusal("The new name is in use as a connector", new_name, node)

    sdfg.replace(name, new_name)

    left = 0
    renamed = 0
    for occurrence in occurrences.occurrences(sdfg):
        if occurrence.name == name:
            left += 1
        elif occurrence.name == new_name:
            renamed += 1
    if left or renamed != places:
        return Refusal(
            "The name was not changed in every place at which it occurs",
            name,
            f"{places} places before, {left} left, {renamed} with the new name",
        )
    return True


@transactional
def rename_container(sdfg: SDFG, name: str, new_name: str) -> bool | Refusal:
    """
    Renames a transient container.

    :param sdfg: The SDFG.
    :param name: The name of the container.
    :param new_name: Its new name, which must not be in use in the SDFG.
    :return: True, or the reason for which the container cannot be renamed.
    """
    if name not in sdfg.arrays:
        return Refusal("The SDFG has no container of this name", name)
    if not sdfg.arrays[name].transient:
        return Refusal("The container is part of the interface of the SDFG", name)
    if "." in name or any(other.startswith(name + ".") for other in sdfg.arrays):
        return Refusal("The container is a member of a structure, or has members with descriptors of their own", name)
    return rename_everywhere(sdfg, name, new_name)


@transactional
def rename_symbol(sdfg: SDFG, name: str, new_name: str) -> bool | Refusal:
    """
    Renames a symbol that gets its values inside of the SDFG: a loop variable, a map parameter, or a symbol that
    interstate edges assign. All definitions of the name in the SDFG are renamed together.

    :param sdfg: The SDFG.
    :param name: The name of the symbol.
    :param new_name: Its new name, which must not be in use in the SDFG.
    :return: True, or the reason for which the symbol cannot be renamed.
    """
    if name in sdfg.arrays or name in sdfg.constants_prop or name in sdfg.callback_mapping:
        return Refusal("The name is not the name of a symbol", name)
    if name in sdfg.free_symbols:
        return Refusal("The symbol gets its value from outside of the SDFG", name)
    if not any(occurrence.name == name for occurrence in occurrences.occurrences(sdfg)):
        return Refusal("The name does not occur in the SDFG", name)
    return rename_everywhere(sdfg, name, new_name)
