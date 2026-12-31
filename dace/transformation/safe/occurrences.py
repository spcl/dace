# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Where the names of a program occur.

A name (of a container, a symbol, a map parameter or a loop variable) can occur in many places of an SDFG: access
nodes, memlets, ranges, the conditions and assignments of interstate edges, the statements of loops and conditional
blocks, the shapes of descriptors, the symbol mappings of nested SDFGs, and the code of tasklets.
:func:`occurrences` enumerates all of them, so that the question "is this name still used, and where" has one answer
for every transformation that asks it.

The enumeration covers one SDFG. A nested SDFG has names of its own; the names of the outer SDFG reach it through
the connectors and the symbol mapping of the nested SDFG node, and those are places of the outer SDFG.
"""

import ast
from collections.abc import Iterable, Iterator
from typing import Any

from dace import SDFG, SDFGState, data, dtypes, properties, subsets, symbolic
from dace.sdfg import nodes
from dace.sdfg.replace import tokenize_cpp
from dace.sdfg.state import ConditionalBlock, ControlFlowBlock, LoopRegion

#: Properties that hold names which are local to their owner (connectors) or names of another SDFG (the keys of a
#: symbol mapping are symbols of the nested SDFG).
LOCAL_NAME_PROPERTIES = frozenset({"in_connectors", "out_connectors"})


class Occurrence:
    """
    One place at which a name occurs.

    :param name: The name.
    :param owner: The object that holds the place: a node, a memlet, an interstate edge, a control flow block, a
                  data descriptor or the SDFG.
    :param slot: The part of the owner in which the name occurs, usually the name of a property.
    :param block: The state or control flow block that contains the owner, or None for descriptors and for the SDFG.
    :param defines: True if the place introduces the name (a descriptor, a declared symbol, a map parameter, a loop
                    variable, the left-hand side of an assignment) instead of referring to it.
    """

    __slots__ = ("name", "owner", "slot", "block", "defines")

    def __init__(self, name: str, owner: Any, slot: str, block: ControlFlowBlock | None, defines: bool = False) -> None:
        self.name = name
        self.owner = owner
        self.slot = slot
        self.block = block
        self.defines = defines

    def __repr__(self) -> str:
        role = "defined" if self.defines else "used"
        place = "" if self.block is None else f" in {self.block.label}"
        return f"{self.name} {role} by {self.slot} of {type(self.owner).__name__} {self.owner}{place}"


def names_in_expression(value: Any) -> set[str]:
    """
    Finds the names in a symbolic expression: its free symbols, the functions it calls and the containers it indexes.

    :param value: A symbolic expression, a number, or a string that holds an expression.
    :return: The names.
    """
    if value is None or isinstance(value, (bool, int, float)):
        return set()
    return symbolic.free_symbols_and_functions(value) | set(symbolic.arrays(value))


def names_in_code(code: properties.CodeBlock) -> set[str]:
    """
    Finds the names in a block of code. In Python code these are the identifiers and the names of keyword arguments;
    in code of another language, every word.

    :param code: The code.
    :return: The names.
    """
    if code.code is None:
        return set()
    if isinstance(code.code, str):
        return set(tokenize_cpp.findall(code.code))
    names: set[str] = set()
    for statement in code.code:
        for node in ast.walk(statement):
            if isinstance(node, ast.Name):
                names.add(node.id)
            elif isinstance(node, ast.keyword) and node.arg is not None:
                names.add(node.arg)
    return names


def data_names(name: str) -> set[str]:
    """
    Returns the names that a reference to a container stands for: the name itself and, for a member of a structure,
    every enclosing container (``a.b.c`` refers to ``a.b.c``, ``a.b`` and ``a``).

    :param name: The name of a container, possibly with members.
    :return: The names.
    """
    parts = name.split(".")
    return {".".join(parts[: count + 1]) for count in range(len(parts))}


def names_in_property(owner: Any, prop: properties.Property, value: Any) -> set[str]:
    """
    Finds the names in the value of one property.

    :param owner: The object that has the property.
    :param prop: The property.
    :param value: Its value.
    :return: The names that occur in the value.
    """
    if value is None or prop.attr_name in LOCAL_NAME_PROPERTIES:
        return set()
    if isinstance(prop, properties.DataProperty):
        return data_names(value)
    if isinstance(prop, properties.CodeProperty):
        names = names_in_code(value)
        if isinstance(owner, nodes.Node):
            # Connectors are names of the node itself
            names -= owner.in_connectors.keys() | owner.out_connectors.keys()
        return names
    if isinstance(prop, (properties.RangeProperty, properties.SubsetProperty)):
        return {str(symbol) for symbol in value.free_symbols} if isinstance(value, subsets.Subset) else set()
    if isinstance(prop, properties.ShapeProperty):
        return set().union(*(names_in_expression(dimension) for dimension in value))
    if isinstance(prop, properties.SymbolicProperty):
        return names_in_expression(value)
    if isinstance(prop, properties.DictProperty):
        if prop.attr_name == "symbol_mapping":
            # The keys are symbols of the nested SDFG
            return set().union(*(names_in_expression(expression) for expression in value.values()))
        return set()
    if isinstance(prop, properties.ListProperty):
        if prop.element_type is str:
            return {item for item in value if isinstance(item, str)}
        if prop.element_type in (int, float, bool):
            return set()
        if prop.element_type is symbolic.SymExpr or issubclass(prop.element_type, symbolic.sympy.Basic):
            return set().union(*(names_in_expression(item) for item in value))
    return set()


def occurrences_in_properties(
    owner: Any, block: ControlFlowBlock | None, skip: frozenset[str] = frozenset()
) -> Iterator[Occurrence]:
    """
    Enumerates the names in the properties of an object.

    :param owner: An object with properties.
    :param block: The block that contains the object, if any.
    :param skip: Names of properties to leave out.
    """
    for prop, value in owner.properties():
        if prop.attr_name in skip:
            continue
        for name in sorted(names_in_property(owner, prop, value)):
            yield Occurrence(name, owner, prop.attr_name, block)


def occurrences_in_descriptor(name: str, descriptor: data.Data) -> Iterator[Occurrence]:
    """
    Enumerates the names in a data descriptor, including the descriptors of the members of a structure and of the
    elements of a container array.

    :param name: The name of the container.
    :param descriptor: Its descriptor.
    """
    yield Occurrence(name, descriptor, "name", None, defines=True)
    yield from occurrences_in_properties(descriptor, None)
    if isinstance(descriptor, data.Structure):
        for member_name, member in descriptor.members.items():
            yield from occurrences_in_descriptor(f"{name}.{member_name}", member)
    elif isinstance(descriptor, data.ContainerArray) and descriptor.stype is not None:
        yield from occurrences_in_properties(descriptor.stype, None)


def assigned_names(code: properties.CodeBlock) -> set[str] | None:
    """
    Finds the names that a block of Python code assigns, which are local to the code.

    :param code: The code.
    :return: The names, or None for code in another language, in which assignments cannot be told apart.
    """
    if code.code is None:
        return set()
    if isinstance(code.code, str):
        return None
    return {
        node.id
        for statement in code.code
        for node in ast.walk(statement)
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del))
    }


def occurrences_in_state(state: SDFGState) -> Iterator[Occurrence]:
    """
    Enumerates the names in the nodes and memlets of a state, and in the properties of the state itself.

    :param state: The state.
    """
    yield from occurrences_in_properties(state, state)
    yield from occurrences_in_dataflow(state, state.nodes(), state.edges())


def occurrences_in_dataflow(
    state: SDFGState, state_nodes: Iterable[nodes.Node], state_edges: Iterable[Any]
) -> Iterator[Occurrence]:
    """
    Enumerates the names in some of the nodes and memlets of a state.

    :param state: The state.
    :param state_nodes: The nodes to search.
    :param state_edges: The edges whose memlets to search.
    """
    for node in state_nodes:
        if isinstance(node, (nodes.MapEntry, nodes.ConsumeEntry)):
            scope = node.map if isinstance(node, nodes.MapEntry) else node.consume
            if isinstance(node, nodes.MapEntry):
                for parameter in scope.params:
                    yield Occurrence(parameter, scope, "params", state, defines=True)
            else:
                yield Occurrence(scope.pe_index, scope, "pe_index", state, defines=True)
            yield from occurrences_in_properties(scope, state, skip=frozenset({"params", "pe_index"}))
        elif isinstance(node, (nodes.MapExit, nodes.ConsumeExit)):
            # Shares its properties with the entry node
            continue
        else:
            yield from occurrences_in_properties(node, state)
    for edge in state_edges:
        memlet = edge.data
        if memlet.data is not None:
            for name in sorted(data_names(memlet.data)):
                yield Occurrence(name, memlet, "data", state)
        for slot, subset in (("subset", memlet.subset), ("other_subset", memlet.other_subset)):
            if subset is not None:
                for symbol in sorted(str(symbol) for symbol in subset.free_symbols):
                    yield Occurrence(symbol, memlet, slot, state)
        for name in sorted(names_in_expression(memlet.volume)):
            yield Occurrence(name, memlet, "volume", state)


def occurrences_in_block(block: ControlFlowBlock) -> Iterator[Occurrence]:
    """
    Enumerates the names in a control flow block and in everything it contains, except nested SDFGs.

    :param block: A state, a control flow region or a conditional block.
    """
    if isinstance(block, SDFGState):
        yield from occurrences_in_state(block)
        return
    if isinstance(block, LoopRegion):
        if block.loop_variable:
            yield Occurrence(block.loop_variable, block, "loop_variable", block, defines=True)
        yield from occurrences_in_properties(block, block, skip=frozenset({"loop_variable"}))
    elif not isinstance(block, SDFG):
        yield from occurrences_in_properties(block, block)
    if isinstance(block, ConditionalBlock):
        for condition, branch in block.branches:
            if condition is not None:
                for name in sorted(names_in_code(condition)):
                    yield Occurrence(name, block, "branches", block)
            yield from occurrences_in_block(branch)
        return
    for edge in block.edges():
        interstate_edge = edge.data
        if not interstate_edge.is_unconditional():
            for name in sorted(names_in_code(interstate_edge.condition)):
                yield Occurrence(name, interstate_edge, "condition", edge.src)
        for target, expression in interstate_edge.assignments.items():
            yield Occurrence(target, interstate_edge, "assignments", edge.src, defines=True)
            for name in sorted(names_in_code(properties.CodeBlock(expression))):
                yield Occurrence(name, interstate_edge, "assignments", edge.src)
    for inner in block.nodes():
        yield from occurrences_in_block(inner)


def occurrences(sdfg: SDFG) -> Iterator[Occurrence]:
    """
    Enumerates every place of an SDFG at which a name occurs.

    Nested SDFGs are not entered: what the outer SDFG passes to them is in the properties of the nested SDFG nodes.
    Code that is not Python (tasklets in other languages, the global code of the SDFG) is searched word by word, so a
    word that only looks like a name counts as an occurrence.

    :param sdfg: The SDFG.
    """
    for name, descriptor in sdfg.arrays.items():
        yield from occurrences_in_descriptor(name, descriptor)
    for name in sdfg.symbols:
        yield Occurrence(name, sdfg, "symbols", None, defines=True)
    for name in sdfg.constants_prop:
        yield Occurrence(name, sdfg, "constants_prop", None, defines=True)
    for name, callback in sdfg.callback_mapping.items():
        yield Occurrence(name, sdfg, "callback_mapping", None, defines=True)
        yield Occurrence(callback, sdfg, "callback_mapping", None)
    yield from occurrences_in_block(sdfg)


def uses(sdfg: SDFG, name: str, include_definitions: bool = False) -> list[Occurrence]:
    """
    Finds the places of an SDFG that refer to a name.

    :param sdfg: The SDFG.
    :param name: The name of a container, symbol, map parameter or loop variable.
    :param include_definitions: If True, the places that introduce the name are returned too.
    :return: The occurrences of the name.
    """
    return [
        occurrence
        for occurrence in occurrences(sdfg)
        if occurrence.name == name and (include_definitions or not occurrence.defines)
    ]


def unsupported_language_code(sdfg: SDFG) -> list[tuple[Any, dtypes.Language]]:
    """
    Lists the code blocks of an SDFG that are not Python and therefore searched word by word.

    :param sdfg: The SDFG.
    :return: Pairs of the node that owns the code and the language of the code.
    """
    return [
        (node, node.code.language)
        for state in sdfg.states()
        for node in state.nodes()
        if isinstance(node, nodes.Tasklet) and node.code.language is not dtypes.Language.Python
    ]
