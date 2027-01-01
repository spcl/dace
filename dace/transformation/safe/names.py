# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Safe changes to the names of a program.

* :func:`rename_container` and :func:`rename_symbol` give a name that only the SDFG itself knows a new spelling, in
  every place at which it occurs;
* :func:`substitute_definition` puts the value that an edge between blocks assigns to a symbol in the place of the
  symbol, in the state that the edge leads to;
* :func:`substitute_in_dataflow` is what the latter and the changes of map parameters share: it puts an expression
  in the place of a name in a part of a state, and refuses wherever the name or the expression may mean something
  else.
"""

import sympy

from dace import SDFG, SDFGState, dtypes, symbolic
from dace.sdfg import graph, nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.state import StateSubgraphView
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


def substitute_in_dataflow(
    state: SDFGState,
    dataflow: StateSubgraphView,
    name: str,
    value: sympy.Basic,
    definer: nodes.MapEntry | None = None,
) -> bool | Refusal:
    """
    Puts an expression in the place of a name, everywhere in a part of a state.

    The expression is one over names of the surrounding program. It means the same in the dataflow only if nothing
    there gives one of these names another meaning, and it can take the place of the name only where the name is
    known to be meant. Every place at which this cannot be told is a reason to refuse.

    :param state: The state.
    :param dataflow: The part of the state: nodes and the edges between them.
    :param name: The name to replace.
    :param value: The expression to put in its place. It does not mention the name.
    :param definer: The entry node of the map that defines the name as a parameter, if one does. Its body is the
                    dataflow. The name then has no meaning without the map: it must be gone from the body and from
                    the descriptors of the containers of the body. Without a definer, the name stays defined, and
                    a place that still mentions it still means the same.
    :return: True, or the reason for which the name cannot be substituted.
    :note: Changes the program also if it refuses; to be called by a safe change, which undoes it.
    """
    sdfg = state.sdfg
    value_names = occurrences.names_in_expression(value)
    if name in value_names:
        return Refusal("The expression mentions the name that it replaces", name, value)
    rebound = value_names | {name}

    for node in dataflow.nodes():
        if node is definer:
            continue
        if isinstance(node, nodes.EntryNode):
            defined = {edge.dst_conn for edge in sdutil.dynamic_map_inputs(state, node)}
            defined.update(node.map.params if isinstance(node, nodes.MapEntry) else [node.consume.pe_index])
            if defined & rebound:
                return Refusal("A scope defines a name of the same spelling", node, sorted(defined & rebound))
        elif isinstance(node, nodes.Tasklet):
            local_names = set(node.in_connectors) | set(node.out_connectors)
            assigned = occurrences.assigned_names(node.code)
            if assigned is None:
                if name in occurrences.names_in_code(node.code):
                    return Refusal(
                        "A tasklet that is not written in Python mentions the name", node, node.code.language
                    )
            else:
                local_names |= assigned
            if local_names & rebound:
                return Refusal(
                    "A tasklet has a connector or a variable of the same spelling", node, sorted(local_names & rebound)
                )
            for code in (node.code_global, node.code_init, node.code_exit):
                if name in occurrences.names_in_code(code):
                    return Refusal("Code that a tasklet places outside of the dataflow mentions the name", node)

    if definer is not None:
        # A descriptor belongs to the SDFG and is not changed with the dataflow
        used = {node.data for node in dataflow.nodes() if isinstance(node, nodes.AccessNode)}
        used.update(edge.data.data for edge in dataflow.edges() if edge.data.data is not None)
        for container in sorted(used):
            descriptor = sdfg.arrays[container.split(".")[0]]
            if name in {str(symbol) for symbol in descriptor.free_symbols}:
                return Refusal("The descriptor of a container that is used depends on the name", container, name)

    dataflow.replace(name, value)

    if definer is not None:
        remaining = [
            occurrence
            for occurrence in occurrences.occurrences_in_dataflow(state, dataflow.nodes(), dataflow.edges())
            if occurrence.name == name and not (occurrence.defines and occurrence.owner is definer.map)
        ]
        if remaining:
            return Refusal("The name is still mentioned after the expression was put in its place", *remaining)
    return True


def is_integer_polynomial(value: sympy.Basic) -> bool:
    """
    Tells whether an expression consists of symbols, whole numbers, sums, products and whole positive powers only.
    Such an expression has the same value in every integer type that is wide enough for it, and in generated code
    the same value as in the expression.

    :param value: The expression.
    :return: True if it does.
    """
    if isinstance(value, (sympy.Symbol, sympy.Integer)):
        return True
    if isinstance(value, (sympy.Add, sympy.Mul)):
        return all(is_integer_polynomial(argument) for argument in value.args)
    if isinstance(value, sympy.Pow):
        base, exponent = value.args
        return is_integer_polynomial(base) and isinstance(exponent, sympy.Integer) and exponent > 0
    return False


@transactional
def substitute_definition(edge: graph.Edge, name: str) -> bool | Refusal:
    """
    Puts the value that an edge between blocks assigns to a symbol in the place of the symbol, in the state that
    the edge leads to. The assignment stays: later blocks may use the symbol.

    In that state the symbol has the assigned value if the edge is the only way into the state. The expression of
    the value has that value there if nothing that it mentions changes in between: it mentions symbols only, none
    of which the edge assigns itself. Inside of the state, a scope or a tasklet may give the name of the symbol, or a
    name that the expression mentions, a meaning of its own (a map parameter, a connector, a local variable); the
    change is refused then, also for the places of the state at which the names have their outer meaning. The symbol
    holds the value in its own type, so the expression must be one
    that gives the same number in that type: an integer polynomial of symbols of the type of the symbol.

    :param edge: The edge between two blocks, which assigns the symbol.
    :param name: The name of the symbol.
    :return: True, or the reason for which the value is not put in the place of the symbol.
    """
    assignments = edge.data.assignments
    if name not in assignments:
        return Refusal("The edge does not assign the symbol", name, edge)
    state = edge.dst
    if not isinstance(state, SDFGState):
        return Refusal("The edge does not lead to a state", state)
    region = state.parent_graph
    if region.in_degree(state) != 1 or region.start_block is state:
        return Refusal("The edge is not the only way into the state", state)
    sdfg = state.sdfg
    value = symbolic.pystr_to_symbolic(assignments[name])
    if not isinstance(value, sympy.Basic) or not is_integer_polynomial(value):
        return Refusal("The value is not an integer polynomial of symbols", name, value)
    value_names = occurrences.names_in_expression(value)
    if value_names & set(assignments):
        return Refusal("The value depends on a symbol that the same edge assigns", name, sorted(value_names))
    if name not in sdfg.symbols or sdfg.symbols[name] not in dtypes.INT_TYPES:
        return Refusal("The symbol is not known to hold an integer", name)
    for other in sorted(value_names):
        if other not in sdfg.symbols or sdfg.symbols[other] != sdfg.symbols[name]:
            return Refusal("The value mentions a name that is not a symbol of the type of the symbol", name, other)
    return substitute_in_dataflow(state, StateSubgraphView(state, state.nodes()), name, value)
