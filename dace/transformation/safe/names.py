# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Safe changes to the names of a program.

* :func:`rename_container` and :func:`rename_symbol` give a name that only the SDFG itself knows a new spelling, in
  every place at which it occurs;
* :func:`substitute_definition` puts the value that an edge between blocks assigns to a symbol in the place of the
  symbol, in the state that the edge leads to;
* :func:`remove_assignment` takes an assignment that nothing reads off its edge;
* :func:`assign_to_new_symbol` gives the value that an edge assigns a symbol of its own, which the state that the
  edge leads to reads;
* :func:`move_assignment_before_state` moves an assignment from the edge behind a state to the edge before it;
* :func:`substitute_in_dataflow` is what the latter and the changes of map parameters share: it puts an expression
  in the place of a name in a part of a state, and refuses wherever the name or the expression may mean something
  else.
"""

import networkx
import sympy

from dace import SDFG, InterstateEdge, SDFGState, data, dtypes, journal, properties, symbolic
from dace.sdfg import graph, nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.state import ControlFlowRegion, LoopRegion, StateSubgraphView
from dace.transformation.refusal import Refusal
from dace.transformation.safe import occurrences
from dace.transformation.safe.composition import atom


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


@atom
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


@atom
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


def entered_through_one_edge(region: ControlFlowRegion, state: SDFGState) -> bool:
    """
    Tells whether a state is only ever entered over its one incoming edge.

    :param region: The control flow region of the state.
    :param state: The state.
    :return: True if the state has one incoming edge and the region does not begin with it; False also if the
             region does not say where it begins.
    """
    if region.in_degree(state) != 1:
        return False
    try:
        return region.start_block is not state
    except ValueError:
        return False


def integer_types_of_symbol(sdfg: SDFG, name: str, visiting: frozenset[str] = frozenset()) -> list[str] | None:
    """
    Finds the integer types that decide the type of a symbol.

    A declared symbol has the type of its declaration. A symbol that is not declared gets the type of the value that
    is assigned to it, which follows from the types of the symbols in that value. It is known to hold an integer,
    in one type, if every assignment to it is an integer polynomial over symbols of the same integer types.

    :param sdfg: The SDFG.
    :param name: The name of the symbol.
    :param visiting: The symbols whose types are being found by the callers, which do not count again.
    :return: The names of the integer types, sorted (none for a symbol that only gets whole numbers), or None if
             the symbol is not known to hold an integer in one type.
    """
    if name in sdfg.symbols:
        declared = sdfg.symbols[name]
        return [declared.to_string()] if declared in dtypes.INT_TYPES else None
    if name in sdfg.arrays or name in sdfg.constants_prop:
        return None
    if any(
        region.loop_variable == name for region in sdfg.all_control_flow_regions() if isinstance(region, LoopRegion)
    ):
        return None
    found: list[str] | None = None
    for edge in sdfg.all_interstate_edges():
        if name not in edge.data.assignments:
            continue
        value = symbolic.pystr_to_symbolic(edge.data.assignments[name])
        if not isinstance(value, sympy.Basic) or not is_integer_polynomial(value):
            return None
        types: set[str] = set()
        for other in occurrences.names_in_expression(value):
            if other == name or other in visiting:
                continue
            of_other = integer_types_of_symbol(sdfg, other, visiting | {name})
            if of_other is None:
                return None
            types.update(of_other)
        if found is not None and found != sorted(types):
            return None
        found = sorted(types)
    return found


@atom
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
    that gives the same number in that type: an integer polynomial of symbols of the type of the symbol. A symbol
    that is not declared has the type of what is assigned to it; every assignment to it must then be such a
    polynomial, over symbols of the same integer types (:func:`integer_types_of_symbol`).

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
    if not entered_through_one_edge(region, state):
        return Refusal("The edge is not the only way into the state", state)
    sdfg = state.sdfg
    value = symbolic.pystr_to_symbolic(assignments[name])
    if not isinstance(value, sympy.Basic) or not is_integer_polynomial(value):
        return Refusal("The value is not an integer polynomial of symbols", name, value)
    value_names = occurrences.names_in_expression(value)
    if value_names & set(assignments):
        return Refusal("The value depends on a symbol that the same edge assigns", name, sorted(value_names))
    if name in sdfg.symbols:
        if sdfg.symbols[name] not in dtypes.INT_TYPES:
            return Refusal("The symbol is not known to hold an integer", name)
        for other in sorted(value_names):
            if other not in sdfg.symbols or sdfg.symbols[other] != sdfg.symbols[name]:
                return Refusal("The value mentions a name that is not a symbol of the type of the symbol", name, other)
    elif integer_types_of_symbol(sdfg, name) is None:
        return Refusal("The symbol is not known to hold an integer", name)
    return substitute_in_dataflow(state, StateSubgraphView(state, state.nodes()), name, value)


@atom
def remove_assignment(edge: graph.Edge, name: str) -> bool | Refusal:
    """
    Takes the assignment of a symbol off an edge between blocks, if nothing reads the symbol: no state, no
    condition, no other assignment, no loop, no descriptor of a container and no nested SDFG mentions it. What
    remains are places that give the symbol a value, which nothing sees either.

    If the edge held the last mention of the symbol, its declaration goes as well.

    :param edge: The edge between two blocks, which assigns the symbol.
    :param name: The name of the symbol.
    :return: True, or the reason for which the assignment stays.
    :note: An assignment whose value is only read on some ways through the program, and not on those that begin at
           the edge, stays: this looks at the whole SDFG, not at the order of its blocks.
    """
    assignments = edge.data.assignments
    if name not in assignments:
        return Refusal("The edge does not assign the symbol", name, edge)
    sdfg = edge.src.sdfg
    readers = occurrences.uses(sdfg, name)
    if readers:
        return Refusal("The symbol is read", name, *readers[:3])
    journal.touch(assignments)
    del assignments[name]
    definitions = occurrences.uses(sdfg, name, include_definitions=True)
    if all(occurrence.owner is sdfg and occurrence.slot == "symbols" for occurrence in definitions):
        parent_node = sdfg.parent_nsdfg_node
        if name in sdfg.symbols and (parent_node is None or name not in parent_node.symbol_mapping):
            sdfg.remove_symbol(name)
    return True


def may_run_again(edge: graph.Edge) -> bool:
    """
    Tells whether an edge between blocks may be passed more than once while its SDFG runs once.

    :param edge: The edge.
    :return: False if the edge is on no cycle and in no loop, True otherwise.
    """
    region = edge.src.parent_graph
    if networkx.has_path(region.nx, edge.dst, edge.src):
        return True
    block = region
    while not isinstance(block, SDFG):
        if isinstance(block, LoopRegion):
            return True
        parent = block.parent_graph
        if isinstance(parent, ControlFlowRegion) and any(
            networkx.has_path(parent.nx, successor, block) for successor in parent.successors(block)
        ):
            return True
        block = parent
    return False


@atom
def assign_to_new_symbol(edge: graph.Edge, name: str, new_name: str) -> bool | Refusal:
    """
    Lets an edge between blocks assign its value to a new symbol instead of the one it assigned to, and lets the
    state that the edge leads to read the new symbol.

    The edge must be the only way into the state, and nothing but the state may read what the edge assigns: every
    other place that reads the symbol must be on the edge itself, where it reads the value from before the edge.
    Such a place would see the values of earlier passes of the edge (``k = k + 1``), which the old symbol no longer
    gets: the edge must then be one that is passed once at most.

    :param edge: The edge between two blocks, which assigns the symbol.
    :param name: The name of the symbol.
    :param new_name: The name of the new symbol, which must not be in use.
    :return: True, or the reason for which the edge keeps its assignment.
    """
    assignments = edge.data.assignments
    if name not in assignments:
        return Refusal("The edge does not assign the symbol", name, edge)
    state = edge.dst
    if not isinstance(state, SDFGState):
        return Refusal("The edge does not lead to a state", state)
    region = state.parent_graph
    if not entered_through_one_edge(region, state):
        return Refusal("The edge is not the only way into the state", state)
    sdfg = state.sdfg
    if not dtypes.validate_name(new_name) or "." in new_name:
        return Refusal("The new name is not a valid name", new_name)
    for occurrence in occurrences.occurrences(sdfg):
        if occurrence.name == new_name or occurrence.name.startswith(new_name + "."):
            return Refusal("The new name is in use", new_name, occurrence)
    for other_state in sdfg.states():
        for node in other_state.nodes():
            if new_name in node.in_connectors or new_name in node.out_connectors:
                return Refusal("The new name is in use as a connector", new_name, node)
    read_on_edge = False
    for occurrence in occurrences.uses(sdfg, name):
        if occurrence.owner is edge.data:
            read_on_edge = True
        elif occurrence.block is not state or isinstance(occurrence.owner, InterstateEdge):
            return Refusal("The symbol is read outside of the state that the edge leads to", name, occurrence)
    if read_on_edge and may_run_again(edge):
        return Refusal("The edge reads the symbol that it assigns, and may be passed more than once", name, edge)

    if name in sdfg.symbols:
        sdfg.add_symbol(new_name, sdfg.symbols[name])
    renamed = [(new_name if target == name else target, value) for target, value in assignments.items()]
    journal.touch(assignments)
    assignments.clear()
    assignments.update(renamed)
    substituted = substitute_in_dataflow(
        state, StateSubgraphView(state, state.nodes()), name, symbolic.pystr_to_symbolic(new_name)
    )
    if isinstance(substituted, Refusal):
        return substituted
    left = [
        occurrence
        for occurrence in occurrences.occurrences_in_state(state)
        if occurrence.name == name and not occurrence.defines
    ]
    if left:
        return Refusal("The state still reads the symbol after it was given the new one", name, *left[:3])
    return True


@atom
def move_assignment_before_state(edge: graph.Edge, name: str) -> bool | Refusal:
    """
    Moves the assignment of a symbol from the edge behind a state to the edge before the state.

    The state is always entered through the one edge and left through the other, so the assignment is made as
    often as before. It gives the same value earlier if nothing that its value mentions changes in between, and
    nobody sees the difference if nothing reads the symbol in between: not the state, and not the edge behind it,
    whose condition and other assignments read the values from before the edge.

    :param edge: The edge that leaves the state and assigns the symbol. It has no condition.
    :param name: The name of the symbol.
    :return: True, or the reason for which the assignment stays on its edge.
    """
    assignments = edge.data.assignments
    if name not in assignments:
        return Refusal("The edge does not assign the symbol", name, edge)
    state = edge.src
    if not isinstance(state, SDFGState):
        return Refusal("The edge does not leave a state", state)
    region = state.parent_graph
    if region.out_degree(state) != 1 or not edge.data.is_unconditional():
        return Refusal("The edge is not the only way out of the state, or has a condition", state, edge)
    if not entered_through_one_edge(region, state):
        return Refusal("The state is not entered through exactly one edge", state)
    before = region.in_edges(state)[0]
    if before.src is state:
        return Refusal("The state is entered through the edge that leaves it", state)
    if name in before.data.assignments:
        return Refusal("The edge before the state assigns the symbol as well", name, before)
    sdfg = state.sdfg
    value = assignments[name]
    for other in sorted(occurrences.names_in_code(properties.CodeBlock(value))):
        if other in before.data.assignments:
            return Refusal("The edge before the state assigns a symbol that the value mentions", other, before)
        if other in sdfg.symbols or other in sdfg.constants_prop:
            continue
        container = sdfg.arrays.get(other)
        if container is None:
            if integer_types_of_symbol(sdfg, other) is None:
                return Refusal("The value mentions a name that is not known to be a symbol", other)
            continue
        if not isinstance(container, data.Scalar):
            return Refusal("The value mentions a container that is not a scalar", other)
        for node in state.data_nodes():
            if node.data == other or isinstance(node.desc(sdfg), (data.View, data.Reference)):
                return Refusal(
                    "The state uses a container that the value mentions, or one that may share memory with it",
                    other,
                    node,
                )
    for target, expression in assignments.items():
        if target != name and name in occurrences.names_in_code(properties.CodeBlock(expression)):
            return Refusal("Another assignment on the edge reads the symbol", name, target)
    # The assignments of one edge are made one after the other, in no stated order
    for target, expression in before.data.assignments.items():
        if name in occurrences.names_in_code(properties.CodeBlock(expression)):
            return Refusal("An assignment on the edge before the state reads the symbol", name, target)
    for occurrence in occurrences.occurrences_in_state(state):
        if occurrence.name == name and not occurrence.defines:
            return Refusal("The state reads the symbol", name, occurrence)
    journal.touch(assignments)
    del assignments[name]
    journal.touch(before.data.assignments)
    before.data.assignments[name] = value
    return True
