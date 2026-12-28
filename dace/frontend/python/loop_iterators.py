# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Values of ``for`` loop iterators that a program reads outside the loop, or changes in it.

Each iterator name of a program has one scalar, its iterator variable. Every loop with that iterator writes the
variable at the start of an iteration. Variables that nothing reads are removed after parsing.
"""

import ast
from dataclasses import dataclass, field

from dace import data, dtypes
from dace.frontend.python import astutils
from dace.memlet import Memlet
from dace.sdfg import SDFG, SDFGState, nodes
from dace.sdfg.state import AbstractControlFlowRegion, LoopRegion


def is_range_loop(node: ast.For) -> bool:
    """Whether a ``for`` loop iterates over ``range``, and not over a map."""
    return isinstance(node.iter, ast.Call) and astutils.rname(node.iter) == "range"


def rebinds(body: list[ast.stmt], name: str) -> bool:
    """Whether the statements assign ``name``, for example as the iterator of an inner loop. Maps bind only their own
    scope."""
    found = [node for stmt in body for node in ast.walk(stmt)]
    map_targets = {
        id(target)
        for node in found
        if isinstance(node, ast.For) and not is_range_loop(node)
        for target in ast.walk(node.target)
    }
    return any(
        isinstance(node, ast.Name)
        and isinstance(node.ctx, ast.Store)
        and node.id == name
        and id(node) not in map_targets
        for node in found
    )


def tasklet_local_names(tasklet: ast.AST) -> set[str]:
    """The names a tasklet binds: its connectors and the names it assigns."""
    names = {node.id for node in ast.walk(tasklet) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)}
    for node in ast.walk(tasklet):
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.LShift, ast.RShift)):
            names |= {side.id for side in (node.left, node.right) if isinstance(side, ast.Name)}
    return names


@dataclass
class IteratorVariables:
    """The iterator variables of one program or map body.

    :param sdfg: The SDFG that holds the variables.
    :param variables: The Python variables of the program, by name. The parser and this class both update them.
    :param names: What an iterator name means at the current statement: a loop symbol or a scalar.
    """

    sdfg: SDFG
    variables: dict[str, str]
    names: dict[str, str]
    #: The variables that no assignment of the program made
    created: set[str] = field(default_factory=set)
    #: What loops add to keep each variable up to date
    updates: dict[str, list[tuple[SDFGState, list[nodes.Node]]]] = field(default_factory=dict)

    def reusable(self, name: str) -> str | None:
        """The scalar of the Python variable ``name``, if a loop can write it. Another variable may share it."""
        current = self.variables.get(name)
        if current not in self.sdfg.arrays or list(self.variables.values()).count(current) > 1:
            return None
        desc = self.sdfg.arrays[current]
        return current if isinstance(desc, data.Scalar) and desc.transient else None

    def declare(self, name: str, dtype: dtypes.typeclass) -> str:
        """The iterator variable of ``name``, wide enough for ``dtype``."""
        variable = self.reusable(name)
        if variable is None:
            variable, _ = self.sdfg.add_scalar(f"{name}_value", dtype, transient=True, find_new_name=True)
            self.created.add(variable)
        else:
            self.widen(variable, dtype)
        self.updates.setdefault(variable, [])
        return variable

    def widen(self, variable: str, dtype: dtypes.typeclass) -> None:
        """Widens the type of a variable so that it also holds values of ``dtype``."""
        desc = self.sdfg.arrays[variable]
        desc.dtype = dtypes.result_type_of(desc.dtype, dtype)

    def write_symbol(self, loop: LoopRegion, start: SDFGState, symbol: str, variable: str) -> None:
        """Writes the iterator of a loop to its variable at the start of each iteration.

        :param loop: The loop.
        :param start: The first state of its body.
        :param symbol: The symbol the loop iterates with.
        :param variable: The iterator variable.
        """
        if start.number_of_nodes() > 0:
            start = loop.add_state_before(start, f"write_{variable}", is_start_block=True)
        self.write_value(start, symbol, variable)

    def write_value(self, state: SDFGState, value: str, variable: str) -> None:
        """Writes the value of an expression over symbols and constants to a variable."""
        tasklet = state.add_tasklet(f"write_{variable}", {}, {"out"}, f"out = {value}")
        target = state.add_write(variable)
        state.add_edge(tasklet, "out", target, None, Memlet(data=variable, subset="0"))
        self.updates[variable].append((state, [tasklet, target]))

    def copy_scalar(self, state: SDFGState, source: str, variable: str) -> None:
        """Copies a scalar to a variable."""
        read, write = state.add_read(source), state.add_write(variable)
        state.add_nedge(read, write, Memlet(data=source, subset="0"))
        self.updates[variable].append((state, [read, write]))

    def bind(self, name: str, meaning: str) -> None:
        """Makes ``name`` mean a loop symbol or a scalar from now on."""
        self.names[name] = meaning
        if meaning in self.sdfg.arrays:
            self.variables[name] = meaning
        else:
            self.variables.pop(name, None)

    def assign(self, name: str, dtype: dtypes.typeclass | None) -> None:
        """Prepares an assignment to ``name``. A value that is no integer scalar (``dtype``) needs a new variable."""
        variable = self.variables.get(name)
        if variable not in self.created:
            return
        if dtype in dtypes.INTEGER_TYPES:
            self.widen(variable, dtype)
        else:
            del self.variables[name], self.names[name]

    def remove_unread(self) -> None:
        """Removes the updates of variables that nothing reads, and the variables that only loops made."""
        if not self.updates:
            return
        read = read_names(self.sdfg)
        for variable in [variable for variable in self.updates if variable not in read]:
            for state, added in self.updates[variable]:
                state.remove_nodes_from(added)
        written = {node.data for state in self.sdfg.states() for node in state.data_nodes()}
        for variable in sorted(self.created - read - written):
            for name in [name for name, meaning in self.variables.items() if meaning == variable]:
                del self.variables[name]
            self.sdfg.remove_data(variable, validate=False)


def read_names(sdfg: SDFG) -> set[str]:
    """The containers an SDFG reads, and the names its expressions use."""
    names: set[str] = set()
    for block in sdfg.all_control_flow_blocks():
        in_state = isinstance(block, SDFGState)
        names |= block.used_symbols(all_symbols=True, with_contents=in_state)
        if in_state:
            names |= {node.data for node in block.data_nodes() if block.out_degree(node) > 0}
    for edge in sdfg.all_interstate_edges():
        names |= edge.data.free_symbols
    return names


def enclosing_iterators(region: AbstractControlFlowRegion | None) -> set[str]:
    """The iterators of the loops around, and including, a region."""
    names: set[str] = set()
    while region is not None:
        if isinstance(region, LoopRegion) and region.loop_variable:
            names.add(region.loop_variable)
        region = region.parent_graph
    return names
