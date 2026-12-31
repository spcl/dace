# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Symbolic execution of a control-flow region over z3 bitvectors.

:mod:`~dace.transformation.passes.analysis.smt_body` runs ONE tasklet body. A loop body after canonicalization is
a region: tasklets in states, scalars passed between them through access nodes, symbols assigned on interstate
edges, branches as :class:`~dace.sdfg.state.ConditionalBlock` and short constant-trip loops. This module runs the
step slice of such a region in program order, with C semantics on the containers' own types, and returns the value
of every scalar and symbol the slice assigns.

Every value is a :class:`~dace.transformation.passes.analysis.smt_body.CInt` of the container's type, every operation
runs at the type C++ gives it, and every write converts to the type written, as the generated code does. Three kinds
of input stand in the term:

- names in the caller's environment, such as a carried state;
- a read of an array element, one variable per distinct subset (``data[_loop_it_0]``), which is how a step's
  per-iteration data enters;
- any other symbol or scalar the region reads before writing, one variable per name: loop-invariant parameters
  such as a CRC polynomial.

Anything else, from a map to a write into an array, makes the region unsupported and the encoder returns
``None``. Refusing is always a correct answer for an oracle.
"""

import ast
from collections.abc import Mapping
from typing import Any

import numpy

from dace import data, dtypes
from dace.memlet import Memlet
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.sdfg import InterstateEdge
from dace.sdfg.state import (
    ConditionalBlock,
    ControlFlowBlock,
    ControlFlowRegion,
    LoopRegion,
    SDFGState,
    StateSubgraphView,
)
from dace.transformation.passes.analysis import loop_analysis, smt_body
from dace.transformation.passes.analysis.array_facts import scalar_like
from dace.transformation.passes.analysis.finite_state import StepSlice, step_dataflow

#: Longest constant-trip loop the encoder unrolls.
UNROLL_LIMIT = 64


def value_type(arrays: Mapping[str, data.Data], symbols: Mapping[str, Any], name: str) -> tuple[int, bool] | None:
    """``(bits, signed)`` of the integer container or symbol ``name``, else ``None``."""
    dtype = arrays[name].dtype if name in arrays else symbols.get(name)
    if dtype is None or not numpy.issubdtype(dtype.type, numpy.integer):
        return None
    return dtype.bytes * 8, bool(numpy.issubdtype(dtype.type, numpy.signedinteger))


class RegionEncoder:
    """Runs the ``step`` slice of regions of ``loop`` symbolically, on the graph itself; see the module docstring.

    :ivar arrays: the containers of the slice; a name outside it is unsupported.
    :ivar inputs: every input the encoder created for an array read or a parameter, by its key, as a term of the
                  input's type.
    :ivar raw: the free variable under each input.
    """

    def __init__(self, loop: LoopRegion, step: StepSlice):
        sdfg = loop.sdfg
        self.values = step.values
        self.arrays = {
            name: sdfg.arrays[name] for name in step.tables | (step.values & sdfg.arrays.keys()) if name in sdfg.arrays
        }
        self.symbols = {loop.loop_variable: dtypes.int64, **sdfg.symbols}
        self.iterate = loop.loop_variable
        self.width = smt_body.DEFAULT_WIDTH
        self.slices: dict[SDFGState, StateSubgraphView] = {}
        self.inputs: dict[str, Any] = {}
        self.raw: dict[str, Any] = {}

    def variable(self, key: str, name: str) -> smt_body.CInt | None:
        """The input variable for ``key``, of the type of container or symbol ``name``. A value of the step has none:
        reading one before it is assigned reads what an earlier iteration or branch left."""
        if name in self.values:
            return None
        kind = value_type(self.arrays, self.symbols, name)
        if kind is None:
            return None
        if key not in self.inputs:
            self.raw[key] = smt_body.bitvec(key, self.width)
            self.inputs[key] = smt_body.CInt(smt_body.fit(self.raw[key], *kind, self.width), *kind)
        return self.inputs[key]

    def data_variables(self) -> list[Any]:
        """The free variables of the array element reads, which vary per iteration; the rest are parameters."""
        return [variable for key, variable in self.raw.items() if "[" in key]

    def is_value(self, name: str) -> bool:
        """Whether ``name`` is an integer symbol or scalar, as opposed to an array or a function."""
        desc = self.arrays.get(name)
        return value_type(self.arrays, self.symbols, name) is not None and (desc is None or scalar_like(desc))

    def is_input_index(self, index: str, env: dict[str, Any]) -> bool:
        """Whether an element read at ``index`` is an input: its index names only the loop variable and values
        the region does not compute. A read indexed by a computed value (``table[state]``) is a function of that
        value, not a free variable, and the encoder does not model it."""
        used = {node.id for node in ast.walk(ast.parse(index)) if isinstance(node, ast.Name)}
        return not (used & (set(env) - {self.iterate}))

    def bind_names(self, tree: ast.AST, env: dict[str, Any]) -> dict[str, Any] | None:
        """``env`` extended with a variable per subscripted read and per name ``tree`` reads that ``env`` lacks."""
        env = dict(env)
        for node in ast.walk(tree):
            if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
                if not self.is_input_index(ast.unparse(node.slice), env):
                    return None
                key = ast.unparse(node)
                term = self.variable(key, node.value.id)
                if term is None:
                    return None
                env[key] = term
            elif isinstance(node, ast.Name) and node.id not in env and self.is_value(node.id):
                term = self.variable(node.id, node.id)
                if term is None:
                    return None
                env[node.id] = term
        return env

    def expression(self, text: str, env: dict[str, Any]) -> Any | None:
        """The typed value of the Python expression ``text``; subscripted reads become input variables."""
        tree = ast.parse(text, mode="eval")
        bound = self.bind_names(tree, env)
        if bound is None:
            return None
        flat = SubscriptsToNames().visit(tree)
        return smt_body.encode_expr(flat.body, bound, self.width)

    def assign(self, env: dict[str, Any], name: str, term: Any) -> dict[str, Any] | None:
        kind = value_type(self.arrays, self.symbols, name)
        if kind is None:
            return None
        return {**env, name: smt_body.convert(term, *kind, self.width)}

    def edge(self, env: dict[str, Any], edge: InterstateEdge) -> dict[str, Any] | None:
        """``env`` after the slice's assignments on ``edge``, run in order as the generated code runs them."""
        for name, rhs in edge.assignments.items():
            if name not in self.values:
                continue
            term = self.expression(rhs, env)
            assigned = None if term is None else self.assign(env, name, term)
            if assigned is None:
                return None
            env = assigned
        return env

    def read(
        self,
        state: StateSubgraphView,
        edge: MultiConnectorEdge[Memlet],
        env: dict[str, Any],
        name: str | None = None,
    ) -> Any | None:
        """The value an edge into a tasklet or copy carries."""
        name = edge.data.data if name is None else name
        desc = self.arrays.get(name)
        if desc is None or edge.data.is_empty():
            return None
        if scalar_like(desc):
            return env[name] if name in env else self.variable(name, name)
        subset = edge.data.get_src_subset(edge, state.graph)  # type: ignore[arg-type]  # the graph of a state view is its state
        if not self.is_input_index(str(subset), env):
            return None
        return self.variable(f"{name}[{subset}]", name)

    def state(self, state: SDFGState, env: dict[str, Any]) -> dict[str, Any] | None:
        """``env`` after the tasklets and scalar copies of the slice of ``state``, in topological order."""
        if state not in self.slices:
            self.slices[state] = StateSubgraphView(state, step_dataflow(state, self.values))
        view = self.slices[state]
        for node in sdutil.dfs_topological_sort(view):
            if isinstance(node, nodes.AccessNode):
                desc = self.arrays.get(node.data)
                if (desc is None or not scalar_like(desc)) and view.in_degree(node) > 0:
                    return None
                for edge in view.in_edges(node):
                    if isinstance(edge.src, nodes.AccessNode):
                        value = self.read(view, edge, env, name=edge.src.data)  # type: ignore[arg-type]  # views keep connectors
                        assigned = None if value is None else self.assign(env, node.data, value)
                        if assigned is None:
                            return None
                        env = assigned
                continue
            if not isinstance(node, nodes.Tasklet) or node.code.language is not dtypes.Language.Python:
                return None
            after_tasklet = self.tasklet(view, node, env)
            if after_tasklet is None:
                return None
            env = after_tasklet
        return env

    def connector_type(self, dtype: dtypes.typeclass | None, name: str) -> tuple[int, bool] | None:
        """The integer type of a connector: its own ``dtype``, or that of the container ``name`` behind it."""
        if dtype is None or dtype.type is None:
            return value_type(self.arrays, self.symbols, name)
        return value_type({}, {name: dtype}, name)

    def tasklet(self, state: StateSubgraphView, tasklet: nodes.Tasklet, env: dict[str, Any]) -> dict[str, Any] | None:
        inner: dict[str, Any] = {}
        in_edges: list[MultiConnectorEdge[Memlet]] = state.in_edges(tasklet)  # type: ignore[assignment]  # views keep connectors
        for edge in in_edges:
            if edge.dst_conn is None:
                continue  # an ordering edge
            value = self.read(state, edge, env)
            kind = self.connector_type(tasklet.in_connectors[edge.dst_conn], edge.data.data)
            if value is None or kind is None:
                return None
            inner[edge.dst_conn] = smt_body.convert(value, *kind, self.width)
        out_edges: list[MultiConnectorEdge[Memlet]] = state.out_edges(tasklet)  # type: ignore[assignment]  # views keep connectors
        types: dict[str, tuple[int, bool]] = {}
        for edge in out_edges:
            kind = self.connector_type(tasklet.out_connectors[edge.src_conn], edge.data.data)
            if kind is None:
                return None
            types[edge.src_conn] = kind
        code = tasklet.code.as_string
        # A symbol of the step holds its current value; the parameters and element reads are inputs
        symbols = {name: env[name] for name in tasklet.free_symbols if name in env}
        bound = self.bind_names(ast.parse(code), {**symbols, **inner})
        after = None if bound is None else smt_body.encode_body(code, bound, self.width, types)
        if after is None:
            return None
        for edge in out_edges:
            if edge.src_conn not in after:
                return None
            assigned = self.assign(env, edge.data.data, after[edge.src_conn])
            if assigned is None:
                return None
            env = assigned
        return env

    def block(self, block: ControlFlowBlock, env: dict[str, Any]) -> dict[str, Any] | None:
        if isinstance(block, SDFGState):
            return self.state(block, env)
        if isinstance(block, ConditionalBlock):
            return self.conditional(block, env)
        if isinstance(block, LoopRegion):
            return self.unrolled(block, env)
        return None

    def conditional(self, block: ConditionalBlock, env: dict[str, Any]) -> dict[str, Any] | None:
        """``env`` after the branch the conditions pick, as one term per name."""
        branches = []
        for condition, branch in block.branches:
            test = None if condition is None else self.expression(condition.as_string, env)
            after = self.region(branch, env)
            if after is None or (condition is not None and test is None):
                return None
            branches.append((test, after))
        if not branches or branches[-1][0] is not None:
            branches.append((None, env))
        merged = branches[-1][1]
        for test, after in reversed(branches[:-1]):
            both = smt_body.merge_branches(smt_body.truth(test), after, merged)
            if both is None:
                return None
            merged = both
        return merged

    def unrolled(self, loop: LoopRegion, env: dict[str, Any]) -> dict[str, Any] | None:
        """``env`` after a loop with constant bounds and stride, run iteration by iteration."""
        start, end = loop_analysis.get_init_assignment(loop), loop_analysis.get_loop_end(loop)
        stride = loop_analysis.get_loop_stride(loop)
        if start is None or end is None or stride is None:
            return None
        try:
            first, last, step = int(start), int(end), int(stride)  # type: ignore[arg-type]  # TypeError for a symbolic bound is handled
        except TypeError:
            return None
        trips = range(first, last + 1, step) if step > 0 else range(first, last - 1, step)
        if step == 0 or len(trips) > UNROLL_LIMIT:
            return None
        for value in trips:
            # a loop variable is a scope symbol: the SDFG declares no type for it
            iterate = smt_body.CInt(smt_body.constant(value, self.width), 64, True)
            after_iteration = self.region(loop, {**env, loop.loop_variable: iterate})
            if after_iteration is None:
                return None
            env = after_iteration
        return env

    def region(self, region: ControlFlowRegion, env: dict[str, Any]) -> dict[str, Any] | None:
        """``env`` after ``region``, whose blocks must run one after the other on unconditional edges."""
        block = region.start_block
        while True:
            after_block = self.block(block, env)
            if after_block is None:
                return None
            env = after_block
            edges = region.out_edges(block)
            if not edges:
                return env
            if len(edges) != 1 or not edges[0].data.is_unconditional():
                return None
            after_edge = self.edge(env, edges[0].data)
            if after_edge is None:
                return None
            env = after_edge
            block = edges[0].dst


class SubscriptsToNames(ast.NodeTransformer):
    """Replaces every subscripted read by a name equal to its source text, the key the encoder binds it under."""

    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        return ast.copy_location(ast.Name(id=ast.unparse(node), ctx=ast.Load()), node)
