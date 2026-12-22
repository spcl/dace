# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Closed schedule-tree emitter for the next-generation Python frontend.

The emitter is the only way lowering rules add nodes to the tree, and it only
accepts the *frontend-legal* subset of schedule tree node types. In
particular, :class:`~dace.sdfg.analysis.schedule_tree.treenodes.StatementNode`
is not legal: a statement either lowers to a semantic node or becomes a fully
specified :class:`PythonCallbackNode`. Attempting to emit anything else is an
immediate frontend bug, not a runtime warning.
"""

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

from dace import dtypes, subsets, symbolic
from dace.frontend.python.nextgen.common import TreeVerificationError
from dace.frontend.python.preprocessing import ModuloConverter
from dace.memlet import Memlet
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.analysis.schedule_tree import treenodes as tn
from dace.sdfg.sdfg import InterstateEdge

#: Schedule tree node types the frontend is allowed to produce.
FRONTEND_LEGAL_NODES: frozenset[type[tn.ScheduleTreeNode]] = frozenset(
    {
        tn.TaskletNode,
        tn.LibraryCall,
        tn.ReplacementCallNode,
        tn.CopyNode,
        tn.ViewNode,
        tn.RefSetNode,
        tn.AssignNode,
        tn.DynScopeCopyNode,
        tn.MapScope,
        tn.ConsumeScope,
        tn.LoopScope,
        tn.ForScope,
        tn.WhileScope,
        tn.IfScope,
        tn.ElifScope,
        tn.ElseScope,
        tn.BreakNode,
        tn.ContinueNode,
        tn.ReturnNode,
        tn.RaiseNode,
        tn.PythonCallbackNode,
        tn.ReassignExternalNode,
        tn.FunctionCallScope,
        tn.NamedRegionScope,
        tn.SDFGCallNode,
    }
)


def _convert_modulo(code: CodeBlock | None) -> CodeBlock | None:
    """Convert Python's ``%`` in emitted code, as a bare ``%`` in an SDFG is C's."""
    if code is None or code.language != dtypes.Language.Python or "%" not in code.as_string:
        return code
    return CodeBlock([ModuloConverter().visit(statement) for statement in code.code])


def _to_sdfg_semantics(node: tn.ScheduleTreeNode) -> None:
    """
    Give the code of a node the semantics of code in an SDFG, in-place. Callbacks are exempt, as they run in Python.
    """
    if isinstance(node, tn.TaskletNode):
        if isinstance(node.node, nodes.Tasklet):
            node.node.code = _convert_modulo(node.node.code)
    elif isinstance(node, tn.AssignNode):
        node.value = _convert_modulo(node.value)
        node.edge.assignments = {
            name: _convert_modulo(CodeBlock(value)).as_string if "%" in str(value) else value
            for name, value in node.edge.assignments.items()
        }
    elif isinstance(node, (tn.IfScope, tn.ElifScope)):
        node.condition = _convert_modulo(node.condition)
    elif isinstance(node, tn.LoopScope):
        node.loop.loop_condition = _convert_modulo(node.loop.loop_condition)
        node.loop.init_statement = _convert_modulo(node.loop.init_statement)
        node.loop.update_statement = _convert_modulo(node.loop.update_statement)
    elif isinstance(node, tn.ConsumeScope):
        node.node.consume.condition = _convert_modulo(node.node.consume.condition)


class TreeEmitter:
    """Appends frontend-legal nodes to the current scope of a schedule tree."""

    def __init__(self, root: tn.ScheduleTreeRoot):
        self.root = root
        self._scope_stack: list[tn.ScheduleTreeScope] = [root]
        self.views: dict[str, Memlet] = {}  #: The part of another container that each view refers to

    @property
    def current_scope(self) -> tn.ScheduleTreeScope:
        return self._scope_stack[-1]

    @property
    def in_dataflow_scope(self) -> bool:
        """Whether emission currently targets (a descendant of) a dataflow
        scope (map/consume), where interstate mechanisms like scalar-to-symbol
        promotion cannot apply."""
        return any(isinstance(scope, tn.DataflowScope) for scope in self._scope_stack)

    @property
    def enclosing_map_params(self) -> list[str]:
        """The parameters of every map scope currently on the emission stack,
        outermost first. A write whose subset does not vary with all of these
        is executed concurrently by several iterations."""
        params: list[str] = []
        for scope in self._scope_stack:
            if isinstance(scope, tn.MapScope):
                params.extend(scope.node.map.params)
        return params

    def emit(self, node: tn.ScheduleTreeNode) -> tn.ScheduleTreeNode:
        """
        Append a node to the current scope.

        :raises TreeVerificationError: If the node type is not frontend-legal.
        """
        if type(node) not in FRONTEND_LEGAL_NODES:
            raise TreeVerificationError(
                f"Attempted to emit non-frontend-legal node type {type(node).__name__}. "
                "This is a frontend bug: statements must lower to semantic nodes or "
                "explicit Python callbacks."
            )
        _to_sdfg_semantics(node)
        if isinstance(node, tn.ViewNode):
            self.views[node.target] = node.memlet
        self.current_scope.add_child(node)
        return node

    @contextmanager
    def scope(self, scope_node: tn.ScheduleTreeScope) -> Iterator[tn.ScheduleTreeScope]:
        """Emit a scope node and make it the current emission target."""
        self.emit(scope_node)
        self._scope_stack.append(scope_node)
        try:
            yield scope_node
        finally:
            self._scope_stack.pop()

    def emit_tasklet(
        self, label: str, code: str, in_memlets: dict[str, Memlet], out_memlets: dict[str, Memlet]
    ) -> tn.ScheduleTreeNode:
        """Emits a tasklet whose connectors are the keys of the given memlets."""
        tasklet = nodes.Tasklet(label, set(in_memlets), set(out_memlets), code)
        return self.emit(tn.TaskletNode(node=tasklet, in_memlets=in_memlets, out_memlets=out_memlets))

    def emit_mapped_tasklet(
        self,
        label: str,
        ranges: Mapping[str, tuple[Any, Any, Any]],
        code: str,
        in_memlets: dict[str, Memlet],
        out_memlets: dict[str, Memlet],
        map_label: str | None = None,
    ) -> None:
        """
        Emits a map that contains one tasklet.

        :param label: The name of the tasklet.
        :param ranges: The range of each map parameter.
        :param code: The code of the tasklet.
        :param in_memlets: The input memlets of the tasklet by connector.
        :param out_memlets: The output memlets of the tasklet by connector.
        :param map_label: The name of the map, which is the name of the tasklet by default.
        """
        map_ = nodes.Map(map_label or label, list(ranges), subsets.Range(list(ranges.values())))
        with self.scope(tn.MapScope(node=nodes.MapEntry(map_), children=[])):
            self.emit_tasklet(label, code, in_memlets, out_memlets)

    def emit_view(self, target: str, source: str, memlet: Memlet | None = None) -> None:
        """
        Emits a view.

        :param target: The name of the view.
        :param source: The name of the container that it refers to.
        :param memlet: The part of the container that it refers to, or None for all of it.
        """
        source_descriptor, view_descriptor = self.root.containers[source], self.root.containers[target]
        if memlet is None:
            memlet = Memlet.from_array(source, source_descriptor)
        self.emit(tn.ViewNode(target, source, memlet, src_desc=source_descriptor, view_desc=view_descriptor))

    def define_symbol(self, name: str, expression: str, dtype: dtypes.typeclass | None = None) -> None:
        """
        Assigns a symbol, which can be used in shapes and ranges, from an expression that is evaluated at this point.

        :param name: The name of the symbol.
        :param expression: The expression, which can read containers.
        :param dtype: The type of the symbol, or None if the program already contains it.
        """
        if dtype is not None:
            self.root.symbols[name] = symbolic.symbol(name, dtype)
        edge = InterstateEdge(assignments={name: expression})
        self.emit(tn.AssignNode(name=name, value=CodeBlock(expression), edge=edge))

    def checkpoint(self) -> int:
        """A rollback mark for the current scope (see :meth:`rollback`)."""
        return len(self.current_scope.children)

    def rollback(self, mark: int) -> None:
        """
        Discard every node emitted into the current scope since ``mark`` was
        taken. Used by rules that must retract partially emitted structures
        (e.g., an if-chain whose join cannot be merged) before falling back to
        a callback. Containers registered meanwhile stay in the repository;
        orphaned containers are harmless.
        """
        del self.current_scope.children[mark:]
