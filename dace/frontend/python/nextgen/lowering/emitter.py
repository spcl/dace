# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Schedule tree emitter, through which lowering rules add nodes. Unexpected types of nodes are a bug and raise an error.
"""

import itertools
import warnings
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

from dace import dtypes, subsets, symbolic
from dace.frontend.python.common import CallbackNotAllowedError, KeptArrayWarning
from dace.frontend.python.nextgen.common import TreeVerificationError, UnsupportedFeatureError
from dace.frontend.python.nextgen.semantics.aliases import AliasRegistry
from dace.frontend.python.nextgen.semantics.revisions import Observed, Revision, observed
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
        tn.PythonCallbackNode,
        tn.RaiseNode,
        tn.FunctionCallScope,
        tn.NamedRegionScope,
        tn.SDFGCallNode,
        tn.AllocNode,
    }
)


def _convert_modulo(code: CodeBlock | None) -> CodeBlock | None:
    """Converts Python's ``%`` operator, which differs from the C operator that SDFGs use for negative numbers."""
    if code is None or code.language != dtypes.Language.Python or "%" not in code.as_string:
        return code
    return CodeBlock([ModuloConverter().visit(statement) for statement in code.code])


def _to_sdfg_semantics(node: tn.ScheduleTreeNode) -> None:
    """
    Converts the code of a node to the semantics of SDFGs in place. Callbacks do not change, as they run in Python.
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


class TreeEmitter(Observed):
    """Appends frontend-legal nodes to the current scope of a schedule tree."""

    _unrecorded = frozenset({"root", "location", "_scope_stack"})  # Scopes are left on every path

    def __init__(
        self, root: tn.ScheduleTreeRoot, revision: Revision | None = None, aliases: AliasRegistry | None = None
    ):
        """
        :param root: The tree.
        :param revision: Records the changes of the context and the emitter, or None if nothing can be discarded.
        :param aliases: The registry in which the emitter records views and references.
        """
        self.revision = revision or Revision()
        root.callback_mapping = observed(self.revision, root.callback_mapping)
        self.root = root
        self.aliases = aliases if aliases is not None else AliasRegistry(self.revision)
        self._scope_stack: list[tn.ScheduleTreeScope] = [root]
        #: The innermost dataflow scope in which each container was created, if any
        self.created_in: dict[str, tn.DataflowScope] = {}
        #: The original container and the order of its dimensions for each view that is a transposition
        self.transposed_views: dict[str, tuple[str, list[int]]] = {}
        #: The location of the current statement, which nodes and messages refer to
        self.location: dtypes.DebugInfo | None = None
        self._warnings: list[str] = []
        #: Calls that may keep an array of the program, and one consequence each (see :meth:`report_kept`)
        self._kept: list[tuple[Any, str]] = []
        #: Keys of ``AliasRegistry.received`` that stand for arrays of called SDFGs
        self.nested_kept: list[str] = []
        self._rejected_callbacks: list[str] = []

    @property
    def views(self) -> dict[str, Memlet]:
        """The part of another container that each view refers to."""
        return self.aliases.views

    @property
    def current_scope(self) -> tn.ScheduleTreeScope:
        return self._scope_stack[-1]

    @property
    def in_dataflow_scope(self) -> bool:
        """Whether the current scope is in a map or consume scope, where interstate edges cannot be used."""
        return any(isinstance(scope, tn.DataflowScope) for scope in self._scope_stack)

    @property
    def enclosing_map_params(self) -> list[str]:
        """The parameters of all surrounding maps, starting with the outermost one."""
        params: list[str] = []
        for scope in self._scope_stack:
            if isinstance(scope, tn.MapScope):
                params.extend(scope.node.map.params)
        return params

    def emit(self, node: tn.ScheduleTreeNode) -> tn.ScheduleTreeNode:
        """
        Appends a node to the current scope.

        :raises TreeVerificationError: If the frontend may not create this type of node.
        """
        if type(node) not in FRONTEND_LEGAL_NODES:
            raise TreeVerificationError(
                f"Attempted to emit non-frontend-legal node type {type(node).__name__}. "
                "This is a frontend bug: statements must lower to semantic nodes or "
                "explicit Python callbacks."
            )
        _to_sdfg_semantics(node)
        node.program_location = self.location
        if node.underlying_node is not None:
            node.underlying_node.debuginfo = self.location
        if self.aliases.reversed:
            self._reject_reversed_views(node)
        if isinstance(node, tn.ViewNode):
            self.aliases.record_view(node.target, node.memlet)
        elif isinstance(node, tn.RefSetNode):
            self.aliases.record_reference(node.target, node.memlet.data)
        self.current_scope.add_child(node)
        return node

    def _reject_reversed_views(self, node: tn.ScheduleTreeNode) -> None:
        """
        Raises an error if generated code would contain a view that only exists in the frontend, so that the interpreter
        runs the statement with the view of NumPy.
        """
        names = {getattr(node, "target", None)}
        if isinstance(node, tn.PythonCodeNode):
            names.update(node.names.values())
        elif isinstance(node, tn.ContainerAccessNode):
            names.update(node.read_containers)
        else:
            names.update(memlet.data for memlet in (*node.own_input_memlets, *node.own_output_memlets))
            for code in node.own_code_blocks:
                names |= code.get_free_symbols()
        invalid = names & self.aliases.reversed.keys()
        if invalid:
            raise UnsupportedFeatureError(
                f'Generated code cannot use the reversed view "{min(invalid)}" here', category="reversed-view"
            )

    @contextmanager
    def scope(self, scope_node: tn.ScheduleTreeScope) -> Iterator[tn.ScheduleTreeScope]:
        """Emits a scope node and makes it the current scope."""
        self.emit(scope_node)
        self._scope_stack.append(scope_node)
        last_container = next(reversed(self.root.containers), None)
        try:
            yield scope_node
        finally:
            self._scope_stack.pop()
            if isinstance(scope_node, tn.DataflowScope):
                for name in itertools.takewhile(lambda name: name != last_container, reversed(self.root.containers)):
                    self.created_in.setdefault(name, scope_node)
                for name in self.nested_kept:
                    self.created_in.setdefault(name, scope_node)

    @contextmanager
    def continued_scope(self, scope_node: tn.ScheduleTreeScope) -> Iterator[None]:
        """Makes a scope that was emitted before the current scope again, to append nodes to it."""
        self._scope_stack.append(scope_node)
        try:
            yield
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
        schedule: dtypes.ScheduleType = dtypes.ScheduleType.Default,
    ) -> None:
        """
        Emits a map that contains one tasklet.

        :param label: The name of the tasklet.
        :param ranges: The range of each map parameter.
        :param code: The code of the tasklet.
        :param in_memlets: The input memlets of the tasklet by connector.
        :param out_memlets: The output memlets of the tasklet by connector.
        :param map_label: The name of the map, which is the name of the tasklet by default.
        :param schedule: How the map runs, which is ``Sequential`` if the order of its iterations matters.
        """
        map_ = nodes.Map(map_label or label, list(ranges), subsets.Range(list(ranges.values())), schedule=schedule)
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

    def warn(self, message: str) -> None:
        """Adds a warning about the emitted code, which is shown at the end unless the code is discarded."""
        self._warnings.append(message)

    def report_kept(self, kept: Any, consequence: str) -> None:
        """
        Adds a consequence of a call that may keep an array of the program, which is reported at the end unless the code
        is discarded. There is one warning for each call and array, with all consequences.

        :param kept: The call and the array (``mechanisms.kept_arrays.KeptArray``).
        :param consequence: What the program does differently.
        """
        self._kept.append((kept, consequence))

    @property
    def kept_reports(self) -> int:
        """The number of consequences that :meth:`report_kept` added."""
        return len(self._kept)

    def discard_kept_reports(self, count: int) -> None:
        """Removes all but the first consequences, because the code that has them could not be created."""
        del self._kept[count:]

    def show_warnings(self, reported: set[Any]) -> None:
        """
        Shows each warning once.

        :param reported: The warnings, and the calls (``KeptArray``) with a warning, that were already shown when the program
            was converted before, if it is converted again after a late failure. New ones are added.
        """
        for message in dict.fromkeys(self._warnings):
            if message not in reported:
                warnings.warn(message)
                reported.add(message)  # Not if the user turned the warning into an error
        consequences: dict[Any, list[str]] = {}
        for kept, consequence in self._kept:
            consequences.setdefault(kept, []).append(consequence)
        for kept, each in consequences.items():
            if kept not in reported:
                warnings.warn(kept.message(each), KeptArrayWarning)
                reported.add(kept)

    def reject_callback(self, program: str, description: str) -> None:
        """
        Records a callback that is not allowed, which is an error at the end unless the code is discarded.

        :param program: The name of the program that does not allow callbacks.
        :param description: What the callback runs, and why.
        """
        self._rejected_callbacks.append(
            f'Program "{program}" was created with no_callbacks=True, but needs a callback to the Python interpreter '
            f"{description}"
        )

    def raise_rejected_callbacks(self) -> None:
        """
        Reports the callbacks that are not allowed.

        :raises CallbackNotAllowedError: If there are any.
        """
        if self._rejected_callbacks:
            raise CallbackNotAllowedError("\n".join(dict.fromkeys(self._rejected_callbacks)))

    @property
    def position(self) -> int:
        """The number of nodes in the current scope."""
        return len(self.current_scope.children)

    def discard_nodes(self, position: int) -> None:
        """Removes the nodes at the end of the current scope. Only transactions should use this method."""
        del self.current_scope.children[position:]
