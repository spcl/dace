# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Schedule tree to SDFG conversion of the nodes that only language frontends emit: Python callbacks, deferred replacement
calls, calls to SDFGs, inlined program calls, and returns.
"""

import copy
from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import Any

from dace import data, dtypes, symbolic
from dace.frontend.common import op_repository as oprepo
from dace.frontend.python import nested_call
from dace.frontend.python.common import DaceSyntaxError, DaceUsageError
from dace.memlet import Memlet
from dace.sdfg import nodes
from dace.sdfg.analysis.schedule_tree import treenodes as tn
from dace.sdfg.copying import copy_sdfg
from dace.sdfg.replace import replace_datadesc_names
from dace.sdfg.sdfg import SDFG, InterstateEdge
from dace.sdfg.state import (
    BreakBlock,
    ContinueBlock,
    ControlFlowBlock,
    FunctionCallRegion,
    LoopRegion,
    ReturnBlock,
    SDFGState,
)

PYTHON_STATE = "__pystate"  #: The container that serializes Python callbacks

#: The container that tells whether a callback raised an exception. A conditional return follows every callback, so that the
#: control flow of the SDFG contains this exit. Code generation tests for exceptions in all other cases (e.g., maps).
EXCEPTION_FLAG = "__exception"
EXCEPTION_OUTPUT = "__oexception"
EXCEPTION_CODE = f"{EXCEPTION_OUTPUT} = __dace_exception_occurred()"  #: See ``exception.h``


class FrontendNodeConverter(tn.ScheduleNodeVisitor):
    """
    Mixin of the schedule tree converter that converts frontend-only nodes, in terms of the converter's own primitives
    for reading and writing containers, adding code nodes, and starting states.
    """

    def _start_new_state(self, sdfg: SDFG) -> SDFGState:
        """Starts a state after everything converted so far, performing the pending symbol assignments before it."""
        self.visit_StateBoundaryNode(tn.StateBoundaryNode(due_to_control_flow=True), sdfg)
        return self._current_state

    # Calls and returns

    def visit(self, node: tn.ScheduleTreeNode | list[tn.ScheduleTreeNode], **kwargs: Any) -> Any:
        try:
            return super().visit(node, **kwargs)
        except Exception as error:
            # The frontend creates a callback for the statement instead
            if not hasattr(error, "program_location") and getattr(node, "program_location", None) is not None:
                error.program_location = node.program_location
            raise

    def visit_FunctionCallScope(self, node: tn.FunctionCallScope, sdfg: SDFG) -> None:
        # The arguments already resolve to shared containers; the region keeps the call and its bindings visible
        region = FunctionCallRegion(
            f"{node.call.callee_name}_{next(self._label_numbers)}", arguments=dict(node.call.arguments)
        )
        self._convert_grouping_region(region, node, "call", sdfg)

    def visit_ReturnNode(self, node: tn.ReturnNode, sdfg: SDFG) -> None:
        # Return values are already written to the return containers, so only the control flow exit remains
        ancestor = node.parent
        while ancestor is not None:
            if isinstance(ancestor, tn.FunctionCallScope):
                raise NotImplementedError("Returns from inlined nested programs are not supported.")
            ancestor = ancestor.parent
        if node.parent is self._ctx.root and node.parent.children[-1] is node:
            return  # The program ends here in any case
        self._insert_exit_block(ReturnBlock(f"return_{next(self._label_numbers)}"))

    def visit_SDFGCallNode(self, node: tn.SDFGCallNode, sdfg: SDFG) -> None:
        """
        Converts an SDFG call to a nested SDFG. Arguments that name containers become connectors in the directions the
        callee accesses them, all others are passed as symbols.
        """
        inner = node.sdfg if node.owns_sdfg else copy_sdfg(node.sdfg)
        node.owns_sdfg = False  # The SDFG is part of the result now
        containers = self._ctx.root.containers
        connections: dict[str, str] = {}  # Callee container -> caller container
        symbol_mapping: dict[str, Any] = {}
        for parameter, expression in node.call.arguments.items():
            if expression in containers and parameter in inner.arrays:
                connections[parameter] = expression
            else:
                symbol_mapping[parameter] = symbolic.pystr_to_symbolic(expression)

        # The closure arrays of the callee are registered in the caller under the same name
        for name, descriptor in inner.arrays.items():
            if not descriptor.transient and not name.startswith("__return") and name in containers:
                connections.setdefault(name, name)

        explicit = dict(symbol_mapping)
        for parameter, container in connections.items():
            bind_descriptor_symbols(inner.arrays[parameter], containers[container], symbol_mapping)
        symbol_mapping.update(explicit)

        returned = [name for name, each in inner.arrays.items() if name.startswith("__return") and not each.transient]
        returns = sorted(returned, key=lambda name: (len(name), name))  # ``__return_10`` follows ``__return_9``
        if len(returns) < len(node.return_targets):
            raise NotImplementedError("SDFG call with more return targets than return containers in the callee.")
        for name in returns[len(node.return_targets) :]:
            inner.arrays[name].transient = True  # The call ignores the value

        # An argument that is neither read nor written is connected as an input, to keep its connector
        reads, writes = inner.read_and_write_sets()
        inputs = {p: c for p, c in connections.items() if p in reads or p not in writes}
        outputs = {p: c for p, c in connections.items() if p in writes}
        outputs.update(zip(returns, node.return_targets))

        call = nodes.NestedSDFG(
            inner.label, inner, dict.fromkeys(inputs), dict.fromkeys(outputs), symbol_mapping=symbol_mapping
        )
        call.no_inline = _inlining_loses_returns(inner)
        in_scope = bool(self._dataflow_stack) and isinstance(self._dataflow_stack[-1][0], nodes.EntryNode)
        if call.no_inline and not in_scope:
            # Its order in a state would need empty memlets between containers, which scalar promotion does not support.
            # A map or consume scope cannot continue in another state.
            self._start_new_state(sdfg)
        self._add_code_node(
            call,
            {p: Memlet.from_array(c, containers[c]) for p, c in inputs.items()},
            {p: Memlet.from_array(c, containers[c]) for p, c in outputs.items()},
            sdfg,
        )
        for symbol in inner.free_symbols:
            symbol_mapping.setdefault(symbol, symbol)
        call.symbol_mapping = symbol_mapping
        self._sdfg_calls.append(call)
        if any(
            isinstance(stype, dtypes.callback)
            for each in inner.all_sdfgs_recursive()
            for stype in each.symbols.values()
        ):
            # A return in the nested SDFG does not leave this one
            self._start_new_state(sdfg)
            _add_exception_flag(sdfg)
            tasklet = nodes.Tasklet("check_exception", {}, {EXCEPTION_OUTPUT}, EXCEPTION_CODE, side_effects=True)
            self._add_code_node(tasklet, {}, {EXCEPTION_OUTPUT: Memlet(data=EXCEPTION_FLAG, subset="0")}, sdfg)
            self._release_connectors(EXCEPTION_FLAG)
            self._insert_exit_after_exception(sdfg)

    # Python callbacks

    def _release_connectors(self, name: str) -> None:
        """Informs that the current nested SDFG has its own copy of a container instead of the one around it."""
        if self._dataflow_stack:
            for connectors in self._dataflow_stack[-1][1].values():
                connectors.discard(name)

    def visit_PythonCallbackNode(self, node: tn.PythonCodeNode, sdfg: SDFG) -> None:
        """
        Converts a Python callback to a tasklet with side effects that calls a callback-typed symbol. The tasklets are
        serialized through the ``__pystate`` container and by a state of their own. Exceptions of the program are
        callbacks as well, which run after the program returns.

        The SDFG returns after an exception: always for an exception of the program itself, and depending on
        ``EXCEPTION_FLAG`` after a call into Python.
        """
        is_raise = isinstance(node, tn.RaiseNode)
        name = node.outlined_function_name
        if name is None:
            raise NotImplementedError("Python callbacks without an outlined function cannot be converted.")

        root = self._ctx.root
        containers = root.containers
        input_types = [containers[container] for container in node.input_names]
        size_symbols = sorted(
            {str(s) for c in node.input_names + node.output_names for s in containers[c].free_symbols}
            - root.constants.keys()
        )
        symbols = node.symbol_names + size_symbols
        input_types += [sdfg.symbols.get(symbol, dtypes.int64) for symbol in symbols]
        output_types = [containers[container] for container in node.output_names]
        written = list(dict.fromkeys(node.written_containers))
        return_type = output_types[0] if len(output_types) == 1 else (output_types or None)
        callback_type = dtypes.callback(return_type, *input_types, size_symbols=size_symbols, deferred=is_raise)
        if name not in sdfg.symbols:
            sdfg.add_symbol(name, callback_type)
        sdfg.callback_mapping.setdefault(name, root.callback_mapping.get(name, name))
        if not is_raise and PYTHON_STATE not in sdfg.arrays:
            sdfg.add_scalar(PYTHON_STATE, dtypes.int32, transient=True)

        returns_value = bool(output_types) and callback_type.is_scalar_function()

        # Symbols are variables in the generated scope and are passed by name rather than through a connector
        arguments = [f"__in_{container}" for container in node.input_names] + symbols
        if returns_value:
            code = f"__out_{node.output_names[0]} = {name}({', '.join(arguments)})"
        else:
            arguments += [f"__out_{container}" for container in node.output_names]
            code = f"{name}({', '.join(arguments)})"

        # Callbacks take arrays and all outputs by pointer, but one-element connectors are otherwise generated as values
        def connector_type(container: str, is_output: bool) -> dtypes.typeclass | None:
            descriptor = containers[container]
            by_pointer = is_output or isinstance(descriptor, data.Array)
            return dtypes.pointer(descriptor.dtype) if by_pointer and tuple(descriptor.shape) == (1,) else None

        if not is_raise:
            code += f"\n{EXCEPTION_CODE}"
            _add_exception_flag(sdfg)

        tasklet = nodes.Tasklet(
            f"callback_{next(self._label_numbers)}",
            {f"__in_{c}": connector_type(c, False) for c in node.read_containers},
            {f"__out_{c}": connector_type(c, not returns_value) for c in written},
            code,
            side_effects=True,
        )
        tasklet.callback_reason = node.reason  # Not serialized, for tests/callback_report.py
        in_memlets = {f"__in_{c}": Memlet.from_array(c, containers[c]) for c in node.read_containers}
        out_memlets = {f"__out_{c}": Memlet.from_array(c, containers[c]) for c in written}
        if not is_raise:  # The program ends after a ``raise`` statement, which does not run Python code itself
            tasklet.add_in_connector("__istate", dtypes.int32)
            tasklet.add_out_connector("__ostate", dtypes.int32)
            in_memlets["__istate"] = Memlet(data=PYTHON_STATE, subset="0")
            out_memlets["__ostate"] = Memlet(data=PYTHON_STATE, subset="0")
            tasklet.add_out_connector(EXCEPTION_OUTPUT, dtypes.bool_)
            out_memlets[EXCEPTION_OUTPUT] = Memlet(data=EXCEPTION_FLAG, subset="0")

        self._start_new_state(sdfg)
        self._add_code_node(tasklet, in_memlets, out_memlets, sdfg)
        self._release_connectors(PYTHON_STATE)
        self._release_connectors(EXCEPTION_FLAG)
        if is_raise:
            self._insert_exit_block(ReturnBlock(f"return_{next(self._label_numbers)}"))
        else:
            self._insert_exit_after_exception(sdfg)

    visit_RaiseNode = visit_PythonCallbackNode

    # Replacement calls

    def visit_ReplacementCallNode(self, node: tn.ReplacementCallNode, sdfg: SDFG) -> None:
        """
        Expands a deferred call to a registered replacement (see ``op_repository.Replacements``) in new states, and
        places its results in the target containers.
        """
        # State boundaries around replacement calls make every surrounding dataflow scope a nested SDFG
        if self._dataflow_stack and not isinstance(self._dataflow_stack[-1][0], SDFG):
            raise NotImplementedError("Replacement calls directly inside a dataflow scope are not supported.")

        imported = {*node.data_arguments, *node.targets}
        if node.receiver is not None and node.receiver_object is None:
            imported.add(node.receiver)
        for name in sorted(imported):
            self._import_container(name, sdfg)
        _release_handle_declaration(node.target, sdfg)

        state = self._start_new_state(sdfg)
        states_before = set(sdfg.states()) - {state}
        shim = ReplacementVisitorShim(sdfg, state, node.target, node.target_preexisting)
        result = call_replacement(node, shim, sdfg, state)
        if isinstance(result, tuple) and len(result) == 2 and isinstance(result[0], nested_call.NestedCall):
            shim.last_block = result[0].last_state or shim.last_block
            result = result[1]
        created = [s for s in sdfg.states() if s not in states_before]
        _set_location(created, getattr(node, "program_location", None))
        self._current_state = _end_of_chain(shim.last_block, set(created))

        # Views the replacement made of its operands are part of the expansion; its result cannot be one, as writes
        # through the result would have to reach the operand. A view of a copy that the replacement made can be copied.
        if isinstance(result, list) and len(result) == 1 and not node.extra_targets:
            result = result[0]
        if isinstance(result, str) and result in shim.views and viewed_container(result, shim.views) in imported:
            raise NotImplementedError(f"Replacement '{node.qualname}' returns a view of its operand.")

        if node.extra_targets:
            if not isinstance(result, (list, tuple)) or len(result) != len(node.targets):
                raise NotImplementedError(
                    f"Replacement '{node.qualname}' returned {result!r} for {len(node.targets)} targets."
                )
            created += self._copy_results(zip(result, node.targets), sdfg)
        elif isinstance(result, str) and result in sdfg.arrays:
            if not node.target_is_standin and result != node.target and not self._adopt_result(result, node, sdfg):
                created += self._copy_results([(result, node.target)], sdfg)
        elif result is not None and result != [] and not node.target_is_standin:
            raise NotImplementedError(
                f"Replacement '{node.qualname}' returned an unsupported result: {type(result).__name__}"
            )

        self._connect_expansion(created, shim.views, sdfg)
        self._start_new_state(sdfg)

    def _copy_results(self, results: Iterable[tuple[str, str]], sdfg: SDFG) -> list[SDFGState]:
        """Copies containers to their targets, each in a new state, and returns these states."""
        created = []
        for result, target in results:
            if result != target:
                state = self._start_new_state(sdfg)
                memlet = Memlet.from_array(result, sdfg.arrays[result])
                state.add_nedge(state.add_read(result), state.add_write(target), memlet)
                created.append(state)
        return created

    def _adopt_result(self, result: str, node: tn.ReplacementCallNode, sdfg: SDFG) -> bool:
        """
        Gives the result container of a replacement the name of the call's target, which avoids a copy between the two.

        This applies to targets that the call declares and that nothing accesses yet. Return containers keep their
        own transient flag, i.e., the replacement writes the output of the program directly.

        :return: True if the result has the name of the target now, False if it must be copied.
        """
        target = node.target
        if node.target_preexisting or target not in sdfg.arrays or result in sdfg.constants_prop:
            return False
        declared, produced = sdfg.arrays[target], sdfg.arrays[result]
        if not produced.transient or not (declared.transient or target.startswith("__return")):
            return False
        if (type(declared), declared.dtype, declared.storage) != (type(produced), produced.dtype, produced.storage):
            return False
        if tuple(declared.shape) != tuple(produced.shape):
            return False
        if any(target in (access.data for access in state.data_nodes()) for state in sdfg.states()):
            return False
        if any(target in edge.data.free_symbols for edge in sdfg.all_interstate_edges()):
            return False
        if any({target, result} & {name, view.source} for name, view in self._views.items()):
            return False
        transient = declared.transient
        sdfg.remove_data(target, validate=False)
        replace_datadesc_names(sdfg, {result: target})
        sdfg.arrays[target].transient = transient
        return True

    def _import_container(self, name: str, sdfg: SDFG) -> None:
        """
        Makes a container available in the nested SDFG that is being built, for replacements that look it up there.
        Views are re-created along with their source, any other container becomes a connector if it is accessed (see
        ``_connect_expansion``).
        """
        if name in sdfg.arrays:
            return
        if name in self._views:
            self._import_container(self._views[name].source, sdfg)
            sdfg.add_datadesc(name, self._views[name].view_desc.clone())
            return
        descriptor = self._parent_sdfg_with_array(name, sdfg).arrays[name].clone()
        descriptor.transient = False
        sdfg.add_datadesc(name, descriptor)

    def _connect_expansion(self, states: list[SDFGState], views: dict[str, tuple[str, Memlet]], sdfg: SDFG) -> None:
        """
        Connects the states a replacement created to their surroundings: views to the containers they view, and
        accessed containers from outside of the nested SDFG that is being built to its connectors.

        :param states: The states the replacement created.
        :param views: The views recorded by the replacement, as view name -> (source name, memlet).
        :param sdfg: The SDFG that is currently being built.
        """
        views = {**{name: (view.source, view.memlet) for name, view in self._views.items()}, **views}
        scope_node, to_connect = self._dataflow_stack[-1] if self._dataflow_stack else (None, None)
        for state in states:
            cache = self._ctx.access_cache.setdefault((state, id(self._ctx.current_scope)), {})
            unprocessed = state.data_nodes()
            while unprocessed:
                access = unprocessed.pop()
                if access.data in views:
                    source = _add_view_source(state, access, *views[access.data])
                    if source is not None:
                        unprocessed.append(source)
                    continue
                cache[access.data] = access
                if isinstance(scope_node, SDFG) and not sdfg.arrays[access.data].transient:
                    if state.out_degree(access) > 0:
                        to_connect["inputs"].add(access.data)
                    if state.in_degree(access) > 0:
                        to_connect["outputs"].add(access.data)


def _add_exception_flag(sdfg: SDFG) -> None:
    if EXCEPTION_FLAG not in sdfg.arrays:
        sdfg.add_scalar(EXCEPTION_FLAG, dtypes.bool_, transient=True)


def viewed_container(name: str, views: Mapping[str, tuple[str, Memlet]]) -> str:
    """
    Returns the container that a view refers to, directly or through other views.

    :param name: The name of the view.
    :param views: All views, as view name -> (source name, memlet).
    :return: The name of the container, or the given name if it is not a view.
    """
    while name in views:
        name = views[name][0]
    return name


def _set_location(states: list[SDFGState], location: dtypes.DebugInfo | None) -> None:
    """Sets the location of all nodes in new states to the statement of the program that they come from."""
    if location is None:
        return
    for state in states:
        for node, _ in state.all_nodes_recursive():
            if isinstance(node, nodes.Node):
                node.debuginfo = location


class ReplacementVisitorShim:
    """
    Stands in for the ``ProgramVisitor`` that replacements receive, when they are expanded outside of the classic
    Python frontend. It has the members replacements use for naming and allocating containers and for chaining states;
    replacements that need anything else fail.
    """

    def __init__(self, sdfg: SDFG, state: SDFGState, target_name: str, target_preexisting: bool = False) -> None:
        self.sdfg = sdfg
        self.last_block: ControlFlowBlock = state  #: The last block of the expansion
        self.variables: dict[str, str] = {}  #: Unused, the result is connected through the returned name
        self.views: dict[str, tuple[str, Memlet]] = {}  #: Views made by the replacement -> (source name, memlet)
        self.globals: dict[str, Any] = {}  #: Python objects that the replacement resolves by name
        self.current_lineinfo = None
        #: Creates the SDFG of a function argument. If None, uses the graphs that were created before.
        self.parse_function: Callable[..., tuple[SDFG, dict[str, str]]] | None = None
        self.callback_graphs: Iterator[tuple[SDFG, dict[str, str]]] = iter(())
        self._target_name = target_name
        self._target_preexisting = target_preexisting

    @property
    def cfg_target(self):
        return self.last_block.parent_graph

    def get_target_name(self, output_index=None, default=None) -> str:
        """
        Returns a name for a new container. Return containers are never suggested, as finding a new name based on one
        (``__return_0``) would declare another return value.
        """
        name = self._target_name
        if name is not None and (name == "__return" or name.startswith("__return_")):
            name = None
        return name or default or self.sdfg.temp_data_name()

    def get_assignment_destination(self) -> str | None:
        """Returns the existing container that the result is assigned to, or None if the call declares a new one."""
        if not self._target_preexisting or self._target_name not in self.sdfg.arrays:
            return None
        return self._target_name

    def parse_sdfg_callback(self, callback: Any, *args, **kwargs) -> tuple[SDFG, dict[str, str]]:
        """See :meth:`~dace.frontend.python.newast.ProgramVisitor.parse_sdfg_callback`."""
        if self.parse_function is not None:
            return self.parse_function(callback, args, kwargs)
        graph, captures = next(self.callback_graphs)
        return copy.deepcopy(graph), dict(captures)

    def _has_sdfg(self, value: Any) -> bool:
        return isinstance(value, SDFG) or hasattr(value, "__sdfg__")

    def add_temp_transient(self, *args, output_index=None, **kwargs):
        kwargs["find_new_name"] = True
        return self.sdfg.add_transient(self.get_target_name(output_index), *args, **kwargs)

    def _add_state(self, label=None) -> SDFGState:
        state = self.cfg_target.add_state(label)
        self.cfg_target.add_edge(self.last_block, state, InterstateEdge())
        self.last_block = state
        return state


def find_replacement(call: tn.ReplacementCallNode, descriptors: Mapping[str, data.Data]) -> Callable | None:
    """
    Looks up the replacement of a call in the registry of its family.

    :param call: The call.
    :param descriptors: The descriptors of the arguments (at least).
    :return: The replacement, or None if there is none for the types of the arguments.
    """
    if call.ufunc_name is not None:
        return oprepo.Replacements.get_ufunc(call.ufunc_method)
    if call.receiver is not None:
        receiver = descriptors[call.receiver] if call.receiver_object is None else call.receiver_object
        return oprepo.Replacements.get_method(type(receiver), call.qualname)
    if call.qualname.startswith(oprepo.OPERATOR_QUALNAME_MARKER):
        operands = [
            descriptors[argument] if isinstance(argument, str) and argument in call.data_arguments else argument
            for argument in call.arguments
        ]
        operator = oprepo.decode_operator_qualname(call.qualname)
        return oprepo.Replacements.getop(*oprepo.operator_lookup_arguments(operator, operands))
    if oprepo.ATTRIBUTE_QUALNAME_MARKER in call.qualname:
        attribute = call.qualname.partition(oprepo.ATTRIBUTE_QUALNAME_MARKER)[2]
        return oprepo.Replacements.get_attribute(type(descriptors[call.arguments[0]]), attribute)
    return oprepo.Replacements.get(call.qualname)


def call_replacement(call: tn.ReplacementCallNode, shim: ReplacementVisitorShim, sdfg: SDFG, state: SDFGState) -> Any:
    """
    Runs the replacement of a call.

    :return: The result of the replacement.
    """
    function = find_replacement(call, sdfg.arrays)
    if function is None:
        raise NotImplementedError(f"No replacement is registered for '{call.qualname}'.")
    shim.callback_graphs = iter(call.callback_graphs)
    if call.receiver_object is not None:
        shim.globals[call.receiver] = call.receiver_object
    try:
        if call.ufunc_name is not None:
            arguments = list(call.arguments)
            return function(shim, None, sdfg, state, call.ufunc_name, arguments, dict(call.keyword_arguments))
        return function(shim, sdfg, state, *call.arguments, **call.keyword_arguments)
    except DaceSyntaxError as error:  # The error message uses members of the visitor that the shim does not have
        is_usage = isinstance(error, DaceUsageError) or (call.qualname or "").startswith("dace.")
        error_type = DaceUsageError if is_usage else DaceSyntaxError
        raise error_type(None, error.node, error.message) from error


def _release_handle_declaration(target: str | None, sdfg: SDFG) -> None:
    """
    Removes the declaration of a target that stands for a handle the replacement itself creates under that name: an
    unnamed distributed descriptor (e.g., a process grid) or an opaque Python object (e.g., a subarray).
    """
    descriptor = sdfg.arrays.get(target)
    if isinstance(descriptor, data.DistributedDescriptor):
        is_handle = not descriptor.name
    else:
        is_handle = isinstance(descriptor, data.Scalar) and isinstance(descriptor.dtype, dtypes.pyobject)
    if is_handle:
        sdfg.remove_data(target, validate=False)


def _add_view_source(
    state: SDFGState, view: nodes.AccessNode, source_name: str, memlet: Memlet
) -> nodes.AccessNode | None:
    """
    Connects a view to the container it views, in the direction of the access to the view.

    :return: The new access node of the viewed container, or None if the view is already connected.
    """
    if any(e.dst_conn == "views" for e in state.in_edges(view)) or any(
        e.src_conn == "views" for e in state.out_edges(view)
    ):
        return None
    source = state.add_access(source_name)
    if state.in_degree(view) == 0:
        state.add_edge(source, None, view, "views", copy.deepcopy(memlet))
    elif state.out_degree(view) == 0:
        state.add_edge(view, "views", source, None, copy.deepcopy(memlet))
    else:
        raise NotImplementedError(f"View '{view.data}' is both read and written by one replacement access.")
    return source


def _end_of_chain(block: ControlFlowBlock, created: set[SDFGState]) -> ControlFlowBlock:
    """
    Follows the chain of states a replacement created from a block to its end. Replacements that build several states
    may return without reporting the last one.
    """
    while True:
        successors = [e.dst for e in block.parent_graph.out_edges(block) if e.dst in created]
        if len(successors) != 1:
            return block
        block = successors[0]


def _inlining_loses_returns(sdfg: SDFG) -> bool:
    """
    Whether an SDFG must not be inlined because of a return in a loop, for example after an exception.

    ``InlineMultistateSDFG`` lowers the returns of an SDFG by replacing all control flow regions with states, also in the
    SDFGs nested in it. A loop with several exits is not raised correctly from these states afterwards. This does not apply
    to an SDFG without returns of its own, whose nested SDFGs stay as they are.
    """
    if not any(isinstance(block, ReturnBlock) for block in sdfg.all_control_flow_blocks()):
        return False
    return any(_returns_from_loop(each) for each in sdfg.all_sdfgs_recursive())


def _returns_from_loop(sdfg: SDFG) -> bool:
    """Whether an SDFG has a return in a loop, not considering the SDFGs nested in it."""
    for block in sdfg.all_control_flow_blocks():
        if isinstance(block, ReturnBlock):
            region = block.parent_graph
            while region is not None and region is not sdfg:
                if isinstance(region, LoopRegion):
                    return True
                region = region.parent_graph
    return False


def bind_descriptor_symbols(declared: data.Data, actual: data.Data, symbol_mapping: dict[str, Any]) -> None:
    """
    Maps the symbols that a callee declares as extents or strides of an argument to the values of the passed container.
    Symbols that two dimensions define differently keep their own name.

    :param declared: The descriptor in the callee.
    :param actual: The descriptor of the passed container.
    :param symbol_mapping: The symbol mapping of the call, updated in-place.
    """
    if not isinstance(declared, data.Array) or not isinstance(actual, data.Array):
        return
    for inner, outer in (*zip(declared.shape, actual.shape), *zip(declared.strides, actual.strides)):
        if isinstance(inner, symbolic.symbol) and symbol_mapping.setdefault(inner.name, outer) != outer:
            symbol_mapping[inner.name] = symbolic.symbol(inner.name)


# Finalization of the converted SDFG


def disconnect_exit_blocks(sdfg: SDFG) -> None:
    """
    Removes the successors of break, continue, and return blocks, along with every block that is unreachable then.
    Statements after an exit are converted into such successors, but would execute if the exit is lowered to a state.
    """
    for region in list(sdfg.all_control_flow_regions(recursive=True)):
        exits = [b for b in region.nodes() if isinstance(b, (BreakBlock, ContinueBlock, ReturnBlock))]
        edges = [edge for block in exits for edge in region.out_edges(block)]
        if not edges:
            continue
        for edge in edges:
            region.remove_edge(edge)
        reachable = set(region.bfs_nodes(region.start_block))
        region.remove_nodes_from([block for block in region.nodes() if block not in reachable])


def lift_callback_symbols(sdfg: SDFG) -> None:
    """
    Declares the callbacks of nested SDFGs in all SDFGs around them, as callbacks are arguments of the program. The
    outermost SDFG contains the Python functions.
    """
    for nested in sdfg.all_sdfgs_recursive():
        callbacks = {name: stype for name, stype in nested.symbols.items() if isinstance(stype, dtypes.callback)}
        parent = nested.parent_sdfg
        while callbacks and parent is not None:
            for name, stype in callbacks.items():
                parent.symbols[name] = stype  # A nested SDFG declares unknown symbols of its contents as integers
                parent.callback_mapping.setdefault(name, nested.callback_mapping.get(name, name))
                if name in nested.callback_objects:
                    parent.callback_objects.setdefault(name, nested.callback_objects[name])
                if name in nested.callback_sources:
                    parent.callback_sources.setdefault(name, nested.callback_sources[name])
            parent = parent.parent_sdfg


def serializable_constants(stree: tn.ScheduleTreeRoot) -> dict[str, tuple[data.Data, Any]]:
    """
    Returns the constants of a schedule tree that belong in an SDFG. Python objects, values under a dotted name, and
    values that the frontend already substituted only serve the namespace of callbacks.
    """
    return {
        name: (descriptor, value)
        for name, (descriptor, value) in stree.constants.items()
        if name.isidentifier()
        and name not in stree.folded_constants
        and not isinstance(descriptor.dtype, dtypes.pyobject)
    }
