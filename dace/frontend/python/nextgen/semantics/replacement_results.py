# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Results of functions from the replacement registry (:class:`~dace.frontend.common.op_repository.Replacements`).

A replacement is the only description of what a library function does: the frontend finds out the type of its result,
and whether the call can be lowered at all, by running the implementation on a temporary SDFG that contains the
arguments.
"""

import ast
import copy
import ctypes.util
from collections import ChainMap
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from dace import data, dtypes
from dace.frontend.python import astutils, nested_call
from dace.frontend.python.common import InvalidProgram
from dace.memlet import Memlet
from dace.sdfg import nodes
from dace.sdfg.analysis.schedule_tree import frontend_nodes
from dace.sdfg.analysis.schedule_tree import treenodes as tn
from dace.sdfg.sdfg import SDFG
from dace.transformation.auto import library_nodes


class MissingLibraryError(Exception):
    """
    Raised for a function whose library nodes cannot be compiled because a library, such as LAPACK, is not installed.

    :param descriptor: The type of its result, which the program can use if the function runs in the interpreter.
    """

    def __init__(self, message: str, descriptor: data.Data | None) -> None:
        super().__init__(message)
        self.descriptor = descriptor


@dataclass
class ReplacementResult:
    """The outcome of running a replacement."""

    #: The returned value: a container name, several names, or a value known at compile time. None if nothing is
    #: returned.
    value: Any
    #: The descriptors of the returned containers. Empty if the value is not a container.
    descriptors: list[data.Data] = field(default_factory=list)
    #: The views of arguments that the replacement created, as view name -> (source container, memlet).
    views: dict[str, tuple[str, Memlet]] = field(default_factory=dict)
    #: Whether the replacement created states or dataflow.
    has_dataflow: bool = False
    #: The new descriptors of arguments that the replacement converted to another kind of container.
    retyped: dict[str, data.Data] = field(default_factory=dict)
    #: The arguments that the replacement writes.
    written: set[str] = field(default_factory=set)
    #: The SDFGs of functions among the arguments (see ``ReplacementCallNode.callback_graphs``).
    callback_graphs: list[tuple[SDFG, dict[str, str]]] = field(default_factory=list)

    @property
    def is_view(self) -> bool:
        """Whether a returned container is a view of an argument."""
        names = self.value if isinstance(self.value, (list, tuple)) else [self.value]
        return any(isinstance(name, str) and name in self.views for name in names)

    @property
    def is_compile_time_value(self) -> bool:
        """Whether the replacement only computed a value, such as the length of an array."""
        return not (self.value is None or self.value == [] or self.descriptors or self.views or self.has_dataflow)


@dataclass
class ResolvedCall:
    """A call, operator, or attribute that refers to a function in the replacement registry."""

    #: The call in terms of container names. The target is not set.
    node: tn.ReplacementCallNode
    #: The descriptors of all data arguments.
    descriptors: dict[str, data.Data]
    #: The arguments that are expressions rather than containers, by the name that stands for each one in the call.
    expressions: dict[str, ast.expr] = field(default_factory=dict)

    def substitute(self, name: str, container: str) -> None:
        """Replaces the name of an argument in the call."""

        def rename(value: Any) -> Any:
            if isinstance(value, (list, tuple)):
                return type(value)(rename(element) for element in value)
            return container if isinstance(value, str) and value == name else value

        self.node.arguments = rename(self.node.arguments)
        self.node.keyword_arguments = {key: rename(value) for key, value in self.node.keyword_arguments.items()}
        self.node.data_arguments = (self.node.data_arguments - {name}) | {container}
        if self.node.receiver == name:
            self.node.receiver = container
        self.descriptors[container] = self.descriptors.pop(name)


class ReplacementResults:
    """Runs replacements on temporary SDFGs, and remembers their results."""

    def __init__(
        self, containers: Mapping[str, data.Data], parse_function: Callable[..., tuple[SDFG, dict[str, str]]]
    ) -> None:
        """
        :param containers: The containers of the program.
        :param parse_function: Creates the SDFG of a function among the arguments.
        """
        self._containers = containers
        self._parse_function = parse_function
        self._results: dict[tuple, ReplacementResult | None] = {}
        #: The last error of each function that did not support its arguments.
        self.errors: dict[str, Exception] = {}
        #: Calls that created an opaque object, by the container that holds the object. Such an object consists of state
        #: in the SDFG, so the calls run again before any replacement that uses the object.
        self.handles: dict[str, tn.ReplacementCallNode] = {}

    def run(self, call: tn.ReplacementCallNode, descriptors: Mapping[str, data.Data]) -> ReplacementResult | None:
        """
        Runs the replacement of a call.

        :param call: The call. Its targets are not used.
        :param descriptors: The descriptors of the arguments.
        :return: The result, or None if the replacement does not support the arguments.
        :raises InvalidProgram: If the call is not valid in Python either.
        """
        producers = self._producers(call.data_arguments)
        key = None
        has_source = any(isinstance(argument, astutils.LambdaSource) for argument in _all_arguments(call))
        if not producers and call.receiver_object is None and not has_source:
            operands = [(name, repr(descriptors[name].to_json())) for name in sorted(call.data_arguments)]
            constants = repr((call.arguments, sorted(call.keyword_arguments.items())))
            key = (call.qualname, call.ufunc_name, call.ufunc_method, call.receiver, constants, *operands)
            if key in self._results:
                result = self._results[key]
                if result is not None:
                    _add_callback_graphs(call, result)
                return result
        try:
            result = _run(call, producers, ChainMap(descriptors, self._containers), self._parse_function)
            if result is not None:
                _add_callback_graphs(call, result)
        except InvalidProgram:
            raise
        except Exception as error:  # Replacements report unsupported arguments with any kind of exception
            self.errors[call.qualname] = error
            result = None
        if key is not None:
            self._results[key] = result
        return result

    def _producers(self, names: set[str]) -> dict[str, tn.ReplacementCallNode]:
        """Returns the calls that created the opaque objects among the given containers, in program order."""
        required: set[str] = set()
        pending = [name for name in names if name in self.handles]
        while pending:
            name = pending.pop()
            if name not in required:
                required.add(name)
                pending.extend(self.handles[name].data_arguments & self.handles.keys())
        return {name: call for name, call in self.handles.items() if name in required}


def _all_arguments(call: tn.ReplacementCallNode) -> list[Any]:
    return [*call.arguments, *call.keyword_arguments.values()]


def _add_callback_graphs(call: tn.ReplacementCallNode, result: ReplacementResult) -> None:
    """Adds the SDFGs of function arguments, and the containers that they read, to a call."""
    call.callback_graphs = result.callback_graphs
    call.data_arguments = call.data_arguments.union(*(captures.values() for _, captures in result.callback_graphs))


def _check_library_nodes(sdfg: SDFG, results: list[data.Data]) -> None:
    """
    Checks the operands of library nodes, and that this machine has the libraries they need, such as LAPACK: those of
    the implementation that is selected, or of the implementation for GPUs.

    :param results: The descriptors of the results of the function.
    :raises Exception: If a node cannot be compiled.
    """
    for node, parent in sdfg.all_nodes_recursive():
        if not isinstance(node, nodes.LibraryNode):
            continue
        node.validate(parent.sdfg, parent)
        name = node.selected_implementation()
        missing = [each for each in _environments(node, name) if _is_installed(each) is False]
        if not missing:
            continue
        # The graph can still be moved to a GPU. The node is kept if the implementation for it can be compiled
        others = (_environments(node, other) for other in library_nodes.find_fast_library(dtypes.DeviceType.GPU))
        if any(environments and all(map(_is_found, environments)) for environments in others):
            continue
        message = f"{missing[0].__name__}, which {type(node).__name__} nodes use, is not installed"
        raise MissingLibraryError(message, copy.deepcopy(results[0]) if len(results) == 1 else None)


def _environments(node: nodes.LibraryNode, implementation: str) -> list[Any]:
    """The environments that an implementation of a library node needs."""
    return list(getattr(node.implementations.get(implementation), "environments", ()))


def _is_installed(environment: Any) -> bool | None:
    """Whether this machine has the library of an environment, or None if the environment does not report it."""
    is_installed = getattr(environment, "is_installed", None)
    return None if is_installed is None else is_installed()


def _is_found(environment: Any) -> bool:
    """Whether an environment reports that it is installed, or does not report it and all of its libraries are found."""
    is_installed = _is_installed(environment)
    if is_installed is not None:
        return is_installed
    libraries = environment.cmake_libraries
    return bool(libraries) and all(ctypes.util.find_library(name) is not None for name in libraries)


def _run(
    call: tn.ReplacementCallNode,
    producers: Mapping[str, tn.ReplacementCallNode],
    containers: Mapping[str, data.Data],
    parse_function: Callable[..., tuple[SDFG, dict[str, str]]],
) -> ReplacementResult | None:
    """
    Runs a replacement, after the calls that created the opaque objects it uses. See :meth:`ReplacementResults.run`.
    """
    sdfg = SDFG("replacement")
    arguments = set(call.data_arguments).union(*(producer.data_arguments for producer in producers.values()))
    for name in sorted(arguments - producers.keys()):
        descriptor = copy.deepcopy(containers[name])
        descriptor.transient = False
        sdfg.add_datadesc(name, descriptor)
    state = sdfg.add_state()

    for target, producer in producers.items():
        shim = frontend_nodes.ReplacementVisitorShim(sdfg, state, target)
        frontend_nodes.call_replacement(producer, shim, sdfg, state)
        state = shim.last_block
    nodes_before = sdfg.number_of_nodes() + state.number_of_nodes()
    shim = frontend_nodes.ReplacementVisitorShim(sdfg, state, "result")
    callback_graphs = []

    def parse(callback: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[SDFG, dict[str, str]]:
        graph, captures = parse_function(callback, args, kwargs)
        for name in captures.values():
            if name not in sdfg.arrays:
                descriptor = copy.deepcopy(containers[name])
                descriptor.transient = False
                sdfg.add_datadesc(name, descriptor)
        callback_graphs.append((copy.deepcopy(graph), dict(captures)))
        return graph, captures

    shim.parse_function = parse
    value = frontend_nodes.call_replacement(call, shim, sdfg, state)

    if isinstance(value, tuple) and len(value) == 2 and isinstance(value[0], nested_call.NestedCall):
        value = value[1]
    if isinstance(value, list) and len(value) == 1:
        value = value[0]
    names = value if isinstance(value, (list, tuple)) else [value]
    descriptors = []
    if names and all(isinstance(name, str) for name in names):
        if any(name not in sdfg.arrays for name in names):
            return None
        descriptors = [sdfg.arrays[name] for name in names]
    _check_library_nodes(sdfg, descriptors)
    has_dataflow = sdfg.number_of_nodes() + state.number_of_nodes() > nodes_before
    retyped = {
        name: sdfg.arrays[name]
        for name in call.data_arguments
        if name in containers and type(sdfg.arrays[name]) is not type(containers[name])
    }
    written = {
        access.data
        for block in sdfg.states()
        for access in block.data_nodes()
        if access.data in call.data_arguments and block.in_degree(access) > 0
    }
    views = {
        name: view
        for name, view in shim.views.items()
        if frontend_nodes.viewed_container(name, shim.views) in arguments
    }
    return ReplacementResult(value, descriptors, views, has_dataflow, retyped, written, callback_graphs)
