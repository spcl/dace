# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
SDFGs of functions that a program passes to a library function (``apply(lambda x: x + bias[0], A)``).
"""

import copy
from typing import TYPE_CHECKING, Any

from dace.frontend.python import astutils
from dace.frontend.python.common import SDFGClosure
from dace.sdfg.sdfg import SDFG

if TYPE_CHECKING:
    from dace.frontend.python.nextgen.semantics.context import ProgramContext


def parse_function_argument(
    context: "ProgramContext", callback: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[SDFG, dict[str, str]]:
    """
    Creates the SDFG of a function argument. See
    :meth:`~dace.frontend.python.newast.ProgramVisitor.parse_sdfg_callback`.

    :param context: The context of the program.
    :param callback: The function: a Python function, lambda expression, SDFG, or convertible object.
    :param args: The types of its positional arguments.
    :param kwargs: The types of its keyword arguments.
    :return: A 2-tuple of the SDFG, and the containers that it reads in addition to its arguments, as a mapping from
             the names in the SDFG to the names in the program.
    """
    from dace.frontend.python import newast  # Imports the replacements, which import this package

    visitor = _CallbackVisitor(context, isinstance(callback, astutils.LambdaSource))
    graph, captures = newast.ProgramVisitor.parse_sdfg_callback(visitor, callback, *args, **kwargs)
    return graph, {name: visitor.container_of(outer) for name, outer in captures.items()}


class _CallbackVisitor:
    """The members of the classic ``ProgramVisitor`` that parsing a function argument uses."""

    def __init__(self, context: "ProgramContext", is_source: bool) -> None:
        """
        :param context: The context of the program.
        :param is_source: Whether the function is defined in the program, and may use its variables.
        """
        self.context = context
        self.filename = context.filename
        self.globals = {**context.globals, **context.constant_values}
        self.defined = {
            name: context.containers[binding.container]
            for name, binding in context.bindings.items()
            if binding.kind == "container"
        }
        self.closure = context.closure
        if not is_source:  # Arrays that other functions use are known by identity
            self.closure = SDFGClosure()
            self.closure.array_mapping = context.closure_identities
        self.sdfg = SDFG("callback")
        self.inputs: dict[str, Any] = {}
        self.last_block = None

    def container_of(self, name: str) -> str:
        """The container that a name in the program, or of an array outside of the program, refers to."""
        binding = self.context.bindings.get(name)
        return binding.container if binding is not None and binding.kind == "container" else name

    def _parse_function_arg(self, node: Any) -> str:
        return node.id

    def _eval_arg(self, name: str) -> Any:
        return self.defined[name]

    def _has_sdfg(self, value: Any) -> bool:
        return isinstance(value, SDFG) or hasattr(value, "__sdfg__")

    def _get_sdfg(self, value: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> SDFG:
        return copy.deepcopy(value) if isinstance(value, SDFG) else value.__sdfg__(*args, **kwargs)
