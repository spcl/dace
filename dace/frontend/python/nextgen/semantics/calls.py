# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
The functions that calls, operators and attributes refer to, and the types of their results.

Types come from the replacement registry, either from a function that infers them or by running the replacement.
"""

import ast
import builtins
import copy
import math
import numbers
import types
from typing import TYPE_CHECKING, Any

import numpy

from dace import data, dtypes, symbolic
from dace.frontend.common import op_repository as oprepo
from dace.frontend.python import astutils
from dace.frontend.python.common import InvalidProgram
from dace.frontend.python.nextgen.common import (
    UnsupportedFeatureError,
    normalize_qualname,
    registry_argument_value,
)
from dace.frontend.python.nextgen.semantics.inferred import Inferred, is_literal_constant
from dace.frontend.python.nextgen.semantics.replacement_results import ResolvedCall
from dace.sdfg.analysis.schedule_tree import frontend_nodes
from dace.sdfg.analysis.schedule_tree import treenodes as tn

if TYPE_CHECKING:  # Avoid import loop
    from dace.frontend.python.nextgen.semantics.inference import InferenceService

#: Keyword arguments that the ufunc replacements support. NumPy has others, which would be ignored.
_UFUNC_KEYWORDS = frozenset({"out", "where", "axis", "keepdims", "initial", "dtype"})

#: Function names the SYMBOLIC parser resolves on its own
#: (``dace.symbolic.pystr_to_symbolic``), which a program may therefore call
#: without ever defining them (``dace.mapscope(_[0:ceiling(N / 32)])``). Over
#: compile-time operands such a call is a symbolic expression rather than a
#: function call — see :meth:`InferenceService._symbolic_intrinsic`.
SYMBOLIC_INTRINSICS = frozenset(
    {"ceiling", "ceil", "floor", "int_ceil", "int_floor", "sqrt", "Min", "Max", "Abs", "Mod", "round"}
)

#: Python BUILTINS the symbolic parser also has a counterpart for, mapped to
#: the builtin itself, that counterpart's name, and the arity it applies at.
#: Unlike the names above these are real functions, and over runtime operands
#: they are ordinary elementwise calls (``min(A, B)``). Over operands at least
#: one of which is symbolic they are not:
#: ``dace.map[i * 32:min(N, (i + 1) * 32)]`` is a symbolic bound, and lowering
#: it as a call materializes the bound into a scalar the map then has to read
#: back as a dynamic range.
BUILTIN_SYMBOLIC_INTRINSICS = {"min": (min, "Min", 2), "max": (max, "Max", 2), "abs": (abs, "Abs", 1)}

#: Methods of NumPy universal functions with a replacement
_UFUNC_METHODS = ("reduce", "accumulate", "outer")


def _own_descriptor(descriptor: data.Data) -> data.Data:
    """Returns the descriptor of a new container for the result of a replacement, which can be a view of an argument."""
    if isinstance(descriptor, data.ArrayView):
        return data.Array(descriptor.dtype, descriptor.shape, storage=descriptor.storage, transient=True)
    result = copy.deepcopy(descriptor)
    if isinstance(result, data.DistributedDescriptor):
        result.name = ""  # Declares the variable; the replacement creates the actual descriptor under that name
    else:
        result.transient = True
    return result


def _qualified_object_name(obj: Any, fallback: str | None) -> str | None:
    """The registry-facing qualified name of a resolved Python object."""
    module_name = getattr(obj, "__module__", None)
    object_name = getattr(obj, "__name__", None)
    if module_name and object_name and module_name != "builtins":
        return f"{module_name}.{object_name}"
    if object_name:
        return object_name
    return fallback


def is_registered(name: str | None) -> bool:
    """Whether the replacement registry has a function with this name."""
    return name is not None and oprepo.Replacements.get(name) is not None


def _is_builtin_function(function: Any, name: str) -> bool:
    """
    Whether a function is the one that an unqualified name stands for in the replacement registry: a function of Python,
    ``math``, ``numpy`` or DaCe with this name.
    """
    if any(getattr(module, name, None) is function for module in (builtins, math, numpy)):
        return True
    module = getattr(function, "__module__", None) or type(function).__module__
    return module.split(".")[0] == "dace"


class CallInference:
    """Resolves calls and infers the types of their results, as a part of :class:`.inference.InferenceService`."""

    def __init__(self, inference: "InferenceService"):
        self.inference = inference
        self.context = inference.context

    def infer_call(self, node: ast.Call) -> Inferred | None:
        """
        Infers the result of a call.

        :return: The result, or None if the call has no native form.
        """
        qualname, callee = self.resolve_callee(node.func)
        symbolic_intrinsic = self._symbolic_intrinsic(node, qualname, callee)
        if symbolic_intrinsic is not None:
            return symbolic_intrinsic
        power = self.power_operator(node)
        if power is not None:
            return self.inference.infer(power)
        call = self.resolve_replacement(node)
        return None if call is None else self.replacement_type(call)

    def power_operator(self, node: ast.Call) -> ast.BinOp | None:
        """
        The operator ``a ** b`` for ``numpy.power(a, b)``, as the frontend finds out more about the sign of the exponent
        than the replacement. Returns None for other calls.
        """
        if len(node.args) != 2 or node.keywords or self.resolve_ufunc_call(node) != (numpy.power, None):
            return None
        try:
            operands = [self.inference.infer(argument) for argument in node.args]
        except UnsupportedFeatureError:
            return None
        if any(each.is_pyobject or each.kind not in ("data", "constant", "symbolic") for each in operands):
            return None
        return ast.copy_location(ast.BinOp(left=node.args[0], op=ast.Pow(), right=node.args[1]), node)

    def resolve_callee(self, func: ast.expr) -> tuple[str, Any | None]:
        """
        Resolves the callee of a call, which is a name or an attribute.

        :return: The qualified name as it appears in the replacement registry (``numpy.zeros`` for ``np.zeros``, see
                 :func:`~dace.frontend.python.nextgen.common.normalize_qualname`), and the object, or None if it is not
                 known.
        """
        # Preprocessing inserts global objects as constants
        if isinstance(func, ast.Constant) and not is_literal_constant(func.value):
            resolved = func.value
            candidates = [
                _qualified_object_name(resolved, None),
                getattr(func, "qualname", None) or astutils.rname(func),
            ]
            return self._registered_name(candidates, resolved), resolved

        parts: list[str] = []
        node = func
        while isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        if isinstance(node, ast.Lambda):
            return "lambda", None
        if not isinstance(node, ast.Name):
            return normalize_qualname(astutils.rname(func)), None
        parts.append(node.id)
        parts.reverse()

        root = self._global_value(parts[0])
        resolved = root
        for attribute in parts[1:]:
            if resolved is None:
                break
            resolved = getattr(resolved, attribute, None)

        candidates = [_qualified_object_name(resolved, None)]
        if len(parts) > 1 and isinstance(root, types.ModuleType):
            candidates.append(f"{root.__name__}.{'.'.join(parts[1:])}")  # The public name of the object
        candidates.append(".".join(parts))
        return self._registered_name(candidates, resolved), resolved

    def _registered_name(self, candidates: list[str | None], resolved: Any | None) -> str:
        """
        Selects the name of a callee that the replacement registry contains.

        :param candidates: The possible names, in order of precedence. The last one is the name in the program.
        :param resolved: The callee, if it is known.
        :return: The first name in the registry, or the first name if there is none.
        """
        names = [normalize_qualname(name) for name in candidates if name is not None]
        for name in names[:-1]:
            if is_registered(name):
                return name
        # Another function can have the name of a built-in replacement, such as ``log``, or ``sqrt`` from ``cmath``
        implementation = oprepo.Replacements.get(names[-1])
        if implementation is not None:
            is_builtin = implementation.__module__.startswith("dace.") and "." not in names[-1]
            if resolved is None or not is_builtin or _is_builtin_function(resolved, names[-1]):
                return names[-1]
        return names[0]

    def resolve_ufunc_call(self, node: ast.Call) -> tuple[Any, str | None] | None:
        """
        Resolves a call to a NumPy universal function (``numpy.add(...)``) or one of its methods
        (``numpy.add.reduce(...)``).

        :return: The function and the name of the method, if any, or None for all other calls.
        """
        _, callee = self.resolve_callee(node.func)
        if isinstance(callee, numpy.ufunc):
            return callee, None
        if isinstance(node.func, ast.Attribute) and node.func.attr in _UFUNC_METHODS:
            _, base = self.resolve_callee(node.func.value)
            if isinstance(base, numpy.ufunc):
                return base, node.func.attr
        return None

    def resolve_replacement(self, node: ast.expr, operands: list[Inferred] | None = None) -> ResolvedCall | None:
        """
        Resolves a call, operator, or attribute to a function in the replacement registry.

        Containers are passed to replacements by name, and compile-time values as they are. Any other operand that
        contains data (``numpy.dot(x, y[0])``) is given a name of its own, and becomes a container when the call is
        lowered.

        :param node: A canonical call, unary or binary operator, or attribute.
        :param operands: The inferred operands of an operator, if they are already known.
        :return: The call, or None if no replacement is registered for it or an argument cannot be passed to one.
        """
        call = ResolvedCall(tn.ReplacementCallNode(), {})
        if isinstance(node, ast.Call):
            resolved = self._resolve_replacement_call(node, call)
        elif isinstance(node, ast.Attribute):
            resolved = self._resolve_replacement_attribute(node, call)
        else:
            resolved = self._resolve_replacement_operator(node, call, operands)
        return call if resolved else None

    def _resolve_replacement_call(self, node: ast.Call, call: ResolvedCall) -> bool:
        """Resolves a function, method, or ufunc call. See :meth:`resolve_replacement`."""
        ufunc_form = self.resolve_ufunc_call(node)
        if ufunc_form is not None:
            ufunc, method = ufunc_form
            call.node.ufunc_name, call.node.ufunc_method = ufunc.__name__, method
            call.node.qualname = f"numpy.{ufunc.__name__}" + (f".{method}" if method else "")
            if {keyword.arg for keyword in node.keywords} - _UFUNC_KEYWORDS:
                return False
        elif not self._resolve_method(node, call):
            qualname, _ = self.resolve_callee(node.func)
            if not is_registered(qualname):
                return False
            call.node.qualname = qualname

        try:
            call.node.arguments += [self._replacement_argument(argument, call) for argument in node.args]
            for keyword in node.keywords:
                if keyword.arg is None:
                    return False
                call.node.keyword_arguments[keyword.arg] = self._replacement_argument(keyword.value, call)
        except UnsupportedFeatureError:
            return False
        if ufunc_form is not None and {keyword.arg for keyword in node.keywords} <= {"out"}:
            self._adopt_types(node.args[: ufunc.nin], call)
        return True

    def _adopt_types(self, arguments: list[ast.expr], call: ResolvedCall) -> None:
        """
        Changes the types of Python numbers among the operands of a NumPy universal function to those of the others, as
        for operators. The operation converts their values.
        """
        operands = [each for each in zip(arguments, call.node.arguments) if isinstance(each[1], str)]
        weak = {name for argument, name in operands if self.inference.is_python_number(argument)}
        weak &= call.descriptors.keys()
        types = [call.descriptors[name].dtype for _, name in operands if name in call.descriptors.keys() - weak]
        if not types:
            return
        for name in weak:
            value = call.descriptors[name].dtype.type(1).item()
            dtype = numpy.result_type(*(each.type for each in types), value).type
            call.descriptors[name] = data.Scalar(dtypes.dtype_to_typeclass(dtype))

    def _resolve_method(self, node: ast.Call, call: ResolvedCall) -> bool:
        """
        Resolves the receiver of a method call (``A.sum()``), which is the first argument of the replacement. This is
        a container, or an object that is known at compile time (such as an MPI communicator).
        """
        if not isinstance(node.func, ast.Attribute):
            return False
        receiver, name = node.func.value, node.func.attr
        descriptor = self.bound_descriptor_of(receiver)
        if descriptor is not None:
            if oprepo.Replacements.get_method(type(descriptor), name) is None:
                return False
            call.node.receiver = self._replacement_argument(receiver, call)
        else:
            receiver_object = self.constant_object(receiver)
            if receiver_object is None or oprepo.Replacements.get_method(type(receiver_object), name) is None:
                return False
            call.node.receiver, call.node.receiver_object = astutils.rname(receiver), receiver_object
        call.node.qualname = name
        call.node.arguments = [call.node.receiver]
        return True

    def _resolve_replacement_attribute(self, node: ast.Attribute, call: ResolvedCall) -> bool:
        """Resolves an attribute of a container (``A.T``). See :meth:`resolve_replacement`."""
        descriptor = self.bound_descriptor_of(node.value)
        if descriptor is None or oprepo.Replacements.get_attribute(type(descriptor), node.attr) is None:
            return False
        call.node.qualname = oprepo.attribute_qualname(type(descriptor).__name__, node.attr)
        call.node.arguments = [self._replacement_argument(node.value, call)]
        return True

    def _resolve_replacement_operator(
        self, node: ast.expr, call: ResolvedCall, inferred: list[Inferred] | None
    ) -> bool:
        """
        Resolves an operator that has a meaning of its own for its operand types, such as ``@``. Operators that apply to
        each element are not replacements. See :meth:`resolve_replacement`.
        """
        if not isinstance(node, (ast.BinOp, ast.UnaryOp)):
            return False
        operator = type(node.op).__name__
        operands = [node.left, node.right] if isinstance(node, ast.BinOp) else [node.operand]
        try:
            inferred = inferred or [self.inference.infer(operand) for operand in operands]
        except UnsupportedFeatureError:
            return False
        if any(operand.kind not in ("data", "constant", "symbolic") for operand in inferred):
            return False
        values = [operand.descriptor if operand.is_data else operand.value for operand in inferred]
        implementation = oprepo.Replacements.getop(*oprepo.operator_lookup_arguments(operator, values))
        if implementation is None or oprepo.is_elementwise_operator(implementation):
            return False
        call.node.qualname = oprepo.operator_qualname(operator)
        call.node.arguments = [self._replacement_argument(operand, call) for operand in operands]
        return True

    def _replacement_argument(self, expression: ast.expr, call: ResolvedCall) -> Any:
        """
        Converts an argument to the form that replacements expect.

        :param expression: The argument.
        :param call: The call, to which operands are added.
        :raises UnsupportedFeatureError: If the argument cannot be passed to a replacement.
        """
        if isinstance(expression, ast.Lambda):
            return astutils.LambdaSource(expression)
        inferred = self.inference.infer(expression)
        if inferred.kind in ("constant", "symbolic"):
            return registry_argument_value(inferred.value)
        if inferred.kind == "static":
            elements = [self._replacement_argument(element, call) for element in inferred.value.elements]
            return tuple(elements) if inferred.value.kind == "tuple" else elements
        if inferred.is_data:
            binding = self.context.resolve(expression.id) if isinstance(expression, ast.Name) else None
            if binding is not None and binding.kind == "container":
                name = binding.container
            else:
                name = f"__operand{len(call.expressions)}"
                call.expressions[name] = expression
            if not inferred.is_pyobject or name in self.context.replacement_results.handles:
                call.node.data_arguments.add(name)
                call.descriptors[name] = inferred.descriptor
                return name
        raise self.context.unsupported(
            f"Unsupported argument for a library function: {astutils.unparse(expression)}", expression, "type-inference"
        )

    def replacement_type(self, call: ResolvedCall) -> Inferred | None:
        """
        Infers the result of a replacement.

        :param call: The call.
        :return: The result, or None if the replacement does not support its arguments.
        :raises InvalidProgram: If the call is not valid in Python either.
        """
        node, descriptors = call.node, call.descriptors
        infer_result = oprepo.result_inference(frontend_nodes.find_replacement(node, descriptors))
        if infer_result is not None:
            arguments, keywords = node.arguments, node.keyword_arguments
            try:
                if node.ufunc_name is not None:
                    outputs = infer_result(descriptors, node.ufunc_name, arguments, keywords)
                else:
                    outputs = infer_result(descriptors, *arguments, **keywords)
            except InvalidProgram:
                raise
            except Exception:  # Unsupported arguments are reported with any kind of exception
                return None
            if outputs is None:
                return None
            outputs = [outputs] if isinstance(outputs, data.Data) else list(outputs)
        else:
            result = self.context.replacement_results.run(node, descriptors)
            if result is None:
                return None
            if result.is_compile_time_value:
                kind = "symbolic" if symbolic.issymbolic(result.value) else "constant"
                return Inferred(kind=kind, value=result.value)
            outputs = [_own_descriptor(descriptor) for descriptor in result.descriptors]
        if not outputs:
            return Inferred(kind="none")
        if len(outputs) == 1:
            return Inferred(kind="data", descriptor=outputs[0])
        return Inferred(kind="data-tuple", descriptors=tuple(outputs))

    def symbolic_intrinsic_value(self, node: ast.Call) -> Any | None:
        """The symbolic value of a call to a function in :data:`SYMBOLIC_INTRINSICS`, or None for all other calls."""
        qualname, callee = self.resolve_callee(node.func)
        inferred = self._symbolic_intrinsic(node, qualname, callee)
        return None if inferred is None else inferred.value

    def _symbolic_intrinsic(self, node: ast.Call, qualname: str, callee: Any | None) -> Inferred | None:
        """
        Evaluates a function that only symbolic expressions have, such as ``ceiling(N / 32)`` in the range of a map.

        Such functions are not defined in the program. The builtin functions in :data:`BUILTIN_SYMBOLIC_INTRINSICS` are
        symbolic if one of their arguments is.
        """
        if node.keywords:
            return None
        builtin = BUILTIN_SYMBOLIC_INTRINSICS.get(qualname)
        if builtin is not None and callee in (None, builtin[0]):
            _, name, arity = builtin
            if len(node.args) != arity:
                return None  # e.g. ``min(sequence)``, which is not Min at all
        elif callee is None and qualname in SYMBOLIC_INTRINSICS:
            builtin, name = None, qualname
        else:
            return None
        try:
            operands = [self.inference.infer(argument) for argument in node.args]
        except UnsupportedFeatureError:
            return None
        if not operands or any(operand.kind not in ("constant", "symbolic") for operand in operands):
            return None
        if builtin is not None and not any(operand.kind == "symbolic" for operand in operands):
            return None
        # Created from the values, since the names of temporaries (``__anf0 = N / 32``) would become integer symbols
        arguments = ", ".join(str(operand.value) for operand in operands)
        try:
            return Inferred(kind="symbolic", value=symbolic.pystr_to_symbolic(f"{name}({arguments})"))
        except Exception:
            return None

    def constant_object(self, node: ast.expr) -> Any | None:
        """
        The Python object that a name refers to, such as an MPI communicator, which can have methods with a replacement.
        Returns None for other expressions, and for numbers, strings, and collections.
        """
        if not isinstance(node, ast.Name):
            return None
        try:
            inferred = self.inference.infer(node)
        except UnsupportedFeatureError:
            return None
        if inferred.kind != "constant":
            return None
        value = inferred.value
        if value is None or isinstance(value, (numbers.Number, str, bytes, bool, type, tuple, list, dict, set)):
            return None
        return value

    def bound_descriptor_of(self, node: ast.expr) -> data.Data | None:
        """The descriptor of a container, or of an attribute or subscript that contains data, or None for all others."""
        if isinstance(node, ast.Name):
            binding = self.context.resolve(node.id)
            if binding is not None and binding.kind == "container":
                return self.context.containers[binding.container]
            return None
        if isinstance(node, (ast.Subscript, ast.Attribute)):
            try:
                inferred = self.inference.infer(node)
            except UnsupportedFeatureError:
                return None
            if inferred.is_data:
                return inferred.descriptor
        return None

    def _global_value(self, name: str) -> Any | None:
        """The value of a global name or of an imported module, which preprocessing refers to by its real name."""
        if name in self.context.globals:
            return self.context.globals[name]
        for value in self.context.globals.values():
            if isinstance(value, types.ModuleType) and value.__name__ == name:
                return value
        return None
