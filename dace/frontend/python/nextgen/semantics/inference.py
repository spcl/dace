# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Infers the type and value of canonical expressions.

Since canonical expressions contain at most one operation, inference considers only one operator at a time. Lowering
rules call it when they need a type, and there is no separate pass. Data accesses are in :mod:`.accesses`, calls in
:mod:`.calls`, and rules for types and shapes in :mod:`.inferred`.
"""

import ast
import contextlib
import numbers
from typing import Any

import numpy
import sympy

from dace import data, dtypes, symbolic
from dace.frontend.python import astutils
from dace.frontend.python.common import DaceSyntaxError, DaceUsageError, InvalidProgram
from dace.frontend.python.iterators import UNARY_OPERATORS
from dace.frontend.python.nextgen.common import (
    UnsupportedFeatureError,
    symbolic_expression,
)
from dace.frontend.python.nextgen.semantics import none_tests, values
from dace.frontend.python.nextgen.semantics.accesses import AccessInference
from dace.frontend.python.nextgen.semantics.calls import CallInference
from dace.frontend.python.nextgen.semantics.context import ProgramContext
from dace.frontend.python.nextgen.semantics.inferred import (
    WEAK_KIND_DEFAULTS,
    Inferred,
    broadcast_shapes,
    dtype_kind_rank,
    is_fractional,
    symbolic_number,
    weak_scalar_rank,
    with_operand_storage,
)
from dace.frontend.python.nextgen.semantics.values import StaticSequence

#: The attributes of arrays that are known at compile time. Others differ from NumPy (``strides``) or are internal
DESCRIPTOR_PROPERTIES: dict[str, Any] = {
    "dtype": lambda descriptor: descriptor.dtype,
    "shape": lambda descriptor: tuple(descriptor.shape) if isinstance(descriptor, data.Array) else None,
    "ndim": lambda descriptor: len(descriptor.shape) if isinstance(descriptor, data.Array) else None,
}


def _is_numpy_integer(dtype: Any) -> bool:
    """Whether a value is an integer type, as opposed to the value of a Python number."""
    return isinstance(dtype, dtypes.typeclass) and dtype in dtypes.INTEGER_TYPES and dtype != dtypes.bool_


class InferenceService:
    """Classifies canonical expressions against a :class:`ProgramContext`."""

    def __init__(self, context: ProgramContext):
        self.context = context
        self.calls = CallInference(self)
        self.accesses = AccessInference(self)

    def infer(self, node: ast.expr) -> Inferred:
        """
        Infers the kind, type and value of a canonical expression.

        :raises UnsupportedFeatureError: If the expression cannot be inferred.
        """
        if isinstance(node, ast.Constant):
            return Inferred(kind="constant", value=node.value)
        if isinstance(node, (ast.List, ast.Tuple)):
            sequence_kind = "list" if isinstance(node, ast.List) else "tuple"
            return Inferred(kind="static", value=StaticSequence(elements=list(node.elts), kind=sequence_kind))
        if isinstance(node, ast.Name):
            return self._infer_name(node)
        if isinstance(node, ast.Attribute):
            return self._infer_attribute(node)
        if isinstance(node, ast.UnaryOp):
            operand = self.infer(node.operand)
            if isinstance(node.op, ast.Not):
                return self._infer_not(node, operand)
            if operand.kind == "constant":
                try:
                    return Inferred(kind="constant", value=UNARY_OPERATORS[type(node.op)](operand.value))
                except (KeyError, TypeError):
                    pass
            if operand.kind == "symbolic":
                expression = self._symbolic_expression(node)
                return Inferred(kind="symbolic", value=expression, value_dtype=operand.value_dtype)
            return self._infer_unary_operator(node, operand)
        if isinstance(node, ast.Subscript):
            return self.accesses.infer_subscript(node)
        if isinstance(node, (ast.BinOp, ast.Compare, ast.BoolOp)):
            return self._infer_operator(node)
        if isinstance(node, ast.IfExp):  # Only sizes that depend on the sign of an index contain such an expression
            operands = [self.infer(each) for each in (node.test, node.body, node.orelse)]
            if all(each.kind in ("symbolic", "constant") for each in operands):
                return Inferred(kind="symbolic", value=self._symbolic_expression(node))
        if isinstance(node, ast.Call):
            inferred = self.calls.infer_call(node)
            if inferred is not None and inferred.kind != "none":
                return inferred
        raise self.context.unsupported(
            f"Cannot infer type of expression: {astutils.unparse(node)}", node, "type-inference"
        )

    def _infer_unary_operator(self, node: ast.UnaryOp, operand: Inferred) -> Inferred:
        """Infers ``-x``, ``+x`` or ``~x`` of data, which keeps the type unless it is boolean."""
        if operand.descriptor is None or operand.descriptor.dtype not in (dtypes.bool, dtypes.bool_):
            return operand
        if self.is_python_number(node.operand):
            return Inferred(kind="data", descriptor=data.Scalar(dtypes.int64))
        if isinstance(node.op, ast.Invert):
            return operand
        raise self.context.unsupported("NumPy does not support the sign of a boolean value", node, "operator")

    def is_nonnegative(self, index: ast.expr, extent: symbolic.SymbolicType) -> bool | None:
        """
        Finds out the sign of an index expression (see :meth:`.ProgramContext.is_nonnegative`).

        :return: True if it is never negative, False if it is always negative, or None if this is not known.
        """
        inferred = self.infer(index)
        if inferred.kind not in ("symbolic", "constant"):
            return None
        value = int(inferred.value) if isinstance(inferred.value, bool) else inferred.value
        return self.context.is_nonnegative(value, extent)

    def constant_int(self, node: ast.expr) -> int | None:
        """The value of an expression, if it is a compile-time integer, or None."""
        value = self.constant_value(node)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        return None

    def constant_value(self, node: ast.expr) -> Any:
        """The value of an expression, if it is known at compile time and not symbolic, or None."""
        try:
            inferred = self.infer(node)
        except UnsupportedFeatureError:
            return None
        if inferred.kind == "constant":
            return inferred.value
        return None

    def sequence_constants(self, sequence: StaticSequence) -> list[Any]:
        """
        The values of all elements of a static sequence, which can contain other sequences.

        :raises UnsupportedFeatureError: If an element is not known at compile time.
        """
        result = []
        for element in sequence.elements:
            value = self.constant_value(element)
            if value is None:
                nested = self.static_sequence(element)
                if nested is not None:
                    result.append(self.sequence_constants(nested))
                    continue
                raise self.context.unsupported(
                    f'Python sequence element "{astutils.unparse(element)}" is not a compile-time constant',
                    element,
                    "static-sequence",
                )
            result.append(value)
        return result

    def static_sequence(self, node: ast.expr) -> StaticSequence | None:
        """The compile-time tuple or list that an expression refers to, or None."""
        try:
            inferred = self.infer(node)
        except UnsupportedFeatureError:
            return None
        return inferred.value if inferred.kind == "static" else None

    def has_runtime_elements(self, sequence: StaticSequence) -> bool:
        """Whether a sequence contains values that are not known at compile time."""
        try:
            self.sequence_constants(sequence)
            return False
        except UnsupportedFeatureError:
            return True

    def sequence_descriptor(self, sequence: StaticSequence) -> data.Array:
        """
        The descriptor of the array that a static sequence materializes to.

        :raises UnsupportedFeatureError: If the elements do not form an array.
        """
        if self.has_runtime_elements(sequence):
            elements = [self.infer(element) for element in sequence.elements]
            shapes = [
                tuple(each.descriptor.shape) if each.is_data and isinstance(each.descriptor, data.Array) else ()
                for each in elements
            ]
            element_types = [self.dtype_of(each) for each in elements]
            is_object = [isinstance(each, dtypes.pyobject) for each in element_types]  # Not convertible to numbers
            is_mixed = any(is_object) and not all(is_object)
            if None in element_types or is_mixed or any(shape != shapes[0] for shape in shapes):
                raise self.context.unsupported(
                    "The elements of a sequence have different shapes or unknown types", None, "static-sequence"
                )
            return data.Array(dtypes.result_type_of(*element_types), [len(elements), *shapes[0]])
        array = numpy.array(self.sequence_constants(sequence))
        return data.Array(dtypes.dtype_to_typeclass(array.dtype.type), list(array.shape))

    def _infer_name(self, node: ast.Name) -> Inferred:
        binding = self.context.resolve(node.id)
        if binding is not None:
            if binding.kind == "container":
                # The value of a temporary is known if it is symbolic
                symbolic_value = self.context.symbolic_scalar_values.get(binding.container)
                if symbolic_value is not None:
                    dtype = self.context.containers[binding.container].dtype
                    return Inferred(kind="symbolic", value=symbolic_value, value_dtype=dtype)
                return Inferred(kind="data", descriptor=self.context.containers[binding.container])
            if binding.kind == "symbol":
                return Inferred(kind="symbolic", value=self.context.symbol_of(node.id))
            if binding.kind == "static":
                return Inferred(kind="static", value=self.context.static_values[node.id])
            if binding.kind == "constant":
                value = self.context.constant_values[node.id]
                if symbolic.issymbolic(value):
                    return Inferred(kind="symbolic", value=value)
                return Inferred(kind="constant", value=value)
        if node.id in self.context.symbols:
            return Inferred(kind="symbolic", value=self.context.symbols[node.id])
        if node.id in self.context.constants:
            return Inferred(kind="constant", value=self.context.constants[node.id][1])
        if node.id in self.context.globals:
            value = self.context.globals[node.id]
            if isinstance(value, symbolic.symbol):
                return Inferred(kind="symbolic", value=value)
            return Inferred(kind="constant", value=value)
        raise self.context.unsupported(f'Use of undefined name "{node.id}"', node, "undefined-name")

    def _infer_attribute(self, node: ast.Attribute) -> Inferred:
        """
        Infers a member of a structure, an attribute that contains data (``A.T``), or an attribute of a compile-time
        object.
        """
        if isinstance(node.value, ast.Name):
            member = self.context.member_access_of(node.value.id, node.attr)
            if member is not None:
                return Inferred(kind="data", descriptor=member[1])
            binding = self.context.resolve(node.value.id)
            # For example, a member of an ``Enum``
            if binding is not None and binding.kind == "constant":
                base_value = self.context.constant_values[node.value.id]
                if hasattr(base_value, node.attr):
                    return Inferred(kind="constant", value=getattr(base_value, node.attr))
            if binding is not None and binding.kind == "container":
                descriptor = self.context.containers[binding.container]
                query = DESCRIPTOR_PROPERTIES.get(node.attr)
                if query is not None:
                    value = query(descriptor)
                    if value is not None:
                        return Inferred(kind="constant", value=value)
        if isinstance(node.value, (ast.Name, ast.Attribute)):
            dtype = self._numpy_dtype(node.value)
            # The program uses its own type objects, but ``a.dtype.name`` refers to the one of NumPy
            if dtype is not None and isinstance(getattr(dtype, node.attr, None), (str, int)):
                return Inferred(kind="constant", value=getattr(dtype, node.attr))
        call = self.calls.resolve_replacement(node)
        if call is not None:
            inferred = self.calls.replacement_type(call)
            if inferred is not None:
                return inferred
        _, resolved = self.calls.resolve_callee(node)
        if resolved is not None:
            if isinstance(resolved, symbolic.symbol):
                return Inferred(kind="symbolic", value=resolved)
            return Inferred(kind="constant", value=resolved)
        raise self.context.unsupported(
            f"Cannot infer type of expression: {astutils.unparse(node)}", node, "type-inference"
        )

    def _numpy_dtype(self, node: ast.Name | ast.Attribute) -> numpy.dtype | None:
        """The NumPy type object that an expression such as ``a.dtype`` refers to, or None if it is something else."""
        value = None
        if isinstance(node, ast.Name):
            binding = self.context.resolve(node.id)
            value = self.context.constant_values[node.id] if binding and binding.kind == "constant" else None
        elif node.attr == "dtype":
            try:
                value = self.infer(node).value
            except UnsupportedFeatureError:
                return None
        if type(value) is not dtypes.typeclass or value.type is None:
            return None
        return numpy.dtype(value.type)

    def dtype_of(self, inferred: Inferred) -> dtypes.typeclass | None:
        """
        The type of a result. Symbols have the type that the program declares, as the one in symbolic expressions may
        differ.
        """
        if inferred.value_dtype is None and (inferred.kind == "symbolic" or isinstance(inferred.value, sympy.Basic)):
            return self.symbolic_dtype(inferred.value)
        return inferred.dtype

    def symbolic_dtype(self, expression: Any) -> dtypes.typeclass:
        """The type of a symbolic expression, from the types that the program declares for its symbols."""
        found: list[dtypes.typeclass] = []
        for free_symbol in getattr(expression, "free_symbols", ()):
            name = str(free_symbol)
            registered = self.context.symbols.get(name)
            if registered is None:
                global_value = self.context.globals.get(name)
                if isinstance(global_value, symbolic.symbol):
                    registered = global_value
            candidate = registered if registered is not None else free_symbol
            found.append(getattr(candidate, "dtype", symbolic.DEFAULT_SYMBOL_TYPE))
        is_floating = is_fractional(expression) or self.context.has_floating_power(expression)
        if found and is_floating and not any(dtype_kind_rank(dtype) > 1 for dtype in found):
            return dtypes.float64
        if not found:
            # Without symbols, the expression is a number (``1.0 - 0.5``) that is not necessarily an integer
            number = symbolic_number(expression)
            if number is not None:
                return dtypes.dtype_to_typeclass(type(number))
            return symbolic.DEFAULT_SYMBOL_TYPE
        return dtypes.result_type_of(found[0], *found[1:]) if len(found) > 1 else found[0]

    def compile_time_expression(self, node: ast.expr) -> ast.expr | None:
        """
        Finds the value of a name, attribute or subscript that is known at compile time, such as ``n`` after
        ``n = len(A)``, or ``A.shape[0]``. Generated code cannot refer to such names.

        :param node: The expression.
        :return: An expression for the value that only uses repository names, or None if the value is not known or
                 generated code cannot represent it.
        """
        if isinstance(node, ast.Name):
            binding = self.context.resolve(node.id)
            if binding is None or binding.kind not in ("constant", "symbol"):
                return None
        try:
            inferred = self.infer(node)
        except (UnsupportedFeatureError, DaceSyntaxError):
            return None
        if inferred.kind not in ("constant", "symbolic"):
            return None
        result = values.value_expression(inferred.value)
        return None if result is None else ast.fix_missing_locations(ast.copy_location(result, node))

    def _symbolic_expression(self, node: ast.expr) -> Any:
        """
        Converts an expression of compile-time values to a symbolic expression, in which names of temporaries are
        replaced by their values and symbols have the type that the program declares.
        """
        node = astutils.copy_tree(node)
        subscripts = {
            id(child): self.compile_time_expression(child)
            for child in ast.walk(node)
            if isinstance(child, (ast.Subscript, ast.Attribute))
        }
        node = astutils.ReplaceNodes(subscripts).visit(node)
        if not isinstance(node, ast.BoolOp):
            # ``True`` is a number in Python, but not in symbolic expressions
            constants = {id(child): child.value for child in ast.walk(node) if isinstance(child, ast.Constant)}
            numbers_of_booleans = {
                key: ast.Constant(value=int(value)) for key, value in constants.items() if isinstance(value, bool)
            }
            node = astutils.ReplaceNodes(numbers_of_booleans).visit(node)
        expr = symbolic_expression(node)
        if not hasattr(expr, "free_symbols"):
            return expr
        replacements = {}
        for free_symbol in expr.free_symbols:
            name = str(free_symbol)
            binding = self.context.resolve(name)
            if binding is not None and binding.kind == "container":
                value = self.context.symbolic_scalar_values.get(binding.container)
                if value is not None:
                    replacements[free_symbol] = value
                    continue
            if binding is not None and binding.kind == "constant":
                value = self.context.constant_values[name]
                if symbolic.issymbolic(value) or isinstance(value, numbers.Number):
                    replacements[free_symbol] = value
                continue
            registered = self.context.symbols.get(name)
            if registered is None:
                # Symbols of inlined callees resolve through their globals
                global_value = self.context.globals.get(name)
                if isinstance(global_value, symbolic.symbol):
                    registered = global_value
            if registered is not None and registered is not free_symbol:
                replacements[free_symbol] = registered
        return self.context.integer_powers(expr.subs(replacements) if replacements else expr)

    def _compare_sequences(self, node: ast.Compare, operands: list[Inferred]) -> Inferred:
        """
        Evaluates a comparison with tuples and lists, or a test whether they contain a value.

        :raises UnsupportedFeatureError: If the values are only known at run time.
        """
        values_of_operands = []
        for operand in operands:
            if operand.kind == "symbolic":
                raise self.context.unsupported("Only Python can compare this sequence", node, "static-sequence")
            value = operand.value
            if operand.kind == "static":
                elements = self.sequence_constants(operand.value)
                value = tuple(elements) if operand.value.kind == "tuple" else elements
            values_of_operands.append(value)
        return Inferred(kind="constant", value=values.evaluate_operator(node, values_of_operands))

    def _infer_operator(self, node: ast.expr) -> Inferred:
        if isinstance(node, ast.Compare):
            identity = none_tests.fold_none_test(node, self) or none_tests.fold_identity(node, self)
            if identity is not None:
                return identity
        if isinstance(node, ast.BinOp):
            operands = [self.infer(node.left), self.infer(node.right)]
        elif isinstance(node, ast.Compare):
            operands = [self.infer(node.left)] + [self.infer(c) for c in node.comparators]
        else:  # BoolOp
            operands = [self.infer(v) for v in node.values]
        inferred_operands = operands

        if isinstance(node, ast.Compare) and any(op.kind == "static" for op in operands):
            if not any(op.is_data for op in operands):
                return self._compare_sequences(node, operands)

        # Operators of tuples and lists are evaluated at compile time, unless they are arrays in an operation with data
        if isinstance(node, ast.BinOp) and any(op.kind == "static" for op in operands):
            if not any(op.is_data for op in operands):
                left_sequence = operands[0].value if operands[0].kind == "static" else None
                right_sequence = operands[1].value if operands[1].kind == "static" else None
                return Inferred(
                    kind="static", value=values.fold_binop(node, left_sequence, right_sequence, self.constant_int)
                )
            operands = [
                Inferred(kind="data", descriptor=self.sequence_descriptor(op.value)) if op.kind == "static" else op
                for op in operands
            ]

        if any(op.is_pyobject for op in operands):
            return Inferred(kind="data", descriptor=data.Scalar(dtypes.pyobject()))
        if any(op.is_data and isinstance(op.descriptor, data.Stream) for op in operands):
            raise self.context.unsupported("Streams have methods instead of operators", node, "stream-operator")

        if not isinstance(node, ast.BoolOp) and all(op.kind == "constant" for op in operands):
            return Inferred(kind="constant", value=values.evaluate_operator(node, [op.value for op in operands]))
        if not isinstance(node, ast.BoolOp) and any(op.has_operator_methods for op in operands):
            return Inferred(kind="data", descriptor=data.Scalar(dtypes.pyobject()))  # The result of its method
        if isinstance(node, ast.BinOp) and any(isinstance(op.value, (str, bytes)) for op in operands):
            raise self.context.unsupported(
                f"Only Python can compute {astutils.unparse(node)}, which contains a string", node, "string"
            )

        result_dtype = self._operation_dtype(node, operands, inferred_operands)
        data_operands = [op for op in operands if op.is_data]
        if not data_operands:
            if isinstance(node, ast.BoolOp):
                index = self._boolop_decider_index(node, operands)
                if index is not None:
                    return operands[index]
            if not numpy.issubdtype(result_dtype.type, numpy.complexfloating):
                return Inferred(kind="symbolic", value=self._symbolic_expression(node), value_dtype=result_dtype)
            # Symbolic expressions represent real numbers
            return Inferred(kind="data", descriptor=data.Scalar(result_dtype))

        # Operators that do not apply to each element, such as ``@``
        replacement = self.calls.resolve_replacement(node, inferred_operands)
        if replacement is not None:
            result = self.calls.replacement_type(replacement)
            if result is None or not result.is_data:
                raise self.context.unsupported(
                    f"Cannot determine the result of {astutils.unparse(node)}", node, "type-inference"
                )
            return with_operand_storage(result, data_operands)

        shape: tuple[Any, ...] = ()
        for operand in data_operands:
            operand_shape = tuple(operand.descriptor.shape) if isinstance(operand.descriptor, data.Array) else ()
            shape = broadcast_shapes(shape, operand_shape)
        if not shape:
            return with_operand_storage(Inferred(kind="data", descriptor=data.Scalar(result_dtype)), data_operands)
        return with_operand_storage(
            Inferred(kind="data", descriptor=data.Array(result_dtype, list(shape))), data_operands
        )

    def boolop_decider(self, node: ast.BoolOp) -> ast.expr | None:
        """
        The operand whose value ``and``/``or`` returns (``N or False`` is ``N``), or None if it is not known at compile
        time.
        """
        try:
            operands = [self.infer(value) for value in node.values]
        except UnsupportedFeatureError:
            return None
        if any(operand.is_data or operand.kind not in ("constant", "symbolic") for operand in operands):
            return None
        index = self._boolop_decider_index(node, operands)
        return None if index is None else node.values[index]

    def _boolop_decider_index(self, node: ast.BoolOp, operands: list["Inferred"]) -> int | None:
        """The index of the operand whose value ``and``/``or`` returns, or None if it is not known at compile time."""
        decides = isinstance(node.op, ast.Or)
        for index, operand in enumerate(operands[:-1]):
            try:
                truthy = bool(operand.value)
            except TypeError:
                return None
            if truthy is decides:
                return index
        return len(operands) - 1

    def binary_operation_dtype(
        self, node: ast.BinOp, operands: list[Inferred] | None = None
    ) -> dtypes.typeclass | None:
        """
        The type in which a binary operation is computed, which is also the type of its result.

        :param node: The operation.
        :param operands: The result of :meth:`infer` for each operand, if it is already known.
        :return: The type, or None if the operands have no such type.
        :raises InvalidProgram: If the operator does not support the types, such as ``float & float``.
        :raises UnsupportedFeatureError: If NumPy raises an exception.
        """
        from dace.frontend.python.replacements.operators import result_type

        arguments = self.binary_operand_values(node, operands)
        if arguments is None:
            return None
        try:
            restype, _ = result_type(arguments, type(node.op).__name__, self.has_nonnegative_exponent(node))
        except InvalidProgram as error:
            if isinstance(node.op, (ast.LShift, ast.RShift)):  # ``A >> B`` can look like a memlet. Python explains it
                raise self.context.unsupported(str(error), node, "operator") from error
            raise
        except Exception:
            return None
        if not isinstance(restype, dtypes.typeclass):
            return None
        self._check_numpy_types(node, arguments, restype)
        return restype

    def _check_numpy_types(self, node: ast.BinOp, arguments: list[Any], result: dtypes.typeclass) -> None:
        """
        Finds operations that are errors in NumPy although their operands have numeric types.

        :param arguments: The result of :meth:`binary_operand_values`.
        :param result: The type of the result.
        """
        types = [each.dtype if isinstance(each, data.Data) else each for each in arguments]
        for value, other in zip(types, reversed(types)):
            if type(value) is int and _is_numpy_integer(other):
                limits = numpy.iinfo(other.type)
                if not limits.min <= value <= limits.max:
                    message = f"The Python integer {value} is out of bounds for {other}"
                    raise self.context.unsupported(message, node, "operator")
        if isinstance(node.op, ast.Sub) and result in (dtypes.bool, dtypes.bool_):
            raise self.context.unsupported("NumPy does not support the difference of boolean values", node, "operator")

    def has_nonnegative_exponent(self, node: ast.expr) -> bool:
        """Whether an expression is a power whose exponent is known to be nonnegative."""
        if not isinstance(node, ast.BinOp) or not isinstance(node.op, ast.Pow):
            return False
        if self.is_never_negative(node.right):
            return True
        self._note_missing_assumptions(node)
        return False

    def is_never_negative(self, node: ast.expr) -> bool:
        """Whether an integer is known to be nonnegative, including those that are only computed at run time."""
        inferred = self.infer(node)
        dtype = self.dtype_of(inferred)
        if isinstance(dtype, dtypes.typeclass) and dtype.type is not None and numpy.dtype(dtype.type).kind in "bu":
            return True
        if not inferred.is_data:
            return self.is_nonnegative(node, 1) is True
        if isinstance(node, ast.Name) and isinstance(inferred.descriptor, data.Scalar):
            # Conditions, assertions and assignments before this point may contain the sign
            return self.context.is_nonnegative(symbolic.symbol(node.id), 1) is True
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Mult, ast.FloorDiv, ast.Mod)):
            return self.is_never_negative(node.right) and (
                isinstance(node.op, ast.Mod) or self.is_never_negative(node.left)
            )
        if isinstance(node, ast.Call) and node.args:
            name, _ = self.calls.resolve_callee(node.func)
            if name in ("min", "max") and len(node.args) > 1:
                results = map(self.is_never_negative, node.args)
                return all(results) if name == "min" else any(results)
            if name in ("abs", "len", "numpy.abs", "numpy.absolute"):
                return True
            is_conversion = name.rsplit(".", 1)[-1] in ("int", "int32", "int64")
            return is_conversion and self.is_never_negative(node.args[0])
        return False

    def _note_missing_assumptions(self, node: ast.BinOp) -> None:
        """Records a power of integers that would be an integer if a symbol of the program was known to be positive."""
        exponent = self.infer(node.right)
        if exponent.kind != "symbolic" or self.dtype_of(self.infer(node.left)) not in dtypes.INTEGER_TYPES:
            return
        context, value = self.context, symbolic.pystr_to_symbolic(exponent.value)
        names = {name for name in symbolic.symlist(value) if name not in context.active_symbols}
        unknown = {name for name in names if context.is_nonnegative(symbolic.symbol(name), 1) is None}
        if not unknown or any(name in context.containers or name in context.deferred_symbols for name in unknown):
            return
        positive = symbolic.replace_symbols(value, {name: symbolic.symbol(name, positive=True) for name in unknown})
        if context.is_nonnegative(positive, 1) is not True:
            return
        location = context.filename, getattr(node, "lineno", 0), context.describe_expression(node)
        if location not in context.powers_without_assumptions:
            context.powers_without_assumptions[location] = min(unknown)

    def require_integer(self, node: ast.expr, purpose: str, allow_symbolic: bool = False) -> None:
        """
        Checks a value that must be an integer, which can also be a tuple or list of values.

        :param purpose: What the value is used for, such as "an index".
        :param allow_symbolic: Whether to accept all expressions of symbols, such as ``N / 2``.
        :raises DaceUsageError: If the value is a floating-point number.
        """
        try:
            inferred = self.infer(node)
        except UnsupportedFeatureError:
            return
        if inferred.kind == "static":
            for element in inferred.value.elements:
                if isinstance(element, ast.expr):
                    self.require_integer(element, purpose)
            return
        source = self.context.expression_sources.get(node.id, node) if isinstance(node, ast.Name) else node
        if inferred.is_data:
            dtype = inferred.descriptor.dtype if isinstance(inferred.descriptor, data.Scalar) else None
        elif allow_symbolic:
            return
        else:
            dtype = self.dtype_of(inferred)
            if dtype in dtypes.INTEGER_TYPES and isinstance(
                source, ast.BinOp
            ):  # ``4 * N / 2`` is simplified to ``2 * N``
                with contextlib.suppress(UnsupportedFeatureError):
                    dtype = self.dtype_of(self.infer(source))
        if dtype not in dtypes.FLOAT_TYPES:
            return
        text = self.context.describe_expression(node)
        advice = "convert it (int(...), dace.int64(...), np.int64(...)) or assign it to an integer variable"
        if isinstance(source, ast.BinOp) and isinstance(source.op, ast.Div):
            operands = [self.dtype_of(self.infer(each)) for each in (source.left, source.right)]
            if all(each in dtypes.INTEGER_TYPES for each in operands):
                quotient = ast.BinOp(left=source.left, op=ast.FloorDiv(), right=source.right)
                advice = f'use "{self.context.describe_expression(quotient)}", {advice}'
        raise DaceUsageError(
            None,
            node,
            f'Expected an integer as {purpose}, but "{text}" has type {dtype.to_string()}.\nIf it is an integer, {advice} '
            "(m: dace.int64 = ...).",
        )

    def is_integer_power(self, node: ast.expr) -> bool:
        """Whether an expression is a power of integers that may be an integer: the exponent is not a negative literal."""
        if not isinstance(node, ast.BinOp) or not isinstance(node.op, ast.Pow):
            return False
        if self.is_nonnegative(node.right, 1) is False:
            return False
        types = [self.dtype_of(self.infer(each)) for each in (node.left, node.right)]
        return all(isinstance(each, dtypes.typeclass) and each in dtypes.INTEGER_TYPES for each in types)

    def is_python_number(self, expression: ast.expr) -> bool:
        """
        Whether an expression that is not a literal is a Python number, such as the variable of a loop or a size. In
        contrast to NumPy scalars, they adopt the type of other operands, and their operators have the rules of Python.
        Symbols of the program have the type of their declaration instead.
        """
        if isinstance(expression, ast.UnaryOp):
            return isinstance(expression.op, ast.Not) or self.is_python_number(expression.operand)
        if isinstance(expression, ast.Subscript):
            return isinstance(expression.value, ast.Attribute) and expression.value.attr == "shape"
        return isinstance(expression, ast.Name) and expression.id in self.context.python_number_names

    def binary_operand_values(
        self, node: ast.BinOp | ast.Compare, operands: list[Inferred] | None = None
    ) -> list[Any] | None:
        """
        The operands of a binary operator in the form that ``replacements.operators.result_type`` expects: descriptors
        for data, types for symbols, and values for Python numbers, since they do not determine the type of the result.
        If the value of a Python number is not known, any other value of its type stands for it. Returns None if there is
        another operand.

        :param node: The operation.
        :param operands: The result of :meth:`infer` for each operand, if it is already known.
        """
        values: list[Any] = []
        expressions = (node.left, node.right if isinstance(node, ast.BinOp) else node.comparators[0])
        for expression, operand in zip(expressions, operands or [self.infer(each) for each in expressions]):
            if operand.is_data and self.is_python_number(expression):
                values.append(operand.descriptor.dtype.type(1).item())
            elif operand.is_data:
                values.append(operand.descriptor)
            elif operand.kind == "constant" and isinstance(operand.value, (numbers.Number, numpy.bool_)):
                values.append(operand.value)
            elif operand.kind == "symbolic":
                value, dtype = symbolic_number(operand.value), self.dtype_of(operand)
                if not self.is_python_number(expression):
                    values.append(dtype)
                else:
                    representative = dtype.type(1).item()
                    values.append(representative if value is None else type(representative)(value))
            else:
                return None
        return values

    def _operation_dtype(
        self, node: ast.expr, operands: list[Inferred], inferred_operands: list[Inferred]
    ) -> dtypes.typeclass:
        """
        The type of the result of an operator.

        As in NumPy 2 (NEP 50), literals adopt the type of the other operands, unless their kind is higher.

        :param node: The operator.
        :param operands: The operands, with arrays in place of static sequences.
        :param inferred_operands: The results of :meth:`infer` for the operands.
        """
        if isinstance(node, ast.Compare):
            return dtypes.bool_
        if isinstance(node, ast.BinOp):
            result = self.binary_operation_dtype(node, inferred_operands)
            if result is not None:
                return result
        elif any(any(size != 1 for size in operand.descriptor.shape) for operand in operands if operand.is_data):
            return (
                dtypes.bool_
            )  # NumPy does not support ``and`` and ``or`` of arrays: Computes the truth of each element
        # Operands that ``binary_operation_dtype`` does not support
        strong: list[dtypes.typeclass] = []
        weak_rank: int | None = None
        for operand in operands:
            rank = weak_scalar_rank(operand)
            if rank is not None:
                weak_rank = rank if weak_rank is None else max(weak_rank, rank)
                continue
            dtype = self.dtype_of(operand)
            if dtype is not None:
                strong.append(dtype)
        if not strong:
            if weak_rank is None and isinstance(node, ast.BoolOp):
                return dtypes.bool_
            if weak_rank is None:
                raise UnsupportedFeatureError(
                    "Cannot determine operator result type", self.context.filename, category="type-inference"
                )
            return WEAK_KIND_DEFAULTS[weak_rank]
        result = dtypes.result_type_of(strong[0], *strong[1:]) if len(strong) > 1 else strong[0]
        if weak_rank is not None and weak_rank > dtype_kind_rank(result):
            result = dtypes.result_type_of(result, WEAK_KIND_DEFAULTS[weak_rank])
        return result

    def _infer_not(self, node: ast.UnaryOp, operand: Inferred) -> Inferred:
        if operand.is_data:
            descriptor = operand.descriptor
            if isinstance(descriptor, data.Array):
                return Inferred(kind="data", descriptor=data.Array(dtypes.bool_, list(descriptor.shape)))
            return Inferred(kind="data", descriptor=data.Scalar(dtypes.bool_))
        if operand.kind == "constant":
            return Inferred(kind="constant", value=not operand.value)
        if operand.kind == "symbolic":
            is_number = not isinstance(operand.value, sympy.logic.boolalg.Boolean) or operand.value.is_Symbol
            if is_number:
                node = ast.Compare(left=node.operand, ops=[ast.Eq()], comparators=[ast.Constant(value=0)])
            return Inferred(kind="symbolic", value=self._symbolic_expression(node), value_dtype=dtypes.bool_)
        raise self.context.unsupported(f"Cannot evaluate {astutils.unparse(node)}", node, "type-inference")
