# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Conversion of compile-time Python sequences (see :mod:`~dace.frontend.python.nextgen.semantics.values`) to containers,
and of expressions with compile-time values to these values.
"""

import ast
import dataclasses

import numpy

from dace import data, dtypes
from dace.frontend.python import astutils
from dace.frontend.python.nextgen.common import UnsupportedFeatureError
from dace.frontend.python.nextgen.lowering.access import DataAccess
from dace.frontend.python.nextgen.lowering.registry import LoweringState, lower_statement
from dace.frontend.python.nextgen.semantics import values
from dace.frontend.python.nextgen.semantics.values import StaticSequence

#: Functions that convert their first argument to an array
_ARRAY_FUNCTIONS = {
    f"numpy.{name}"
    for name in ("array", "asarray", "ascontiguousarray", "sum", "prod", "mean", "min", "max", "argmin", "argmax")
}


def materialize(sequence: StaticSequence, state: LoweringState, name_hint: str = "__constant") -> DataAccess:
    """
    Stores a sequence in a new container, which is a constant if all elements are known at compile time.

    :param name_hint: The preferred name of the container.
    :return: An access to the whole container.
    :raises UnsupportedFeatureError: If the elements do not form an array.
    """
    if state.inference.has_runtime_elements(sequence):
        descriptor = state.inference.sequence_descriptor(sequence)
        name = state.context.add_container(name_hint, descriptor)
        state.context.number_lists.add(name)
        state.context.bind(name, name)
        for i, element in enumerate(sequence.elements):
            target = ast.Subscript(ast.Name(name, ast.Load()), ast.Constant(i), ast.Store())
            assignment = ast.Assign(targets=[target], value=astutils.copy_tree(element))
            lower_statement(ast.fix_missing_locations(ast.copy_location(assignment, element)), state)
        return DataAccess.whole(name, descriptor)
    array = numpy.array(state.inference.sequence_constants(sequence))
    if array.dtype.kind in "OSU":
        element = sequence.elements[0] if sequence.elements else None
        raise state.context.unsupported("Strings and objects cannot be stored in an array", element, "static-sequence")
    descriptor = data.Array(dtypes.dtype_to_typeclass(array.dtype.type), list(array.shape))
    container_name = state.context.add_constant_container(name_hint, descriptor, array)
    state.context.number_lists.add(container_name)
    # Makes the container available as a name, so that expressions can refer to it
    state.context.bind(container_name, container_name)
    return DataAccess.whole(container_name, descriptor)


def requires_interpreter(name: str, sequence: StaticSequence, state: LoweringState) -> bool:
    """
    Whether a sequence that is assigned to a name must be a Python object: a list that the program modifies, or that
    contains such a list.
    """
    if sequence.kind != "list":
        return False
    return state.context.sequences.is_owned(name) or any(
        isinstance(element, ast.Name)
        and state.context.sequences.is_owned(element.id)
        and state.inference.infer(element).is_pyobject
        for element in sequence.elements
    )


def with_current_values(name: str, sequence: StaticSequence, state: LoweringState) -> StaticSequence:
    """
    Replaces the elements of a sequence that may refer to another value later on. As in Python, a sequence contains the
    values that its elements have when it is created:

    - Numbers are copied, because assignments write to the container of a number.
    - Arrays and other objects receive another name, which keeps them from being overwritten.

    :param name: The name that the sequence is assigned to.
    :param sequence: The sequence.
    :param state: The lowering state.
    :return: The same sequence if all elements keep their value while it is in use.
    """
    rebound = state.context.sequences.names_rebound_during(name)
    replacements: dict[str, str] = {}

    def current(element: ast.expr) -> ast.expr:
        if isinstance(element, ast.Attribute) and _is_scalar_member(element, state):
            return ast.copy_location(ast.Name(_store_value(element, state), ast.Load()), element)
        names = {node.id for node in ast.walk(element) if isinstance(node, ast.Name)}
        for each in sorted(names - replacements.keys()):
            binding = state.context.resolve(each)
            if binding is None:
                continue
            if binding.kind == "static":
                # The name itself refers to the new sequence after the assignment (``x = [x, x]``)
                nested = state.context.static_values[each]
                values = with_current_values(name, nested, state)
                if values is not nested or each in rebound or each == name:
                    replacements[each] = state.context.fresh_name(f"__element_{each}_")
                    state.context.bind_static(replacements[each], values)
            elif each in rebound:
                if binding.kind == "constant":
                    replacements[each] = state.context.fresh_name(f"__element_{each}_")
                    state.context.bind_constant(replacements[each], state.context.constant_values[each])
                else:
                    replacements[each] = _store_value(ast.copy_location(ast.Name(each, ast.Load()), element), state)
        if names.isdisjoint(replacements):
            return element
        return _Renamer(replacements).visit(astutils.copy_tree(element))

    elements = [current(element) for element in sequence.elements]
    if all(new is old for new, old in zip(elements, sequence.elements)):
        return sequence
    return dataclasses.replace(sequence, elements=elements)


class _Renamer(ast.NodeTransformer):
    def __init__(self, names: dict[str, str]) -> None:
        self.names = names

    def visit_Name(self, node: ast.Name) -> ast.Name:
        return ast.copy_location(ast.Name(self.names.get(node.id, node.id), node.ctx), node)


def _is_scalar_member(element: ast.Attribute, state: LoweringState) -> bool:
    """Whether an element is a number in a structure, which the program can assign."""
    try:
        inferred = state.inference.infer(element)
    except UnsupportedFeatureError:
        return False
    return inferred.is_data and isinstance(inferred.descriptor, data.Scalar)


def _store_value(value: ast.expr, state: LoweringState) -> str:
    """Binds a new name to the current value of an element, and returns the name."""
    source = value.id if isinstance(value, ast.Name) else value.attr
    name = state.context.fresh_name(f"__element_{source}_")
    if source in state.context.python_number_names:
        state.context.record_python_number(name)
    assignment = ast.Assign(targets=[ast.Name(name, ast.Store())], value=value)
    lower_statement(ast.fix_missing_locations(ast.copy_location(assignment, value)), state)
    return name


def materialize_call_arguments(call: ast.Call, state: LoweringState) -> ast.Call:
    """Stores lists of run-time values (``numpy.array([a[0], a[1]])``) in arrays if a function treats them as such."""
    qualname, _ = state.inference.calls.resolve_callee(call.func)
    if qualname not in _ARRAY_FUNCTIONS or not call.args or not isinstance(call.args[0], ast.Name):
        return call
    sequence = state.context.static_value_of(call.args[0].id)
    if sequence is None or not state.inference.has_runtime_elements(sequence):
        return call
    result = astutils.copy_tree(call)
    result.args[0].id = materialize(sequence, state, name_hint="__list").container
    return result


def selected_element(value: ast.expr, state: LoweringState) -> ast.expr:
    """
    Returns the element of a compile-time sequence that an expression selects (``pair[0]``), so that a name to which it
    is assigned refers to the same object. Other expressions do not change.
    """
    if not isinstance(value, ast.Subscript) or not isinstance(value.value, ast.Name):
        return value
    sequence = state.context.static_value_of(value.value.id)
    if sequence is None:
        return value
    try:
        element = values.fold_subscript(sequence, value, state.inference.constant_int)
    except UnsupportedFeatureError:
        return value
    return ast.copy_location(astutils.copy_tree(element), value) if isinstance(element, ast.expr) else value


def fold_static_subscripts(value: ast.expr, state: LoweringState) -> ast.expr:
    """
    Replaces subscripts of compile-time sequences by their elements (``sizes[1]`` becomes ``20.0``).

    :raises UnsupportedFeatureError: If an index is not known at compile time.
    """

    class _Folder(ast.NodeTransformer):
        def visit_Subscript(self, subscript_node: ast.Subscript) -> ast.AST:
            if isinstance(subscript_node.ctx, ast.Load) and isinstance(subscript_node.value, ast.Name):
                sequence = state.context.static_value_of(subscript_node.value.id)
                if sequence is not None:
                    folded = values.fold_subscript(sequence, subscript_node, state.inference.constant_int)
                    if isinstance(folded, ast.expr):
                        return ast.copy_location(astutils.copy_tree(folded), subscript_node)
                    # Slices of sequences are converted to a container later
                    return subscript_node
            return self.generic_visit(subscript_node)

    return ast.fix_missing_locations(_Folder().visit(astutils.copy_tree(value)))


def fold_descriptor_properties(value: ast.expr, state: LoweringState) -> ast.expr:
    """
    Replaces properties of descriptors by their values: ``A.shape[0]`` becomes ``N``, and ``A.ndim`` becomes ``2``.

    Lowering would otherwise treat ``A.shape`` as a read of ``A``. Attributes that contain data (``A.T``) and
    ``A.dtype``, which is not a number, do not change.
    """

    class _Folder(ast.NodeTransformer):
        def visit_Attribute(self, attribute_node: ast.Attribute) -> ast.AST:
            return state.inference.compile_time_expression(attribute_node) or self.generic_visit(attribute_node)

        def visit_Subscript(self, subscript_node: ast.Subscript) -> ast.AST:
            if isinstance(subscript_node.value, ast.Attribute):
                replacement = state.inference.compile_time_expression(subscript_node)
                if replacement is not None:
                    return replacement
            return self.generic_visit(subscript_node)

    if not any(isinstance(node, ast.Attribute) for node in ast.walk(value)):
        return value
    return _Folder().visit(astutils.copy_tree(value))


def materialize_operands(value: ast.expr, state: LoweringState) -> ast.expr:
    """Replaces the names of compile-time sequences in an expression by containers with their elements."""

    class _Materializer(ast.NodeTransformer):
        def visit_Name(self, name_node: ast.Name) -> ast.Name:
            if isinstance(name_node.ctx, ast.Load):
                sequence = state.context.static_value_of(name_node.id)
                if sequence is not None:
                    access = materialize(sequence, state, name_hint=f"__const_{name_node.id}")
                    return ast.copy_location(ast.Name(id=access.container, ctx=ast.Load()), name_node)
            return name_node

    return ast.fix_missing_locations(_Materializer().visit(astutils.copy_tree(value)))
