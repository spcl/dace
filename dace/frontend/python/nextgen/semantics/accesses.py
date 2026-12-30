# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
The type of data accesses, and the memlets that they refer to.

Subscripts are parsed by the memlet parser that both frontends share. Forms that it does not recognize, such as negative
steps and indices that are expressions with array values, are rewritten first.
"""

import ast
import copy
import dataclasses
from collections.abc import Hashable
from typing import TYPE_CHECKING, Any

import sympy

from dace import data, dtypes, subsets, symbolic
from dace.frontend.python import astutils
from dace.frontend.python.common import InvalidProgram
from dace.frontend.python.memlet_parser import MemletExpr, ParseMemlet
from dace.frontend.python.nextgen.canonical import cpa
from dace.frontend.python.nextgen.common import UnsupportedFeatureError
from dace.frontend.python.nextgen.semantics import values
from dace.frontend.python.nextgen.semantics.indexing import (
    array_index_slots,
    build_plan,
    index_slots,
    reverse_normalized,
    substitute_slots,
)
from dace.frontend.python.nextgen.semantics.inferred import Inferred
from dace.frontend.python.preprocessing import ModuloConverter

if TYPE_CHECKING:  # Avoid import loop
    from dace.frontend.python.nextgen.semantics.inference import InferenceService


class LocationShim:
    """Provides the file name for errors of the memlet parser, which expects an AST visitor."""

    def __init__(self, filename: str):
        self.filename = filename


#: Expressions that only depend on the names in them. The meaning of others can also depend on additional attributes
_SIMPLE_NODES = (
    ast.Name,
    ast.Subscript,
    ast.Tuple,
    ast.Slice,
    ast.BinOp,
    ast.UnaryOp,
    ast.operator,
    ast.unaryop,
    ast.expr_context,
)


def _structure(node: Any) -> Hashable | None:
    """A value that is the same for equal expressions, or None if the expression contains a node of another type."""
    if isinstance(node, ast.Constant):
        value = node.value
        return (type(value), value) if type(value) in (int, float, bool, str, type(None)) else ("object", id(value))
    if isinstance(node, _SIMPLE_NODES):
        fields = [vars(node).get(field) for field in node._fields]
    elif isinstance(node, list):
        fields = node
    else:
        return ("none",) if node is None else node if isinstance(node, str) else None
    parts = tuple(_structure(field) for field in fields)
    return None if None in parts else (type(node), *parts)


def _copy_access(access: MemletExpr) -> MemletExpr:
    return dataclasses.replace(
        access,
        subset=copy.deepcopy(access.subset),
        new_axes=list(access.new_axes),
        arrdims=dict(access.arrdims),
        slice_dims=list(access.slice_dims),
    )


class AccessInference:
    """Parses data accesses and infers their types, as a part of :class:`.inference.InferenceService`."""

    def __init__(self, inference: "InferenceService"):
        self.inference = inference
        self.context = inference.context
        #: The accesses that were parsed since the last change of the context, which is ``_parsed_revision``. The nodes
        #: are included to keep the objects in them alive.
        self._parsed: dict[Hashable, tuple[ast.expr, MemletExpr, dict[str, data.Data]]] = {}
        self._parsed_revision = -1

    def parse_access(self, node: ast.Name | ast.Subscript) -> MemletExpr:
        """
        Parses a name or a subscript of a name into a memlet expression with an explicit subset.

        :raises UnsupportedFeatureError: If the memlet parser does not support the expression.
        """
        return self.parse_access_typed(node)[0]

    def parse_access_typed(self, node: ast.Name | ast.Subscript) -> tuple[MemletExpr, dict[str, data.Data]]:
        """
        Parses an access as :func:`parse_access` does, and also returns the descriptors of the names that the result
        uses for indices that are expressions with array values. These names have no container.
        """
        # Lowering a statement asks for the type of each operand several times
        key = _structure(node)
        revision = self.context.revision.number
        if revision != self._parsed_revision:
            self._parsed.clear()
            self._parsed_revision = revision
        if key in self._parsed:
            _, access, index_types = self._parsed[key]
            return _copy_access(access), dict(index_types)
        access, index_types = self._parse_access(node)
        if key is not None and self.context.revision.number == revision:
            self._parsed[key] = (node, _copy_access(access), dict(index_types))
        return access, index_types

    def _parse_access(self, node: ast.Name | ast.Subscript) -> tuple[MemletExpr, dict[str, data.Data]]:
        try:
            node = self._restore_index_sequences(self._forward_reversed_slices(node))
            names = {each.id for each in ast.walk(node) if isinstance(each, ast.Name) and isinstance(each.id, str)}
            defined = self.context.defined_view(names | {name.split(".")[0] for name in names})
            node, index_types = self._name_array_index_expressions(node, defined)
            node = ModuloConverter().visit(astutils.copy_tree(node))
            defined = {
                **defined,
                **symbolic.MODULO_FUNCTIONS,
                "pyindex": symbolic.pyindex,
                "Min": sympy.Min,
                "Max": sympy.Max,
            }
            shim = LocationShim(self.context.filename)
            is_nonnegative = self.context.is_nonnegative
            access = ParseMemlet(shim, defined, node, partial_boolean_index=True, is_nonnegative=is_nonnegative)
            subset = self._substitute_known_scalars(access.subset)
            if isinstance(node, ast.Subscript):
                subset = self._clamp_slices(subset, access)
            return dataclasses.replace(access, subset=subset), index_types
        except UnsupportedFeatureError:
            raise
        except InvalidProgram:
            # The program is invalid and must not become a callback
            raise
        except Exception as error:
            raise self.context.unsupported(
                f'Unsupported access expression "{astutils.unparse(node)}": {error}', node, "memlet-parse"
            )

    def _substitute_known_scalars(self, subset: subsets.Range) -> subsets.Range:
        """
        Replaces scalars with a known symbolic value in a subset by this value.

        Canonicalization stores parts of an index in temporaries: ``O[i * 96:(i + 1) * 96]`` becomes ``__anf0 = i + 1``
        and ``O[i * 96:__anf0 * 96]``. With the value of ``__anf0``, the size simplifies to 96, and the subset does not
        depend on data. The same applies to names in the program, such as ``idx = i * N + j`` in ``C[idx]``.
        """
        known_values = self.context.symbolic_scalar_values
        if not known_values:
            return subset
        # The subset contains the names of the program. In two calls of a function, they refer to different containers
        values = {}
        for name in subset.free_symbols:
            binding = self.context.resolve(name)
            if binding is not None and binding.kind == "container" and binding.container in known_values:
                values[name] = known_values[binding.container]
        if not values:
            return subset
        substituted = copy.deepcopy(subset)
        substituted.replace(symbolic.symbol_replacements(values))
        return substituted

    def _clamp_slices(self, subset: subsets.Range, access: MemletExpr) -> subsets.Range:
        """
        Limits the bounds of slices to the array as Python does, unless they are known to be in range: ``A[n:m]`` of an
        array of size ``N`` ends at ``min(m, N)``.
        """
        base = self.context.resolve(access.name)
        if base is None or base.kind != "container" or not access.slice_dims:
            return subset
        shape, ranges = self.context.containers[base.container].shape, list(subset.ranges)
        for axis in access.slice_dims:
            start, end, step = ranges[axis]
            if axis not in access.arrdims and not (start == 0 and end == shape[axis] - 1):
                start, stop = self._clamped_bounds(start, end + 1, shape[axis])
                ranges[axis] = (start, stop - 1, step)
        return subsets.Range(ranges)

    def _clamped_bounds(
        self, start: symbolic.SymbolicType, stop: symbolic.SymbolicType, size: symbolic.SymbolicType
    ) -> tuple[symbolic.SymbolicType, symbolic.SymbolicType]:
        """
        Limits the bounds of a slice to ``0 <= start <= stop <= size``.

        If they only depend on the size itself (``A[2:-2]`` or ``A[1:N - 1]``) and on loops, the array is assumed to be
        large enough, since the ranges of maps and the sizes of temporaries would be too complex to analyze otherwise.
        """
        assumed = {
            name
            for name in symbolic.symlist(size)
            if not name.startswith("__") and name not in self.context.deferred_symbols
        }

        def is_nonnegative(value: symbolic.SymbolicType) -> bool | None:
            for extremum in value.atoms(sympy.Min, sympy.Max) if isinstance(value, sympy.Basic) else ():
                factor = sympy.expand(value).coeff(extremum)
                if not factor.is_number or factor == 0:
                    continue
                # A minimum is not negative if all of its arguments are not, for a maximum one is enough
                each = [is_nonnegative(value.subs(extremum, argument)) for argument in extremum.args]
                is_minimum = isinstance(extremum, sympy.Min) == bool(factor > 0)
                return (all if is_minimum else any)(each) or None
            sign = self.context.is_nonnegative(value, size)
            if sign is not None or not assumed:
                return sign
            lowest = self._lowest_value(value)
            if lowest is None or not assumed.issuperset(symbolic.symlist(lowest)):
                return None
            return None if self.context.is_nonnegative(lowest, size) is False else True

        def clamped(bound: symbolic.SymbolicType) -> symbolic.SymbolicType:
            # ``pyindex`` expects an index that is not before the first element
            for index in bound.atoms(symbolic.pyindex) if isinstance(bound, sympy.Basic) else ():
                if index.args[1] == size and not isinstance(index.args[0], sympy.Max):
                    bound = bound.subs(index, symbolic.pyindex(sympy.Max(index.args[0], -size), size))
            sign, remaining = is_nonnegative(bound), is_nonnegative(size - bound)
            if sign is False:
                return sympy.Integer(0)
            if remaining is False or bound == size:
                return size
            bound = bound if remaining else sympy.Min(bound, size)
            return bound if sign else sympy.Max(bound, 0)

        order = is_nonnegative(stop - start)  # Clamping does not change the order
        start, stop = clamped(start), clamped(stop)
        return start, start if order is False else stop if order else sympy.Max(start, stop)

    def _lowest_value(self, value: symbolic.SymbolicType) -> symbolic.SymbolicType | None:
        """
        The lowest value of an expression in the loops and maps around it, or None if it is not a linear function of
        their variables or a range is not known.
        """
        for name, (low, high) in reversed(self.context.active_symbols.items()):
            variable = symbolic.symlist(value).get(name)
            if variable is None:
                continue
            slope = sympy.expand(value).coeff(variable)
            bound = low if slope.is_positive else high
            rest = sympy.expand(value - slope * variable)
            if not slope.is_number or bound is None or name in symbolic.symlist(rest):
                return None
            value = rest + slope * bound
        return value

    def _forward_reversed_slices(self, node: ast.Name | ast.Subscript) -> ast.Name | ast.Subscript:
        """
        Replaces slices with a negative step, which the memlet parser does not support, by forward slices of the same
        size.
        """
        if not isinstance(node, ast.Subscript):
            return node
        shape = self._subscript_base_shape(node)
        if shape is None:
            return node
        rewritten, _ = reverse_normalized(node, shape, self.inference.constant_int, self.inference.is_nonnegative)
        return rewritten

    def _subscript_base_shape(self, node: ast.Subscript):
        """The shape of the container that a subscript accesses, or None if it is not a container."""
        base = node.value
        if not isinstance(base, ast.Name):
            return None
        binding = self.context.resolve(base.id)
        if binding is None or binding.kind != "container":
            return None
        return self.context.containers[binding.container].shape

    def _name_array_index_expressions(
        self, node: ast.Name | ast.Subscript, defined: dict[str, Any]
    ) -> tuple[ast.Name | ast.Subscript, dict[str, data.Data]]:
        """
        Replaces indices that are expressions with array values (``A[ind[0]]``) by names, since the memlet parser would
        treat them as the index of a single element.

        :param defined: The names that the parser can use, to which the new names are added.
        :return: The new expression, and the descriptors of the new names.
        """
        if not isinstance(node, ast.Subscript):
            return node, {}
        described = array_index_slots(node.slice, self._array_index_descriptor)
        if not described:
            return node, {}
        replacements: dict[int, ast.expr] = {}
        index_types: dict[str, data.Data] = {}
        for position, descriptor in described.items():
            name = f"__idxexpr{position}"
            index_types[name] = descriptor
            defined[name] = descriptor
            replacements[position] = ast.Name(id=name, ctx=ast.Load())
        return substitute_slots(node, replacements), index_types

    def _array_index_descriptor(self, element: ast.expr) -> data.Data | None:
        """The descriptor of an index that is an array of integers or booleans, or None for all other indices."""
        try:
            inferred = self.inference.infer(element)
        except Exception:
            return None
        if not inferred.is_data or inferred.descriptor is None:
            return None
        descriptor = inferred.descriptor
        if all(size == 1 for size in descriptor.shape):
            return None
        dtype = descriptor.dtype
        if not isinstance(dtype, dtypes.typeclass):
            return None
        if dtype not in dtypes.INTEGER_TYPES and dtype not in (dtypes.bool, dtypes.bool_):
            return None
        return data.Array(dtype, list(descriptor.shape))

    def _restore_index_sequences(self, node: ast.Name | ast.Subscript) -> ast.Name | ast.Subscript:
        """
        Replaces names of compile-time lists of integers in an index (``i = [1, 2, 3]; A[:, i]``) by the lists, since
        the memlet parser would treat them as symbols. The parser expects the list as the ``id`` of a name.
        """
        if not isinstance(node, ast.Subscript):
            return node
        replacements: dict[str, ast.expr] = {}
        for name in {n.id for n in ast.walk(node.slice) if isinstance(n, ast.Name)}:
            binding = self.context.resolve(name)
            if binding is None or binding.kind != "static":
                continue
            sequence = self.context.static_values.get(name)
            if sequence is None:
                continue
            try:
                values = self.inference.sequence_constants(sequence)
            except UnsupportedFeatureError:
                continue
            if not values or not all(isinstance(value, int) and not isinstance(value, bool) for value in values):
                continue
            replacements[name] = list(values)
        if not replacements:
            return node

        class _Substituter(ast.NodeTransformer):
            def visit_Name(self, name_node: ast.Name) -> ast.AST:
                if name_node.id not in replacements:
                    return name_node
                return ast.Name(id=list(replacements[name_node.id]), ctx=ast.Load())

        restored = astutils.copy_tree(node)
        restored.slice = _Substituter().visit(restored.slice)
        return ast.copy_location(restored, node)

    def replace_index_objects(self, statement: ast.stmt) -> ast.stmt:
        """
        Replaces names in subscripts whose compile-time value is a tuple or ``slice`` object (``position = (1, 2)`` and
        ``A[position]``) by the indices that they contain.

        :param statement: The statement, which does not change. The bodies of loops and branches are not considered.
        :return: The statement, or a copy of it if there are such names.
        """
        if all(self._expanded_index(node.slice) is None for node in cpa.subscripts(statement)):
            return statement
        statement = cpa.copy_expressions(statement)
        for node in cpa.subscripts(statement):
            node.slice = self._expanded_index(node.slice) or node.slice
        return statement

    def _expanded_index(self, index: ast.expr) -> ast.expr | None:
        """The index with the contents of its tuple and ``slice`` objects, or None if there are none."""
        content = self._index_object(index)
        if isinstance(content, ast.Slice):
            return content
        elements = index_slots(content or index)
        # A tuple in another tuple is an index array
        contents = [self._index_object(element) for element in elements]
        slices = [each if isinstance(each, ast.Slice) else None for each in contents]
        if content is None and not any(slices):
            return None
        return ast.Tuple(elts=[each or element for each, element in zip(slices, elements)], ctx=ast.Load())

    def _index_object(self, element: ast.expr) -> ast.Slice | ast.Tuple | None:
        """The contents of a tuple or ``slice`` object in an index, or None if the element is something else."""
        if isinstance(element, ast.Tuple):
            content = self._index_tuple(element.elts)
            return content if isinstance(content, ast.Slice) else None
        if not isinstance(element, (ast.Name, ast.Constant)):
            return None
        if isinstance(element, ast.Name):
            sequence = self.context.static_values.get(element.id)
            if sequence is not None and sequence.kind == "tuple":
                return self._index_tuple([astutils.copy_tree(each) for each in sequence.elements])
        value = self.inference.constant_value(element)
        if isinstance(value, tuple):
            return self._index_tuple([ast.Constant(value=each) for each in value])
        if not isinstance(value, slice):
            return None
        parts = (value.start, value.stop, value.step)
        convert = {part: astutils.symbolic_ast(part) for part in parts if symbolic.issymbolic(part)}
        return ast.Slice(*(None if each is None else convert.get(each, ast.Constant(each)) for each in parts))

    def _index_tuple(self, elements: list[ast.expr]) -> ast.Slice | ast.Tuple:
        """Creates a tuple, or a slice if it is the only element: Preprocessing puts ``slice`` objects in tuples."""
        if len(elements) == 1:
            content = self._index_object(elements[0])
            if isinstance(content, ast.Slice):
                return content
        return ast.Tuple(elts=elements, ctx=ast.Load())

    def infer_subscript(self, node: ast.Subscript) -> Inferred:
        base = self.inference.infer(node.value)
        if base.kind == "static":
            element = values.fold_subscript(base.value, node, self.inference.constant_int)
            if isinstance(element, ast.expr):
                return self.inference.infer(element)
            return Inferred(kind="static", value=element)
        if base.kind == "constant" and isinstance(base.value, (tuple, list)):
            # For example, ``A.shape[0]``
            return self._infer_constant_element(base.value, node)
        if not base.is_data:
            raise self.context.unsupported("Subscript of a non-container value", node, "type-inference")
        if base.is_pyobject and isinstance(base.descriptor, data.Scalar):
            return Inferred(kind="data", descriptor=data.Scalar(dtypes.pyobject()))  # Any item, or a slice of a list
        if any(isinstance(each, ast.Name) and self.inference.infer(each).is_pyobject for each in ast.walk(node.slice)):
            # The index may be an array, so that the number of elements is unknown
            return Inferred(kind="data", descriptor=data.Scalar(dtypes.pyobject()))
        expr, index_types = self.parse_access_typed(node)
        if expr.arrdims:
            from dace.frontend.python.nextgen.lowering.mechanisms import advanced_indexing

            if advanced_indexing.has_boolean_index(expr, self.context, index_types):
                # The size is only known after counting (see :func:`.normalize.materialize_boolean_gathers`)
                return Inferred(kind="data", descriptor=data.Array(base.descriptor.dtype, [symbolic.UndefinedSymbol()]))
            shape = advanced_indexing.output_shape(expr, self.context, self.inference, node, index_types)
            if not shape:
                return Inferred(kind="data", descriptor=data.Scalar(base.descriptor.dtype))
            return Inferred(kind="data", descriptor=data.Array(base.descriptor.dtype, shape))
        try:
            shape = self._basic_result_shape(node, expr)
            if not shape:
                return Inferred(kind="data", descriptor=data.Scalar(base.descriptor.dtype))
            return Inferred(kind="data", descriptor=data.Array(base.descriptor.dtype, shape))
        except UnsupportedFeatureError:
            raise
        except Exception as error:
            raise self.context.unsupported(
                f'Cannot infer subscript shape of "{astutils.unparse(node)}": {error}', node, "data-dependent-subscript"
            )

    def _basic_result_shape(self, node: ast.Subscript, expr) -> list:
        """The shape of a subscript without array indices, as in NumPy."""
        plan = build_plan(node.slice, len(expr.subset.ranges))
        if plan is None:
            return [size for size in expr.subset.size() if size != 1]
        return plan.result_shape(expr.subset.size())

    def _infer_constant_element(self, sequence, node: ast.Subscript) -> Inferred:
        """
        Reads an element of a compile-time sequence (``A.shape[0]``).

        :raises UnsupportedFeatureError: If the index is out of range or not known at compile time.
        """
        index = self.inference.constant_int(node.slice)
        if index is None or not -len(sequence) <= index < len(sequence):
            raise self.context.unsupported(
                f'Cannot index "{astutils.unparse(node.value)}" at compile time', node, "type-inference"
            )
        element = sequence[index]
        if symbolic.issymbolic(element):
            return Inferred(kind="symbolic", value=element)
        return Inferred(kind="constant", value=element)
