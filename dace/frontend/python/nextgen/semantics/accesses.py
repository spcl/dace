# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
The type of data accesses, and the memlets that they refer to.

Subscripts are parsed by the memlet parser that both frontends share. Forms that it does not recognize, such as negative
steps and indices that are expressions with array values, are rewritten first.
"""

import ast
from typing import TYPE_CHECKING, Any

from dace import data, dtypes, symbolic
from dace.frontend.python import astutils
from dace.frontend.python.common import InvalidProgram
from dace.frontend.python.memlet_parser import MemletExpr, ParseMemlet
from dace.frontend.python.nextgen.common import (
    UnsupportedFeatureError,
)
from dace.frontend.python.nextgen.semantics import values
from dace.frontend.python.nextgen.semantics.indexing import (
    array_index_slots,
    build_plan,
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


class AccessInference:
    """Parses data accesses and infers their types, as a part of :class:`.inference.InferenceService`."""

    def __init__(self, inference: "InferenceService"):
        self.inference = inference
        self.context = inference.context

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
        try:
            defined = self.context.defined_view()
            node = self._forward_reversed_slices(node)
            node, index_types = self._name_array_index_expressions(self._restore_index_sequences(node), defined)
            node = ModuloConverter().visit(astutils.copy_tree(node))
            defined = {**defined, **symbolic.MODULO_FUNCTIONS, "pyindex": symbolic.pyindex}
            shim = LocationShim(self.context.filename)
            is_nonnegative = self.context.is_nonnegative
            access = ParseMemlet(shim, defined, node, partial_boolean_index=True, is_nonnegative=is_nonnegative)
            return access, index_types
        except UnsupportedFeatureError:
            raise
        except InvalidProgram:
            # The program is invalid and must not become a callback
            raise
        except Exception as error:
            raise self.context.unsupported(
                f'Unsupported access expression "{astutils.unparse(node)}": {error}', node, "memlet-parse"
            )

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
        shape = [size for size in descriptor.shape if size != 1]
        if not shape:
            return None
        dtype = descriptor.dtype
        if not isinstance(dtype, dtypes.typeclass):
            return None
        if dtype not in dtypes.INTEGER_TYPES and dtype not in (dtypes.bool, dtypes.bool_):
            return None
        return data.Array(dtype, shape)

    def _restore_index_sequences(self, node: ast.Name | ast.Subscript) -> ast.Name | ast.Subscript:
        """
        Replaces names of compile-time lists of integers in an index (``i = [1, 2, 3]; A[:, i]``) by the lists, since
        the memlet parser would treat them as symbols. The parser expects the list as the ``id`` of a name.
        """
        if not isinstance(node, ast.Subscript):
            return node
        node = self._restore_slice_objects(node)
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

    def _restore_slice_objects(self, node: ast.Subscript) -> ast.Subscript:
        """Replaces names and constants whose value is a ``slice`` object (``A[i, s]``) by slices."""

        def as_slice_node(value: Any) -> ast.Slice | None:
            if isinstance(value, tuple) and len(value) == 1 and isinstance(value[0], slice):
                # ``A[(s,)]`` is the same as ``A[s]``
                value = value[0]
            if not isinstance(value, slice):
                return None
            return ast.Slice(
                lower=None if value.start is None else ast.Constant(value=value.start),
                upper=None if value.stop is None else ast.Constant(value=value.stop),
                step=None if value.step is None else ast.Constant(value=value.step),
            )

        names = {n.id for n in ast.walk(node.slice) if isinstance(n, ast.Name)}
        replacements: dict[str, ast.expr] = {}
        for name in names:
            replaced = as_slice_node(self.inference.constant_value(ast.Name(id=name, ctx=ast.Load())))
            if replaced is not None:
                replacements[name] = replaced
        has_constant_slice = any(
            isinstance(n, ast.Constant) and as_slice_node(n.value) is not None for n in ast.walk(node.slice)
        )
        if not replacements and not has_constant_slice:
            return node

        class _SliceSubstituter(ast.NodeTransformer):
            def visit_Name(self, name_node: ast.Name) -> ast.AST:
                if name_node.id not in replacements:
                    return name_node
                return astutils.copy_tree(replacements[name_node.id])

            def visit_Constant(self, constant_node: ast.Constant) -> ast.AST:
                replaced = as_slice_node(constant_node.value)
                return constant_node if replaced is None else replaced

            def visit_Tuple(self, tuple_node: ast.Tuple) -> ast.AST:
                tuple_node = self.generic_visit(tuple_node)
                if len(tuple_node.elts) == 1 and isinstance(tuple_node.elts[0], ast.Slice):
                    return tuple_node.elts[0]
                return tuple_node

        restored = astutils.copy_tree(node)
        restored.slice = _SliceSubstituter().visit(restored.slice)
        return ast.fix_missing_locations(ast.copy_location(restored, node))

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
