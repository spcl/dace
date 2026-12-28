# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Rewrites the operands of an expression that mechanisms cannot read directly.

Mechanisms expect expressions over the names of containers and symbols. Operands that need a computation of their own,
such as attributes (``A.T``), selected elements (``A[indices]``, ``A[mask]``), and ``and``/``or`` of compile-time
values, are computed first, and the expression refers to the results.
"""

import ast
import copy

from dace import data, dtypes
from dace.frontend.python import astutils
from dace.frontend.python.common import DaceSyntaxError
from dace.frontend.python.nextgen.common import UnsupportedFeatureError
from dace.frontend.python.nextgen.lowering import replacement_calls
from dace.frontend.python.nextgen.lowering.access import DataAccess, promote_index_reads, resolve_access
from dace.frontend.python.nextgen.lowering.mechanisms import advanced_indexing, elementwise
from dace.frontend.python.nextgen.lowering.registry import LoweringState
from dace.frontend.python.nextgen.semantics import none_tests, values
from dace.frontend.python.nextgen.semantics.indexing import array_index_slots, index_slots, substitute_slots
from dace.memlet import Memlet
from dace.sdfg import nodes
from dace.sdfg.analysis.schedule_tree import treenodes as tn


def fold_compile_time_boolops(value: ast.expr, state: LoweringState) -> ast.expr:
    """
    Replaces each ``and``/``or`` of compile-time values with the operand that decides it.

    In Python, ``N or False`` has the value of ``N``, whereas the C++ operator would yield 1. Operands that contain data
    use the logical operator of each element.
    """

    class _Folder(ast.NodeTransformer):
        def visit_BoolOp(self, node: ast.BoolOp) -> ast.expr:
            folded = self.generic_visit(node)
            if not isinstance(folded, ast.BoolOp):
                return folded
            decider = state.inference.boolop_decider(folded)
            return folded if decider is None else decider

    return ast.fix_missing_locations(_Folder().visit(astutils.copy_tree(value)))


def fold_known_comparisons(node: ast.expr, state: LoweringState) -> ast.expr:
    """
    Evaluates the comparisons with ``None`` and between strings in an expression that are known at compile time. Only a
    pointer that can be null, such as an optional array argument, is compared with ``None`` in generated code.

    :param node: The expression, in canonical form.
    :param state: The active lowering state.
    :return: A copy of the expression.
    """

    class _Folder(ast.NodeTransformer):
        def visit_Compare(self, compare_node: ast.Compare) -> ast.AST:
            try:
                inferred = state.inference.infer(compare_node)
            except (UnsupportedFeatureError, DaceSyntaxError):
                return compare_node
            if inferred.kind != "constant" or not isinstance(inferred.value, bool):
                return compare_node
            return ast.copy_location(ast.Constant(value=inferred.value), compare_node)

    return ast.fix_missing_locations(_Folder().visit(astutils.copy_tree(node)))


def materialize_identity_tests(node: ast.expr, state: LoweringState) -> ast.expr:
    """
    Replaces tests of whether two arrays are the same object (``A is B``) by their result. If it is only known at run
    time, it becomes a symbol, which is defined by a comparison of the pointers.

    :param node: The expression, in canonical form.
    :param state: The active lowering state.
    :return: The expression, or a copy.
    :raises DaceSyntaxError: If the pointers do not decide the result, or cannot be compared at this point.
    """
    context = state.context

    class _Replacer(ast.NodeTransformer):
        def visit_Compare(self, compare: ast.Compare) -> ast.AST:
            operands = none_tests.identity_operands(compare)
            if operands is None:
                return compare
            inferred = none_tests.fold_identity(compare, state.inference)
            if inferred is not None:
                return ast.copy_location(ast.Constant(inferred.value), compare)
            accesses = [resolve_access(operand, state) for operand in operands]
            if not all(access is not None and isinstance(access.descriptor, data.Array) for access in accesses):
                return compare
            containers = [access.container for access in accesses]
            objects = frozenset().union(*map(context.aliases.objects, containers))
            has_views = any(each not in context.containers or each in context.aliases.views for each in objects)
            if state.emitter.in_dataflow_scope or has_views:
                raise DaceSyntaxError(
                    None, compare, f'Cannot find out whether "{astutils.unparse(compare)}", as arrays may share memory'
                )
            operator = "is" if isinstance(compare.ops[0], ast.Is) else "is not"
            symbol = context.fresh_name("__same_array")
            state.emitter.define_symbol(symbol, f"{containers[0]} {operator} {containers[1]}", dtypes.bool_)
            context.bind_symbol(symbol, dtypes.bool_)
            return ast.copy_location(ast.Name(symbol, ast.Load()), compare)

    if not any(none_tests.identity_operands(each) for each in ast.walk(node)):
        return node
    return ast.fix_missing_locations(_Replacer().visit(astutils.copy_tree(node)))


def has_runtime_identity(node: ast.expr, state: LoweringState) -> bool:
    """Whether an expression tests if two arrays are the same object, and the result is only known at run time."""
    for test in ast.walk(node):
        operands = none_tests.identity_operands(test)
        if operands is not None and all(none_tests.is_array(operand, state.inference) for operand in operands):
            if none_tests.fold_identity(test, state.inference) is None:
                return True
    return False


def fold_constant_operators(value: ast.expr, state: LoweringState) -> ast.expr:
    """Replaces an operator by its result if that is known at compile time (``2 ** 3``)."""
    if not isinstance(value, (ast.BinOp, ast.UnaryOp, ast.Compare)):
        return value
    try:
        inferred = state.inference.infer(value)
    except UnsupportedFeatureError:
        return value
    result = values.value_expression(inferred.value) if inferred.kind == "constant" else None
    return value if result is None else ast.fix_missing_locations(ast.copy_location(result, value))


def materialize_process_grid_comparisons(node: ast.expr, state: LoweringState) -> ast.expr:
    """
    Replaces comparisons of a process grid with ``MPI.COMM_NULL``, which find out whether the rank belongs to the grid,
    by a new scalar with the result.
    """

    def grid_of(operand: ast.expr) -> str | None:
        binding = state.context.bindings.get(operand.id) if isinstance(operand, ast.Name) else None
        container = binding.container if binding is not None else None
        return container if isinstance(state.context.containers.get(container), data.ProcessGrid) else None

    replacements: dict[int, ast.expr] = {}
    for comparison in ast.walk(node):
        if not isinstance(comparison, ast.Compare) or len(comparison.ops) != 1:
            continue
        operands = (comparison.left, comparison.comparators[0])
        grid = grid_of(operands[0]) or grid_of(operands[1])
        is_null = any(isinstance(operand, ast.Attribute) and operand.attr == "COMM_NULL" for operand in operands)
        if grid is None or not is_null:
            continue
        operator = "==" if isinstance(comparison.ops[0], (ast.Eq, ast.Is)) else "!="
        result = state.context.add_container(f"{grid}_check", data.Scalar(dtypes.bool_))
        # ``MPI_COMM_NULL`` is a macro
        code = f"__out = (__grid {operator} MPI_COMM_NULL);"
        tasklet = nodes.Tasklet("check_process_grid", {"__grid"}, {"__out"}, code, dtypes.Language.CPP)
        inputs, outputs = (
            {"__grid": Memlet.from_array(grid, state.context.containers[grid])},
            {"__out": Memlet(data=result, subset="0")},
        )
        state.emitter.emit(tn.TaskletNode(node=tasklet, in_memlets=inputs, out_memlets=outputs))
        state.context.bind(result, result)
        replacements[id(comparison)] = ast.copy_location(ast.Name(id=result, ctx=ast.Load()), comparison)
    return astutils.ReplaceNodes(replacements).visit(node) if replacements else node


def promote_slice_bounds(value: ast.expr, state: LoweringState) -> ast.expr:
    """
    Replaces the data that slices in an expression read as bounds (``a[:k] + 1``) by symbols, because the bounds become
    the shape of the result.
    """
    replacements: dict[int, ast.expr] = {}
    for node in ast.walk(value):
        if isinstance(node, ast.Subscript) and any(isinstance(slot, ast.Slice) for slot in index_slots(node.slice)):
            replacements[id(node)] = promote_index_reads(node, state)
    return astutils.ReplaceNodes(replacements).visit(value) if replacements else value


def materialize_attribute_reads(value: ast.expr, state: LoweringState) -> ast.expr:
    """Replaces attributes that contain data (``A.T``) in an expression with containers that hold their values."""
    containers: dict[str, str] = {}

    class AttributeReader(ast.NodeTransformer):
        def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
            key = ast.unparse(node)
            if key not in containers:
                access = replacement_calls.read_attribute(node, state)
                if access is None:
                    return self.generic_visit(node)
                containers[key] = access.container
            return ast.copy_location(ast.Name(id=containers[key], ctx=ast.Load()), node)

    if not any(isinstance(node, ast.Attribute) for node in ast.walk(value)):
        return value
    return AttributeReader().visit(astutils.copy_tree(value))


def rewrite_attribute_subscript_base(subscript: ast.Subscript, state: LoweringState, writable: bool) -> ast.Subscript:
    """
    Replaces the base of a subscript with a container, if it is an attribute that contains data (``A.flat[10:15]``).

    :param writable: Whether the subscript is written. The attribute must be a view of its container in this case.
    """
    if not isinstance(subscript.value, ast.Attribute):
        return subscript
    result = copy.copy(subscript)
    attribute = subscript.value.attr
    if writable and attribute in ("real", "imag"):
        access = replacement_calls.create_component_view(subscript.value.value, state)
        indices = subscript.slice.elts if isinstance(subscript.slice, ast.Tuple) else [subscript.slice]
        component = ast.Constant(0 if attribute == "real" else 1)
        result.slice = ast.Tuple([*indices, ast.Constant(Ellipsis), component], ast.Load())
        ast.fix_missing_locations(ast.copy_location(result.slice, subscript.slice))
    else:
        access = replacement_calls.read_attribute(subscript.value, state, writable)
    if access is None:
        return subscript
    result.value = ast.copy_location(ast.Name(id=access.container, ctx=ast.Load()), subscript.value)
    return result


def advanced_index_access(value: ast.expr, state: LoweringState):
    """Resolves a subscript whose indices contain arrays. Returns None for any other expression."""
    if not isinstance(value, ast.Subscript) or not isinstance(value.value, (ast.Name, ast.Attribute)):
        return None
    base = resolve_access(value.value, state)
    if base is None:
        return None
    return advanced_indexing.analyze(materialize_array_indices(value, state), base, state)


def materialize_array_indices(node: ast.Subscript, state: LoweringState) -> ast.Subscript:
    """
    Replaces indices that are expressions with array values (``A[ind[0]]``, ``A[2:4, ind[1] + 1]``) with new containers.

    The memlet parser only recognizes the name of a container as an array index, and would treat other expressions as
    symbolic ones.

    :raises UnsupportedFeatureError: If an index is an array of neither integers nor booleans.
    """
    replacements = array_index_slots(node.slice, lambda element: _array_index_container(element, node, state))
    return substitute_slots(
        node,
        {
            position: ast.copy_location(ast.Name(id=container, ctx=ast.Load()), node)
            for position, container in replacements.items()
        },
    )


def _array_index_container(element: ast.expr, node: ast.Subscript, state: LoweringState) -> str | None:
    """Computes an index with an array value in a new container. Returns None for scalars and symbols."""
    if isinstance(element, ast.Subscript):
        # For example, ``A[ind.T[0]]``
        element = rewrite_attribute_subscript_base(element, state, writable=False)
    try:
        access = resolve_access(element, state)
    except UnsupportedFeatureError:
        access = None  # For example, an index that contains data-dependent indices itself

    if access is not None:
        shape = access.numpy_shape
        dtype = access.descriptor.dtype
    else:
        inferred = state.inference.infer(element)
        if not inferred.is_data or inferred.descriptor is None:
            return None
        shape = [size for size in inferred.descriptor.shape if size != 1]
        dtype = inferred.descriptor.dtype
    if not shape:
        return None
    if not isinstance(dtype, dtypes.typeclass) or (
        dtype not in dtypes.INTEGER_TYPES and dtype not in (dtypes.bool, dtypes.bool_)
    ):
        raise state.context.unsupported(
            f'Index expression "{state.context.describe_expression(element)}" is an array of {dtype}, '
            "which cannot index (only integer and boolean arrays can)",
            node,
            "advanced-index",
        )

    # Within a statement, the same text has the same value, for example in both sides of ``A[ind + 1] += 1``
    key = astutils.unparse(element)
    cached = state.index_arrays.get(key)
    if cached is not None:
        return cached

    descriptor = data.Array(dtype, shape)
    container = state.context.add_container("__idxarr", descriptor)
    state.context.bind(container, container)
    target = DataAccess.whole(container, descriptor)
    if access is not None:
        elementwise.emit_copy(target, access, node, state)
    else:
        elementwise.emit_computation(target, element, node, state)
    state.index_arrays[key] = container
    return container


def materialize_boolean_gathers(value: ast.expr, statement: ast.stmt, state: LoweringState) -> ast.expr:
    """
    Replaces each element selection by a mask (``A[mask]``) in an expression with a container of the selected elements.

    The size of the result is only known after the elements were counted, so that the type of the expression can only be
    inferred after this step.
    """
    replacements: dict[int, ast.expr] = {}
    for node in ast.walk(value):
        if not isinstance(node, ast.Subscript):
            continue
        container = _boolean_gather_container(node, statement, state)
        if container is not None:
            replacements[id(node)] = ast.Name(id=container, ctx=ast.Load())
    if not replacements:
        return value
    return astutils.ReplaceNodes(replacements).visit(value)


def _mentions_a_boolean_container(slice_node: ast.expr, state: LoweringState) -> bool:
    """Whether an index refers to a boolean container. This test is cheap, as it runs on every subscript."""
    for element in index_slots(slice_node):
        base = element
        while isinstance(base, (ast.Subscript, ast.Attribute)):
            base = base.value
        if not isinstance(base, ast.Name):
            continue
        binding = state.context.resolve(base.id)
        if binding is None or binding.kind != "container":
            continue
        descriptor = state.context.containers.get(binding.container)
        if descriptor is not None and descriptor.dtype in (dtypes.bool, dtypes.bool_):
            return True
    return False


def _boolean_gather_container(node: ast.Subscript, statement: ast.stmt, state: LoweringState) -> str | None:
    """
    Selects elements by a mask into a new container. Returns None if the subscript does not contain a mask, or contains
    one that is not supported, which is reported where the subscript is used.
    """
    if not isinstance(node.value, (ast.Name, ast.Attribute)):
        return None
    if not _mentions_a_boolean_container(node.slice, state):
        return None
    try:
        base = resolve_access(node.value, state)
        if base is None:
            return None
        expr = state.inference.accesses.parse_access(materialize_array_indices(node, state))
        if not expr.arrdims or not advanced_indexing.has_boolean_index(expr, state.context):
            return None
        mask_container = advanced_indexing.resolve_single_boolean_mask(
            node, expr, base.container, state.context, state.inference
        )
    except UnsupportedFeatureError:
        return None
    access = advanced_indexing.emit_boolean_gather(
        "__maskread", base.container, base.descriptor, mask_container, statement, state, base_subset=expr.subset
    )
    state.context.bind(access.container, access.container)
    return access.container


def materialize_advanced_index_reads(value: ast.expr, statement: ast.stmt, state: LoweringState) -> ast.expr:
    """
    Replaces each subscript with array indices in an expression, including the expression itself, with a new container.

    This is necessary if the target has array indices as well (``A[i] = A[j]``): the map that writes the target iterates
    over the indices of the target, and all elements must be read before the first one is written.
    """
    return materialize_advanced_indices(value, statement, state, include_top_level=True)


def materialize_advanced_indices(
    value: ast.expr, statement: ast.stmt, state: LoweringState, include_top_level: bool = False
) -> ast.expr:
    """
    Replaces each subscript with array indices in an expression with a new container.

    :param include_top_level: Whether to also replace the expression itself, which could be written to the target
    directly.
    """
    if isinstance(value, ast.Subscript) and not include_top_level:
        return value

    replacements: dict[int, ast.expr] = {}
    for node in ast.walk(value):
        if not isinstance(node, ast.Subscript):
            continue
        access = advanced_index_access(node, state)
        if access is None:
            continue
        descriptor = data.Array(access.descriptor.dtype, access.output_shape)
        container = state.context.add_container("__advidx", descriptor)
        state.context.bind(container, container)
        temporary = DataAccess.whole(container, descriptor)
        advanced_indexing.emit_gather(temporary, access, statement, state)
        replacements[id(node)] = ast.Name(id=container, ctx=ast.Load())

    if not replacements:
        return value
    return astutils.ReplaceNodes(replacements).visit(value)
