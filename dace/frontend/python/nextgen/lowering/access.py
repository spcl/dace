# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Resolution of canonical data accesses to containers and subsets, and replacement of data accesses in tasklet code by
connectors.
"""

import ast
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy
import sympy

from dace import data, dtypes, subsets, symbolic
from dace.config import Config
from dace.frontend.python import astutils
from dace.frontend.python.memlet_parser import wrap_scalar_index
from dace.frontend.python.nextgen.common import UnsupportedFeatureError, symbolic_expression
from dace.frontend.python.nextgen.lowering.mechanisms import branch_facts, slice_bounds
from dace.frontend.python.nextgen.lowering.registry import LoweringState
from dace.frontend.python.nextgen.semantics.indexing import (
    SOURCE,
    AxisKind,
    IndexPlan,
    IndexSlot,
    build_plan,
    index_slots,
    reverse_normalized,
    whole_container_plan,
)
from dace.memlet import Memlet
from dace.sdfg.analysis.schedule_tree import treenodes as tn


@dataclass
class DataAccess:
    """A resolved read or write of a repository container."""

    container: str  #: Repository container name
    subset: subsets.Range  #: Accessed subset (in container index space)
    descriptor: data.Data
    #: The meaning of each index of the subscript. If it is not given, all axes of the container are kept (see
    #: :meth:`__post_init__`).
    plan: IndexPlan | None = None
    #: Whether this is the pointer to an array that tasklet code indexes itself (``__in0[__in1]``), so that the subset
    #: must not be indexed by map parameters
    indirect: bool = False
    #: Source axes that are traversed in reverse (``A[::-1]``). The subset stays forward, as subsets do not support
    #: this, and :func:`indexed_subset` applies the direction.
    reversed_axes: frozenset[int] = frozenset()
    #: Whether the index does not match the dimensions of the container (e.g., it has too many elements). The shape is
    #: then a guess, in which dimensions of size 1 are removed.
    unmodeled: bool = False
    #: Whether an :attr:`unmodeled` index inserts new axes. The guessed shape can be wrong in this case, so users of the
    #: access must raise an error.
    unmodeled_new_axes: bool = False

    def __post_init__(self) -> None:
        if self.plan is None and not self.unmodeled:
            self.plan = container_plan(self.descriptor)

    @classmethod
    def whole(cls, container: str, descriptor: data.Data) -> "DataAccess":
        """An access to all elements of a container."""
        return cls(container, subsets.Range.from_array(descriptor), descriptor)

    @property
    def is_scalar_access(self) -> bool:
        return self.subset.num_elements() == 1

    @property
    def numpy_shape(self) -> list:
        """
        The shape of the access in NumPy: Slices keep their dimension, even with size 1 (``a[0:1, :]`` is ``(1, 10)``),
        integers remove it, and ``newaxis`` inserts a dimension of size 1.
        """
        if self.plan is None or self.plan.ndim != len(self.subset.ranges):
            # The subset does not match the index, so only the dimensions with more than one element are known
            return nondegenerate_shape(self.subset)
        return self.plan.result_shape(self.subset.size())


def container_plan(descriptor: data.Data) -> IndexPlan:
    """
    Creates the index plan of an access to a whole container. A ``Scalar`` has no dimensions in NumPy, although the
    shape of its descriptor is ``(1,)``.
    """
    return whole_container_plan(0 if isinstance(descriptor, data.Scalar) else len(descriptor.shape))


def nondegenerate_shape(subset: subsets.Range) -> list:
    """
    The shape of a subset without dimensions of size 1. The shape in NumPy (:attr:`DataAccess.numpy_shape`) can differ.
    """
    return [s for s in subset.size() if s != 1]


def resolve_access(node: ast.expr, state: LoweringState) -> DataAccess | None:
    """
    Resolves a name, structure member, or subscript of either to an access.

    :return: The access, or None if the expression does not refer to a container (e.g., a symbol or constant).
    :raises UnsupportedFeatureError: If an index depends on data, or is an array.
    :raises DaceSyntaxError: If an index is out of range.
    """
    if isinstance(node, ast.Name):
        binding = state.context.resolve(node.id)
        if binding is None or binding.kind != "container":
            return None
        descriptor = state.context.containers[binding.container]
        return DataAccess(
            binding.container, subsets.Range.from_array(descriptor), descriptor, plan=container_plan(descriptor)
        )
    if isinstance(node, ast.Attribute):
        return _member_access(node, state)
    if isinstance(node, ast.Subscript):
        if isinstance(node.value, ast.Name):
            binding = state.context.resolve(node.value.id)
            if binding is None or binding.kind != "container":
                return None
            base_container = binding.container
            base_descriptor = state.context.containers[base_container]
        elif isinstance(node.value, ast.Attribute):
            member = _member_access(node.value, state)
            if member is None:
                return None
            base_container = member.container
            base_descriptor = member.descriptor
        else:
            return None
        node = source = promote_index_reads(node, state, ndim=len(base_descriptor.shape))
        inference = state.inference
        node, reversed_axes = reverse_normalized(
            node, base_descriptor.shape, inference.constant_int, inference.is_nonnegative
        )
        member_reads = _member_index_reads(node, state)
        if member_reads:
            # An index that reads a structure member (``B[i, A.indices[idx]]``). The memlet parser would raise another
            # error, as it treats the member as an attribute of a symbol.
            raise state.context.unsupported(
                f"Data-dependent subscript index (reads {', '.join(sorted(member_reads))}) is not supported here",
                node,
                "data-dependent-subscript",
            )
        expr = inference.accesses.parse_access(node)
        subset = expr.subset
        if expr.arrdims:
            raise state.context.unsupported(
                "Advanced (array-valued) indexing is not supported yet", node, "data-dependent-subscript"
            )
        _, array_reads = data_dependent_container_names(subset, state.context)
        if array_reads:
            # An index that reads an array (``x[A_col[j]]``) can only be evaluated in a tasklet
            raise state.context.unsupported(
                f"Data-dependent subscript index (reads {', '.join(sorted(array_reads))}) is not supported here",
                node,
                "data-dependent-subscript",
            )
        slice_bounds.check_slices(expr, source, base_descriptor, state)
        _reject_out_of_range(node, subset, base_descriptor)
        plan = build_plan(node.slice, len(subset.ranges))
        access = DataAccess(
            base_container,
            subset,
            base_descriptor,
            plan=plan,
            reversed_axes=reversed_axes,
            unmodeled=plan is None,
            unmodeled_new_axes=plan is None and bool(expr.new_axes),
        )
        return translate(access, state)
    return None


def _check_types_of_indices(node: ast.Subscript, state: LoweringState) -> None:
    """
    Checks that indices and bounds of slices are not floating-point numbers.

    :raises DaceUsageError: If one is.
    """
    if state.in_tasklet:
        return
    base = resolve_access(node.value, state)
    if base is None or isinstance(base.descriptor.dtype, dtypes.pyobject):  # For example, a dictionary
        return
    for element in index_slots(node.slice):
        if not isinstance(element, ast.Slice):
            state.inference.require_integer(element, "an index")
            continue
        for bound in (element.lower, element.upper, element.step):
            if bound is not None:
                state.inference.require_integer(bound, "a bound of a slice")


def _with_integer_powers(index: ast.expr, state: LoweringState) -> ast.expr:
    """Copies an index for generated code, which computes other powers than ``ipow`` in double precision."""

    class Powers(ast.NodeTransformer):
        def visit_BinOp(self, node: ast.BinOp) -> ast.expr:
            is_integer = state.inference.is_integer_power(node) and not isinstance(node.right, ast.Constant)
            self.generic_visit(node)
            if not is_integer:
                return node
            call = ast.Call(func=ast.Name(id="ipow", ctx=ast.Load()), args=[node.left, node.right], keywords=[])
            return ast.copy_location(call, node)

    return ast.fix_missing_locations(Powers().visit(astutils.copy_tree(index)))


def translate(access: DataAccess, state: LoweringState) -> DataAccess:
    """
    Translates an access to a reversed view (``b = a[::-1]``) to the container that the view refers to, since the view
    does not exist in generated code. Other accesses do not change.

    :param access: The access.
    :param state: The lowering state.
    :return: An access to the same elements in the same order.
    :raises UnsupportedFeatureError: If the meaning of the index is not known.
    """
    view: DataAccess | None = state.context.aliases.reversed.get(access.container)
    if view is None:
        return access
    if access.plan is None or access.indirect:
        raise UnsupportedFeatureError("Unsupported index of a reversed array", category="data-dependent-subscript")

    ranges, reversed_axes = list(view.subset.ranges), set(view.reversed_axes)
    layout = view.plan.result_layout()
    sizes = access.subset.size()
    for dimension, entry in enumerate(layout):  # Of the view
        if entry.kind != SOURCE:
            continue  # An axis of size 1 that the view inserted
        axis = entry.axis
        start, end, step = view.subset.ranges[axis]
        first, _, stride = access.subset.ranges[dimension]
        last = first + (sizes[dimension] - 1) * stride
        stride = 1 if sizes[dimension] == 1 else stride * step
        if axis in view.reversed_axes:
            ranges[axis] = (end - last * step, end - first * step, stride)
        else:
            ranges[axis] = (start + first * step, start + last * step, stride)
        if (axis in view.reversed_axes) != (dimension in access.reversed_axes) and sizes[dimension] != 1:
            reversed_axes.add(axis)
        else:
            reversed_axes.discard(axis)

    # The axes that the view kept can have been removed by an integer, and each access can insert new ones
    slots = []
    for slot in access.plan.slots:
        axis = layout[slot.axis].axis if slot.axis is not None else None
        if axis is not None:
            slots.append(IndexSlot(slot.kind, axis))
        elif slot.kind in (AxisKind.KEEP, AxisKind.NEWAXIS):
            slots.append(IndexSlot(AxisKind.NEWAXIS, None))
    slots += [slot for slot in view.plan.slots if slot.kind is AxisKind.DROP]
    return DataAccess(
        view.container,
        subsets.Range(ranges),
        view.descriptor,
        plan=IndexPlan(slots, view.plan.ndim),
        reversed_axes=frozenset(reversed_axes),
    )


def _reject_out_of_range(node: ast.Subscript, subset: subsets.Range, descriptor: data.Data) -> None:
    """
    Refuse a subscript whose bounds are known at compile time and fall outside
    the container.

    Only fully constant bounds against a fully constant dimension are judged;
    a symbolic extent could be anything at run time and is left alone. Negative
    indices have already been normalized against the shape by this point
    (``A[-1]`` on ``float64[5]`` arrives as ``A[4]``), so a negative bound here
    is genuinely below the array rather than a Python-style wrap.

    SDFG validation would find these accesses as well, but its message does not contain the expression of the user.

    :raises DaceSyntaxError: If a constant bound lies outside the container.
    """
    if isinstance(descriptor, data.Scalar) and isinstance(descriptor.dtype, dtypes.pyobject):
        raise UnsupportedFeatureError(
            "Only Python can access the elements of a Python object", node=node, category="pyobject-propagation"
        )
    for axis, (bounds, size) in enumerate(zip(subset.ranges, descriptor.shape)):
        extent = _constant_bound(size)
        if extent is None:
            continue
        start, end = _constant_bound(bounds[0]), _constant_bound(bounds[1])
        # Ranges include their end
        if (start is not None and start < 0) or (end is not None and end >= extent):
            raise UnsupportedFeatureError(
                f'Index out of range in "{astutils.unparse(node)}": axis {axis} of this access spans '
                f"[{start}, {end}], but the container has {extent} element(s) along it",
                node=node,
                category="index-out-of-range",
            )


def _constant_bound(value: Any) -> int | None:
    """The integer that a bound or size represents, or None if it is symbolic."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _member_index_reads(node: ast.Subscript, state: LoweringState) -> list[str]:
    """
    Finds the reads of structure members in an index (``A.indices[idx]`` in ``B[i, A.indices[idx]]``) and returns their
    source code. This must run before the memlet parser, which does not support them.
    """
    return [
        astutils.unparse(read)
        for read in indirect_index_reads(node, state)
        if any(isinstance(inner, ast.Attribute) for inner in ast.walk(read))
    ]


def keeps_range(node: ast.Subscript, state: LoweringState, ndim: int | None = None) -> bool:
    """
    Whether a subscript selects a range in some dimension: with a slice, ``Ellipsis``, or fewer indices than dimensions.
    Such an access cannot be an indirect access in a tasklet, which only reads single elements.

    :param ndim: The number of dimensions of the container, if it is known.
    """
    elements = index_slots(node.slice)
    if any(isinstance(element, ast.Slice) for element in elements):
        return True
    if any(isinstance(element, ast.Constant) and element.value is Ellipsis for element in elements):
        return True
    if ndim is None:
        base = resolve_access(node.value, state) if isinstance(node.value, (ast.Name, ast.Attribute)) else None
        if base is None:
            return False
        ndim = len(base.subset.ranges)
    # ``newaxis`` does not use a dimension
    indexed = [element for element in elements if not (isinstance(element, ast.Constant) and element.value is None)]
    return len(indexed) < ndim


def promote_index_reads(
    node: ast.Subscript, state: LoweringState, force_elements: bool = False, ndim: int | None = None
) -> ast.Subscript:
    """
    Defines symbols for the data that an index reads, and replaces the reads by these symbols. This applies to:

    - The bounds of slices, including those of a single element (``A[n:n + 1]``), as ranges can only contain symbols.
    - Other indices if the subscript contains a range (``A[col[i], 0:5]``, see :func:`keeps_range`), since tasklets can
      only read single elements indirectly.
    - Scalars with the same value in the whole program (see :func:`_invariant_scalar_index`).

    Any other index that reads data (``x[A_col[j]]``) does not change and is evaluated in a tasklet.

    The symbols are defined by interstate assignments before the access and reused if possible, so that both sides of
    ``O[0:n] = A[0:n] + 1.0`` have the same size (see ``LoweringState.reusable_index_symbol``).

    :param force_elements: Replaces the reads in all indices, because the subscript itself defines a symbol (``ends[k]``
        in ``O[0:ends[k]]``), and interstate edges cannot use data as an index.
    :param ndim: The number of dimensions of the container, if it is known.
    :raises UnsupportedFeatureError: If a value that has to become a symbol is not a single integer.
    """
    _check_types_of_indices(node, state)
    elements = index_slots(node.slice)
    ranged = force_elements or keeps_range(node, state, ndim)
    sources: list[ast.expr] = []
    for element in elements:
        if isinstance(element, ast.Slice):
            sources.extend(bound for bound in (element.lower, element.upper, element.step) if bound is not None)
        elif ranged or _invariant_scalar_index(element, state):
            sources.append(element)

    replacements: dict[str, str] = {}
    for source in sources:
        for read in scalar_data_reads(source, state):
            key = astutils.unparse(read)
            if key not in replacements:
                replacements[key] = _index_symbol(read, node, state)
    if not replacements:
        return node
    promoted = astutils.copy_tree(node)
    promoted.slice = substitute_index_reads(promoted.slice, replacements)
    return ast.fix_missing_locations(ast.copy_location(promoted, node))


def _invariant_scalar_read(read: ast.expr, state: LoweringState) -> bool:
    """Whether one data read in an index position is an integer scalar that holds a single value."""
    if not isinstance(read, ast.Name):
        return False
    if read.id in state.context.assigned_source_names:
        # A name that is assigned once has one value for all reads. This only includes values that come directly from a
        # container (``N = d[0]``), as simplification can replace the results of computations (``l = i + k``) in the
        # subset itself.
        if read.id not in state.context.foldable_scalar_names:
            return False
        if read.id not in state.context.data_sourced_scalar_names:
            return False
    binding = state.context.bindings.get(read.id)
    if binding is None or binding.kind != "container" or binding.container is None:
        return False
    descriptor = state.context.containers.get(binding.container)
    if not isinstance(descriptor, data.Scalar):
        return False
    dtype = descriptor.dtype
    return isinstance(dtype, dtypes.typeclass) and dtype in dtypes.INTEGER_TYPES


def _invariant_scalar_index(element: ast.expr, state: LoweringState) -> bool:
    """
    Whether an index only reads integer scalars that never change: arguments that the program does not assign, or names
    that it assigns once before every use.

    With a symbol for the scalar argument ``l``, the subset of ``A[i, j, l]`` is exact. A tasklet that evaluates the
    index would read the whole array instead, which prevents transformations such as ``LoopToMap``.

    :param element: The index of one dimension, which can be compound (``i - 1 + N``).
    :param state: The lowering state.
    """
    reads = scalar_data_reads(element, state)
    return bool(reads) and all(_invariant_scalar_read(read, state) for read in reads)


def _index_symbol(read: ast.expr, node: ast.AST, state: LoweringState) -> str:
    """
    Returns the symbol for a value that an index reads, which is defined if there is no reusable one.

    Interstate edges cannot use data as an index, so the indices of the read become symbols first: With a scalar ``k``,
    ``ends[k]`` is read as ``ends[__idx_k_0]``.
    """
    if isinstance(read, ast.Subscript):
        read = promote_index_reads(read, state, force_elements=True)
    access = resolve_access(read, state)
    expression = scalar_read_expression(access, state) if access is not None else None
    if expression is None or data_dependent_container_names(access.subset, state.context) != (set(), set()):
        raise state.context.unsupported(
            f'Subscript index reads "{astutils.unparse(read)}", which is not a single element of known position',
            node,
            "data-dependent-subscript",
        )
    existing = state.reusable_index_symbol(expression)
    if existing is not None:
        return existing
    dtype = access.descriptor.dtype
    if not isinstance(dtype, dtypes.typeclass) or dtype not in dtypes.INTEGER_TYPES:
        raise state.context.unsupported(
            f'Subscript index depends on non-integer data "{access.container}"', node, "data-dependent-subscript"
        )
    # The names of structure members contain dots, which are not valid in symbols
    symbol_name = state.context.fresh_name(f"__idx_{access.container.lstrip('_').replace('.', '_')}_")
    # Containers with this size cannot be returned. The description is part of the error message
    state.context.deferred_symbols[symbol_name] = f'the value of "{astutils.unparse(read)}"'
    state.context.expression_sources[symbol_name] = read
    state.emitter.define_symbol(symbol_name, expression, dtype)
    state.record_index_symbol(expression, symbol_name, (access.container,))
    if expression == access.container:
        branch_facts.transfer(access.container, symbol_name, state)
    return symbol_name


def scalar_read_expression(access: DataAccess, state: LoweringState) -> str | None:
    """
    Returns the expression that reads a single element in an interstate assignment (``bounds[0]``), or None if the
    access has several elements.

    Scalars are only named, since they are values in generated code and cannot be indexed. Views only exist inside of
    SDFG states, so their elements are read from the container behind them, or copied to a new scalar.
    """
    if isinstance(access.descriptor, data.Scalar):
        return access.container
    try:
        if data._prod(access.subset.size()) != 1:
            return None
    except TypeError:
        return None
    container, index = access.container, access.subset.min_element()
    while container in state.emitter.views:
        memlet = state.emitter.views[container]
        view, viewed = state.context.containers[container], state.context.containers[memlet.data]
        container, index = memlet.data, _index_behind_view(index, view, viewed, memlet.subset)
        if index is None:  # For example, a reshaped array: a state has to read the element
            element = state.context.add_container("__element", data.Scalar(access.descriptor.dtype), transient=True)
            state.emitter.emit(tn.CopyNode(target=element, memlet=Memlet(data=access.container, subset=access.subset)))
            return element
    return f"{container}[{', '.join(str(begin) for begin in index)}]"


def _index_behind_view(
    index: Sequence[Any], view: data.Data, viewed: data.Data, subset: subsets.Subset
) -> list[Any] | None:
    """
    Finds an element of a view in the container that it refers to.

    :param index: The index of the element in the view.
    :param view: The descriptor of the view.
    :param viewed: The descriptor of the container.
    :param subset: The elements of the container that the view contains.
    :return: The index in the container, or None if the view is not a slice of it, such as a reshaped array.
    """
    if not isinstance(view, data.Array) or not isinstance(viewed, data.Array) or not isinstance(subset, subsets.Range):
        return None
    result = subset.min_element()
    sizes = subset.size()
    dimensions = [i for i, size in enumerate(sizes) if size != 1]
    view_dimensions = [i for i, size in enumerate(view.shape) if size != 1]
    if len(dimensions) != len(view_dimensions):
        return None
    for i, j in zip(dimensions, view_dimensions):
        _, _, step = subset.ranges[i]
        if sizes[i] != view.shape[j] or viewed.strides[i] * step != view.strides[j]:
            return None
        result[i] += index[j] * step
    return result


def data_dependent_container_names(subset: subsets.Range, context) -> tuple[set, set]:
    """
    Finds the names in a subset that refer to containers instead of symbols.

    Array reads in an index, such as ``A_col[j]`` in ``x[A_col[j]]``, are function calls (``A_col(j)``) in the symbolic
    expressions of the memlet parser, and thus not part of ``subsets.Range.free_symbols``.

    :return: A tuple of the names of scalars and the names of arrays.
    """
    names = set()
    for dim in subset.ranges:
        for component in dim:
            names |= symbolic.free_symbols_and_functions(component)
    scalar_reads = set()
    array_reads = set()
    for name in names:
        binding = context.resolve(name)
        if binding is None or binding.kind != "container":
            continue
        descriptor = context.containers[binding.container]
        if isinstance(descriptor, data.Scalar):
            scalar_reads.add(name)
        else:
            array_reads.add(name)
    return scalar_reads, array_reads


def _member_access(node: ast.Attribute, state: LoweringState) -> DataAccess | None:
    """Resolves a structure member (``structure.member``) to an access to the whole member."""
    if not isinstance(node.value, ast.Name):
        return None
    member = state.context.member_access_of(node.value.id, node.attr)
    if member is None:
        return None
    path, descriptor = member
    return DataAccess(path, subsets.Range.from_array(descriptor), descriptor, plan=container_plan(descriptor))


def wrap_negative_indices(index: ast.expr, code: ast.expr, extents: Sequence[Any], state: LoweringState) -> ast.expr:
    """
    Converts negative indices, which count from the end, in generated code. ``memlet_parser.wrap_scalar_index`` does the
    same for memlets.

    :param index: The index expression of the program, a tuple for a multidimensional access.
    :param code: The same expression as it appears in generated code.
    :param extents: The size of each dimension.
    :param state: The lowering state to resolve names in.
    :return: The generated code, which converts the indices that can be negative.
    """
    elements, codes = index_slots(index), index_slots(code)
    if len(codes) != len(extents):
        return code
    wrapped = [_wrap_index(*each, state) for each in zip(elements, codes, extents)]
    if not isinstance(code, ast.Tuple):
        return wrapped[0]
    return ast.copy_location(ast.Tuple(elts=wrapped, ctx=ast.Load()), code)


def _wrap_index(element: ast.expr, code: ast.expr, extent: Any, state: LoweringState) -> ast.expr:
    """Converts one index in generated code."""
    return wrap_index_code(code, extent, state.inference.is_nonnegative(element, extent))


def wrap_index_code(code: ast.expr, extent: Any, nonnegative: bool | None) -> ast.expr:
    """
    Converts one index in generated code to the position it refers to.

    :param code: The index.
    :param extent: The size of the dimension.
    :param nonnegative: Whether the index is never negative (True) or always (False), or None if this is not known.
    :return: The position, which is a conditional expression if the sign is only known at run time.
    """
    if nonnegative or (nonnegative is None and not Config.get_bool("frontend", "runtime_negative_indices")):
        return code
    wrapped = ast.BinOp(left=astutils.copy_tree(code), op=ast.Add(), right=astutils.symbolic_ast(extent))
    if nonnegative is None:  # ``%`` truncates in C++
        test = ast.Compare(left=astutils.copy_tree(code), ops=[ast.Lt()], comparators=[ast.Constant(value=0)])
        wrapped = ast.IfExp(test=test, body=wrapped, orelse=code)
    return ast.fix_missing_locations(ast.copy_location(wrapped, code))


def indirect_index_reads(array_expression: ast.expr, state: LoweringState) -> list[ast.expr]:
    """
    Finds the data reads in the index of an indirect access, such as ``A_col[j]`` in ``x[A_col[j]]``, which has to be
    evaluated in a tasklet.

    This must run before :func:`resolve_access`, which does not support such an index. The result is empty in two other
    cases:

    - If the subscript selects a range (``A[col[i], 0:5]``), :func:`promote_index_reads` defines symbols for the
      indices.
    - Whole arrays as an index (``A[indices]``) are not indirect accesses but NumPy advanced indexing (see
      :mod:`~dace.frontend.python.nextgen.lowering.mechanisms.advanced_indexing`).
    """
    if not isinstance(array_expression, ast.Subscript):
        return []
    if keeps_range(array_expression, state):
        return []
    elements = index_slots(array_expression.slice)
    reads: list[ast.expr] = []
    seen: set = set()
    for element in elements:
        # ``promote_index_reads`` defines a symbol for such a scalar
        if _invariant_scalar_index(element, state):
            continue
        for read in scalar_data_reads(element, state):
            key = astutils.unparse(read)
            if key not in seen:
                seen.add(key)
                reads.append(read)
    return reads


def scalar_data_reads(expression: ast.expr, state: LoweringState) -> list[ast.expr]:
    """Finds the outermost reads of single elements in an expression, in order and without duplicates."""
    reads: list[ast.expr] = []
    seen: set = set()

    class _Collector(ast.NodeVisitor):
        def _try_collect(self, node: ast.expr) -> bool:
            if not isinstance(getattr(node, "ctx", ast.Load()), ast.Load):
                return False
            access = resolve_access(node, state)  # UnsupportedFeatureError propagates (nested indirection)
            if access is None or not access.is_scalar_access:
                return False
            if access.container in state.context.symbolic_scalar_values:
                # Subsets already contain the value of this scalar
                return False
            key = astutils.unparse(node)
            if key not in seen:
                seen.add(key)
                reads.append(node)
            return True

        def visit_Subscript(self, node: ast.Subscript) -> None:
            if not self._try_collect(node):
                self.generic_visit(node)

        def visit_Attribute(self, node: ast.Attribute) -> None:
            if not self._try_collect(node):
                self.generic_visit(node)

        def visit_Name(self, node: ast.Name) -> None:
            self._try_collect(node)

    _Collector().visit(expression)
    return reads


def resolve_symbol_names(node: ast.expr, state: LoweringState) -> ast.expr:
    """
    Copies an expression, and replaces the names of the program by the names of containers and symbols, or by their
    compile-time values.
    """

    class _Resolver(ast.NodeTransformer):
        def visit_Name(self, name_node: ast.Name) -> ast.expr:
            binding = state.context.resolve(name_node.id)
            if binding is not None and binding.kind == "container":
                name_node.id = binding.container
                return name_node
            if binding is not None and binding.kind == "static":
                elements = [
                    self.visit(astutils.copy_tree(e)) for e in state.context.static_values[name_node.id].elements
                ]
                return ast.copy_location(ast.Tuple(elts=elements, ctx=ast.Load()), name_node)
            return state.inference.compile_time_expression(name_node) or name_node

        def visit_Attribute(self, attribute_node: ast.Attribute) -> ast.expr:
            return state.inference.compile_time_expression(attribute_node) or self.generic_visit(attribute_node)

        def visit_Subscript(self, subscript_node: ast.Subscript) -> ast.expr:
            value = state.inference.compile_time_expression(subscript_node)
            if value is not None:
                return value
            index, accessed = astutils.copy_tree(subscript_node.slice), None
            if not any(isinstance(element, ast.Slice) for element in index_slots(index)):
                accessed = resolve_access(subscript_node.value, state)
            self.generic_visit(subscript_node)
            if accessed is not None:
                shape = accessed.descriptor.shape
                subscript_node.slice = wrap_negative_indices(index, subscript_node.slice, shape, state)
            return subscript_node

    return ast.fix_missing_locations(_Resolver().visit(astutils.copy_tree(node)))


def resolve_condition_names(node: ast.expr, state: LoweringState) -> ast.expr:
    """
    Converts a condition for generated code (see :func:`resolve_symbol_names`), and evaluates it if it is constant.

    Arrays with one element are indexed, since their name is a pointer in generated code, which would always be true.
    Larger arrays do not change.

    :param node: The canonical condition.
    :param state: The lowering state.
    :return: The converted copy of the condition.
    """
    result = resolve_symbol_names(node, state)
    if not any(isinstance(child, (ast.Name, ast.Call)) for child in ast.walk(result)):
        try:
            return ast.copy_location(ast.Constant(value=bool(astutils.evalnode(result, {}))), node)
        except (SyntaxError, ValueError):
            pass  # Not known at compile time

    class _Dereferencer(ast.NodeTransformer):
        def visit_Compare(self, compare: ast.Compare) -> ast.AST:
            """Replaces ``x in (a, b)`` with ``x == a or x == b``."""
            self.generic_visit(compare)
            if len(compare.ops) != 1 or not isinstance(compare.ops[0], (ast.In, ast.NotIn)):
                return compare
            elements = compare.comparators[0]
            if not isinstance(elements, ast.Tuple) or not elements.elts:
                return compare
            is_in = isinstance(compare.ops[0], ast.In)
            tests = [
                ast.Compare(left=compare.left, ops=[ast.Eq() if is_in else ast.NotEq()], comparators=[element])
                for element in elements.elts
            ]
            return tests[0] if len(tests) == 1 else ast.BoolOp(op=ast.Or() if is_in else ast.And(), values=tests)

        def visit_Subscript(self, subscript_node: ast.Subscript) -> ast.AST:
            # The value is accessed by an element already, so only the index can contain such names
            subscript_node.slice = self.visit(subscript_node.slice)
            return subscript_node

        def visit_Name(self, name_node: ast.Name) -> ast.AST:
            descriptor = state.context.containers.get(name_node.id)
            # Scalars are values in generated code, not pointers
            if descriptor is None or isinstance(descriptor, data.Scalar):
                return name_node
            if data._prod(descriptor.shape) != 1:
                return name_node
            index = ast.Tuple(elts=[ast.Constant(value=0) for _ in descriptor.shape], ctx=ast.Load())
            return ast.copy_location(ast.Subscript(value=name_node, slice=index, ctx=ast.Load()), name_node)

    return ast.fix_missing_locations(_Dereferencer().visit(result))


def substitute_data_operands(
    expr: ast.expr, state: LoweringState, connector_prefix: str = "__in"
) -> tuple[str, list[tuple[str, DataAccess]]]:
    """
    Replaces every data access in a canonical flat expression with a tasklet connector.

    Indirect reads such as ``x[A_col[j]]`` use a connector for the whole array and one for each index, and the tasklet
    reads the element (``__in0[__in1]``).

    :return: A tuple of the new source code, and pairs of connector and access in order of appearance.
    """
    operands: list[tuple[str, DataAccess]] = []
    seen: dict = {}
    rewritten = astutils.copy_tree(expr)

    class _Substituter(ast.NodeTransformer):
        def visit_Subscript(self, subscript_node: ast.Subscript) -> ast.AST:
            if isinstance(subscript_node.ctx, ast.Load):
                if isinstance(subscript_node.value, (ast.Name, ast.Attribute)):
                    reads = indirect_index_reads(subscript_node, state)
                    if reads:
                        return self._indirect_subscript(subscript_node)
                access = resolve_access(subscript_node, state)
                if access is not None:
                    return self._connector_for(subscript_node, access)
            return state.inference.compile_time_expression(subscript_node) or self.generic_visit(subscript_node)

        def visit_Attribute(self, attribute_node: ast.Attribute) -> ast.AST:
            if isinstance(attribute_node.ctx, ast.Load):
                access = resolve_access(attribute_node, state)
                if access is not None:
                    return self._connector_for(attribute_node, access)
            return state.inference.compile_time_expression(attribute_node) or self.generic_visit(attribute_node)

        def visit_Name(self, name_node: ast.Name) -> ast.AST:
            if isinstance(name_node.ctx, ast.Load):
                access = resolve_access(name_node, state)
                if access is not None:
                    return self._connector_for(name_node, access)
            value = state.inference.compile_time_expression(name_node)
            if value is None and name_node.id not in state.context.symbols:
                raise state.context.unsupported(
                    f'Generated code cannot use the value of "{name_node.id}"', name_node, "compile-time-value"
                )
            return value or name_node

        def visit_Constant(self, constant: ast.Constant) -> ast.AST:
            # The replacements import this package
            from dace.frontend.python.replacements.operators import constant_code

            if not isinstance(constant.value, numpy.floating):
                return constant
            code = ast.parse(constant_code(constant.value), mode="eval").body
            return code if isinstance(code, ast.Call) else constant

        def visit_Call(self, call: ast.Call) -> ast.AST:
            call.args = [self.visit(argument) for argument in call.args]
            call.keywords = [self.visit(keyword) for keyword in call.keywords]
            return call

        def _indirect_subscript(self, node: ast.Subscript) -> ast.AST:
            base_access = resolve_access(node.value, state)
            if base_access is None or isinstance(base_access.descriptor.dtype, dtypes.pyobject):
                raise state.context.unsupported(
                    f"Indirect access references unknown or interpreter-only container "
                    f'"{astutils.unparse(node.value)}"',
                    node,
                    "indirect-memlet",
                )
            base_key = astutils.unparse(node.value) + "\0indirect"
            if base_key not in seen:
                connector = f"{connector_prefix}{len(operands)}"
                operands.append(
                    (
                        connector,
                        DataAccess(base_access.container, base_access.subset, base_access.descriptor, indirect=True),
                    )
                )
                seen[base_key] = connector
            connector = seen[base_key]
            _check_types_of_indices(node, state)
            index_node = self.visit(_with_integer_powers(node.slice, state))
            index_node = wrap_negative_indices(node.slice, index_node, base_access.subset.size(), state)
            # The source code of an index tuple contains parentheses, and ``base[(i, 1:3)]`` is not valid in Python
            replacement = ast.Subscript(value=ast.Name(id=connector, ctx=ast.Load()), slice=index_node, ctx=ast.Load())
            return ast.fix_missing_locations(ast.copy_location(replacement, node))

        def _connector_for(self, original: ast.expr, access: DataAccess) -> ast.Name:
            key = astutils.unparse(original)
            if key not in seen:
                connector = f"{connector_prefix}{len(operands)}"
                operands.append((connector, access))
                seen[key] = connector
            return ast.copy_location(ast.Name(id=seen[key], ctx=ast.Load()), original)

    code = astutils.unparse(ast.fix_missing_locations(_Substituter().visit(rewritten)))
    return code, operands


def substitute_index_reads(index_expression: ast.expr, index_names: dict[str, str]) -> ast.expr:
    """
    Copies an index expression, and replaces the given data reads (by source code) with the names of connectors or
    symbols.
    """
    result = astutils.copy_tree(index_expression)

    class _Replacer(ast.NodeTransformer):
        def visit(self, node: ast.AST) -> ast.AST:
            key = astutils.unparse(node) if isinstance(node, ast.expr) else None
            if key in index_names:
                return ast.copy_location(ast.Name(id=index_names[key], ctx=ast.Load()), node)
            return super().visit(node)

    return ast.fix_missing_locations(_Replacer().visit(result))


def lower_indirect_write(
    target: ast.Subscript, value: ast.expr, statement: ast.stmt, state: LoweringState, wcr: str | None = None
) -> bool:
    """
    Lowers a write to an element whose index depends on data (``hist[bin] = x``) to a tasklet that writes to a pointer
    (``__arr[__ind0] = ...``), with an input connector for each value that the index reads.

    :param wcr: Conflict resolution function for accumulations (``hist[bin] += 1``) in a map.
    :return: False if the index does not depend on data.
    :raises UnsupportedFeatureError: If the array or an index is unknown or a Python object.
    """
    if not isinstance(target.value, (ast.Name, ast.Attribute)):
        return False
    if not indirect_index_reads(target, state):
        return False
    # The subset of the write can only name symbols: a scalar that never changes, which is not read in the tasklet
    # (see ``indirect_index_reads``), becomes one
    target = promote_index_reads(target, state)
    reads = indirect_index_reads(target, state)
    base_access = resolve_access(target.value, state)
    if base_access is None or isinstance(base_access.descriptor.dtype, dtypes.pyobject):
        raise state.context.unsupported(
            f'Indirect write references unknown or interpreter-only container "{astutils.unparse(target.value)}"',
            target,
            "indirect-memlet",
        )

    index_names: dict[str, str] = {}
    in_memlets: dict[str, Memlet] = {}
    for read in reads:
        access = resolve_access(read, state)
        if access is None or isinstance(access.descriptor.dtype, dtypes.pyobject):
            raise state.context.unsupported(
                "Indirect write index references an unknown or interpreter-only container", target, "indirect-memlet"
            )
        connector = f"__ind{len(index_names)}"
        in_memlets[connector] = Memlet(data=access.container, subset=access.subset)
        index_names[astutils.unparse(read)] = connector

    write_subset = _indirect_write_subset(target, reads, base_access, state)
    _check_types_of_indices(target, state)
    substituted_index = substitute_index_reads(_with_integer_powers(target.slice, state), index_names)
    substituted_index = wrap_negative_indices(target.slice, substituted_index, base_access.descriptor.shape, state)
    substituted_index = _squeeze_index_to_memlet(substituted_index, write_subset)
    index_code = astutils.unparse(
        ast.Subscript(value=ast.Name(id="__arr", ctx=ast.Load()), slice=substituted_index, ctx=ast.Load())
    )

    code, operands = substitute_data_operands(value, state, connector_prefix="__val")
    for connector, operand in operands:
        if isinstance(operand.descriptor.dtype, dtypes.pyobject):
            raise state.context.unsupported(
                f'The type of "{state.context.describe_expression(value)}" is not known',
                statement,
                "pyobject-propagation",
            )
        in_memlets[connector] = Memlet(data=operand.container, subset=operand.subset)

    # The subset covers all elements that the index may refer to, but only one of them is written. Without an explicit
    # volume, memlet propagation would count the whole subset in every iteration.
    out_memlet = Memlet(data=base_access.container, subset=write_subset, wcr=wcr)
    out_memlet.volume = 1
    out_memlet.dynamic = True
    label = f"indirect_write_{getattr(statement, 'lineno', 0)}"
    state.emitter.emit_tasklet(label, f"{index_code} = {code}", in_memlets, {"__arr": out_memlet})
    return True


def _indirect_write_subset(
    target: ast.Subscript, reads: list[ast.expr], base_access: DataAccess, state: LoweringState
) -> subsets.Range:
    """
    Returns the elements that an indirect write may modify: the whole dimension where the index depends on data, and a
    single element for other indices (``0``, ``i + 1``).

    The subset must not be larger than necessary, as it means that these elements are defined after the write.

    :return: The subset, or the whole container if the indices do not match its dimensions or are not symbolic.
    """
    shape = list(base_access.descriptor.shape)
    elements = list(target.slice.elts) if isinstance(target.slice, ast.Tuple) else [target.slice]
    if len(elements) != len(shape):
        return base_access.subset  # Not one index per dimension: leave it whole

    ranges = []
    for element, extent in zip(elements, shape):
        identifiers = {id(node) for node in ast.walk(element)}
        if any(id(read) in identifiers for read in reads):
            ranges.append((0, extent - 1, 1))
            continue
        # A variable with a compile-time value is not read (``k = 5``), and the subset can only name symbols
        inferred = state.inference.infer(element)
        if inferred.kind in ("symbolic", "constant"):
            index = symbolic.pystr_to_symbolic(inferred.value)
        else:
            try:
                index = symbolic_expression(resolve_symbol_names(element, state))
            except Exception:
                return base_access.subset  # Not symbolizable: keep the safe over-approximation
        index = wrap_scalar_index(index, extent, state.context.is_nonnegative)
        ranges.append((index, index, 1))
    return subsets.Range(ranges)


def _squeeze_index_to_memlet(index: ast.expr, subset: subsets.Range) -> ast.expr:
    """
    Removes the indices of dimensions in which a memlet has size 1, as they do not exist in the connector of a tasklet.
    For example, ``a[0, ind, 0]`` is written as ``__arr[__ind0]``.

    The condition must match :meth:`~dace.subsets.Range.data_dims`, which tasklet validation uses.
    """
    elements = list(index.elts) if isinstance(index, ast.Tuple) else [index]
    ranges = subset.ranges
    if len(elements) != len(ranges):
        return index  # Not a full per-dimension index: leave it alone
    kept = [element for element, (begin, end, _) in zip(elements, ranges) if (end - begin + 1) != 1]
    if len(kept) == len(elements) or not kept:
        return index
    return kept[0] if len(kept) == 1 else ast.Tuple(elts=kept, ctx=ast.Load())


def indexed_subset(access: DataAccess, params: list[str], result_shape: Sequence[Any] | None = None) -> subsets.Range:
    """
    Computes the element of an access that one iteration of a map over the result uses.

    As in NumPy, dimensions are aligned to the right, and dimensions of size 1 are repeated. The index plan determines
    the alignment instead of the subset, which is the same for ``A[:, None]`` and ``A[None, :]``.

    :param access: The access.
    :param params: The map parameter for each dimension of the result, or None for dimensions that are not iterated.
    :param result_shape: The shape of the result, if dimensions of the access can have size 1 at run time instead.
    :raises UnsupportedFeatureError: If the access has more dimensions than the result, except for leading ones of size
        1.
    """
    shape = access.numpy_shape
    excess = len(shape) - len(params)
    if excess > 0 and any(size != 1 for size in shape[:excess]):
        raise UnsupportedFeatureError(
            f"Operand shape {tuple(shape)} has higher rank than the broadcast result ({len(shape)} > {len(params)})",
            category="broadcast",
        )

    ranges: list[tuple | None] = [None] * len(access.subset.ranges)
    offset = len(params) - len(shape)  # Right-alignment against the result
    if access.plan is None:
        # The meaning of the index is unknown, so align the dimensions with more than one element
        nondegenerate = [dim for dim, size in enumerate(access.subset.size()) if size != 1]
        placement = {dim: offset + position for position, dim in enumerate(nondegenerate)}
    else:
        placement = {
            entry.axis: offset + position
            for position, entry in enumerate(access.plan.result_layout())
            if entry.kind == SOURCE
        }

    sizes = access.subset.size()
    for axis, (start, end, step) in enumerate(access.subset.ranges):
        slot = placement.get(axis)
        if slot is None or slot < 0 or sizes[axis] == 1 or params[slot] is None:
            # The axis is not part of the result, has a single element, or is not iterated
            index = start
        else:
            distance = symbolic.pystr_to_symbolic(params[slot]) * step
            if result_shape is not None and symbolic.as_number(sizes[axis] - result_shape[slot]) != 0:
                distance *= sympy.Min(1, sizes[axis] - 1)  # Repeats a dimension of size 1
            # ``A[::-1]`` starts at the end of the forward range
            index = end - distance if axis in access.reversed_axes else start + distance
        ranges[axis] = (index, index, 1)
    return subsets.Range(ranges)
