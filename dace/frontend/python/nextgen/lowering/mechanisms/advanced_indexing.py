# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
NumPy advanced indexing, in which arrays are used as an index: ``A[indices]``, ``A[rows, columns]``, or
``A[ind, 2:7:2, [15, 10, 1]]``. In contrast to an index that reads a single element (``x[A_col[j]]``, see
:func:`~dace.frontend.python.nextgen.lowering.access.indirect_index_reads`), the index arrays are broadcast, and
:mod:`~dace.frontend.python.nextgen.semantics.indexing` determines the shape of the result.

Reads and writes become a map over the result with the tasklet ``__out = __arr[__inp0, __inp1, ...]``, or the
corresponding assignment to ``__arr``. The memlet of ``__arr`` contains the whole dimension for each index array, and
one element of other dimensions. Every index array has a connector that reads one element.

Boolean masks are different, as the number of selected elements is only known while the program runs: Writes visit all
elements (:func:`emit_masked_write`), and reads count the elements to create a container (:func:`emit_boolean_gather`).
"""

import ast
import contextlib
import copy
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from numbers import Number
from typing import Any

import numpy
import sympy

from dace import data, dtypes, subsets, symbolic
from dace.config import Config
from dace.frontend.python import astutils
from dace.frontend.python.memlet_parser import MemletExpr
from dace.frontend.python.nextgen.common import UnsupportedFeatureError
from dace.frontend.python.nextgen.lowering.access import (
    DataAccess,
    indexed_subset,
    promote_index_reads,
    resolve_access,
)
from dace.frontend.python.nextgen.lowering.mechanisms import elementwise, overlap, runtime_checks, slice_bounds
from dace.frontend.python.nextgen.lowering.mechanisms.conflict import WCR_OPERATORS
from dace.frontend.python.nextgen.lowering.registry import LoweringState
from dace.frontend.python.nextgen.semantics.indexing import CHUNK, IndexPlan, build_plan, reverse_normalized
from dace.memlet import Memlet
from dace.properties import CodeBlock
from dace.sdfg.analysis.schedule_tree import treenodes as tn
from dace.sdfg.state import LoopRegion

#: Operators that can update the elements of a mask. Every element is written once, so that their order does not matter
UPDATE_OPERATORS = {
    **WCR_OPERATORS,
    ast.FloorDiv: "//",
    ast.Mod: "%",
    ast.Pow: "**",
    ast.LShift: "<<",
    ast.RShift: ">>",
}


@dataclass(frozen=True)
class AdvancedIndex:
    """
    A resolved advanced-indexing access, ready to emit.

    :param container: The indexed container.
    :param output_shape: The NumPy result shape of the access.
    :param map_ranges: Map parameter to its ``(start, end, step)`` range,
                       covering the whole result index space.
    :param base_subset: Subset of the base array read (or written) by one
                        iteration: basic dimensions pinned to one element,
                        advanced dimensions left whole so the connector is a
                        pointer the tasklet can index.
    :param parameters: The index of one iteration in each dimension of the result.
    :param index_memlets: One element-read memlet per index array, in the order
                          their connectors appear in the tasklet code.
    :param index_extents: The extent of the base dimension each index array
                          indexes into, in the same order -- what a negative
                          index entry wraps against (see
                          :func:`index_expressions`).
    :param index_is_unsigned: Whether each index array has an unsigned type, so that no entry is negative.
    """

    container: str
    descriptor: data.Data
    output_shape: list[Any]
    map_ranges: dict[str, tuple[Any, Any, Any]]
    base_subset: subsets.Range
    parameters: list[Any]
    index_memlets: tuple[Memlet, ...]
    index_extents: tuple[Any, ...] = ()
    index_is_unsigned: tuple[bool, ...] = ()


def index_arrays(expr: MemletExpr) -> dict[int, Any]:
    """The index array of each dimension that has one."""
    return expr.arrdims or {}


def has_boolean_index(expr: MemletExpr, context, index_types: dict[str, data.Data] | None = None) -> bool:
    """
    Whether any index array is a boolean mask, so that the size of the result depends on data.

    :param index_types: Descriptors of index expressions that are not stored in a container yet.
    """
    for index in index_arrays(expr).values():
        if _index_dtype(index, context, index_types) == dtypes.bool:
            return True
    return False


def _plan_for(expr: MemletExpr, node: ast.expr) -> IndexPlan:
    """
    Returns the meaning of each index of the access.

    :raises UnsupportedFeatureError: If the index does not match the dimensions of the container.
    """
    plan = build_plan(node.slice, len(expr.subset.ranges), frozenset(index_arrays(expr)))
    if plan is None:
        raise UnsupportedFeatureError(
            f'Cannot model the index form of "{astutils.unparse(node)}" against the indexed container',
            node=node,
            category="advanced-indexing",
        )
    return plan


def output_shape(
    expr: MemletExpr, context, inference, node: ast.expr, index_types: dict[str, data.Data] | None = None
) -> list[Any]:
    """
    Returns the shape of the result in NumPy. Inference needs it to create the container before :func:`analyze` runs.
    """
    broadcast = _broadcast_index_shape(expr, context, inference, node, index_types)
    return _plan_for(expr, node).result_shape(expr.subset.size(), broadcast)


def analyze(node: ast.Subscript, base: DataAccess, state: LoweringState) -> AdvancedIndex | None:
    """
    Computes the map ranges, memlets, and result shape of an access.

    :param node: The subscript, in which all index arrays are names.
    :param base: The indexed container.
    :param state: The active lowering state.
    :return: The access, or None if no index is an array.
    :raises UnsupportedFeatureError: If an index array is a boolean mask, or cannot be resolved to a container.
    """
    context, inference, container = state.context, state.inference, base.container
    # The ranges of the map and the memlets can only name symbols, so that bounds of slices that are data become symbols
    node = promote_index_reads(node, state, ndim=len(base.descriptor.shape))
    node, reversed_axes = reverse_normalized(
        node, base.descriptor.shape, inference.constant_int, inference.is_nonnegative
    )
    expr = inference.accesses.parse_access(node)
    if not expr.arrdims:
        return None
    if has_boolean_index(expr, context):
        raise context.unsupported(
            "Boolean-mask indexing produces a data-dependent result size and is only supported on assignment targets",
            node,
            "advanced-indexing",
        )

    slice_bounds.check_slices(expr, node, base.descriptor, state)
    ndrange = expr.subset.ndrange()
    # One map parameter for each dimension with more than one element. Those of index arrays are replaced below.
    iteration = [symbolic.symbol(f"__i{i}") if start != end else 0 for i, (start, end, _) in enumerate(ndrange)]
    elements = [
        end - index * step if axis in reversed_axes else start + index * step
        for axis, ((start, end, step), index) in enumerate(zip(ndrange, iteration))
    ]
    base_subset = subsets.Range([(element, element, 1) for element in elements])
    map_ranges = {
        f"__i{i}": (0, size - 1, 1)
        for i, (size, (start, end, _)) in enumerate(zip(expr.subset.size(), ndrange))
        if start != end
    }

    plan = _plan_for(expr, node)
    broadcast = _broadcast_index_shape(expr, context, inference, node)
    parameters = [f"__ind{i}" for i in range(len(broadcast))]
    for parameter, size in zip(parameters, broadcast):
        map_ranges[parameter] = (0, size - 1, 1)

    # The shape and parameters of the result must be created from the same plan, so that they agree
    result_shape = plan.result_shape(expr.subset.size(), broadcast)
    result_parameters = plan.place(iteration, [symbolic.symbol(parameter) for parameter in parameters], newaxis=0)

    index_memlets: list[Memlet] = []
    index_extents: list[Any] = []
    index_is_unsigned: list[bool] = []
    sizes = expr.subset.size()
    for dimension, index in index_arrays(expr).items():
        if sizes[dimension] == 1:
            # The memlet refers to the only element, so that a tasklet cannot index it
            map_ranges.pop(f"__i{dimension}", None)
            continue
        index_container = _index_container(index, dimension, container, context, inference, node)
        index_shape = context.containers[index_container].shape
        index_memlets.append(Memlet(data=index_container, subset=_broadcast_subset(index_shape, parameters), volume=1))
        index_extents.append(sizes[dimension])
        index_type = context.containers[index_container].dtype.as_numpy_dtype()
        index_is_unsigned.append(numpy.issubdtype(index_type, numpy.unsignedinteger))
        map_ranges.pop(f"__i{dimension}", None)
        base_subset[dimension] = ndrange[dimension]

    return AdvancedIndex(
        container=container,
        descriptor=base.descriptor,
        output_shape=result_shape,
        map_ranges=map_ranges,
        base_subset=base_subset,
        parameters=result_parameters,
        index_memlets=tuple(index_memlets),
        index_extents=tuple(index_extents),
        index_is_unsigned=tuple(index_is_unsigned),
    )


def index_expressions(access: AdvancedIndex) -> list[str]:
    """
    The index expression in a tasklet for each index connector.

    The elements of index arrays are only known at run time. If ``frontend.runtime_negative_indices`` is enabled, the
    tasklet converts negative elements with a conditional expression, because ``%`` truncates in C++. Arrays of an
    unsigned type have none.
    """
    connectors = [f"__inp{position}" for position in range(len(access.index_memlets))]
    if not Config.get_bool("frontend", "runtime_negative_indices"):
        return connectors
    return [
        connector if is_unsigned else f"({connector} + {extent} if {connector} < 0 else {connector})"
        for connector, extent, is_unsigned in zip(connectors, access.index_extents, access.index_is_unsigned)
    ]


def _element_code(access: AdvancedIndex) -> str:
    """The code that refers to the element of the container in a tasklet."""
    indices = index_expressions(access)
    return f"__arr[{', '.join(indices)}]" if indices else "__arr"


def emit_gather(target: DataAccess, access: AdvancedIndex, statement: ast.stmt, state: LoweringState) -> None:
    """Emits a map that reads the elements of an access into a target container."""
    line = getattr(statement, "lineno", 0)
    connectors = [f"__inp{i}" for i in range(len(access.index_memlets))]
    label = f"advanced_index_{line}"
    code = f"__out = {_element_code(access)}"

    in_memlets = {"__arr": Memlet(data=access.container, subset=access.base_subset, volume=1)}
    in_memlets.update(zip(connectors, access.index_memlets))

    out_memlet = Memlet(data=target.container, subset=indexed_subset(target, access.parameters), volume=1)
    state.emitter.emit_mapped_tasklet(label, access.map_ranges, code, in_memlets, {"__out": out_memlet})


def emit_scatter(
    access: AdvancedIndex,
    value: ast.expr,
    statement: ast.stmt,
    state: LoweringState,
    wcr: str | None = None,
    is_ordered: bool = False,
) -> None:
    """
    Emits a map that writes a value to the elements of an access (``A[indices] = B``, ``A[1:2, indices, 3:4] = 2``).

    :param wcr: Conflict resolution function for accumulations. An index array can contain the same index twice, and the
        iterations of a surrounding map can write the same elements: every one of these writes updates the element.
    :param is_ordered: Whether the elements must be written one after the other, because the value has different elements
        and an index array can contain the same index twice. As in NumPy, the last one remains.
    """
    from dace.frontend.python.nextgen.lowering.access import substitute_data_operands

    line = getattr(statement, "lineno", 0)
    index_connectors = [f"__inp{i}" for i in range(len(access.index_memlets))]

    code, operands = substitute_data_operands(value, state, connector_prefix="__val")
    elementwise.check_operands([operand.numpy_shape for _, operand in operands], access.output_shape, statement, state)
    written = DataAccess(access.container, access.base_subset, state.context.containers[access.container])
    # All elements are read before the first one is written, including the indices (``A[A] = 7``)
    in_memlets: dict[str, Memlet] = {
        connector: Memlet(
            data=overlap.stable_container(memlet.data, written, state), subset=memlet.subset, volume=memlet.volume
        )
        for connector, memlet in zip(index_connectors, access.index_memlets)
    }
    for connector, operand in operands:
        if overlap.may_overlap(operand, written, state):
            operand = overlap.copy_to_temporary(operand, state)
        in_memlets[connector] = Memlet(
            data=operand.container, subset=indexed_subset(operand, access.parameters, access.output_shape), volume=1
        )

    out_memlets = {"__arr": Memlet(data=access.container, subset=access.base_subset, volume=1, wcr=wcr)}
    tasklet_code = f"{_element_code(access)} = {code}"

    label = f"advanced_scatter_{line}"
    is_ordered = is_ordered and not _is_unique(access, state)
    schedule = dtypes.ScheduleType.Sequential if is_ordered else dtypes.ScheduleType.Default
    state.emitter.emit_mapped_tasklet(
        label, access.map_ranges, tasklet_code, in_memlets, out_memlets, schedule=schedule
    )


def _is_unique(access: AdvancedIndex, state: LoweringState) -> bool:
    """Whether the index arrays are known at compile time and do not contain an element twice."""
    constants = [state.context.constants.get(memlet.data) for memlet in access.index_memlets]
    if None in constants or not all(symbolic.as_integer(extent) for extent in access.index_extents):
        return False
    # An index and its negative form refer to the same element
    arrays = [value % int(extent) for (_, value), extent in zip(constants, access.index_extents)]
    positions = numpy.stack(numpy.broadcast_arrays(*arrays)).reshape(len(arrays), -1) if arrays else numpy.zeros((1, 2))
    return numpy.unique(positions, axis=1).shape[1] == positions.shape[1]


def emit_masked_write(
    node: ast.Subscript,
    expr: MemletExpr,
    container: str,
    descriptor: data.Data,
    value: ast.expr,
    statement: ast.stmt,
    state: LoweringState,
) -> None:
    """
    Emits a write with a boolean mask (``A[mask] = 2``, ``A[A > 15] += 5``).

    The map visits every element once and either updates it or writes its previous value
    (``__out = <new value> if __mask else __in``), so it does not need conflict resolution.

    If the value is an array, a loop writes its elements to the selected positions one after the other instead.

    :raises UnsupportedFeatureError: If the mask is combined with other index arrays or has another shape than the
        target, or if the value is an array and the statement is in a map.
    """
    mask_container = resolve_single_boolean_mask(node, expr, container, state.context, state.inference)
    slice_bounds.check_slices(expr, node, descriptor, state)
    target_shape = list(expr.subset.size())
    region = DataAccess(container, expr.subset, descriptor)
    mask = DataAccess.whole(mask_container, state.context.containers[mask_container])
    mask_container = overlap.read_before_write(mask, region, state).container  # As in ``mask[1:][mask[:-1]] = False``

    line = getattr(statement, "lineno", 0)
    parameters = [f"__i{i}" for i in range(len(target_shape))]
    element = subsets.Range(
        [
            (start + symbolic.symbol(parameter) * step, start + symbolic.symbol(parameter) * step, 1)
            for parameter, (start, _, step) in zip(parameters, expr.subset.ranges)
        ]
    )
    mask_subset = _mask_element(mask_container, target_shape, parameters, state)

    operator = getattr(statement, "augmented_op", None)
    symbol = UPDATE_OPERATORS.get(type(operator))
    code, operands = substitute_masked_operands(value, state)
    if any(not operand.is_scalar_access for _, operand in operands) and not state.emitter.in_dataflow_scope:
        rank = len(_selected_shape(node, expr, mask_container, None, state.context))
        _emit_masked_scatter(region, mask_container, value, symbol, rank, statement, state)
        return
    in_memlets: dict[str, Memlet] = {
        "__mask": Memlet(data=mask_container, subset=mask_subset, volume=1),
        # Copied, as two memlets cannot share a subset object
        "__in": Memlet(data=container, subset=copy.deepcopy(element), volume=1),
    }
    for connector, operand in operands:
        if not operand.is_scalar_access:
            raise state.context.unsupported(
                "Boolean-mask assignment from an array in a map requires as many values as the mask selects, which is "
                "only known at runtime",
                node,
                "advanced-indexing",
            )
        if overlap.may_overlap(operand, region, state):
            operand = overlap.copy_to_temporary(operand, state)
        in_memlets[connector] = Memlet(data=operand.container, subset=operand.subset, volume=1)

    updated = f"__in {symbol} ({code})" if symbol is not None else f"({code})"
    state.emitter.emit_mapped_tasklet(
        f"masked_write_{line}",
        {parameter: (0, size - 1, 1) for parameter, size in zip(parameters, target_shape)},
        f"__out = {updated} if __mask else __in",
        in_memlets,
        {"__out": Memlet(data=container, subset=element, volume=1)},
    )


def _emit_masked_scatter(
    region: DataAccess,
    mask_container: str,
    value: ast.expr,
    operator: str | None,
    rank: int,
    statement: ast.stmt,
    state: LoweringState,
) -> None:
    """
    Writes the elements of an array to the elements that a mask selects, in C order.

    :param region: The region that the mask refers to.
    :param mask_container: The container of the mask, with one element for each element of the region.
    :param value: The array, which has as many elements as the mask selects.
    :param operator: The operator of an update (``A[mask] += B``), or None.
    :param rank: The number of dimensions of ``A[mask]``.
    """
    values = resolve_access(value, state) if isinstance(value, ast.Name) else None
    if values is None:
        descriptor = state.inference.infer(value).descriptor
        result = data.Array(descriptor.dtype, descriptor.shape)
        values = DataAccess.whole(state.context.add_container("__maskwrite", result, transient=True), result)
        elementwise.emit_computation(values, value, statement, state)
    elif overlap.may_overlap(values, region, state):
        values = overlap.copy_to_temporary(values, state)
    shape = values.descriptor.shape
    if len(shape) != rank or sum(size != 1 for size in shape) > 1:
        raise state.context.unsupported(
            f"The value of a boolean-mask assignment has the shape {tuple(shape)}", statement, "advanced-indexing"
        )
    count = values.subset.num_elements()

    line = getattr(statement, "lineno", 0)

    def write(element: subsets.Range, position: symbolic.symbol) -> None:
        # A single value is written to all elements. The test after the loop finds other differences
        position = sympy.Min(position, count - 1)
        index = [(0, 0, 1) if size == 1 else (position, position, 1) for size in shape]
        inputs = {"__value": Memlet(data=values.container, subset=subsets.Range(index))}
        if operator is not None:
            inputs["__in"] = Memlet(data=region.container, subset=copy.deepcopy(element))
        code = "__out = __value" if operator is None else f"__out = __in {operator} __value"
        outputs = {"__out": Memlet(data=region.container, subset=element)}
        state.emitter.emit_tasklet(f"masked_write_{line}", code, inputs, outputs)

    selected = _emit_selection(region, mask_container, state, write)
    runtime_checks.check(
        f"{selected} != ({symbolic.symstr(count)}) and ({symbolic.symstr(count)}) != 1",
        "ValueError",
        "NumPy boolean array indexing assignment: the mask selects another number of elements than the value has",
        statement,
        state,
    )


def substitute_masked_operands(value: ast.expr, state: LoweringState):
    """Replaces the data reads in the value of a masked write by connectors."""
    from dace.frontend.python.nextgen.lowering.access import substitute_data_operands

    return substitute_data_operands(value, state, connector_prefix="__val")


def resolve_single_boolean_mask(node: ast.Subscript, expr: MemletExpr, container: str, context, inference) -> str:
    """
    Returns the container of the boolean mask in an access, which must be the only index array and have the shape of the
    elements that the other indices select.

    :raises UnsupportedFeatureError: If the access has another form.
    """
    index_map = index_arrays(expr)
    masks = [index for index in index_map.values() if _index_dtype(index, context) == dtypes.bool]
    if len(masks) != len(index_map):
        raise context.unsupported(
            "Boolean-mask indexing cannot be combined with integer array indexing", node, "advanced-indexing"
        )
    if len(masks) != 1:
        raise context.unsupported("Only a single boolean mask index is supported", node, "advanced-indexing")
    mask_container = _index_container(masks[0], next(iter(index_map)), container, context, inference, node)
    mask_shape = list(context.containers[mask_container].shape)
    target_shape = list(expr.subset.size())
    # The mask does not contain the dimensions with an integer index (``A[0, mask]``), so ignore dimensions of size 1.
    # Masks for a part of the selected dimensions (``A[:, mask]``) are not supported.
    if [size for size in mask_shape if size != 1] != [size for size in target_shape if size != 1]:
        raise context.unsupported(
            f"Boolean mask of shape {tuple(mask_shape)} does not cover the indexed "
            f"region of shape {tuple(target_shape)}",
            node,
            "advanced-indexing",
        )
    return mask_container


def _selected_shape(node: ast.Subscript, expr: MemletExpr, mask_container: str, count: Any, context) -> list[Any]:
    """
    Returns the shape of the elements that a mask selects. The mask replaces as many dimensions as it has by one with the
    number of selected elements. The others have size 1 (``A[mask]`` for the first dimension of a ``(6, 1)`` array).
    """
    (first, _), *_ = index_arrays(expr).items()
    masked = range(first + 1, first + len(context.containers[mask_container].shape))
    layout = _plan_for(expr, node).result_layout()
    return [count if each.kind == CHUNK else 1 for each in layout if each.axis not in masked]


def emit_boolean_gather(
    target_name: str,
    node: ast.Subscript,
    expr: MemletExpr,
    base: DataAccess,
    mask_container: str,
    state: LoweringState,
) -> DataAccess:
    """
    Lowers a read with a boolean mask (``A[mask]``) to a new container with the selected elements.

    A loop copies the selected elements one after the other, as their order must not change. A symbol with their number
    is the size of the new container. The configuration entry ``frontend.boolean_index_strategy`` determines how it is
    created:

    - ``'view'`` (default) counts and copies the elements in one loop. The result is a view of the first elements of a
      buffer with the size of the source.
    - ``'exact'`` counts the elements first, and copies them to an array of the exact size in a second loop.

    :param target_name: The preferred name of the new container.
    :param node: The subscript.
    :param expr: The parsed subscript, whose subset is the region that the mask refers to (for ``A[0, mask]``).
    :param base: The container to read.
    :param mask_container: The container of the mask.
    :param state: The active lowering state.
    :return: An access to the new container.
    """
    slice_bounds.check_slices(expr, node, base.descriptor, state)
    dtype, region = base.descriptor.dtype, expr.subset
    base = DataAccess(base.container, region, base.descriptor)

    if Config.get("frontend", "boolean_index_strategy") == "exact":
        size = _define_size(_emit_selection(base, mask_container, state), mask_container, state)
        shape = _selected_shape(node, expr, mask_container, size, state.context)
        result = state.context.add_container(target_name, data.Array(dtype, shape))
        _emit_selection(base, mask_container, state, _copy_to(result, base, state))
    else:
        buffer = state.context.add_container("__selected", data.Array(dtype, [region.num_elements()]), transient=True)
        count = _emit_selection(base, mask_container, state, _copy_to(buffer, base, state))
        size = _define_size(count, mask_container, state)
        shape = _selected_shape(node, expr, mask_container, size, state.context)
        result = state.context.add_container(target_name, data.ArrayView(dtype, shape), transient=True)
        state.emitter.emit_view(result, buffer, Memlet(data=buffer, subset=subsets.Range([(0, size - 1, 1)])))
    return DataAccess.whole(result, state.context.containers[result])


def _copy_to(target: str, base: DataAccess, state: LoweringState) -> Callable[[subsets.Range, symbolic.symbol], None]:
    """Returns a function for :func:`_emit_selection` that copies the selected elements to a container."""

    shape = state.context.containers[target].shape

    def copy_element(element: subsets.Range, position: symbolic.symbol) -> None:
        index = [(0, 0, 1) if size == 1 else (position, position, 1) for size in shape]
        memlet = Memlet(data=base.container, subset=element, other_subset=subsets.Range(index))
        state.emitter.emit(tn.CopyNode(target=target, memlet=memlet))

    return copy_element


def _emit_selection(
    base: DataAccess,
    mask_container: str,
    state: LoweringState,
    visit: Callable[[subsets.Range, symbolic.symbol], None] | None = None,
) -> str:
    """
    Emits loops over a region that count the elements a mask selects, in C order.

    :param base: The region to select elements from.
    :param mask_container: The container of the mask, with one element for each element of the region.
    :param state: The active lowering state.
    :param visit: A function that emits what happens to each selected element, given its position in the container of the
        region and the number of elements that were selected before it.
    :return: The name of the symbol that contains the number of elements after the loops.
    """
    count = state.context.fresh_name("__count")
    state.emitter.define_symbol(count, "0", dtypes.int64)
    sizes = base.subset.size()
    indices = [None if size == 1 else state.context.fresh_name(f"__s{axis}") for axis, size in enumerate(sizes)]
    selected = _mask_element(mask_container, sizes, indices, state)
    with contextlib.ExitStack() as scopes:
        for index, size in zip(indices, sizes):
            if index is not None:
                state.context.symbols[index] = symbolic.symbol(index, dtypes.int64)
                loop = LoopRegion(
                    "select", f"{index} < {symbolic.symstr(size)}", index, f"{index} = 0", f"{index} = {index} + 1"
                )
                scopes.enter_context(state.emitter.scope(tn.ForScope(loop=loop, children=[])))
        condition = CodeBlock(f"{mask_container}[{selected}]")
        scopes.enter_context(state.emitter.scope(tn.IfScope(condition=condition, children=[])))
        if visit is not None:
            visit(indexed_subset(base, indices), symbolic.symbol(count, dtypes.int64))
        state.emitter.define_symbol(count, f"{count} + 1")
    return count


def _mask_element(
    mask_container: str, sizes: Sequence[Any], indices: Sequence[str | None], state: LoweringState
) -> subsets.Range:
    """
    Returns the element of a mask that belongs to an element of a region. The mask does not contain the dimensions with
    an integer index (``A[0, mask]``), so only the dimensions with more than one element are matched.
    """
    remaining = (symbolic.symbol(index) for index, size in zip(indices, sizes) if size != 1)
    shape = state.context.containers[mask_container].shape
    elements = [0 if size == 1 else next(remaining) for size in shape]
    return subsets.Range([(element, element, 1) for element in elements])


def _define_size(count: str, mask_container: str, state: LoweringState) -> symbolic.symbol:
    """Defines a symbol for the number of elements that a mask selects, which can be used in the shape of containers."""
    name = state.context.fresh_name("__selected_size")
    # The caller of the program cannot allocate containers with this size. The mask is often a temporary, so error
    # messages about the size need the expression of the user.
    description = f'the number of elements "{state.context.describe_expression(mask_container)}" selects'
    state.context.deferred_symbols[name] = description
    state.emitter.define_symbol(name, count, dtypes.int64)
    return state.context.symbols[name]


def _broadcast_index_shape(
    expr: MemletExpr, context, inference, node: ast.expr, index_types: dict[str, data.Data] | None = None
) -> tuple[Any, ...]:
    """Returns the common shape of all index arrays after broadcasting."""
    from dace.frontend.python.replacements.utils import broadcast_together

    result: tuple[Any, ...] | None = None
    for index in index_arrays(expr).values():
        shape = _index_shape(index, context, inference, node, index_types)
        result = tuple(shape) if result is None else broadcast_together(shape, result)[0]
    if result is None:
        raise context.unsupported("Advanced indexing with no index arrays", node, "advanced-indexing")
    return result


def _broadcast_subset(shape: Sequence[Any], parameters: Sequence[str]) -> subsets.Range:
    """
    Returns the element of an index array that one iteration reads. As in NumPy, dimensions are aligned to the right,
    and those of size 1 are repeated.
    """
    ranges = []
    offset = len(parameters) - len(shape)
    for dimension, size in enumerate(shape):
        if size == 1:
            ranges.append((0, 0, 1))
            continue
        parameter = symbolic.symbol(parameters[offset + dimension])
        ranges.append((parameter, parameter, 1))
    return subsets.Range(ranges)


def _index_shape(
    index: Any, context, inference, node: ast.expr, index_types: dict[str, data.Data] | None = None
) -> Sequence[Any]:
    """Returns the shape of an index array, which is a container or a sequence in the subscript."""
    if isinstance(index, str):
        descriptor = _index_descriptor(index, context, index_types)
        if descriptor is not None:
            return descriptor.shape
        static = _static_index_sequence(index, context, inference)
        if static is not None:
            return static.shape
        raise context.unsupported(f'Index array "{index}" is not a known container', node, "advanced-indexing")
    return _literal_index_array(index, inference, node).shape


def _index_dtype(index: Any, context, index_types: dict[str, data.Data] | None = None) -> dtypes.typeclass | None:
    if isinstance(index, str):
        descriptor = _index_descriptor(index, context, index_types)
        return None if descriptor is None else descriptor.dtype
    try:
        values = list(index)
    except TypeError:
        return None
    return dtypes.bool if values and all(isinstance(value, (bool, numpy.bool_)) for value in values) else None


def _index_descriptor(name: str, context, index_types: dict[str, data.Data] | None = None) -> data.Data | None:
    binding = context.resolve(name)
    if binding is not None and binding.kind == "container":
        return context.containers.get(binding.container)
    if name in context.containers:
        return context.containers[name]
    # Index expressions that inference has not stored in a container yet have a temporary name
    return (index_types or {}).get(name)


def _index_container(index: Any, dimension: int, container: str, context, inference, node: ast.expr) -> str:
    """Returns the container of an index array. Sequences in the subscript (``A[[1, 10, 15]]``) become constants."""
    if isinstance(index, str):
        binding = context.resolve(index)
        if binding is not None and binding.kind == "container":
            return binding.container
        if index in context.containers:
            return index
        # Canonicalization assigns sequences in a subscript (``A[:, (1, 2, 3)]``) to a name
        literal = _static_index_sequence(index, context, inference)
        if literal is None:
            raise context.unsupported(f'Index array "{index}" is not a known container', node, "advanced-indexing")
        return _constant_index_container(literal, dimension, container, context)

    literal = _literal_index_array(index, inference, node)
    return _constant_index_container(literal, dimension, container, context)


def _constant_index_container(literal: numpy.ndarray, dimension: int, container: str, context) -> str:
    """Adds a constant container for an index array that is known at compile time."""
    descriptor = data.Array(dtypes.dtype_to_typeclass(literal.dtype.type), list(literal.shape), transient=True)
    return context.add_constant_container(f"__ind{dimension}_{container}", descriptor, literal)


def _static_index_sequence(name: str, context, inference) -> numpy.ndarray | None:
    """Returns the values of a name that refers to a compile-time sequence of integers, or None for other names."""
    binding = context.resolve(name)
    if binding is None or binding.kind != "static":
        return None
    sequence = context.static_values.get(name)
    if sequence is None:
        return None
    try:
        values = inference.sequence_constants(sequence)
    except UnsupportedFeatureError:
        return None
    if not all(isinstance(value, int) and not isinstance(value, bool) for value in values):
        return None
    return numpy.array(values, dtype=dtypes.typeclass(int).type)


def _literal_index_array(index: Any, inference, node: ast.expr) -> numpy.ndarray:
    """Converts a sequence of integers in the subscript to an array."""
    values = []
    for element in index:
        if isinstance(element, Number):
            values.append(element)
            continue
        resolved = inference.constant_int(element) if isinstance(element, ast.AST) else None
        if resolved is None:
            raise inference.context.unsupported(
                "Index sequence element is not a compile-time integer", node, "advanced-indexing"
            )
        values.append(resolved)
    return numpy.array(values, dtype=dtypes.typeclass(int).type)
