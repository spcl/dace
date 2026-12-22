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
import copy
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Number
from typing import Any

import numpy

from dace import data, dtypes, subsets, symbolic
from dace.config import Config
from dace.frontend.python import astutils
from dace.frontend.python.memlet_parser import MemletExpr
from dace.frontend.python.nextgen.common import UnsupportedFeatureError
from dace.frontend.python.nextgen.lowering.access import DataAccess
from dace.frontend.python.nextgen.lowering.mechanisms import overlap
from dace.frontend.python.nextgen.lowering.mechanisms.conflict import WCR_OPERATORS
from dace.frontend.python.nextgen.lowering.registry import LoweringState
from dace.frontend.python.nextgen.semantics.indexing import SOURCE, IndexPlan, build_plan
from dace.memlet import Memlet
from dace.sdfg.analysis.schedule_tree import treenodes as tn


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
    :param output_subset: The matching subset of the result container.
    :param index_memlets: One element-read memlet per index array, in the order
                          their connectors appear in the tasklet code.
    :param index_extents: The extent of the base dimension each index array
                          indexes into, in the same order -- what a negative
                          index entry wraps against (see
                          :func:`index_expressions`).
    """

    container: str
    descriptor: data.Data
    output_shape: list[Any]
    map_ranges: dict[str, tuple[Any, Any, Any]]
    base_subset: subsets.Range
    output_subset: subsets.Range
    index_memlets: tuple[Memlet, ...]
    index_extents: tuple[Any, ...] = ()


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


def analyze(
    node: ast.Subscript, expr: MemletExpr, container: str, descriptor: data.Data, context, inference
) -> AdvancedIndex:
    """
    Computes the map ranges, memlets, and result shape of an access.

    :raises UnsupportedFeatureError: If an index array is a boolean mask, or cannot be resolved to a container.
    """
    if has_boolean_index(expr, context):
        raise context.unsupported(
            "Boolean-mask indexing produces a data-dependent result size and is only supported on assignment targets",
            node,
            "advanced-indexing",
        )

    ndrange = expr.subset.ndrange()
    # One map parameter for each dimension with more than one element. Those of index arrays are replaced below.
    iteration = [
        (symbolic.symbol(f"__i{i}"), symbolic.symbol(f"__i{i}"), 1) if start != end else (0, 0, 1)
        for i, (start, end, _) in enumerate(ndrange)
    ]
    base_subset = subsets.Range(
        [(rb + index * rs, rb + index * rs, 1) for (rb, _, rs), (index, _, _) in zip(ndrange, iteration)]
    )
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
    advanced_ndrange = [(symbolic.symbol(parameter), symbolic.symbol(parameter), 1) for parameter in parameters]

    # The shape and subset of the result must be created from the same plan, so that they agree
    result_shape = plan.result_shape(expr.subset.size(), broadcast)
    output_ndrange = plan.place(iteration, advanced_ndrange, newaxis=(0, 0, 1))

    index_memlets: list[Memlet] = []
    index_extents: list[Any] = []
    sizes = expr.subset.size()
    for dimension, index in index_arrays(expr).items():
        index_container = _index_container(index, dimension, container, context, inference, node)
        index_shape = context.containers[index_container].shape
        index_memlets.append(Memlet(data=index_container, subset=_broadcast_subset(index_shape, parameters), volume=1))
        index_extents.append(sizes[dimension])
        map_ranges.pop(f"__i{dimension}", None)
        base_subset[dimension] = ndrange[dimension]

    return AdvancedIndex(
        container=container,
        descriptor=descriptor,
        output_shape=result_shape,
        map_ranges=map_ranges,
        base_subset=base_subset,
        output_subset=subsets.Range(output_ndrange),
        index_memlets=tuple(index_memlets),
        index_extents=tuple(index_extents),
    )


def index_expressions(access: AdvancedIndex) -> list[str]:
    """
    The tasklet index expression per index connector.

    NumPy wraps a negative index entry (``ind = [-1]`` reads the last element);
    the emitted tasklet indexes the base pointer directly, so without a wrap a
    negative entry reads out of bounds. Whether to pay for the wrap follows the
    same configuration entry scalar indices already use
    (``frontend.runtime_negative_indices``, default off), so the default path
    stays byte-identical.

    An index array's entries are runtime data, so unlike
    ``memlet_parser._wrap_scalar_index`` there is no sign to prove and no
    symbolic form to emit: the wrap goes into the tasklet body, written as a
    conditional expression because ``%`` in tasklet code becomes C++'s
    truncating modulo rather than Python's.
    """
    connectors = [f"__inp{position}" for position in range(len(access.index_memlets))]
    if not Config.get_bool("frontend", "runtime_negative_indices"):
        return connectors
    return [
        f"({connector} + {extent} if {connector} < 0 else {connector})"
        for connector, extent in zip(connectors, access.index_extents)
    ]


def emit_gather(target: DataAccess, access: AdvancedIndex, statement: ast.stmt, state: LoweringState) -> None:
    """Emits a map that reads the elements of an access into a target container."""
    line = getattr(statement, "lineno", 0)
    connectors = [f"__inp{i}" for i in range(len(access.index_memlets))]
    label = f"advanced_index_{line}"
    code = f"__out = __arr[{', '.join(index_expressions(access))}]"

    in_memlets = {"__arr": Memlet(data=access.container, subset=access.base_subset, volume=1)}
    in_memlets.update(zip(connectors, access.index_memlets))

    out_memlet = Memlet(data=target.container, subset=_target_subset(target, access), volume=1)
    state.emitter.emit_mapped_tasklet(label, access.map_ranges, code, in_memlets, {"__out": out_memlet})


def emit_scatter(
    access: AdvancedIndex, value: ast.expr, statement: ast.stmt, state: LoweringState, wcr: str | None = None
) -> None:
    """
    Emits a map that writes a value to the elements of an access (``A[indices] = B``, ``A[1:2, indices, 3:4] = 2``).

    :param wcr: Conflict resolution function, which accumulations (``A[indices] += 1``) need because an index array can
        contain the same element twice.
    """
    from dace.frontend.python.nextgen.lowering.access import substitute_data_operands

    line = getattr(statement, "lineno", 0)
    index_connectors = [f"__inp{i}" for i in range(len(access.index_memlets))]

    code, operands = substitute_data_operands(value, state, connector_prefix="__val")
    in_memlets: dict[str, Memlet] = dict(zip(index_connectors, access.index_memlets))
    written = DataAccess(access.container, access.base_subset, state.context.containers[access.container])
    for connector, operand in operands:
        if overlap.may_overlap(operand, written, state):
            operand = overlap.copy_to_temporary(operand, state)
        in_memlets[connector] = Memlet(data=operand.container, subset=_value_subset(operand, access), volume=1)

    out_memlets = {"__arr": Memlet(data=access.container, subset=access.base_subset, volume=1, wcr=wcr)}
    tasklet_code = f"__arr[{', '.join(index_expressions(access))}] = {code}"

    label = f"advanced_scatter_{line}"
    state.emitter.emit_mapped_tasklet(label, access.map_ranges, tasklet_code, in_memlets, out_memlets)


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

    :raises UnsupportedFeatureError: If the mask is combined with other index arrays or has another shape than the
        target, or if the value is an array.
    """
    mask_container = resolve_single_boolean_mask(node, expr, container, state.context, state.inference)
    target_shape = list(expr.subset.size())

    line = getattr(statement, "lineno", 0)
    parameters = [f"__i{i}" for i in range(len(target_shape))]
    element = subsets.Range(
        [
            (start + symbolic.symbol(parameter) * step, start + symbolic.symbol(parameter) * step, 1)
            for parameter, (start, _, step) in zip(parameters, expr.subset.ranges)
        ]
    )
    mask_subset = subsets.Range(
        [(symbolic.symbol(parameter), symbolic.symbol(parameter), 1) for parameter in parameters]
    )

    code, operands = substitute_masked_operands(value, state)
    in_memlets: dict[str, Memlet] = {
        "__mask": Memlet(data=mask_container, subset=mask_subset, volume=1),
        # Copied, as two memlets cannot share a subset object
        "__in": Memlet(data=container, subset=copy.deepcopy(element), volume=1),
    }
    for connector, operand in operands:
        if not operand.is_scalar_access:
            raise state.context.unsupported(
                "Boolean-mask assignment from an array requires as many values as the mask "
                "selects, which is only known at runtime",
                node,
                "advanced-indexing",
            )
        if overlap.may_overlap(operand, DataAccess(container, expr.subset, descriptor), state):
            operand = overlap.copy_to_temporary(operand, state)
        in_memlets[connector] = Memlet(data=operand.container, subset=operand.subset, volume=1)

    operator = getattr(statement, "augmented_op", None)
    symbol = WCR_OPERATORS.get(type(operator)) if operator is not None else None
    updated = f"__in {symbol} ({code})" if symbol is not None else f"({code})"
    state.emitter.emit_mapped_tasklet(
        f"masked_write_{line}",
        {parameter: (0, size - 1, 1) for parameter, size in zip(parameters, target_shape)},
        f"__out = {updated} if __mask else __in",
        in_memlets,
        {"__out": Memlet(data=container, subset=element, volume=1)},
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


def emit_boolean_gather(
    target_name: str,
    base_container: str,
    base_descriptor: data.Data,
    mask_container: str,
    statement: ast.stmt,
    state: LoweringState,
    base_subset: subsets.Range | None = None,
) -> DataAccess:
    """
    Lowers a read with a boolean mask (``A[mask]``) to a new container with the selected elements.

    A symbol with the number of selected elements is the size of the container. The configuration entry
    ``frontend.boolean_index_strategy`` determines how it is created:

    - ``'view'`` (default) counts and collects the elements in one map. The result is a view of the first elements of a
      buffer with the size of the source.
    - ``'exact'`` counts the elements first, and collects them in an array of the exact size in a second map.

    :param target_name: The preferred name of the new container.
    :param base_container: The container to read.
    :param base_descriptor: The descriptor of the container.
    :param mask_container: The container of the mask.
    :param statement: The statement that contains the read.
    :param state: The active lowering state.
    :param base_subset: The region that the mask refers to (for ``A[0, mask]``), or None for the whole container.
    :return: An access to the new container.
    """
    from dace.config import Config

    dtype = base_descriptor.dtype
    base_region = base_subset if base_subset is not None else subsets.Range.from_array(base_descriptor)
    mask_region = subsets.Range.from_array(state.context.containers[mask_container])
    source_size = data._prod(base_region.size())
    strategy = Config.get("frontend", "boolean_index_strategy")
    line = getattr(statement, "lineno", 0)

    nnz_container = state.context.add_container(f"__nnz_{line}", data.Array(dtypes.uint32, [1]), transient=True)
    _emit_zero_init(nnz_container, state)
    # The mask is often a temporary, so error messages about the size need the expression of the user
    count_description = f'the number of elements "{state.context.describe_expression(mask_container)}" selects'

    base = DataAccess(base_container, base_region, base_descriptor)
    mask = DataAccess(mask_container, mask_region, state.context.containers[mask_container])

    if strategy == "exact":
        _emit_boolean_filter(f"boolean_count_{line}", base, mask, state, count=nnz_container)
        count_symbol = _resolve_symbol_from_scalar(nnz_container, f"nnz{line}", count_description, state)
        result_container = state.context.add_container(target_name, data.Array(dtype, [count_symbol]))
        _emit_boolean_filter(f"boolean_compact_{line}", base, mask, state, selected=(result_container, count_symbol))
    else:
        buf_container = state.context.add_container(f"__buf_{line}", data.Array(dtype, [source_size]), transient=True)
        _emit_boolean_filter(
            f"boolean_filter_{line}", base, mask, state, selected=(buf_container, source_size), count=nnz_container
        )
        count_symbol = _resolve_symbol_from_scalar(nnz_container, f"nnz{line}", count_description, state)
        result_container = state.context.add_container(
            target_name, data.ArrayView(dtype, [count_symbol]), transient=True
        )
        memlet = Memlet(data=buf_container, subset=subsets.Range([(0, count_symbol - 1, 1)]))
        state.emitter.emit_view(result_container, buf_container, memlet)

    descriptor = state.context.containers[result_container]
    return DataAccess.whole(result_container, descriptor)


def _emit_zero_init(container: str, state: LoweringState) -> None:
    """Sets a new accumulator to zero, as the memory of containers is not initialized."""
    target = Memlet(data=container, subset=subsets.Range([(0, 0, 1)]), volume=1)
    state.emitter.emit_tasklet("zero_init", "z = 0", {}, {"z": target})


def _resolve_symbol_from_scalar(
    scalar_container: str, hint: str, description: str, state: LoweringState
) -> symbolic.symbol:
    """
    Defines a new symbol with the value of a scalar container. It can be used in the shapes of containers.

    :param scalar_container: The container with the value.
    :param hint: A part of the symbol name.
    :param description: Describes the value in error messages about containers with this size.
    :param state: The active lowering state.
    :return: The symbol.
    """
    name = state.context.fresh_name(f"__{hint}")
    # The caller of the program cannot allocate containers with this size
    state.context.deferred_symbols[name] = description
    state.emitter.define_symbol(name, f"{scalar_container}[0]", dtypes.int64)
    return state.context.symbols[name]


def _flat_index_subset(region: subsets.Range, parameter: symbolic.symbol) -> subsets.Range:
    """
    Returns the element of a region with the given index in C order, which is the order of the elements in ``A[mask]``
    for any number of dimensions.

    :param region: The region, which can be a part of a container (``A[0, mask]``).
    :param parameter: The index, which must be smaller than the number of elements.
    """
    sizes = list(region.size())
    ranges: list[tuple[Any, Any, int]] = []
    stride = 1
    for position, (size, (start, _, step)) in enumerate(zip(reversed(sizes), reversed(list(region.ranges)))):
        index = parameter if stride == 1 else symbolic.int_floor(parameter, stride)
        if position < len(sizes) - 1:
            index = index % size
        offset = start + index * step
        ranges.append((offset, offset, 1))
        stride = stride * size
    ranges.reverse()
    return subsets.Range(ranges)


def _emit_boolean_filter(
    label: str,
    base: DataAccess,
    mask: DataAccess,
    state: LoweringState,
    selected: tuple[str, Any] | None = None,
    count: str | None = None,
) -> None:
    """
    Emits a map over all elements of a mask, which collects the selected elements, counts them, or both.

    :param label: The name of the map.
    :param base: The region to select elements from.
    :param mask: The mask, which has as many elements as the region.
    :param state: The active lowering state.
    :param selected: The array that receives the selected elements, and its size.
    :param count: The container that receives the number of selected elements, which must contain zero.
    """
    parameter = symbolic.symbol("i")
    element = subsets.Range([(0, 0, 1)])
    size = data._prod(base.subset.size())
    # A connector named "a" or "m" could conflict with a parameter of the program
    in_memlets = {"__m": Memlet(data=mask.container, subset=_flat_index_subset(mask.subset, parameter), volume=1)}
    out_memlets, code = {}, []
    if selected is not None:
        stream_descriptor = data.Stream(base.descriptor.dtype, 1)
        stream = state.context.add_container(f"__stream_{label}", stream_descriptor, transient=True)
        in_memlets["__a"] = Memlet(data=base.container, subset=_flat_index_subset(base.subset, parameter), volume=1)
        out_memlets["__b"] = Memlet(data=stream, subset=element, dynamic=True, volume=0)
        code.append("if __m:\n    __b = __a")
    if count is not None:
        sum_ = "lambda x, y: x + y"
        out_memlets["__osz"] = Memlet(data=count, subset=copy.deepcopy(element), dynamic=True, volume=0, wcr=sum_)
        code.append("__osz = 1 if __m else 0")
    state.emitter.emit_mapped_tasklet(label, {"i": (0, size - 1, 1)}, "\n".join(code), in_memlets, out_memlets)
    if selected is not None:
        target, target_size = selected
        written = subsets.Range([(0, target_size - 1, 1)])
        memlet = Memlet(data=stream, subset=copy.deepcopy(element), other_subset=written)
        state.emitter.emit(tn.CopyNode(target=target, memlet=memlet))


def _value_subset(operand: DataAccess, access: AdvancedIndex) -> subsets.Range:
    """
    Returns the element of an operand that one iteration writes to ``A[indices] = B``. Operands with fewer dimensions
    are repeated as in NumPy.
    """
    parameters = [symbolic.symbol(parameter) for parameter in access.output_subset.free_symbols]
    result = list(access.output_subset.ranges)
    ranges = []
    offset = len(result) - len(operand.subset.ranges)
    for dimension, (start, end, step) in enumerate(operand.subset.ranges):
        if start == end:
            ranges.append((start, end, 1))
            continue
        position = dimension + offset
        if position < 0 or position >= len(result):
            ranges.append((start, end, step))
            continue
        index, _, _ = result[position]
        ranges.append((start + index * step, start + index * step, 1))
    return subsets.Range(ranges)


def _target_subset(target: DataAccess, access: AdvancedIndex) -> subsets.Range:
    """
    Returns the element of the target that one iteration writes. The target can be a part of a container
    (``B[0:3] = A[ind]``).

    The index plans determine which dimensions match, because the subset of the target does not contain new axes.
    """
    result = list(access.output_subset.ranges)
    if target.plan is None:
        # The meaning of the index is unknown, so match the dimensions with more than one element
        ranges, result_index = [], 0
        for start, end, step in target.subset.ranges:
            if start == end:
                ranges.append((start, end, 1))
            elif result_index >= len(result):
                ranges.append((start, end, step))
            else:
                offset = result[result_index][0]
                ranges.append((start + offset * step, start + offset * step, 1))
                result_index += 1
        return subsets.Range(ranges)

    layout = target.plan.result_layout()
    # As in NumPy, a value with fewer dimensions than the target is aligned to the right
    alignment = len(layout) - len(result)
    ranges: list[tuple | None] = [None] * len(target.subset.ranges)
    for position, entry in enumerate(layout):
        if entry.kind != SOURCE:
            continue
        start, end, step = target.subset.ranges[entry.axis]
        source = position - alignment
        if source < 0:
            ranges[entry.axis] = (start, end, step)  # Broadcast across this axis
            continue
        offset = result[source][0]
        index = start + offset * step
        ranges[entry.axis] = (index, index, 1)
    for axis, (start, _, _) in enumerate(target.subset.ranges):
        if ranges[axis] is None:
            ranges[axis] = (start, start, 1)  # Dropped by the target's subscript
    return subsets.Range(ranges)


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
