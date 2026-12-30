# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Model of NumPy subscripts.

:class:`IndexPlan` classifies each index of a subscript once (:class:`AxisKind`). Result shapes, subsets and map ranges
are all created from :meth:`IndexPlan.result_layout`, so that they agree. The rules of NumPy are:

- A slice keeps its axis, including those of size 1 (``A[0:1, :]`` has the shape ``(1, 10)``). An integer removes it.
- ``newaxis``/``None`` does not use an axis and inserts one of size 1. ``Ellipsis`` stands for all axes that remain.
- The index arrays are replaced by one chunk of axes with their broadcast shape. The chunk is in the place of the
  arrays, or at the front if a slice, ``Ellipsis`` or ``newaxis`` separates them: ``A[:, ind, 0, jnd]`` has the shape
  ``(8, 3)``, but ``A[:, ind, :, jnd]`` has the shape ``(3, 8, 4)``.
"""

import ast
import enum
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from dace.config import Config
from dace.frontend.python import astutils
from dace.frontend.python.common import DaceUsageError
from dace.frontend.python.nextgen.common import UnsupportedFeatureError


class AxisKind(enum.Enum):
    """How one index slot relates to the source axis it consumes."""

    KEEP = "keep"  #: Slice-formed: the axis survives in the result
    DROP = "drop"  #: Integer-formed: the axis is removed from the result
    ADVANCED = "advanced"  #: Array-valued: the axis folds into the broadcast chunk
    NEWAXIS = "newaxis"  #: ``None``: consumes no source axis, inserts a size-1 axis


#: Result-entry kinds produced by :meth:`IndexPlan.result_layout`.
SOURCE = "source"  #: One surviving source axis, named by :attr:`ResultAxis.axis`
NEWAXIS = "newaxis"  #: An inserted size-1 axis
CHUNK = "chunk"  #: The advanced-index chunk, standing for its full broadcast rank


@dataclass(frozen=True)
class IndexSlot:
    """One element of a subscript, and the source axis it consumes."""

    kind: AxisKind
    axis: int | None  #: Source axis, or None for :attr:`AxisKind.NEWAXIS`


@dataclass(frozen=True)
class ResultAxis:
    """One axis of the NumPy result, in result order."""

    kind: str  #: :data:`SOURCE`, :data:`NEWAXIS`, or :data:`CHUNK`
    axis: int | None = None  #: Source axis, for :data:`SOURCE` entries


def _is_newaxis(element: ast.expr) -> bool:
    return isinstance(element, ast.Constant) and element.value is None


def _is_ellipsis(element: ast.expr) -> bool:
    return isinstance(element, ast.Constant) and element.value is Ellipsis


@dataclass(frozen=True)
class IndexPlan:
    """The meaning of each index of a subscript, created by :func:`build_plan`."""

    slots: list[IndexSlot]
    ndim: int  #: Rank of the base container

    @property
    def advanced_axes(self) -> list[int]:
        """Source axes consumed by an array-valued index, in source order."""
        return [slot.axis for slot in self.slots if slot.kind is AxisKind.ADVANCED]

    @property
    def advanced_group(self) -> list[int]:
        """
        The positions of the slots that NumPy treats as one group of advanced indices.

        If there are index arrays, integers belong to the group, as NumPy broadcasts them with the arrays. In
        ``A[:5, ind, jnd, ..., 1:3, 4]``, the group is therefore separated by slices. Without index arrays, there is no
        group.
        """
        arrays = [position for position, slot in enumerate(self.slots) if slot.kind is AxisKind.ADVANCED]
        if not arrays:
            return []
        integers = [position for position, slot in enumerate(self.slots) if slot.kind is AxisKind.DROP]
        return sorted(arrays + integers)

    @property
    def separated(self) -> bool:
        """
        Whether the group of advanced indices is separated, which moves the chunk to the front of the result.

        Slices, ``Ellipsis`` (which becomes slices) and ``newaxis`` separate the group. Integers are part of it.
        """
        group = self.advanced_group
        if len(group) < 2:
            return False
        return any(
            self.slots[position].kind in (AxisKind.KEEP, AxisKind.NEWAXIS) for position in range(group[0], group[-1])
        )

    def result_layout(self) -> list[ResultAxis]:
        """Returns the axes of the result in order. One :data:`CHUNK` entry stands for all axes of the index arrays."""
        group = self.advanced_group
        separated = self.separated

        entries: list[ResultAxis] = []
        for position, slot in enumerate(self.slots):
            # The first slot of the group may be an integer, so check this before the kind of the slot
            if group and not separated and position == group[0]:
                entries.append(ResultAxis(CHUNK))
            if slot.kind in (AxisKind.ADVANCED, AxisKind.DROP):
                continue
            if slot.kind is AxisKind.NEWAXIS:
                entries.append(ResultAxis(NEWAXIS))
            else:
                entries.append(ResultAxis(SOURCE, slot.axis))
        if separated:
            entries.insert(0, ResultAxis(CHUNK))
        return entries

    def place(self, per_axis: Sequence[Any], chunk: Sequence[Any] = (), newaxis: Any = 1) -> list[Any]:
        """
        Arranges values that exist for each source axis in the order of the result.

        :param per_axis: One value for each source axis.
        :param chunk: The values for the axes of the index arrays, e.g., their broadcast shape.
        :param newaxis: The value for inserted axes.
        """
        result: list[Any] = []
        for entry in self.result_layout():
            if entry.kind == CHUNK:
                result.extend(chunk)
            elif entry.kind == NEWAXIS:
                result.append(newaxis)
            else:
                result.append(per_axis[entry.axis])
        return result

    def result_shape(self, sizes: Sequence[Any], chunk_shape: Sequence[Any] = ()) -> list[Any]:
        """
        Returns the shape of the result.

        :param sizes: The size that the subset selects for each source axis.
        :param chunk_shape: The broadcast shape of the index arrays, if there are any.
        """
        return self.place(sizes, chunk_shape, newaxis=1)


def index_slots(slice_node: ast.expr) -> list[ast.expr]:
    """Returns the elements of a subscript index as a list, which has one element if the index is not a tuple."""
    return list(slice_node.elts) if isinstance(slice_node, ast.Tuple) else [slice_node]


def substitute_slots(node: ast.Subscript, replacements: dict[int, ast.expr]) -> ast.Subscript:
    """
    Replaces the elements of a subscript index at the given positions.

    :param node: The subscript, which does not change.
    :param replacements: The new elements by position.
    """
    if not replacements:
        return node
    rewritten = astutils.copy_tree(node)
    slots = index_slots(rewritten.slice)
    for position, replacement in replacements.items():
        slots[position] = replacement
    if isinstance(rewritten.slice, ast.Tuple):
        rewritten.slice.elts = slots
    else:
        rewritten.slice = slots[0]
    return ast.fix_missing_locations(ast.copy_location(rewritten, node))


def array_index_slots(slice_node: ast.expr, describe: Callable[[ast.expr], Any | None]) -> dict[int, Any]:
    """
    Finds the elements of an index that are expressions with an array as a result, such as ``ind[0]`` or ``ind + 1``.

    The memlet parser only recognizes index arrays that are names, and would treat others as the index of a single
    element. Inference and lowering therefore replace these elements, and must find the same ones.

    :param slice_node: The index of the subscript.
    :param describe: Returns a description of an expression if it is an index array, or None.
    :return: The descriptions by position in the index.
    """
    described: dict[int, Any] = {}
    for position, element in enumerate(index_slots(slice_node)):
        if isinstance(element, (ast.Slice, ast.Name, ast.Constant)):
            continue
        description = describe(element)
        if description is not None:
            described[position] = description
    return described


def slice_error(text: str, bound: Any, size: Any, node: ast.AST) -> DaceUsageError:
    """
    Creates the error for a slice that is always out of range.

    :param text: The source code of the subscript or slice.
    :param bound: The bound that is not in the dimension.
    :param size: The size of the dimension.
    """
    return DaceUsageError(
        None,
        node,
        f'The slice "{text.strip()}" is out of range: the bound {bound} is not in a dimension of size {size}. DaCe does '
        "not shorten slices as Python does.",
    )


def reverse_normalized(
    node: ast.Subscript,
    shape: Sequence[Any],
    constant_of: Callable[[ast.expr | None], int | None],
    is_nonnegative: Callable[[ast.expr, Any], bool | None],
) -> tuple[ast.Subscript, frozenset[int]]:
    """
    Rewrites each slice with a negative step into the forward slice of the same elements, and returns the reversed axes.

    The memlet parser and memlet subsets do not support negative steps, so the direction is stored separately
    (``DataAccess.reversed_axes``). Steps that are unknown at compile time do not change.

    :param node: The subscript.
    :param shape: The shape of the container.
    :param constant_of: Evaluates an index expression to a compile-time integer, or returns None.
    :param is_nonnegative: Finds out the sign of an index into a dimension of the given size, or returns None.
    :return: The new subscript and the source axes that are read in reverse.
    :raises UnsupportedFeatureError: If a slice with a negative step has no elements.
    """
    ndim = len(shape)
    elements = index_slots(node.slice)
    explicit = len([element for element in elements if not _is_newaxis(element) and not _is_ellipsis(element)])

    replacements: dict = {}
    reversed_axes = set()
    axis = 0
    for position, element in enumerate(elements):
        if _is_newaxis(element):
            continue  # Consumes no source axis
        if _is_ellipsis(element):
            axis += ndim - explicit  # Stands for all axes that remain
            continue
        if isinstance(element, ast.Slice) and axis < ndim:
            step = constant_of(element.step) if element.step is not None else None
            if step is not None and step < 0:
                replacements[position] = _forward_slice(element, step, shape[axis], constant_of, is_nonnegative)
                reversed_axes.add(axis)
        axis += 1

    if not replacements:
        return node, frozenset()
    return substitute_slots(node, replacements), frozenset(reversed_axes)


def _forward_slice(
    element: ast.Slice,
    step: int,
    extent: Any,
    constant_of: Callable[[ast.expr | None], int | None],
    is_nonnegative: Callable[[ast.expr, Any], bool | None],
) -> ast.Slice:
    """
    Creates the forward slice that selects the same elements as a slice with a negative step.

    Bounds that are not known at compile time are assumed to be in the container, as those of other slices, unless they
    are always after its end.

    :raises UnsupportedFeatureError: If the slice has no elements.
    :raises DaceUsageError: If the slice is always out of range.
    """
    stride = -step
    lower, upper = (None if bound is None else constant_of(bound) for bound in (element.lower, element.upper))
    is_constant = (element.lower is None or lower is not None) and (element.upper is None or upper is not None)
    # An omitted stop is before the first element, whereas an explicit ``-1`` is the last element: ``a[7:-1:-2]`` is empty
    # for eight elements, ``a[7::-2]`` is not
    try:
        length = int(extent)
    except (TypeError, ValueError):
        length = None
    if is_constant and (length is not None or (element.lower is not None and lower >= 0 and (upper or 0) >= 0)):
        start = length - 1 if lower is None else lower
        stop = -1 if upper is None else upper
        if length is not None:
            for bound in (lower, upper):
                if bound is not None and not -length <= bound <= length:
                    raise slice_error(ast.unparse(element), bound, length, element)
            start = start + length if start < 0 else start - (start == length)
            stop = upper + length if upper is not None and upper < 0 else stop
        if start <= stop:
            raise UnsupportedFeatureError(
                f'The slice "{astutils.unparse(element).strip()}" has no elements', node=element, category="empty-slice"
            )
        first = start - (start - stop - 1) // stride * stride
        bounds = [ast.Constant(value=first), ast.Constant(value=start + 1)]
    else:
        size = f"({ast.unparse(astutils.symbolic_ast(extent))})"

        def is_after_end(bound: ast.expr) -> bool:
            return is_nonnegative(ast.parse(f"({astutils.unparse(bound)}) - {size}", mode="eval").body, extent) is True

        def from_start(bound: ast.expr) -> str:
            nonnegative = is_nonnegative(bound, extent)
            code = f"({astutils.unparse(bound)})"
            if nonnegative is None and Config.get_bool("frontend", "runtime_negative_indices"):
                return f"pyindex({code}, {size})"
            return f"({code} + {size})" if nonnegative is False else code

        if element.lower is None or is_after_end(element.lower):
            start = f"{size} - 1"
            if upper == -1:
                raise UnsupportedFeatureError(
                    f'The slice "{astutils.unparse(element).strip()}" has no elements',
                    node=element,
                    category="empty-slice",
                )
        else:
            start = from_start(element.lower)
        stop = "-1" if element.upper is None else from_start(element.upper)
        first = f"{stop} + 1" if stride == 1 else f"{start} - ({start} - {stop} - 1) // {stride} * {stride}"
        if element.upper is None and stride == 1:
            first = "0"
        end = size if start == f"{size} - 1" else f"{start} + 1"
        bounds = [ast.parse(bound, mode="eval").body for bound in (first, end)]
    return ast.Slice(lower=bounds[0], upper=bounds[1], step=ast.Constant(value=stride))


def whole_container_plan(ndim: int) -> IndexPlan:
    """Creates the plan of an access without a subscript, which keeps every axis, including those of size 1."""
    return IndexPlan(slots=[IndexSlot(AxisKind.KEEP, axis) for axis in range(ndim)], ndim=ndim)


def _is_slice_valued(element: ast.expr) -> bool:
    """Whether an index element is a slice and keeps its axis. Constants can also contain ``slice`` objects."""
    if isinstance(element, ast.Slice):
        return True
    return isinstance(element, ast.Constant) and isinstance(element.value, slice)


def build_plan(slice_node: ast.expr, ndim: int, advanced_axes: frozenset[int] = frozenset()) -> IndexPlan | None:
    """
    Classifies the index of a subscript.

    :param slice_node: The canonical ``ast.Subscript.slice``.
    :param ndim: The number of dimensions of the container.
    :param advanced_axes: The source axes that are indexed by an array (the keys of ``MemletExpr.arrdims``).
    :return: The plan, or None if the index is not valid for ``ndim`` (too many elements or several ``Ellipsis``). The
        caller must not guess a shape in this case.
    """
    raw = index_slots(slice_node)

    # ``newaxis`` does not use a source axis
    consuming = [element for element in raw if not _is_newaxis(element)]
    ellipses = [element for element in consuming if _is_ellipsis(element)]
    if len(ellipses) > 1:
        return None
    explicit = len(consuming) - len(ellipses)
    if explicit > ndim:
        return None
    ellipsis_width = ndim - explicit if ellipses else 0

    slots: list[IndexSlot] = []
    axis = 0

    def consume(is_slice: bool) -> None:
        nonlocal axis
        if axis in advanced_axes:
            kind = AxisKind.ADVANCED
        else:
            kind = AxisKind.KEEP if is_slice else AxisKind.DROP
        slots.append(IndexSlot(kind, axis))
        axis += 1

    for element in raw:
        if _is_newaxis(element):
            slots.append(IndexSlot(AxisKind.NEWAXIS, None))
        elif _is_ellipsis(element):
            for _ in range(ellipsis_width):
                consume(is_slice=True)
        else:
            consume(is_slice=_is_slice_valued(element))

    # Dimensions without an index stay whole
    while axis < ndim:
        consume(is_slice=True)

    return IndexPlan(slots=slots, ndim=ndim)
