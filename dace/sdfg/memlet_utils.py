# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import ast
import copy
import itertools
from collections import defaultdict
from collections.abc import Callable, Generator, Iterable
from collections.abc import Set as AbstractSet
from typing import Any, TypeVar

from dace import Memlet, data, dtypes, subsets, symbolic
from dace.frontend.python import memlet_parser
from dace.sdfg import SDFG, SDFGState, nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.scope import is_devicelevel_gpu


class MemletReplacer(ast.NodeTransformer):
    """
    Iterates over all memlet expressions (name or subscript with matching array in SDFG) in a code block.
    The callable can also return another memlet to replace the current one.
    """

    def __init__(
        self,
        arrays: dict[str, data.Data],
        process: Callable[[Memlet], Memlet | None],
        array_filter: AbstractSet[str] | None = None,
    ) -> None:
        """
        Create a new memlet replacer.

        :param arrays: A mapping from array names to data descriptors.
        :param process: A callable that takes a memlet and returns a memlet or None.
        :param array_filter: An optional subset of array names to process.
        """
        self.process = process
        self.arrays = arrays
        self.array_filter = array_filter or self.arrays.keys()

    def _parse_memlet(self, node: ast.Name | ast.Subscript) -> Memlet:
        """
        Parses a memlet from a subscript or name node.

        :param node: The node to parse.
        :return: The parsed memlet.
        """
        # Get array name
        if isinstance(node, ast.Name):
            data = node.id
        elif isinstance(node, ast.Subscript):
            data = node.value.id
        else:
            raise TypeError("Expected Name or Subscript")

        # Parse memlet subset
        array = self.arrays[data]
        subset, newaxes, _, _ = memlet_parser.parse_memlet_subset(array, node, self.arrays)
        if newaxes:
            raise NotImplementedError("Adding new axes to memlets is not supported")

        return Memlet(data=data, subset=subset)

    def _memlet_to_ast(self, memlet: Memlet) -> ast.Subscript:
        """
        Converts a memlet to a subscript node.

        :param memlet: The memlet to convert.
        :return: The converted node.
        """
        return ast.parse(f"{memlet.data}[{memlet.subset}]").body[0].value

    def _replace(self, node: ast.Name | ast.Subscript) -> ast.Subscript:
        cur_memlet = self._parse_memlet(node)
        new_memlet = self.process(cur_memlet)
        if new_memlet is None:
            return node

        new_node = self._memlet_to_ast(new_memlet)
        return ast.copy_location(new_node, node)

    def visit_Name(self, node: ast.Name):
        if node.id in self.array_filter:
            return self._replace(node)
        return self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript):
        if isinstance(node.value, ast.Name) and node.value.id in self.array_filter:
            return self._replace(node)
        return self.generic_visit(node)


class MemletSet(set[Memlet]):
    """
    Implements a set of memlets that considers subsets that intersect or are covered by its other memlets.
    Set updates and unions also perform unions on the contained memlet subsets.
    """

    def __init__(
        self,
        iterable: Iterable[Memlet] | None = None,
        *,
        facts: symbolic.Facts = symbolic.Facts.none(),
        intersection_is_contained: bool = True,
    ) -> None:
        """
        Initializes a memlet set.

        :param iterable: An optional iterable of memlets to initialize the set with.
        :param facts: The facts that hold where the memlets are accessed, under which subsets are compared.
        :param intersection_is_contained: Whether the check ``m in memlet_set`` should return True if the memlet
                                          only intersects with the contents of the set. If False, only completely
                                          covered subsets would return True.
        """
        self.internal_set: dict[str, set[Memlet]] = {}
        self.facts = facts
        self.intersection_is_contained = intersection_is_contained
        if iterable is not None:
            self.update(iterable)

    def __iter__(self) -> Generator[Memlet, Any, None]:
        for subset in self.internal_set.values():
            yield from subset

    def __len__(self) -> int:
        return len(self.internal_set)

    def update(self, *iterable: Iterable[Memlet]) -> None:
        """
        Updates set of memlets via union of existing ranges.
        """
        if len(iterable) == 0:
            return
        if len(iterable) > 1:
            for i in iterable:
                self.update(i)
            return

        (to_update,) = iterable
        for elem in to_update:
            self.add(elem)

    def add(self, elem: Memlet) -> None:
        """
        Adds a memlet to the set, potentially performing a union of existing ranges.
        """
        if elem.data not in self.internal_set:
            self.internal_set[elem.data] = {elem}
            return

        # Memlet is in set, either perform a union (if possible) or add to internal set
        # TODO(later): Consider other_subset as well
        for existing_memlet in self.internal_set[elem.data]:
            if subsets.intersects(existing_memlet.subset, elem.subset, self.facts) is symbolic.Truth.TRUE:
                if existing_memlet.subset.covers(elem.subset, self.facts):
                    break  # Nothing to do

                # Create a new union memlet
                self.internal_set[elem.data].remove(existing_memlet)
                new_memlet = copy.deepcopy(existing_memlet)
                new_memlet.subset = subsets.union(existing_memlet.subset, elem.subset, self.facts)
                self.internal_set[elem.data].add(new_memlet)
                break
        else:  # all intersections were False or indeterminate (may or does not intersect with existing memlets)
            self.internal_set[elem.data].add(elem)

    def __contains__(self, elem: Memlet) -> bool:
        """
        Returns True iff the memlet or a range superset thereof exists in this set.
        """
        if elem.data not in self.internal_set:
            return False
        for existing_memlet in self.internal_set[elem.data]:
            if existing_memlet.subset.covers(elem.subset, self.facts):
                return True
            # May intersect or indeterminate
            if (
                self.intersection_is_contained
                and subsets.intersects(existing_memlet.subset, elem.subset, self.facts) is not symbolic.Truth.FALSE
            ):
                return True

        return False

    def union(self, *s: Iterable[Memlet]) -> "MemletSet":
        """
        Performs a set-union (with memlet union) over the given sets of memlets.

        :return: New memlet set containing the union of this set and the inputs.
        """
        newset = MemletSet(self, facts=self.facts)
        newset.update(s)
        return newset


T = TypeVar("T")


class MemletDict(dict[Memlet, T]):
    """
    Implements a dictionary with memlet keys that considers subsets that intersect
    or are covered by its other memlets.
    """

    def __init__(self, *, facts: symbolic.Facts = symbolic.Facts.none(), **kwargs) -> None:
        """
        :param facts: The facts that hold where the memlets are accessed, under which subsets are compared.
        """
        self.facts = facts
        self.internal_dict: dict[str, dict[Memlet, T]] = defaultdict(dict)
        self.covers_cache: dict[tuple, bool] = defaultdict()

        if kwargs:
            self.update(kwargs)

    def __len__(self) -> int:
        return len(self.internal_dict)

    def _getkey(self, elem: Memlet) -> Memlet | None:
        """
        Returns the corresponding key (exact, covered, intersecting, or indeterminately intersecting memlet)
        if it exists in the dictionary, or None if it does not.
        """
        if elem.data not in self.internal_dict:
            return None

        for existing_memlet in self.internal_dict[elem.data]:
            key = (existing_memlet.subset, elem.subset)
            is_covered = self.covers_cache.get(key, None)
            if is_covered is None:
                is_covered = existing_memlet.subset.covers(elem.subset, self.facts)
                self.covers_cache[key] = is_covered
            if is_covered:
                return existing_memlet

            if subsets.intersects(existing_memlet.subset, elem.subset, self.facts) is symbolic.Truth.FALSE:
                continue

            # May or will intersect
            return existing_memlet

        return None

    def _setkey(self, key: Memlet, value: T) -> None:
        self.internal_dict[key.data][key] = value

    def clear(self) -> None:
        self.internal_dict.clear()

    def update(self, mapping: dict[Memlet, T]) -> None:
        for key, value in mapping.items():
            actual_key = self._getkey(key)
            if actual_key is None:
                self._setkey(key, value)
            else:
                self._setkey(actual_key, value)

    def __contains__(self, elem: Memlet) -> bool:
        """
        Returns True iff the memlet or a range superset thereof exists in this dictionary.
        """
        return self._getkey(elem) is not None

    def __getitem__(self, key: Memlet) -> T:
        actual_key = self._getkey(key)
        if actual_key is None:
            raise KeyError(key)

        return self.internal_dict[key.data][actual_key]

    def __setitem__(self, key: Memlet, value: T) -> None:
        actual_key = self._getkey(key)
        if actual_key is None:
            self._setkey(key, value)
        else:
            self._setkey(actual_key, value)


def unnamed_subset(named: subsets.Subset, desc: data.Data) -> subsets.Subset:
    """The subset of the side of a copy that its memlet does not name, on a container ``desc``: it starts at zero and
    has the shape of the ``named`` side, or is all of ``desc`` where their dimensions differ."""
    if named.dims() != len(desc.shape):
        return subsets.Range.from_array(desc)
    result = copy.deepcopy(named)
    result.offset(named, True)
    return result


def memlet_to_map(
    edge: MultiConnectorEdge,
    state: SDFGState,
    sdfg: SDFG,
    ignore_strides: bool = True,
) -> tuple[nodes.MapEntry, nodes.MapExit]:
    """Change a Memlet into a Map.

    The function returns a pair consisting of the new Map entry and exit.
    Furthermore, the edge is removed from the state.

    In case the Memlet can not be turned into a Map, the function raises a
    `ValueError`. In order to test if a particular Memlet can be turned
    into a Map the function `can_memlet_be_turned_into_a_map()` be used.

    :param edge: The edge to translate.
    :param state: The state on which we operate.
    :param sdfg: The SDFG on which we operate.
    :param ignore_strides: If `True`, the default, also check for stride compatibility.
    """
    if not can_memlet_be_turned_into_a_map(edge=edge, state=state, sdfg=sdfg, ignore_strides=ignore_strides):
        raise ValueError(f'Tried to turn edge "{edge}" into a Map, but this is not possible.')

    avnode = edge.src
    av = avnode.data
    adesc = avnode.desc(sdfg)

    bvnode = edge.dst
    bv = bvnode.data
    bdesc = bvnode.desc(sdfg)

    src_subset = edge.data.get_src_subset(edge, state)
    if src_subset is None:
        src_subset = subsets.Range.from_array(adesc)
    src_subset_size = src_subset.size()
    red_src_subset_size = tuple(s for s in src_subset_size if s != 1)

    dst_subset = edge.data.get_dst_subset(edge, state)
    if dst_subset is None:
        dst_subset = subsets.Range.from_array(bdesc)
    dst_subset_size = dst_subset.size()
    red_dst_subset_size = tuple(s for s in dst_subset_size if s != 1)

    if len(adesc.shape) >= len(bdesc.shape):
        copy_shape = src_subset_size
        copy_a = True
    else:
        copy_shape = dst_subset_size
        copy_a = False

    if same_size(src_subset_size, dst_subset_size):
        # The two subsets have exactly the same shape, so we can just copying with an offset and a step.
        #  We use another index variables for the tests only.
        maprange = {f"__j{i}": (0, s - 1, 1) for i, s in enumerate(copy_shape)}
        indices = [symbolic.pystr_to_symbolic(f"__j{i}") for i in range(len(copy_shape))]
        a_index = list(src_subset.coord_at(indices))
        b_index = list(dst_subset.coord_at(indices))
    elif red_src_subset_size == red_dst_subset_size and (len(red_dst_subset_size) > 0):
        # If we remove all size 1 dimensions that the two subsets have the same size.
        #  This is essentially the memlet `a[0:10, 2, 0:10] -> 0:10, 10:20`
        #  We use another index variable only for the tests but we would have to
        #  recreate the index anyways.
        maprange = {f"__j{i}": (0, s - 1, 1) for i, s in enumerate(red_src_subset_size)}
        a_index = squeezed_coordinates(src_subset, src_subset_size)
        b_index = squeezed_coordinates(dst_subset, dst_subset_size)
    else:
        # We have to delinearize and linearize
        #  We use another index variable for the tests.
        maprange = {f"__i{i}": (0, s - 1, 1) for i, s in enumerate(copy_shape)}
        indices = [symbolic.pystr_to_symbolic(f"__i{i}") for i in range(len(copy_shape))]
        if copy_a:
            a_index = list(src_subset.coord_at(indices))
            b_index = reshaped_coordinates(dst_subset, dst_subset_size, copy_shape, indices)
        else:
            a_index = reshaped_coordinates(src_subset, src_subset_size, copy_shape, indices)
            b_index = list(dst_subset.coord_at(indices))

    a_subset = subsets.Range([(ind, ind, 1) for ind in a_index])
    b_subset = subsets.Range([(ind, ind, 1) for ind in b_index])

    # Set schedule based on GPU arrays
    schedule = dtypes.ScheduleType.Default
    if adesc.storage == dtypes.StorageType.GPU_Global or bdesc.storage == dtypes.StorageType.GPU_Global:
        # If already inside GPU kernel
        if is_devicelevel_gpu(sdfg, state, avnode):
            schedule = dtypes.ScheduleType.Sequential
        else:
            schedule = dtypes.ScheduleType.GPU_Device

    # Add copy map
    t, me, mx = state.add_mapped_tasklet(
        f"copy_{av}_{bv}",
        maprange,
        dict(__inp=Memlet(data=av, subset=a_subset)),
        "__out = __inp",
        dict(__out=Memlet(data=bv, subset=b_subset, wcr=edge.data.wcr)),
        schedule,
        external_edges=True,
        input_nodes={av: avnode},
        output_nodes={bv: bvnode},
    )

    # Set connector types (due to this transformation appearing in codegen, after connector
    # types have been resolved)
    t.in_connectors["__inp"] = adesc.dtype
    t.out_connectors["__out"] = bdesc.dtype

    # Remove old edge
    state.remove_edge(edge)

    return (me, mx)


def can_memlet_be_turned_into_a_map(
    edge: MultiConnectorEdge,
    state: SDFGState,
    sdfg: SDFG,
    ignore_strides: bool = True,
) -> bool:
    """Check if a Memlet can be turned into a Map.

    If this function returns `True` then `memlet_to_map()` will not
    raise an exception.

    :param edge: The edge to translate.
    :param state: The state on which we operate.
    :param sdfg: The SDFG on which we operate.
    :param ignore_strides: If `True`, the default, also check for stride compatibility.
    """
    a = edge.src
    b = edge.dst

    if not (isinstance(a, nodes.AccessNode) and isinstance(b, nodes.AccessNode)):
        return False
    if not isinstance(a.desc(sdfg), data.Array):
        return False
    if not isinstance(b.desc(sdfg), data.Array):
        return False
    if isinstance(a.desc(sdfg), data.View):
        if sdutil.get_view_node(state, a) == b:
            return False
    if isinstance(b.desc(sdfg), data.View):
        if sdutil.get_view_node(state, b) == a:
            return False
    if (not ignore_strides) and a.desc(sdfg).strides == b.desc(sdfg).strides:
        return False
    return True


def same_size(first: Iterable[symbolic.SymbolicType], second: Iterable[symbolic.SymbolicType]) -> bool:
    """Whether two subset sizes are the same in every dimension: structurally, or their difference simplifies to 0."""
    first, second = tuple(first), tuple(second)
    if first == second:
        return True
    return len(first) == len(second) and all(symbolic.provably_equal(a, b) for a, b in zip(first, second, strict=True))


def squeezed_coordinates(subset: subsets.Range, size: Iterable[symbolic.SymbolicType]) -> list[symbolic.SymbolicType]:
    """Coordinates of ``subset`` where a dimension of size one is fixed at its start and the other dimensions follow the
    map indices ``__j0, __j1, ...`` in order, each as ``begin + index * step``."""
    counter = itertools.count(0)
    coordinates = []
    for (begin, end, step), extent in zip(subset.ndrange(), size, strict=True):
        if extent == 1:
            coordinates.append(symbolic.pystr_to_symbolic(begin))
        else:
            coordinates.append(symbolic.pystr_to_symbolic(f"__j{next(counter)}") * step + begin)
    return coordinates


def reshaped_coordinates(
    subset: subsets.Range,
    size: tuple[symbolic.SymbolicType, ...],
    copy_shape: tuple[symbolic.SymbolicType, ...],
    indices: list[symbolic.SymbolicType],
) -> list[symbolic.SymbolicType]:
    """Coordinates in ``subset`` of the element a copy over ``copy_shape`` reaches at ``indices``.

    The copied elements are matched in row-major order: ``indices`` are linearized over ``copy_shape``, delinearized
    over the subset's own ``size`` and then placed with the subset's begin and step. A subset of the copy's own shape
    is indexed directly.
    """
    if tuple(size) == tuple(copy_shape):
        return list(subset.coord_at(indices))
    linear = sum(indices[i] * data._prod(copy_shape[i + 1 :]) for i in range(len(indices)))
    positions: list[symbolic.SymbolicType] = [0] * len(size)
    block = 1
    for dim in reversed(range(len(size))):
        position = linear if block == 1 else symbolic.py_floor(linear, block)
        positions[dim] = position % size[dim] if dim > 0 else position
        block = block * size[dim]
    return list(subset.coord_at(positions))
