# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Statements that read elements they also write.

NumPy evaluates the right-hand side of an assignment before it changes any element (``a[1:] = a[:-1] * 2``). Copies and
maps do not have this order, so that they must read such elements from a temporary copy.
"""

from dace import data, subsets
from dace.frontend.python.nextgen.lowering.access import DataAccess
from dace.frontend.python.nextgen.lowering.registry import LoweringState
from dace.memlet import Memlet
from dace.sdfg.analysis.schedule_tree import treenodes as tn


def may_overlap(read: DataAccess, write: DataAccess, state: LoweringState) -> bool:
    """
    Whether two accesses may refer to the same elements, directly or through views and references. Unless symbolic ranges
    of the same container are provably disjoint, they are considered to overlap.
    """
    read_source, read_subset = _source(read, state)
    write_source, write_subset = _source(write, state)
    if read_source == write_source:
        return subsets.intersects(read_subset, write_subset) is not False
    return state.context.aliases.may_alias(read_source, write_source)


def read_before_write(read: DataAccess, write: DataAccess, state: LoweringState) -> DataAccess:
    """
    Returns an access for an operand of an elementwise operation, which is not affected by the elements that the
    operation writes. An operation that reads and writes the same element in each iteration (``a[:] = a * 2``) does not
    need a copy.
    """
    is_same_element = (
        not read.indirect
        and _without_slice_view(read, state) == _without_slice_view(write, state)
        and read.reversed_axes == write.reversed_axes
        and list(read.numpy_shape) == list(write.numpy_shape)
    )
    return read if is_same_element or not may_overlap(read, write, state) else copy_to_temporary(read, state)


def stable_container(container: str, write: DataAccess, state: LoweringState) -> str:
    """
    Returns a container with the elements of another one, which does not change while the elements of ``write`` are
    written in an unknown order.
    """
    access = DataAccess.whole(container, state.context.containers[container])
    return copy_to_temporary(access, state).container if may_overlap(access, write, state) else container


def _without_slice_view(access: DataAccess, state: LoweringState) -> tuple[str, subsets.Subset]:
    """
    The container and elements that an access refers to, looking through a view of a slice with the same dimensions. The
    elements of other views can be in another order.
    """
    view = state.emitter.views.get(access.container)
    is_whole = access.subset == subsets.Range.from_array(access.descriptor)
    if view is None or not is_whole or view.data not in state.context.containers:
        return access.container, access.subset
    source = state.context.containers[view.data]
    steps = [step for _, _, step in view.subset.ranges] if isinstance(view.subset, subsets.Range) else []
    is_slice = (
        isinstance(source, data.Array)
        and list(view.subset.size()) == list(access.descriptor.shape)
        and [stride * step for stride, step in zip(source.strides, steps)] == list(access.descriptor.strides)
    )
    return (view.data, view.subset) if is_slice else (access.container, access.subset)


def copy_to_temporary(access: DataAccess, state: LoweringState) -> DataAccess:
    """Copies the elements of an access to a new container, and returns an equivalent access to the copy."""
    descriptor = data.Array(access.descriptor.dtype, access.subset.size(), storage=access.descriptor.storage)
    container = state.context.add_container("__overlap", descriptor, transient=True)
    memlet = Memlet(data=access.container, subset=access.subset, other_subset=subsets.Range.from_array(descriptor))
    state.emitter.emit(tn.CopyNode(target=container, memlet=memlet))
    return DataAccess(
        container,
        subsets.Range.from_array(descriptor),
        descriptor,
        plan=access.plan,
        indirect=access.indirect,
        reversed_axes=access.reversed_axes,
        unmodeled=access.unmodeled,
        unmodeled_new_axes=access.unmodeled_new_axes,
    )


def _source(access: DataAccess, state: LoweringState) -> tuple[str, subsets.Subset]:
    """The container and elements that an access refers to, where views refer to all elements they were created from."""
    container, subset = access.container, access.subset
    while container in state.emitter.views:
        view = state.emitter.views[container]
        container, subset = view.data, view.subset
    return container, subset
