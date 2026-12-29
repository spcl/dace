# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Removes the copy of a returned array to its ``__return`` container.

If a program returns a whole transient array (``b = np.zeros(...); ...; return b``), the array takes the name of the
return container instead. ``RedundantArray`` cannot remove this copy later, because the array is used in several states.
"""

import sympy

from dace import data, symbolic
from dace.memlet import Memlet
from dace.sdfg.analysis.schedule_tree import treenodes as tn
from dace.sdfg.analysis.schedule_tree.passes.common import names_read, names_written


def elide_return_copies(root: tn.ScheduleTreeRoot) -> None:
    """
    Renames returned transient arrays to their ``__return`` container and removes the copies, if this is safe.

    :param root: The schedule tree, modified in place.
    """
    returns = [node for node in root.preorder_traversal() if isinstance(node, tn.ReturnNode) and node.values]
    if len(returns) != 1:
        # Several containers are copied to the same return container
        return
    return_node = returns[0]

    elided: set[str] = set()
    for return_name in list(return_node.values):
        candidate = _elidable_source(root, return_name, return_node, elided)
        if candidate is None:
            continue
        copy_node, source = candidate
        root.children.remove(copy_node)
        _rename_container(root, source, return_name)
        elided.add(source)


def _elidable_source(
    root: tn.ScheduleTreeRoot, return_name: str, return_node: tn.ReturnNode, elided: set[str]
) -> tuple[tn.CopyNode, str] | None:
    """
    Finds the copy to a return container and the source container that can take its name, or returns None.

    :param elided: Containers that were already renamed, as in ``return b, b``.
    """
    copies = [
        node for node in root.preorder_traversal() if isinstance(node, tn.CopyNode) and node.target == return_name
    ]
    if len(copies) != 1 or copies[0] not in root.children:
        return None
    copy_node = copies[0]
    source = copy_node.memlet.data
    if source is None or source == return_name or source in elided:
        return None
    if source not in root.containers or return_name not in root.containers:
        return None

    source_descriptor = root.containers[source]
    return_descriptor = root.containers[return_name]
    if not source_descriptor.transient or source in root.arg_names or source in root.constants:
        return None
    if not _interchangeable(source_descriptor, return_descriptor):
        return None
    if not _copies_whole(copy_node.memlet, source_descriptor, return_descriptor):
        return None

    # Every use of the source becomes a use of the return container. None may come after the copy, where a write would
    # change the array that the caller is about to read, and nothing else may already use the return container.
    seen_copy = False
    for node in root.preorder_traversal():
        if node is copy_node:
            seen_copy = True
            continue
        if node is root or node is return_node:
            continue
        names = names_read(node) | names_written(node)
        if return_name in names:
            return None
        if source in names and (seen_copy or source in _names_in_code(node)):
            return None
    return copy_node, source


def _names_in_code(node: tn.ScheduleTreeNode) -> set[str]:
    """The names that a node uses in expressions, which :meth:`ScheduleTreeNode.rename_container` does not replace."""
    names = set().union(*(code.get_free_symbols() for code in node.own_code_blocks))
    for memlet in node.own_input_memlets + node.own_output_memlets:
        names |= memlet.free_symbols - {memlet.data}
    return names


def _interchangeable(source: data.Data, target: data.Data) -> bool:
    """Whether two containers are arrays with the same properties."""
    if type(source) is not data.Array or type(target) is not data.Array:
        # Views and streams do not have memory of their own that the caller could receive
        return False
    return (
        source.dtype == target.dtype
        and list(source.shape) == list(target.shape)
        and list(source.strides) == list(target.strides)
        and source.storage == target.storage
        and source.start_offset == target.start_offset
        and source.alignment == target.alignment
    )


def _copies_whole(memlet: Memlet, source: data.Data, target: data.Data) -> bool:
    """
    Whether a copy covers all elements of both containers. The sizes need a symbolic comparison, because the number of
    elements is a product of the shape, whereas ``total_size`` depends on the strides.
    """
    if memlet.subset is None or not _same_size(memlet.subset.num_elements(), source.total_size):
        return False
    if memlet.other_subset is not None and not _same_size(memlet.other_subset.num_elements(), target.total_size):
        return False
    return True


def _same_size(a, b) -> bool:
    """
    Whether two sizes are always the same. Most differences cancel out when they are expanded, which is much faster than
    the methods that are tried afterwards.
    """
    try:
        difference = sympy.sympify(a) - sympy.sympify(b)
        return sympy.expand(difference) == 0 or symbolic.equal(a, b) is True or sympy.simplify(difference) == 0
    except Exception:
        return False


def _rename_container(root: tn.ScheduleTreeRoot, old: str, new: str) -> None:
    """Renames a container in the whole tree, and keeps the descriptor of the new name, which is not transient."""
    for node in root.preorder_traversal():
        if node is not root:
            node.rename_container(old, new)
    del root.containers[old]
