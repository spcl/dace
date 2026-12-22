# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Elision of the copy that materializes a return value.

``rules.returns`` materializes every returned value into a ``__return``
container with an explicit copy, because by the time the ``return`` statement
is reached the container holding the value has long been written. When the
returned value IS a whole program-local array (``b = np.zeros(...); ...;
return b`` -- the shape of most programs that return an array), that copy is
pure overhead: it allocates a second full-size buffer and fills it on every
call.

The copy cannot be removed downstream. ``RedundantArray`` declines a transient
that has access nodes in more than one state, which is exactly what a returned
array is: allocated in one state and filled in another.

So remove it here, where the whole tree is in hand: rename the source container
to the return container and drop the copy. This is an optimization, and it
declines whenever the rename cannot be shown safe -- the copy then simply
stays.
"""

import sympy

from dace import data, symbolic
from dace.memlet import Memlet
from dace.sdfg.analysis.schedule_tree import treenodes as tn
from dace.sdfg.analysis.schedule_tree.passes.common import names_read, names_written


def elide_return_copies(root: tn.ScheduleTreeRoot) -> None:
    """
    Rename returned program-local arrays to their ``__return`` container,
    dropping the copies that would otherwise materialize them.

    :param root: The lowered tree, modified in place.
    """
    returns = [node for node in root.preorder_traversal() if isinstance(node, tn.ReturnNode) and node.values]
    if len(returns) != 1:
        # With early returns, several containers reach the same ``__return``;
        # renaming one of them would leave the others writing a container that
        # no longer exists.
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
    The copy materializing ``return_name`` and the container it copies from, if
    that container can take the return container's name instead.

    :param root: The lowered tree.
    :param return_name: The ``__return`` container the copy writes.
    :param return_node: The tree's single value-returning node.
    :param elided: Containers already renamed for an earlier return value, so
                   ``return b, b`` does not rename ``b`` twice.
    :return: The (copy node, source container) pair, or None to keep the copy.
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
    if not source_descriptor.transient or source in root.arg_names:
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
    """Whether one container can carry the other's contents under its name."""
    if type(source) is not data.Array or type(target) is not data.Array:
        # A view aliases another container and a stream has its own lifetime:
        # neither is a buffer the caller can simply be handed.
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
    Whether a copy moves all of ``source`` into all of ``target``.

    The two sides are compared symbolically: a subset covering a whole array
    counts its elements as the product of the shape, while ``total_size`` is
    derived from the strides, so for a symbolic shape the two are equal but not
    identical (``C_out*N*(H - K + 1)*(W - K + 1)`` against a sum of stride
    terms). Structural comparison called those different and declined every
    elision on a symbolically shaped array.
    """
    if memlet.subset is None or not _same_size(memlet.subset.num_elements(), source.total_size):
        return False
    if memlet.other_subset is not None and not _same_size(memlet.other_subset.num_elements(), target.total_size):
        return False
    return True


def _same_size(a, b) -> bool:
    """
    Whether two element counts are provably the same. ``symbolic.equal`` answers
    for the easy cases and returns None when its assumption solver cannot decide;
    a product of shape terms against a sum of stride terms lands there, so fall
    back to simplifying the difference. Anything still undecided is a no.
    """
    if symbolic.equal(a, b) is True:
        return True
    try:
        return sympy.simplify(sympy.sympify(a) - sympy.sympify(b)) == 0
    except Exception:
        return False


def _rename_container(root: tn.ScheduleTreeRoot, old: str, new: str) -> None:
    """
    Rename a container throughout the tree, keeping ``new``'s descriptor: it is
    the non-transient one, which is what makes the container a program output.
    """
    for node in root.preorder_traversal():
        if node is not root:
            node.rename_container(old, new)
    del root.containers[old]
