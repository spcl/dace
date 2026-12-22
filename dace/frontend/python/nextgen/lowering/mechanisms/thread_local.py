# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Makes maps sequential if they access thread-local arrays that are also copied.

Each thread has its own ``CPU_ThreadLocal`` array. Parallel maps with the same range are consistent, as each thread
writes and reads the same part. A copy, however, runs on a single thread, so that this thread must have written the
whole array.

This runs on the complete tree, because the copy may follow the map, and the storage may be defined after the map
(``b = np.ones(N) @ dace.StorageType.CPU_ThreadLocal``).
"""

from dace import data, dtypes
from dace.sdfg.analysis.schedule_tree import treenodes as tn


def serialize_thread_local_scopes(root: tn.ScheduleTreeRoot) -> None:
    """
    Sets the schedule of every map that accesses a copied thread-local array to
    :attr:`~dace.dtypes.ScheduleType.Sequential`.

    :param root: The complete schedule tree, modified in place.
    """
    thread_local = {
        name
        for name, descriptor in root.containers.items()
        if descriptor.storage == dtypes.StorageType.CPU_ThreadLocal and not isinstance(descriptor, data.Scalar)
    }
    if not thread_local:
        return
    copied = set()
    for node in root.preorder_traversal():
        if isinstance(node, tn.CopyNode):
            copied |= {node.target, node.memlet.data} & thread_local
    if not copied:
        return
    for node in root.preorder_traversal():
        if isinstance(node, tn.MapScope) and _touches(node, copied, root):
            node.node.map.schedule = dtypes.ScheduleType.Sequential


def _touches(scope: tn.MapScope, containers: set[str], root: tn.ScheduleTreeRoot) -> bool:
    """Whether a scope reads or writes one of the given containers."""
    for memlet in list(scope.input_memlets(root)) + list(scope.output_memlets(root)):
        if memlet.data in containers:
            return True
    return False
