# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Finds the arrays of a program whose memory callbacks receive, so that a Python function can keep a reference to them.

The program allocates and frees these arrays as all others, but records them in ``dace::SharedArrays``
(``shared_arrays.h``). A view that Python receives refers to a :class:`~dace.dtypes.ArrayHandle`. If the handle still exists
when the program is done with the array, the handle frees the memory later, together with the last view.
"""

from dace import data, dtypes
from dace.sdfg import nodes
from dace.sdfg import utils as sdutils
from dace.sdfg.sdfg import SDFG
from dace.transformation.passes.analysis import FindReferenceSources

#: Storage types with one allocation for all threads. Arrays on the stack are moved to the heap.
_STORAGES = (
    dtypes.StorageType.Default,
    dtypes.StorageType.Register,
    dtypes.StorageType.CPU_Heap,
)


def find_shared_arrays(sdfg: SDFG) -> set[tuple[SDFG, str]]:
    """
    Finds the transient arrays whose memory callbacks receive, directly or through views, references, and nested SDFGs.

    :param sdfg: The top-level SDFG.
    :return: The SDFG and name of each array. This excludes arrays whose memory the caller provides.
    """
    passed: list[tuple[SDFG, str]] = []
    for each in sdfg.all_sdfgs_recursive():
        if not any(isinstance(stype, dtypes.callback) and not stype.deferred for stype in each.symbols.values()):
            continue
        for state in each.states():
            for node in state.nodes():
                if isinstance(node, nodes.Tasklet) and node.calls_callback(each):
                    edges = state.in_edges(node) + state.out_edges(node)
                    passed += [(each, edge.data.data) for edge in edges if edge.data.data in each.arrays]
    if not passed:
        return set()

    viewed: dict[SDFG, dict[str, set[str]]] = {}
    references = FindReferenceSources().apply_pass(sdfg, {}) or {}
    result: set[tuple[SDFG, str]] = set()
    visited: set[tuple[SDFG, str]] = set()
    while passed:
        owner, name = passed.pop()
        if (owner, name) in visited:
            continue
        visited.add((owner, name))
        descriptor = owner.arrays[name]
        if not descriptor.transient:
            if owner.parent_nsdfg_node is not None:
                state, node = owner.parent, owner.parent_nsdfg_node
                edges = [e for e in state.in_edges(node) if e.dst_conn == name]
                edges += [e for e in state.out_edges(node) if e.src_conn == name]
                passed += [(owner.parent_sdfg, e.data.data) for e in edges if e.data.data in owner.parent_sdfg.arrays]
        elif isinstance(descriptor, data.View):
            if owner not in viewed:
                viewed[owner] = _view_sources(owner)
            passed += [(owner, source) for source in viewed[owner].get(name, ())]
        elif isinstance(descriptor, data.Reference):
            for source in references.get(owner.cfg_id, {}).get(name, ()):
                source_name = getattr(source, "data", None)
                if source_name in owner.arrays:
                    passed.append((owner, source_name))
        elif type(descriptor) is data.Array and "." not in name and descriptor.storage in _STORAGES:
            is_opaque = isinstance(descriptor.dtype, dtypes.opaque) and not isinstance(
                descriptor.dtype, dtypes.pyobject
            )
            if not is_opaque and descriptor.lifetime is not dtypes.AllocationLifetime.External:
                result.add((owner, name))
    return result


def _view_sources(sdfg: SDFG) -> dict[str, set[str]]:
    """The containers that each view in an SDFG refers to."""
    result: dict[str, set[str]] = {}
    for state in sdfg.states():
        for node in state.data_nodes():
            if isinstance(sdfg.arrays[node.root_data], data.View):
                viewed = sdutils.get_view_node(state, node)
                if viewed is not None:
                    result.setdefault(node.data, set()).add(viewed.data)
    return result


def prepare_shared_arrays(sdfg: SDFG) -> set[tuple[SDFG, str]]:
    """
    Finds the arrays whose memory callbacks receive, and moves them from the stack to the heap.

    :param sdfg: The top-level SDFG, modified in place.
    :return: The SDFG and name of each array.
    """
    result = find_shared_arrays(sdfg)
    for owner, name in result:
        owner.arrays[name].storage = dtypes.StorageType.CPU_Heap
    return result
