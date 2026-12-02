# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Drop a write to a transient that later writes in its state overwrite whole before anything reads it.

``tmp[:] = a * 3; tmp[1:] = a[1:] + 1; tmp[0] = 7.0; b[:] = tmp`` keeps the first map once state fusion has put the
three statements in one state: its access node of ``tmp`` passes nothing on (only ordering edges leave it), and the
access node after it takes ``tmp[1:N]`` and ``tmp[0]``, which together cover ``tmp[0:N]``.
:class:`~dace.transformation.passes.dead_fill_elimination.DeadFillElimination` drops such a write only when it is a
fill overwritten by one map.

The write into access node ``w`` of transient ``X`` is dead when, in its state:

* ``w`` passes no data on: every edge out of it is an empty ordering edge;
* one access node ``k`` of ``X`` reachable from ``w`` takes writes, none of them WCR, dynamic or from a library node
  (a ``Reduce`` without identity folds onto its output), that together cover every subset written into ``w`` (:func:`~dace.transformation.passes.scalar_fission.subsets_cover`);
* every other access node of ``X`` in the state is upstream of ``w`` or reachable from ``k``.

The dead write moves to a fresh transient nothing reads, which
:class:`~dace.transformation.passes.dead_dataflow_elimination.DeadDataflowElimination` then removes with the dataflow
that only fed it. The ordering edges out of ``w`` stay, so every order they gave still holds.
"""

from typing import Any

from dace import SDFG, data, symbolic
from dace.sdfg import nodes
from dace.sdfg.state import SDFGState
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.passes.canonicalize.fold_scalar_read_copies import reachable
from dace.transformation.passes.scalar_fission import subsets_cover


def overwriter(state: SDFGState, written: nodes.AccessNode) -> nodes.AccessNode | None:
    """The access node whose writes overwrite all ``written`` takes before anything reads it, or ``None``."""
    name = written.data
    if any(not edge.data.is_empty() for edge in state.out_edges(written)):
        return None
    writes = [edge.data.get_dst_subset(edge, state) for edge in state.in_edges(written) if not edge.data.is_empty()]
    if not writes or any(subset is None for subset in writes):
        return None
    after = reachable(state, written)
    before = reachable(state, written, forward=False)
    others = [n for n in state.data_nodes() if n.data == name and n is not written]
    for node in others:
        if node not in after:
            continue
        edges = [edge for edge in state.in_edges(node) if not edge.data.is_empty()]
        if any(edge.data.wcr is not None or edge.data.dynamic for edge in edges):
            continue
        # A library node may read its output with no edge saying so: a Reduce without identity folds onto it
        if any(isinstance(state.memlet_path(edge)[0].src, nodes.LibraryNode) for edge in edges):
            continue
        cover = [edge.data.get_dst_subset(edge, state) for edge in edges]
        if not all(subsets_cover(cover, subset, symbolic.Facts.none()) for subset in writes):
            continue
        later = reachable(state, node)
        if all(other is node or other in before or other in later for other in others):
            return node
    return None


def dead_overwritten_writes(sdfg: SDFG, state: SDFGState) -> int:
    """Move every dead write of ``state`` (module docstring) to a fresh transient; returns how many moved."""
    moved = 0
    for written in list(state.data_nodes()):
        desc = sdfg.arrays[written.data]
        if not desc.transient or isinstance(desc, data.View) or type(desc) is not data.Array:
            continue
        if overwriter(state, written) is None:
            continue
        name = written.data
        dead = sdfg.add_datadesc(f"{name}_overwritten", desc.clone(), find_new_name=True)
        for edge in state.in_edges(written):
            for tree_edge in state.memlet_tree(edge):
                if tree_edge.data.data == name:
                    tree_edge.data.data = dead
        written.data = dead
        moved += 1
    return moved


@transformation.explicit_cf_compatible
class DeadOverwrittenWrites(ppl.Pass):
    """Move each write a later write of its state overwrites whole, unread, to a transient nothing reads."""

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.AccessNodes | ppl.Modifies.Memlets | ppl.Modifies.Descriptors

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & (ppl.Modifies.AccessNodes | ppl.Modifies.Memlets | ppl.Modifies.States))

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        moved = 0
        for nested in sdfg.all_sdfgs_recursive():
            for state in nested.states():
                moved += dead_overwritten_writes(nested, state)
        return moved or None
