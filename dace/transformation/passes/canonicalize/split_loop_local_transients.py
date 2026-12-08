# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Give each loop that rewrites a transient at the start of every iteration its own copy of it.

ICON's velocity tendencies sums each level into a scratch row in two level loops::

    for jk: acc = 0; for n: acc += w(n, jk); z[:, jk] = acc
    for jk: acc = 0; for n: acc += v(n, jk); z2[:, jk] = acc

The frontend binds both ``acc`` to one container, so neither loop owns it: ``LoopToMap`` refuses each (every
iteration writes the same elements of ``acc``), though no value crosses an iteration or a loop. When the first
thing every iteration of a loop does to a transient is overwrite all of it (``ArrayFission`` needs every write to,
the ``+=`` here does not), no value of it enters an iteration from before; when every access of the transient lies in
such loops, none leaves one either. Each such loop then gets its own copy, which ``LoopToMap`` privatizes per
iteration.
"""

from typing import Any

from dace import SDFG, subsets
from dace import graphlib as nx
from dace.sdfg.sdfg import memoize_facts
from dace.sdfg.state import LoopRegion, SDFGState
from dace.sdfg.utils import data_in_edges
from dace.transformation import pass_pipeline as ppl
from dace.transformation.transformation import explicit_cf_compatible


def overwrites_first(state: SDFGState, sdfg: SDFG, name: str) -> bool:
    """Whether ``state`` writes all of ``name`` before it reads any of it."""
    accesses = [n for n in state.data_nodes() if n.data == name]
    full = subsets.Range.from_array(sdfg.arrays[name])
    for node in accesses:
        writes = data_in_edges(state, node)
        if any(e.data.wcr is not None or e.data.dynamic for e in writes):
            continue
        facts = sdfg.facts()
        covered = [e.data.get_dst_subset(e, state) for e in writes]
        if not any(c is not None and c.covers_precise(full, facts) for c in covered):
            continue
        # Every other access of the state comes after this write
        if all(other is node or nx.has_path(state._nx, node, other) for other in accesses):
            return True
    return False


def owning_loop(loop: LoopRegion, sdfg: SDFG, name: str) -> bool:
    """Whether every iteration of ``loop`` starts by overwriting all of ``name`` (its first block does)."""
    first = loop.start_block
    return isinstance(first, SDFGState) and overwrites_first(first, sdfg, name)


@explicit_cf_compatible
class SplitLoopLocalTransients(ppl.Pass):
    """Rename a transient in every loop that overwrites it at the start of each iteration (module docstring)."""

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Descriptors | ppl.Modifies.AccessNodes | ppl.Modifies.Memlets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        split = 0
        # Renaming adds same-shaped descriptors, so one facts derivation serves every coverage proof
        with memoize_facts(sdfg):
            for sd in sdfg.all_sdfgs_recursive():
                split += self.split(sd)
        return split or None

    def split(self, sdfg: SDFG) -> int:
        loops = [
            r for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion) and r.sdfg is sdfg
        ]
        mentioned = {str(s) for e in sdfg.all_interstate_edges() for s in e.data.free_symbols}
        for loop in loops:
            mentioned |= {str(s) for s in loop.free_symbols}
        split = 0
        for name, desc in list(sdfg.arrays.items()):
            if not desc.transient or name in mentioned:
                continue
            states = [s for s in sdfg.states() if any(n.data == name for n in s.data_nodes())]
            if not states:
                continue
            owners = [loop for loop in loops if owning_loop(loop, sdfg, name)]
            # The outermost owners: an owner inside another owner is covered by it
            owners = [o for o in owners if not any(p is not o and self.encloses(p, o) for p in owners)]
            homes = {s: next((o for o in owners if self.encloses(o, s)), None) for s in states}
            if len(owners) < 2 or any(home is None for home in homes.values()):
                continue
            used = [o for o in owners if any(home is o for home in homes.values())]
            for loop in used[1:]:
                fresh = sdfg.add_datadesc(name, desc.clone(), find_new_name=True)
                for state in (s for s, home in homes.items() if home is loop):
                    self.rename(state, name, fresh)
                split += 1
        return split

    @staticmethod
    def encloses(loop: LoopRegion, block: Any) -> bool:
        """Whether ``block`` lies in ``loop``, at any depth of this SDFG's regions."""
        parent = block.parent_graph
        while parent is not None and not isinstance(parent, SDFG):
            if parent is loop:
                return True
            parent = parent.parent_graph
        return False

    @staticmethod
    def rename(state: SDFGState, old: str, new: str) -> None:
        """Rename every access of ``old`` in ``state`` to ``new``."""
        for node in state.data_nodes():
            if node.data == old:
                node.data = new
        for edge in state.edges():
            if edge.data.data == old:
                edge.data.data = new
