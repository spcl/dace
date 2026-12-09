# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Give each scope that owns a transient shared by name its own copy of it: each loop that rewrites the transient
at the start of every iteration (below), and each top-level map scope that writes what it reads before reading it
(:func:`split_map_scopes`).

**Loops.** Give each loop that rewrites a transient at the start of every iteration its own copy of it.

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

import copy
from typing import Any

from dace import SDFG, data, dtypes, subsets
from dace import graphlib as nx
from dace.sdfg import nodes
from dace.sdfg.sdfg import memoize_facts
from dace.sdfg.state import ConditionalBlock, LoopRegion, SDFGState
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
class SplitLocalTransients(ppl.Pass):
    """Rename a transient per loop that overwrites it at the start of each iteration, and per map scope that writes it
    before reading it (module docstring)."""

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
                split += self.split(sd) + split_map_scopes(sd)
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


#: Lifetimes whose buffer outlives one scope by design.
KEEP_LIFETIMES = (dtypes.AllocationLifetime.Persistent, dtypes.AllocationLifetime.Global)


def control_flow_names(sdfg: SDFG) -> set[str]:
    """Free symbols of the interstate edges and loop/branch code of ``sdfg`` (not nested SDFGs)."""
    names: set[str] = set()
    for edge in sdfg.all_interstate_edges():
        names |= edge.data.free_symbols
    for region in sdfg.all_control_flow_regions():
        if isinstance(region, LoopRegion):
            for code in (region.loop_condition, region.init_statement, region.update_statement):
                if code is not None:
                    names |= code.get_free_symbols()
        elif isinstance(region, ConditionalBlock):
            for condition, branch in region.branches:
                if condition is not None:
                    names |= condition.get_free_symbols()
    return names


def written_before_read(state: SDFGState, group: list[nodes.AccessNode]) -> bool:
    """Every read access node of ``group`` is the written node itself or reachable from a written one."""
    writes = [n for n in group if any(not e.data.is_empty() for e in state.in_edges(n))]
    if not writes:
        return False
    reached: set[nodes.Node] = set()
    for w in writes:
        if w not in reached:
            reached.update(state.bfs_nodes(w))
    if not all(n in reached for n in group if any(not e.data.is_empty() for e in state.out_edges(n))):
        return False
    # A read of what no write of the scope covers takes its value from another scope.
    written = [e.data.get_dst_subset(e, state) for w in writes for e in state.in_edges(w) if not e.data.is_empty()]
    facts = state.sdfg.facts()
    reads = [e.data.get_src_subset(e, state) for n in group for e in state.out_edges(n) if not e.data.is_empty()]
    return all(r is not None and any(w is not None and w.covers_precise(r, facts) for w in written) for r in reads)


def split_map_scopes(sdfg: SDFG) -> int:
    """Map scopes: give each top-level map scope its own instance of a transient several scopes share by name, when
    every scope writes what it reads before reading it."""
    groups: dict[str, dict[tuple[SDFGState, nodes.MapEntry], list[nodes.AccessNode]]] = {}
    unscoped: set[str] = set()
    for state in sdfg.states():
        sdict = None
        for node in state.data_nodes():
            desc = sdfg.arrays[node.data]
            if not desc.transient or isinstance(desc, data.View) or desc.lifetime in KEEP_LIFETIMES:
                continue
            if node.data in unscoped:
                continue
            sdict = sdict or state.scope_dict()
            top = sdict[node]
            if top is None:
                unscoped.add(node.data)
                continue
            while sdict[top] is not None:
                top = sdict[top]
            if not isinstance(top, nodes.MapEntry):
                unscoped.add(node.data)
                continue
            groups.setdefault(node.data, {}).setdefault((state, top), []).append(node)
    candidates = {n: s for n, s in groups.items() if n not in unscoped and len(s) > 1}
    if not candidates:
        return 0
    named = control_flow_names(sdfg)
    count = 0
    for name, scopes in candidates.items():
        if name in named or not all(written_before_read(st, grp) for (st, top), grp in scopes.items()):
            continue
        desc = sdfg.arrays[name]
        for (state, top), grp in list(scopes.items())[1:]:
            fresh = sdfg.add_datadesc(name, copy.deepcopy(desc), find_new_name=True)
            for node in grp:
                node.data = fresh
            for edge in state.scope_subgraph(top, include_entry=True, include_exit=True).edges():
                if edge.data.data == name:
                    edge.data.data = fresh
            count += 1
    return count
