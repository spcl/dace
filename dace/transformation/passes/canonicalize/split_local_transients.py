# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Give each loop, map scope, conditional branch or block in a row that owns a shared transient its own copy.

A transient several loops or map scopes share by name is split per owner when each overwrites it before reading it.
Branches of one conditional, or blocks in a row, that size a transient with their own symbols and each use only their
own allocation get one container each, allocated where their size is assigned: Fortran allocates a local array in
each arm of an ``IF`` with the arm's own size (QE's ``fwfft_orbital_gamma``: ``ALLOCATE(psio(ngk(1), incr))`` in one
arm, ``ALLOCATE(psio(ngk(1), brange))`` in the other), where the frontend gives both one container sized by symbols
each arm assigns and one allocation cannot follow two sizes.
"""

import copy
from collections.abc import Iterable
from typing import Any

from ordered_set import OrderedSet

from dace import SDFG, InterstateEdge, data, dtypes, subsets
from dace import graphlib as nx
from dace.memlet import Memlet
from dace.sdfg import nodes
from dace.sdfg.graph import Edge, MultiConnectorEdge, SubgraphView
from dace.sdfg.sdfg import memoize_facts
from dace.sdfg.state import (
    AbstractControlFlowRegion,
    ConditionalBlock,
    ControlFlowBlock,
    LoopRegion,
    SDFGState,
    is_read,
)
from dace.sdfg.utils import data_in_edges, get_view_node
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.canonicalize.zero_prior import store_nest
from dace.transformation.passes.privatize_transients import read_before_write, surely_written_subsets
from dace.transformation.transformation import explicit_cf_compatible


def rename_in_state(part: SDFGState | SubgraphView, old: str, new: str) -> None:
    """Rename every access of ``old`` in ``part``, a state or a piece of one, to ``new``."""
    for node in part.nodes():
        if isinstance(node, nodes.AccessNode) and node.data == old:
            node.data = new
    for edge in part.edges():
        if edge.data.data == old:
            edge.data.data = new


def rename_with_views(sdfg: SDFG, parts: list[tuple[SDFGState, SDFGState | SubgraphView]], old: str, new: str) -> None:
    """Rename ``old`` to ``new`` in ``parts``, the pieces of states that one owner spans, and give the owner's views of
    it, and views of those, a name of their own where another owner uses the name too: code generation sets a view name
    to one container."""
    for unused_state, part in parts:
        rename_in_state(part, old, new)
    accesses = [(state, node) for state, part in parts for node in part.nodes() if isinstance(node, nodes.AccessNode)]
    views: OrderedSet[str] = OrderedSet()
    for state, node in accesses:
        if isinstance(sdfg.arrays[node.data], data.View):
            viewed = get_view_node(state, node)
            if viewed is not None and viewed.data == new:
                views.add(node.data)
    if not views:
        return
    mine = {id(node) for unused_state, node in accesses}
    shared = {node.data for state in sdfg.states() for node in state.data_nodes() if id(node) not in mine}
    for view in views:
        if view in shared:
            fresh = sdfg.add_datadesc(view, copy.deepcopy(sdfg.arrays[view]), find_new_name=True)
            rename_with_views(sdfg, parts, view, fresh)


def enclosing_branch(block: ControlFlowBlock) -> tuple[ConditionalBlock, int] | None:
    """The innermost conditional around ``block`` and the index of the branch holding it."""
    child, parent = block, block.parent_graph
    # Climb until the region that is a branch of a conditional
    while parent is not None and not isinstance(parent, SDFG):
        if isinstance(parent, ConditionalBlock):
            # Find which branch the child is
            for index, branch in enumerate(region for condition, region in parent.branches):
                if branch is child:
                    return parent, index
        child, parent = parent, parent.parent_graph
    return None


def branch_of(block: ControlFlowBlock, conditional: ConditionalBlock) -> int | None:
    """The index of the branch of ``conditional`` that holds ``block``, at any depth."""
    found = enclosing_branch(block)
    # Climb conditional by conditional until the one asked for
    while found is not None:
        if found[0] is conditional:
            return found[1]
        found = enclosing_branch(found[0])
    return None


def branch_indices(states: list[SDFGState], conditional: ConditionalBlock) -> OrderedSet[int] | None:
    """The branches of ``conditional`` holding ``states``, or ``None`` when one of them lies outside it."""
    indices: OrderedSet[int] = OrderedSet()
    for state in states:
        index = branch_of(state, conditional)
        if index is None:
            return None
        indices.add(index)
    return indices


def overwrites_first(state: SDFGState, sdfg: SDFG, name: str) -> bool:
    """Whether ``state`` writes all of ``name`` before it reads any of it."""
    accesses = [n for n in state.data_nodes() if n.data == name]
    full = subsets.Range.from_array(sdfg.arrays[name])
    for node in accesses:
        if any(e.data.wcr is not None or e.data.dynamic for e in data_in_edges(state, node)):
            continue
        facts = sdfg.facts()
        if not any(c.covers_precise(full, facts) for c in surely_written_subsets(state, node)):
            continue
        # Every other access of the state comes after this write
        if all(other is node or nx.has_path(state._nx, node, other) for other in accesses):
            return True
    return False


def owning_loop(loop: LoopRegion, sdfg: SDFG, name: str) -> bool:
    """Whether every iteration of ``loop`` starts by overwriting all of ``name``: its first block is a state that does,
    or a loop nest that stores every element."""
    first = loop.start_block
    if isinstance(first, LoopRegion):
        return store_nest(first, name) is not None
    return isinstance(first, SDFGState) and overwrites_first(first, sdfg, name)


@explicit_cf_compatible
class SplitLocalTransients(ppl.Pass):
    """Rename a transient per loop, map scope, conditional branch or sequential block that owns it
    (module docstring)."""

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
        # Each split can expose another inside a copy (two allocations in a row in one arm): repeat until none
        while (found := self.split_branches_once(sdfg)) > 0:
            split += found
        return split or None

    def split_branches_once(self, sdfg: SDFG) -> int:
        """Split every branch-local and block-local transient once; :returns: how many containers were split."""
        split = 0
        # Each SDFG owns its transients
        for sd in list(sdfg.all_sdfgs_recursive()):
            users: dict[str, list[SDFGState]] = {}
            # Record the states that use each container
            for state in sd.states():
                # Every access node is a use
                for node in state.data_nodes():
                    users.setdefault(node.data, []).append(state)
            read_on_edges = OrderedSet(name for edge in sd.all_interstate_edges() for name in edge.data.free_symbols)
            # Each candidate splits when its users span two or more branches of one conditional
            for name, states in users.items():
                desc = sd.arrays[name]
                if not self.candidate(desc) or name in read_on_edges:
                    continue
                found = enclosing_branch(states[0])
                arms: OrderedSet[int] | None = None
                # Widen to the conditional whose branches hold every user
                while found is not None:
                    arms = branch_indices(states, found[0])
                    if arms is not None:
                        break
                    found = enclosing_branch(found[0])
                if found is not None and arms is not None and len(arms) >= 2 and self.sized_in(desc, found[0], arms):
                    self.split_branch(
                        sd, name, {f"branch{index}": found[0].branches[index][1] for index in sorted(arms)}
                    )
                    split += 1
                    continue
                blocks = self.sequential_blocks(name, desc, states)
                if blocks:
                    self.split_branch(sd, name, {f"part{index}": block for index, block in enumerate(blocks)})
                    split += 1
        return split

    @staticmethod
    def candidate(desc: data.Data) -> bool:
        """A transient array sized by symbols, allocated by the code that uses it."""
        return (
            isinstance(desc, data.Array)
            and not isinstance(desc, data.View)
            and desc.transient
            and bool(desc.free_symbols)
            and desc.lifetime == dtypes.AllocationLifetime.Scope
        )

    @staticmethod
    def sized_in(desc: data.Data, conditional: ConditionalBlock, arms: OrderedSet[int]) -> bool:
        """Whether a branch assigns a symbol the size of ``desc`` reads: a size fixed before the conditional keeps one
        allocation for all branches."""
        sizes = OrderedSet(str(symbol) for symbol in desc.free_symbols)
        return any(
            sizes & edge.data.assignments.keys()
            for index in arms
            for edge in conditional.branches[index][1].all_interstate_edges()
        )

    @staticmethod
    def sequential_blocks(name: str, desc: data.Data, states: list[SDFGState]) -> list[ControlFlowBlock] | None:
        """The blocks of the innermost region holding every use of ``name``, one per group of uses, when there are two
        or more and each assigns the size before every use it holds and writes the container before every read: no
        value crosses from one block to the next. Else ``None``."""
        region = states[0].parent_graph
        # Climb to the innermost region, not a conditional, that holds every use
        while not isinstance(region, SDFG) and (
            isinstance(region, ConditionalBlock)
            or not all(s is region or loop_analysis.contains(region, s) for s in states)
        ):
            region = region.parent_graph
        blocks: list[ControlFlowBlock] = []
        # Over the uses: the block of the region each lies in
        for state in states:
            block: ControlFlowBlock = state
            while block.parent_graph is not region:
                block = block.parent_graph
            if not any(block is other for other in blocks):
                blocks.append(block)
        if len(blocks) < 2:
            return None
        sizes = OrderedSet(str(symbol) for symbol in desc.free_symbols)
        # Over the blocks: each must assign the size, on an edge into it or inside it, ahead of every use it holds
        for block in blocks:
            inner: Iterable[Edge[InterstateEdge]] = (
                block.all_interstate_edges() if isinstance(block, AbstractControlFlowRegion) else []
            )
            sized = [e.dst for e in inner if sizes & e.data.assignments.keys()]
            if any(sizes & e.data.assignments.keys() for e in region.in_edges(block)):
                sized.append(block)
            uses = [s for s in states if s is block or loop_analysis.contains(block, s)]
            if not sized or not all(
                any(b is s or loop_analysis.contains(b, s) or loop_analysis.precedes(b, s) for b in sized) for s in uses
            ):
                return None
            writes = [s for s in uses if any(surely_written_subsets(s, n) for n in s.data_nodes() if n.data == name)]
            reads = [s for s in uses if any(is_read(s, n) for n in s.data_nodes() if n.data == name)]
            # Over the reads: each needs a write of this block ahead of it, else it reads the previous block's values
            if not all(any(loop_analysis.precedes(w, r) for w in writes) for r in reads):
                return None
        return blocks

    @staticmethod
    def split_branch(sdfg: SDFG, name: str, blocks: dict[str, ControlFlowBlock]) -> None:
        """Rename ``name`` in each of ``blocks`` to a copy of its own, named by the block's key."""
        desc = sdfg.arrays[name]
        # Each block gets its own copy of the descriptor
        for suffix, block in blocks.items():
            new_name = sdfg.add_datadesc(f"{name}_{suffix}", copy.deepcopy(desc), find_new_name=True)
            if isinstance(block, SDFGState):
                rename_with_views(sdfg, [(block, block)], name, new_name)
            elif isinstance(block, AbstractControlFlowRegion):
                rename_with_views(sdfg, [(state, state) for state in block.states()], name, new_name)
            else:
                raise TypeError(f"Cannot rename {name} in {type(block).__name__} block {block.label}")
        sdfg.remove_data(name, validate=False)

    def split(self, sdfg: SDFG) -> int:
        loops = [
            r for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion) and r.sdfg is sdfg
        ]
        mentioned = {str(s) for e in sdfg.all_interstate_edges() for s in e.data.free_symbols}
        for loop in loops:
            mentioned |= {str(s) for s in loop.free_symbols}
        # A rename below moves uses of its own name only, to a fresh one that is not visited
        users: dict[str, OrderedSet[SDFGState]] = {}
        for state in sdfg.states():
            for node in state.data_nodes():
                users.setdefault(node.data, OrderedSet()).add(state)
        split = 0
        for name, desc in list(sdfg.arrays.items()):
            if not desc.transient or name in mentioned:
                continue
            states = users.get(name, ())
            # Two owners that do not nest each store ``name`` in a state of their own
            if len(states) < 2:
                continue
            around: set[LoopRegion] = set()
            for state in states:
                region = state.parent_graph
                while region is not None and region is not sdfg:
                    if isinstance(region, LoopRegion):
                        around.add(region)
                    region = region.parent_graph
            owners = [loop for loop in loops if loop in around and owning_loop(loop, sdfg, name)]
            # The outermost owners: an owner inside another owner is covered by it
            owners = [o for o in owners if not any(p is not o and self.encloses(p, o) for p in owners)]
            homes = {s: next((o for o in owners if self.encloses(o, s)), None) for s in states}
            if len(owners) < 2 or any(home is None for home in homes.values()):
                continue
            used = [o for o in owners if any(home is o for home in homes.values())]
            for loop in used[1:]:
                fresh = sdfg.add_datadesc(name, desc.clone(), find_new_name=True)
                rename_with_views(sdfg, [(s, s) for s, home in homes.items() if home is loop], name, fresh)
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


#: Lifetimes whose buffer outlives one scope by design.
KEEP_LIFETIMES = (dtypes.AllocationLifetime.Persistent, dtypes.AllocationLifetime.Global)


def reads_value(edge: MultiConnectorEdge[Memlet]) -> bool:
    """Whether ``edge`` out of an access node reads its value: an ordering edge does not, nor does one into a nested
    SDFG that writes the container before it reads it."""
    if edge.data.is_empty():
        return False
    return not (
        isinstance(edge.dst, nodes.NestedSDFG)
        and edge.dst_conn in edge.dst.out_connectors
        and read_before_write(edge.dst.sdfg, edge.dst_conn) is None
    )


def written_before_read(state: SDFGState, group: list[nodes.AccessNode]) -> bool:
    """Every read of ``group`` is reachable from and covered by a write of the scope that surely writes it."""
    accumulated = any(not e.data.is_empty() and e.data.wcr is not None for n in group for e in state.in_edges(n))
    if not accumulated and not any(reads_value(e) for n in group for e in state.out_edges(n)):
        return True
    writes = [n for n in group if surely_written_subsets(state, n)]
    if not writes:
        return False
    reached: set[nodes.Node] = set()
    for w in writes:
        if w not in reached:
            reached.update(state.bfs_nodes(w))
    if not all(n in reached for n in group if any(reads_value(e) for e in state.out_edges(n))):
        return False
    # A read of what no write of the scope covers takes its value from another scope
    written = [subset for w in writes for subset in surely_written_subsets(state, w)]
    facts = state.sdfg.facts()
    reads = [e.data.get_src_subset(e, state) for n in group for e in state.out_edges(n) if reads_value(e)]
    reads += [
        e.data.get_dst_subset(e, state)
        for n in group
        for e in state.in_edges(n)
        if not e.data.is_empty() and e.data.wcr is not None
    ]
    return all(r is not None and any(w.covers_precise(r, facts) for w in written) for r in reads)


def split_map_scopes(sdfg: SDFG) -> int:
    """Map scopes: give each top-level map scope its own instance of a transient several scopes share by name, when every scope writes what it reads before reading it."""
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
    named = loop_analysis.control_reads(sdfg)
    count = 0
    for name, scopes in candidates.items():
        if name in named or not all(written_before_read(st, grp) for (st, top), grp in scopes.items()):
            continue
        desc = sdfg.arrays[name]
        for state, top in list(scopes)[1:]:
            fresh = sdfg.add_datadesc(name, copy.deepcopy(desc), find_new_name=True)
            rename_with_views(
                sdfg, [(state, state.scope_subgraph(top, include_entry=True, include_exit=True))], name, fresh
            )
            count += 1
    return count
