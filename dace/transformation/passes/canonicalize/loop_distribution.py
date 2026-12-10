# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Loop distribution: one loop per strongly connected component of the shared dependence analysis.

Distribution is Tarjan SCCs of the body's dependence graph, emitted in topological order
(:func:`~dace.transformation.passes.canonicalize.dependences.components` over
:func:`~dace.transformation.passes.canonicalize.dependences.dependences`), one loop per
component. Statement splitting is the special case with no edges between output statements;
the last-value split is the case where the conditional store is its own SCC once its scalar
is privatized; a producer-consumer chain is SCCs of a chain. The pass runs statement
splitting, the distribution fixpoint (guard motion, trivial-loop elimination, GPU sinking),
and the last-value split last, each enabled by a flag so the pipeline stages keep their
current shape while all calling this one pass.
"""

import copy
import functools
import weakref
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from types import ModuleType
from typing import Any, NamedTuple

import islpy as isl
import networkx as nx
import sympy

from dace import SDFG, Memlet, data, dtypes, properties, subsets, symbolic
from dace import data as dt
from dace.config import Config
from dace.libraries.standard.nodes import scan
from dace.optionals import required
from dace.ordered import OrderedSet
from dace.sdfg import narrowing, nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.analysis import polyhedral_isl
from dace.sdfg.graph import MultiConnectorEdge, SubgraphView
from dace.sdfg.sdfg import InterstateEdge, memlets_in_ast
from dace.sdfg.state import (
    AbstractControlFlowRegion,
    ConditionalBlock,
    ControlFlowBlock,
    ControlFlowRegion,
    LoopRegion,
    SDFGState,
    is_read,
    is_written,
)
from dace.sdfg.utils import data_in_edges, data_out_edges, enclosing_loops
from dace.transformation import helpers, transformation
from dace.transformation import pass_pipeline as ppl
from dace.transformation.interstate import InlineMultistateSDFG, InlineSDFG
from dace.transformation.interstate.trivial_loop_elimination import TrivialLoopElimination
from dace.transformation.passes import loop_fission
from dace.transformation.passes.analysis import exact_dependence, loop_analysis
from dace.transformation.passes.buffer_expansion import (
    BufferExpansion,
    expand_iteration_private,
    iteration_private_buffers,
)
from dace.transformation.passes.canonicalize.dependences import components, dependences
from dace.transformation.passes.canonicalize.sift_statements_into_perfect_nest import sift_imperfect_nests
from dace.transformation.passes.loop_fission import LoopFission, linear_blocks, per_iter_axes
from dace.transformation.passes.move_if_into_loop import MoveIfIntoLoop
from dace.transformation.passes.promote_constant_index_access import PromoteConstantIndexAccess
from dace.transformation.passes.simplify import SimplifyPass
from dace.transformation.passes.unique_loop_iterators import UniqueLoopIterators

#: The axes of a container not every access of which is per-iteration.
UNALIGNED: frozenset[int] = frozenset()


def interstate_reads(block: ControlFlowBlock) -> list[str]:
    """Containers ``block`` reads through an interstate edge or a branch condition."""
    if isinstance(block, SDFGState):
        return []
    arrays = block.sdfg.arrays
    found: dict[str, None] = {}
    for edge in block.all_interstate_edges(recursive=True):
        # Sorted: free symbols are a set, and their hash order would order the reads the grouping visits.
        found.update(dict.fromkeys(sorted(name for name in edge.data.free_symbols if name in arrays)))
    for region in block.all_control_flow_regions(recursive=True):
        if not isinstance(region, ConditionalBlock):
            continue
        for condition, branch in region.branches:
            if condition is None:
                continue
            found.update(dict.fromkeys(sorted(name for name in condition.get_free_symbols() if name in arrays)))
    return list(found)


def rw_subsets(
    block: ControlFlowBlock, loop_var: str | None, expanded: dict[str, Any] | None = None, symbols: bool = True
) -> tuple[dict[str, frozenset[int]], dict[str, frozenset[int]]]:
    """For every container ``block`` writes / reads, the axes ALL of its accesses index at ``loop_var`` itself
    (:func:`~dace.transformation.passes.loop_fission.per_iter_axes`)."""
    writes: dict[str, frozenset[int]] = {}
    reads: dict[str, frozenset[int]] = {}

    def narrow(found: dict[str, frozenset[int]], name: str, subset: Any) -> None:
        slot = None if expanded is None else expanded.get(name)
        axes = per_iter_axes(subset, loop_var, slot)
        found[name] = found[name] & axes if name in found else axes

    states = [block] if isinstance(block, SDFGState) else list(block.states())
    for st in states:
        for n in st.nodes():
            if not isinstance(n, nodes.AccessNode):
                continue
            # Ordering edges (empty memlets) move no data: neither a write nor a read
            stores = data_in_edges(st, n)
            loads = data_out_edges(st, n)
            for e in stores:
                narrow(writes, n.data, e.data.get_dst_subset(e, st))
            for e in loads:
                narrow(reads, n.data, e.data.get_src_subset(e, st))
            if not stores and not loads:
                reads.setdefault(n.data, UNALIGNED)
    # Unaligned: the subset an interstate read uses is not analyzable here, and the forward producer->consumer split is
    # only legal when BOTH sides are provably per-iteration.
    for name in interstate_reads(block):
        reads[name] = UNALIGNED
    # A symbol is never a per-iteration subset: one assigned inside the block (KMP's state ``q``) is written, one
    # the block uses is read, so a block reading a symbol another block assigns stays fused with it.
    if not isinstance(block, SDFGState):
        for edge in block.all_interstate_edges(recursive=True):
            writes.update(dict.fromkeys(edge.data.assignments, UNALIGNED))
    for name in map(str, block.free_symbols) if symbols else ():
        if name not in block.sdfg.arrays:
            reads[name] = UNALIGNED
    return writes, reads


def charge_body_edges(loop: LoopRegion, rw: dict) -> None:
    """Charge each body edge's assignments and the names they read to the block the edge enters."""
    for edge in loop.edges():
        writes, reads = rw[edge.dst]
        writes.update(dict.fromkeys(edge.data.assignments, UNALIGNED))
        reads.update(dict.fromkeys(edge.data.free_symbols, UNALIGNED))


def assignment_coupled(
    loop: LoopRegion, order: list[ControlFlowBlock], assigns: dict[ControlFlowBlock, set[str]]
) -> dict[ControlFlowBlock, ControlFlowBlock]:
    """Union-find parents that already join the blocks a body-edge assignment couples."""
    parent: dict[ControlFlowBlock, ControlFlowBlock] = {b: b for b in order}
    if not any(assigns.values()) and not any(edge.data.assignments for edge in loop.edges()):
        return parent

    def root(x: ControlFlowBlock) -> ControlFlowBlock:
        while parent[x] != x:
            x = parent[x]
        return x

    reads = {b: {str(sym) for sym in b.free_symbols} for b in order}
    for edge in loop.edges():
        if not edge.data.assignments:
            continue
        readers = [b for b in order if set(edge.data.assignments) & reads[b]]
        for block in [edge.src, *readers]:
            parent[root(block)] = root(edge.dst)
    # A symbol a block assigns inside itself (kmp's ``q = fail[q - 1]`` in a branch) is read by the next iteration
    # of every block that reads it: assigner and readers carry it together, so they stay in one loop
    for block in order:
        assigned = assigns[block]
        for other in order:
            if other is not block and assigned & (reads[other] | assigns[other]):
                parent[root(other)] = root(block)
    return parent


def assigned_in(block: ControlFlowBlock) -> set[str]:
    """The symbols the interstate edges inside ``block`` assign."""
    if not isinstance(block, AbstractControlFlowRegion):
        return set()
    return {name for edge in block.all_interstate_edges(recursive=True) for name in edge.data.assignments}


def forward_flow_groups(
    loop: LoopRegion, allow_assignments: bool = False, expanded: dict[str, Any] | None = None
) -> list[list[ControlFlowBlock]] | None:
    """Partition ``loop``'s linear body into ordered groups split only across aligned forward flow.

    :param allow_assignments: Also split a body whose edges assign symbols, each such edge kept with the blocks that
        read them. Only the expansion fallback asks for it: a plain sequential body split there loses the fusion its
        pieces get as one loop (CloudSC's ``iphase`` nest).
    :param expanded: Containers judged as if expanded by one slot dimension (see :func:`rw_subsets`).
    """
    order = linear_blocks(loop, allow_assignments=allow_assignments)
    if order is None or len(order) < 2 or not loop_analysis.fixed_iteration_space(loop):
        return None
    lv = loop.loop_variable
    assigns = {b: assigned_in(b) for b in order}
    # Without an assignment in the body no block can read a symbol another writes
    symbols = any(assigns.values()) or any(edge.data.assignments for edge in loop.edges())
    rw = {b: rw_subsets(b, lv, expanded, symbols) for b in order}
    charge_body_edges(loop, rw)
    parent = assignment_coupled(loop, order, assigns)
    flows: list[tuple[ControlFlowBlock, ControlFlowBlock]] = []

    def find(x: ControlFlowBlock) -> ControlFlowBlock:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, bi in enumerate(order):
        writes_i, reads_i = rw[bi]
        # writes_i/reads_i are already ordered dicts
        touched_i = dict.fromkeys([*writes_i, *reads_i])
        for bj in order[i + 1 :]:
            writes_j, reads_j = rw[bj]
            merge = False
            for x in dict.fromkeys(k for k in touched_i if k in writes_j or k in reads_j):
                if x in writes_j:
                    # A store in the later block conflicts with the earlier one: split only when no conflict has the
                    # later block's instance in an earlier iteration, which ISL decides exactly
                    if exact_dependence.runs_whole_before(loop, bi, bj, x):
                        flows.append((bi, bj))
                        continue
                    merge = True  # backward WAR / WAW / flow-back
                    break
                if x in writes_i and x in reads_j:
                    # forward producer -> consumer: safe only if aligned per-iter
                    # on both the producing write and the consuming read, on one shared axis.
                    if not (writes_i[x] & reads_j[x]):
                        merge = True
                        break
                    flows.append((bi, bj))
            if merge:
                parent[find(bi)] = find(bj)

    groups = flow_ordered_groups(order, find, flows)
    return groups if len(groups) >= 2 else None


def flow_ordered_groups(
    order: list[ControlFlowBlock],
    find: Callable[[ControlFlowBlock], ControlFlowBlock],
    flows: list[tuple[ControlFlowBlock, ControlFlowBlock]],
) -> list[list[ControlFlowBlock]]:
    """The union-find classes of ``order``, each producer's class before its consumers'."""
    pos = {b: i for i, b in enumerate(order)}
    graph = nx.DiGraph()
    graph.add_nodes_from(find(b) for b in order)
    graph.add_edges_from((find(a), find(b)) for a, b in flows if find(a) is not find(b))
    condensed = nx.condensation(graph)
    members: dict[int, list[ControlFlowBlock]] = {c: [] for c in condensed.nodes}
    for b in order:
        members[condensed.graph["mapping"][find(b)]].append(b)
    return [members[c] for c in nx.lexicographical_topological_sort(condensed, key=lambda c: pos[members[c][0]])]


#: Safety bound on fixpoint rounds -- a perfect nest is at most this deep in
#: practice; the loop breaks as soon as a round changes nothing.
MAX_ROUNDS = 8

#: A loop's iterator and its init, condition and update statements as text, and whether a jump targets it.
LoopHeader = tuple[str | None, str | None, str | None, str | None, bool]


def loop_header(loop: LoopRegion) -> LoopHeader:
    """Everything ``TrivialLoopElimination.can_be_applied`` reads off ``loop``."""
    init, condition, update = loop.init_statement, loop.loop_condition, loop.update_statement
    return (
        loop.loop_variable,
        None if init is None else init.as_string,
        None if condition is None else condition.as_string,
        None if update is None else update.as_string,
        # A single trip is spliced only without a ``break`` or ``continue``: two loops of one header differ here
        bool(loop_analysis.loop_jumps(loop)),
    )


def trivial_loop_accepts(xform: TrivialLoopElimination, region: ControlFlowRegion, loop: LoopRegion) -> bool:
    """One ``can_be_applied`` probe, refusing on an exception exactly as the pattern matcher does."""
    try:
        xform.setup_match(region.sdfg, -1, -1, {TrivialLoopElimination.loop: loop}, 0, override=True)
        return bool(xform.can_be_applied(region, 0, region.sdfg, permissive=False))
    except Exception as err:
        if Config.get_bool("optimizer", "match_exception"):
            raise
        print(f"WARNING: TrivialLoopElimination::can_be_applied triggered a {type(err).__name__} exception: {err}")
        return False


def first_trivial_loop(
    sdfg: SDFG, xform: TrivialLoopElimination, verdicts: dict[LoopHeader, bool]
) -> tuple[ControlFlowRegion, LoopRegion] | None:
    """The first loop the pattern matcher would apply ``TrivialLoopElimination`` to, in its order."""
    for region in sdfg.all_control_flow_regions(recursive=True):
        for block in region.nodes():
            if not isinstance(block, LoopRegion):
                continue
            header = loop_header(block)
            verdict = verdicts.get(header)
            if verdict is None:
                verdict = verdicts[header] = trivial_loop_accepts(xform, region, block)
            if verdict:
                return region, block
    return None


def eliminate_trivial_loops(sdfg: SDFG, verdicts: dict[LoopHeader, bool]) -> int:
    """``PatternMatchAndApplyRepeated([TrivialLoopElimination()])``, without re-probing every loop per apply."""
    xform = TrivialLoopElimination()
    applied = 0
    target = first_trivial_loop(sdfg, xform, verdicts)
    while target is not None:
        region, loop = target
        xform.setup_match(region.sdfg, region.cfg_id, -1, {TrivialLoopElimination.loop: loop}, 0, override=True)
        xform.apply(region, region.sdfg)
        applied += 1
        target = first_trivial_loop(sdfg, xform, verdicts)
    return applied


def level_parallel(blocks: list[ControlFlowBlock], loop_var: str | None, arrays: dict[str, Any]) -> bool:
    """Whether ``loop_var`` carries no dependence for ``blocks`` on their own.

    :param blocks: The body blocks to judge together.
    :param loop_var: The enclosing loop's iteration variable.
    :param arrays: The owning SDFG's data descriptors, to tell a transient from a real container.
    """
    writes: dict[str, frozenset[int]] = {}
    reads: dict[str, frozenset[int]] = {}
    for block in blocks:
        block_writes, block_reads = rw_subsets(block, loop_var)
        for name, axes in block_writes.items():
            writes[name] = writes[name] & axes if name in writes else axes
        for name, axes in block_reads.items():
            reads[name] = reads[name] & axes if name in reads else axes
    return all(
        axes & reads.get(name, axes) for name, axes in writes.items() if name in arrays and not arrays[name].transient
    )


def parallel_level_diagnostic(loop: LoopRegion, groups: list[list[ControlFlowBlock]]) -> tuple[int, int]:
    """``(fused, distributed)`` parallel levels at ``loop``'s own level, for the split ``groups``.

    :param loop: The loop being distributed.
    :param groups: The legal group partition of its body blocks.
    """
    loop_var = loop.loop_variable
    arrays = loop.sdfg.arrays
    fused = int(level_parallel([block for group in groups for block in group], loop_var, arrays))
    return fused, sum(int(level_parallel(group, loop_var, arrays)) for group in groups)


def separates_ordered_side_effects(groups: list[list[ControlFlowBlock]]) -> bool:
    """Whether ``groups`` puts ordered side effects (:func:`~loop_analysis.ordered_side_effects`) into two loops: one
    loop would run all of its side effects before the other's, where the iterations interleaved them."""
    holding = [group for group in groups if any(loop_analysis.ordered_side_effects(block) for block in group)]
    return len(holding) > 1


def distribute_loops(
    sdfg: SDFG,
    diagnostics: list[tuple[str, int, int]] | None = None,
    grouping: Callable[[LoopRegion], list[list[ControlFlowBlock]] | None] = forward_flow_groups,
) -> int:
    """Distribute every loop of ``sdfg`` whose body splits into more than one dependence component.

    :param sdfg: The SDFG to transform in place.
    :param diagnostics: When given, one ``(label, fused, distributed)`` parallel-level record is
                        appended per split (:func:`parallel_level_diagnostic`).
    :param grouping: The statement partition of one loop body, ``None`` when it does not split.
    :returns: The number of loops distributed.
    """
    count = 0
    changed = True
    # ``grouping`` reads the loop alone, so a refusal stands until a fission inside the loop changes its body.
    refused: set[LoopRegion] = set()
    while changed:
        changed = False
        for loop in list(sdfg.all_control_flow_regions(recursive=True)):
            if not isinstance(loop, LoopRegion) or loop in refused:
                continue
            groups = grouping(loop)
            if groups is None or separates_ordered_side_effects(groups):
                refused.add(loop)
                continue
            if diagnostics is not None:
                diagnostics.append((loop.label,) + parallel_level_diagnostic(loop, groups))
            refused -= set(enclosing_loops(loop, across_nested=True))
            # ``add_node`` re-homes each per-group ``copy.deepcopy(loop)`` clone, nested SDFGs included.
            LoopFission._fission_blocks(loop, groups)
            count += 1
            changed = True
            break
    return count


def groups_with_expansion(
    loop: LoopRegion, tried: "weakref.WeakSet[LoopRegion]"
) -> list[list[ControlFlowBlock]] | None:
    """:func:`forward_flow_groups`, falling back once per loop to :func:`split_after_expansion`."""
    groups = forward_flow_groups(loop)
    if groups is not None or loop in tried:
        return groups
    tried.add(loop)
    return split_after_expansion(loop)


def dependence_component_groups(loop: LoopRegion) -> list[list[ControlFlowBlock]] | None:
    """Partition ``loop``'s body blocks into its dependence components (shared analysis).

    The grouping counterpart of :func:`forward_flow_groups` for :class:`DistributeLoops`: one
    group per :func:`~dace.transformation.passes.canonicalize.dependences.components` partition
    of :func:`~dace.transformation.passes.canonicalize.dependences.dependences`, in dependence
    order. Refuses (``None``) what the emission cannot carry: a loop without a fixed iteration
    space, or a body that is not a plain chain of at least two blocks.
    """
    if not loop.loop_variable or not loop_analysis.fixed_iteration_space(loop):
        return None
    if linear_blocks(loop) is None:
        return None
    statements, deps = dependences(loop, (loop.loop_variable,))
    groups = components(statements, deps)
    if len(groups) < 2:
        return None
    blocks: list[list[ControlFlowBlock]] = []
    for group in groups:
        group_blocks: list[ControlFlowBlock] = []
        for index in group:
            node = statements[index].node
            if not isinstance(node, ControlFlowBlock):
                return None
            group_blocks.append(node)
        blocks.append(group_blocks)
    return blocks


def dependence_groups_with_expansion(
    loop: LoopRegion, tried: "weakref.WeakSet[LoopRegion]"
) -> list[list[ControlFlowBlock]] | None:
    """:func:`dependence_component_groups`, falling back to the legacy forward-flow grouping and expansion.

    Components first (the shared analysis); when it refuses, the legacy :func:`forward_flow_groups`
    row still applies (it proves outer-loop alignment where components sees an unknown distance across
    differing inner iterators). Expansion runs once per loop at most.
    """
    groups = dependence_component_groups(loop)
    if groups is not None:
        return groups
    groups = forward_flow_groups(loop)
    if groups is not None or loop in tried:
        return groups
    tried.add(loop)
    return split_after_expansion(loop)


def accessed_names(block: ControlFlowBlock) -> tuple[set[str], set[str]]:
    """The containers ``block`` writes and reads, control flow included: the names of :func:`rw_subsets` without
    judging a subset, for the question asked of every loop."""
    writes: set[str] = set()
    reads = set(interstate_reads(block))
    for state in [block] if isinstance(block, SDFGState) else block.states():
        for node in state.data_nodes():
            written = is_written(state, node)
            if written:
                writes.add(node.data)
            if is_read(state, node) or not written:
                reads.add(node.data)
    return writes, reads


def split_after_expansion(loop: LoopRegion) -> list[list[ControlFlowBlock]] | None:
    """The distribution groups of a sequential ``loop`` once the transients its blocks share get one slot each."""
    order = linear_blocks(loop, allow_assignments=True) if loop.loop_variable else None
    if order is None or len(order) < 2:
        return None
    sdfg = loop.sdfg
    seen: dict[str, int] = {}
    accumulated: set[str] = set()
    for block in order:
        writes, reads = accessed_names(block)
        for name in writes | reads:
            seen[name] = seen.get(name, 0) + 1
        accumulated |= writes & reads
    shared = {name for name, count in seen.items() if count > 1}
    # Only an accumulator one block updates and another reads couples the blocks for good (the CSR row sum ``s``);
    # without one, expanding a shared value (a loop-invariant ``alpha[0]`` copy) only splits off a statement and
    # hides the nest from the library lifts (``LoopToSymm``).
    transients = {name for name in shared & accumulated if name in sdfg.arrays and sdfg.arrays[name].transient}
    if not transients or BufferExpansion._loop_mappable(sdfg, loop):
        return None
    found = iteration_private_buffers(sdfg, loop, shared)
    if found is None:
        return None
    buffers, slot = found
    groups = forward_flow_groups(loop, allow_assignments=True, expanded=dict.fromkeys(buffers, slot))
    # The expansion is for a producer with work (CSR's row sum) to run ahead of its consumer.
    if groups is None or not any(holds_iteration(block) for block in groups[0]):
        return None
    # Only a container two groups share needs a slot per iteration.
    groups_of: dict[str, set[int]] = {}
    for index, group in enumerate(groups):
        for block in group:
            writes, reads = rw_subsets(block, loop.loop_variable)
            for name in (*writes, *reads):
                groups_of.setdefault(name, set()).add(index)
    expand_iteration_private(sdfg, loop, [name for name in buffers if len(groups_of.get(name, ())) >= 2])
    return groups


def holds_iteration(block: ControlFlowBlock) -> bool:
    """Whether ``block`` is or holds a loop or a map."""
    if isinstance(block, SDFGState):
        return any(isinstance(node, nodes.MapEntry) for node in block.nodes())
    if not isinstance(block, AbstractControlFlowRegion):
        return False
    if any(isinstance(region, LoopRegion) for region in block.all_control_flow_regions()):
        return True
    return any(isinstance(node, nodes.MapEntry) for state in block.states() for node in state.nodes())


@properties.make_properties
@transformation.explicit_cf_compatible
class DistributeLoops(ppl.Pass):
    """Distribute loops over the shared dependence components, with statement and last-value rows.

    One pass over one analysis: statement splitting, block distribution over
    :func:`~dace.transformation.passes.canonicalize.dependences.components`
    (loop block groups), and the conditional last-value split last. Each row is enabled by a
    flag so the pipeline stages keep their shape while all calling this pass. ``move_if`` runs
    MoveIfIntoLoop as a parameter of the distribution fixpoint; ``target="gpu"`` also sinks
    what distribution cannot separate.
    """

    CATEGORY: str = "Canonicalization"

    target = properties.Property(
        dtype=str,
        default="cpu",
        choices=["cpu", "gpu"],
        desc="Target policy: 'gpu' also sinks outer statements into the inner loop; 'cpu' distributes only.",
    )
    move_if = properties.Property(
        dtype=bool,
        default=True,
        desc="Run MoveIfIntoLoop(payoff=True) alongside distribution.",
    )
    with_expansion = properties.Property(
        dtype=bool,
        default=True,
        desc="Fall back to buffer expansion when components refuse.",
    )
    with_statements = properties.Property(
        dtype=bool,
        default=True,
        desc="Run the statement row (NestedSDFG replication, map/loop statement fission).",
    )
    split_maps = properties.Property(
        dtype=bool,
        default=False,
        desc="Also fission a straight-line multi-output map into one map per output.",
    )
    split_loops = properties.Property(
        dtype=bool,
        default=True,
        desc="Distribute a straight-line multi-output loop into one loop per output.",
    )
    with_distribution = properties.Property(
        dtype=bool,
        default=True,
        desc="Run the block-distribution fixpoint over dependence components.",
    )
    fixpoint = properties.Property(
        dtype=bool,
        default=True,
        desc="Repeat distribution, guard motion and trivial-loop elimination to a fixpoint.",
    )
    with_last_value = properties.Property(
        dtype=bool,
        default=True,
        desc="Run the last-value row last.",
    )

    def __init__(
        self,
        target: str = "cpu",
        move_if: bool = True,
        with_expansion: bool = True,
        with_statements: bool = True,
        split_maps: bool = False,
        split_loops: bool = True,
        with_distribution: bool = True,
        fixpoint: bool = True,
        with_last_value: bool = True,
    ) -> None:
        super().__init__()
        self.target = target
        self.move_if = move_if
        self.with_expansion = with_expansion
        self.with_statements = with_statements
        self.split_maps = split_maps
        self.split_loops = split_loops
        self.with_distribution = with_distribution
        self.fixpoint = fixpoint
        self.with_last_value = with_last_value

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self) -> list[type[ppl.Pass] | ppl.Pass]:
        return []

    def run_statements(self, sdfg: SDFG) -> int:
        """The statement row: replicate blocking NestedSDFGs, fission maps and loops."""
        worker = StatementSplitter(split_maps=self.split_maps, split_loops=self.split_loops)
        return int(bool(worker.apply_pass(sdfg, {})))

    def run_distribution_once(self, sdfg: SDFG) -> bool:
        """One distribution sweep, with the expansion fallback.

        CPU uses the shared components first (falling back to the legacy forward flow where components
        sees an unknown distance across differing inner iterators); GPU keeps the legacy forward flow
        primary so the sift that follows sees the nests it was tuned on.
        """
        if self.target == "gpu":
            if self.with_expansion:
                grouping = functools.partial(groups_with_expansion, tried=weakref.WeakSet())
            else:
                grouping = forward_flow_groups
            return bool(distribute_loops(sdfg, grouping=grouping))
        if self.with_expansion:
            grouping = functools.partial(dependence_groups_with_expansion, tried=weakref.WeakSet())
        else:
            grouping = dependence_component_groups
        return bool(distribute_loops(sdfg, grouping=grouping))

    def run_distribution_fixpoint(self, sdfg: SDFG) -> int:
        """The distribution fixpoint over the shared components: distribution, guard motion, trivial loops."""
        # The one-shot distribution with its expansion fallback, and the guard motion it enables, open the rounds.
        rounds = int(bool(self.run_distribution_once(sdfg)))
        if self.move_if:
            rounds += int(bool(MoveIfIntoLoop(payoff=True).apply_pass(sdfg, {})))
        uniq = UniqueLoopIterators()
        verdicts: dict[LoopHeader, bool] = {}
        if not self.fixpoint:
            return rounds
        for round_index in range(MAX_ROUNDS):
            changed = False
            if self.run_distribution_once(sdfg):
                changed = True
            if self.move_if and MoveIfIntoLoop(payoff=True).apply_pass(sdfg, {}):
                changed = True
            if eliminate_trivial_loops(sdfg, verdicts):
                changed = True
            if self.target == "gpu" and sift_imperfect_nests(sdfg):
                changed = True
            if not changed:
                break
            uniq.apply_pass(sdfg, {})
            rounds += 1
        return rounds

    def run_last_value(self, sdfg: SDFG) -> int:
        """The last-value row, last: split at the conditional store."""
        return int(bool(LastValueSplitter().apply_pass(sdfg, {})))

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        count = 0
        if self.with_statements:
            count += self.run_statements(sdfg)
        if self.with_distribution:
            count += self.run_distribution_fixpoint(sdfg)
        if self.with_last_value:
            count += self.run_last_value(sdfg)
        return count or None


__all__ = [
    "DistributeLoops",
    "LastValueSplitter",
    "StatementSplitter",
    "dependence_component_groups",
    "dependence_groups_with_expansion",
    "distribute_loops",
    "forward_flow_groups",
    "level_parallel",
    "parallel_level_diagnostic",
]


#: An edge of a body state that carries a value.
ValueEdge = MultiConnectorEdge[Memlet]
#: ``(state, access node, edge)`` of one input read in an output's producer cone.
ConeRead = tuple[SDFGState, nodes.AccessNode, ValueEdge]
#: What the statement analysis walks: a nested SDFG's body, or a loop that is split in place.
Body = SDFG | LoopRegion
#: ``name -> [(state, node)]`` for every data node of a body.
StageIndex = dict[str, list[tuple[SDFGState, nodes.AccessNode]]]
#: Per-output cone reads, memoized across the checks of one split.
Cone = dict[str, list[ConeRead]]


def states_touch_view(states: Iterable[SDFGState], arrays: dict[str, dt.Data]) -> bool:
    """Whether any state names a ``View``: it owns no storage, so a clone cut from its binding
    edge is unbound, and the split refuses rather than try to carry the binding."""
    return any(isinstance(arrays[n.data], dt.View) for st in states for n in st.data_nodes() if n.data in arrays)


def neighbours_touch_view(state: SDFGState, node: nodes.Node) -> bool:
    """Whether an AccessNode adjacent to ``node`` is a ``View`` (the split rewires those edges)."""
    arrays = state.sdfg.arrays
    return any(
        isinstance(arrays[n.data], dt.View)
        for e in state.all_edges(node)
        for n in (e.src, e.dst)
        if isinstance(n, nodes.AccessNode) and n.data in arrays
    )


def is_opaque_code(node: nodes.Node, sdfg: SDFG) -> bool:
    """Whether ``node``'s effects are invisible to statement splitting."""
    if not isinstance(node, nodes.CodeNode) or isinstance(node, nodes.NestedSDFG):
        return False
    if isinstance(node, nodes.Tasklet) and node.language != dtypes.Language.Python:
        return True
    return node.has_side_effects(sdfg)


def has_opaque_code(sdfg: SDFG) -> bool:
    """Whether any node anywhere in ``sdfg`` is opaque to splitting (:func:`is_opaque_code`)."""
    return any(is_opaque_code(node, parent.sdfg) for node, parent in sdfg.all_nodes_recursive())


def has_conditional(sdfg: SDFG) -> bool:
    """Whether ``sdfg`` contains a ``ConditionalBlock`` (recursively)."""
    return any(isinstance(cfg, ConditionalBlock) for cfg in sdfg.all_control_flow_regions(recursive=True))


def has_interstate_assignments(sdfg: SDFG) -> bool:
    """Whether ``sdfg`` has any interstate edge carrying an assignment."""
    return any(e.data.assignments for e in sdfg.all_interstate_edges())


def value_edges(edges: Iterable[MultiConnectorEdge[Memlet]]) -> list[ValueEdge]:
    """The edges of ``edges`` that carry a VALUE, dropping the empty-memlet ordering edges."""
    return [e for e in edges if e.data is not None and not e.data.is_empty()]


def producer_edges(state: SDFGState, node: nodes.Node) -> list[ValueEdge]:
    """``node``'s in-edges that carry a VALUE, dropping the empty-memlet ordering edges."""
    return value_edges(state.in_edges(node))


def body_compute_states(loop: LoopRegion) -> list[SDFGState] | None:
    """The loop body's non-empty states, or ``None`` when the body is not a plain chain of them."""
    if any(not isinstance(blk, SDFGState) for blk in loop.nodes()):
        return None
    for e in loop.edges():
        if e.data.assignments or e.data.condition.as_string not in ("1", "True", "(1)"):
            return None
    # Execution order, not insertion order: which state wrote a value before another read it is
    # what :func:`split_order` reads off this list.
    states = [blk for blk in sdutil.dfs_topological_sort(loop, [loop.start_block]) if blk.nodes()]
    return states or None


def body_stage_index(body: Body, index: StageIndex) -> StageIndex:
    """``name -> [(state, node)]`` for every data node in ``body``, in walk order, filled into ``index`` on first use."""
    if not index:
        for st in body.states():
            for n in st.data_nodes():
                index.setdefault(n.data, []).append((st, n))
    return index


def staged_producer_edges(
    body: Body, state: SDFGState, node: nodes.Node, input_names: dict[str, None], stage_index: StageIndex | None = None
) -> list[tuple[SDFGState, ValueEdge]]:
    """``(state, edge)`` for every VALUE producer of ``node``, following one staged transient back into the state that
    wrote it."""
    own = [(state, e) for e in producer_edges(state, node)]
    if own or not isinstance(node, nodes.AccessNode) or node.data in input_names:
        return own
    sites = body_stage_index(body, stage_index if stage_index is not None else {})
    return [(st, e) for st, n in sites.get(node.data, ()) if st is not state for e in producer_edges(st, n)]


#: ``(per-state names, states per name, always-outside, per-loop condition names, loop conditions per
#: name, candidate positions, candidates no state or loop condition names)``.
LocalTransientIndex = tuple[
    dict[int, dict[str, None]],
    Counter[str],
    dict[str, None],
    dict[int, dict[str, None]],
    Counter[str],
    dict[str, int],
    list[str],
]


def local_transient_index(sdfg: SDFG) -> LocalTransientIndex:
    """One walk of ``sdfg`` answering :func:`loop_local_transients` for every loop it contains."""
    state_names: dict[int, dict[str, None]] = {}
    in_states: Counter[str] = Counter()
    for state in sdfg.states():
        names = dict.fromkeys(n.data for n in state.data_nodes())
        state_names[id(state)] = names
        in_states.update(names.keys())
    always: dict[str, None] = {}
    for e in sdfg.all_interstate_edges():
        always.update(dict.fromkeys(s for s in e.data.free_symbols if s in sdfg.arrays))
    cond_names: dict[int, dict[str, None]] = {}
    in_conditions: Counter[str] = Counter()
    for cfr in sdfg.all_control_flow_regions(recursive=True):
        if isinstance(cfr, ConditionalBlock):
            for cond, branch in cfr.branches:
                if cond is not None:
                    always.update(dict.fromkeys(s for s in cond.get_free_symbols() if s in sdfg.arrays))
        elif isinstance(cfr, LoopRegion):
            names = dict.fromkeys(s for s in cfr.loop_condition.get_free_symbols() if s in sdfg.arrays)
            cond_names[id(cfr)] = names
            in_conditions.update(names.keys())
    # Only these names can be local to any loop; the position keeps the answer in ``sdfg.arrays`` order.
    position = {nm: i for i, (nm, desc) in enumerate(sdfg.arrays.items()) if desc.transient and nm not in always}
    unnamed = [nm for nm in position if in_states[nm] == 0 and in_conditions[nm] == 0]
    return state_names, in_states, always, cond_names, in_conditions, position, unnamed


def loop_local_transients(loop: LoopRegion, sdfg: SDFG, index: LocalTransientIndex | None = None) -> dict[str, None]:
    """``sdfg``'s transients that nothing outside ``loop`` observes -- the loop's own temporaries."""
    state_names, in_states, always_ignored, cond_names, in_conditions, position, unnamed = (
        index or local_transient_index(sdfg)
    )
    inner: Counter[str] = Counter()
    for state in loop.states():
        names = state_names.get(id(state))
        if names is not None:
            inner.update(names.keys())
    own_cond = cond_names.get(id(loop), {})
    # A name every state outside the loop leaves alone is one the loop's states all hold, or one no state holds.
    local = [
        nm
        for nm, count in inner.items()
        if nm in position and in_states[nm] == count and in_conditions[nm] == (1 if nm in own_cond else 0)
    ]
    local.extend(unnamed)
    local.extend(nm for nm in own_cond if nm in position and in_states[nm] == 0 and in_conditions[nm] == 1)
    return dict.fromkeys(sorted(local, key=position.__getitem__))


@dataclass(slots=True)
class LoopSplitIndex:
    """The whole-SDFG indices the loop split reads, each built on first use for an unmutated ``sdfg``."""

    sdfg: SDFG
    use: tuple[dict[str, set[int]], set[str]] | None = None
    local: LocalTransientIndex | None = None
    rebinding: dict[str, list[LoopRegion]] | None = None

    def use_sites(self) -> tuple[dict[str, set[int]], set[str]]:
        if self.use is None:
            self.use = loop_analysis.symbol_use_sites(self.sdfg)
        return self.use

    def rebinding_loops(self) -> dict[str, list[LoopRegion]]:
        if self.rebinding is None:
            self.rebinding = loop_analysis.rebinding_loops(self.sdfg)
        return self.rebinding

    def local_transients(self, loop: LoopRegion) -> dict[str, None]:
        if self.local is None:
            self.local = local_transient_index(self.sdfg)
        return loop_local_transients(loop, self.sdfg, self.local)

    def clear(self) -> None:
        # Both key on id(), which CPython recycles once a split destroys the blocks.
        self.use = None
        self.local = None
        self.rebinding = None


def output_dependency(sdfg: SDFG, out_name: str, input_names: dict[str, None]) -> dict[str, None]:
    """Inner array names that feed ``out_name``, excluding pure shared inputs."""
    deps: dict[str, None] = {}
    stage_index: dict = {}
    for state in sdfg.states():
        writers = [n for n in state.nodes() if isinstance(n, nodes.AccessNode) and n.data == out_name]
        seen: dict = {}
        stack = [(state, w) for w in writers]
        while stack:
            st, node = stack.pop()
            if (st, node) in seen:
                continue
            seen[(st, node)] = None
            if isinstance(node, nodes.AccessNode):
                if node.data in input_names:
                    continue
                deps[node.data] = None
            stack.extend((s2, e.src) for s2, e in staged_producer_edges(sdfg, st, node, input_names, stage_index))
    return deps


def output_input_reads(sdfg: SDFG, out_name: str, input_names: dict[str, None]) -> dict[str, None]:
    """Input-connector arrays whose values feed ``out_name``'s computation."""
    reads: dict[str, None] = {}
    stage_index: dict = {}
    for state in sdfg.states():
        writers = [n for n in state.nodes() if isinstance(n, nodes.AccessNode) and n.data == out_name]
        seen: dict = dict.fromkeys((state, w) for w in writers)
        stack = [
            (s2, e.src) for w in writers for s2, e in staged_producer_edges(sdfg, state, w, input_names, stage_index)
        ]
        while stack:
            st, node = stack.pop()
            if (st, node) in seen:
                continue
            seen[(st, node)] = None
            if isinstance(node, nodes.AccessNode) and node.data in input_names:
                reads[node.data] = None
                continue
            stack.extend((s2, e.src) for s2, e in staged_producer_edges(sdfg, st, node, input_names, stage_index))
    return reads


def rmw_confined(body: Body, in_names: dict[str, None], rmw: list[str], groups: list[dict[str, None]]) -> bool:
    """Whether every read-modify-write array is read ONLY by the group that writes it."""
    # A branch guard / index-symbol assignment is duplicated into EVERY clone and re-evaluated there against
    # already-updated data, and it is not dataflow, so the walk below cannot see which array it reads.
    if has_conditional(body) or has_interstate_assignments(body):
        return False
    # ``output_input_reads`` walks a single state at a time, so a producer chain that crosses states is invisible to it
    if body.num_states() != 1:
        return False
    for grp in groups:
        reads: dict[str, None] = {}
        for oc in grp:
            reads.update(output_input_reads(body, oc, in_names))
        if any(r in reads for r in rmw if r not in grp):
            return False
    return True


def rmw_stays_in_writer_group(node: nodes.NestedSDFG, rmw: list[str], groups: list[dict[str, None]]) -> bool:
    """:func:`rmw_confined` for a NestedSDFG body, whose inputs are its input connectors."""
    return rmw_confined(node.sdfg, dict.fromkeys(node.in_connectors), rmw, groups)


def edge_subset(edge: ValueEdge, name: str) -> subsets.Subset | None:
    """The subset ``edge`` touches of array ``name``, whichever end of the memlet carries it."""
    if edge.data is None or edge.data.is_empty():
        return None
    return edge.data.subset if edge.data.data == name else edge.data.other_subset


def subset_point(subset: subsets.Subset | None) -> list[symbolic.SymbolicType] | None:
    """The single element ``subset`` addresses, one expression per dimension, else ``None``."""
    if subset is None:
        return None
    point = []
    for rb, re, step in subset.ndrange():
        rb = rb.expr if isinstance(rb, symbolic.SymExpr) else rb
        re = re.expr if isinstance(re, symbolic.SymExpr) else re
        if symbolic.simplify(re - rb) != 0:
            return None
        point.append(rb)
    return point


def access_offset(read_subset: subsets.Subset | None, write_subset: subsets.Subset | None) -> int | None:
    """Sign of ``read - write`` as a constant iteration offset, or ``None`` when undecidable."""
    read, write = subset_point(read_subset), subset_point(write_subset)
    if read is None or write is None or len(read) != len(write):
        return None
    for r, w in zip(read, write):
        try:
            # Same-named symbols from two memlets can be different INSTANCES (the dtype is not part
            # of symbol identity), and then ``i + 1 - i`` stays an unevaluated Add instead of 1 --
            # the offset reads as unknown and every split is refused. Equalize before subtracting.
            r, w = symbolic.equalize_symbols(r, w)
            diff = symbolic.simplify(r - w)
        except (TypeError, ValueError, AttributeError):
            return None
        if not isinstance(diff, sympy.Integer):
            return None
        if diff != 0:
            return 1 if diff > 0 else -1
    return 0


def iteration_direction(
    read_subset: subsets.Subset | None, write_subset: subsets.Subset | None, loop: LoopRegion
) -> int | None:
    """``+1`` when the store at ``write_subset`` that hits the element read at ``read_subset`` runs in a LATER
    iteration than the read, ``-1`` when it ran in an EARLIER one, ``None`` when undecidable."""
    stride = loop_analysis.get_loop_stride(loop)
    read, write = subset_point(read_subset), subset_point(write_subset)
    if stride is None or read is None or write is None or len(read) != len(write):
        return None
    stride = symbolic.simplify(stride)
    if not isinstance(stride, sympy.Integer) or stride == 0:
        return None
    distance = None
    for r, w in zip(read, write):
        try:
            r, w = symbolic.equalize_symbols(r, w)
            diff = symbolic.simplify(r - w)
            ivs = [s for s in w.free_symbols if str(s) == loop.loop_variable]
            coef = symbolic.simplify(sympy.diff(w, ivs[0])) if ivs else sympy.Integer(0)
        except (TypeError, ValueError, AttributeError):
            return None
        if not isinstance(diff, sympy.Integer) or not isinstance(coef, sympy.Integer):
            return None
        if coef == 0:
            if diff != 0:
                return None
            continue
        # The store at iteration ``i + d`` hits ``w + coef * d``, so the read element needs ``d = diff / coef``.
        if distance is not None and distance != diff / coef:
            return None
        distance = diff / coef
    if not distance:
        return None
    return 1 if distance * stride > 0 else -1


def conflict_directions(
    first: subsets.Subset | None, second: subsets.Subset | None, loop: LoopRegion
) -> OrderedSet[int] | None:
    """The signs of ``k2 - k1`` over the iteration pairs at which ``first`` (in iteration ``k1``) and ``second`` (in
    iteration ``k2``) touch one element, decided exactly by ISL; ``None`` when ISL cannot state the accesses: a range
    or non-affine subscript, a symbol the body assigns, an unknown bound or a non-constant stride."""
    one, two = subset_point(first), subset_point(second)
    start, end = loop_analysis.get_init_assignment(loop), loop_analysis.get_loop_end(loop)
    stride = loop_analysis.get_loop_stride(loop)
    if one is None or two is None or len(one) != len(two) or start is None or end is None or stride is None:
        return None
    stride = symbolic.simplify(stride)
    if not isinstance(stride, sympy.Integer) or stride == 0:
        return None
    var = loop.loop_variable
    # Over both points and the bounds: one sympy expression each, to read their symbols and render them for ISL
    exprs = [narrowing.as_expr(e) for e in [*one, *two, start, end]]
    # Over the symbols of every expression: their names, which become ISL parameters
    names = OrderedSet(s.name for e in exprs for s in narrowing.free_symbols(e))
    k1, k2 = f"{var}_k1", f"{var}_k2"
    assigned = loop_assigned(loop)
    # Over the symbol names: a clash with the count names or a symbol the body assigns makes the relation unsound
    if any(name in (k1, k2) or name in assigned for name in names):
        return None
    if var in symbolic.free_symbols_and_functions(start):
        return None
    params = sorted(names - {var})
    cons: list[sympy.Expr] = []
    at: dict[str, sympy.Expr] = {}
    # Over the two instances: each one's counter ``start + stride * k`` after ``k >= 0`` steps, still within ``end``
    for k in (k1, k2):
        at[k] = exprs[-2] + int(stride) * sympy.Symbol(k, integer=True)
        cons += [sympy.Symbol(k, integer=True), exprs[-1] - at[k] if stride > 0 else at[k] - exprs[-1]]
    # Over the dimensions of the two points: equal subscripts in every one make both instances touch one element
    for a, b in zip(one, two):
        diff = polyhedral_isl.subs_by_name(a, {var: at[k1]}) - polyhedral_isl.subs_by_name(b, {var: at[k2]})
        cons += [diff, -diff]
    kk1, kk2 = sympy.Symbol(k1, integer=True), sympy.Symbol(k2, integer=True)
    found: OrderedSet[int] = OrderedSet()
    # Over the three signs of ``k2 - k1``: one exact emptiness query each says whether a conflict has that sign
    for sign, extra in ((-1, [kk1 - kk2 - 1]), (0, [kk2 - kk1, kk1 - kk2]), (1, [kk2 - kk1 - 1])):
        try:
            empty = polyhedral_isl.is_domain_empty([k1, k2], params, cons + extra)
        except (ValueError, isl.Error):
            return None
        if not empty:
            found.add(sign)
    return found


def output_read_edges(sdfg: SDFG, out_name: str, input_names: dict[str, None]) -> list[ConeRead]:
    """``(state, access_node, edge)`` for every input array read in ``out_name``'s producer cone."""
    found = []
    stage_index: dict = {}
    for state in sdfg.states():
        writers = [n for n in state.nodes() if isinstance(n, nodes.AccessNode) and n.data == out_name]
        seen: dict = dict.fromkeys((state, w) for w in writers)
        stack = [pair for w in writers for pair in staged_producer_edges(sdfg, state, w, input_names, stage_index)]
        while stack:
            st, edge = stack.pop()
            node = edge.src
            if isinstance(node, nodes.AccessNode) and node.data in input_names:
                found.append((st, node, edge))
                continue
            if (st, node) in seen:
                continue
            seen[(st, node)] = None
            stack.extend(staged_producer_edges(sdfg, st, node, input_names, stage_index))
    return found


def read_cone(body: Body, out_name: str, in_names: dict[str, None], memo: Cone | None = None) -> list[ConeRead]:
    """:func:`output_read_edges` memoised per output name."""
    if memo is None:
        return output_read_edges(body, out_name, in_names)
    if out_name not in memo:
        memo[out_name] = output_read_edges(body, out_name, in_names)
    return memo[out_name]


def write_subsets(body: Body, name: str) -> list[subsets.Subset]:
    """Every subset of ``name`` that ``body`` STORES to."""
    out: list[subsets.Subset] = []
    for state in body.states():
        for node in state.data_nodes():
            if node.data != name:
                continue
            out.extend(sub for sub in (edge_subset(e, name) for e in producer_edges(state, node)) if sub is not None)
    return out


def remove_scope(state: SDFGState, entry: nodes.EntryNode) -> None:
    """Remove the scope of ``entry`` whole, splicing the order it carried and the access nodes left isolated."""
    xit = state.exit_node(entry)
    preds = [e.src for e in state.in_edges(entry) if e.data.is_empty()]
    succs = [e.dst for e in state.out_edges(xit) if e.data.is_empty()]
    outer = dict.fromkeys([e.src for e in state.in_edges(entry)] + [e.dst for e in state.out_edges(xit)])
    state.remove_nodes_from(state.scope_subgraph(entry).nodes())
    for src in preds:
        for dst in succs:
            state.add_nedge(src, dst, Memlet())
    for n in outer:
        if isinstance(n, nodes.AccessNode) and state.degree(n) == 0:
            state.remove_node(n)


def cut_store(state: SDFGState, edge: ValueEdge) -> None:
    """Remove the store ``edge`` with the dataflow feeding only it; a scope left storing nothing goes whole."""
    src = edge.src
    # ``remove_edge_and_dangling_path`` from a scope exit's out-edge would keep the IN_ edge without its OUT_ edge,
    # and from an edge into the exit it removes an emptied exit but not its entry.
    if isinstance(src, nodes.ExitNode):
        if len(list(state.out_edges_by_connector(src, edge.src_conn))) > 1:
            state.remove_edge(edge)
        elif all(e is edge for e in value_edges(state.out_edges(src))):
            remove_scope(state, state.entry_node(src))
        else:
            state.remove_edge(edge)
            src.remove_out_connector(edge.src_conn)
            inner = "IN_" + edge.src_conn[4:]
            for e in list(state.in_edges_by_connector(src, inner)):
                cut_store(state, e)
            src.remove_in_connector(inner)
    elif isinstance(edge.dst, nodes.ExitNode):
        state.remove_edge(edge)
        if edge.src_conn and not list(state.out_edges_by_connector(src, edge.src_conn)):
            src.remove_out_connector(edge.src_conn)
    else:
        sdutil.remove_edge_and_dangling_path(state, edge)


def suppress_writes(body: SDFG, name: str) -> None:
    """Delete the stores to ``name`` inside ``body``, keeping every load of it."""
    for state in body.states():
        for node in [n for n in state.data_nodes() if n.data == name]:
            # Cutting one store's dangling path can take another access node of ``name`` with it (a copy between two).
            if node not in state.nodes():
                continue
            for e in producer_edges(state, node):
                # Removing a scope whole can take a later store of ``node`` with it
                if e in state.in_edges(node):
                    cut_store(state, e)
            if node in state.nodes() and state.degree(node) == 0:
                state.remove_node(node)


def drop_dataless_access_nodes(body: SDFG) -> None:
    """Splice out what the pruning left with no live value traffic, keeping the order it carried."""
    while True:
        removed = False
        read_for_value = {
            n.data for state in body.states() for n in state.data_nodes() if value_edges(state.out_edges(n))
        }
        for state in body.states():
            for node in [n for n in state.data_nodes() if not value_edges(state.out_edges(n))]:
                if value_edges(state.in_edges(node)) and not (
                    body.arrays[node.data].transient and node.data not in read_for_value
                ):
                    continue
                # Only the EMPTY in-edges carry order worth keeping
                preds = [e.src for e in state.in_edges(node) if e.data.is_empty()]
                succs = [e.dst for e in state.out_edges(node)]
                for e in producer_edges(state, node):
                    if e in state.in_edges(node):
                        cut_store(state, e)
                if node in state.nodes():
                    state.remove_node(node)
                for src in preds:
                    for dst in succs:
                        state.add_nedge(src, dst, Memlet())
                removed = True
            # A CodeNode whose out-edges are all EMPTY computes a value nobody reads: the node is dead but its ORDERING
            # is not, so it is spliced like an access node rather than dropped.
            for producer in [
                n for n in state.nodes() if isinstance(n, nodes.CodeNode) and not value_edges(state.out_edges(n))
            ]:
                preds = [e.src for e in state.in_edges(producer) if e.data is not None and e.data.is_empty()]
                succs = [e.dst for e in state.out_edges(producer)]
                state.remove_node(producer)
                for src in preds:
                    for dst in succs:
                        state.add_nedge(src, dst, Memlet())
                removed = True
        if not removed:
            return


def rmw_analyzable(body: Body) -> bool:
    """Whether the cross-group read/write picture of ``body`` can be read off its dataflow at all."""
    return not has_conditional(body) and not has_interstate_assignments(body)


def iteration_distinct(subsets: Sequence[subsets.Subset | None], loop_var: str) -> bool:
    """Whether ``subsets`` name a DIFFERENT element on every iteration of ``loop_var``."""
    return bool(subsets) and all(sub is not None and loop_var in (str(s) for s in sub.free_symbols) for sub in subsets)


def carries_across_iterations(body: LoopRegion, name: str, in_names: dict[str, None], cone: Cone | None = None) -> bool:
    """Whether ``name``'s read-modify-write actually crosses iterations."""
    stores = write_subsets(body, name)
    if not iteration_distinct(stores, body.loop_variable):
        return True
    for state, node, edge in read_cone(body, name, in_names, cone):
        if node.data == name and {access_offset(edge_subset(edge, name), w) for w in stores} != {0}:
            return True
    return False


def sees_written_value(states: list[SDFGState], name: str, state: SDFGState, node: nodes.AccessNode) -> bool:
    """Whether the read at ``node`` sees ``name``'s store from the SAME iteration."""
    if producer_edges(state, node):
        return True
    if state not in states:
        return False
    before = states[: states.index(state)]
    return any(producer_edges(st, n) for st in before for n in st.data_nodes() if n.data == name)


def split_order(
    body: LoopRegion, in_names: dict[str, None], rmw: list[str], groups: list[dict[str, None]], cone: Cone | None = None
) -> list[dict[str, None]] | None:
    """``groups`` re-ordered so the split is legal, or ``None`` when no order is."""
    if len(groups) < 2 or not rmw_analyzable(body):
        return None
    states = body_compute_states(body) or []
    # ``before[i]`` are the groups that must run after group ``i``
    after: list[dict[int, None]] = [{} for group in groups]
    constrained = False
    for name in rmw:
        writer = next((i for i, grp in enumerate(groups) if name in grp), None)
        if writer is None:
            return None
        stores: list | None = None
        for reader, grp in enumerate(groups):
            if reader == writer:
                continue
            for state, node, edge in [r for oc in grp for r in read_cone(body, oc, in_names, cone)]:
                if node.data != name:
                    continue
                if stores is None:
                    # Asked here rather than per name: a name no OTHER group reads imposes no order, so what its writes
                    # look like never comes up.
                    stores = write_subsets(body, name)
                    if not iteration_distinct(stores, body.loop_variable):
                        return None
                read = edge_subset(edge, name)
                offsets = {access_offset(read, w) for w in stores}
                if len(offsets) != 1 or None in offsets:
                    return None
                offset = offsets.pop()
                if offset == 0:
                    # Same element, same iteration: whether the read already sees the write decides.
                    first = writer if sees_written_value(states, name, state, node) else reader
                else:
                    # The element offset alone flips under a reversed subscript (``a[N - i]``) or a negative stride;
                    # what decides is whether the store hitting the read element runs before or after the read.
                    directions = {iteration_direction(read, w, body) for w in stores}
                    if len(directions) != 1 or None in directions:
                        return None
                    first = reader if required(directions.pop()) > 0 else writer
                after[first][writer if first == reader else reader] = None
                constrained = True
    if not constrained:
        return None
    order = topological_group_order(after)
    return None if order is None else [groups[i] for i in order]


def topological_group_order(after: list[dict[int, None]]) -> list[int] | None:
    """``after[i]`` naming the groups that must follow group ``i``, the groups in a legal order, or ``None`` when the
    constraints contradict each other."""
    pending = [0] * len(after)
    for succs in after:
        for j in succs:
            pending[j] += 1
    order: list[int] = []
    ready = [i for i, n in enumerate(pending) if n == 0]
    while ready:
        i = min(ready)
        ready.remove(i)
        order.append(i)
        for j in after[i]:
            pending[j] -= 1
            if pending[j] == 0:
                ready.append(j)
    return order if len(order) == len(after) else None


def merge_carried_groups(
    body: LoopRegion, groups: list[dict[str, None]], rmw: list[str], in_names: dict[str, None], cone: Cone | None = None
) -> list[dict[str, None]]:
    """``groups`` with the producer of a CARRIED value and everything that reads it merged into one."""
    merged = list(groups)
    for name in rmw:
        if iteration_distinct(write_subsets(body, name), body.loop_variable):
            continue
        writer = next((i for i, grp in enumerate(merged) if name in grp), None)
        if writer is None:
            continue
        readers = [
            i
            for i, grp in enumerate(merged)
            if i != writer and any(n.data == name for oc in grp for st, n, e in read_cone(body, oc, in_names, cone))
        ]
        if not readers:
            continue
        for i in readers:
            merged[writer].update(merged[i])
        merged = [grp for i, grp in enumerate(merged) if i not in readers]
    return merged


def independent_groups(body: Body, out_names: list[str], in_names: dict[str, None]) -> list[dict[str, None]]:
    """Partition ``out_names`` so two outputs share a group iff their producer cones overlap."""
    dep = {oc: output_dependency(body, oc, in_names) for oc in out_names}
    parent = {oc: oc for oc in out_names}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, a in enumerate(out_names):
        for b in out_names[i + 1 :]:
            if any(s in dep[b] for s in dep[a]):
                parent[find(a)] = find(b)
    groups: dict[str, dict[str, None]] = {}
    for oc in out_names:
        groups.setdefault(find(oc), {})[oc] = None
    return list(groups.values())


def plain_map_outputs(state: SDFGState, xit: nodes.MapExit) -> list[str] | None:
    """The distinct containers written through ``xit``, or ``None`` when one is written by a reduction."""
    out_names: list[str] = []
    for e in state.in_edges(xit):
        if e.data is None or e.data.data is None:
            continue
        if e.data.wcr is not None:
            return None
        if e.data.data not in out_names:
            out_names.append(e.data.data)
    return out_names


def rewrites_a_global_it_reads(
    cfg: SDFG, state: SDFGState, entry: nodes.MapEntry, xit: nodes.MapExit, inner: list[nodes.Node]
) -> bool:
    """Whether the map reads a non-transient array it also writes (``t = A[i]; A[i] = t + B[i]; C[i] = t*2``): a
    clone per output would recompute ``t`` after another clone overwrote ``A[i]``."""
    read_arrays = dict.fromkeys(
        e.data.data
        for e in state.in_edges(entry)
        if e.data is not None and e.data.data is not None and not cfg.arrays[e.data.data].transient
    )
    write_arrays = dict.fromkeys(
        e.data.data
        for e in state.in_edges(xit)
        if e.data is not None and e.data.data is not None and not cfg.arrays[e.data.data].transient
    )
    write_arrays.update(
        dict.fromkeys(
            n.data
            for n in inner
            if isinstance(n, nodes.AccessNode) and state.in_degree(n) > 0 and not cfg.arrays[n.data].transient
        )
    )
    return any(a in write_arrays for a in read_arrays)


def clonable_leaf_body(cfg: SDFG, scope: Any, inner: list[nodes.Node]) -> bool:
    """Whether a map body can be recomputed per output: no view, no nested map or NestedSDFG, no opaque code."""
    if any(
        isinstance(cfg.arrays[n.data], dt.View)
        for n in scope.nodes()
        if isinstance(n, nodes.AccessNode) and n.data in cfg.arrays
    ):
        return False
    if not inner or any(isinstance(n, (nodes.NestedSDFG, nodes.MapEntry, nodes.MapExit)) for n in inner):
        return False
    return not any(is_opaque_code(n, cfg) for n in inner)


def pruned_group_clone(
    node: nodes.NestedSDFG, grp: dict[str, None], simplify_cls: type[ppl.Pass]
) -> tuple[SDFG, list[str]] | None:
    """A copy of ``node``'s SDFG pruned to the outputs of ``grp``, and the input connectors it still reads."""
    # Pruned before it is wired: the surviving descriptors decide the connector set.
    clone_sdfg = copy.deepcopy(node.sdfg)
    for other in [c for c in node.out_connectors if c not in grp]:
        suppress_writes(clone_sdfg, other)
    drop_dataless_access_nodes(clone_sdfg)
    for arr in [c for c in clone_sdfg.arrays if c not in grp and c not in node.in_connectors]:
        desc = clone_sdfg.arrays[arr]
        if not desc.transient:
            desc.transient = True
    # Detached, the clone has no cfg list for SimplifyPass to root at.
    clone_sdfg.reset_cfg_list()
    simplify_cls().apply_pass(clone_sdfg, {})
    # Kept: the inputs the clone still moves a value through.
    used = {
        n.data for st in clone_sdfg.states() for n in st.data_nodes() if value_edges(st.in_edges(n) + st.out_edges(n))
    }
    kept_in = [c for c in node.in_connectors if c in clone_sdfg.arrays and c in used]
    if any(o not in clone_sdfg.arrays for o in grp):
        return None
    for leftover in [c for c in clone_sdfg.arrays if c not in kept_in and c not in grp]:
        clone_sdfg.arrays[leftover].transient = True
    return clone_sdfg, kept_in


def splittable_loop_states(loop: LoopRegion, sdfg: SDFG, index: LoopSplitIndex) -> list[SDFGState] | None:
    """The body's compute states, when every clone can recompute the body and sweep the same iterations: plain
    dataflow, no NestedSDFG, view or opaque code, bounds from symbols alone, and a counter nothing outside reads."""
    states = body_compute_states(loop)
    if states is None:
        return None
    body_nodes = [n for state in states for n in state.nodes()]
    # A NestedSDFG body is replicate_components' shape: it splits in place, no outlining needed.
    if any(isinstance(n, nodes.NestedSDFG) for n in body_nodes):
        return None
    if any(is_opaque_code(n, sdfg) for n in body_nodes):
        return None
    if states_touch_view(states, sdfg.arrays):
        return None
    return states if clonable_counter(loop, sdfg, index) else None


def clonable_counter(loop: LoopRegion, sdfg: SDFG, index: LoopSplitIndex) -> bool:
    """Whether every clone of ``loop`` sweeps the same iterations: bounds from symbols alone, and a counter nothing
    outside reads."""
    if not loop.loop_variable or not loop.init_statement:
        return False
    if any(s in sdfg.arrays for s in loop.loop_condition.get_free_symbols()):
        return False
    init = loop_analysis.get_init_assignment(loop)
    if init is None or loop.loop_variable in symbolic.free_symbols_and_functions(init):
        return False
    # The outlining exports a counter read outside as an output every clone would have to write.
    return not used_outside(loop.loop_variable, loop, sdfg, index)


def used_outside(name: str, loop: LoopRegion, sdfg: SDFG, index: LoopSplitIndex) -> bool:
    use_sites, descriptor_symbols = index.use_sites()
    return loop_analysis.counter_used_outside_loop(
        name, loop, sdfg, use_sites, descriptor_symbols, index.rebinding_loops()
    )


class Access(NamedTuple):
    """One access of a guarded body: the site it happens at (body order), its container and subset."""

    site: float
    data: str
    subset: subsets.Subset | None


class GuardedBody(NamedTuple):
    """What :func:`guarded_body` reads off a loop body of states and guarded branches."""

    #: per output, its stores
    stores: dict[str, list[Access]]
    #: per output, the reads its stores' dataflow makes
    cone_reads: dict[str, list[Access]]
    #: reads of conditions and interstate edges, which every clone repeats
    control_reads: list[Access]
    #: the control reads a condition tests, directly or through the symbols it reads
    guard_reads: list[Access]


def chain_sites(region: ControlFlowRegion) -> list[tuple[Any, ControlFlowRegion]] | None:
    """``(site, region)`` for the blocks and interstate edges of ``region`` in execution order, descending into every
    branch; ``None`` unless every region is a chain of unconditional edges holding only states and conditional
    blocks."""
    if any(len(region.out_edges(b)) > 1 for b in region.nodes()):
        return None
    if any(not e.data.is_unconditional() for e in region.edges()):
        return None
    sites: list[tuple[Any, ControlFlowRegion]] = []
    for block in sdutil.dfs_topological_sort(region, [region.start_block]):
        if isinstance(block, SDFGState):
            sites.append((block, region))
        elif isinstance(block, ConditionalBlock):
            sites.append((block, region))
            for branch in block.sub_regions():
                inner = chain_sites(branch)
                if inner is None:
                    return None
                sites.extend(inner)
        else:
            return None
        sites.extend((e, region) for e in region.out_edges(block))
    return sites


def within(region: Any, outer: ControlFlowRegion) -> bool:
    while region is not None and region is not outer:
        region = region.parent_graph
    return region is outer


def branch_conditions(block: ConditionalBlock) -> list[properties.CodeBlock]:
    return [cond for cond, branch in block.branches if cond is not None]


def site_reads(site: Any, arrays: dict[str, dt.Data]) -> list[Memlet]:
    """The container reads of an interstate edge or of a conditional block's conditions."""
    if isinstance(site, ConditionalBlock):
        return [
            m for cond in branch_conditions(site) for m in memlets_in_ast(cond.code[0], arrays, include_scalars=True)
        ]
    return site.data.get_read_memlets(arrays, include_scalars=True)


def cone_reads(
    state: SDFGState, store: nodes.AccessNode, site: int, region: ControlFlowRegion, earlier: dict[str, Any]
) -> list[Access] | None:
    """The reads feeding ``store`` within ``state``, and through each loop-local temporary an earlier state of the
    iteration wrote (``earlier``: name -> ``(region, reads)``) the reads that fed it there; ``None`` when a temporary on
    the way may be read before this iteration writes it (it would carry a value between iterations)."""
    found = []
    seen = {store}
    stack = [e.src for e in producer_edges(state, store)]
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        if isinstance(node, nodes.AccessNode) and node.data in earlier.get("local", {}):
            if not producer_edges(state, node):
                written = earlier.get(node.data)
                if written is None or not within(region, written[0]):
                    return None
                found.extend(written[1])
        elif isinstance(node, nodes.AccessNode):
            # Within the state, a read from a source node happens before the state's stores, any other after them
            when = site - 0.5 if state.in_degree(node) == 0 else site + 0.5
            found.extend(
                Access(when, node.data, e.data.get_src_subset(e, state)) for e in value_edges(state.out_edges(node))
            )
        stack.extend(e.src for e in producer_edges(state, node))
    return found


def guarded_body(loop: LoopRegion, sdfg: SDFG, index: LoopSplitIndex) -> GuardedBody | None:
    """The accesses of a loop body that holds a guarded branch, when each clone can recompute what its statement
    needs: states and conditional blocks only, plain dataflow, symbols each iteration assigns before it reads them
    and nothing after the loop reads; ``None`` otherwise."""
    sites = chain_sites(loop)
    if sites is None or not any(isinstance(site, ConditionalBlock) for site, region in sites):
        return None
    states = [site for site, region in sites if isinstance(site, SDFGState)]
    body_nodes = [n for state in states for n in state.nodes()]
    if any(isinstance(n, nodes.NestedSDFG) or is_opaque_code(n, sdfg) for n in body_nodes):
        return None
    if states_touch_view(states, sdfg.arrays) or not clonable_counter(loop, sdfg, index):
        return None
    local = index.local_transients(loop)
    assigned = loop_assigned(loop)
    body = GuardedBody({}, {}, [], [])
    # per interstate edge: the symbols it assigns, the symbols it reads and its container reads
    edges: list[tuple[set[str], set[str], list[Access]]] = []
    tested: set[str] = set()
    # symbol -> (site, region) of its one assignment
    assigned_at: dict[str, tuple[int, ControlFlowRegion]] = {}
    # loop-local temporary -> (region, reads) of the state that last wrote it; "local" -> the temporaries themselves
    temporaries: dict[str, Any] = {"local": local}
    for position, (site, region) in enumerate(sites):
        if isinstance(site, SDFGState):
            read_names = {str(sym) for sym in site.free_symbols}
        elif isinstance(site, ConditionalBlock):
            read_names = {str(sym) for cond in branch_conditions(site) for sym in cond.get_free_symbols()}
        else:
            read_names = set(site.data.read_symbols())
        # A symbol read where its iteration's assignment may not have run holds an earlier iteration's value
        if any(name not in assigned_at or not within(region, assigned_at[name][1]) for name in read_names & assigned):
            return None
        if isinstance(site, SDFGState):
            for node in site.data_nodes():
                stores = producer_edges(site, node)
                if not stores:
                    continue
                if any(e.data.wcr is not None for e in stores):
                    return None
                reads = cone_reads(site, node, position, region, temporaries)
                if reads is None:
                    return None
                if node.data in local:
                    # Every clone that reads the temporary recomputes it, from these reads
                    temporaries[node.data] = (region, reads)
                    continue
                body.stores.setdefault(node.data, []).extend(
                    Access(position, node.data, e.data.get_dst_subset(e, site)) for e in stores
                )
                body.cone_reads.setdefault(node.data, []).extend(reads)
            continue
        reads = site_reads(site, sdfg.arrays)
        if any(m.data in local for m in reads):
            return None
        accesses = [Access(position, m.data, m.subset) for m in reads]
        body.control_reads.extend(accesses)
        if isinstance(site, ConditionalBlock):
            tested |= read_names
            body.guard_reads.extend(accesses)
        else:
            edges.append((set(site.data.assignments), read_names, accesses))
            for name in site.data.assignments:
                if name in assigned_at or used_outside(name, loop, sdfg, index):
                    return None
                assigned_at[name] = (position, region)
    # A symbol assignment precedes its reads, so one backward sweep closes the tested symbols
    for names, read_names, accesses in reversed(edges):
        if names & tested:
            tested |= read_names
            body.guard_reads.extend(accesses)
    return body


def loop_assigned(loop: LoopRegion) -> set[str]:
    return {name for e in loop.all_interstate_edges() for name in e.data.assignments}


def enclosing_loop_variables(loop: LoopRegion) -> OrderedSet[str]:
    """The loop variables of the loops around ``loop`` in its SDFG."""
    names: OrderedSet[str] = OrderedSet()
    region = loop.parent_graph
    # Climb to the SDFG, collecting each enclosing loop's variable
    while region is not None and not isinstance(region, SDFG):
        if isinstance(region, LoopRegion) and region.loop_variable:
            names.add(region.loop_variable)
        region = region.parent_graph
    return names


def guarded_groups(loop: LoopRegion, sdfg: SDFG, index: LoopSplitIndex) -> list[dict[str, None]] | None:
    """One group per output of a loop body with a guarded branch, in an order the clones may run one after the other,
    or ``None``. A clone repeats every guard and every symbol assignment, which is what expands a scalar temporary
    per statement; an output another clone reads must be read at the one element it stores, in the same iteration,
    either before every store of it (that clone runs first) or after every store (that clone runs after)."""
    body = guarded_body(loop, sdfg, index)
    if body is None or len(body.stores) < 2:
        return None
    # Guards that read no container test the counter and parameters only (``if i < K``): an index-set split turns
    # them into guard-free loops each lift reads whole, which per-statement copies of the guard would hide
    if not body.guard_reads:
        return None
    # A guard that tests a value the body stores later couples the statements: a compare-and-update (a masked argmin)
    # or a test-and-clear is one statement other lifts match whole, and per-statement copies of its guard only multiply
    # it. A guard that tests a value stored before it (``c = test; if c: ...``) is an ordinary read of an earlier group
    # A store at its own element per iteration (``if a[i] < 0: ... a[i] = ...``) is no such coupling: every clone repeats
    # the guard, and the ordering below runs the clone that stores the element after every clone that tests it.
    # That holds only when every output is one element per iteration: an output shared by iterations (a flag, a
    # running max, an argmin's best) is a reduction the guard and the stores form together.
    # The element must also move with every enclosing loop: one an outer loop revisits is that loop's reduction slot
    # (a masked argmin's ``zmin[k]`` inside its ``n`` loop).
    outer = enclosing_loop_variables(loop)
    per_iteration = all(
        iteration_distinct([a.subset for a in stores], loop.loop_variable)
        and all(outer <= OrderedSet(str(x) for x in a.subset.free_symbols) for a in stores)
        for stores in body.stores.values()
    )
    if any(
        r.data in body.stores and r.site < max(a.site for a in body.stores[r.data]) and not per_iteration
        for r in body.guard_reads
    ):
        return None
    outputs = sorted(body.stores, key=lambda name: min(a.site for a in body.stores[name]))
    after: list[dict[int, None]] = [{} for name in outputs]
    for writer, name in enumerate(outputs):
        stores = body.stores[name]
        for reader, other in enumerate(outputs):
            if reader == writer:
                continue
            reads = [a for a in body.control_reads + body.cone_reads[other] if a.data == name]
            if not reads:
                continue
            if not iteration_distinct([a.subset for a in stores], loop.loop_variable):
                return None
            # Over every read and store pair: the constant offset between the two, ``None`` when not constant
            offsets = OrderedSet(access_offset(r.subset, w.subset) for r in reads for w in stores)
            if offsets != OrderedSet([0]):
                # A read at a constant offset from the stores sees another iteration's store: the iteration that runs
                # it orders the clones whole, the store's clone first when it ran earlier (TSVC s161: ``c[i + 1]``
                # stored, ``c[i]`` read in the other arm), the reader's first when it runs later.
                directions = store_directions(reads, stores, offsets, loop)
                if directions == OrderedSet([-1]):
                    after[writer][reader] = None
                elif directions == OrderedSet([1]):
                    after[reader][writer] = None
                elif directions is None or len(directions) > 0:
                    return None
                continue
            first, last = min(a.site for a in stores), max(a.site for a in stores)
            if all(r.site < first for r in reads):
                after[reader][writer] = None
            elif all(r.site > last for r in reads):
                after[writer][reader] = None
            else:
                return None
    order = topological_group_order(after)
    return None if order is None else [{outputs[i]: None} for i in order]


def store_directions(
    reads: list[Access], stores: list[Access], offsets: OrderedSet[int | None], loop: LoopRegion
) -> OrderedSet[int] | None:
    """Where the stores hitting the elements ``reads`` read run, ``+1`` later or ``-1`` earlier than the read; ``None``
    when one runs in the read's own iteration or is undecidable. ``offsets`` are the constant offsets of the pairs."""
    if 0 in offsets:
        return None
    if None not in offsets:
        # Over every read and store pair: the iteration the store hitting the read element runs in, from the offset
        constant = [iteration_direction(r.subset, w.subset, loop) for r in reads for w in stores]
        # Over those directions: all of them, once every one is decided
        return None if None in constant else OrderedSet(d for d in constant if d is not None)
    # Not a constant offset (``c[i]`` read, ``c[2 * i + 1]`` stored): ISL decides where every store hitting a read
    # element runs, and a store in the read's own iteration has no clone order.
    found: OrderedSet[int] = OrderedSet()
    # Over the reads: every store below may hit the element each one reads
    for r in reads:
        # Over the stores: where the one hitting the read element runs
        for w in stores:
            directions = conflict_directions(r.subset, w.subset, loop)
            if directions is None or 0 in directions:
                return None
            found.update(directions)
    return found


def shared_inputs(state: SDFGState) -> list[nodes.AccessNode]:
    """The source nodes of containers ``state`` never writes: every statement reading one gets its own copy."""
    # Over the access nodes: the containers some value edge stores into
    written = OrderedSet(n.data for n in state.data_nodes() if value_edges(state.in_edges(n)))
    # Over the access nodes: the sources of containers nothing stores, which no statement order depends on
    return [n for n in state.data_nodes() if state.in_degree(n) == 0 and n.data not in written]


def statement_groups(state: SDFGState, shared: list[nodes.AccessNode]) -> list[list[nodes.Node]]:
    """The statements of ``state``, in node order: nodes joined by value edges, each node of ``shared`` added to every
    statement that reads it."""
    # Over the nodes but the shared inputs: each starts as its own statement
    parent: dict[nodes.Node, nodes.Node] = {n: n for n in state.nodes() if n not in shared}

    def find(x: nodes.Node) -> nodes.Node:
        # Up the union-find parents: the root names the statement
        while parent[x] is not x:
            x = parent[x]
        return x

    # Over the value edges: two nodes a value flows between belong to one statement
    for e in value_edges(state.edges()):
        if e.src in parent and e.dst in parent:
            parent[find(e.src)] = find(e.dst)
    groups: dict[nodes.Node, list[nodes.Node]] = {}
    # Over the nodes, in node order: each joins its statement's list
    for n in state.nodes():
        if n in parent:
            groups.setdefault(find(n), []).append(n)
    # Over the statements and the shared inputs: each statement keeps a copy of every input it reads
    return [grp + [n for n in shared if any(e.dst in grp for e in state.out_edges(n))] for grp in groups.values()]


def statement_accesses(
    state: SDFGState, grp: list[nodes.Node]
) -> list[tuple[str, subsets.Subset | None, bool, nodes.AccessNode]] | None:
    """``(container, subset, is_write, node)`` per value edge at an access node of ``grp``; ``None`` on a WCR store."""
    found = []
    # Over the statement's nodes: its access nodes hold every load and store it makes
    for n in grp:
        if not isinstance(n, nodes.AccessNode):
            continue
        # Over the edges into the node: its stores
        for e in value_edges(state.in_edges(n)):
            if e.data.wcr is not None:
                return None
            found.append((n.data, e.data.get_dst_subset(e, state), True, n))
        # Over the edges out of the node: its loads
        found.extend((n.data, e.data.get_src_subset(e, state), False, n) for e in value_edges(state.out_edges(n)))
    return found


def pair_order(
    state: SDFGState,
    loop: LoopRegion,
    accesses: tuple[list, list],
) -> int | None:
    """``1`` when every conflicting instance pair of two statements runs the first statement's instance first, ``-1``
    when every one runs the second's first, ``0`` without a conflict, ``None`` when mixed or undecidable."""
    first_first = second_first = False
    # Over the first statement's accesses: each may conflict with one of the second's
    for container, sub1, write1, node1 in accesses[0]:
        # Over the second statement's accesses: a pair on one container with a store conflicts
        for other, sub2, write2, node2 in accesses[1]:
            if container != other or not (write1 or write2):
                continue
            directions = conflict_directions(sub1, sub2, loop)
            if directions is None:
                return None
            if 0 in directions:
                # Same iteration: a path between the two conflicting accesses themselves orders them; a path between
                # the statements says nothing about this container (each may read what the other then overwrites)
                if node1 is not node2 and node2 in OrderedSet(state.bfs_nodes(node1)):
                    first_first = True
                elif node1 is not node2 and node1 in OrderedSet(state.bfs_nodes(node2)):
                    second_first = True
                else:
                    return None
            first_first = first_first or 1 in directions
            second_first = second_first or -1 in directions
    if first_first and second_first:
        return None
    return 1 if first_first else (-1 if second_first else 0)


def ordered_statements(loop: LoopRegion, sdfg: SDFG, index: LoopSplitIndex) -> list[list[int]] | None:
    """Node indices of the single compute state's statements, in an order the per-statement loops may run one after the
    other, when two statements touch a container one of them stores (dependences decided exactly by ISL); ``None``
    otherwise. A statement loop that runs whole before another holds every instance that ran first in the fused loop."""
    if splittable_loop_states(loop, sdfg, index) is None:
        return None
    # Over the body edges: a symbol one assigns is read by statements the relation cannot see
    if any(e.data.assignments for e in loop.edges()):
        return None
    state = loop_fission.single_compute_state(loop)
    if state is None:
        return None
    # Over the nodes: a scope's nodes are joined by ordering edges too, which the statement grouping does not follow
    if any(isinstance(n, (nodes.EntryNode, nodes.ExitNode)) for n in state.nodes()):
        return None
    shared = shared_inputs(state)
    groups = statement_groups(state, shared)
    if len(groups) < 2:
        return None
    # Over the statements: the loads and stores of each
    accesses = [statement_accesses(state, grp) for grp in groups]
    # Over the statements: none has a successor yet
    after: list[dict[int, None]] = [{} for grp in groups]
    coupled = False
    # Over the unordered pairs of statements: the order every dependence between the two asks
    pairs = [(i, j) for i in range(len(groups)) for j in range(i + 1, len(groups))]
    # Over those pairs: each adds the order it asks, or refuses
    for i, j in pairs:
        acc_i, acc_j = accesses[i], accesses[j]
        if acc_i is None or acc_j is None:
            return None
        order = pair_order(state, loop, (acc_i, acc_j))
        if order is None:
            return None
        if order:
            after[i if order > 0 else j][j if order > 0 else i] = None
            coupled = True
    # Statements with no dependence between them are the independent-output split's case
    if not coupled:
        return None
    # Over the nodes: each one's index, which survives the copy of the loop
    position = {n: k for k, n in enumerate(state.nodes())}
    order = topological_group_order(after)
    # Over the statements in order: the indices of the nodes each keeps
    return None if order is None else [sorted(position[n] for n in groups[k]) for k in order]


def split_statements_in_order(loop: LoopRegion, groups: list[list[int]]) -> None:
    """Replace ``loop`` with one copy per statement group, in ``groups``' order, each keeping its group's nodes."""
    state = required(loop_fission.single_compute_state(loop))
    cidx = list(loop.nodes()).index(state)
    clones: list[LoopRegion] = []
    # Over the statement groups in order: each gets a copy of the loop
    for gi in range(len(groups)):
        clone = copy.deepcopy(loop)
        clone.label = f"{loop.label}_stmt{gi}"
        clones.append(clone)
    loop_fission.splice_clones(loop, clones)
    # Each copy keeps its group's nodes; pruned once spliced, as removal reads the SDFG's descriptors (tokens)
    for clone, keep in zip(clones, groups, strict=True):
        cstate = list(clone.nodes())[cidx]
        kept = dict.fromkeys(keep)
        cstate.remove_nodes_from([n for k, n in enumerate(cstate.nodes()) if k not in kept])


def body_reads_and_writes(states: list[SDFGState], local: Any) -> tuple[dict[str, None], dict[str, None]] | None:
    """The containers the body reads and writes by value, or ``None`` on a WCR store or a loop-local temporary read
    before the body writes it (a carried value no single clone holds)."""
    # Empty memlets are ORDERING edges, so they neither read nor write: counting one as a write
    # turns a plain input into a read-modify-write output and refuses the whole split.
    reads: dict[str, None] = {}
    writes: dict[str, None] = {}
    for state in states:
        for n in state.data_nodes():
            if value_edges(state.out_edges(n)):
                reads[n.data] = None
            stores = producer_edges(state, n)
            if not stores:
                continue
            writes[n.data] = None
            # A WCR store is a reduction; it is not replicable per group.
            if any(e.data.wcr is not None for e in stores):
                return None
    # A private temporary read before anything writes it holds the previous iteration's value.
    for state in states:
        for n in state.data_nodes():
            if n.data in local and value_edges(state.out_edges(n)) and not sees_written_value(states, n.data, state, n):
                return None
    return reads, writes


@transformation.explicit_cf_compatible
@properties.make_properties
class StatementSplitter(ppl.Pass):
    """Split a loop/map body into one perfect nest per independent output statement -- including statements inside ifs
    and gather/scatter accesses (per-output NestedSDFG replication)."""

    CATEGORY: str = "Canonicalization"

    split_maps = properties.Property(
        dtype=bool, default=False, desc="Also fission a straight-line multi-global-output map into one map per output."
    )

    split_loops = properties.Property(
        dtype=bool, default=True, desc="Distribute a straight-line multi-output loop into one loop per output."
    )

    def __init__(self, split_maps: bool = False, split_loops: bool = True) -> None:
        super().__init__()
        self.split_maps = split_maps
        self.split_loops = split_loops

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self) -> list[type[ppl.Pass] | ppl.Pass]:
        return []

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        count = 0
        # (1) Statements inside ifs + gather/scatter: replicate the blocking
        #     NestedSDFG once per independent output group so MapFission splits it.
        count += self.replicate_components(sdfg)
        # (1b) Straight-line map with >=2 global outputs -> one map per output
        #      (opt-in; leaves the canon pipeline unchanged).
        if self.split_maps:
            count += self.split_map_bodies(sdfg)
        # (1c) Straight-line LOOP with >=2 independent outputs -> one loop per output.
        if self.split_loops:
            count += self.split_loop_bodies(sdfg)
        return count or None

    # (1) Per-output replication of a MapFission-blocking NestedSDFG (conditional / indirection-symbol).

    def replicate_components(self, sdfg: SDFG) -> int:
        count = 0
        # Innermost first: splitting a node retires its whole nested SDFG tree, the clones hold copies of it
        for nsdfg in reversed(list(sdfg.all_sdfgs_recursive())):
            for state in list(nsdfg.states()):
                for node in [n for n in state.nodes() if isinstance(n, nodes.NestedSDFG)]:
                    groups = self.independent_output_groups(state, node)
                    if groups is None or len(groups) < 2:
                        continue
                    self.split(nsdfg, state, node, groups, SimplifyPass, rmw_read_is_dead=True)
                    count += 1
        return count

    @staticmethod
    def independent_output_groups(state: SDFGState, node: nodes.NestedSDFG) -> list[dict[str, None]] | None:
        """Partition ``node``'s output connectors into independent groups, or ``None`` to refuse."""
        out_conns = list(node.out_connectors)
        if len(out_conns) < 2:
            return None
        if states_touch_view(node.sdfg.states(), node.sdfg.arrays) or neighbours_touch_view(state, node):
            return None
        # No WCR on the boundary (it would not be replicable per group).
        for e in state.out_edges(node):
            if e.data is None or e.data.wcr is not None:
                return None
        # In-place read-modify-write: output arrays that are ALSO input connectors.
        rmw = [c for c in out_conns if c in node.in_connectors]
        # The same carry under two connector names (a privatized ``_nnr_rwout_a`` writing back the ``a`` an input
        # reads) is invisible to that test and to the per-group dependency analysis: refuse it outright.
        read_outer = {e.data.data for e in state.in_edges(node) if e.data is not None and e.dst_conn not in rmw}
        if any(
            e.data is not None and e.data.data in read_outer and e.src_conn not in node.in_connectors
            for e in state.out_edges(node)
        ):
            return None
        # A black-box body is not analyzable: output_dependency reads the memlets, which
        # do not describe an opaque node's effects, and split would then duplicate them.
        if has_opaque_code(node.sdfg):
            return None
        in_names = dict.fromkeys(node.in_connectors)
        result = independent_groups(node.sdfg, out_conns, in_names)
        if rmw and not rmw_stays_in_writer_group(node, rmw, result):
            return None
        return result

    @staticmethod
    def split(
        parent_sdfg: SDFG,
        state: SDFGState,
        node: nodes.NestedSDFG,
        groups: list[dict[str, None]],
        simplify_cls: type[ppl.Pass],
        rmw_read_is_dead: bool = False,
        cut_other_stores: bool = False,
    ) -> None:
        """Clone ``node`` once per group, prune each, rewire, drop original."""
        in_edges = list(state.in_edges(node))
        out_edges = list(state.out_edges(node))
        for grp in groups:
            # Both the read and the write of an RMW array are dead in a group that does not write it.
            if rmw_read_is_dead:
                kept_in = [c for c in node.in_connectors if c not in node.out_connectors or c in grp]
            else:
                kept_in = list(node.in_connectors)
            clone_sdfg = copy.deepcopy(node.sdfg)
            # The clone is still detached, so its cfg list is empty and the passes below cannot find a root.
            clone_sdfg.reset_cfg_list()
            if cut_other_stores:
                for other in [c for c in node.out_connectors if c not in grp]:
                    suppress_writes(clone_sdfg, other)
                drop_dataless_access_nodes(clone_sdfg)
                simplify_cls().apply_pass(clone_sdfg, {})
                # Cutting a store leaves the inputs only that statement read with no reader, and an input connector
                # nothing reads makes the inliner materialise an access node the next pass to derive read sets from
                # memlets does not know about (``LoopToMap`` on TSVC ``s211``).
                used = {
                    n.data
                    for st in clone_sdfg.states()
                    for n in st.data_nodes()
                    if value_edges(st.in_edges(n) + st.out_edges(n))
                }
                kept_in = [c for c in kept_in if c in clone_sdfg.arrays and c in used]
            # dicts/sorted, not sets: these become the clone's connector dicts, which are
            # observable in validation and codegen order.
            clone = state.add_nested_sdfg(
                clone_sdfg,
                inputs=dict.fromkeys(kept_in),
                outputs=dict.fromkeys(sorted(grp)),
                symbol_mapping=copy.deepcopy(node.symbol_mapping),
            )
            for e in in_edges:
                if e.dst_conn is not None and e.dst_conn not in kept_in:
                    continue
                state.add_edge(e.src, e.src_conn, clone, e.dst_conn, copy.deepcopy(e.data))
            for e in out_edges:
                # ``src_conn is None`` is an ORDERING edge, not an output: every clone inherits it.
                if e.src_conn is not None and e.src_conn not in grp:
                    continue
                state.add_edge(clone, e.src_conn, e.dst, e.dst_conn, copy.deepcopy(e.data))
            for arr in [c for c in clone_sdfg.arrays if c not in grp and c not in kept_in]:
                desc = clone_sdfg.arrays[arr]
                if not desc.transient:
                    desc.transient = True
            simplify_cls().apply_pass(clone_sdfg, {})
        for e in in_edges + out_edges:
            state.remove_edge(e)
        state.remove_node(node)

    # (1b) Straight-line map statement fission (opt-in via split_maps).

    def split_map_bodies(self, sdfg: SDFG) -> int:
        """Map analogue of the loop statement split: fission a STRAIGHT-LINE map writing >=2 global outputs into one map
        per output, so each is a self-contained statement."""
        count = 0
        for cfg in list(sdfg.all_sdfgs_recursive()):
            for state in list(cfg.states()):
                entries = [n for n in state.nodes() if isinstance(n, nodes.MapEntry) and state.entry_node(n) is None]
                for entry in entries:
                    if entry not in state.nodes():  # a prior split in this state removed/replaced it
                        continue
                    if self.split_one_map(cfg, state, entry, SimplifyPass, helpers, InlineSDFG, SubgraphView):
                        count += 1
        return count

    @staticmethod
    def split_one_map(
        cfg: ControlFlowRegion,
        state: SDFGState,
        entry: nodes.MapEntry,
        simplify_cls: type[ppl.Pass],
        helpers: ModuleType,
        inline_cls: type[transformation.TransformationBase],
        subgraph_cls: type[SubgraphView[Any, Any]],
    ) -> bool:
        """Split one straight-line multi-output map into one flat map per output: nest the scope, clone it per output
        with :meth:`split`, and inline back only the clones this call made."""
        xit = state.exit_node(entry)
        out_names = plain_map_outputs(state, xit)
        if out_names is None or len(out_names) < 2:
            return False
        scope = state.scope_subgraph(entry, include_entry=True, include_exit=True)
        inner = [n for n in scope.nodes() if n not in (entry, xit)]
        # A plain dataflow NestedSDFG body (``A[i]=..; B[i]=A[i]*2``) is inlined first, so its flat tasklets show the
        # write precedes the read. A conditional or indirection-symbol body is replicate_components' job.
        if (
            len(inner) == 1
            and isinstance(inner[0], nodes.NestedSDFG)
            and not has_conditional(inner[0].sdfg)
            and not has_interstate_assignments(inner[0].sdfg)
        ):
            inline_cls.apply_to(cfg, nested_sdfg=inner[0], save=False, verify=False)
            scope = state.scope_subgraph(entry, include_entry=True, include_exit=True)
            inner = [n for n in scope.nodes() if n not in (entry, xit)]
        if rewrites_a_global_it_reads(cfg, state, entry, xit, inner) or not clonable_leaf_body(cfg, scope, inner):
            return False
        before = dict.fromkeys(n for n in state.nodes() if isinstance(n, nodes.NestedSDFG))
        nsdfg_node = helpers.nest_state_subgraph(cfg, state, subgraph_cls(state, list(scope.nodes())))
        groups = [dict.fromkeys([o]) for o in nsdfg_node.out_connectors if o in out_names]
        if len(groups) < 2:  # nesting coalesced the outputs onto one connector -- nothing to split
            return False
        StatementSplitter.split(cfg, state, nsdfg_node, groups, simplify_cls)
        for clone in [n for n in state.nodes() if isinstance(n, nodes.NestedSDFG) and n not in before]:
            inline_cls.apply_to(cfg, nested_sdfg=clone, save=False, verify=False)
        return True

    # (1c) Straight-line LOOP statement fission: one loop per output.

    def split_loop_bodies(self, sdfg: SDFG) -> int:
        """Loop analogue of :meth:`split_map_bodies`: fission a STRAIGHT-LINE loop writing >=2 outputs into one LOOP
        per independent output."""
        count = 0
        for cfg in list(sdfg.all_sdfgs_recursive()):
            # Both indices are whole-SDFG walks; most loops are refused before reading either.
            index = LoopSplitIndex(cfg)
            for loop in [r for r in cfg.all_control_flow_regions() if isinstance(r, LoopRegion)]:
                decision = self.loop_output_groups(loop, cfg, index)
                if decision is None:
                    statements = ordered_statements(loop, cfg, index)
                    if statements is not None:
                        split_statements_in_order(loop, statements)
                        count += 1
                        index.clear()
                    continue
                groups, ordered = decision
                if self.split_one_loop(
                    cfg, loop, groups, ordered, SimplifyPass, helpers, InlineMultistateSDFG, SubgraphView
                ):
                    count += 1
                    index.clear()
        return count

    @staticmethod
    def loop_output_groups(
        loop: LoopRegion, sdfg: SDFG, index: LoopSplitIndex
    ) -> tuple[list[dict[str, None]], bool] | None:
        """``(groups, ordered)`` for the loop, or ``None`` to refuse -- computed WITHOUT touching it."""
        states = splittable_loop_states(loop, sdfg, index)
        if states is None:
            guarded = guarded_groups(loop, sdfg, index)
            return None if guarded is None else (guarded, True)
        local = index.local_transients(loop)
        accesses = body_reads_and_writes(states, local)
        if accesses is None:
            return None
        reads, writes = accesses
        out_names = [w for w in writes if w not in local]
        in_names = dict.fromkeys(r for r in reads if r not in local)
        if len(out_names) < 2:
            return None
        groups = independent_groups(loop, out_names, in_names)
        if len(groups) < 2:
            return None
        rmw = [o for o in out_names if o in in_names]
        # Shared across the three analyses below: none of them touches ``loop``.
        cone: dict = {}
        groups = merge_carried_groups(loop, groups, rmw, in_names, cone)
        if len(groups) < 2:
            return None
        if not rmw or rmw_confined(loop, in_names, rmw, groups):
            minimal = StatementSplitter.minimal_loops(loop, groups, rmw, in_names, cone)
            return None if minimal is None else (minimal, False)
        # The clones cannot stand as unordered siblings, but ONE order of the two loops may still reproduce the fused
        # loop exactly -- see :func:`split_order`.
        ordered = split_order(loop, in_names, rmw, groups, cone)
        return None if ordered is None else (ordered, True)

    @staticmethod
    def minimal_loops(
        body: LoopRegion,
        groups: list[dict[str, None]],
        rmw: list[str],
        in_names: dict[str, None],
        cone: Cone | None = None,
    ) -> list[dict[str, None]] | None:
        """Coalesce the output groups into two loops: CARRIED and FREE."""
        recurrences = [n for n in rmw if carries_across_iterations(body, n, in_names, cone)]
        carried: dict[str, None] = {}
        free: dict[str, None] = {}
        for grp in groups:
            (carried if any(o in recurrences for o in grp) else free).update(grp)
        if not carried or not free:
            return None
        return [carried, free]

    @staticmethod
    def split_one_loop(
        sdfg: SDFG,
        loop: LoopRegion,
        groups: list[dict[str, None]],
        ordered: bool,
        simplify_cls: type[ppl.Pass],
        helpers: ModuleType,
        inline_cls: type[transformation.TransformationBase],
        subgraph_cls: type[SubgraphView[Any, Any]],
    ) -> bool:
        """Outline ``loop``, clone it per group, inline the clones back; return whether it fired."""
        outer = helpers.nest_sdfg_subgraph(sdfg, subgraph_cls(loop.parent_graph, [loop]))
        node = next(n for n in outer.nodes() if isinstance(n, nodes.NestedSDFG))
        # The outlining decides the connector set itself
        covered = dict.fromkeys(o for grp in groups for o in grp)
        if dict.fromkeys(node.out_connectors) != covered:
            inline_cls.apply_to(sdfg, nested_sdfg=node, save=False, verify=False)
            return False
        before = dict.fromkeys(n for n in outer.nodes() if isinstance(n, nodes.NestedSDFG))
        if ordered:
            clones = StatementSplitter.split_ordered(outer, node, groups, simplify_cls)
            if clones is None:
                inline_cls.apply_to(sdfg, nested_sdfg=node, save=False, verify=False)
                return False
        else:
            # ``rmw_read_is_dead``: the sibling split only runs once ``rmw_confined`` has proved a read-modify-write
            # array is read by nobody but its writer, so the read is dead in every other clone.
            StatementSplitter.split(
                sdfg, outer, node, groups, simplify_cls, rmw_read_is_dead=True, cut_other_stores=True
            )
            clones = [n for n in outer.nodes() if isinstance(n, nodes.NestedSDFG) and n not in before]
        for clone in clones:
            inline_cls.apply_to(sdfg, nested_sdfg=clone, save=False, verify=False)
        return True

    @staticmethod
    def split_ordered(
        state: SDFGState, node: nodes.NestedSDFG, groups: list[dict[str, None]], simplify_cls: type[ppl.Pass]
    ) -> list[nodes.NestedSDFG] | None:
        """Clone ``node`` once per group into CONSECUTIVE states; the clones, or ``None`` to refuse."""
        in_edges = list(state.in_edges(node))
        out_edges = list(state.out_edges(node))
        # A later group's clone needs its own access nodes, which can only be rebuilt from an AccessNode neighbour
        if any(not isinstance(e.src, nodes.AccessNode) for e in in_edges):
            return None
        if any(not isinstance(e.dst, nodes.AccessNode) for e in out_edges):
            return None
        # An ORDERING edge cannot be re-homed: the clones land in CONSECUTIVE states, so a copy in
        # a later state constrains nothing about the endpoint left behind in the first. Refuse.
        if any(e.data is not None and e.data.is_empty() for e in in_edges + out_edges):
            return None
        parent = state.parent_graph
        clones = []
        target = state
        for idx, grp in enumerate(groups):
            if idx:
                target = parent.add_state_after(target, label=f"{state.label}_split_{idx}")
            pruned = pruned_group_clone(node, grp, simplify_cls)
            if pruned is None:
                return None
            clone_sdfg, kept_in = pruned
            # dicts/sorted, not sets: these become the clone's connector dicts, which are
            # observable in validation and codegen order.
            clone = target.add_nested_sdfg(
                clone_sdfg,
                inputs=dict.fromkeys(kept_in),
                outputs=dict.fromkeys(sorted(grp)),
                symbol_mapping=copy.deepcopy(node.symbol_mapping),
            )
            for e in in_edges:
                if e.dst_conn not in kept_in:
                    continue
                src = e.src if target is state else target.add_access(e.src.data)
                target.add_edge(src, e.src_conn, clone, e.dst_conn, copy.deepcopy(e.data))
            for e in out_edges:
                if e.src_conn not in grp:
                    continue
                dst = e.dst if target is state else target.add_access(e.dst.data)
                target.add_edge(clone, e.src_conn, dst, e.dst_conn, copy.deepcopy(e.data))
            clones.append(clone)
        endpoints = dict.fromkeys([e.src for e in in_edges] + [e.dst for e in out_edges])
        for e in in_edges + out_edges:
            state.remove_edge(e)
        state.remove_node(node)
        # The first group's clone stays in ``state`` and rewires only ITS OWN edges, so an access
        # node that served only a later group is left behind with nothing attached.
        for n in endpoints:
            if n in state.nodes() and state.degree(n) == 0:
                state.remove_node(n)
        return clones


#: Picks the stored value of the last iteration that wrote, or the value from before the loop
PICK = "_out = _values[_last] if _last >= 0 else _before"


class LastValueStore(NamedTuple):
    """The conditional store of scalar ``name`` in ``loop``, and the body blocks after its conditional block."""

    name: str
    branch: SDFGState
    store: nodes.AccessNode
    after: list[SDFGState]


def chain(loop: LoopRegion) -> list[ControlFlowBlock] | None:
    """``loop``'s blocks when they run one after another over unconditional edges that assign nothing."""
    order = [loop.start_block]
    # Follow the single out-edge until the chain ends; a branch, an assignment or a cycle refuses
    while loop.out_degree(order[-1]) == 1:
        edge = loop.out_edges(order[-1])[0]
        if edge.data.assignments or not edge.data.is_unconditional() or edge.dst in order:
            return None
        order.append(edge.dst)
    return order if len(order) == loop.number_of_nodes() else None


def accessed(states: list[SDFGState]) -> tuple[OrderedSet[str], OrderedSet[str]]:
    """The containers ``states`` read and those they write."""
    read: OrderedSet[str] = OrderedSet()
    written: OrderedSet[str] = OrderedSet()
    # Collect every container each state reads or writes
    for state in states:
        # An out-edge reads the container, an in-edge writes it
        for node in state.data_nodes():
            if state.out_degree(node) > 0:
                read.add(node.data)
            if state.in_degree(node) > 0:
                written.add(node.data)
    return read, written


def single_store(branch: SDFGState, sdfg: SDFG) -> nodes.AccessNode | None:
    """The one top-level write of a transient scalar in ``branch`` that nothing in ``branch`` reads back."""
    stores = [
        n
        for n in branch.data_nodes()
        if isinstance(sdfg.arrays[n.data], data.Scalar)
        and sdfg.arrays[n.data].transient
        and branch.in_degree(n) == 1
        and branch.out_degree(n) == 0
        and branch.entry_node(n) is None
    ]
    if len(stores) != 1 or len([n for n in branch.data_nodes() if n.data == stores[0].data]) != 1:
        return None
    return stores[0]


def states_of(blocks: list[ControlFlowBlock]) -> list[SDFGState]:
    states = [b for b in blocks if isinstance(b, SDFGState)]
    # States nested in control-flow blocks count as the block's states
    for block in blocks:
        if not isinstance(block, SDFGState):
            states += [s for r in block.all_control_flow_regions() for s in r.nodes() if isinstance(s, SDFGState)]
    return states


def separable(before: list[ControlFlowBlock], condition: Any, after: list[SDFGState], name: str) -> bool:
    """Whether the blocks up to the store (``before``, guarded by ``condition``) and those ``after`` it share no
    container other than ``name``, which only ``after`` reads."""
    read1, written1 = accessed(states_of(before))
    read1 |= OrderedSet(str(s) for s in condition.get_free_symbols())
    read2, written2 = accessed(after)
    if name in read1 or name in written2 or name not in read2:
        return False
    return not ((written1 - {name}) & (read2 | written2) or written2 & read1)


def conditional_store(sdfg: SDFG, loop: LoopRegion) -> LastValueStore | None:
    """The single-branch conditional store of a scalar that only later blocks of ``loop`` read (:func:`separable`)."""
    order = chain(loop)
    if order is None or loop_analysis.get_loop_stride(loop) != 1 or loop_analysis.get_loop_end(loop) is None:
        return None
    blocks = [b for b in order if isinstance(b, ConditionalBlock)]
    if len(blocks) != 1 or len(blocks[0].branches) != 1:
        return None
    condition, region = blocks[0].branches[0]
    if condition is None or region.number_of_nodes() != 1 or not isinstance(region.start_block, SDFGState):
        return None
    store = single_store(region.start_block, sdfg)
    position = order.index(blocks[0]) + 1
    after = order[position:]
    if store is None or not after or not all(isinstance(b, SDFGState) for b in after):
        return None
    if not separable(order[:position], condition, after, store.data):
        return None
    return LastValueStore(store.data, region.start_block, store, after)


def add_pick(sdfg: SDFG, state: SDFGState, values: str, last: str, index: Any, before: str, out: str) -> None:
    """``out = values[last[index]] if last[index] >= 0 else before`` in ``state``."""
    pick = state.add_tasklet("pick_last_value", {"_values": None, "_last": None, "_before": None}, {"_out": None}, PICK)
    state.add_edge(state.add_read(values), None, pick, "_values", Memlet.from_array(values, sdfg.arrays[values]))
    state.add_edge(state.add_read(last), None, pick, "_last", Memlet(data=last, subset=subsets.Range([index])))
    state.add_edge(state.add_read(before), None, pick, "_before", Memlet(data=before, subset="0"))
    state.add_edge(pick, "_out", state.add_write(out), None, Memlet(data=out, subset="0"))


def add_mark(state: SDFGState, mark: str, offset: Any, value: str) -> None:
    tasklet = state.add_tasklet("mark_iteration", {}, {"_out": None}, f"_out = {value}")
    state.add_edge(tasklet, "_out", state.add_write(mark), None, Memlet(data=mark, subset=subsets.Range([offset])))


def split_loop(sdfg: SDFG, loop: LoopRegion, found: LastValueStore) -> None:
    """Store per iteration, scan the last writer, and read the picked value in a second loop (module docstring)."""
    start, end = loop_analysis.get_init_assignment(loop), loop_analysis.get_loop_end(loop)
    offset = symbolic.pystr_to_symbolic(loop.loop_variable) - start
    point = (offset, offset, 1)
    desc = sdfg.arrays[found.name]
    trip = [end - start + 1]
    values = sdfg.add_transient(f"{found.name}_by_iteration", trip, desc.dtype, find_new_name=True)[0]
    mark = sdfg.add_transient(f"{found.name}_written_at", trip, dtypes.int64, find_new_name=True)[0]
    last = sdfg.add_transient(f"{found.name}_last_written", trip, dtypes.int64, find_new_name=True)[0]
    held = sdfg.add_scalar(f"{found.name}_held", desc.dtype, transient=True, find_new_name=True)[0]

    # First loop: every iteration stores at its own index and marks whether it stored
    found.store.data = values
    store_edge = found.branch.in_edges(found.store)[0]
    store_edge.data.data = values
    store_edge.data.subset = subsets.Range([point])
    add_mark(found.branch, mark, point, symbolic.symstr(offset))
    add_mark(loop.add_state_before(loop.start_block, "unmark", is_start_block=True), mark, point, "-1")

    # Second loop: the body after the store, reading the picked value
    memo = {id(b): b for b in loop.nodes()}
    memo.update((id(e.data), e.data) for e in loop.edges())
    second = copy.deepcopy(loop, memo)
    # The copy keeps the loop's header only; its body is moved in below
    for block in list(second.nodes()):
        second.remove_node(block)
    second.label = f"{loop.label}_after_{found.name}"
    edges = [(a, b, loop.edges_between(a, b)[0].data) for a, b in zip(found.after, found.after[1:])]
    # The blocks after the store leave the first loop
    for block in found.after:
        loop.remove_node(block)
    head = second.add_state(f"pick_{found.name}", is_start_block=True)
    add_pick(sdfg, head, values, last, point, found.name, held)
    # Move each later block into the second loop, reading the picked value in place of the scalar
    for block in found.after:
        second.add_node(block)
        # Access nodes of the scalar now read the picked value
        for node in block.data_nodes():
            if node.data == found.name:
                node.data = held
        # Memlets of the scalar now name the picked value
        for edge in block.edges():
            if edge.data.data == found.name:
                edge.data.data = held
    second.add_edge(head, found.after[0], InterstateEdge())
    # Restore the edges between the moved blocks
    for a, b, edge_data in edges:
        second.add_edge(a, b, edge_data)

    # Between the loops the max-scan; after them the value of the last iteration that stored
    parent = loop.parent_graph
    exits = list(parent.out_edges(loop))
    between = parent.add_state(f"scan_{found.name}")
    node = scan.Scan(f"scan_{found.name}", op=scan.ScanOp.MAX)
    between.add_node(node)
    between.add_edge(
        between.add_read(mark), None, node, scan.INPUT_CONNECTOR_NAME, Memlet.from_array(mark, sdfg.arrays[mark])
    )
    between.add_edge(
        node, scan.OUTPUT_CONNECTOR_NAME, between.add_write(last), None, Memlet.from_array(last, sdfg.arrays[last])
    )
    parent.add_node(second)
    keep = ConditionalBlock(f"keep_{found.name}", sdfg=sdfg)
    branch = ControlFlowRegion(f"keep_{found.name}_body", sdfg=sdfg)
    final = end - start
    add_pick(
        sdfg,
        branch.add_state(f"keep_{found.name}", is_start_block=True),
        values,
        last,
        (final, final, 1),
        found.name,
        found.name,
    )
    keep.add_branch(properties.CodeBlock(f"{symbolic.symstr(end)} >= {symbolic.symstr(start)}"), branch)
    parent.add_node(keep)
    # The loop's exits now leave from the final pick
    for edge in exits:
        parent.add_edge(keep, edge.dst, edge.data)
        parent.remove_edge(edge)
    parent.add_edge(loop, between, InterstateEdge())
    parent.add_edge(between, second, InterstateEdge())
    parent.add_edge(second, keep, InterstateEdge())


class LastValueSplitter(ppl.Pass):
    """Split a loop at the conditional store of a scalar its later blocks read, so both halves lift to maps."""

    CATEGORY: str = "Optimization Preparation"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """Split every loop whose only refusal is a conditional last-value scalar; the number split, or None."""
        split = 0
        # Each SDFG, nested ones included, holds its own loops
        for owner in list(sdfg.all_sdfgs_recursive()):
            loops = [r for r in owner.all_control_flow_regions() if isinstance(r, LoopRegion) and r.loop_variable]
            # Each loop is split at most once, on its own refusal
            for loop in loops:
                found = conditional_store(owner, loop)
                if found is None:
                    continue
                accepted, refused_on = PromoteConstantIndexAccess._l2m_verdict(loop, owner)
                if accepted or refused_on != found.name:
                    continue
                if not PromoteConstantIndexAccess._l2m_verdict(loop, owner, frozenset({found.name}))[0]:
                    continue
                split_loop(owner, loop, found)
                split += 1
        return split or None
