# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Loop distribution: split a loop whose body is a linear chain of statements into one loop per ordered statement
group.

A FORWARD flow dependence (an earlier statement writes a container a later one reads) may cross a group boundary
(:func:`forward_flow_groups`). ``DistributeProducerConsumerLoop`` distributes once; ``PerfectLoopNesting`` repeats
distribution, guard motion and trivial-loop elimination to a fixpoint, so each statement group ends up in its own
complete nest and parallelizes on its own axes."""

import functools
import weakref
from collections.abc import Callable
from typing import Any

import networkx as nx

from dace import SDFG, properties
from dace.config import Config
from dace.sdfg import nodes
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
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.interstate.trivial_loop_elimination import TrivialLoopElimination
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
    # hides the nest from the library lifts (``LiftContractions``).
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
class PerfectLoopNesting(ppl.Pass):
    """Form perfect nests, by DISTRIBUTING the parent loop over the dependence components of its body -- wherever that
    is legal -- and, on GPU, by SINKING the outer statements distribution cannot separate."""

    CATEGORY: str = "Optimization Preparation"

    target = properties.Property(
        dtype=str,
        default="cpu",
        choices=["cpu", "gpu"],
        desc="Target policy: 'gpu' also sinks outer statements into the inner "
        "loop to expose the outer axis; 'cpu' distributes only.",
    )

    def __init__(self, target: str = "cpu") -> None:
        super().__init__()
        self.target = target

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self) -> list[type[ppl.Pass] | ppl.Pass]:
        return []

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        # The one-shot distribution with its expansion fallback, and the guard motion it enables, open the rounds.
        rounds = int(bool(DistributeProducerConsumerLoop().apply_pass(sdfg, {})))
        rounds += int(bool(MoveIfIntoLoop(payoff=True).apply_pass(sdfg, {})))
        uniq = UniqueLoopIterators()
        verdicts: dict[LoopHeader, bool] = {}
        for round_index in range(MAX_ROUNDS):
            # Each step reports its own kind of result, so test each for truthiness rather than summing.
            changed = False
            if distribute_loops(sdfg):
                changed = True
            if MoveIfIntoLoop(payoff=True).apply_pass(sdfg, {}):
                changed = True
            if eliminate_trivial_loops(sdfg, verdicts):
                changed = True
            # Sink LAST in the round: give the distribution the first chance to separate the
            # statements outright, and only sink what is still stuck in an imperfect nest.
            if self.target == "gpu" and sift_imperfect_nests(sdfg):
                changed = True
            if not changed:
                break
            # SSA-rename cloned iterators (a pure relabelling; not a fixpoint signal, it just keeps the next round's
            # matchers clean).
            uniq.apply_pass(sdfg, {})
            rounds += 1
        return rounds or None


@transformation.explicit_cf_compatible
class DistributeProducerConsumerLoop(ppl.Pass):
    """Distribute a linear-chain loop across forward (producer->consumer) deps."""

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.CFG | ppl.Modifies.States | ppl.Modifies.Nodes | ppl.Modifies.Edges

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self) -> list[type[ppl.Pass] | ppl.Pass]:
        return []

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        return (
            distribute_loops(sdfg, grouping=functools.partial(groups_with_expansion, tried=weakref.WeakSet())) or None
        )


@transformation.explicit_cf_compatible
class DistributeLoops(ppl.Pass):
    """Distribute a loop into one loop per dependence component of its body.

    The distribution driven by the shared dependence analysis: every
    :func:`~dace.transformation.passes.canonicalize.dependences.components` partition of
    :func:`~dace.transformation.passes.canonicalize.dependences.dependences` gets its own loop, in
    dependence order. Statements a sequential split would violate stay fused in one component, so
    the emission needs no legality check of its own.
    """

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.CFG | ppl.Modifies.States | ppl.Modifies.Nodes | ppl.Modifies.Edges

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self) -> list[type[ppl.Pass] | ppl.Pass]:
        return []

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        return distribute_loops(sdfg, grouping=dependence_component_groups) or None


__all__ = [
    "DistributeLoops",
    "DistributeProducerConsumerLoop",
    "PerfectLoopNesting",
    "dependence_component_groups",
    "distribute_loops",
    "forward_flow_groups",
    "level_parallel",
    "parallel_level_diagnostic",
]
