# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Split a map whose body is per-iteration work beside an inner map into one kernel per part.

The canonical form fuses ``for i: s[i] = f(y[i]); for j: c[i, j] = g(a[i, j])`` into one ``i`` map around the work
and a ``j`` map. On GPU that nest is an ``[N]`` kernel whose threads walk ``j`` serially (or, once the outer map is
read as a host map, a loop of launches). :class:`ContiguousAxisToThreads` turns such a nest into one ``[N, M]``
kernel when the per-iteration work only feeds the inner map: it recomputes the work per lane. Work whose result
leaves the map (``s[i]``) cannot be recomputed per lane, and that pass refuses it. Here
:class:`~dace.transformation.dataflow.MapFission` splits such a map into a map per part, and the perfect nests it
leaves collapse: an ``[N]`` kernel for ``s`` and an ``[N, M]`` kernel for ``c``. What only feeds the inner map (a
guard's ``y_index = y[i]``) first sinks into it, as ContiguousAxisToThreads sinks it, so fission does not give it a
kernel and an ``[N]`` buffer of its own.

A zero-fill tasklet beside the reduction it seeds is decided after the offload, on the kernel's real arrays' strides
(:func:`imperfect_after_offload`): the fill stays with the reduction iff each thread can fold it in its own register
loop. That holds when every reduced axis has a unit-stride access in the inner body, or when the fold has one axis
that the kernel's own threads coalesce (a column-major row sum: adjacent threads read adjacent rows). Otherwise the
fill splits off so the reduced axes go to the block's lanes. A symbolic stride that is not provably 1, or does not
compare at all, counts as strided: the split is correct at any stride.

A fill that stays only because the kernel's threads coalesce the fold is faster in one kernel with many threads and
faster split with few: a kernel whose thread count is not a constant is versioned on it.
"""

import copy
from typing import Any

from ordered_set import OrderedSet

from dace import SDFG, Memlet, dtypes, properties, symbolic
from dace.properties import CodeBlock
from dace.sdfg import nodes, propagation
from dace.sdfg.state import ConditionalBlock, SDFGState
from dace.sdfg.utils import data_in_edges
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.dataflow import MapCollapse, MapFission
from dace.transformation.passes.gpu_specialization.block_tile_kernels import coalesced_by_the_kernel
from dace.transformation.passes.gpu_specialization.contiguous_axis_to_threads import (
    rewire_forwarded,
    sink_node,
    sink_plan,
)
from dace.transformation.passes.loop_specialization import own_local_transients, version_block
from dace.transformation.passes.minimize_access_strides import (
    UndecidableStride,
    score_indexed_strides,
    stride_difference_sign,
)


def inner_outputs(state: SDFGState, inner_exits: list[nodes.MapExit]) -> set[str]:
    return {e.data.data for x in inner_exits for e in state.out_edges(x) if not e.data.is_empty()}


def reduced_params(body_nodes: list[nodes.Node]) -> list[str]:
    """The parameters of every map among ``body_nodes`` and inside their nested SDFGs."""
    params = []
    for node in body_nodes:
        if isinstance(node, nodes.MapEntry):
            params.extend(node.map.params)
        elif isinstance(node, nodes.NestedSDFG):
            for inner, _ in node.sdfg.all_nodes_recursive():
                if isinstance(inner, nodes.MapEntry):
                    params.extend(inner.map.params)
    return params


def reads_unit_stride(state: SDFGState, inner: nodes.MapEntry) -> bool:
    """Whether every parameter reduced by ``inner`` indexes an array at unit stride."""
    body = state.scope_subgraph(inner, include_entry=True, include_exit=True)
    params = reduced_params(body.nodes())
    scores = score_indexed_strides(body.edges(), state.sdfg, params)
    try:
        return all(stride_difference_sign(scores[p][0], 1) == 0 for p in params)
    except UndecidableStride:
        return False


def fold_stays_in_threads(state: SDFGState, kernel: nodes.MapEntry, inner: nodes.MapEntry) -> bool:
    """Whether each thread of ``kernel`` folds ``inner`` in its own register loop: every reduced parameter indexes an
    array at unit stride, or the one reduced axis is coalesced by the kernel's own threads."""
    if reads_unit_stride(state, inner):
        return True
    body = state.scope_subgraph(inner, include_entry=True, include_exit=True)
    return len(reduced_params(body.nodes())) == 1 and coalesced_by_the_kernel(state, kernel, inner)


def imperfect(state: SDFGState, entry: nodes.MapEntry) -> bool:
    """Whether pre-offload ``entry`` holds an inner map and leaving work that does not write an inner map's output.

    A tasklet that only fills an output an inner map folds into is deferred until the offload fixes the kernel's
    layout and real access strides; see :func:`imperfect_after_offload`.
    """
    if state.entry_node(entry) is not None or entry.map.schedule != dtypes.ScheduleType.Default:
        return False
    children = state.scope_children()[entry]
    inner_exits = [state.exit_node(n) for n in children if isinstance(n, nodes.MapEntry)]
    if not inner_exits:
        return False
    exit_node = state.exit_node(entry)
    members = set(children)
    folded = inner_outputs(state, inner_exits)
    leaving = [
        n
        for n in children
        if isinstance(n, nodes.Tasklet)
        and any(e.dst is exit_node and e.data.data not in folded for e in state.out_edges(n))
    ]
    return bool(leaving) and not any(reaches(state, x, n, members) for x in inner_exits for n in leaving)


def work_beside_folds(state: SDFGState, entry: nodes.MapEntry) -> tuple[list[nodes.MapEntry], bool] | None:
    """``(inner maps, fills only)`` of offloaded kernel ``entry`` holding work that leaves it beside inner maps, none
    of it reading them; ``fills only`` if all of that work writes their outputs. ``None`` for any other map."""
    if state.entry_node(entry) is not None or entry.map.schedule not in dtypes.GPU_KERNEL_SCHEDULES:
        return None
    children = state.scope_children()[entry]
    inner_entries = [n for n in children if isinstance(n, nodes.MapEntry)]
    inner_exits = [state.exit_node(n) for n in inner_entries]
    if not inner_exits:
        return None
    exit_node = state.exit_node(entry)
    members = set(children)
    leaving = [
        n for n in children if isinstance(n, nodes.Tasklet) and any(e.dst is exit_node for e in state.out_edges(n))
    ]
    if not leaving or any(reaches(state, x, n, members) for x in inner_exits for n in leaving):
        return None
    folded = inner_outputs(state, inner_exits)
    fills = [n for n in leaving if any(e.dst is exit_node and e.data.data in folded for e in state.out_edges(n))]
    return inner_entries, fills == leaving


def imperfect_after_offload(state: SDFGState, entry: nodes.MapEntry) -> bool:
    """Whether offloaded kernel ``entry`` must split off its zero fill before the block fold.

    Premise: a zero fill stays with the inner reduction iff :func:`fold_stays_in_threads` holds for every inner map
    on the real GPU arrays' strides. Any other fold splits off so the reduced axes take the block's lanes.
    """
    found = work_beside_folds(state, entry)
    if found is None:
        return False
    inners, fills_only = found
    return not (fills_only and all(fold_stays_in_threads(state, entry, inner) for inner in inners))


def stays_by_coalescing(state: SDFGState, entry: nodes.MapEntry) -> bool:
    """Whether offloaded kernel ``entry`` keeps a zero fill beside a strided fold its threads coalesce."""
    found = work_beside_folds(state, entry)
    if found is None or imperfect_after_offload(state, entry):
        return False
    return any(not reads_unit_stride(state, inner) for inner in found[0])


def proven_by_a_branch(state: SDFGState, condition: str) -> bool:
    """Whether ``state`` sits in an arm of a conditional that tests ``condition``."""
    spelled = CodeBlock(condition).as_string  # as a branch stores it
    region = state.parent_graph
    while not isinstance(region, SDFG):
        parent = region.parent_graph
        if isinstance(parent, ConditionalBlock) and any(
            branch is region and test is not None and test.as_string == spelled for test, branch in parent.branches
        ):
            return True
        region = parent
    return False


def reaches(state: SDFGState, start: nodes.Node, target: nodes.Node, members: set[nodes.Node]) -> bool:
    """Whether ``target`` is reachable from ``start`` through ``members``."""
    seen, frontier = {start}, [start]
    while frontier:
        for edge in state.out_edges(frontier.pop()):
            if edge.dst is target:
                return True
            if edge.dst in members and edge.dst not in seen:
                seen.add(edge.dst)
                frontier.append(edge.dst)
    return False


def outer_load(state: SDFGState, node: nodes.Node, outer: nodes.MapEntry) -> nodes.Tasklet | None:
    """The copy tasklet that loads scalar ``node`` from ``outer``'s entry (``__out = __in`` of one element), if any."""
    if not isinstance(node, nodes.AccessNode) or state.in_degree(node) != 1:
        return None
    load = state.in_edges(node)[0].src
    if not isinstance(load, nodes.Tasklet) or load.code.as_string.strip() != "__out = __in":
        return None
    feeds = data_in_edges(state, load)
    return load if len(feeds) == 1 and feeds[0].src is outer else None


def clone_shared_loads(sdfg: SDFG, state: SDFGState, outer: nodes.MapEntry, inner: nodes.MapEntry) -> None:
    """Give the inner side of ``outer``'s body its own copy of each one-element load that work leaving the map shares
    with it: a load per lane is cheaper than the buffer and kernel fission would give it."""
    outer_exit = state.exit_node(outer)
    members = set(state.scope_children()[outer]) - {inner, state.exit_node(inner), outer_exit}
    for node in list(members):
        load = outer_load(state, node, outer)
        if load is None or not reaches(state, node, outer_exit, members):
            continue
        inner_side = [
            e for e in state.out_edges(node) if e.dst is inner or not reaches(state, e.dst, outer_exit, members)
        ]
        if not inner_side:
            continue
        desc = sdfg.arrays[node.data]
        name = sdfg.add_scalar(node.data, desc.dtype, desc.storage, transient=True, find_new_name=True)[0]
        twin, scalar = state.add_tasklet(load.label, {"__in"}, {"__out"}, "__out = __in"), state.add_access(name)
        feed = next(e for e in state.in_edges(load) if not e.data.is_empty())
        state.add_edge(outer, feed.src_conn, twin, "__in", copy.deepcopy(feed.data))
        state.add_edge(twin, "__out", scalar, None, Memlet(data=name, subset="0"))
        for edge in inner_side:
            moved = state.add_edge(scalar, None, edge.dst, edge.dst_conn, copy.deepcopy(edge.data))
            for tree_edge in state.memlet_tree(moved):
                if tree_edge.data.data == node.data:
                    tree_edge.data.data = name
            state.remove_edge(edge)
        # One reader left: the load shares nothing and would be a kernel of its own after fission
        if state.out_degree(node) == 1 and isinstance(state.out_edges(node)[0].dst, nodes.Tasklet):
            reader = state.out_edges(node)[0]
            state.add_edge(outer, feed.src_conn, reader.dst, reader.dst_conn, copy.deepcopy(feed.data))
            state.remove_node(node)
            state.remove_node(load)


def sink_inner_prep(sdfg: SDFG, state: SDFGState, outer: nodes.MapEntry) -> None:
    """Sink into the one inner map of ``outer`` the work of ``outer``'s body that feeds only that map."""
    children = state.scope_children()[outer]
    inners = [c for c in children if isinstance(c, nodes.MapEntry)]
    if len(inners) != 1:
        return
    inner = inners[0]
    clone_shared_loads(sdfg, state, outer, inner)
    children = state.scope_children()[outer]
    outer_exit, inner_exit = state.exit_node(outer), state.exit_node(inner)
    members = {c for c in children if c not in (inner, inner_exit, outer_exit)}
    prep = [n for n in members if reaches(state, n, inner, members) and not reaches(state, n, outer_exit, members)]
    ends = (outer, inner, outer_exit)
    plan = sink_plan(state, sdfg, ends, prep) if prep else None
    if plan is None:
        return
    forwarded, sunk = plan
    for node in forwarded:
        rewire_forwarded(state, node, outer, inner)
    for node in sunk:
        sink_node(state, node, ends, inner_exit)
    for node in sunk:
        if state.in_degree(node) == 0:
            state.add_edge(inner, None, node, None, Memlet())
        if state.out_degree(node) == 0:
            state.add_edge(node, None, inner_exit, None, Memlet())


def split_imperfect_map(state: SDFGState, entry: nodes.MapEntry) -> list[nodes.MapEntry]:
    """Fission ``entry`` into one map per part of its body, what feeds only its inner map sunk into that first. The CPU
    splits a fill off a fold with it too (``SplitSeededFolds``). The memlets are left to propagate.

    :returns: The new maps, empty if ``entry`` cannot be split."""
    sdfg = state.sdfg
    sink_inner_prep(sdfg, state, entry)
    if not MapFission.can_be_applied_to(sdfg, map_entry=entry):
        return []
    before = OrderedSet(state.nodes())
    MapFission.apply_to(sdfg, verify=False, annotate=False, map_entry=entry)
    return [n for n in state.nodes() if isinstance(n, nodes.MapEntry) and n not in before]


@properties.make_properties
@transformation.explicit_cf_compatible
class FissionImperfectKernels(ppl.Pass):
    """Split every top-level map that holds an inner map beside work leaving the map; see the module docstring."""

    CATEGORY: str = "GPU Specialization"

    # Column-major row sums of 2^24 doubles: one kernel beats the split from about 1400 rows on an RTX 3090 and from
    # between 8192 and 16384 rows on an A100 (64 rows: 50 to 90 times slower).
    coalesced_fold_min_threads = properties.Property(
        dtype=int,
        default=16384,
        desc="Fewest kernel threads at which a zero fill stays with a strided fold the threads coalesce.",
    )

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Scopes | ppl.Modifies.Nodes | ppl.Modifies.Memlets | ppl.Modifies.Descriptors

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        touched: list[SDFG] = []
        parts: list[tuple[SDFG, SDFGState, nodes.MapEntry]] = []
        for nested in sdfg.all_sdfgs_recursive():
            for state in list(nested.states()):
                for entry in [
                    n
                    for n in state.nodes()
                    if isinstance(n, nodes.MapEntry)
                    and (imperfect(state, n) or imperfect_after_offload(state, n) or self.has_few_threads(state, n))
                ]:
                    self.split_kernel(nested, state, entry, touched, parts)
                self.version_by_threads(nested, state, touched, parts)
        split = len(touched)
        # The split parts are perfect nests now. Propagated once per SDFG split, not after every split map
        for nested in dict.fromkeys(touched):
            propagation.propagate_memlets_sdfg(nested)
        # A kernel part beside its sequential fold collapses to one kernel map, as the Default maps did before the
        # offload; the owner-axes split then takes the reduced axes back off the kernel. Other kernels keep theirs.
        for nested, state, outer in parts:
            if outer.map.schedule not in dtypes.GPU_KERNEL_SCHEDULES:
                continue
            inner = [c for c in state.scope_children()[outer] if isinstance(c, nodes.MapEntry)]
            if (
                len(inner) == 1
                and inner[0].map.schedule == dtypes.ScheduleType.Sequential
                and MapCollapse.can_be_applied_to(
                    nested, outer_map_entry=outer, inner_map_entry=inner[0], permissive=True
                )
            ):
                MapCollapse.apply_to(
                    nested,
                    outer_map_entry=outer,
                    inner_map_entry=inner[0],
                    permissive=True,
                    verify=False,
                    annotate=False,
                )
        for nested in dict.fromkeys(touched):
            nested.apply_transformations_repeated(MapCollapse, validate=False)
        return split or None

    def has_few_threads(self, state: SDFGState, entry: nodes.MapEntry) -> bool:
        """Whether a fill kept by coalescing sits in a kernel with a constant thread count below the threshold."""
        if not stays_by_coalescing(state, entry):
            return False
        threads = symbolic.simplify_ext(entry.map.range.num_elements())
        return not symbolic.free_symbols_and_functions(threads) and threads < self.coalesced_fold_min_threads

    def version_by_threads(
        self,
        sdfg: SDFG,
        state: SDFGState,
        touched: list[SDFG],
        parts: list[tuple[SDFG, SDFGState, nodes.MapEntry]],
    ) -> None:
        """Version ``state`` on the thread counts that are not constants: one kernel each at or above the threshold,
        the split below it."""
        symbolic_kernels = {}
        for node in state.nodes():
            if isinstance(node, nodes.MapEntry) and stays_by_coalescing(state, node):
                threads = symbolic.simplify_ext(node.map.range.num_elements())
                if symbolic.free_symbols_and_functions(threads):
                    symbolic_kernels[node] = f"({symbolic.symstr(threads)}) >= {self.coalesced_fold_min_threads}"
        condition = " and ".join(dict.fromkeys(symbolic_kernels.values()))
        if not condition or proven_by_a_branch(state, condition):
            return
        ids = [state.node_id(node) for node in symbolic_kernels]
        split_state = copy.deepcopy(state)
        version_block(
            state,
            f"{state.label}_by_threads",
            (condition, state, f"{state.label}_one_kernel"),
            (None, split_state, f"{state.label}_split_fill"),
        )
        own_local_transients(state, [split_state])
        sdfg.root_sdfg.reset_cfg_list()
        for node_id in ids:
            self.split_kernel(sdfg, split_state, split_state.node(node_id), touched, parts)

    def split_kernel(
        self,
        sdfg: SDFG,
        state: SDFGState,
        entry: nodes.MapEntry,
        touched: list[SDFG],
        parts: list[tuple[SDFG, SDFGState, nodes.MapEntry]],
    ) -> None:
        """Fission ``entry`` into one map per part, recording ``sdfg`` in ``touched`` and the new maps in ``parts``."""
        new_maps = split_imperfect_map(state, entry)
        if new_maps:
            parts.extend((sdfg, state, n) for n in new_maps)
            touched.append(sdfg)
