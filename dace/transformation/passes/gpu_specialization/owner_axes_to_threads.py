# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Give each thread of a kernel the elements it accumulates into, so the accumulation needs no atomic.

A kernel over ``(nt, na, ig)`` accumulating ``rhoc[nl[ig]] += aux2(na, ig)`` (QE ``addusxx_g``, ``nl`` declared
``DISTINCT``) updates each element of ``rhoc`` from every ``(nt, na)``: one device atomic per update. When every
write-conflict-resolved output of a kernel is owned by the same of its axes (:mod:`~dace.transformation.passes.
analysis.owner_axes`: the write index is affine in them, or loaded through an ``DISTINCT`` array without sentinel) and
the others are reduced, the owner axes stay the kernel's threads and the reduced ones become a ``Sequential`` loop
each thread walks, the CPU's split (:func:`~dace.transformation.passes.split_reduced_axes.split_off_reduced_axes`):
a fixed target element accumulates in a register, and every update is a plain read-modify-write.

Legality: the kernel reads nothing it writes (a reduced iteration would see another one's update), and every
resolution is a sum. Guards inside are fine: a skipped iteration adds nothing. Anything else, and a kernel whose owner
axes provably span fewer threads than the device holds resident (a ``SMALL`` or bounded extent, against the device
query or ``compiler.cuda.device_*``), keeps the thread-block reduction and atomics, which
:class:`~dace.transformation.passes.gpu_specialization.coarsen_scatter_kernels.CoarsenScatterKernels` and
:class:`~dace.transformation.passes.gpu_specialization.scatter_reduce_passes.LiftScatterToScatterReduce` serve.
Runs after the offload and before the block size is chosen, which then sees the owner axes alone.

A thread per owner leaves the device idle when there are few owners. When the sum of each is long enough to fill a
block as well, a whole block folds one owner's sum instead (:func:`reduce_across_block`, a row sum over few long rows).
Both counts have to agree: a stencil's sum over a few neighbours gave every one of its grid points 256 threads. Counts
only the run knows version the state on them, one arm per form.
"""

import copy
from typing import Any

import sympy

from dace import SDFG, dtypes, properties, symbolic
from dace.frontend.operations import detect_reduction_type
from dace.libraries.standard.block_reduce import (
    BLOCK_COLLECTIVE_THREADS,
    add_block_lane_map,
    stride_over_lanes,
)
from dace.memlet import Memlet
from dace.sdfg import nodes
from dace.sdfg.state import SDFGState, SymbolResolver
from dace.transformation import helpers as xfh
from dace.transformation import pass_pipeline as ppl
from dace.transformation.dataflow.map_fusion_helper import scope_accesses
from dace.transformation.passes.analysis.owner_axes import (
    injective_scatters,
    owned_by_iteration,
    reduction_output_params,
)
from dace.transformation.passes.gpu_specialization.block_tile_kernels import (
    BLOCK_TILE_HINT,
    is_kernel,
    lane_strided_hint,
)
from dace.transformation.passes.gpu_specialization.fission_imperfect_kernels import (
    FissionImperfectKernels,
    proven_by_a_branch,
)
from dace.transformation.passes.gpu_specialization.resident_blocks import DeviceLimits, device_limits
from dace.transformation.passes.loop_specialization import own_local_transients, version_block
from dace.transformation.passes.split_reduced_axes import split_off_reduced_axes


def owner_axes(
    state: SDFGState, kernel: nodes.MapEntry
) -> tuple[set[str], list[tuple[nodes.NestedSDFG, str, str]]] | None:
    """The axes of ``kernel`` that own every element its write-conflict-resolved outputs update, all of them sums,
    with the other axes reduced and no container both read and written, and its injective scatters
    (:func:`~dace.transformation.passes.analysis.owner_axes.injective_scatters`); ``None`` if there are none."""
    indexing = reduction_output_params(state, kernel)
    if indexing is None:
        return None
    exit_node = state.exit_node(kernel)
    wcr = [e for e in state.in_edges(exit_node) if not e.data.is_empty() and e.data.wcr is not None]
    if any(detect_reduction_type(e.data.wcr) != dtypes.ReductionType.Sum for e in wcr):
        return None
    # A non-WCR output indexed by a reduced axis loses its parallelism if that axis is serialized per owner thread.
    reduced = set(kernel.map.params) - indexing
    if any(
        e.data.wcr is None and not e.data.is_empty() and ({str(s) for s in e.data.subset.free_symbols} & reduced)
        for e in state.in_edges(exit_node)
    ):
        return None
    scatters = injective_scatters(state, kernel, indexing)
    scattered = {name for _, _, name in scatters}
    owners = sorted(indexing)
    ranges = dict(zip(kernel.map.params, kernel.map.range.ndrange()))
    if not all(
        owned_by_iteration(e.data.get_dst_subset(e, state), owners, ranges, allow_slice=True)
        or (e.data.dynamic and e.data.data in scattered)
        for e in wcr
    ):
        return None
    reads, writes = scope_accesses(state, kernel, state.exit_node(kernel))
    read, written = {name for name, _ in reads}, {name for name, _ in writes}
    if None in read or None in written or read & written:
        return None
    return indexing, scatters


def too_few_owners(count: Any, facts: symbolic.Facts, limits: list[DeviceLimits]) -> bool:
    """Whether ``count`` owner iterations provably leave the device's resident threads idle."""
    if symbolic.is_small_extent(count, facts):
        return True
    upper = symbolic.numeric_bounds(sympy.sympify(count))[1] if symbolic.issymbolic(count) else count
    if upper is None:
        return False
    limits[:] = limits or [device_limits()]
    return upper < limits[0].resident_threads


@properties.make_properties
class OwnerAxesToThreads(ppl.Pass):
    """Split the reduced axes off every kernel whose threads can own its accumulations (module docstring)."""

    CATEGORY: str = "Device Specialization"

    tile_programs = properties.Property(
        dtype=bool,
        default=False,
        desc="The kernels are tile programs: a thread block's collective (``gpucub::BlockReduce``) has no tile form, "
        "so a wide reduction stays a per-owner loop.",
    )

    def modifies(self) -> ppl.Modifies:
        return (
            ppl.Modifies.Scopes
            | ppl.Modifies.Nodes
            | ppl.Modifies.Edges
            | ppl.Modifies.Memlets
            | ppl.Modifies.Descriptors
        )

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, _pipeline_results: dict[str, Any]) -> int | None:
        """:returns: how many kernels were split, fissioned or reduced-axis split, or ``None`` if none were."""
        # Offload has fixed the kernels' layouts and real access strides: a zero fill beside a strided fold splits off
        # before the owner axes become the kernel's threads.
        fissioned = FissionImperfectKernels().apply_pass(sdfg, {}) or 0
        limits: list[DeviceLimits] = []  # asked for at the first kernel whose owner extent has a bound, once
        split = 0
        for nested in list(sdfg.all_sdfgs_recursive()):
            for state in nested.states():
                split += self.split_kernels(nested, state, limits)
        return fissioned + split or None

    def split_kernels(self, sdfg: SDFG, state: SDFGState, limits: list[DeviceLimits]) -> int:
        """Split the kernels of ``state``, versioned on the counts that choose between a thread and a block per owner
        where only the run knows them.

        :returns: how many kernels were split."""
        found = {}
        for node in state.nodes():
            if isinstance(node, nodes.MapEntry) and is_kernel(state, node):
                split = self.owned(state, node, limits)
                if split is not None:
                    found[state.node_id(node)] = (*split, self.block_test(state, node, *split, limits))
        condition = " and ".join(dict.fromkeys(test for _, _, test in found.values() if isinstance(test, str)))
        arms = [(state, False)]
        if condition and proven_by_a_branch(state, condition):
            arms = [(state, True)]
        elif condition:
            threads = copy.deepcopy(state)
            own_local_transients(state, [threads])
            version_block(
                state,
                f"{state.label}_by_owners",
                (condition, state, f"{state.label}_block_per_owner"),
                (None, threads, f"{state.label}_thread_per_owner"),
            )
            sdfg.root_sdfg.reset_cfg_list()
            arms = [(state, True), (threads, False)]
        for version, undecided in arms:
            kernels = [(version.node(node_id), *split) for node_id, split in found.items()]
            for kernel, owners, _, test in kernels:
                scatters = injective_scatters(version, kernel, owners)
                self.split(version, kernel, owners, scatters, undecided if isinstance(test, str) else test)
        return len(found)

    def owned(
        self, state: SDFGState, kernel: nodes.MapEntry, limits: list[DeviceLimits]
    ) -> tuple[set[str], list[tuple[nodes.NestedSDFG, str, str]]] | None:
        """The owner axes and injective scatters of a ``kernel`` to split, or ``None`` for one that stays."""
        # Cheapest first: an accumulation leaves the kernel, whose block nothing decided yet
        if not any(e.data.wcr is not None for e in state.in_edges(state.exit_node(kernel))):
            return None
        if kernel.map.gpu_block_size is not None or kernel.map.collapse > 1:
            return None
        if xfh.gpu_map_has_explicit_threadblocks(state, kernel):
            return None
        found = owner_axes(state, kernel)
        if found is None:
            return None
        count, _ = owner_counts(kernel, found[0])
        if too_few_owners(count, SymbolResolver().facts_at(state, kernel), limits):
            return None
        return found

    def block_test(
        self,
        state: SDFGState,
        kernel: nodes.MapEntry,
        owners: set[str],
        scatters: list[tuple[nodes.NestedSDFG, str, str]],
        limits: list[DeviceLimits],
    ) -> bool | str:
        """Whether a block per owner of ``kernel`` pays: the owners alone do not fill the device, and the sum of each
        fills a block. A condition for the run where the sizes do not decide it."""
        if self.tile_programs or scatters or not single_elements(state, kernel):
            return False
        facts = SymbolResolver().facts_at(state, kernel)
        count, summed = owner_counts(kernel, owners)
        wide = at_least(summed, BLOCK_COLLECTIVE_THREADS, facts)
        if wide is False:
            return False
        limits[:] = limits or [device_limits()]
        resident = limits[0].resident_threads
        full = at_least(count, resident, facts)
        if full is True:
            return False
        tests = [f"({symbolic.symstr(count)}) < {resident}"] if full is None else []
        tests += [f"({symbolic.symstr(summed)}) >= {BLOCK_COLLECTIVE_THREADS}"] if wide is None else []
        return " and ".join(tests) or True

    def split(
        self,
        state: SDFGState,
        kernel: nodes.MapEntry,
        owners: set[str],
        scatters: list[tuple[nodes.NestedSDFG, str, str]],
        by_block: bool,
    ) -> None:
        """Move the reduced axes of ``kernel`` into a loop of each owner's thread, or of its block (``by_block``)."""
        names = {e.data.data for e in state.in_edges(state.exit_node(kernel)) if e.data.wcr is not None}
        split_off_reduced_axes(state, kernel, owners, scatters)
        # One thread runs every update of its elements, through the reduced loop and the kernel's exit. Not the edges
        # out of the reduced loop's exit: marked, they would read as distinct per reduced iteration, which they are not
        exit_node = state.exit_node(kernel)
        for edge in state.scope_subgraph(kernel, include_entry=False).edges() + state.out_edges(exit_node):
            reduced_exit = isinstance(edge.src, nodes.MapExit) and edge.src is not exit_node
            if edge.data.wcr is not None and edge.data.data in names and not reduced_exit:
                edge.data.wcr_nonatomic = True
            if isinstance(edge.src, nodes.NestedSDFG) and edge.data.wcr is not None and edge.data.data in names:
                mark_nested_wcr_nonatomic(edge.src.sdfg, edge.src_conn)
        if by_block:
            reduce_across_block(state, kernel)


def mark_nested_wcr_nonatomic(sdfg: SDFG, conn: str | None) -> None:
    """Mark WCR edges writing ``conn`` inside ``sdfg`` (and nested SDFGs beneath it) as non-atomic."""
    if conn is None:
        return
    for inner in sdfg.states():
        for edge in inner.edges():
            if edge.data.wcr is not None and edge.data.data == conn:
                edge.data.wcr_nonatomic = True
                if isinstance(edge.src, nodes.NestedSDFG):
                    mark_nested_wcr_nonatomic(edge.src.sdfg, edge.src_conn)


def owner_counts(kernel: nodes.MapEntry, owners: set[str]) -> tuple[Any, Any]:
    """How many owner iterations ``kernel`` has, and how many reduced ones each of them sums over."""
    sizes = dict(zip(kernel.map.params, (sympy.sympify(size) for size in kernel.map.range.size()), strict=True))
    count = sympy.Mul(*(size for param, size in sizes.items() if param in owners))
    return count, sympy.Mul(*(size for param, size in sizes.items() if param not in owners))


def at_least(size: Any, limit: int, facts: symbolic.Facts) -> bool | None:
    """Whether ``size``, a product of extents, reaches ``limit``; ``None`` where only the run knows."""
    if not symbolic.issymbolic(size):
        return bool(size >= limit)
    if all(factor.is_number or symbolic.is_small_extent(factor, facts) for factor in sympy.Mul.make_args(size)):
        return False
    lower, upper = symbolic.numeric_bounds(size)
    if lower is not None and lower >= limit:
        return True
    return False if upper is not None and upper < limit else None


def single_elements(state: SDFGState, kernel: nodes.MapEntry) -> bool:
    """Whether every output of ``kernel`` is an accumulation into one element per owner iteration, at a static index.
    Another output (the reduced operand stored too) would not leave through the lanes of a block."""
    return all(
        e.data.wcr is not None and not e.data.dynamic and e.data.subset.num_elements() == 1
        for e in state.in_edges(state.exit_node(kernel))
        if not e.data.is_empty()
    )


def reduce_across_block(state: SDFGState, kernel: nodes.MapEntry) -> bool:
    """Run the reduced loop of a split ``kernel`` (one register accumulator per output, the loop between them) on
    the lanes of one block per owner iteration: each lane folds a strided share into its own accumulator, the block
    folds the lanes' partials (``gpucub::BlockReduce``), and lane 0 adds the total to the owned element. The owner
    axes become the blocks, so no two blocks update one element. ``False`` leaves ``kernel`` as split."""
    exit_node = state.exit_node(kernel)
    inner = [n for n in state.scope_children()[kernel] if isinstance(n, nodes.MapEntry)]
    if len(inner) != 1:
        return False
    inner_exit = state.exit_node(inner[0])
    results = [e for e in state.in_edges(exit_node) if e.data.wcr is not None]
    sdfg = state.sdfg
    for edge in results:
        acc = edge.src
        if not (
            isinstance(acc, nodes.AccessNode)
            and sdfg.arrays[acc.data].storage is dtypes.StorageType.Register
            and any(e.src is inner_exit for e in state.in_edges(acc))
        ):
            return False
    lanes, lanes_exit = add_block_lane_map(state, f"{kernel.map.label}_lanes")
    route_into(state, kernel, lanes)
    stride_over_lanes(state, inner[0], lanes.map.params[0])
    # The comments say what the code does: the block's lanes split one owner iteration, each into its own partial
    lanes.specialization_hint = BLOCK_TILE_HINT
    inner[0].specialization_hint = lane_strided_hint(state, inner[0])
    lane = lanes.map.params[0]
    width = lanes.map.range.num_elements()
    for edge in results:
        acc = edge.src
        # Each lane leaves its partial in its own slot; the Reduce folds the slots onto the owned element
        partials, _ = sdfg.add_array(
            f"{acc.data}_partials",
            [width],
            sdfg.arrays[acc.data].dtype,
            storage=dtypes.StorageType.GPU_Shared,
            transient=True,
            find_new_name=True,
        )
        slots = state.add_access(partials)
        state.remove_edge(edge)
        conn = f"{partials}"
        lanes_exit.add_in_connector(f"IN_{conn}")
        lanes_exit.add_out_connector(f"OUT_{conn}")
        whole = Memlet.from_array(acc.data, sdfg.arrays[acc.data]).subset
        state.add_edge(lanes_exit, f"OUT_{conn}", slots, None, Memlet.from_array(partials, sdfg.arrays[partials]))
        state.add_edge(acc, None, lanes_exit, f"IN_{conn}", Memlet(data=partials, subset=str(lane), other_subset=whole))
        # No identity: the fold starts from the element (``Reduce.folds_onto_output``)
        fold = state.add_reduce(edge.data.wcr, None, None)
        state.add_edge(slots, None, fold, "_in", Memlet.from_array(partials, sdfg.arrays[partials]))
        # One element of as many dimensions as the accumulated subset (``single_elements``)
        state.add_edge(
            fold, "_out", exit_node, edge.dst_conn, Memlet(data=edge.data.data, subset=copy.deepcopy(edge.data.subset))
        )
        # One block per owner iteration is the element's one writer: a plain update, past the kernel too
        for out in state.out_edges_by_connector(exit_node, edge.dst_conn.replace("IN_", "OUT_", 1)):
            for path_edge in state.memlet_tree(out):
                path_edge.data.wcr, path_edge.data.wcr_nonatomic = None, False
    return True


def route_into(state: SDFGState, entry: nodes.MapEntry, inner: nodes.MapEntry) -> None:
    """Pass every edge from ``entry`` into its scope through the nested scope entry ``inner``."""
    for edge in list(state.out_edges(entry)):
        state.remove_edge(edge)
        if edge.src_conn is None:
            state.add_nedge(entry, inner, Memlet())
            state.add_edge(inner, None, edge.dst, edge.dst_conn, edge.data)
            continue
        name = edge.src_conn.removeprefix("OUT_")
        if f"IN_{name}" not in inner.in_connectors:
            inner.add_in_connector(f"IN_{name}")
            inner.add_out_connector(f"OUT_{name}")
            state.add_edge(entry, edge.src_conn, inner, f"IN_{name}", copy.deepcopy(edge.data))
        state.add_edge(inner, f"OUT_{name}", edge.dst, edge.dst_conn, edge.data)


__all__ = ["OwnerAxesToThreads", "owner_axes"]
