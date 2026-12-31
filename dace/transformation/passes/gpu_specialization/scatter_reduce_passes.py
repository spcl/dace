# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The passes of :class:`~dace.libraries.standard.nodes.scatter_reduce.ScatterReduce`, in the order they run:

* :class:`LiftScatterToScatterReduce` replaces each GPU kernel with a scatter reduction by the node, and
  :class:`LiftCPUScatterToScatterReduce` each top-level parallel CPU map.
* :class:`SpecializeScatterReduce` picks the implementation of each node: on the CPU a copy per thread where the
  thread makes at least ``UPDATES_PER_COPIED_ELEMENT`` updates per element of it, a whole one where that is known ahead
  of the map; on the GPU by the size of its targets, a copy per warp in shared memory when the copies of all warps of a
  block fit ``SHARED_PRIVATE_ELEMENTS``, else a copy of the targets in shared memory when they hold at
  most ``SHARED_PRIVATE_ELEMENTS`` elements, in global memory when at most ``GLOBAL_PRIVATE_ELEMENTS`` and a
  block covers many more writes than they have elements, else the atomics. Targets of a size known at run time get one
  version of the node per implementation their size allows.
* :class:`ExpandScatterReduce` expands the nodes into plain SDFG nodes.
"""

import copy
import math
from typing import Any

from dace import SDFG, dtypes, properties, symbolic
from dace.codegen.common import gpu_warp_size
from dace.libraries.standard.block_reduce import enclosing_maps
from dace.libraries.standard.nodes.scatter_reduce import ScatterReduce
from dace.libraries.standard.nodes.state_scan import declare_thread_count
from dace.libraries.tileops.nodes.tile_scatter import TileScatter
from dace.sdfg import nodes
from dace.sdfg.construction_utils import copy_state_contents
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion, SDFGState
from dace.transformation import helpers
from dace.transformation import pass_pipeline as ppl
from dace.transformation.interstate.sdfg_nesting import InlineSDFG
from dace.transformation.passes.analysis import block_private_scatter as bps
from dace.transformation.passes.analysis import scatter_privatization
from dace.transformation.passes.analysis.owner_axes import rows_owned
from dace.transformation.passes.analysis.scatter_reductions import (
    PRIVATIZABLE_OPS,
    one_element,
    scatter_reductions,
)
from dace.transformation.passes.cpu_specialization import range_private_scatter
from dace.transformation.passes.cpu_specialization.thread_private_scatter import (
    CPU_PARALLEL,
    find_parallel_map,
    one_thread_needs_no_copy,
    split_updates_by_team,
)
from dace.transformation.passes.gpu_specialization import scatter_reduce_lowering as lowering
from dace.transformation.passes.gpu_specialization.coarsen_scatter_kernels import COVERAGE
from dace.transformation.passes.gpu_specialization.grid_stride_kernels import as_int
from dace.transformation.passes.gpu_specialization.resident_blocks import device_limits
from dace.transformation.passes.loop_specialization import own_local_transients

ATOMICS = "atomics"
SHARED = "block_private_shared"
GLOBAL = "block_private_global"
THREAD_PRIVATE = "thread_private"
RANGE_PRIVATE = "range_private"
WARP = "warp_private"


def warps_of(shape: lowering.KernelShape) -> int:
    """The warps of a block of the kernel of ``shape``."""
    return -(-shape.threads // gpu_warp_size())


def is_walk(shape: lowering.KernelShape, memlet) -> bool:
    """Whether ``memlet`` is indexed by a parameter of the device map of a kernel that is not yet grid-strided: the
    grid-stride tiling turns that parameter into the walk of one block, which then folds many elements."""
    return not shape.strided and any(str(sym) in shape.entry.map.params for sym in memlet.subset.free_symbols)


def scatter_targets(shape: lowering.KernelShape) -> list[str]:
    """The arrays the kernel of ``shape`` reduces into at an index its threads of a block pick differently, or that a
    block walks over (:func:`is_walk`), and a private copy per block can take. A walked array that fits shared memory
    is no scatter: its element is block-invariant and folds as a tree reduction."""
    state, sdfg = shape.state, shape.state.sdfg
    lanes_exit = state.exit_node(shape.lanes)
    targets: list[str] = []
    for edge in state.in_edges(lanes_exit):
        name = edge.data.data
        if edge.data.wcr is None or not name or name in targets:
            continue
        desc = sdfg.arrays[name]
        if isinstance(desc.dtype, dtypes.vector) or not bps.packed(desc):
            continue
        if any(
            out.dst is not state.exit_node(shape.entry) for out in state.out_edges(lanes_exit) if out.data.data == name
        ):
            continue
        scatter = bps.is_scatter(state, shape.lanes, edge.data, shape.dims)
        if not scatter:
            size = desc.total_size
            if not is_walk(shape, edge.data) or (
                not symbolic.issymbolic(size, sdfg.constants)
                and int(size) <= scatter_privatization.SHARED_PRIVATE_ELEMENTS
            ):
                continue
        if bps.block_private_target(sdfg, state, shape.lanes, name, desc):
            targets.append(name)
    return targets


@properties.make_properties
class LiftScatterToScatterReduce(ppl.Pass):
    """Replace every GPU kernel with a scatter reduction by a :class:`ScatterReduce` holding it (module docstring)."""

    CATEGORY: str = "Device Specialization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes | ppl.Modifies.Edges | ppl.Modifies.Descriptors

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """:returns: The number of kernels lifted, or ``None`` if none."""
        kernels = [
            (n, s)
            for n, s in sdfg.all_nodes_recursive()
            if isinstance(n, nodes.MapEntry) and n.map.schedule == dtypes.ScheduleType.GPU_Device
        ]
        count = sum(self.lift(state, entry) for entry, state in kernels)
        return count or None

    def lift(self, state: SDFGState, entry: nodes.MapEntry) -> int:
        # Cheapest first: a reduction leaves the kernel
        if not any(e.data.wcr is not None and e.data.data for e in state.in_edges(state.exit_node(entry))):
            return 0
        shape = lowering.kernel_shape(state, entry)
        targets = [] if shape is None else scatter_targets(shape)
        if not targets:
            return 0
        lift_scope(state, entry, targets)
        return 1


def runs_on_threads(state: SDFGState, entry: nodes.MapEntry) -> bool:
    """Whether the CPU map ``entry`` shares its iterations out among threads: its schedule is not ``Sequential`` and
    every map enclosing it is, across nested SDFGs too. A map inside a parallel one runs on the one thread of its outer
    iteration, and one inside a team shares out over that team: a second team around it would run all its iterations
    on every thread of the first."""
    return entry.map.schedule != dtypes.ScheduleType.Sequential and all(
        scope.map.schedule == dtypes.ScheduleType.Sequential for scope in enclosing_maps(entry, state)
    )


def cpu_scatter_targets(state: SDFGState, entry: nodes.MapEntry) -> list[str]:
    """The arrays the parallel CPU map ``entry`` folds into that a copy per thread can take: one operator with an
    identity, an array with no start offset the map does not read, of a size no enclosing map grows."""
    if not runs_on_threads(state, entry):
        return []
    sdfg = state.sdfg
    return [
        name
        for name, redtype in scatter_reductions(state, entry).items()
        if redtype in PRIVATIZABLE_OPS
        and scatter_privatization.plain_array(sdfg.arrays[name])
        # One element folds through an OpenMP reduction clause, as a scalar does
        and not one_element(state, entry, name)
        and not rows_owned(state, entry, name)
    ]


def lift_scope(state: SDFGState, entry: nodes.MapEntry, targets: list[str]) -> ScatterReduce:
    """Replace the scope of ``entry`` by a :class:`ScatterReduce` holding it, reducing into ``targets``."""
    sdfg = state.sdfg
    nested = helpers.nest_state_subgraph(sdfg, state, state.scope_subgraph(entry))
    # The connector of each target: the scope's boundary names it as the array it was nested over
    connectors = list(
        dict.fromkeys(
            edge.src_conn for target in targets for edge in state.out_edges(nested) if edge.data.data == target
        )
    )
    body = nested.sdfg
    if any(key != str(value) for key, value in nested.symbol_mapping.items()):
        raise NotImplementedError(f"The map {entry.label} is nested over renamed symbols: {nested.symbol_mapping}")
    body.parent = body.parent_sdfg = body.parent_nsdfg_node = None
    body.reset_cfg_list()
    node = ScatterReduce(entry.label, body, connectors, dict(nested.in_connectors), dict(nested.out_connectors))
    state.add_node(node)
    for edge in state.in_edges(nested):
        state.add_edge(edge.src, edge.src_conn, node, edge.dst_conn, edge.data)
    for edge in state.out_edges(nested):
        state.add_edge(node, edge.src_conn, edge.dst, edge.dst_conn, edge.data)
    state.remove_node(nested)
    return node


def on_cpu(body: SDFG) -> bool:
    """Whether the scatter ``body`` holds a parallel CPU map, else a GPU kernel; raises if it holds neither."""
    try:
        lowering.find_kernel(body)
        return False
    except ValueError:
        find_parallel_map(body)
        return True


@properties.make_properties
class LiftCPUScatterToScatterReduce(ppl.Pass):
    """Replace every top-level parallel CPU map with a scatter reduction a copy per thread can take by a
    :class:`ScatterReduce` holding it."""

    CATEGORY: str = "CPU Specialization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes | ppl.Modifies.Edges | ppl.Modifies.Descriptors

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """:returns: The number of maps lifted, or ``None`` if none."""
        # Collected before any lift, which moves the maps it encloses out of their state: none of those runs on
        # threads, so none is collected
        maps = [
            (n, s)
            for n, s in sdfg.all_nodes_recursive()
            if isinstance(n, nodes.MapEntry) and n.map.schedule in CPU_PARALLEL and runs_on_threads(s, n)
        ]
        count = 0
        for entry, state in maps:
            targets = cpu_scatter_targets(state, entry)
            if targets:
                lift_scope(state, entry, targets)
                count += 1
        return count or None


def known_updates(state: SDFGState, entry: nodes.MapEntry, name: str) -> Any | None:
    """The elements of ``name`` all iterations of the CPU map ``entry`` update, a guarded update counted as one, or
    ``None`` where a loop or map in a nested SDFG of its body repeats an update."""
    total = 0
    for root in state.in_edges(state.exit_node(entry)):
        if root.data.data != name:
            continue
        for leaf in state.memlet_tree(root).leaves():
            count = 1
            if isinstance(leaf.src, nodes.NestedSDFG):
                inner = leaf.src.sdfg
                if any(isinstance(region, LoopRegion) for region in inner.all_control_flow_regions(recursive=True)):
                    return None
                if any(isinstance(node, nodes.MapEntry) for node, unused_parent in inner.all_nodes_recursive()):
                    return None
            elif isinstance(leaf.src, TileScatter):
                count = math.prod(leaf.src.widths)
            for edge in state.memlet_path(leaf):
                if isinstance(edge.dst, nodes.MapExit):
                    count *= edge.dst.map.range.num_elements()
            total += count
    parameters = {str(param) for node in state.nodes() if isinstance(node, nodes.MapEntry) for param in node.map.params}
    # An inner range that moves with an outer parameter has no count ahead of the map
    return None if parameters & {str(s) for s in symbolic.as_expr(total).free_symbols} else total


def by_capacity(sizes: list, candidates: list[tuple[str, int]]) -> list[tuple[str, str]]:
    """The ``(implementation, condition)`` of each of ``candidates``, an implementation and the largest size it holds,
    that may hold all of ``sizes``: the condition checks the symbolic ones at run time."""
    versions = []
    for implementation, capacity in candidates:
        # A capacity of nothing turns the implementation off
        if capacity <= 0:
            continue
        if any(not symbolic.issymbolic(size) and int(size) > capacity for size in sizes):
            continue
        checks = [f"{symbolic.symstr(size)} <= {capacity}" for size in sizes if symbolic.issymbolic(size)]
        versions.append((implementation, " and ".join(checks)))
    return versions


@properties.make_properties
class SpecializeScatterReduce(ppl.Pass):
    """Set the implementation of every :class:`ScatterReduce` by the size of its targets (module docstring)."""

    CATEGORY: str = "Device Specialization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes | ppl.Modifies.States | ppl.Modifies.Edges

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """:returns: The number of nodes specialized, or ``None`` if none."""
        count = 0
        while True:
            pending = next(
                (
                    (node, state)
                    for node, state in sdfg.all_nodes_recursive()
                    if isinstance(node, ScatterReduce) and node.implementation is None
                ),
                None,
            )
            if pending is None:
                break
            self.specialize(*pending)
            count += 1
        if count:
            sdfg.reset_cfg_list()
        return count or None

    def specialize(self, node: ScatterReduce, state: SDFGState) -> None:
        body = node.body
        if on_cpu(body):
            self.specialize_cpu(node, state)
            return
        shape = lowering.kernel_shape(*lowering.find_kernel(body))
        if shape is None:
            raise ValueError(f"The kernel of {node.label} has no thread-block map of known size")
        sizes = [body.arrays[target].total_size for target in node.targets]
        shared_possible = all(
            bps.is_scatter(shape.state, shape.lanes, edge.data, shape.dims)
            for edge in shape.state.in_edges(shape.state.exit_node(shape.lanes))
            if edge.data.data in node.targets
        )
        symbolic_sizes = [size for size in sizes if symbolic.issymbolic(size, state.sdfg.constants)]
        global_possible = lowering.global_unsupported(shape) is None
        if not symbolic_sizes:
            node.implementation = self.by_size(
                shape, max(int(size) for size in sizes), global_possible, shared_possible
            )
            return
        self.version(node, state, sizes, global_possible, shared_possible)

    def specialize_cpu(self, node: ScatterReduce, state: SDFGState) -> None:
        """A copy of the whole target per thread where it is small and the thread makes at least
        ``UPDATES_PER_COPIED_ELEMENT`` updates per element of it; else each thread decides over the rows it writes, or
        all take the atomics where the map allows no pre-pass for that."""
        body = node.body
        scatter, entry = find_parallel_map(body)
        descs = {target: body.arrays[target] for target in node.targets}
        supported = range_private_scatter.range_unsupported(body, list(descs)) is None
        last = RANGE_PRIVATE if supported else ATOMICS
        # A team the map fixes has as many threads; else the thread count is known at run time
        threads = helpers.fixed_thread_count(entry.map) or symbolic.NUM_THREADS_SYMBOL
        if not helpers.fixed_thread_count(entry.map):
            declare_thread_count(state.sdfg)
        versions = []
        if not any(scatter_privatization.accumulator_scales_with_map(desc, entry) for desc in descs.values()):
            sizes = [desc.total_size * desc.dtype.bytes for desc in descs.values()]
            updates = {target: known_updates(scatter, entry, target) for target in descs}
            whole = by_capacity(sizes, [(THREAD_PRIVATE, scatter_privatization.THREAD_PRIVATE_BYTES)])
            if whole and not (supported and None in updates.values()):
                [(implementation, small)] = whole
                trips = entry.map.range.num_elements()
                # A target every iteration updates whole needs no check
                checks = [
                    f"{scatter_privatization.UPDATES_PER_COPIED_ELEMENT} * ({symbolic.symstr(desc.total_size)}) * {threads}"
                    f" <= {symbolic.symstr(updates[target])}"
                    for target, desc in descs.items()
                    if updates[target] is not None
                    and not symbolic.simplify(updates[target] - desc.total_size * trips).is_nonnegative
                ]
                condition = " and ".join(filter(None, [small, *checks]))
                if condition and one_thread_needs_no_copy(scatter, entry, list(descs)):
                    # One thread takes no copy: it updates the target itself, without atomics
                    condition = f"{threads} > 1 and {condition}"
                if not condition:
                    node.implementation = implementation
                    return
                versions.append((implementation, condition))
        self.branch(node, state, versions, last)

    def by_size(self, shape: lowering.KernelShape, size: int, global_possible: bool, shared_possible: bool) -> str:
        # The warps of a block contend less than its threads: a copy per warp where they all fit shared memory
        if size * warps_of(shape) <= scatter_privatization.SHARED_PRIVATE_ELEMENTS:
            return WARP if shared_possible else ATOMICS
        if size <= scatter_privatization.SHARED_PRIVATE_ELEMENTS:
            return SHARED if shared_possible else ATOMICS
        if size > scatter_privatization.GLOBAL_PRIVATE_ELEMENTS or not global_possible:
            return ATOMICS
        # A block must cover many more iterations than its slice has elements
        grid = None if shape.strided else as_int(shape.entry.map.range.num_elements())
        blocks = device_limits().resident_blocks(shape.threads)
        if grid is not None and grid * shape.threads < COVERAGE * size * min(blocks, grid):
            return ATOMICS
        return GLOBAL

    def version(
        self, node: ScatterReduce, state: SDFGState, sizes: list, global_possible: bool, shared_possible: bool
    ) -> None:
        """Replace ``state`` by a conditional block of one version per implementation the sizes allow: the first of
        the shared and the global copy whose capacity holds every target, else the atomics."""
        shape = lowering.kernel_shape(*lowering.find_kernel(node.body))
        candidates = []
        if shared_possible:
            candidates.append((WARP, scatter_privatization.SHARED_PRIVATE_ELEMENTS // warps_of(shape)))
            candidates.append((SHARED, scatter_privatization.SHARED_PRIVATE_ELEMENTS))
        if global_possible:
            candidates.append((GLOBAL, scatter_privatization.GLOBAL_PRIVATE_ELEMENTS))
        self.branch(node, state, by_capacity(sizes, candidates), ATOMICS)

    def branch(self, node: ScatterReduce, state: SDFGState, versions: list[tuple[str, str]], last: str) -> None:
        """Replace ``state`` by a conditional block of one version of ``node`` per ``(implementation, condition)`` of
        ``versions``, then ``last`` for every other case."""
        if not versions:
            node.implementation = last
            return
        # Version the scatter alone, not every other node of its state once per version
        if helpers.isolate_nested_sdfg(state, node, test_if_applicable=True):
            state = helpers.isolate_nested_sdfg(state, node)[1]
        cfg = state.parent_graph
        branches = ConditionalBlock(f"{state.label}_{node.label}_versions")
        cfg.add_node(branches, is_start_block=cfg.start_block is state)
        for edge in cfg.in_edges(state):
            cfg.add_edge(edge.src, branches, copy.deepcopy(edge.data))
        for edge in cfg.out_edges(state):
            cfg.add_edge(branches, edge.dst, copy.deepcopy(edge.data))
        first, *others = [
            self.add_version(branches, state, node, implementation, condition)
            for implementation, condition in [*versions, (last, None)]
        ]
        cfg.remove_node(state)
        own_local_transients(first, others)

    def add_version(
        self,
        branches: ConditionalBlock,
        state: SDFGState,
        node: ScatterReduce,
        implementation: str,
        condition: str | None,
    ) -> SDFGState:
        """:returns: The state of the version, a copy of ``state``."""
        region = ControlFlowRegion(f"{state.label}_{implementation}")
        branches.add_branch(condition, region)
        copied = region.add_state(f"{state.label}_{implementation}", is_start_block=True)
        copy_state_contents(state, copied)[node].implementation = implementation
        return copied


@properties.make_properties
class ExpandScatterReduce(ppl.Pass):
    """Expand every :class:`ScatterReduce` into the SDFG nodes of its implementation. The atomics keep the kernel as it
    was before the lift: the node is replaced by its kernel inlined."""

    CATEGORY: str = "Device Specialization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes | ppl.Modifies.Edges | ppl.Modifies.Descriptors | ppl.Modifies.Scopes

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """:returns: The number of nodes expanded, or ``None`` if none."""
        scatters = [(node, state) for node, state in sdfg.all_nodes_recursive() if isinstance(node, ScatterReduce)]
        for node, state in scatters:
            if node.implementation == ATOMICS:
                self.inline(node, state)
        sdfg.expand_library_nodes(predicate=lambda node: isinstance(node, ScatterReduce))
        return len(scatters) or None

    def inline(self, node: ScatterReduce, state: SDFGState) -> None:
        """Replace ``node`` by the kernel it holds, in ``state``."""
        body = copy.deepcopy(node.body)
        scatter, entry = find_parallel_map(body) if on_cpu(body) else (None, None)
        # A team of a size the map fixes can have more threads than the program
        if entry is not None and not helpers.fixed_thread_count(entry.map):
            for target in node.targets:
                split_updates_by_team(scatter, target)
        symbols = node.free_symbols | (body.free_symbols & {symbolic.NUM_THREADS_SYMBOL})
        nested = state.add_nested_sdfg(
            body,
            dict(node.in_connectors),
            dict(node.out_connectors),
            symbol_mapping={symbol: symbol for symbol in sorted(symbols)},
            name=node.label,
        )
        for edge in state.in_edges(node):
            state.add_edge(edge.src, edge.src_conn, nested, edge.dst_conn, edge.data)
        for edge in state.out_edges(node):
            state.add_edge(nested, edge.src_conn, edge.dst, edge.dst_conn, edge.data)
        state.remove_node(node)
        if not InlineSDFG.can_be_applied_to(state.sdfg, nested_sdfg=nested):
            raise NotImplementedError(f"The kernel of {node.label} cannot be inlined back into its state")
        InlineSDFG.apply_to(state.sdfg, nested_sdfg=nested, save=False, annotate=False)


def privatize_cpu_scatters(sdfg: SDFG) -> int | None:
    """Fold every array reduction of a parallel CPU map of ``sdfg`` a copy per thread can take into such copies: lift
    each map to a :class:`ScatterReduce`, choose its implementation, expand it.

    :returns: The number of maps privatized, or ``None`` if none.
    """
    lifted = LiftCPUScatterToScatterReduce().apply_pass(sdfg, {})
    if lifted is not None:
        SpecializeScatterReduce().apply_pass(sdfg, {})
        ExpandScatterReduce().apply_pass(sdfg, {})
    return lifted


__all__ = [
    "privatize_cpu_scatters",
    "LiftScatterToScatterReduce",
    "LiftCPUScatterToScatterReduce",
    "SpecializeScatterReduce",
    "ExpandScatterReduce",
]
