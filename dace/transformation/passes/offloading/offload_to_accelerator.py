# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Decide accelerator placement, propagate wanted CPU/GPU locations, then insert copies where they change."""

from collections import deque
from collections.abc import MutableSet
from collections.abc import Set as AbstractSet
from copy import deepcopy
from typing import Any

from ordered_set import OrderedSet

from dace import Memlet, data, dtypes, properties, subsets, symbolic
from dace import graphlib as nx
from dace.config import Config
from dace.libraries.standard.helper import GPU_RESIDENT_STORAGES
from dace.optionals import required
from dace.sdfg import SDFG, nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import MultiConnectorEdge, SubgraphView
from dace.sdfg.memlet_utils import can_memlet_be_turned_into_a_map, memlet_to_map
from dace.sdfg.propagation import propagate_memlet
from dace.sdfg.scope import is_devicelevel_gpu
from dace.sdfg.state import (
    AbstractControlFlowRegion,
    BreakBlock,
    ConditionalBlock,
    ContinueBlock,
    ControlFlowBlock,
    ControlFlowRegion,
    LoopRegion,
    ReturnBlock,
    SDFGState,
    SymbolResolver,
    is_read,
    is_written,
)
from dace.symbolic_facts import is_small_extent
from dace.transformation import pass_pipeline as ppl
from dace.transformation.dataflow import MapCollapse, MapFission, TrivialMapElimination
from dace.transformation.helpers import (
    gpu_map_has_explicit_threadblocks,
    isolate_nested_sdfg,
    nest_sdfg_subgraph,
    nest_state_subgraph,
)
from dace.transformation.interstate.map_loop_interchange import isolate_map
from dace.transformation.interstate.sdfg_nesting import InlineSDFG
from dace.transformation.passes import FuseMaps
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.analysis.analysis import has_wcr_in_edge, writes_whole_array
from dace.transformation.passes.analysis.loop_analysis import enclosing_loops
from dace.transformation.passes.canonicalize.guards import hoist_map_invariant_guards, move_guards_into_maps
from dace.transformation.passes.canonicalize.require_structured_control_flow import require_structured_control_flow
from dace.transformation.passes.constant_tables import ConstantTables
from dace.transformation.passes.cpu_specialization.decide_cpu_parallel_axes import (
    data_derived,
    sequential_reason,
    short_loop,
)
from dace.transformation.passes.gpu_specialization.contiguous_axis_to_threads import (
    isolate_short_reduced_axes,
    isolate_small_map_axes,
)
from dace.transformation.passes.length_one_array_scalar_conversion import (
    ConvertLengthOneArraysToScalars,
    ConvertScalarsToLengthOneArrays,
)
from dace.transformation.passes.offloading.host_maps import (
    HostMapSpec,
    host_maps,
    is_fallback_loop,
    maps_pinned_by_host_loops,
)
from dace.transformation.passes.offloading.offloading_helpers import (
    add_fallthrough_branches,
    callback_symbol_names,
    enclosing_kernel,
    get_data_used_by_incoming_access_nodes,
    get_data_used_by_outgoing_access_nodes,
    get_new_map_identifiers,
    get_schedule,
    has_GPU_schedule,
    is_array,
    is_array_stored_on_GPU,
    is_callback_tasklet,
    is_length1_array,
    is_scalar,
    is_stream,
    is_view,
    link_early_returns,
    outermost_kernel,
    register_kernel_local_transients,
    remove_empty_fallthrough_branches,
    remove_empty_return_entries,
    separate_early_returns,
    traverse_IR,
    traverse_same_level,
)
from dace.transformation.passes.offloading.offloading_ir_node import OffloadingIRNode
from dace.transformation.passes.offloading.taskloop import (
    encloses_device_wide_libnode,
    is_device_wide_libnode,
    is_fixed_size_host_call,
    sdfg_only_launches,
    taskloop_maps,
)
from dace.transformation.passes.simplification.control_flow_raising import ControlFlowRaising


def holds_fallback_loop(region: ControlFlowRegion) -> bool:
    """Whether a sequential fallback loop (:func:`is_fallback_loop`) sits at the top level of ``region``."""
    return any(isinstance(block, LoopRegion) and is_fallback_loop(block) for block in region.nodes())


def maps_within(sdfg: SDFG, outer: AbstractSet[nodes.MapEntry]) -> OrderedSet[nodes.MapEntry]:
    """The maps ``outer`` and every map in their scopes, nested SDFGs included."""
    found: OrderedSet[nodes.MapEntry] = OrderedSet()
    for state in (state for nested in sdfg.all_sdfgs_recursive() for state in nested.states()):
        for entry in [node for node in state.nodes() if node in outer]:
            for node in state.scope_subgraph(entry, include_exit=False).nodes():
                if isinstance(node, nodes.MapEntry):
                    found.add(node)
                elif isinstance(node, nodes.NestedSDFG):
                    found |= OrderedSet(n for n, _ in node.sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry))
    return found


def in_sequential_specialization_arm(block) -> bool:
    """Whether ``block`` is inside the sequential arm of a guarded specialization.

    A fallback LoopRegion pinned by ``pinned_by`` is host code owning its own copies; only a top-level
    loop marker counts, not any loop under a conditional.
    """
    current = block
    while current is not None:
        # A branch owns the arm when its top level holds the pinned fallback loop; copy states sit beside it.
        if (
            isinstance(current, ControlFlowRegion)
            and isinstance(current.parent_graph, ConditionalBlock)
            and holds_fallback_loop(current)
        ):
            return True
        current = current.parent_graph
    return False


def is_own_fallback_arm(conditional: ControlFlowBlock | None, block: ControlFlowBlock | None) -> bool:
    """Whether ``block`` sits at the top level of a branch of ``conditional`` holding a pinned fallback loop
    (not merely nested deeper inside that arm)."""
    if not isinstance(conditional, ConditionalBlock) or block is None:
        return False
    return any(block.parent_graph is branch and holds_fallback_loop(branch) for _, branch in conditional.branches)


def runs_on_every_path(block) -> bool:
    """Whether ``block`` runs on every path through its SDFG: no conditional around it, only loops that provably
    iterate, and no conditional edge, break, continue or return on the way."""
    region = block.parent_graph
    while True:
        if not isinstance(region, SDFG) and (
            not isinstance(region, LoopRegion) or not loop_analysis.loop_provably_at_least_one_iteration(region)
        ):
            return False
        if any(not edge.data.is_unconditional() for edge in region.edges()):
            return False
        if any(isinstance(b, (BreakBlock, ContinueBlock, ReturnBlock)) for b in region.all_control_flow_blocks()):
            return False
        if isinstance(region, SDFG):
            return True
        region = region.parent_graph


def runs_in_every_version(block) -> bool:
    """:func:`runs_on_every_path`, or at the top level of the parallel arm of a guarded specialization that does: its
    other arm runs the same loop in order, so no guard of the program decides whether ``block`` runs."""
    arm = block.parent_graph
    conditional = arm.parent_graph if arm is not None else None
    if not isinstance(conditional, ConditionalBlock):
        return runs_on_every_path(block)
    others = [branch for _, branch in conditional.branches if branch is not arm]
    return (
        len(others) == 1
        and holds_fallback_loop(others[0])
        and not holds_fallback_loop(arm)
        and all(edge.data.is_unconditional() for edge in arm.edges())
        and runs_on_every_path(conditional)
    )


def few_trips(loop: LoopRegion, facts: symbolic.Facts) -> bool:
    """Whether ``loop`` runs few trips: a ``SMALL`` or short literal count (:func:`short_loop`), or a segment both
    of whose ends are read from data (a CSR row ``indptr[j]:indptr[j + 1]``)."""
    if short_loop(loop, facts):
        return True
    ends = (loop_analysis.get_init_assignment(loop), loop_analysis.get_loop_end(loop))
    names = [{str(s) for s in symbolic.free_symbols_and_functions(end)} for end in ends if end is not None]
    return len(names) == 2 and all(names) and all(data_derived(loop.sdfg, used) for used in names)


#: Storage of a container that lives in the scope that allocates it, a register or a thread block's shared memory.
SCOPE_LOCAL_STORAGE = (dtypes.StorageType.GPU_Shared, dtypes.StorageType.Register)


@properties.make_properties
class OffloadToAccelerator(ppl.Pass):
    """Move accelerator-capable work to it and insert the copies the placement implies; what
    ``SDFG.apply_gpu_transformations`` runs."""

    CATEGORY: str = "Offload To Accelerator"

    def __init__(self, host_maps: HostMapSpec = None):
        self._host_maps = host_maps
        self._host_map_entries: OrderedSet[nodes.MapEntry] = OrderedSet()
        self._host_pinned: OrderedSet[nodes.MapEntry] = OrderedSet()
        self._host_only_loops: dict = {}
        #: Containers :meth:`place_single_sided_data` duplicated at entry: valid on both sides all run.
        self._read_only_duplicates: OrderedSet = OrderedSet()
        #: Host copies made at entry: they stay on the host in every state
        self._entry_host_copies: OrderedSet[str] = OrderedSet()
        #: The state at entry holding those copies: later copies to the host at entry join it
        self._entry_copy_state: SDFGState | None = None
        #: Entry states of the empty arms :func:`add_fallthrough_branches` gave conditionals without an ``else``.
        self._fallthrough_entries: OrderedSet[SDFGState] = OrderedSet()
        self._taskloops: OrderedSet[nodes.MapEntry] = OrderedSet()
        #: Tasklets that call back into Python: host code that no kernel can hold.
        self._callbacks: OrderedSet[nodes.Node] = OrderedSet()
        #: Signature arrays whose entry value nothing reads, so staging them down is dead work.
        self._no_copy_in_needed: OrderedSet[str] = OrderedSet()
        #: States the current analysis round found touching one container from both sides.
        self._hybrid_states: OrderedSet[SDFGState] = OrderedSet()
        self._cached_scopes: dict[SDFGState, dict] = {}
        self._cached_scope_children: dict[SDFGState, dict] = {}
        self._loop_jump_entries: list[OffloadingIRNode] = []

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self) -> OrderedSet[type[ppl.Pass]]:
        return OrderedSet([ControlFlowRaising])

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> Any | None:
        """Apply offloading to ``sdfg``; return the modified result or ``None`` if nothing changed."""

        # The copy analysis reads each region as a line of blocks; callers run ControlFlowRaising first (depends_on).
        require_structured_control_flow(sdfg, "OffloadToAccelerator")

        self.cache_scopes(sdfg)

        if self.lift_accumulating_copies(sdfg):
            self.cache_scopes(sdfg)

        # Heuristic schedule assignment for maps and library nodes.
        self.find_taskloops(sdfg)
        if self.perform_host_map_accumulations(sdfg):
            self.cache_scopes(sdfg)
        if self.isolate_small_kernel_axes(sdfg):
            self.cache_scopes(sdfg)
        if self.hoist_kernel_guards(sdfg):
            self.cache_scopes(sdfg)
        if self.fission_kernels_over_maps(sdfg):
            self.cache_scopes(sdfg)
        self.assign_schedules(sdfg)
        if self.lift_serial_loops_beside_kernels(sdfg):
            self.cache_scopes(sdfg)
        if self.isolate_callbacks(sdfg):
            self.cache_scopes(sdfg)
        if self.isolate_host_library_nodes(sdfg):
            self.cache_scopes(sdfg)
        if self.read_launch_ranges_on_host(sdfg):
            self.cache_scopes(sdfg)

        # Before placement: the flags state is host code, so what it reads gets a host copy.
        if self.split_off_host_scalar_tasklets(sdfg):
            self.fuse_adjacent_maps(sdfg)
            self.cache_scopes(sdfg)

        # Read before copy placement: staging renames the accesses this inspects.
        self._no_copy_in_needed = self.overwritten_before_any_read(sdfg)

        self.place_single_sided_data(sdfg)
        self.place_and_copy(sdfg)
        self.offload_host_level_bodies(sdfg)
        self.scalarize_locals_of_removed_trivial_maps(sdfg)
        self.refuse_by_value_scalars_the_device_writes(sdfg)
        self.fill_device_constants(sdfg)
        register_kernel_local_transients(sdfg)

        return self.device_resident(sdfg) or None

    def read_launch_ranges_on_host(self, sdfg: SDFG) -> bool:
        """Hoist host-launched kernel range connectors read from data into interstate reads, as a symbol.

        A kernel under a host map keeps its connector since its range may name outer iterators.
        :returns: whether any range was hoisted.
        """
        hoisted = False
        for state, entry in self.kernel_maps(sdfg):
            if self._cached_scopes[state][entry] is not None:
                continue
            owner = state.sdfg
            for connector in [edge.dst_conn for edge in sdutil.dynamic_map_inputs(state, entry)]:
                # The split below moves the map into a state of its own
                state = next(block for block in owner.states() if entry in block.nodes())
                edge = next(edge for edge in state.in_edges(entry) if edge.dst_conn == connector)
                name = edge.data.data
                desc = owner.arrays[name]
                if isinstance(desc, data.Stream) or edge.data.subset.num_elements() != 1:
                    continue
                if self.written_before(state, entry, name):
                    # What writes the data before the kernel runs in a state before the read
                    state = isolate_map(state, entry)
                    edge = next(edge for edge in state.in_edges(entry) if edge.dst_conn == connector)
                    if self.written_before(state, entry, name):
                        continue
                if not isinstance(edge.src, nodes.AccessNode):
                    continue
                symbol = owner.find_new_symbol(connector)
                owner.add_symbol(symbol, desc.dtype)
                state.remove_edge(edge)
                entry.remove_in_connector(connector)
                if state.degree(edge.src) == 0:
                    state.remove_node(edge.src)
                if symbol != connector:
                    state.scope_subgraph(entry).replace(connector, symbol)
                read = name if isinstance(desc, data.Scalar) else f"{name}[{edge.data.subset}]"
                region = state.parent_graph
                region.add_state_before(
                    state, f"range_{symbol}", is_start_block=region.start_block is state, assignments={symbol: read}
                )
                hoisted = True
        return hoisted

    @staticmethod
    def written_before(state: SDFGState, entry: nodes.MapEntry, name: str) -> bool:
        """Whether ``state`` writes ``name`` upstream of ``entry``."""
        upstream = sdutil.find_upstream_nodes(node_to_start=entry, state=state, seen=set())
        return any(
            isinstance(node, nodes.AccessNode) and node.data == name and is_written(state, node) for node in upstream
        )

    def lift_accumulating_copies(self, sdfg: SDFG) -> bool:
        """Turn a top-level WCR copy into a map: transfers do not accumulate; kernels do.

        :returns: whether any state changed.
        """
        lifted = False
        for state in sdfg.states():
            top = self._cached_scope_children[state][None]
            for edge in list(state.edges()):
                if edge.data.wcr is None or edge.data.is_empty() or edge.src not in top or edge.dst not in top:
                    continue
                if can_memlet_be_turned_into_a_map(edge, state, sdfg):
                    memlet_to_map(edge, state, sdfg)
                    lifted = True
        return lifted

    def perform_host_map_accumulations(self, sdfg: SDFG) -> bool:
        """Materialize each single-element host-map accumulation as an exit tasklet so it can wrap into a kernel.

        :returns: whether any state changed.
        """
        changed = False
        host_entries = self._taskloops | self._host_map_entries
        for state in sdfg.states():
            for entry in self._cached_scope_children[state]:
                if entry not in host_entries:
                    continue
                exit_node = state.exit_node(entry)
                for edge in list(state.in_edges(exit_node)):
                    if edge.data.wcr is None or edge.data.is_empty() or not isinstance(edge.src, nodes.AccessNode):
                        continue
                    outer = state.memlet_path(edge)[-1].dst
                    if not isinstance(outer, nodes.AccessNode):
                        continue
                    # A side the memlet does not name is the whole of its container
                    src_subset = edge.data.get_src_subset(edge, state) or subsets.Range.from_array(
                        edge.src.desc(state.sdfg)
                    )
                    dst_subset = edge.data.get_dst_subset(edge, state) or subsets.Range.from_array(
                        outer.desc(state.sdfg)
                    )
                    # shortcut: one element only, the shape the frontend's scalar reductions take; a wider one
                    # would need a mapped tasklet
                    if src_subset.num_elements_exact() != 1 or dst_subset.num_elements_exact() != 1:
                        continue
                    tasklet = state.add_tasklet(f"accumulate_{edge.src.data}", {"__inp"}, {"__out"}, "__out = __inp")
                    state.add_edge(
                        edge.src,
                        edge.src_conn,
                        tasklet,
                        "__inp",
                        Memlet(data=edge.src.data, subset=deepcopy(src_subset)),
                    )
                    written = Memlet(data=outer.data, subset=deepcopy(dst_subset), wcr=edge.data.wcr)
                    written.wcr_nonatomic = edge.data.wcr_nonatomic
                    written.dynamic = edge.data.dynamic
                    state.add_edge(tasklet, "__out", exit_node, edge.dst_conn, written)
                    state.remove_edge(edge)
                    # The boundary memlet named the access node the path now no longer starts at
                    for outside in state.out_edges_by_connector(exit_node, "OUT_" + edge.dst_conn[len("IN_") :]):
                        outside.data = propagate_memlet(state, written, exit_node, False)
                    changed = True
        return changed

    @staticmethod
    def fill_device_constants(sdfg: SDFG) -> None:
        """Give a ``GPU_Global`` constant a host twin and fill its device copy at entry.

        Code generation emits the constant as a host ``constexpr`` and never allocates it; the device copy is
        allocated for the whole run so the entry fill reaches every kernel.
        """
        for name in list(sdfg.constants_prop):
            desc = sdfg.arrays.get(name)
            if type(desc) is not data.Array or desc.storage != dtypes.StorageType.GPU_Global:
                continue
            _, value = sdfg.constants_prop.pop(name)
            host_desc = deepcopy(desc)
            host_desc.storage = dtypes.StorageType.Default
            host_desc.transient = True
            host_name = sdfg.add_datadesc(f"{name}_host", host_desc, find_new_name=True)
            sdfg.add_constant(host_name, value, host_desc)
            desc.transient = True
            desc.lifetime = dtypes.AllocationLifetime.SDFG
            fill = sdfg.add_state_before(sdfg.start_block, f"fill_{name}", is_start_block=True)
            fill.add_nedge(fill.add_read(host_name), fill.add_write(name), Memlet.from_array(host_name, host_desc))

    def device_resident(self, sdfg: SDFG) -> OrderedSet[str]:
        """Device-resident containers qualified by holding SDFG; a Pipeline reads nonempty result as a change."""
        placed: OrderedSet[str] = OrderedSet()
        for nested in sdfg.all_sdfgs_recursive():
            for name, desc in nested.arrays.items():
                if desc.storage in GPU_RESIDENT_STORAGES:
                    placed.add(f"{nested.cfg_id}.{name}")
        return placed

    def overwritten_before_any_read(self, sdfg: SDFG) -> OrderedSet[str]:
        """Signature arrays whose entry value is never read, so staging them down is dead work.

        Dead only if a single device write covers the whole descriptor: a partial write would copy out
        uninitialized device memory in place of the values the copy-in would have preserved.

        :param sdfg: SDFG to analyse.
        :returns: Names for which no host-to-device copy is needed.
        """
        dead: OrderedSet[str] = OrderedSet()
        for name, desc in sdfg.arrays.items():
            if desc.transient or isinstance(desc, (data.View, data.Stream)) or is_scalar(name, sdfg):
                continue
            if self.read_anywhere(sdfg, name) or not self.written_in_full(sdfg, name):
                continue
            dead.add(name)
        return dead

    def read_anywhere(self, sdfg: SDFG, name: str) -> bool:
        """Whether anything reads ``name`` through an access-node out-edge, an interstate edge
        (condition/assignment), a loop header or a branch condition, or a write that folds onto the prior value (:func:`~.analysis.has_wcr_in_edge`)."""
        for nested in sdfg.all_sdfgs_recursive():
            for state in nested.states():
                if any(
                    node.data == name and (is_read(state, node) or has_wcr_in_edge(state, node))
                    for node in state.data_nodes()
                ):
                    return True
            if any(name in edge.data.used_arrays(nested.arrays) for edge in nested.all_interstate_edges()):
                return True
            if any(
                memlet.data == name
                for region in nested.all_control_flow_regions()
                for memlet in region.get_meta_read_memlets()
            ):
                return True
        return False

    def written_in_full(self, sdfg: SDFG, name: str) -> bool:
        """Whether one write provably covers every element of ``name``.

        A covering subset is not enough: an indirect write may carry the whole array as its subset
        (:func:`~.analysis.writes_whole_array`). Decline when unsure; partial writes are not combined.
        """
        desc = sdfg.arrays[name]
        # A write on only some paths leaves the others to copy out what the allocation held
        return any(
            node.data == name and any(writes_whole_array(state, edge, desc) for edge in state.in_edges(node))
            for state in sdfg.states()
            if runs_on_every_path(state)
            for node in state.data_nodes()
        )

    def kernel_local_len1_arrays(self, sdfg: SDFG) -> OrderedSet[str]:
        """Length-1 transients written inside a trivial sequential map that a kernel encloses.

        Only that shape is device-local: a real-extent map has distinct writes, and a host or GPU-scheduled map
        needs the array to avoid a by-value scalar losing the write.
        """
        found: OrderedSet[str] = OrderedSet()
        for nested in sdfg.all_sdfgs_recursive():
            for state in nested.states():
                scopes = state.scope_dict()
                for entry in state.nodes():
                    if not isinstance(entry, nodes.MapEntry) or entry.map.schedule in dtypes.GPU_SCHEDULES:
                        continue
                    if not all(begin == end for begin, end, _ in entry.map.range):
                        continue
                    if not enclosing_kernel(scopes, entry):
                        continue
                    for node in state.scope_subgraph(entry).nodes():
                        if not isinstance(node, nodes.AccessNode) or node.data not in nested.arrays:
                            continue
                        desc = nested.arrays[node.data]
                        if (
                            desc.transient
                            and is_length1_array(node.data, nested)
                            and desc.storage not in GPU_RESIDENT_STORAGES
                        ):
                            found.add(node.data)
        return found

    def data_written_by_device_code(self, sdfg: SDFG) -> OrderedSet[str]:
        """Descriptors written by a GPU-scheduled scope whose value must outlive it.

        Includes writes to accesses inside the scope (a size-1 wrapper may leave nothing at its exit) and to
        accesses outside it. Whether an inside write counts is decided by whether anything outside that kernel
        (same or another launch) accesses it; scope, not storage, separates kernel locals from escaping values.
        """
        through_the_exit: OrderedSet[str] = OrderedSet()
        written_inside: OrderedSet[str] = OrderedSet()
        kernels_per_data: dict[str, OrderedSet[nodes.MapEntry | None]] = {}
        accumulations: list[tuple[str, nodes.Node]] = []
        for state in sdfg.states():
            scopes = state.scope_dict()
            for node in state.nodes():
                if isinstance(node, (nodes.MapExit, nodes.LibraryNode)) and has_GPU_schedule(node):
                    through_the_exit |= get_data_used_by_outgoing_access_nodes(
                        sdfg, state, node, include_scalars=True, ordering=False, through_copies=False
                    )
                    # A kernel inside a host map writes through that map's exit to the scalar.
                    for edge in state.out_edges(node):
                        if isinstance(edge.dst, nodes.MapExit) and not edge.data.is_empty():
                            through_the_exit |= get_data_used_by_outgoing_access_nodes(
                                sdfg,
                                state,
                                state.memlet_path(edge)[-1].dst,
                                include_scalars=True,
                                ordering=False,
                                through_copies=False,
                            )
                if not isinstance(node, nodes.AccessNode) or node.data not in sdfg.arrays:
                    continue
                kernel = enclosing_kernel(scopes, node)
                kernels_per_data.setdefault(node.data, OrderedSet()).add(kernel)
                if kernel is not None and is_written(state, node):
                    written_inside.add(node.data)
                accumulations += [
                    (node.data, state.memlet_path(edge)[-1].dst) for edge in state.out_edges(node) if edge.data.wcr
                ]
        written = through_the_exit | OrderedSet(name for name in written_inside if len(kernels_per_data[name]) > 1)
        # No transfer accumulates (:meth:`lift_accumulating_copies`), nor does anything accumulating its data.
        return written | OrderedSet(
            dst.data for src, dst in accumulations if src in written and isinstance(dst, nodes.AccessNode)
        )

    def scalars_staging_device_data(self, sdfg: SDFG, gpu_written: OrderedSet[str]) -> OrderedSet[str]:
        """Device-only scalars whose writes copy device data into them; staging on the device avoids an
        asynchronous host copy-back and by-value kernel argument."""
        host, device = self.data_sides(sdfg)[:2]
        sources: dict[str, OrderedSet[str]] = {}
        for state in sdfg.states():
            for node in state.data_nodes():
                if node.data in sdfg.arrays:
                    sources.setdefault(node.data, OrderedSet()).update(
                        edge.src.data if isinstance(edge.src, nodes.AccessNode) else "" for edge in state.in_edges(node)
                    )

        def on_device(name: str) -> bool:
            return name in gpu_written or (
                name in sdfg.arrays and sdfg.arrays[name].storage is dtypes.StorageType.GPU_Global
            )

        return OrderedSet(
            name
            for name in device - host
            if isinstance(sdfg.arrays[name], data.Scalar)
            and sdfg.arrays[name].transient
            and sources.get(name)
            and all(on_device(source) for source in sources[name])
        )

    def refuse_by_value_scalars_the_device_writes(self, sdfg: SDFG) -> None:
        """Raise if a device-written Scalar would reach a kernel by value (non-``GPU_Global`` storage renders a
        by-value parameter, silently dropping the write)."""
        offenders = [
            name
            for name in self.data_written_by_device_code(sdfg)
            if isinstance(sdfg.arrays[name], data.Scalar)
            and sdfg.arrays[name].storage is not dtypes.StorageType.GPU_Global
        ]
        if offenders:
            raise ValueError(
                f"device code writes {offenders}, still Scalars in host storage. A kernel takes those "
                f"BY VALUE, so the write would be discarded and the result silently wrong: "
                f"{[(name, sdfg.arrays[name].storage.name) for name in offenders]}"
            )

    def scalarize_locals_of_removed_trivial_maps(self, sdfg: SDFG) -> None:
        """Drop single-iteration maps, then scalarize kernel locals that lost theirs.

        Filter against maps actually removed, not the prior census: a declined map may keep its array live, and
        scalarizing that one would pass a kernel a by-value scalar that loses the write.
        """
        before = self.kernel_local_len1_arrays(sdfg)
        if not sdfg.apply_transformations_repeated(TrivialMapElimination, validate=False, validate_all=False):
            return
        self.cache_scopes(sdfg)
        freed = before - self.kernel_local_len1_arrays(sdfg)
        if freed:
            ConvertLengthOneArraysToScalars(recursive=True, filter=freed).apply_pass(sdfg, {})
            self.cache_scopes(sdfg)

    def touches_device_code(self, scopes: dict, node: nodes.Node) -> bool:
        """Whether ``node`` is device code, or the boundary of a scope that is."""
        if isinstance(node, (nodes.MapEntry, nodes.MapExit)):
            return get_schedule(node) in dtypes.GPU_SCHEDULES
        # Nested SDFGs are treated as device unless under a pinned host map, keeping their containers out
        # of host staging.
        if isinstance(node, nodes.NestedSDFG):
            return not self.under_pinned_map(scopes, node)
        if isinstance(node, nodes.LibraryNode):
            return has_GPU_schedule(node)
        return enclosing_kernel(scopes, node) is not None

    def in_host_only_loop(self, state: SDFGState) -> bool:
        """Whether the innermost loop around ``state`` holds only serial host work (no device work), so arrays
        are copied at its boundary rather than lifted into size-1 kernels."""
        region = state.parent_graph
        while region is not None and not isinstance(region, SDFG):
            if isinstance(region, LoopRegion):
                if region not in self._host_only_loops:
                    self._host_only_loops[region] = not any(
                        self.is_device_work(node) for body in region.states() for node in body.nodes()
                    )
                return self._host_only_loops[region]
            region = region.parent_graph
        return False

    def under_pinned_map(self, scopes: dict[nodes.Node, nodes.EntryNode | None], node: nodes.Node) -> bool:
        """Whether a map pinned to the host by :func:`maps_pinned_by_host_loops` encloses ``node``."""
        scope = scopes[node]
        while scope is not None:
            if scope in self._host_pinned:
                return True
            scope = scopes[scope]
        return False

    def data_sides(self, sdfg: SDFG) -> tuple[OrderedSet[str], OrderedSet[str], OrderedSet[str]]:
        """Which side touches each top-level container and what is written, read off the graph rather than the
        IR (whose hybrid resolution has already rewritten the answer)."""
        host: OrderedSet[str] = OrderedSet()
        device: OrderedSet[str] = OrderedSet()
        written: OrderedSet[str] = OrderedSet()
        for state in sdfg.states():
            scopes = state.scope_dict()
            # A fallback arm's conditional host reads stay out: the arm copies inside itself and must not force
            # a copy on every execution.
            fallback = in_sequential_specialization_arm(state)
            # Host means code that STAYS host; a free tasklet beside device code gets wrapped in a len-1 map,
            # so its use does not make a container host-resident.
            hybrid = any(self.touches_device_code(scopes, node) for node in state.nodes())
            for node in state.data_nodes():
                if node.data not in sdfg.arrays:
                    continue
                if is_written(state, node):
                    written.add(node.data)
                for edge in state.all_edges(node):
                    other = edge.dst if edge.src is node else edge.src
                    if self.touches_device_code(scopes, other):
                        device.add(node.data)
                    elif self.is_container_copy(sdfg, state, node, other):
                        continue
                    elif not fallback and not hybrid:
                        host.add(node.data)
        return host, device, written

    @staticmethod
    def is_container_copy(sdfg: SDFG, state: SDFGState, node: nodes.AccessNode, other: nodes.Node) -> bool:
        """Whether the edge copies one container into another with no code on either side (a view is an alias)."""
        seen, pending = {node}, [other]
        while pending:
            current = pending.pop()
            if not isinstance(current, nodes.AccessNode):
                return False
            seen.add(current)
            if isinstance(sdfg.arrays.get(current.data), data.View):
                pending.extend(n for e in state.all_edges(current) for n in (e.src, e.dst) if n not in seen)
        return True

    def stage_on_host(
        self, sdfg: SDFG, moved: OrderedSet[str], written: AbstractSet[str], duplicated: OrderedSet[str]
    ) -> None:
        """Copy ``moved`` and ``duplicated`` to the host in one state at entry and retarget every use of ``moved`` to
        its host copy; the ``written`` ones are copied back at every exit."""
        returns = [block for block in sdfg.all_control_flow_blocks() if isinstance(block, ReturnBlock)]
        sinks = [block for block in sdfg.sink_nodes() if block not in returns]
        existing = OrderedSet(sdfg.all_control_flow_blocks())
        self.create_interstate_copy(sdfg, None, sdfg.start_block, moved | duplicated, to_gpu=False)

        rename = {name: self._get_host_name(name) for name in moved}
        for block in existing:
            if isinstance(block, SDFGState):
                self._insert_copy_names_in_state(block, rename)
            else:
                block.replace_meta_accesses(rename)
        for edge in sdfg.all_interstate_edges():
            for name, host_name in rename.items():
                edge.data.replace(name, host_name)

        # Every way out needs the write-back: each last block, and each return, which ends the program where it stands
        back = OrderedSet(name for name in moved if name in written)
        if back:
            for sink in sinks:
                self.create_interstate_copy(sdfg, sink, None, back, to_gpu=True)
            for block in returns:
                self.create_interstate_copy(sdfg, None, block, back, to_gpu=True)

    def place_single_sided_data(self, sdfg: SDFG) -> None:
        """Give single-sided containers one host/device home before per-state placement.

        Only containers touched from one side are decided here; both-sides-written stays to per-state copies,
        and read-only-both-sides needs only one entry copy, as does an argument the host loads an element of
        (:meth:`entry_loads`). A signature array put on the device wholesale would otherwise drag host-only
        uses into per-state hybrid placement.
        """
        host, device, written = self.data_sides(sdfg)
        self._entry_copy_state = None
        loads = self.entry_loads(sdfg, written)
        # The level's own interstate edges run every time: what they index is host use as well
        host |= OrderedSet(name for edge in sdfg.edges() for name in edge.data.used_arrays(sdfg.arrays))
        # Loads that each run exactly once transfer their own elements: a whole-container copy would move more
        once = {
            name: edges
            for name, edges in loads.items()
            if name not in host and not any(self.load_shares_a_copy(state, edge) for state, edge in edges)
        }
        loads = {name: edges for name, edges in loads.items() if name not in once}
        moved: OrderedSet[str] = OrderedSet()
        duplicated: OrderedSet[str] = OrderedSet()
        for name, desc in sdfg.arrays.items():
            if isinstance(desc, data.Stream) or desc.transient or desc.storage != dtypes.StorageType.GPU_Global:
                continue
            used_on_host = name in host or name in loads
            if used_on_host and name not in device:
                # A container written on the host needs an exit to copy it back at
                if name not in written or sdfg.sink_nodes():
                    moved.add(name)
            elif used_on_host and name not in written:
                duplicated.add(name)
        if moved or duplicated:
            self.stage_on_host(sdfg, moved, written, duplicated)
            entry = sdfg.start_block
        elif once:
            entry = sdfg.add_state_before(sdfg.start_block, "copy_element_loads", is_start_block=True)
        else:
            return

        self._entry_copy_state = entry
        self._entry_host_copies |= OrderedSet(self._get_host_name(name) for name in moved | duplicated)
        # Read on both sides and written by neither: one entry copy serves all host reads (per-state renaming).
        self._read_only_duplicates |= duplicated
        for name, edges in loads.items():
            for state, edge in edges:
                self.load_from_host(sdfg, entry, state, edge, self._get_host_name(name))
        for name, edges in once.items():
            for state, edge in edges:
                self.load_from_host(sdfg, entry, state, edge, name)
        # Copy states are new blocks, so later steps use the refreshed scope cache.
        self.cache_scopes(sdfg)

    def entry_loads(
        self, sdfg: SDFG, written: AbstractSet[str]
    ) -> dict[str, list[tuple[SDFGState, MultiConnectorEdge]]]:
        """``{argument: outermost edges}`` of the host loads of single elements that can read a copy made at entry.

        A kernel reads the argument itself, so a load inside one is not among them. The argument is one no code
        writes, the element's index depends on arguments and constants only, and the argument is read on every run:
        one that only a branch or a loop reads may be absent (an optional argument, a pointer guarded by
        ``is_associated``) and is loaded where it is. The two versions of a specialized loop are no such branch.
        """
        arguments = {str(symbol) for symbol in sdfg.free_symbols} - loop_analysis.assigned_symbols(sdfg)
        found: dict[str, list[tuple[SDFGState, MultiConnectorEdge]]] = {}
        unconditional: OrderedSet[str] = OrderedSet()
        for state in sdfg.states():
            scopes = state.scope_dict()
            for node in state.data_nodes():
                name = node.data
                desc = sdfg.arrays[name]
                if desc.transient or state.in_degree(node) > 0 or name in written or desc.optional:
                    continue
                for edge in state.out_edges(node):
                    # Every use the edge fans out to must be such a load, or it would move a kernel's read
                    leaves = state.memlet_tree(edge).leaves()
                    if any(enclosing_kernel(scopes, leaf.dst) is not None for leaf in leaves):
                        continue
                    loads = [self.loads_element(state, state.memlet_path(leaf), arguments) for leaf in leaves]
                    if None not in loads:
                        found.setdefault(name, []).append((state, edge))
                        if runs_in_every_version(state) and any(loads):
                            unconditional.add(name)
        return {name: edges for name, edges in found.items() if name in unconditional}

    def load_shares_a_copy(self, state: SDFGState, edge: MultiConnectorEdge) -> bool:
        """Whether a load behind ``edge`` can run more than once (loop, map, nested SDFG) or sits under a guard, so
        a copy made at entry serves it."""
        region = state.parent_graph
        while not isinstance(region, SDFG):
            if isinstance(region, LoopRegion):
                return True
            region = region.parent_graph
        scopes = state.scope_dict()
        return not runs_on_every_path(state) or any(
            scopes[leaf.dst] is not None or isinstance(leaf.dst, nodes.NestedSDFG)
            for leaf in state.memlet_tree(edge).leaves()
        )

    def loads_element(
        self, state: SDFGState, path: list[MultiConnectorEdge], arguments: AbstractSet[str]
    ) -> bool | None:
        """Whether ``path`` copies one element, indexed by ``arguments``, into a host scalar: directly, or inside
        a nested SDFG that does nothing else with what it is handed. ``None`` if it does anything else, else
        whether a load runs whenever ``state.sdfg`` does.
        """
        sdfg, source, target = state.sdfg, path[0].src, path[-1].dst
        # The memlet may name the scalar (``a[0] <- table[i]``), so its own subset need not be the element read
        subset = path[-1].data.get_src_subset(path[-1], state)
        if subset is None or not {str(symbol) for symbol in subset.free_symbols} <= arguments:
            return None
        if isinstance(target, nodes.AccessNode):
            desc = sdfg.arrays[target.data]
            element = sdfg.arrays[source.data].total_size != 1 and desc.transient and desc.total_size == 1
            # A value only device code takes is copied on the device: it is no reason to copy the argument to the host
            element = element and not self.is_device_value(sdfg, target.data)
            return runs_on_every_path(state) if element and subset.num_elements() == 1 else None
        if not isinstance(target, nodes.NestedSDFG) or path[-1].dst_conn in target.out_connectors:
            return None
        body, name = target.sdfg, path[-1].dst_conn
        inner = [
            (body_state, body_state.memlet_path(edge))
            for body_state in body.states()
            for node in body_state.data_nodes()
            if node.data == name
            for edge in body_state.out_edges(node)
        ]
        if any(name in edge.data.free_symbols for edge in body.all_interstate_edges()):
            return None
        # The body's symbols are what the binding maps to the arguments of this level
        bound = {
            str(symbol)
            for symbol, value in target.symbol_mapping.items()
            if {str(free) for free in symbolic.pystr_to_symbolic(value).free_symbols} <= arguments
        } - loop_analysis.assigned_symbols(body)
        loads = [self.loads_element(body_state, inner_path, bound) for body_state, inner_path in inner]
        if not loads or None in loads:
            return None
        return runs_in_every_version(state) and any(loads)

    def load_from_host(
        self, sdfg: SDFG, entry: SDFGState, state: SDFGState, edge: MultiConnectorEdge, host_name: str
    ) -> None:
        """Point the element loads behind ``edge`` (:meth:`entry_loads`) at ``host_name`` (the argument itself for one
        that gets no host copy), and move a load into a scalar nothing else writes to ``entry``. A guarded load stays
        where it is: the element it reads need not exist when its guard fails."""
        tree = state.memlet_tree(edge)
        nested = [path_edge for path_edge in tree if isinstance(path_edge.dst, nodes.NestedSDFG)]
        source, target = edge.src, edge.dst
        # Otherwise already renamed with every other use of the argument
        if source.data != host_name:
            for path_edge in tree:
                if path_edge.data.data == source.data:
                    path_edge.data.data = host_name
            state.remove_edge(edge)
            source_name, source = source, state.add_access(host_name)
            edge = state.add_edge(source, None, target, edge.dst_conn, edge.data)
            if state.degree(source_name) == 0:
                state.remove_node(source_name)
        for path_edge in nested:
            path_edge.dst.sdfg.arrays[path_edge.dst_conn].storage = sdfg.arrays[host_name].storage
        if not isinstance(target, nodes.AccessNode) or state is entry or not runs_on_every_path(state):
            return
        writers = [s for s in sdfg.states() for n in s.data_nodes() if n.data == target.data and s.in_degree(n)]
        if len(writers) != 1 or state.in_degree(target) != 1:
            return
        copies = [node for node in entry.data_nodes() if node.data == host_name and entry.in_degree(node)]
        copied = copies[0] if copies else entry.add_access(host_name)
        entry.add_edge(copied, None, entry.add_access(target.data), None, edge.data)
        state.remove_edge(edge)
        for node in (source, target):
            if state.degree(node) == 0:
                state.remove_node(node)

    @staticmethod
    def fuse_adjacent_maps(sdfg: SDFG) -> None:
        """Fuse the maps that host work, wrapped or moved out of the way, no longer separates."""
        # No validation: host reads of device storage are renamed only by ``eval_IR`` (invalid until copies exist).
        fuse = FuseMaps(
            strict_dataflow=True,
            perform_vertical_map_fusion=True,
            perform_horizontal_map_fusion=True,
            validate=False,
        )
        ppl.Pipeline([fuse]).apply_pass(sdfg, {})

    def place_and_copy(self, sdfg: SDFG) -> None:
        """Place every array across ONE host level and copy accordingly; taskloop bodies come later."""
        # Names already converted; signature descriptors are staged beside the ABI array and copied, so
        # track attempts or they are requested forever.
        attempted: OrderedSet[str] = OrderedSet()
        entries = self.separate_returns_and_refresh_scopes(sdfg)
        # An empty conditional arm falls through with the locations the conditional was entered with.
        fallthroughs = add_fallthrough_branches(sdfg)
        self._fallthrough_entries = OrderedSet(required(arm.start_block) for _, arm in fallthroughs)
        if fallthroughs:
            self.cache_scopes(sdfg)
        self.initialize_device_tables_on_the_device(sdfg)

        # A round converts a name it has not tried (``attempted`` only grows) or wraps host work into kernels, which
        # exposes the containers they write: at most two changes per container, then a round that changes nothing.
        for _ in range(2 * len(sdfg.arrays) + 1):
            # step 2: copy analysis -> IR stores analysis results
            self._hybrid_states: OrderedSet[SDFGState] = OrderedSet()
            sdfgIR = self.sdfg_to_IR(sdfg)

            # step 3: resolve hybrid states
            new_maps: OrderedSet[tuple[nodes.MapEntry, nodes.MapExit]] = OrderedSet()
            if self._hybrid_states:
                for state in self._hybrid_states:
                    new_maps |= self.make_size1_map_wrappers(sdfg, state)

            if new_maps:
                # No validation: host reads of device storage are renamed only by ``eval_IR``
                # (invalid until copies exist).
                self.fuse_adjacent_maps(sdfg)

            # step 4: assign scalars / len1-arrays correctly
            all_scalars: OrderedSet[str] = OrderedSet(
                data_name for data_name in sdfg.arrays if is_scalar(data_name, sdfg)
            )
            all_len1arrays: OrderedSet[str] = OrderedSet(
                data_name for data_name in sdfg.arrays if is_length1_array(data_name, sdfg)
            )
            gpu_written = self.data_written_by_device_code(sdfg)

            to_len1_arrays = (
                (all_scalars & gpu_written) | self.scalars_staging_device_data(sdfg, gpu_written)
            ) - attempted
            # ``__return`` stays by reference: the caller reads the result back through it.
            to_scalars = {
                name
                for name in (all_len1arrays - gpu_written) - attempted
                # An argument copied to the host is read there already: staging it as a scalar copies it twice
                if not name.startswith("__return") and self._get_host_name(name) not in self._entry_host_copies
            }
            attempted |= to_len1_arrays | to_scalars
            # Track what conversions REWROTE, not requests: declined descriptors stay declined each round,
            # so requests would spin until the retry budget fails.
            rewritten: OrderedSet[str] = OrderedSet()
            if to_len1_arrays:
                rewritten |= (
                    ConvertScalarsToLengthOneArrays(
                        recursive=True,
                        preserve_abi=True,
                        filter=to_len1_arrays,
                    ).apply_pass(sdfg, {})
                    or OrderedSet()
                )
                # Kernel-written scalars must be placed by location, not left pinned as a Register handed by value.
                for name in to_len1_arrays & rewritten:
                    if sdfg.arrays[name].storage == dtypes.StorageType.Register:
                        sdfg.arrays[name].storage = dtypes.StorageType.Default

            if to_scalars:
                rewritten |= (
                    ConvertLengthOneArraysToScalars(
                        recursive=True,
                        preserve_abi=True,
                        filter=to_scalars,
                    ).apply_pass(sdfg, {})
                    or OrderedSet()
                )

            # Track wrappers BUILT, not requests: a declined partition is a fixed point, not progress.
            if rewritten or new_maps:  # sdfg has been changed
                self.cache_scopes(sdfg)
                continue  # repeat phases 2 - 4

            break  # else IR is correct for current sdfg, go on to next step

        else:
            raise RuntimeError(
                "Offloading did not settle: the hybrid-state resolution and the scalar/len-1 assignment kept changing "
                "the graph for more rounds than there are containers to move"
            )

        def assert_no_scalars(node: OffloadingIRNode):
            scalars = OrderedSet(data_name for data_name in node.gpu_set | node.cpu_set if is_scalar(data_name, sdfg))
            assert not scalars, (
                f"scalars {scalars} found in {node.debug_name}\n\tgpu: {node.gpu_set}\n\tcpu: {node.cpu_set}"
            )

        traverse_IR(sdfgIR, assert_no_scalars)

        # step 5: insert copies based on IR
        self.eval_IR(sdfg, sdfgIR)
        self.drop_copies_of_unchanged_data(sdfg)
        remove_empty_return_entries(entries)
        remove_empty_fallthrough_branches(fallthroughs)

    def separate_returns_and_refresh_scopes(self, sdfg: SDFG) -> list[tuple[ControlFlowRegion, SDFGState]]:
        """Give each return its own entry state, so the copy-backs an early return needs run on its path."""
        entries = separate_early_returns(sdfg)
        if entries:
            # Analysis reads cached scopes predating the new entry states.
            self.cache_scopes(sdfg)
        return entries

    def initialize_device_tables_on_the_device(self, sdfg: SDFG) -> None:
        """Fill host-initialized tables with one size-1 kernel per state when a later kernel reads them.

        A table also read on the host keeps its host fill and gets a device twin the kernels read instead. Fills with
        work between them that waits for the first and precedes the second take a kernel on each side of it.
        """
        regions: dict[SDFGState, OrderedSet[nodes.Tasklet]] = {}
        for name, (state, tasklets, twin_states) in self.device_tables(sdfg).items():
            self.order_fills_directly(state, tasklets)
            if twin_states is not None:
                tasklets = self.fill_device_twin(sdfg, state, tasklets, name, twin_states)
            regions.setdefault(state, OrderedSet()).update(tasklets)
        for state, region in regions.items():
            for piece in self.convex_pieces(state, region):
                self._wrap_region_in_size1_map(state, piece)
        if regions:
            self.cache_scopes(sdfg)

    def order_fills_directly(self, state: SDFGState, tasklets: OrderedSet[nodes.Tasklet]) -> None:
        """Move each ordering edge ``write node -> fill`` between two fills of a table onto what the write node waits
        for: the node stays outside the kernel of the fills, and a path through it would leave and re-enter it."""
        written = OrderedSet(e.dst for tasklet in tasklets for e in state.out_edges(tasklet) if not e.data.is_empty())
        for node in written:
            for order in state.out_edges(node):
                if order.data.is_empty() and order.dst in tasklets:
                    for before in OrderedSet(e.src for e in state.in_edges(node)):
                        state.add_nedge(before, order.dst, Memlet())
                    state.remove_edge(order)

    def device_tables(self, sdfg: SDFG) -> dict[str, tuple[SDFGState, OrderedSet[nodes.Tasklet], list | None]]:
        """Tables to fill on the device: ``name -> (fill state, fill tasklets, device-side states or None)``.

        Requires a transient array read by a kernel, written only by single-output scalar-input tasklets in
        one top-level state, and never written by a kernel (host and device copies must agree). ``None`` means
        move the fill; otherwise lists host-only states reading the twin. Tables read both ways stay untouched.
        """
        host_read: OrderedSet[str] = OrderedSet(
            name for edge in sdfg.all_interstate_edges() for name in edge.data.used_arrays(sdfg.arrays)
        )
        for region in sdfg.all_control_flow_regions():
            host_read |= OrderedSet(memlet.data for memlet in region.get_meta_read_memlets() if memlet.data is not None)
        refused: OrderedSet[str] = OrderedSet()
        fills: dict[str, dict[SDFGState, OrderedSet[nodes.Tasklet]]] = {}
        #: Per table and state, the sides touching it there: True for device code, False for host code.
        sides: dict[str, dict[SDFGState, set[bool]]] = {}
        for state in sdfg.states():
            scopes = self._cached_scopes[state]
            looped = bool(enclosing_loops(state))
            for node in state.data_nodes():
                desc = sdfg.arrays.get(node.data)
                if type(desc) is not data.Array or not desc.transient or is_length1_array(node.data, sdfg):
                    continue
                touched = sides.setdefault(node.data, {}).setdefault(state, set())
                if enclosing_kernel(scopes, node):
                    touched.add(True)
                    if any(
                        not isinstance(edge.src, nodes.EntryNode) and not edge.data.is_empty()
                        for edge in state.in_edges(node)
                    ):
                        refused.add(node.data)
                    continue
                for edge in state.out_edges(node):
                    if isinstance(edge.dst, nodes.MapEntry) and has_GPU_schedule(edge.dst):
                        touched.add(True)
                    elif not edge.data.is_empty():
                        touched.add(False)
                        host_read.add(node.data)
                for edge in state.in_edges(node):
                    if edge.data.is_empty():
                        continue
                    if not looped and self.fills_from_scalars(sdfg, state, scopes, edge.src):
                        fills.setdefault(node.data, {}).setdefault(state, OrderedSet()).add(edge.src)
                        touched.add(False)
                    else:
                        refused.add(node.data)
        tables: dict[str, tuple[SDFGState, OrderedSet[nodes.Tasklet], list[SDFGState] | None]] = {}
        for name, per_state in fills.items():
            if name in refused or len(per_state) != 1 or not any(True in on for on in sides[name].values()):
                continue
            ((state, tasklets),) = per_state.items()
            if name not in host_read:
                tables[name] = (state, tasklets, None)
            elif all(len(on) < 2 for on in sides[name].values()):
                tables[name] = (state, tasklets, [other for other, on in sides[name].items() if True in on])
        return tables

    def fill_device_twin(
        self, sdfg: SDFG, state: SDFGState, tasklets: OrderedSet[nodes.Tasklet], name: str, twin_states: list
    ) -> OrderedSet[nodes.Tasklet]:
        """Clone the fill of ``name`` onto a device twin, point ``twin_states`` at it, return the clones;
        the twin takes the copy analysis's device name."""
        twin = self._get_gpu_name(name)
        desc = deepcopy(sdfg.arrays[name])
        desc.storage = dtypes.StorageType.GPU_Global
        sdfg.add_datadesc(twin, desc)
        for other in twin_states:
            self._insert_copy_names_in_state(other, {name: twin})
        target = state.add_access(twin)
        clones: dict[nodes.Node, nodes.Tasklet] = {tasklet: deepcopy(tasklet) for tasklet in tasklets}
        for tasklet, clone in clones.items():
            state.add_node(clone)
            for edge in state.in_edges(tasklet):
                source = clones.get(edge.src, edge.src)
                state.add_edge(source, edge.src_conn, clone, edge.dst_conn, deepcopy(edge.data))
            (write,) = (edge for edge in state.out_edges(tasklet) if not edge.data.is_empty())
            memlet = deepcopy(write.data)
            memlet.data = twin
            state.add_edge(clone, write.src_conn, target, None, memlet)
        return OrderedSet(clones.values())

    def fills_from_scalars(self, sdfg: SDFG, state: SDFGState, scopes: dict, node: nodes.Node) -> bool:
        """A top-level tasklet with one output whose every input is a scalar, or that has none."""
        return (
            isinstance(node, nodes.Tasklet)
            and scopes[node] is None
            and state.out_degree(node) == 1
            and all(
                edge.data.is_empty() or (isinstance(edge.src, nodes.AccessNode) and is_scalar(edge.src.data, sdfg))
                for edge in state.in_edges(node)
            )
        )

    def offload_host_level_bodies(self, sdfg: SDFG) -> None:
        """Place again inside every nested SDFG still host code: each body is its own level.

        Taskloop bodies and bodies at a state's top level qualify; both can have host interstate edges reading
        device arrays, which the level's analysis does not place within.
        """
        # Copy states are new; cached scopes predate them.
        self.cache_scopes(sdfg)
        for state in sdfg.states():
            for node in self.host_level_nested_sdfgs(state, None):
                self.stage_device_scalar_bindings(sdfg, state, node)
                self.inherit_binding_storage(sdfg, state, node)
                body = type(self)()
                # Found tree-wide by ``find_taskloops``: a host map or pinned map of the body is one of these.
                body._taskloops = self._taskloops
                body._host_map_entries = self._host_map_entries
                body._host_pinned = self._host_pinned
                body._callbacks = self._callbacks
                # The body places its own level, so it needs the state ``apply_pass`` seeds.
                body._no_copy_in_needed = body.overwritten_before_any_read(node.sdfg)
                body.cache_scopes(node.sdfg)
                body.place_and_copy(node.sdfg)
                body.offload_host_level_bodies(node.sdfg)

    def stage_device_scalar_bindings(self, sdfg: SDFG, state: SDFGState, nsdfg_node: nodes.NestedSDFG) -> None:
        """Materialize on the host a device element bound to a scalar connector that host code reads.

        Scalar connectors name one element by reference and have no copy-back; staging the element at the
        binding site gives host code valid memory. Inputs only, and only when read outside a kernel. The copy
        goes on the outermost one-element edge of the binding path, with a fresh memlet and a host path to
        the connector through the same scopes; the old path is removed up to the first connector still read.
        """
        for edge in list(state.in_edges(nsdfg_node)):
            if edge.data is None or edge.data.is_empty() or edge.dst_conn is None:
                continue
            body = nsdfg_node.sdfg
            if edge.dst_conn not in body.arrays or not is_scalar(edge.dst_conn, body):
                continue
            if required(sdfg.arrays[required(edge.data.data)]).storage not in GPU_RESIDENT_STORAGES:
                continue
            if not self.read_outside_a_kernel(body, edge.dst_conn):
                continue
            desc = body.arrays[edge.dst_conn]
            host_name, _ = sdfg.add_scalar(
                f"{edge.dst_conn}_host",
                desc.dtype,
                transient=True,
                storage=dtypes.StorageType.Default,
                find_new_name=True,
            )
            staged = state.add_access(host_name)
            path = state.memlet_path(edge)
            # Memlets only widen outward, so the one-element edges are a suffix of the path.
            top = len(path) - 1
            while top > 0 and path[top - 1].data.num_elements() == 1:
                top -= 1
            # Stage from the path's own source/connector (a second access node would be orphaned) with a
            # fresh memlet: the outer edge's volume counts map iterations, while the copy reads once.
            element = Memlet(data=path[top].data.data, subset=deepcopy(path[top].data.subset))
            state.add_edge(path[top].src, path[top].src_conn, staged, None, element)
            state.add_memlet_path(
                staged,
                *(step.dst for step in path[top:-1]),
                nsdfg_node,
                dst_conn=edge.dst_conn,
                memlet=Memlet.from_array(host_name, sdfg.arrays[host_name]),
            )
            state.remove_memlet_path(edge, remove_orphans=True)

    def read_outside_a_kernel(self, sdfg: SDFG, name: str) -> bool:
        """True if ``name`` is read anywhere in ``sdfg`` that a device schedule does not cover."""
        for nested in sdfg.all_sdfgs_recursive():
            for state in nested.states():
                for node in state.data_nodes():
                    if node.data == name and is_read(state, node) and not is_devicelevel_gpu(nested, state, node):
                        return True
            for edge in nested.all_interstate_edges():
                if name in edge.data.used_arrays(nested.arrays):
                    return True
            # A branch or loop condition names a scalar bare, so it reaches no memlet.
            if any(
                name in region.used_symbols(all_symbols=False, with_contents=False)
                for region in nested.all_control_flow_regions()
            ):
                return True
        return False

    def host_level_nested_sdfgs(self, state: SDFGState, entry: nodes.MapEntry | None):
        """Nested SDFGs under ``entry`` reached through taskloops and host maps only; one below a kernel is
        device code."""
        for node in self._cached_scope_children[state].get(entry, ()):
            if isinstance(node, nodes.NestedSDFG):
                yield node
            elif isinstance(node, nodes.MapEntry) and (
                node in self._taskloops or node in self._host_map_entries or node in self._host_pinned
            ):
                yield from self.host_level_nested_sdfgs(state, node)

    def inherit_binding_storage(self, sdfg: SDFG, state: SDFGState, nsdfg_node: nodes.NestedSDFG) -> None:
        """Bind inner descriptors to their outer storage: the body reads these as starting locations."""
        for edge in state.in_edges(nsdfg_node) + state.out_edges(nsdfg_node):
            if edge.data is None or edge.data.is_empty():
                continue
            connector = edge.dst_conn if edge.dst is nsdfg_node else edge.src_conn
            if connector is None or connector not in nsdfg_node.sdfg.arrays:
                continue
            inner = nsdfg_node.sdfg.arrays[connector]
            # Arrays only: a scalar connector binds one element by reference and has no own storage, so
            # giving it device storage makes host reads of it invalid.
            if isinstance(inner, data.Scalar):
                continue
            inner.storage = required(sdfg.arrays[required(edge.data.data)]).storage

    def cache_scopes(self, sdfg):
        # Nested SDFGs too: a taskloop body is a host level.
        self._cached_scopes = {}
        self._cached_scope_children = {}
        for nested in sdfg.all_sdfgs_recursive():
            for state in nested.states():
                self._cached_scopes[state] = state.scope_dict()
                self._cached_scope_children[state] = state.scope_children()

    # STEP 1
    def find_taskloops(self, sdfg: SDFG) -> None:
        """Record maps belonging on the host (e.g. one enclosing a device-wide library node issued by host code)."""
        self._taskloops = taskloop_maps(sdfg)
        for nested in sdfg.all_sdfgs_recursive():
            names = callback_symbol_names(nested)
            self._callbacks |= OrderedSet(
                node for state in nested.states() for node in state.nodes() if is_callback_tasklet(node, names)
            )
        # Keep host maps apart from taskloops: they do not become kernels and skip taskloop-specific handling.
        self._host_map_entries = host_maps(sdfg, self._host_maps)
        # A host map launches the kernels under it; a pinned map keeps its whole subtree host code.
        self._host_pinned = maps_pinned_by_host_loops(sdfg)
        # A map around a fixed-size call no kernel can run stays host code with its operands and calls.
        host_calls = OrderedSet(
            entry
            for state, children in self._cached_scope_children.items()
            for entry in children
            if entry in self._taskloops
            and encloses_device_wide_libnode(state, entry, children, is_fixed_size_host_call)
        )
        self._taskloops -= host_calls
        self._host_pinned |= host_calls
        # The experimental device code generator has no streams: a map pushing to or popping from one stays host code.
        if Config.get("compiler", "cuda", "implementation") == "experimental":
            self._host_pinned |= OrderedSet(
                entry
                for state, children in self._cached_scope_children.items()
                for entry in children
                if isinstance(entry, nodes.MapEntry)
                and any(
                    edge.data.data is not None and isinstance(state.sdfg.arrays[edge.data.data], data.Stream)
                    for edge in state.scope_subgraph(entry).edges()
                )
            )
        # What runs in a pinned map is host code, a library call too: nothing in it launches kernels (qe_vexx_k's band
        # loop around an FFT, in the in-order arm of its run-time version)
        inside = maps_within(sdfg, self._host_pinned)
        self._taskloops -= inside
        self._host_map_entries -= inside

    def is_kernel(self, node: nodes.MapEntry, host_level: bool) -> bool:
        """Whether the map ``node``, at a host level or not, is a kernel: see :meth:`assign_schedules`."""
        return (
            host_level
            and node not in self._host_pinned
            and node not in self._taskloops
            and node not in self._host_map_entries
        )

    def isolate_small_kernel_axes(self, sdfg: SDFG) -> bool:
        """Move ``SMALL`` axes of each kernel, and short axes it reduces over, off its grid into a nested sequential map.

        Keeps larger axes as grid in original order; a kernel over only ``SMALL`` axes collapses to its
        larger-axis map if possible. Returns whether any map changed.
        """
        # The root's too: a bound reaches a nested SDFG offloaded on its own through its symbol mapping.
        root = sdfg
        while root.parent_sdfg is not None:
            root = root.parent_sdfg
        small = any(symbolic.small_bounds(sd.symbol_repo.relations) for sd in root.all_sdfgs_recursive())
        resolver = SymbolResolver()
        changed = False
        for state, entry in self.kernel_maps(sdfg):
            if small and isolate_small_map_axes(state, entry, resolver) is not None:
                changed = True
            else:
                changed |= isolate_short_reduced_axes(state, entry)
        return changed

    def kernel_maps(self, sdfg: SDFG) -> list[tuple[SDFGState, nodes.MapEntry]]:
        """Every map :meth:`assign_schedules` will make a kernel, with its state, nested SDFGs included."""
        kernels: list[tuple[SDFGState, nodes.MapEntry]] = []

        def walk(state: SDFGState, entry, host_level: bool) -> None:
            for node in self._cached_scope_children[state].get(entry, ()):
                if isinstance(node, nodes.MapEntry):
                    is_kernel = self.is_kernel(node, host_level)
                    if is_kernel:
                        kernels.append((state, node))
                    walk(state, node, host_level and not is_kernel and node not in self._host_pinned)
                elif isinstance(node, nodes.NestedSDFG):
                    for nested_state in node.sdfg.states():
                        walk(nested_state, None, host_level)

        for state in sdfg.states():
            walk(state, None, True)
        return kernels

    def lift_serial_loops_beside_kernels(self, sdfg: SDFG) -> bool:
        """Run a short map-free loop beside kernels as one size-1 kernel.

        Wrapping it reads arrays where neighbouring kernels leave them instead of copying at each loop boundary;
        long loops stay host code (:meth:`serial_loop_beside_kernels`). Returns whether any loop was wrapped.
        """
        lifted = False
        for loop in list(sdfg.all_control_flow_regions()):
            if not isinstance(loop, LoopRegion) or loop.sdfg is not sdfg or not self.serial_loop_beside_kernels(loop):
                continue
            state = nest_sdfg_subgraph(sdfg, SubgraphView(loop.parent_graph, [loop]))
            body = OrderedSet(node for node in state.nodes() if isinstance(node, nodes.NestedSDFG))
            self._wrap_region_in_size1_map(state, body)
            lifted = True
        return lifted

    def serial_loop_beside_kernels(self, loop: LoopRegion) -> bool:
        """Whether ``loop`` is map/library/nested-SDFG/callback/view/jump-free, touches an array, sits inside device work,
        and either sweeps an array slice or its whole nest has few trips (:func:`few_trips`).

        A view stays out because the ``views`` edge would be cut by the nested SDFG's connector; loops inside a
        host-only loop stay host code.
        """
        body = list(loop.all_nodes_recursive())
        if any(
            isinstance(node, (nodes.MapEntry, nodes.LibraryNode, nodes.NestedSDFG)) or node in self._callbacks
            for node, _ in body
        ):
            return False
        if any(
            isinstance(node, nodes.AccessNode) and isinstance(loop.sdfg.arrays[node.data], data.View)
            for node, _ in body
        ):
            return False
        if any(isinstance(block, (BreakBlock, ContinueBlock, ReturnBlock)) for block in loop.all_control_flow_blocks()):
            return False
        if not any(isinstance(node, nodes.AccessNode) and is_array(node.data, loop.sdfg) for node, _ in body):
            return False
        outer = loop.parent_graph
        while not isinstance(outer, (LoopRegion, SDFG)):
            outer = outer.parent_graph
        if not isinstance(outer, LoopRegion) or not any(
            self.is_device_work(node) for node, parent in outer.all_nodes_recursive()
        ):
            return False
        # Cost rule: one thread for a short nest or direct array-slice sweep (copies move the whole array);
        # other long nests and long gathers/scatters stay on the host.
        levels = [region for region in loop.all_control_flow_regions(recursive=True) if isinstance(region, LoopRegion)]
        gathers = any(
            data_derived(loop.sdfg, set(map(str, symbolic.free_symbols_and_functions(value) | symbolic.arrays(value))))
            for edge in loop.all_interstate_edges()
            for value in map(symbolic.pystr_to_symbolic, edge.data.assignments.values())
        )
        if not gathers and any(
            isinstance(node, nodes.AccessNode) and len(loop.sdfg.arrays[node.data].shape) > len(levels)
            for node, parent in body
        ):
            return True
        facts = SymbolResolver().facts_at(loop)
        return all(few_trips(region, facts) for region in levels)

    def hoist_kernel_guards(self, sdfg: SDFG) -> bool:
        """Hoist a kernel-wide guard testing only symbols the kernel does not vary onto the host.

        :returns: whether the SDFG changed.
        """
        changed = False
        tried: OrderedSet[nodes.MapEntry] = OrderedSet()
        while True:
            for state, entry in self.kernel_maps(sdfg):
                if entry in tried:
                    continue
                tried.add(entry)
                inside = [
                    node for node in self._cached_scope_children[state][entry] if not isinstance(node, nodes.MapExit)
                ]
                if len(inside) != 1 or not isinstance(inside[0], nodes.NestedSDFG):
                    continue
                body = inside[0].sdfg
                guards = [block for block in body.nodes() if isinstance(block, ConditionalBlock)]
                # A guard reading data would have the host read device data
                if not guards or any(
                    condition.get_free_symbols() & body.arrays.keys()
                    for block in guards
                    for condition, _ in block.branches
                    if condition is not None
                ):
                    continue
                # 0 is a state split that moved no guard: the cached scopes are stale all the same
                if hoist_map_invariant_guards(state.sdfg, target=entry) is not None:
                    changed = True
                    self.cache_scopes(sdfg)
                    break
            else:
                return changed

    def fission_kernels_over_maps(self, sdfg: SDFG) -> bool:
        """Split a kernel whose body has a map beside other work into one kernel per part, each collapsed with its map.

        Separates per-thread sequential maps (and per-level guards/counts) so each map becomes a kernel over its
        own axes; the non-offloaded CPU form stays one parallel region. Returns whether any kernel was split.
        """
        changed = False
        for state, entry in self.kernel_maps(sdfg):
            children = state.scope_children()[entry]
            inner = [node for node in children if isinstance(node, nodes.MapEntry)]
            body = self.nested_body_with_maps(children)
            if body is not None:
                # A nested whole body splits per ordered block; fission widens values handed to later blocks.
                if not MapFission.can_be_applied_to(state.sdfg, map_entry=entry, nested_sdfg=body, expr_index=1):
                    continue
            else:
                # A map beside other work splits too; access nodes between parts mark kernel boundaries
                # widened by fission along the kernel's axes.
                parts = [node for node in children if not isinstance(node, (nodes.MapExit, nodes.AccessNode))]
                if not inner or len(parts) < 2:
                    continue
                # Handing data between parts pays a launch each, so require two wide maps walked sequentially, or one
                # that fills an array a later part reads: that array is in memory either way, and the split only moves
                # its axis onto the threads. A wide reduction feeding scalar work stays one block per row.
                linked = any(isinstance(node, nodes.AccessNode) for node in children) or any(
                    edge.data.wcr is not None for edge in state.in_edges(state.exit_node(entry))
                )
                lone = linked and self.wide_maps(state, entry, inner) < 2
                producers = self.array_producers(state, entry, inner) if lone else []
                if lone and not producers:
                    continue
                # A nested part walking a wide map cannot collapse and stays one kernel; later tiling may
                # parallelize its rows.
                nested_maps = [
                    node
                    for child in children
                    if isinstance(child, nodes.NestedSDFG)
                    for node, parent in child.sdfg.all_nodes_recursive()
                    if isinstance(node, nodes.MapEntry)
                ]
                if linked and self.wide_maps(state, entry, nested_maps) > 0:
                    continue
                # A transient between parts also named inside a part's inner map cannot split: MapFission widens
                # that inner memlet once per scope, so the parts stay one kernel.
                between = OrderedSet(
                    node.data
                    for node in children
                    if isinstance(node, nodes.AccessNode)
                    and any(edge.dst is not state.exit_node(entry) for edge in state.out_edges(node))
                )
                if any(
                    isinstance(node, nodes.AccessNode) and node.data in between
                    for map_entry in inner
                    for node in state.scope_subgraph(map_entry, include_entry=False, include_exit=False).nodes()
                ):
                    continue
                # A transient sized by kernel parameters has no widened form over the kernel axes; parts stay
                # one kernel.
                params = OrderedSet(entry.map.params)
                if any(
                    isinstance(node, nodes.AccessNode)
                    and params & OrderedSet(str(free) for free in state.sdfg.arrays[node.data].free_symbols)
                    for node in children
                ):
                    continue
                # An empty ordering tasklet is not a part (fission would launch it); restore it if fission declines.
                bypassed = self.bypass_ordering_tasklets(state, children)
                if not MapFission.can_be_applied_to(state.sdfg, map_entry=entry):
                    self.restore_ordering_tasklets(state, bypassed)
                    continue
                readers = self.readers_to_nest(state, entry, producers) if producers else []
                if readers and not self.shares_outside(state, entry, readers):
                    nest_state_subgraph(state.sdfg, state, SubgraphView(state, readers))
            parent, params = state.entry_node(entry), list(entry.map.params)
            if body is not None:
                MapFission.apply_to(state.sdfg, map_entry=entry, nested_sdfg=body, expr_index=1, annotate=False)
            else:
                MapFission.apply_to(state.sdfg, map_entry=entry, annotate=False)
            # MapFission propagated this state, the only one it changed: inlining below composes those memlets
            changed = True
            # A part holding one map and nothing else becomes one kernel over both; nested body parts sit inside it.
            places = [(state, parent)] if body is None else [(part_state, None) for part_state in body.sdfg.states()]
            for part_state, scope in places:
                for part in list(part_state.scope_children()[scope]):
                    if not isinstance(part, nodes.MapEntry) or part.map.params != params:
                        continue
                    self.inline_part_body(part_state, part)
                    held = [node for node in part_state.scope_children()[part] if isinstance(node, nodes.MapEntry)]
                    if len(held) == 1 and MapCollapse.can_be_applied_to(
                        part_state.sdfg, outer_map_entry=part, inner_map_entry=held[0]
                    ):
                        MapCollapse.apply_to(part_state.sdfg, outer_map_entry=part, inner_map_entry=held[0])
        return changed

    @staticmethod
    def nested_body_with_maps(children: list[nodes.Node]) -> nodes.NestedSDFG | None:
        """The nested SDFG that is a kernel's whole body when >=2 top-level blocks hold maps and no transient
        links them (fission would widen a kernel-local buffer to a global one)."""
        inside = [node for node in children if not isinstance(node, nodes.MapExit)]
        if len(inside) != 1 or not isinstance(inside[0], nodes.NestedSDFG):
            return None
        body = inside[0]
        holding = [
            block
            for block in body.sdfg.nodes()
            if any(isinstance(node, nodes.MapEntry) for node, parent in block.all_nodes_recursive())
        ]
        # One state with a map beside other work splits only when no part reads what a map part writes.
        if len(holding) == 1 and len(body.sdfg.nodes()) == 1 and isinstance(holding[0], SDFGState):
            state = holding[0]
            top = state.scope_children()[None]
            parts = [node for node in top if not isinstance(node, (nodes.AccessNode, nodes.MapExit))]
            outputs = [edge.dst for node in top if isinstance(node, nodes.MapExit) for edge in state.out_edges(node)]
            if len(parts) < 2 or any(state.out_degree(node) > 0 for node in outputs):
                return None
            return body
        if len(holding) < 2:
            return None
        seen: set[str] = set()
        for block in body.sdfg.nodes():
            names = {
                node.data
                for node, parent in block.all_nodes_recursive()
                if isinstance(node, nodes.AccessNode)
                and parent.sdfg is body.sdfg
                and body.sdfg.arrays[node.data].transient
            }
            if names & seen:
                return None
            seen |= names
        return body

    @staticmethod
    def wide_maps(state: SDFGState, entry: nodes.MapEntry, inner: list[nodes.MapEntry]) -> int:
        """How many of the maps ``inner`` in the kernel ``entry`` span more than a small extent. A map whose range
        reads data (a CSR row ``A_row[i]:A_row[i + 1]``) is irregular work a thread block shares, not a wide map."""
        facts = SymbolResolver().facts_at(state, entry)
        return sum(
            not any(not conn.startswith("IN_") for conn in node.in_connectors)
            and not all(is_small_extent(symbolic.pystr_to_symbolic(size), facts) for size in node.map.range.size())
            for node in inner
        )

    def array_producers(
        self, state: SDFGState, entry: nodes.MapEntry, inner: list[nodes.MapEntry]
    ) -> list[nodes.MapEntry]:
        """The wide maps of ``inner`` that write, without reducing, an array the rest of the kernel reads; none if a
        part walks such an array in a loop. Fission widens the array with the kernel axes leading, so one thread would
        walk it with their extent as its stride."""
        found: list[nodes.MapEntry] = []
        for part in inner:
            if not self.wide_maps(state, entry, [part]):
                continue
            for edge in state.out_edges(state.exit_node(part)):
                filled = edge.dst
                if edge.data.wcr is not None or not isinstance(filled, nodes.AccessNode):
                    continue
                if not isinstance(state.sdfg.arrays[filled.data], data.Array):
                    continue
                readers = [read.dst for read in state.out_edges(filled) if read.dst is not state.exit_node(entry)]
                if any(
                    isinstance(region, LoopRegion)
                    for reader in readers
                    if isinstance(reader, nodes.NestedSDFG)
                    for region in reader.sdfg.all_control_flow_regions(recursive=True)
                ):
                    return []
                if readers:
                    found.append(part)
        return list(dict.fromkeys(found))

    @staticmethod
    def readers_to_nest(state: SDFGState, entry: nodes.MapEntry, producers: list[nodes.MapEntry]) -> list[nodes.Node]:
        """What kernel ``entry`` does beside ``producers`` and what feeds them, to nest so that fission keeps it one
        part; nothing if it is one part already."""
        before = set()
        for part in producers:
            before |= set(state.scope_subgraph(part).nodes())
        pending = list(producers)
        while pending:
            for edge in state.in_edges(pending.pop()):
                if edge.src is not entry and edge.src not in before:
                    before.add(edge.src)
                    pending.append(edge.src)
        exit_ = state.exit_node(entry)
        # What the producers fill and what leaves the kernel stays between the parts, outside the nest
        rest = [
            node
            for node in state.scope_subgraph(entry, include_entry=False, include_exit=False).nodes()
            if node not in before
            and not (
                isinstance(node, nodes.AccessNode)
                and (
                    any(edge.src in before for edge in state.in_edges(node))
                    or all(edge.dst is exit_ for edge in state.out_edges(node))
                )
            )
        ]
        return rest if sum(not isinstance(node, nodes.AccessNode) for node in rest) > 1 else []

    @staticmethod
    def shares_outside(state: SDFGState, entry: nodes.MapEntry, readers: list[nodes.Node]) -> bool:
        """Whether fission would widen an array for the parts of the kernel ``entry`` that something outside of the
        kernel accesses too, once ``readers`` are nested. Fission keeps an array between the parts as it is while every
        access names its own iteration's part, but a nested SDFG takes the whole array. An array whose access nodes in
        the kernel all move into the nest is not between the parts: it leaves through the kernel's exit unwidened."""
        inside = set(state.scope_subgraph(entry).nodes())
        ends = OrderedSet(end for node in readers for edge in state.all_edges(node) for end in (edge.src, edge.dst))
        taken = {node.data for node in ends if isinstance(node, nodes.AccessNode)}
        between = {node.data for node in inside - set(readers) if isinstance(node, nodes.AccessNode)}
        return any(
            node.data in taken & between and node not in inside
            for other in state.sdfg.states()
            for node in other.data_nodes()
        )

    @staticmethod
    def bypass_ordering_tasklets(
        state: SDFGState, children: list[nodes.Node]
    ) -> list[tuple[nodes.Tasklet, list[MultiConnectorEdge[Memlet]], list[MultiConnectorEdge[Memlet]]]]:
        """Replace empty ordering tasklets among ``children`` by predecessor-to-successor ordering edges; return
        per replaced tasklet its old edges and the edges added in its place."""
        relays = [
            node
            for node in children
            if isinstance(node, nodes.Tasklet)
            and not node.in_connectors
            and not node.out_connectors
            and not node.code.as_string.strip()
            and state.in_degree(node) > 0
            and state.out_degree(node) > 0
        ]
        bypassed = []
        for relay in relays:
            removed = list(state.all_edges(relay))
            added = [
                state.add_nedge(before, after, Memlet())
                for before in OrderedSet(edge.src for edge in state.in_edges(relay))
                for after in OrderedSet(edge.dst for edge in state.out_edges(relay))
                if not any(edge.data.is_empty() for edge in state.edges_between(before, after))
            ]
            state.remove_node(relay)
            bypassed.append((relay, removed, added))
        return bypassed

    @staticmethod
    def restore_ordering_tasklets(
        state: SDFGState,
        bypassed: list[tuple[nodes.Tasklet, list[MultiConnectorEdge[Memlet]], list[MultiConnectorEdge[Memlet]]]],
    ) -> None:
        """Undo :meth:`bypass_ordering_tasklets`: drop the added ordering edges, put each tasklet and its edges back."""
        for relay, removed, added in reversed(bypassed):
            for edge in added:
                state.remove_edge(edge)
            state.add_node(relay)
            for edge in removed:
                state.add_edge(edge.src, edge.src_conn, edge.dst, edge.dst_conn, edge.data)

    @staticmethod
    def inline_part_body(state: SDFGState, part: nodes.MapEntry) -> None:
        """Push the guards of the nested SDFG a fissioned kernel part holds into its maps and inline it, so the map
        it holds sits right under the part."""
        held = [node for node in state.scope_children()[part] if isinstance(node, nodes.NestedSDFG)]
        if len(held) != 1:
            return
        while True:
            moved = move_guards_into_maps(held[0].sdfg)
            inlined = held[0].sdfg.apply_transformations_repeated([InlineSDFG], validate=False)
            if not moved and not inlined:
                break
        if InlineSDFG.can_be_applied_to(state.sdfg, nested_sdfg=held[0]):
            InlineSDFG.apply_to(state.sdfg, nested_sdfg=held[0])

    def assign_schedules(self, sdfg: SDFG, host_level: bool = True) -> None:
        """``GPU_Device`` at a host level, ``Sequential`` below one; a taskloop keeps its body host-level.

        A map already ``GPU_Device`` keeps its interior, thread-block maps included, so a kernel can hold more than
        one parallel map; the device specialization later gives a kernel's inner loops to threads as well. Host maps
        that launch nothing follow the CPU sequential rule, with inner maps in its one parallel region; without
        taskloops top-level maps are the kernels.
        """

        def walk(state: SDFGState, entry, host_level: bool) -> None:
            for node in self._cached_scope_children[state].get(entry, ()):
                if isinstance(node, nodes.MapEntry):
                    if host_level and node.map.schedule == dtypes.ScheduleType.GPU_Device:
                        # Already offloaded: its interior, including thread-block maps, is resolved.
                        continue
                    pinned = node in self._host_pinned
                    is_kernel = self.is_kernel(node, host_level)
                    was_sequential = node.map.schedule == dtypes.ScheduleType.Sequential
                    self.set_schedule(
                        node, dtypes.ScheduleType.GPU_Device if is_kernel else dtypes.ScheduleType.Sequential
                    )
                    walk(state, node, host_level and not is_kernel and not pinned)
                    if (
                        host_level
                        and not is_kernel
                        and not was_sequential
                        and sequential_reason(
                            state, node, node.map.range.num_elements(), SymbolResolver().facts_at(state, node)
                        )
                        is None
                    ):
                        inner = self.host_maps_under(state, node)
                        if inner is not None:
                            node.map.schedule = dtypes.ScheduleType.CPU_Multicore
                            for scope in inner:  # one parallel region: the outermost map is the threaded one
                                scope.map.schedule = dtypes.ScheduleType.Sequential

                elif isinstance(node, nodes.LibraryNode):
                    self.set_schedule(
                        node, dtypes.ScheduleType.GPU_Device if host_level else dtypes.ScheduleType.Sequential
                    )

                elif isinstance(node, nodes.NestedSDFG):
                    # A nested SDFG at a host level is a host level of its own.
                    self.assign_schedules(node.sdfg, host_level)

        for state in sdfg.states():
            walk(state, None, host_level)

    def host_maps_under(self, state: SDFGState, entry: nodes.MapEntry) -> list[nodes.MapEntry] | None:
        """The threaded maps in the scope of ``entry``, nested SDFGs included; None when the scope holds device work."""
        threaded = []
        pending = list(self._cached_scope_children[state].get(entry, ()))
        while pending:
            node = pending.pop()
            if isinstance(node, (nodes.MapEntry, nodes.LibraryNode)) and has_GPU_schedule(node):
                return None
            if isinstance(node, nodes.MapEntry):
                if node.map.schedule == dtypes.ScheduleType.CPU_Multicore:
                    threaded.append(node)
                pending += self._cached_scope_children[state].get(node, ())
            elif isinstance(node, nodes.NestedSDFG):
                for n, _ in node.sdfg.all_nodes_recursive():
                    if isinstance(n, (nodes.MapEntry, nodes.LibraryNode)) and has_GPU_schedule(n):
                        return None
                    if isinstance(n, nodes.MapEntry) and n.map.schedule == dtypes.ScheduleType.CPU_Multicore:
                        threaded.append(n)
        return threaded

    def isolate_host_library_nodes(self, sdfg: SDFG) -> bool:
        """Give each host-kept library node its own state when its state has device work.

        Otherwise hybrid resolution moves the state's arrays to the device and the host call reads device memory;
        a pinned host map gets its own state the same way. Returns whether any state was split.
        """
        changed = False
        pending = list(sdfg.states())
        while pending:
            state = pending.pop()
            scopes = state.scope_dict()
            top = [node for node in state.nodes() if scopes[node] is None]
            for node in top:
                pinned = node in self._host_pinned
                if not (pinned or isinstance(node, nodes.LibraryNode)) or has_GPU_schedule(node):
                    continue
                if not any(self.is_device_work(other) for other in top if other is not node):
                    continue
                if pinned:
                    isolated = isolate_map(state, node)
                    # the split-off upstream state comes before; a loop or branch there was not split
                    before = isolated.parent_graph.predecessors(isolated)
                    pending += [state, *(block for block in before if isinstance(block, SDFGState))]
                    changed = True
                    break
                if not isolate_nested_sdfg(state, node, test_if_applicable=True):
                    continue
                pre, _, post = isolate_nested_sdfg(state, node)
                pending += [pre, post]
                changed = True
                break
        return changed

    def isolate_callbacks(self, sdfg: SDFG) -> bool:
        """Give each callback its own state if its state holds other work, which can go to the device while the callback
        reads the same data on the host. Returns whether any state was split."""
        changed = False
        pending = (
            [state for nested in sdfg.all_sdfgs_recursive() for state in nested.states()] if self._callbacks else []
        )
        while pending:
            state = pending.pop()
            code = [node for node in state.scope_children()[None] if isinstance(node, nodes.CodeNode | nodes.EntryNode)]
            callback = next((node for node in code if node in self._callbacks), None)
            if callback is None or len(code) == 1:
                continue
            if isolate_nested_sdfg(state, callback, test_if_applicable=True):
                pre, _, post = isolate_nested_sdfg(state, callback)
                pending += [pre, post]
                changed = True
        return changed

    def callback_arrays(self, sdfg: SDFG, state: SDFGState) -> OrderedSet[str]:
        """The arrays that the callbacks of ``state`` read and write, on the host."""
        arrays: OrderedSet[str] = OrderedSet()
        for node in state.nodes():
            if node in self._callbacks:
                arrays |= self.get_arrays_used_by_node(sdfg, state, node)
        return arrays

    def set_schedule(self, node, schedule: dtypes.ScheduleType) -> None:
        # Sequential specifically: Default can be lowered to CUDA in the wrong places.
        if schedule is dtypes.ScheduleType.Sequential and has_GPU_schedule(node):
            raise RuntimeError(
                "Invalid SDFG for OffloadToAccelerator pass. All maps must have default or CPU "
                f"schedule before pass. Node {node} has schedule type {get_schedule(node)}"
            )
        node.schedule = schedule

    def get_arrays_used_by_edge(self, sdfg: SDFG, state: SDFGState, edge, is_out_edge: bool):
        if edge.data and not edge.data.is_empty():
            data_name = edge.data.data

            if is_array(data_name, sdfg):  # array access on edge
                return OrderedSet([data_name])

            elif is_view(data_name, sdfg):  # view -> we need to find the corresponding view access node by iteration.
                for n in state.data_nodes():
                    if n.data == data_name:
                        if is_out_edge:
                            return get_data_used_by_outgoing_access_nodes(sdfg, state, n)
                        return get_data_used_by_incoming_access_nodes(sdfg, state, n)

            elif is_scalar(data_name, sdfg):  # might be a scalar access of an array slice
                if is_out_edge:
                    if isinstance(edge.dst, nodes.AccessNode):
                        return get_data_used_by_outgoing_access_nodes(sdfg, state, edge.dst)
                else:
                    if isinstance(edge.src, nodes.AccessNode):
                        return get_data_used_by_incoming_access_nodes(sdfg, state, edge.src)

            elif is_stream(data_name, sdfg):
                # A Stream has its own device push/pop protocol and codegen allocation; it is not placed or copied here.
                return OrderedSet()

            else:
                raise RuntimeError(f"edge {edge} carries {edge.data}, which is neither an array, a scalar nor a view")

        return OrderedSet()

    def host_preferred_arrays(self, sdfg: SDFG, state: SDFGState, node: nodes.LibraryNode) -> OrderedSet[str]:
        """Single-element INPUTS of a device library node that are cheaper kept on the host.

        Only the ``LibraryNode.coefficient_properties`` connectors qualify, whose values the host supplies. Device map
        expansions read operands inside the kernel and cannot take a host pointer. Another operand that may come from
        either memory, like a scan seed, stays where the program computes it.
        """
        preferred: OrderedSet[str] = OrderedSet()
        for edge in state.in_edges(node):
            if edge.dst_conn not in node.coefficient_properties or edge.data is None or edge.data.is_empty():
                continue
            name = edge.data.data
            # Length-1 arrays only: scalars are never placed, so naming one would violate the placement sets.
            if name in sdfg.arrays and is_length1_array(name, sdfg):
                preferred.add(name)
        return preferred

    def host_pinned_arrays_in_state(self, sdfg: SDFG, state: SDFGState) -> OrderedSet[str]:
        """Every host-pinned array of library nodes at this state's own level (device code below a kernel excluded)."""
        pinned: OrderedSet[str] = OrderedSet()
        for node in self._cached_scope_children[state].get(None, ()):
            if isinstance(node, nodes.LibraryNode):
                pinned |= self.host_pinned_arrays(sdfg, state, node)
        return pinned

    def host_pinned_arrays(self, sdfg: SDFG, state: SDFGState, node: nodes.LibraryNode) -> OrderedSet[str]:
        """Arrays this library node reaches through a host-resident connector
        (``LibraryNode.host_connectors``); a device placement would dereference a device pointer in host code."""
        if not node.host_connectors:
            return OrderedSet()
        pinned: OrderedSet[str] = OrderedSet()
        for edge in state.in_edges(node):
            if edge.dst_conn in node.host_connectors:
                pinned |= self.get_arrays_used_by_edge(sdfg, state, edge, False)
        for edge in state.out_edges(node):
            if edge.src_conn in node.host_connectors:
                pinned |= self.get_arrays_used_by_edge(sdfg, state, edge, True)
        return pinned

    def get_arrays_used_by_node(self, sdfg, state, node):
        arrays: OrderedSet[str] = OrderedSet()

        # edges
        for e in state.in_edges(node):
            arrays |= self.get_arrays_used_by_edge(sdfg, state, e, False)

        for e in state.out_edges(node):
            arrays |= self.get_arrays_used_by_edge(sdfg, state, e, True)

        # neighbouring access nodes
        arrays |= get_data_used_by_incoming_access_nodes(sdfg, state, node)
        arrays |= get_data_used_by_outgoing_access_nodes(sdfg, state, node)

        return arrays

    # Data Analysis: traverse the graph and sort all accessed arrays into gpu and cpu sets

    def get_data_locations_of_map(self, sdfg: SDFG, state: SDFGState, map_entry: nodes.MapEntry):
        """Find arrays accessed by a map and classify them as GPU or CPU.

        Arrays are GPU only when any enclosing parent map is GPU-scheduled; otherwise CPU. Returns
        ``(gpu_set, cpu_set)``.
        """

        # helper to validate data and add it to correct set
        def _add_data(
            data_name: str, gpu_set: OrderedSet[str], cpu_set: OrderedSet[str], is_gpu: bool, host_level: bool = False
        ) -> None:
            if data_name in gpu_set:  # has already been accessed on GPU
                if not is_gpu:  # is now accessed on CPU
                    if host_level:
                        # A launcher staging on the host for a kernel is a hybrid state, not an error.
                        cpu_set.add(data_name)
                        return
                    raise RuntimeError(
                        f"GPU->CPU inside a map ({data_name}): an inner sequential map still runs as a kernel, so "
                        "data under a GPU map has to stay on the GPU"
                    )

            elif data_name in cpu_set:  # has already been accessed on CPU
                if is_gpu:  # is now accessed on GPU
                    gpu_set.add(data_name)

            else:
                assert isinstance(data_name, str), f"{data_name} -> {data_name.__class__.__name__}"
                (gpu_set if is_gpu else cpu_set).add(data_name)

        # main work horse, can recurse to nested maps
        def _recursive_helper(
            sdfg: SDFG,
            state: SDFGState,
            map_entry: nodes.MapEntry,
            gpu_set: OrderedSet[str],
            cpu_set: OrderedSet[str],
            is_gpu: bool,
            host_level: bool = True,
        ):
            is_gpu = is_gpu or map_entry.map.schedule in dtypes.GPU_SCHEDULES  # TODO Q: how not to hardcode?
            # A host map launches the kernels under it as a taskloop does, so its body says where its data lives
            launcher = map_entry in self._taskloops or map_entry in self._host_map_entries
            host_level = host_level and launcher

            # get all nodes within this map's scope
            map_nodes = [n for n, parent in self._cached_scopes[state].items() if parent is map_entry]

            # input & output nodes
            input_and_output = get_data_used_by_incoming_access_nodes(
                sdfg, state, map_entry
            ) | get_data_used_by_outgoing_access_nodes(sdfg, state, state.exit_node(map_entry))
            if launcher:
                pass  # transparent for now, resolved below once the body has spoken
            elif is_gpu:
                gpu_set |= input_and_output
            else:
                cpu_set |= input_and_output

            # internal nodes
            for node in map_nodes:
                if isinstance(node, nodes.MapEntry):  # recurse on inner map
                    _recursive_helper(sdfg, state, node, gpu_set, cpu_set, is_gpu, host_level)

                elif isinstance(node, nodes.AccessNode):  # find accessed arrays -> add
                    # Staging between a launcher and a kernel says nothing about where data belongs.
                    if not host_level:
                        for name in get_data_used_by_outgoing_access_nodes(sdfg, state, node):
                            _add_data(name, gpu_set, cpu_set, is_gpu, host_level)

                elif isinstance(node, nodes.Tasklet):  # find accessed arrays -> add
                    for name in self.get_arrays_used_by_node(sdfg, state, node):
                        _add_data(name, gpu_set, cpu_set, is_gpu, host_level)

                elif isinstance(node, (ControlFlowRegion)):
                    g, c = self.get_data_locations_of_cfregion(sdfg, node)
                    if not is_gpu:
                        gpu_set |= g
                        cpu_set |= c
                    else:
                        gpu_set |= g | c

                elif isinstance(node, nodes.LibraryNode):
                    # Launched from the host, reading device memory: the schedule around it says nothing.
                    on_gpu = is_gpu or has_GPU_schedule(node)
                    # Host pins matter only to host-issued calls; inside a kernel the expansion is device code.
                    host_side = (
                        OrderedSet()
                        if is_gpu
                        else (
                            self.host_pinned_arrays(sdfg, state, node) | self.host_preferred_arrays(sdfg, state, node)
                        )
                    )
                    for name in self.get_arrays_used_by_node(sdfg, state, node):
                        _add_data(name, gpu_set, cpu_set, on_gpu and name not in host_side, host_level)

                elif isinstance(node, nodes.NestedSDFG):
                    if is_gpu:
                        pass  # inside a kernel everything below is on the device already
                    else:
                        g, c = self.get_data_locations_of_nested_sdfg(sdfg, state, node)
                        gpu_set |= g
                        cpu_set |= c

                elif isinstance(node, nodes.MapExit):
                    pass

                else:
                    raise RuntimeError(
                        f"unhandled node {node.label} of type {type(node).__name__} inside map "
                        f"{map_entry} in state {state}"
                    )

            if launcher:
                # Unclaimed by the body means device data, or every iteration pays for a copy of it. A callback claims
                # its data also where the edge of its Python state keeps it out of the map's scope.
                gpu_set |= input_and_output - cpu_set - self.callback_arrays(sdfg, state)

        # function body, calls recursive helper
        gpu_set: OrderedSet[str] = OrderedSet()
        cpu_set: OrderedSet[str] = OrderedSet()
        _recursive_helper(sdfg, state, map_entry, gpu_set, cpu_set, False)
        return gpu_set, cpu_set

    def get_data_locations_of_nested_sdfg(
        self, sdfg: SDFG, state: SDFGState, node: nodes.NestedSDFG
    ) -> tuple[OrderedSet[str], OrderedSet[str]]:
        """Where a nested SDFG wants its bound arrays, in the OUTER SDFG's names."""
        # Its hybrid states are resolved when the body is offloaded; wrapping them needs that SDFG.
        outer_hybrid = self._hybrid_states
        self._hybrid_states = OrderedSet()
        inner_gpu, inner_cpu = self.get_data_locations_of_cfregion(node.sdfg, node.sdfg)
        self._hybrid_states = outer_hybrid

        gpu_set: OrderedSet[str] = OrderedSet()
        cpu_set: OrderedSet[str] = OrderedSet()
        for edge in state.in_edges(node) + state.out_edges(node):
            if edge.data is None or edge.data.is_empty():
                continue
            connector = edge.dst_conn if edge.dst is node else edge.src_conn
            name = edge.data.data
            if connector is None or name not in sdfg.arrays:
                continue
            # A view bound to the body places its aliased array; a view itself has no storage.
            if is_view(name, sdfg) and edge.dst is node and isinstance(edge.src, nodes.AccessNode):
                names = get_data_used_by_incoming_access_nodes(sdfg, state, edge.src)
            elif is_view(name, sdfg) and edge.src is node and isinstance(edge.dst, nodes.AccessNode):
                names = get_data_used_by_outgoing_access_nodes(sdfg, state, edge.dst)
            elif is_array(name, sdfg):
                names = OrderedSet([name])
            else:
                continue
            if connector in inner_gpu:
                gpu_set |= names
            elif connector in inner_cpu:
                cpu_set |= names
        return gpu_set, cpu_set

    def get_data_locations_of_state(self, sdfg: SDFG, state: SDFGState) -> tuple[OrderedSet[str], OrderedSet[str]]:
        # Top-level nodes: maps recurse over everything inside, nested control flow recurses, other scopes are CPU.
        gpu_set: OrderedSet[str] = OrderedSet()
        cpu_set: OrderedSet[str] = OrderedSet()

        # The analysis phase never mutates, so the scope map cached for this round is the current one.
        top_level_nodes = self._cached_scope_children[state][None]
        #: What a bare host tasklet touches, which is the one host use a size-1 map can lift.
        free_tasklet_data: OrderedSet[str] = OrderedSet()

        for node in top_level_nodes:
            g: OrderedSet[str] = OrderedSet()
            c: OrderedSet[str] = OrderedSet()

            # process map and all nodes within -> may be on GPU
            if isinstance(node, nodes.MapEntry):
                g, c = self.get_data_locations_of_map(sdfg, state, node)

            elif isinstance(node, nodes.MapExit):
                pass

            # a consume scope pops a host stream: everything it touches stays on the host
            elif isinstance(node, nodes.ConsumeEntry):
                for inner in state.scope_subgraph(node).nodes():
                    c |= self.get_arrays_used_by_node(sdfg, state, inner)

            elif isinstance(node, nodes.ConsumeExit):
                pass

            # library nodes are usually GPU, can be CPU
            elif isinstance(node, nodes.LibraryNode):
                host_side = self.host_pinned_arrays(sdfg, state, node) | self.host_preferred_arrays(sdfg, state, node)
                if has_GPU_schedule(node):
                    g = self.get_arrays_used_by_node(sdfg, state, node) - host_side
                    c = host_side
                else:
                    c = self.get_arrays_used_by_node(sdfg, state, node)

            # a nested SDFG at the top of a state is host code holding its own maps
            elif isinstance(node, nodes.NestedSDFG):
                g, c = self.get_data_locations_of_nested_sdfg(sdfg, state, node)

            # recurse if nested
            elif isinstance(node, ControlFlowRegion):
                g, c = self.get_data_locations_of_cfregion(sdfg, node)

            # all else is definitely on CPU
            elif isinstance(node, nodes.Tasklet):  # outside a map scope (else handled by locations_of_map) -> cpu
                c = self.get_arrays_used_by_node(sdfg, state, node)
                if node not in self._callbacks:
                    free_tasklet_data |= c

            elif isinstance(node, nodes.AccessNode):
                # A copy inside a serial host loop is host code: its containers copy once at the loop boundary,
                # not per element. Elsewhere a copy says nothing about where either side lives.
                if self.in_host_only_loop(state):
                    c = OrderedSet(
                        name
                        for edge in state.all_edges(node)
                        if isinstance(edge.src, nodes.AccessNode) and isinstance(edge.dst, nodes.AccessNode)
                        for name in (edge.src.data, edge.dst.data)
                        if not is_scalar(name, sdfg)
                    )

            else:
                raise RuntimeError(f"unhandled node {node} of type {node.__class__.__name__} in state {state}")

            gpu_set |= g
            cpu_set |= c

        references = [name for name in gpu_set if isinstance(sdfg.arrays[name], data.Reference)]
        if references:
            raise NotImplementedError(
                f"a kernel in state {state} accesses the references {references}: the offloading does not place what they "
                "refer to, so access the containers themselves"
            )

        # A name a host-issued call reads BY VALUE cannot be moved, whatever the surrounding state does.
        pinned = self.host_pinned_arrays_in_state(sdfg, state) | (self._entry_host_copies & (gpu_set | cpu_set))
        if pinned:
            cpu_set |= gpu_set & pinned
            gpu_set -= pinned

        # Hybrid states access arrays on both CPU and GPU, including a free host tasklet over device-resident
        # data; resolve them unless this is the sequential arm of a guarded specialization.
        resident: OrderedSet[str] = OrderedSet()
        if not in_sequential_specialization_arm(state) and not self.in_host_only_loop(state):
            resident = OrderedSet(
                name
                for name in free_tasklet_data
                if name in sdfg.arrays
                and sdfg.arrays[name].storage == dtypes.StorageType.GPU_Global
                # Host reads of a read-only duplicate go to its host copy
                and name not in self._read_only_duplicates
            )
        overlap = (gpu_set & cpu_set) | (resident - pinned)
        if overlap:
            called = self.callback_arrays(sdfg, state)
            if called:
                raise NotImplementedError(
                    f"state {state} calls back into Python with {called} beside device work, and no state can be "
                    "split around the callback"
                )
            self._hybrid_states.add(state)
            gpu_set |= cpu_set - pinned
            cpu_set &= pinned

        return gpu_set, cpu_set

    def get_data_locations_of_condblock(
        self, sdfg: SDFG, block: ConditionalBlock
    ) -> tuple[OrderedSet[str], OrderedSet[str]]:
        gpu_set: OrderedSet[str] = OrderedSet()
        cpu_set: OrderedSet[str] = OrderedSet()

        # get array accesses in condition
        for memlet in block.get_meta_read_memlets():
            if not memlet:
                continue
            data_name = memlet.data
            if memlet.data in sdfg.arrays and is_array(data_name, sdfg):
                cpu_set.add(memlet.data)

        # add array accesses in branches
        sides = [(branch, *self.get_data_locations_of_cfregion(sdfg, branch)) for _, branch in block.branches]
        for branch, g, c in sides:
            if holds_fallback_loop(branch):
                # A fallback arm copies inside itself, so data kept on device by other arms is device data here too,
                # not a host round-trip for the rarely-taken arm.
                device_elsewhere = OrderedSet(name for other, og, _oc in sides if other is not branch for name in og)
                gpu_set |= g | (c & device_elsewhere)
                cpu_set |= c - device_elsewhere
            else:
                gpu_set |= g
                cpu_set |= c

        return gpu_set, cpu_set

    def get_data_locations_of_loop(self, sdfg: SDFG, loop: LoopRegion) -> tuple[OrderedSet[str], OrderedSet[str]]:
        # get array accesses in init_statement, update_statement, and loop_condition
        cpu_set: OrderedSet[str] = OrderedSet()
        for memlet in loop.get_meta_read_memlets():
            if not memlet:
                continue
            data_name = memlet.data
            if data_name in sdfg.arrays and is_array(data_name, sdfg):
                cpu_set.add(data_name)

        # add array accesses in loop body
        gpu_set, c = self.get_data_locations_of_cfregion(sdfg, loop)
        cpu_set |= c

        return gpu_set, cpu_set

    def get_data_locations_of_cfblock(
        self, sdfg: SDFG, block: ControlFlowBlock
    ) -> tuple[OrderedSet[str], OrderedSet[str]]:
        if isinstance(block, SDFGState):
            return self.get_data_locations_of_state(sdfg, block)

        elif isinstance(block, ConditionalBlock):
            return self.get_data_locations_of_condblock(sdfg, block)

        elif isinstance(block, LoopRegion):
            return self.get_data_locations_of_loop(sdfg, block)

        elif isinstance(block, ControlFlowRegion):
            return self.get_data_locations_of_cfregion(sdfg, block)

        elif isinstance(block, (ReturnBlock, ContinueBlock, BreakBlock)):
            return OrderedSet(), OrderedSet()

        raise RuntimeError(f"Unknown block type: {block} of type {block.__class__.__name__}")

    def get_data_locations_of_cfregion(
        self, sdfg: SDFG, cfr: ControlFlowRegion
    ) -> tuple[OrderedSet[str], OrderedSet[str]]:
        gpu_set: OrderedSet[str] = OrderedSet()
        cpu_set: OrderedSet[str] = OrderedSet()

        # Plain state-to-state interstate assignments are host reads of arrays, not reported by the blocks
        # below; a taskloop must not hand them down to its body as device memory.
        for edge in cfr.edges():
            for data_name in edge.data.used_arrays(sdfg.arrays):
                if is_array(data_name, sdfg):
                    cpu_set.add(data_name)

        for block in cfr.bfs_nodes():
            g, c = self.get_data_locations_of_cfblock(sdfg, block)
            gpu_set |= g
            cpu_set |= c

        return gpu_set, cpu_set

    # STEP 3: Intermediate Representation
    def written_arrays(self, sdfg: SDFG) -> OrderedSet[str]:
        """Names this SDFG writes, without resolving descriptors: called between renaming and copy-descriptor
        creation, when the graph still names not-yet-registered device arrays."""
        written: OrderedSet[str] = OrderedSet()
        for state in sdfg.states():
            for node in state.data_nodes():
                if is_written(state, node):
                    written.add(node.data)
        return written

    def sdfg_to_IR(self, sdfg: SDFG):

        # remember initial non-transient array locations
        non_transients = {name for name in sdfg.arrays if not sdfg.arrays[name].transient and not is_scalar(name, sdfg)}
        initially_on_gpu: OrderedSet[str] = OrderedSet()
        initially_on_cpu: OrderedSet[str] = OrderedSet()

        for array_name in non_transients:
            if is_array_stored_on_GPU(sdfg, array_name):
                initially_on_gpu.add(array_name)
            else:
                initially_on_cpu.add(array_name)

        # create inital node (open node)
        IR = OffloadingIRNode.new_open_node(sdfg)
        IR.gpu_set = initially_on_gpu.copy()
        IR.cpu_set = initially_on_cpu.copy()  # no copy -> may cause sideeffects

        # parse entire graph
        self._loop_jump_entries: list[OffloadingIRNode] = []
        end = self._parse_to_IR(sdfg, sdfg, IR)

        # finish graph: tie the final node together with the inital close node
        end.append_node(required(IR.close))
        link_early_returns(IR)
        # Only written data is copied back: read-only inputs need no restore, and writing a nested SDFG's
        # input connector is invalid.
        written = self.written_arrays(sdfg)
        required(IR.close).gpu_set = initially_on_gpu & written
        required(IR.close).cpu_set = initially_on_cpu & written

        self._propagate_arrays(IR)

        return IR

    def _parse_to_IR(self, sdfg: SDFG, cfr: ControlFlowRegion, curr_node: OffloadingIRNode) -> OffloadingIRNode:
        # NOTE to self: ControlFlowRegion inherits from ControlFlowBlock
        block: ControlFlowBlock
        for block in cfr.bfs_nodes():
            # iterate through all (incoming) interstate edges
            in_edge_arrays: OrderedSet[str] = OrderedSet()
            for edge in cfr.in_edges(block):
                arrays = {data_name for data_name in edge.data.used_arrays(sdfg.arrays) if is_array(data_name, sdfg)}
                in_edge_arrays |= arrays

            if in_edge_arrays:
                edge_node = OffloadingIRNode.new_edge_node(block, in_edge_arrays)
                curr_node.append_node(edge_node)
                curr_node = edge_node

            # iterate through all nodes
            # non-nested state
            if isinstance(block, SDFGState):
                state: SDFGState = block
                gpu_set, cpu_set = self.get_data_locations_of_state(
                    sdfg, state
                )  # beating heart of this entire function
                state_node = OffloadingIRNode.new_state_node(state, cpu_set, gpu_set)
                curr_node.append_node(state_node)
                curr_node = state_node
                if any(isinstance(edge.dst, (BreakBlock, ContinueBlock)) for edge in cfr.out_edges(state)):
                    self._loop_jump_entries.append(state_node)

            # do nothing
            elif isinstance(block, (ReturnBlock, ContinueBlock, BreakBlock)):
                pass

            # container node with outer wrapper
            else:
                # outer node
                outer_node = OffloadingIRNode.new_open_node(block)
                curr_node.append_node(outer_node)
                curr_node = outer_node

                # if else
                if isinstance(block, ConditionalBlock):
                    cond_block: ConditionalBlock = block

                    # branch condition
                    meta_data = OrderedSet(
                        memlet.data for memlet in cond_block.get_meta_read_memlets() if memlet.data in sdfg.arrays
                    )
                    if meta_data:
                        meta_data_node = OffloadingIRNode.new_state_node(block, cpu_set=meta_data, gpu_set=OrderedSet())
                        curr_node.append_node(meta_data_node)
                        curr_node = meta_data_node

                    # parse branches and connect each branch to close node
                    for _, branch in cond_block.branches:
                        branch_end: OffloadingIRNode = self._parse_to_IR(sdfg, branch, curr_node)
                        # TODO: FIND ALL TAILS
                        branch_end.append_node(required(outer_node.close))

                # loop
                elif isinstance(block, LoopRegion):
                    loop: LoopRegion = block

                    # add meta data node if needed
                    meta_data = OrderedSet(
                        memlet.data for memlet in loop.get_meta_read_memlets() if memlet.data in sdfg.arrays
                    )
                    if meta_data:
                        meta_data_node = OffloadingIRNode.new_state_node(block, cpu_set=meta_data, gpu_set=OrderedSet())
                        curr_node.append_node(meta_data_node)
                        curr_node = meta_data_node

                    # parse body and connect to loop close node
                    # TODO: FIND ALL TAILS
                    jumps_before = len(self._loop_jump_entries)
                    curr_node = self._parse_to_IR(
                        sdfg, loop, curr_node
                    )  # linked list representing all internal nodes of loop
                    curr_node.append_node(required(outer_node.close))
                    # break/continue skips the body's tail copies; the entering state must reach the loop-end
                    # locations itself. Inner loops handled their jumps already.
                    for jump in self._loop_jump_entries[jumps_before:]:
                        if outer_node.close not in jump.next:
                            jump.append_node(required(outer_node.close))
                    del self._loop_jump_entries[jumps_before:]

                # nested region -> flatten
                elif isinstance(block, ControlFlowRegion):
                    curr_node = self._parse_to_IR(sdfg, block, curr_node)
                    curr_node.append_node(required(outer_node.close))

                else:
                    raise RuntimeError(f"Unknown block type: {block} of type {block.__class__.__name__}")

                # finish container
                self._populate_container_node_sets(outer_node)
                curr_node = required(outer_node.close)

        # TODO: FIND ALL TAILS?
        return curr_node

    def traverse_IR_after_predecessors(self, IR: OffloadingIRNode, method) -> None:
        """Apply ``method`` to each IR node once all predecessors have, holding joins until their last in-edge
        arrives while taking arms in ``node.next`` order."""
        waiting: dict[OffloadingIRNode, int] = {}

        def count(node: OffloadingIRNode) -> None:
            for next in node.next:
                waiting[next] = waiting.get(next, 0) + 1

        traverse_IR(IR, count)
        stack = [IR]
        while stack:
            node = stack.pop()
            method(node)
            ready = []
            for next in node.next:
                waiting[next] -= 1
                if waiting[next] == 0:
                    ready.append(next)
            stack.extend(reversed(ready))
        stuck = [node.debug_name for node, pending in waiting.items() if pending]
        if stuck:
            raise RuntimeError(f"the offloading IR is not a DAG: {stuck} are never reached by all predecessors")

    def _populate_container_node_sets(self, IR: OffloadingIRNode):
        self.__populate_open_node_sets(IR)
        self.__populate_close_node_sets(IR)

    def __populate_open_node_sets(self, IR: OffloadingIRNode):
        assert IR.is_open_node(), str(IR)

        # No or multiple direct children: leave sets empty and propagate later. An added fall-through arm has
        # no say in entry location; the conditional is placed for its one real arm.
        children = [child for child in IR.next if child.block not in self._fallthrough_entries]
        # A condition that reads arrays has a node of its own ahead of the arms, for the block itself
        condition = children[0] if len(children) == 1 and children[0].block is IR.block else None
        if condition is not None and IR.type == OffloadingIRNode.OPEN_COND:
            arms = [arm for arm in condition.next if arm.block not in self._fallthrough_entries]
            if len(arms) != 1 or is_own_fallback_arm(IR.block, arms[0].block):
                # Only what the condition reads is wanted on every path
                IR.cpu_set = OrderedSet(condition.cpu_set)
                return
        if len(children) != 1:
            return
        # Exception: a sole real arm that is a pinned sequential fallback copies inside itself, so its host use
        # is not an entry location and must not wrap the conditional in copies for every execution.
        if is_own_fallback_arm(IR.block, children[0].block):
            return

        # Single direct child: analyse the section using the first known location along each path; a later
        # split may add copies on other paths.
        location_on_gpu = {}

        def gather_data(node: OffloadingIRNode):
            for array_name in node.gpu_set:
                if array_name not in location_on_gpu:
                    location_on_gpu[array_name] = True

            for array_name in node.cpu_set:
                if array_name not in location_on_gpu:
                    location_on_gpu[array_name] = False

        # traverse graph
        traverse_same_level(IR, gather_data, children)

        if IR.type == OffloadingIRNode.OPEN_LOOP:
            # An array used only under conditionals is wanted where every path first uses it; disagreement or a
            # fallback arm leaves it to the predecessor.
            order: list[OffloadingIRNode] = []
            self.traverse_IR_after_predecessors(IR, order.append)
            first: dict[OffloadingIRNode, dict[str, bool | None]] = {}
            for node in reversed(order):
                found: dict[str, bool | None] = {}
                for next in node.next:
                    for name, side in first[next].items():
                        found[name] = side if found.get(name, side) == side else None
                if (
                    node is not IR
                    and node.type != OffloadingIRNode.CLOSE
                    and not in_sequential_specialization_arm(node.block)
                ):
                    found.update(dict.fromkeys(node.gpu_set, True))
                    found.update(dict.fromkeys(node.cpu_set, False))
                first[node] = found
            for name, side in first[IR].items():
                if side is not None:
                    location_on_gpu.setdefault(name, side)

        # populate IR sets
        IR.gpu_set = OrderedSet(array_name for array_name in location_on_gpu if location_on_gpu[array_name])
        IR.cpu_set = OrderedSet(array_name for array_name in location_on_gpu if not location_on_gpu[array_name])

    def __populate_close_node_sets(self, IR: OffloadingIRNode):
        assert IR.is_open_node(), str(IR)

        tails = IR.get_all_tails()
        assert tails, f"{IR.debug_name} doesn't have any tails! {IR}"

        # Single route to the section's close: use the last known location of each used array; a conditional
        # inside counts as two routes even when its arms meet again.
        if IR.has_one_route():
            # define data gathering function
            location_on_gpu = {}

            def gather_data(node: OffloadingIRNode):
                for array_name in node.gpu_set:
                    location_on_gpu[array_name] = True

                for array_name in node.cpu_set:
                    location_on_gpu[array_name] = False

            # traverse graph
            traverse_same_level(IR, gather_data)

            # populate IR sets
            required(IR.close).gpu_set = OrderedSet(
                array_name for array_name in location_on_gpu if location_on_gpu[array_name]
            )
            required(IR.close).cpu_set = OrderedSet(
                array_name for array_name in location_on_gpu if not location_on_gpu[array_name]
            )

        # Multiple tails: defer to a second pass using the next successor's GPU/CPU sets, so each branch
        # inserts its own copies.

    @staticmethod
    def exit_sets(node: OffloadingIRNode) -> tuple[OrderedSet[str], OrderedSet[str]]:
        """``(cpu, gpu)``: where ``node`` leaves its data for what follows.

        A loop CLOSE reports positions after the tail copies restore head-side locations (the tail rule in
        :meth:`eval_IR`), so an enclosing loop does not add redundant copies for arrays the loop restores.
        """
        if node.type != OffloadingIRNode.CLOSE or node.open is None or node.open.type != OffloadingIRNode.OPEN_LOOP:
            return node.cpu_set, node.gpu_set
        head = node.open
        to_gpu = node.cpu_set & head.gpu_set
        to_cpu = node.gpu_set & head.cpu_set
        return (node.cpu_set - to_gpu) | to_cpu, (node.gpu_set - to_cpu) | to_gpu

    def _propagate_arrays(self, IR: OffloadingIRNode):
        # Unused arrays retain prior status; within a state an array is either CPU or GPU.
        def propagate(node):
            # A fallback arm's tail does not decide its closing block's post-locations: it copies inside itself,
            # so other arms' locations hold after the conditional.
            block = node.open.block if node.type == OffloadingIRNode.CLOSE and node.open else node.block
            arm_tail = isinstance(block, ControlFlowBlock) and in_sequential_specialization_arm(block)
            if node.type == OffloadingIRNode.STATE and isinstance(node.block, SDFGState):
                self.place_copy_destinations(node)
            for next in node.next:
                if (
                    arm_tail
                    and next.type == OffloadingIRNode.CLOSE
                    and not in_sequential_specialization_arm(next.open.block)
                ):
                    continue
                next_arrays = next.cpu_set | next.gpu_set
                cpu_set, gpu_set = self.exit_sets(node)

                for array in cpu_set:
                    if array not in next_arrays:
                        next.cpu_set.add(array)
                for array in gpu_set:
                    if array not in next_arrays:
                        next.gpu_set.add(array)

        # A node forwards what it holds when visited, so a join must first hear from every arm.
        self.traverse_IR_after_predecessors(IR, propagate)

    def place_copy_destinations(self, node: OffloadingIRNode) -> None:
        """A top-level container-to-container copy places its destination on its source's side (else later
        readers get no copy in)."""
        state = node.block
        sdfg = required(state).sdfg
        top = self._cached_scope_children[state][None]
        for edge in required(state).edges():
            src, dst = edge.src, edge.dst
            if not (isinstance(src, nodes.AccessNode) and isinstance(dst, nodes.AccessNode)) or edge.data.is_empty():
                continue
            if src not in top or dst not in top or dst.data in node.cpu_set or dst.data in node.gpu_set:
                continue
            # A copy between a container and its own twin is this pass's placement, not the program's.
            if self.are_twins(src.data, dst.data):
                continue
            if isinstance(sdfg.arrays[dst.data], data.View) or not is_array(dst.data, sdfg):
                continue
            if src.data in node.gpu_set:
                node.gpu_set.add(dst.data)
            elif src.data in node.cpu_set:
                node.cpu_set.add(dst.data)

    def are_twins(self, a: str, b: str) -> bool:
        return b in (self._get_host_name(a), self._get_gpu_name(a)) or a in (
            self._get_host_name(b),
            self._get_gpu_name(b),
        )

    def _insert_copy_names_in_block(
        self, sdfg: SDFG, block: ControlFlowBlock, rename_dict: dict, interstate_only: bool = False
    ):
        if block is None:
            return

        cfr = block.parent_graph
        if cfr and isinstance(cfr, AbstractControlFlowRegion):
            for edge in cfr.in_edges(block):
                relevant_edge_arrays = edge.data.used_arrays(rename_dict)
                # Renaming follows where an array BEGINS, not where this edge reads it; copies are inserted later.
                for name in relevant_edge_arrays:
                    if sdfg.arrays[name].storage == dtypes.StorageType.GPU_Global:
                        edge.data.replace(name, self._get_host_name(name))

        # An EDGE node represents interstate edges reaching ``block`` (same block object as the state node);
        # do not let it fall through and apply a second rename to dataflow the state node already decided.
        if interstate_only:
            return

        if isinstance(block, SDFGState):
            self._insert_copy_names_in_state(block, rename_dict)

        elif isinstance(block, ControlFlowBlock):
            # rename meta accesses (control-flow metadata like loop bounds or conditions)
            block.replace_meta_accesses(rename_dict)
            # Nested states/blocks have their own IRNodes and are not handled recursively here.
        else:
            raise NotImplementedError(
                f"in _correct_names_in_block: IR.block unhandled type: {block} is {block.__class__.__name__}"
            )

    def _insert_copy_names_in_state(self, state: SDFGState, rename_dict: dict):
        # rename access nodes
        for access in state.data_nodes():
            if access.data in rename_dict:
                access.data = rename_dict[access.data]

        # rename edge conditions
        for edge in state.edges():
            for e in state.memlet_tree(edge):
                memlet = e.data
                if memlet is not None and not memlet.is_empty() and memlet.data in rename_dict:
                    memlet.data = rename_dict[memlet.data]

    def _insert_copy_names(self, sdfg: SDFG, IR: OffloadingIRNode):
        # make a rename dict for each IR node, then rename all such arrays in the IR.block
        def _insert_copy_names_in_node(node: OffloadingIRNode):
            rename_dict = {}
            # Decide by descriptor side, not storage spelling (``Default`` and ``CPU_Heap`` are both host): a
            # wrong identity keeps device accesses on the host name while copy-back overwrites the host array.
            for name in node.gpu_set:
                assert name in sdfg.arrays
                # A scope-local container lives where its scope runs, so it has no twin
                if sdfg.arrays[name].storage in SCOPE_LOCAL_STORAGE:
                    continue
                if not is_array_stored_on_GPU(sdfg, name):  # starts on CPU, but this access is on GPU
                    rename_dict[name] = self._get_gpu_name(name)

            for name in node.cpu_set:
                assert name in sdfg.arrays
                if is_array_stored_on_GPU(sdfg, name):  # starts on GPU, but this access is on CPU
                    rename_dict[name] = self._get_host_name(name)

            self._insert_copy_names_in_block(sdfg, node.block, rename_dict, node.type == OffloadingIRNode.EDGE)

        traverse_IR(IR, _insert_copy_names_in_node)

    def _correct_transient_storage_locations(self, sdfg: SDFG, IR: OffloadingIRNode):
        # A container accessed only inside one kernel is thread-private; any other device use (two kernels or a
        # kernel and host) makes it a cross-launch/host buffer placed by the analysis.
        touched_by: dict[str, OrderedSet[nodes.MapEntry | None]] = {}
        with_thread_blocks: dict[nodes.MapEntry | None, bool] = {None: False}
        for state in sdfg.states():
            scopes = state.scope_dict()
            for node in state.data_nodes():
                kernel = outermost_kernel(scopes, node)
                if kernel not in with_thread_blocks:
                    with_thread_blocks[kernel] = gpu_map_has_explicit_threadblocks(state, kernel)
                touched_by.setdefault(node.data, OrderedSet()).add(kernel)
        one_kernel = OrderedSet(name for name, by in touched_by.items() if len(by) == 1 and None not in by)
        on_device: OrderedSet[str] = OrderedSet()
        traverse_IR(IR, lambda node: on_device.update(node.gpu_set))
        # A register or shared-memory transient keeps the scope-local storage it was given
        seen_transients: OrderedSet[str] = OrderedSet(
            name
            for name, desc in sdfg.arrays.items()
            if desc.storage in SCOPE_LOCAL_STORAGE and (name in one_kernel or name not in on_device)
        )
        # ``Register`` is what a kernel scope resolves ``Default`` to. With thread-block maps in the kernel, the threads
        # can share the container: code generation decides, and no side is wanted for it.
        undecided: OrderedSet[str] = OrderedSet()
        for name in one_kernel:
            desc = sdfg.arrays[name]
            if desc.transient and desc.storage == dtypes.StorageType.Default:
                if with_thread_blocks[next(iter(touched_by[name]))]:
                    undecided.add(name)
                else:
                    desc.storage = dtypes.StorageType.Register
                    seen_transients.add(name)

        def drop_undecided(node: OffloadingIRNode):
            node.gpu_set -= undecided
            node.cpu_set -= undecided

        traverse_IR(IR, drop_undecided)

        def _correct_transients(node: OffloadingIRNode):
            for name in node.gpu_set:
                assert name in sdfg.arrays
                desc = sdfg.arrays[name]
                if desc.transient and name not in seen_transients:
                    desc.storage = dtypes.StorageType.GPU_Global
                    seen_transients.add(name)

            for name in node.cpu_set:
                assert name in sdfg.arrays
                desc = sdfg.arrays[name]
                if desc.transient and name not in seen_transients:
                    desc.storage = dtypes.StorageType.Default
                    seen_transients.add(name)

        traverse_IR(IR, _correct_transients)

    def eval_IR(self, sdfg: SDFG, IR: OffloadingIRNode) -> None:
        # Filled after renaming below, where a host-side write takes the host name.
        written: OrderedSet[str] = OrderedSet()
        # Copies already inserted per (block, side): loop tails and IR edges resolve to the same block,
        # so deduplicate to avoid stacking identical copy states.
        placed: dict[tuple[Any, str], dict[str, set[bool]]] = {}
        # Fills of containers nothing writes, by direction: placed ONCE, at the program's entry.
        entry_fills: dict[bool, OrderedSet[str]] = {True: OrderedSet(), False: OrderedSet()}
        # Copies of a container no enclosing loop writes, by (outermost such loop, container): see ``place_copy``.
        deferred: dict[tuple[LoopRegion, str], list[tuple[Any, Any, bool]]] = {}

        def twin_of(name: str) -> str:
            return self._get_host_name(name) if is_array_stored_on_GPU(sdfg, name) else self._get_gpu_name(name)

        def place_copy(before, after, array_names, to_gpu: bool):
            # Copies toward home only matter for a twin with writes: an unwritten twin still equals home,
            # for block-to-block copies and loop-end copies alike.
            array_names = OrderedSet(
                name
                for name in array_names
                if (is_array_stored_on_GPU(sdfg, name) != to_gpu or twin_of(name) in written)
                and name not in self._read_only_duplicates
            )
            # A twin fill for a container neither side writes carries identical bytes each time; its entry
            # value is its value throughout, so one fill at entry serves every reader instead of per-iteration refills.
            constant = OrderedSet(name for name in array_names if name not in written and twin_of(name) not in written)
            # Except inside a fallback arm, whose copies exist so the parallel arm pays none.
            if in_sequential_specialization_arm(after if after is not None else before):
                constant = OrderedSet()
            entry_fills[to_gpu] |= constant
            array_names = OrderedSet(name for name in array_names if name not in constant)
            # A copy inside loops writing neither side moves the same bytes each trip, so hoist ahead of the
            # outermost such loop; only one-direction containers qualify.
            if array_names and not in_sequential_specialization_arm(after if after is not None else before):
                kept = OrderedSet()
                for name in array_names:
                    loop = invariant_loop(after if after is not None else before, name)
                    if loop is None:
                        kept.add(name)
                    else:
                        deferred.setdefault((loop, name), []).append((before, after, to_gpu))
                array_names = kept
            place_now(before, after, array_names, to_gpu)

        def place_now(before, after, array_names, to_gpu: bool):
            point = (after, "before") if after is not None else (before, "after")
            directions = placed.setdefault(point, {})
            fresh = OrderedSet(name for name in array_names if directions.get(name) != {to_gpu})
            for name in fresh:
                directions.setdefault(name, set()).add(to_gpu)
            if fresh:
                self.create_interstate_copy(sdfg, before, after, fresh, to_gpu=to_gpu)

        def insert_copies(node, next, node_block, next_block):
            # Copy back to device only for host-side writes: an unmodified host copy matches, and writing a
            # nested SDFG's read-only input connector is invalid. An entry value nothing reads needs no copy IN,
            # as long as the host writes nothing into it either: a host-side write is a value of its own.
            cpu_set, gpu_set = self.exit_sets(node)
            gpu_copies = {
                name
                for name in cpu_set & next.gpu_set
                if name not in self._no_copy_in_needed or is_array_stored_on_GPU(sdfg, name) or name in written
            }
            if gpu_copies:
                place_copy(node_block, next_block, gpu_copies, to_gpu=True)

            cpu_copies = gpu_set & next.cpu_set
            if cpu_copies:
                place_copy(node_block, next_block, cpu_copies, to_gpu=False)

        def eval(node: OffloadingIRNode):
            for next in node.next:
                if node.cpu_set & node.gpu_set:
                    raise NotImplementedError(
                        f"state {node.debug_name} uses {node.cpu_set & node.gpu_set} on both the CPU and "
                        f"the GPU; this pass cannot place a copy inside a single state"
                    )

                # A CLOSE node has no block: copy after the region it closes; between CLOSEs or before an
                # edge, after the node.
                after = required(node.open).block if node.type == OffloadingIRNode.CLOSE else node.block
                if next.type == OffloadingIRNode.EDGE or (
                    node.type == OffloadingIRNode.CLOSE and next.type == OffloadingIRNode.CLOSE
                ):
                    insert_copies(node, next, after, None)

                else:  # the usual: copies between node -> next
                    insert_copies(node, next, node.block, next.block)

            # loop copies if applicable
            if node.type == OffloadingIRNode.OPEN_LOOP:
                top = node  # INV: top.type == OffloadingIRNode.OPEN_LOOP
                bottom = node.close  # INV: bottom.type == OffloadingIRNode.CLOSE
                tails = OffloadingIRNode.get_all_tails(top)  # INV: all are STATE or CLOSE if there's a nested loop

                gpu_copies = required(bottom).cpu_set & top.gpu_set

                if gpu_copies:
                    for tail in tails:
                        if tail.type == OffloadingIRNode.CLOSE:  # and bottom.type == OffloadingIRNode.CLOSE:
                            place_copy(required(tail.open).block, None, gpu_copies, to_gpu=True)
                        else:
                            place_copy(tail.block, None, gpu_copies, to_gpu=True)

                cpu_copies = required(bottom).gpu_set & top.cpu_set
                if cpu_copies:
                    for tail in tails:
                        if tail.type == OffloadingIRNode.CLOSE:
                            place_copy(required(tail.open).block, None, cpu_copies, to_gpu=False)
                        else:
                            place_copy(tail.block, None, cpu_copies, to_gpu=False)

        self._correct_transient_storage_locations(sdfg, IR)
        self._insert_copy_names(sdfg, IR)
        written |= self.written_arrays(sdfg)
        # Per loop, the containers written in it; taken before any copy state is added.
        loop_writes = {
            loop: {node.data for state in loop.states() for node in state.data_nodes() if is_written(state, node)}
            for loop in sdfg.all_control_flow_regions()
            if isinstance(loop, LoopRegion)
        }

        def invariant_loop(block, name: str) -> LoopRegion | None:
            """The outermost loop around ``block`` inside which neither ``name`` nor its twin is written."""
            outermost = None
            region = block.parent_graph
            while region is not None and not isinstance(region, SDFG):
                if isinstance(region, LoopRegion):
                    writes = loop_writes.get(region, ())
                    if name in writes or twin_of(name) in writes:
                        break
                    outermost = region
                region = region.parent_graph
            return outermost

        traverse_IR(IR, eval)
        # A loop requesting both directions alternates sides: one copy ahead cannot serve both and two overwrite
        # the current side, so leave those copies in place.
        for (loop, name), requests in deferred.items():
            directions = {to_gpu for _, _, to_gpu in requests}
            if len(directions) == 1:
                place_now(None, loop, OrderedSet([name]), directions.pop())
            else:
                for before, after, to_gpu in requests:
                    place_now(before, after, OrderedSet([name]), to_gpu)
        for to_gpu, names in entry_fills.items():
            if names:
                self.create_interstate_copy(sdfg, None, sdfg.start_block, names, to_gpu=to_gpu)

    # Step 4: copy insertion; create one copy state for all arrays.

    def create_interstate_copy(self, sdfg, state1, state2, array_names, to_gpu: bool):
        assert state1 is not None or state2 is not None, "invalid: both states are None"

        # An absent optional argument has nothing to copy, on whichever path the copy stands: one guard per argument
        optional = OrderedSet(name for name in sorted(array_names) if sdfg.arrays[name].optional)
        if optional and len(array_names) > 1:
            required_names = OrderedSet(name for name in array_names if name not in optional)
            for names in ([required_names] if required_names else []) + [OrderedSet([name]) for name in optional]:
                self.create_interstate_copy(sdfg, state1, state2, names, to_gpu)
            return

        # 1) insert new state
        copy_state: SDFGState
        joined = "_".join(sorted(array_names))
        direction = "to_gpu" if to_gpu else "to_host"
        label = f"copy_{joined}_{direction}"

        if state2 is not None and not to_gpu and not optional and self.joins_entry_copy(sdfg, state2, array_names):
            copy_state = self._entry_copy_state

        elif state2 is not None:
            target_graph = state2.parent_graph
            assert target_graph is not None, "copy insertion requires a parent control-flow graph (s2)"

            copy_state = target_graph.add_state_before(state2, label=label)
            if state2 is target_graph.start_block:
                target_graph.start_block = target_graph.node_id(copy_state)  # copy state becomes new start block

        elif state1 is not None:
            target_graph = state1.parent_graph or state1
            assert target_graph is not None, "copy insertion requires a parent control-flow graph (s1)"

            copy_state = target_graph.add_state_after(state1, label=label)

        # 2) create the copy map with correct names
        copy_map = {}
        name: str
        for name in sorted(array_names):
            assert name in sdfg.arrays

            if is_array_stored_on_GPU(sdfg, name):  # original array is on GPU
                if not to_gpu:  # copy goes to CPU: A -> A_host
                    copy_map[name] = self._get_host_name(name)

                else:  # copy goes to GPU: A_host -> A
                    copy_map[self._get_host_name(name)] = name

            else:  # original array is on CPU
                if to_gpu:  # copy goes to GPU: A -> A_gpu
                    copy_map[name] = self._get_gpu_name(name)

                else:  # copy goes to CPU: A_gpu -> A
                    copy_map[self._get_gpu_name(name)] = name

        # 3) build all the copies inside the new state
        for old_name, new_name in copy_map.items():
            twin = new_name if old_name in array_names else old_name
            if twin in sdfg.arrays and not sdfg.arrays[twin].transient:
                raise NotImplementedError(
                    f"the argument {twin!r} has the name of the copy that the offloading makes of another container: rename it"
                )
            # a) if first copy of this array: register new copy array with sdfg
            if new_name not in sdfg.arrays:
                self._register_new_copy_transient(sdfg, new_name, old_name)
            elif old_name not in sdfg.arrays:
                self._register_new_copy_transient(
                    sdfg,
                    old_name,
                    new_name,
                    # In loops a copy-from can register before copy-to, leaving an unknown "old_name".
                )

            # A view needs the twin descriptor but no copy: it has no storage and re-derives from its container.
            if isinstance(sdfg.arrays[old_name], data.View) or isinstance(sdfg.arrays[new_name], data.View):
                continue

            # c) add (Access Node -> Access Node) to state
            copy_in = copy_state.add_access(old_name)
            copy_out = copy_state.add_access(new_name)

            src_desc = sdfg.arrays[old_name]
            dst_desc = sdfg.arrays[new_name]
            src_subset = subsets.Range.from_array(src_desc)
            dst_subset = subsets.Range.from_array(dst_desc)

            copy_memlet = Memlet(
                data=old_name,
                subset=src_subset,
                other_subset=dst_subset,
            )

            copy_state.add_edge(copy_in, None, copy_out, None, copy_memlet)

        for name in optional:
            self.run_if_present(copy_state, name)

    @staticmethod
    def run_if_present(state: SDFGState, name: str) -> None:
        """Put ``state`` behind the test that the optional argument ``name`` was passed."""
        region = state.parent_graph
        was_start = state is region.start_block
        guard = ConditionalBlock(f"{state.label}_if_present", state.sdfg, region)
        region.add_node(guard, ensure_unique_name=True)
        for edge in region.in_edges(state):
            region.add_edge(edge.src, guard, edge.data)
        for edge in region.out_edges(state):
            region.add_edge(guard, edge.dst, edge.data)
        region.remove_node(state)
        if was_start:
            region.start_block = region.node_id(guard)
        arm = ControlFlowRegion(f"{state.label}_present", state.sdfg)
        guard.add_branch(properties.CodeBlock(f"{name} is not None"), arm)
        arm.add_node(state, is_start_block=True)

    def joins_entry_copy(self, sdfg: SDFG, before: ControlFlowBlock, array_names) -> bool:
        """Whether a copy to the host wanted before ``before`` can join the entry copy state: ``before`` is that
        state, or the start block right ahead of it (ABI staging) that reads none of the host copies."""
        entry = self._entry_copy_state
        if entry is None or entry not in sdfg.nodes():
            return False
        if before is entry:
            return True
        twins = OrderedSet(self._get_host_name(name) for name in array_names)
        return (
            before is sdfg.start_block
            and isinstance(before, SDFGState)
            and entry in sdfg.successors(before)
            and not any(node.data in twins for node in before.data_nodes())
        )

    def _register_new_copy_transient(self, sdfg: SDFG, unknown_name: str, known_name: str):
        assert known_name in sdfg.arrays
        desc = sdfg.arrays[known_name]

        new_storage = (
            dtypes.StorageType.Default if is_array_stored_on_GPU(sdfg, known_name) else dtypes.StorageType.GPU_Global
        )
        shape, dtype = desc.shape, desc.dtype  # before the isinstance: ``View`` is a mixin that declares neither
        # Keep twin layout as spelled so a renamed nested SDFG connector matches stride for stride.
        layout = {"storage": new_storage, "strides": desc.strides, "offset": desc.offset, "total_size": desc.total_size}
        if isinstance(desc, data.View):
            sdfg.add_view(unknown_name, shape, dtype, **layout)
        else:
            sdfg.add_array(unknown_name, shape, dtype, transient=True, **layout)

    def _get_host_name(self, name: str) -> str:
        """Host-side copy of ``name``."""
        return twin_name(name, "host")

    def _get_gpu_name(self, name: str) -> str:
        """Device-side copy of ``name``."""
        return twin_name(name, "gpu")

    def twin_copies(self, sdfg: SDFG, state: SDFGState) -> list | None:
        """The edges of a state that only copies whole containers to or from their twins, each named once; else None."""
        if state.number_of_nodes() == 0 or len({node.data for node in state.data_nodes()}) != state.number_of_nodes():
            return None
        copies = list(state.edges())
        for edge in copies:
            src, dst, memlet = edge.src, edge.dst, edge.data
            if not (isinstance(src, nodes.AccessNode) and isinstance(dst, nodes.AccessNode)):
                return None
            if not self.are_twins(src.data, dst.data) or memlet.is_empty() or memlet.wcr is not None or memlet.dynamic:
                return None
            descs = (sdfg.arrays[src.data], sdfg.arrays[dst.data])
            if any(type(desc) is not data.Array for desc in descs) or descs[0].shape != descs[1].shape:
                return None
            whole = [subsets.Range.from_array(desc) for desc in descs]
            if memlet.get_src_subset(edge, state) != whole[0] or memlet.get_dst_subset(edge, state) != whole[1]:
                return None
        return copies if 2 * len(copies) == state.number_of_nodes() else None

    def drop_copies_of_unchanged_data(self, sdfg: SDFG) -> None:
        """Remove twin copies whose destination already holds the value.

        The placement records wanted locations, not whether sides differ. Sides are equal and stay equal along
        paths that copy whole containers with no intervening write; a loop starts with pairs equal on entry and
        nothing in it writing them. In a nested SDFG any connector write ends every pair sharing that container.
        """
        aliased = (
            OrderedSet(name for name, desc in sdfg.arrays.items() if not desc.transient)
            if sdfg.parent_nsdfg_node is not None
            else OrderedSet()
        )
        copies = {state: self.twin_copies(sdfg, state) for state in sdfg.states()}
        redundant: list = []

        def pair(edge) -> frozenset:
            return frozenset((edge.src.data, edge.dst.data))

        def after(state: SDFGState, equal: set, record: bool = False) -> set:
            if copies[state] is None:
                written = OrderedSet(node.data for node in state.data_nodes() if is_written(state, node))
                if written & aliased:
                    written |= aliased
                return {both for both in equal if both.isdisjoint(written)}
            for edge in copies[state]:
                if record and pair(edge) in equal:
                    redundant.append((state, edge))
                written = aliased if edge.dst.data in aliased else {edge.dst.data}
                equal = {both for both in equal if both.isdisjoint(written)} | {pair(edge)}
            return equal

        def flow(region: ControlFlowRegion, equal: set) -> set | None:
            leaving: dict = {}
            for block in sdutil.dfs_topological_sort(region, [region.start_block]):
                arriving = [leaving.get(e.src, set()) for e in region.in_edges(block)]
                reached = [found for found in arriving if found is not None]
                if block is region.start_block:
                    reached.append(equal)
                if not reached or isinstance(block, (ReturnBlock, BreakBlock, ContinueBlock)):
                    leaving[block] = None
                    continue
                entering = set.intersection(*reached)
                if isinstance(block, SDFGState):
                    leaving[block] = after(block, entering, record=True)
                elif isinstance(block, ConditionalBlock):
                    arms = [flow(arm, set(entering)) for _, arm in block.branches]
                    if all(condition is not None for condition, _ in block.branches):
                        arms.append(entering)
                    arms = [found for found in arms if found is not None]
                    leaving[block] = set.intersection(*arms) if arms else None
                elif isinstance(block, LoopRegion):
                    # A pair nothing in the body writes stays equal on every path.
                    for state in block.states():
                        entering = entering & after(state, set(entering))
                    flow(block, set(entering))
                    leaving[block] = entering
                else:
                    leaving[block] = flow(block, entering)
            ends = [leaving[block] for block in region.sink_nodes() if leaving.get(block) is not None]
            return set.intersection(*ends) if ends else None

        flow(sdfg, set())
        for state, edge in redundant:
            state.remove_edge(edge)
            state.remove_nodes_from([edge.src, edge.dst])

    # OPTIMIZATION: a size-1 map is cheaper than the copies around host work beside a kernel

    def _get_boundary_in_edges(self, state: SDFGState, node, bounded_set: AbstractSet[nodes.Node]):
        # A list, not a set: the connector numbering below follows this order.
        return [e for e in state.in_edges(node) if e.src not in bounded_set]

    def _get_boundary_out_edges(self, state: SDFGState, node, bounded_set: AbstractSet[nodes.Node]):
        return [e for e in state.out_edges(node) if e.dst not in bounded_set]

    def _get_entry_nodes(self, state: SDFGState, bounded_set: AbstractSet[nodes.Node]):
        return OrderedSet(node for node in bounded_set if all(e.src not in bounded_set for e in state.in_edges(node)))

    def _get_exit_nodes(self, state: SDFGState, bounded_set: AbstractSet[nodes.Node]):
        return OrderedSet(node for node in bounded_set if all(e.dst not in bounded_set for e in state.out_edges(node)))

    def _wrap_region_in_size1_map(
        self, state: SDFGState, region_nodes: AbstractSet[nodes.Node]
    ) -> tuple[nodes.MapEntry, nodes.MapExit] | None:
        if not region_nodes:
            return None
        map_label, map_param = get_new_map_identifiers(state, "size1_wrap_region", "__wrap_i")
        map_entry, map_exit = state.add_map(
            name=map_label, ndrange={map_param: "0:1"}, schedule=dtypes.ScheduleType.GPU_Device
        )

        # MAP ENTRY
        boundary_in_edges = []
        for node in region_nodes:
            boundary_in_edges += self._get_boundary_in_edges(state, node, region_nodes)

        idx = 0
        for edge in boundary_in_edges:
            src, src_conn, dst, dst_conn = edge.src, edge.src_conn, edge.dst, edge.dst_conn
            ext_memlet = deepcopy(edge.data)
            int_memlet = deepcopy(edge.data)
            state.remove_edge(edge)

            # An empty memlet ORDERS; it carries no data and so may not carry a connector.
            if ext_memlet.is_empty():
                state.add_nedge(src, map_entry, ext_memlet)
                state.add_nedge(map_entry, dst, int_memlet)
                continue

            in_conn = f"IN_REGION_IN_{idx}"
            out_conn = f"OUT_REGION_IN_{idx}"
            map_entry.add_in_connector(in_conn)
            map_entry.add_out_connector(out_conn)
            idx += 1

            state.add_edge(src, src_conn, map_entry, in_conn, ext_memlet)
            state.add_edge(map_entry, out_conn, dst, dst_conn, int_memlet)

        # A root the rewiring missed reads nothing and stays outside the scope, invalidating its consumers'
        # paths; order it after the entry (not else-branch: unreached roots stay dangling).
        for node in region_nodes:
            if state.in_degree(node) == 0:
                state.add_nedge(map_entry, node, Memlet())

        # MAP EXIT
        boundary_out_edges = []
        for node in region_nodes:
            boundary_out_edges += self._get_boundary_out_edges(state, node, region_nodes)

        idx = 0
        for edge in boundary_out_edges:
            src, src_conn, dst, dst_conn = edge.src, edge.src_conn, edge.dst, edge.dst_conn
            int_memlet = deepcopy(edge.data)
            ext_memlet = deepcopy(edge.data)
            state.remove_edge(edge)

            if int_memlet.is_empty():  # ordering edge, see above
                state.add_nedge(src, map_exit, int_memlet)
                state.add_nedge(map_exit, dst, ext_memlet)
                continue

            in_conn = f"IN_REGION_OUT_{idx}"
            out_conn = f"OUT_REGION_OUT_{idx}"
            map_exit.add_in_connector(in_conn)
            map_exit.add_out_connector(out_conn)
            idx += 1

            state.add_edge(src, src_conn, map_exit, in_conn, int_memlet)
            state.add_edge(map_exit, out_conn, dst, dst_conn, ext_memlet)

        # The leaf half of the same rule.
        for node in region_nodes:
            if state.out_degree(node) == 0:
                state.add_nedge(node, map_exit, Memlet())

        return map_entry, map_exit

    def _subgraphs_after_removing_partition_nodes(
        self, state: SDFGState, partition_nodes: AbstractSet[nodes.Node], scope_entry=None, scope_children=None
    ) -> list[OrderedSet[nodes.Node]]:
        """Connected components of nodes in one state-graph scope after removing ``partition_nodes``.

        ``scope_entry`` is the partitioned map or None for top level; connectivity is undirected without leaving
        the scope (edges out land on boundary entry/exit nodes, not members).
        """
        visited: OrderedSet[nodes.Node] = OrderedSet()
        components: list[OrderedSet[nodes.Node]] = []
        if scope_children is None:
            scope_children = state.scope_children()
        members = scope_children[scope_entry]
        scope_nodes = OrderedSet(members)
        remaining_nodes = [n for n in members if n not in partition_nodes]

        for start in remaining_nodes:
            if start in visited:
                continue

            comp: OrderedSet[nodes.Node] = OrderedSet()
            queue = deque([start])
            visited.add(start)

            while queue:
                u = queue.popleft()
                comp.add(u)

                neighbors = OrderedSet(e.dst for e in state.out_edges(u)) | OrderedSet(e.src for e in state.in_edges(u))
                for v in neighbors:
                    if v in partition_nodes or v in visited or v not in scope_nodes:
                        continue
                    visited.add(v)
                    queue.append(v)

            components.append(comp)

        return components

    def scope_closed_partition(
        self, state: SDFGState, region: OrderedSet[nodes.Node], boundary: AbstractSet[nodes.Node]
    ) -> OrderedSet[nodes.Node] | None:
        """``region`` grown until every touched map scope lies wholly inside it, or None.

        A partition cut by dataflow can split a map scope; wrapping half invalidates scopes/validation. None when
        closing would swallow an excluded boundary (GPU map or device-wide call).
        """
        closed: OrderedSet = OrderedSet(region)
        scope_children = state.scope_children()
        queue = list(region)
        while queue:
            node = queue.pop()
            entry: nodes.EntryNode | None
            if isinstance(node, nodes.MapEntry):
                entry = node
            elif isinstance(node, nodes.MapExit):
                entry = state.entry_node(node)
            else:
                continue
            if entry is None:
                continue
            for extra in [entry, state.exit_node(entry), *scope_children[entry]]:
                if extra is None or extra in closed:
                    continue
                if extra in boundary:
                    return None
                closed.add(extra)
                queue.append(extra)
        return closed

    def convex_pieces(self, state: SDFGState, partition: OrderedSet[nodes.Node]) -> list[OrderedSet[nodes.Node]]:
        """``partition`` split so no dataflow path leaves a piece and re-enters it.

        Re-entry count along paths yields pieces; otherwise one wrapper around two tasklets joined by a shared
        read would feed a kernel between them and wait on it.
        """
        if not partition or not reenters(state, partition):
            return [partition] if partition else []
        reentries: dict[nodes.Node, int] = {}
        for node in sdutil.dfs_topological_sort(state):
            inside = node in partition
            counts = [
                reentries[e.src] + (1 if inside and e.src not in partition else 0)
                for e in state.in_edges(node)
                if e.src in reentries
            ]
            if inside or counts:
                reentries[node] = max(counts, default=0)
        pieces: dict[int, OrderedSet[nodes.Node]] = {}
        for node in partition:
            pieces.setdefault(reentries[node], OrderedSet()).add(node)
        result: list[OrderedSet[nodes.Node]] = []
        for key in sorted(pieces):
            piece = pieces[key]
            self._remove_all_outer_access_nodes_from_group(state, piece)
            # Dropping an access node a later piece reads can cut a path through it: split what is left again.
            result += self.convex_pieces(state, piece)
        return result

    def _remove_all_outer_access_nodes_from_group(self, state: SDFGState, group: MutableSet[nodes.Node]):
        def outer(group: MutableSet[nodes.Node]) -> OrderedSet[nodes.Node]:
            # An access node written by outside code stays outside even if ordering-tied to the group:
            # wrapping would let the entry take data straight from that code node.
            written_outside = OrderedSet(
                node
                for node in group
                if isinstance(node, nodes.AccessNode)
                and any(
                    e.src not in group and not isinstance(e.src, nodes.AccessNode) and not e.data.is_empty()
                    for e in state.in_edges(node)
                )
            )
            # Likewise an access node read by outside code: the exit would end its path there, not at data.
            read_outside = OrderedSet(
                node
                for node in group
                if isinstance(node, nodes.AccessNode)
                and any(
                    e.dst not in group and not isinstance(e.dst, nodes.AccessNode) and not e.data.is_empty()
                    for e in state.out_edges(node)
                )
            )
            outer_nodes = self._get_entry_nodes(state, group) | self._get_exit_nodes(state, group)
            return (
                OrderedSet(node for node in outer_nodes if isinstance(node, nodes.AccessNode))
                | written_outside
                | read_outside
            )

        nodes_to_remove = outer(group)
        while nodes_to_remove:
            group -= nodes_to_remove
            nodes_to_remove = outer(group)

    def _insert_access_between_adjacent_maps(self, state: SDFGState, map_exit: nodes.MapExit) -> None:
        # avoid illegal direct map-to-map connections by routing through an access node.
        for edge in list(state.out_edges(map_exit)):
            if not isinstance(edge.dst, nodes.MapEntry):
                continue
            if edge.data is None or edge.data.is_empty() or edge.data.data is None:
                continue

            src, src_conn, dst, dst_conn = edge.src, edge.src_conn, edge.dst, edge.dst_conn
            access = state.add_access(edge.data.data)
            out_memlet = deepcopy(edge.data)
            in_memlet = deepcopy(edge.data)

            state.remove_edge(edge)
            state.add_edge(src, src_conn, access, None, out_memlet)
            state.add_edge(access, None, dst, dst_conn, in_memlet)

    def _find_last_access_nodes_in_map_bfs(
        self, state: SDFGState, map_entry: nodes.MapEntry, map_exit: nodes.MapExit, data_names: OrderedSet[str]
    ) -> dict[str, nodes.AccessNode]:
        if not data_names:
            return {}
        last_access: dict[str, nodes.AccessNode] = {}
        queue = deque([map_entry])
        visited = {map_entry}

        while queue:
            node = queue.popleft()

            if isinstance(node, nodes.AccessNode) and node.data in data_names:
                last_access[node.data] = node

            if node is map_exit:
                continue

            for edge in state.out_edges(node):
                child = edge.dst
                if not child or child in visited:
                    continue
                visited.add(child)
                queue.append(child)

        return last_access

    def _forward_input_only_map_data(
        self, state: SDFGState, map_entry: nodes.MapEntry, map_exit: nodes.MapExit
    ) -> None:
        # Route inputs consumed only inside the map through map_exit so they are not mislabeled as constants.

        # get inputs & isolate those without corresponding outputs
        input_memlets = [
            edge.data
            for edge in state.in_edges(map_entry)
            if edge.data is not None and not edge.data.is_empty() and edge.data.data is not None
        ]
        input_only_data = OrderedSet(
            memlet.data
            for memlet in input_memlets
            if memlet.data is not None
            and all(
                edge.data is None or edge.data.is_empty() or edge.data.data != memlet.data
                for edge in state.out_edges(map_exit)
            )
        )
        # Last accesses of data entering the map and never exiting: unchanged, it would be misdetected as a constant.
        last_accesses: dict = self._find_last_access_nodes_in_map_bfs(state, map_entry, map_exit, input_only_data)

        # wire the last access through map_exit to a new outside access node
        for input_memlet in input_memlets:
            data_name = input_memlet.data
            if data_name not in last_accesses:
                continue
            last_access = last_accesses[data_name]

            # create unique connectors
            connector_index = 0
            while (
                f"IN_INPUT_ONLY_{connector_index}" in map_exit.in_connectors
                or f"OUT_INPUT_ONLY_{connector_index}" in map_exit.out_connectors
            ):
                connector_index += 1
            in_conn = f"IN_INPUT_ONLY_{connector_index}"
            out_conn = f"OUT_INPUT_ONLY_{connector_index}"

            # add new external access node & edges to it
            map_exit.add_in_connector(in_conn)
            map_exit.add_out_connector(out_conn)
            outside_access = state.add_access(required(data_name))
            # The cells of ``data_name`` only: a copy's other side is not at either end of the new path
            routed = Memlet(data=data_name, subset=deepcopy(input_memlet.subset))
            state.add_edge(last_access, None, map_exit, in_conn, routed)
            state.add_edge(map_exit, out_conn, outside_access, None, deepcopy(routed))

    def host_level_scopes(self, state: SDFGState, scope_children: dict) -> list:
        """Every scope of ``state`` running as host code: the top level and the body of each taskloop and
        host map (not below a kernel)."""
        launchers = self._taskloops | self._host_map_entries
        found: list[nodes.MapEntry | None] = [None]
        for entry in found:  # grows as launchers are met; one under a kernel is never reached
            found.extend(
                node for node in scope_children[entry] if isinstance(node, nodes.MapEntry) and node in launchers
            )
        return found

    def make_size1_map_wrappers(self, sdfg: SDFG, state: SDFGState):
        # Wrapping never adds or removes a taskloop or host map, so the scope list is read once.
        scopes = self.host_level_scopes(state, state.scope_children())
        new_maps: OrderedSet[tuple[nodes.MapEntry, nodes.MapExit]] = OrderedSet()
        for scope_entry in scopes:
            new_maps |= self.wrap_free_computation(sdfg, state, scope_entry)
        return new_maps

    def is_device_work(self, node: nodes.Node) -> bool:
        """The rule for what a host scope launches rather than runs: its device work.

        GPU maps/library nodes and nested SDFGs that launch count as device work; free host work touching device
        arrays beside them is wrapped into one size-1 kernel per connected run. A nested SDFG whose device-wide
        calls sit under its own loops is per-element host work, while one issuing a call at its level stays a
        host level and must not be wrapped into one thread.
        """
        if isinstance(node, (nodes.MapEntry, nodes.MapExit, nodes.LibraryNode)):
            return has_GPU_schedule(node)
        if not isinstance(node, nodes.NestedSDFG):
            return False
        issued = ((n, body) for body in node.sdfg.states() for n in body.scope_children()[None])
        return any(is_device_wide_libnode(n, body) for n, body in issued) or sdfg_only_launches(node.sdfg)

    @staticmethod
    def reads_host_pins_into_scalars(sdfg: SDFG, state: SDFGState, node: nodes.Node, pinned: AbstractSet[str]) -> bool:
        """Whether ``node`` reads host-pinned data (:func:`host_connector_data`) and writes only scalars."""
        if not isinstance(node, nodes.Tasklet):
            return False
        reads = [edge.data.data for edge in state.in_edges(node) if not edge.data.is_empty()]
        writes = [edge.data.data for edge in state.out_edges(node) if not edge.data.is_empty()]
        return (
            any(name in pinned for name in reads)
            and all(name in pinned or is_scalar(name, sdfg) for name in reads)
            and bool(writes)
            and all(is_scalar(name, sdfg) for name in writes)
        )

    def split_off_host_scalar_tasklets(self, sdfg: SDFG) -> bool:
        """Move the tasklets that only compute host scalars, such as the flags a kernel branches on, into a host
        state before the one holding the kernels. Kernels take the scalar by value; left beside them, the tasklets
        would be wrapped into a kernel themselves and the scalar would become a device array.

        :returns: whether any tasklet moved.
        """
        split = False
        device_written = self.data_written_by_device_code(sdfg)
        for state in list(sdfg.states()):
            top, scopes = state.scope_children()[None], state.scope_dict()
            # A host map around kernels makes the state one of both sides as a kernel beside the tasklets does
            if not any(self.touches_device_code(scopes, node) for node in state.nodes()):
                continue
            moved = self.host_scalar_tasklets(sdfg, state, top, device_written)
            if not moved:
                continue
            split = True
            region = state.parent_graph
            first = region.add_state_before(state, f"{state.label}_flags", is_start_block=region.start_block is state)
            accesses: dict[str, nodes.AccessNode] = {}

            def access(name: str) -> nodes.AccessNode:
                if name not in accesses:
                    accesses[name] = first.add_access(name)
                return accesses[name]

            for tasklet in moved:
                reads, writes = state.in_edges(tasklet), state.out_edges(tasklet)
                first.add_node(tasklet)
                for edge in reads:
                    first.add_edge(access(edge.data.data), None, tasklet, edge.dst_conn, edge.data)
                for edge in writes:
                    first.add_edge(tasklet, edge.src_conn, access(edge.data.data), None, edge.data)
                state.remove_node(tasklet)
                for edge in (*reads, *writes):
                    node = edge.src if edge.dst is tasklet else edge.dst
                    if node in state.nodes() and state.degree(node) == 0:
                        state.remove_node(node)
        return split

    def host_scalar_tasklets(
        self, sdfg: SDFG, state: SDFGState, top: list[nodes.Node], device_written: AbstractSet[str]
    ) -> OrderedSet[nodes.Tasklet]:
        """Tasklets of ``state``'s top level that can run before it on the host, in dataflow order.

        Each reads data and writes only scalars no device code writes; one that reads an array element and whose
        scalar is copied into one device code writes stays (:meth:`seeds_device_scalar`). Each input is a single element of a container
        neither device code nor ``state`` writes, or a scalar an earlier such tasklet writes. A value that a tasklet
        outside every map computes an array from stays where it is (:meth:`feeds_array_computation`).
        """
        written: dict[str, list[nodes.AccessNode]] = {}
        for node in state.data_nodes():
            if state.in_degree(node) > 0:
                written.setdefault(node.data, []).append(node)
        found: OrderedSet[nodes.Tasklet] = OrderedSet()

        def available(edge: MultiConnectorEdge) -> bool:
            source = edge.src
            if not isinstance(source, nodes.AccessNode) or edge.data.data != source.data:
                return False
            if source.data in device_written or edge.data.dynamic or edge.data.subset.num_elements() != 1:
                return False
            if state.in_degree(source) == 0:
                return source.data not in written
            return all(writer.src in found for writer in state.in_edges(source))

        for node in nx.topological_sort(state.nx):
            if node not in top or not isinstance(node, nodes.Tasklet):
                continue
            reads, writes = state.in_edges(node), state.out_edges(node)
            if (
                reads
                and writes
                and not any(edge.data.is_empty() for edge in (*reads, *writes))
                and all(available(edge) for edge in reads)
                and all(
                    is_scalar(edge.data.data, sdfg)
                    and edge.data.data not in device_written
                    and written[edge.data.data] == [edge.dst]
                    and state.in_degree(edge.dst) == 1
                    for edge in writes
                )
                and not any(self.feeds_array_computation(sdfg, edge.data.data) for edge in writes)
                and not (
                    any(not is_scalar(edge.data.data, sdfg) for edge in reads)
                    and any(self.seeds_device_scalar(state, edge.dst, device_written) for edge in writes)
                )
            ):
                found.add(node)
        return found

    def feeds_array_computation(self, sdfg: SDFG, scalar: str) -> bool:
        """Whether a tasklet outside every map computes an array element from ``scalar``, directly or through other
        scalars. That tasklet becomes a kernel, so computing ``scalar`` beside it costs no launch, while on the host
        it would cost a copy of every array ``scalar`` is computed from."""
        pending, seen = [scalar], {scalar}
        while pending:
            name = pending.pop()
            for state in sdfg.states():
                top = state.scope_children()[None]
                for edge in state.edges():
                    reader = edge.dst
                    if edge.data.data != name or reader not in top or not isinstance(reader, nodes.Tasklet):
                        continue
                    for written in (out.data.data for out in state.out_edges(reader) if not out.data.is_empty()):
                        if not is_scalar(written, sdfg):
                            return True
                        if written not in seen:
                            seen.add(written)
                            pending.append(written)
        return False

    @staticmethod
    def seeds_device_scalar(state: SDFGState, node: nodes.AccessNode, device_written: AbstractSet[str]) -> bool:
        """Whether ``node``'s value is copied into a container device code writes, such as the first value of what
        kernels accumulate into. Computed from an array element, it costs a launch on the device, and a copy of that
        array to the host otherwise."""
        return any(
            isinstance(edge.dst, nodes.AccessNode) and edge.dst.data in device_written for edge in state.out_edges(node)
        )

    def is_device_value(self, sdfg: SDFG, scalar: str) -> bool:
        """Whether device code writes ``scalar``, or is all that reads it: kernels, and tasklets outside every map
        that compute an array from it and so become kernels. A branch, a range or a container copy reads it on the
        host."""
        if scalar in self.data_written_by_device_code(sdfg):
            return True
        if any(scalar in edge.data.used_arrays(sdfg.arrays) for edge in sdfg.all_interstate_edges()) or any(
            memlet.data == scalar
            for region in sdfg.all_control_flow_regions()
            for memlet in region.get_meta_read_memlets()
        ):
            return False
        readers = [
            (state, edge)
            for state in sdfg.states()
            for node in state.data_nodes()
            if node.data == scalar
            for edge in state.out_edges(node)
            if not edge.data.is_empty()
        ]
        computes = self.feeds_array_computation(sdfg, scalar)
        return bool(readers) and all(
            (isinstance(edge.dst, nodes.MapEntry) and has_GPU_schedule(edge.dst) and edge.dst_conn.startswith("IN_"))
            or (computes and isinstance(edge.dst, nodes.Tasklet) and state.scope_dict()[edge.dst] is None)
            for state, edge in readers
        )

    def stage_host_pin_reads(self, sdfg: SDFG, state: SDFGState, scope_entry=None) -> None:
        """Route every single-element read of host-pinned data by host work to be wrapped through a scalar.

        A host tasklet reading a host-pinned result while writing an array would be wrapped into a kernel that
        dereferences the host pointer; a preceding scalar tasklet is kept out of the kernel and passed by value.
        Only direct reads at this scope's level count; a read through a scope entry is device code.
        """
        pinned = host_connector_data(state)
        if not pinned:
            return
        for node in list(state.scope_children()[scope_entry]):
            if not isinstance(node, nodes.Tasklet) or self.reads_host_pins_into_scalars(sdfg, state, node, pinned):
                continue
            for edge in list(state.in_edges(node)):
                name = edge.data.data
                if (
                    name not in pinned
                    or not isinstance(edge.src, nodes.AccessNode)
                    or edge.data.is_empty()
                    or edge.data.dynamic
                    or edge.data.subset.num_elements() != 1
                ):
                    continue
                scalar = sdfg.add_scalar(
                    f"{name}_host_elem", sdfg.arrays[name].dtype, transient=True, find_new_name=True
                )[0]
                load = state.add_tasklet(f"load_{scalar}", {"__inp"}, {"__out"}, "__out = __inp")
                staged = state.add_access(scalar)
                state.remove_edge(edge)
                state.add_edge(edge.src, edge.src_conn, load, "__inp", deepcopy(edge.data))
                state.add_edge(load, "__out", staged, None, Memlet(data=scalar, subset="0"))
                state.add_edge(staged, None, node, edge.dst_conn, Memlet(data=scalar, subset="0"))

    def wrap_free_computation(self, sdfg: SDFG, state: SDFGState, scope_entry=None):
        """Lift the host work of one hybrid host scope into kernels (:meth:`is_device_work`).

        Taskloop/host maps, callbacks and caller-kept host library nodes are boundaries like device work so closing a
        partition does not drag their whole body or run a host expansion in a one-thread kernel.
        """
        self.stage_host_pin_reads(sdfg, state, scope_entry)
        scope_children = state.scope_children()
        members = scope_children[scope_entry]
        partition_nodes: OrderedSet[nodes.Node] = OrderedSet(
            node
            for node in members
            if self.is_device_work(node)
            or isinstance(node, nodes.LibraryNode)
            or node in self._callbacks
            or (
                isinstance(node, nodes.MapEntry)
                and (node in self._taskloops or node in self._host_map_entries or node in self._host_pinned)
            )
        )
        partition_nodes |= OrderedSet(
            required(state.exit_node(node)) for node in partition_nodes if isinstance(node, nodes.MapEntry)
        )
        if scope_entry is not None:
            # The scope's own exit is its boundary, and scope_children lists it beside the body.
            partition_nodes.add(required(state.exit_node(scope_entry)))

        partitions = self._subgraphs_after_removing_partition_nodes(state, partition_nodes, scope_entry, scope_children)
        new_maps: OrderedSet[tuple[nodes.MapEntry, nodes.MapExit]] = OrderedSet()

        # each partition is wrapped into a map
        ctr = 0
        for partition in partitions:
            # Host work touching no array needs no kernel; inspect tasklet memlets since arrays go through entry/exit.
            array_access = any(
                edge.data.data and not is_scalar(edge.data.data, sdfg)
                for node in partition
                for edge in state.all_edges(node)
            )
            if not array_access:
                continue

            # Tasklets turning host-pinned data into scalars stay host work: wrapped, a kernel would dereference
            # the host pointer, while the scalar reaches kernels by value.
            pinned = host_connector_data(state)
            partition -= OrderedSet(
                node for node in partition if self.reads_host_pins_into_scalars(sdfg, state, node, pinned)
            )

            # reduce partition to nodes which need to go into wrap
            self._remove_all_outer_access_nodes_from_group(state, partition)
            ctr += 1

            # A partition is a dataflow component, but a map scope spans one: it can hold a lone MapEntry
            # whose body and exit went to another component.
            closed_partition = self.scope_closed_partition(state, partition, partition_nodes)
            if closed_partition is None:
                continue
            partition = closed_partition

            # Wrap every piece before the fix-ups: two pieces of one partition can be adjacent.
            wrappers = [
                required(self._wrap_region_in_size1_map(state, piece)) for piece in self.convex_pieces(state, partition)
            ]
            for map_entry, map_exit in wrappers:
                new_maps.add((map_entry, map_exit))

                # Avoid illegal direct map-to-map connections by routing through an access node.
                self._insert_access_between_adjacent_maps(state, map_exit)

                # Ensure all map inputs are also outputs to avoid dace erroneusly labeling them as constants
                self._forward_input_only_map_data(state, map_entry, map_exit)

        return new_maps


def twin_name(name: str, side: str) -> str:
    """The copy of ``name`` on ``side``; ``__return`` gets a buffer twin, not another return value."""
    if name.startswith("__return"):
        return f"buffer__return{name[len('__return') :]}_{side}"
    return f"{name}_{side}"


def host_connector_data(state: SDFGState) -> OrderedSet[str]:
    """Containers ``state``'s library nodes reach through host-resident connectors, scalars included."""
    return OrderedSet(
        edge.data.data
        for node in state.nodes()
        if isinstance(node, nodes.LibraryNode) and node.host_connectors
        for edge in state.all_edges(node)
        if not edge.data.is_empty() and (edge.src_conn if edge.src is node else edge.dst_conn) in node.host_connectors
    )


def reenters(state: SDFGState, region: AbstractSet[nodes.Node]) -> bool:
    """Whether a dataflow path leaves ``region`` and comes back into it."""
    frontier = [e.dst for node in region for e in state.out_edges(node) if e.dst not in region]
    seen: OrderedSet[nodes.Node] = OrderedSet()
    while frontier:
        node = frontier.pop()
        if node in seen:
            continue
        seen.add(node)
        for edge in state.out_edges(node):
            if edge.dst in region:
                return True
            frontier.append(edge.dst)
    return False


def fold_constant_tables(sdfg: SDFG, host_maps_spec: HostMapSpec = None) -> None:
    """Run ``ConstantTables(expand=False)`` on ``sdfg`` and nested host-level SDFGs after
    ``ControlFlowRaising``, skipping taskloops and pinned maps."""
    ControlFlowRaising().apply_pass(sdfg, {})
    host_map_entries = host_maps(sdfg, host_maps_spec)

    def nested_at(children: dict, entry: nodes.MapEntry | None) -> list[nodes.NestedSDFG]:
        found = []
        for node in children.get(entry, ()):
            if isinstance(node, nodes.NestedSDFG):
                found.append(node)
            elif isinstance(node, nodes.MapEntry) and node in host_map_entries:
                found.extend(nested_at(children, node))
        return found

    def fold(level: SDFG) -> None:
        ConstantTables(expand=False).apply_pass(level, {})
        for state in level.states():
            for node in nested_at(state.scope_children(), None):
                fold(node.sdfg)

    fold(sdfg)
