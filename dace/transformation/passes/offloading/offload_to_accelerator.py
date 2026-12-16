# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Decide what runs on the accelerator, and place the host/device copies that follow from it.

The pass reads the SDFG once into a small control-flow IR (:class:`OffloadingIRNode`), records per
block which arrays are wanted on the CPU and which on the GPU, propagates those sets along the
graph, and only then materializes copies -- so a copy is emitted where the location actually
changes rather than around every kernel.
"""

from collections import deque
from collections.abc import MutableSet
from collections.abc import Set as AbstractSet
from copy import deepcopy
from typing import Any

from ordered_set import OrderedSet

from dace import Memlet, data, dtypes, properties, subsets, symbolic
from dace.libraries.standard.helper import GPU_RESIDENT_STORAGES
from dace.optionals import required
from dace.sdfg import SDFG, nodes, propagation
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
    is_written,
)
from dace.symbolic import as_expr
from dace.symbolic_facts import is_small_extent
from dace.transformation import pass_pipeline as ppl
from dace.transformation.dataflow import MapCollapse, MapFission, TrivialMapElimination
from dace.transformation.helpers import isolate_nested_sdfg, isolate_small_map_axes, nest_sdfg_subgraph
from dace.transformation.interstate.map_loop_interchange import isolate_map
from dace.transformation.interstate.sdfg_nesting import InlineSDFG
from dace.transformation.passes import FuseMaps
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.analysis.loop_analysis import enclosing_loops
from dace.transformation.passes.canonicalize.guards import hoist_map_invariant_guards, move_guards_into_maps
from dace.transformation.passes.canonicalize.require_structured_control_flow import require_structured_control_flow
from dace.transformation.passes.constant_tables import ConstantTables
from dace.transformation.passes.cpu_specialization.decide_cpu_parallel_axes import (
    data_derived,
    sequential_reason,
    short_loop,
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
    enclosing_kernel,
    get_data_used_by_incoming_access_nodes,
    get_data_used_by_outgoing_access_nodes,
    get_new_map_identifiers,
    get_schedule,
    has_GPU_schedule,
    is_array,
    is_array_stored_on_GPU,
    is_length1_array,
    is_scalar,
    is_stream,
    is_view,
    link_early_returns,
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
from dace.transformation.transformation import explicit_cf_compatible


def in_sequential_specialization_arm(block) -> bool:
    """Whether ``block`` is, or is inside, the sequential arm of a guarded specialization.

    Canonicalization emits a loop it can only parallelize under a runtime condition as both arms of
    one ConditionalBlock -- a Map for the parallel case, the original LoopRegion for the fallback,
    which it pins (``pinned_by``) (``specialize_loop_under_condition`` and the scatter
    guard's dispatcher). That fallback IS host code, and it owns the copies that bring its inputs
    down; lifting its tasklets into size-1 kernels, or hoisting its copies to the program entry,
    would make every execution pay what only the rarely-taken arm needs.

    Recognized by that marker on a loop at the top level of a branch, not by "a loop under a
    conditional": amg_setup's loops under its source-level ``if n > 100`` are ordinary host code
    around device work, and wavefront skew pins loops that are no fallback at all.
    """
    current = block
    while current is not None:
        # A branch is the arm when its own top level holds the pinned fallback loop; the arm's copy
        # states sit beside that loop, not inside it.
        if (
            isinstance(current, ControlFlowRegion)
            and isinstance(current.parent_graph, ConditionalBlock)
            and any(isinstance(b, LoopRegion) and is_fallback_loop(b) for b in current.nodes())
        ):
            return True
        current = current.parent_graph
    return False


def is_own_fallback_arm(conditional: ControlFlowBlock | None, block: ControlFlowBlock | None) -> bool:
    """Whether ``block`` sits at the top level of a branch of ``conditional`` that holds a pinned fallback loop.

    Narrower than :func:`in_sequential_specialization_arm`, which is also true for every block nested deeper in
    the arm (the fallback loop's own body and the conditionals inside it): only ``conditional`` itself owns this
    arm, so only its entry location must not be taken from the arm.
    """
    if not isinstance(conditional, ConditionalBlock) or block is None:
        return False
    return any(
        block.parent_graph is branch and any(isinstance(b, LoopRegion) and is_fallback_loop(b) for b in branch.nodes())
        for condition, branch in conditional.branches
    )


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
@explicit_cf_compatible
class OffloadToAccelerator(ppl.Pass):
    """Move the work an accelerator can take to it, and insert the copies that decision implies.

    The only offloader on this branch, and what ``SDFG.apply_gpu_transformations`` runs. Where the
    transformation it replaced copied in and out around each kernel it made, this one propagates the
    wanted location of every array through the control flow first, so an array that stays on the
    device across a whole loop is copied once rather than per iteration, and a host-only branch pays
    for its copies inside that branch.
    """

    CATEGORY: str = "Offload To Accelerator"

    taskloop_overrides = properties.DictProperty(
        key_type=str,
        value_type=bool,
        default={},
        desc="Map label -> whether that map is a taskloop, deciding it outright. Final in both "
        "directions and consulted before any heuristic: a caller naming a map has looked at the "
        "kernel, and the rules have not. Maps left unnamed are classified as usual.",
    )

    def __init__(self, taskloop_overrides: dict[str, bool] | None = None, host_maps: HostMapSpec = None):
        self.taskloop_overrides = dict(taskloop_overrides) if taskloop_overrides else {}
        self._host_maps = host_maps
        self._host_map_entries: OrderedSet[nodes.MapEntry] = OrderedSet()
        self._host_pinned: OrderedSet[nodes.MapEntry] = OrderedSet()
        self._host_only_loops: dict = {}
        #: Containers :meth:`place_single_sided_data` duplicated at entry: valid on both sides all run.
        self._read_only_duplicates: OrderedSet = OrderedSet()
        #: Entry states of the empty arms :func:`add_fallthrough_branches` gave conditionals without an ``else``.
        self._fallthrough_entries: OrderedSet[SDFGState] = OrderedSet()
        self._taskloops: OrderedSet[nodes.MapEntry] = OrderedSet()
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
        """
        Applies the pass to the given SDFG.

        :param sdfg: The SDFG to apply the pass to.
        :param pipeline_results: If in the context of a ``Pipeline``, a dictionary that is populated with prior Pass
                                 results as ``{Pass subclass name: returned object from pass}``. If not run in a
                                 pipeline, an empty dictionary is expected.
        :return: Some object if pass was applied, or None if nothing changed.
        """

        # The copy analysis reads each region as a line of blocks; callers run ControlFlowRaising first (depends_on).
        require_structured_control_flow(sdfg, "OffloadToAccelerator")

        self.cache_scopes(sdfg)

        if self.lift_accumulating_copies(sdfg):
            self.cache_scopes(sdfg)

        # step 1: set schedule of maps and library nodes -> heuristic only!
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
        if self.isolate_host_library_nodes(sdfg):
            self.cache_scopes(sdfg)
        if self.read_launch_ranges_on_host(sdfg):
            self.cache_scopes(sdfg)

        # Read before any copy is placed: the staging below renames the accesses this looks at.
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
        """Read an element a host-launched kernel's range takes from data on the edge into its state, as a symbol.

        The launcher evaluates the range for the grid and the empty-grid guard, so a dynamic range connector is a host
        read of data a kernel may read too (QE newdxx's ``dace.map[0:nh_type[nt], 0:G]``). As an interstate read it
        takes the path every host read of device data takes: a host copy filled once at entry when no kernel writes
        the data, and a copy back before the read when one does. A kernel under a host map keeps its connector: its
        range may name the outer iterators.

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
            isinstance(node, nodes.AccessNode) and node.data == name and state.in_degree(node) > 0 for node in upstream
        )

    def lift_accumulating_copies(self, sdfg: SDFG) -> bool:
        """Turn a top-level copy with a WCR into the map it is: no transfer accumulates, a kernel does.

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
        """Give each single-element accumulation a host map's body hands its exit a tasklet that performs it.

        Without one the accumulation is a host read-modify-write that no node performs, and of device data no copy
        can lower it; a tasklet is host work the size-1 wrapping takes into a kernel, like any other.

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
        """Give a constant placed on the device a host twin that keeps the value, and fill the device copy at entry.

        Code generation emits a constant as a host ``constexpr`` and never allocates it, so a ``GPU_Global`` constant
        handed a kernel the host address (cp2k_density_matrix_trs4's ``np.arange(3)``, an illegal access on the
        device). The device copy is allocated for the whole run, so the entry fill reaches every kernel.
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
        """Every container this pass left in a GPU storage, qualified by the SDFG that holds it.

        This is the pass's result, and a Pipeline reads it as "did anything change": an SDFG with
        nothing on the device came back unoffloaded, which is exactly the ``None`` the Pass contract
        asks for. Names are qualified because a nested SDFG may reuse a name the parent also has.
        """
        placed: OrderedSet[str] = OrderedSet()
        for nested in sdfg.all_sdfgs_recursive():
            for name, desc in nested.arrays.items():
                if desc.storage in GPU_RESIDENT_STORAGES:
                    placed.add(f"{nested.cfg_id}.{name}")
        return placed

    def overwritten_before_any_read(self, sdfg: SDFG) -> OrderedSet[str]:
        """Signature arrays whose value on entry cannot be observed, so staging them down is dead work.

        A container that nothing ever READS -- no access node with an out-edge anywhere, no interstate
        edge naming it -- carries no information into the program. Copying it to the device before a
        kernel overwrites it is a full transfer of data that is then discarded, which for a
        write-only output is the whole array on every call.

        The copy is only dead if the device also writes ALL of it. The copy-out sends the entire
        device buffer back, so a partially written one would deliver whatever the allocation held for
        the rest -- and it is precisely the copy-in that makes those elements round-trip unchanged
        today. A single write whose subset covers the descriptor is therefore required, not merely a
        write.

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
        """True if anything reads ``name``: an access node with an out-edge, or an interstate edge.

        Interstate reads are invisible to an access-node walk -- a condition or an assignment naming
        the container has no node of its own -- so they are asked for separately, the way
        :meth:`read_outside_a_kernel` asks.
        """
        for nested in sdfg.all_sdfgs_recursive():
            for state in nested.states():
                if any(node.data == name and state.out_degree(node) > 0 for node in state.data_nodes()):
                    return True
            if any(name in edge.data.used_arrays(nested.arrays) for edge in nested.all_interstate_edges()):
                return True
        return False

    def written_in_full(self, sdfg: SDFG, name: str) -> bool:
        """True if one write to ``name`` provably touches every element of its descriptor.

        A covering SUBSET is not enough. An indirect write -- ``A[x[i], y[j]]`` -- carries the whole
        array as its subset because that is where it MIGHT land, while its volume says how many
        elements it actually writes; ``tests/transformations/gpu_transform_test.py``'s
        ``write_subset_dynamic`` covers 20x20 and writes 256 of the 400. Trusting the subset alone
        there drops the copy-in and hands the caller uninitialised memory for the rest, so the
        volume has to agree with the descriptor as well.

        The union of several partial writes could also cover the array, but a single covering write
        is what a map over the full range emits and is the only shape worth trusting here: getting
        this wrong is silent, so the analysis declines rather than reasons.
        """
        desc = sdfg.arrays[name]
        whole = subsets.Range.from_array(desc)
        for state in sdfg.states():
            # A write on only some paths leaves the others to copy out what the allocation held
            if not runs_on_every_path(state):
                continue
            for node in state.data_nodes():
                if node.data != name:
                    continue
                for edge in state.in_edges(node):
                    memlet = edge.data
                    if memlet.dynamic or memlet.wcr is not None:
                        continue
                    written = memlet.get_dst_subset(edge, state)
                    if written is None or not written.covers(whole, sdfg.facts()):
                        continue
                    if symbolic.equal(as_expr(memlet.volume), as_expr(desc.total_size), is_length=False):
                        return True
        return False

    def kernel_local_len1_arrays(self, sdfg: SDFG) -> OrderedSet[str]:
        """Length-1 transients written inside a TRIVIAL SEQUENTIAL map that a kernel encloses.

        That map is a loop of one iteration inside device code, and the array is the stack slot its
        body writes through. Both halves of the guard are load-bearing. A map with a real extent
        needs the array, because the iterations are distinct writes. A trivial map at a HOST level,
        or one carrying a GPU schedule, is not device-local at all: the schedule is what makes the
        write a register rather than a kernel argument, and a scalar handed to a kernel goes by value
        and loses the write -- which is why :meth:`place_and_copy` promoted these to arrays to begin
        with.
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
        """Every descriptor a GPU-scheduled scope writes whose value has to OUTLIVE that scope.

        A kernel writes across TWO boundaries and the analysis used to see only the first:

        * an access node OUTSIDE the scope, reached through the ``MapExit`` -- what
          :meth:`get_data_used_by_outgoing_access_nodes` reports;
        * an access node INSIDE the scope. A size-1 wrapper that pulls a tasklet and the node it
          writes into the same kernel leaves nothing at that exit, so the first test reports
          nothing and the descriptor is never claimed for the device (polybench durbin).

        Whether an inside write counts is decided by SCOPE, not by storage. Storage is still
        ``Default`` when this runs, so durbin's ``alpha`` and the kernel-local
        ``_wcr_priv_set_sum_out_sum`` are indistinguishable by it; what separates them is that
        ``alpha`` is also accessed outside the kernel that writes it. An access under a DIFFERENT
        kernel counts as outside too -- two launches cannot hand a value to each other in a
        register.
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
                    # A kernel inside a host map writes through that map's exit (mg_vcycle's sum into a scalar)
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
                if kernel is not None and state.in_degree(node) > 0:
                    written_inside.add(node.data)
                accumulations += [
                    (node.data, state.memlet_path(edge)[-1].dst) for edge in state.out_edges(node) if edge.data.wcr
                ]
        written = through_the_exit | OrderedSet(name for name in written_inside if len(kernels_per_data[name]) > 1)
        # No transfer accumulates (:meth:`lift_accumulating_copies`): what accumulates device-written data is too
        return written | OrderedSet(
            dst.data for src, dst in accumulations if src in written and isinstance(dst, nodes.AccessNode)
        )

    def scalars_staging_device_data(self, sdfg: SDFG, gpu_written: OrderedSet[str]) -> OrderedSet[str]:
        """Scalars only device code uses whose every write copies device data into them.

        On the host such a scalar costs a copy back and a by-value kernel argument, and that copy
        is asynchronous: the launch reads the host value before any synchronization says it arrived
        (ICON VT's ABI staging of ``p_diag_max_vcfl_dyn``). On the device the copy stays there.
        """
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
        """Raise if a Scalar a kernel writes would reach that kernel BY VALUE.

        ``Scalar.as_arg`` renders a pointer for ``GPU_Global`` and a plain ``double x`` parameter
        for every other storage, so a kernel handed one writes its own stack and the write is
        discarded. Nothing downstream objects -- the launch succeeds and the numbers are wrong
        (polybench durbin) -- so the placement is CHECKED here rather than trusted. A descriptor
        this pass failed to claim has to stop the compile, not reach a user as a result.
        """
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
        """Drop single-iteration maps, then scalarize the kernel locals that lost theirs.

        ``TrivialMapElimination`` declines a GPU schedule itself, so a kernel is never the map that
        goes; what goes is a one-iteration loop inside one. The filter is the DIFFERENCE across the
        elimination rather than the census before it: a map the transformation declines (a dynamic
        map range keeps one parameter alive) leaves its array under a map still, and converting that
        one would hand a kernel a by-value scalar and lose the write.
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
        # A nested SDFG holds its own scopes, so answer for it the way that cannot be wrong in the
        # direction that matters: calling it device keeps its containers out of the host staging.
        # Under a pinned map it is host code by decision (see ``maps_pinned_by_host_loops``).
        if isinstance(node, nodes.NestedSDFG):
            return not self.under_pinned_map(scopes, node)
        if isinstance(node, nodes.LibraryNode):
            return has_GPU_schedule(node)
        return enclosing_kernel(scopes, node) is not None

    def in_host_only_loop(self, state: SDFGState) -> bool:
        """Whether the innermost loop around ``state`` holds no device work at all.

        Such a loop is a serial host algorithm, and it stays host code: the arrays it touches are
        copied at its boundary, not lifted element by element into size-1 kernels. srad's region
        sum, a host double loop over ``J`` inside the time loop, launched one kernel and made two
        single-element copies per element of the region.
        """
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
        """Which side of the machine touches each top-level container, and what is written.

        Read off the graph rather than off the IR: the per-state analysis answers for one state at
        a time and its hybrid resolution rewrites the answer, so by the time the IR exists a
        container that only host code touches already reads as a device one.
        """
        host: OrderedSet[str] = OrderedSet()
        device: OrderedSet[str] = OrderedSet()
        written: OrderedSet[str] = OrderedSet()
        for state in sdfg.states():
            scopes = state.scope_dict()
            # A fallback arm's host reads are conditional, and the arm already copies what it needs
            # inside itself. Counting them here would answer a rarely-taken read with a copy every
            # execution pays for -- the exact cost the arm-local copies exist to avoid.
            fallback = in_sequential_specialization_arm(state)
            # Host means "touched by code that STAYS on the host". A free tasklet sharing its state
            # with device code does not: the hybrid resolution wraps it in a len-1 map, and a
            # container staged on the strength of that use is then written from inside a kernel.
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
        """Whether the edge between ``node`` and ``other`` copies one container into another: no code runs
        on either side, so the copy says nothing about where either container belongs (a ``return x``
        copied into ``__return``). A view is an alias, so code reached through one is a use of ``node``
        and a view nothing but containers touch is the same copy (an expanded reshape on the device)."""
        seen, pending = {node}, [other]
        while pending:
            current = pending.pop()
            if not isinstance(current, nodes.AccessNode):
                return False
            seen.add(current)
            if isinstance(sdfg.arrays.get(current.data), data.View):
                pending.extend(n for e in state.all_edges(current) for n in (e.src, e.dst) if n not in seen)
        return True

    def stage_on_host(self, sdfg: SDFG, name: str, write_back: bool) -> bool:
        """Give ``name`` a host copy, point every use at it, and copy at the SDFG's boundary.

        Declines rather than stage a written container it cannot write back: the host copy would
        hold the answer and the caller's array would not, which is a wrong number rather than a
        broken graph, so it has to be refused where it can still be seen.
        """
        sinks = sdfg.sink_nodes() if write_back else []
        if write_back and not sinks:
            return False

        existing = OrderedSet(sdfg.all_control_flow_blocks())
        self.create_interstate_copy(sdfg, None, sdfg.start_block, OrderedSet([name]), to_gpu=False)

        rename = {name: self._get_host_name(name)}
        for block in existing:
            if isinstance(block, SDFGState):
                self._insert_copy_names_in_state(block, rename)
            else:
                block.replace_meta_accesses(rename)
        for edge in sdfg.all_interstate_edges():
            edge.data.replace(name, self._get_host_name(name))

        # Every exit needs the write-back, not just one: a sink each side of a branch is two ways out.
        for sink in sinks:
            self.create_interstate_copy(sdfg, sink, None, OrderedSet([name]), to_gpu=True)
        return True

    def place_single_sided_data(self, sdfg: SDFG) -> None:
        """Give a container ONE home before the per-state placement runs.

        A signature array is put on the device wholesale so the caller can hand one down, but that
        is an ABI decision, not a placement: a container only host code touches is then device
        memory the host writes, and the per-state analysis cannot undo it because it sees one state
        at a time and its hybrid resolution answers by moving the whole state onto the device --
        which for npbench nbody's ``PE`` means wrapping a scalar accumulation into one kernel launch
        per iteration. Staging it on the host instead is both correct and free.

        Only the single-sided case is decided here. A container both sides WRITE needs coherence and
        stays with the per-state copies; one both sides only read needs none, so a single copy at
        entry serves every host read for the rest of the run.
        """
        host, device, written = self.data_sides(sdfg)
        for name in list(sdfg.arrays):
            desc = sdfg.arrays[name]
            if isinstance(desc, data.Stream):
                continue
            if desc.transient or desc.storage != dtypes.StorageType.GPU_Global or name not in host:
                continue
            if name in device and name in written:
                continue

            if name in device:
                # Read on both sides and written by neither, so the two copies can never disagree:
                # one copy at entry, and the per-state renaming already points the host reads at it.
                self.create_interstate_copy(sdfg, None, sdfg.start_block, OrderedSet([name]), to_gpu=False)
                self._read_only_duplicates.add(name)
            elif not self.stage_on_host(sdfg, name, write_back=name in written):
                continue

            # The copy states are new blocks; every later step reads scopes from the cache.
            self.cache_scopes(sdfg)

    def place_and_copy(self, sdfg: SDFG) -> None:
        """Place every array across ONE host level and copy accordingly; taskloop bodies come later."""
        # step 2:
        # Names already put through a conversion. A SIGNATURE descriptor is not rewritten in place:
        # ``preserve_abi`` stages a transient beside it and copies, so the array itself is still an
        # array on the next scan and would be requested again for ever (TSVC s332's ``result``).
        attempted: OrderedSet[str] = OrderedSet()
        entries = self.separate_returns_and_refresh_scopes(sdfg)
        # The path through a conditional that takes no arm keeps the locations the conditional was entered with.
        # Without an arm of its own, the copies after the conditional assume the taken arm ran.
        fallthroughs = add_fallthrough_branches(sdfg)
        self._fallthrough_entries = OrderedSet(required(arm.start_block) for _, arm in fallthroughs)
        if fallthroughs:
            self.cache_scopes(sdfg)
        self.initialize_device_tables_on_the_device(sdfg)

        # A round that changes the graph converts a name not converted before (``attempted`` only grows), or wraps host
        # work into kernels, which makes the containers it writes device-written. A chain of such containers (a dot's
        # result, its host-map accumulation, the store of the sum) moves one link per round, so the rounds are bounded
        # by the containers (twice: a conversion and a wrap each), not by a constant.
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
                # No validation: host reads of device storage are renamed only by ``eval_IR``, so the
                # graph is invalid until the copies exist (CloudSC's ``pap`` on an interstate edge).
                mapfusion_pass = FuseMaps(
                    strict_dataflow=True,
                    perform_vertical_map_fusion=True,
                    perform_horizontal_map_fusion=True,
                    validate=False,
                )
                mapfusion_pipeline = ppl.Pipeline([mapfusion_pass])
                mapfusion_pipeline.apply_pass(sdfg, {})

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
                name for name in (all_len1arrays - gpu_written) - attempted if not name.startswith("__return")
            }
            attempted |= to_len1_arrays | to_scalars
            # What the conversions REWROTE, not what they were asked to: both decline a descriptor
            # they cannot express (a View, an opaque handle, a signature array they may not stage),
            # and a request that is declined every round is a fixed point, not progress. Reading the
            # request instead spins until the retry budget runs out and then raises on a graph that
            # had already settled -- TSVC s332, whose non-transient ``result`` is refused each time.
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
                # A kernel writes these, so placement decides where they live: a ``Register`` pin (a demoted
                # symbol's) would keep the value in host code, handed to the kernel by value and lost.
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

            # What the wrappers BUILT, not the states that asked: a partition can be legitimately
            # declined (a lone staging node, or one computing only scalars -- covariance's ``N - 1``),
            # and a request declined every round is a fixed point, not progress.
            if rewritten or new_maps:  # sdfg has been changed
                self.cache_scopes(sdfg)
                continue  # repeat phases 2 - 4

            break  # else IR is correct for current sdfg, go on to next step

        else:
            raise RuntimeError(
                "Offloading did not settle: the copy analysis, the hybrid-state "
                "resolution and the scalar/len-1 assignment kept changing the graph "
                "for more rounds than there are containers to move."
            )

        # TODO: remove eventually
        def assert_no_scalars(node: OffloadingIRNode):
            scalars = OrderedSet(data_name for data_name in node.gpu_set | node.cpu_set if is_scalar(data_name, sdfg))
            assert not scalars, (
                f"scalars {scalars} found in {node.debug_name}\n\tgpu: {node.gpu_set}\n\tcpu: {node.cpu_set}"
            )

        traverse_IR(sdfgIR, assert_no_scalars)

        # step 4: insert copies based on IR
        self.eval_IR(sdfg, sdfgIR)
        self.drop_copies_of_unchanged_data(sdfg)
        remove_empty_return_entries(entries)
        remove_empty_fallthrough_branches(fallthroughs)

    def separate_returns_and_refresh_scopes(self, sdfg: SDFG) -> list[tuple[ControlFlowRegion, SDFGState]]:
        """Give each return its own entry state, so the copy-backs an early return needs run on its path."""
        entries = separate_early_returns(sdfg)
        if entries:
            # The analysis reads scopes from the cache, which predates the entry states.
            self.cache_scopes(sdfg)
        return entries

    def initialize_device_tables_on_the_device(self, sdfg: SDFG) -> None:
        """Fill a table kernels read on the device too, as ONE size-1 kernel per state: no copy ships it there.

        Left alone, the copy analysis ships a host-filled table down mid-run, because the hybrid
        resolution only lifts host code that shares a state with a device use of the same data --
        not a fill like CloudSC's ``imelt[0:5] = 2, 3, 4, 3, -99``, which sits beside unrelated kernels
        and is read by kernels in later states. A table the host reads as well keeps its host fill,
        and the kernel fills a device twin that every device-side state reads instead
        (CloudSC's ``iphase`` and ``zvqx``, which interstate assignments also read).
        """
        regions: dict[SDFGState, OrderedSet[nodes.Tasklet]] = {}
        for name, (state, tasklets, twin_states) in self.device_tables(sdfg).items():
            if twin_states is not None:
                tasklets = self.fill_device_twin(sdfg, state, tasklets, name, twin_states)
            regions.setdefault(state, OrderedSet()).update(tasklets)
        for state, region in regions.items():
            self._wrap_region_in_size1_map(state, region)
        if regions:
            self.cache_scopes(sdfg)

    def device_tables(self, sdfg: SDFG) -> dict[str, tuple[SDFGState, OrderedSet[nodes.Tasklet], list | None]]:
        """Tables to fill on the device: ``name -> (fill state, fill tasklets, device-side states or None)``.

        A table is a transient array longer than one element; a length-1 one becomes a by-value
        scalar and needs no copy at all. Some kernel reads it, and:

        * every write is a top-level tasklet with one output that reads only scalars, which a kernel
          takes by value -- so no array is dragged onto the device with it;
        * those writes sit in ONE state outside every loop, so the launch that replaces the copy runs
          once -- not once per iteration, nor once per state a scattered fill touches.

        Nothing else writes it, a kernel included: the host and device copies must stay equal. The
        third entry is None when nothing on the host reads it -- the fill then simply moves. Otherwise
        it lists the states that only kernels touch it in, which read the twin; a state touching it
        from both sides cannot be split by a rename, so such a table is left alone.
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
        """Clone the fill of ``name`` onto a device twin, point ``twin_states`` at it, return the clones.

        The twin takes the name the copy analysis gives a device copy, so it is exactly that copy --
        born filled instead of copied.
        """
        twin = self._get_gpu_name(name)
        desc = deepcopy(sdfg.arrays[name])
        desc.storage = dtypes.StorageType.GPU_Global
        sdfg.add_datadesc(twin, desc)
        for other in twin_states:
            self._insert_copy_names_in_state(other, {name: twin})
        target = state.add_access(twin)
        clones: OrderedSet[nodes.Tasklet] = OrderedSet()
        for tasklet in tasklets:
            clone = deepcopy(tasklet)
            state.add_node(clone)
            for edge in state.in_edges(tasklet):
                state.add_edge(edge.src, edge.src_conn, clone, edge.dst_conn, deepcopy(edge.data))
            write = state.out_edges(tasklet)[0]
            memlet = deepcopy(write.data)
            memlet.data = twin
            state.add_edge(clone, write.src_conn, target, None, memlet)
            clones.add(clone)
        return clones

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
        """Place again inside every nested SDFG that is still host code: each body is its own level.

        Its connector-bound descriptors already carry this level's storage, so the body seeds from
        that and copies only what its own control flow needs. Schedules were assigned tree-wide.

        Two kinds of body qualify, and both fail the same way when skipped -- their interstate edges
        read device arrays from host code. A taskloop body, whatever the config says, because
        ``find_taskloops`` records a map enclosing a device-wide library node unconditionally
        (npbench spmv's ``start = A_indptr[i]``); and one sitting at a state's own top level, which
        no map encloses at all (npbench scattering_self_energies' ``neigh_idx``). The level's own
        analysis only asks such a body where it wants its bound arrays -- it never places within it.
        """
        # Copy insertion added states; the cached scopes predate them.
        self.cache_scopes(sdfg)
        for state in sdfg.states():
            for node in self.host_level_nested_sdfgs(state, None):
                self.stage_device_scalar_bindings(sdfg, state, node)
                self.inherit_binding_storage(sdfg, state, node)
                body = type(self)(self.taskloop_overrides, self._host_maps)
                # Found tree-wide by ``find_taskloops``: a host map or pinned map of the body is one of these.
                body._taskloops = self._taskloops
                body._host_map_entries = self._host_map_entries
                body._host_pinned = self._host_pinned
                # The body places its own level, so it needs the state ``apply_pass`` seeds.
                body._no_copy_in_needed = body.overwritten_before_any_read(node.sdfg)
                body.cache_scopes(node.sdfg)
                body.place_and_copy(node.sdfg)
                body.offload_host_level_bodies(node.sdfg)

    def stage_device_scalar_bindings(self, sdfg: SDFG, state: SDFGState, nsdfg_node: nodes.NestedSDFG) -> None:
        """Materialize on the host a device element bound to a scalar connector host code reads.

        The lowering rule is that a scalar connector names ONE element by reference, so the body
        reads it wherever the binding points -- and type inference propagates the outer storage
        inward, which is right. A body that reads it as host code therefore has no valid binding to
        device memory at all: nothing writes the value, so no copy-back exists to place, and the
        placement machinery works on arrays and never sees a scalar. Bringing the element to the
        host at the binding site is the decision the graph is missing (npbench azimint_hist reads
        ``bin_edges[i]`` in a host subtraction).

        Inputs only, and only when the body reads the value outside a kernel: one used on the device
        alone is already where it belongs.

        The copy sits on the OUTERMOST edge of the binding's memlet path that still carries one
        element, and a path of its own carries the host copy from there through the same scopes to
        the connector. A body under a taskloop is bound through the map's entry, and its element
        arrives from an access node outside the map (cp2k_grid_integrate's ``border_width_index``):
        staging at the access node copies it once rather than once per iteration, and leaves no
        device scalar entering the host map, which host code would dereference. The old path is
        removed up to the first scope connector something else still reads. An element taken out of
        a larger range at the map (``A[j]`` of ``A[0:N]``) is staged inside the map, from its entry.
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
            # Staged from the path's own source and connector: a second access node for the same data
            # would leave the original isolated once the old path goes, which is not a valid SDFG.
            # A fresh memlet: the outer edge's volume counts the map's iterations, the copy reads once.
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
                    if node.data == name and state.out_degree(node) > 0 and not is_devicelevel_gpu(nested, state, node):
                        return True
            for edge in nested.all_interstate_edges():
                if name in edge.data.used_arrays(nested.arrays):
                    return True
            # A branch or loop condition names a scalar bare, so it reaches no memlet (ICON's ``jb == i_startblk``)
            if any(
                name in region.used_symbols(all_symbols=False, with_contents=False)
                for region in nested.all_control_flow_regions()
            ):
                return True
        return False

    def host_level_nested_sdfgs(self, state: SDFGState, entry: nodes.MapEntry | None):
        """Nested SDFGs under ``entry`` reached through taskloops and host maps only -- one below a kernel is device
        code. A host map's body launches the kernels under it, so it is a host level as a taskloop's is (ICON's block
        loop reads ``i_endidx`` on the host); a pinned map's body is host code whole."""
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
            # ARRAYS only. A scalar connector binds ONE element by reference, so it names no memory
            # of its own and the outer storage says nothing about where the body may read it: giving
            # it the device storage makes every host read of the value invalid (npbench azimint_hist
            # subtracts ``bin_edges[i]`` on the host).
            if isinstance(inner, data.Scalar):
                continue
            inner.storage = required(sdfg.arrays[required(edge.data.data)]).storage

    def cache_scopes(self, sdfg):
        # Nested SDFGs too: a taskloop's body is a host level, read by the walk and the analysis.
        self._cached_scopes = {}
        self._cached_scope_children = {}
        for nested in sdfg.all_sdfgs_recursive():
            for state in nested.states():
                self._cached_scopes[state] = state.scope_dict()
                self._cached_scope_children[state] = state.scope_children()

    # STEP 1
    def find_taskloops(self, sdfg: SDFG) -> None:
        """Record which maps belong on the host.

        A map enclosing a device-wide library node is recorded: that call is issued by host code, so a kernel
        cannot contain it.
        """
        self._taskloops = taskloop_maps(sdfg, overrides=self.taskloop_overrides)
        # Kept apart from ``taskloops``: a host map is only a map that does not become the kernel, so
        # it must not pick up the taskloop-specific handling those carry elsewhere in this pass.
        self._host_map_entries = host_maps(sdfg, self._host_maps)
        # A host map launches the kernels under it; a pinned map keeps its whole subtree host code.
        self._host_pinned = maps_pinned_by_host_loops(sdfg)
        # A map around a fixed-size call no kernel can run would issue it on small per-iteration operands from the
        # host each iteration: the map, its operands and its calls stay host code, as in the CPU form.
        host_calls = OrderedSet(
            entry
            for state, children in self._cached_scope_children.items()
            for entry in children
            if entry in self._taskloops
            and entry.map.label not in self.taskloop_overrides
            and encloses_device_wide_libnode(state, entry, children, is_fixed_size_host_call)
        )
        self._taskloops -= host_calls
        self._host_pinned |= host_calls

    def is_kernel(self, node: nodes.MapEntry, host_level: bool) -> bool:
        """Whether the map ``node``, at a host level or not, is a kernel: see :meth:`assign_schedules`."""
        return (
            host_level
            and node not in self._host_pinned
            and node not in self._taskloops
            and node not in self._host_map_entries
        )

    def isolate_small_kernel_axes(self, sdfg: SDFG) -> bool:
        """Take the ``SMALL`` axes of every kernel off its grid, into a map nested inside it.

        A ``SMALL`` axis (``nblks``: a handful, much smaller than every other size) as a grid dimension launches a
        handful of threads along it. A kernel with both kinds keeps its other axes, in their order, as the grid and
        runs the ``SMALL`` ones in an inner map, which :meth:`assign_schedules` makes sequential like any map under a
        kernel. A kernel over ``SMALL`` axes only that holds nothing but a map over larger ones is collapsed with it
        first, so the larger axes are the grid; any other one has no other grid and stays as it is. See
        :func:`~dace.transformation.helpers.isolate_small_map_axes`.

        :returns: whether any map changed; nothing does unless some SDFG declares a ``SMALL`` symbol.
        """
        # The root's too: a scale reaches a nested SDFG offloaded on its own through its symbol mapping.
        root = sdfg
        while root.parent_sdfg is not None:
            root = root.parent_sdfg
        if not any(nested.symbol_repo.small for nested in root.all_sdfgs_recursive()):
            return False
        resolver = SymbolResolver()
        changed = False
        for state, entry in self.kernel_maps(sdfg):
            changed |= isolate_small_map_axes(state, entry, resolver) is not None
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
        """Run a short map-free loop that sits in a loop with kernels as ONE size-1 kernel.

        Left as host code, the loop's arrays are copied at its boundary, and its boundary is inside the outer loop:
        sparse Cholesky's column loop hands a kernel the ``work`` and ``Lc_data`` arrays, then copies both to the
        host, runs the scatter loop over a column, and copies both back, once per column. As one kernel the loop
        reads the arrays where the neighbouring kernels left them and no copy is needed. One GPU thread runs a long
        loop far slower than the host does, so a long loop stays host code (:meth:`serial_loop_beside_kernels`).

        :returns: whether any loop was wrapped.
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
        """Whether ``loop`` holds no map, library node, nested SDFG, view or jump, touches an array, the innermost loop
        around it holds device work, and it sweeps a slice of an array or every loop of its nest runs few trips
        (:func:`few_trips`).

        A view stays out: it is bound to its array by a ``views`` edge in the graph around the loop, which the nested
        SDFG's connector would cut. A loop inside a host loop with no device work is part of that host loop:
        amg_setup's aggregation scans a row of ``S`` per node, and as a kernel it launched once per node and copied
        ``agg`` per node.
        """
        body = list(loop.all_nodes_recursive())
        if any(isinstance(node, (nodes.MapEntry, nodes.LibraryNode, nodes.NestedSDFG)) for node, _ in body):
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
        # Cost rule: one thread for a short nest, or for a direct sweep of a slice of an array (more dimensions than
        # loops), whose copies would move the whole array; any other long nest, and any long gather or scatter
        # (a subscript read from data), runs on the host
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
        """Decide on the host a guard that wraps a kernel's whole body and tests only symbols the kernel does not
        vary. ICON VT's CFL kernel over ``nblks_c`` guards its level map on ``nlev`` and ``nrdmax_jg``: hoisted, the
        body is the level map beside its reduction's init, which :meth:`fission_kernels_over_maps` then splits.

        :returns: whether any guard was hoisted.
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
                if hoist_map_invariant_guards(state.sdfg, target=entry):
                    changed = True
                    self.cache_scopes(sdfg)
                    break
            else:
                return changed

    def fission_kernels_over_maps(self, sdfg: SDFG) -> bool:
        """Split a kernel whose body holds a map beside other work into one kernel per part, each collapsed with the
        map it holds.

        Under one kernel the inner maps run in order on each thread: ICON VT's ``z_ekinh`` and ``z_w_concorr_mc``
        fused into one kernel over ``jc`` looped ``nlev`` levels per thread. Split, each is a kernel over ``jc`` and
        its own levels. A body nested whole splits per block: VT's clipping kernel over ``jk`` counts the clipped
        cells of a level in one ``jc`` map and clips them in another under a guard on that count; split, the count
        is one per level and each map a kernel over ``jk`` and ``jc``. The CPU form, not offloaded, keeps them in one
        parallel region.

        :returns: whether any kernel was split.
        """
        changed = False
        for state, entry in self.kernel_maps(sdfg):
            children = state.scope_children()[entry]
            inner = [node for node in children if isinstance(node, nodes.MapEntry)]
            body = self.nested_body_with_maps(children)
            if body is not None:
                # A body nested whole, its blocks in order: each block becomes a kernel, and fission widens what
                # one hands the next (ICON VT's per-level clip count, read by the guard of the clipping map)
                if not MapFission.can_be_applied_to(state.sdfg, map_entry=entry, nested_sdfg=body, expr_index=1):
                    continue
            else:
                # A map beside other work (VT: the jc kernel's surface write beside its level map) splits as well. An
                # access node between two parts is a kernel boundary: fission widens the transient by the kernel's
                # axes (VT's per-level clip count, summed by one jc map and read by the next)
                parts = [node for node in children if not isinstance(node, (nodes.MapExit, nodes.AccessNode))]
                if not inner or len(parts) < 2:
                    continue
                # Parts that hand data on pay a launch each, so it takes two wide maps walked one after the other on
                # each thread (VT's clip count, mask and clip over jc): an argmax over 16 columns would only become five
                # row kernels, and one wide reduction feeding scalar work (b[i] -= sum(A[i, :])) is one block per row
                linked = any(isinstance(node, nodes.AccessNode) for node in children) or any(
                    edge.data.wcr is not None for edge in state.in_edges(state.exit_node(entry))
                )
                if linked and self.wide_maps(state, entry, inner) < 2:
                    continue
                # A nested part walking a wide map (an expanded Reduce: init state, then the reduction) cannot collapse
                # and stays a row kernel walking the row on each thread: softmax's max and sum keep one kernel, whose
                # rows WarpTiling or BlockTileKernels then give to a warp or block
                nested_maps = [
                    node
                    for child in children
                    if isinstance(child, nodes.NestedSDFG)
                    for node, parent in child.sdfg.all_nodes_recursive()
                    if isinstance(node, nodes.MapEntry)
                ]
                if linked and self.wide_maps(state, entry, nested_maps) > 0:
                    continue
                # A transient between parts that a part also names inside its inner map (a scan input filled
                # element by element through an access node in the fill map): MapFission widens that inner memlet
                # once per scope it crosses, so the parts stay one kernel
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
                # A transient sized by the kernel's own parameters (a row buffer of i + 1 elements) has no widened
                # form over the kernel's axes, so its parts stay one kernel
                params = OrderedSet(entry.map.params)
                if any(
                    isinstance(node, nodes.AccessNode)
                    and params & OrderedSet(str(free) for free in state.sdfg.arrays[node.data].free_symbols)
                    for node in children
                ):
                    continue
                # An empty tasklet relaying order between parts is no part: fission would launch it as a kernel. Put
                # back when fission declines, so a kernel left whole is left unchanged
                bypassed = self.bypass_ordering_tasklets(state, children)
                if not MapFission.can_be_applied_to(state.sdfg, map_entry=entry):
                    self.restore_ordering_tasklets(state, bypassed)
                    continue
            parent, params = state.entry_node(entry), list(entry.map.params)
            if body is not None:
                MapFission.apply_to(state.sdfg, map_entry=entry, nested_sdfg=body, expr_index=1, annotate=False)
            else:
                MapFission.apply_to(state.sdfg, map_entry=entry, annotate=False)
            # Only this state changed, and inlining a part's body composes the memlets around it
            propagation.propagate_memlets_state(state.sdfg, state)
            changed = True
            # Over the parts: each that holds one map and nothing else becomes one kernel over both. Fission of a
            # nested body puts the parts inside it, one per block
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
        """The nested SDFG that is a kernel's whole body, if two or more of its top-level blocks hold maps and no
        transient of the body links two of them: fission would widen that kernel-local buffer into a global one per
        kernel instance (the column buffer a zero fill hands the level loop)."""
        inside = [node for node in children if not isinstance(node, nodes.MapExit)]
        if len(inside) != 1 or not isinstance(inside[0], nodes.NestedSDFG):
            return None
        body = inside[0]
        holding = [
            block
            for block in body.sdfg.nodes()
            if any(isinstance(node, nodes.MapEntry) for node, parent in block.all_nodes_recursive())
        ]
        # One state holding a map beside other work (a reduction's init beside the map it seeds) splits when no part
        # reads what a map part writes: a reader would be scalar work on a row reduction, one block per row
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

    @staticmethod
    def bypass_ordering_tasklets(
        state: SDFGState, children: list[nodes.Node]
    ) -> list[tuple[nodes.Tasklet, list[MultiConnectorEdge[Memlet]], list[MultiConnectorEdge[Memlet]]]]:
        """Replace each empty tasklet among ``children`` that only orders its neighbours (InlineSDFG's ``*_order``)
        by ordering edges from its predecessors to its successors; per replaced tasklet, its edges and the edges
        added in its place."""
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

        A map the offload keeps on the host that launches nothing runs as its CPU form does: ``CPU_Multicore``
        unless canonicalization left it sequential or the CPU rule keeps it on one thread
        (:func:`~dace.transformation.passes.cpu_specialization.decide_cpu_parallel_axes.sequential_reason`); maps it
        holds then run inside its one parallel region. With no
        taskloops this is the old rule: top-level maps are the kernels.
        """

        def walk(state: SDFGState, entry, host_level: bool) -> None:
            for node in self._cached_scope_children[state].get(entry, ()):
                if isinstance(node, nodes.MapEntry):
                    if host_level and node.map.schedule == dtypes.ScheduleType.GPU_Device:
                        # Offloaded before (a partial or repeated offload): its interior is resolved already,
                        # thread-block maps included, so it is left as it is.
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
                    # A nested SDFG at a host level is a host level of its own. Under a kernel
                    # ``host_level`` is already False, so no extra gate belongs here.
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
        """Give each library node kept on the host a state of its own when its state has device work.

        :meth:`assign_schedules` puts every host-level library node on the device, so one it left off was kept on
        the host by the caller (NestForge's CPU-placed kernels). Beside device work, its state would be hybrid: the
        resolution moves every array of the state to the device, and the host call reads device memory. A pinned
        map is host code whole, so it gets a state of its own the same way.

        :returns: whether any state was split.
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

    def set_schedule(self, node, schedule: dtypes.ScheduleType) -> None:
        # Sequential specifically: Default can be lowered to CUDA in the wrong places.
        if schedule is dtypes.ScheduleType.Sequential and has_GPU_schedule(node):
            raise RuntimeError(
                "Invalid SDFG for OffloadToAccelerator pass. All maps must have default or CPU "
                f"schedule before pass. Node {node} has schedule type {get_schedule(node)}"
            )
        node.schedule = schedule

    # generic HELPERS

    # STEP 2: copy analysis

    # Helpers to get the set of arrays accessed by specific nodes or edges

    def get_arrays_used_by_edge(self, sdfg: SDFG, state: SDFGState, edge, is_out_edge: bool):
        if edge.data and not edge.data.is_empty():
            data_name = edge.data.data

            if is_array(data_name, sdfg):  # array access on edge
                return {data_name}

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

            elif isinstance(sdfg.arrays.get(data_name), data.NonMaterial):
                # An ordering token holds no data: nothing to place, nothing to copy
                return OrderedSet()

            elif is_stream(data_name, sdfg):
                # A Stream is a queue with its own device-side push/pop protocol, not a buffer whose
                # location this pass decides: there is nothing to place and nothing to copy, and the
                # code generator allocates it where the kernel that pushes into it runs. Invisible to
                # the analysis, which is what the offloading it replaced did with one as well.
                return OrderedSet()

            else:
                raise RuntimeError(f"edge {edge} carries {edge.data}, which is neither an array, a scalar nor a view")

        return OrderedSet()

    def host_preferred_arrays(self, sdfg: SDFG, state: SDFGState, node: nodes.LibraryNode) -> OrderedSet[str]:
        """Single-element INPUTS of a device library node, which are cheaper to leave on the host.

        A vendor call reads a coefficient through a host pointer just as happily as a device one, so
        moving one element to the device buys nothing and costs a transfer before the launch. Only
        the connectors a node declares in ``LibraryNode.host_or_device_connectors`` qualify: an
        expansion that is a device map reads every operand inside the kernel, and a host pointer
        there is a memory access fault at run time (QE vexx_k's ``np.where(match, jv, np.max(jv))``,
        whose reduced ``max_jv`` was copied back to the host only for the select's kernel to read).
        Outputs are excluded -- the call writes those on the device.
        """
        preferred: OrderedSet[str] = OrderedSet()
        for edge in state.in_edges(node):
            if edge.dst_conn not in node.host_or_device_connectors or edge.data is None or edge.data.is_empty():
                continue
            name = edge.data.data
            # Length-1 ARRAYS only: a scalar is never placed at all (the pass asserts as much), so
            # naming one here would put it in a set that must not hold it -- tsvc_2_5
            # ext_break_capture's ``__ff_KFIND``.
            if name in sdfg.arrays and is_length1_array(name, sdfg):
                preferred.add(name)
        return preferred

    def host_pinned_arrays_in_state(self, sdfg: SDFG, state: SDFGState) -> OrderedSet[str]:
        """Every host-pinned array of the library nodes at this state's own level.

        Only that level: a node under a kernel is device code, and a pin there would name memory
        the host cannot reach anyway.
        """
        pinned: OrderedSet[str] = OrderedSet()
        for node in self._cached_scope_children[state].get(None, ()):
            if isinstance(node, nodes.LibraryNode):
                pinned |= self.host_pinned_arrays(sdfg, state, node)
        return pinned

    def host_pinned_arrays(self, sdfg: SDFG, state: SDFGState, node: nodes.LibraryNode) -> OrderedSet[str]:
        """Arrays this library node reaches through a connector it declares HOST-resident.

        A node whose expansion is a device call can still read part of its interface on the host --
        cuBLAS takes alpha and beta through a host pointer, ``ScatterConflictCheck`` reads its flag
        there -- and says so through ``LibraryNode.host_connectors``. Placing one of those on the
        device gives the expansion a device pointer to dereference in host code.
        """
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
        """
        finds all arrays accessed by a map, i.e. arrays which are
            - part of the read/write set of an enclosed tasklet
            - data of an enclosed access node
            - accessed by a second, enclosed map
            - the original arrays behind an accessed view

        and decides whether their location should be on gpu or a cpu, i.e.
            - gpu if ANY parent map has a gpu schedule (even if the direct parent has cpu-schedule)
            - cpu else

        returns two sets (gpu_set, cpu_set) with the names of the respective arrays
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
            is_taskloop = map_entry in self._taskloops
            host_level = host_level and is_taskloop
            # A host map launches the kernels under it as a taskloop does, so its body says where its data lives
            launcher = is_taskloop or map_entry in self._host_map_entries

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
                    # A host pin is about a HOST-issued call taking a value by value; inside a kernel
                    # the expansion is device code and there is no host to read it from.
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
                # Unclaimed by the body means device data, or every iteration pays for a copy of it.
                gpu_set |= input_and_output - cpu_set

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
            # A view bound to the body (a slice ``inp[:M]`` passed in) places the array it aliases: the
            # view only re-derives its storage from that array, so the array has to reach the device.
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
        # iterate through all toplevel nodes of this state
        #  - map entry -> give to get_data_locations_of_map, which handles all nodes inside scope
        #  - control flow (nested) -> recurse
        #  - non-nested toplevel scopes -> add accessed data to cpu set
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
                free_tasklet_data |= c

            elif isinstance(node, nodes.AccessNode):
                # A copy inside a serial host loop is host code like the loop's tasklets: its containers are
                # copied once at the loop's boundary, not one element per iteration (vloc_psi_k_acc's
                # ``psic[nl[igk[ig]]] = psi1[ig]``). Elsewhere a copy says nothing about where either side lives.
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

        # A name a host-issued call reads BY VALUE cannot be moved, whatever the state around it
        # does -- ``gpucub::DeviceScan``'s seed (tsvc_2_5 fission_dep_then_indep).
        pinned = self.host_pinned_arrays_in_state(sdfg, state)
        if pinned:
            cpu_set |= gpu_set & pinned
            gpu_set -= pinned

        # Check for hybrid state configurations, where arrays are accessed on both CPU and GPU.
        # A free tasklet over an already device-resident array is the same hybrid wearing a shape
        # the overlap cannot see: it is host code reading device memory, and nothing else in the
        # state marks that array as a device use, so the state goes unreconciled and the graph is
        # invalid (npbench nbody writes PE from one such tasklet and never reads it on the device).
        # The sequential arm of a guarded specialization is the exception -- see
        # :func:`in_sequential_specialization_arm`.
        resident: OrderedSet[str] = OrderedSet()
        if not in_sequential_specialization_arm(state) and not self.in_host_only_loop(state):
            resident = OrderedSet(
                name
                for name in free_tasklet_data
                if name in sdfg.arrays and sdfg.arrays[name].storage == dtypes.StorageType.GPU_Global
            )
        overlap = (gpu_set & cpu_set) | (resident - pinned)
        if overlap:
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
            if any(isinstance(b, LoopRegion) and is_fallback_loop(b) for b in branch.nodes()):
                # A fallback arm copies in and out inside itself (:func:`in_sequential_specialization_arm`),
                # so what the other arms keep on the device is device data at this block's boundary too;
                # reported as host, every execution would round-trip it for the rarely-taken arm.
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

        elif isinstance(block, (nodes.NestedSDFG, ReturnBlock, ContinueBlock, BreakBlock)):
            return OrderedSet(), OrderedSet()  # do nothing

        raise RuntimeError(f"Unknown block type: {block} of type {block.__class__.__name__}")

    def get_data_locations_of_cfregion(
        self, sdfg: SDFG, cfr: ControlFlowRegion
    ) -> tuple[OrderedSet[str], OrderedSet[str]]:
        gpu_set: OrderedSet[str] = OrderedSet()
        cpu_set: OrderedSet[str] = OrderedSet()

        # An interstate assignment is host code, and only a LoopRegion's or a ConditionalBlock's own
        # meta reads are reported by the blocks below -- a plain state-to-state edge is reported by
        # nobody. Left unclaimed, a taskloop hands the array down to its body as device memory that
        # the body then reads from the host (npbench spmv's ``start = A_row[i]``).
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
        """Names this SDFG writes: an access node with an incoming edge.

        Not ``SDFG.read_and_write_sets``, which resolves every access node's descriptor: the one
        caller runs between ``_insert_copy_names``, which renames nodes onto the device names, and
        ``create_interstate_copy``, which registers those descriptors -- so the graph names data it
        does not hold yet and resolving raises.
        """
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
        # Only what this SDFG WROTE goes back: restoring a read-only input is dead traffic, and
        # inside a nested SDFG it writes an input connector, which is invalid.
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
                    # A break or continue skips the rest of the body, and with it the copies the body ends with:
                    # the state leading into it must reach the locations the loop's end expects on its own. Inner
                    # loops took their own jumps already, so what is left belongs to this loop.
                    for jump in self._loop_jump_entries[jumps_before:]:
                        if outer_node.close not in jump.next:
                            jump.append_node(required(outer_node.close))
                    del self._loop_jump_entries[jumps_before:]

                # nested region -> flatten
                elif isinstance(block, ControlFlowRegion):
                    curr_node = self._parse_to_IR(sdfg, block, curr_node)
                    curr_node.append_node(required(outer_node.close))

                elif isinstance(block, nodes.NestedSDFG):
                    curr_node = self._parse_to_IR(block.sdfg, block.sdfg, curr_node)
                    curr_node.append_node(required(outer_node.close))

                else:
                    raise RuntimeError(f"Unknown block type: {block} of type {block.__class__.__name__}")

                # finish container
                self._populate_container_node_sets(outer_node)
                curr_node = required(outer_node.close)

        # TODO: FIND ALL TAILS?
        return curr_node

    def traverse_IR_after_predecessors(self, IR: OffloadingIRNode, method) -> None:
        """Apply ``method`` to each IR node once all of its predecessors have had it applied.

        The walk :meth:`__traverse_IR` makes, held back at every join until its last in-edge
        arrives, so arms are still taken in ``node.next`` order.
        """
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
        # TODO for both: deal with FIND ALL TAILS

    def __populate_open_node_sets(self, IR: OffloadingIRNode):
        assert IR.is_open_node(), str(IR)

        # Behavior 1:
        # if there are no or multiple direct children, leave the sets empty & simply propagate later
        # there is no good heuristic to choose from here, which copies to make and which not
        # (not without significantly more analysis)
        # An added fall-through arm uses nothing, so it has no say in where the data starts: the conditional is
        # placed for its one real arm, and the fall-through arm copies whatever the taken arm leaves elsewhere.
        children = [child for child in IR.next if child.block not in self._fallthrough_entries]
        if len(children) != 1:
            return
        # Unless that one real arm is the conditional's own sequential fallback: the arm copies in and out inside
        # itself (:func:`in_sequential_specialization_arm`), so its host use is no entry location. Taken as one, the
        # copies sat around the conditional and ran on every execution, the arm taken or not (qe_vexx_k's
        # ``if okvan and tqr`` scatter: ``rhoc`` to the host and back once per band pair, about 0.9 GB per call).
        if is_own_fallback_arm(IR.block, children[0].block):
            return

        # Behavior 2:
        # if there is a single direct child, then analyse the section & find first known location of each used array
        # if the graph splits later, the first of all possible paths is chosen for analysis
        # this can lead to unnecessary copies in the other paths
        location_on_gpu = {}

        def gather_data(node: OffloadingIRNode):
            if isinstance(
                node.block, nodes.NestedSDFG
            ):  # Nested SDFGs do not share namespace, array names should not leak to outer scope
                return

            for array_name in node.gpu_set:
                if array_name not in location_on_gpu:
                    location_on_gpu[array_name] = True

            for array_name in node.cpu_set:
                if array_name not in location_on_gpu:
                    location_on_gpu[array_name] = False

        # traverse graph
        traverse_same_level(IR, gather_data, children)

        if IR.type == OffloadingIRNode.OPEN_LOOP:
            # An array the body uses only under its conditionals is wanted where every path through the body first
            # uses it. Left to the predecessor's location, the loop's tail copied it back there and the arm fetched
            # it again, a round trip per iteration (amg_setup's level loop, whose whole body is ``if n > 100``).
            # Paths that disagree leave it to the predecessor; a fallback arm copies inside itself and has no say.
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
                    and not isinstance(node.block, nodes.NestedSDFG)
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

        # Behavior 1:
        # if there is a single route to this section's close node, then analyse the section & find
        # the last known location of each used array. A conditional inside the section is two routes
        # even when its arms meet again before one tail: the walk below steps over it.
        if IR.has_one_route():
            # define data gathering function
            location_on_gpu = {}

            def gather_data(node: OffloadingIRNode):
                if isinstance(
                    node.block, nodes.NestedSDFG
                ):  # Nested SDFGs do not share namespace, array names should not leak to outer scope
                    return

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

        # Behaviour 2:
        # if there are multiple tail nodes, then mark this node for later.
        # In a second pass, it will assume the gpu&cpu set of its next successor.
        # This means that each branch will have to insert copies individually, usually leading to the least amount of
        # necessary copies.

    @staticmethod
    def exit_sets(node: OffloadingIRNode) -> tuple[OrderedSet[str], OrderedSet[str]]:
        """``(cpu, gpu)``: where ``node`` leaves its data for what follows it.

        A loop's CLOSE holds the loop body's last use, but the loop's tail copies every array its head holds on the
        other side back to the head's side (the tail rule in :meth:`eval_IR`), so after the loop those arrays sit where
        the head wants them. Read as the last use, an enclosing loop saw the array on the wrong side and added a copy
        of its own: seidel's row loop copied ``A`` back to the device at its tail, and the time loop around it copied
        the whole of ``A`` to the device once more per step."""
        if node.type != OffloadingIRNode.CLOSE or node.open is None or node.open.type != OffloadingIRNode.OPEN_LOOP:
            return node.cpu_set, node.gpu_set
        head = node.open
        to_gpu = node.cpu_set & head.gpu_set
        to_cpu = node.gpu_set & head.cpu_set
        return (node.cpu_set - to_gpu) | to_cpu, (node.gpu_set - to_cpu) | to_gpu

    def _propagate_arrays(self, IR: OffloadingIRNode):
        # all arrays which aren't used by this state retain their previous status
        # ASSUMPTION: arrays are either gpu or cpu within a state
        def propagate(node):
            # A fallback arm's tail does not decide where the block it closes leaves its data: the arm
            # copies back inside itself, so the other arms' locations hold after the conditional. Taken
            # first-come, an arm listed first made every execution copy to the host and back.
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
        """A top-level container-to-container copy writes its destination on its source's side.

        The state analysis leaves such a copy unplaced, so without this the destination kept the
        location it had before the copy and a later reader on the other side got no copy in
        (cegterg: ``__inl9_a = hc`` on the device, then a host loop over ``__inl9_a_host``).
        """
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
                # Renaming is decided by where the array BEGINS, not by where this edge reads
                # it: one that begins on the GPU is read through its host copy under the host
                # name, one that begins on the CPU keeps its own name. The copies themselves
                # are inserted later.
                for name in relevant_edge_arrays:
                    if sdfg.arrays[name].storage == dtypes.StorageType.GPU_Global:
                        edge.data.replace(name, self._get_host_name(name))

        # An EDGE node stands for the interstate edges REACHING ``block``, and it holds the same block
        # object as the state node that follows it. Its decision is about what those edges read, so
        # letting it fall through here would apply it a second time to dataflow the state node has
        # already decided about -- tsvc s315, where a host tasklet writing ``a`` came out writing
        # ``a_gpu``.
        if interstate_only:
            return

        if isinstance(block, SDFGState):
            self._insert_copy_names_in_state(block, rename_dict)

        elif isinstance(block, ControlFlowBlock):
            # rename meta accesses (control-flow metadata like loop bounds or conditions)
            block.replace_meta_accesses(rename_dict)
            # NOTE: states / blocks within the current block all have their own IRNodes and don't need to be handled
            # recursively here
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
            # Which SIDE the descriptor lives on, not which storage names that side. ``Default`` is
            # one host storage of several, and a graph that has been through ``auto_optimize`` for
            # the CPU carries ``CPU_Heap`` instead -- against which an identity test is False, so the
            # device accesses kept the HOST name. The kernel then wrote the host array while the
            # copy-back overwrote it with a device buffer nothing had written: vadv came back exactly
            # as it went in.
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
        # A container every access to which sits inside one kernel is thread-private, as a block-wide reduce's
        # operands must be. One device code uses beyond that -- two kernels, or a kernel and the host -- is a buffer
        # handed from launch to launch (dace-fortran's loop-local ``Register`` arrays in an ICON block body), so it
        # lives where the analysis puts it, whatever storage it was given.
        touched_by: dict[str, OrderedSet[nodes.MapEntry | None]] = {}
        for state in sdfg.states():
            scopes = state.scope_dict()
            for node in state.data_nodes():
                kernel = enclosing_kernel(scopes, node)
                while kernel is not None and enclosing_kernel(scopes, kernel) is not None:
                    kernel = enclosing_kernel(scopes, kernel)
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
        # ``Register`` is what a kernel scope resolves ``Default`` to
        for name in one_kernel:
            desc = sdfg.arrays[name]
            if desc.transient and desc.storage == dtypes.StorageType.Default:
                desc.storage = dtypes.StorageType.Register
                seen_transients.add(name)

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
        # modifies SDFG in place & inserts all necessary copies
        # Filled after the renaming below, where a host-side write takes the host name.
        written: OrderedSet[str] = OrderedSet()
        # Directions each container is already copied in at one program point, keyed (block, side). Loop tails
        # and IR edges resolve to the same block -- every branch of a conditional ends at the ConditionalBlock --
        # and each one stacked another identical copy state there (24 in a row after one CLOUDSC branch).
        placed: dict[tuple[Any, str], dict[str, set[bool]]] = {}
        # Fills of containers nothing writes, by direction: placed ONCE, at the program's entry.
        entry_fills: dict[bool, OrderedSet[str]] = {True: OrderedSet(), False: OrderedSet()}
        # Copies of a container no enclosing loop writes, by (outermost such loop, container): see ``place_copy``.
        deferred: dict[tuple[LoopRegion, str], list[tuple[Any, Any, bool]]] = {}

        def twin_of(name: str) -> str:
            return self._get_host_name(name) if is_array_stored_on_GPU(sdfg, name) else self._get_gpu_name(name)

        def place_copy(before, after, array_names, to_gpu: bool):
            # A copy toward the container's home is about modifications of its twin: a twin nothing
            # writes still holds what the home holds (CloudSC's ``iphase_gpu -> iphase`` after the
            # kernels that only read it). Decided here, for every copy, and not only between two
            # blocks: the end-of-iteration copies of a loop came through without it, and polybench
            # nussinov copied ``seq_host -> seq`` after every ``j`` of its O(N^2) host loop nest.
            array_names = OrderedSet(
                name
                for name in array_names
                if (is_array_stored_on_GPU(sdfg, name) != to_gpu or twin_of(name) in written)
                and name not in self._read_only_duplicates
            )
            # A fill of the twin of a container that NEITHER side writes copies the same bytes each
            # time, so the first fill is the only one that carries anything. The IR still moves such
            # a container back and forth around a loop -- that is what it records, not whether the
            # data changed -- and the refill then runs every iteration: nussinov read ``seq`` on the
            # host inside its ``j`` loop and refilled ``seq_host`` there, 6.4 million copies per call,
            # and lavamd refilled all of ``box_offsets_host`` once per box, O(n_boxes^2) bytes. Its
            # value on entry is its value throughout, so one fill at the entry serves every reader.
            constant = OrderedSet(name for name in array_names if name not in written and twin_of(name) not in written)
            # Except inside a fallback arm, whose copies exist so the parallel arm pays none.
            if in_sequential_specialization_arm(after if after is not None else before):
                constant = OrderedSet()
            entry_fills[to_gpu] |= constant
            array_names = OrderedSet(name for name in array_names if name not in constant)
            # A copy inside loops that write neither side of a container moves the same bytes every trip: it is made
            # once, ahead of the outermost such loop (fv3's index tables, filled before the time loop). Decided after
            # the traversal: only a container the loop moves in ONE direction is.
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
            # Copying BACK to the device is about host-side modifications. A name whose host copy is
            # never written already matches on the device, and when it is a nested SDFG's input
            # connector the copy is not merely wasted -- it writes a container the body may only read
            # (npbench scattering_self_energies' ``neigh_idx``).
            # An argument whose entry value nothing reads needs no copy IN, the host-to-device fill of a host
            # array's device twin. For an argument whose home is the device, the same direction is the copy BACK
            # of what its host twin computed, which is the result: a host library node writing a host connector
            # (ScatterConflictCheck's flag and scratch) left the device argument unwritten without it.
            cpu_set, gpu_set = self.exit_sets(node)
            gpu_copies = {
                name
                for name in cpu_set & next.gpu_set
                if name not in self._no_copy_in_needed or is_array_stored_on_GPU(sdfg, name)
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

                # A CLOSE node has no block of its own: a copy after it goes after the region it closes.
                # Before an interstate edge, or between two CLOSEs, there is no next block: copy AFTER the node.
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
        # A loop that asks for both directions of a container holds it on either side in turn: one copy ahead of the
        # loop cannot serve both, and two would overwrite the side that is current. Those copies stay where they were.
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

    # Step 4: Copy Insertion
    # create ONE copy state for all arrays in array_names

    def create_interstate_copy(self, sdfg, state1, state2, array_names, to_gpu: bool):
        assert state1 is not None or state2 is not None, "invalid: both states are None"

        # 1) insert new state
        copy_state: SDFGState
        joined = "_".join(sorted(array_names))
        direction = "to_gpu" if to_gpu else "to_host"
        label = f"copy_{joined}_{direction}"

        if state2 is not None:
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
        for name in array_names:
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
            # a) if first copy of this array: register new copy array with sdfg
            if new_name not in sdfg.arrays:
                self._register_new_copy_transient(sdfg, new_name, old_name)
            elif old_name not in sdfg.arrays:
                self._register_new_copy_transient(
                    sdfg,
                    old_name,
                    new_name,
                    # in some cases, e.g. loops, a copy-from can be registered before its copy-to, leading to an unknown
                    # "old_name"
                )

            # b) a view is re-derived from whichever container it aliases on each side, so it needs
            # the descriptor above but no copy of its own: it has no storage, and the container's
            # copy in this same state already carries the data.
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

    def _register_new_copy_transient(self, sdfg: SDFG, unknown_name: str, known_name: str):
        assert known_name in sdfg.arrays
        desc = sdfg.arrays[known_name]

        new_storage = (
            dtypes.StorageType.Default if is_array_stored_on_GPU(sdfg, known_name) else dtypes.StorageType.GPU_Global
        )
        shape, dtype = desc.shape, desc.dtype  # before the isinstance: ``View`` is a mixin that declares neither
        if isinstance(desc, data.View):
            sdfg.add_view(unknown_name, shape, dtype, storage=new_storage)
        else:
            # The twin keeps the layout as spelled: a nested SDFG renamed onto it keeps its connector
            # descriptor, which the No-View contract compares stride by stride.
            sdfg.add_array(
                unknown_name,
                shape,
                dtype,
                storage=new_storage,
                transient=True,
                strides=desc.strides,
                total_size=desc.total_size,
            )

    def _get_host_name(self, name: str) -> str:
        """Host-side copy of ``name``.

        ``__return`` is special-cased because it names the SDFG's return slot: a copy of it is a
        buffer, not another return value.
        """
        if name.startswith("__return"):
            return f"buffer__return{name[8:]}_host"
        return f"{name}_host"

    def _get_gpu_name(self, name: str) -> str:
        """Device-side copy of ``name``; see :meth:`_get_host_name` for ``__return``."""
        if name.startswith("__return"):
            return f"buffer__return{name[8:]}_gpu"
        return f"{name}_gpu"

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
        """Remove each copy between a container and its twin whose destination already holds the value.

        The placement records where a container is wanted, not whether its two sides differ: a host read, a kernel
        read and a second host read copied the same bytes to the host twice, and a loop's tail sent back what its
        body only read (amg_setup's ``cur_data`` and ``nxt_data``, whole CSR arrays per level). The two sides are
        equal from a whole copy between them until either is written, and a copy that runs with them equal on every
        path into it moves nothing. A loop starts with the pairs equal on entry that nothing in it writes. In a
        nested SDFG two connectors may name one outer container, so a write to any of them ends every such pair.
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
                    # Whatever the path through the body, a pair nothing in it writes stays equal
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

        # A region root the rewiring did not reach reads nothing, so no edge put it under the entry
        # and the scope does not contain it -- while whatever it feeds does, which is the invalid
        # inside-to-outside path. Order it after the entry instead. Rewiring a boundary edge does
        # not make the OTHER roots any less dangling, so this cannot be an else-branch of it: tsvc
        # s252 wraps one tasklet reading two arrays beside one reading none.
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
        """
        Returns connected components (as sets of nodes) after removing partition_nodes
        from ONE SCOPE of a SINGLE SDFG state graph.

        ``scope_entry`` is the map whose body is partitioned, or None for the state's top level, and
        ``scope_children`` the caller's already-computed scope map -- recomputing one walks the whole
        state. Connectivity is treated as undirected (uses both in/out edges) but never leaves the
        scope: an edge out of it lands on the enclosing entry or exit, a boundary and not a member.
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
        """``region`` grown until every map scope it touches lies wholly inside it, or None.

        A size-1 map around HALF a scope puts a map entry inside the new map and its own exit
        outside it, which is not a scope at all: ``entry_node`` then answers for the wrapping map,
        and validation reports the pair as Map objects that were copied separately. The partition
        arrives that way because the components are cut by dataflow, which a map scope spans.

        None when closing would have to swallow one of the nodes the partitioning deliberately kept
        out -- a GPU map or a device-wide library call. Those are the boundaries the partition
        exists to respect, so the answer there is to leave this group alone rather than to wrap a
        region that reaches across one.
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
        """``partition`` split so that no dataflow path leaves a piece and comes back into it.

        Components are cut undirected, so two host tasklets joined only by a shared read can sit on
        both sides of a kernel (bicgstab): one wrapper around both would feed the kernel and wait on it.
        A node's piece is how many times a path from the partition to it re-enters the partition; a
        path never lowers that count, and every re-entry raises it, so no path returns to a piece.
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
            # An access node a code node outside writes stays outside as well, even when an ordering edge ties it to
            # the group (minife's ``rtrans = dot(r, r)`` after a read of the old ``rtrans``): wrapped, the wrapper's
            # entry would take the data straight from that code node.
            written_outside = OrderedSet(
                node
                for node in group
                if isinstance(node, nodes.AccessNode)
                and any(
                    e.src not in group and not isinstance(e.src, nodes.AccessNode) and not e.data.is_empty()
                    for e in state.in_edges(node)
                )
            )
            # Likewise an access node a code node outside reads: the exit would end its path at that node, not at data.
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
        # For map inputs that are not map outputs, route final in-map access through map_exit
        # -> Ensure all map inputs are also outputs to avoid dace erroneusly labeling them as constants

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
        # find last accesses(ignore data without accesses)
        # INV: dictionary holds ONLY data which goes into the map, is accessed within but does not exit -> if left
        # unchanged this would be detected as a constant and lead to errors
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
        """Every scope of ``state`` that runs as host code: the top level, and each taskloop body.

        A taskloop is host code by construction, so free computation left in its body is host code
        too -- and a device-wide library node beside it does not change that. Descend through
        taskloops only: a scope under a kernel is device code and has no free computation to lift.
        """
        found: list[nodes.MapEntry | None] = [None]
        for entry in found:  # grows as taskloops are met; a taskloop under a kernel is never reached
            found.extend(
                node for node in scope_children[entry] if isinstance(node, nodes.MapEntry) and node in self._taskloops
            )
        return found

    def make_size1_map_wrappers(self, sdfg: SDFG, state: SDFGState):
        # Wrapping never adds or removes a taskloop, so the scope list is read once here.
        scopes = self.host_level_scopes(state, state.scope_children())
        new_maps: OrderedSet[tuple[nodes.MapEntry, nodes.MapExit]] = OrderedSet()
        for scope_entry in scopes:
            new_maps |= self.wrap_free_computation(sdfg, state, scope_entry)
        return new_maps

    def is_device_work(self, node: nodes.Node) -> bool:
        """The one rule for what a host scope launches rather than runs: its device work.

        A GPU map or GPU library node is device work, and so is a nested SDFG that launches: one
        whose own states issue a device-wide call, or that computes only inside maps. Anything else
        in a host scope -- a tasklet, a nested SDFG of scalar code -- is host work. A scope is hybrid
        when host work touching device arrays sits beside device work, and only that host work is
        wrapped, one size-1 kernel per connected run of it. A nested SDFG whose device-wide calls
        sit under its own loops is per-element code (npbench cp2k_density_matrix_trs4's row body),
        so it is host work and runs as one kernel; one that issues the call itself (npbench gem's
        body around a Reduce) stays a host level, and wrapping it would run that call in one thread.
        """
        if isinstance(node, (nodes.MapEntry, nodes.MapExit, nodes.LibraryNode)):
            return has_GPU_schedule(node)
        if not isinstance(node, nodes.NestedSDFG):
            return False
        issued = ((n, body) for body in node.sdfg.states() for n in body.scope_children()[None])
        return any(is_device_wide_libnode(n, body) for n, body in issued) or sdfg_only_launches(node.sdfg)

    @staticmethod
    def reads_host_pins_into_scalars(sdfg: SDFG, state: SDFGState, node: nodes.Node, pinned: AbstractSet[str]) -> bool:
        """Whether ``node`` is a tasklet reading host-pinned data (:func:`host_connector_data`) and writing nothing but
        scalars."""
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

    def stage_host_pin_reads(self, sdfg: SDFG, state: SDFGState, scope_entry=None) -> None:
        """Route every single-element read of host-pinned data by host work that will be wrapped through a scalar.

        A tasklet that reads a device ArgReduce's host-resident result AND writes an array (``a[0] = x + index``
        once the copy ``x = argmax_val[0]`` was forwarded into it) is host work wrapped into a size-1 kernel, which
        would dereference the host pointer. A host tasklet ``x = argmax_val[0]`` in front of it is what
        :meth:`reads_host_pins_into_scalars` keeps out of the kernel, and the scalar reaches the kernel by value.
        Only reads straight from an access node at this scope's level: a read through a scope entry is device code.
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
        """Lift the host work of ONE hybrid host scope into kernels; :meth:`is_device_work` has the rule.

        A taskloop or host map is host code by decision, and ``host_level_scopes`` lifts from INSIDE
        it, so it bounds the partitions like device work does: left out, closing a partition would
        drag its whole body -- device-wide library calls included -- into a kernel. So is a library
        node :meth:`assign_schedules` left off the device: a caller kept it on the host, and wrapped,
        its host expansion would run inside a one-thread kernel.
        """
        self.stage_host_pin_reads(sdfg, state, scope_entry)
        scope_children = state.scope_children()
        members = scope_children[scope_entry]
        partition_nodes: OrderedSet[nodes.Node] = OrderedSet(
            node
            for node in members
            if self.is_device_work(node)
            or isinstance(node, nodes.LibraryNode)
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
            # Host work that touches no array needs no kernel. Read the memlets, not the access
            # nodes: inside a scope a tasklet reaches its arrays through the scope's entry and exit.
            array_access = any(
                edge.data.data and not is_scalar(edge.data.data, sdfg)
                for node in partition
                for edge in state.all_edges(node)
            )
            if not array_access:
                continue

            # A tasklet that only turns host-pinned results into scalars (``x = argmax_val[0]`` after a device
            # ArgReduce) is host work: wrapped, the kernel would dereference the host pointer. Kept out, the
            # scalar it writes reaches the kernel by value.
            pinned = host_connector_data(state)
            partition -= OrderedSet(
                node for node in partition if self.reads_host_pins_into_scalars(sdfg, state, node, pinned)
            )

            # reduce partition to nodes which need to go into wrap
            self._remove_all_outer_access_nodes_from_group(state, partition)
            ctr += 1

            # A partition is a dataflow component, and a map scope spans one: covariance hands this
            # a lone MapEntry whose body and exit went to another component.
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

    ## Fix Point Iteration Over Lattice                           ##
    # A GPU-scheduled map that writes a variable needs it to be a len-1 ARRAY: a scalar is
    # passed by value, so the written value is lost. The rule propagates -- if any input or
    # output of a tasklet is GPU-written, every output of that tasklet can be too -- so the
    # answer is the fixpoint, compared against the current scalars / len-1 arrays with the
    # mismatches converted.


def host_connector_data(state: SDFGState) -> OrderedSet[str]:
    """The containers ``state``'s library nodes reach through a connector they declare host-resident, scalars
    included (``ArgReduce``'s results before they become length-1 arrays)."""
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
    """Runs ``ConstantTables(expand=False)`` on ``sdfg`` and every SDFG nested at one of its host levels (top level or under a
    host map), after ``ControlFlowRaising``. Does not descend into taskloops or pinned maps."""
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
