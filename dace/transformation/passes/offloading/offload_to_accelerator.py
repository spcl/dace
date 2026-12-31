# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Decide accelerator placement, propagate wanted CPU/GPU locations, then insert copies where they change."""

import dataclasses
from typing import Any

from ordered_set import OrderedSet

from dace import dtypes, properties
from dace.sdfg import SDFG, nodes
from dace.sdfg.state import SDFGState, SymbolResolver
from dace.transformation import pass_pipeline as ppl
from dace.transformation.dataflow import TrivialMapElimination
from dace.transformation.passes import FuseMaps
from dace.transformation.passes.canonicalize.require_structured_control_flow import require_structured_control_flow
from dace.transformation.passes.constant_tables import ConstantTables
from dace.transformation.passes.cpu_specialization.decide_cpu_parallel_axes import sequential_reason
from dace.transformation.passes.length_one_array_scalar_conversion import (
    ConvertLengthOneArraysToScalars,
    ConvertScalarsToLengthOneArrays,
)
from dace.transformation.passes.offloading.device_data import (
    data_written_by_device_code,
    device_resident,
    kernel_local_len1_arrays,
    overwritten_before_any_read,
    refuse_host_data_the_device_writes,
    refuse_structures_in_kernels,
    scalars_staging_device_data,
)
from dace.transformation.passes.offloading.device_tables import (
    fill_device_constants,
    initialize_device_tables_on_the_device,
)
from dace.transformation.passes.offloading.entry_copies import EntryCopies, read_arguments_from_host_copies
from dace.transformation.passes.offloading.host_code import HostCode
from dace.transformation.passes.offloading.host_maps import HostMapSpec, host_maps
from dace.transformation.passes.offloading.host_scalars import split_off_host_scalar_tasklets
from dace.transformation.passes.offloading.isolate_host_code import (
    isolate_callbacks,
    isolate_host_library_nodes,
    lift_accumulating_copies,
    perform_host_map_accumulations,
)
from dace.transformation.passes.offloading.locations import Locations
from dace.transformation.passes.offloading.nested_bodies import inherit_binding_storage, stage_device_scalar_bindings
from dace.transformation.passes.offloading.offloading_helpers import (
    get_schedule,
    has_GPU_schedule,
    is_length1_array,
    is_scalar,
)
from dace.transformation.passes.offloading.placement import Placement, Side, join_connectors
from dace.transformation.passes.offloading.prepare_kernels import (
    hoist_kernel_guards,
    isolate_small_kernel_axes,
    lift_serial_loops_beside_kernels,
    read_launch_ranges_on_host,
)
from dace.transformation.passes.offloading.size1_wrappers import make_size1_map_wrappers
from dace.transformation.passes.offloading.split_kernels import fission_kernels_over_maps
from dace.transformation.passes.privatize_transients import privatize_interior_transients
from dace.transformation.passes.simplification.control_flow_raising import ControlFlowRaising


@properties.make_properties
class OffloadToAccelerator(ppl.Pass):
    """Move accelerator-capable work to it and insert the copies the placement implies; what
    ``SDFG.apply_gpu_transformations`` runs."""

    CATEGORY: str = "Offload To Accelerator"

    def __init__(self, host_maps: HostMapSpec = None) -> None:
        super().__init__()
        self._host_maps: HostMapSpec = host_maps
        self._host_code: HostCode = HostCode()
        self._entry_copies: EntryCopies = EntryCopies()
        #: Signature arrays whose entry value nothing reads, so staging them down is dead work
        self._no_copy_in_needed: OrderedSet[str] = OrderedSet()
        #: Arguments of a nested SDFG that are overlapping parts of one container (:func:`~.placement.join_connectors`)
        self._overlapping_arguments: OrderedSet[str] = OrderedSet()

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

        self._host_code.cache_scopes(sdfg)

        if lift_accumulating_copies(self._host_code, sdfg):
            self._host_code.cache_scopes(sdfg)

        # Heuristic schedule assignment for maps and library nodes.
        self._host_code.find_taskloops(sdfg, self._host_maps)
        if perform_host_map_accumulations(self._host_code, sdfg):
            self._host_code.cache_scopes(sdfg)
        if isolate_small_kernel_axes(self._host_code, sdfg):
            self._host_code.cache_scopes(sdfg)
        if hoist_kernel_guards(self._host_code, sdfg):
            self._host_code.cache_scopes(sdfg)
        if fission_kernels_over_maps(self._host_code.kernel_maps(sdfg)):
            self._host_code.cache_scopes(sdfg)
        self.assign_schedules(sdfg)
        refuse_structures_in_kernels(sdfg)
        # A temporary that each iteration fills before it reads it gets a name of its own per kernel: under a shared
        # name it would be one buffer in device memory, which all threads write.
        # Before the next step: a loop in a nested SDFG takes the names it shares as arguments, which looks like a read.
        for state, entry in self._host_code.kernel_maps(sdfg):
            if entry.map.range.num_elements() != 1:
                privatize_interior_transients(state.sdfg, state, entry)
        self._host_code.cache_scopes(sdfg)
        if lift_serial_loops_beside_kernels(self._host_code, sdfg):
            self._host_code.cache_scopes(sdfg)
        if isolate_callbacks(self._host_code, sdfg):
            self._host_code.cache_scopes(sdfg)
        if isolate_host_library_nodes(self._host_code, sdfg):
            self._host_code.cache_scopes(sdfg)
        if read_launch_ranges_on_host(self._host_code, sdfg):
            self._host_code.cache_scopes(sdfg)

        # Before placement: the flags state is host code, so what it reads gets a host copy.
        if split_off_host_scalar_tasklets(self._host_code, sdfg):
            self.fuse_adjacent_maps(sdfg)
            self._host_code.cache_scopes(sdfg)

        # Read before copy placement: staging renames the accesses this inspects.
        self._no_copy_in_needed = overwritten_before_any_read(sdfg)

        self._entry_copies = read_arguments_from_host_copies(self._host_code, sdfg)
        self.place_and_copy(sdfg)
        self.offload_host_level_bodies(sdfg)
        self.scalarize_locals_of_removed_trivial_maps(sdfg)
        refuse_host_data_the_device_writes(sdfg)
        fill_device_constants(sdfg)

        return device_resident(sdfg) or None

    def scalarize_locals_of_removed_trivial_maps(self, sdfg: SDFG) -> None:
        """Drop single-iteration maps, then scalarize kernel locals that lost theirs.

        Filter against maps actually removed, not the prior census: a declined map may keep its array live, and
        scalarizing that one would pass a kernel a by-value scalar that loses the write.
        """
        before = kernel_local_len1_arrays(sdfg)
        if not sdfg.apply_transformations_repeated(TrivialMapElimination, validate=False, validate_all=False):
            return
        self._host_code.cache_scopes(sdfg)
        freed = before - kernel_local_len1_arrays(sdfg)
        if freed:
            ConvertLengthOneArraysToScalars(recursive=True, filter=freed).apply_pass(sdfg, {})
            self._host_code.cache_scopes(sdfg)

    @staticmethod
    def fuse_adjacent_maps(sdfg: SDFG) -> None:
        """Fuse the maps that host work, wrapped or moved out of the way, no longer separates."""
        # No validation: host reads of device storage are renamed only by ``Placement`` (invalid until copies exist).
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
        #: Names that became scalars: one that a kernel writes after a later round becomes an array again, once
        made_scalar: OrderedSet[str] = OrderedSet()
        initialize_device_tables_on_the_device(self._host_code, sdfg)
        locations = Locations(self._host_code, self._entry_copies)

        # A round converts a name it has not tried (``attempted`` only grows) or wraps host work into kernels, which
        # exposes the containers they write: at most three changes per container, then a round that changes nothing.
        for _ in range(3 * len(sdfg.arrays) + 1):
            # step 2: on which side each state uses its containers
            locations.hybrid_states = OrderedSet()
            wants: dict[SDFGState, dict[str, Side]] = {}
            for state in sdfg.states():
                on_device, on_host = locations.of_state(sdfg, state)
                wants[state] = dict.fromkeys(on_device, Side.DEVICE) | dict.fromkeys(on_host, Side.HOST)

            # step 3: resolve hybrid states
            new_maps: OrderedSet[tuple[nodes.MapEntry, nodes.MapExit]] = OrderedSet()
            if locations.hybrid_states:
                for state in locations.hybrid_states:
                    new_maps |= make_size1_map_wrappers(self._host_code, sdfg, state)

            if new_maps:
                # No validation: host reads of device storage are renamed only by ``Placement``
                # (invalid until copies exist).
                self.fuse_adjacent_maps(sdfg)

            # step 4: assign scalars / len1-arrays correctly
            all_scalars: OrderedSet[str] = OrderedSet(
                data_name for data_name in sdfg.arrays if is_scalar(data_name, sdfg)
            )
            all_len1arrays: OrderedSet[str] = OrderedSet(
                data_name for data_name in sdfg.arrays if is_length1_array(data_name, sdfg)
            )
            gpu_written = data_written_by_device_code(sdfg)

            to_len1_arrays = (
                (all_scalars & gpu_written) | scalars_staging_device_data(self._host_code, sdfg, gpu_written)
            ) - attempted | (all_scalars & gpu_written & made_scalar)
            made_scalar -= to_len1_arrays
            # ``__return`` stays by reference: the caller reads the result back through it.
            to_scalars = {
                name
                for name in (all_len1arrays - gpu_written) - attempted
                # An argument copied to the host is read there already: staging it as a scalar copies it twice
                if not name.startswith("__return") and name not in self._entry_copies.arguments
            }
            attempted |= to_len1_arrays | to_scalars
            made_scalar |= to_scalars
            # Track what conversions REWROTE, not requests: declined descriptors stay declined each round,
            # so requests would spin until the retry budget fails.
            rewritten: OrderedSet[str] = OrderedSet()
            if to_len1_arrays:
                rewritten |= (
                    ConvertScalarsToLengthOneArrays(
                        recursive=False,
                        preserve_abi=True,
                        filter=to_len1_arrays,
                    ).apply_pass(sdfg, {})
                    or OrderedSet()
                )
                # The scalars of a body that launches kernels too: its host work can then run where its arrays are. Not
                # those in a kernel, which each thread has for itself.
                self._host_code.cache_scopes(sdfg)
                for body in self._host_code.host_bodies(sdfg):
                    rewritten |= ConvertScalarsToLengthOneArrays(recursive=False).apply_pass(body, {}) or OrderedSet()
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
                self._host_code.cache_scopes(sdfg)
                continue  # repeat phases 2 - 4

            break  # else the sides are right for the current SDFG

        else:
            raise RuntimeError(
                "Offloading did not settle: the hybrid-state resolution and the scalar/len-1 assignment kept changing "
                "the graph for more rounds than there are containers to move"
            )

        # step 5: place the containers and insert the copies
        Placement(
            sdfg,
            wants,
            self._no_copy_in_needed,
            self._entry_copies.arguments,
            self._entry_copies.state,
            self._overlapping_arguments,
        ).apply()

    def offload_host_level_bodies(self, sdfg: SDFG) -> None:
        """Place again inside every nested SDFG still host code: each body is its own level.

        Taskloop bodies and bodies at a state's top level qualify; both can have host interstate edges reading
        device arrays, which the level's analysis does not place within.
        """
        # Copy states are new; cached scopes predate them.
        self._host_code.cache_scopes(sdfg)
        for state in sdfg.states():
            for node in self._host_code.host_level_nested_sdfgs(state, None):
                overlapping = join_connectors(state, node)
                stage_device_scalar_bindings(sdfg, state, node)
                inherit_binding_storage(sdfg, state, node)
                body = type(self)()
                body._overlapping_arguments = overlapping
                # Found tree-wide by ``find_taskloops``: a host map or pinned map of the body is one of these.
                body._host_code = dataclasses.replace(self._host_code, scopes={}, scope_children={})
                # The body places its own level, so it needs the state ``apply_pass`` seeds.
                body._no_copy_in_needed = overwritten_before_any_read(node.sdfg)
                body._host_code.cache_scopes(node.sdfg)
                body.place_and_copy(node.sdfg)
                body.offload_host_level_bodies(node.sdfg)

    def assign_schedules(self, sdfg: SDFG, host_level: bool = True) -> None:
        """``GPU_Device`` at a host level, ``Sequential`` below one; a taskloop keeps its body host-level.

        A map already ``GPU_Device`` keeps its interior, thread-block maps included, so a kernel can hold more than
        one parallel map; the device specialization later gives a kernel's inner loops to threads as well. Host maps
        that launch nothing follow the CPU sequential rule, with inner maps in its one parallel region; without
        taskloops top-level maps are the kernels.
        """

        def walk(state: SDFGState, entry, host_level: bool) -> None:
            for node in self._host_code.scope_children[state].get(entry, ()):
                if isinstance(node, nodes.MapEntry):
                    if host_level and node.map.schedule == dtypes.ScheduleType.GPU_Device:
                        # Already offloaded: its interior, including thread-block maps, is resolved.
                        continue
                    pinned = node in self._host_code.pinned
                    is_kernel = self._host_code.is_kernel(node, host_level)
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
                        inner = self._host_code.host_maps_under(state, node)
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

    def set_schedule(self, node, schedule: dtypes.ScheduleType) -> None:
        # Sequential specifically: Default can be lowered to CUDA in the wrong places.
        if schedule is dtypes.ScheduleType.Sequential and has_GPU_schedule(node):
            raise RuntimeError(
                "Invalid SDFG for OffloadToAccelerator pass. All maps must have default or CPU "
                f"schedule before pass. Node {node} has schedule type {get_schedule(node)}"
            )
        node.schedule = schedule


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
