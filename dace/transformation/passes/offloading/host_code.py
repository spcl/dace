# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Which nodes run on the host, and the scopes of every state."""

import dataclasses
from collections.abc import Iterator

from ordered_set import OrderedSet

from dace import data, dtypes
from dace.config import Config
from dace.sdfg import SDFG, nodes
from dace.sdfg.state import SDFGState
from dace.transformation.passes.offloading.host_maps import (
    HostMapSpec,
    host_maps,
    maps_pinned_by_host_loops,
    maps_within,
)
from dace.transformation.passes.offloading.offloading_helpers import (
    callback_symbol_names,
    enclosing_kernel,
    get_schedule,
    has_GPU_schedule,
    is_callback_tasklet,
)
from dace.transformation.passes.offloading.taskloop import (
    encloses_device_wide_libnode,
    is_fixed_size_host_call,
    taskloop_maps,
)


@dataclasses.dataclass
class HostCode:
    """The maps and tasklets of an SDFG that stay host code, and the cached scopes of its states."""

    #: Maps around calls that only the host can issue: each iteration launches work
    taskloops: OrderedSet[nodes.MapEntry] = dataclasses.field(default_factory=OrderedSet)
    #: Maps the caller keeps on the host: they launch the kernels under them
    host_maps: OrderedSet[nodes.MapEntry] = dataclasses.field(default_factory=OrderedSet)
    #: Maps whose whole scope is host code
    pinned: OrderedSet[nodes.MapEntry] = dataclasses.field(default_factory=OrderedSet)
    #: Tasklets that call back into Python: host code that no kernel can hold
    callbacks: OrderedSet[nodes.Node] = dataclasses.field(default_factory=OrderedSet)
    scopes: dict[SDFGState, dict] = dataclasses.field(default_factory=dict)
    scope_children: dict[SDFGState, dict] = dataclasses.field(default_factory=dict)

    def cache_scopes(self, sdfg):
        # Nested SDFGs too: a taskloop body is a host level.
        self.scopes = {}
        self.scope_children = {}
        for nested in sdfg.all_sdfgs_recursive():
            for state in nested.states():
                self.scopes[state] = state.scope_dict()
                self.scope_children[state] = state.scope_children()

    def find_taskloops(self, sdfg: SDFG, spec: HostMapSpec) -> None:
        """Record maps belonging on the host (e.g. one enclosing a device-wide library node issued by host code)."""
        self.taskloops = taskloop_maps(sdfg)
        for nested in sdfg.all_sdfgs_recursive():
            names = callback_symbol_names(nested)
            self.callbacks |= OrderedSet(
                node for state in nested.states() for node in state.nodes() if is_callback_tasklet(node, names)
            )
        # Keep host maps apart from taskloops: they do not become kernels and skip taskloop-specific handling.
        self.host_maps = host_maps(sdfg, spec)
        # A host map launches the kernels under it; a pinned map keeps its whole subtree host code.
        self.pinned = maps_pinned_by_host_loops(sdfg)
        # A map around a fixed-size call no kernel can run stays host code with its operands and calls.
        host_calls = OrderedSet(
            entry
            for state, children in self.scope_children.items()
            for entry in children
            if entry in self.taskloops and encloses_device_wide_libnode(state, entry, children, is_fixed_size_host_call)
        )
        self.taskloops -= host_calls
        self.pinned |= host_calls
        # The experimental device code generator has no streams: a map pushing to or popping from one stays host code.
        if Config.get("compiler", "cuda", "implementation") == "experimental":
            self.pinned |= OrderedSet(
                entry
                for state, children in self.scope_children.items()
                for entry in children
                if isinstance(entry, nodes.MapEntry)
                and any(
                    edge.data.data is not None and isinstance(state.sdfg.arrays[edge.data.data], data.Stream)
                    for edge in state.scope_subgraph(entry).edges()
                )
            )
        # What runs in a pinned map is host code, a library call too: nothing in it launches kernels (qe_vexx_k's band
        # loop around an FFT, in the in-order arm of its run-time version)
        inside = maps_within(sdfg, self.pinned)
        self.taskloops -= inside
        self.host_maps -= inside

    def is_kernel(self, node: nodes.MapEntry, host_level: bool) -> bool:
        """Whether the map ``node``, at a host level or not, is a kernel: see :meth:`assign_schedules`."""
        return host_level and node not in self.pinned and node not in self.taskloops and node not in self.host_maps

    def kernel_maps(self, sdfg: SDFG) -> list[tuple[SDFGState, nodes.MapEntry]]:
        """Every map :meth:`assign_schedules` will make a kernel, with its state, nested SDFGs included."""
        kernels: list[tuple[SDFGState, nodes.MapEntry]] = []

        def walk(state: SDFGState, entry, host_level: bool) -> None:
            for node in self.scope_children[state].get(entry, ()):
                if isinstance(node, nodes.MapEntry):
                    is_kernel = self.is_kernel(node, host_level)
                    if is_kernel:
                        kernels.append((state, node))
                    walk(state, node, host_level and not is_kernel and node not in self.pinned)
                elif isinstance(node, nodes.NestedSDFG):
                    for nested_state in node.sdfg.states():
                        walk(nested_state, None, host_level)

        for state in sdfg.states():
            walk(state, None, True)
        return kernels

    def host_level_nested_sdfgs(self, state: SDFGState, entry: nodes.MapEntry | None):
        """Nested SDFGs under ``entry`` reached through taskloops and host maps only; one below a kernel is
        device code."""
        for node in self.scope_children[state].get(entry, ()):
            if isinstance(node, nodes.NestedSDFG):
                yield node
            elif isinstance(node, nodes.MapEntry) and (
                node in self.taskloops or node in self.host_maps or node in self.pinned
            ):
                yield from self.host_level_nested_sdfgs(state, node)

    def host_bodies(self, sdfg: SDFG) -> Iterator[SDFG]:
        """The nested SDFGs of ``sdfg`` that are host code, at any depth."""
        for state in sdfg.states():
            for node in self.host_level_nested_sdfgs(state, None):
                yield node.sdfg
                yield from self.host_bodies(node.sdfg)

    def host_level_scopes(self, state: SDFGState, scope_children: dict) -> list:
        """Every scope of ``state`` running as host code: the top level and the body of each taskloop and
        host map (not below a kernel)."""
        launchers = self.taskloops | self.host_maps
        found: list[nodes.MapEntry | None] = [None]
        for entry in found:  # grows as launchers are met; one under a kernel is never reached
            found.extend(
                node for node in scope_children[entry] if isinstance(node, nodes.MapEntry) and node in launchers
            )
        return found

    def under_pinned_map(self, scopes: dict[nodes.Node, nodes.EntryNode | None], node: nodes.Node) -> bool:
        """Whether a map pinned to the host by :func:`maps_pinned_by_host_loops` encloses ``node``."""
        scope = scopes[node]
        while scope is not None:
            if scope in self.pinned:
                return True
            scope = scopes[scope]
        return False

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

    def host_maps_under(self, state: SDFGState, entry: nodes.MapEntry) -> list[nodes.MapEntry] | None:
        """The threaded maps in the scope of ``entry``, nested SDFGs included; None when the scope holds device work."""
        threaded = []
        pending = list(self.scope_children[state].get(entry, ()))
        while pending:
            node = pending.pop()
            if isinstance(node, (nodes.MapEntry, nodes.LibraryNode)) and has_GPU_schedule(node):
                return None
            if isinstance(node, nodes.MapEntry):
                if node.map.schedule == dtypes.ScheduleType.CPU_Multicore:
                    threaded.append(node)
                pending += self.scope_children[state].get(node, ())
            elif isinstance(node, nodes.NestedSDFG):
                for n, parent in node.sdfg.all_nodes_recursive():
                    if isinstance(n, (nodes.MapEntry, nodes.LibraryNode)) and has_GPU_schedule(n):
                        return None
                    if isinstance(n, nodes.MapEntry) and n.map.schedule == dtypes.ScheduleType.CPU_Multicore:
                        threaded.append(n)
        return threaded
