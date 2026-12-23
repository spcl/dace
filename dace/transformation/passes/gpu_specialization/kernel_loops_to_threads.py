# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Give the threads of a kernel the iterations of the parallel loop each of them would run alone.

On a GPU a level loop around plane kernels launches them once per level, so the device offload demotes it to a
host loop (:func:`~dace.transformation.passes.cpu_specialization.demote_level_maps.demote_uncoalesced_level_maps`)
and the lane interchange then moves it into the plane maps, one launch in all. Each thread of that kernel walks every
level alone (ICON's ``velocity_tendencies``, about ``nproma`` threads, each walking 90 levels)::

    GPU_Device map b, i:                        # acc: [nblks, nproma], GPU_Global, one element per thread
        for jk in levels:                       # parallel: no iteration reads what another writes
            acc[b, i] = 0; acc[b, i] += ...; z[b, jk, i] = acc[b, i]

When the loop's iterations are independent once each thread's elements of the containers that only the kernel uses
are its own, this pass makes them so and gives the loop to the threads::

    GPU_Device map b, jk, i:                    # acc: a register of each thread
        acc = 0; acc += ...; z[b, jk, i] = acc

1. A transient that only this kernel accesses, and that the loop accesses at one element per thread, becomes a
   one-element ``Register`` transient of the loop's body: no thread reads another's element, and nothing outside the
   kernel reads it.
2. :func:`~dace.transformation.passes.parallelization.parallelize_loops.parallelize_loop` turns the loop into a map; it refuses a loop whose
   iterations still depend on each other, and the kernel is left as it was.
3. The body is inlined and the map collapsed into the kernel, its parameters ordered by stride (the most contiguous
   innermost, the thread axis), and the ``SMALL`` axes moved into a loop inside each thread
   (:func:`~dace.transformation.passes.gpu_specialization.contiguous_axis_to_threads.isolate_small_map_axes`).

The kernel launch count stays one; nothing turns device work into host work.
"""

import ast
import copy
from typing import Any

from dace import SDFG, Memlet, SDFGState, data, dtypes, properties, subsets
from dace.frontend.python import astutils
from dace.sdfg import nodes
from dace.sdfg.memlet_utils import MemletReplacer
from dace.sdfg.state import LoopRegion, SymbolResolver
from dace.transformation import helpers as xfh
from dace.transformation import pass_pipeline as ppl
from dace.transformation.dataflow.map_collapse import MapCollapse
from dace.transformation.helpers import permute_map
from dace.transformation.interstate.sdfg_nesting import InlineSDFG
from dace.transformation.passes.gpu_specialization.contiguous_axis_to_threads import isolate_small_map_axes
from dace.transformation.passes.minimize_access_strides import min_stride_order
from dace.transformation.passes.parallelization.parallelize_loops import loop_parallelizes, parallelize_loop


def kernel_loop(state: SDFGState, entry: nodes.MapEntry) -> tuple[nodes.NestedSDFG, LoopRegion] | None:
    """The nested SDFG that is the whole body of the kernel ``entry`` and the loop that is the whole nested SDFG."""
    body = state.scope_children()[entry]
    if len(body) != 2 or not isinstance(body[0], nodes.NestedSDFG):
        return None
    nest = body[0]
    blocks = nest.sdfg.nodes()
    if len(blocks) != 1 or not isinstance(blocks[0], LoopRegion):
        return None
    return nest, blocks[0]


def lane_private(sdfg: SDFG, state: SDFGState, entry: nodes.MapEntry, nest: nodes.NestedSDFG) -> list[str]:
    """The transients only the kernel ``entry`` accesses, through ``nest`` and at one element per thread."""
    exit_node = state.exit_node(entry)
    edges = state.in_edges(nest) + state.out_edges(nest)
    names = {edge.data.data for edge in edges if edge.data.data is not None}
    private = []
    for name in sorted(names):
        if not sdfg.arrays[name].transient:
            continue
        if any(edge.data.subset.num_elements() != 1 for edge in edges if edge.data.data == name):
            continue
        users = [(other, node) for other in sdfg.states() for node in other.data_nodes() if node.data == name]
        if all(
            other is state and all(edge.dst is entry or edge.src is exit_node for edge in other.all_edges(node))
            for other, node in users
        ):
            private.append(name)
    return private


def to_one_element(sdfg: SDFG, name: str, transient: bool) -> None:
    """Make ``name`` of ``sdfg`` one ``Register`` element and every access of it, nested ones included, that element.

    Every access lies inside the one element its caller passes, so each is that element."""
    # Conditions and assignments are parsed against the shape they were written for, so they go first
    replacer = MemletReplacer(sdfg.arrays, lambda read: Memlet(data=name, subset=subsets.Range([(0, 0, 1)])), {name})
    codes = [code for region in sdfg.all_control_flow_regions() for code in region.get_meta_codeblocks()]
    for edge in sdfg.all_interstate_edges():
        codes.append(edge.data.condition)
        for symbol, value in edge.data.assignments.items():
            edge.data.assignments[symbol] = astutils.unparse(replacer.visit(ast.parse(value)))
    for code in codes:
        code.code = [replacer.visit(statement) for statement in code.code]
    desc = sdfg.arrays[name]
    sdfg.arrays[name] = data.Array(desc.dtype, (1,), transient=transient, storage=dtypes.StorageType.Register)
    for state in sdfg.states():
        for edge in state.edges():
            if edge.data.data == name:
                edge.data.subset = subsets.Range([(0, 0, 1)])
        for node in state.nodes():
            if not isinstance(node, nodes.NestedSDFG):
                continue
            for edge in state.in_edges(node) + state.out_edges(node):
                if edge.data.data == name:
                    to_one_element(node.sdfg, edge.dst_conn if edge.dst is node else edge.src_conn, False)


def one_element_accesses(sdfg: SDFG, name: str) -> bool:
    """Whether every access of ``name`` in ``sdfg``, nested ones included, is one element."""
    for state in sdfg.states():
        for edge in state.edges():
            if edge.data.data == name and edge.data.subset.num_elements() != 1:
                return False
        for node in state.nodes():
            if isinstance(node, nodes.NestedSDFG):
                for edge in state.in_edges(node) + state.out_edges(node):
                    if edge.data.data == name and not one_element_accesses(
                        node.sdfg, edge.dst_conn if edge.dst is node else edge.src_conn
                    ):
                        return False
    return True


def privatize(state: SDFGState, nest: nodes.NestedSDFG, name: str) -> None:
    """Move the transient ``name`` into ``nest`` as one ``Register`` element per thread."""
    edges = [edge for edge in state.in_edges(nest) + state.out_edges(nest) if edge.data.data == name]
    inner = {edge.dst_conn if edge.dst is nest else edge.src_conn for edge in edges}
    for edge in edges:
        state.remove_memlet_path(edge)
    for node in [node for node in state.data_nodes() if node.data == name and state.degree(node) == 0]:
        state.remove_node(node)
    for connector in inner:
        if connector in nest.in_connectors:
            nest.remove_in_connector(connector)
        if connector in nest.out_connectors:
            nest.remove_out_connector(connector)
        to_one_element(nest.sdfg, connector, True)
    if not any(node.data == name for other in state.sdfg.states() for node in other.data_nodes()):
        state.sdfg.remove_data(name, validate=False)


def thread_loop(sdfg: SDFG, state: SDFGState, entry: nodes.MapEntry, resolver: SymbolResolver) -> bool:
    """Give the threads of the kernel ``entry`` the iterations of its loop (see the module docstring)."""
    found = kernel_loop(state, entry)
    if found is None:
        return False
    nest, loop = found
    private = [
        name for name in lane_private(sdfg, state, entry, nest) if one_element_accesses_through(state, nest, name)
    ]
    # Decide on a copy: a loop that stays a loop leaves the kernel untouched.
    trial = copy.deepcopy(nest.sdfg)
    # Detached: the trial is its own root
    trial.parent, trial.parent_sdfg, trial.parent_nsdfg_node = None, None, None
    trial.reset_cfg_list()
    for name in private:
        for connector in connectors_of(state, nest, name):
            to_one_element(trial, connector, True)
    trial_loop = next(block for block in trial.nodes() if isinstance(block, LoopRegion))
    if not loop_parallelizes(trial_loop):
        return False
    for name in private:
        privatize(state, nest, name)
    if not parallelize_loop(nest.sdfg, loop, proven=True, propagate=False):
        raise RuntimeError(f"Kernel loop '{loop.label}' passed its probe on the trial copy but did not lift")
    if not InlineSDFG.can_be_applied_to(sdfg, nested_sdfg=nest):
        return True
    InlineSDFG.apply_to(sdfg, nested_sdfg=nest, verify=False, save=False)
    inner = state.scope_children()[entry][0]
    if not isinstance(inner, nodes.MapEntry) or len(state.scope_children()[entry]) != 2:
        return True
    if not MapCollapse.can_be_applied_to(sdfg, outer_map_entry=entry, inner_map_entry=inner, permissive=True):
        return True
    kernel, _ = MapCollapse.apply_to(sdfg, outer_map_entry=entry, inner_map_entry=inner, permissive=True, save=False)
    scope = state.scope_subgraph(kernel, include_entry=True, include_exit=True)
    order = min_stride_order(scope.edges(), sdfg, list(kernel.map.params))
    if order is not None:
        permute_map(kernel, order)
    isolate_small_map_axes(state, kernel, resolver)
    return True


def connectors_of(state: SDFGState, nest: nodes.NestedSDFG, name: str) -> set[str]:
    """The connectors of ``nest`` through which the outer container ``name`` enters or leaves it."""
    return {
        edge.dst_conn if edge.dst is nest else edge.src_conn
        for edge in state.in_edges(nest) + state.out_edges(nest)
        if edge.data.data == name
    }


def one_element_accesses_through(state: SDFGState, nest: nodes.NestedSDFG, name: str) -> bool:
    """Whether ``nest`` accesses the outer container ``name`` at one element everywhere inside."""
    return all(one_element_accesses(nest.sdfg, connector) for connector in connectors_of(state, nest, name))


@properties.make_properties
class KernelLoopsToThreads(ppl.Pass):
    """Give each kernel's threads the parallel loop each would walk alone (see the module docstring)."""

    CATEGORY: str = "Device Specialization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """Rewrite every kernel of ``sdfg``, nested SDFGs included, whose body is one parallel loop.

        :param sdfg: the offloaded SDFG after :class:`PromoteHostMapsToKernels`, in place.
        :param pipeline_results: unused.
        :returns: how many kernels took their loop, or ``None`` if none did.
        """
        resolver = SymbolResolver()
        kernels = [
            (state, node)
            for owner in sdfg.all_sdfgs_recursive()
            for state in owner.states()
            for node in state.nodes()
            if isinstance(node, nodes.MapEntry)
            and node.map.schedule == dtypes.ScheduleType.GPU_Device
            and state.entry_node(node) is None
            and not xfh.get_parent_map(state, node)
        ]
        changed = sum(thread_loop(state.sdfg, state, entry, resolver) for state, entry in kernels)
        return changed or None
