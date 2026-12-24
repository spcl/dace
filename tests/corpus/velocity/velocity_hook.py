# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The velocity-tendencies pipeline, as a dace-fortran e2e harness hook (``OCEAN_E2E_SDFG_HOOK``).

The harness runs it on the freshly built SDFG in its child process: bake the configuration in ``VT_CONFIG``, drop
the branches it decides, parallelize, offload when ``VT_DEVICE`` is ``gpu``, and re-snapshot the Fortran signature
the binding is generated from.
"""

import copy
import json
import os

from dace import dtypes
from dace.sdfg import SDFG, nodes
from dace.sdfg.state import ConditionalBlock, LoopRegion
from dace.transformation.passes.config_propagation import specialize_variant
from dace.transformation.passes.loop_specialization import SPECIALIZATION_FALLBACK_PIN
from dace.transformation.passes.offloading.offload_to_accelerator import OffloadToAccelerator, fold_constant_tables


def block_maps(sdfg: SDFG) -> list[nodes.MapEntry]:
    """The outermost maps over a block range (``i_startblk:i_endblk``): ICON launches its kernels from these, one block
    at a time, so they stay host code."""
    found = []
    for node, state in sdfg.all_nodes_recursive():
        if not isinstance(node, nodes.MapEntry) or not str(node.map.range[0][0]).endswith("startblk"):
            continue
        scope = state.entry_node(node)
        while scope is not None and not str(scope.map.range[0][0]).endswith("startblk"):
            scope = state.entry_node(scope)
        if scope is None:
            found.append(node)
    return found


def without_fallbacks(sdfg: SDFG) -> tuple[SDFG, list[str]]:
    """A copy of ``sdfg`` as it runs where its run-time checks hold, and the labels of the loops it runs in order where
    they do not: the arms of those loops are gone from the copy."""
    parallel, labels = copy.deepcopy(sdfg), []
    for block in list(parallel.all_control_flow_blocks(recursive=True)):
        if not isinstance(block, ConditionalBlock):
            continue
        for condition, arm in list(block.branches):
            kept = [b for b in arm.nodes() if isinstance(b, LoopRegion) and b.pinned_by == SPECIALIZATION_FALLBACK_PIN]
            if condition is None and kept:
                labels += [loop.label for loop in kept]
                block.remove_branch(arm)
    return parallel, labels


def kernels(sdfg: SDFG) -> int:
    return sum(
        1
        for node, parent in sdfg.all_nodes_recursive()
        if isinstance(node, nodes.MapEntry) and node.map.schedule == dtypes.ScheduleType.GPU_Device
    )


def pipeline(sdfg: SDFG, values: dict, device: str) -> None:
    from dace_fortran.pipelines import num_loops, num_maps, optimize

    specialize_variant(sdfg, values)
    optimize(sdfg)
    parallel, fallbacks = without_fallbacks(sdfg)
    print(f"VT_PIPELINE maps={num_maps(parallel)} loops={num_loops(parallel)} fallbacks={fallbacks}", flush=True)
    if device == "gpu":
        hosts = block_maps(sdfg)
        fold_constant_tables(sdfg, hosts)
        OffloadToAccelerator(host_maps=hosts).apply_pass(sdfg, {})
        parallel, unused = without_fallbacks(sdfg)
        print(f"VT_GPU host_maps={len(block_maps(parallel))} kernels={kernels(parallel)}", flush=True)


def run(sdfg: SDFG) -> None:
    from dace_fortran.bindings.frozen_signature import refreeze

    pipeline(sdfg, json.loads(os.environ["VT_CONFIG"]), os.environ.get("VT_DEVICE", "cpu"))
    refreeze(sdfg)
