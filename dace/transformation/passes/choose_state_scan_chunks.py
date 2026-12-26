# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""How many chunks a :class:`~dace.libraries.standard.nodes.state_scan.StateScan` cuts its iterations into, decided
for the target like an OpenMP schedule.

A scan's chunks run at once, so a scan fills the machine only with enough of them: on a CPU a few per core (the
``ITERATIONS_PER_THREAD`` the parallel axes decision asks of a map), on a GPU one per resident thread. A chunk
still needs enough iterations for its run to meet the one that corrects it and to dwarf its fix-up and its share of the
compose, and the table form a FINITE scan falls back on holds ``chunks * count`` states, so the count is capped by both.
"""

from typing import Any

import sympy

from dace import SDFG, SDFGState, dtypes, symbolic
from dace.libraries.standard.nodes.state_scan import GPU_BLOCK_THREADS, StateScan, StateScanKind
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, LoopRegion
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.canonicalize.libnode_parallelism import libnode_is_sequential
from dace.transformation.passes.cpu_specialization.machine import ITERATIONS_PER_THREAD, topology
from dace.transformation.passes.dead_state_elimination import DeadStateElimination
from dace.transformation.passes.gpu_specialization.resident_blocks import device_limits
from dace.transformation.passes.loop_specialization import SPECIALIZATION_FALLBACK_PIN

#: Fewest iterations a chunk is cut to.
MIN_CHUNK_ITERATIONS = 256
#: Fewest iterations per state a chunk of a FINITE scan is cut to on a CPU: runs from two states of a random automaton
#: meet after about ``count`` iterations, and a chunk that ends before its runs meet moves the next one's start.
MEETING_ITERATIONS_PER_STATE = 8
#: Most entries of a FINITE scan's fallback tables (``chunks * count``).
MAX_TABLE_ENTRIES = 1 << 24


def machine_chunks(device: dtypes.DeviceType) -> int | None:
    """Chunks that fill ``device``: a few per CPU core, or one per thread the GPU holds resident; ``None`` when no
    GPU is visible or configured to size by."""
    if device == dtypes.DeviceType.CPU:
        return topology().physical_cores * ITERATIONS_PER_THREAD

    try:
        return device_limits().resident_blocks(GPU_BLOCK_THREADS) * GPU_BLOCK_THREADS
    except RuntimeError:
        return None


def capped(node: StateScan, target: int, device: dtypes.DeviceType = dtypes.DeviceType.CPU):
    """``target`` chunks, at most one per :data:`MIN_CHUNK_ITERATIONS` (on a CPU also
    :data:`MEETING_ITERATIONS_PER_STATE` per state) and within :data:`MAX_TABLE_ENTRIES`, and at least two: the fix-up
    maps run over the chunks after the first."""
    # from the node's own expressions, not their text: a symbol re-parsed from a name loses its dtype
    span = symbolic.pystr_to_symbolic(node.end) - symbolic.pystr_to_symbolic(node.begin)
    bound = symbolic.int_ceil(span, MIN_CHUNK_ITERATIONS)
    if node.kind is StateScanKind.FINITE:
        count = symbolic.pystr_to_symbolic(node.count)
        if device == dtypes.DeviceType.CPU:
            bound = sympy.Min(bound, symbolic.int_ceil(span, MEETING_ITERATIONS_PER_STATE * count))
        bound = sympy.Min(bound, symbolic.py_floor(MAX_TABLE_ENTRIES, count))
    chunks = sympy.Min(target, sympy.Max(2, bound))
    # SymPy's construction cache can hand back an equal expression over a same-named symbol of another dtype: put the
    # node's own instances back (``xreplace``; ``subs`` sees the two as equal and keeps the stale one)
    own = {
        str(sym): sym
        for expr in (node.begin, node.end, node.count)
        for sym in symbolic.pystr_to_symbolic(expr).free_symbols
    }
    return chunks.xreplace({sym: own[str(sym)] for sym in chunks.free_symbols if str(sym) in own})


def inside_map(state: SDFGState, node: StateScan) -> bool:
    """Whether a map encloses ``node``, through the nested SDFGs around it."""
    while state is not None:
        if state.entry_node(node) is not None:
            return True
        owner = state.sdfg.parent_nsdfg_node
        node, state = owner, state.sdfg.parent
    return False


def refuse_team(state: SDFGState) -> bool:
    """Make the run-time test of the thread count around ``state`` (:func:`pays_on_team`) fail, as the count it reads is
    the machine's and one thread gets here; returns whether there is one. The check of the table in front of it
    (``add_merge_check``) runs under the same test and fails with it. The loop of the other arm is then no fallback: it
    loses that pin and the line naming the test."""
    region = state.parent_graph
    while region is not state.sdfg:
        choice = region.parent_graph
        if isinstance(choice, ConditionalBlock) and tests_team(choice):
            for block in choice.parent_graph.nodes():
                if isinstance(block, ConditionalBlock) and tests_team(block):
                    block.branches[0][0] = CodeBlock("False")  # type: ignore[index]  # stored as a list
            for _, arm in choice.branches[1:]:
                for loop in arm.nodes():
                    if isinstance(loop, LoopRegion) and loop.pinned_by == SPECIALIZATION_FALLBACK_PIN:
                        loop.pinned_by = loop.specialization_hint = ""
            return True
        region = choice
    return False


def tests_team(choice: ConditionalBlock) -> bool:
    """Whether the first test of ``choice`` reads the thread count."""
    test = choice.branches[0][0]
    return test is not None and symbolic.NUM_THREADS_SYMBOL in test.get_free_symbols()


class ChooseStateScanChunks(ppl.Pass):
    """Set the chunk count of every ``StateScan``: one inside a parallel scope, from the target machine at top level."""

    CATEGORY: str = "Optimization Preparation"

    def __init__(self, device: dtypes.DeviceType = dtypes.DeviceType.CPU):
        super().__init__()
        self.device = device

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return modified & ppl.Modifies.Nodes

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """:returns: The number of scans given a chunk count, or ``None`` if none was."""
        targets: dict[dtypes.DeviceType, int | None] = {}
        chosen = 0
        refused = False
        for node, state in sdfg.all_nodes_recursive():
            if not isinstance(node, StateScan) or not isinstance(state, SDFGState):
                continue
            device = dtypes.DeviceType.CPU
            if self.device == dtypes.DeviceType.GPU and node.schedule in dtypes.GPU_SCHEDULES:
                device = dtypes.DeviceType.GPU
            # one thread runs a scan inside a parallel scope: as the loop it was lifted from, else in one chunk. A block
            # scan sizes itself
            on_gpu = self.device == dtypes.DeviceType.GPU
            if inside_map(state, node) if on_gpu else libnode_is_sequential(node, state, sdfg):
                node.chunks = 1
                chosen += 1
                refused = refuse_team(state) or refused
                continue
            if device not in targets:
                targets[device] = machine_chunks(device)
            target = targets[device]
            if target is None:
                continue
            node.chunks = capped(node, target, device)
            chosen += 1
        if refused:
            for owner in list(sdfg.all_sdfgs_recursive()):
                DeadStateElimination().apply_pass(owner, {})
        return chosen or None
