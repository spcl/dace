# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Decide whether a fork/join pays, once, for regions and hoisted teams.

Two thresholds, one traversal: ``compiler.cpu.parallel_min_work_per_region``
gates symbolic top-level maps behind an OpenMP ``if`` clause, and
``compiler.cpu.parallel_min_work_per_thread`` caps a hoisted persistent team to
one thread per that many iterations. Both are compile-time graph annotations
(``Map.omp_parallel_if``, ``Map.omp_team_work``); the emitter only renders them.
"""

from typing import Any

import sympy

from dace import SDFG, dtypes, symbolic
from dace.config import Config
from dace.sdfg import nodes
from dace.sdfg.state import SDFGState
from dace.transformation import pass_pipeline as ppl


def team_already_capped(work: Any, share: int) -> bool:
    """Whether ``work`` already carries the per-thread division (idempotence guard)."""
    if work is None or work == 0:
        return True
    if not symbolic.issymbolic(work):
        return True
    try:
        expr = symbolic.pystr_to_symbolic(str(work))
    except Exception:
        return False
    rationals = [node for node in expr.atoms(sympy.Rational) if node.q == share]
    if rationals:
        return True
    return any(isinstance(node, sympy.Pow) and node.exp == -1 for node in expr.atoms(sympy.Pow))


class DecideForkJoinParallelism(ppl.Pass):
    """Set runtime fork/join guards and cap hoisted team sizes."""

    CATEGORY: str = "Device Specialization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return modified & ppl.Modifies.Nodes

    def apply_pass(self, sdfg: SDFG, _: dict[str, Any]) -> int | None:
        from dace.transformation.passes.cpu_specialization.decide_cpu_parallel_axes import pinned_inner_trips

        region_min = int(Config.get("compiler", "cpu", "parallel_min_work_per_region"))
        share = int(Config.get("compiler", "cpu", "parallel_min_work_per_thread"))
        changed = 0
        children_cache: dict[int, Any] = {}
        for node, state in sdfg.all_nodes_recursive():
            if not isinstance(state, SDFGState) or not isinstance(node, nodes.MapEntry):
                continue
            if node.map.schedule == dtypes.ScheduleType.CPU_Multicore and state.entry_node(node) is None:
                key = id(state)
                children = children_cache.get(key)
                if children is None:
                    children = state.scope_children()
                    children_cache[key] = children
                count = node.map.range.num_elements() * pinned_inner_trips(node, children)
                can_guard = (
                    region_min > 0
                    and symbolic.issymbolic(count)
                    and {str(free) for free in sympy.sympify(count).free_symbols} <= state.sdfg.symbols.keys()
                )
                want = f"({count}) >= {region_min}" if can_guard else None
                if node.map.omp_parallel_if != want:
                    node.map.omp_parallel_if = want
                    changed += 1
            elif node.map.schedule == dtypes.ScheduleType.CPU_Persistent:
                work = node.map.omp_team_work
                if share <= 0:
                    if work != 0:
                        node.map.omp_team_work = 0
                        changed += 1
                elif work is None or work == 0:
                    continue
                elif team_already_capped(work, share):
                    continue
                else:
                    node.map.omp_team_work = work / sympy.Integer(share)
                    changed += 1
        return changed or None
