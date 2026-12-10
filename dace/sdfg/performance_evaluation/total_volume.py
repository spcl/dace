# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Static analysis of the bytes an SDFG reads from and writes to global memory. Can be used as a
Python script or as a library (``analyze_sdfg``)."""

import argparse
import os
from collections import deque
from copy import deepcopy

import sympy as sp

from dace import SDFG, SDFGState
from dace.data import View
from dace.dtypes import DeviceType, StorageType
from dace.memlet import Memlet
from dace.sdfg import infer_types
from dace.sdfg import nodes as nd
from dace.sdfg.performance_evaluation.helpers import get_static_symbols
from dace.sdfg.state import (
    AbstractControlFlowRegion,
    BreakBlock,
    ConditionalBlock,
    ContinueBlock,
    LoopRegion,
    ReturnBlock,
)
from dace.symbolic import pystr_to_symbolic
from dace.transformation.auto.auto_optimize import auto_optimize
from dace.transformation.passes.analysis import loop_analysis

#: Storage types whose accesses count as global-memory traffic.
COUNTED_STORAGE = (StorageType.CPU_Heap, StorageType.GPU_Global)

#: Read and write volume in bytes.
Volume = tuple[sp.Expr, sp.Expr]

#: Enclosing iteration variables, innermost last: (name, (start, end inclusive, step)).
RangeStack = list[tuple[str, tuple[sp.Expr, sp.Expr, sp.Expr]]]


def memlet_bytes(sdfg: SDFG, memlet: Memlet) -> sp.Expr:
    """Bytes one execution of a memlet moves."""
    return memlet.subset.num_elements() * sdfg.arrays[memlet.data].dtype.bytes


def sum_over_ranges(volume: sp.Expr, range_stack: RangeStack) -> sp.Expr:
    """Sum a per-iteration volume over every enclosing iteration range, innermost first."""
    for var, (start, end, step) in reversed(range_stack):
        index = sp.Symbol(var)
        trip = sp.Symbol(f"{var}_trip")
        # Match by name: the memlet's symbol may carry another dtype than ``index``.
        by_name = {sym.name: sym for sym in volume.free_symbols}
        body = volume.subs(by_name[var], step * trip + start) if var in by_name else volume
        # A unit step needs no floor, which sympy cannot drop on symbols without integer assumptions.
        last = end - start if step == 1 else (end - start) // step
        volume = sp.summation(body, (trip, 0, last))
    return sp.simplify(volume)


def scope_volume(
    state: SDFGState,
    entry: nd.EntryNode | None,
    region_volumes: dict[AbstractControlFlowRegion, Volume],
    range_stack: RangeStack,
) -> Volume:
    """Volume of the nodes directly in the scope of ``entry`` (the state's top level for None)."""
    sdfg = state.sdfg
    read = sp.Integer(0)
    write = sp.Integer(0)
    for node in state.scope_children()[entry]:
        if isinstance(node, nd.AccessNode):
            desc = sdfg.arrays[node.data]
            if isinstance(desc, View) or desc.storage not in COUNTED_STORAGE:
                continue
            node_read = sum(
                (memlet_bytes(sdfg, e.data) for e in state.out_edges(node) if not isinstance(e.dst, nd.NestedSDFG)),
                sp.Integer(0),
            )
            node_write = sum(
                (memlet_bytes(sdfg, e.data) for e in state.in_edges(node) if not isinstance(e.src, nd.NestedSDFG)),
                sp.Integer(0),
            )
            read += sum_over_ranges(node_read, range_stack)
            write += sum_over_ranges(node_write, range_stack)
        elif isinstance(node, nd.NestedSDFG):
            nested_read, nested_write = cfr_volume(node.sdfg, region_volumes, range_stack)
            # Outer symbols replace mapped ones, and a suffix keeps local symbols from clashing.
            mapping = dict(node.symbol_mapping)
            for sym in node.sdfg.symbols:
                if sym not in node.symbol_mapping:
                    mapping[sym] = sp.Symbol(f"{sym}_{node.sdfg.cfg_id}")
            read += nested_read.subs(mapping)
            write += nested_write.subs(mapping)
        elif isinstance(node, nd.MapEntry):
            params = list(zip(node.map.params, node.map.range))
            range_stack.extend(params)
            map_read, map_write = scope_volume(state, node, region_volumes, range_stack)
            del range_stack[-len(params) :]
            read += map_read
            write += map_write
    return read, write


def loop_range(loop: LoopRegion, depth: int) -> tuple[str, tuple[sp.Expr, sp.Expr, sp.Expr]]:
    """The loop's iteration range, or a fresh counter over its execution count when the bounds are unknown."""
    start = loop_analysis.get_init_assignment(loop)
    end = loop_analysis.get_loop_end(loop)
    step = loop_analysis.get_loop_stride(loop)
    if loop.loop_variable and start is not None and end is not None and step is not None:
        return loop.loop_variable, (start, end, step)
    return f"byte_access_loop_range_var_{depth}", (sp.Integer(0), loop.start_block.executions, sp.Integer(1))


def cfr_volume(
    region: AbstractControlFlowRegion, region_volumes: dict[AbstractControlFlowRegion, Volume], range_stack: RangeStack
) -> Volume:
    """Volume of a control-flow region. Conditional blocks take the maximum over their branches."""
    for block in region.nodes():
        if isinstance(block, SDFGState):
            region_volumes[block] = scope_volume(block, None, region_volumes, range_stack)
        elif isinstance(block, LoopRegion):
            range_stack.append(loop_range(block, len(range_stack)))
            region_volumes[block] = cfr_volume(block, region_volumes, range_stack)
            range_stack.pop()
        elif isinstance(block, ConditionalBlock):
            branches = [cfr_volume(branch, region_volumes, range_stack) for condition, branch in block.branches]
            region_volumes[block] = (sp.Max(*(r for r, w in branches)), sp.Max(*(w for r, w in branches)))
        elif isinstance(block, (ReturnBlock, ContinueBlock, BreakBlock)):
            region_volumes[block] = (sp.Integer(0), sp.Integer(0))
        else:
            region_volumes[block] = cfr_volume(block, region_volumes, range_stack)

    # Branching lives in ConditionalBlocks, so blocks of one region form a single path: sum them,
    # with each block's volume rewritten by the interstate assignments that reach it.
    read = sp.Integer(0)
    write = sp.Integer(0)
    queue: deque[tuple[object, dict[sp.Expr, sp.Expr]]] = deque([(region.start_block, {})])
    while queue:
        block, mapping = queue.popleft()
        for edge in region.out_edges(block):
            assigned = {pystr_to_symbolic(k): pystr_to_symbolic(v) for k, v in edge.data.assignments.items()}
            new_mapping = {k: v.subs(assigned) for k, v in {**mapping, **assigned}.items()}
            queue.append((edge.dst, new_mapping))
        block_read, block_write = region_volumes[block]
        read += block_read.subs(mapping)
        write += block_write.subs(mapping)
    region_volumes[region] = (read, write)
    return read, write


def analyze_sdfg(sdfg: SDFG) -> Volume:
    """Bytes ``sdfg`` reads from and writes to global memory, as symbolic expressions of its arguments."""
    sdfg = deepcopy(sdfg)
    # Count the traffic of the optimized program: fusion removes intermediate arrays.
    auto_optimize(sdfg, DeviceType.CPU)
    infer_types.set_default_schedule_and_storage_types(sdfg)
    static_symbols = get_static_symbols(sdfg)
    read, write = cfr_volume(sdfg, {}, [])
    return read.subs(static_symbols), write.subs(static_symbols)


def main() -> None:
    parser = argparse.ArgumentParser(
        "total_volume",
        usage="python total_volume.py [-h] filename",
        description="Analyze the bytes an SDFG reads and writes.",
    )
    parser.add_argument("filename", type=str, help="The SDFG file to analyze.")
    args = parser.parse_args()
    if not os.path.exists(args.filename):
        print(args.filename, "does not exist.")
        exit()
    read, write = analyze_sdfg(SDFG.from_file(args.filename))
    print(80 * "-")
    print("Reads:", read, "bytes\nWrites:", write, "bytes")
    print(80 * "-")


if __name__ == "__main__":
    main()
