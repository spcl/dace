# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Structural and numerical tests for loop distribution on TSVC kernels.

Structure is asserted alongside values because a numeric comparison alone also passes on an
unsplit loop.
"""

import os

os.environ.setdefault("OMPI_MCA_pml", "ob1")
os.environ.setdefault("OMPI_MCA_btl", "self,vader")
os.environ.setdefault("UCX_VFS_ENABLE", "n")

import numpy as np
import pytest

from dace.sdfg import nodes as nd
from dace.sdfg import utils as sdutil
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.canonicalize.loop_distribution import DistributeLoops
from dace.transformation.passes.canonicalize.pipeline import build_stages, canonicalize
from tests.canonicalize.first_round import first_round_stages
from tests.corpus.tsvc import tsvc
from tests.corpus.tsvc.tsvc_numpy import REFERENCES


def canonicalized(name):
    """``(kernel, sdfg)`` for one TSVC kernel put through the production canonicalize recipe."""
    kernel = tsvc.collect(name=name)[0]
    sdfg = tsvc.to_sdfg(kernel, "dist_" + name, simplify=True)
    canonicalize(sdfg, validate=True, peel_limit=4)
    return kernel, sdfg


def distributed(name):
    """``(kernel, sdfg)`` stopped right after ``DistributeLoops``, before maps and re-fusion hide loop count/order."""
    kernel = tsvc.collect(name=name)[0]
    sdfg = tsvc.to_sdfg(kernel, "split_" + name, simplify=True)
    for stage_label, unit in first_round_stages(build_stages()):
        unit.apply_pass(sdfg, {})
        if isinstance(unit, DistributeLoops):
            break
    sdfg.reset_cfg_list()
    return kernel, sdfg


def split_loops_in_order(sdfg):
    """The arrays each residual loop writes, in the order the SDFG runs the loops."""
    loops = residual_loops(sdfg)
    regions = {id(loop.parent_graph): loop.parent_graph for loop in loops}
    assert len(regions) == 1, "the split must leave its loops in one region"
    graph = next(iter(regions.values()))
    return [
        written_arrays(blk)
        for blk in sdutil.dfs_topological_sort(graph, [graph.start_block])
        if isinstance(blk, LoopRegion) and blk.loop_variable
    ]


def reaches(state, src, dst):
    """Whether dataflow forces ``src`` before ``dst``; unordered scopes have no path."""
    seen, stack = {id(src): None}, [src]
    while stack:
        node = stack.pop()
        if node is dst:
            return True
        for edge in state.out_edges(node):
            if id(edge.dst) not in seen:
                seen[id(edge.dst)] = None
                stack.append(edge.dst)
    return False


def map_writing(sdfg, name):
    """``(state, entry)`` of the one top-level map storing to ``name``."""
    found = [
        (state, entry)
        for state in sdfg.states()
        for entry in state.nodes()
        if isinstance(entry, nd.MapEntry)
        and state.entry_node(entry) is None
        and name in written_arrays_of_scope(state, entry)
    ]
    assert len(found) == 1, f"expected exactly one top-level map writing {name}, got {len(found)}"
    return found[0]


def written_arrays_of_scope(state, entry):
    """The non-transient arrays the map under ``entry`` stores to, sorted."""
    return sorted(
        {
            e.data.data
            for e in state.in_edges(state.exit_node(entry))
            if e.data is not None and e.data.data is not None and not state.sdfg.arrays[e.data.data].transient
        }
    )


def residual_loops(sdfg):
    """The sequential ``LoopRegion`` s canonicalize did not turn into parallel work."""
    return [r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion) and r.loop_variable]


def num_maps(sdfg):
    return sum(1 for node, _ in sdfg.all_nodes_recursive() if isinstance(node, nd.MapEntry))


def written_arrays(loop):
    """The non-transient arrays ``loop``'s body stores to, sorted.

    An EMPTY in-memlet is an ordering edge and moves no value, so it must not read as a store --
    ``s243`` holds such an edge on ``d`` and would otherwise report ``d`` among its outputs.
    """
    out = set()
    for state in loop.states():
        for node in state.data_nodes():
            stores = [e for e in state.in_edges(node) if e.data is not None and not e.data.is_empty()]
            if stores and not state.sdfg.arrays[node.data].transient:
                out.add(node.data)
    return sorted(out)


def assert_matches_reference(kernel, sdfg):
    """Canonicalized kernel must reproduce the numpy reference element for element.

    Read structure off ``sdfg`` before compiling; compiling is one-way.
    """
    arrays, call_kwargs = tsvc.make_inputs(kernel)
    ref = {n: a.copy() for n, a in arrays.items()}
    REFERENCES[kernel.name](**ref, **call_kwargs)
    got = {n: a.copy() for n, a in arrays.items()}
    csdfg = sdfg.compile()
    csdfg(**got, **call_kwargs)
    for n, arr in arrays.items():
        if np.issubdtype(arr.dtype, np.integer):
            continue
        assert np.allclose(ref[n], got[n], equal_nan=True), f"{kernel.name}: value mismatch on {n}"


def test_s211_reader_and_writer_of_b_become_two_maps():
    """``a[i] = b[i-1] + c[i]*d[i]; b[i] = b[i+1] - e[i]*d[i]``.

    ``b`` is read one behind by one statement and one ahead by the other, so no single loop is
    parallel; the ``b`` writer reads ahead of its store, so it runs first and ``a`` reads finished ``b``.
    """
    kernel, sdfg = canonicalized("s211_d_single")
    assert residual_loops(sdfg) == [], "s211 must distribute into two parallel maps"
    assert num_maps(sdfg) >= 2
    assert_matches_reference(kernel, sdfg)


def test_s261_dead_staging_does_not_keep_the_clone_sequential():
    """``t = a[i]+b[i]; a[i] = t + c[i-1]; c[i] = c[i]*d[i]``.

    Pruning must drop the dead ``c[i-1]`` read and its unused staging so the ``c`` clone reads and writes
    only ``c[i]`` and maps.
    """
    kernel, sdfg = canonicalized("s261_d_single")
    assert residual_loops(sdfg) == [], "s261 must distribute into two parallel maps"
    assert num_maps(sdfg) >= 2
    assert_matches_reference(kernel, sdfg)


def test_s261_runs_the_writer_of_c_before_its_reader():
    """The s261 split order, asserted on both forms it passes through.

    ``a[i] = (a[i] + b[i]) + c[i - 1]`` reads the ``c`` stored one iteration earlier, a carried
    dependence at distance 1, so only ``c`` then ``a`` reproduces the fused loop. Reverse order sees the
    original ``c`` and still validates/parallelizes, so pin the loop order.
    """
    _kernel, split = distributed("s261_d_single")
    assert split_loops_in_order(split) == [["c"], ["a"]], "the c loop must be emitted before the a loop"

    kernel, sdfg = canonicalized("s261_d_single")
    assert num_maps(sdfg) == 2, "s261 must end up as exactly two maps"
    writer_state, writer = map_writing(sdfg, "c")
    reader_state, reader = map_writing(sdfg, "a")
    assert writer_state is reader_state, "both maps land in one state, joined by the c they share"
    assert reaches(writer_state, writer_state.exit_node(writer), reader), (
        "the a map must read the c the other map wrote, not the original"
    )
    assert_matches_reference(kernel, sdfg)


def test_s241_raw_dependence_cycle_is_refused():
    """``a[i] = b[i]*c[i]*d[i]; b[i] = a[i]*a[i+1]*d[i]`` -- the split must NOT fire.

    S1 feeds S2 through ``a[i]`` in the same iteration, and S2 reads ``a[i + 1]`` before S1's next
    iteration overwrites it: S1 must run first on one constraint and S2 on the other, so neither order
    is legal. Pinned on the RAW shape; later ``BreakAntiDependence(forward_reads=True)`` snapshots
    ``a`` and may legally enable distribution.
    """
    _kernel, split = distributed("s241_d_single")
    assert split_loops_in_order(split) == [["a", "b"]], "s241 is a dependence cycle and must stay one loop"


def test_s243_dependence_cycle_is_refused():
    """``a[i] = ..; b[i] = a[i] + ..; a[i] = b[i] + a[i+1]*d[i]`` -- three-statement dependence cycle.

    ``a`` and ``b`` feed each other within an iteration and ``a[i + 1]`` reaches across it, so the groups
    form one strongly connected component and the split declines at every point in the recipe.
    """
    _kernel, split = distributed("s243_d_single")
    assert split_loops_in_order(split) == [["a", "b"]], "s243 is a dependence cycle and must stay one loop"


def test_s3251_three_groups_need_a_sorted_order():
    """``a[i+1] = b[i]+c[i]; b[i] = c[i]*e[i]; d[i] = a[i]*e[i]`` -- three groups, two constraints.

    ``d`` reads ``a`` before its store reaches that element, and ``a`` reads the ``b`` overwritten by the
    third group. One legal order exists, but not a binary choice. The body has three states, so cones
    must cross them to separate the groups.
    """
    kernel, sdfg = canonicalized("s3251_d_single")
    assert residual_loops(sdfg) == [], "s3251 must distribute into parallel maps"
    assert num_maps(sdfg) >= 2
    assert_matches_reference(kernel, sdfg)


def test_s2251_carried_scalar_stays_with_its_reader_and_then_rotates():
    """``a[i] = s*e[i]; s = b[i]+c[i]; b[i] = a[i]+d[i]`` -- ``s`` holds ``b[i-1]+c[i-1]``.

    No order separates ``s``'s reader from its writer, so they stay one group and only ``b`` is peeled.
    With ``b`` no longer written in that group, ``s``'s producer rotates one iteration back and the carry
    disappears.
    """
    kernel, sdfg = canonicalized("s2251_d_single")
    assert residual_loops(sdfg) == [], "s2251 must lose its carried scalar and fully parallelize"
    assert num_maps(sdfg) >= 2
    assert_matches_reference(kernel, sdfg)


def test_s2251_peel_limit_zero_keeps_the_carried_loop():
    kernel = tsvc.collect(name="s2251_d_single")[0]
    sdfg = tsvc.to_sdfg(kernel, "dist_s2251_peel0", simplify=True)
    canonicalize(sdfg, validate=True, peel_limit=0)
    loops = residual_loops(sdfg)
    assert len(loops) == 1 and written_arrays(loops[0]) == ["a"]
    assert_matches_reference(kernel, sdfg)


def test_s222_elementwise_statement_is_peeled_off_the_recurrence():
    """``a[i] += b[i]*c[i]; e[i] = e[i-1]*e[i-1]; a[i] -= b[i]*c[i]``.

    Only ``e`` reads an element other than the one it writes, so only ``e`` stays sequential while the
    ``a`` statements become a map. Treating ``a`` as carried too leaves no free group and refuses.
    """
    kernel, sdfg = canonicalized("s222_d_single")
    loops = residual_loops(sdfg)
    assert len(loops) == 1, f"s222 must keep exactly the e recurrence sequential, got {len(loops)}"
    assert written_arrays(loops[0]) == ["e"], "the surviving loop must be the e recurrence alone"
    assert num_maps(sdfg) >= 1, "the a statements must come out as a map"
    assert_matches_reference(kernel, sdfg)


if __name__ == "__main__":
    pytest.main([__file__])
