# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``VersionUnderDisjointPremises``: a nest that reads one part of an array and writes another (mg's prolongation of a
packed multigrid hierarchy, coarse level ``up + 1`` into fine level ``up``) is versioned on one ``O(1)`` check that
the swept read and write hulls are apart; the parallel arm lifts the whole nest. Overlapping parts take the original
nest."""

import functools

import numpy as np

import dace
from dace import symbolic
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.interstate import loop_to_map
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.parallelization.contracts.versioning import VersionUnderDisjointPremises

T = dace.symbol("T")
L = dace.symbol("L")
NL = dace.symbol("NL")


def prolong(uh: dace.float64[T], offs: dace.int64[L], ns: dace.int64[L]):
    for lu in range(NL - 1):
        up = NL - 2 - lu
        nc = ns[up + 1]
        nf = 2 * nc
        for i in range(nf):
            for j in range(nf):
                for k in range(nf):
                    acc = 0.0
                    for di in range(2):
                        for dj in range(2):
                            for dk in range(2):
                                ci = i // 2 + di * (2 * (i % 2) - 1)
                                cj = j // 2 + dj * (2 * (j % 2) - 1)
                                ck = k // 2 + dk * (2 * (k % 2) - 1)
                                w = 1.0
                                if ci < 0:
                                    ci = 0
                                    w = -w
                                if ci > nc - 1:
                                    ci = nc - 1
                                    w = -w
                                if cj < 0:
                                    cj = 0
                                    w = -w
                                if cj > nc - 1:
                                    cj = nc - 1
                                    w = -w
                                if ck < 0:
                                    ck = 0
                                    w = -w
                                if ck > nc - 1:
                                    ck = nc - 1
                                    w = -w
                                if di == 0:
                                    w = w * 3.0
                                if dj == 0:
                                    w = w * 3.0
                                if dk == 0:
                                    w = w * 3.0
                                acc = acc + w * uh[offs[up + 1] + (ci * nc + cj) * nc + ck]
                    uh[offs[up] + (i * nf + j) * nf + k] = uh[offs[up] + (i * nf + j) * nf + k] + acc / 64.0


def reference(uh: np.ndarray, offs: np.ndarray, ns: np.ndarray, levels: int) -> np.ndarray:
    uh = uh.copy()
    for up in range(levels - 2, -1, -1):
        nc, nf = ns[up + 1], 2 * ns[up + 1]
        for i in range(nf):
            for j in range(nf):
                for k in range(nf):
                    acc = 0.0
                    for di in range(2):
                        for dj in range(2):
                            for dk in range(2):
                                c = [x // 2 + d * (2 * (x % 2) - 1) for x, d in ((i, di), (j, dj), (k, dk))]
                                w = 1.0
                                for axis in range(3):
                                    if c[axis] < 0:
                                        c[axis], w = 0, -w
                                    if c[axis] > nc - 1:
                                        c[axis], w = nc - 1, -w
                                w *= 3.0 ** sum(d == 0 for d in (di, dj, dk))
                                acc += w * uh[offs[up + 1] + (c[0] * nc + c[1]) * nc + c[2]]
                    uh[offs[up] + (i * nf + j) * nf + k] += acc / 64.0
    return uh


@functools.lru_cache(typed=True)
def guarded_prolong(target: str = "cpu") -> dace.SDFG:
    # Canonicalized once per target for all tests: the nest takes most of a minute
    sdfg = dace.program(prolong).to_sdfg(simplify=True)
    canonicalize(sdfg, target=target)
    return sdfg


def specialized_arms(sdfg: dace.SDFG) -> tuple[ControlFlowRegion, ControlFlowRegion]:
    (guard,) = [
        b
        for b, unused in sdfg.all_nodes_recursive()
        if isinstance(b, ConditionalBlock) and b.label.endswith("_specialize")
    ]
    parallel, fallback = (branch for unused, branch in guard.branches)
    return parallel, fallback


def condition_of(arm: ControlFlowRegion) -> str:
    return next(condition.as_string for condition, branch in arm.parent_graph.branches if branch is arm)


def run(sdfg: dace.SDFG, offs: np.ndarray) -> None:
    ns = np.array([8, 4, 2], dtype=np.int64)
    uh = np.random.default_rng(0).random(700)
    want = reference(uh, offs, ns, 3)
    sdfg(uh=uh, offs=offs, ns=ns, T=700, L=3, NL=3)
    assert np.allclose(uh, want)


# Reproducer: O(1) separation guard, coarse-to-fine prolongation of one packed array maps whole (mg_vcycle prolong)
def test_a_prolongation_of_a_packed_hierarchy_maps_behind_one_separation_check():
    sdfg = guarded_prolong()
    parallel, fallback = specialized_arms(sdfg)
    assert not [r for r in parallel.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion)]
    assert [r for r in fallback.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion)]
    # Reproducer: the check compared the stores with the whole array (up to ``T - 1``), so it never held
    assert "T" not in symbolic.free_symbol_names([symbolic.pystr_to_symbolic(condition_of(parallel))])
    # Levels laid out as the program packs them: 512 + 64 + 8 elements, apart
    run(sdfg, np.array([0, 512, 576], dtype=np.int64))


# Reproducer: overlapping levels fail the separation check and run the original nest (mg_vcycle prolong, negative)
def test_overlapping_levels_take_the_original_nest():
    sdfg = guarded_prolong()
    # Level 1 starts inside level 0: the fine writes reach the coarse reads
    run(sdfg, np.array([0, 100, 400], dtype=np.int64))


# Reproducer: mg_vcycle GPU canon 23.8 ms vs 1.04 ms auto_optimize, the prolongation ran as host loops launching
# one kernel per fine element; the GPU form maps the whole nest behind the same check
def test_the_gpu_form_maps_the_prolongation_whole():
    sdfg = guarded_prolong("gpu")
    parallel, fallback = specialized_arms(sdfg)
    assert not [r for r in parallel.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion)]
    assert [r for r in fallback.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion)]
    # The separation guard must bound the coarse read hull by the coarse offset ``offs[NL - lu - 1]`` rather than
    # collapsing to the whole array ``[0, T - 1]`` (which makes the guard always false and forces the fallback loop).
    (guard,) = [
        b
        for b, unused in sdfg.all_nodes_recursive()
        if isinstance(b, ConditionalBlock) and b.label.endswith("_specialize")
    ]
    cond_str = guard.branches[0][0].as_string
    assert "offs[((NL - lu) - 1)]" in cond_str or "offs[NL - lu - 1]" in cond_str, (
        f"Separation guard collapsed coarse read hull: {cond_str}"
    )
    assert "(T - 1)" not in cond_str, f"Separation guard collapsed coarse read hull to [0, T-1]: {cond_str}"


# Reproducer: integration-1207, cloudsc: clamp_bindings subtracted a flag's relation (symbol - StrictGreaterThan)
def test_a_branch_on_a_flag_is_no_clamp():
    sdfg = dace.SDFG("flag_branch")
    sdfg.add_symbol("a", dace.int64)
    sdfg.add_symbol("b", dace.int64)
    start = sdfg.add_state("start", is_start_block=True)
    branch = ConditionalBlock("on_flag")
    body = ControlFlowRegion("set_flag")
    first = body.add_state("first", is_start_block=True)
    body.add_edge(first, body.add_state("second"), dace.InterstateEdge(assignments={"s": "1"}))
    branch.add_branch(dace.properties.CodeBlock("s < 1"), body)
    sdfg.add_node(branch)
    sdfg.add_edge(start, branch, dace.InterstateEdge(assignments={"s": "a > b"}))
    sdfg.add_edge(branch, sdfg.add_state("end"), dace.InterstateEdge())
    assert loop_to_map.clamp_bindings(sdfg) == {}


def scan_rows(A: dace.float64[T, 16], out: dace.float64[T, 16]):
    for i in dace.map[0:T]:
        tmp = np.empty((16,), dtype=np.float64)
        for j in dace.map[0:16]:
            tmp[j] = A[i, j] * 2.0
        for j in range(1, 16):
            tmp[j] = tmp[j] * tmp[j - 1] + 1.0
        for j in dace.map[0:16]:
            out[i, j] = tmp[15 - j]


# Reproducer: integration-1207, force_map_scoped_registers + thomas: the footprint guard privatized a nested loop's
# scratch transient against the top-level SDFG (KeyError: 'tmp')
def test_a_guarded_scan_inside_a_map_keeps_its_scratch_row():
    sdfg = dace.program(scan_rows).to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    A = np.random.default_rng(0).random((8, 16))
    out = np.zeros_like(A)
    sdfg(A=A, out=out, T=8)
    tmp = 2.0 * A
    for j in range(1, 16):
        tmp[:, j] = tmp[:, j] * tmp[:, j - 1] + 1.0
    assert np.allclose(out, tmp[:, ::-1])


def fixed_read(a: dace.float64[T], b: dace.float64[T]):
    for i in range(T):
        a[i] = a[0] + b[i]


# Reproducer: integration-1207, loop_peeling knob + TSVC s118 + sgs lower sweep: the footprint guard versioned nests
# on a check only an empty loop passes (``T - 1 < 0``)
def test_a_check_only_an_empty_loop_passes_versions_nothing():
    sdfg = dace.program(fixed_read).to_sdfg(simplify=True)
    assert VersionUnderDisjointPremises().apply_pass(sdfg, {}) is None


if __name__ == "__main__":
    test_a_prolongation_of_a_packed_hierarchy_maps_behind_one_separation_check()
    test_overlapping_levels_take_the_original_nest()
    test_the_gpu_form_maps_the_prolongation_whole()
    test_a_branch_on_a_flag_is_no_clamp()
    test_a_guarded_scan_inside_a_map_keeps_its_scratch_row()
    test_a_check_only_an_empty_loop_passes_versions_nothing()
