# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Scalar-carrier forms of the logical, masked, GF(2) state-scan and closed-form lifts."""

import numpy as np
import pytest

import dace
from dace import SDFG, SDFGState, dtypes, nodes
from dace.libraries.standard.nodes.state_scan import StateScan, StateScanKind
from dace.properties import CodeBlock
from dace.sdfg.sdfg import InterstateEdge
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.passes.canonicalize import induction_variable_substitution
from dace.transformation.passes.canonicalize.idiom_recognition.carried import lift_masked
from dace.transformation.passes.canonicalize.pipeline import canonicalize

N = dace.symbol("N", dace.int64)
NC = dace.symbol("NC", dace.int64)


@dace.program
def scalar_logical_or(c: dace.bool_[NC], out: dace.bool_[1]):
    flag = np.zeros(1, dtype=np.bool_)
    flag[0] = False
    for i in range(NC):
        flag[0] = flag[0] or c[i]
    out[0] = flag[0]


def test_a_scalar_logical_carrier_becomes_a_logical_wcr():
    sdfg = scalar_logical_or.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu", validate=True)
    assert not any(isinstance(region, LoopRegion) for region in sdfg.all_control_flow_regions(recursive=True))
    assert any(getattr(edge.data, "wcr", None) == "lambda a, b: a or b" for edge, _ in sdfg.all_edges_recursive())
    c = np.zeros(17, dtype=np.bool_)
    c[[3, 11]] = True
    out = np.zeros(1, dtype=np.bool_)
    sdfg(c=c, out=out, NC=len(c))
    assert out[0] == c.any()


def scalar_guard_masked_sdfg() -> dace.SDFG:
    sdfg = dace.SDFG("scalar_guard_masked")
    sdfg.add_array("a", [4], dace.float64)
    sdfg.add_scalar("acc", dace.float64, transient=True)
    sdfg.add_scalar("g", dace.float64, transient=True)
    entry = sdfg.add_state("entry", is_start_block=True)
    load_g = entry.add_tasklet("load_g", {"x": None}, {"o": None}, "o = x")
    entry.add_edge(entry.add_read("a"), None, load_g, "x", dace.Memlet("a[0]"))
    entry.add_edge(load_g, "o", entry.add_write("g"), None, dace.Memlet(data="g", subset="0"))
    seed = entry.add_tasklet("seed", {}, {"o": None}, "o = 0.0")
    entry.add_edge(seed, "o", entry.add_write("acc"), None, dace.Memlet(data="acc", subset="0"))
    loop = LoopRegion("lp", "p < 4", "p", "p = 0", "p = p + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(entry, loop, dace.InterstateEdge())
    guard = ConditionalBlock("guard")
    loop.add_node(guard, is_start_block=True)
    branch = ControlFlowRegion("then", sdfg=sdfg)
    update_state = branch.add_state("update", is_start_block=True)
    update = update_state.add_tasklet("add", {"__acc": None, "__x": None}, {"__out": None}, "__out = __acc + __x")
    update_state.add_edge(update_state.add_read("acc"), None, update, "__acc", dace.Memlet(data="acc", subset="0"))
    update_state.add_edge(update_state.add_read("a"), None, update, "__x", dace.Memlet("a[p]"))
    update_state.add_edge(update, "__out", update_state.add_write("acc"), None, dace.Memlet(data="acc", subset="0"))
    guard.add_branch(CodeBlock("g > 0.0"), branch)
    post = sdfg.add_state("post")
    sdfg.add_edge(loop, post, dace.InterstateEdge())
    store = post.add_tasklet("store", {"x": None}, {"o": None}, "o = x")
    post.add_edge(post.add_read("acc"), None, store, "x", dace.Memlet(data="acc", subset="0"))
    post.add_edge(store, "o", post.add_write("a"), None, dace.Memlet("a[1]"))
    return sdfg


def test_a_scalar_guard_is_wired_into_the_masked_lift():
    sdfg = scalar_guard_masked_sdfg()
    assert lift_masked(sdfg, {}) == 1
    sdfg.validate()
    assert not any(isinstance(region, ConditionalBlock) for region in sdfg.all_control_flow_regions(recursive=True))
    a = np.array([1.0, 2.0, 3.0, 4.0])
    sdfg(a=a)
    assert np.isclose(a[1], 10.0)


@dace.program
def scalar_gf2_state(data: dace.uint8[N], out: dace.int64[1]):
    c = 0x5A
    for i in range(N):
        if (c & 1) ^ (data[i] & 1):
            c = (c >> 1) ^ 0x8408
        else:
            c = c >> 1
    out[0] = c


@pytest.mark.usefixtures("scan_on_every_team")
def test_a_scalar_gf2_state_lifts_to_a_state_scan():
    sdfg = scalar_gf2_state.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu", validate=True)
    scans = [node for node, _ in sdfg.all_nodes_recursive() if isinstance(node, StateScan)]
    assert [(scan.kind, scan.state, scan.bits) for scan in scans] == [(StateScanKind.GF2_AFFINE, "c", 64)]
    assert not any(isinstance(region, LoopRegion) for region in sdfg.all_control_flow_regions(recursive=True))
    data = np.random.default_rng(1).integers(0, 256, 20).astype(np.uint8)
    out = np.zeros(1, dtype=np.int64)
    sdfg(data=data, out=out, N=len(data))
    c = 0x5A
    for byte in data:
        c = ((c >> 1) ^ 0x8408) if ((c & 1) ^ (int(byte) & 1)) else (c >> 1)
    assert out[0] == c


@dace.program
def gf2_state_past_the_first_two(data: dace.uint8[N], out: dace.int64[1]):
    c = 0x5A
    for i in range(2, N):
        if (c & 1) ^ (data[i] & 1):
            c = (c >> 1) ^ 0x8408
        else:
            c = c >> 1
    out[0] = c


# Reproducer (never remove): a lifted state scan sized its states end - begin + 1, negative for crossed loop bounds
# (lift_state_scan, B12 review)
@pytest.mark.usefixtures("scan_on_every_team")
def test_a_state_scan_over_crossed_bounds_keeps_the_seed():
    sdfg = gf2_state_past_the_first_two.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu", validate=True)
    assert any(isinstance(node, StateScan) for node, _ in sdfg.all_nodes_recursive())
    out = np.zeros(1, dtype=np.int64)
    sdfg(data=np.zeros(0, dtype=np.uint8), out=out, N=0)
    assert out[0] == 0x5A


# Reproducer: the scan's run seeded a scalar state with a tasklet that had no output, so no edge ordered or kept it.
def test_a_scalar_state_scan_seeds_its_state_through_an_edge():
    sdfg = scalar_gf2_state.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu", validate=True)
    scan = next(node for node, _ in sdfg.all_nodes_recursive() if isinstance(node, StateScan))
    scan.implementation = "pure"
    sdfg.expand_library_nodes()
    sdfg.validate()
    sunk = [
        node for node, _ in sdfg.all_nodes_recursive() if isinstance(node, nodes.Tasklet) and not node.out_connectors
    ]
    assert not sunk, [node.label for node in sunk]
    data = np.random.default_rng(2).integers(0, 256, 20).astype(np.uint8)
    out = np.zeros(1, dtype=np.int64)
    sdfg(data=data, out=out, N=len(data))
    c = 0x5A
    for byte in data:
        c = ((c >> 1) ^ 0x8408) if ((c & 1) ^ (int(byte) & 1)) else (c >> 1)
    assert out[0] == c


@dace.program
def scalar_gf2_nonlinear_state(data: dace.uint8[N], out: dace.int64[1], polynomial: dace.int64):
    c = 0x5A
    for i in range(N):
        if (c & 1) ^ (data[i] & 1):
            c = (c >> 1) ^ polynomial
        else:
            c = c >> 1
        c = c ^ ((c * c * c * c) if polynomial == 3 else 0)
    out[0] = c


def test_a_symbolic_parameter_does_not_bypass_the_affine_proof():
    sdfg = scalar_gf2_nonlinear_state.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu", validate=True)
    assert not any(
        isinstance(node, StateScan) and node.kind is StateScanKind.GF2_AFFINE for node, _ in sdfg.all_nodes_recursive()
    )
    data = np.array([0x12], dtype=np.uint8)
    out = np.zeros(1, dtype=np.int64)
    sdfg(data=data, out=out, N=len(data), polynomial=3)
    c = 0x5A
    for byte in data:
        if (c & 1) ^ (int(byte) & 1):
            c = (c >> 1) ^ 3
        else:
            c = c >> 1
        c = c ^ (c * c * c * c)
    assert out[0] == c


def test_a_late_ssa_intermediate_use_is_not_collapsed():
    sdfg = SDFG("late_ssa_use")
    for name in ("N", "i", "k", "k0", "t"):
        sdfg.add_symbol(name, dtypes.int64)
    loop = LoopRegion("lp", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop)
    blocks = [SDFGState(label, sdfg=sdfg) for label in ("A", "B", "C", "D")]
    for position, block in enumerate(blocks):
        loop.add_node(block, is_start_block=position == 0)
    loop.add_edge(blocks[0], blocks[1], InterstateEdge(assignments={"k0": "k + 1"}))
    loop.add_edge(blocks[1], blocks[2], InterstateEdge(assignments={"k": "k0 + 2 * i"}))
    loop.add_edge(blocks[2], blocks[3], InterstateEdge(assignments={"t": "k0"}))
    assert not induction_variable_substitution.merge_ssa_increments(loop, sdfg, set())
    assert loop.out_edges(blocks[1])[0].data.assignments == {"k": "k0 + 2 * i"}


@dace.program
def scalar_multi_bump(a: dace.float64[N], out: dace.int64[1]):
    k = 0
    for i in range(N):
        k = k + 1
        a[i] = a[i] + k
        k = k + 2 * i
        a[i] = a[i] + k
    out[0] = k


def test_a_scalar_multi_bumped_counter_closes():
    sdfg = scalar_multi_bump.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu", validate=True)
    assert not any(isinstance(region, LoopRegion) for region in sdfg.all_control_flow_regions(recursive=True))
    n = 6
    a = np.arange(1.0, n + 1)
    out = np.zeros(1, dtype=np.int64)
    sdfg(a=a, out=out, N=n)
    want = np.arange(1.0, n + 1)
    k = 0
    for i in range(n):
        k += 1
        want[i] += k
        k += 2 * i
        want[i] += k
    assert np.allclose(a, want)
    assert out[0] == k


def ssa_increment_loop(tag: str, early_use: bool) -> tuple[SDFG, LoopRegion]:
    """A loop whose intermediate ``k0`` is read before its assignment (``early_use``) or after the loop."""
    sdfg = SDFG(f"ssa_intermediate_{tag}")
    for name in ("N", "k", "k0"):
        sdfg.add_symbol(name, dtypes.int64)
    sdfg.add_array("out", [16], dtypes.int64)
    sdfg.add_array("kout", [1], dtypes.int64)
    entry = sdfg.add_state("entry", is_start_block=True)
    loop = LoopRegion("lp", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(entry, loop, InterstateEdge(assignments={"k": "0", "k0": "100"}))
    a = loop.add_state("A", is_start_block=True)
    use = a.add_tasklet("use", {}, {"o"}, "o = k0")
    a.add_edge(use, "o", a.add_write("out"), None, dace.Memlet("out[i]"))
    b = loop.add_state("B")
    c = loop.add_state("C")
    loop.add_edge(a, b, InterstateEdge(assignments={"k0": "k + 1"}))
    loop.add_edge(b, c, InterstateEdge(assignments={"k": "k0 + 2 * i"}))
    post = sdfg.add_state("post")
    sdfg.add_edge(loop, post, InterstateEdge())
    fin = post.add_tasklet("fin", {}, {"o"}, "o = k" if early_use else "o = k0")
    post.add_edge(fin, "o", post.add_write("kout"), None, dace.Memlet("kout[0]"))
    sdfg.validate()
    return sdfg, loop


def check_ssa_intermediate_kept(early_use: bool) -> None:
    ref, _ = ssa_increment_loop("ref", early_use)
    sdfg, loop = ssa_increment_loop("ivs", early_use)
    assert not induction_variable_substitution.merge_ssa_increments(loop, sdfg, set(sdfg.free_symbols))
    results = []
    for graph in (ref, sdfg):
        out, kout = np.zeros(16, dtype=np.int64), np.zeros(1, dtype=np.int64)
        graph(out=out, kout=kout, N=6)
        results.append((out, kout))
    assert np.array_equal(results[0][0], results[1][0])
    assert np.array_equal(results[0][1], results[1][1])


# Reproducer: merge_ssa_increments rewrote an intermediate read before its assignment (previous iteration's value).
def test_an_ssa_intermediate_read_before_its_assignment_is_not_collapsed():
    check_ssa_intermediate_kept(early_use=True)


# Reproducer: merge_ssa_increments rewrote an intermediate read after the loop (its last value).
def test_an_ssa_intermediate_read_after_the_loop_is_not_collapsed():
    check_ssa_intermediate_kept(early_use=False)


if __name__ == "__main__":
    test_a_scalar_logical_carrier_becomes_a_logical_wcr()
    test_a_scalar_guard_is_wired_into_the_masked_lift()
    test_a_scalar_gf2_state_lifts_to_a_state_scan()
    test_a_scalar_state_scan_seeds_its_state_through_an_edge()
    test_a_symbolic_parameter_does_not_bypass_the_affine_proof()
    test_a_late_ssa_intermediate_use_is_not_collapsed()
    test_a_scalar_multi_bumped_counter_closes()
    test_an_ssa_intermediate_read_before_its_assignment_is_not_collapsed()
    test_an_ssa_intermediate_read_after_the_loop_is_not_collapsed()


@dace.program
def running_sum_a_condition_reads(a: dace.float64[8], b: dace.float64[8], out: dace.float64[1]):
    acc = 0.0
    for i in range(8):
        acc = acc + a[i]
        b[i] = acc
    if acc > 5:
        out[0] = 1.0


def test_a_scan_writes_back_the_total_a_later_condition_reads():
    sdfg = running_sum_a_condition_reads.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu", validate=True)
    a, b, out = np.arange(8.0), np.zeros(8), np.zeros(1)
    sdfg(a=a, b=b, out=out)
    assert np.array_equal(b, np.cumsum(a))
    assert out[0] == 1
