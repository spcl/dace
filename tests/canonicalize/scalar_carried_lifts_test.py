# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Scalar-carrier forms of the logical, masked, GF(2) state-scan and closed-form lifts."""

import numpy as np

import dace
from dace.libraries.standard.nodes.state_scan import StateScan, StateScanKind
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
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


if __name__ == "__main__":
    test_a_scalar_logical_carrier_becomes_a_logical_wcr()
    test_a_scalar_guard_is_wired_into_the_masked_lift()
    test_a_scalar_gf2_state_lifts_to_a_state_scan()
    test_a_scalar_multi_bumped_counter_closes()
