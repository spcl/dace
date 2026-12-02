# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests the PromoteConstantTransients pass."""

import numpy as np
import pytest

import dace
from dace.sdfg import nodes as nd
from dace.transformation.passes.promote_constant_transients import PromoteConstantTransients


def _run(sdfg: dace.SDFG):
    return PromoteConstantTransients().apply_pass(sdfg, {})


def _tasklets(state):
    return [n for n in state.nodes() if isinstance(n, nd.Tasklet)]


def _map_entries(state):
    return [n for n in state.nodes() if isinstance(n, nd.MapEntry)]


def test_scalar_constant_single_write():
    """A scalar written once by ``a = 0`` then read becomes a SDFG constant."""
    sdfg = dace.SDFG("scalar_const")
    sdfg.add_scalar("a", dace.int32, transient=True)
    sdfg.add_array("B", [1], dace.int32)

    s1 = sdfg.add_state("init")
    init_t = s1.add_tasklet("init", {}, {"out"}, "out = 0")
    a_write = s1.add_write("a")
    s1.add_edge(init_t, "out", a_write, None, dace.Memlet("a[0]"))

    s2 = sdfg.add_state("use")
    a_read = s2.add_read("a")
    use_t = s2.add_tasklet("use", {"inp"}, {"out"}, "out = inp + 1")
    b_write = s2.add_write("B")
    s2.add_edge(a_read, None, use_t, "inp", dace.Memlet("a[0]"))
    s2.add_edge(use_t, "out", b_write, None, dace.Memlet("B[0]"))

    sdfg.add_edge(s1, s2, dace.InterstateEdge())

    res = _run(sdfg)

    kinds = (res or {}).get(sdfg.cfg_id, {})
    assert "a" in kinds
    assert "a" in sdfg.constants
    assert int(sdfg.constants["a"]) == 0
    assert _tasklets(s1) == []
    assert [n for n in s1.data_nodes() if n.data == "a"] == []
    assert any(n.data == "a" for n in s2.data_nodes())


def test_array_full_constant_write():
    """An array fully written by a constant map then read becomes a SDFG constant."""
    sdfg = dace.SDFG("array_full")
    sdfg.add_array("A", [10], dace.float64, transient=True)
    sdfg.add_array("B", [10], dace.float64)

    s1 = sdfg.add_state("init")
    s1.add_mapped_tasklet("init", dict(i="0:10"), {}, "out = 3.0", dict(out=dace.Memlet("A[i]")), external_edges=True)

    s2 = sdfg.add_state("use")
    s2.add_mapped_tasklet(
        "use",
        dict(i="0:10"),
        dict(inp=dace.Memlet("A[i]")),
        "out = inp * 2.0",
        dict(out=dace.Memlet("B[i]")),
        external_edges=True,
    )

    sdfg.add_edge(s1, s2, dace.InterstateEdge())

    res = _run(sdfg)

    kinds = (res or {}).get(sdfg.cfg_id, {})
    assert "A" in kinds
    assert "A" in sdfg.constants
    assert np.array_equal(sdfg.constants["A"], np.full(10, 3.0))
    assert _tasklets(s1) == []
    assert [n for n in s1.data_nodes() if n.data == "A"] == []


def test_device_storage_array_is_not_promoted_to_a_host_constant():
    """A constant lives at host file scope, which a GPU kernel cannot read, so a GPU_Global fill keeps its writes."""
    sdfg = dace.SDFG("array_full_gpu_global")
    sdfg.add_array("A", [10], dace.float64, transient=True, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("B", [10], dace.float64, storage=dace.StorageType.GPU_Global)

    s1 = sdfg.add_state("init")
    s1.add_mapped_tasklet("init", dict(i="0:10"), {}, "out = 3.0", dict(out=dace.Memlet("A[i]")), external_edges=True)

    s2 = sdfg.add_state("use")
    s2.add_mapped_tasklet(
        "use",
        dict(i="0:10"),
        dict(inp=dace.Memlet("A[i]")),
        "out = inp * 2.0",
        dict(out=dace.Memlet("B[i]")),
        external_edges=True,
    )

    sdfg.add_edge(s1, s2, dace.InterstateEdge())

    res = _run(sdfg)

    assert "A" not in (res or {}).get(sdfg.cfg_id, {})
    assert "A" not in sdfg.constants
    assert len(_tasklets(s1)) == 1
    assert [n.data for n in s1.data_nodes()] == ["A"]


def test_array_partial_constant_write():
    """A partially written array (indices 1..8) is zero-filled elsewhere."""
    sdfg = dace.SDFG("array_partial")
    sdfg.add_array("A", [10], dace.float64, transient=True)
    sdfg.add_array("B", [10], dace.float64)

    s1 = sdfg.add_state("init")
    s1.add_mapped_tasklet("init", dict(i="1:9"), {}, "out = 5.0", dict(out=dace.Memlet("A[i]")), external_edges=True)

    s2 = sdfg.add_state("use")
    s2.add_mapped_tasklet(
        "use",
        dict(i="0:10"),
        dict(inp=dace.Memlet("A[i]")),
        "out = inp",
        dict(out=dace.Memlet("B[i]")),
        external_edges=True,
    )

    sdfg.add_edge(s1, s2, dace.InterstateEdge())

    res = _run(sdfg)

    kinds = (res or {}).get(sdfg.cfg_id, {})
    assert "A" in kinds
    assert "A" in sdfg.constants
    expected = np.zeros(10, dtype=np.float64)
    expected[1:9] = 5.0
    assert np.array_equal(sdfg.constants["A"], expected)
    assert expected[0] == 0.0 and expected[9] == 0.0


def test_scalar_runtime_single_write_not_promoted():
    """A scalar written from runtime data is not a literal, so it keeps its write."""
    sdfg = dace.SDFG("scalar_runtime")
    sdfg.add_array("src", [1], dace.int32)
    sdfg.add_scalar("a", dace.int32, transient=True)
    sdfg.add_array("B", [1], dace.int32)

    s = sdfg.add_state("main")
    src_read = s.add_read("src")
    init_t = s.add_tasklet("init", {"inp"}, {"out"}, "out = inp")
    a_node = s.add_access("a")
    s.add_edge(src_read, None, init_t, "inp", dace.Memlet("src[0]"))
    s.add_edge(init_t, "out", a_node, None, dace.Memlet("a[0]"))
    use_t = s.add_tasklet("use", {"inp"}, {"out"}, "out = inp + 1")
    b_write = s.add_write("B")
    s.add_edge(a_node, None, use_t, "inp", dace.Memlet("a[0]"))
    s.add_edge(use_t, "out", b_write, None, dace.Memlet("B[0]"))

    res = _run(sdfg)

    kinds = (res or {}).get(sdfg.cfg_id, {})
    assert "a" not in kinds
    assert "a" not in sdfg.constants
    assert len(_tasklets(s)) == 2
    assert any(n.data == "a" for n in s.data_nodes())


def test_opaque_transient_written_a_literal_is_not_promoted():
    """An opaque type (e.g. ``MPI_Request``) has no numpy value, so its literal write stays a write."""
    sdfg = dace.SDFG("opaque_literal")
    sdfg.add_array("req", [1], dace.opaque("MPI_Request"), transient=True)
    s = sdfg.add_state("main")
    init_t = s.add_tasklet("init", {}, {"out"}, "out = 0")
    s.add_edge(init_t, "out", s.add_access("req"), None, dace.Memlet("req[0]"))

    _run(sdfg)

    assert "req" not in sdfg.constants
    assert len(_tasklets(s)) == 1


def test_array_double_write_not_marked():
    """An array written in two states is not marked."""
    sdfg = dace.SDFG("array_double")
    sdfg.add_array("A", [10], dace.float64, transient=True)
    sdfg.add_array("B", [10], dace.float64)

    s1 = sdfg.add_state("init1")
    s1.add_mapped_tasklet("w1", dict(i="0:10"), {}, "out = 1.0", dict(out=dace.Memlet("A[i]")), external_edges=True)

    s2 = sdfg.add_state("init2")
    s2.add_mapped_tasklet("w2", dict(i="0:10"), {}, "out = 2.0", dict(out=dace.Memlet("A[i]")), external_edges=True)

    s3 = sdfg.add_state("use")
    s3.add_mapped_tasklet(
        "use",
        dict(i="0:10"),
        dict(inp=dace.Memlet("A[i]")),
        "out = inp",
        dict(out=dace.Memlet("B[i]")),
        external_edges=True,
    )

    sdfg.add_edge(s1, s2, dace.InterstateEdge())
    sdfg.add_edge(s2, s3, dace.InterstateEdge())

    res = _run(sdfg)

    kinds = (res or {}).get(sdfg.cfg_id, {})
    assert "A" not in kinds
    assert "A" not in sdfg.constants
    assert _tasklets(s1) != []
    assert _tasklets(s2) != []
    assert _map_entries(s1) != []


def test_interstate_edge_read_not_marked():
    """A scalar read on an interstate edge is a live use and must not be promoted, even if written once."""
    sdfg = dace.SDFG("iedge_read")
    sdfg.add_scalar("a", dace.int32, transient=True)
    sdfg.add_array("B", [1], dace.int32)

    s1 = sdfg.add_state("init")
    init_t = s1.add_tasklet("init", {}, {"out"}, "out = 5")
    a_write = s1.add_write("a")
    s1.add_edge(init_t, "out", a_write, None, dace.Memlet("a[0]"))

    s2 = sdfg.add_state("mid")
    # Otherwise identical to the plain scalar-constant case -- the iedge read is the sole disqualifier.
    s3 = sdfg.add_state("use")
    a_read = s3.add_read("a")
    use_t = s3.add_tasklet("use", {"inp"}, {"out"}, "out = inp + 1")
    b_write = s3.add_write("B")
    s3.add_edge(a_read, None, use_t, "inp", dace.Memlet("a[0]"))
    s3.add_edge(use_t, "out", b_write, None, dace.Memlet("B[0]"))

    # The scalar 'a' is read in the interstate-edge assignment RHS -> a live use with no access node.
    sdfg.add_edge(s1, s2, dace.InterstateEdge(assignments={"k": "a"}))
    sdfg.add_edge(s2, s3, dace.InterstateEdge(condition="k < 10"))

    res = _run(sdfg)

    kinds = (res or {}).get(sdfg.cfg_id, {})
    assert "a" not in kinds
    assert "a" not in sdfg.constants
    assert len(_tasklets(s1)) == 1
    assert any(n.data == "a" for n in s1.data_nodes())


def test_same_state_separable_marked():
    """Init and read in the SAME state are fine when the read comes from the write node (init precedes read)."""
    sdfg = dace.SDFG("same_state_sep")
    sdfg.add_scalar("a", dace.int32, transient=True)
    sdfg.add_array("B", [1], dace.int32)

    s = sdfg.add_state("main")
    init_t = s.add_tasklet("init", {}, {"out"}, "out = 4")
    a_node = s.add_access("a")
    s.add_edge(init_t, "out", a_node, None, dace.Memlet("a[0]"))
    use_t = s.add_tasklet("use", {"inp"}, {"out"}, "out = inp + 1")
    b_write = s.add_write("B")
    s.add_edge(a_node, None, use_t, "inp", dace.Memlet("a[0]"))
    s.add_edge(use_t, "out", b_write, None, dace.Memlet("B[0]"))

    res = _run(sdfg)

    kinds = (res or {}).get(sdfg.cfg_id, {})
    assert "a" in kinds
    assert "a" in sdfg.constants
    assert int(sdfg.constants["a"]) == 4
    assert init_t not in s.nodes()
    assert a_node in s.nodes()
    assert use_t in s.nodes()


def test_same_state_unordered_write_is_promoted():
    """A read not ordered after the only write reads either garbage or the literal, so the literal is valid."""
    sdfg = dace.SDFG("same_state_nonsep")
    sdfg.add_scalar("a", dace.int32, transient=True)
    sdfg.add_array("B", [1], dace.int32)

    s = sdfg.add_state("main")
    # A read access node disconnected from the write -> the scheduler could read before the write.
    a_read = s.add_read("a")
    use_t = s.add_tasklet("use", {"inp"}, {"out"}, "out = inp + 1")
    b_write = s.add_write("B")
    s.add_edge(a_read, None, use_t, "inp", dace.Memlet("a[0]"))
    s.add_edge(use_t, "out", b_write, None, dace.Memlet("B[0]"))
    # The single write, in its own disconnected subgraph.
    init_t = s.add_tasklet("init", {}, {"out"}, "out = 4")
    a_write = s.add_access("a")
    s.add_edge(init_t, "out", a_write, None, dace.Memlet("a[0]"))

    res = _run(sdfg)

    kinds = (res or {}).get(sdfg.cfg_id, {})
    assert "a" in kinds
    assert int(sdfg.constants["a"]) == 4
    assert init_t not in s.nodes()
    assert a_write not in s.nodes()
    assert a_read in s.nodes()


def test_nested_sdfg_no_crash_and_marks():
    """A transient inside a NestedSDFG is handled per-SDFG without cfg_id indexing hazards (no KeyError)."""
    nsdfg = dace.SDFG("inner_nested_sdfg_no_crash_and_marks")
    nsdfg.add_array("a_in", [10], dace.float64)
    nsdfg.add_array("a_out", [10], dace.float64)
    nsdfg.add_array("t", [10], dace.float64, transient=True)

    ns1 = nsdfg.add_state("ns1")
    ns1.add_mapped_tasklet("init", dict(i="0:10"), {}, "out = 2.0", dict(out=dace.Memlet("t[i]")), external_edges=True)
    ns2 = nsdfg.add_state("ns2")
    ns2.add_mapped_tasklet(
        "use",
        dict(i="0:10"),
        dict(x=dace.Memlet("t[i]"), y=dace.Memlet("a_in[i]")),
        "out = x + y",
        dict(out=dace.Memlet("a_out[i]")),
        external_edges=True,
    )
    nsdfg.add_edge(ns1, ns2, dace.InterstateEdge())

    sdfg = dace.SDFG("outer_nested_sdfg_no_crash_and_marks")
    sdfg.add_array("A", [10], dace.float64)
    sdfg.add_array("B", [10], dace.float64)
    state = sdfg.add_state("main")
    nsdfg_node = state.add_nested_sdfg(nsdfg, {"a_in"}, {"a_out"})
    a_read = state.add_read("A")
    b_write = state.add_write("B")
    state.add_edge(a_read, None, nsdfg_node, "a_in", dace.Memlet("A[0:10]"))
    state.add_edge(nsdfg_node, "a_out", b_write, None, dace.Memlet("B[0:10]"))

    # Must not raise (this shape previously KeyErrored in ScalarWriteShadowScopes).
    res = _run(sdfg)

    # The transient lives in the nested SDFG, so its classification is keyed by ``nsdfg.cfg_id``.
    kinds = (res or {}).get(nsdfg.cfg_id, {})
    assert "t" in kinds
    assert "t" in nsdfg.constants
    assert np.array_equal(nsdfg.constants["t"], np.full(10, 2.0))
    assert _tasklets(ns1) == []


def _read_array_in_state(state, name, length):
    """Adds a full read of ``name`` (via a copy map into a fresh output) in ``state``."""
    state.add_mapped_tasklet(
        "read_" + name,
        dict(i=f"0:{length}"),
        dict(inp=dace.Memlet(f"{name}[i]")),
        "out = inp",
        dict(out=dace.Memlet("OUT[i]")),
        external_edges=True,
    )


def test_multiwrite_elementwise_one_state_marked():
    """arr[0..3]=0,1,2,3 by four constant tasklets into one access node, then read -> constexpr [0,1,2,3]."""
    sdfg = dace.SDFG("mw_one_state")
    sdfg.add_array("arr", [4], dace.int32, transient=True)
    sdfg.add_array("OUT", [4], dace.int32)

    s1 = sdfg.add_state("init")
    arr_node = s1.add_access("arr")
    for k in range(4):
        t = s1.add_tasklet(f"init{k}", {}, {"out"}, f"out = {k}")
        s1.add_edge(t, "out", arr_node, None, dace.Memlet(f"arr[{k}]"))

    s2 = sdfg.add_state("use")
    _read_array_in_state(s2, "arr", 4)
    sdfg.add_edge(s1, s2, dace.InterstateEdge())

    res = _run(sdfg)

    kinds = (res or {}).get(sdfg.cfg_id, {})
    assert "arr" in kinds
    assert np.array_equal(sdfg.constants["arr"], np.array([0, 1, 2, 3], dtype=np.int32))
    assert _tasklets(s1) == []
    assert [n for n in s1.data_nodes() if n.data == "arr"] == []


def test_multiwrite_elementwise_spread_states_marked():
    """The four element writes spread across four consecutive states, then read -> marked."""
    sdfg = dace.SDFG("mw_spread")
    sdfg.add_array("arr", [4], dace.int32, transient=True)
    sdfg.add_array("OUT", [4], dace.int32)

    prev = None
    init_states = []
    for k in range(4):
        sk = sdfg.add_state(f"init{k}")
        node = sk.add_access("arr")
        t = sk.add_tasklet(f"init{k}", {}, {"out"}, f"out = {k}")
        sk.add_edge(t, "out", node, None, dace.Memlet(f"arr[{k}]"))
        init_states.append(sk)
        if prev is not None:
            sdfg.add_edge(prev, sk, dace.InterstateEdge())
        prev = sk

    s_read = sdfg.add_state("use")
    _read_array_in_state(s_read, "arr", 4)
    sdfg.add_edge(prev, s_read, dace.InterstateEdge())

    res = _run(sdfg)

    kinds = (res or {}).get(sdfg.cfg_id, {})
    assert "arr" in kinds
    assert np.array_equal(sdfg.constants["arr"], np.array([0, 1, 2, 3], dtype=np.int32))
    for sk in init_states:
        assert _tasklets(sk) == []


def test_multiwrite_different_access_nodes_marked():
    """The four element writes go through four distinct access nodes of arr in one state -> marked."""
    sdfg = dace.SDFG("mw_diff_nodes")
    sdfg.add_array("arr", [4], dace.int32, transient=True)
    sdfg.add_array("OUT", [4], dace.int32)

    s1 = sdfg.add_state("init")
    for k in range(4):
        node = s1.add_access("arr")
        t = s1.add_tasklet(f"init{k}", {}, {"out"}, f"out = {k}")
        s1.add_edge(t, "out", node, None, dace.Memlet(f"arr[{k}]"))

    s2 = sdfg.add_state("use")
    _read_array_in_state(s2, "arr", 4)
    sdfg.add_edge(s1, s2, dace.InterstateEdge())

    res = _run(sdfg)

    kinds = (res or {}).get(sdfg.cfg_id, {})
    assert "arr" in kinds
    assert np.array_equal(sdfg.constants["arr"], np.array([0, 1, 2, 3], dtype=np.int32))
    assert _tasklets(s1) == []
    assert [n for n in s1.data_nodes() if n.data == "arr"] == []


def test_multiwrite_read_before_write_is_promoted():
    """A read before arr[1] is written sees garbage there, so the promoted literal is a valid value."""
    sdfg = dace.SDFG("mw_interleaved")
    sdfg.add_array("arr", [4], dace.int32, transient=True)
    sdfg.add_array("OUT", [4], dace.int32)

    s0 = sdfg.add_state("w0")
    n0 = s0.add_access("arr")
    t0 = s0.add_tasklet("w0", {}, {"out"}, "out = 0")
    s0.add_edge(t0, "out", n0, None, dace.Memlet("arr[0]"))

    s1 = sdfg.add_state("read")
    _read_array_in_state(s1, "arr", 4)

    s2 = sdfg.add_state("w1")
    n2 = s2.add_access("arr")
    t2 = s2.add_tasklet("w1", {}, {"out"}, "out = 1")
    s2.add_edge(t2, "out", n2, None, dace.Memlet("arr[1]"))

    sdfg.add_edge(s0, s1, dace.InterstateEdge())
    sdfg.add_edge(s1, s2, dace.InterstateEdge())

    res = _run(sdfg)

    kinds = (res or {}).get(sdfg.cfg_id, {})
    assert "arr" in kinds
    assert np.array_equal(sdfg.constants["arr"], np.array([0, 1, 0, 0], dtype=np.int32))
    assert t0 not in s0.nodes()
    assert t2 not in s2.nodes()


def test_multiwrite_partial_elementwise_marked():
    """Only arr[1] and arr[2] written (shape 4) -> constexpr with zeros at 0 and 3."""
    sdfg = dace.SDFG("mw_partial")
    sdfg.add_array("arr", [4], dace.int32, transient=True)
    sdfg.add_array("OUT", [4], dace.int32)

    s1 = sdfg.add_state("init")
    arr_node = s1.add_access("arr")
    for k, val in ((1, 7), (2, 8)):
        t = s1.add_tasklet(f"init{k}", {}, {"out"}, f"out = {val}")
        s1.add_edge(t, "out", arr_node, None, dace.Memlet(f"arr[{k}]"))

    s2 = sdfg.add_state("use")
    _read_array_in_state(s2, "arr", 4)
    sdfg.add_edge(s1, s2, dace.InterstateEdge())

    res = _run(sdfg)

    kinds = (res or {}).get(sdfg.cfg_id, {})
    assert "arr" in kinds
    assert np.array_equal(sdfg.constants["arr"], np.array([0, 7, 8, 0], dtype=np.int32))
    assert _tasklets(s1) == []


def test_multiwrite_overlapping_not_marked():
    """Two writes to the same element (arr[0]) conflict -> not marked."""
    sdfg = dace.SDFG("mw_overlap")
    sdfg.add_array("arr", [4], dace.int32, transient=True)
    sdfg.add_array("OUT", [4], dace.int32)

    s1 = sdfg.add_state("w0")
    n1 = s1.add_access("arr")
    t1 = s1.add_tasklet("w0", {}, {"out"}, "out = 1")
    s1.add_edge(t1, "out", n1, None, dace.Memlet("arr[0]"))

    s2 = sdfg.add_state("w1")
    n2 = s2.add_access("arr")
    t2 = s2.add_tasklet("w1", {}, {"out"}, "out = 2")
    s2.add_edge(t2, "out", n2, None, dace.Memlet("arr[0]"))

    s3 = sdfg.add_state("use")
    _read_array_in_state(s3, "arr", 4)

    sdfg.add_edge(s1, s2, dace.InterstateEdge())
    sdfg.add_edge(s2, s3, dace.InterstateEdge())

    res = _run(sdfg)

    kinds = (res or {}).get(sdfg.cfg_id, {})
    assert "arr" not in kinds
    assert "arr" not in sdfg.constants
    assert t1 in s1.nodes()
    assert t2 in s2.nodes()


def test_idempotency():
    """Running the pass twice leaves the SDFG in a stable state."""
    sdfg = dace.SDFG("idempotent_idempotency")
    sdfg.add_array("A", [10], dace.float64, transient=True)
    sdfg.add_array("B", [10], dace.float64)

    s1 = sdfg.add_state("init")
    s1.add_mapped_tasklet("init", dict(i="0:10"), {}, "out = 7.0", dict(out=dace.Memlet("A[i]")), external_edges=True)

    s2 = sdfg.add_state("use")
    s2.add_mapped_tasklet(
        "use",
        dict(i="0:10"),
        dict(inp=dace.Memlet("A[i]")),
        "out = inp",
        dict(out=dace.Memlet("B[i]")),
        external_edges=True,
    )

    sdfg.add_edge(s1, s2, dace.InterstateEdge())

    res = _run(sdfg)
    kinds = (res or {}).get(sdfg.cfg_id, {})
    assert "A" in kinds
    assert "A" in sdfg.constants
    first_value = np.copy(sdfg.constants["A"])
    num_nodes_s1 = len(s1.nodes())

    # Second run marks nothing (already an SDFG constant): return value is None, 'A' absent from classification.
    second_result = _run(sdfg)
    assert "A" not in (second_result or {}).get(sdfg.cfg_id, {})
    assert "A" in sdfg.constants
    assert np.array_equal(sdfg.constants["A"], first_value)
    assert len(s1.nodes()) == num_nodes_s1


def test_fill_writing_two_arrays_is_not_promoted():
    """A fill tasklet with two outputs is not a single literal store, so neither array it writes is promoted."""
    sdfg = dace.SDFG("two_output_fill")
    sdfg.add_array("X", [8], dace.float64, transient=True)
    sdfg.add_array("Z", [4], dace.float64, transient=True)
    sdfg.add_array("BX", [8], dace.float64)
    sdfg.add_array("BZ", [4], dace.float64)

    s1 = sdfg.add_state("fill")
    # Disjoint halves of X, so the two fills do not overlap (an overlap is declined outright).
    s1.add_mapped_tasklet("fill_x", dict(i="0:4"), {}, "ox = 1.0", dict(ox=dace.Memlet("X[i]")), external_edges=True)
    s1.add_mapped_tasklet(
        "fill_xz",
        dict(i="0:4"),
        {},
        "ox = 2.0\noz = 3.0",
        dict(ox=dace.Memlet("X[i + 4]"), oz=dace.Memlet("Z[i]")),
        external_edges=True,
    )

    s2 = sdfg.add_state("rewrite_z")
    t = s2.add_tasklet("z0", {}, {"o"}, "o = 9.0")
    s2.add_edge(t, "o", s2.add_access("Z"), None, dace.Memlet("Z[0]"))

    s3 = sdfg.add_state("use")
    s3.add_mapped_tasklet(
        "ux", dict(i="0:8"), dict(inp=dace.Memlet("X[i]")), "o = inp", dict(o=dace.Memlet("BX[i]")), external_edges=True
    )
    s3.add_mapped_tasklet(
        "uz", dict(i="0:4"), dict(inp=dace.Memlet("Z[i]")), "o = inp", dict(o=dace.Memlet("BZ[i]")), external_edges=True
    )
    sdfg.add_edge(s1, s2, dace.InterstateEdge())
    sdfg.add_edge(s2, s3, dace.InterstateEdge())
    sdfg.validate()

    res = _run(sdfg)
    kinds = (res or {}).get(sdfg.cfg_id, {})

    assert "X" not in kinds and "Z" not in kinds, kinds
    assert len(_map_entries(s1)) == 2
    sdfg.validate()


def test_symbol_valued_fill_is_not_promoted():
    """A value computed from a symbol is not a literal."""
    sdfg = dace.SDFG("sym_fill")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_scalar("s", dace.float64, transient=True)
    sdfg.add_array("B", [1], dace.float64)

    s1 = sdfg.add_state("init")
    s1.add_mapped_tasklet(
        "fill", dict(i="0:1"), {}, "out = N * 2.0", dict(out=dace.Memlet("s[0]")), external_edges=True
    )
    s2 = sdfg.add_state("use")
    r = s2.add_read("s")
    t = s2.add_tasklet("use", {"inp"}, {"o"}, "o = inp + 1.0")
    s2.add_edge(r, None, t, "inp", dace.Memlet("s[0]"))
    s2.add_edge(t, "o", s2.add_write("B"), None, dace.Memlet("B[0]"))
    sdfg.add_edge(s1, s2, dace.InterstateEdge())
    sdfg.validate()

    res = _run(sdfg)
    kinds = (res or {}).get(sdfg.cfg_id, {})
    assert "s" not in kinds, kinds
    assert _map_entries(s1) != []
    sdfg.validate()


def _same_state_fill_sdfg(name):
    """A constant fill whose consumer lives in the same state, built directly.

    State fusion is what used to produce this shape, so which offloading path runs decided whether
    the case under test existed at all; the shape is the point, so it is spelled out here.
    """
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [8], dace.float64, transient=True)
    sdfg.add_array("B", [8], dace.float64)
    state = sdfg.add_state("fill_and_use")
    state.add_mapped_tasklet("fill", dict(i="0:8"), {}, "out = 3.0", dict(out=dace.Memlet("A[i]")), external_edges=True)
    filled = next(n for n in state.data_nodes() if n.data == "A")
    state.add_mapped_tasklet(
        "use",
        dict(i="0:8"),
        dict(inp=dace.Memlet("A[i]")),
        "out = inp * 2",
        dict(out=dace.Memlet("B[i]")),
        external_edges=True,
        input_nodes={"A": filled},
    )
    sdfg.validate()
    return sdfg


def test_same_state_constant_fill_is_promoted():
    """A uniform constant fill is promoted even when its consumer shares the state."""
    sdfg = _same_state_fill_sdfg("same_state_fill")
    res = _run(sdfg)
    kinds = (res or {}).get(sdfg.cfg_id, {})
    assert "A" in kinds, kinds
    assert "A" in sdfg.constants
    assert np.array_equal(sdfg.constants["A"], np.full(8, 3.0))
    sdfg.validate()


# Must stay at MODULE scope: @dace.program nested in a function parses as a nested program and fails cross-test.


@dace.program
def gpu_constfill(A: dace.float64[8]):
    """A constant fill of a transient; after ``apply_gpu_transformations`` it is GPU_Device-scheduled."""
    w = np.zeros((8,), dtype=np.float64)
    for i in dace.map[0:8]:
        w[i] = 2.0
    for i in dace.map[0:8]:
        A[i] = A[i] * w[i]


@dace.program
def gpu_refill(A: dace.float64[8]):
    """Same, but ``w`` is written a second time, so it is not promoted."""
    w = np.zeros((8,), dtype=np.float64)
    for i in dace.map[0:8]:
        w[i] = 2.0
    for i in dace.map[0:8]:
        w[i] = w[i] + A[i]
    for i in dace.map[0:8]:
        A[i] = w[i]


def _gpu_fill_program(program):
    sdfg = program.to_sdfg(simplify=True)
    sdfg.apply_gpu_transformations()
    sdfg.validate()  # Baseline: the GPU-transformed SDFG is valid BEFORE the pass runs.
    return sdfg


def test_gpu_constant_fill_map_keeps_its_schedule():
    """The pass must not flatten a GPU_Device-scheduled fill map into host tasklets (no GPU needed to check)."""
    sdfg = _gpu_fill_program(gpu_constfill)
    _run(sdfg)
    sdfg.validate()


def test_gpu_rejected_fill_map_stays_valid():
    """Same shape, but the fill target is written twice, so it is not promoted (the durbin failure)."""
    sdfg = _gpu_fill_program(gpu_refill)
    _run(sdfg)
    sdfg.validate()


def test_zero_input_const_tasklet_anchored_via_sibling_access_node_stays_in_map_scope():
    """A zero-input constant-assign tasklet needs no data, so its only in-edge may be an empty
    ordering edge from a SIBLING access node already inside the map, not the map entry itself
    (the ITE/s242 shape: a bare ``out = 3.0`` scheduled next to a real per-lane read). Folding its
    write must re-anchor the surviving, still-consumed descriptor onto that SAME sibling -- the
    old code only recognised a ``MapEntry`` anchor and silently dropped this one, leaking the
    consumer out of the map scope (``scope_dict()`` -> ``None``) even though the edge itself stays
    syntactically valid."""
    sdfg = dace.SDFG("sibling_anchor")
    sdfg.add_array("src", [10], dace.float64)
    sdfg.add_scalar("elem", dace.float64, transient=True)
    sdfg.add_scalar("cond", dace.float64, transient=True)
    sdfg.add_scalar("mid", dace.float64, transient=True)
    sdfg.add_array("B", [10], dace.float64)

    s = sdfg.add_state("main")
    me, mx = s.add_map("m", dict(i="0:10"))

    src_r = s.add_read("src")
    stage_t = s.add_tasklet("stage", {"inp"}, {"out"}, "out = inp")
    elem_n = s.add_access("elem")
    s.add_memlet_path(src_r, me, stage_t, memlet=dace.Memlet("src[i]"), dst_conn="inp")
    s.add_edge(stage_t, "out", elem_n, None, dace.Memlet("elem[0]"))

    # A properly-scoped sibling computation, analogous to a lifted branch condition.
    cond_t = s.add_tasklet("cond_calc", {"e"}, {"o"}, "o = e")
    cond_n = s.add_access("cond")
    s.add_edge(elem_n, None, cond_t, "e", dace.Memlet("elem[0]"))
    s.add_edge(cond_t, "o", cond_n, None, dace.Memlet("cond[0]"))

    # Zero-input constant tasklet, anchored via the SIBLING access node 'elem' (not the map entry).
    const_t = s.add_tasklet("const_assign", {}, {"out"}, "out = 3.0")
    mid_n = s.add_access("mid")
    s.add_nedge(elem_n, const_t, dace.Memlet())
    s.add_edge(const_t, "out", mid_n, None, dace.Memlet("mid[0]"))

    # Consumer combining both -- analogous to the ITE tasklet reading cond AND the fold target.
    combine_t = s.add_tasklet("combine", {"c", "m"}, {"out"}, "out = c + m")
    b_w = s.add_access("B")
    s.add_edge(cond_n, None, combine_t, "c", dace.Memlet("cond[0]"))
    s.add_edge(mid_n, None, combine_t, "m", dace.Memlet("mid[0]"))
    s.add_memlet_path(combine_t, mx, b_w, memlet=dace.Memlet("B[i]"), src_conn="out")

    sdfg.validate()

    res = _run(sdfg)
    kinds = (res or {}).get(sdfg.cfg_id, {})
    assert "mid" in kinds, kinds
    assert "mid" in sdfg.constants and float(sdfg.constants["mid"]) == 3.0
    assert mid_n in s.nodes(), "mid access node must survive -- combine_t still reads it"

    scope = s.scope_dict()
    assert scope.get(mid_n) is me, (
        f"mid access node leaked out of the map scope (scope={scope.get(mid_n)!r}, expected {me!r})"
    )

    sdfg.validate()


def _fill_map_inside_an_outer_map_sdfg(name: str = "held_fill") -> dace.SDFG:
    """A constant fill map whose entry is held by an ENCLOSING map's ordering edge.

    This is what inlining a nested SDFG into a map scope leaves behind, and
    the shape that separates the two ends of the fill scope: the exit reaches degree zero when the
    promotion takes its write, while the entry never does.
    """
    sdfg = dace.SDFG(name)
    sdfg.add_array("B", [8, 4], dace.float64)
    sdfg.add_array("t", [8], dace.float64, transient=True)
    state = sdfg.add_state("block")

    outer_me, outer_mx = state.add_map("outer", {"jb": "0:4"})
    fill_me, fill_mx = state.add_map("fill", {"k": "0:8"})
    seed = state.add_tasklet("set", {}, {"o"}, "o = 1.0")
    t_acc = state.add_access("t")
    b_write = state.add_write("B")

    state.add_nedge(outer_me, fill_me, dace.Memlet())
    state.add_nedge(fill_me, seed, dace.Memlet())
    state.add_edge(seed, "o", fill_mx, "IN_t", dace.Memlet("t[k]"))
    fill_mx.add_in_connector("IN_t")
    fill_mx.add_out_connector("OUT_t")
    state.add_edge(fill_mx, "OUT_t", t_acc, None, dace.Memlet("t[0:8]"))
    state.add_edge(t_acc, None, outer_mx, "IN_B", dace.Memlet(data="t", subset="0:8", other_subset="0:8, jb"))
    outer_mx.add_in_connector("IN_B")
    outer_mx.add_out_connector("OUT_B")
    state.add_edge(outer_mx, "OUT_B", b_write, None, dace.Memlet("B[0:8, 0:4]"))
    sdfg.validate()
    return sdfg


def test_promoting_a_held_fill_removes_both_ends_of_its_scope():
    """Taking a fill's write must remove its map entry too, not only its exit.

    Deadness was tested per node as full isolation, which the two ends do not reach together: the
    enclosing map holds the entry by an empty ordering edge, so the exit hits degree zero and the
    entry never does. Taking only the exit leaves a scope that never closes -- ``scope_dict``
    refuses to walk it, and every SDFG holding one fails validation on the next pass that asks.
    """
    sdfg = _fill_map_inside_an_outer_map_sdfg()
    _run(sdfg)
    sdfg.validate()

    state = next(iter(sdfg.states()))
    entries = {n.map for n in state.nodes() if isinstance(n, nd.MapEntry)}
    exits = {n.map for n in state.nodes() if isinstance(n, nd.MapExit)}
    assert entries == exits, f"unpaired scope ends: {sorted(m.label for m in entries ^ exits)}"

    out = np.zeros((8, 4), dtype=np.float64)
    sdfg(B=out)
    assert np.array_equal(out, np.ones((8, 4))), f"got {out}"


def test_data_bound_to_a_reference_is_not_promoted():
    """A reference writes its target under another name, so the target's literal writes are not all of them."""
    sdfg = dace.SDFG("ref_target")
    sdfg.add_array("A", [4], dace.float64, transient=True)
    sdfg.add_reference("R", [4], dace.float64)
    sdfg.add_array("B", [4], dace.float64)
    state = sdfg.add_state("main")
    init = state.add_tasklet("init", {}, {"o"}, "o = 1.0")
    a_node = state.add_access("A")
    state.add_edge(init, "o", a_node, None, dace.Memlet("A[0]"))
    state.add_edge(a_node, None, state.add_access("R"), "set", dace.Memlet("A[0:4]"))
    use = sdfg.add_state_after(state, "use")
    use.add_nedge(use.add_read("A"), use.add_write("B"), dace.Memlet("A[0:4]"))

    res = _run(sdfg)
    assert "A" not in (res or {}).get(sdfg.cfg_id, {})
    assert "A" not in sdfg.constants
    assert init in state.nodes()


def test_an_array_a_call_takes_by_pointer_is_not_promoted():
    """An expanded ``ExternalCall`` is a C++ tasklet taking each array through a pointer connector, which a
    ``constexpr`` array cannot bind to (NestForge's rk4_ensemble after subgraph-fission: ``invalid conversion from
    'const double*' to 'double*'``). Codegen expands library nodes before this pass, so the tasklet is what it sees.
    Generating the program is what failed to compile: the declaration of ``K`` must not be ``constexpr``."""
    sdfg = dace.SDFG("pointer_reads_constant")
    sdfg.add_array("K", [3], dace.float64, transient=True)
    sdfg.add_array("B", [3], dace.float64)
    init = sdfg.add_state("init")
    init.add_mapped_tasklet("zero", dict(i="0:3"), {}, "o = 0.0", dict(o=dace.Memlet("K[i]")), external_edges=True)
    use = sdfg.add_state_after(init, "use")
    pointer = dace.pointer(dace.float64)
    call = use.add_tasklet("call", {"k": pointer}, {"b": pointer}, "kernel(k, b);", language=dace.Language.CPP)
    use.add_edge(use.add_read("K"), None, call, "k", dace.Memlet("K[0:3]"))
    use.add_edge(call, "b", use.add_write("B"), None, dace.Memlet("B[0:3]"))

    # generate_code copies the SDFG and runs the pass itself, which is the path that emitted
    # ``constexpr double K[3]`` and then would not compile.
    code = "\n".join(obj.clean_code for obj in sdfg.generate_code())
    assert "constexpr double K[" not in code

    res = _run(sdfg)
    assert "K" not in (res or {}).get(sdfg.cfg_id, {})
    assert "K" not in sdfg.constants
    assert _map_entries(init), "the zero fill stays"


def test_a_literal_named_like_a_libc_function_stays_a_local():
    """``atol`` at file scope would redeclare ``<stdlib.h>``'s function, so it is not promoted and the program builds."""
    sdfg = dace.SDFG("libc_named_literal")
    sdfg.add_scalar("atol", dace.float64, transient=True)
    sdfg.add_array("B", [1], dace.float64)
    s1 = sdfg.add_state("init")
    s1.add_edge(
        s1.add_tasklet("init", {}, {"out"}, "out = 1e-9"), "out", s1.add_write("atol"), None, dace.Memlet("atol[0]")
    )
    s2 = sdfg.add_state_after(s1, "use")
    use = s2.add_tasklet("use", {"inp"}, {"out"}, "out = inp * 2")
    s2.add_edge(s2.add_read("atol"), None, use, "inp", dace.Memlet("atol[0]"))
    s2.add_edge(use, "out", s2.add_write("B"), None, dace.Memlet("B[0]"))

    assert _run(sdfg) is None
    assert "atol" not in sdfg.constants_prop
    B = np.zeros(1)
    sdfg(B=B)
    assert B[0] == 2e-9


def fortran_ordered_table() -> dace.SDFG:
    """``A[i, j] = 10 * i + j`` element by element into a column-major transient, then copied out."""
    sdfg = dace.SDFG("fortran_ordered_table")
    sdfg.add_transient("A", [2, 3], dace.float64, strides=(1, 2))
    sdfg.add_array("B", [2, 3], dace.float64)
    fill = sdfg.add_state("fill")
    table = fill.add_write("A")
    for i in range(2):
        for j in range(3):
            write = fill.add_tasklet(f"set_{i}_{j}", {}, {"out"}, f"out = {10 * i + j}.0")
            fill.add_edge(write, "out", table, None, dace.Memlet(f"A[{i}, {j}]"))
    use = sdfg.add_state_after(fill, "use")
    use.add_mapped_tasklet(
        "copy",
        {"i": "0:2", "j": "0:3"},
        {"a": dace.Memlet("A[i, j]")},
        "b = a",
        {"b": dace.Memlet("B[i, j]")},
        external_edges=True,
    )
    return sdfg


def test_a_promoted_column_major_table_is_emitted_in_its_memory_order():
    """The constant is read at ``i + 2 * j``; written in index order, every read returned its transpose."""
    sdfg = fortran_ordered_table()
    code = next(c.clean_code for c in sdfg.generate_code() if c.language == "cpp")
    assert "constexpr double A[6] = {0.0, 10.0, 1.0, 11.0, 2.0, 12.0};" in code

    out = np.zeros((2, 3))
    fortran_ordered_table()(B=out)
    assert np.array_equal(out, [[0.0, 1.0, 2.0], [10.0, 11.0, 12.0]])


def negative_zero_copied_out() -> dace.SDFG:
    """``a = -0.0`` into a transient scalar, then copied out."""
    sdfg = dace.SDFG("negative_zero_copied_out")
    sdfg.add_scalar("a", dace.float64, transient=True)
    sdfg.add_array("B", [1], dace.float64)
    fill = sdfg.add_state("fill")
    write = fill.add_tasklet("set", {}, {"out"}, "out = -0.0")
    fill.add_edge(write, "out", fill.add_write("a"), None, dace.Memlet("a[0]"))
    use = sdfg.add_state_after(fill, "use")
    copy = use.add_tasklet("copy", {"inp"}, {"out"}, "out = inp")
    use.add_edge(use.add_read("a"), None, copy, "inp", dace.Memlet("a[0]"))
    use.add_edge(copy, "out", use.add_write("B"), None, dace.Memlet("B[0]"))
    return sdfg


def test_a_promoted_negative_zero_keeps_its_sign():
    """SymPy has no negative zero, so the promoted constant came out as ``0.0`` (Fortran ``out = -0.0_8``)."""
    code = next(c.clean_code for c in negative_zero_copied_out().generate_code() if c.language == "cpp")
    assert "constexpr double a = -0.0;" in code

    out = np.ones(1)
    negative_zero_copied_out()(B=out)
    assert out[0] == 0.0 and np.signbit(out[0])


def test_a_value_computed_from_constants_is_promoted_and_computes_the_same():
    """``a = 2 * SCALE + 1`` reads only an SDFG constant: a compile-time value, so ``a`` is a constant too."""
    sdfg = dace.SDFG("computed_const")
    sdfg.add_constant("SCALE", 3.0)
    sdfg.add_scalar("a", dace.float64, transient=True)
    sdfg.add_array("B", [1], dace.float64)
    init = sdfg.add_state("init")
    init.add_edge(
        init.add_tasklet("init", {}, {"out"}, "out = 2 * SCALE + 1"),
        "out",
        init.add_write("a"),
        None,
        dace.Memlet("a[0]"),
    )
    use = sdfg.add_state_after(init, "use")
    use_t = use.add_tasklet("use", {"inp"}, {"out"}, "out = inp + 1")
    use.add_edge(use.add_read("a"), None, use_t, "inp", dace.Memlet("a[0]"))
    use.add_edge(use_t, "out", use.add_write("B"), None, dace.Memlet("B[0]"))

    assert "a" in (_run(sdfg) or {}).get(sdfg.cfg_id, {})

    assert sdfg.constants["a"] == 7.0
    assert _tasklets(init) == []
    out = np.zeros(1)
    sdfg(B=out)
    assert out[0] == 8.0


def complex_accumulator_read_in_a_kernel() -> dace.SDFG:
    """qe_regterg's ``__inl15_acc = 0`` (complex128), read by a kernel."""
    sdfg = dace.SDFG("complex_accumulator_read_in_a_kernel")
    sdfg.add_array("A", [16], dace.complex128)
    sdfg.add_scalar("acc", dace.complex128, transient=True)
    init = sdfg.add_state("init")
    zero = init.add_tasklet("zero", {}, {"out"}, "out = 1 + 2j")
    init.add_edge(zero, "out", init.add_write("acc"), None, dace.Memlet("acc[0]"))
    use = sdfg.add_state_after(init, "use")
    entry, exit_ = use.add_map("m", dict(i="0:16"))
    add = use.add_tasklet("add", {"a", "c"}, {"o"}, "o = a + c")
    use.add_memlet_path(use.add_read("A"), entry, add, dst_conn="a", memlet=dace.Memlet("A[i]"))
    use.add_memlet_path(use.add_read("acc"), entry, add, dst_conn="c", memlet=dace.Memlet("acc[0]"))
    use.add_memlet_path(add, exit_, use.add_write("A"), src_conn="o", memlet=dace.Memlet("A[i]"))
    return sdfg


def test_a_complex_transient_is_not_promoted():
    """A complex ``constexpr`` is ill-formed on the GPU: ``thrust::complex`` has no constexpr constructor, and
    hipcc refused ``constexpr dace::complex128 __inl15_acc = dace::complex128(0.0, 0.0)``."""
    sdfg = complex_accumulator_read_in_a_kernel()
    assert _run(sdfg) is None
    assert "acc" not in sdfg.constants


@pytest.mark.gpu
def test_a_complex_accumulator_compiles_into_a_kernel():
    sdfg = complex_accumulator_read_in_a_kernel()
    sdfg.apply_gpu_transformations()
    A = np.zeros(16, np.complex128)
    with dace.config.set_temporary("compiler", "cpu", "implementation", value="experimental_readable"):
        sdfg(A=A)
    assert np.all(A == 1 + 2j)


if __name__ == "__main__":
    test_scalar_constant_single_write()
    test_array_full_constant_write()
    test_device_storage_array_is_not_promoted_to_a_host_constant()
    test_array_partial_constant_write()
    test_scalar_runtime_single_write_not_promoted()
    test_array_double_write_not_marked()
    test_interstate_edge_read_not_marked()
    test_same_state_separable_marked()
    test_same_state_unordered_write_is_promoted()
    test_nested_sdfg_no_crash_and_marks()
    test_multiwrite_elementwise_one_state_marked()
    test_multiwrite_elementwise_spread_states_marked()
    test_multiwrite_different_access_nodes_marked()
    test_multiwrite_read_before_write_is_promoted()
    test_multiwrite_partial_elementwise_marked()
    test_multiwrite_overlapping_not_marked()
    test_idempotency()
    test_fill_writing_two_arrays_is_not_promoted()
    test_symbol_valued_fill_is_not_promoted()
    test_same_state_constant_fill_is_promoted()
    test_gpu_constant_fill_map_keeps_its_schedule()
    test_gpu_rejected_fill_map_stays_valid()
    test_zero_input_const_tasklet_anchored_via_sibling_access_node_stays_in_map_scope()
    test_promoting_a_held_fill_removes_both_ends_of_its_scope()
    test_data_bound_to_a_reference_is_not_promoted()
    test_a_literal_named_like_a_libc_function_stays_a_local()
    test_opaque_transient_written_a_literal_is_not_promoted()
    test_an_array_a_call_takes_by_pointer_is_not_promoted()
    test_a_promoted_column_major_table_is_emitted_in_its_memory_order()
    test_a_promoted_negative_zero_keeps_its_sign()
    test_a_value_computed_from_constants_is_promoted_and_computes_the_same()
    test_a_complex_transient_is_not_promoted()
    test_a_complex_accumulator_compiles_into_a_kernel()
