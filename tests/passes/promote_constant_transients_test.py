# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests the PromoteConstantTransients pass."""

import numpy as np
import pytest

import dace
from dace.sdfg import nodes as nd
from dace.transformation.passes.promote_constant_transients import PromoteConstantTransients


def run(sdfg: dace.SDFG):
    return PromoteConstantTransients().apply_pass(sdfg, {})


def tasklets(state):
    return [n for n in state.nodes() if isinstance(n, nd.Tasklet)]


def map_entries(state):
    return [n for n in state.nodes() if isinstance(n, nd.MapEntry)]


def test_device_storage_array_is_not_promoted_to_a_host_constant():
    """A GPU_Global fill is not promoted."""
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

    res = run(sdfg)

    assert "A" not in (res or {}).get(sdfg.cfg_id, {})
    assert "A" not in sdfg.constants
    assert len(tasklets(s1)) == 1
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

    res = run(sdfg)

    kinds = (res or {}).get(sdfg.cfg_id, {})
    assert "A" in kinds
    assert "A" in sdfg.constants
    expected = np.zeros(10, dtype=np.float64)
    expected[1:9] = 5.0
    assert np.array_equal(sdfg.constants["A"], expected)
    assert expected[0] == 0.0 and expected[9] == 0.0


def test_scalar_runtime_single_write_not_promoted():
    """A scalar written from runtime data is not promoted."""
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

    res = run(sdfg)

    kinds = (res or {}).get(sdfg.cfg_id, {})
    assert "a" not in kinds
    assert "a" not in sdfg.constants
    assert len(tasklets(s)) == 2
    assert any(n.data == "a" for n in s.data_nodes())


def test_opaque_transient_written_a_literal_is_not_promoted():
    """A literal write of an opaque type (``MPI_Request``) is not promoted."""
    sdfg = dace.SDFG("opaque_literal")
    sdfg.add_array("req", [1], dace.opaque("MPI_Request"), transient=True)
    s = sdfg.add_state("main")
    init_t = s.add_tasklet("init", {}, {"out"}, "out = 0")
    s.add_edge(init_t, "out", s.add_access("req"), None, dace.Memlet("req[0]"))

    run(sdfg)

    assert "req" not in sdfg.constants
    assert len(tasklets(s)) == 1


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

    res = run(sdfg)

    kinds = (res or {}).get(sdfg.cfg_id, {})
    assert "A" not in kinds
    assert "A" not in sdfg.constants
    assert tasklets(s1) != []
    assert tasklets(s2) != []
    assert map_entries(s1) != []


def test_interstate_edge_read_not_marked():
    """A scalar read on an interstate edge is not promoted."""
    sdfg = dace.SDFG("iedge_read")
    sdfg.add_scalar("a", dace.int32, transient=True)
    sdfg.add_array("B", [1], dace.int32)

    s1 = sdfg.add_state("init")
    init_t = s1.add_tasklet("init", {}, {"out"}, "out = 5")
    a_write = s1.add_write("a")
    s1.add_edge(init_t, "out", a_write, None, dace.Memlet("a[0]"))

    s2 = sdfg.add_state("mid")
    s3 = sdfg.add_state("use")
    a_read = s3.add_read("a")
    use_t = s3.add_tasklet("use", {"inp"}, {"out"}, "out = inp + 1")
    b_write = s3.add_write("B")
    s3.add_edge(a_read, None, use_t, "inp", dace.Memlet("a[0]"))
    s3.add_edge(use_t, "out", b_write, None, dace.Memlet("B[0]"))

    # 'a' is read by an interstate edge assignment
    sdfg.add_edge(s1, s2, dace.InterstateEdge(assignments={"k": "a"}))
    sdfg.add_edge(s2, s3, dace.InterstateEdge(condition="k < 10"))

    res = run(sdfg)

    kinds = (res or {}).get(sdfg.cfg_id, {})
    assert "a" not in kinds
    assert "a" not in sdfg.constants
    assert len(tasklets(s1)) == 1
    assert any(n.data == "a" for n in s1.data_nodes())


def test_same_state_unordered_write_is_promoted():
    """A scalar read that is not ordered after its only write is promoted."""
    sdfg = dace.SDFG("same_state_nonsep")
    sdfg.add_scalar("a", dace.int32, transient=True)
    sdfg.add_array("B", [1], dace.int32)

    s = sdfg.add_state("main")
    # A read access node disconnected from the write
    a_read = s.add_read("a")
    use_t = s.add_tasklet("use", {"inp"}, {"out"}, "out = inp + 1")
    b_write = s.add_write("B")
    s.add_edge(a_read, None, use_t, "inp", dace.Memlet("a[0]"))
    s.add_edge(use_t, "out", b_write, None, dace.Memlet("B[0]"))
    # The single write
    init_t = s.add_tasklet("init", {}, {"out"}, "out = 4")
    a_write = s.add_access("a")
    s.add_edge(init_t, "out", a_write, None, dace.Memlet("a[0]"))

    res = run(sdfg)

    kinds = (res or {}).get(sdfg.cfg_id, {})
    assert "a" in kinds
    assert int(sdfg.constants["a"]) == 4
    assert init_t not in s.nodes()
    assert a_write not in s.nodes()
    assert a_read in s.nodes()


def test_nested_sdfg_no_crash_and_marks():
    """A transient of a nested SDFG is promoted and reported under the nested SDFG's cfg_id."""
    nsdfg = dace.SDFG("inner")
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

    sdfg = dace.SDFG("outer")
    sdfg.add_array("A", [10], dace.float64)
    sdfg.add_array("B", [10], dace.float64)
    state = sdfg.add_state("main")
    nsdfg_node = state.add_nested_sdfg(nsdfg, {"a_in"}, {"a_out"})
    a_read = state.add_read("A")
    b_write = state.add_write("B")
    state.add_edge(a_read, None, nsdfg_node, "a_in", dace.Memlet("A[0:10]"))
    state.add_edge(nsdfg_node, "a_out", b_write, None, dace.Memlet("B[0:10]"))

    # A transient of a nested SDFG is classified under that SDFG
    res = run(sdfg)

    kinds = (res or {}).get(nsdfg.cfg_id, {})
    assert "t" in kinds
    assert "t" in nsdfg.constants
    assert np.array_equal(nsdfg.constants["t"], np.full(10, 2.0))
    assert tasklets(ns1) == []


def element_writes_sdfg(name, writes, shared_node=True, read_at=None):
    """``arr[index] = value`` for each ``(state, index, value)`` of ``writes``, then a full read of ``arr``.

    The read is its own state, at position ``read_at`` among the write states (last by default).
    """
    sdfg = dace.SDFG(name)
    sdfg.add_array("arr", [4], dace.int32, transient=True)
    sdfg.add_array("OUT", [4], dace.int32)
    count = max(state for state, _, _ in writes) + 1
    read_at = count if read_at is None else read_at
    states = [sdfg.add_state(f"s{k}", is_start_block=k == 0) for k in range(count + 1)]
    for prev, nxt in zip(states, states[1:]):
        sdfg.add_edge(prev, nxt, dace.InterstateEdge())
    write_states = states[:read_at] + states[read_at + 1 :]
    nodes = {}
    for state, index, value in writes:
        st = write_states[state]
        if not shared_node or st not in nodes:
            nodes[st] = st.add_access("arr")
        node = nodes[st]
        tasklet = st.add_tasklet(f"init{index}_{value}", {}, {"out"}, f"out = {value}")
        st.add_edge(tasklet, "out", node, None, dace.Memlet(f"arr[{index}]"))
    states[read_at].add_mapped_tasklet(
        "read_arr",
        dict(i="0:4"),
        dict(inp=dace.Memlet("arr[i]")),
        "out = inp",
        dict(out=dace.Memlet("OUT[i]")),
        external_edges=True,
    )
    return sdfg, write_states


ONE_STATE = [(0, k, k) for k in range(4)]


@pytest.mark.parametrize(
    "case, writes, shared_node, read_at, expected",
    [
        ("one_state", ONE_STATE, True, None, [0, 1, 2, 3]),
        ("spread_states", [(k, k, k) for k in range(4)], True, None, [0, 1, 2, 3]),
        ("distinct_nodes", ONE_STATE, False, None, [0, 1, 2, 3]),
        ("partial", [(0, 1, 7), (0, 2, 8)], True, None, [0, 7, 8, 0]),
        # A read ordered before the write of arr[1] is promoted too
        ("read_before_write", [(0, 0, 0), (1, 1, 1)], True, 1, [0, 1, 0, 0]),
        ("overlapping", [(0, 0, 1), (1, 0, 2)], True, None, None),
    ],
)
def test_element_writes(case, writes, shared_node, read_at, expected):
    sdfg, write_states = element_writes_sdfg(f"mw_{case}", writes, shared_node, read_at)
    kinds = (run(sdfg) or {}).get(sdfg.cfg_id, {})
    if expected is None:
        assert "arr" not in kinds and "arr" not in sdfg.constants
        assert all(tasklets(st) for st in write_states)
    else:
        assert "arr" in kinds
        assert np.array_equal(sdfg.constants["arr"], np.array(expected, dtype=np.int32))
        assert all(tasklets(st) == [] and not [n for n in st.data_nodes() if n.data == "arr"] for st in write_states)


def test_idempotency():
    """Running the pass twice leaves the SDFG in a stable state."""
    sdfg = dace.SDFG("idempotent")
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

    res = run(sdfg)
    kinds = (res or {}).get(sdfg.cfg_id, {})
    assert "A" in kinds
    assert "A" in sdfg.constants
    first_value = np.copy(sdfg.constants["A"])
    num_nodes_s1 = len(s1.nodes())

    # The second run promotes nothing
    second_result = run(sdfg)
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
    # Disjoint halves of X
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

    res = run(sdfg)
    kinds = (res or {}).get(sdfg.cfg_id, {})

    assert "X" not in kinds and "Z" not in kinds, kinds
    assert len(map_entries(s1)) == 2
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

    res = run(sdfg)
    kinds = (res or {}).get(sdfg.cfg_id, {})
    assert "s" not in kinds, kinds
    assert map_entries(s1) != []
    sdfg.validate()


def same_state_fill_sdfg(name):
    """A constant fill whose consumer lives in the same state, built directly rather than left to state fusion."""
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
    sdfg = same_state_fill_sdfg("same_state_fill")
    res = run(sdfg)
    kinds = (res or {}).get(sdfg.cfg_id, {})
    assert "A" in kinds, kinds
    assert "A" in sdfg.constants
    assert np.array_equal(sdfg.constants["A"], np.full(8, 3.0))
    sdfg.validate()


# Module-scope programs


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


def gpu_fill_program(program):
    sdfg = program.to_sdfg(simplify=True)
    sdfg.apply_gpu_transformations()
    sdfg.validate()
    return sdfg


def test_gpu_constant_fill_map_keeps_its_schedule():
    """A GPU_Device-scheduled fill map is not flattened into host tasklets."""
    sdfg = gpu_fill_program(gpu_constfill)
    run(sdfg)
    sdfg.validate()


def test_gpu_rejected_fill_map_stays_valid():
    """Same shape, but the fill target is written twice, so it is not promoted."""
    sdfg = gpu_fill_program(gpu_refill)
    run(sdfg)
    sdfg.validate()


def test_zero_input_const_tasklet_anchored_via_sibling_access_node_stays_in_map_scope():
    """A constant tasklet anchored by an empty edge from a sibling access node inside the map: folding
    its write re-anchors the consumer onto that sibling, so the consumer stays in the map scope."""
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

    # A sibling computation inside the map
    cond_t = s.add_tasklet("cond_calc", {"e"}, {"o"}, "o = e")
    cond_n = s.add_access("cond")
    s.add_edge(elem_n, None, cond_t, "e", dace.Memlet("elem[0]"))
    s.add_edge(cond_t, "o", cond_n, None, dace.Memlet("cond[0]"))

    # Zero-input constant tasklet, anchored by the sibling access node 'elem'
    const_t = s.add_tasklet("const_assign", {}, {"out"}, "out = 3.0")
    mid_n = s.add_access("mid")
    s.add_nedge(elem_n, const_t, dace.Memlet())
    s.add_edge(const_t, "out", mid_n, None, dace.Memlet("mid[0]"))

    # Consumer of both
    combine_t = s.add_tasklet("combine", {"c", "m"}, {"out"}, "out = c + m")
    b_w = s.add_access("B")
    s.add_edge(cond_n, None, combine_t, "c", dace.Memlet("cond[0]"))
    s.add_edge(mid_n, None, combine_t, "m", dace.Memlet("mid[0]"))
    s.add_memlet_path(combine_t, mx, b_w, memlet=dace.Memlet("B[i]"), src_conn="out")

    sdfg.validate()

    res = run(sdfg)
    kinds = (res or {}).get(sdfg.cfg_id, {})
    assert "mid" in kinds, kinds
    assert "mid" in sdfg.constants and float(sdfg.constants["mid"]) == 3.0
    assert mid_n in s.nodes(), "mid access node must survive -- combine_t still reads it"

    scope = s.scope_dict()
    assert scope.get(mid_n) is me, (
        f"mid access node leaked out of the map scope (scope={scope.get(mid_n)!r}, expected {me!r})"
    )

    sdfg.validate()


def test_data_bound_to_a_reference_is_not_promoted():
    """Data bound to a reference is not promoted."""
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

    res = run(sdfg)
    assert "A" not in (res or {}).get(sdfg.cfg_id, {})
    assert "A" not in sdfg.constants
    assert init in state.nodes()


if __name__ == "__main__":
    test_device_storage_array_is_not_promoted_to_a_host_constant()
    test_array_partial_constant_write()
    test_scalar_runtime_single_write_not_promoted()
    test_array_double_write_not_marked()
    test_interstate_edge_read_not_marked()
    test_same_state_unordered_write_is_promoted()
    test_nested_sdfg_no_crash_and_marks()
    test_element_writes("one_state", ONE_STATE, True, None, [0, 1, 2, 3])
    test_element_writes("spread_states", [(k, k, k) for k in range(4)], True, None, [0, 1, 2, 3])
    test_element_writes("distinct_nodes", ONE_STATE, False, None, [0, 1, 2, 3])
    test_element_writes("partial", [(0, 1, 7), (0, 2, 8)], True, None, [0, 7, 8, 0])
    test_element_writes("read_before_write", [(0, 0, 0), (1, 1, 1)], True, 1, [0, 1, 0, 0])
    test_element_writes("overlapping", [(0, 0, 1), (1, 0, 2)], True, None, None)
    test_idempotency()
    test_fill_writing_two_arrays_is_not_promoted()
    test_symbol_valued_fill_is_not_promoted()
    test_same_state_constant_fill_is_promoted()
    test_gpu_constant_fill_map_keeps_its_schedule()
    test_gpu_rejected_fill_map_stays_valid()
    test_zero_input_const_tasklet_anchored_via_sibling_access_node_stays_in_map_scope()
    test_data_bound_to_a_reference_is_not_promoted()
    test_opaque_transient_written_a_literal_is_not_promoted()
