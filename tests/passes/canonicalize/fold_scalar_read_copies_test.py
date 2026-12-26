# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A scalar read copy folds into its tasklet exactly when no write can land between the copy and the read."""

import numpy as np
import pytest

import dace
from dace import data
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion
from dace.transformation.passes.canonicalize.value_forwarding import ForwardValues

N = dace.symbol("N")


def scalar_copies(sdfg: dace.SDFG) -> int:
    return sum(
        1
        for node, state in sdfg.all_nodes_recursive()
        if isinstance(node, nodes.AccessNode)
        and isinstance(state.sdfg.arrays[node.data], data.Scalar)
        and state.sdfg.arrays[node.data].transient
        and state.in_degree(node) == 1
        and state.in_edges(node)[0].data.data != node.data
    )


def folded(program, **arrays):
    sdfg = program.to_sdfg(simplify=True)
    before = scalar_copies(sdfg)
    ForwardValues(scopes=False).apply_pass(sdfg, {})
    sdfg.validate()
    sdfg(**arrays)
    return before, scalar_copies(sdfg)


@dace.program
def doubled(A: dace.float64[N], out: dace.float64[N]):
    for i in range(N):
        out[i] = A[i] * 2.0


@dace.program
def rowsum(B: dace.float64[N, N], out: dace.float64[N]):
    for k in range(N):
        for i in range(N):
            out[i] = out[i] + B[k, i]


@dace.program
def recurrence(a: dace.float64[N], b: dace.float64[N]):
    for i in range(N - 1):
        a[i + 1] = a[i] + b[i]


@dace.program
def written_then_read(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N]):
    for i in dace.map[0:N]:
        b[i] = a[i] * 2.0
        c[i] = b[i] + 1.0


def test_a_read_only_copy_folds():
    A, out = np.random.rand(8), np.zeros(8)
    before, after = folded(doubled, A=A, out=out, N=8)
    assert before > after
    assert np.allclose(out, 2 * A)


def test_a_same_element_update_folds():
    B, out = np.random.rand(6, 6), np.zeros(6)
    before, after = folded(rowsum, B=B, out=out, N=6)
    assert before > after
    assert np.allclose(out, B.sum(axis=0))


def test_a_matrix_element_broadcast_keeps_every_tree_edge_two_dimensional():
    sdfg = broadcast_by_a_map("matrix_broadcast", matrix=True)
    assert ForwardValues(scopes=True).apply_pass(sdfg, {}) == 1
    sdfg.validate()
    reads = [
        edge.data
        for state in sdfg.states()
        for edge in state.edges()
        if edge.data.data == "A" and isinstance(edge.dst, nodes.Tasklet)
    ]
    assert len(reads) == 1
    assert reads[0].subset.dims() == 2
    A, B = np.random.rand(2, 2), np.zeros(5)
    sdfg(A=A, B=B, N=5)
    assert np.allclose(B, A[1, 1])


def test_a_recurrence_whose_write_follows_the_read_folds():
    a, b = np.random.rand(8), np.random.rand(8)
    expected = a.copy()
    for i in range(7):
        expected[i + 1] = expected[i] + b[i]
    before, after = folded(recurrence, a=a, b=b, N=8)
    assert before > after
    assert np.allclose(a, expected)


def test_a_copy_out_of_the_node_its_writer_fills_folds():
    a, b, c = np.random.rand(8), np.zeros(8), np.zeros(8)
    before, after = folded(written_then_read, a=a, b=b, c=c, N=8)
    assert before > 0 and after == 0
    assert np.allclose(b, 2 * a) and np.allclose(c, 2 * a + 1)


def copy_beside_a_writer(ordered: bool) -> dace.SDFG:
    """``A[0] -> s -> t1 -> B[0]`` beside ``t2 -> A[0]``; with ``ordered`` the write follows ``t1``."""
    sdfg = dace.SDFG("copy_beside_a_writer" + ("_ordered" if ordered else ""))
    sdfg.add_array("A", [2], dace.float64)
    sdfg.add_array("B", [1], dace.float64)
    sdfg.add_scalar("s", dace.float64, transient=True)
    state = sdfg.add_state()
    s = state.add_access("s")
    state.add_edge(state.add_read("A"), None, s, None, dace.Memlet("A[0]"))
    t1 = state.add_tasklet("use", {"x"}, {"y"}, "y = x")
    state.add_edge(s, None, t1, "x", dace.Memlet("s[0]"))
    b_node = state.add_write("B")
    state.add_edge(t1, "y", b_node, None, dace.Memlet("B[0]"))
    t2 = state.add_tasklet("clobber", {}, {"z"}, "z = 7.0")
    state.add_edge(t2, "z", state.add_write("A"), None, dace.Memlet("A[0]"))
    if ordered:
        state.add_nedge(b_node, t2, dace.Memlet())
    return sdfg


def test_a_copy_beside_an_unordered_writer_stays():
    sdfg = copy_beside_a_writer(ordered=False)
    assert ForwardValues(scopes=False).apply_pass(sdfg, {}) is None


def test_a_copy_ordering_the_overwrite_through_the_snapshot_stays():
    """CloudSC's ``zqx`` shape: only the snapshot's empty edge orders the clobber after the read, so dropping the
    snapshot would leave ``use`` and ``clobber`` unordered."""
    sdfg = copy_beside_a_writer(ordered=False)
    state = sdfg.start_state
    snapshot = next(node for node in state.data_nodes() if node.data == "s")
    clobber = next(node for node in state.nodes() if isinstance(node, nodes.Tasklet) and node.label == "clobber")
    state.add_nedge(snapshot, clobber, dace.Memlet())
    assert ForwardValues(scopes=False).apply_pass(sdfg, {}) is None


def test_a_copy_ordering_the_overwrite_through_an_order_tasklet_in_a_map_stays():
    """TSVC s1251: inside a map, the snapshot orders the overwrite of ``A[i]`` only through an empty tasklet
    (InlineSDFG's stand-in for an ordering access node); the tasklet writes nothing, yet it carries the order."""
    sdfg = dace.SDFG("copy_ordering_through_an_order_tasklet")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    sdfg.add_scalar("s", dace.float64, transient=True)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("body", {"i": "0:N"})
    s = state.add_access("s")
    state.add_memlet_path(state.add_read("A"), entry, s, memlet=dace.Memlet("A[i]"))
    use = state.add_tasklet("use", {"x"}, {"y"}, "y = x")
    state.add_edge(s, None, use, "x", dace.Memlet("s[0]"))
    state.add_memlet_path(use, exit_, state.add_write("B"), src_conn="y", memlet=dace.Memlet("B[i]"))
    order = state.add_tasklet("A_order", {}, {}, "")
    clobber = state.add_tasklet("clobber", {}, {"z"}, "z = 7.0")
    state.add_nedge(s, order, dace.Memlet())
    state.add_nedge(order, clobber, dace.Memlet())
    state.add_memlet_path(clobber, exit_, state.add_write("A"), src_conn="z", memlet=dace.Memlet("A[i]"))
    sdfg.validate()
    assert ForwardValues(scopes=False).apply_pass(sdfg, {}) is None


def test_a_writer_only_the_dropped_ordering_edge_kept_in_its_map_stays_in_it():
    sdfg = dace.SDFG("writer_kept_in_its_map")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", [2 * N], dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    sdfg.add_scalar("s", dace.float64, transient=True)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("body", {"i": "0:N"})
    s = state.add_access("s")
    state.add_memlet_path(state.add_read("A"), entry, s, memlet=dace.Memlet("A[2 * i]"))
    use = state.add_tasklet("use", {"x"}, {"y"}, "y = x")
    state.add_edge(s, None, use, "x", dace.Memlet("s[0]"))
    state.add_memlet_path(use, exit_, state.add_write("B"), src_conn="y", memlet=dace.Memlet("B[i]"))
    other = state.add_tasklet("other", {}, {"z"}, "z = 7.0")
    state.add_nedge(s, other, dace.Memlet())
    state.add_memlet_path(other, exit_, state.add_write("A"), src_conn="z", memlet=dace.Memlet("A[2 * i + 1]"))
    assert ForwardValues(scopes=False).apply_pass(sdfg, {}) == 1
    assert state.entry_node(other) is entry
    sdfg.validate()


def test_a_copy_whose_writer_follows_the_read_folds():
    sdfg = copy_beside_a_writer(ordered=True)
    assert ForwardValues(scopes=False).apply_pass(sdfg, {}) == 1
    sdfg.validate()


def test_a_scalar_read_again_in_another_state_stays():
    sdfg = copy_beside_a_writer(ordered=True)
    later = sdfg.add_state_after(sdfg.start_state)
    t = later.add_tasklet("again", {"x"}, {"y"}, "y = x")
    later.add_edge(later.add_read("s"), None, t, "x", dace.Memlet("s[0]"))
    later.add_edge(t, "y", later.add_write("B"), None, dace.Memlet("B[0]"))
    assert ForwardValues(scopes=False).apply_pass(sdfg, {}) is None


def test_a_scalar_a_branch_condition_reads_stays():
    """cp2k_density_matrix_trs4: ``if s < ...`` read the scalar the fold removed, and C++ saw an undeclared name."""
    sdfg = copy_beside_a_writer(ordered=True)
    start = sdfg.start_state
    branch = ConditionalBlock("branch")
    sdfg.add_node(branch)
    sdfg.add_edge(start, branch, dace.InterstateEdge())
    body = ControlFlowRegion("body", sdfg=sdfg)
    body.add_state("taken", is_start_block=True)
    branch.add_branch(CodeBlock("s > 0.5"), body)
    assert ForwardValues(scopes=False).apply_pass(sdfg, {}) is None


def test_a_scalar_an_interstate_edge_reads_stays():
    sdfg = copy_beside_a_writer(ordered=True)
    sdfg.add_state_after(sdfg.start_state, assignments={"k": "s"})
    assert ForwardValues(scopes=False).apply_pass(sdfg, {}) is None


def result_copy_beside_a_reader(ordered: bool) -> dace.SDFG:
    """``t -> r -> A[0]`` beside ``A[0] -> peek -> B[0]``; with ``ordered`` the reader runs first."""
    sdfg = dace.SDFG("result_copy_beside_a_reader" + ("_ordered" if ordered else ""))
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_array("B", [1], dace.float64)
    sdfg.add_scalar("r", dace.float64, transient=True)
    state = sdfg.add_state()
    produce = state.add_tasklet("produce", {}, {"o"}, "o = 3.0")
    r = state.add_access("r")
    state.add_edge(produce, "o", r, None, dace.Memlet("r[0]"))
    state.add_edge(r, None, state.add_write("A"), None, dace.Memlet("r[0] -> [0]"))
    peek = state.add_tasklet("peek", {"x"}, {"y"}, "y = x")
    state.add_edge(state.add_read("A"), None, peek, "x", dace.Memlet("A[0]"))
    b_node = state.add_write("B")
    state.add_edge(peek, "y", b_node, None, dace.Memlet("B[0]"))
    if ordered:
        state.add_nedge(b_node, produce, dace.Memlet())
    return sdfg


def test_a_result_copy_beside_an_unordered_reader_stays():
    sdfg = result_copy_beside_a_reader(ordered=False)
    assert ForwardValues(scopes=False).apply_pass(sdfg, {}) is None


def test_a_result_copy_whose_reader_runs_first_folds():
    sdfg = result_copy_beside_a_reader(ordered=True)
    assert ForwardValues(scopes=False).apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert "r" not in {node.data for node in sdfg.start_state.data_nodes()}


def test_a_copy_out_of_a_view_bound_to_the_scalar_alone_stays():
    """velocity_tendencies' ``max_value`` shape: ``produce -> v -views-> s -> use``; ``v`` views ``s`` and
    nothing else, so dropping ``s`` would leave the view without data."""
    sdfg = dace.SDFG("copy_out_of_a_view_bound_to_the_scalar")
    sdfg.add_view("v", [1], dace.float64)
    sdfg.add_scalar("s", dace.float64, transient=True)
    sdfg.add_array("B", [1], dace.float64)
    state = sdfg.add_state()
    produce = state.add_tasklet("produce", {}, {"o"}, "o = 3.0")
    v = state.add_access("v")
    state.add_edge(produce, "o", v, None, dace.Memlet("v[0]"))
    s = state.add_access("s")
    state.add_edge(v, "views", s, None, dace.Memlet("s[0]"))
    use = state.add_tasklet("use", {"x"}, {"y"}, "y = x")
    state.add_edge(s, None, use, "x", dace.Memlet("s[0]"))
    state.add_edge(use, "y", state.add_write("B"), None, dace.Memlet("B[0]"))
    sdfg.validate()
    assert ForwardValues(scopes=False).apply_pass(sdfg, {}) is None
    sdfg.validate()


def nested_store(name: str) -> dace.SDFG:
    """``y[i] = x`` with the scalar ``x`` a nested SDFG's own descriptor."""
    inner = dace.SDFG(name)
    inner.add_scalar("x", dace.float64)
    inner.add_symbol("N", dace.int64)
    inner.add_array("y", [N], dace.float64)
    inner.add_symbol("i", dace.int64)
    state = inner.add_state()
    store = state.add_tasklet("store", {"a"}, {"b"}, "b = a")
    state.add_edge(state.add_read("x"), None, store, "a", dace.Memlet("x[0]"))
    state.add_edge(store, "b", state.add_write("y"), None, dace.Memlet("y[i]"))
    return inner


def broadcast_by_a_map(
    name: str,
    writes_source: bool = False,
    nested: bool = False,
    storage: dace.StorageType = dace.StorageType.Default,
    schedule: dace.ScheduleType = dace.ScheduleType.Default,
    matrix: bool = False,
) -> dace.SDFG:
    """``A[1] -> s -> map i: B[i] = s`` (fdtd_2d's ``ey[0, :] = fict[t]``); with ``writes_source`` the map also stores
    ``A[1]``, with ``nested`` a nested SDFG reads ``s`` as its scalar ``x``. ``A`` lives in ``storage`` and the map
    runs on ``schedule``; ``B`` lives beside ``A``, or on the device for a kernel."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [2, 2] if matrix else [2], dace.float64, storage=storage)
    sdfg.add_symbol("N", dace.int64)
    kernel = schedule == dace.ScheduleType.GPU_Device
    sdfg.add_array("B", [N], dace.float64, storage=dace.StorageType.GPU_Global if kernel else storage)
    sdfg.add_scalar("s", dace.float64, transient=True)
    state = sdfg.add_state()
    s = state.add_access("s")
    state.add_edge(state.add_read("A"), None, s, None, dace.Memlet("A[1, 1]" if matrix else "A[1]"))
    entry, exit_ = state.add_map("broadcast", dict(i="0:N"), schedule=schedule)
    if nested:
        use = state.add_nested_sdfg(nested_store(f"{name}_store"), {"x"}, {"y"}, {"N": N, "i": "i"})
        state.add_memlet_path(s, entry, use, dst_conn="x", memlet=dace.Memlet("s[0]"))
        state.add_memlet_path(use, exit_, state.add_write("B"), src_conn="y", memlet=dace.Memlet("B[i]"))
    else:
        use = state.add_tasklet("use", {"x"}, {"y"}, "y = x")
        state.add_memlet_path(s, entry, use, dst_conn="x", memlet=dace.Memlet("s[0]"))
        state.add_memlet_path(use, exit_, state.add_write("B"), src_conn="y", memlet=dace.Memlet("B[i]"))
    if writes_source:
        clobber = state.add_tasklet("clobber", {}, {"z"}, "z = 7.0")
        state.add_nedge(entry, clobber, dace.Memlet())
        state.add_memlet_path(clobber, exit_, state.add_write("A"), src_conn="z", memlet=dace.Memlet("A[1]"))
    sdfg.validate()
    return sdfg


def test_a_copy_broadcast_by_a_map_folds_into_its_memlet_tree():
    sdfg = broadcast_by_a_map("broadcast_fold")
    assert ForwardValues(scopes=False).apply_pass(sdfg, {}) is None
    assert ForwardValues(scopes=True).apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert scalar_copies(sdfg) == 0 and "s" not in {n.data for n in sdfg.start_state.data_nodes()}
    A, B = np.random.rand(2), np.zeros(5)
    sdfg(A=A, B=B, N=5)
    assert np.allclose(B, A[1])


def test_a_copy_broadcast_by_a_map_writing_its_source_stays():
    sdfg = broadcast_by_a_map("broadcast_clobbered", writes_source=True)
    assert ForwardValues(scopes=True).apply_pass(sdfg, {}) is None


def test_a_copy_broadcast_into_a_nested_sdfg_stays():
    """A nested SDFG's connector descriptor must match the container it reads: the scalar stays its input."""
    sdfg = broadcast_by_a_map("broadcast_nested", nested=True)
    assert ForwardValues(scopes=True).apply_pass(sdfg, {}) is None
    sdfg.validate()


def test_a_host_element_broadcast_into_a_kernel_stays():
    """The copy into the scalar is the element's only way onto the device: a kernel cannot read host ``A``."""
    sdfg = broadcast_by_a_map(
        "broadcast_host_into_kernel", storage=dace.StorageType.CPU_Heap, schedule=dace.ScheduleType.GPU_Device
    )
    assert ForwardValues(scopes=True).apply_pass(sdfg, {}) is None


def test_a_device_element_broadcast_into_a_kernel_folds():
    sdfg = broadcast_by_a_map(
        "broadcast_device_into_kernel", storage=dace.StorageType.GPU_Global, schedule=dace.ScheduleType.GPU_Device
    )
    assert ForwardValues(scopes=True).apply_pass(sdfg, {}) == 1
    assert scalar_copies(sdfg) == 0


def test_a_device_element_broadcast_by_a_host_map_stays():
    sdfg = broadcast_by_a_map("broadcast_device_on_host", storage=dace.StorageType.GPU_Global)
    assert ForwardValues(scopes=True).apply_pass(sdfg, {}) is None


@pytest.mark.parametrize("writer, folds", [(None, True), ("between", False), ("ahead", False), ("behind", True)])
def test_a_scalar_read_in_a_later_state_reads_the_source_unless_it_is_written_ahead_of_the_read(writer, folds):
    """ICON's ``max_vcfl_dyn``: ``s = m[0]``, a branch, then ``m[0] = max(s, v[0])``."""
    sdfg = dace.SDFG(f"scalar_read_later_{writer}")
    for name in ("m", "v", "other"):
        sdfg.add_array(name, [1], dace.float64)
    sdfg.add_scalar("s", dace.float64, transient=True)
    first = sdfg.add_state("first", is_start_block=True)
    middle = sdfg.add_state_after(first, "middle")
    last = sdfg.add_state_after(middle, "last")
    first.add_edge(first.add_read("m"), None, first.add_write("s"), None, dace.Memlet("m[0]"))

    def store(state, value, order_ahead_of=None):
        tasklet, node = state.add_tasklet("store", {}, {"o"}, f"o = {value}"), state.add_write("m")
        state.add_edge(tasklet, "o", node, None, dace.Memlet("m[0]"))
        if order_ahead_of is not None:
            state.add_nedge(node, order_ahead_of, dace.Memlet())

    largest = last.add_tasklet("largest", {"a", "b"}, {"o"}, "o = max(a, b)")
    last.add_edge(last.add_read("s"), None, largest, "a", dace.Memlet("s[0]"))
    last.add_edge(last.add_read("v"), None, largest, "b", dace.Memlet("v[0]"))
    target = "m" if writer == "behind" else "other"
    last.add_edge(largest, "o", last.add_write(target), None, dace.Memlet(f"{target}[0]"))
    if writer == "between":
        store(middle, 100.0)
    if writer == "ahead":
        store(last, 100.0, order_ahead_of=largest)
    ForwardValues(scopes=False).apply_pass(sdfg, {})
    sdfg.validate()
    assert ("s" not in {node.data for node in last.data_nodes()}) == folds
    m, v, other = np.array([3.0]), np.array([2.0]), np.zeros(1)
    sdfg(m=m, v=v, other=other)
    assert (m if writer == "behind" else other)[0] == 3.0


if __name__ == "__main__":
    test_a_read_only_copy_folds()
    test_a_same_element_update_folds()
    test_a_matrix_element_broadcast_keeps_every_tree_edge_two_dimensional()
    test_a_recurrence_whose_write_follows_the_read_folds()
    test_a_copy_out_of_the_node_its_writer_fills_folds()
    test_a_copy_beside_an_unordered_writer_stays()
    test_a_copy_ordering_the_overwrite_through_the_snapshot_stays()
    test_a_copy_ordering_the_overwrite_through_an_order_tasklet_in_a_map_stays()
    test_a_writer_only_the_dropped_ordering_edge_kept_in_its_map_stays_in_it()
    test_a_copy_whose_writer_follows_the_read_folds()
    test_a_scalar_read_again_in_another_state_stays()
    test_a_scalar_a_branch_condition_reads_stays()
    test_a_scalar_an_interstate_edge_reads_stays()
    test_a_result_copy_beside_an_unordered_reader_stays()
    test_a_result_copy_whose_reader_runs_first_folds()
    test_a_copy_out_of_a_view_bound_to_the_scalar_alone_stays()
    test_a_copy_broadcast_by_a_map_folds_into_its_memlet_tree()
    test_a_copy_broadcast_by_a_map_writing_its_source_stays()
    test_a_copy_broadcast_into_a_nested_sdfg_stays()
    test_a_host_element_broadcast_into_a_kernel_stays()
    test_a_device_element_broadcast_into_a_kernel_folds()
    test_a_device_element_broadcast_by_a_host_map_stays()
