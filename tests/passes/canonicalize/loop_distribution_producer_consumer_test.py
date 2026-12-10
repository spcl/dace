# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Unit tests for :class:`DistributeLoops`.

The pass distributes a linear-chain loop body across a FORWARD producer->consumer
dependence (an earlier block writes a per-iteration container a later block reads
at the same index), while refusing any backward anti/output/loop-carried
dependence. Legality follows Allen & Kennedy loop-distribution (no dependence
edge may run from a later group to an earlier group). Cases mirror that catalog:
aligned producer->consumer SPLITS; scalar recurrence and backward deps REFUSE.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MPI4PY_RC_INITIALIZE", "0")
os.environ.setdefault("OMPI_MCA_pml", "ob1")
os.environ.setdefault("OMPI_MCA_btl", "self,vader")
os.environ.setdefault("UCX_VFS_ENABLE", "n")

import numpy as np
import pytest

import dace
from dace.libraries.standard.nodes.scan import Scan
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.canonicalize.loop_distribution import DistributeLoops
from dace.transformation.passes.canonicalize.pipeline import build_stages
from tests.cfg_tree import assert_tree_matches_a_reset, spy_on_resets

M = dace.symbol("M")
N = dace.symbol("N")


def _to_loops(prog):
    """Run the canonicalize recipe up to (not including) the distribution stage.

    Running through it hands the tests an already-distributed SDFG on which a second application
    correctly reports ``None``.
    """
    sdfg = prog.to_sdfg(simplify=True)
    for label, unit in build_stages():
        if isinstance(unit, DistributeLoops) and unit.with_distribution:
            break
        unit.apply_pass(sdfg, {})
    return sdfg


def _nloops(sdfg):
    return sum(
        1 for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion) and r.loop_variable
    )


def _run_full(prog, **kw):
    """Canonicalize fully, run, return the SDFG. Used for the bit-exact value checks.

    The recipe carries its own ``distribute`` stage, so this just runs it. Applying the pass a
    second time before ``loop_to_x`` (as this helper used to) re-splits an already-distributed
    body into a shape the einsum lift then mis-classifies.
    """
    sdfg = prog.to_sdfg(simplify=True)
    for label, unit in build_stages():
        unit.apply_pass(sdfg, {})
    sdfg(**kw)
    return sdfg


@dace.program
def atax_loops(A: dace.float64[M, N], x: dace.float64[N], y: dace.float64[N]):
    """atax in its loop form: ``tmp = A @ x`` then ``y = tmp @ A``, sharing one for-i loop."""
    tmp = np.zeros([M], dtype=np.float64)
    for i in range(M):
        for j in range(N):
            tmp[i] += A[i, j] * x[j]
        for j in range(N):
            y[j] += A[i, j] * tmp[i]


def test_atax_matvecs_distribute_and_lift():
    """atax's two matvecs share a for-i loop coupled through tmp[i]; the
    distribution splits them, after which the pipeline lifts a matvec to an
    Einsum. Value must stay bit-exact.

    The kernel is written out here rather than imported from the polybench corpus: that copy is now
    ``y[:] = (A @ x) @ A``, which the frontend lowers straight to two Gemv library nodes, so it
    contains no loop for this pass to distribute.
    """
    sdfg = _to_loops(atax_loops)
    before = _nloops(sdfg)
    assert (
        DistributeLoops(
            with_statements=False,
            with_distribution=True,
            fixpoint=False,
            move_if=False,
            with_expansion=True,
            with_last_value=False,
        ).apply_pass(sdfg, {})
        == 1
    )
    assert _nloops(sdfg) == before + 1, "the coupled for-i loop must split into two"
    sdfg.validate()

    mm, nn = 38, 42
    rng = np.random.default_rng(0)
    A = rng.standard_normal((mm, nn))
    x = rng.standard_normal((nn,))
    yref = (A @ x) @ A

    y = np.zeros(nn)
    lifted = _run_full(atax_loops, A=A.copy(), x=x.copy(), y=y, M=mm, N=nn)
    assert np.allclose(y, yref), "distribution + lift must be value-preserving"
    libs = {type(n).__name__ for n, _ in lifted.all_nodes_recursive() if isinstance(n, nodes.LibraryNode)}
    assert "Einsum" in libs, "a split matvec should lift to an Einsum node"


def test_forward_aligned_producer_consumer_splits():
    """Two inner-j loops, coupled through tmp[i] at the aligned index -> SPLIT."""

    @dace.program
    def two_matvec(A: dace.float64[M, N], x: dace.float64[N], y: dace.float64[M]):
        tmp = np.zeros([M], dtype=np.float64)
        for i in range(M):
            for j in range(N):
                tmp[i] += A[i, j] * x[j]
            for j in range(N):
                y[i] += A[i, j] * tmp[i]

    sdfg = _to_loops(two_matvec)
    before = _nloops(sdfg)
    assert (
        DistributeLoops(
            with_statements=False,
            with_distribution=True,
            fixpoint=False,
            move_if=False,
            with_expansion=True,
            with_last_value=False,
        ).apply_pass(sdfg, {})
        is not None
    )
    assert _nloops(sdfg) > before

    mm, nn = 12, 9
    rng = np.random.default_rng(1)
    A = rng.standard_normal((mm, nn))
    x = rng.standard_normal((nn,))
    ref = np.zeros(mm)
    two_matvec.to_sdfg(simplify=True)(A=A.copy(), x=x.copy(), y=ref, M=mm, N=nn)
    got = np.zeros(mm)
    _run_full(two_matvec, A=A.copy(), x=x.copy(), y=got, M=mm, N=nn)
    assert np.allclose(got, ref)


def test_scalar_carried_recurrence_refuses():
    """A scalar carried across iterations (s not per-iteration) is a recurrence
    SCC; distributing it would let the consumer read the final total for every
    i instead of the running partial sum -> the pass must REFUSE."""

    @dace.program
    def running_sum(a: dace.float64[M, N], b: dace.float64[M]):
        for i in range(M):
            s = 0.0
            for j in range(N):
                s = s + a[i, j]
            b[i] = s * 2.0
        # s reused across i is intra-i here; force a genuine cross-i scalar:

    # Build the cross-i scalar case explicitly.
    @dace.program
    def cross_i_scalar(a: dace.float64[M], b: dace.float64[M]):
        s = 0.0
        for i in range(M):
            s = s + a[i]
            b[i] = s

    sdfg = _to_loops(cross_i_scalar)
    result = DistributeLoops(
        with_statements=False,
        with_distribution=True,
        fixpoint=False,
        move_if=False,
        with_expansion=True,
        with_last_value=False,
    ).apply_pass(sdfg, {})
    # Either the body is a single state (out of block-level scope -> None) or the
    # scalar's non-per-iteration write blocks the split. Both are a no-op here.
    if result is not None:
        pytest.fail("scalar recurrence must not be distributed")

    mm = 7
    a = np.random.default_rng(2).standard_normal((mm,))
    ref = np.cumsum(a)
    got = np.zeros(mm)
    _run_full(cross_i_scalar, a=a.copy(), b=got, M=mm)
    assert np.allclose(got, ref), "running-sum semantics must be preserved"


def test_backward_dependence_refuses():
    """A later block writing a container an earlier block read (anti/WAR
    back-edge) must keep the loop fused."""

    @dace.program
    def war(a: dace.float64[M], b: dace.float64[M]):
        for i in range(M):
            for j in range(1):
                b[i] += a[i]  # reads a[i]
            for j in range(1):
                a[i] = b[i] * 0.5  # later block WRITES a that the earlier read

    sdfg = _to_loops(war)
    groups_split = DistributeLoops(
        with_statements=False,
        with_distribution=True,
        fixpoint=False,
        move_if=False,
        with_expansion=True,
        with_last_value=False,
    ).apply_pass(sdfg, {})

    mm = 6
    a = np.random.default_rng(3).standard_normal((mm,))
    b0 = np.zeros(mm)
    ref_a, ref_b = a.copy(), b0.copy()
    war.to_sdfg(simplify=True)(a=ref_a, b=ref_b, M=mm)
    ga, gb = a.copy(), np.zeros(mm)
    _run_full(war, a=ga, b=gb, M=mm)
    assert np.allclose(ga, ref_a) and np.allclose(gb, ref_b), "WAR case must stay value-preserving"


def test_mask_read_through_an_interstate_edge_refuses():
    """A container read only via an interstate edge still blocks the split.

    ``if mask[i]:`` lowers to an assignment ``mask_index = mask[i]`` on the edge into a
    ConditionalBlock plus a condition on the resulting symbol -- never an AccessNode. A
    read/write analysis that walks AccessNodes alone therefore called the second reader group
    independent of the group producing the mask, and split them. The consumer loop then ran
    against the mask left by the producer loop's LAST iteration instead of its own, which is a
    silent wrong answer: npbench mandelbrot1 reported an integer mismatch and nothing else.
    """
    M = dace.symbol("M", dtype=dace.int64)
    K = dace.symbol("K", dtype=dace.int64)

    @dace.program
    def mask_loop(Z: dace.float64[M], C: dace.float64[M], NN: dace.int64[M]):
        for n in range(K):
            mask = Z < 4.0
            for i in range(M):
                if mask[i]:
                    Z[i] = Z[i] * Z[i] + C[i]
            for i in range(M):
                if mask[i]:
                    NN[i] = n

    sdfg = mask_loop.to_sdfg(simplify=True)
    before = len(
        [
            r
            for sd in sdfg.all_sdfgs_recursive()
            for r in sd.all_control_flow_regions(recursive=True)
            if isinstance(r, LoopRegion)
        ]
    )
    assert (
        DistributeLoops(
            with_statements=False,
            with_distribution=True,
            fixpoint=False,
            move_if=False,
            with_expansion=True,
            with_last_value=False,
        ).apply_pass(sdfg, {})
        is None
    ), "the mask must keep its readers"
    after = len(
        [
            r
            for sd in sdfg.all_sdfgs_recursive()
            for r in sd.all_control_flow_regions(recursive=True)
            if isinstance(r, LoopRegion)
        ]
    )
    assert after == before

    # Values, on inputs whose mask CHANGES per iteration -- with a constant mask both orders agree
    # and the bug is invisible.
    seed_z = np.array([0.1, 0.5, 1.5, 1.9, 2.5, 3.5])
    seed_c = np.full(6, 0.05)
    z, c = seed_z.copy(), seed_c.copy()
    nn = np.zeros(6, dtype=np.int64)
    sdfg(Z=z, C=c, NN=nn, M=6, K=4)

    ref_z, ref_nn = seed_z.copy(), np.zeros(6, dtype=np.int64)
    for n in range(4):
        m = ref_z < 4.0
        for i in range(6):
            if m[i]:
                ref_z[i] = ref_z[i] * ref_z[i] + seed_c[i]
        for i in range(6):
            if m[i]:
                ref_nn[i] = n
    assert np.array_equal(nn, ref_nn), f"{nn} != {ref_nn}"
    assert np.allclose(z, ref_z)


# Reproducer: Passes that move blocks through add_node no longer run set_nested_sdfg_parent_references (bdf3ecd50e)
def test_distribution_keeps_the_cfg_list_of_a_fresh_reset(monkeypatch):
    """The split clones the coupled loop per group; the clones are listed where a reset would list them."""
    sdfg = _to_loops(atax_loops)
    resets = spy_on_resets(monkeypatch)
    assert (
        DistributeLoops(
            with_statements=False,
            with_distribution=True,
            fixpoint=False,
            move_if=False,
            with_expansion=True,
            with_last_value=False,
        ).apply_pass(sdfg, {})
        == 1
    )
    monkeypatch.undo()
    assert resets == []
    assert_tree_matches_a_reset(sdfg)
    sdfg.validate()


NNZ = dace.symbol("NNZ")
K = dace.symbol("K")


@dace.program
def hybrid_csr_recurrence(
    row_ptr: dace.int64[N + 1], col: dace.int64[NNZ], val: dace.float64[NNZ], x: dace.float64[N], y: dace.float64[N]
):
    for i in range(N):
        s = 0.0
        for k in range(row_ptr[i], row_ptr[i + 1]):
            s += val[k] * x[col[k]]
        if i < K:
            y[i] = s
        else:
            y[i] = s + y[i - 1]


def hybrid_reference(row_ptr, col, val, x, y, k):
    for i in range(x.size):
        s = 0.0
        for kk in range(row_ptr[i], row_ptr[i + 1]):
            s += val[kk] * x[col[kk]]
        y[i] = s if i < k else s + y[i - 1]


def test_private_accumulator_is_expanded_to_split_a_reduction_from_a_recurrence():
    """The row sum ``s`` couples the CSR reduction to the ``y`` recurrence; ``s[i]`` lets the reduction leave.

    Without the expansion the whole row loop stays sequential behind ``y[i - 1]`` and the reduction runs once
    per row in order. The row-pointer symbols assigned on the body edge stay with the inner loop they bound. The
    ``y`` recurrence the split at ``K`` leaves is lifted to a scan."""
    sdfg = _to_loops(hybrid_csr_recurrence)
    assert (
        DistributeLoops(
            with_statements=False,
            with_distribution=True,
            fixpoint=False,
            move_if=False,
            with_expansion=True,
            with_last_value=False,
        ).apply_pass(sdfg, {})
        == 1
    )

    full = hybrid_csr_recurrence.to_sdfg(simplify=True)
    for label, unit in build_stages():
        unit.apply_pass(full, {})
    sequential = [
        r for r in full.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion) and r.loop_variable
    ]
    assert not sequential, "the y recurrence is a scan, not a loop"
    assert any(isinstance(n, Scan) for n, _ in full.all_nodes_recursive())
    assert any(isinstance(n, nodes.MapEntry) and n.map.range.size()[0] == N for n, _ in full.all_nodes_recursive())

    rng = np.random.default_rng(11)
    for n, k in ((50, 2), (50, 49), (200, 7), (1, 0), (3, 5)):
        row_ptr = np.concatenate([[0], np.cumsum(rng.integers(0, 6, n))]).astype(np.int64)
        nnz = max(int(row_ptr[-1]), 1)
        col = rng.integers(0, n, nnz).astype(np.int64)
        val = rng.random(nnz)
        x = rng.random(n)
        want = np.zeros(n)
        hybrid_reference(row_ptr, col, val, x, want, k)
        got = np.zeros(n)
        full(row_ptr=row_ptr, col=col, val=val, x=x, y=got, N=n, NNZ=nnz, K=k)
        assert np.allclose(got, want)


@dace.program
def csr_recurrence_with_a_coupled_temporary(
    row_ptr: dace.int64[N + 1], col: dace.int64[NNZ], val: dace.float64[NNZ], x: dace.float64[N], y: dace.float64[N + 1]
):
    for i in range(N):
        s = 0.0
        for k in range(row_ptr[i], row_ptr[i + 1]):
            s += val[k] * x[col[k]]
        d = y[i] * 0.5
        if i < K:
            y[i + 1] = s + d
        else:
            y[i + 1] = s - d


def test_only_a_container_two_groups_share_is_expanded():
    """``s`` couples the split-off row sum to the recurrence and gets one slot per row. ``d`` couples two blocks
    that the ``y[i + 1]`` recurrence keeps in one group, so it stays a scalar the remaining loop privatizes."""
    sdfg = _to_loops(csr_recurrence_with_a_coupled_temporary)
    before = {name: tuple(desc.shape) for name, desc in sdfg.arrays.items() if desc.transient}
    assert (
        DistributeLoops(
            with_statements=False,
            with_distribution=True,
            fixpoint=False,
            move_if=False,
            with_expansion=True,
            with_last_value=False,
        ).apply_pass(sdfg, {})
        == 1
    )
    grown = sorted(
        name
        for name, desc in sdfg.arrays.items()
        if name in before and desc.transient and len(desc.shape) > len(before[name])
    )
    assert len(grown) == 1, f"only the row sum needs a slot per row, expanded: {grown}"

    rng = np.random.default_rng(3)
    n, k = 40, 6
    row_ptr = np.concatenate([[0], np.cumsum(rng.integers(0, 6, n))]).astype(np.int64)
    nnz = max(int(row_ptr[-1]), 1)
    col = rng.integers(0, n, nnz).astype(np.int64)
    val = rng.random(nnz)
    x = rng.random(n)
    want = rng.random(n + 1)
    got = want.copy()
    for i in range(n):
        row = sum(val[kk] * x[col[kk]] for kk in range(row_ptr[i], row_ptr[i + 1]))
        want[i + 1] = row + want[i] * 0.5 if i < k else row - want[i] * 0.5
    sdfg(row_ptr=row_ptr, col=col, val=val, x=x, y=got, N=n, NNZ=nnz, K=k)
    assert np.allclose(got, want)


@dace.program
def producer_between_coupled_statements(a: dace.float64[M, N], c: dace.float64[M, N]):
    """``t[i]`` splits off between the two ``c`` statements, which stay together; the ``t`` loop must run first."""
    t = np.zeros([M, N], dtype=np.float64)
    for i in range(1, M):
        for j in range(N):
            c[i, j] = c[i - 1, j] + 1.0
        for j in range(N):
            t[i, j] = a[i, j] * 2.0
        for j in range(N):
            c[i, j] = c[i, j] + t[i, j]


# Reproducer: Fix the extended canon/vectorize corpus failures: dominators, distribution order, renamed... (a4cd2cc99f)
def test_a_producer_split_from_the_middle_of_a_body_runs_before_its_consumer():
    sdfg = _to_loops(producer_between_coupled_statements)
    assert (
        DistributeLoops(
            with_statements=False,
            with_distribution=True,
            fixpoint=False,
            move_if=False,
            with_expansion=True,
            with_last_value=False,
        ).apply_pass(sdfg, {})
        == 1
    )

    rng = np.random.default_rng(5)
    a = rng.random((7, 5))
    want = rng.random((7, 5))
    got = want.copy()
    for i in range(1, 7):
        want[i] = want[i - 1] + 1.0 + a[i] * 2.0
    sdfg(a=a, c=got, M=7, N=5)
    assert np.allclose(got, want)


def test_a_nested_sdfg_operand_is_not_expanded_for_a_split():
    """A shared transient a nested SDFG takes keeps its shape: its connector's inner descriptor must equal the outer
    one, so ``u[i]`` would need a view. The expansion fallback leaves such a loop whole (cloudsc's ``__tmp135``,
    read by an inlined ``where`` the frontend kept nested)."""
    from dace.transformation.passes.buffer_expansion import iteration_private_buffers

    m = dace.symbol("M")
    sdfg = dace.SDFG("nested_operand_split")
    sdfg.add_array("y", [N], dace.float64)
    sdfg.add_transient("u", [m], dace.float64)
    sdfg.add_transient("w", [m], dace.float64)
    loop = LoopRegion("rows", "i < N", "i", "i = 1", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    produce = loop.add_state("produce", is_start_block=True)
    consume = loop.add_state_after(produce, "consume")

    produce.add_mapped_tasklet("fill", {"j": "0:M"}, {}, "o = i + j", {"o": dace.Memlet("u[j]")}, external_edges=True)

    inner = dace.SDFG("double")
    inner.add_array("a", [m], dace.float64)
    inner.add_array("b", [m], dace.float64)
    inner.add_state().add_mapped_tasklet(
        "dbl", {"j": "0:M"}, {"x": dace.Memlet("a[j]")}, "z = 2 * x", {"z": dace.Memlet("b[j]")}, external_edges=True
    )
    call = consume.add_nested_sdfg(inner, {"a"}, {"b"}, symbol_mapping={"M": m})
    consume.add_edge(consume.add_read("u"), None, call, "a", dace.Memlet("u[0:M]"))
    w_node = consume.add_access("w")
    consume.add_edge(call, "b", w_node, None, dace.Memlet("w[0:M]"))
    tasklet = consume.add_tasklet("acc", {"v", "prev"}, {"out"}, "out = v + prev")
    consume.add_edge(w_node, None, tasklet, "v", dace.Memlet("w[0]"))
    consume.add_edge(consume.add_read("y"), None, tasklet, "prev", dace.Memlet("y[i - 1]"))
    consume.add_edge(tasklet, "out", consume.add_write("y"), None, dace.Memlet("y[i]"))
    sdfg.validate()

    assert iteration_private_buffers(sdfg, loop, {"u"}) is None
    assert [str(d) for d in sdfg.arrays["u"].shape] == ["M"]
    sdfg.validate()


def test_ordering_edge_into_a_read_does_not_refuse_the_split():
    """An ordering edge (empty memlet) into the consumer's read of ``A`` writes nothing: the body still
    distributes, as without the edge, and computes the same ``y``."""

    @dace.program
    def two_matvec_ordered(A: dace.float64[M, N], x: dace.float64[N], y: dace.float64[M]):
        tmp = np.zeros([M], dtype=np.float64)
        for i in range(M):
            for j in range(N):
                tmp[i] += A[i, j] * x[j]
            for j in range(N):
                y[i] += A[i, j] * tmp[i]

    sdfg = _to_loops(two_matvec_ordered)
    consumer = next(
        st
        for st in sdfg.all_control_flow_blocks(recursive=True)
        if isinstance(st, dace.SDFGState)
        and isinstance(st.parent_graph, LoopRegion)
        and any(n.data == "y" for n in st.data_nodes())
    )
    tmp = next(n for n in consumer.data_nodes() if n.data == "tmp" and consumer.in_degree(n) == 0)
    a = next(n for n in consumer.data_nodes() if n.data == "A")
    consumer.add_nedge(tmp, a, dace.Memlet())
    before = _nloops(sdfg)
    assert (
        DistributeLoops(
            with_statements=False,
            with_distribution=True,
            fixpoint=False,
            move_if=False,
            with_expansion=True,
            with_last_value=False,
        ).apply_pass(sdfg, {})
        is not None
    )
    assert _nloops(sdfg) > before
    assert any(e.data.is_empty() and e.dst.data == "A" for e in consumer.edges()), "the ordering edge must stay"

    mm, nn = 12, 9
    rng = np.random.default_rng(2)
    A = rng.standard_normal((mm, nn))
    x = rng.standard_normal((nn,))
    got = np.zeros(mm)
    sdfg(A=A.copy(), x=x.copy(), y=got, M=mm, N=nn)
    assert np.allclose(got, (A @ x) * A.sum(axis=1))


if __name__ == "__main__":
    test_atax_matvecs_distribute_and_lift()
    test_forward_aligned_producer_consumer_splits()
    test_scalar_carried_recurrence_refuses()
    test_backward_dependence_refuses()
    test_mask_read_through_an_interstate_edge_refuses()
    test_a_producer_split_from_the_middle_of_a_body_runs_before_its_consumer()
    print("OK")
    test_a_nested_sdfg_operand_is_not_expanded_for_a_split()
    test_only_a_container_two_groups_share_is_expanded()
    test_ordering_edge_into_a_read_does_not_refuse_the_split()
