# Copyright 2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The contraction spellings of QE kernels lift to ``Einsum`` nodes: an operand read at a fixed coordinate (cegterg's
``vkb[current_k - 1, j, l]``), regterg's gamma-point overlap ``2 * (re(A) re(B)^T + im(A) im(B)^T) - re(A[:, 0])
re(B[:, 0])^T`` staged in a scalar, and vexx's ``add_nlxx_pot`` GEMV whose terms a guard on the coefficient skips."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MPI4PY_RC_INITIALIZE", "0")
os.environ.setdefault("OMPI_MCA_pml", "ob1")
os.environ.setdefault("OMPI_MCA_btl", "self,vader")
os.environ.setdefault("UCX_VFS_ENABLE", "n")

import numpy as np

import dace
from dace import subsets, symbolic
from dace.libraries.blas.nodes.einsum import Einsum
from dace.memlet import Memlet
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.passes.canonicalize.forward_to_element import ForwardToElement
from dace.transformation.passes.canonicalize.idiom_recognition.lift_contractions import LiftContractions
from dace.transformation.passes.canonicalize.idiom_recognition.masked import MaskGuards
from dace.transformation.passes.canonicalize.pipeline import canonicalize

N = dace.symbol("N")
M = dace.symbol("M")
P = dace.symbol("P")
K = dace.symbol("K")
NAT = dace.symbol("NAT")
NT = dace.symbol("NT")


@dace.program
def fixed_coordinate_overlap(X: dace.complex128[N, M], V: dace.complex128[P, N, M], C: dace.complex128[N, N]):
    for i in range(N):
        for j in range(N):
            for l in range(M):
                C[i, j] += X[i, l] * np.conj(V[K - 1, j, l])


@dace.program
def part_overlap(A: dace.complex128[N, M], B: dace.complex128[N, M], C: dace.float64[N, N]):
    for i in range(N):
        for j in range(N):
            for l in range(M):
                C[i, j] += np.real(A[i, l]) * np.real(B[j, l]) + np.imag(A[i, l]) * np.imag(B[j, l])


@dace.program
def gamma_overlap(A: dace.complex128[N, M], B: dace.complex128[N, M], C: dace.float64[N, N]):
    for i in range(N):
        for j in range(N):
            acc = 0.0
            for l in range(M):
                acc = acc + (np.real(A[i, l]) * np.real(B[j, l]) + np.imag(A[i, l]) * np.imag(B[j, l]))
            C[i, j] = 2.0 * acc - np.real(A[i, 0]) * np.real(B[j, 0])


@dace.program
def overlap_corrected_by_its_input(A: dace.float64[N, M], B: dace.float64[N, M], C: dace.float64[N, N]):
    for i in range(N):
        for j in range(N):
            acc = 0.0
            for l in range(M):
                acc = acc + A[i, l] * B[j, l]
                B[j, 0] = 1.0
            C[i, j] = 2.0 * acc - B[j, 0]


@dace.program
def guarded_gemv(y: dace.complex128[N], X: dace.complex128[N, K], c: dace.complex128[K], eps: dace.float64):
    for k in range(K):
        if abs(c[k]) >= eps:
            for i in range(N):
                y[i] = y[i] - 0.5 * c[k] * X[i, k]


@dace.program
def guarded_gemv_by_column(
    y: dace.complex128[N], X: dace.complex128[N, K], c: dace.complex128[2, K], eps: dace.float64
):
    for k in range(K):
        if abs(c[1, k]) >= eps:
            for i in range(N):
                y[i] = y[i] - 0.5 * c[1, k] * X[i, k]


@dace.program
def guarded_sum(y: dace.complex128[N], X: dace.complex128[N, K], c: dace.complex128[K], eps: dace.float64):
    for k in range(K):
        if abs(c[k]) >= eps:
            for i in range(N):
                y[i] = y[i] + X[i, k]


@dace.program
def nlxx_pot(
    hpsi: dace.complex128[N],
    vkb: dace.complex128[N, K],
    deexx: dace.complex128[K],
    ofsbeta: dace.int64[NAT],
    ityp: dace.int64[NAT],
    nh: dace.int64[NT],
    gamma_only: dace.int64,
    eps: dace.float64,
):
    for nt in range(NT):
        for na in range(NAT):
            if ityp[na] == nt:
                for ih in range(nh[nt]):
                    ikb = ofsbeta[na] + ih
                    if abs(deexx[ikb]) >= eps:
                        if gamma_only != 0:
                            for ig in range(N):
                                hpsi[ig] = hpsi[ig] - deexx[ikb].real * (0.5 * vkb[ig, ikb])
                        else:
                            for ig in range(N):
                                hpsi[ig] = hpsi[ig] - deexx[ikb] * (0.5 * vkb[ig, ikb])


def point(data: str, *index: str) -> Memlet:
    """One element; a memlet string cannot spell an index holding a subscript (``ofsbeta[0]``)."""
    return Memlet(data=data, subset=subsets.Range([(symbolic.pystr_to_symbolic(i),) * 2 + (1,) for i in index]))


def fortran_nlxx_pot() -> dace.SDFG:
    """The form the Fortran frontend gives ``add_nlxx_pot``: 1-based loops, one fused update tasklet, ``exxalfa``
    staged in a transient scalar, and the guard symbol assigned on the edge from an empty state."""
    sdfg = dace.SDFG("fortran_nlxx_pot")
    sdfg.add_array("hpsi", [N], dace.complex128)
    sdfg.add_array("vkb", [N, K], dace.complex128)
    sdfg.add_array("deexx", [K], dace.complex128)
    sdfg.add_array("ofsbeta", [1], dace.int64)
    sdfg.add_scalar("exxalfa", dace.float64)
    sdfg.add_scalar("alfa", dace.float64, transient=True)
    sdfg.add_symbol("NH", dace.int64)
    sdfg.add_symbol("guard", dace.bool_)
    init = sdfg.add_state("init", is_start_block=True)
    init.add_edge(init.add_read("exxalfa"), None, init.add_write("alfa"), None, Memlet("exxalfa[0]"))
    outer = LoopRegion("ih_loop", "ih < NH + 1", "ih", "ih = 1", "ih = ih + 1")
    sdfg.add_node(outer)
    sdfg.add_edge(init, outer, dace.InterstateEdge())
    prep = outer.add_state("prep", is_start_block=True)
    cond = ConditionalBlock("deexx_guard")
    outer.add_node(cond)
    outer.add_edge(prep, cond, dace.InterstateEdge(assignments={"guard": "(Abs(deexx[ih + ofsbeta[0] - 1]) >= 1e-08)"}))
    branch = ControlFlowRegion("deexx_guard_body", sdfg=sdfg)
    cond.add_branch(CodeBlock("guard"), branch)
    inner = LoopRegion("ig_loop", "ig < N + 1", "ig", "ig = 1", "ig = ig + 1")
    branch.add_node(inner, is_start_block=True)
    body = inner.add_state("update", is_start_block=True)
    task = body.add_tasklet(
        "update", {"y": None, "d": None, "a": None, "v": None}, {"out": None}, "out = (y - ((d * a) * v))"
    )
    body.add_edge(body.add_read("hpsi"), None, task, "y", Memlet("hpsi[ig - 1]"))
    body.add_edge(body.add_read("deexx"), None, task, "d", point("deexx", "ih + ofsbeta[0] - 1"))
    body.add_edge(body.add_read("alfa"), None, task, "a", Memlet("alfa[0]"))
    body.add_edge(body.add_read("vkb"), None, task, "v", point("vkb", "ig - 1", "ih + ofsbeta[0] - 1"))
    body.add_edge(task, "out", body.add_write("hpsi"), None, Memlet("hpsi[ig - 1]"))
    return sdfg


def complex_operands(n: int, m: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    return tuple(rng.standard_normal((n, m)) + 1j * rng.standard_normal((n, m)) for part in range(2))


def einsums(sdfg: dace.SDFG) -> list[Einsum]:
    return [n for n, owner in sdfg.all_nodes_recursive() if isinstance(n, Einsum)]


def gamma_reference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return 2 * (a.real @ b.real.T + a.imag @ b.imag.T) - np.outer(a[:, 0].real, b[:, 0].real)


def test_an_operand_read_at_a_fixed_coordinate_lifts():
    sdfg = fixed_coordinate_overlap.to_sdfg(simplify=True)
    assert LiftContractions().apply_pass(sdfg, {}) == 1
    assert len(einsums(sdfg)) == 1
    n, m, p, k = 4, 6, 3, 2
    x, other = complex_operands(n, m)
    rng = np.random.default_rng(1)
    v = rng.standard_normal((p, n, m)) + 1j * rng.standard_normal((p, n, m))
    c = np.ones((n, n), dtype=np.complex128)
    sdfg(X=x, V=v, C=c, N=n, M=m, P=p, K=k)
    assert np.allclose(c, 1 + x @ np.conj(v[k - 1]).T, rtol=1e-13, atol=1e-13)


def test_a_sum_of_part_products_lifts_to_one_einsum_per_product():
    sdfg = part_overlap.to_sdfg(simplify=True)
    assert LiftContractions().apply_pass(sdfg, {}) == 1
    lifted = einsums(sdfg)
    assert len(lifted) == 2 and all(e.einsum_str == "ij,kj->ik" for e in lifted)
    assert not any(isinstance(r, LoopRegion) for r in sdfg.all_control_flow_regions(recursive=True))
    n, m = 5, 7
    a, b = complex_operands(n, m)
    c = np.ones((n, n))
    sdfg(A=a, B=b, C=c, N=n, M=m)
    assert np.allclose(c, 1 + a.real @ b.real.T + a.imag @ b.imag.T, rtol=1e-13, atol=1e-13)


def test_an_affine_copy_out_accumulates_into_its_element():
    sdfg = gamma_overlap.to_sdfg(simplify=True)
    assert ForwardToElement().apply_pass(sdfg, {}) == 1
    n, m = 5, 7
    a, b = complex_operands(n, m)
    c = np.zeros((n, n))
    sdfg(A=a, B=b, C=c, N=n, M=m)
    assert np.allclose(c, gamma_reference(a, b), rtol=1e-13, atol=1e-13)


def test_an_affine_copy_out_reading_what_the_loop_writes_stays():
    sdfg = overlap_corrected_by_its_input.to_sdfg(simplify=True)
    assert ForwardToElement().apply_pass(sdfg, {}) is None


def test_the_gamma_point_overlap_canonicalizes_to_two_einsums():
    sdfg = gamma_overlap.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    assert len(einsums(sdfg)) == 2
    n, m = 5, 7
    a, b = complex_operands(n, m)
    c = np.zeros((n, n))
    sdfg(A=a, B=b, C=c, N=n, M=m)
    assert np.allclose(c, gamma_reference(a, b), rtol=1e-13, atol=1e-13)


def guarded_operands(n: int, k: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(2)
    x = rng.standard_normal((n, k)) + 1j * rng.standard_normal((n, k))
    c = rng.standard_normal(k) + 1j * rng.standard_normal(k)
    c[1] = 1e-12  # below the threshold: its terms are skipped
    return x, c


def test_a_guard_on_the_coefficient_becomes_a_masked_gemv():
    sdfg = guarded_gemv.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    assert len(einsums(sdfg)) == 1
    n, k = 6, 5
    x, c = guarded_operands(n, k)
    y = np.ones(n, dtype=np.complex128)
    sdfg(y=y, X=x, c=c, eps=1e-8, N=n, K=k)
    assert np.allclose(y, 1 - 0.5 * x @ np.where(np.abs(c) >= 1e-8, c, 0), rtol=1e-13, atol=1e-13)


def test_a_guard_on_a_value_that_is_no_factor_stays():
    sdfg = guarded_sum.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu", stages=["ingest", "normalize_statements"])  # the form the lift stage sees
    assert MaskGuards().apply_pass(sdfg, {}) is None
    sdfg = guarded_gemv.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu", stages=["ingest", "normalize_statements"])
    assert MaskGuards().apply_pass(sdfg, {}) == 1


# Reproducer: The masked-reduction row kept a copy's destination subset on the masked read (CloudSC zqx, ault 926864)
def test_a_coefficient_copied_into_a_scalar_is_masked_on_its_copy():
    sdfg = guarded_gemv_by_column.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu", stages=["ingest", "normalize_statements"])
    branch = next(b for b in sdfg.all_control_flow_blocks(recursive=True) if isinstance(b, ConditionalBlock))
    state, read = next(
        (s, e)
        for s in branch.all_control_flow_blocks(recursive=True)
        if isinstance(s, dace.SDFGState)
        for e in s.edges()
        if e.data.data == "c"
    )
    inner = state.sdfg
    inner.add_scalar("c_copy", inner.arrays["c"].dtype, transient=True)
    copy_node = state.add_access("c_copy")
    # CloudSC: the coefficient element reaches the product through a copy into a local scalar
    state.add_edge(
        read.src,
        read.src_conn,
        copy_node,
        None,
        Memlet(data="c", subset=read.data.subset, other_subset=subsets.Range.from_string("0")),
    )
    state.add_edge(copy_node, None, read.dst, read.dst_conn, Memlet("c_copy[0]"))
    state.remove_edge(read)
    sdfg.validate()
    assert MaskGuards().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    n, k = 6, 5
    x, c = guarded_operands(n, k)
    y = np.ones(n, dtype=np.complex128)
    sdfg(y=y, X=x, c=np.stack([np.zeros_like(c), c]), eps=1e-8, N=n, K=k)
    assert np.allclose(y, 1 - 0.5 * x @ np.where(np.abs(c) >= 1e-8, c, 0), rtol=1e-13, atol=1e-13)


# Reproducer: The masked-reduction row read an ordering edge into the stored array as a store (CloudSC, ault 926832)
def test_an_ordering_edge_into_the_stored_element_is_no_store():
    sdfg = guarded_gemv.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu", stages=["ingest", "normalize_statements"])
    branch = next(b for b in sdfg.all_control_flow_blocks(recursive=True) if isinstance(b, ConditionalBlock))
    state, store = next(
        (s, n)
        for s in branch.all_control_flow_blocks(recursive=True)
        if isinstance(s, dace.SDFGState)
        for n in s.data_nodes()
        if n.data == "y" and s.in_degree(n)
    )
    read = next(n for n in state.data_nodes() if n.data == "X")
    state.add_edge(read, None, store, None, Memlet())  # CloudSC: an ordering edge into a stored array
    assert MaskGuards().apply_pass(sdfg, {}) == 1


def test_the_nonlocal_exchange_potential_lifts_under_its_invariant_branch():
    sdfg = nlxx_pot.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    assert len(einsums(sdfg)) == 1  # the complex branch; the gamma branch keeps a hoisted real part
    n, k = 7, 7
    x, d = guarded_operands(n, k)
    nh, ityp, ofsbeta = np.array([2, 3]), np.array([0, 1, 0]), np.array([0, 2, 5])
    for gamma_only in (0, 1):
        y = np.ones(n, dtype=np.complex128)
        sdfg(
            hpsi=y,
            vkb=x,
            deexx=d,
            ofsbeta=ofsbeta,
            ityp=ityp,
            nh=nh,
            gamma_only=gamma_only,
            eps=1e-8,
            N=n,
            K=k,
            NAT=3,
            NT=2,
        )
        kept = np.where(np.abs(d) >= 1e-8, d.real if gamma_only else d, 0)
        assert np.allclose(y, 1 - 0.5 * x @ kept, rtol=1e-13, atol=1e-13)


# Reproducer: ``ityp[na] == nt`` was taken for loop-invariant while the inner loop rewrites its scalar, so the species
# loop became an OpenMP map around the gemv's unprotected ``hpsi = hpsi + ...`` (wrong values with 8 threads)
def test_a_loop_around_an_accumulating_einsum_is_no_parallel_map():
    sdfg = nlxx_pot.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    (einsum,) = einsums(sdfg)
    node, state = next((n, s) for n, s in sdfg.all_nodes_recursive() if n is einsum)
    while state is not None:
        assert state.entry_node(node) is None, "the einsum updates hpsi in place, so its iterations conflict"
        node = state.sdfg.parent_nsdfg_node
        state = state.sdfg.parent


def test_the_fortran_nonlocal_exchange_potential_lifts_to_a_masked_gemv():
    sdfg = fortran_nlxx_pot()
    assert MaskGuards().apply_pass(sdfg, {}) == 1
    assert LiftContractions().apply_pass(sdfg, {}) == 1
    assert len(einsums(sdfg)) == 1
    n, k, nh = 6, 7, 4
    x, d = guarded_operands(n, k)
    offset = np.array([1], dtype=np.int64)  # covers deexx[1], which the guard skips
    y = np.ones(n, dtype=np.complex128)
    sdfg(hpsi=y, vkb=x, deexx=d, ofsbeta=offset, exxalfa=0.5, N=n, K=k, NH=nh)
    coeff = np.zeros(k, dtype=np.complex128)
    coeff[1 : 1 + nh] = np.where(np.abs(d[1 : 1 + nh]) >= 1e-8, d[1 : 1 + nh], 0)
    assert np.allclose(y, 1 - 0.5 * x @ coeff, rtol=1e-13, atol=1e-13)


if __name__ == "__main__":
    test_an_operand_read_at_a_fixed_coordinate_lifts()
    test_a_sum_of_part_products_lifts_to_one_einsum_per_product()
    test_an_affine_copy_out_accumulates_into_its_element()
    test_an_affine_copy_out_reading_what_the_loop_writes_stays()
    test_the_gamma_point_overlap_canonicalizes_to_two_einsums()
    test_a_guard_on_the_coefficient_becomes_a_masked_gemv()
    test_a_guard_on_a_value_that_is_no_factor_stays()
    test_the_nonlocal_exchange_potential_lifts_under_its_invariant_branch()
    test_a_loop_around_an_accumulating_einsum_is_no_parallel_map()
    test_the_fortran_nonlocal_exchange_potential_lifts_to_a_masked_gemv()
    test_an_ordering_edge_into_the_stored_element_is_no_store()
    test_a_coefficient_copied_into_a_scalar_is_masked_on_its_copy()
