# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The VersionUnderConstraintPremises pass: specialize a symbolic-stride loop into
``if cond: parallel-Map else: sequential-loop``.

A symbolic-stride write is data-parallel iff its stride coefficient is nonzero. The
pass replaces the loop with a two-way conditional: true branch (guard ``coeff != 0``)
= loop lifted to a plain WCR-free Map, else branch = original sequential loop -- a
violating value still computes on the fallback, never a trap. Two write shapes qualify:
an in-place update (``a[i*inc] = 0.5 * a[i*inc] + b[i]``) and the injective store
(``dst[i*S] = src[i]*scale``, TSVC-2.5 ``ext_strided_store_ssym``). A loop-carried
recurrence (array read at a *different* subset) is excluded. A sum (TSVC ``s171``,
``a[i*inc] = a[i*inc] + b[i]``) takes the same condition, with a reduction on the other arm: its atomic map is right for
every stride but several times slower than the plain map.
"""

import os

os.environ.setdefault("MPI4PY_RC_INITIALIZE", "0")
os.environ.setdefault("OMPI_MCA_pml", "ob1")
os.environ.setdefault("OMPI_MCA_btl", "self,vader")
os.environ.setdefault("UCX_VFS_ENABLE", "n")

from unittest import mock

import numpy as np

import dace
from dace import Memlet
from dace.libraries.standard.nodes.reduce import Reduce
from dace.sdfg import nodes, propagation
from dace.sdfg.state import ConditionalBlock, LoopRegion
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.parallelization import parallelize_loops
from dace.transformation.passes.parallelization.contracts import versioning
from dace.transformation.passes.parallelization.contracts.under_constraint import (
    nondecreasing_check,
    symbolic_stride_condition,
)
from dace.transformation.passes.parallelization.contracts.versioning import VersionUnderConstraintPremises

N = dace.symbol("N")
S = dace.symbol("S")


@dace.program
def affine_stride_rmw(a: dace.float64[N], b: dace.float64[N], inc: dace.int64):
    for i in range(N):
        a[i * inc] = a[i * inc] + b[i]


@dace.program
def scaled_stride_rmw(a: dace.float64[N], b: dace.float64[N], inc: dace.int64):
    for i in range(N):
        a[i * inc] = 0.5 * a[i * inc] + b[i]


@dace.program
def symbolic_stride_store(src: dace.float64[N], dst: dace.float64[S * N], scale: dace.float64):
    """Plain symbolic-stride store ``dst[i*S] = src[i]*scale`` (TSVC-2.5
    ``ext_strided_store_ssym``): injective (data-parallel) iff ``S != 0``. Not RMW;
    ``dst`` written, never read."""
    for i in range(N):
        dst[i * S] = src[i] * scale


def constraint_pass():
    return VersionUnderConstraintPremises()


def has_map(region):
    return any(isinstance(n, nodes.MapEntry) for n, _ in region.all_nodes_recursive())


def sequential_loops(region):
    return [r for r in region.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion) and r.loop_variable]


def specialize_conditional(sdfg):
    """The single ``if cond: parallel else: sequential`` conditional this pass emits, as
    ``(condition_string, parallel_region, sequential_region)``. First branch holds a Map;
    else branch (condition ``None``) keeps a sequential loop."""
    cbs = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ConditionalBlock)]
    assert len(cbs) == 1, f"expected exactly one specialization conditional, got {len(cbs)}"
    branches = cbs[0].branches
    assert len(branches) == 2, f"expected an if/else (2 branches), got {len(branches)}"
    (cond, par_region), (else_cond, seq_region) = branches
    assert cond is not None and else_cond is None, "branches must be (cond -> parallel, else -> sequential)"
    return cond.as_string, par_region, seq_region


def single_state_stride_loop(read_subset):
    """One-state ``for i`` loop writing ``a[S*i]`` and (when ``read_subset`` given)
    reading ``a[read_subset]`` -- minimal fixture for
    ``symbolic_stride_condition``.

    ``read_subset=None`` = plain store, ``'S*i'`` = in-place RMW, ``'S*i - 1'`` =
    loop-carried recurrence. The matcher is ``symbolic_stride_condition``.
    """
    sdfg = dace.SDFG("stride_loop_single_state_stride_loop")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("b", [N], dace.float64)
    loop = LoopRegion("L", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    st = loop.add_state("body", is_start_block=True)
    write = st.add_write("a")
    if read_subset is None:
        src = st.add_read("b")
        tasklet = st.add_tasklet("w", {"r"}, {"o"}, "o = r")
        st.add_edge(src, None, tasklet, "r", Memlet("b[i]"))
    else:
        src = st.add_read("a")
        tasklet = st.add_tasklet("w", {"r"}, {"o"}, "o = r + 1")
        st.add_edge(src, None, tasklet, "r", Memlet(f"a[{read_subset}]"))
    st.add_edge(tasklet, "o", write, None, Memlet("a[S*i]"))
    return sdfg, loop


# Reproducer: Canonicalization + vectorization: Symm BLAS lift, WCR nested-reduction fix, pow/ipow cleanup (9b80c9ac52)
def test_symbolic_stride_specializes_if_par_else_seq():
    sdfg = scaled_stride_rmw.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)

    cond, par_region, seq_region = specialize_conditional(sdfg)
    assert "inc" in cond and "!= 0" in cond, f"true branch must be guarded by inc != 0: {cond!r}"
    assert has_map(par_region), "the inc != 0 branch must be the loop lifted to a Map"
    assert sequential_loops(seq_region), "at inc == 0 every iteration updates a[0], in order"
    assert all(e.data.wcr is None for s in par_region.states() for e in s.edges()), (
        "the parallel-branch Map must carry no WCR"
    )


def test_value_preserving_scaled_update_at_every_stride():
    n = 16
    rng = np.random.default_rng(2)
    a0, b = rng.standard_normal(n), rng.standard_normal(n)
    sdfg = scaled_stride_rmw.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    for inc in (0, 1):
        got, exp = a0.copy(), a0.copy()
        sdfg(a=got, b=b, inc=inc, N=n)
        for i in range(n):
            exp[i * inc] = 0.5 * exp[i * inc] + b[i]
        assert np.allclose(got, exp), f"value mismatch at inc={inc}"


def test_a_strided_sum_is_versioned_on_its_stride():
    sdfg = affine_stride_rmw.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)

    cond, par_region, else_region = specialize_conditional(sdfg)
    assert "inc" in cond and "!= 0" in cond, f"true branch must be guarded by inc != 0: {cond!r}"
    assert has_map(par_region), "the inc != 0 branch must be the loop lifted to a Map"
    assert all(e.data.wcr is None for s in par_region.states() for e in s.edges()), "a plain map vectorizes"
    reduces = [n for n, parent in else_region.all_nodes_recursive() if isinstance(n, Reduce)]
    assert reduces, "the inc == 0 branch of a sum is a parallel Reduce"
    assert not sequential_loops(sdfg)


def test_value_preserving_under_zero_stride_reduction():
    """At ``inc == 0``, ``a[i * inc] += b[i]`` sums ``b`` into ``a[0]``."""
    n = 64
    rng = np.random.default_rng(1)
    a0, b = rng.standard_normal(n), rng.standard_normal(n)
    sdfg = affine_stride_rmw.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    got = a0.copy()
    sdfg(a=got, b=b, inc=0, N=n)
    exp = a0.copy()
    exp[0] += float(np.sum(b))
    assert np.allclose(got, exp), "value mismatch at inc=0 reduction arm"


# Reproducer: fix(vectorize): TSVC corpus 567->570 passing, 0 failures (multidim C++ ABI + reroll/guards... (4f8076186d)
def test_value_preserving_under_nonzero_stride():
    # inc=1 keeps every i*inc in bounds (the realistic stride); the parallel Map
    # under the trap guard must reproduce the sequential in-place update.
    n = 64
    inc = 1
    rng = np.random.default_rng(0)
    a0, b = rng.standard_normal(n), rng.standard_normal(n)
    sdfg = affine_stride_rmw.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    got = a0.copy()
    sdfg(a=got, b=b, inc=inc, N=n)
    exp = a0 + b  # a[i*1] = a[i] + b[i] for all i
    assert np.allclose(got, exp), "value mismatch at inc=1"


# Reproducer: Canonicalization + vectorization: Symm BLAS lift, WCR nested-reduction fix, pow/ipow cleanup (9b80c9ac52)
def test_symbolic_stride_condition_matches_store_and_rmw_excludes_recurrence():
    """The structural matcher admits an injective symbolic-stride write -- a plain
    store *or* a same-subset read-modify-write -- and refuses a loop-carried
    recurrence (the array read at a subset other than the one written)."""
    store_sdfg, store_loop = single_state_stride_loop(read_subset=None)
    assert symbolic_stride_condition(store_loop, store_sdfg) == "(S) != 0", (
        "a plain symbolic-stride store is parallel iff S != 0"
    )

    rmw_sdfg, rmw_loop = single_state_stride_loop(read_subset="S*i")
    assert symbolic_stride_condition(rmw_loop, rmw_sdfg) == "(S) != 0", (
        "a same-subset read-modify-write (s171) is parallel iff S != 0"
    )

    rec_sdfg, rec_loop = single_state_stride_loop(read_subset="S*i - 1")
    assert symbolic_stride_condition(rec_loop, rec_sdfg) is None, (
        "a loop-carried recurrence (read at a different subset) must be excluded"
    )


@dace.program
def strided_store_and_other_write(a: dace.float64[N], last: dace.float64[N], b: dace.float64[N]):
    for i in range(N):
        a[i * S] = b[i]
        last[0] = b[i]


@dace.program
def two_strided_stores(a: dace.float64[N], b: dace.float64[N], d: dace.float64[N]):
    for i in range(N):
        a[i * S] = b[i]
        a[i * S + 1] = d[i]


@dace.program
def strided_store_at_loaded_offset(a: dace.float64[N], off: dace.int64[N], b: dace.float64[N]):
    for i in range(N):
        a[i * S + off[i]] = b[i]


@dace.program
def strided_store_over_inner_loop(a: dace.float64[N], b: dace.float64[N, N]):
    for i in range(N):
        for j in range(N):
            a[i * S + j] = b[i, j]


def test_constraint_answers_only_for_its_strided_write():
    """``S != 0`` makes ``a[S*i]`` injective; it says nothing of ``last[0]``, nor of ``a[S*i + 1]`` at ``S == 1``,
    nor of ``a[S*i + off[i]]`` or ``a[S*i + j]``, whose offset moves within the loop."""
    for program in (
        strided_store_and_other_write,
        two_strided_stores,
        strided_store_at_loaded_offset,
        strided_store_over_inner_loop,
    ):
        sdfg = program.to_sdfg(simplify=True)
        constraint_pass().apply_pass(sdfg, {})
        assert not has_map(sdfg), f"{program.name}: the constraint does not cover this conflict"


# Reproducer: Canonicalization + vectorization: Symm BLAS lift, WCR nested-reduction fix, pow/ipow cleanup (9b80c9ac52)
def test_symbolic_stride_store_specializes_if_par_else_seq():
    sdfg = symbolic_stride_store.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)

    cond, par_region, seq_region = specialize_conditional(sdfg)
    assert "S" in cond and "!= 0" in cond, f"true branch must be guarded by S != 0: {cond!r}"
    assert has_map(par_region), "the S != 0 branch must lift the store to a Map"
    assert sequential_loops(seq_region), "the else branch must keep the original sequential loop"
    assert all(l.pinned_by for l in sequential_loops(seq_region))
    assert all(e.data.wcr is None for s in par_region.states() for e in s.edges()), (
        "the parallel-branch Map must carry no WCR"
    )


def test_value_preserving_symbolic_stride_store():
    # S=3 keeps every i*S in bounds of dst[S*N]; the guarded parallel Map must
    # reproduce the sequential strided store bit-for-bit.
    n, s = 32, 3
    rng = np.random.default_rng(7)
    src = rng.standard_normal(n)
    scale = float(rng.standard_normal())
    sdfg = symbolic_stride_store.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    dst = np.zeros(s * n)
    sdfg(src=src, dst=dst, scale=scale, N=n, S=s)
    exp = np.zeros(s * n)
    exp[::s] = src * scale
    assert np.allclose(dst, exp), "value mismatch on the symbolic-stride store"


def test_guarded_region_counts_as_parallel():
    """The ``if cond: par else: seq`` guard pins its fallback loop, and the fallback of a sum is a reduction, so
    neither leaves a sequential loop that is not pinned."""
    store_sdfg = symbolic_stride_store.to_sdfg(simplify=True)
    canonicalize(store_sdfg, validate=True)
    store_loops = sequential_loops(store_sdfg)
    assert any(loop.pinned_by for loop in store_loops), "the plain-store fallback loop must be pinned"
    assert not [loop for loop in store_loops if not loop.pinned_by]
    assert has_map(store_sdfg), "the parallel-branch Map must be present"

    rmw_sdfg = affine_stride_rmw.to_sdfg(simplify=True)
    canonicalize(rmw_sdfg, validate=True)
    assert not sequential_loops(rmw_sdfg), "s171 is a map or a reduction for every stride"
    assert has_map(rmw_sdfg)


def test_nondecreasing_check_tolerates_kernel_arrays_named_like_connectors():
    """Reproducer: grouped_gemm and ragged_hstu_attention own an array ``out``; the monotone-offsets
    guard named its tasklet connectors ``out``/``lo``/``hi`` and failed validation."""
    sdfg = dace.SDFG("descents_name_clash")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("offsets", [N + 1], dace.int64)
    for name in ("out", "lo", "hi"):
        sdfg.add_array(name, [N], dace.float64)
    loop = LoopRegion("seg", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    copy = body.add_tasklet("copy", {"__a": None, "__b": None}, {"__o": None}, "__o = __a + __b")
    body.add_edge(body.add_read("lo"), None, copy, "__a", Memlet("lo[i]"))
    body.add_edge(body.add_read("hi"), None, copy, "__b", Memlet("hi[i]"))
    body.add_edge(copy, "__o", body.add_write("out"), None, Memlet("out[i]"))
    count = nondecreasing_check(sdfg, loop, "offsets", "0", "N")
    done = sdfg.add_state_after(loop, "done")
    sdfg.add_array("descents", [1], dace.int64)
    write = done.add_tasklet("store", {}, {"__c": None}, f"__c = {count}")
    done.add_edge(write, "__c", done.add_write("descents"), None, Memlet("descents[0]"))
    sdfg.validate()
    n = 8
    offsets = np.array([0, 2, 4, 3, 5, 6, 6, 1, 9], dtype=np.int64)
    out, lo, hi = np.zeros(n), np.arange(n, dtype=np.float64), np.ones(n)
    descents = np.zeros(1, dtype=np.int64)
    sdfg(offsets=offsets, out=out, lo=lo, hi=hi, descents=descents, N=n)
    assert descents[0] == 2, "two positions where offsets decreases"
    assert np.allclose(out, lo + hi)


@dace.program
def three_stride_stores(a: dace.float64[N], x: dace.float64[S * N], y: dace.float64[S * N], z: dace.float64[S * N]):
    for i in range(N):
        x[i * S] = a[i]
    for i in range(N):
        y[i * S] = 2 * a[i]
    for i in range(N):
        z[i * S] = 3 * a[i]


def test_the_pass_propagates_once_for_all_loops_it_versions():
    """A propagation walks the whole program, and ran after every versioned loop: a third of fv3_dycore's transform."""
    sdfg = three_stride_stores.to_sdfg(simplify=True)
    whole = mock.Mock(wraps=propagation.propagate_memlets_sdfg)
    with (
        mock.patch.object(versioning, "propagate_memlets_sdfg", whole, create=True),
        mock.patch.object(parallelize_loops, "propagate_memlets_sdfg", whole),
    ):
        assert constraint_pass().apply_pass(sdfg, {}) == 3
    # At most: the lifted loops may propagate on their own
    assert whole.call_count <= 1
    sdfg.validate()
    n = 9
    a = np.arange(1.0, n + 1)
    for stride in (1, 2):
        x, y, z = (np.zeros(n * stride) for _ in range(3))
        sdfg(a=a, x=x, y=y, z=z, N=n, S=stride)
        assert all(np.array_equal(out[::stride], factor * a) for factor, out in ((1, x), (2, y), (3, z)))


if __name__ == "__main__":
    test_the_pass_propagates_once_for_all_loops_it_versions()
    test_symbolic_stride_specializes_if_par_else_seq()
    test_value_preserving_scaled_update_at_every_stride()
    test_a_strided_sum_is_one_wcr_map_without_a_condition()
    test_value_preserving_under_zero_stride_reduction()
    test_value_preserving_under_nonzero_stride()
    test_symbolic_stride_condition_matches_store_and_rmw_excludes_recurrence()
    test_constraint_answers_only_for_its_strided_write()
    test_symbolic_stride_store_specializes_if_par_else_seq()
    test_value_preserving_symbolic_stride_store()
    test_guarded_region_counts_as_parallel()
    test_nondecreasing_check_tolerates_kernel_arrays_named_like_connectors()
