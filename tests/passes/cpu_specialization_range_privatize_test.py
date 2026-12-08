# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""``RangePrivatizeScatterReductions``: a parallel scatter ``out[f(i, idx)] (op)= v`` keeps a private copy of only
the rows its thread's chunk writes, instead of an OpenMP ``reduction(op:out[0:M])`` copy of all of ``out``.

Each test runs canonicalize + finalize for the CPU and asserts the emitted shape (the pre-pass and private span,
no array-section clause) and the values against numpy. The scatter maps run on a fixed team of four threads, so
the combine of overlapping spans and the atomic fallback run even when the suite pins one OpenMP thread.
"""

import ctypes
import os

import numpy as np
import pytest

import dace
from dace import nodes
from dace.config import set_temporary
from dace.frontend import operations
from dace.transformation.passes.canonicalize.finalize import finalize_for_target
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.cpu_specialization.range_privatize_scatter_reductions import (
    RangePrivatizeScatterReductions,
    range_private_accumulators,
)

N = dace.symbol("N", dace.int64, positive=True)
M = dace.symbol("M", dace.int64, positive=True)
T = dace.symbol("T", dace.int64, positive=True)
K = dace.symbol("K", dace.int64, positive=True)
L = dace.symbol("L", dace.int64)

NV, MV, THREADS = 4099, 61, 4


@dace.program
def scatter_sum(idx: dace.int64[N], val: dace.float64[N], out: dace.float64[M]):
    for i in dace.map[0:N]:
        out[idx[i]] += val[i]


@dace.program
def scatter_any_length(idx: dace.int64[L], val: dace.float64[L], out: dace.float64[M]):
    for i in dace.map[0:L]:
        out[idx[i]] += val[i]


@dace.program
def scatter_complex_sum(idx: dace.int64[N], val: dace.complex128[N], out: dace.complex128[M]):
    for i in dace.map[0:N]:
        out[idx[i]] += val[i]


@dace.program
def scatter_count(idx: dace.int64[N], out: dace.int64[M]):
    for i in dace.map[0:N]:
        out[idx[i]] += 1


@dace.program
def scatter_min(idx: dace.int64[N], val: dace.float64[N], out: dace.float64[M]):
    for i in dace.map[0:N]:
        out[idx[i]] = min(out[idx[i]], val[i])


@dace.program
def scatter_max(idx: dace.int64[N], val: dace.float64[N], out: dace.float64[M]):
    for i in dace.map[0:N]:
        out[idx[i]] = max(out[idx[i]], val[i])


@dace.program
def scatter_product(idx: dace.int64[N], val: dace.float64[N], out: dace.float64[M]):
    for i in dace.map[0:N]:
        out[idx[i]] *= val[i]


@dace.program
def scatter_bitwise(idx: dace.int64[N], bits: dace.int64[N], o: dace.int64[M], x: dace.int64[M], a: dace.int64[M]):
    for i in dace.map[0:N]:
        o[idx[i]] |= bits[i]
        x[idx[i]] ^= bits[i]
        a[idx[i]] &= bits[i]


@dace.program
def scatter_two_dtypes(idx: dace.int64[N], val: dace.float64[N], out: dace.float64[M], cnt: dace.int32[M]):
    for i in dace.map[0:N]:
        out[idx[i]] += val[i]
        cnt[idx[i]] += 1


@dace.program
def scatter_two_index_sets(
    a: dace.int64[N], b: dace.int64[N], val: dace.float64[N], out: dace.float64[M], cnt: dace.int64[M]
):
    for i in dace.map[0:N]:
        out[a[i]] += val[i]
        cnt[b[i]] += 1


@dace.program
def scatter_rows(idx: dace.int64[N], val: dace.float64[N, 3], out: dace.float64[M, 3]):
    for i in dace.map[0:N]:
        for c in range(3):
            out[idx[i], c] += val[i, c]


@dace.program
def scatter_corners(nodelist: dace.int64[N, 8], val: dace.float64[N, 8], out: dace.float64[M]):
    for e in dace.map[0:N]:
        for k in range(8):
            out[nodelist[e, k]] += val[e, k]


@dace.program
def scatter_in_time_loop(idx: dace.int64[N], val: dace.float64[N], out: dace.float64[M]):
    for t in range(T):
        for i in dace.map[0:N]:
            out[idx[i]] += val[i] * (t + 1)


@dace.program
def relax_with_nested_team_change(
    idx: dace.int64[N], val: dace.float64[N], out: dace.float64[M], w: dace.float64[N, M]
):
    for _ in range(T):
        for i in dace.map[0:N]:
            out[idx[i]] += val[i]
        val[:] = 0.5 * val + 0.001 * (w @ out)
        with dace.tasklet("CPP", side_effects=True):
            """
            omp_set_max_active_levels(1);
            """


@dace.program
def clamped_histogram(r: dace.float64[N], out: dace.int64[M]):
    for i in dace.map[0:N]:
        k = min(max(int(r[i] * M), 0), M - 1)
        out[k] += 1


@dace.program
def image_histogram(img: dace.int64[K, N], out: dace.int64[M]):
    for i, j in dace.map[0:K, 0:N]:
        out[img[i, j]] += 1


@dace.program
def scatter_hashed(idx: dace.int64[N], val: dace.float64[N], out: dace.float64[M]):
    for i in dace.map[0:N]:
        out[(idx[i] * 7 + 3) % M] += val[i]


@dace.program
def scatter_guarded(idx: dace.int64[N], val: dace.float64[N], out: dace.float64[M]):
    for i in dace.map[0:N]:
        if val[i] > 0.5:
            out[idx[i]] += val[i]


@dace.program
def csr_transpose_spmv(
    ptr: dace.int64[N + 1], col: dace.int64[4 * N], val: dace.float64[4 * N], x: dace.float64[N], out: dace.float64[M]
):
    for r in dace.map[0:N]:
        for k in range(ptr[r], ptr[r + 1]):
            out[col[k]] += val[k] * x[r]


@dace.program
def scatter_twice(idx: dace.int64[N], val: dace.float64[N], out: dace.float64[M]):
    for i in dace.map[0:N]:
        out[idx[i]] += val[i]
    for i in dace.map[0:N]:
        out[idx[i]] += 2 * val[i]


@dace.program
def scatter_own_row(idx: dace.int64[K, N], val: dace.float64[K, N], out: dace.float64[K, M]):
    for j in dace.map[0:K]:
        for i in dace.map[0:N]:
            out[j, idx[j, i]] += val[j, i]


@dace.program
def triangular_packed_scatter(bb: dace.float64[N, N], flat: dace.float64[N * N]):
    for i in range(N):
        k = (i + 1) * i // 2 + i
        for j in range(i, N):
            flat[k] = flat[k] + bb[j, i]
            k = k + j + 1


@dace.program
def elementwise_add(val: dace.float64[N], out: dace.float64[N]):
    for i in dace.map[0:N]:
        out[i] += val[i]


@dace.program
def scatter_block_loop(idx: dace.int64[N], val: dace.float64[N, K, K], out: dace.float64[M, K, K]):
    for k in range(N):
        for a in range(K):
            for b in range(K):
                out[idx[k], a, b] += val[k, a, b]


@dace.program
def scatter_and_total(idx: dace.int64[N], val: dace.float64[N], out: dace.float64[M], tot: dace.float64[4]):
    acc = np.zeros(4)
    for i in dace.map[0:N]:
        out[idx[i]] += val[i]
        acc[:] += val[i]
    tot[:] = acc * 2.0


@dace.program
def scatter_through_a_reshape(
    idx: dace.int64[K, 3], keep: dace.bool_[K, 3], val: dace.float64[3 * K], out: dace.float64[M + 1]
):
    flat = np.reshape(idx, [3 * K])
    ok = np.reshape(keep, [3 * K])
    pos = np.where(ok, flat, M)
    for i in dace.map[0 : 3 * K]:
        out[pos[i]] += val[i]


@dace.program
def gather_sum(idx: dace.int64[N], val: dace.float64[M], out: dace.float64[N]):
    for i in dace.map[0:N]:
        out[i] += val[idx[i]]


@dace.program
def scatter_relax_steps(idx: dace.int64[N], val: dace.float64[N], out: dace.float64[M], w: dace.float64[N, M]):
    for t in range(T):
        for i in dace.map[0:N]:
            out[idx[i]] += val[i]
        val[:] = 0.5 * val + 0.001 * (w @ out)


@dace.program
def scatter_moving_index(idx: dace.int64[N], val: dace.float64[N], out: dace.float64[M], w: dace.float64[N, M]):
    for t in range(T):
        for i in dace.map[0:N]:
            out[idx[i]] += val[i]
        val[:] = 0.5 * val + 0.001 * (w @ out)
        for i in dace.map[0:N]:
            idx[i] = (idx[i] + 7) % M


def _canonical(program) -> dace.SDFG:
    sdfg = program.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    finalize_for_target(sdfg, "cpu")
    return sdfg


def _marked_maps(sdfg: dace.SDFG) -> list[nodes.Map]:
    return [n.map for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry) and n.map.omp_range_privatize]


def _specialize(program, tag: str, threads: int = THREADS) -> tuple[dace.SDFG, str]:
    """``program`` specialized for the CPU, its range-privatized maps on ``threads`` threads, and its code."""
    sdfg = _canonical(program)
    for m in _marked_maps(sdfg):
        m.omp_num_threads = threads
    sdfg.name = f"{sdfg.name}_{tag}"
    sdfg.build_folder = os.path.join(sdfg.build_folder + f"_{os.getpid()}")
    with set_temporary("compiler", "cpu", "implementation", value="experimental_readable"):
        code = "\n".join(obj.clean_code for obj in sdfg.generate_code())
    return sdfg, code


def _assert_range_privatized(sdfg: dace.SDFG, code: str, *names: str, maps: int = 1) -> None:
    assert len(_marked_maps(sdfg)) == maps, "the scatter map must be range-privatized"
    for name in names or ("out",):
        assert f"__rp0_{name}.open(" in code, code
    assert "reduction(" not in code, "no thread may hold an array-section copy of the whole accumulator"


def _indices(pattern: str, shape, m: int) -> np.ndarray:
    rng = np.random.default_rng(20261021)
    if pattern == "equal":
        return np.full(shape, m // 2, dtype=np.int64)
    if pattern == "extremes":
        return (np.arange(np.prod(shape)) % 2 * (m - 1)).reshape(shape).astype(np.int64)
    idx = rng.integers(0, m, shape)
    if pattern == "sorted":
        return np.sort(idx, axis=None).reshape(shape)
    if pattern == "reversed":
        return np.sort(idx, axis=None)[::-1].reshape(shape).copy()
    return idx


def _run(sdfg: dace.SDFG, **kwargs) -> None:
    with set_temporary("compiler", "cpu", "implementation", value="experimental_readable"):
        sdfg(**kwargs)


@pytest.mark.parametrize(
    "pattern, m",
    [
        ("sorted", MV),
        ("random", MV),
        ("reversed", MV),
        ("equal", MV),
        ("extremes", MV),
        ("random", 100003),
    ],
)
def test_float_sum_matches_add_at(pattern, m):
    """Equal indices contend on one row, extremes and a sparse random scatter span the whole array with few
    updates per row, so a thread there updates the shared rows atomically instead of privatizing."""
    sdfg, code = _specialize(scatter_sum, f"sum_{pattern}_{m}")
    _assert_range_privatized(sdfg, code)
    assert "__rp0_atomic_out ? (void)dace::wcr_fixed<dace::ReductionType::Sum, double>::reduce_atomic(" in code
    idx = _indices(pattern, NV, m)
    val = np.random.default_rng(1).random(NV)
    out = np.random.default_rng(2).random(m)
    ref = out.copy()
    np.add.at(ref, idx, val)
    _run(sdfg, idx=idx, val=val, out=out, N=NV, M=m)
    assert np.allclose(out, ref, rtol=1e-12, atol=1e-12)


def test_iterations_sorted_by_row_match_add_at_and_repeat_bitwise():
    """A random scatter over an array larger than a thread's cache share: every chunk spans all rows, so the
    iterations are sorted by row and each thread privatizes about an eighth of them; the fold is in thread order."""
    sdfg, code = _specialize(scatter_sum, "sum_sorted", threads=8)
    _assert_range_privatized(sdfg, code)
    n, m = 1 << 21, 1 << 18
    idx = _indices("random", n, m)
    val = np.random.default_rng(5).random(n)
    out = np.random.default_rng(6).random(m)
    ref = out.copy()
    np.add.at(ref, idx, val)
    first, second = out.copy(), out.copy()
    _run(sdfg, idx=idx, val=val, out=first, N=n, M=m)
    _run(sdfg, idx=idx, val=val, out=second, N=n, M=m)
    assert np.allclose(first, ref, rtol=1e-12, atol=1e-12)
    assert np.array_equal(first, second)


def test_a_sparse_random_scatter_over_a_large_array_matches_add_at():
    """Every chunk spans all rows with few updates per row and the rows exceed the sort threshold: each thread
    updates the shared rows atomically, in iteration order, and the order is not sorted for private rows no thread
    would open. A sample of each chunk already shows it, so the pre-pass over all iterations is skipped."""
    sdfg, code = _specialize(scatter_sum, "sum_sparse_large", threads=8)
    _assert_range_privatized(sdfg, code)
    assert "__rp0_order.arrange(__rp0_t, __rp0_T, __rp0_rb, __rp0_at);" in code
    assert "const bool __rp0_at[1] = {true};" in code
    assert (
        "if (!__rp0_order.sampled_atomic(__rp0_t, __rp0_T, __rp0_slo, __rp0_shi, __rp0_sn, __rp0_step, __rp0_at, "
        "__rp0_rows)) {" in code
    )
    n, m = 1 << 16, 1 << 21
    idx = _indices("random", n, m)
    val = np.random.default_rng(7).random(n)
    out = np.random.default_rng(8).random(m)
    ref = out.copy()
    np.add.at(ref, idx, val)
    _run(sdfg, idx=idx, val=val, out=out, N=n, M=m)
    assert np.allclose(out, ref, rtol=1e-12, atol=1e-12)


def test_block_rows_split_by_no_chunk_are_written_in_place_bitwise():
    """A blocked-CSR scatter: block row ``r``'s nine products land on ``3r .. 3r + 2`` in any order, and the even
    chunk boundaries cut block rows. Each boundary moves to the next block row, so every thread alone writes its
    rows, in iteration order, straight into the shared array: bitwise ``np.add.at``."""
    sdfg, code = _specialize(scatter_sum, "sum_owned", threads=8)
    _assert_range_privatized(sdfg, code)
    rows = NV // 9
    idx = np.repeat(np.arange(rows), 9) * 3 + np.random.default_rng(9).integers(0, 3, 9 * rows)
    val = np.random.default_rng(7).random(idx.size)
    out = np.random.default_rng(8).random(3 * rows)
    ref = out.copy()
    np.add.at(ref, idx, val)
    _run(sdfg, idx=idx, val=val, out=out, N=idx.size, M=3 * rows)
    assert np.array_equal(out, ref)


@pytest.mark.parametrize("n", [0, 1, 3])
def test_fewer_iterations_than_threads(n):
    """Threads with an empty chunk hold no span and take no part in the combine."""
    sdfg, code = _specialize(scatter_any_length, f"short_{n}", threads=8)
    _assert_range_privatized(sdfg, code)
    idx = _indices("random", n, MV)
    val = np.random.default_rng(3).random(n)
    out = np.random.default_rng(4).random(MV)
    ref = out.copy()
    np.add.at(ref, idx, val)
    _run(sdfg, idx=idx, val=val, out=out, L=n, M=MV)
    assert np.array_equal(out, ref)


def test_one_thread_updates_shared_rows_without_sampling_or_private_spans():
    sdfg, code = _specialize(scatter_sum, "one_thread")
    _assert_range_privatized(sdfg, code)
    (m,) = _marked_maps(sdfg)
    assert m.omp_parallel_if is not None
    bookkeeping = code.index("if (__rp0_T > 1) {")
    sample = code.index("__rp0_order.sampled_atomic(")
    prepass = code.index("__rp0_order.note(")
    opened = code.index("double* out = __rp0_out.open(")
    combined = code.index("__rp0_out.combine(")
    assert bookkeeping < sample < prepass < opened
    assert code.rindex("if (__rp0_T > 1) {", 0, combined) > opened
    assert "__rp0_T == 1 || __rp0_order.owned(__rp0_t, 0)" in code
    idx = np.zeros(7, dtype=np.int64)
    val = np.random.default_rng(21).random(7)
    out = np.random.default_rng(22).random(MV)
    ref = out.copy()
    np.add.at(ref, idx, val)
    _run(sdfg, idx=idx, val=val, out=out, N=7, M=MV)
    assert np.array_equal(out, ref)
    idx = _indices("random", NV, MV)
    val = np.random.default_rng(23).random(NV)
    initial = np.random.default_rng(24).random(MV)
    first, second = initial.copy(), initial.copy()
    ref = initial.copy()
    np.add.at(ref, idx, val)
    _run(sdfg, idx=idx, val=val, out=first, N=NV, M=MV)
    _run(sdfg, idx=idx, val=val, out=second, N=NV, M=MV)
    assert np.allclose(first, ref, rtol=1e-12, atol=1e-12)
    assert np.array_equal(first, second)


def test_complex_sum_matches_add_at():
    sdfg, code = _specialize(scatter_complex_sum, "csum")
    _assert_range_privatized(sdfg, code)
    assert "Accumulator<dace::ReductionType::Sum, dace::complex128, false>" in code, "no host atomic on complex"
    assert "declare reduction" not in code
    rng = np.random.default_rng(3)
    idx = _indices("random", NV, MV)
    val = rng.random(NV) + 1j * rng.random(NV)
    out = rng.random(MV) + 1j * rng.random(MV)
    ref = out.copy()
    np.add.at(ref, idx, val)
    _run(sdfg, idx=idx, val=val, out=out, N=NV, M=MV)
    assert np.allclose(out, ref, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("pattern", ["sorted", "random", "equal"])
def test_integer_histogram_is_exact(pattern):
    sdfg, code = _specialize(scatter_count, f"count_{pattern}")
    _assert_range_privatized(sdfg, code)
    idx = _indices(pattern, NV, MV)
    out = np.arange(MV, dtype=np.int64)
    ref = out + np.bincount(idx, minlength=MV)
    _run(sdfg, idx=idx, out=out, N=NV, M=MV)
    assert np.array_equal(out, ref)


@pytest.mark.parametrize("m", [MV, 1 << 18])
def test_an_image_histogram_divides_once_per_row_run(m):
    """Regression (histogram_equalization 1.8x behind Numba): the body loop recomputed its chunk bound and divided
    both pixel indices every iteration. A few bins keep the index order (one run per row), many bins sort it."""
    sdfg, code = _specialize(image_histogram, f"image_{m}", threads=8)
    _assert_range_privatized(sdfg, code)
    assert "__rp0_k < __rp0_order.first(" not in code, "the chunk bounds are loop invariant locals"
    assert "for (int64_t __rp0_c1 = __rp0_r; __rp0_c1 < __rp0_r + __rp0_run; ++__rp0_c1)" in code, code
    assert "% (N)" not in code[code.index("for (int64_t __rp0_c1 = __rp0_r") :], "no division inside a run"
    k, n = 1023, 2050
    img = _indices("random", (k, n), m)
    out = np.arange(m, dtype=np.int64)
    ref = out + np.bincount(img.ravel(), minlength=m)
    _run(sdfg, img=img, out=out, K=k, N=n, M=m)
    assert np.array_equal(out, ref)


@pytest.mark.parametrize("program, combine", [(scatter_min, np.minimum), (scatter_max, np.maximum)])
def test_min_max_start_at_the_identity_and_are_exact(program, combine):
    """min / max have no lock-free host atomic, so every thread privatizes, whatever its span."""
    sdfg, code = _specialize(program, program.name)
    _assert_range_privatized(sdfg, code)
    op = "Min" if program is scatter_min else "Max"
    assert f"Accumulator<dace::ReductionType::{op}, double, false>" in code
    idx = _indices("random", NV, MV)
    val = np.random.default_rng(4).standard_normal(NV)
    out = np.random.default_rng(5).standard_normal(MV)
    ref = out.copy()
    combine.at(ref, idx, val)
    _run(sdfg, idx=idx, val=val, out=out, N=NV, M=MV)
    assert np.array_equal(out, ref)


def test_product_starts_at_one():
    sdfg, code = _specialize(scatter_product, "prod")
    _assert_range_privatized(sdfg, code)
    idx = _indices("random", NV, MV)
    val = np.random.default_rng(6).uniform(0.9, 1.1, NV)
    out = np.random.default_rng(7).uniform(0.5, 2.0, MV)
    ref = out.copy()
    np.multiply.at(ref, idx, val)
    _run(sdfg, idx=idx, val=val, out=out, N=NV, M=MV)
    assert np.allclose(out, ref, rtol=1e-12, atol=0)


def test_bitwise_identities_are_exact():
    sdfg, code = _specialize(scatter_bitwise, "bits")
    _assert_range_privatized(sdfg, code, "o", "x", "a")
    idx = _indices("random", NV, MV)
    bits = np.random.default_rng(8).integers(0, 1 << 40, NV)
    o, x, a = (np.random.default_rng(s).integers(0, 1 << 40, MV) for s in (9, 10, 11))
    refs = [o.copy(), x.copy(), a.copy()]
    for ufunc, ref in zip((np.bitwise_or, np.bitwise_xor, np.bitwise_and), refs):
        ufunc.at(ref, idx, bits)
    _run(sdfg, idx=idx, bits=bits, o=o, x=x, a=a, N=NV, M=MV)
    for got, ref in zip((o, x, a), refs):
        assert np.array_equal(got, ref)


def test_two_accumulators_of_different_types_share_one_pre_pass():
    sdfg, code = _specialize(scatter_two_dtypes, "twotypes")
    _assert_range_privatized(sdfg, code, "out", "cnt")
    assert "Accumulator<dace::ReductionType::Sum, int, true>" in code
    assert "__rp0_lo[0] = " in code and "__rp0_lo[1] = " not in code, "the same rows need one pre-pass"
    idx = _indices("random", NV, MV)
    val = np.random.default_rng(12).random(NV)
    out = np.zeros(MV)
    cnt = np.zeros(MV, dtype=np.int32)
    ref = np.zeros(MV)
    np.add.at(ref, idx, val)
    _run(sdfg, idx=idx, val=val, out=out, cnt=cnt, N=NV, M=MV)
    assert np.allclose(out, ref, rtol=1e-12, atol=1e-12)
    assert np.array_equal(cnt, np.bincount(idx, minlength=MV))


def test_two_accumulators_with_different_indices_have_one_span_each():
    sdfg, code = _specialize(scatter_two_index_sets, "twoindex")
    _assert_range_privatized(sdfg, code, "out", "cnt")
    assert "__rp0_lo[1] = " in code
    a = _indices("sorted", NV, MV)
    b = _indices("random", NV, MV)
    val = np.random.default_rng(19).random(NV)
    out = np.zeros(MV)
    cnt = np.zeros(MV, dtype=np.int64)
    ref = np.zeros(MV)
    np.add.at(ref, a, val)
    _run(sdfg, a=a, b=b, val=val, out=out, cnt=cnt, N=NV, M=MV)
    assert np.allclose(out, ref, rtol=1e-12, atol=1e-12)
    assert np.array_equal(cnt, np.bincount(b, minlength=MV))


@pytest.mark.parametrize("pattern", ["sorted", "random"])
def test_multidimensional_rows_match_add_at(pattern):
    sdfg, code = _specialize(scatter_rows, f"rows_{pattern}")
    _assert_range_privatized(sdfg, code)
    idx = _indices(pattern, NV, MV)
    val = np.random.default_rng(6).random((NV, 3))
    out = np.random.default_rng(13).random((MV, 3))
    ref = out.copy()
    np.add.at(ref, idx, val)
    _run(sdfg, idx=idx, val=val, out=out, N=NV, M=MV)
    assert np.allclose(out, ref, rtol=1e-12, atol=1e-12)


def test_element_corners_lulesh_shape():
    """Eight corner indices per element, read from a 2-D node list: the pre-pass walks the inner loop too."""
    sdfg, code = _specialize(scatter_corners, "corners")
    _assert_range_privatized(sdfg, code)
    nodelist = _indices("sorted", (NV, 8), MV)
    val = np.random.default_rng(7).random((NV, 8))
    out = np.zeros(MV)
    ref = out.copy()
    np.add.at(ref, nodelist.ravel(), val.ravel())
    _run(sdfg, nodelist=nodelist, val=val, out=out, N=NV, M=MV)
    assert np.allclose(out, ref, rtol=1e-12, atol=1e-12)


def test_a_block_row_read_inside_the_block_loops_is_noted_once():
    """The row ``idx[k]`` is bound inside the ``a, b`` block loops, but reads neither and the loops run (``K`` is
    positive): the pre-pass reads it once per ``k`` and counts the ``K * K`` writes, with no loop of its own."""
    sdfg, code = _specialize(scatter_block_loop, "block_loop")
    _assert_range_privatized(sdfg, code)
    noted = code.index("__rp0_order.note(")
    prepass = code[code.rindex("__rp0_lo[0] = std", 0, noted) : noted]  # the sample ahead of it visits alike
    assert "for (" not in prepass, prepass
    k = 3
    idx = _indices("sorted", NV, MV)
    val = np.random.default_rng(11).random((NV, k, k))
    out = np.random.default_rng(12).random((MV, k, k))
    ref = out.copy()
    np.add.at(ref, idx, val)
    _run(sdfg, idx=idx, val=val, out=out, N=NV, M=MV, K=k)
    assert np.allclose(out, ref, rtol=1e-12, atol=1e-12)


def test_scatter_under_a_sequential_loop():
    """The map over ``(t, i)`` keeps ``i`` as an inner loop, which takes no ``simd``: its writes into the
    private span are plain read-modify-writes."""
    sdfg, code = _specialize(scatter_in_time_loop, "timeloop")
    _assert_range_privatized(sdfg, code)
    assert "omp simd" not in code
    idx = _indices("random", NV, MV)
    val = np.random.default_rng(8).random(NV)
    out = np.zeros(MV)
    ref = out.copy()
    for t in range(3):
        np.add.at(ref, idx, val * (t + 1))
    _run(sdfg, idx=idx, val=val, out=out, N=NV, M=MV, T=3)
    assert np.allclose(out, ref, rtol=1e-12, atol=1e-12)


def test_clamped_computed_index_is_re_evaluated():
    """The bin ``min(max(int(r * M), 0), M - 1)`` is computed by tasklets and an interstate assignment; the
    pre-pass evaluates the same chain."""
    sdfg, code = _specialize(clamped_histogram, "hist")
    _assert_range_privatized(sdfg, code)
    r = np.random.default_rng(14).uniform(-0.2, 1.2, NV)
    out = np.zeros(MV, dtype=np.int64)
    ref = np.bincount(np.clip((r * MV).astype(np.int64), 0, MV - 1), minlength=MV)
    _run(sdfg, r=r, out=out, N=NV, M=MV)
    assert np.array_equal(out, ref)


def test_arithmetic_index_of_an_index_array():
    sdfg, code = _specialize(scatter_hashed, "hashed")
    _assert_range_privatized(sdfg, code)
    idx = _indices("random", NV, 10 * MV)
    val = np.random.default_rng(15).random(NV)
    out = np.zeros(MV)
    ref = out.copy()
    np.add.at(ref, (idx * 7 + 3) % MV, val)
    _run(sdfg, idx=idx, val=val, out=out, N=NV, M=MV)
    assert np.allclose(out, ref, rtol=1e-12, atol=1e-12)


# Reproducer: MaskGuardedAccumulation masked a guarded scatter out[idx[i]] += val[i], so every iteration wrote a zero the guard skipped (range privatize scatter_guarded, ext-perf 11-28)
def test_guarded_write_is_counted_only_where_it_runs():
    sdfg, code = _specialize(scatter_guarded, "guarded")
    _assert_range_privatized(sdfg, code)
    assert "if ((__rp_val_index > 0.5))" in code, "the pre-pass evaluates the guard"
    idx = _indices("random", NV, MV)
    val = np.random.default_rng(16).random(NV)
    out = np.zeros(MV)
    ref = out.copy()
    taken = val > 0.5
    np.add.at(ref, idx[taken], val[taken])
    _run(sdfg, idx=idx, val=val, out=out, N=NV, M=MV)
    assert np.allclose(out, ref, rtol=1e-12, atol=1e-12)


def test_index_inside_a_data_dependent_loop():
    """CSR transpose: the row's nonzeros ``ptr[r]:ptr[r + 1]`` bound a loop the pre-pass replays."""
    sdfg, code = _specialize(csr_transpose_spmv, "csr")
    _assert_range_privatized(sdfg, code)
    rng = np.random.default_rng(17)
    ptr = np.concatenate([[0], np.cumsum(rng.integers(0, 5, NV))]).astype(np.int64)
    col = np.zeros(4 * NV, dtype=np.int64)
    col[: ptr[-1]] = rng.integers(0, MV, ptr[-1])
    val = rng.random(4 * NV)
    x = rng.random(NV)
    out = np.zeros(MV)
    rows = np.repeat(np.arange(NV), np.diff(ptr))
    ref = np.zeros(MV)
    np.add.at(ref, col[: ptr[-1]], val[: ptr[-1]] * x[rows])
    _run(sdfg, ptr=ptr, col=col, val=val, x=x, out=out, N=NV, M=MV)
    assert np.allclose(out, ref, rtol=1e-12, atol=1e-12)


def test_a_privatized_body_is_not_shared_with_an_unprivatized_twin():
    """Two maps run the same body; only the first is range-privatized, so its nest (which takes the atomic
    flag) must not be reused by the second."""
    sdfg = _canonical(scatter_twice)
    marked = _marked_maps(sdfg)
    assert len(marked) == 2
    marked[0].omp_num_threads = THREADS
    marked[1].omp_range_privatize = False
    sdfg.name = f"{sdfg.name}_twins"
    with set_temporary("compiler", "cpu", "implementation", value="experimental_readable"):
        code = "\n".join(obj.clean_code for obj in sdfg.generate_code())
    assert code.count("__rp0_out.open(") == 1 and "__rp1" not in code
    idx = _indices("random", NV, MV)
    val = np.random.default_rng(18).random(NV)
    out = np.zeros(MV)
    ref = np.zeros(MV)
    np.add.at(ref, idx, 3 * val)
    _run(sdfg, idx=idx, val=val, out=out, N=NV, M=MV)
    assert np.allclose(out, ref, rtol=1e-12, atol=1e-12)


def test_a_row_owned_by_the_map_variable_is_left_alone():
    """``out[j, idx[j, i]]``: each iteration of the parallel ``j`` map writes its own row, no reduction."""
    sdfg = _canonical(scatter_own_row)
    assert not _marked_maps(sdfg)


def test_a_scatter_inside_another_parallel_scope_is_refused():
    sdfg = _canonical(scatter_own_row)
    state, outer, inner = next(
        (st, st.entry_node(n), n)
        for n, st in sdfg.all_nodes_recursive()
        if isinstance(n, nodes.MapEntry) and st.entry_node(n) is not None
    )
    inner.map.schedule = dace.ScheduleType.CPU_Multicore
    edge = next(e for e in state.out_edges(state.exit_node(inner)) if e.data.wcr is not None)
    assert operations.detect_reduction_type(edge.data.wcr) == dace.ReductionType.Sum
    assert outer.map.schedule == dace.ScheduleType.CPU_Multicore
    assert range_private_accumulators(state, inner) == {}
    outer.map.schedule = dace.ScheduleType.Sequential
    assert set(range_private_accumulators(state, inner)) == {"out"}


def test_the_analysis_leaves_the_sdfg_unchanged():
    """tsvc s141: the analysis walks the header of the inner loop before refusing the carried ``k``; it must
    not rewrite the loop's code while renaming its variable."""
    sdfg = triangular_packed_scatter.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    finalize_for_target(sdfg, "cpu")
    before = sdfg.hash_sdfg()
    for node, state in sdfg.all_nodes_recursive():
        if isinstance(node, nodes.MapEntry):
            range_private_accumulators(state, node)
    assert sdfg.hash_sdfg() == before
    sdfg.validate()
    bb = np.random.default_rng(20).random((11, 11))
    flat = np.zeros(121)
    ref = np.zeros(121)
    for i in range(11):
        k = i * (i + 1) // 2 + i
        for j in range(i, 11):
            ref[k] += bb[j, i]
            k += j + 1
    _run(sdfg, bb=bb, flat=flat, N=11)
    assert np.allclose(flat, ref, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("program", [elementwise_add, gather_sum])
def test_a_map_that_does_not_scatter_is_left_alone(program):
    sdfg, code = _specialize(program, program.name)
    assert not _marked_maps(sdfg)
    assert "__rp0" not in code
    idx = _indices("random", NV, MV)
    val = np.random.default_rng(9).random(MV if program is gather_sum else NV)
    out = np.random.default_rng(10).random(NV)
    ref = out + (val[idx] if program is gather_sum else val)
    kwargs = dict(idx=idx, M=MV) if program is gather_sum else {}
    _run(sdfg, val=val, out=out, N=NV, **kwargs)
    assert np.allclose(out, ref)


def test_pass_marks_once():
    sdfg = _canonical(scatter_sum)
    assert len(_marked_maps(sdfg)) == 1
    assert RangePrivatizeScatterReductions().apply_pass(sdfg, {}) is None, "a marked map is not marked again"


def test_a_persistent_accumulator_of_a_range_privatized_map_is_privatized_through_a_local_alias():
    """``acc`` lives in the state struct, whose member is no name to shadow: a local pointer bound ahead of the
    region names it, and its private rows shadow that pointer as they do an argument's."""
    sdfg, code = _specialize(scatter_and_total, "persistent_total")
    assert len(_marked_maps(sdfg)) == 1
    assert "__rp0___rd_0_acc" in code, code
    rng = np.random.default_rng(1)
    idx, val = rng.integers(0, MV, NV), rng.random(NV)
    out, tot = np.zeros(MV), np.zeros(4)
    _run(sdfg, idx=idx, val=val, out=out, tot=tot, N=NV, M=MV)
    ref = np.zeros(MV)
    np.add.at(ref, idx, val)
    assert np.allclose(out, ref) and np.allclose(tot, 2.0 * val.sum())


def test_an_index_read_through_a_view_of_the_map_state_is_sliced():
    """cp2k trs4: fusion moves ``where(ok, flat, M)`` into the scatter, which then reads its index through the
    reshaped views ``flat`` and ``ok`` the map's own state defines, so the pre-pass reads them there."""
    sdfg, code = _specialize(scatter_through_a_reshape, "through_view")
    _assert_range_privatized(sdfg, code)
    rng = np.random.default_rng(3)
    k = 1500
    idx, keep, val = rng.integers(0, MV, (k, 3)), rng.random((k, 3)) < 0.8, rng.random(3 * k)
    out = np.zeros(MV + 1)
    _run(sdfg, idx=idx, keep=keep, val=val, out=out, K=k, M=MV)
    ref = np.zeros(MV + 1)
    np.add.at(ref, np.where(keep.ravel(), idx.ravel(), MV), val)
    assert np.allclose(out, ref)


def test_a_row_stride_spelled_as_a_power_is_contiguous():
    """cp2k_trs4's ``sink[3 * n + 1, b, b]`` reaches the check with the row stride ``ipow(b, 2)``: the same
    ``b * b`` as the extents, so the scatter into it is range-privatized, not left to an atomic per element."""
    from dace.data import Array
    from dace.symbolic import pystr_to_symbolic
    from dace.transformation.passes.cpu_specialization.range_privatize_scatter_reductions import _contiguous_rows

    desc = Array(dace.float64, [M, K, K], strides=[pystr_to_symbolic("ipow(K, 2)"), K, 1])
    assert _contiguous_rows(desc)


def _map_state(sdfg: dace.SDFG, m: nodes.Map) -> dace.SDFGState:
    return next(s for n, s in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry) and n.map is m)


def _enclosing_loops(state: dace.SDFGState) -> list:
    loops, block = [], state.parent_graph
    while block is not state.sdfg:
        if isinstance(block, dace.sdfg.state.LoopRegion):
            loops.append(block)
        block = block.parent_graph
    return loops


def _relax_reference(idx, val, out, w, moving: bool):
    idx, val, out = idx.copy(), val.copy(), out.copy()
    for _ in range(3):
        np.add.at(out, idx, val)
        val = 0.5 * val + 0.001 * (w @ out)
        idx = (idx + 7) % MV if moving else idx
    return idx, val, out


def test_an_invariant_index_is_inspected_once_per_loop_entry():
    """The time loop writes ``val`` and ``out`` but not ``idx``: a state ahead of the loop marks the order stale,
    the map rebuilds it only then, and a second call with other indices rebuilds it again. The matrix-vector
    product keeps the loop out of a hoisted team, where the map would not open its own region."""
    sdfg, code = _specialize(scatter_relax_steps, "relax_steps")
    _assert_range_privatized(sdfg, code)
    (m,) = _marked_maps(sdfg)
    assert m.omp_range_privatize_stale is not None
    state = _map_state(sdfg, m)
    loops = _enclosing_loops(state)
    writers = [s for s in state.sdfg.states() if any(n.data == m.omp_range_privatize_stale for n in s.data_nodes())]
    assert loops and len(writers) == 1
    assert all(writers[0] not in list(loop.states()) for loop in loops), "the pre-pass trigger must leave the loop"
    assert "dace::range_private::cached_order(" in code
    serial_reuse = code.index("if (__rp0_T == 1 && __rp0_reuse) {")
    assert [line.strip() for line in code[serial_reuse:].splitlines()[:3]] == [
        "if (__rp0_T == 1 && __rp0_reuse) {",
        "__rp0_order.restart();",
        "}",
    ]
    with set_temporary("compiler", "cpu", "implementation", value="experimental_readable"):
        csdfg = sdfg.compile()
    for seed in (11, 12):
        rng = np.random.default_rng(seed)
        idx, val, out, w = rng.integers(0, MV, NV), rng.random(NV), rng.random(MV), rng.random((NV, MV))
        _ridx, rval, rout = _relax_reference(idx, val, out, w, moving=False)
        csdfg(idx=idx, val=val, out=out, w=w, N=NV, M=MV, T=3)
        assert np.allclose(out, rout, rtol=1e-10) and np.allclose(val, rval, rtol=1e-10)


def test_a_cached_order_restarts_when_nested_execution_serializes_the_team():
    """A nesting-limit change reuses a two-thread order on one thread in later iterations."""
    sdfg, code = _specialize(relax_with_nested_team_change, "nested_serial_cache", threads=2)
    assert "dace::range_private::cached_order(" in code
    csdfg = sdfg.compile()
    rng = np.random.default_rng(91)
    idx, val, out, w = rng.integers(0, MV, NV), rng.random(NV), rng.random(MV), rng.random((NV, MV))
    _, rval, rout = _relax_reference(idx, val, out, w, moving=False)
    libgomp = ctypes.CDLL("libgomp.so.1")
    callback_type = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
    libgomp.GOMP_parallel.argtypes = [callback_type, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint]
    libgomp.GOMP_parallel.restype = None
    libgomp.omp_in_parallel.restype = ctypes.c_int
    libgomp.omp_get_thread_num.restype = ctypes.c_int

    def enter_nested(_):
        assert libgomp.omp_in_parallel() == 1
        if libgomp.omp_get_thread_num() == 0:
            libgomp.omp_set_max_active_levels(2)
            csdfg(idx=idx, val=val, out=out, w=w, N=NV, M=MV, T=3)

    callback = callback_type(enter_nested)
    libgomp.GOMP_parallel(callback, None, 2, 0)
    np.testing.assert_allclose(out, rout, rtol=1e-10)
    np.testing.assert_allclose(val, rval, rtol=1e-10)


def test_an_index_the_loop_rewrites_is_inspected_every_execution():
    sdfg, code = _specialize(scatter_moving_index, "moving_index")
    _assert_range_privatized(sdfg, code)
    (m,) = _marked_maps(sdfg)
    assert m.omp_range_privatize_stale is None and _enclosing_loops(_map_state(sdfg, m))
    assert "cached_order(" not in code
    rng = np.random.default_rng(13)
    idx, val, out, w = rng.integers(0, MV, NV), rng.random(NV), np.zeros(MV), rng.random((NV, MV))
    ridx, rval, rout = _relax_reference(idx, val, out, w, moving=True)
    _run(sdfg, idx=idx, val=val, out=out, w=w, N=NV, M=MV, T=3)
    assert np.allclose(out, rout, rtol=1e-10) and np.allclose(val, rval, rtol=1e-10) and np.array_equal(idx, ridx)


def test_an_order_too_large_for_the_memory_updates_atomically():
    """Reproducer (dbcsr: 10^11 block pairs, one pre-pass key each): the order's keys were allocated before the team
    knew whether it needed them, and ``std::bad_alloc`` aborted the kernel. A team that can update atomically and gets
    no memory for the keys now skips the pre-pass."""
    import subprocess
    import tempfile

    include = os.path.join(os.path.dirname(dace.__file__), "runtime", "include", "dace")
    source = """
#include <cstdio>
#include "range_private.h"
int main() {
  dace::range_private::Order order(2, int64_t(1) << 55, 1);
  int skipped = 0;
  const bool atomic[1] = {true};
  const int64_t rows[1] = {int64_t(1) << 40};
#pragma omp parallel num_threads(2) reduction(+ : skipped)
  {
    const int64_t lo[1] = {1}, hi[1] = {0}, updates[1] = {0};
    skipped += order.sampled_atomic(omp_get_thread_num(), 2, lo, hi, updates, 1, atomic, rows);
  }
  std::printf("%d\\n", skipped);
}
"""
    with tempfile.TemporaryDirectory() as tmp:
        cpp, exe = os.path.join(tmp, "order.cpp"), os.path.join(tmp, "order")
        with open(cpp, "w") as f:
            f.write("#include <omp.h>\n" + source)
        subprocess.run(["g++", "-std=c++20", "-fopenmp", "-I", include, cpp, "-o", exe], check=True)
        run = subprocess.run([exe], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr
    assert run.stdout.strip() == "2"


def test_an_order_past_the_data_limit_updates_atomically():
    """Reproducer (dbcsr at L under the bench's 120 GiB RLIMIT_DATA: 10^10 keys fit the free memory, not the cap):
    ``new`` threw ``std::bad_alloc`` and the kernel aborted. The keys now also fit the soft data limit, or are skipped.
    The worker thread's stack counts against that limit too: CI's ``OMP_STACKSIZE=64M`` failed the thread creation,
    so the program runs with a 1 MiB OpenMP stack."""
    import subprocess
    import tempfile

    include = os.path.join(os.path.dirname(dace.__file__), "runtime", "include", "dace")
    source = """
#include <cstdio>
#include <sys/resource.h>
#include "range_private.h"
int main() {
  rlimit data;
  getrlimit(RLIMIT_DATA, &data);
  data.rlim_cur = rlim_t(48) << 20;
  setrlimit(RLIMIT_DATA, &data);
  dace::range_private::Order order(2, int64_t(1) << 23, 1);
  int skipped = 0;
  const bool atomic[1] = {true};
  const int64_t rows[1] = {int64_t(1) << 40};
#pragma omp parallel num_threads(2) reduction(+ : skipped)
  {
    const int64_t lo[1] = {1}, hi[1] = {0}, updates[1] = {0};
    skipped += order.sampled_atomic(omp_get_thread_num(), 2, lo, hi, updates, 1, atomic, rows);
  }
  std::printf("%d\\n", skipped);
}
"""
    with tempfile.TemporaryDirectory() as tmp:
        cpp, exe = os.path.join(tmp, "order.cpp"), os.path.join(tmp, "order")
        with open(cpp, "w") as f:
            f.write("#include <omp.h>\n" + source)
        subprocess.run(["g++", "-std=c++20", "-fopenmp", "-I", include, cpp, "-o", exe], check=True)
        run = subprocess.run(
            [exe], capture_output=True, text=True, check=False, env={**os.environ, "OMP_STACKSIZE": "1M"}
        )
    assert run.returncode == 0, run.stderr
    assert run.stdout.strip() == "2"


def test_an_array_with_fewer_rows_than_a_chunk_updates_skips_the_pre_pass():
    """Reproducer (histogram_equalization, azimint_naive: 4096 or 1000 rows, 10^7 updates): the pre-pass recomputed
    every index only to learn that each thread writes nearly all rows. A team whose samples show no more rows than
    updates per chunk now takes private copies of all rows at once, without the pre-pass or its keys."""
    import subprocess
    import tempfile

    include = os.path.join(os.path.dirname(dace.__file__), "runtime", "include", "dace")
    source = """
#include <cstdio>
#include "range_private.h"
int main() {
  dace::range_private::Order order(2, 1 << 20, 1);
  int skipped = 0, spans = 0;
  const bool atomic[1] = {true};
  const int64_t rows[1] = {256};
#pragma omp parallel num_threads(2) reduction(+ : skipped, spans)
  {
    const int t = omp_get_thread_num();
    const int64_t lo[1] = {0}, hi[1] = {255}, updates[1] = {1024};
    skipped += order.sampled_atomic(t, 2, lo, hi, updates, 8, atomic, rows);
    spans += order.lo(t, 0) == 0 && order.hi(t, 0) == 255 && order.updates(t, 0) == 8192 && !order.owned(t, 0);
  }
  std::printf("%d %d\\n", skipped, spans);
}
"""
    with tempfile.TemporaryDirectory() as tmp:
        cpp, exe = os.path.join(tmp, "order.cpp"), os.path.join(tmp, "order")
        with open(cpp, "w") as f:
            f.write("#include <omp.h>\n" + source)
        subprocess.run(["g++", "-std=c++20", "-fopenmp", "-I", include, cpp, "-o", exe], check=True)
        run = subprocess.run([exe], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr
    assert run.stdout.split() == ["2", "2"]


def test_an_index_a_sequential_loop_computes_per_iteration_is_range_privatized():
    """ls3df_fragment_patch_density's flat index: computed in the sequential map around the write, not in the
    parallel map's own scope. Refused, every thread held an array-section copy of all of ``out``."""
    sdfg = dace.SDFG("rp_window")
    sdfg.add_array("off", [N], dace.int64)
    sdfg.add_array("out", [M], dace.float64)
    sdfg.add_scalar("flat", dace.int64, transient=True)
    state = sdfg.add_state()
    outer_entry, outer_exit = state.add_map("window", {"i": "0:N"}, schedule=dace.ScheduleType.CPU_Multicore)
    inner_entry, inner_exit = state.add_map("cell", {"z": "0:K"}, schedule=dace.ScheduleType.Sequential)
    index = state.add_tasklet("index", {"o"}, {"f"}, "f = o + z")
    flat = state.add_access("flat")
    body = dace.SDFG("body")
    body.add_scalar("fi", dace.int64)
    body.add_array("acc", [M], dace.float64)
    head, write = body.add_state("head", is_start_block=True), body.add_state("write")
    body.add_edge(head, write, dace.InterstateEdge(assignments={"a": "fi"}))
    one = write.add_tasklet("one", {}, {"v"}, "v = 1.0")
    write.add_edge(one, "v", write.add_access("acc"), None, dace.Memlet("acc[a]", wcr="lambda x, y: x + y"))
    nest = state.add_nested_sdfg(body, {"fi"}, {"acc"}, symbol_mapping={"M": "M"})
    state.add_memlet_path(
        state.add_access("off"), outer_entry, inner_entry, index, dst_conn="o", memlet=dace.Memlet("off[i]")
    )
    state.add_edge(index, "f", flat, None, dace.Memlet("flat[0]"))
    state.add_edge(flat, None, nest, "fi", dace.Memlet("flat[0]"))
    state.add_memlet_path(
        nest,
        inner_exit,
        outer_exit,
        state.add_access("out"),
        src_conn="acc",
        memlet=dace.Memlet("out[0:M]", wcr="lambda x, y: x + y", dynamic=True),
    )
    sdfg.validate()
    assert "out" in range_private_accumulators(state, outer_entry)


if __name__ == "__main__":
    for p, m in [("sorted", MV), ("random", MV), ("reversed", MV), ("equal", MV), ("extremes", MV), ("random", 100003)]:
        test_float_sum_matches_add_at(p, m)
    test_a_sparse_random_scatter_over_a_large_array_matches_add_at()
    test_block_rows_split_by_no_chunk_are_written_in_place_bitwise()
    for n in (0, 1, 3):
        test_fewer_iterations_than_threads(n)
    test_one_thread_updates_shared_rows_without_sampling_or_private_spans()
    test_complex_sum_matches_add_at()
    for p in ("sorted", "random", "equal"):
        test_integer_histogram_is_exact(p)
    test_an_image_histogram_divides_once_per_row_run(MV)
    test_an_image_histogram_divides_once_per_row_run(1 << 18)
    test_min_max_start_at_the_identity_and_are_exact(scatter_min, np.minimum)
    test_min_max_start_at_the_identity_and_are_exact(scatter_max, np.maximum)
    test_product_starts_at_one()
    test_bitwise_identities_are_exact()
    test_two_accumulators_of_different_types_share_one_pre_pass()
    test_two_accumulators_with_different_indices_have_one_span_each()
    test_multidimensional_rows_match_add_at("sorted")
    test_multidimensional_rows_match_add_at("random")
    test_element_corners_lulesh_shape()
    test_a_block_row_read_inside_the_block_loops_is_noted_once()
    test_scatter_under_a_sequential_loop()
    test_clamped_computed_index_is_re_evaluated()
    test_arithmetic_index_of_an_index_array()
    test_guarded_write_is_counted_only_where_it_runs()
    test_index_inside_a_data_dependent_loop()
    test_a_privatized_body_is_not_shared_with_an_unprivatized_twin()
    test_a_row_owned_by_the_map_variable_is_left_alone()
    test_a_scatter_inside_another_parallel_scope_is_refused()
    test_the_analysis_leaves_the_sdfg_unchanged()
    test_a_map_that_does_not_scatter_is_left_alone(elementwise_add)
    test_a_map_that_does_not_scatter_is_left_alone(gather_sum)
    test_pass_marks_once()
    test_a_persistent_accumulator_of_a_range_privatized_map_is_privatized_through_a_local_alias()
    test_an_index_read_through_a_view_of_the_map_state_is_sliced()
    test_a_row_stride_spelled_as_a_power_is_contiguous()
    test_an_invariant_index_is_inspected_once_per_loop_entry()
    test_a_cached_order_restarts_when_nested_execution_serializes_the_team()
    test_an_index_the_loop_rewrites_is_inspected_every_execution()
    test_an_order_too_large_for_the_memory_updates_atomically()
    test_an_order_past_the_data_limit_updates_atomically()
    test_an_array_with_fewer_rows_than_a_chunk_updates_skips_the_pre_pass()
    test_an_index_a_sequential_loop_computes_per_iteration_is_range_privatized()
