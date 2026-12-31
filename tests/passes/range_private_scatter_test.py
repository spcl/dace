# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The ``range_private`` lowering of the ``ScatterReduce`` library node on the CPU: a parallel scatter
``out[f(i, idx)] (op)= v`` keeps, per thread of an OpenMP team, a transient holding only the rows that thread writes.
A pre-pass over a copy of the map finds the first and last row of the thread, the map folds into the transient, and
the transient is committed to the target with one atomic per element, instead of an OpenMP ``reduction(op:out[0:M])``
copy of all of ``out``.

Each test runs canonicalize + finalize for the CPU with the thread-private size limit at zero, so every array scatter
takes ``range_private``, and asserts the transient ``<target>_range_private`` and the values against numpy. The teams
run on a fixed number of threads, so the commit of overlapping row ranges runs even when the suite pins one OpenMP
thread.
"""

import ctypes
import os
import re
from unittest import mock

import numpy as np
import pytest

import dace
from dace import nodes
from dace.config import set_temporary
from dace.frontend import operations
from dace.libraries.standard.nodes.scan import Scan
from dace.transformation.passes.analysis import scatter_privatization
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.cpu_specialization.range_private_scatter import contiguous_rows
from dace.transformation.passes.finalize.finalize import finalize_for_target
from dace.transformation.passes.gpu_specialization.scatter_reduce_passes import (
    cpu_scatter_targets,
    privatize_cpu_scatters,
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
def clamped_histogram(r: dace.float64[N], out: dace.int64[M]):
    for i in dace.map[0:N]:
        k = min(max(int(r[i] * M), 0), M - 1)
        out[k] += 1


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
    for i in dace.map[1:N]:
        out[idx[i]] += 2 * val[i]


@dace.program
def scatter_twice_over_one_range(idx: dace.int64[N], val: dace.float64[N], out: dace.float64[M]):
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


def _canonical(program) -> dace.SDFG:
    sdfg = program.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    finalize_for_target(sdfg, "cpu")
    return sdfg


def range_copies(sdfg: dace.SDFG) -> list[str]:
    """The copies of ``sdfg`` and its nested SDFGs that hold a thread's rows of a scatter target. A nested body that
    folds into a copy names it too, as the data it is handed."""
    arrays = [(name, desc) for sd in sdfg.all_sdfgs_recursive() for name, desc in sd.arrays.items()]
    return [name for name, desc in arrays if "_range_private" in name and desc.transient]


def team_count(sdfg: dace.SDFG) -> int:
    """How many ``CPU_Persistent`` maps, one thread team each, ``sdfg`` and its nested SDFGs hold."""
    entries = [n for n, state in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry)]
    return sum(entry.map.schedule == dace.ScheduleType.CPU_Persistent for entry in entries)


def _specialize(program, tag: str, threads: int = THREADS) -> tuple[dace.SDFG, str]:
    """``program`` specialized for the CPU with every array scatter range-private, its teams on ``threads`` threads,
    and its code."""
    with mock.patch.object(scatter_privatization, "THREAD_PRIVATE_BYTES", 0):
        sdfg = _canonical(program)
    for node, state in sdfg.all_nodes_recursive():
        if isinstance(node, nodes.MapEntry) and node.map.schedule == dace.ScheduleType.CPU_Persistent:
            node.map.schedule = node.map.schedule.replace(num_threads=threads)
    sdfg.name = f"{sdfg.name}_{tag}"
    sdfg.build_folder = os.path.join(sdfg.build_folder + f"_{os.getpid()}")
    with set_temporary("compiler", "cpu", "implementation", value="experimental_readable"):
        code = "\n".join(obj.clean_code for obj in sdfg.generate_code())
    return sdfg, code


def _assert_range_privatized(sdfg: dace.SDFG, code: str, *names: str, maps: int = 1) -> None:
    copies = range_copies(sdfg)
    for name in names or ("out",):
        assert any(copy.startswith(f"{name}_range_private") for copy in copies), copies
    first = (names or ("out",))[0]
    assert len([copy for copy in copies if copy.startswith(f"{first}_range_private")]) == maps, copies
    # A scalar clause (the pre-pass's row bounds in a vector loop) is fine, an array section ``acc[0:M]`` is not
    sections = re.findall(r"reduction\([^)]*\[", code)
    assert not sections, "no thread may hold an array-section copy of the whole accumulator"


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
    # A program of as many threads as its teams: what the threads tell each other is sized by the program's
    schedules = [n.map.schedule for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry)]
    teams = [schedule.num_threads for schedule in schedules if schedule in dace.dtypes.CPU_SCHEDULES]
    ctypes.CDLL("libgomp.so.1").omp_set_num_threads(max([*teams, 0]) or THREADS)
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
    updates per row."""
    sdfg, code = _specialize(scatter_sum, f"sum_{pattern}_{m}")
    _assert_range_privatized(sdfg, code)
    idx = _indices(pattern, NV, m)
    val = np.random.default_rng(1).random(NV)
    out = np.random.default_rng(2).random(m)
    ref = out.copy()
    np.add.at(ref, idx, val)
    _run(sdfg, idx=idx, val=val, out=out, N=NV, M=m)
    assert np.allclose(out, ref, rtol=1e-12, atol=1e-12)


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


def test_complex_sum_matches_add_at():
    sdfg, code = _specialize(scatter_complex_sum, "csum")
    _assert_range_privatized(sdfg, code)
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


@pytest.mark.parametrize("program, combine", [(scatter_min, np.minimum), (scatter_max, np.maximum)])
def test_min_max_start_at_the_identity_and_are_exact(program, combine):
    sdfg, code = _specialize(program, program.name)
    _assert_range_privatized(sdfg, code)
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


def test_two_accumulators_of_different_types_each_have_a_range_copy():
    sdfg, code = _specialize(scatter_two_dtypes, "twotypes")
    _assert_range_privatized(sdfg, code, "out", "cnt")
    idx = _indices("random", NV, MV)
    val = np.random.default_rng(12).random(NV)
    out = np.zeros(MV)
    cnt = np.zeros(MV, dtype=np.int32)
    ref = np.zeros(MV)
    np.add.at(ref, idx, val)
    _run(sdfg, idx=idx, val=val, out=out, cnt=cnt, N=NV, M=MV)
    assert np.allclose(out, ref, rtol=1e-12, atol=1e-12)
    assert np.array_equal(cnt, np.bincount(idx, minlength=MV))


def test_two_accumulators_with_different_indices_each_have_a_range_copy():
    sdfg, code = _specialize(scatter_two_index_sets, "twoindex")
    _assert_range_privatized(sdfg, code, "out", "cnt")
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


def test_a_block_row_read_inside_the_block_loops_matches_add_at():
    """The row ``idx[k]`` is bound inside the ``a, b`` block loops, but reads neither."""
    sdfg, code = _specialize(scatter_block_loop, "block_loop")
    _assert_range_privatized(sdfg, code)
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
    range copy are plain read-modify-writes."""
    sdfg, code = _specialize(scatter_in_time_loop, "timeloop")
    _assert_range_privatized(sdfg, code)
    for node, state in sdfg.all_nodes_recursive():
        if isinstance(node, nodes.MapEntry) and node.map.schedule == dace.ScheduleType.CPU_Multicore:
            assert not node.map.omp_simd, node.map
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


# Reproducer: The masked-reduction row masked a guarded scatter out[idx[i]] += val[i], so every iteration wrote a zero the guard skipped (range privatize scatter_guarded, ext-perf 11-28)
def test_guarded_write_is_counted_only_where_it_runs():
    sdfg, code = _specialize(scatter_guarded, "guarded")
    _assert_range_privatized(sdfg, code)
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


@pytest.mark.parametrize(("program", "maps"), [(scatter_twice, 2), (scatter_twice_over_one_range, 1)])
def test_two_scatters_into_one_target_have_a_range_copy_per_map(program, maps: int):
    """Two maps over different ranges fold into a range copy of ``out`` each. Over one range their sums commute, so the
    two run as one map with one copy."""
    sdfg, code = _specialize(program, f"twins_{maps}")
    _assert_range_privatized(sdfg, code, maps=maps)
    idx = _indices("random", NV, MV)
    val = np.random.default_rng(18).random(NV)
    out = np.zeros(MV)
    ref = np.zeros(MV)
    first = maps - 1
    np.add.at(ref, idx, val)
    np.add.at(ref, idx[first:], 2 * val[first:])
    _run(sdfg, idx=idx, val=val, out=out, N=NV, M=MV)
    assert np.allclose(out, ref, rtol=1e-12, atol=1e-12)


def test_a_second_finalize_keeps_the_teams():
    """Two teams in a row are two one-iteration maps over one range: a second ``finalize`` neither fuses nor removes
    them."""
    sdfg, code = _specialize(scatter_twice, "finalized_twice")
    _assert_range_privatized(sdfg, code, maps=2)
    assert team_count(sdfg) == 2

    with mock.patch.object(scatter_privatization, "THREAD_PRIVATE_BYTES", 0):
        finalize_for_target(sdfg, "cpu")

    assert team_count(sdfg) == 2
    idx, val = _indices("random", NV, MV), np.random.default_rng(5).random(NV)
    out, ref = np.zeros(MV), np.zeros(MV)
    _run(sdfg, idx=idx, val=val, out=out, N=NV, M=MV)
    np.add.at(ref, idx, val)
    np.add.at(ref, idx[1:], 2.0 * val[1:])
    assert np.allclose(out, ref)


def test_a_row_owned_by_the_map_variable_is_left_alone():
    """``out[j, idx[j, i]]``: each iteration of the parallel ``j`` map writes its own row, no reduction."""
    sdfg, code = _specialize(scatter_own_row, "own_row")
    assert not range_copies(sdfg)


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
    assert cpu_scatter_targets(state, inner) == []
    outer.map.schedule = dace.ScheduleType.Sequential
    assert cpu_scatter_targets(state, inner) == ["out"]


def test_a_packed_triangular_scatter_with_a_carried_index_matches_numpy():
    """tsvc s141: the inner loop carries the flat index ``k``, so the loop is no scatter map and runs as written."""
    sdfg = triangular_packed_scatter.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    finalize_for_target(sdfg, "cpu")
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
    assert not range_copies(sdfg)
    assert "out_range_private" not in code
    idx = _indices("random", NV, MV)
    val = np.random.default_rng(9).random(MV if program is gather_sum else NV)
    out = np.random.default_rng(10).random(NV)
    ref = out + (val[idx] if program is gather_sum else val)
    kwargs = dict(idx=idx, M=MV) if program is gather_sum else {}
    _run(sdfg, val=val, out=out, N=NV, **kwargs)
    assert np.allclose(out, ref)


def test_a_persistent_accumulator_of_a_range_private_map_has_a_range_copy():
    """``acc`` lives in the state struct and folds in the same map as ``out``: it gets a range copy too."""
    sdfg, code = _specialize(scatter_and_total, "persistent_total")
    _assert_range_privatized(sdfg, code, "out", "acc")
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

    desc = Array(dace.float64, [M, K, K], strides=[pystr_to_symbolic("ipow(K, 2)"), K, 1])
    assert contiguous_rows(desc)


def test_an_index_a_sequential_loop_computes_per_iteration_is_a_scatter_target():
    """ls3df_fragment_patch_density's flat index: computed in the sequential map around the write, not in the
    parallel map's own scope. It is a target a copy per thread can take."""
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
    assert cpu_scatter_targets(state, outer_entry) == ["out"]


def nest_over_particles(name: str, body: dace.SDFG, reads: dict[str, tuple[str, list]]) -> dace.SDFG:
    """``body`` nested in a parallel map over ``i``: it folds into its ``acc``, all of ``out``, at rows from ``ix[i]``,
    all of ``idx``. ``reads`` maps a further input to its connector and shape."""
    sdfg = dace.SDFG(f"{name}_{os.getpid()}")
    body.add_symbol("i", dace.int64)
    sdfg.add_array("out", [M], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    entry, exit_node = state.add_map("particles", {"i": "0:N"}, schedule=dace.ScheduleType.CPU_Multicore)
    connectors = {conn for conn, unused_shape in reads.values()} | {"ix"}
    nest = state.add_nested_sdfg(body, connectors, {"acc"}, symbol_mapping={"N": "N", "M": "M", "i": "i"})
    for array, dtype, conn, shape in [("idx", dace.int64, "ix", [N])] + [
        (array, dace.float64, conn, shape) for array, (conn, shape) in reads.items()
    ]:
        unused_name, desc = sdfg.add_array(array, shape, dtype)
        memlet = dace.Memlet.from_array(array, desc)
        state.add_memlet_path(state.add_access(array), entry, nest, dst_conn=conn, memlet=memlet)
    memlet = dace.Memlet("out[0:M]", wcr="lambda x, y: x + y", dynamic=True)
    state.add_memlet_path(nest, exit_node, state.add_access("out"), src_conn="acc", memlet=memlet)
    sdfg.validate()
    return sdfg


def check_nest(sdfg: dace.SDFG, val: np.ndarray, folds: list[tuple[int, np.ndarray]]) -> None:
    """Range-privatize ``sdfg`` and compare a run with numpy: each of ``folds`` adds its values at ``idx`` + offset."""
    with mock.patch.object(scatter_privatization, "THREAD_PRIVATE_BYTES", 0):
        privatize_cpu_scatters(sdfg)
    sdfg.validate()
    assert range_copies(sdfg)
    for node, unused_state in sdfg.all_nodes_recursive():
        if isinstance(node, nodes.MapEntry) and node.map.schedule == dace.ScheduleType.CPU_Persistent:
            node.map.schedule = node.map.schedule.replace(num_threads=THREADS)
    idx = _indices("random", NV, MV - 4)
    out = np.random.default_rng(2).random(MV)
    ref = out.copy()
    for offset, values in folds:
        np.add.at(ref, idx + offset, values)
    _run(sdfg, idx=idx, val=val, out=out, N=NV, M=MV)
    assert np.allclose(out, ref, rtol=1e-12, atol=1e-12)


def test_two_ordered_folds_of_one_nest_are_both_bounded():
    """warpx_esirkepov_deposition: an empty memlet orders the second fold of a nest after the first. The pre-pass kept
    the first access node for that edge, a container the nest had no connector for any more."""
    body = dace.SDFG("deposit")
    body.add_array("ix", [N], dace.int64)
    body.add_array("v", [N], dace.float64)
    body.add_array("acc", [M], dace.float64)
    head, write = body.add_state("head", is_start_block=True), body.add_state("write")
    body.add_edge(head, write, dace.InterstateEdge(assignments={"a": "ix[i]"}))
    first = None
    for label, offset in (("near", 0), ("far", 3)):
        entry, exit_node = write.add_map(label, {"j": "0:2"}, schedule=dace.ScheduleType.Sequential)
        fold = write.add_tasklet(label, {"w"}, {"o"}, "o = w")
        sink = write.add_access("acc")
        write.add_memlet_path(write.add_access("v"), entry, fold, dst_conn="w", memlet=dace.Memlet("v[i]"))
        memlet = dace.Memlet(f"acc[a + j + {offset}]", wcr="lambda x, y: x + y")
        write.add_memlet_path(fold, exit_node, sink, src_conn="o", memlet=memlet)
        if first is not None:
            write.add_nedge(first, entry, dace.Memlet())
        first = sink
    sdfg = nest_over_particles("rp_ordered_folds", body, {"val": ("v", [N])})
    val = np.random.default_rng(1).random(NV)
    check_nest(sdfg, val, [(offset, val) for offset in (0, 1, 3, 4)])


def test_a_scan_behind_the_folded_values_leaves_the_row_pre_pass():
    """warpx_esirkepov_deposition: the values a nest folds come from a Scan. The pre-pass needs none of them, and it
    kept the Scan without its output."""
    body = dace.SDFG("deposit")
    body.add_array("ix", [N], dace.int64)
    body.add_array("v", [N, 4], dace.float64)
    body.add_array("acc", [M], dace.float64)
    body.add_transient("sums", [4], dace.float64)
    head, write = body.add_state("head", is_start_block=True), body.add_state("write")
    body.add_edge(head, write, dace.InterstateEdge(assignments={"a": "ix[i]"}))
    scan, sums = Scan("cumsum"), write.add_access("sums")
    write.add_node(scan)
    write.add_edge(write.add_access("v"), None, scan, Scan.INPUT_CONNECTOR_NAME, dace.Memlet("v[i, 0:4]"))
    write.add_edge(scan, Scan.OUTPUT_CONNECTOR_NAME, sums, None, dace.Memlet("sums[0:4]"))
    entry, exit_node = write.add_map("cells", {"j": "0:4"}, schedule=dace.ScheduleType.Sequential)
    fold = write.add_tasklet("fold", {"w"}, {"o"}, "o = w")
    write.add_memlet_path(sums, entry, fold, dst_conn="w", memlet=dace.Memlet("sums[j]"))
    memlet = dace.Memlet("acc[a + j]", wcr="lambda x, y: x + y")
    write.add_memlet_path(fold, exit_node, write.add_access("acc"), src_conn="o", memlet=memlet)
    sdfg = nest_over_particles("rp_scanned_values", body, {"val": ("v", [N, 4])})
    val = np.random.default_rng(1).random((NV, 4))
    sums_of = np.cumsum(val, axis=1)
    check_nest(sdfg, val, [(j, sums_of[:, j]) for j in range(4)])


def test_values_ordered_before_the_row_computation_leave_the_row_pre_pass():
    """warpx_esirkepov_deposition: empty memlets order the tasklets of the folded values before a write that stays. The
    pre-pass kept both tasklets for them, each with an ``o`` nothing took, and the code declared ``o`` twice."""
    body = dace.SDFG("deposit")
    body.add_array("ix", [N], dace.int64)
    body.add_array("v", [N], dace.float64)
    body.add_array("acc", [M], dace.float64)
    body.add_scalar("row", dace.int64, transient=True)
    values, write = body.add_state("values", is_start_block=True), body.add_state("write")
    body.add_edge(values, write, dace.InterstateEdge(assignments={"a": "row"}))
    index = values.add_tasklet("index", {"r"}, {"o"}, "o = r")
    values.add_edge(values.add_access("ix"), None, index, "r", dace.Memlet("ix[i]"))
    values.add_edge(index, "o", values.add_access("row"), None, dace.Memlet("row[0]"))
    for k in range(2):
        body.add_scalar(f"value_{k}", dace.float64, transient=True)
        value = values.add_tasklet(f"value_{k}", {"w"}, {"o"}, f"o = w + {k}.0")
        values.add_edge(values.add_access("v"), None, value, "w", dace.Memlet("v[i]"))
        values.add_edge(value, "o", values.add_access(f"value_{k}"), None, dace.Memlet(f"value_{k}[0]"))
        values.add_nedge(value, index, dace.Memlet())
        fold = write.add_tasklet(f"fold_{k}", {"w"}, {"o"}, "o = w")
        write.add_edge(write.add_access(f"value_{k}"), None, fold, "w", dace.Memlet(f"value_{k}[0]"))
        memlet = dace.Memlet(f"acc[a + {k}]", wcr="lambda x, y: x + y")
        write.add_edge(fold, "o", write.add_access("acc"), None, memlet)
    sdfg = nest_over_particles("rp_ordered_values", body, {"val": ("v", [N])})
    val = np.random.default_rng(1).random(NV)
    check_nest(sdfg, val, [(0, val), (1, val + 1.0)])


def test_dead_transient_output_of_nested_sdfg_is_pruned_inside_nest():
    """gromacs_nbnxm: an inner nested SDFG scatters into the target and also writes a local transient of the outer nest
    that only another scatter into the target reads. Replacing the target writes with row bounds makes that transient
    dead, so pruning drops its output connector from the inner nest; the inner nest must drop the disconnected array
    instead of keeping a non-transient descriptor with no parent connector."""
    leaf = dace.SDFG("leaf_pair")
    leaf.add_symbol("i", dace.int64)
    leaf.add_array("v", [N], dace.float64)
    leaf.add_array("fi", [2], dace.float64)
    leaf_state = leaf.add_state("leaf_write", is_start_block=True)
    leaf_task = leaf_state.add_tasklet("leaf_task", {"w"}, {"o0", "o1"}, "o0 = w\no1 = w * 2.0")
    leaf_state.add_edge(leaf_state.add_access("v"), None, leaf_task, "w", dace.Memlet("v[i]"))
    leaf_fi = leaf_state.add_access("fi")
    leaf_state.add_edge(leaf_task, "o0", leaf_fi, None, dace.Memlet("fi[0]"))
    leaf_state.add_edge(leaf_task, "o1", leaf_fi, None, dace.Memlet("fi[1]"))

    inner = dace.SDFG("inner_loop")
    inner.add_symbol("i", dace.int64)
    inner.add_array("ix", [N], dace.int64)
    inner.add_array("v", [N], dace.float64)
    inner.add_array("acc", [M], dace.float64)
    inner.add_array("fi", [2], dace.float64)
    inner_head = inner.add_state("inner_head", is_start_block=True)
    inner_state = inner.add_state("inner_step")
    inner.add_edge(inner_head, inner_state, dace.InterstateEdge(assignments={"row": "ix[i]"}))
    leaf_node = inner_state.add_nested_sdfg(leaf, {"v"}, {"fi"}, symbol_mapping={"N": "N", "i": "i"})
    inner_state.add_edge(inner_state.add_access("v"), None, leaf_node, "v", dace.Memlet("v[0:N]"))
    inner_state.add_edge(leaf_node, "fi", inner_state.add_access("fi"), None, dace.Memlet("fi[0:2]"))
    inner_fold = inner_state.add_tasklet("inner_fold", {"w"}, {"o"}, "o = w")
    inner_state.add_edge(inner_state.add_access("v"), None, inner_fold, "w", dace.Memlet("v[i]"))
    inner_state.add_edge(
        inner_fold,
        "o",
        inner_state.add_access("acc"),
        None,
        dace.Memlet("acc[row]", wcr="lambda x, y: x + y"),
    )

    body = dace.SDFG("outer_cluster")
    body.add_array("ix", [N], dace.int64)
    body.add_array("v", [N], dace.float64)
    body.add_array("acc", [M], dace.float64)
    body.add_transient("fi", [2], dace.float64)
    head, write = body.add_state("head", is_start_block=True), body.add_state("write")
    body.add_edge(head, write, dace.InterstateEdge(assignments={"a": "ix[i]"}))
    inner_node = head.add_nested_sdfg(inner, {"ix", "v"}, {"acc", "fi"}, symbol_mapping={"N": "N", "M": "M", "i": "i"})
    head.add_edge(head.add_access("ix"), None, inner_node, "ix", dace.Memlet("ix[0:N]"))
    head.add_edge(head.add_access("v"), None, inner_node, "v", dace.Memlet("v[0:N]"))
    head.add_edge(
        inner_node,
        "acc",
        head.add_access("acc"),
        None,
        dace.Memlet("acc[0:M]", wcr="lambda x, y: x + y", dynamic=True),
    )
    head.add_edge(inner_node, "fi", head.add_access("fi"), None, dace.Memlet("fi[0:2]"))
    use_fi = write.add_tasklet("use_fi", {"f0", "f1"}, {"o"}, "o = f0 + f1")
    fi_read = write.add_access("fi")
    write.add_edge(fi_read, None, use_fi, "f0", dace.Memlet("fi[0]"))
    write.add_edge(fi_read, None, use_fi, "f1", dace.Memlet("fi[1]"))
    write.add_edge(
        use_fi,
        "o",
        write.add_access("acc"),
        None,
        dace.Memlet("acc[a + 1]", wcr="lambda x, y: x + y"),
    )

    sdfg = nest_over_particles("rp_dead_nested_output", body, {"val": ("v", [N])})
    val = np.random.default_rng(1).random(NV)
    check_nest(sdfg, val, [(0, val), (1, 3.0 * val)])


if __name__ == "__main__":
    for p, m in [("sorted", MV), ("random", MV), ("reversed", MV), ("equal", MV), ("extremes", MV), ("random", 100003)]:
        test_float_sum_matches_add_at(p, m)
    for n in (0, 1, 3):
        test_fewer_iterations_than_threads(n)
    test_complex_sum_matches_add_at()
    for p in ("sorted", "random", "equal"):
        test_integer_histogram_is_exact(p)
    test_min_max_start_at_the_identity_and_are_exact(scatter_min, np.minimum)
    test_min_max_start_at_the_identity_and_are_exact(scatter_max, np.maximum)
    test_product_starts_at_one()
    test_bitwise_identities_are_exact()
    test_two_accumulators_of_different_types_each_have_a_range_copy()
    test_two_accumulators_with_different_indices_each_have_a_range_copy()
    test_multidimensional_rows_match_add_at("sorted")
    test_multidimensional_rows_match_add_at("random")
    test_element_corners_lulesh_shape()
    test_a_block_row_read_inside_the_block_loops_matches_add_at()
    test_scatter_under_a_sequential_loop()
    test_clamped_computed_index_is_re_evaluated()
    test_arithmetic_index_of_an_index_array()
    test_guarded_write_is_counted_only_where_it_runs()
    test_index_inside_a_data_dependent_loop()
    test_two_scatters_into_one_target_have_a_range_copy_per_map(scatter_twice, 2)
    test_two_scatters_into_one_target_have_a_range_copy_per_map(scatter_twice_over_one_range, 1)
    test_a_second_finalize_keeps_the_teams()
    test_a_row_owned_by_the_map_variable_is_left_alone()
    test_a_scatter_inside_another_parallel_scope_is_refused()
    test_a_packed_triangular_scatter_with_a_carried_index_matches_numpy()
    test_a_map_that_does_not_scatter_is_left_alone(elementwise_add)
    test_a_map_that_does_not_scatter_is_left_alone(gather_sum)
    test_a_persistent_accumulator_of_a_range_private_map_has_a_range_copy()
    test_an_index_read_through_a_view_of_the_map_state_is_sliced()
    test_a_row_stride_spelled_as_a_power_is_contiguous()
    test_an_index_a_sequential_loop_computes_per_iteration_is_a_scatter_target()
    test_two_ordered_folds_of_one_nest_are_both_bounded()
    test_a_scan_behind_the_folded_values_leaves_the_row_pre_pass()
    test_values_ordered_before_the_row_computation_leave_the_row_pre_pass()
    test_dead_transient_output_of_nested_sdfg_is_pruned_inside_nest()
