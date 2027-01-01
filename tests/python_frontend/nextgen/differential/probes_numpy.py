"""NumPy / scientific-code probes. Each function is ordinary NumPy code; the harness compares DaCe against CPython."""

import numpy as np
from harness import probe

V = lambda: (np.arange(10, dtype=np.float64),)
VI = lambda: (np.arange(10, dtype=np.int64),)
M = lambda: (np.arange(20, dtype=np.float64).reshape(4, 5).copy(),)
VV = lambda: (np.arange(10, dtype=np.float64), np.arange(10, dtype=np.float64)[::-1].copy())

# ------------------------------------------------------------------------------------------- basic indexing


@probe("np.indexing", V)
def negative_and_step_slices(A):
    return A[-1], A[-3:], A[::-2], A[7:2:-2], A[::3].sum(), A[-8:-2:2]


@probe("np.indexing", M)
def ellipsis_newaxis(B):
    return B[..., 0], B[1, ...], B[:, np.newaxis, 2].shape, B[None].shape, B[1:3, ::2]


@probe("np.indexing", V)
def view_write_through(A):
    B = A[2:5]
    B[0] = 100.0  # B is a view: A[2] changes
    C = A[::2]
    C[:] = -1.0
    return A.copy()


@probe("np.indexing", V)
def view_of_view_and_base(A):
    B = A[1:9]
    C = B[::2]
    C[1] = 55.0
    A[1] = 77.0  # visible through B and C
    return B[0], C[0], A[3]


@probe("np.indexing", V)
def copy_is_independent(A):
    B = A.copy()
    C = np.array(A)
    D = A[2:5] + 0
    B[0] = 9
    C[1] = 9
    D[0] = 9
    return A[0], A[1], A[2]


@probe("np.indexing", V)
def name_alias_is_same_array(A):
    B = A
    B[0] = 42.0
    B += 1.0  # in place, also visible through A
    return A[0], A[1], B is A


@probe("np.indexing", V)
def rebinding_does_not_mutate_caller(A):
    A = A * 2  # new array; the caller's array is untouched
    A[0] = -5.0
    return A[0], A[1]


@probe("np.indexing", V)
def augassign_mutates_caller(A):
    A += 1.0
    A *= 2.0
    return A[0]


@probe("np.indexing", V)
def overlapping_slice_assign(A):
    A[1:] = A[:-1]  # NumPy behaves as if the right-hand side were copied first
    return A.copy()


@probe("np.indexing", V)
def overlapping_slice_augassign(A):
    A[1:] += A[:-1]
    A[:-1] -= A[1:]
    return A.copy()


@probe("np.indexing", V)
def overlapping_reversed_assign(A):
    A[:] = A[::-1]
    return A.copy()


@probe("np.indexing", VV)
def aliased_arguments(A, B):
    A[1:] = B[:-1] * 2
    return A.sum()


def _alias_args():
    A = np.arange(10, dtype=np.float64)
    return (A, A)


@probe("np.indexing", _alias_args, note="the same array passed twice")
def same_array_passed_twice(A, B):
    for i in range(1, A.shape[0]):
        A[i] = B[i - 1] + 1.0  # loop-carried through the alias
    return A[-1]


@probe("np.indexing", V)
def out_of_bounds_read(A):
    return A[10]


@probe("np.indexing", V)
def out_of_bounds_write(A):
    A[12] = 1.0
    return 0


@probe("np.indexing", V)
def out_of_bounds_slice_clamps(A):
    return A[5:100].shape[0], A[-100:3].shape[0], A[20:].shape[0]


@probe("np.indexing", lambda: (np.arange(10, dtype=np.float64), -3))
def runtime_negative_index(A, i):
    A[i] = 99.0
    return A[i - 1], A[i]


# ---------------------------------------------------------------------------------------- advanced indexing


@probe("np.advanced", lambda: (np.arange(10, dtype=np.float64), np.array([1, 3, 3, -1])))
def integer_array_read(A, idx):
    return A[idx], A[[0, 2]], A[idx[::-1]].sum()


@probe("np.advanced", lambda: (np.zeros(6), np.array([1, 3, 3, 3, 5])))
def integer_array_augassign_duplicates(A, idx):
    A[idx] += 1.0  # buffered: each unique index is incremented once
    return A.copy()


@probe("np.advanced", lambda: (np.zeros(6), np.array([1, 3, 3, 3, 5])))
def add_at_duplicates(A, idx):
    np.add.at(A, idx, 1.0)  # unbuffered: index 3 is incremented three times
    return A.copy()


@probe("np.advanced", lambda: (np.zeros(6), np.array([1, 3, 3]), np.array([10.0, 20.0, 30.0])))
def integer_array_assign_duplicates_last_wins(A, idx, vals):
    A[idx] = vals
    return A.copy()


@probe("np.advanced", V)
def boolean_mask_read(A):
    m = A > 4.5
    return A[m], A[A % 2 == 0].sum(), A[~m].shape[0], np.count_nonzero(m)


@probe("np.advanced", V)
def boolean_mask_assign(A):
    A[A > 6] = 0.0
    A[A < 2] += 100.0
    m = (A > 2) & (A < 5)
    A[m] = A[m] * -1
    return A.copy()


@probe("np.advanced", M)
def mixed_basic_advanced_axis_order(B):
    C = np.arange(24, dtype=np.float64).reshape(2, 3, 4)
    r1 = C[:, [0, 2], :].shape
    r2 = C[[0, 1], :, [1, 2]].shape  # advanced indices separated by a slice go first: (2, 3)
    r3 = C[0, :, [1, 2]].shape  # (2, 3)
    return r1, r2, r3, B[[0, 2]][:, [1, 3]], B[[0, 2], [1, 3]]


@probe("np.advanced", M)
def boolean_mask_2d_and_where(B):
    rows = B.sum(axis=1) > 30
    out = np.where(B > 7, B, -B)
    nz = np.nonzero(B[0] > 1)[0]
    return B[rows].shape, out, nz, np.argwhere(B > 17).shape


@probe("np.advanced", V)
def fancy_index_is_a_copy(A):
    B = A[[1, 2, 3]]
    B[0] = 500.0  # must not write through
    return A[1]


# ------------------------------------------------------------------------------- elementwise and dtypes


@probe("np.elementwise", VV)
def arithmetic_broadcasting(A, B):
    C = A.reshape(10, 1) + B.reshape(1, 10)
    D = (A * 2 - B / 3) ** 2
    E = np.ones((3, 1)) * np.arange(4)
    return C.shape, C[3, 4], D.sum(), E, (A[:, None] > B[None, :]).sum()


@probe("np.elementwise", VI)
def integer_floor_div_mod_negative(A):
    B = A - 5
    return B // 3, B % 3, B // -3, B % -3, np.fmod(B, 3), np.remainder(B, 3)


@probe("np.elementwise", VI)
def integer_true_div_and_power(A):
    B = A + 1
    return B / 2, (B**2).dtype.kind, (B / B).dtype.kind, 2.0**B, B**0.5


@probe("np.elementwise", lambda: (np.array([100, 120, 127], dtype=np.int8),))
def int8_wraparound(A):
    B = A + A  # stays int8 and wraps
    C = A * np.int8(2)
    return B, C, B.dtype.itemsize, (A + 200).dtype.itemsize


@probe("np.elementwise", lambda: (np.array([1, 2, 3], dtype=np.uint8), np.array([1.5], dtype=np.float32)))
def promotion_rules(A, F):
    return (
        (A + 1).dtype.name,
        (A + 1.5).dtype.name,
        (F + 1).dtype.name,
        (F + 1.5).dtype.name,
        (F * A).dtype.name,
        (A - 2),
        (F + np.float64(1)).dtype.name,
    )


@probe("np.elementwise", lambda: (np.array([1, 2, 3], dtype=np.uint8),))
def unsigned_underflow(A):
    return A - np.uint8(2), (-A.astype(np.int16))


@probe("np.elementwise", lambda: (np.array([1.0, 0.0, -1.0, np.nan]),))
def nan_inf_semantics(A):
    with np.errstate(all="ignore"):
        B = 1.0 / A
        return (
            B,
            np.isnan(A),
            np.isinf(B),
            np.nanmax(A),
            np.max(A),
            np.maximum(A, 0.0),
            np.fmax(A, 0.0),
            np.sign(A),
            np.sqrt(A),
        )


@probe("np.elementwise", lambda: (np.array([0, 5], dtype=np.int64),))
def integer_array_div_by_zero(A):
    with np.errstate(all="ignore"):
        return A // A[0], A % A[0]


@probe("np.elementwise", V)
def ufuncs_and_methods(A):
    return (
        np.sin(A).sum(),
        np.exp(-A)[3],
        np.abs(A - 5),
        np.clip(A, 2, 6),
        np.minimum(A, 4),
        np.floor(A / 3),
        np.round(A / 4),
        np.rint(A / 4),
        A.clip(1, 3).sum(),
        np.sqrt(A).astype(np.int32),
        np.hypot(A, A)[2],
        np.logical_and(A > 2, A < 7).sum(),
    )


@probe("np.elementwise", V)
def ufunc_out_where_kwargs(A):
    B = np.zeros(10)
    np.add(A, 1.0, out=B)
    C = np.full(10, -1.0)
    np.multiply(A, 2.0, out=C, where=A > 4)
    D = np.add.reduce(A)
    E = np.add.accumulate(A)
    F = np.multiply.outer(A[:3], A[:2])
    return B, C, D, E, F


@probe("np.elementwise", V)
def comparisons_and_bool_arrays(A):
    m = (A > 2) & ~(A > 7) | (A == 0)
    return (
        m,
        m.sum(),
        m.any(),
        m.all(),
        np.any(A > 8),
        (A == A).all(),
        m.astype(np.float64).mean(),
        np.array_equal(A, A),
    )


@probe("np.elementwise", lambda: (np.arange(6, dtype=np.float64).reshape(2, 3).copy(),))
def complex_arrays(B):
    Z = B + 1j * B[::-1]
    return Z.real, Z.imag.sum(), np.abs(Z), (Z * Z.conj()).real, np.angle(Z[0, 1]), Z.dtype.name


@probe("np.elementwise", V)
def scalar_extraction_types(A):
    x = A[3]
    y = int(A[4])
    z = float(A.sum())
    w = A[3] > 2
    return type(x).__name__, x.item(), y, z, bool(w), A[3].dtype.name


@probe("np.elementwise", V)
def array_truthiness_error(A):
    if A > 3:  # ValueError: ambiguous truth value
        return 1
    return 0


# ---------------------------------------------------------------------------------------------- reductions


@probe("np.reductions", M)
def reductions_axis_keepdims(B):
    return (
        B.sum(),
        B.sum(axis=0),
        B.sum(axis=1, keepdims=True),
        B.mean(axis=-1),
        B.max(axis=0),
        B.min(),
        B.prod(axis=1),
        B.std(),
        B.var(axis=0),
        np.sum(B, axis=(0, 1)),
        B.argmax(),
        B.argmin(axis=1),
        np.cumsum(B, axis=1)[1],
        np.cumprod(B[0, 1:]),
        np.median(B),
        np.ptp(B),
    )


@probe("np.reductions", lambda: (np.array([], dtype=np.float64),))
def reductions_on_empty(A):
    return A.sum(), A.prod(), A.shape[0], np.any(A), np.all(A)


@probe("np.reductions", lambda: (np.array([200, 100], dtype=np.uint8), np.array([True, True, False])))
def reduction_result_dtypes(A, T):
    return A.sum(), A.sum().dtype.name, T.sum(), A.mean(), A.sum(dtype=np.uint8), np.add.reduce(A, dtype=np.float32)


@probe("np.reductions", lambda: (np.array([1e16, 1.0, -1e16, 1.0] * 4),))
def float_summation_order(A):
    s = 0.0
    for i in range(A.shape[0]):
        s += A[i]  # sequential order is observable in floating point
    return s


@probe("np.reductions", V)
def manual_accumulations(A):
    s = 0.0
    p = 1.0
    mx = -1e30
    cnt = 0
    for i in range(A.shape[0]):
        s += A[i]
        p *= 1.0 + A[i] / 10.0
        mx = max(mx, A[i] * (9 - A[i]))
        if A[i] > 3.5:
            cnt += 1
    return s, p, mx, cnt


@probe("np.reductions", V)
def accumulator_read_in_loop(A):
    s = 0.0
    out = np.zeros(10)
    for i in range(10):
        s += A[i]
        out[i] = s  # prefix sum: the accumulator is read every iteration
    return out


@probe("np.reductions", V)
def non_associative_accumulation(A):
    s = 1000.0
    d = 1.0
    for i in range(1, 10):
        s -= A[i]
        d = d / (A[i] + 1.0) + 1.0
    return s, d


@probe("np.reductions", lambda: (np.zeros(5), np.array([0, 2, 2, 4, 2, 0])))
def histogram_indirect_accumulate(H, idx):
    for i in range(idx.shape[0]):
        H[idx[i]] += 1.0
    return H.copy()


# ---------------------------------------------------------------------------- creation / shapes / dynamic


@probe("np.shapes", lambda: (7,))
def runtime_sized_creation(n):
    A = np.zeros(n)
    B = np.ones((n, 2), dtype=np.int32)
    C = np.arange(n * 2).reshape(n, 2)
    D = np.linspace(0.0, 1.0, n)
    E = np.full((2, n), 3.5)
    F = np.eye(n)[1]
    G = np.empty_like(A)
    G[:] = 2
    return A.shape, B.sum(), C[3, 1], D[-1], E.sum(), F, G.sum(), np.zeros_like(C).dtype.name, np.arange(0.0, 1.0, 0.25)


@probe("np.shapes", M)
def reshape_transpose_views(B):
    R = B.reshape(5, 4)
    R[0, 0] = -9.0  # reshape of a contiguous array is a view
    T = B.T
    T[1, 0] = -8.0  # transpose is a view
    F = B.flatten()
    F[2] = -7.0  # flatten is a copy
    Rv = B.ravel()
    Rv[3] = -6.0  # ravel of a contiguous array is a view
    return (
        B[0],
        T.shape,
        B.reshape(-1).shape,
        np.swapaxes(B, 0, 1).shape,
        np.squeeze(B[:1]).shape,
        np.expand_dims(B, 1).shape,
    )


@probe("np.shapes", VV)
def concatenate_stack_dynamic(A, B):
    C = np.concatenate([A, B[:3]])
    D = np.stack([A, B], axis=1)
    E = np.hstack((A[:2], B[:2]))
    F = np.vstack((A, B))
    G = np.append(A, 5.0)
    H = np.tile(A[:2], 3)
    I = np.repeat(A[:3], 2)
    return C.shape, D.shape, E, F.shape, G.shape, H, I, np.split(A, 2)[1], np.roll(A, 3), np.flip(A)[0]


@probe("np.shapes", lambda: (np.array([3.0, 1.0, 2.0, 3.0, 1.0]),))
def data_dependent_sizes(A):
    u = np.unique(A)
    s = np.sort(A)
    order = np.argsort(A, kind="stable")
    big = A[A > 1.5]
    grown = []
    for x in A:
        if x > 1.5:
            grown.append(x * 2)  # noqa: PERF401
    return (
        u,
        s,
        order,
        big.shape[0],
        np.array(grown),
        np.searchsorted(s, 2.5),
        np.bincount(A.astype(np.int64)),
        np.diff(A),
    )


@probe("np.shapes", M)
def shape_attributes(B):
    n, m = B.shape
    return (
        n,
        m,
        B.ndim,
        B.size,
        len(B),
        B.dtype.name,
        B.itemsize,
        B.nbytes,
        B.T.shape,
        B.flags["C_CONTIGUOUS"],
        B[0].shape == (m,),
    )


@probe("np.shapes", M)
def iterate_over_array(B):
    tot = 0.0
    for row in B:
        for x in row:
            tot += x
        row[0] = -1.0  # rows are views
    lst = [float(r.sum()) for r in B]
    return tot, B[:, 0], lst, [x for x in B[1] if x > 6]


@probe("np.shapes", lambda: (np.float64(3.5), np.array(2.5), np.int32(7)))
def zero_dim_and_numpy_scalars(x, z, k):
    return x * 2, z + 1, z.shape, z.ndim, float(z), k // 2, (k * 2**30).dtype.name, x.is_integer()


@probe("np.shapes", lambda: (5,))
def array_shape_changes_on_rebinding(n):
    A = np.zeros(n)
    for it in range(3):
        A = np.concatenate([A, np.ones(it + 1)])  # shape changes every iteration
    return A.shape[0], A.sum()


def _varying(i):
    return ([np.arange(10, dtype=np.float64), np.arange(4, dtype=np.float64), np.arange(6, dtype=np.int32)][i],)


@probe("np.shapes", _varying, calls=3, note="second and third call use a different shape and dtype")
def recompile_on_new_shape_and_dtype(A):
    return A.sum(), A.shape[0], A.dtype.name


# ------------------------------------------------------------------------------------------ linear algebra


@probe("np.linalg", M)
def matmul_dot_einsum(B):
    v = np.arange(5, dtype=np.float64)
    G = B @ B.T
    return (
        G,
        B @ v,
        np.dot(v, v),
        np.dot(B, v),
        np.einsum("ij,kj->ik", B, B)[1, 2],
        np.einsum("ii", G),
        np.outer(v[:2], v[:3]),
        np.inner(v, v),
        np.trace(G),
        np.tensordot(B, B.T, axes=1)[0, 0],
        np.vdot(v, v),
        np.kron(v[:2], v[:2]),
    )


@probe("np.linalg", lambda: (np.array([[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]]),))
def linalg_solvers(S):
    b = np.array([1.0, 2.0, 3.0])
    x = np.linalg.solve(S, b)
    L = np.linalg.cholesky(S)
    w = np.linalg.eigvalsh(S)
    return (
        x,
        L,
        w,
        np.linalg.inv(S)[0],
        np.linalg.det(S),
        np.linalg.norm(S),
        np.linalg.norm(b, 1),
        np.linalg.matrix_rank(S),
    )


@probe("np.linalg", V)
def fft_random_misc(A):
    F = np.fft.fft(A)
    rng = np.random.default_rng(42)
    r = rng.random(3)
    np.random.seed(0)
    q = np.random.rand(2)
    return (
        np.abs(F)[1],
        np.fft.ifft(F).real,
        r,
        q,
        np.convolve(A[:3], A[:2]),
        np.interp(2.5, A, A * 2),
        np.polyval([1.0, 2.0], A[:2]),
        np.cross(A[:3], A[3:6]),
    )


# ----------------------------------------------------------------------------------------- scientific kernels


@probe("np.kernels", lambda: (np.linspace(0.0, 1.0, 12).copy(), 5))
def jacobi_1d(A, steps):
    B = np.zeros_like(A)
    for t in range(steps):
        B[1:-1] = 0.33333 * (A[:-2] + A[1:-1] + A[2:])
        A[1:-1] = 0.33333 * (B[:-2] + B[1:-1] + B[2:])
    return A.copy()


@probe("np.kernels", lambda: (np.linspace(0.0, 1.0, 12).copy(), 5))
def gauss_seidel_in_place(A, steps):
    for t in range(steps):
        for i in range(1, A.shape[0] - 1):
            A[i] = 0.5 * (A[i - 1] + A[i + 1])  # loop-carried dependence: must stay sequential
    return A.copy()


@probe("np.kernels", lambda: (np.arange(16, dtype=np.float64).reshape(4, 4).copy() + np.eye(4) * 20,))
def lu_in_place(A):
    n = A.shape[0]
    for k in range(n):
        A[k + 1 :, k] /= A[k, k]
        A[k + 1 :, k + 1 :] -= np.outer(A[k + 1 :, k], A[k, k + 1 :])
    return A.copy()


@probe("np.kernels", lambda: (np.arange(30, dtype=np.float64).reshape(5, 6).copy(),))
def stencil_2d_with_boundaries(u):
    v = u.copy()
    for it in range(3):
        v[1:-1, 1:-1] = 0.25 * (u[:-2, 1:-1] + u[2:, 1:-1] + u[1:-1, :-2] + u[1:-1, 2:])
        v[0, :] = v[1, :]
        v[:, -1] = v[:, -2]
        u, v = v, u  # swap of array references
    return u.copy(), v.copy()


@probe("np.kernels", lambda: (np.array([0.3, 0.9, 0.1, 0.7, 0.5]),))
def convergence_loop(x):
    it = 0
    err = 1.0
    while err > 1e-6 and it < 200:
        new = np.cos(x)
        err = float(np.max(np.abs(new - x)))
        x = new
        it += 1
    return it, x


@probe("np.kernels", lambda: (np.array([5.0, 3.0, 8.0, 1.0, 9.0, 2.0]),))
def bubble_sort_in_place(A):
    n = A.shape[0]
    swaps = 0
    for i in range(n):
        for j in range(n - 1 - i):
            if A[j] > A[j + 1]:
                A[j], A[j + 1] = A[j + 1], A[j]
                swaps += 1
    return swaps


@probe("np.kernels", lambda: (np.arange(12, dtype=np.float64).reshape(3, 4).copy(), np.arange(4, dtype=np.float64)))
def nested_function_kernel(B, v):
    def axpy(a, x, y):
        y += a * x  # in place on the caller's row view

    def rowsum(r):
        return r.sum()

    for i in range(B.shape[0]):
        axpy(float(i), v, B[i])
    return [rowsum(B[i]) for i in range(B.shape[0])], B.copy()


@probe("np.kernels", lambda: (np.zeros((6, 2)), 0.1))
def structured_particles(P, dt):
    dt_ = np.dtype([("pos", np.float64), ("vel", np.float64)])
    S = np.zeros(4, dtype=dt_)
    S["vel"] = np.arange(4)
    for step in range(3):
        S["pos"] += S["vel"] * dt
    P[:4, 0] = S["pos"]
    return S["pos"].sum(), P[:, 0].copy()
