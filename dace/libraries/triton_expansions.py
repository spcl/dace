# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The ``Triton`` expansions of the BLAS and reduction nodes: one launch of a Triton kernel over CuPy arrays.

A tile kernel of the Triton dialect is a GPU map over tile nodes. A GPU library node is no such map, so the Python
backend ran it as a CuPy call, which leaves the generated module without a Triton kernel. These expansions launch a
kernel of this file instead. The kernels take the strides of their operands, so a transposed or strided subset runs
without a copy. A node outside what a kernel covers (an integer or complex type, a subset of unexpected rank, a host
operand) is refused with ``NotImplementedError`` and falls back to its ``CuPy`` expansion.

The module the backend writes holds the source of each kernel its code names (:func:`sources_used`), after the tile
kernels, and every kernel is named ``kernel_*``, as the tile kernels are.
"""

import re

from dace import dtypes, symbolic
from dace.frontend.operations import detect_reduction_type
from dace.libraries.blas.nodes.axpy import Axpy
from dace.libraries.blas.nodes.batched_matmul import BatchedMatMul
from dace.libraries.blas.nodes.dot import Dot
from dace.libraries.blas.nodes.gemm import Gemm
from dace.libraries.blas.nodes.gemv import Gemv
from dace.libraries.blas.nodes.ger import Ger
from dace.libraries.python_expansions import REDUCTIONS, Operands, register
from dace.libraries.standard.nodes.reduce import Reduce

#: The name every expansion here registers under.
IMPLEMENTATION = "Triton"

#: The element types the kernels compute in.
FLOATS = (dtypes.float32, dtypes.float64)

#: Each kernel (a ``@triton.jit`` function) with the launcher that calls it, by the launcher's name. A launcher takes
#: CuPy arrays and Python numbers.
SOURCES: dict[str, str] = {
    "launch_matmul": '''\
@triton.jit
def kernel_blas_matmul(a, b, c, M, N, K, sab, sam, sak, sbb, sbk, sbn, scb, scm, scn, co,
                       ACC: tl.constexpr, BETA: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    tiles_n = tl.cdiv(N, BN)
    batch = tl.program_id(0) // (tl.cdiv(M, BM) * tiles_n)
    pid = tl.program_id(0) % (tl.cdiv(M, BM) * tiles_n)
    rm = (pid // tiles_n) * BM + tl.arange(0, BM)
    rn = (pid % tiles_n) * BN + tl.arange(0, BN)
    acc = tl.zeros([BM, BN], dtype=ACC)
    for k in range(0, K, BK):
        rk = k + tl.arange(0, BK)
        at = tl.load(a + batch * sab + rm[:, None] * sam + rk[None, :] * sak,
                     mask=(rm[:, None] < M) & (rk[None, :] < K), other=0).to(ACC)
        bt = tl.load(b + batch * sbb + rk[:, None] * sbk + rn[None, :] * sbn,
                     mask=(rk[:, None] < K) & (rn[None, :] < N), other=0).to(ACC)
        acc += tl.dot(at, bt, input_precision="ieee")
    at_c = c + batch * scb + rm[:, None] * scm + rn[None, :] * scn
    inside = (rm[:, None] < M) & (rn[None, :] < N)
    out = tl.load(co) * acc
    if BETA:
        out += tl.load(co + 1) * tl.load(at_c, mask=inside, other=0).to(ACC)
    tl.store(at_c, out.to(c.dtype.element_ty), mask=inside)


def launch_matmul(a, b, c, alpha, beta, use_beta):
    """``c = alpha * a @ b + beta * c`` over matrices, or over stacks of them: ``a`` and ``c`` carry the batch dims
    ``b`` may lack."""
    m, k = a.shape[-2:]
    n = b.shape[-1]
    batch = int(np.prod(a.shape[:-2]))
    if m == 0 or n == 0 or batch == 0:
        return
    a3 = a.reshape(batch, m, k)
    b3 = b[None] if b.ndim == 2 else b.reshape(batch, k, n)
    c3 = c.view()
    copied = False
    try:
        c3.shape = (batch, m, n)
    except AttributeError:
        copied = True
        c3 = cupy.empty((batch, m, n), dtype=c.dtype)
        if use_beta:
            c3[...] = c.reshape(batch, m, n)
    wide = c.dtype == np.float64
    tile = (32, 32, 16) if wide else (64, 64, 32)
    sa, sb, sc = ([s // x.itemsize for s in x.strides] for x in (a3, b3, c3))
    if b.ndim == 2:
        sb[0] = 0
    steps = [*sa, *sb, *sc]
    grid = (batch * triton.cdiv(m, tile[0]) * triton.cdiv(n, tile[1]),)
    kernel_blas_matmul[grid](
        TritonPointer(a3), TritonPointer(b3), TritonPointer(c3), m, n, k, *steps,
        TritonPointer(cupy.asarray([alpha, beta], dtype=c.dtype)),
        ACC=tl.float64 if wide else tl.float32, BETA=use_beta, BM=tile[0], BN=tile[1], BK=tile[2])
    if copied:
        cupy.copyto(c, c3.reshape(c.shape))''',
    "launch_gemv": '''\
@triton.jit
def kernel_blas_gemv(a, x, y, M, K, sam, sak, sx, sy, co,
                     ACC: tl.constexpr, BETA: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr):
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    acc = tl.zeros([BM], dtype=ACC)
    for k in range(0, K, BK):
        rk = k + tl.arange(0, BK)
        at = tl.load(a + rm[:, None] * sam + rk[None, :] * sak,
                     mask=(rm[:, None] < M) & (rk[None, :] < K), other=0).to(ACC)
        xt = tl.load(x + rk * sx, mask=rk < K, other=0).to(ACC)
        acc += tl.sum(at * xt[None, :], axis=1)
    out = tl.load(co) * acc
    if BETA:
        out += tl.load(co + 1) * tl.load(y + rm * sy, mask=rm < M, other=0).to(ACC)
    tl.store(y + rm * sy, out.to(y.dtype.element_ty), mask=rm < M)


def launch_gemv(a, x, y, alpha, beta, use_beta):
    """``y = alpha * a @ x + beta * y``."""
    m, k = a.shape
    if m == 0:
        return
    wide = y.dtype == np.float64
    block = 32 if wide else 64
    steps = [a.strides[0] // a.itemsize, a.strides[1] // a.itemsize, x.strides[0] // x.itemsize, y.strides[0] // y.itemsize]
    kernel_blas_gemv[(triton.cdiv(m, block),)](
        TritonPointer(a), TritonPointer(x), TritonPointer(y), m, k, *steps, TritonPointer(cupy.asarray([alpha, beta], dtype=y.dtype)),
        ACC=tl.float64 if wide else tl.float32, BETA=use_beta, BM=block, BK=64)''',
    "launch_dot": '''\
@triton.jit
def kernel_blas_dot(x, y, out, N, sx, sy, ACC: tl.constexpr, BLOCK: tl.constexpr):
    acc = tl.zeros([BLOCK], dtype=ACC)
    for start in range(tl.program_id(0) * BLOCK, N, tl.num_programs(0) * BLOCK):
        r = start + tl.arange(0, BLOCK)
        xt = tl.load(x + r * sx, mask=r < N, other=0).to(ACC)
        yt = tl.load(y + r * sy, mask=r < N, other=0).to(ACC)
        acc += xt * yt
    tl.atomic_add(out, tl.sum(acc, axis=0).to(out.dtype.element_ty))


def launch_dot(x, y, out):
    """``out[0] = x . y``, where ``out`` holds zero."""
    n = x.shape[0]
    if n == 0:
        return
    wide = out.dtype == np.float64
    programs = min(triton.cdiv(n, 1024), 1024)
    kernel_blas_dot[(programs,)](
        TritonPointer(x), TritonPointer(y), TritonPointer(out), n, x.strides[0] // x.itemsize,
        y.strides[0] // y.itemsize, ACC=tl.float64 if wide else tl.float32, BLOCK=1024)''',
    "launch_ger": '''\
@triton.jit
def kernel_blas_ger(x, y, a, res, M, N, sx, sy, sam, san, srm, srn, co, BM: tl.constexpr, BN: tl.constexpr):
    tiles_n = tl.cdiv(N, BN)
    rm = (tl.program_id(0) // tiles_n) * BM + tl.arange(0, BM)
    rn = (tl.program_id(0) % tiles_n) * BN + tl.arange(0, BN)
    inside = (rm[:, None] < M) & (rn[None, :] < N)
    xt = tl.load(x + rm * sx, mask=rm < M, other=0)
    yt = tl.load(y + rn * sy, mask=rn < N, other=0)
    at = tl.load(a + rm[:, None] * sam + rn[None, :] * san, mask=inside, other=0)
    out = tl.load(co) * xt[:, None] * yt[None, :] + at
    tl.store(res + rm[:, None] * srm + rn[None, :] * srn, out.to(res.dtype.element_ty), mask=inside)


def launch_ger(x, y, a, res, alpha):
    """``res = alpha * outer(x, y) + a``."""
    m, n = a.shape
    if m == 0 or n == 0:
        return
    steps = [s // t.itemsize for t in (x, y, a, res) for s in t.strides]
    kernel_blas_ger[(triton.cdiv(m, 32) * triton.cdiv(n, 32),)](
        TritonPointer(x), TritonPointer(y), TritonPointer(a), TritonPointer(res), m, n, *steps, TritonPointer(cupy.asarray([alpha], dtype=res.dtype)),
        BM=32, BN=32)''',
    "launch_axpy": '''\
@triton.jit
def kernel_blas_axpy(x, y, res, N, sx, sy, sr, co, BLOCK: tl.constexpr):
    r = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    xt = tl.load(x + r * sx, mask=r < N, other=0)
    yt = tl.load(y + r * sy, mask=r < N, other=0)
    tl.store(res + r * sr, (tl.load(co) * xt + yt).to(res.dtype.element_ty), mask=r < N)


def launch_axpy(x, y, res, alpha):
    """``res = alpha * x + y``."""
    n = x.shape[0]
    if n == 0:
        return
    steps = [t.strides[0] // t.itemsize for t in (x, y, res)]
    kernel_blas_axpy[(triton.cdiv(n, 1024),)](
        TritonPointer(x), TritonPointer(y), TritonPointer(res), n, *steps, TritonPointer(cupy.asarray([alpha], dtype=res.dtype)), BLOCK=1024)''',
    "launch_reduce": '''\
@triton.jit
def kernel_reduce_rows(x, out, C, srow, scol, OP: tl.constexpr, ACC: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    if OP == 0:
        acc = tl.zeros([BLOCK], dtype=ACC)
    elif OP == 1:
        acc = tl.full([BLOCK], 1, dtype=ACC)
    elif OP == 2:
        acc = tl.full([BLOCK], float("inf"), dtype=ACC)
    else:
        acc = tl.full([BLOCK], float("-inf"), dtype=ACC)
    for start in range(0, C, BLOCK):
        r = start + tl.arange(0, BLOCK)
        v = tl.load(x + row * srow + r * scol, mask=r < C, other=0).to(ACC)
        if OP == 0:
            acc += tl.where(r < C, v, 0)
        elif OP == 1:
            acc *= tl.where(r < C, v, 1)
        elif OP == 2:
            acc = tl.minimum(acc, tl.where(r < C, v, float("inf")))
        else:
            acc = tl.maximum(acc, tl.where(r < C, v, float("-inf")))
    if OP == 0:
        total = tl.sum(acc, axis=0)
    elif OP == 1:
        total = tl.reduce(acc, 0, tile_multiply)
    elif OP == 2:
        total = tl.min(acc, axis=0)
    else:
        total = tl.max(acc, axis=0)
    tl.store(out + row, total.to(out.dtype.element_ty))


def launch_reduce(x, axes, op, out):
    """``out = op-reduce(x, axes)``, ``op`` being 0 (sum), 1 (product), 2 (minimum) or 3 (maximum)."""
    rows = cupy.moveaxis(x, axes, range(x.ndim - len(axes), x.ndim))
    rows = rows.reshape(-1, int(np.prod([x.shape[a] for a in axes])))
    if rows.shape[0] == 0:
        return
    result = cupy.empty(rows.shape[0], dtype=out.dtype)
    kernel_reduce_rows[(rows.shape[0],)](
        TritonPointer(rows), TritonPointer(result), rows.shape[1], rows.strides[0] // rows.itemsize,
        rows.strides[1] // rows.itemsize, OP=op, ACC=tl.float64 if out.dtype == np.float64 else tl.float32,
        BLOCK=1024)
    cupy.copyto(out, result.reshape(out.shape), casting="unsafe")''',
}
#: The reduction each ``OP`` of the reduce kernel stands for.
OPERATIONS = {"sum": 0, "prod": 1, "min": 2, "max": 3}
LAUNCHER = re.compile(r"\blaunch_\w+")


def sources_used(function: str) -> list[str]:
    """The source of every kernel and launcher the code ``function`` names, a kernel before its launcher."""
    return [SOURCES[name] for name in dict.fromkeys(LAUNCHER.findall(function)) if name in SOURCES]


def require_gpu_floats(o: Operands, *conns: str) -> None:
    if o.xp != "cupy":
        raise NotImplementedError(f"{o.node.label}: the Triton kernels take GPU operands")
    for conn in conns:
        edge = o.inputs.get(conn) or o.outputs[conn]
        if o.sdfg.arrays[edge.data.data].dtype not in FLOATS:
            raise NotImplementedError(f"{o.node.label}: the Triton kernels take float32 and float64")


def require_rank(o: Operands, conn: str, rank: int) -> None:
    edge = o.inputs.get(conn) or o.outputs[conn]
    # One element reaches the tasklet as a value, not as an array view
    if edge.data.subset.dims() != rank or edge.data.subset.num_elements() == 1:
        raise NotImplementedError(f"{o.node.label}: {conn} is not a rank {rank} operand")


def accumulates_in_place(o: Operands, conn: str) -> bool:
    """Whether the node adds ``beta`` times the output ``conn`` it overwrites: its input ``conn`` is that output."""
    if conn not in o.node.in_connectors:
        return False
    source, target = o.inputs[conn].data, o.outputs[conn].data
    if source.data != target.data or source.subset != target.subset:
        raise NotImplementedError(f"{o.node.label}: beta scales an array other than the output")
    return True


def scalar(o: Operands, value, conn: str | None = None) -> str:
    return f"float({o.coefficient(value, conn)})"


def product(o: Operands, use_beta: bool) -> str:
    node = o.node
    extra = set(node.in_connectors) - {"_a", "_b", "_c", "_alpha", "_beta"}
    if extra:
        raise NotImplementedError(f"{node.label}: connectors {sorted(extra)} are not a plain product")
    require_gpu_floats(o, "_a", "_b", "_c")
    a, b = "_a", "_b"
    if node.transA:
        a += ".swapaxes(-1, -2)"
    if node.transB:
        b += ".swapaxes(-1, -2)"
    return (
        f"launch_matmul({a}, {b}, _c, {scalar(o, node.alpha, '_alpha')}, {scalar(o, node.beta, '_beta')}, {use_beta})"
    )


def gemm(o: Operands) -> str:
    for conn in ("_a", "_b", "_c"):
        require_rank(o, conn, 2)
    return product(o, accumulates_in_place(o, "_c"))


def batched_matmul(o: Operands) -> str:
    # The batched node has no ``_c`` input: a beta other than zero scales the output in place
    dims = {conn: o.inputs[conn].data.subset.dims() for conn in ("_a", "_b")}
    dims["_c"] = o.outputs["_c"].data.subset.dims()
    # A stack of matrix products: the right operand is one matrix or a stack as deep as the left one
    if (
        o.node.vector_rank(o.state) != 2
        or dims["_a"] < 3
        or dims["_c"] != dims["_a"]
        or dims["_b"] not in (2, dims["_a"])
    ):
        raise NotImplementedError(f"{o.node.label}: not a stack of matrix products")
    return product(o, symbolic.symstr(o.node.beta, cpp_mode=False) not in ("0", "0.0"))


def gemv(o: Operands) -> str:
    node = o.node
    require_gpu_floats(o, "_A", "_x", "_y")
    require_rank(o, "_A", 2)
    require_rank(o, "_x", 1)
    require_rank(o, "_y", 1)
    use_beta = accumulates_in_place(o, "_y")
    a = "_A.T" if node.transA else "_A"
    return f"launch_gemv({a}, _x, _y, {scalar(o, node.alpha)}, {scalar(o, node.beta)}, {use_beta})"


def dot(o: Operands) -> str:
    require_gpu_floats(o, "_x", "_y")
    require_rank(o, "_x", 1)
    require_rank(o, "_y", 1)
    if o.node.conjugate or not o.single("_result"):
        raise NotImplementedError(f"{o.node.label}: a conjugate or array result")
    dtype = o.sdfg.arrays[o.inputs["_x"].data.data].dtype.as_numpy_dtype().name
    return f"__dot = cupy.zeros(1, dtype=cupy.{dtype})\nlaunch_dot(_x, _y, __dot)\n{o.store('_result', '__dot[0]')}"


def ger(o: Operands) -> str:
    require_gpu_floats(o, "_x", "_y", "_A", "_res")
    for conn, rank in (("_x", 1), ("_y", 1), ("_A", 2), ("_res", 2)):
        require_rank(o, conn, rank)
    return f"launch_ger(_x, _y, _A, _res, {scalar(o, o.node.alpha)})"


def axpy(o: Operands) -> str:
    require_gpu_floats(o, "_x", "_y", "_res")
    for conn in ("_x", "_y", "_res"):
        require_rank(o, conn, 1)
    return f"launch_axpy(_x, _y, _res, {scalar(o, o.node.a)})"


def reduce(o: Operands) -> str:
    node = o.node
    source, out = node.INPUT_CONNECTOR_NAME, node.OUTPUT_CONNECTOR_NAME
    kind = REDUCTIONS.get(detect_reduction_type(node.wcr))
    if kind not in OPERATIONS or node.identity is None:
        raise NotImplementedError(f"{node.label}: no Triton reduction for {node.wcr}")
    require_gpu_floats(o, source, out)
    axes = tuple(range(o.inputs[source].data.subset.dims())) if node.axes is None else tuple(node.axes)
    if o.single(out):
        return (
            f"__red = cupy.empty(1, dtype={source}.dtype)\n"
            f"launch_reduce({source}, {axes}, {OPERATIONS[kind]}, __red)\n{o.store(out, '__red[0]')}"
        )
    return f"launch_reduce({source}, {axes}, {OPERATIONS[kind]}, {out})"


for node_type, body in (
    (Gemm, gemm),
    (BatchedMatMul, batched_matmul),
    (Gemv, gemv),
    (Dot, dot),
    (Ger, ger),
    (Axpy, axpy),
    (Reduce, reduce),
):
    register(node_type, body, Operands, IMPLEMENTATION)
