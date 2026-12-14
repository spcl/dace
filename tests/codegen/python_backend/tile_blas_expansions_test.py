# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The ``TileOps`` expansions run a BLAS or reduction node over GPU arrays as a tile kernel, where the ``CuPy``
expansion made one array call and left the module without a kernel."""

import contextlib
from collections.abc import Iterator

import numpy as np
import pytest

import dace
from dace.libraries.blas.nodes.axpy import Axpy
from dace.libraries.blas.nodes.batched_matmul import BatchedMatMul
from dace.libraries.blas.nodes.dot import Dot
from dace.libraries.blas.nodes.gemm import Gemm
from dace.libraries.blas.nodes.gemv import Gemv
from dace.libraries.blas.nodes.ger import Ger
from dace.libraries.standard.nodes.reduce import Reduce

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.tile,
    pytest.mark.filterwarnings("ignore:AnnAssign.__init__ missing:DeprecationWarning"),
    pytest.mark.filterwarnings("ignore:Failing to pass a value to the 'type_params':DeprecationWarning"),
]

DIALECTS = [
    pytest.param("triton", marks=pytest.mark.triton),
    pytest.param("cutile", marks=pytest.mark.cutile),
    pytest.param("tilelang", marks=pytest.mark.tilelang),
]

GPU = dace.StorageType.GPU_Global
FLOAT_TYPES = [(dace.float64, np.float64, 1e-12), (dace.float32, np.float32, 2e-5)]


@contextlib.contextmanager
def tile_backend(dialect: str) -> Iterator[None]:
    """The Python backend with the tile DSL ``dialect``."""
    with (
        dace.config.set_temporary("compiler", "backend", value="python"),
        dace.config.set_temporary("compiler", "python", "tile_dialect", value=dialect),
    ):
        yield


def wired(
    name: str,
    node: dace.nodes.LibraryNode,
    arrays: dict[str, tuple[list, dace.typeclass]],
    reads: dict[str, str],
    writes: dict[str, str],
) -> dace.SDFG:
    """``node`` alone in a state over GPU arrays; ``reads`` / ``writes`` map a connector to its memlet."""
    sdfg = dace.SDFG(name)
    for array, (shape, dtype) in arrays.items():
        sdfg.add_array(array, shape, dtype, storage=GPU)
    state = sdfg.add_state()
    state.add_node(node)
    for conn, memlet in reads.items():
        state.add_edge(state.add_read(memlet.split("[")[0]), None, node, conn, dace.Memlet(memlet))
    for conn, memlet in writes.items():
        state.add_edge(node, conn, state.add_write(memlet.split("[")[0]), None, dace.Memlet(memlet))
    return sdfg


def launch(sdfg: dace.SDFG, dialect: str, **arrays: np.ndarray) -> dict[str, np.ndarray]:
    """Run ``sdfg`` on copies of ``arrays`` on the GPU; the arrays it holds afterwards and the module's source."""
    import cupy

    device = {name: cupy.asarray(value) for name, value in arrays.items()}
    with tile_backend(dialect):
        compiled = sdfg.compile()
        compiled(**device)
    source = compiled.path.read_text()
    assert "\ndef kernel_" in source, f"no tile kernel in the {dialect} module"
    body = source.split(f"def {sdfg.name}(", 1)[1]
    body = body.replace("cupy.cuda.get_current_stream()", "")
    assert "cupy." not in body, f"a CuPy call in the {dialect} module"
    assert {"triton": "TritonPointer(", "cutile": "ct.launch(", "tilelang": "tilelang.compile("}[dialect] in source
    return {name: value.get() for name, value in device.items()}


def matrix(rng: np.random.Generator, dtype: type, *shape: int) -> np.ndarray:
    """A random array of ``dtype`` and ``shape``."""
    return rng.random(shape).astype(dtype)


@pytest.mark.parametrize("dialect", DIALECTS)
@pytest.mark.parametrize("dace_type, np_type, tolerance", FLOAT_TYPES)
@pytest.mark.parametrize("trans_a, trans_b", [(False, False), (True, False), (False, True), (True, True)])
def test_a_gemm_of_ragged_transposed_windows_matches_numpy(dialect, dace_type, np_type, tolerance, trans_a, trans_b):
    m, k, n = 37, 29, 45
    shape_a, shape_b = ([k, m] if trans_a else [m, k]), ([n, k] if trans_b else [k, n])
    # Each operand is a window of a larger array, so its rows are strided
    arrays = {
        "A": ([shape_a[0] + 3, shape_a[1] + 5], dace_type),
        "B": ([shape_b[0] + 2, shape_b[1] + 4], dace_type),
        "C": ([m + 1, n + 3], dace_type),
    }
    reads = {
        "_a": f"A[1:{shape_a[0] + 1}, 2:{shape_a[1] + 2}]",
        "_b": f"B[0:{shape_b[0]}, 3:{shape_b[1] + 3}]",
        "_c": f"C[1:{m + 1}, 2:{n + 2}]",
    }
    sdfg = wired(
        "gemm_windows",
        Gemm("gemm", transA=trans_a, transB=trans_b, alpha=2.0, beta=0.5),
        arrays,
        reads,
        {"_c": reads["_c"]},
    )
    rng = np.random.default_rng(1)
    a, b, c = (matrix(rng, np_type, *arrays[name][0]) for name in "ABC")

    out = launch(sdfg, dialect, A=a, B=b, C=c)

    left = a[1 : shape_a[0] + 1, 2 : shape_a[1] + 2]
    right = b[0 : shape_b[0], 3 : shape_b[1] + 3]
    expected = c.copy()
    expected[1 : m + 1, 2 : n + 2] = (
        2 * (left.T if trans_a else left) @ (right.T if trans_b else right) + 0.5 * c[1 : m + 1, 2 : n + 2]
    )
    np.testing.assert_allclose(out["C"], expected, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("dialect", DIALECTS)
def test_a_gemm_with_beta_zero_ignores_what_the_output_holds(dialect: str):
    arrays = {"A": ([8, 8], dace.float32), "B": ([8, 8], dace.float32), "C": ([8, 8], dace.float32)}
    sdfg = wired(
        "gemm_overwrite",
        Gemm("gemm", beta=0),
        arrays,
        {"_a": "A[0:8, 0:8]", "_b": "B[0:8, 0:8]"},
        {"_c": "C[0:8, 0:8]"},
    )
    rng = np.random.default_rng(2)
    a, b = matrix(rng, np.float32, 8, 8), matrix(rng, np.float32, 8, 8)

    out = launch(sdfg, dialect, A=a, B=b, C=np.full((8, 8), np.nan, np.float32))

    np.testing.assert_allclose(out["C"], a @ b, rtol=2e-5)


@pytest.mark.parametrize("dialect", DIALECTS)
def test_a_gemm_of_integers_falls_back_to_the_cupy_call(dialect: str):
    import cupy

    arrays = {"A": ([4, 4], dace.int32), "B": ([4, 4], dace.int32), "C": ([4, 4], dace.int32)}
    sdfg = wired(
        "gemm_int", Gemm("gemm", beta=0), arrays, {"_a": "A[0:4, 0:4]", "_b": "B[0:4, 0:4]"}, {"_c": "C[0:4, 0:4]"}
    )
    a = np.arange(16, dtype=np.int32).reshape(4, 4)
    c = cupy.zeros((4, 4), np.int32)

    with tile_backend(dialect):
        compiled = sdfg.compile()
        compiled(A=cupy.asarray(a), B=cupy.asarray(a), C=c)

    assert "\ndef kernel_" not in compiled.path.read_text()
    assert np.array_equal(c.get(), a @ a)


@pytest.mark.parametrize("dialect", DIALECTS)
@pytest.mark.parametrize("dace_type, np_type, tolerance", FLOAT_TYPES)
def test_a_gemv_with_a_strided_vector_matches_numpy(dialect, dace_type, np_type, tolerance):
    rows, cols = 53, 41
    arrays = {"A": ([rows, cols + 2], dace_type), "x": ([2 * cols], dace_type), "y": ([rows + 4], dace_type)}
    reads = {"_A": f"A[0:{rows}, 1:{cols + 1}]", "_x": f"x[0:{2 * cols}:2]", "_y": f"y[2:{rows + 2}]"}
    node = Gemv("gemv", alpha=1.5, beta=0.25)
    sdfg = wired("gemv_strided", node, arrays, reads, {"_y": reads["_y"]})
    rng = np.random.default_rng(3)
    a, x, y = (matrix(rng, np_type, *arrays[name][0]) for name in ("A", "x", "y"))

    out = launch(sdfg, dialect, A=a, x=x, y=y)

    expected = y.copy()
    expected[2 : rows + 2] = 1.5 * a[0:rows, 1 : cols + 1] @ x[0 : 2 * cols : 2] + 0.25 * y[2 : rows + 2]
    np.testing.assert_allclose(out["y"], expected, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("dialect", DIALECTS)
@pytest.mark.parametrize("dace_type, np_type, tolerance", FLOAT_TYPES)
def test_a_transposed_gemv_matches_numpy(dialect, dace_type, np_type, tolerance):
    m, n = 53, 41
    arrays = {"A": ([m, n], dace_type), "x": ([m], dace_type), "y": ([n], dace_type)}
    sdfg = wired(
        "gemv_trans",
        Gemv("gemv", transA=True),
        arrays,
        {"_A": f"A[0:{m}, 0:{n}]", "_x": f"x[0:{m}]"},
        {"_y": f"y[0:{n}]"},
    )
    rng = np.random.default_rng(4)
    a, x = matrix(rng, np_type, m, n), matrix(rng, np_type, m)

    out = launch(sdfg, dialect, A=a, x=x, y=np.zeros(n, np_type))

    np.testing.assert_allclose(out["y"], a.T @ x, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("dialect", DIALECTS)
@pytest.mark.parametrize("dace_type, np_type, tolerance", FLOAT_TYPES)
def test_a_dot_of_strided_vectors_matches_numpy(dialect, dace_type, np_type, tolerance):
    n = 5000
    arrays = {"x": ([2 * n], dace_type), "y": ([n], dace_type), "r": ([1], dace_type)}
    node = Dot("dot", n=n)
    sdfg = wired("dot_strided", node, arrays, {"_x": f"x[0:{2 * n}:2]", "_y": f"y[0:{n}]"}, {"_result": "r[0]"})
    rng = np.random.default_rng(5)
    x, y = matrix(rng, np_type, 2 * n), matrix(rng, np_type, n)

    out = launch(sdfg, dialect, x=x, y=y, r=np.zeros(1, np_type))

    np.testing.assert_allclose(out["r"][0], x[::2] @ y, rtol=10 * tolerance)


@pytest.mark.parametrize("dialect", DIALECTS)
@pytest.mark.parametrize("dace_type, np_type, tolerance", FLOAT_TYPES)
def test_a_batched_product_of_transposed_operands_matches_numpy(dialect, dace_type, np_type, tolerance):
    batch, m, k, n = 3, 19, 23, 17
    arrays = {"A": ([batch, k, m], dace_type), "B": ([batch, k, n], dace_type), "C": ([batch, m, n], dace_type)}
    node = BatchedMatMul("batched")
    node.transA = True
    sdfg = wired(
        "batched_trans",
        node,
        arrays,
        {"_a": f"A[0:{batch}, 0:{k}, 0:{m}]", "_b": f"B[0:{batch}, 0:{k}, 0:{n}]"},
        {"_c": f"C[0:{batch}, 0:{m}, 0:{n}]"},
    )
    rng = np.random.default_rng(6)
    a, b = matrix(rng, np_type, batch, k, m), matrix(rng, np_type, batch, k, n)

    out = launch(sdfg, dialect, A=a, B=b, C=np.zeros((batch, m, n), np_type))

    np.testing.assert_allclose(out["C"], a.swapaxes(1, 2) @ b, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("dialect", DIALECTS)
@pytest.mark.parametrize("dace_type, np_type, tolerance", FLOAT_TYPES)
def test_one_matrix_multiplies_every_row_of_a_stack_into_a_strided_output(dialect, dace_type, np_type, tolerance):
    rows, queues, width = 6, 5, 21
    arrays = {
        "A": ([rows, queues, 1, width], dace_type),
        "C": ([width, width], dace_type),
        # Every other plane of the output: its batch dims do not collapse into one
        "R": ([rows, 2 * queues, 1, width], dace_type),
    }
    reads = {"_a": f"A[0:{rows}, 0:{queues}, 0:1, 0:{width}]", "_b": f"C[0:{width}, 0:{width}]"}
    sdfg = wired(
        "stack_times_matrix",
        BatchedMatMul("batched"),
        arrays,
        reads,
        {"_c": f"R[0:{rows}, 0:{2 * queues}:2, 0:1, 0:{width}]"},
    )
    rng = np.random.default_rng(9)
    a, c = matrix(rng, np_type, rows, queues, 1, width), matrix(rng, np_type, width, width)

    out = launch(sdfg, dialect, A=a, C=c, R=np.zeros((rows, 2 * queues, 1, width), np_type))

    np.testing.assert_allclose(out["R"][:, ::2], a @ c, rtol=tolerance, atol=tolerance)
    assert not out["R"][:, 1::2].any()


@pytest.mark.parametrize("dialect", DIALECTS)
@pytest.mark.parametrize("dace_type, np_type, tolerance", FLOAT_TYPES)
def test_a_rank_one_update_and_an_axpy_match_numpy(dialect, dace_type, np_type, tolerance):
    m, n = 35, 70
    rng = np.random.default_rng(7)
    arrays = {"x": ([m], dace_type), "y": ([n], dace_type), "A": ([m, n], dace_type), "R": ([m, n], dace_type)}
    reads = {"_x": f"x[0:{m}]", "_y": f"y[0:{n}]", "_A": f"A[0:{m}, 0:{n}]"}
    ger = wired("ger_update", Ger("ger", n=n, m=m, alpha=2.0), arrays, reads, {"_res": f"R[0:{m}, 0:{n}]"})
    x, y, a = matrix(rng, np_type, m), matrix(rng, np_type, n), matrix(rng, np_type, m, n)

    out = launch(ger, dialect, x=x, y=y, A=a, R=np.zeros((m, n), np_type))

    np.testing.assert_allclose(out["R"], 2 * np.outer(x, y) + a, rtol=tolerance, atol=tolerance)

    size = 3000
    vectors = {"u": ([size], dace_type), "v": ([size], dace_type), "w": ([size], dace_type)}
    axpy = wired(
        "axpy_sum",
        Axpy("axpy", a=3.0, n=size),
        vectors,
        {"_x": f"u[0:{size}]", "_y": f"v[0:{size}]"},
        {"_res": f"w[0:{size}]"},
    )
    u, v = matrix(rng, np_type, size), matrix(rng, np_type, size)

    out = launch(axpy, dialect, u=u, v=v, w=np.zeros(size, np_type))

    np.testing.assert_allclose(out["w"], 3 * u + v, rtol=tolerance, atol=tolerance)


REDUCTIONS = {
    "sum": ("lambda a, b: a + b", 0.0, np.sum),
    "prod": ("lambda a, b: a * b", 1.0, np.prod),
    "min": ("lambda a, b: min(a, b)", float("inf"), np.min),
    "max": ("lambda a, b: max(a, b)", float("-inf"), np.max),
}


@pytest.mark.parametrize("dialect", DIALECTS)
@pytest.mark.parametrize("kind", REDUCTIONS)
@pytest.mark.parametrize("axes", [[0], [1], [0, 2], None])
def test_a_reduction_over_any_axes_matches_numpy(dialect, kind, axes):
    wcr, identity, function = REDUCTIONS[kind]
    shape = [5, 1500, 3]
    kept = [] if axes is None else [s for dim, s in enumerate(shape) if dim not in axes]
    node = Reduce("reduce", wcr=wcr, axes=axes, identity=identity)
    arrays = {"A": (shape, dace.float64), "out": (kept or [1], dace.float64)}
    sdfg = wired(
        "reduce_axes",
        node,
        arrays,
        {"_in": "A[0:5, 0:1500, 0:3]"},
        {"_out": "out[" + (", ".join(f"0:{s}" for s in kept) or "0") + "]"},
    )
    rng = np.random.default_rng(8)
    a = 0.99 + 0.02 * rng.random(shape)

    if dialect == "tilelang" and kind == "prod":
        # TileLang has no tile product reduction: the node runs as a CuPy call
        import cupy

        with tile_backend(dialect):
            compiled = sdfg.compile()
            compiled(A=cupy.asarray(a), out=cupy.zeros(kept or [1]))
        assert "\ndef kernel_" not in compiled.path.read_text()
        return

    out = launch(sdfg, dialect, A=a, out=np.zeros(kept or [1]))

    expected = function(a, axis=None if axes is None else tuple(axes))
    np.testing.assert_allclose(out["out"].reshape(np.shape(expected)), expected, rtol=1e-9)


@pytest.mark.parametrize("dialect", DIALECTS)
def test_a_reduction_without_an_identity_folds_into_the_output_in_cupy(dialect: str):
    import cupy

    arrays = {"A": ([2, 3], dace.float64), "out": ([1], dace.float64)}
    sdfg = wired(
        "reduce_seeded",
        Reduce("reduce", wcr="lambda a, b: max(a, b)", axes=None, identity=None),
        arrays,
        {"_in": "A[0:2, 0:3]"},
        {"_out": "out[0]"},
    )
    a = np.arange(6, dtype=np.float64).reshape(2, 3)
    out = cupy.asarray([10.0])
    with tile_backend(dialect):
        compiled = sdfg.compile()
        compiled(A=cupy.asarray(a), out=out)

    assert "\ndef kernel_" not in compiled.path.read_text()
    assert out.get()[0] == 10.0


if __name__ == "__main__":
    for dialect_name in ("triton", "cutile", "tilelang"):
        for dace_type, np_type, tolerance in FLOAT_TYPES:
            for trans_a, trans_b in [(False, False), (True, False), (False, True), (True, True)]:
                test_a_gemm_of_ragged_transposed_windows_matches_numpy(
                    dialect_name, dace_type, np_type, tolerance, trans_a, trans_b
                )
            test_a_gemv_with_a_strided_vector_matches_numpy(dialect_name, dace_type, np_type, tolerance)
            test_a_transposed_gemv_matches_numpy(dialect_name, dace_type, np_type, tolerance)
            test_a_dot_of_strided_vectors_matches_numpy(dialect_name, dace_type, np_type, tolerance)
            test_a_batched_product_of_transposed_operands_matches_numpy(dialect_name, dace_type, np_type, tolerance)
            test_one_matrix_multiplies_every_row_of_a_stack_into_a_strided_output(
                dialect_name, dace_type, np_type, tolerance
            )
            test_a_rank_one_update_and_an_axpy_match_numpy(dialect_name, dace_type, np_type, tolerance)
        test_a_gemm_with_beta_zero_ignores_what_the_output_holds(dialect_name)
        test_a_gemm_of_integers_falls_back_to_the_cupy_call(dialect_name)
        for kind in REDUCTIONS:
            for axes in ([0], [1], [0, 2], None):
                test_a_reduction_over_any_axes_matches_numpy(dialect_name, kind, axes)
        test_a_reduction_without_an_identity_folds_into_the_output_in_cupy(dialect_name)
