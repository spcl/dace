# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The CUDA Tile C++ dialect spells what the Tile C++ API takes; these need no GPU."""

import ast
import contextlib
import copy
import functools
from collections.abc import Callable, Iterator
from typing import Any

import pytest

import dace
from dace.codegen import cppunparse
from dace.codegen.exceptions import CodegenError
from dace.codegen.targets.cuda_tile import CppKernelEmitter, CudaTileCpp, TileScopeQualifier, cpp
from dace.codegen.tile_kernels import check_tile_toolchain
from dace.libraries.tileops import TileBinop, TileReduce, TileScan, TileUnop
from dace.libraries.tileops.ops import BINARY_OPS, REDUCE_OPS, UNARY_OPS
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import offload_to_gpu
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeGPUMultiDim

#: Node family a tile build may be swapped to (bound before first use for Python < 3.14).
SwappableTile = TileBinop | TileUnop | TileReduce | TileScan


@pytest.mark.parametrize("architecture", ["80", "89", "100", "120"])
# Reproducer: Fix the code review findings in the Python, tile and Tile C++ backends (226a77aeb6)
def test_an_ampere_or_newer_target_builds_tile_code(architecture: str):
    with dace.config.set_temporary("compiler", "cuda", "cuda_arch", value=architecture):
        check_tile_toolchain(True)


# Reproducer: Fix the code review findings in the Python, tile and Tile C++ backends (226a77aeb6)
def test_a_pre_ampere_target_is_refused():
    with (
        dace.config.set_temporary("compiler", "cuda", "cuda_arch", value="75"),
        pytest.raises(CodegenError, match="sm_80 or newer"),
    ):
        check_tile_toolchain(True)


# Reproducer: Fix the code review findings in the Python, tile and Tile C++ backends (226a77aeb6)
def test_a_full_reduction_of_a_two_dim_tile_folds_both_dims():
    dialect = CudaTileCpp()
    tree = TileScopeQualifier(dialect).visit(ast.parse(dialect.reduce("+", "x", None, 2), mode="eval"))
    assert cpp(cppunparse.py2cpp(tree.body, expr_semicolon=False)) == "ct::sum<0>(ct::sum<1>(x))"


@pytest.mark.parametrize("op", ["min", "max"])
# Reproducer: Fix the code review findings in the Python, tile and Tile C++ backends (226a77aeb6)
def test_a_masked_lane_of_a_min_or_max_reads_a_cpp_infinity(op: str):
    dialect = CudaTileCpp()

    text = cpp(cppunparse.pyexpr2cpp(dialect.select("m", "x", dialect.identity(op))))

    assert "INFINITY" in text and "float(" not in text


#: Ticket 21-C: the two cuTile lowerings take the same tile programs. Each case generates a kernel in both `cutile`
#: (Python `cuda.tile`) and `cuda_tile` (CUDA Tile C++); the test asserts both lowerings agree on acceptance.
#: Generation, not execution, is what agrees, so the test needs no GPU and runs wherever the marks select it. The
#: case list derives from `libraries/tileops/ops.py`: every binary and unary op kind, every reduction and scan op,
#: and the structural statements (cast, gather, symbol broadcast, fused multiply-add, where, matrix multiply), each
#: over the dtypes and shapes (1D tile, 2D tile) it is meaningful for. The two cases that diverge by documented limit
#: are pinned `xfail`: a prefix min/max scan (Tile C++ has
#: `partial_sum`/`partial_prod` only) and `float16` tiles (the C++/CUDA generator wires no `__half` arguments yet).

N = dace.symbol("N")
L = dace.symbol("L")
M = dace.symbol("M")
K = dace.symbol("K")

#: Bitwise and `ipow` ops read integer lanes only.
INT_ONLY_BINOPS = {"&", "|", "^", ">>", "<<", "&&", "||", "ipow"}
#: Division and library float math read float lanes only.
FLOAT_ONLY_BINOPS = {"/", "atan2", "hypot", "fmod"}
COMPARISON_BINOPS = {"<", "<=", ">", ">=", "==", "!="}

DTYPES: dict[str, dace.typeclass] = {
    "float16": dace.float16,
    "float32": dace.float32,
    "float64": dace.float64,
    "int32": dace.int32,
    "int64": dace.int64,
    "bool_": dace.bool_,
}


@contextlib.contextmanager
def cutile_python_backend() -> Iterator[None]:
    with (
        dace.config.set_temporary("compiler", "backend", value="python"),
        dace.config.set_temporary("compiler", "python", "tile_dialect", value="cutile"),
    ):
        yield


@contextlib.contextmanager
def cuda_tile_cpp_backend() -> Iterator[None]:
    with (
        dace.config.set_temporary("compiler", "cuda", "implementation", value="experimental"),
        dace.config.set_temporary("compiler", "cuda", "tile_backend", value="cuda_tile"),
    ):
        yield


def accepts_tiling(sdfg: dace.SDFG, backend: Callable[[], contextlib.AbstractContextManager[None]]) -> bool:
    """Whether generating ``sdfg`` under ``backend`` takes the tile program; anything but a `CodegenError` refusal
    is a real error and propagates."""
    try:
        with backend():
            copy.deepcopy(sdfg).generate_code()
        return True
    except CodegenError:
        return False


def elementwise_build(dtype: str, out_dtype: str, rank: int, code: str, family: type[SwappableTile]) -> dace.SDFG:
    """One GPU-vectorizable elementwise map: the ``code`` tasklet over ``rank``-dim tiles.

    The vectorizer turns the tasklet into one ``family`` tile node (plus its masked tail); cases then swap the node
    op, which is all an honest build of that op would change. The gate asserts the build converted the tasklet.
    """
    binary = "__b" in code
    sdfg = dace.SDFG(f"cutile_parity_{dtype}_{rank}d")
    sdfg.add_symbol("N", dace.int32)
    shape = ["N"] * rank
    params = ["i", "j"][:rank]
    at = ", ".join(params)
    sdfg.add_array("x", shape, DTYPES[dtype])
    if binary:
        sdfg.add_array("y", shape, DTYPES[dtype])
    sdfg.add_array("z", shape, DTYPES[out_dtype])
    state = sdfg.add_state("main", is_start_block=True)
    entry, exit_node = state.add_map("elements", dict.fromkeys(params, "0:N"))
    tasklet = state.add_tasklet(
        "compute", ["__a", "__b"] if binary else ["__a"], ["__out"], code, language=dace.Language.Python
    )
    state.add_memlet_path(state.add_read("x"), entry, tasklet, dst_conn="__a", memlet=dace.Memlet(f"x[{at}]"))
    if binary:
        state.add_memlet_path(state.add_read("y"), entry, tasklet, dst_conn="__b", memlet=dace.Memlet(f"y[{at}]"))
    state.add_memlet_path(tasklet, exit_node, state.add_write("z"), src_conn="__out", memlet=dace.Memlet(f"z[{at}]"))
    canonicalize(sdfg, target="gpu")
    offload_to_gpu(sdfg)
    VectorizeGPUMultiDim(VectorizeConfig(widths=(4,) * rank, tile_programs=True)).apply_pass(sdfg, {})
    nodes = [node for node, parent in sdfg.all_nodes_recursive() if isinstance(node, family)]
    assert nodes and {node.op for node in nodes} == {nodes[0].op}, "the build vectorized the tasklet uniformly"
    return sdfg


def tile_api_build(program: dace.frontend.python.parser.DaceProgram, name: str) -> dace.SDFG:
    """``program`` (a `dace.tile` frontend program) ready for either tile backend."""
    sdfg = program.to_sdfg(simplify=True)
    sdfg.apply_gpu_transformations()
    sdfg.name = name
    return sdfg


@dace.program
def gathered(x: dace.float32[N], idx: dace.int64[N], y: dace.float32[N]):
    for i in dace.map[0:N]:
        y[i] = x[idx[i]] * 2.0


@dace.program
def row_sums(A: dace.float32[L, 64], S: dace.float32[L, 1]):
    for r in dace.map[0:L]:
        S[r : r + 1] = dace.tile.sum(A[r, :])


@dace.program
def row_cumsums(A: dace.float32[L, 64], C: dace.float32[L, 64]):
    for r in dace.map[0:L]:
        dace.tile.store(C[r, :], dace.tile.cumsum(A[r, :]))


@dace.program
def fma_rows(A: dace.float32[L, 64], B: dace.float32[L, 64], D: dace.float32[L, 64]):
    for r in dace.map[0:L]:
        dace.tile.store(D[r, :], dace.tile.fma(A[r, :], B[r, :], A[r, :]))


@dace.program
def where_rows(M: dace.bool_[L, 64], A: dace.float32[L, 64], B: dace.float32[L, 64], D: dace.float32[L, 64]):
    for r in dace.map[0:L]:
        dace.tile.store(D[r, :], dace.tile.where(M[r, :], A[r, :], B[r, :]))


@dace.program
def blocked_gemm(A: dace.float32[M, K], B: dace.float32[K, N], C: dace.float32[M, N]):
    for i, j in dace.map[0:M:16, 0:N:16]:
        acc = dace.define_local([16, 16], dace.float32, storage=dace.StorageType.Register)
        dace.tile.fill(acc, 0.0)
        for k in range(0, K, 16):
            dace.tile.mma(A[i : i + 16, k : k + 16], B[k : k + 16, j : j + 16], acc)
        dace.tile.store(C[i : i + 16, j : j + 16], acc)


#: Build id to (builder, swapped node family or `None` when the build is already the case).
BUILDS: dict[str, tuple[Callable[[], dace.SDFG], type[SwappableTile] | None]] = {
    "binop-f32-1d": (
        lambda: elementwise_build("float32", "float32", 1, "__out = (__a + __b)", TileBinop),
        TileBinop,
    ),
    "cmp-f32-1d": (
        lambda: elementwise_build("float32", "bool_", 1, "__out = (__a > __b)", TileBinop),
        TileBinop,
    ),
    "binop-i32-1d": (
        lambda: elementwise_build("int32", "int32", 1, "__out = (__a + __b)", TileBinop),
        TileBinop,
    ),
    "cmp-i32-1d": (
        lambda: elementwise_build("int32", "bool_", 1, "__out = (__a > __b)", TileBinop),
        TileBinop,
    ),
    "binop-f32-2d": (
        lambda: elementwise_build("float32", "float32", 2, "__out = (__a + __b)", TileBinop),
        TileBinop,
    ),
    "cmp-f32-2d": (
        lambda: elementwise_build("float32", "bool_", 2, "__out = (__a > __b)", TileBinop),
        TileBinop,
    ),
    "binop-i32-2d": (
        lambda: elementwise_build("int32", "int32", 2, "__out = (__a + __b)", TileBinop),
        TileBinop,
    ),
    "binop-f64-1d": (
        lambda: elementwise_build("float64", "float64", 1, "__out = (__a + __b)", TileBinop),
        TileBinop,
    ),
    "binop-i64-1d": (
        lambda: elementwise_build("int64", "int64", 1, "__out = (__a + __b)", TileBinop),
        TileBinop,
    ),
    "bools-1d": (
        lambda: elementwise_build("bool_", "bool_", 1, "__out = (__a and __b)", TileBinop),
        TileBinop,
    ),
    "unop-f32-1d": (lambda: elementwise_build("float32", "float32", 1, "__out = -__a", TileUnop), TileUnop),
    "unop-f32-2d": (lambda: elementwise_build("float32", "float32", 2, "__out = -__a", TileUnop), TileUnop),
    "unop-f64-1d": (lambda: elementwise_build("float64", "float64", 1, "__out = -__a", TileUnop), TileUnop),
    "unop-i32-1d": (lambda: elementwise_build("int32", "int32", 1, "__out = -__a", TileUnop), TileUnop),
    "cast-i32-to-f32": (
        lambda: elementwise_build("int32", "float32", 1, "__out = __a", TileUnop),
        None,
    ),
    "cast-f32-to-f64": (
        lambda: elementwise_build("float32", "float64", 1, "__out = __a", TileUnop),
        None,
    ),
    "cast-f32-to-i32": (
        lambda: elementwise_build("float32", "int32", 1, "__out = __a", TileUnop),
        None,
    ),
    "cast-f32-to-f16": (
        lambda: elementwise_build("float32", "float16", 1, "__out = __a", TileUnop),
        None,
    ),
    "gather-f32-1d": (lambda: tile_api_build(gathered, "cutile_parity_gather"), None),
    "symbol-f32-1d": (
        lambda: elementwise_build("float32", "float32", 1, "__out = (__a + 2.0)", TileBinop),
        None,
    ),
    "reduce-f32-row": (lambda: tile_api_build(row_sums, "cutile_parity_reduce"), TileReduce),
    "scan-f32-row": (lambda: tile_api_build(row_cumsums, "cutile_parity_scan"), TileScan),
    "fma-f32-rows": (lambda: tile_api_build(fma_rows, "cutile_parity_fma"), None),
    "where-f32-rows": (lambda: tile_api_build(where_rows, "cutile_parity_where"), None),
    "mma-f32": (lambda: tile_api_build(blocked_gemm, "cutile_parity_mma"), None),
}

FLOAT_BINOP_OPS = [op for op in BINARY_OPS if op not in INT_ONLY_BINOPS | {"pair_join"}]
INT_BINOP_OPS = [op for op in BINARY_OPS if op not in FLOAT_ONLY_BINOPS | {"pair_join"}]
FLOAT_COMPARISONS = [op for op in BINARY_OPS if op in COMPARISON_BINOPS]
FLOAT_UNOP_OPS = [op for op in UNARY_OPS if op not in ("pair_first", "pair_second", "not")]


def parity_case(build: str, op: str = "", xfail: str = "") -> Any:
    """One case of the agreement list: ``build`` with the node op swapped to ``op`` (or as built when empty)."""
    marks = [pytest.mark.xfail(reason=xfail, strict=True)] if xfail else []
    return pytest.param(build, op, marks=marks, id=f"{build}-{op}" if op else build)


PARITY_CASES = [
    *[parity_case("binop-f32-1d", op) for op in FLOAT_BINOP_OPS],
    *[parity_case("cmp-f32-1d", op) for op in FLOAT_COMPARISONS],
    *[parity_case("binop-i32-1d", op) for op in INT_BINOP_OPS],
    *[parity_case("cmp-i32-1d", op) for op in FLOAT_COMPARISONS],
    *[parity_case("binop-f32-2d", op) for op in ["+", "-", "*", "/", "min", "max", "pow", "atan2"]],
    *[parity_case("cmp-f32-2d", op) for op in FLOAT_COMPARISONS],
    *[parity_case("binop-i32-2d", op) for op in ["+", "*", "&", "<<"]],
    *[parity_case("binop-f64-1d", op) for op in ["+", "*", "min", "pow"]],
    *[parity_case("binop-i64-1d", op) for op in ["+", "*", "min"]],
    *[parity_case("bools-1d", op) for op in ["&&", "||"]],
    *[parity_case("unop-f32-1d", op) for op in FLOAT_UNOP_OPS],
    *[parity_case("unop-f32-2d", op) for op in ["neg", "sqrt", "exp", "sin"]],
    *[parity_case("unop-f64-1d", op) for op in ["neg", "sqrt", "exp"]],
    *[parity_case("unop-i32-1d", op) for op in ["neg", "abs"]],
    parity_case("cast-i32-to-f32"),
    parity_case("cast-f32-to-f64"),
    parity_case("cast-f32-to-i32"),
    parity_case(
        "cast-f32-to-f16",
        xfail="CUDA Tile C++ takes no float16 tiles yet",
    ),
    parity_case("gather-f32-1d"),
    parity_case("symbol-f32-1d"),
    *[parity_case("reduce-f32-row", op) for op in REDUCE_OPS],
    *[parity_case("scan-f32-row", op) for op in ["+", "*"]],
    *[
        parity_case(
            "scan-f32-row",
            op,
            xfail="Tile C++ has no prefix min/max scan",
        )
        for op in ["min", "max"]
    ],
    parity_case("fma-f32-rows"),
    parity_case("where-f32-rows"),
    parity_case("mma-f32"),
]


@functools.cache
def built(build: str) -> dace.SDFG:
    """The ``build`` SDFG, built once; cases work on deep copies."""
    return BUILDS[build][0]()


@pytest.mark.parametrize("build,op", PARITY_CASES)
def test_cutile_and_cuda_tile_cpp_accept_the_same_tile_ops(build: str, op: str) -> None:
    sdfg = copy.deepcopy(built(build))
    family = BUILDS[build][1]
    if op and family is not None:
        swapped = [node for node, parent in sdfg.all_nodes_recursive() if isinstance(node, family)]
        assert swapped, "the case swaps the op of the built tile nodes"
        for node in swapped:
            node.op = op
    sdfg.validate()
    assert accepts_tiling(sdfg, cutile_python_backend) and accepts_tiling(sdfg, cuda_tile_cpp_backend)


# Reproducer: the template forms after the first failed in a tasklet body, whose new locals the unparser types
@pytest.mark.parametrize(
    "value, expected",
    [
        ("x * x", "(x * x)"),
        (CudaTileCpp().cast("x", dace.float64), "dace_tile::cast<double>(x)"),
        (CudaTileCpp().reduce("+", "x", 0, 1), "ct::sum<0>(x)"),
        (CudaTileCpp().scan("+", "x"), "ct::partial_sum<0>(x)"),
        (CudaTileCpp().program_id(0), "static_cast<std::int64_t>(ct::bid().x)"),
        (CudaTileCpp().full([4], "x", dace.float32), "ct::full<ct::tile<float, ct::shape<4>>>(static_cast<float>(x))"),
    ],
)
def test_a_tasklet_body_binds_a_local_to_a_template_call(value: str, expected: str):
    emitter = CppKernelEmitter(dace.SDFG("template_call_in_a_tasklet"), CudaTileCpp())
    emitter.statements(f"o = {value}")
    assert [line.strip() for line in emitter.lines] == [f"auto o = {expected};"]


if __name__ == "__main__":
    for architecture in ["80", "89", "100", "120"]:
        test_an_ampere_or_newer_target_builds_tile_code(architecture)
    test_a_pre_ampere_target_is_refused()
    test_a_full_reduction_of_a_two_dim_tile_folds_both_dims()
    for minmax in ["min", "max"]:
        test_a_masked_lane_of_a_min_or_max_reads_a_cpp_infinity(minmax)
    for case in PARITY_CASES:
        # The three documented-limit cases carry strict xfail marks and run under pytest only
        if not case.marks:
            test_cutile_and_cuda_tile_cpp_accept_the_same_tile_ops(case.values[0], case.values[1])
