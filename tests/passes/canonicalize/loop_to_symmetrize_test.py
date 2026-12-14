# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Unit tests for the ``Symmetrize`` library node and the ``LiftSymmetrize``
canonicalization pass.

The pass lifts a triangular in-place matrix-symmetrization loop nest
(``for i: for j in i+1:M: X[j,i] = X[i,j]``) to a ``Symmetrize`` node whose pure
expansion is a parallel triangular copy -- turning a nest that ``LoopToMap``
refuses (in-place symmetric read/write false-dependence) into a fully parallel
form.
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
from dace.libraries.standard.nodes import Symmetrize
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.canonicalize.pipeline import canonicalize

M = dace.symbol("M")


@dace.program
def symmetrize_upper(X: dace.float64[M, M]):
    for i in range(0, M - 1):
        for j in range(i + 1, M):
            X[j, i] = X[i, j]


@dace.program
def symmetrize_lower(X: dace.float64[M, M]):
    for i in range(0, M - 1):
        for j in range(i + 1, M):
            X[i, j] = X[j, i]


@dace.program
def not_symmetrize(A: dace.float64[M, M], B: dace.float64[M, M]):
    """Cross-array copy (not in-place) -- must NOT lift to Symmetrize."""
    for i in range(0, M - 1):
        for j in range(i + 1, M):
            A[j, i] = B[i, j]


def _nsym(sdfg):
    return sum(1 for n, _ in sdfg.all_nodes_recursive() if isinstance(n, Symmetrize))


def _nloops(sdfg):
    return sum(
        1 for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion) and r.loop_variable
    )


def _mirror(X, source_upper):
    exp = X.copy()
    m = X.shape[0]
    for i in range(m):
        for j in range(i + 1, m):
            if source_upper:
                exp[j, i] = exp[i, j]
            else:
                exp[i, j] = exp[j, i]
    return exp


def test_node_expands_and_runs():
    """A Symmetrize node builds, expands to a parallel triangular copy, and runs."""
    sdfg = dace.SDFG("sym_node")
    sdfg.add_array("X", [M, M], dace.float64)
    st = sdfg.add_state()
    node = Symmetrize("sym", row_lo="0", row_hi="M", col_offset=1, col_hi="M", source_upper=True)
    st.add_node(node)
    st.add_edge(st.add_read("X"), None, node, "_in", dace.Memlet("X[0:M, 0:M]"))
    st.add_edge(node, "_out", st.add_write("X"), None, dace.Memlet("X[0:M, 0:M]"))
    sdfg.validate()
    sdfg.expand_library_nodes()
    sdfg.validate()

    m = 7
    rng = np.random.default_rng(0)
    X = rng.standard_normal((m, m))
    got = X.copy()
    sdfg(X=got, M=m)
    assert np.allclose(got, _mirror(X, True))
    assert np.allclose(got, got.T)


def test_a_bound_only_the_nest_names_stays_declared():
    """``K`` is named by no array: only the node keeps it alive once the loops are gone."""
    K = dace.symbol("K")

    @dace.program
    def symmetrize_rows(X: dace.float64[M, M]):
        for i in range(K):
            for j in range(i + 1, M):
                X[j, i] = X[i, j]

    sdfg = symmetrize_rows.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    assert _nsym(sdfg) == 1
    assert "K" in sdfg.free_symbols

    X = np.random.default_rng(3).standard_normal((8, 8))
    want = X.copy()
    for i in range(3):
        for j in range(i + 1, 8):
            want[j, i] = want[i, j]
    got = X.copy()
    sdfg(X=got, M=8, K=3)
    assert np.allclose(got, want)


@pytest.mark.parametrize("prog,source_upper", [(symmetrize_upper, True), (symmetrize_lower, False)])
def test_lifts_and_parallelizes(prog, source_upper):
    """The triangular symmetrization nest lifts to one Symmetrize node, leaves no
    sequential loop, and stays value-correct."""
    sdfg = prog.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    assert _nsym(sdfg) == 1, "the symmetrization nest must lift to exactly one Symmetrize node"
    assert _nloops(sdfg) == 0, "no sequential loop should remain"
    sdfg.validate()

    m = 9
    rng = np.random.default_rng(1)
    X = rng.standard_normal((m, m))
    got = X.copy()
    sdfg(X=got, M=m)
    assert np.allclose(got, _mirror(X, source_upper))


def test_cross_array_copy_not_lifted():
    """A cross-array (not in-place) triangular copy must NOT lift to Symmetrize --
    it is already a false-dependence-free parallel copy. Canonicalize leaves no
    Symmetrize node and stays value-correct."""
    sdfg = not_symmetrize.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    assert _nsym(sdfg) == 0

    m = 8
    rng = np.random.default_rng(2)
    A0, B = rng.standard_normal((m, m)), rng.standard_normal((m, m))
    got = A0.copy()
    sdfg(A=got, B=B.copy(), M=m)
    exp = A0.copy()
    for i in range(m):
        for j in range(i + 1, m):
            exp[j, i] = B[i, j]
    assert np.allclose(got, exp)


K = dace.symbol("K")


@dace.program
def symmetrize_band(X: dace.float64[M, M]):
    for i in range(M - K):
        for j in range(i + 1, i + K):
            X[j, i] = X[i, j]


def test_a_band_stays_a_loop_and_mirrors_only_the_band():
    sdfg = symmetrize_band.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    assert not any(isinstance(n, Symmetrize) for st in sdfg.states() for n in st.nodes())
    X = np.random.default_rng(3).random((6, 6))
    want = X.copy()
    for i in range(6 - 3):
        for j in range(i + 1, i + 3):
            want[j, i] = want[i, j]
    sdfg(X=X, M=6, K=3)
    assert np.array_equal(X, want)


def cuda_launch_dimensions(sdfg: dace.SDFG) -> list[str]:
    """The ``dim3(...)`` grid and block arguments of every kernel launch the CUDA unit emits."""
    dims: list[str] = []
    for obj in sdfg.generate_code():
        if obj.language not in ("cu", "cpp"):
            continue
        for line in obj.clean_code.splitlines():
            dims += [chunk.split(")")[0] for chunk in line.split("dim3(")[1:]]
    return dims


def test_the_triangular_column_map_never_reaches_a_launch_dimension():
    """A block dimension is host code and has to be uniform across the grid; a triangular row
    length is neither. The column map's extent depends on ``__i``, so scheduling it
    ``GPU_ThreadBlock`` emitted ``dim3(((M - __i) - 1), 1, 1)`` and nvcc answered
    ``identifier "__i" is undefined`` -- polybench correlation, an empty kernel away from a wrong
    number if it had compiled."""
    sdfg = symmetrize_upper.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    assert _nsym(sdfg) == 1, "the nest did not lift, so this asserts nothing"
    sdfg.apply_gpu_transformations()

    dims = cuda_launch_dimensions(sdfg)
    assert dims, "no kernel was launched, so the launch dimensions assert nothing"
    assert not [d for d in dims if "__i" in d], f"a launch dimension reads a map parameter: {dims}"


@pytest.mark.parametrize("source_upper", [True, False])
def test_the_bounding_box_expansion_walks_a_rectangle_and_computes_the_same_mirror(source_upper):
    """The fallback GPU lowering trades the triangle for its bounding box to keep BOTH axes parallel.

    This is what a non-canonical window (a sub-block, a non-square target) gets, since the tiled
    kernel indexes one extent only.

    Correctness rests on the clamp: a thread past the end of a short row redoes that row's last
    element instead of running off it. That is only safe because the write is
    ``X[mirror] = X[source]``, the source triangle is never written, and every duplicate writes the
    same value to the same address -- so this runs the expansion and compares against the oracle
    rather than asserting the index expression. No GPU is involved: the shape of the iteration
    space is what is under test, and it is the same on either target.
    """
    sdfg = dace.SDFG(f"sym_gpu_{int(source_upper)}")
    sdfg.add_array("X", [M, M], dace.float64)
    st = sdfg.add_state()
    node = Symmetrize("sym", row_lo="0", row_hi="M - 1", col_offset=1, col_hi="M", source_upper=source_upper)
    st.add_node(node)
    st.add_edge(st.add_read("X"), None, node, "_in", dace.Memlet("X[0:M, 0:M]"))
    st.add_edge(node, "_out", st.add_write("X"), None, dace.Memlet("X[0:M, 0:M]"))
    node.implementation = "bounding_box"
    sdfg.validate()
    sdfg.expand_library_nodes()
    sdfg.validate()

    maps = [n.map for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.sdfg.nodes.MapEntry)]
    assert len(maps) == 1, f"the bounding box has to be ONE map for the tiler to split it: {[m.label for m in maps]}"
    assert len(maps[0].params) == 2, f"both axes have to reach the launch: {maps[0].params}"
    outer = maps[0].params[0]
    inner_bounds = str(maps[0].range[1])
    assert outer not in inner_bounds, (
        f"the column extent still names the row parameter ({outer}), so it would "
        f"become a per-block launch dimension: {inner_bounds}"
    )

    m = 9
    rng = np.random.default_rng(1)
    X = rng.standard_normal((m, m))
    got = X.copy()
    sdfg(X=got, M=m)
    assert np.allclose(got, _mirror(X, source_upper))
    assert np.allclose(got, got.T)


@pytest.mark.gpu
@pytest.mark.parametrize("source_upper", [True, False])
@pytest.mark.parametrize("m", [9, 32, 33, 64, 100])
def test_the_tiled_cuda_kernel_mirrors_every_size(source_upper, m):
    """The tiled kernel is guarded per element, so the ragged sizes are the ones that matter.

    ``m`` deliberately straddles the 32-wide tile: a size that is not a multiple of it leaves
    partial tiles on the last row and column, and the diagonal tiles hold both source and
    destination elements at once. Values, not structure -- an off-by-one in those guards writes the
    wrong triangle and no error is raised.
    """
    sdfg = dace.SDFG(f"sym_cuda_{int(source_upper)}_{m}")
    # Host signature: ``apply_gpu_transformations`` stages it to the device and schedules the node
    # there, which is the shape the pipeline actually produces.
    sdfg.add_array("X", [M, M], dace.float64)
    st = sdfg.add_state()
    node = Symmetrize("sym", row_lo="0", row_hi="M - 1", col_offset=1, col_hi="M", source_upper=source_upper)
    node.implementation = "CUDA"
    st.add_node(node)
    st.add_edge(st.add_read("X"), None, node, "_in", dace.Memlet("X[0:M, 0:M]"))
    st.add_edge(node, "_out", st.add_write("X"), None, dace.Memlet("X[0:M, 0:M]"))
    sdfg.validate()
    sdfg.apply_gpu_transformations(validate=False, simplify=False)

    rng = np.random.default_rng(m)
    X = rng.standard_normal((m, m))
    got = X.copy()
    sdfg(X=got, M=m)
    assert np.allclose(got, _mirror(X, source_upper))
    assert np.allclose(got, got.T)


#: ``(row_lo, row_hi, col_offset, col_hi)`` as functions of the extent: a band, a row gap, a column cut, a sub-block.
WINDOWS = {
    "strict_triangle": lambda m: (0, m - 1, 1, m),
    "band_offset_3": lambda m: (0, m, 3, m),
    "row_gap": lambda m: (m // 4, 3 * m // 4, 1, m),
    "column_cut": lambda m: (0, m, 2, m - 5),
    "sub_block": lambda m: (m // 3, 2 * m // 3, 2, 3 * m // 4),
    "empty": lambda m: (m // 2, m // 2, 1, m),
}


def window_reference(X, window, source_upper):
    """The window's nest evaluated directly: ``for a in [lo, hi): for b in [a + off, col_hi)``."""
    row_lo, row_hi, offset, col_hi = window
    exp = X.copy()
    for a in range(row_lo, row_hi):
        for b in range(a + offset, col_hi):
            if source_upper:
                exp[b, a] = exp[a, b]
            else:
                exp[a, b] = exp[b, a]
    return exp


def windowed_sdfg(implementation, window, source_upper, m):
    row_lo, row_hi, offset, col_hi = window
    sdfg = dace.SDFG(f"sym_window_{implementation}_{row_lo}_{row_hi}_{offset}_{col_hi}_{int(source_upper)}_{m}")
    sdfg.add_array("X", [m, m], dace.float64)
    st = sdfg.add_state()
    node = Symmetrize(
        "sym", row_lo=str(row_lo), row_hi=str(row_hi), col_offset=offset, col_hi=str(col_hi), source_upper=source_upper
    )
    node.implementation = implementation
    st.add_node(node)
    st.add_edge(st.add_read("X"), None, node, "_in", dace.Memlet(f"X[0:{m}, 0:{m}]"))
    st.add_edge(node, "_out", st.add_write("X"), None, dace.Memlet(f"X[0:{m}, 0:{m}]"))
    return sdfg


@pytest.mark.parametrize("source_upper", [True, False])
@pytest.mark.parametrize("name", sorted(WINDOWS))
def test_pure_and_bounding_box_agree_on_every_window(name, source_upper):
    m = 40
    window = WINDOWS[name](m)
    X = np.random.default_rng(7).standard_normal((m, m))
    want = window_reference(X, window, source_upper)
    for implementation in ("pure", "bounding_box"):
        got = X.copy()
        windowed_sdfg(implementation, window, source_upper, m)(X=got)
        assert np.array_equal(got, want), implementation


@pytest.mark.gpu
@pytest.mark.parametrize("source_upper", [True, False])
@pytest.mark.parametrize("m", [9, 33, 100])
@pytest.mark.parametrize("name", sorted(WINDOWS))
def test_the_tiled_cuda_kernel_matches_pure_and_bounding_box_on_every_window(name, m, source_upper):
    window = WINDOWS[name](m)
    X = np.random.default_rng(m).standard_normal((m, m))
    want = window_reference(X, window, source_upper)
    results = {}
    for implementation in ("pure", "bounding_box", "CUDA"):
        sdfg = windowed_sdfg(implementation, window, source_upper, m)
        if implementation != "pure":
            sdfg.apply_gpu_transformations(validate=False, simplify=False)
        got = X.copy()
        sdfg(X=got)
        results[implementation] = got
    assert np.array_equal(results["pure"], want)
    assert np.array_equal(results["bounding_box"], results["pure"])
    assert np.array_equal(results["CUDA"], results["pure"])


def test_the_cuda_expansion_takes_a_banded_window_and_passes_its_bounds():
    sdfg = windowed_sdfg("CUDA", (2, 20, 3, 30), True, 40)
    sdfg.expand_library_nodes()
    code = "\n".join(n.code.as_string for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.Tasklet))
    assert "(int)(2), (int)(20), (int)(30), 3, 1" in code


# Reproducer: CPF: render and canonicalization fixes for v1.0.1 (6db8721f3d)
def test_the_bounding_box_skips_rows_with_no_column():
    """Rows ``M - 2`` and ``M - 1`` of ``for j in range(i + 2, M)`` are empty; clamped into the box, row ``M - 2``
    copied ``X[M - 2, M - 1]`` onto ``X[M - 1, M - 2]``, an element the nest never writes."""
    sdfg = dace.SDFG("sym_bbox_offset2")
    sdfg.add_array("X", [M, M], dace.float64)
    st = sdfg.add_state()
    node = Symmetrize("sym", row_lo="0", row_hi="M", col_offset=2, col_hi="M", source_upper=True)
    st.add_node(node)
    st.add_edge(st.add_read("X"), None, node, "_in", dace.Memlet("X[0:M, 0:M]"))
    st.add_edge(node, "_out", st.add_write("X"), None, dace.Memlet("X[0:M, 0:M]"))
    node.implementation = "bounding_box"
    sdfg.expand_library_nodes()
    sdfg.validate()

    m = 9
    X = np.random.default_rng(4).standard_normal((m, m))
    want = X.copy()
    for i in range(m):
        for j in range(i + 2, m):
            want[j, i] = want[i, j]
    got = X.copy()
    sdfg(X=got, M=m)
    assert np.array_equal(got, want)


if __name__ == "__main__":
    test_node_expands_and_runs()
    test_a_bound_only_the_nest_names_stays_declared()
    test_lifts_and_parallelizes(symmetrize_upper, True)
    test_lifts_and_parallelizes(symmetrize_lower, False)
    test_cross_array_copy_not_lifted()
    test_a_band_stays_a_loop_and_mirrors_only_the_band()
    test_the_triangular_column_map_never_reaches_a_launch_dimension()
    test_the_bounding_box_expansion_walks_a_rectangle_and_computes_the_same_mirror(True)
    test_the_bounding_box_expansion_walks_a_rectangle_and_computes_the_same_mirror(False)
    for upper in (True, False):
        for size in (9, 32, 33, 64, 100):
            test_the_tiled_cuda_kernel_mirrors_every_size(upper, size)
    for name in sorted(WINDOWS):
        for upper in (True, False):
            test_pure_and_bounding_box_agree_on_every_window(name, upper)
            for size in (9, 33, 100):
                test_the_tiled_cuda_kernel_matches_pure_and_bounding_box_on_every_window(name, size, upper)
    test_the_cuda_expansion_takes_a_banded_window_and_passes_its_bounds()
    test_the_bounding_box_skips_rows_with_no_column()
