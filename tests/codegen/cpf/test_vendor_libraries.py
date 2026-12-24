# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""CPF lowers BLAS, LAPACK and FFT library nodes to the one vendor library family of the architecture.

On the host that is OpenBLAS (CBLAS and LAPACKE) and FFTW3: a matrix product is ``cblas_dgemm``, a Cholesky
factorization ``LAPACKE_dpotrf``, a transform an FFTW plan -- not CPF loops. The unit stays self-contained in the
DaCe sense (no DaCe header, no init handshake): it includes the library's own system headers, and names the
library on :attr:`~dace.codegen.cpf.Rendering.link` and by family on :attr:`~dace.codegen.cpf.Rendering.libraries`.
Each case is built against that link line and computes what numpy does.
"""

import ctypes.util

import numpy as np
import pytest

import dace
from dace import cpf_lowering
from dace.codegen.cpf import render
from dace.libraries.blas.environments.openblas import OpenBLAS
from dace.libraries.fft.environments.fftw3 import FFTW3
from tests.codegen.cpf.conftest import build_standalone, call_standalone

N = dace.symbol("N")
SIZE = 24


@dace.program
def vendor_gemm(a: dace.float64[N, N], b: dace.float64[N, N], c: dace.float64[N, N]):
    c[:] = a @ b


@dace.program
def vendor_zgemm(a: dace.complex128[N, N], b: dace.complex128[N, N], c: dace.complex128[N, N]):
    c[:] = a @ b


@dace.program
def vendor_cholesky(a: dace.float64[N, N], low: dace.float64[N, N]):
    low[:] = np.linalg.cholesky(a)


@dace.program
def vendor_solve(a: dace.float64[N, N], b: dace.float64[N], x: dace.float64[N]):
    x[:] = np.linalg.solve(a, b)


@dace.program
def vendor_eigvalsh(a: dace.float64[N, N], w: dace.float64[N]):
    w[:] = np.linalg.eigvalsh(a)


@dace.program
def integer_gemv(a: dace.int64[N, N], x: dace.int64[N], y: dace.int64[N]):
    y[:] = a @ x


@dace.program
def vendor_fft(a: dace.complex128[N], b: dace.complex128[N]):
    b[:] = np.fft.fft(a)


def spd(rng):
    m = rng.standard_normal((SIZE, SIZE))
    return m @ m.T + SIZE * np.eye(SIZE)


def complex_matrix(rng):
    return rng.standard_normal((SIZE, SIZE)) + 1j * rng.standard_normal((SIZE, SIZE))


#: label -> (program, the call the unit must make, its family, inputs, outputs from numpy)
CASES = {
    "gemm": (
        vendor_gemm,
        "cblas_dgemm",
        "blas",
        lambda rng: {"a": rng.standard_normal((SIZE, SIZE)), "b": rng.standard_normal((SIZE, SIZE))},
        lambda inputs: {"c": inputs["a"] @ inputs["b"]},
    ),
    "zgemm": (
        vendor_zgemm,
        "cblas_zgemm",
        "blas",
        lambda rng: {"a": complex_matrix(rng), "b": complex_matrix(rng)},
        lambda inputs: {"c": inputs["a"] @ inputs["b"]},
    ),
    "cholesky": (
        vendor_cholesky,
        "LAPACKE_dpotrf",
        "lapack",
        lambda rng: {"a": spd(rng)},
        lambda inputs: {"low": np.linalg.cholesky(inputs["a"])},
    ),
    "solve": (
        vendor_solve,
        "LAPACKE_dgetrf",
        "lapack",
        lambda rng: {"a": spd(rng), "b": rng.standard_normal(SIZE)},
        lambda inputs: {"x": np.linalg.solve(inputs["a"], inputs["b"])},
    ),
    "eigvalsh": (
        vendor_eigvalsh,
        "LAPACKE_dsyevd",
        "lapack",
        lambda rng: {"a": spd(rng)},
        lambda inputs: {"w": np.linalg.eigvalsh(inputs["a"])},
    ),
    "fft": (
        vendor_fft,
        "fftw_plan_guru64_dft",
        "fftw",
        lambda rng: {"a": rng.standard_normal(SIZE) + 1j * rng.standard_normal(SIZE)},
        lambda inputs: {"b": np.fft.fft(inputs["a"])},
    ),
}


@pytest.mark.parametrize("language", ["c++", "c"])
@pytest.mark.parametrize("label", sorted(CASES))
def test_a_library_node_renders_as_the_vendor_call_and_computes_what_numpy_does(label, language):
    program, call, family, make_inputs, expected = CASES[label]
    environment = FFTW3 if family == "fftw" else OpenBLAS
    if not environment.is_installed():
        pytest.skip(f"{environment.__name__} is not installed here")
    sdfg = program.to_sdfg(simplify=True)
    sdfg.name = f"cpf_vendor_{label}_{'c' if language == 'c' else 'cpp'}"
    rendering = render(sdfg, language=language)
    assert f"{call}(" in rendering.code, f"{label}: no {call} call in the rendering:\n{rendering.code}"
    assert family in rendering.libraries, rendering.libraries
    assert rendering.link, f"{label}: a unit that calls {family} must name it on its link line"

    # The harness adds this machine's install paths and the rendering's link line (conftest.vendor_build_flags).
    library = build_standalone(rendering.code, sdfg.name, language=language)
    inputs = make_inputs(np.random.default_rng(0))
    arguments = {name: value.copy() for name, value in inputs.items()}
    for name, want in expected(inputs).items():
        arguments[name] = np.zeros_like(want)
    arguments["N"] = SIZE
    call_standalone(library, rendering.sdfg, arguments, rendering.arguments)
    for name, want in expected(inputs).items():
        assert np.allclose(arguments[name], want, rtol=1e-10, atol=1e-10), (
            f"{label}/{name}: {arguments[name]} != {want}"
        )


# Reproducer: CPF had no way to render library nodes as loops on purpose; with library calls off, each expansion names
# the vendor call it stands for
@pytest.mark.parametrize("label", ["gemm", "cholesky", "fft"])
def test_without_library_calls_a_node_renders_as_loops_commented_with_its_call(label):
    program, call, family, make_inputs, expected = CASES[label]
    environment = FFTW3 if family == "fftw" else OpenBLAS
    if not environment.is_installed():
        pytest.skip(f"{environment.__name__} is not installed here")
    sdfg = program.to_sdfg(simplify=True)
    sdfg.name = f"cpf_loops_{label}"
    rendering = render(sdfg, language="c", library_calls=False)
    code_lines = [line for line in rendering.code.splitlines() if not line.lstrip().startswith("//")]
    assert not any(f"{call}(" in line for line in code_lines), rendering.code
    assert any("library equivalent:" in line and call in line for line in rendering.code.splitlines()), rendering.code
    assert family not in rendering.libraries, rendering.libraries

    library = build_standalone(rendering.code, sdfg.name, language="c")
    inputs = make_inputs(np.random.default_rng(0))
    arguments = {name: value.copy() for name, value in inputs.items()}
    for name, want in expected(inputs).items():
        arguments[name] = np.zeros_like(want)
    arguments["N"] = SIZE
    call_standalone(library, rendering.sdfg, arguments, rendering.arguments)
    for name, want in expected(inputs).items():
        assert np.allclose(arguments[name], want, rtol=1e-10, atol=1e-10), f"{label}/{name}"


# Reproducer: the comment named one result tile's call of the team split (``__i1 - __i0`` rows at ``_c + __i0``), not
# the call the loops stand for
def test_the_library_equivalent_of_a_gemm_is_the_whole_call():
    if not OpenBLAS.is_installed():
        pytest.skip("OpenBLAS is not installed here")
    sdfg = vendor_gemm.to_sdfg(simplify=True)
    sdfg.name = "cpf_loops_gemm_whole_call"
    rendering = render(sdfg, language="c", library_calls=False, check_compiles=False)
    comment = next(line for line in rendering.code.splitlines() if "library equivalent:" in line)
    assert "cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, N, N, N," in comment, comment
    assert "__i0" not in comment and "__j0" not in comment, comment


def test_the_openblas_unit_keeps_a_pthreads_build_off_the_openmp_team():
    """DaCe's environment runs ``DeferOpenBlasThreadsToOpenMP`` at init; the unit has no init, so it carries the
    same step as a load-time constructor -- and no DaCe header for it."""
    code = render(vendor_gemm.to_sdfg(simplify=True), language="c", check_compiles=False).code
    assert "__attribute__((constructor)) static void cpf_defer_openblas_threads" in code
    assert "dace_openblas.h" not in code and "dace_blas.h" not in code


# Reproducer: ls3df_scf died when all threads made the first LAPACK call at once (``OpenBLASLapack`` has the reason)
@pytest.mark.parametrize("label, calls_lapack", [("cholesky", True), ("gemm", False)])
def test_only_a_unit_calling_lapack_computes_its_constants_at_load_time(label, calls_lapack):
    code = render(CASES[label][0].to_sdfg(simplify=True), language="c", check_compiles=False).code
    assert ("__attribute__((constructor)) static void cpf_compute_lapack_constants" in code) == calls_lapack
    assert ("LAPACKE_dlamch('E');" in code) == calls_lapack


def test_the_rendering_names_the_include_directory_of_an_openblas_off_the_default_paths(monkeypatch, tmp_path):
    """A spack or module OpenBLAS keeps ``cblas.h`` off the default search path; whoever compiles the unit needs
    its ``-I``, which the rendering carries (:attr:`~dace.codegen.cpf.Rendering.includes`). A kernel NestForge
    built did not compile on such a machine (``cblas.h: No such file or directory``)."""
    include = tmp_path / "include"
    monkeypatch.setattr(OpenBLAS, "cmake_includes", staticmethod(lambda: [str(include)]))

    rendering = render(vendor_gemm.to_sdfg(simplify=True), language="c++", check_compiles=False)

    assert "cblas_dgemm" in rendering.code
    assert rendering.includes == (f"-I{include}",)


def test_a_unit_calling_no_vendor_library_needs_no_include_directory(monkeypatch, tmp_path):
    """The int64 GEMV takes loops, so no OpenBLAS environment is named: no ``-I`` for it."""
    monkeypatch.setattr(OpenBLAS, "cmake_includes", staticmethod(lambda: [str(tmp_path / "include")]))
    rendering = render(integer_gemv.to_sdfg(simplify=True), language="c++", check_compiles=False)
    assert rendering.includes == ()


@pytest.mark.parametrize("language", ["c++", "c"])
def test_a_product_the_chooser_gives_the_pure_expansion_names_no_vendor_library(language):
    """CBLAS has no int64 GEMV, so the chooser takes the loops. The unit calls nothing of the vendor library, so it
    includes none of its headers and links nothing."""
    rendering = render(integer_gemv.to_sdfg(simplify=True), language=language)
    assert "cblas_" not in rendering.code
    for header in ("<cblas.h>", "<lapacke.h>"):
        assert f"#include {header}" not in rendering.code, rendering.code
    assert "cpf_defer_openblas_threads" not in rendering.code
    assert rendering.link == () and rendering.libraries == ()


@dace.program
def vendor_batched_fft(a: dace.complex128[N, N], b: dace.complex128[N, N]):
    b[:] = np.fft.fft(a, axis=1)


@pytest.mark.parametrize("language", ["c++", "c"])
@pytest.mark.parametrize("batched", [False, True])
def test_a_transform_plans_on_the_openmp_team_and_links_fftw_omp(language, batched):
    """fft_1d (one large transform) ran on one thread: CPF planned single-threaded and linked only ``libfftw3``. A unit
    now plans on the team (``fftw_plan_with_nthreads``), as BLAS runs threaded, and names the OpenMP companion ahead of
    the library it extends; a batch (cegterg's ``notcnv`` bands of one grid) goes to the planner whole."""
    if not FFTW3.is_installed() or ctypes.util.find_library("fftw3_omp") is None:
        pytest.skip("FFTW3 with its OpenMP companion is not installed here")
    program = vendor_batched_fft if batched else vendor_fft
    sdfg = program.to_sdfg(simplify=True)
    sdfg.name = f"cpf_threaded_fft_{'batch' if batched else 'one'}_{'c' if language == 'c' else 'cpp'}"
    rendering = render(sdfg, language=language)
    assert "fftw_plan_with_nthreads(" in rendering.code, rendering.code
    assert rendering.link.index("-lfftw3_omp") < rendering.link.index("-lfftw3"), rendering.link
    assert rendering.libraries[:2] == ("fftw_omp", "fftw"), rendering.libraries
    assert "#pragma omp parallel for collapse" not in rendering.code, rendering.code
    library = build_standalone(rendering.code, sdfg.name, language=language, link=rendering.link)
    rng = np.random.default_rng(0)
    shape = (SIZE, SIZE) if batched else (SIZE,)
    a = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    arguments = {"a": a.copy(), "b": np.zeros_like(a), "N": SIZE}
    call_standalone(library, rendering.sdfg, arguments, rendering.arguments)
    want = np.fft.fft(a, axis=1) if batched else np.fft.fft(a)
    assert np.allclose(arguments["b"], want, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("language", ["c++", "c"])
def test_one_loaded_unit_transforms_many_sizes_from_concurrent_threads(language):
    """A C unit planned, ran and destroyed an FFTW plan per call; one that caches its plans must key them by size and
    plan under a lock, since a loaded unit runs at several sizes, some from threads at once. More sizes than one call
    site keeps plans for also run the uncached path."""
    if not FFTW3.is_installed():
        pytest.skip("FFTW3 is not installed here")
    from concurrent.futures import ThreadPoolExecutor

    from dace.libraries.fft.nodes.fft import FFTW_C_PLANS_PER_CALL

    sdfg = vendor_batched_fft.to_sdfg(simplify=True)
    sdfg.name = f"cpf_fft_sizes_{'c' if language == 'c' else 'cpp'}"
    rendering = render(sdfg, language=language)
    library = build_standalone(rendering.code, sdfg.name, language=language, link=rendering.link)
    rng = np.random.default_rng(0)
    sizes = [8 + n % (FFTW_C_PLANS_PER_CALL + 4) for n in range(4 * (FFTW_C_PLANS_PER_CALL + 4))]
    cases = [rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)) for n in sizes]

    def transform(a: np.ndarray) -> np.ndarray:
        arguments = {"a": a.copy(), "b": np.zeros_like(a), "N": a.shape[0]}
        call_standalone(library, rendering.sdfg, arguments, rendering.arguments)
        return arguments["b"]

    with ThreadPoolExecutor(8) as pool:
        for a, b in zip(cases, pool.map(transform, cases)):
            assert np.allclose(b, np.fft.fft(a, axis=1), rtol=1e-10, atol=1e-10), a.shape


@dace.program
def strided_tap_tensordot(w: dace.float64[N, N, 3], b: dace.float64[N, N], c: dace.float64[N, N]):
    c[:] = np.tensordot(w[:, :, 1], b, axes=([0], [0]))


@pytest.mark.parametrize("language", ["c++", "c"])
def test_a_product_whose_operand_no_blas_call_addresses_keeps_its_loops(language):
    """``w[:, :, 1]`` is strided on both matrix axes, so no BLAS leading dimension names it; canonicalization's
    finalize gives such a GEMM the loop expansion, and the rendering must not put the vendor call back in front of
    it (``sAM or sAK should be 1``: conv_transpose3d_avg_pool_clamp_softmax_multiply's weight tap)."""
    if not OpenBLAS.is_installed():
        pytest.skip("OpenBLAS is not installed here")
    from dace.transformation.passes.canonicalize.pipeline import canonicalize
    from dace.transformation.passes.finalize.finalize import finalize_for_target

    sdfg = strided_tap_tensordot.to_sdfg(simplify=True)
    sdfg.name = f"cpf_strided_tap_{'c' if language == 'c' else 'cpp'}"
    canonicalize(sdfg, target="cpu")
    finalize_for_target(sdfg, "cpu")
    rendering = render(sdfg, language=language)
    library = build_standalone(rendering.code, sdfg.name, language=language)
    rng = np.random.default_rng(0)
    w = rng.standard_normal((SIZE, SIZE, 3))
    b = rng.standard_normal((SIZE, SIZE))
    arguments = {"w": w.copy(), "b": b.copy(), "c": np.zeros((SIZE, SIZE)), "N": SIZE}
    call_standalone(library, rendering.sdfg, arguments, rendering.arguments)
    assert np.allclose(arguments["c"], np.tensordot(w[:, :, 1], b, axes=([0], [0])), rtol=1e-10, atol=1e-10)


TI, TJ, TK = (dace.symbol(name, dtype=dace.int64, positive=True) for name in ("TI", "TJ", "TK"))


@dace.program
def vendor_scaled_gemm(
    alpha: dace.float64, beta: dace.float64, c: dace.float64[TI, TJ], a: dace.float64[TI, TK], b: dace.float64[TK, TJ]
):
    c[:] = alpha * a @ b + beta * c


# Reproducer: a top-level dgemm ran on one core under the pinned pthreads OpenBLAS (gemm L 0.89x numba, ault 926866)
@pytest.mark.parametrize("language", ["c++", "c"])
def test_a_top_level_gemm_splits_its_result_over_the_openmp_team(language):
    if not OpenBLAS.is_installed():
        pytest.skip("OpenBLAS is not installed here")
    from dace.transformation.passes.canonicalize.pipeline import canonicalize
    from dace.transformation.passes.finalize.finalize import finalize_for_target

    sdfg = vendor_scaled_gemm.to_sdfg(simplify=True)
    sdfg.name = f"cpf_team_gemm_{'c' if language == 'c' else 'cpp'}"
    canonicalize(sdfg, target="cpu")
    finalize_for_target(sdfg, "cpu")
    # The benchmark's CPU form: the LLM-friendly respelling renames the unit's own static helpers
    rendering = render(sdfg, language=language, llm_friendly=True)
    assert "omp parallel for collapse(2) schedule(static) if(__pr * __pc > 1)" in rendering.code
    library = build_standalone(rendering.code, sdfg.name, language=language)
    rng = np.random.default_rng(0)
    # Both result extents span tiles: a team of 2 or more threads takes the split
    a, b, c = rng.standard_normal((300, 40)), rng.standard_normal((40, 520)), rng.standard_normal((300, 520))
    arguments = {"alpha": 1.5, "beta": 0.25, "a": a, "b": b, "c": c.copy(), "TI": 300, "TJ": 520, "TK": 40}
    call_standalone(library, rendering.sdfg, arguments, rendering.arguments)
    assert np.allclose(arguments["c"], 1.5 * (a @ b) + 0.25 * c, rtol=1e-10, atol=1e-10)


@dace.program
def vendor_tall_product(c: dace.float64[TI, TJ], a: dace.float64[TK, TI], b: dace.float64[TK, TJ]):
    c[:] = a.T @ b


# Reproducer: CPF re-picked OpenBLAS over finalize's split-K Planned GEMM, so kmeans' onehot.T @ X (16 x 100 over
# 1M rows) ran on one thread, 0.50x numba (kmeans, L sweep d13b-106h)
@pytest.mark.parametrize("language", ["c++", "c"])
def test_a_small_product_over_a_long_k_splits_k_over_the_openmp_team(language):
    if not OpenBLAS.is_installed():
        pytest.skip("OpenBLAS is not installed here")
    from dace.transformation.passes.canonicalize.pipeline import canonicalize
    from dace.transformation.passes.finalize.finalize import finalize_for_target

    sdfg = vendor_tall_product.to_sdfg(simplify=True)
    sdfg.name = f"cpf_split_k_gemm_{'c' if language == 'c' else 'cpp'}"
    canonicalize(sdfg, target="cpu")
    finalize_for_target(sdfg, "cpu")
    rendering = render(sdfg, language=language, llm_friendly=True)
    assert "__slices" in rendering.code, "the small result over a long K is not split along K"
    library = build_standalone(rendering.code, sdfg.name, language=language)
    rng = np.random.default_rng(3)
    a, b = rng.standard_normal((40000, 12)), rng.standard_normal((40000, 7))
    arguments = {"c": np.zeros((12, 7)), "a": a, "b": b, "TI": 12, "TJ": 7, "TK": 40000}
    call_standalone(library, rendering.sdfg, arguments, rendering.arguments)
    assert np.allclose(arguments["c"], a.T @ b, rtol=1e-10, atol=1e-10)


@dace.program
def vendor_tall_complex_product(c: dace.complex128[TI, TJ], a: dace.complex128[TK, TI], b: dace.complex128[TK, TJ]):
    c[:] = a.T @ b


# Reproducer: QE cegterg's complex Gramians (72 x 18 over 9171 plane waves) skipped the split-K plan, which was
# real-only, and ran on one core
@pytest.mark.parametrize("language", ["c++", "c"])
def test_a_small_complex_product_over_a_long_k_splits_k_over_the_openmp_team(language):
    if not OpenBLAS.is_installed():
        pytest.skip("OpenBLAS is not installed here")
    from dace.transformation.passes.canonicalize.pipeline import canonicalize
    from dace.transformation.passes.finalize.finalize import finalize_for_target

    sdfg = vendor_tall_complex_product.to_sdfg(simplify=True)
    sdfg.name = f"cpf_split_k_zgemm_{'c' if language == 'c' else 'cpp'}"
    canonicalize(sdfg, target="cpu")
    finalize_for_target(sdfg, "cpu")
    rendering = render(sdfg, language=language, llm_friendly=True)
    assert "__slices" in rendering.code, "the small complex result over a long K is not split along K"
    library = build_standalone(rendering.code, sdfg.name, language=language)
    rng = np.random.default_rng(4)
    a = rng.standard_normal((40000, 12)) + 1j * rng.standard_normal((40000, 12))
    b = rng.standard_normal((40000, 7)) + 1j * rng.standard_normal((40000, 7))
    arguments = {"c": np.zeros((12, 7), dtype=np.complex128), "a": a, "b": b, "TI": 12, "TJ": 7, "TK": 40000}
    call_standalone(library, rendering.sdfg, arguments, rendering.arguments)
    assert np.allclose(arguments["c"], a.T @ b, rtol=1e-10, atol=1e-10)


if __name__ == "__main__":
    for case in sorted(CASES):
        for lang in ("c++", "c"):
            test_a_library_node_renders_as_the_vendor_call_and_computes_what_numpy_does(case, lang)
    for lang in ("c++", "c"):
        test_a_transform_plans_on_the_openmp_team_and_links_fftw_omp(lang, False)
        test_a_transform_plans_on_the_openmp_team_and_links_fftw_omp(lang, True)
        test_one_loaded_unit_transforms_many_sizes_from_concurrent_threads(lang)
    for case in ("gemm", "cholesky", "fft"):
        test_without_library_calls_a_node_renders_as_loops_commented_with_its_call(case)
    test_the_library_equivalent_of_a_gemm_is_the_whole_call()
    test_the_openblas_unit_keeps_a_pthreads_build_off_the_openmp_team()
    for lang in ("c++", "c"):
        test_a_product_the_chooser_gives_the_pure_expansion_names_no_vendor_library(lang)
    for lang in ("c++", "c"):
        test_a_product_whose_operand_no_blas_call_addresses_keeps_its_loops(lang)
    for lang in ("c++", "c"):
        test_a_top_level_gemm_splits_its_result_over_the_openmp_team(lang)
    for lang in ("c++", "c"):
        test_a_small_product_over_a_long_k_splits_k_over_the_openmp_team(lang)
    for lang in ("c++", "c"):
        test_a_small_complex_product_over_a_long_k_splits_k_over_the_openmp_team(lang)


# Reproducer: CPF names LAPACKE on the link line: a distro packages it apart from OpenBLAS, so a unit ca... (8ec999547e)
def test_a_unit_that_calls_lapacke_links_the_lapacke_this_machine_packages_apart():
    """Debian and Ubuntu ship LAPACKE as its own library; libopenblas there has no ``LAPACKE_*``."""
    packaged_apart = ctypes.util.find_library("lapacke") is not None

    assert (
        "-llapacke" in cpf_lowering.openblas_link("LAPACKE_dpotrf(LAPACK_COL_MAJOR, 'L', n, a, n);")
    ) is packaged_apart
    search = tuple(flag for path in OpenBLAS.library_dirs() for flag in (f"-L{path}", f"-Wl,-rpath,{path}"))
    assert cpf_lowering.openblas_link("cblas_ddot(n, x, 1, y, 1);") == (*search, "-lopenblas")


def test_a_standalone_openblas_off_the_linker_path_links_from_its_own_directory(monkeypatch, tmp_path):
    """A module or spack OpenBLAS: ``-lopenblas`` alone fails (``cannot find -lopenblas``) and the loaded unit would
    not find the library either, so the link line names its directory for both."""
    libdir = str(tmp_path / "lib")
    monkeypatch.setattr(OpenBLAS, "library_dirs", staticmethod(lambda: [libdir]))

    assert cpf_lowering.openblas_link("cblas_ddot(n, x, 1, y, 1);") == (
        f"-L{libdir}",
        f"-Wl,-rpath,{libdir}",
        "-lopenblas",
    )
