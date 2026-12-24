# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""DaCe must find a BLAS implementation on a machine that has one installed.

Regression this guards: spack and conda ship OpenBLAS as a single ``libopenblas`` (no
reference-BLAS symlinks ``libblas``/``libcblas``/``liblapacke``, and headers under the
install's own ``include`` dir). The OpenBLAS environment used to look only for the
reference-BLAS libraries via ``ctypes.util.find_library``, so ``is_installed()`` was
``False`` and no BLAS lane was available even after ``spack load openblas``.
"""

import ctypes.util
import functools
import os
import warnings

import numpy as np
import pytest

import dace
from dace.libraries.blas import Gemm
from dace.libraries.blas import environments as blas_envs
from dace.libraries.blas.environments import OpenBLAS
from dace.libraries.blas.environments import openblas as openblas_env
from dace.libraries.lapack.nodes.syevd import Syevd

#: Every BLAS-providing environment DaCe ships.
ALL_BLAS_ENVIRONMENTS = [OpenBLAS, blas_envs.IntelMKL, blas_envs.cuBLAS, blas_envs.hipBLAS]


def _system_has_a_blas():
    """True if any BLAS shared library is loadable here (spack/conda OpenBLAS, reference
    BLAS, or MKL) -- i.e. DaCe *ought* to be able to find one."""
    return any(ctypes.util.find_library(n) for n in ("openblas", "blas", "cblas", "mkl_rt", "mkl_rt.1"))


@functools.lru_cache(maxsize=1, typed=True)
def _openmp_runtime_loadable():
    """True if the OpenMP runtime can actually be dlopen'd. DaCe's CMake build always links
    OpenMP, so *any* DaCe-compiled .so needs it at load time; if the toolchain's libomp/
    libgomp dir isn't on LD_LIBRARY_PATH (nor rpath'd), loading fails independently of BLAS.
    Gating the end-to-end test on this keeps a BLAS check from failing for an OpenMP-runtime
    reason (see the slurm scripts / native_harness.openmp_rpath_flags that set this up)."""
    for name in ("libomp.so", "libgomp.so.1", "libgomp.so"):
        try:
            ctypes.CDLL(name)
            return True
        except OSError:
            continue
    return False


# Reproducer: Fix DaCe compile hangs + OpenMP/OpenBLAS discovery under srun on daint (26cff007fe)
def test_some_blas_environment_detected_when_a_blas_is_present():
    """If the machine has a BLAS at all, at least one DaCe BLAS environment must detect it."""
    assert _system_has_a_blas(), "no BLAS library installed on this machine"
    detected = {env.__name__: env.is_installed() for env in ALL_BLAS_ENVIRONMENTS}
    assert any(detected.values()), (
        f"a BLAS library is loadable but no DaCe BLAS environment detected it: {detected}. "
        "DaCe cannot build any BLAS library node in this configuration."
    )


# Reproducer: Fix DaCe compile hangs + OpenMP/OpenBLAS discovery under srun on daint (26cff007fe)
def test_openblas_single_library_is_detected():
    """The spack/conda single-``libopenblas`` layout must be detected (the reported bug)."""
    assert ctypes.util.find_library("openblas"), "libopenblas not loadable (run `spack load openblas` / not installed)"

    assert OpenBLAS.is_installed(), "libopenblas is loadable but OpenBLAS.is_installed() is False"

    libs = OpenBLAS.cmake_libraries()
    assert libs, "OpenBLAS.is_installed() is True but cmake_libraries() is empty"

    if OpenBLAS._mode() == "direct_link":
        # A single libopenblas -> headers live off the default include path, so an include
        # dir with cblas.h must be provided, and we must NOT require find_package(BLAS)
        # (CMake can't satisfy it for an off-path spack/conda install -> configure would fail).
        includes = OpenBLAS.cmake_includes()
        assert includes, "single libopenblas but no include dir was resolved for cblas.h"
        assert any(os.path.isfile(os.path.join(inc, "cblas.h")) for inc in includes), (
            f"resolved include dirs lack cblas.h: {includes}"
        )
        assert not OpenBLAS.cmake_packages(), "single libopenblas must link directly, not require find_package(BLAS)"


def test_openblas_threading_flavor_is_probed_and_never_fatal():
    """The threading flavor must be reported, and a non-OpenMP one must stay a warning.

    spack's ``threads=openmp``/``threads=pthreads``/``threads=none`` all install a file named
    ``libopenblas.so``, so only ``openblas_get_parallel()`` distinguishes them -- and a pthreads
    build silently wrecks timings, spawning a pool separate from libgomp's that oversubscribes the
    machine inside DaCe's OpenMP maps. Detecting that must never break a build: it is a performance
    problem, not a correctness one.
    """
    assert ctypes.util.find_library("openblas"), "libopenblas not loadable (run `spack load openblas` / not installed)"

    code, config, path = openblas_env._openblas_threading_flavor()
    assert code is not None, "OpenBLAS too old to export openblas_get_parallel(), or not dlopen-able here"
    assert code in openblas_env.OPENBLAS_PARALLEL_NAMES, f"undocumented openblas_get_parallel() code {code}"
    assert config, f"openblas_get_parallel() returned {code} but openblas_get_config() gave {config!r}"
    assert path, "threading flavor probed but the library path was not reported"

    # Whatever the flavor, the environment stays usable -- warn, never raise, never go empty.
    # The warning is emitted at most once per process, so an earlier test may already have spent
    # it; clear the cache to make this check independent of test order.
    openblas_env._warn_unless_openmp_threaded.cache_clear()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        libs = OpenBLAS.cmake_libraries()
        OpenBLAS.cmake_libraries()  # lru_cache => the flavor warning must not repeat
    assert libs, f"OpenBLAS resolves to the {openblas_env.OPENBLAS_PARALLEL_NAMES[code]} build but was disabled"
    flavor_warnings = [w for w in caught if "openblas_get_config" in str(w.message)]
    assert len(flavor_warnings) <= 1, f"threading-flavor warning repeated: {[str(w.message) for w in caught]}"
    if code != 2:
        assert flavor_warnings, f"{openblas_env.OPENBLAS_PARALLEL_NAMES[code]} OpenBLAS was not warned about"


# Reproducer: Fix DaCe compile hangs + OpenMP/OpenBLAS discovery under srun on daint (26cff007fe)
def test_gemm_compiles_and_runs_through_openblas():
    """End-to-end: a GEMM library node compiles and runs via the OpenBLAS implementation
    (finding + including + linking libopenblas) and matches numpy."""
    assert OpenBLAS.is_installed(), "OpenBLAS not installed on this machine"
    # Probed here, not in a ``skipif``: that argument runs at COLLECTION, and dlopening an OpenMP
    # runtime there leaves it mapped for every later test in the interpreter.
    assert _openmp_runtime_loadable(), (
        "OpenMP runtime (libomp/libgomp) not loadable -- DaCe-compiled .so cannot be "
        "loaded; set up LD_LIBRARY_PATH/rpath for the toolchain first"
    )
    prev = Gemm.default_implementation
    Gemm.default_implementation = "OpenBLAS"
    try:

        @dace.program
        def simple_gemm(A: dace.float64[32, 24], B: dace.float64[24, 16]):
            return A @ B

        A = np.random.rand(32, 24)
        B = np.random.rand(24, 16)
        result = simple_gemm(A, B)
        assert np.allclose(result, A @ B)
    finally:
        Gemm.default_implementation = prev


# Reproducer: A pthreads OpenBLAS stays on one thread so it does not compete with the OpenMP team (0f8a52f430)
def test_a_program_using_openblas_defers_its_threads_to_openmp():
    """The program's initialization keeps a pthreads OpenBLAS on one thread, so its pool does not compete with
    the OpenMP team for the cores; the check runs in the generated code, so a netlib link still builds."""
    prev = Gemm.default_implementation
    Gemm.default_implementation = "OpenBLAS"
    try:

        @dace.program
        def deferring_gemm(A: dace.float64[32, 24], B: dace.float64[24, 16]):
            return A @ B

        sdfg = deferring_gemm.to_sdfg()
        sdfg.expand_library_nodes()
        code = "\n".join(obj.clean_code for obj in sdfg.generate_code())
    finally:
        Gemm.default_implementation = prev
    assert "dace::blas::DeferOpenBlasThreadsToOpenMP();" in code
    assert "LAPACKE_" not in code, "a program without LAPACK calls into it"


# Reproducer: ls3df_scf died in one process of ten, "LAPACKE_dsyevd failed with info 5": all threads made the first
# LAPACK call at once, and an OpenBLAS without Fortran computes its machine constants there without a lock
def test_a_program_calling_openblas_lapack_computes_its_constants_before_any_team():
    @dace.program
    def eigenvalues_per_thread(A: dace.float64[8, 6, 6], w: dace.float64[8, 6]):
        for i in dace.map[0:8]:
            w[i], unused = np.linalg.eigh(A[i])

    prev = Syevd.default_implementation
    Syevd.default_implementation = "OpenBLAS"
    try:
        sdfg = eigenvalues_per_thread.to_sdfg()
        sdfg.expand_library_nodes()
        code = "\n".join(obj.clean_code for obj in sdfg.generate_code())
    finally:
        Syevd.default_implementation = prev
    assert "LAPACKE_dsyevd(" in code
    init = code[code.index(f"__dace_init_{sdfg.name}(") :]
    init = init[: init.index("return __state;")]
    assert "LAPACKE_dlamch('E');" in init and "LAPACKE_slamch('E');" in init
    if not OpenBLAS.is_installed():
        pytest.skip("no OpenBLAS to run with")
    a = np.random.default_rng(0).random((8, 6, 6))
    a, w = a + a.transpose(0, 2, 1), np.zeros((8, 6))
    sdfg(A=a, w=w)
    np.testing.assert_allclose(w, np.linalg.eigvalsh(a), rtol=1e-10, atol=1e-12)


def mapped_openblas() -> ctypes.CDLL:
    with open("/proc/self/maps", encoding="utf-8") as maps:
        paths = sorted(dict.fromkeys(line.split()[-1] for line in maps if "/" in line and "libopenblas" in line))
    assert paths, "the OpenBLAS program mapped no libopenblas"
    return ctypes.CDLL(paths[0])


# Reproducer: the OpenBLAS pin outlived its program, and children the host forked later inherited one thread
def test_a_finalized_program_gives_openblas_its_thread_count_back():
    """The pin to one thread lasts the program's lifetime: its exit restores the count the process had."""
    assert _openmp_runtime_loadable(), "OpenMP runtime (libomp/libgomp) not loadable"
    prev = Gemm.default_implementation
    Gemm.default_implementation = "OpenBLAS"
    try:

        @dace.program
        def restoring_gemm(A: dace.float64[32, 24], B: dace.float64[24, 16]):
            return A @ B

        program = restoring_gemm.to_sdfg().compile()
    finally:
        Gemm.default_implementation = prev
    library = mapped_openblas()
    if library.openblas_get_parallel() != 1:
        # An OpenMP build resets its count from the OpenMP runtime on its own calls (ault's USE_OPENMP 0.3.30 read 4
        # after a set to 3), and a program pins only a pthreads build: there is no count of its own to give back.
        pytest.skip("only a pthreads OpenBLAS is pinned; an OpenMP build sets its own thread count per call")
    library.openblas_set_num_threads(3)
    before = library.openblas_get_num_threads()
    A = np.random.rand(32, 24)
    B = np.random.rand(24, 16)
    assert np.allclose(program(A=A, B=B), A @ B)
    during = library.openblas_get_num_threads()
    program.finalize()
    assert during == 1, "a pthreads OpenBLAS ran beside the OpenMP team"
    assert library.openblas_get_num_threads() == before, "the program's exit left OpenBLAS at its pinned count"


def pinned_gemm_program():
    prev = Gemm.default_implementation
    Gemm.default_implementation = "OpenBLAS"
    try:

        @dace.program
        def lingering_gemm(A: dace.float64[32, 24], B: dace.float64[24, 16]):
            return A @ B

        return lingering_gemm.to_sdfg().compile()
    finally:
        Gemm.default_implementation = prev


# Reproducer: a program exiting late (garbage-collected) overwrote the count another program or the host had set since
def test_a_program_exiting_late_leaves_the_thread_count_set_since_its_pin():
    assert _openmp_runtime_loadable(), "OpenMP runtime (libomp/libgomp) not loadable"
    lingering = pinned_gemm_program()
    lingering(A=np.random.rand(32, 24), B=np.random.rand(24, 16))
    library = mapped_openblas()
    since = 2 if library.openblas_get_num_procs() != 2 else 3
    library.openblas_set_num_threads(since)
    lingering.finalize()
    assert library.openblas_get_num_threads() == since, "the late exit gave back the count from before its own pin"


if __name__ == "__main__":
    test_some_blas_environment_detected_when_a_blas_is_present()
    test_openblas_single_library_is_detected()
    test_openblas_threading_flavor_is_probed_and_never_fatal()
    test_gemm_compiles_and_runs_through_openblas()
    test_a_program_using_openblas_defers_its_threads_to_openmp()
    test_a_program_calling_openblas_lapack_computes_its_constants_before_any_team()
    test_a_finalized_program_gives_openblas_its_thread_count_back()
    test_a_program_exiting_late_leaves_the_thread_count_set_since_its_pin()
