# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""FFTW3 environment: ``libfftw3`` (double) and ``libfftw3f`` (single), each with its OpenMP planner when installed.

``fftw3.cmake`` links them: the CMake package's target, else pkg-config, under ``$FFTW_ROOT`` when set. Python finds
the same libraries (``lib`` / ``lib64`` under ``$FFTW_ROOT``, else the loader's search) to tell whether FFTW3 and its
OpenMP planner are installed, which picks the expansion and whether it threads.
"""

import ctypes.util
import functools
import glob
import os

import dace.library
from dace.libraries.fft.environments.plans import FFTPlans

#: Each precision's OpenMP planner and base library.
LIBRARIES = ("fftw3_omp", "fftw3", "fftw3f_omp", "fftw3f")


@functools.lru_cache(maxsize=None, typed=True)
def installed(root: str | None) -> tuple[str, ...]:
    """The :data:`LIBRARIES` found under ``root``.

    :param root: The FFTW root, ``None`` for the loader's search.
    :return: The library paths.
    """

    def find(lib: str) -> str | None:
        if root is None:
            return ctypes.util.find_library(lib)
        hits = sorted(glob.glob(os.path.join(root, "lib", f"lib{lib}.so*")))
        hits += sorted(glob.glob(os.path.join(root, "lib64", f"lib{lib}.so*")))
        return hits[0] if hits else None

    return tuple(path for path in map(find, LIBRARIES) if path)


def libraries() -> tuple[str, ...]:
    return installed(os.environ.get("FFTW_ROOT") or None)


def threaded(double: bool) -> bool:
    """Whether the build links FFTW's OpenMP planner of a precision.

    :param double: Double (``fftw3_omp``) or single (``fftw3f_omp``) precision.
    :return: True if the planner is linked.
    """
    name = "libfftw3_omp." if double else "libfftw3f_omp."
    return any(os.path.basename(lib).startswith(name) for lib in libraries())


@dace.library.environment
class FFTW3:
    cmake_minimum_version = "3.6"
    cmake_packages: list[str] = []
    cmake_libraries: list[str] = []
    cmake_variables: dict[str, str] = {}
    cmake_compile_flags: list[str] = []
    cmake_link_flags: list[str] = []
    cmake_files = ["fftw3"]

    # The state struct, whose plan caches name fftw_plan, is also written into a GPU backend file
    headers = {"frame": ["fftw3.h", "omp.h"], "cuda": ["fftw3.h"]}
    state_fields = ["dace::fft::PlanCache<fftw_plan> fftw_plans;", "dace::fft::PlanCache<fftwf_plan> fftwf_plans;"]
    init_code = ""
    finalize_code = ""
    dependencies = [FFTPlans]

    @staticmethod
    def cmake_includes() -> list[str]:
        """``$FFTW_ROOT/include`` when set: a CPF unit compiles against it without CMake."""
        root = os.environ.get("FFTW_ROOT")
        return [os.path.join(root, "include")] if root else []

    @staticmethod
    def is_installed():
        return any(os.path.basename(lib).startswith("libfftw3.") for lib in libraries())
