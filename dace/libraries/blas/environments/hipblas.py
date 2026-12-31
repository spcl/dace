# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
import dace.library
from dace.libraries import hip_dialect
from dace.libraries.blas.environments.cublas import cuBLAS


@dace.library.environment
class hipBLAS:
    cmake_minimum_version = None
    cmake_packages = []
    cmake_variables = {}
    cmake_includes = []
    cmake_libraries = ["hipblas"]
    # The HIP headers require a platform macro when the compiler is not hipcc
    cmake_compile_flags = ["-D__HIP_PLATFORM_AMD__"]
    cmake_link_flags = []
    cmake_files = []

    headers = {"frame": ["../include/dace_hipblas.h"], "cuda": ["../include/dace_hipblas.h"]}
    state_fields = ["dace::blas::HipblasHandle hipblas_handle;"]
    init_code = ""
    finalize_code = ""
    dependencies = []

    @staticmethod
    def handle_setup_code(node):
        hip_dialect.require_rocm("hipBLAS")
        return hip_dialect.to_hip(cuBLAS.handle_setup_code(node), hip_dialect.BLAS)

    @staticmethod
    def is_installed():
        """hipBLAS from ROCm 7 or newer (:data:`hip_dialect.MIN_ROCM`); an older ROCm counts as not installed."""
        version = hip_dialect.rocm_version()
        recent = version is not None and version >= hip_dialect.MIN_ROCM
        return recent and hip_dialect.find_rocm_library("hipblas") is not None
