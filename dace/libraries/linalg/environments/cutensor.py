# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""DaCe library environment for the NVIDIA cuTENSOR backend."""

import ctypes.util

import dace.library


@dace.library.environment
class cuTensor:
    """Build/link configuration and per-node setup code for cuTENSOR-backed library nodes."""

    cmake_minimum_version = None
    cmake_packages = ["CUDA"]
    cmake_variables = {}
    cmake_includes = []
    # Resolved by cutensor.cmake, which says why
    cmake_libraries = ["${DACE_CUTENSOR_LIBRARY}"]
    cmake_compile_flags = []
    cmake_link_flags = []
    cmake_files = ["cutensor"]

    headers = {"frame": ["dace/dace_cutensor.h"], "cuda": ["dace/dace_cutensor.h"]}
    state_fields = ["dace::linalg::CuTensorHandle cutensor_handle;"]
    init_code = ""
    finalize_code = ""
    dependencies = []

    # cuTENSOR v2 type mapping: dtype -> (tensor data type, compute descriptor,
    # C scalar type for alpha/beta). The scalar type follows the compute
    # descriptor (real even when the tensors are complex). Only float/complex
    # are listed: integer descriptors are accepted by the API but crash at
    # execution, and reinterpreting ints as floats corrupts negatives (their
    # bit patterns are NaN, which the GPU canonicalizes on multiply). Callers
    # fall back to the pure expansion for unsupported dtypes.
    TYPE_MAP = {
        dace.float16: ("CUTENSOR_R_16F", "CUTENSOR_COMPUTE_DESC_16F", "__half"),
        dace.float32: ("CUTENSOR_R_32F", "CUTENSOR_COMPUTE_DESC_32F", "float"),
        dace.float64: ("CUTENSOR_R_64F", "CUTENSOR_COMPUTE_DESC_64F", "double"),
        dace.complex64: ("CUTENSOR_C_32F", "CUTENSOR_COMPUTE_DESC_32F", "float"),
        dace.complex128: ("CUTENSOR_C_64F", "CUTENSOR_COMPUTE_DESC_64F", "double"),
    }

    #: cuTENSOR contracts every type it permutes, so the contraction map is TYPE_MAP itself. In hipTensor
    #: the two maps differ; see its environment.
    CONTRACTION_TYPE_MAP = TYPE_MAP

    @staticmethod
    def is_installed():
        """Whether the cuTENSOR library is on this host; without it canonicalize's GPU library list leaves it out."""
        return ctypes.util.find_library("cutensor") is not None

    @staticmethod
    def handle_setup_code(node):
        return (
            dace.library.reject_gpu_location(node)
            + """\
cutensorHandle_t &__dace_cutensor_handle = __state->cutensor_handle.Get();
// cutensorSetStream(__dace_cutensor_handle, __dace_current_stream);\n"""
        )
