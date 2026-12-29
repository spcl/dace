# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The CUB workspace protocol in the ``CUDA (device)`` reduction expansion.

CUB reads a null ``d_temp_storage`` as "only report the size and do nothing". An unchecked size
query, a failed allocation, or a zero-byte one (``cudaMalloc(&p, 0)`` hands back a null pointer WITH
``cudaSuccess``) each leave the pointer null, so the reduction performs no work and leaves the output
as it found it -- on fresh device memory, a clean array of zeros with no error raised anywhere.

These assert on emitted code, so they need a CUDA toolchain for neither compilation nor a run.
"""

import contextlib
import os
import re

import numpy as np
import pytest

import dace
import dace.libraries.standard as std
from dace.codegen import common
from dace.codegen.compiler import _get_or_eval
from dace.libraries.standard.environments.cuda import CUDA

# (shape, reduced axes, output shape) for the two CUB entry points the expansion can reach:
# a trailing-axes reduction lowers to DeviceSegmentedReduce, an all-axes one to DeviceReduce.
CUB_CASES = [([111, 111, 111], (1, 2), [111]), ([1000], (0), [1])]


def generated_code_for(in_shape, axes, out_shape) -> str:
    """Every generated file for a ``CUDA (device)`` reduction over ``axes``, joined.

    The expansion splits across two: the workspace and the CUB calls land in the ``.cu``, the call
    to the reduce helper in the host ``.cpp``.
    """
    reduced = axes

    @dace.program
    def multidimred(a, b):
        b[:] = np.sum(a, axis=reduced)

    a = np.zeros(in_shape, np.float64)
    b = np.zeros(out_shape, np.float64)
    sdfg = multidimred.to_sdfg(a, b)
    sdfg.apply_gpu_transformations()
    rednode = next(n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, std.Reduce))
    rednode.implementation = "CUDA (device)"

    generated = sdfg.generate_code()
    assert any(code.title == "CUDA" for code in generated), "the reduction did not lower to a GPU file"
    return "\n".join(code.clean_code for code in generated)


@pytest.mark.parametrize("in_shape,axes,out_shape", CUB_CASES)
def test_the_cub_workspace_size_query_is_checked(in_shape, axes, out_shape):
    """A failed query leaves the size at zero, which is the zero-byte allocation below."""
    code = generated_code_for(in_shape, axes, out_shape)
    query = re.search(r"^.*cub::Device\w*Reduce::\w+\(nullptr,.*$", code, re.MULTILINE)
    assert query, "no CUB size query was emitted"
    assert "DACE_GPU_CHECK" in query.group(0), f"the CUB size query is unchecked: {query.group(0).strip()}"


@pytest.mark.parametrize("in_shape,axes,out_shape", CUB_CASES)
def test_the_cub_workspace_is_never_allocated_zero_bytes_and_is_checked(in_shape, axes, out_shape):
    """``cudaMalloc(&p, 0)`` returns a null pointer and ``cudaSuccess``, and CUB then does nothing."""
    code = generated_code_for(in_shape, axes, out_shape)
    alloc = re.search(r"^.*cudaMalloc\(&__cub_storage_\w+,(?:.|\n)*?\);", code, re.MULTILINE)
    assert alloc, "no CUB workspace allocation was emitted"
    text = alloc.group(0)
    assert "DACE_GPU_CHECK" in text, f"the CUB workspace allocation is unchecked: {text.strip()}"
    assert "? " in text and ": 1" in text, (
        f"the CUB workspace allocation can request zero bytes, which yields a null "
        f"pointer that CUB reads as a size query: {text.strip()}"
    )


@pytest.mark.parametrize("in_shape,axes,out_shape", CUB_CASES)
def test_the_reduction_itself_reports_its_status(in_shape, axes, out_shape):
    """The work call is the only site holding CUB's status for the reduction that produces the output."""
    code = generated_code_for(in_shape, axes, out_shape)
    assert re.search(r"cudaError_t __dace_reduce_\w+\(", code), (
        "the reduce helper returns void, so CUB's status is discarded at the only site that has it"
    )
    call = re.search(r"^.*__dace_reduce_\w+\(_in, _out,.*$", code, re.MULTILINE)
    assert call, "no call to the reduce helper was emitted"
    assert "DACE_GPU_CHECK" in call.group(0), f"the reduction call is unchecked: {call.group(0).strip()}"


def cudacommon_source() -> str:
    """The runtime header holding the check macros and the GPU context they record into."""
    path = os.path.join(os.path.dirname(dace.__file__), "runtime", "include", "dace", "cuda", "cudacommon.cuh")
    with open(path) as fp:
        return fp.read()


def test_the_check_macro_evaluates_its_argument_once():
    """``DACE_GPU_CHECK`` wraps calls with side effects -- an allocation, and a whole reduction.

    Naming the argument again to format the message would perform the failing call a second time.
    """
    macro = re.search(r"#define DACE_GPU_CHECK\(err\)(?:.|\n)*?while \(0\)", cudacommon_source())
    assert macro, "DACE_GPU_CHECK is no longer defined where this test looks for it"
    body = macro.group(0).split("gpuError_t errr = (err);", 1)[1]
    assert "(err)" not in body, (
        "DACE_GPU_CHECK evaluates its argument a second time in the error path; wrapping a "
        "call with side effects then performs it twice"
    )


def test_the_recorded_error_is_the_first_one():
    """Only the first error names the call that actually broke; the rest describe consequences.

    A failed size query is the case this file is about: it leaves the workspace unsized, and the
    reduction that then reads it reports an error of its own, about the workspace rather than the
    query. That later one is what a caller is handed if recording overwrites.
    """
    source = cudacommon_source()
    recorder = re.search(r"^([ \t]*)void record_error\(gpuError_t err\)(?:.|\n)*?\n\1\}", source, re.MULTILINE)
    assert recorder, "the GPU context no longer records errors through record_error"
    assert "lasterror == (gpuError_t)0" in recorder.group(0), (
        "record_error records unconditionally, so a later error about a consequence replaces the first one"
    )
    written = re.findall(r"^.*\blasterror = .*$", source, re.MULTILINE)
    assert len(written) == 1, (
        f"an error is recorded without going through record_error, which overwrites whatever "
        f"was recorded before it: {[line.strip() for line in written]}"
    )


@contextlib.contextmanager
def gpu_backend(name: str):
    """Selects the GPU backend, which ``get_gpu_backend`` caches."""
    common.get_gpu_backend.cache_clear()
    try:
        with dace.config.set_temporary("compiler", "cuda", "backend", value=name):
            yield
    finally:
        common.get_gpu_backend.cache_clear()


# Reproducer (never remove): the CUB reduction spelled CUDA names under HIP and did not compile (#2259)
@pytest.mark.parametrize("in_shape,axes,out_shape", CUB_CASES)
def test_the_reduction_uses_hipcub_on_the_hip_backend(in_shape, axes, out_shape):
    with gpu_backend("hip"):
        code = generated_code_for(in_shape, axes, out_shape)
    assert re.search(r"\bhipcub::Device\w*Reduce::", code), "no hipCUB call was emitted"
    cuda_names = re.findall(r"(?<![\w:])cub::\w+|\bcuda(?:Malloc|Free|Error_t|Stream_t)\b", code)
    assert not cuda_names, f"CUDA names in HIP code: {sorted(set(cuda_names))}"


# Reproducer (never remove): HIP builds asked CMake for the CUDA package (#2259)
def test_the_cub_environment_needs_the_cuda_package_only_on_the_cuda_backend():
    packages = {}
    for backend in ("cuda", "hip"):
        with gpu_backend(backend):
            packages[backend] = _get_or_eval(CUDA.cmake_packages)
    assert packages == {"cuda": ["CUDA"], "hip": []}


if __name__ == "__main__":
    for shape, ax, out in CUB_CASES:
        test_the_cub_workspace_size_query_is_checked(shape, ax, out)
        test_the_cub_workspace_is_never_allocated_zero_bytes_and_is_checked(shape, ax, out)
        test_the_reduction_itself_reports_its_status(shape, ax, out)
        test_the_reduction_uses_hipcub_on_the_hip_backend(shape, ax, out)
    test_the_cub_environment_needs_the_cuda_package_only_on_the_cuda_backend()
    test_the_check_macro_evaluates_its_argument_once()
    test_the_recorded_error_is_the_first_one()
