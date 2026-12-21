# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The CUDA unit includes cub (the heaviest header nvcc reads) only when its code names it."""

import os
import pathlib
import re
import subprocess
import tempfile

import numpy as np

import dace
from dace.libraries import standard as std

CUB_INCLUDE = re.compile(r'#include\s*[<"](?:dace/cuda/gpucub\.cuh|cub/cub\.cuh)[>"]')


def gpu_unit(sdfg: dace.SDFG) -> str:
    unit = [code for code in sdfg.generate_code() if code.title == "CUDA"]
    assert len(unit) == 1, "the SDFG did not lower to one GPU file"
    return unit[0].clean_code


# Toolkit headers dace.h reaches under __CUDACC__, stubbed empty so the host preprocessor can follow the include chain.
TOOLKIT_STUBS = (
    "thrust/iterator/counting_iterator.h",
    "thrust/iterator/transform_iterator.h",
    "thrust/complex.h",
    "cuda/std/type_traits",
    "cuda/std/chrono",
    "cuda/atomic",
    "cuda_runtime.h",
    "cuda_fp16.h",
    "cuda_bf16.h",
    "cuda_fp8.h",
    "cooperative_groups.h",
)


def test_dace_h_does_not_pull_in_cub():
    include = pathlib.Path(dace.__file__).parent / "runtime" / "include"
    with tempfile.TemporaryDirectory() as tmp:
        for stub in TOOLKIT_STUBS:
            (pathlib.Path(tmp) / stub).parent.mkdir(parents=True, exist_ok=True)
            (pathlib.Path(tmp) / stub).touch()
        unit = pathlib.Path(tmp) / "unit.cu"
        unit.write_text("#include <dace/dace.h>\n")
        run = subprocess.run(
            ["g++", "-E", "-H", "-x", "c++", "-D__CUDACC__", f"-I{tmp}", f"-I{include}", str(unit)],
            capture_output=True,
            text=True,
            check=True,
            # Only the stubs stand in for the toolkit: an installed CUDA on the search path would hide a missing stub
            env={key: value for key, value in os.environ.items() if key not in ("CPATH", "CPLUS_INCLUDE_PATH")},
        )
    assert "gpucub.cuh" not in run.stderr


def test_kernel_without_cub_has_no_cub_include():

    @dace.program
    def addone(a: dace.float64[64], b: dace.float64[64]):
        for i in dace.map[0:64]:
            b[i] = a[i] + 1

    sdfg = addone.to_sdfg()
    sdfg.apply_gpu_transformations()
    code = gpu_unit(sdfg)
    assert "cub::" not in code
    assert not CUB_INCLUDE.search(code)


def test_cub_reduction_has_cub_include():

    @dace.program
    def total(a: dace.float64[1000], b: dace.float64[1]):
        b[:] = np.sum(a, axis=0)

    sdfg = total.to_sdfg()
    sdfg.apply_gpu_transformations()
    next(n for n in sdfg.all_nodes_recursive() if isinstance(n[0], std.Reduce))[0].implementation = "CUDA (device)"
    code = gpu_unit(sdfg)
    assert "cub::DeviceReduce" in code
    assert CUB_INCLUDE.search(code)


if __name__ == "__main__":
    test_dace_h_does_not_pull_in_cub()
    test_kernel_without_cub_has_no_cub_include()
    test_cub_reduction_has_cub_include()
