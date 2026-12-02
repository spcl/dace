# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A kernel whose map range is read from data: the launcher defines the range connector before it reads it."""

import pathlib
import re
import tempfile

import pytest

import dace
from tests.codegen.cpf.conftest import render_gpu
from tests.codegen.cpf.test_emission_cuda import nvcc_library

N = dace.symbol("N")


@dace.program
def data_range_kernel(out: dace.float64[8, N], n: dace.int64[2]):
    for i, j in dace.map[0 : n[0], 0:N]:
        out[i, j] = i + j


def test_a_launcher_defines_the_dynamic_range_connector_before_its_empty_grid_guard():
    code = render_gpu(data_range_kernel, "cpf_cuda_data_range", language="cuda").device_code
    launcher = code[code.index("void __cpf_runkernel_") :]
    definition = re.search(r"int64_t (__map_\w+) = n\[0\];", launcher)
    assert definition is not None
    name = definition.group(1)
    assert launcher.index(name) == definition.start() + len("int64_t ")
    assert f"({name}, 64)) <= 0" in launcher[definition.end() :]


@pytest.mark.gpu
def test_a_data_range_kernel_builds_with_nvcc():
    name = "cpf_cuda_data_range_build"
    rendering = render_gpu(data_range_kernel, name, language="cuda")
    with tempfile.TemporaryDirectory() as directory:
        assert nvcc_library(rendering, pathlib.Path(directory), name).exists()


if __name__ == "__main__":
    test_a_launcher_defines_the_dynamic_range_connector_before_its_empty_grid_guard()
    test_a_data_range_kernel_builds_with_nvcc()
