# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Compile and run the standalone warp-copy template test when a C++ compiler is present."""

import pathlib
import shutil
import subprocess

import pytest

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = HERE / "warp_copy_test.cpp"
INCLUDE = ROOT / "dace" / "runtime" / "include"


@pytest.mark.parametrize("compiler", ["g++", "clang++"])
def test_warp_copy_templates(tmp_path, compiler: str):
    executable = shutil.which(compiler)
    if executable is None:
        pytest.skip(f"{compiler} is not available")
    binary = tmp_path / "warp_copy"
    build = subprocess.run(
        [executable, "-std=c++20", "-O2", f"-I{INCLUDE}", str(SOURCE), "-o", str(binary)],
        capture_output=True,
        text=True,
    )
    assert build.returncode == 0, build.stderr
    run = subprocess.run([str(binary)], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "WARP-COPY OK" in run.stdout
