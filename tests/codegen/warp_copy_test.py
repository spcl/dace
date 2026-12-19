# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Compile and run the standalone warp-copy template test with the host C++ compiler."""

import pathlib
import subprocess
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
SOURCE = HERE / "warp_copy_test.cpp"
INCLUDE = HERE.parents[1] / "dace" / "runtime" / "include"


def test_warp_copy_templates():
    with tempfile.TemporaryDirectory() as folder:
        binary = pathlib.Path(folder) / "warp_copy"
        build = subprocess.run(
            ["g++", "-std=c++20", "-O2", f"-I{INCLUDE}", str(SOURCE), "-o", str(binary)], capture_output=True, text=True
        )
        assert build.returncode == 0, build.stderr
        run = subprocess.run([str(binary)], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "WARP-COPY OK" in run.stdout


if __name__ == "__main__":
    test_warp_copy_templates()
