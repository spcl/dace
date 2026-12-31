# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""cuTENSOR links so the program loads where libcutensor.so.2 is off the loader path (Debian's libcutensor2)."""

import os
import shutil
import subprocess
import sys
import tempfile

import pytest

from dace.libraries.linalg.environments import cutensor

STUB = "int dace_cutensor_stub(void) { return 42; }\n"
PROBE = "int dace_cutensor_stub(void);\nint probe(void) { return dace_cutensor_stub(); }\n"


def debian_layout(root: str) -> str:
    """A stub libcutensor laid out as Debian's libcutensor2 ships it; returns the linker search directory."""
    libdir = os.path.join(root, "lib")
    real = os.path.join(libdir, "libcutensor", "13")
    os.makedirs(real)
    with open(os.path.join(root, "stub.c"), "w") as stub:
        stub.write(STUB)
    subprocess.run(
        ["cc", "-shared", "-fPIC", "-Wl,-soname,libcutensor.so.2", "-o", os.path.join(real, "libcutensor.so.2.7.0")]
        + [os.path.join(root, "stub.c")],
        check=True,
    )
    os.symlink("libcutensor.so.2.7.0", os.path.join(real, "libcutensor.so.2"))
    os.symlink("libcutensor.so.2", os.path.join(real, "libcutensor.so"))
    os.symlink(os.path.join(real, "libcutensor.so"), os.path.join(libdir, "libcutensor.so"))
    return libdir


@pytest.mark.skipif(shutil.which("cmake") is None or shutil.which("cc") is None, reason="needs cmake and cc")
def test_cutensor_program_loads_with_library_off_loader_path():
    env_dir = os.path.dirname(cutensor.__file__)
    includes = "".join(f"include({os.path.join(env_dir, name)}.cmake)\n" for name in cutensor.cuTensor.cmake_files)
    libraries = " ".join(cutensor.cuTensor.cmake_libraries)
    with tempfile.TemporaryDirectory() as root:
        libdir = debian_layout(root)
        source = os.path.join(root, "probe")
        os.makedirs(source)
        with open(os.path.join(source, "probe.c"), "w") as probe:
            probe.write(PROBE)
        with open(os.path.join(source, "CMakeLists.txt"), "w") as cmakelists:
            cmakelists.write(
                "cmake_minimum_required(VERSION 3.18)\nproject(probe C)\n"
                + includes
                + f"add_library(probe SHARED probe.c)\ntarget_link_libraries(probe {libraries})\n"
            )
        build = os.path.join(root, "build")
        env = {**os.environ, "CMAKE_LIBRARY_PATH": libdir}
        subprocess.run(["cmake", "-S", source, "-B", build], check=True, env=env, capture_output=True)
        subprocess.run(["cmake", "--build", build], check=True, env=env, capture_output=True)
        # A fresh process without LD_LIBRARY_PATH, which outranks the RUNPATH and may name a real cuTENSOR
        loader_env = {key: value for key, value in env.items() if key != "LD_LIBRARY_PATH"}
        load = f"import ctypes; print(ctypes.CDLL({os.path.join(build, 'libprobe.so')!r}).probe())"
        result = subprocess.run([sys.executable, "-I", "-c", load], env=loader_env, capture_output=True, text=True)
        assert result.stdout.strip() == "42", result.stderr


if __name__ == "__main__":
    test_cutensor_program_loads_with_library_off_loader_path()
