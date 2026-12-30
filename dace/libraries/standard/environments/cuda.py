# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
import dace.library
from dace.codegen import common


def cmake_packages_for_backend() -> list[str]:
    """HIP builds find their toolchain in the runtime CMake file; ``FindCUDA`` would fail without a CUDA toolkit."""
    return [] if common.get_gpu_backend() == "hip" else ["CUDA"]


@dace.library.environment
class CUDA:
    cmake_minimum_version = None
    cmake_packages = cmake_packages_for_backend
    cmake_variables = {}
    cmake_includes = []
    cmake_libraries = []
    cmake_compile_flags = []
    cmake_link_flags = []
    cmake_files = []

    headers = []
    state_fields = []
    init_code = ""
    finalize_code = ""
    dependencies = []


@dace.library.environment
class CooperativeLaunch:
    """Of a tasklet that makes the blocks of a grid wait for each other: the device must run all of them at once, so
    the kernel around it is launched cooperatively."""

    cmake_minimum_version = None
    cmake_packages = []
    cmake_variables = {}
    cmake_includes = []
    cmake_libraries = []
    cmake_compile_flags = []
    cmake_link_flags = []
    cmake_files = []

    headers = []
    state_fields = []
    init_code = ""
    finalize_code = ""
    dependencies = [CUDA]


@dace.library.environment
class BlockBarrier:
    """Of a tasklet that contains a barrier of the thread block, and shared memory of its own around it."""

    cmake_minimum_version = None
    cmake_packages = []
    cmake_variables = {}
    cmake_includes = []
    cmake_libraries = []
    cmake_compile_flags = []
    cmake_link_flags = []
    cmake_files = []

    headers = []
    state_fields = []
    init_code = ""
    finalize_code = ""
    dependencies = [CUDA]


@dace.library.environment
class BlockCollective:
    """Of a tasklet that the threads of a block run together: it waits for all of them before it starts, and gives all of
    them the same outputs, complete when it ends."""

    cmake_minimum_version = None
    cmake_packages = []
    cmake_variables = {}
    cmake_includes = []
    cmake_libraries = []
    cmake_compile_flags = []
    cmake_link_flags = []
    cmake_files = []

    headers = []
    state_fields = []
    init_code = ""
    finalize_code = ""
    dependencies = [CUDA]


@dace.library.environment
class QueueReset:
    """Of a tasklet that empties the queue it writes to, which any thread may have pushed to before."""

    cmake_minimum_version = None
    cmake_packages = []
    cmake_variables = {}
    cmake_includes = []
    cmake_libraries = []
    cmake_compile_flags = []
    cmake_link_flags = []
    cmake_files = []

    headers = []
    state_fields = []
    init_code = ""
    finalize_code = ""
    dependencies = [CUDA]
