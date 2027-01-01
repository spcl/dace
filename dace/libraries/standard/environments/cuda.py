# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
import dace.library
from dace.codegen import common


def cmake_packages_for_backend() -> list[str]:
    """Returns no package for HIP, because ``FindCUDA`` fails without a CUDA toolkit."""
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


class TaskletProperty:
    """Base of the environments that only mark a property of a tasklet."""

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
class CooperativeLaunch(TaskletProperty):
    """Marks a tasklet that makes the blocks of a grid wait for each other. Its kernel is launched cooperatively."""


@dace.library.environment
class BlockBarrier(TaskletProperty):
    """Marks a tasklet with a block barrier and shared memory of its own."""


@dace.library.environment
class BlockCollective(TaskletProperty):
    """Marks a tasklet that waits for all threads of a block, then gives all of them the same complete outputs."""


@dace.library.environment
class BlockShare(TaskletProperty):
    """Marks a tasklet where each thread of a block does a part. It is complete when all did. It does not wait."""


@dace.library.environment
class QueueTask(TaskletProperty):
    """Marks a tasklet that counts or ends open tasks of a queue while other threads push and pop."""


@dace.library.environment
class QueueReset(TaskletProperty):
    """Marks a tasklet that empties its output queue. Any thread may have pushed to the queue before."""
