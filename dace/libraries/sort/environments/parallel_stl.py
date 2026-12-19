# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""DaCe library environment for the C++17 parallel algorithms (``std::execution::par_unseq``).

libstdc++ runs them on TBB when the TBB headers are visible, and then the program must link it; without
them it falls back to a serial backend that needs no library. ``parallel_stl.cmake`` decides at build time.
"""

import dace.library


@dace.library.environment
class ParallelSTL:
    """Links ``tbb`` when the compiler sees its headers, for libstdc++'s parallel algorithm backend."""

    cmake_minimum_version = None
    cmake_packages: list[str] = []
    cmake_variables: dict[str, str] = {}
    cmake_includes: list[str] = []
    cmake_libraries: list[str] = []
    cmake_compile_flags: list[str] = []
    cmake_link_flags: list[str] = []
    cmake_files = ["parallel_stl"]

    headers = {"frame": ["algorithm", "execution"]}
    state_fields: list[str] = []
    init_code = ""
    finalize_code = ""
    dependencies: list[str] = []
