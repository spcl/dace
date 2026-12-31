# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The header-only CPU sorts: ``dace/sort.hpp`` for any key, ``dace/integer_sort.hpp`` for integer keys. Only the latter
includes the third-party ``ska_sort`` (``dace/external/ska_sort``), so a program that sorts no integers never sees it."""

import dace.library


@dace.library.environment
class DaceSort:
    """``dace::sort``: standard C++ and OpenMP, no library to link."""

    cmake_minimum_version = None
    cmake_packages: list[str] = []
    cmake_variables: dict[str, str] = {}
    cmake_includes: list[str] = []
    cmake_libraries: list[str] = []
    cmake_compile_flags: list[str] = []
    cmake_link_flags: list[str] = []
    cmake_files: list[str] = []

    headers = {"frame": ["dace/sort.hpp"]}
    state_fields: list[str] = []
    init_code = ""
    finalize_code = ""
    dependencies: list[str] = []


@dace.library.environment
class DaceIntegerSort:
    """``dace::integer_sort``: ``ska_sort`` per thread's block, merged."""

    cmake_minimum_version = None
    cmake_packages: list[str] = []
    cmake_variables: dict[str, str] = {}
    cmake_includes: list[str] = []
    cmake_libraries: list[str] = []
    cmake_compile_flags: list[str] = []
    cmake_link_flags: list[str] = []
    cmake_files: list[str] = []

    headers = {"frame": ["dace/integer_sort.hpp"]}
    state_fields: list[str] = []
    init_code = ""
    finalize_code = ""
    dependencies: list[str] = []
