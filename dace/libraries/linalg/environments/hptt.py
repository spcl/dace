# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
import ctypes.util
import os

from dace import config, library


@library.environment
class HPTT:
    cmake_minimum_version = None
    cmake_packages = []
    cmake_variables = {}
    cmake_compile_flags = []
    cmake_link_flags = []
    cmake_files = []

    # The plan cache the C++ calls go through; it includes hptt.h
    headers = ["../include/dace_hptt.h"]
    state_fields = []
    init_code = ""
    finalize_code = ""
    dependencies = []

    @staticmethod
    def is_installed() -> bool:
        """Whether HPTT is on this host: ``HPTT_ROOT`` names an install, or ``libhptt`` is on the loader path."""
        return "HPTT_ROOT" in os.environ or ctypes.util.find_library("hptt") is not None

    @staticmethod
    def cmake_includes():
        if "HPTT_ROOT" in os.environ:
            return [os.path.join(os.environ["HPTT_ROOT"], "include")]
        else:
            return []

    @staticmethod
    def cmake_libraries():
        if "HPTT_ROOT" in os.environ:
            prefix = config.Config.get("compiler", "library_prefix")
            suffix = config.Config.get("compiler", "library_extension")
            libfile = os.path.join(os.environ["HPTT_ROOT"], "lib", prefix + "hptt." + suffix)
            if os.path.isfile(libfile):
                return [libfile]

        return ["hptt"]
