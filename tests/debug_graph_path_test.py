# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Graphs saved for inspection go beside the build folder, not into every directory DaCe is run from."""

import os
import tempfile

import pytest

import dace
from dace.config import debug_graph_path
from dace.sdfg.validation import InvalidSDFGError


def test_an_invalid_graph_is_saved_beside_the_build_folder():
    with tempfile.TemporaryDirectory() as folder:
        with dace.config.set_temporary("default_build_folder", value=os.path.join(folder, "builds")):
            with pytest.raises(InvalidSDFGError):
                dace.SDFG("empty").validate()
        assert os.listdir(os.path.join(folder, "_dacegraphs")) == ["invalid.sdfgz"]


def test_the_default_is_the_working_directory():
    with dace.config.set_temporary("default_build_folder", value=".dacecache"):
        assert debug_graph_path("program.sdfgz") == os.path.join("_dacegraphs", "program.sdfgz")


if __name__ == "__main__":
    test_an_invalid_graph_is_saved_beside_the_build_folder()
    test_the_default_is_the_working_directory()
