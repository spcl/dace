# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests of additional code objects, as source code and in binary form, in the compilation of an SDFG."""

import os
import subprocess

import numpy as np
import pytest

import dace
from dace.codegen.codeobject import CodeObject
from dace.codegen.compiler import generate_program_folder, identical_file_exists
from dace.codegen.targets.cpu import CPUCodeGen
from dace.config import Config, set_temporary

SOURCE = 'extern "C" double add_offset(double value) { return value + 5; }'


def _sdfg(name: str) -> dace.SDFG:
    """Creates an SDFG that calls a function from another code object."""
    sdfg = dace.SDFG(name)
    sdfg.append_global_code('extern "C" double add_offset(double);')
    sdfg.add_array("a", [1], dace.float64)
    state = sdfg.add_state()
    tasklet = state.add_tasklet("call", {"value"}, {"out"}, "out = add_offset(value);", language=dace.Language.CPP)
    state.add_edge(state.add_read("a"), None, tasklet, "value", dace.Memlet("a[0]"))
    state.add_edge(tasklet, "out", state.add_write("a"), None, dace.Memlet("a[0]"))
    return sdfg


@pytest.mark.parametrize("binary", (False, True), ids=("source", "object"))
def test_compile_with_additional_code_object(binary, tmp_path):
    if binary:
        source_file = tmp_path / "offset.cpp"
        source_file.write_text(SOURCE)
        object_file = tmp_path / "offset.o"
        compiler = Config.get("compiler", "cpu", "executable") or "c++"
        subprocess.run([compiler, "-c", "-fPIC", str(source_file), "-o", str(object_file)], check=True)
        code, language = object_file.read_bytes(), "o"
    else:
        code, language = SOURCE, "cpp"

    code_object = CodeObject(f"offset_{language}", code, language, CPUCodeGen, "Offset")
    csdfg = _sdfg(f"additional_code_object_{language}").compile(additional_code_obj=[code_object])
    a = np.ones([1])
    csdfg(a=a)
    assert a[0] == 6


def test_binary_code_objects_are_written_unchanged(tmp_path):
    contents = b"\x00\xff\r\n////__DACE:0\n\x80"
    code_object = CodeObject("binary", contents, "o", CPUCodeGen, "Binary")
    with set_temporary("compiler", "format_code", value=True):
        generate_program_folder(None, [code_object], str(tmp_path))
    path = os.path.join(tmp_path, "src", "cpu", "binary.o")
    with open(path, "rb") as file:
        assert file.read() == contents
    assert identical_file_exists(path, contents)
    assert not identical_file_exists(path, contents + b"\x00")
    assert not identical_file_exists(path, contents[:-1])


if __name__ == "__main__":
    pytest.main([os.path.abspath(__file__)])
