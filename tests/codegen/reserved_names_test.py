# Copyright 2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Names that are keywords of C++ in a program."""

import keyword

import numpy as np
import pytest

import dace
from dace import dtypes
from dace.sdfg.validation import InvalidSDFGError
from dace.transformation.passes.rename_reserved_names import RenameReservedNames

N = 20
#: The C++ keywords that a Python program can use as a name.
KEYWORDS = sorted(name for name in dtypes.CXX_RESERVED_NAMES if not keyword.iskeyword(name))


@dace.program
def local_array(a: dace.float64[N], out: dace.float64[N]):
    new = np.zeros(N)
    new[:] = a * 2
    for i in range(N):
        out[i] = new[i] + new[N - 1 - i]


@dace.program
def local_scalar(a: dace.float64[N], out: dace.float64[N]):
    double = a[0] + a[1]
    if double > 0.5:
        out[:] = double


@dace.program
def loop_variable(a: dace.float64[N], out: dace.float64[N]):
    for short in range(1, N):
        out[short] = out[short - 1] + a[short]


@dace.program
def map_parameter(a: dace.float64[N], out: dace.float64[N]):
    for default in dace.map[0:N]:
        out[default] = a[N - 1 - default] * default


@dace.program
def explicit_tasklet(a: dace.float64[N], out: dace.float64[N]):
    for i in dace.map[0:N]:
        with dace.tasklet:
            this << a[i]
            delete >> out[i]
            auto = this * 3
            delete = auto + 1


@dace.program
def callee(template: dace.float64[N], result: dace.float64[N]):
    switch = template + 1
    result[:] = switch * template


@dace.program
def nested_call(a: dace.float64[N], out: dace.float64[N]):
    new = a + 1
    callee(new, out)


PROGRAMS = [local_array, local_scalar, loop_variable, map_parameter, explicit_tasklet, nested_call]


def expected(program) -> np.ndarray:
    a, out = np.arange(N) + 0.5, np.zeros(N)
    if program is explicit_tasklet:
        return a * 3 + 1
    if program is nested_call:
        return (a + 2) * (a + 1)
    program.f(a, out)
    return out


# Reproducer: a local array named ``new`` gave C++ that did not compile.
@pytest.mark.parametrize("simplify", [False, True])
@pytest.mark.parametrize("program", PROGRAMS, ids=lambda program: program.name)
def test_a_cpp_keyword_names_a_local(program, simplify: bool) -> None:
    sdfg = program.to_sdfg(simplify=simplify)
    out = np.zeros(N)
    sdfg(a=np.arange(N) + 0.5, out=out)
    np.testing.assert_allclose(out, expected(program))


def keyword_sdfg() -> dace.SDFG:
    """``out[i] = i`` through an array with the name of keyword ``i``."""
    sdfg = dace.SDFG("every_keyword")
    sdfg.add_array("out", [len(KEYWORDS)], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    write = state.add_write("out")
    for i, name in enumerate(KEYWORDS):
        sdfg.add_array(name, [N], dace.float64, transient=True)
        node = state.add_access(name)
        fill = state.add_tasklet(f"fill_{i}", {}, {"o"}, f"o = {i}")
        state.add_edge(fill, "o", node, None, dace.Memlet(f"{name}[3]"))
        read = state.add_tasklet(f"read_{i}", {"v"}, {"o"}, "o = v")
        state.add_edge(node, None, read, "v", dace.Memlet(f"{name}[3]"))
        state.add_edge(read, "o", write, None, dace.Memlet(f"out[{i}]"))
    return sdfg


def test_every_cpp_keyword_names_an_array() -> None:
    out = np.zeros(len(KEYWORDS))
    keyword_sdfg()(out=out)
    np.testing.assert_array_equal(out, np.arange(len(KEYWORDS)))


def test_an_argument_with_the_name_of_a_keyword_is_refused() -> None:
    @dace.program
    def argument(new: dace.float64[N]):
        new[:] = 1

    with pytest.raises(InvalidSDFGError, match="'new'.*keywords"):
        argument.to_sdfg().generate_code()


def test_a_new_name_avoids_the_names_in_use() -> None:
    """``new_1`` is a map parameter where the array ``new`` is read, so the array takes another name."""
    sdfg = dace.SDFG("reserved_name_capture")
    sdfg.add_array("new", [N], dace.float64, transient=True)
    sdfg.add_array("out", [N], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    node = state.add_access("new")
    write = dace.Memlet("new[new_1]")
    state.add_mapped_tasklet(
        "fill", {"new_1": f"0:{N}"}, {}, "o = new_1", {"o": write}, output_nodes={"new": node}, external_edges=True
    )
    read, store = {"v": dace.Memlet("new[short_1]")}, {"o": dace.Memlet("out[short_1]")}
    state.add_mapped_tasklet(
        "read", {"short_1": f"0:{N}"}, read, "short = v; o = short + short_1", store, input_nodes={"new": node},
        external_edges=True,
    )  # fmt: skip
    out = np.zeros(N)
    sdfg(out=out)
    np.testing.assert_array_equal(out, 2.0 * np.arange(N))


def test_an_sdfg_without_a_keyword_stays_as_it_is() -> None:
    @dace.program
    def plain(a: dace.float64[N], out: dace.float64[N]):
        news = a + 1
        for i in range(1, N):
            out[i] = out[i - 1] + news[i]

    sdfg = plain.to_sdfg()
    before = sdfg.hash_sdfg()
    assert RenameReservedNames().apply_pass(sdfg, {}) is None
    assert sdfg.hash_sdfg() == before


@pytest.mark.gpu
@pytest.mark.parametrize("program", PROGRAMS, ids=lambda program: program.name)
def test_a_cpp_keyword_names_a_local_on_the_gpu(program) -> None:
    sdfg = program.to_sdfg()
    sdfg.apply_gpu_transformations()
    out = np.zeros(N)
    sdfg(a=np.arange(N) + 0.5, out=out)
    np.testing.assert_allclose(out, expected(program))


if __name__ == "__main__":
    for program in PROGRAMS:
        test_a_cpp_keyword_names_a_local(program, True)
    test_every_cpp_keyword_names_an_array()
    test_an_argument_with_the_name_of_a_keyword_is_refused()
