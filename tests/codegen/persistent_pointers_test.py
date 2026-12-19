# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests loading the pointers to persistent data into local constants of the program function."""

import re

import numpy as np

import dace
from dace import dtypes
from dace.sdfg.state import LoopRegion

N = dace.symbol("N")


def _loops_sdfg(name: str, lifetime: dtypes.AllocationLifetime = dtypes.AllocationLifetime.Persistent) -> dace.SDFG:
    """Two loops writing and reading a transient, then a state that copies it to the output."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    sdfg.add_transient("tmp", [N], dace.float64, lifetime=lifetime)
    loops = []
    for i, (src, dst, expr) in enumerate([("A", "tmp", "a + 1"), ("tmp", "tmp", "a * 3")]):
        loop = LoopRegion(f"loop_{i}", "i < N", "i", "i = 0", "i = i + 1")
        sdfg.add_node(loop, is_start_block=(i == 0))
        body = loop.add_state(f"body_{i}", is_start_block=True)
        t = body.add_tasklet(f"compute_{i}", {"a"}, {"b"}, f"b = {expr}")
        body.add_edge(body.add_read(src), None, t, "a", dace.Memlet(f"{src}[i]"))
        body.add_edge(t, "b", body.add_write(dst), None, dace.Memlet(f"{dst}[i]"))
        if loops:
            sdfg.add_edge(loops[-1], loop, dace.InterstateEdge())
        loops.append(loop)
    final = sdfg.add_state_after(loops[-1], "copy_out")
    final.add_nedge(final.add_read("tmp"), final.add_write("B"), dace.Memlet("tmp[0:N]"))
    return sdfg


def _program_function(code: str, name: str) -> str:
    """The body of the program function of the SDFG called ``name`` in the frame code."""
    start = code.index(f"void __program_{name}_internal(")
    return code[start : code.index("\n}\n", start)]


def _sources(sdfg: dace.SDFG) -> list[str]:
    return [o.clean_code for o in sdfg.generate_code() if o.language == "cpp" and o.linkable]


def _run(sdfg: dace.SDFG) -> None:
    A = np.random.rand(16)
    B = np.zeros(16)
    sdfg(A=A, B=B, N=16)
    assert np.allclose(B, (A + 1) * 3)


def test_persistent_pointer_loaded_once() -> None:
    sdfg = _loops_sdfg("persistent_pointer_loaded_once")
    with dace.config.set_temporary("compiler", "cpu", "hoist_persistent_pointers", value=True):
        body = _program_function(_sources(sdfg)[0], sdfg.name)
        assert re.search(r"double\s*\* const __p__\d+_tmp = __state->__\d+_tmp;", body)
        # Every access goes through the local constant
        assert len(re.findall(r"__state->__\d+_tmp", body)) == 1
        assert re.search(r"__p__\d+_tmp\[", body)
        _run(sdfg)


def test_persistent_pointer_disabled() -> None:
    sdfg = _loops_sdfg("persistent_pointer_disabled")
    with dace.config.set_temporary("compiler", "cpu", "hoist_persistent_pointers", value=False):
        body = _program_function(_sources(sdfg)[0], sdfg.name)
        assert "__p__" not in body
        assert re.search(r"__state->__\d+_tmp\[", body)
        _run(sdfg)


def test_non_persistent_data_unchanged() -> None:
    """Only persistent data lives in the state struct; other transients keep their names."""
    sdfg = _loops_sdfg("persistent_pointer_sdfg_lifetime", dtypes.AllocationLifetime.SDFG)
    with dace.config.set_temporary("compiler", "cpu", "hoist_persistent_pointers", value=True):
        body = _program_function(_sources(sdfg)[0], sdfg.name)
        assert "__p__" not in body
        _run(sdfg)


def test_nested_sdfg_and_view() -> None:
    """Nested SDFGs receive the local constant, and views of persistent data point to the data it holds."""
    sdfg = dace.SDFG("persistent_pointer_nested_view")
    sdfg.add_array("A", [16], dace.float64)
    sdfg.add_array("B", [16], dace.float64)
    sdfg.add_transient("tmp", [16], dace.float64, lifetime=dtypes.AllocationLifetime.Persistent)
    sdfg.add_view("reshaped", [4, 4], dace.float64)

    inner = dace.SDFG("inner")
    inner.add_array("X", [16], dace.float64)
    inner.add_array("Y", [16], dace.float64)
    inner.add_state().add_mapped_tasklet(
        "add_one",
        {"i": "0:16"},
        {"x": dace.Memlet("X[i]")},
        "y = x + 1",
        {"y": dace.Memlet("Y[i]")},
        external_edges=True,
    )
    first = sdfg.add_state("first", is_start_block=True)
    nested = first.add_nested_sdfg(inner, {"X"}, {"Y"})
    nested.no_inline = True
    first.add_edge(first.add_read("A"), None, nested, "X", dace.Memlet("A[0:16]"))
    first.add_edge(nested, "Y", first.add_write("tmp"), None, dace.Memlet("tmp[0:16]"))

    second = sdfg.add_state_after(first, "second")
    view = second.add_access("reshaped")
    second.add_edge(second.add_read("tmp"), None, view, "views", dace.Memlet("tmp[0:16]"))
    second.add_mapped_tasklet(
        "triple",
        {"i": "0:4", "j": "0:4"},
        {"a": dace.Memlet("reshaped[i, j]")},
        "b = a * 3",
        {"b": dace.Memlet("B[4 * i + j]")},
        input_nodes={"reshaped": view},
        external_edges=True,
    )
    sdfg.validate()
    with dace.config.set_temporary("compiler", "cpu", "hoist_persistent_pointers", value=True):
        body = _program_function(_sources(sdfg)[0], sdfg.name)
        assert len(re.findall(r"__state->__\d+_tmp", body)) == 1
        assert len(re.findall(r"__p__\d+_tmp", body)) >= 3  # Declaration, nested SDFG argument, view
        # The view must not allocate the data again
        assert not re.search(r"__p__\d+_tmp = new", body)
        A = np.random.rand(16)
        B = np.zeros(16)
        sdfg(A=A, B=B)
        assert np.allclose(B, (A + 1) * 3)


def test_external_pointer_loaded_per_call() -> None:
    """External memory may change between calls: the pointer is loaded on every call, not cached."""

    @dace.program
    def external_workspace(a: dace.float64[20]):
        workspace = dace.ndarray([20], dace.float64, lifetime=dace.AllocationLifetime.External)
        workspace[:] = a
        workspace += 1
        a[:] = workspace

    sdfg = external_workspace.to_sdfg()
    with dace.config.set_temporary("compiler", "cpu", "hoist_persistent_pointers", value=True):
        assert re.search(
            r"const __p__\d+_workspace = __state->__\d+_workspace;", _program_function(_sources(sdfg)[0], sdfg.name)
        )
        csdfg = sdfg.compile()
    a = np.random.rand(20)
    csdfg.initialize(a)
    for _ in range(2):
        workspace = np.zeros(20)
        csdfg.set_workspace(dace.StorageType.CPU_Heap, workspace)
        ref = a + 1
        csdfg(a)
        assert np.allclose(a, ref)
        assert np.allclose(workspace, ref)


if __name__ == "__main__":
    test_persistent_pointer_loaded_once()
    test_persistent_pointer_disabled()
    test_non_persistent_data_unchanged()
    test_nested_sdfg_and_view()
    test_external_pointer_loaded_per_call()
