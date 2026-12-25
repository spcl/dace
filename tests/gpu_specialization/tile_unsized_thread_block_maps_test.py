# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A thread-block map whose range names a symbol that gets its value inside the kernel.

The launch evaluates the block size, so the generated file did not compile: "identifier "hi" is undefined".
"""

import re

import numpy as np
import pytest

import dace
from dace.transformation.passes.gpu_specialization.tile_unsized_thread_block_maps import TileUnsizedThreadBlockMaps

GLOBAL = dace.StorageType.GPU_Global
ROWS, COLS = 5, 80
#: Where ``hi`` of the thread-block map ``k = lo:hi`` comes from, in kernel iteration ``i``
SOURCES = ("argument", "array", "connector", "parameter")
IMPLEMENTATIONS = ("legacy", "experimental")


def program(source: str) -> dace.SDFG:
    """``out[i, k] = a[i, k]`` for ``k`` in ``2:hi`` and ``total[i]`` the sum over them, and ``ones[i, k] = 1`` for all
    8 ``k`` from a map of a known size beside it. ``hi`` is ``n``, ``ends[i]`` (on an interstate edge or a range
    connector) or ``i + 3``."""
    body = dace.SDFG("body")
    for name in ("i", "n"):
        body.add_symbol(name, dace.int64)
    for name, shape, dtype in (
        ("a", [ROWS, COLS], dace.float64),
        ("out", [ROWS, COLS], dace.float64),
        ("ones", [ROWS, 8], dace.float64),
        ("total", [ROWS], dace.float64),
        ("ends", [ROWS], dace.int64),
    ):
        body.add_array(name, shape, dtype, storage=GLOBAL)
    first, state = body.add_state(is_start_block=True), body.add_state()
    values = {"argument": "n", "array": "ends[i]", "connector": "0", "parameter": "i + 3"}
    body.add_edge(first, state, dace.InterstateEdge(assignments={"lo": "2", "hi": values[source]}))
    _, entry, _ = state.add_mapped_tasklet(
        "copied",
        {"k": "lo:end" if source == "connector" else "lo:hi"},
        {"x": dace.Memlet("a[i, k]")},
        "y = x\nt = x",
        {"y": dace.Memlet("out[i, k]"), "t": dace.Memlet("total[i]", wcr="lambda p, q: p + q")},
        schedule=dace.ScheduleType.GPU_ThreadBlock,
        external_edges=True,
    )
    if source == "connector":
        entry.add_in_connector("end")
        state.add_edge(state.add_read("ends"), None, entry, "end", dace.Memlet("ends[i]"))
    state.add_mapped_tasklet(
        "sized",
        {"k": "0:8"},
        {},
        "y = 1",
        {"y": dace.Memlet("ones[i, k]")},
        schedule=dace.ScheduleType.GPU_ThreadBlock,
        external_edges=True,
    )

    sdfg = dace.SDFG(f"unsized_thread_block_{source}")
    sdfg.add_symbol("n", dace.int64)
    for name, desc in body.arrays.items():
        sdfg.add_array(name, desc.shape, desc.dtype, storage=GLOBAL)
    outer = sdfg.add_state()
    kernel, kernel_exit = outer.add_map("kernel", {"i": f"0:{ROWS}"}, schedule=dace.ScheduleType.GPU_Device)
    node = outer.add_nested_sdfg(body, {"a", "ends"}, {"out", "ones", "total"}, {"i": "i", "n": "n"})
    for name in ("a", "ends"):
        memlet = dace.Memlet.from_array(name, sdfg.arrays[name])
        outer.add_memlet_path(outer.add_read(name), kernel, node, dst_conn=name, memlet=memlet)
    for name in ("out", "ones", "total"):
        memlet = dace.Memlet.from_array(name, sdfg.arrays[name])
        outer.add_memlet_path(node, kernel_exit, outer.add_write(name), src_conn=name, memlet=memlet)
    return sdfg


@pytest.mark.parametrize("backend", ["cuda", "hip"])
@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("source", SOURCES)
def test_the_launch_names_no_symbol_of_the_kernel(source, implementation, backend):
    with (
        dace.config.set_temporary("compiler", "cuda", "implementation", value=implementation),
        dace.config.set_temporary("compiler", "cuda", "backend", value=backend),
        dace.config.set_temporary("compiler", "cuda", "chiplet_number", value=1),
    ):
        code = "\n".join(obj.clean_code for obj in program(source).generate_code())
    launches = re.findall(r"\w*LaunchKernel\(.*", code)
    assert launches
    for launch in launches:
        assert not re.search(r"\b(lo|hi|end|i)\b", launch), launch


@pytest.mark.gpu
@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("source", SOURCES)
def test_a_range_known_in_the_kernel_runs_every_iteration_once(source, implementation):
    import cupy as cp

    rng = np.random.default_rng(1)
    a, ends = rng.random((ROWS, COLS)), np.array([2, 3, 34, 35, COLS])
    stops = {"argument": [70] * ROWS, "parameter": [i + 3 for i in range(ROWS)]}.get(source, ends)
    out, ones, total = cp.zeros((ROWS, COLS)), cp.zeros((ROWS, 8)), cp.zeros(ROWS)
    with dace.config.set_temporary("compiler", "cuda", "implementation", value=implementation):
        program(source)(a=cp.asarray(a), ends=cp.asarray(ends), out=out, ones=ones, total=total, n=70)
    expected = np.zeros((ROWS, COLS))
    for i, stop in enumerate(stops):
        expected[i, 2:stop] = a[i, 2:stop]
    np.testing.assert_array_equal(out.get(), expected)
    np.testing.assert_allclose(total.get(), expected.sum(axis=1), rtol=1e-12)
    np.testing.assert_array_equal(ones.get(), 1)


def range_connector_program(nested: bool) -> dace.SDFG:
    """``out[i, k] = 1`` for ``i`` in ``0:r`` and, in a thread-block map, ``k`` in ``0:c``. ``r`` and ``c`` are range
    connectors of the kernel map, read from ``rows`` and ``cols``. ``nested``: the thread-block map is in a nested SDFG,
    where ``c`` is ``count``; otherwise the connectors have the names of the data."""
    sdfg = dace.SDFG(f"range_connectors_{'nested' if nested else 'flat'}")
    sdfg.add_array("out", [8, 40], dace.float64, storage=GLOBAL)
    r, c = ("r", "c") if nested else ("rows", "cols")
    state = sdfg.add_state()
    kernel, kernel_exit = state.add_map("kernel", {"i": f"0:{r}"}, schedule=dace.ScheduleType.GPU_Device)
    for conn, name in ((r, "rows"), (c, "cols")):
        sdfg.add_scalar(name, dace.int64)
        kernel.add_in_connector(conn)
        state.add_edge(state.add_read(name), None, kernel, conn, dace.Memlet(f"{name}[0]"))
    if not nested:
        entry, exit_node = state.add_map("block", {"k": f"0:{c}"}, schedule=dace.ScheduleType.GPU_ThreadBlock)
        one = state.add_tasklet("one", {}, {"y"}, "y = 1")
        state.add_nedge(kernel, entry, dace.Memlet())
        state.add_nedge(entry, one, dace.Memlet())
        path = (one, exit_node, kernel_exit, state.add_write("out"))
        state.add_memlet_path(*path, src_conn="y", memlet=dace.Memlet("out[i, k]"))
        return sdfg
    body = dace.SDFG("body")
    for name in ("i", "count"):
        body.add_symbol(name, dace.int64)
    body.add_array("o", [8, 40], dace.float64, storage=GLOBAL)
    body.add_state().add_mapped_tasklet(
        "block",
        {"k": "0:count"},
        {},
        "y = 1",
        {"y": dace.Memlet("o[i, k]")},
        schedule=dace.ScheduleType.GPU_ThreadBlock,
        external_edges=True,
    )
    node = state.add_nested_sdfg(body, {}, {"o"}, {"i": "i", "count": c})
    state.add_nedge(kernel, node, dace.Memlet())
    state.add_memlet_path(node, kernel_exit, state.add_write("out"), src_conn="o", memlet=dace.Memlet("out[0:8, 0:40]"))
    return sdfg


@pytest.mark.parametrize("backend", ["cuda", "hip"])
@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("nested", [False, True])
def test_range_connectors_of_the_kernel_are_declared_before_the_launch(nested, implementation, backend):
    assert TileUnsizedThreadBlockMaps().apply_pass(range_connector_program(nested), {}) is None
    with (
        dace.config.set_temporary("compiler", "cuda", "implementation", value=implementation),
        dace.config.set_temporary("compiler", "cuda", "backend", value=backend),
        dace.config.set_temporary("compiler", "cuda", "chiplet_number", value=1),
    ):
        code = "\n".join(obj.clean_code for obj in range_connector_program(nested).generate_code())
    r, c = ("r", "c") if nested else ("rows", "cols")
    wrapper = re.search(r"\nvoid __dace_runkernel_\w+\((.*?)\)\s*\{(.*?LaunchKernel\([^\n]*)", code, re.DOTALL)
    assert f"dim3({r}, 1, 1), gpu_launch_dim3({c}, 1, 1)" in wrapper[2]
    for conn, name in ((r, "rows"), (c, "cols")):
        assert re.search(rf"const int64_t {name}\b", wrapper[1])
        if conn != name:
            declared = wrapper[2].index(f"int64_t {conn} = {name};")
            assert declared < re.search(rf"\({conn}\)|\({conn},", wrapper[2]).start()


if __name__ == "__main__":
    for source in SOURCES:
        for implementation in IMPLEMENTATIONS:
            for backend in ("cuda", "hip"):
                test_the_launch_names_no_symbol_of_the_kernel(source, implementation, backend)
            test_a_range_known_in_the_kernel_runs_every_iteration_once(source, implementation)
    for nested in (False, True):
        for implementation in IMPLEMENTATIONS:
            for backend in ("cuda", "hip"):
                test_range_connectors_of_the_kernel_are_declared_before_the_launch(nested, implementation, backend)
