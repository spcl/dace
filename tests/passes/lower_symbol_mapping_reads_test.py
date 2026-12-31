# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A nested SDFG whose symbol mapping reads an array element (``s = A[3]``) compiles and reads the right value.

The generators printed the mapping with the container's plain name: "error: 'T' was not declared in this scope" for a
persistent transient (legacy CPU generator), "identifier A is undefined" in a kernel no edge brings the array to.
"""

import numpy as np
import pytest

import dace

DEFAULT, GLOBAL = dace.StorageType.Default, dace.StorageType.GPU_Global
HOST_SHAPES = ("argument", "persistent", "nested", "indirect", "sized", "scratch", "loop", "written", "overwritten")
IMPLEMENTATIONS = ("legacy", "experimental_readable")
KERNEL_SHAPES = ("direct", "indirect", "sized", "passed", "buffer")


def store_of_s(storage: dace.StorageType = DEFAULT) -> dace.SDFG:
    """``o[i] = s``"""
    body = dace.SDFG("store_of_s")
    body.add_symbol("s", dace.float64)
    body.add_symbol("i", dace.int64)
    body.add_array("o", [8], dace.float64, storage=storage)
    state = body.add_state(is_start_block=True)
    write = state.add_tasklet("write", {}, {"x"}, "x = s")
    state.add_edge(write, "x", state.add_write("o"), None, dace.Memlet("o[i]"))
    return body


def store_sized_by_n(storage: dace.StorageType = DEFAULT) -> dace.SDFG:
    """``o[i] = s`` where the argument ``o`` holds ``n`` elements in all."""
    body = store_of_s(storage)
    body.add_symbol("n", dace.int64)
    body.arrays["o"].total_size = dace.symbolic.symbol("n", dace.int64)
    return body


def host_program(shape: str) -> dace.SDFG:
    """``B[2] = A[3]``. ``shape``: ``argument``; ``persistent``, through a transient; ``nested``, one level down
    through a connector; ``indirect``, as ``A[K[1]]``; ``sized``, where ``K[2]`` is the total size of the argument
    ``o``; ``scratch``, through a transient of the nested SDFG sized by ``K[1]``; ``loop``, in a nested SDFG that
    returns to its first state for ``B[3] = A[3] + 1``; ``written``, behind ``A[3] = 7`` in the same state;
    ``overwritten``, ahead of it."""
    sdfg = dace.SDFG(f"mapping_reads_{shape}")
    for name in "AB":
        sdfg.add_array(name, [8], dace.float64)
    sdfg.add_array("K", [8], dace.int64)
    state, body = sdfg.add_state(), store_of_s()
    inputs, mapping = set(), {"s": "A[3]", "i": "2"}
    if shape == "persistent":
        sdfg.add_transient("T", [8], dace.float64, lifetime=dace.AllocationLifetime.Persistent)
        state.add_nedge(state.add_read("A"), state.add_write("T"), dace.Memlet("A[0:8]"))
        state, mapping["s"] = sdfg.add_state_after(state), "T[3]"
    elif shape == "indirect":
        mapping["s"] = "A[K[1]]"
    elif shape == "sized":
        body, mapping["n"] = store_sized_by_n(), "K[2]"
    elif shape == "scratch":
        mapping["n"] = "K[1]"
        body = dace.SDFG("scratch")
        for name, dtype in (("s", dace.float64), ("i", dace.int64), ("n", dace.int64)):
            body.add_symbol(name, dtype)
        body.add_array("o", [8], dace.float64)
        body.add_transient("tmp", ["n"], dace.float64)
        fill = body.add_state()
        fill.add_mapped_tasklet("fill", {"j": "0:n"}, {}, "x = s", {"x": dace.Memlet("tmp[j]")}, external_edges=True)
        use = body.add_state_after(fill)
        use.add_nedge(use.add_read("tmp"), use.add_write("o"), dace.Memlet("tmp[n - 1] -> [i]"))
    elif shape == "loop":
        first = body.start_block
        again, done = body.add_state("again"), body.add_state("done")
        body.add_edge(first, again, dace.InterstateEdge("i < 3"))
        body.add_edge(again, first, dace.InterstateEdge(assignments={"i": "i + 1", "s": "s + 1"}))
        body.add_edge(first, done, dace.InterstateEdge("i >= 3"))
    elif shape == "nested":
        body = dace.SDFG("middle")
        for name in ("a", "o"):
            body.add_array(name, [8], dace.float64)
        inside = body.add_state()
        leaf = inside.add_nested_sdfg(store_of_s(), {}, {"o"}, {"s": "a[3]", "i": "2"})
        inside.add_edge(leaf, "o", inside.add_write("o"), None, dace.Memlet("o[0:8]"))
        inputs, mapping = {"a"}, {}
    node = state.add_nested_sdfg(body, inputs, {"o"}, mapping)
    if inputs:
        state.add_edge(state.add_read("A"), None, node, "a", dace.Memlet("A[0:8]"))
    result = state.add_write("B")
    state.add_edge(node, "o", result, None, dace.Memlet("B[0:8]"))
    if shape in ("written", "overwritten"):
        seven = state.add_tasklet("seven", {}, {"x"}, "x = 7.0")
        store = state.add_write("A")
        state.add_edge(seven, "x", store, None, dace.Memlet("A[3]"))
        first, second = (store, node) if shape == "written" else (result, seven)
        state.add_nedge(first, second, dace.Memlet())
    return sdfg


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("shape", HOST_SHAPES)
def test_a_mapped_array_element_is_read_on_the_host(shape, implementation):
    a, b = np.arange(8) + 0.5, np.zeros(8)
    with dace.config.set_temporary("compiler", "cpu", "implementation", value=implementation):
        host_program(shape)(A=a, B=b, K=np.array([0, 3, 8, 0, 0, 0, 0, 0]))
    expected = np.zeros(8)
    expected[2] = 7.0 if shape == "written" else 3.5
    if shape == "loop":
        expected[3] = 4.5
    np.testing.assert_array_equal(b, expected)


def kernel_program(shape: str) -> dace.SDFG:
    """``B[i] = A[(i + offset) % 8]`` in a kernel over ``i``. ``shape``: ``direct``, the nested SDFG in the map reads
    ``A`` and nothing else does; ``indirect``, the same with ``A[K[i]]``, ``K[i] = (i + offset) % 8``; ``sized``,
    where ``K[offset] + 2`` is the total size of the argument ``o``; ``passed``, one level down where ``A`` is a
    connector; ``buffer``, out of a per-thread buffer an earlier state fills (as ``MoveArrayOutOfKernel`` finds
    it)."""
    sdfg = dace.SDFG(f"mapping_reads_kernel_{shape}")
    sdfg.add_symbol("offset", dace.int64)
    for name in "AB":
        sdfg.add_array(name, [8], dace.float64, storage=GLOBAL)
    sdfg.add_array("K", [8], dace.int64, storage=GLOBAL)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("kernel", {"i": "0:8"}, schedule=dace.ScheduleType.GPU_Device)
    if shape in ("direct", "indirect", "sized"):
        body, mapping = store_of_s(GLOBAL), {"s": "A[(i + offset) % 8]", "i": "i"}
        if shape == "indirect":
            mapping["s"] = "A[K[i]]"
        elif shape == "sized":
            body, mapping["n"] = store_sized_by_n(GLOBAL), "K[offset] + 2"
        node = state.add_nested_sdfg(body, {}, {"o"}, mapping)
        state.add_nedge(entry, node, dace.Memlet())
    else:
        body = dace.SDFG("middle")
        for name in ("i", "offset"):
            body.add_symbol(name, dace.int64)
        for name in ("a", "o"):
            body.add_array(name, [8], dace.float64, storage=GLOBAL)
        inside, read = body.add_state(), "a[(i + offset) % 8]"
        if shape == "buffer":
            body.add_transient("buffer", [2], dace.float64, storage=dace.StorageType.Register)
            fill = inside.add_tasklet("fill", {"x"}, {"y"}, "y = x")
            inside.add_edge(inside.add_read("a"), None, fill, "x", dace.Memlet(read))
            inside.add_edge(fill, "y", inside.add_write("buffer"), None, dace.Memlet("buffer[1]"))
            inside, read = body.add_state_after(inside), "buffer[1]"
        leaf = inside.add_nested_sdfg(store_of_s(GLOBAL), {}, {"o"}, {"s": read, "i": "i"})
        inside.add_edge(leaf, "o", inside.add_write("o"), None, dace.Memlet("o[0:8]"))
        node = state.add_nested_sdfg(body, {"a"}, {"o"}, {"i": "i", "offset": "offset"})
        state.add_memlet_path(state.add_read("A"), entry, node, dst_conn="a", memlet=dace.Memlet("A[0:8]"))
    state.add_memlet_path(node, exit_node, state.add_write("B"), src_conn="o", memlet=dace.Memlet("B[0:8]"))
    return sdfg


@pytest.mark.gpu
@pytest.mark.parametrize("shape", KERNEL_SHAPES)
def test_a_mapped_array_element_is_read_in_a_kernel(shape):
    import cupy as cp

    a, b = np.arange(8) + 0.5, cp.zeros(8)
    kernel_program(shape)(A=cp.asarray(a), B=b, K=cp.asarray(np.roll(np.arange(8), -3)), offset=3)
    np.testing.assert_array_equal(cp.asnumpy(b), np.roll(a, -3))


if __name__ == "__main__":
    for shape in HOST_SHAPES:
        for implementation in IMPLEMENTATIONS:
            test_a_mapped_array_element_is_read_on_the_host(shape, implementation)
    for shape in KERNEL_SHAPES:
        test_a_mapped_array_element_is_read_in_a_kernel(shape)
