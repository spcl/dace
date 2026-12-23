# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""On the CPU a library node a parallel region encloses takes its single-core lowering; at top level, the library."""

import numpy as np
import pytest

import dace
from dace import dtypes
from dace.libraries.linalg import TensorTranspose
from dace.libraries.standard.nodes.reduce import Reduce
from dace.transformation.passes.finalize.finalize import (
    SilentPureLowering,
    canonicalize_set_fast_implementations,
    choose_fast_implementation,
    refuse_silent_pure,
)


def transpose_sdfg(in_map: bool) -> tuple[dace.SDFG, TensorTranspose]:
    """``y[t] = transpose(x[t], (2, 0, 1))`` per task ``t`` of a parallel map, or one top-level transpose."""
    sdfg = dace.SDFG(f"cpu_transpose_{'in_map' if in_map else 'top'}")
    tasks = 6 if in_map else 1
    sdfg.add_array("x", [tasks, 4, 8, 3], dace.float64)
    sdfg.add_array("y", [tasks, 3, 4, 8], dace.float64)
    sdfg.add_array("xt", [4, 8, 3], dace.float64, transient=True)
    sdfg.add_array("yt", [3, 4, 8], dace.float64, transient=True)
    state = sdfg.add_state()
    node = TensorTranspose("transpose", axes=[2, 0, 1])
    xt, yt = state.add_access("xt"), state.add_access("yt")
    state.add_edge(xt, None, node, "_inp_tensor", dace.Memlet("xt[0:4, 0:8, 0:3]"))
    state.add_edge(node, "_out_tensor", yt, None, dace.Memlet("yt[0:3, 0:4, 0:8]"))
    if in_map:
        entry, exit_node = state.add_map("tasks", dict(t="0:6"), schedule=dtypes.ScheduleType.CPU_Multicore)
        state.add_memlet_path(state.add_read("x"), entry, xt, memlet=dace.Memlet("x[t, 0:4, 0:8, 0:3]"))
        state.add_memlet_path(yt, exit_node, state.add_write("y"), memlet=dace.Memlet("y[t, 0:3, 0:4, 0:8]"))
    else:
        state.add_edge(state.add_read("x"), None, xt, None, dace.Memlet("x[0, 0:4, 0:8, 0:3]"))
        state.add_edge(yt, None, state.add_write("y"), None, dace.Memlet("y[0, 0:3, 0:4, 0:8]"))
    sdfg.validate()
    return sdfg, node


def test_a_transpose_inside_a_parallel_map_takes_the_in_thread_loop():
    """cp2k_grid_integrate's per-task transposes: 19 s through an HPTT plan per call, 4 s in-thread."""
    sdfg, node = transpose_sdfg(in_map=True)
    canonicalize_set_fast_implementations(sdfg, dtypes.DeviceType.CPU)
    assert node.implementation == "sequential"
    x = np.random.default_rng(4).random((6, 4, 8, 3))
    y = np.zeros((6, 3, 4, 8))
    sdfg(x=x, y=y)
    np.testing.assert_allclose(y, np.transpose(x, (0, 3, 1, 2)))


def test_a_top_level_transpose_calls_dace_ttranspose():
    """A top-level transpose takes DaCe's own kernel whether or not HPTT is installed: HPTT only when a node names it."""
    sdfg, node = transpose_sdfg(in_map=False)
    canonicalize_set_fast_implementations(sdfg, dtypes.DeviceType.CPU)
    assert node.implementation == "CPU"
    refuse_silent_pure(sdfg, dtypes.DeviceType.CPU)
    x = np.random.default_rng(5).random((1, 4, 8, 3))
    y = np.zeros((1, 3, 4, 8))
    sdfg(x=x, y=y)
    np.testing.assert_allclose(y, np.transpose(x, (0, 3, 1, 2)))


def test_a_top_level_transpose_left_pure_is_refused():
    """A top-level transpose left on the serial loop is refused, by name."""
    sdfg, node = transpose_sdfg(in_map=False)
    canonicalize_set_fast_implementations(sdfg, dtypes.DeviceType.CPU)
    node.implementation = "pure"
    with pytest.raises(SilentPureLowering, match="TensorTranspose 'transpose' .*CPU"):
        refuse_silent_pure(sdfg, dtypes.DeviceType.CPU)


def test_a_transpose_in_a_parallel_map_is_not_refused():
    sdfg, _ = transpose_sdfg(in_map=True)
    canonicalize_set_fast_implementations(sdfg, dtypes.DeviceType.CPU)
    refuse_silent_pure(sdfg, dtypes.DeviceType.CPU)


def test_choose_fast_implementation_answers_without_changing_the_program():
    for in_map, expected in ((True, "sequential"), (False, "CPU")):
        sdfg, node = transpose_sdfg(in_map)
        state = sdfg.start_state
        before = sdfg.hash_sdfg()
        assert choose_fast_implementation(node, state, dtypes.DeviceType.CPU) == expected
        assert sdfg.hash_sdfg() == before
        canonicalize_set_fast_implementations(sdfg, dtypes.DeviceType.CPU)
        assert node.implementation == expected


def test_a_reduction_of_a_nested_sdfg_reads_the_descriptors_of_its_own_sdfg():
    """The reduction's operands have names only the nested SDFG knows."""
    inner = dace.SDFG("reduction_body")
    inner.add_array("values", [1 << 24], dace.float64)
    inner.add_array("total", [1], dace.float64)
    state = inner.add_state()
    node = Reduce("sum", wcr="lambda a, b: a + b", axes=None, identity=0.0)
    node.schedule = dtypes.ScheduleType.CPU_Multicore
    state.add_node(node)
    state.add_edge(state.add_read("values"), None, node, "_in", inner.make_array_memlet("values"))
    state.add_edge(node, "_out", state.add_write("total"), None, dace.Memlet("total[0]"))
    sdfg = dace.SDFG("nested_reduction")
    sdfg.add_array("A", [1 << 24], dace.float64)
    sdfg.add_array("s", [1], dace.float64)
    outer = sdfg.add_state()
    nest = outer.add_nested_sdfg(inner, ["values"], ["total"])
    outer.add_edge(outer.add_read("A"), None, nest, "values", sdfg.make_array_memlet("A"))
    outer.add_edge(nest, "total", outer.add_write("s"), None, dace.Memlet("s[0]"))
    sdfg.validate()
    canonicalize_set_fast_implementations(sdfg, dtypes.DeviceType.CPU)
    assert node.implementation == "CPU"


if __name__ == "__main__":
    test_a_reduction_of_a_nested_sdfg_reads_the_descriptors_of_its_own_sdfg()
    test_a_transpose_inside_a_parallel_map_takes_the_in_thread_loop()
    test_a_top_level_transpose_calls_dace_ttranspose()
    test_a_top_level_transpose_left_pure_is_refused()
    test_a_transpose_in_a_parallel_map_is_not_refused()
    test_choose_fast_implementation_answers_without_changing_the_program()
