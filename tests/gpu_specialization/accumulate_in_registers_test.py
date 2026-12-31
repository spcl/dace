# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A loop of one thread that reduces into one element of device memory sums in a register."""

import numpy as np
import pytest

import dace
from dace.transformation.passes.gpu_specialization.accumulate_in_registers import accumulate_in_registers
from dace.transformation.passes.gpu_specialization.gpu_specialization_pipeline import gpu_specialize_offloaded


def rows_summed_by_one_thread(form: str) -> dace.SDFG:
    """``out[i] += A[i, n]`` over all ``n`` in the thread of row ``i``, or in a ``form`` no register stands for: the
    element varies along the loop, the reduction is dynamic or custom, or the loop reads the element."""
    sdfg = dace.SDFG("rows_summed_by_one_thread")
    sdfg.add_array("A", ["M", "N"], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("out", ["M"], dace.float64, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    rows, rows_exit = state.add_map("rows", dict(i="0:M"), schedule=dace.ScheduleType.GPU_Device)
    terms, terms_exit = state.add_map("terms", dict(n="0:N"), schedule=dace.ScheduleType.Sequential)
    inputs, code, element, wcr = {"a"}, "o = a", "out[i]", "lambda x, y: x + y"
    if form == "varies_along_the_loop":
        element = "out[n]"
    elif form == "dynamic":
        code = "if a > 0:\n    o = a"
    elif form == "custom":
        wcr = "lambda x, y: x + y + x * y"
    elif form == "reads_the_element":
        inputs, code = {"a", "seen"}, "o = a + 0 * seen"
    term = state.add_tasklet("term", inputs, {"o"}, code)
    state.add_memlet_path(state.add_read("A"), rows, terms, term, dst_conn="a", memlet=dace.Memlet("A[i, n]"))
    if "seen" in inputs:
        state.add_memlet_path(state.add_read("out"), rows, terms, term, dst_conn="seen", memlet=dace.Memlet("out[i]"))
    add = dace.Memlet(element, wcr=wcr, dynamic=form == "dynamic")
    state.add_memlet_path(term, terms_exit, rows_exit, state.add_write("out"), src_conn="o", memlet=add)
    sdfg.validate()
    return sdfg


def updates_of_memory_per_term(sdfg: dace.SDFG) -> int:
    """The edges into the exit of a sequential map that reduce straight into ``out``."""
    return sum(
        isinstance(edge.dst, dace.nodes.MapExit)
        and edge.dst.map.schedule == dace.ScheduleType.Sequential
        and edge.data.data == "out"
        and edge.data.wcr is not None
        for nested in sdfg.all_sdfgs_recursive()
        for state in nested.states()
        for edge in state.edges()
    )


def test_a_sequential_reduction_into_a_device_element_accumulates_in_a_register():
    sdfg = rows_summed_by_one_thread("fixed_element")
    gpu_specialize_offloaded(sdfg)
    sdfg.validate()
    assert updates_of_memory_per_term(sdfg) == 0


@pytest.mark.parametrize("form", ["varies_along_the_loop", "dynamic", "custom", "reads_the_element"])
def test_a_reduction_no_register_stands_for_stays(form):
    sdfg = rows_summed_by_one_thread(form)
    accumulate_in_registers(sdfg)
    sdfg.validate()
    assert updates_of_memory_per_term(sdfg) == 1
    assert list(sdfg.arrays) == ["A", "out"]


@pytest.mark.gpu
def test_the_register_sum_adds_every_term_to_the_element_once():
    import cupy as cp

    sdfg = rows_summed_by_one_thread("fixed_element")
    accumulate_in_registers(sdfg)
    A = np.arange(7 * 5, dtype=np.float64).reshape(7, 5)
    out = cp.ones(7)
    sdfg(A=cp.asarray(A), out=out, M=7, N=5)
    np.testing.assert_allclose(out.get(), 1 + A.sum(axis=1), rtol=1e-12)
