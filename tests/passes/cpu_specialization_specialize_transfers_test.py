# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Pin CPU copy/fill implementations before expansion."""

import numpy as np

import dace
from dace import dtypes
from dace.libraries.standard.nodes.copy import CopyLibraryNode
from dace.libraries.standard.nodes.copy.common import INPUT_CONNECTOR_NAME, OUTPUT_CONNECTOR_NAME
from dace.libraries.standard.nodes.fill import FillLibraryNode
from dace.transformation.passes.cpu_specialization.specialize_transfers_under_threshold import (
    SpecializeTransfersUnderThreshold,
)


def copy_sdfg(name, n):
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [n], dace.float64)
    sdfg.add_array("B", [n], dace.float64)
    state = sdfg.add_state("main")
    node = CopyLibraryNode("c")
    state.add_edge(state.add_read("A"), None, node, INPUT_CONNECTOR_NAME, dace.Memlet(f"A[0:{n}]"))
    state.add_edge(node, OUTPUT_CONNECTOR_NAME, state.add_write("B"), None, dace.Memlet(f"B[0:{n}]"))
    sdfg.validate()
    return sdfg


def fill_sdfg(name, n):
    sdfg = dace.SDFG(name)
    sdfg.add_array("B", [n], dace.float64)
    state = sdfg.add_state("main")
    node = FillLibraryNode("f", value=0.0)
    state.add_edge(node, FillLibraryNode.OUTPUT_CONNECTOR_NAME, state.add_write("B"), None, dace.Memlet(f"B[0:{n}]"))
    sdfg.validate()
    return sdfg, state, node


def test_small_copy_takes_single_call():
    with dace.config.set_temporary("compiler", "cpu", "parallel_transfer_min_elements", value=262144):
        sdfg = copy_sdfg("small_copy", 8)
        assert SpecializeTransfersUnderThreshold().apply_pass(sdfg, {}) == 1
        node = next(n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, CopyLibraryNode))
        assert node.implementation == "MemcpyCPU"
        assert SpecializeTransfersUnderThreshold().apply_pass(sdfg, {}) is None


def test_large_copy_takes_element_map():
    with dace.config.set_temporary("compiler", "cpu", "parallel_transfer_min_elements", value=262144):
        sdfg = copy_sdfg("large_copy", 300000)
        assert SpecializeTransfersUnderThreshold().apply_pass(sdfg, {}) == 1
        node = next(n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, CopyLibraryNode))
        assert node.implementation == "MappedTasklet"


def test_threshold_zero_takes_element_map():
    with dace.config.set_temporary("compiler", "cpu", "parallel_transfer_min_elements", value=0):
        sdfg = copy_sdfg("zero_threshold_copy", 8)
        assert SpecializeTransfersUnderThreshold().apply_pass(sdfg, {}) == 1
        node = next(n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, CopyLibraryNode))
        assert node.implementation == "MappedTasklet"


def test_symbolic_copy_is_assumed_large():
    n = dace.symbol("N_copy_sel")
    with dace.config.set_temporary("compiler", "cpu", "parallel_transfer_min_elements", value=262144):
        sdfg = dace.SDFG("symbolic_copy")
        sdfg.add_symbol("N_copy_sel", dace.int64)
        sdfg.add_array("A", [n], dace.float64)
        sdfg.add_array("B", [n], dace.float64)
        state = sdfg.add_state("main")
        node = CopyLibraryNode("c")
        state.add_edge(state.add_read("A"), None, node, INPUT_CONNECTOR_NAME, dace.Memlet(f"A[0:{n}]"))
        state.add_edge(node, OUTPUT_CONNECTOR_NAME, state.add_write("B"), None, dace.Memlet(f"B[0:{n}]"))
        sdfg.validate()
        assert SpecializeTransfersUnderThreshold().apply_pass(sdfg, {}) == 1
        node = next(n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, CopyLibraryNode))
        assert node.implementation == "MappedTasklet"


def test_reentered_copy_takes_single_call():
    with dace.config.set_temporary("compiler", "cpu", "parallel_transfer_min_elements", value=1024):
        sdfg = dace.SDFG("reentered_copy")
        sdfg.add_array("A", [4096], dace.float64)
        sdfg.add_array("B", [4096], dace.float64)
        state = sdfg.add_state("main")
        outer, outer_exit = state.add_map("outer", {"i": "0:4"}, schedule=dtypes.ScheduleType.CPU_Multicore)
        node = CopyLibraryNode("c")
        state.add_memlet_path(
            state.add_read("A"), outer, node, dst_conn=INPUT_CONNECTOR_NAME, memlet=dace.Memlet("A[0:4096]")
        )
        state.add_memlet_path(
            node, outer_exit, state.add_write("B"), src_conn=OUTPUT_CONNECTOR_NAME, memlet=dace.Memlet("B[0:4096]")
        )
        sdfg.validate()
        assert SpecializeTransfersUnderThreshold().apply_pass(sdfg, {}) == 1
        assert node.implementation == "MemcpyCPU"


def test_small_fill_takes_single_call_and_runs():
    with dace.config.set_temporary("compiler", "cpu", "parallel_transfer_min_elements", value=262144):
        sdfg, _, _ = fill_sdfg("small_fill", 8)
        assert SpecializeTransfersUnderThreshold().apply_pass(sdfg, {}) == 1
        node = next(n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, FillLibraryNode))
        assert node.implementation == "CPU"
        assert SpecializeTransfersUnderThreshold().apply_pass(sdfg, {}) is None
        out = np.zeros(8)
        sdfg(B=out)
        assert np.array_equal(out, np.zeros(8))


def test_large_copy_runs():
    with dace.config.set_temporary("compiler", "cpu", "parallel_transfer_min_elements", value=262144):
        sdfg = copy_sdfg("large_copy_run", 300000)
        assert SpecializeTransfersUnderThreshold().apply_pass(sdfg, {}) == 1
        src = np.arange(300000, dtype=np.float64)
        dst = np.zeros(300000)
        sdfg(A=src, B=dst)
        assert np.array_equal(dst, src)


if __name__ == "__main__":
    test_small_copy_takes_single_call()
    test_large_copy_takes_element_map()
    test_threshold_zero_takes_element_map()
    test_symbolic_copy_is_assumed_large()
    test_reentered_copy_takes_single_call()
    test_small_fill_takes_single_call_and_runs()
    test_large_copy_runs()
