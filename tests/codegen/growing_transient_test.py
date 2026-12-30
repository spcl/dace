# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A transient has the size its symbols had when it was allocated. An assignment that raises that size ahead of a write
stops the program with an error; one that does not is left alone."""

import numpy as np
import pytest

import dace
from dace import InterstateEdge, Memlet
from dace.codegen import cpf
from dace.sdfg.state import BreakBlock, LoopRegion


def resized(name: str, assignments: dict[str, str], written: str) -> dace.SDFG:
    """``A[0:N] = i + 7``; ``assignments``; ``A[written] = 100``; ``out[0] = A[1]``."""
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_array("out", [1], dace.float64)
    sdfg.add_transient("A", ["N"], dace.float64, storage=dace.StorageType.CPU_Heap)
    first = sdfg.add_state(is_start_block=True)
    first.add_mapped_tasklet("fill", {"i": "0:N"}, {}, "o = i + 7", {"o": Memlet("A[i]")}, external_edges=True)
    second = sdfg.add_state()
    sdfg.add_edge(first, second, InterstateEdge(assignments=assignments))
    second.add_mapped_tasklet("put", {"i": written}, {}, "o = 100", {"o": Memlet("A[i]")}, external_edges=True)
    third = sdfg.add_state_after(second)
    third.add_nedge(third.add_read("A"), third.add_write("out"), Memlet("A[1] -> out[0]"))
    return sdfg


# Reproducer (never remove): a raised size symbol let the writes run past the end of the buffer, SEGFAULT (1.2.0, 1.2.1)
def test_a_size_that_grows_ahead_of_a_write_stops_the_program():
    code = resized("grows", {"N": "N + 100000"}, "0:N").generate_code()[0].clean_code
    assert "which DaCe does not reallocate" in code


# Reproducer (never remove): the check of a standalone C unit printed fprintf without its header, CPF did not compile
# (tests/codegen/cpf/test_emission_c.py::test_a_stack_array_the_frame_allocates_is_cast_in_c)
@pytest.mark.parametrize("language", ["c++", "c"])
def test_the_check_of_a_standalone_unit_compiles_and_aborts(language):
    code = cpf.render(resized(f"grows_standalone_{len(language)}", {"N": "N + 100000"}, "0:N"), language=language).code
    assert "outgrew its allocation" in code
    assert "abort();" in code


def test_the_size_is_compared_after_all_assignments_of_an_edge():
    sdfg = dace.SDFG("two_symbols")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_array("out", [1], dace.float64)
    sdfg.add_transient("A", ["N * M"], dace.float64, storage=dace.StorageType.CPU_Heap)
    first = sdfg.add_state(is_start_block=True)
    first.add_mapped_tasklet("fill", {"i": "0:N*M"}, {}, "o = 7", {"o": Memlet("A[i]")}, external_edges=True)
    second = sdfg.add_state()
    # N doubles while M drops to 1: the size shrinks, although N alone would grow it
    sdfg.add_edge(first, second, InterstateEdge(assignments={"N": "2 * N", "M": "1"}))
    second.add_mapped_tasklet("put", {"i": "0:N*M"}, {}, "o = 100", {"o": Memlet("A[i]")}, external_edges=True)
    third = sdfg.add_state_after(second)
    third.add_nedge(third.add_read("A"), third.add_write("out"), Memlet("A[1] -> out[0]"))
    out = np.zeros(1)
    sdfg(out=out, N=8, M=4)
    assert out[0] == 100


def test_a_size_that_shrinks_keeps_the_values():
    out = np.zeros(1)
    resized("shrinks", {"N": "Min(N, M)"}, "0:1")(out=out, N=100, M=50)
    assert out[0] == 8


def test_a_size_that_grows_ahead_of_a_constant_write_is_left_alone():
    sdfg = resized("grows_unused", {"N": "N + 100000"}, "0:1")
    assert "does not reallocate" not in sdfg.generate_code()[0].clean_code


# Reproducer (never remove): a size that fell below zero was compared unsigned and stopped a correct program
def test_a_size_that_falls_below_zero_with_nothing_to_write_does_not_stop():
    sdfg = resized("negative", {"N": "M"}, "0:N")
    out = np.zeros(1)
    sdfg(out=out, N=4, M=-1)
    assert out[0] == 8


# Reproducer (never remove): a break behind the assignment stopped code generation with AttributeError (gmres)
def test_a_break_behind_the_assignment_generates_code():
    sdfg = resized("growing_break", {"N": "N + 4"}, "0:N")
    put = sdfg.sink_nodes()[0]
    loop = LoopRegion("l", "k < 1", "k", "k = 0", "k = k + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(put, loop, InterstateEdge())
    loop.add_state("body", is_start_block=True)
    stop = BreakBlock("stop")
    loop.add_node(stop)
    loop.add_edge(loop.start_block, stop, InterstateEdge())

    # Not run: the error ends the process
    assert "which DaCe does not reallocate" in sdfg.generate_code()[0].clean_code


# Reproducer (never remove): a check compared with no allocation where the array is allocated later (conv_2d)
def test_a_size_assigned_before_the_allocation_is_not_checked():
    sdfg = dace.SDFG("allocated_after_the_size")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("out", [1], dace.float64)
    sdfg.add_transient("A", ["N"], dace.float64, storage=dace.StorageType.CPU_Heap)
    first = sdfg.add_state(is_start_block=True)
    second = sdfg.add_state()
    sdfg.add_edge(first, second, InterstateEdge(assignments={"N": "8"}))
    second.add_mapped_tasklet("fill", {"i": "0:N"}, {}, "o = i + 7", {"o": Memlet("A[i]")}, external_edges=True)
    third = sdfg.add_state_after(second)
    third.add_nedge(third.add_read("A"), third.add_write("out"), Memlet("A[1] -> out[0]"))

    assert "__capacity_" not in "".join(obj.clean_code for obj in sdfg.generate_code())
    out = np.zeros(1)
    sdfg(out=out)
    assert out[0] == 8


def sized_per_iteration() -> dace.SDFG:
    """A parallel map of nested SDFGs, each with a transient of its own size that it assigns again."""
    nested = dace.SDFG("per_iteration")
    for symbol in ("K", "L", "R"):
        nested.add_symbol(symbol, dace.int64)
    nested.add_array("out", [64], dace.float64)
    nested.add_transient("A", ["K"], dace.float64, storage=dace.StorageType.CPU_Heap)
    first = nested.add_state(is_start_block=True)
    first.add_mapped_tasklet("fill", {"i": "0:K"}, {}, "o = i", {"o": Memlet("A[i]")}, external_edges=True)
    second = nested.add_state()
    nested.add_edge(first, second, InterstateEdge(assignments={"K": "L"}))
    second.add_mapped_tasklet("put", {"i": "0:K"}, {}, "o = 100 + i", {"o": Memlet("A[i]")}, external_edges=True)
    third = nested.add_state_after(second)
    third.add_nedge(third.add_read("A"), third.add_write("out"), Memlet("A[K - 1] -> out[R]"))

    sdfg = dace.SDFG("parallel_growth_checks")
    sdfg.add_array("out", [64], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("rows", {"r": "0:64"}, schedule=dace.ScheduleType.CPU_Multicore)
    node = state.add_nested_sdfg(nested, {}, {"out"}, symbol_mapping={"K": "r + 1", "L": "r + 1", "R": "r"})
    state.add_nedge(entry, node, Memlet())
    state.add_memlet_path(node, exit_node, state.add_write("out"), src_conn="out", memlet=Memlet("out[r]"))
    return sdfg


# Reproducer (never remove): threads of a parallel map shared one capacity per nested transient
def test_the_capacity_of_a_nested_transient_belongs_to_the_thread():
    sdfg = sized_per_iteration()
    code = sdfg.generate_code()[0].clean_code
    assert "does not reallocate" in code
    assert "__state->__capacity" not in code
    out = np.zeros(64)
    sdfg(out=out)
    np.testing.assert_array_equal(out, 100 + np.arange(64))


if __name__ == "__main__":
    test_a_size_that_grows_ahead_of_a_write_stops_the_program()
    test_the_check_of_a_standalone_unit_compiles_and_aborts("c++")
    test_the_check_of_a_standalone_unit_compiles_and_aborts("c")
    test_the_size_is_compared_after_all_assignments_of_an_edge()
    test_a_size_that_shrinks_keeps_the_values()
    test_a_size_that_grows_ahead_of_a_constant_write_is_left_alone()
    test_a_size_that_falls_below_zero_with_nothing_to_write_does_not_stop()
    test_the_capacity_of_a_nested_transient_belongs_to_the_thread()
