# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A transient has the size its symbols had when it was allocated. An assignment that raises that size ahead of a write
stops the program with an error; one that does not is left alone."""

import numpy as np

import dace
from dace import InterstateEdge, Memlet
from dace.sdfg.state import LoopRegion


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


# Reproducer (never remove): a loop variable that sizes a transient overflowed it (1.2.1)
def test_a_loop_variable_that_sizes_a_transient_is_checked():
    sdfg = dace.SDFG("loop_sizes")
    sdfg.add_array("out", [1], dace.float64)
    sdfg.add_transient("A", ["N"], dace.float64, storage=dace.StorageType.CPU_Heap)
    loop = LoopRegion("grow", "N < 8", "N", "N = N", "N = N + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state(is_start_block=True)
    body.add_mapped_tasklet("put", {"i": "0:N"}, {}, "o = 100", {"o": Memlet("A[i]")}, external_edges=True)
    assert "does not reallocate" in sdfg.generate_code()[0].clean_code


if __name__ == "__main__":
    test_a_size_that_grows_ahead_of_a_write_stops_the_program()
    test_the_size_is_compared_after_all_assignments_of_an_edge()
    test_a_size_that_shrinks_keeps_the_values()
    test_a_size_that_grows_ahead_of_a_constant_write_is_left_alone()
    test_a_loop_variable_that_sizes_a_transient_is_checked()
