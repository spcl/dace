# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A map whose body adds into data-dependent elements without atomics takes no ``omp simd``: two lanes of one vector
may hit one element. The body may hold the update at any depth of nested SDFGs, or as a memlet of unknown volume."""

import pytest

import dace
from dace import dtypes
from dace.transformation.passes.mark_simd_maps import MarkSIMDMaps

SUM = "lambda a, b: a + b"


def level(name: str, symbols: list[str]) -> dace.SDFG:
    """A body over the whole arrays of the program, taking ``symbols`` from its caller."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("bins", [16], dace.float64)
    sdfg.add_array("ip", [64], dace.int64)
    sdfg.add_array("src", [64], dace.float64)
    for symbol in symbols:
        sdfg.add_symbol(symbol, dace.int64)
    return sdfg


def call(state: dace.SDFGState, body: dace.SDFG, symbols: list[str]) -> dace.nodes.NestedSDFG:
    """``body`` nested in ``state``, handed every array and ``symbols`` under their own names."""
    return state.add_nested_sdfg(body, {"ip", "src"}, {"bins"}, symbol_mapping={s: s for s in symbols})


def wire(state: dace.SDFGState, nested: dace.nodes.NestedSDFG):
    for name, size in (("ip", 64), ("src", 64)):
        state.add_edge(state.add_read(name), None, nested, name, dace.Memlet(f"{name}[0:{size}]"))
    state.add_edge(nested, "bins", state.add_write("bins"), None, dace.Memlet("bins[0:16]"))


def scatter(depth: int, nonatomic: bool, read_below: bool = True) -> tuple[dace.SDFG, dace.nodes.MapEntry]:
    """A parallel map adding ``src[i]`` into ``bins[ip[i]]``, the update ``depth`` nested SDFGs below it. The row is
    read in the innermost body, or in the outermost and handed down as a symbol."""
    symbols = ["i"] if read_below else ["i", "row"]
    body = level("add", symbols)
    before = body.add_state(is_start_block=True)
    state = body.add_state()
    body.add_edge(before, state, dace.InterstateEdge(assignments={"row": "ip[i]"} if read_below else {}))
    tasklet = state.add_tasklet("copy", {"__in"}, {"__out"}, "__out = __in")
    state.add_edge(state.add_read("src"), None, tasklet, "__in", dace.Memlet("src[i]"))
    update = dace.Memlet("bins[row]", wcr=SUM, wcr_nonatomic=nonatomic)
    state.add_edge(tasklet, "__out", state.add_write("bins"), None, update)
    for number in range(depth - 1):
        outermost = number == depth - 2
        handed = symbols
        symbols = ["i"] if outermost else symbols
        outer = level(f"level{number}", symbols)
        state = outer.add_state(is_start_block=True)
        if outermost and not read_below:
            called = outer.add_state()
            outer.add_edge(state, called, dace.InterstateEdge(assignments={"row": "ip[i]"}))
            state = called
        wire(state, call(state, body, handed))
        body = outer
    sdfg = level(f"private_scatter_{depth}_{int(read_below)}", [])
    state = sdfg.add_state()
    entry, exit_ = state.add_map("scatter", {"i": "0:64"}, schedule=dtypes.ScheduleType.CPU_Multicore)
    nested = call(state, body, ["i"])
    for name in ("ip", "src"):
        state.add_memlet_path(state.add_read(name), entry, nested, dst_conn=name, memlet=dace.Memlet(f"{name}[0:64]"))
    state.add_memlet_path(nested, exit_, state.add_write("bins"), src_conn="bins", memlet=dace.Memlet("bins[0:16]"))
    sdfg.validate()
    return sdfg, entry


@pytest.mark.parametrize("depth, read_below", [(1, True), (2, True), (3, True), (2, False), (3, False)])
def test_a_plain_scatter_at_any_depth_keeps_the_map_scalar(depth: int, read_below: bool):
    sdfg, entry = scatter(depth, nonatomic=True, read_below=read_below)
    MarkSIMDMaps().apply_pass(sdfg, {})
    assert not entry.map.omp_simd


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_an_atomic_scatter_lets_the_map_vectorize(depth: int):
    sdfg, entry = scatter(depth, nonatomic=False)
    MarkSIMDMaps().apply_pass(sdfg, {})
    assert entry.map.omp_simd


def test_a_plain_write_of_unknown_volume_keeps_the_map_scalar():
    """What an expanded tile scatter into a thread's copy leaves: a memlet with no ``wcr`` of its own."""
    sdfg = dace.SDFG("private_tile_scatter")
    sdfg.add_array("bins", [16], dace.float64)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("scatter", {"i": "0:64:8"}, schedule=dtypes.ScheduleType.CPU_Multicore)
    tasklet = state.add_tasklet("scatter_lanes", {}, {"__dst": dace.pointer(dace.float64)},
                                "__dst[0] += 1;", language=dace.Language.CPP)  # fmt: skip
    state.add_nedge(entry, tasklet, dace.Memlet())
    written = dace.Memlet("bins[0:16]", wcr_nonatomic=True, dynamic=True)
    state.add_memlet_path(tasklet, exit_, state.add_write("bins"), src_conn="__dst", memlet=written)
    MarkSIMDMaps().apply_pass(sdfg, {})
    assert not entry.map.omp_simd


if __name__ == "__main__":
    for levels, below in ((1, True), (2, True), (3, True), (2, False), (3, False)):
        test_a_plain_scatter_at_any_depth_keeps_the_map_scalar(levels, below)
    for levels in (1, 2, 3):
        test_an_atomic_scatter_lets_the_map_vectorize(levels)
    test_a_plain_write_of_unknown_volume_keeps_the_map_scalar()
