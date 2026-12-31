# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Unrolled and peeled iterations that size a transient differently each get their own size symbol and array."""

import numpy as np
import pytest

import dace
from dace.sdfg.state import LoopRegion
from dace.transformation.dataflow import MapUnroll
from dace.transformation.interstate import LoopPeeling, LoopUnroll
from dace.transformation.passes.parallelization_prep import LoopPeelingPass

NDIR = np.array([3, 5, 2, 4])


@dace.program
def sized_by_data(ndir: dace.int64[4], out: dace.float64[4]):
    for i in range(4):
        n = ndir[i]
        seed = np.empty(n)
        for j in dace.map[0:n]:
            seed[j] = j + i
        out[i] = np.sum(seed)


@dace.program
def sized_by_iterator(out: dace.float64[4]):
    for i in range(4):
        seed = np.empty(i + 2)
        for j in dace.map[0 : i + 2]:
            seed[j] = j + i
        out[i] = np.sum(seed)


@dace.program
def built_in_parts(ndir: dace.int64[4], out: dace.float64[4]):
    for i in range(4):
        n = ndir[i]
        seed = np.empty((2, n))
        seed[0] = i
        for j in range(n):
            seed[1, j] = j
        out[i] = np.sum(seed)


def only_loop(sdfg: dace.SDFG) -> LoopRegion:
    (loop,) = [r for r in sdfg.all_control_flow_regions(True) if isinstance(r, LoopRegion) and r.loop_variable == "i"]
    return loop


def transform(sdfg: dace.SDFG, how: str):
    """Unroll or peel the loop over ``i``, whether or not the copies would be refused."""
    loop = only_loop(sdfg)
    if how == "unroll":
        LoopUnroll.apply_to(sdfg, loop=loop, verify=False)
    else:
        LoopPeeling.apply_to(sdfg, loop=loop, verify=False, options={"count": 2, "begin": how == "front"})
    sdfg.validate()


@pytest.mark.parametrize("how", ["unroll", "front", "back"])
def test_copies_of_a_data_sized_iteration_have_their_own_arrays(how):
    sdfg = sized_by_data.to_sdfg(simplify=True)
    transform(sdfg, how)

    copies = 4 if how == "unroll" else 3
    shapes = {
        str(desc.shape[0]) for name, desc in sdfg.arrays.items() if name.startswith("seed") and desc.shape != (1,)
    }
    assert len(shapes) == copies
    out = np.zeros(4)
    sdfg(ndir=NDIR, out=out)
    assert np.array_equal(out, [sum(range(i, i + n)) for i, n in enumerate(NDIR)])


@pytest.mark.parametrize("how", ["unroll", "front", "back"])
def test_copies_of_an_iterator_sized_iteration_have_their_own_arrays(how):
    sdfg = sized_by_iterator.to_sdfg(simplify=True)
    transform(sdfg, how)

    out = np.zeros(4)
    sdfg(out=out)
    assert np.array_equal(out, [sum(range(i, 2 * i + 2)) for i in range(4)])


def test_an_array_written_in_parts_and_loops_is_each_copys_own():
    sdfg = built_in_parts.to_sdfg(simplify=True)
    transform(sdfg, "unroll")

    out = np.zeros(4)
    sdfg(ndir=NDIR, out=out)
    assert np.array_equal(out, [i * n + sum(range(n)) for i, n in enumerate(NDIR)])


def test_a_value_carried_through_a_resized_array_keeps_the_loop():
    sdfg = dace.SDFG("carried_resize")
    sdfg.add_array("out", [4], dace.float64)
    sdfg.add_symbol("n", dace.int64)
    sdfg.add_transient("seed", ["n"], dace.float64)
    loop = LoopRegion("loop", "i < 4", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    head = loop.add_state("head", is_start_block=True)
    body = loop.add_state("body")
    loop.add_edge(head, body, dace.InterstateEdge(assignments={"n": "i + 2"}))
    read = body.add_access("seed")
    body.add_edge(read, None, body.add_access("out"), None, dace.Memlet("seed[0] -> [i]"))
    write = body.add_tasklet("fill", {}, {"o"}, "o = i")
    body.add_edge(write, "o", body.add_access("seed"), None, dace.Memlet("seed[1]"))

    assert not LoopUnroll.can_be_applied_to(sdfg, loop=loop)
    assert not LoopPeeling.can_be_applied_to(sdfg, loop=loop, options={"count": 1})


def test_a_map_unroll_sizes_each_copy_of_a_scope_container():
    @dace.program
    def scoped(out: dace.float64[3]):
        for i in dace.map[0:3]:
            seed = np.empty(i + 2)
            for j in dace.map[0 : i + 2]:
                seed[j] = j + i
            out[i] = np.sum(seed)

    sdfg = scoped.to_sdfg(simplify=True)
    state, entry = next(
        (s, n)
        for s in sdfg.states()
        for n in s.nodes()
        if isinstance(n, dace.nodes.MapEntry) and s.entry_node(n) is None
    )
    MapUnroll.apply_to(sdfg, map_entry=entry)

    sdfg.validate()
    out = np.zeros(3)
    sdfg(out=out)
    assert np.array_equal(out, [sum(range(i, 2 * i + 2)) for i in range(3)])


def test_an_index_split_keeps_a_loop_that_sizes_a_container_per_iteration():
    sdfg = sized_by_data.to_sdfg(simplify=True)

    assert not LoopPeelingPass()._split_loop_at(sdfg, only_loop(sdfg), 2)


def test_a_write_in_the_first_block_of_the_body_reaches_the_read_in_the_next():
    sdfg = dace.SDFG("write_in_start_block")
    sdfg.add_array("out", [3], dace.float64)
    sdfg.add_transient("seed", ["i + 1"], dace.float64)
    loop = LoopRegion("loop", "i < 3", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    fill = loop.add_state("fill", is_start_block=True)
    use = loop.add_state_after(fill, "use")
    fill.add_mapped_tasklet("fill", {"j": "0:i+1"}, {}, "o = j + i", {"o": dace.Memlet("seed[j]")}, external_edges=True)
    use.add_edge(use.add_access("seed"), None, use.add_access("out"), None, dace.Memlet("seed[i] -> [i]"))
    sdfg.validate()

    assert LoopUnroll.can_be_applied_to(sdfg, loop=loop)
    LoopUnroll.apply_to(sdfg, loop=loop)
    out = np.zeros(3)
    sdfg(out=out)
    assert np.array_equal(out, [0, 2, 4])
