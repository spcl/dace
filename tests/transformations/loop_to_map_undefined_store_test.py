# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``np.empty`` in a loop body gives an array anew in every iteration, whatever the bounds of its stores and reads."""

import types

import numpy as np
import pytest

import dace
from dace import nodes
from dace.transformation.auto.auto_optimize import auto_optimize
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.undefined_stores import DropUndefinedStores, stores_undefined

N, M = dace.symbol("N"), dace.symbol("M")
ROWS, COLUMNS = 16, 40


# Reproducer: spgemm_hash, whose hash table holds no more than its size by the data alone (``used[i] <= size[i]``)
@dace.program
def created_inside(A: dace.float64[N, M], B: dace.float64[N, M], size: dace.int64[N], used: dace.int64[N]):
    for i in range(N):
        table = np.empty((M,), dtype=np.float64)
        for k in range(size[i]):
            table[k] = A[i, k]
        for j in range(used[i]):
            B[i, j] = table[j]


@dace.program
def created_inside_a_branch(A: dace.float64[N, M], B: dace.float64[N, M], size: dace.int64[N], used: dace.int64[N]):
    for i in range(N):
        if size[i] > 3:
            table = np.empty_like(A[i])
            for k in range(size[i]):
                table[k] = A[i, k]
            for j in range(used[i]):
                B[i, j] = table[j]


@dace.program
def created_outside(A: dace.float64[N, M], B: dace.float64[N, M], size: dace.int64[N], used: dace.int64[N]):
    table = np.empty((M,), dtype=np.float64)
    table[:] = 1.0
    for i in range(N):
        for k in range(used[i]):
            table[k] = A[i, k]
        for j in range(size[i]):
            B[i, j] = table[j]


@dace.program
def carried_through_a_copy(A: dace.float64[N, M], B: dace.float64[N, M], size: dace.int64[N], used: dace.int64[N]):
    last = np.zeros((M,), dtype=np.float64)
    for i in range(N):
        table = np.empty((M,), dtype=np.float64)
        table[:] = last
        for k in range(size[i]):
            table[k] = table[k] * 0.5 + A[i, k]
        B[i, :] = table
        last[:] = table


def row_maps(sdfg: dace.SDFG) -> int:
    return sum(isinstance(n, nodes.MapEntry) and n.map.range.size()[0] == N for st in sdfg.states() for n in st.nodes())


def undefined_stores(sdfg: dace.SDFG) -> int:
    return sum(
        stores_undefined(state, n) for sd in sdfg.all_sdfgs_recursive() for state in sd.states() for n in state.nodes()
    )


PROGRAMS = [(created_inside, 1), (created_inside_a_branch, 1), (created_outside, 0), (carried_through_a_copy, 0)]


@pytest.mark.parametrize("reloaded", [False, True])
@pytest.mark.parametrize("program, lifted", PROGRAMS)
def test_only_an_array_created_in_the_loop_body_is_private_without_a_proof(program, lifted, reloaded, tmp_path):
    sdfg = program.to_sdfg(simplify=True)
    if reloaded:
        sdfg.save(str(tmp_path / "program.sdfgz"), compress=True)
        sdfg = dace.SDFG.from_file(str(tmp_path / "program.sdfgz"))
        sdfg.name += "_reloaded"
    canonicalize(sdfg, validate=True, target="cpu")
    assert row_maps(sdfg) == lifted
    assert undefined_stores(sdfg) == 0
    check_values(program, sdfg)


@pytest.mark.parametrize("program, lifted", PROGRAMS)
def test_auto_optimize_keeps_the_values(program, lifted):
    sdfg = program.to_sdfg(simplify=True)
    sdfg.name += "_auto"
    auto_optimize(sdfg, dace.DeviceType.CPU)
    assert undefined_stores(sdfg) == 0
    check_values(program, sdfg)


@pytest.mark.parametrize("simplify", [False, True])
def test_no_generated_code_keeps_the_store(simplify):
    """Without canonicalize the store stays in the graph, simplified or not, until the code is generated."""
    sdfg = created_inside.to_sdfg(simplify=simplify)
    assert undefined_stores(sdfg) == 1
    sdfg.name += f"_plain_{simplify}"
    code = "".join(part.clean_code for part in sdfg.generate_code())
    assert "create_table" not in code
    check_values(created_inside, sdfg)


def test_the_offloading_makes_no_kernel_of_the_store():
    sdfg = created_inside.to_sdfg(simplify=True)
    sdfg.apply_gpu_transformations()
    assert undefined_stores(sdfg) == 0
    assert not any("create_table" in str(n) for n, unused in sdfg.all_nodes_recursive())


@dace.program
def created_outside_a_loop(A: dace.float64[N, M], B: dace.float64[N, M]):
    table = np.empty((N, M), dtype=np.float64)
    for i in range(N):
        table[i, :] = A[i, :] * 2.0
    B[:] = table


def test_an_array_created_outside_every_loop_leaves_the_graph_as_it_was():
    assert undefined_stores(created_outside_a_loop.to_sdfg(simplify=False)) == 0


@dace.program
def created_next_to_an_array_called_out(A: dace.float64[N, M], out: dace.float64[N, M]):
    for i in range(N):
        never_used = np.empty((2 * M,), dtype=np.float64)
        table = np.empty((M,), dtype=np.float64)
        table[:] = A[i] * 2.0
        out[i, :] = table


def test_the_store_takes_no_name_of_the_program_and_an_unused_array_goes():
    sdfg = created_next_to_an_array_called_out.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True, target="cpu")
    assert "never_used" not in sdfg.arrays
    a, out = np.random.default_rng(0).random((ROWS, COLUMNS)), np.zeros((ROWS, COLUMNS))
    sdfg(A=a, out=out, N=ROWS, M=COLUMNS)
    assert np.array_equal(out, 2.0 * a)


def test_dropping_the_store_keeps_the_order_through_it():
    sdfg = dace.SDFG("ordered_undefined_store")
    for name in ("a", "b"):
        sdfg.add_array(name, [4], dace.float64)
    state = sdfg.add_state()
    first, second = state.add_access("a"), state.add_access("b")
    tasklet = state.add_tasklet("create", set(), {"out"}, "", language=dace.Language.CPP, side_effects=False)
    state.add_edge(tasklet, "out", second, None, dace.Memlet("b[0:4]"))
    state.add_nedge(first, tasklet, dace.Memlet())
    state.add_mapped_tasklet(
        "fill", {"i": "0:4"}, {}, "o = 1.0", {"o": dace.Memlet("a[i]")}, external_edges=True, output_nodes={"a": first}
    )
    after = state.add_tasklet("use", {"x"}, {"y"}, "y = x")
    state.add_edge(second, None, after, "x", dace.Memlet("b[1]"))
    state.add_edge(after, "y", state.add_access("a"), None, dace.Memlet("a[0]"))
    assert DropUndefinedStores().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert after in state.bfs_nodes(first)


def check_values(program, sdfg: dace.SDFG) -> None:
    rng = np.random.default_rng(0)
    a, size = rng.random((ROWS, COLUMNS)), rng.integers(0, COLUMNS + 1, ROWS)
    used = rng.integers(0, size + 1)
    names = {**program.f.__globals__, "N": ROWS, "M": COLUMNS}
    expected, b = np.zeros_like(a), np.zeros_like(a)
    types.FunctionType(program.f.__code__, names)(a, expected, size, used)
    sdfg(A=a, B=b, size=size, used=used, N=ROWS, M=COLUMNS)
    assert np.array_equal(b, expected)


@pytest.mark.parametrize("dtype, dropped", [(dace.float64, 1), (dace.opaque("counted"), None)])
def test_a_store_into_an_opaque_container_stays(dtype, dropped):
    """The elements of an opaque type may have a constructor and a destructor, which run only if the array stays."""
    sdfg = dace.SDFG("store_without_contents")
    sdfg.add_transient("t", [8], dtype)
    state = sdfg.add_state()
    state.add_edge(state.add_tasklet("touch", {}, {"o"}, ""), "o", state.add_write("t"), None, dace.Memlet("t[0]"))
    assert DropUndefinedStores().apply_pass(sdfg, {}) == dropped
    assert state.number_of_nodes() == (0 if dropped else 2)


def test_a_dropped_store_nobody_uses_leaves_no_node_that_only_orders_others():
    """``first``, then the store, then an empty tasklet, then ``last``: ``last`` still runs behind ``first``."""
    sdfg = dace.SDFG("store_between_two_others")
    for name in ("a", "b", "t"):
        sdfg.add_array(name, [1], dace.float64, transient=name == "t")
    state = sdfg.add_state()
    first, last = (state.add_tasklet(name, {}, {"o"}, "o = 1.0") for name in ("first", "last"))
    written = [state.add_write(name) for name in "ab"]
    for tasklet, node in zip((first, last), written):
        state.add_edge(tasklet, "o", node, None, dace.Memlet(f"{node.data}[0]"))
    create, order = state.add_tasklet("create", {}, {"o"}, ""), state.add_tasklet("order", {}, {}, "")
    unused = state.add_write("t")
    state.add_edge(create, "o", unused, None, dace.Memlet("t[0]"))
    for earlier, later in ((written[0], create), (unused, order), (order, last)):
        state.add_nedge(earlier, later, dace.Memlet())
    assert DropUndefinedStores().apply_pass(sdfg, {}) == 1
    assert set(state.nodes()) == {first, last, *written}
    assert [edge.src for edge in state.in_edges(last)] == [written[0]]


if __name__ == "__main__":
    pytest.main([__file__])
