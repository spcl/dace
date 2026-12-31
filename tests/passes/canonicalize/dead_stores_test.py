# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The shared dead-store analysis finds every member's candidate, and the pass rewrites them.

The analysis tests build the SDFG the way the member's own test builds it (the same program, the same
simplify-and-lift prefix where the member's test uses one), then call
:func:`element_liveness` and assert the candidate the member rewrites is reported with the
expected fields: ``[]`` for a dead write, ``[whole]`` for a kept one, a narrowed box for a
shrink, and a condition for the guard case. The SDFG is never rewritten there.

The pass tests run :class:`EliminateDeadStores` on the same builders: a dead write goes and the values
hold, a partly live one shrinks to the live rows, a conditionally live one is guarded, a scan store read
only at its last element moves after its loop, and a second run finds nothing left to do.
"""

from unittest import mock

import numpy as np
import pytest

import dace
from dace import subsets
from dace.libraries.blas.nodes.einsum import Einsum
from dace.libraries.standard.nodes.fill import FillLibraryNode
from dace.libraries.standard.nodes.reduce import Reduce
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, LoopRegion
from dace.transformation.passes.canonicalize import dead_stores
from dace.transformation.passes.canonicalize.dead_stores import (
    EliminateDeadStores,
    element_liveness,
    is_transient_array,
    peeled_edges,
    scan_sink_stores,
)
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.parallelization.parallelize_loops import ParallelizeLoops
from dace.transformation.passes.simplify import SimplifyPass

N = dace.symbol("N")
M = dace.symbol("M")
K = dace.symbol("K")


def entries_of(sdfg: dace.SDFG, container: str):
    """Every liveness row reported for ``container``."""
    return [found for found in element_liveness(sdfg) if found.container == container]


def dead_of(sdfg: dace.SDFG, container: str):
    """The reported writes of ``container`` no read observes."""
    return [found for found in entries_of(sdfg, container) if not found.live]


def whole_of(sdfg: dace.SDFG, container: str) -> subsets.Range:
    """The whole-container box the analysis reports for a kept write."""
    for sd in sdfg.all_sdfgs_recursive():
        if container in sd.arrays:
            return subsets.Range.from_array(sd.arrays[container])
    raise KeyError(container)


def assert_all_live(sdfg: dace.SDFG, container: str):
    """Every reported write of ``container`` stays whole and unguarded."""
    whole = whole_of(sdfg, container)
    rows = entries_of(sdfg, container)
    assert rows, container
    for found in rows:
        assert found.live == [whole] and found.guard is None, (container, found.live, found.guard)


@dace.program
def overwritten_by_two_writes(a: dace.float64[N], b: dace.float64[N]):
    tmp = np.empty(N)
    tmp[:] = a * 3
    tmp[1:] = a[1:] + 1
    tmp[0] = 7.0
    b[:] = tmp


@dace.program
def overwritten_but_a_prefix(a: dace.float64[N], b: dace.float64[N]):
    tmp = np.empty(N)
    tmp[:] = a * 3
    tmp[1:] = a[1:] + 1
    b[:] = tmp


@dace.program
def read_in_between(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N]):
    tmp = np.empty(N)
    tmp[:] = a * 3
    c[:] = tmp
    tmp[:] = a + 1
    b[:] = tmp


@dace.program
def accumulated(a: dace.float64[N], b: dace.float64[N]):
    tmp = np.empty(N)
    tmp[:] = a * 3
    tmp[:] += a
    b[:] = tmp


@dace.program
def seeded_row_sum(x: dace.float64[N, N], out: dace.float64[N, N]):
    sm = np.empty((N,), np.float64)
    for i in range(N):
        sm[i] = 1.0
        for j in range(N):
            sm[i] = sm[i] + x[i, j]
    for i in range(N):
        for j in range(N):
            out[i, j] = x[i, j] / sm[i]


def simplified(program) -> dace.SDFG:
    """The program's SDFG after the simplification the member tests run before the member."""
    sdfg = program.to_sdfg()
    SimplifyPass().apply_pass(sdfg, {})
    return sdfg


def test_covered_write_is_dead_and_covering_writes_stay():
    sdfg = simplified(overwritten_by_two_writes)
    dead = dead_of(sdfg, "tmp")
    assert len(dead) == 1
    assert len(entries_of(sdfg, "tmp")) == 3
    live = [found for found in entries_of(sdfg, "tmp") if found.live]
    assert len(live) == 2
    for found in live:
        assert found.live == [whole_of(sdfg, "tmp")] and found.guard is None


def test_partly_covered_write_stays():
    assert_all_live(simplified(overwritten_but_a_prefix), "tmp")


def test_write_read_before_the_overwrite_stays():
    assert_all_live(simplified(read_in_between), "tmp")


def test_accumulating_write_stays():
    # The covering store is a WCR read-modify-write: a WCR write reads its destination, so it is
    # never dead, and nothing it covers is dead through it either.
    assert_all_live(simplified(accumulated), "tmp")


def test_reduce_seed_stays():
    # The Reduce without identity folds onto the seed with no edge saying so; the analysis refuses
    # the seed like the member does.
    assert_all_live(simplified(seeded_row_sum), "sm")


def zeroed_then_reduced() -> dace.SDFG:
    """``sm[i, k] = 0`` as a map, then in the same state a map over ``i`` around a map over ``k`` of Reduces without
    identity, each folding ``x[i, k, :]`` onto ``sm[i, k]``, then ``out = x / sm``: canonicalization's form of sdpa's
    softmax denominator. The outer map's memlet ``sm[i, 0:K]`` stores every element of ``sm`` once, but each Reduce
    reads its element first, so the zeroing map is live."""
    sdfg = dace.SDFG("zeroed_then_reduced")
    sdfg.add_array("x", [N, K, M], dace.float64)
    sdfg.add_array("out", [N, K, M], dace.float64)
    sdfg.add_transient("sm", [N, K], dace.float64)
    state = sdfg.add_state()
    zeroed = state.add_access("sm")
    state.add_mapped_tasklet(
        "zero",
        {"i": "0:N", "k": "0:K"},
        {},
        "o = 0.0",
        {"o": dace.Memlet("sm[i, k]")},
        output_nodes={"sm": zeroed},
        external_edges=True,
    )
    x = state.add_read("x")
    state.add_nedge(zeroed, x, dace.Memlet())
    summed = state.add_access("sm")
    rows_entry, rows_exit = state.add_map("rows", {"i": "0:N"})
    cols_entry, cols_exit = state.add_map("cols", {"k": "0:K"})
    reduce = Reduce("row_sum", "lambda a, b: a + b", axes=None, identity=None)
    state.add_node(reduce)
    state.add_memlet_path(x, rows_entry, cols_entry, reduce, dst_conn="_in", memlet=dace.Memlet("x[i, k, 0:M]"))
    state.add_memlet_path(reduce, cols_exit, rows_exit, summed, src_conn="_out", memlet=dace.Memlet("sm[i, k]"))
    state.add_mapped_tasklet(
        "divide",
        {"i": "0:N", "k": "0:K", "j": "0:M"},
        {"a": dace.Memlet("x[i, k, j]"), "s": dace.Memlet("sm[i, k]")},
        "b = a / s",
        {"b": dace.Memlet("out[i, k, j]")},
        input_nodes={"x": x, "sm": summed},
        external_edges=True,
    )
    sdfg.validate()
    return sdfg


def test_zeroing_map_before_a_reduce_without_identity_stays():
    # The Reduce map covers every element of sm, yet each Reduce folds onto the zero there: the zeroing map is live.
    sdfg = zeroed_then_reduced()
    assert_all_live(sdfg, "sm")

    EliminateDeadStores(peel=False).apply_pass(sdfg, {})

    writes = [
        edge
        for state in sdfg.states()
        for node in state.data_nodes()
        if node.data == "sm"
        for edge in state.in_edges(node)
        if not edge.data.is_empty()
    ]
    assert len(writes) == 2
    x = np.random.default_rng(0).random((5, 2, 3))
    out = np.zeros_like(x)
    sdfg(x=x, out=out, N=5, K=2, M=3)
    assert np.allclose(out, x / x.sum(axis=2, keepdims=True))


def adding_product(state: dace.SDFGState, a: dace.nodes.Node, b: dace.nodes.Node, scopes: tuple, out) -> None:
    """``c[i, k] += a[i] @ b[k]`` as one Einsum with ``beta = 1``, inside the map ``scopes`` if there are any."""
    product = Einsum("product")
    product.einsum_str, product.beta = "xy,yz->xz", 1
    state.add_node(product)
    entries, exits = [entry for entry, unused_exit in scopes], [leave for unused_entry, leave in reversed(scopes)]
    for source, conn, index in ((a, "_a", "i"), (b, "_b", "k")):
        product.add_in_connector(conn)
        memlet = dace.Memlet(f"{source.data}[{index}, 0:M, 0:M]")
        state.add_memlet_path(source, *entries, product, dst_conn=conn, memlet=memlet)
    product.add_out_connector("_out")
    state.add_memlet_path(product, *exits, out, src_conn="_out", memlet=dace.Memlet("c[i, k, 0:M, 0:M]"))


def zeroed_then_adding_products(loop: bool) -> dace.SDFG:
    """``c = 0``, then ``c[i, k] += a[i] @ b[k]`` in two nested maps, then ``out = c``. With ``loop``, all but the fill
    runs ``T`` times, so ``c`` grows from one iteration to the next."""
    sdfg = dace.SDFG(f"zeroed_then_adding_products_{'loop' if loop else 'once'}")
    sdfg.add_symbol("T", dace.int64)
    sdfg.add_array("a", [N, M, M], dace.float64)
    sdfg.add_array("b", [K, M, M], dace.float64)
    sdfg.add_array("out", [N, K, M, M], dace.float64)
    sdfg.add_transient("c", [N, K, M, M], dace.float64)
    zero = sdfg.add_state("zero", is_start_block=True)
    ranges = {"i": "0:N", "k": "0:K", "x": "0:M", "z": "0:M"}
    zero.add_mapped_tasklet("zero", ranges, {}, "o = 0.0", {"o": dace.Memlet("c[i, k, x, z]")}, external_edges=True)
    region = sdfg
    if loop:
        region = LoopRegion("times", "t < T", "t", "t = 0", "t = t + 1")
        sdfg.add_node(region)
        sdfg.add_edge(zero, region, dace.InterstateEdge())
    products = region.add_state("products", is_start_block=loop)
    copy = region.add_state("copy")
    region.add_edge(products, copy, dace.InterstateEdge())
    if not loop:
        sdfg.add_edge(zero, products, dace.InterstateEdge())
    scopes = (products.add_map("rows", {"i": "0:N"}), products.add_map("columns", {"k": "0:K"}))
    adding_product(products, products.add_read("a"), products.add_read("b"), scopes, products.add_write("c"))
    copy.add_nedge(copy.add_read("c"), copy.add_write("out"), sdfg.make_array_memlet("c"))
    sdfg.validate()
    return sdfg


@pytest.mark.parametrize("loop", [False, True])
def test_a_fill_that_nested_products_add_to_stays(loop):
    """cp2k_density_matrix_trs4: a product with a nonzero ``beta`` reads what it writes, which no memlet says. The fill
    before two nested maps of them was taken for overwritten, and they added to what the heap held."""
    sdfg = zeroed_then_adding_products(loop)
    assert_all_live(sdfg, "c")
    EliminateDeadStores(peel=False).apply_pass(sdfg, {})
    entries = [n for n, unused_state in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry)]
    assert sorted(entry.map.label for entry in entries) == ["columns", "rows", "zero_map"]
    rng = np.random.default_rng(0)
    a, b, out = rng.random((5, 3, 3)), rng.random((4, 3, 3)), np.zeros((5, 4, 3, 3))
    sdfg(a=a, b=b, out=out, N=5, K=4, M=3, T=3)
    assert np.allclose(out, (3 if loop else 1) * np.einsum("ixy,kyz->ikxz", a, b))


def scope_overwritten() -> dace.SDFG:
    """Two map-body writes through the body exit, the later covering the earlier (module docstring)."""
    sdfg = dace.SDFG("scope_overwritten")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [N, 4], dace.float64)
    sdfg.add_array("b", [N, 4], dace.float64)
    sdfg.add_transient("t", [4], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("outer", {"i": "0:N"})
    source = state.add_read("a")
    first = state.add_tasklet("first", {"x"}, {"y"}, "y = x * 2")
    state.add_memlet_path(source, entry, first, dst_conn="x", memlet=dace.Memlet("a[i, 0:4]"))
    state.add_memlet_path(first, exit_node, src_conn="y", dst_conn="IN_y", memlet=dace.Memlet("t[0:3]"))
    second = state.add_tasklet("second", {"x"}, {"z"}, "z = x + 1")
    state.add_memlet_path(source, entry, second, dst_conn="x", memlet=dace.Memlet("a[i, 0:4]"))
    state.add_memlet_path(second, exit_node, src_conn="z", dst_conn="IN_y", memlet=dace.Memlet("t[0:3]"))
    state.add_nedge(first, second, dace.Memlet())
    stored = state.add_access("t")
    state.add_memlet_path(exit_node, stored, src_conn="OUT_y", memlet=dace.Memlet("t[0:3]"))
    reader = state.add_tasklet("reader", {"x"}, {"y"}, "y = x")
    state.add_memlet_path(stored, reader, dst_conn="x", memlet=dace.Memlet("t[0:3]"))
    state.add_memlet_path(reader, state.add_write("b"), src_conn="y", memlet=dace.Memlet("b[i, 0:4]"))
    sdfg.validate()
    return sdfg


def test_map_body_write_covered_in_scope_is_dead():
    sdfg = scope_overwritten()
    dead = dead_of(sdfg, "t")
    assert len(dead) == 1
    assert dead[0].guard is None


def zeroed_then_written(index: str = "i", map_range: str = "0:N", read_back: bool = False) -> dace.SDFG:
    """``tmp = 0; tmp[index] = b[i] (+ tmp[i]) for i in map_range; out = tmp`` in one state."""
    sdfg = dace.SDFG(f"zeroed_then_written_{abs(hash((index, map_range, read_back)))}")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("b", [N], dace.float64)
    sdfg.add_array("idx", [N], dace.int64)
    sdfg.add_array("out", [N], dace.float64)
    sdfg.add_transient("tmp", [N], dace.float64)
    state = sdfg.add_state()
    zeroed = state.add_access("tmp")
    fill = FillLibraryNode("memset_tmp", value=0)
    state.add_node(fill)
    state.add_edge(fill, FillLibraryNode.OUTPUT_CONNECTOR_NAME, zeroed, None, dace.Memlet("tmp[0:N]"))
    first = state.add_read("b")
    state.add_nedge(zeroed, first, dace.Memlet())
    written = state.add_access("tmp")
    inputs = {"__b": dace.Memlet("b[i]")}
    code = "__t = __b"
    if read_back:
        inputs["__old"] = dace.Memlet("tmp[i]")
        code = "__t = __b + __old"
    if index != "i":
        inputs["__k"] = dace.Memlet("idx[i]")
    state.add_mapped_tasklet(
        "write",
        {"i": map_range},
        inputs,
        code,
        {"__t": dace.Memlet(f"tmp[{index}]")},
        input_nodes={"b": first, **({"tmp": zeroed} if read_back else {})},
        output_nodes={"tmp": written},
        external_edges=True,
    )
    state.add_nedge(written, state.add_write("out"), dace.Memlet("tmp[0:N]"))
    return sdfg


def test_overwritten_fill_is_dead():
    sdfg = zeroed_then_written()
    dead = dead_of(sdfg, "tmp")
    assert len(dead) == 1
    assert isinstance(dead[0].write.src, FillLibraryNode)


def test_fill_kept_when_the_map_misses_elements():
    assert_all_live(zeroed_then_written(map_range="1:N"), "tmp")


def test_fill_kept_under_an_indirect_write():
    assert_all_live(zeroed_then_written(index="__k"), "tmp")


def one_element_stored_per_row() -> dace.SDFG:
    """``x = zeros(8, 4); x[i, idx[i]] = v[i]; out = x``; the store's subset is the row, its volume one element."""
    sdfg = dace.SDFG("one_element_stored_per_row")
    sdfg.add_array("idx", [8], dace.int64)
    sdfg.add_array("v", [8], dace.float64)
    sdfg.add_array("out", [8, 4], dace.float64)
    sdfg.add_transient("x", [8, 4], dace.float64)
    fill = sdfg.add_state("fill", is_start_block=True)
    fill.add_mapped_tasklet(
        "zero", {"r": "0:8", "c": "0:4"}, {}, "o = 0.0", {"o": dace.Memlet("x[r, c]")}, external_edges=True
    )
    store = sdfg.add_state_after(fill, "store")
    entry, exit_node = store.add_map("rows", {"i": "0:8"})
    writer = store.add_tasklet("put", {"k", "a"}, {"row_out"}, "row_out[k] = a")
    store.add_memlet_path(store.add_read("idx"), entry, writer, dst_conn="k", memlet=dace.Memlet("idx[i]"))
    store.add_memlet_path(store.add_read("v"), entry, writer, dst_conn="a", memlet=dace.Memlet("v[i]"))
    row = dace.Memlet("x[i, 0:4]", volume=1)
    store.add_memlet_path(writer, exit_node, store.add_write("x"), src_conn="row_out", memlet=row)
    read = sdfg.add_state_after(store, "read")
    read.add_nedge(read.add_read("x"), read.add_write("out"), dace.Memlet("x[0:8, 0:4]"))
    sdfg.validate()
    return sdfg


def test_a_fill_stays_when_each_row_gets_one_element():
    sdfg = one_element_stored_per_row()
    EliminateDeadStores().apply_pass(sdfg, {})
    idx, v, out = np.arange(8) % 4, np.arange(8) + 1.0, np.full((8, 4), 7.0)
    expected = np.zeros((8, 4))
    expected[np.arange(8), idx] = v
    sdfg(idx=idx, v=v, out=out)
    assert np.array_equal(out, expected), out


def test_a_nest_that_stores_one_element_of_its_output_does_not_cover_it():
    for volume, covers in ((1, False), (4, True)):
        body = dace.SDFG("row")
        body.add_array("row", [4], dace.float64)
        inner = body.add_state()
        put = inner.add_tasklet("put", {}, {"row_out"}, "row_out[2] = 1.0")
        inner.add_edge(put, "row_out", inner.add_write("row"), None, dace.Memlet("row[0:4]", volume=volume))
        outer = dace.SDFG("outer")
        outer.add_array("a", [4], dace.float64)
        state = outer.add_state()
        nest = state.add_nested_sdfg(body, {}, {"row"})
        leaf = state.add_edge(nest, "row", state.add_write("a"), None, dace.Memlet("a[0:4]"))
        assert dead_stores.nested_store_covers(state, leaf) is covers, volume


def test_fill_kept_when_the_map_reads_it():
    # The map reads the fill through a WCR-free read: the fill is observed.
    assert_all_live(zeroed_then_written(read_back=True), "tmp")


def dump_row_sdfg(read_rows: str = "0:N", second_row=None) -> dace.SDFG:
    """``sink = zeros(N + 1, 4); sink[0:N] = c; sink[pos[i]] += v[i]; c = sink[read_rows]``."""
    sdfg = dace.SDFG(f"dump_row_{read_rows}_{second_row is None}".replace(":", "_").replace(" ", "").replace("+", "p"))
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_array("pos", [M], dace.int64)
    sdfg.add_array("v", [M, 4], dace.float64)
    sdfg.add_array("c", [N + 1, 4], dace.float64)
    sdfg.add_transient("sink", [N + 1, 4], dace.float64)
    state = sdfg.add_state("init", is_start_block=True)
    state.add_mapped_tasklet(
        "dump_fill", {"t": "0:4"}, {}, "o = 0.0", {"o": dace.Memlet("sink[N, t]")}, external_edges=True
    )
    state.add_nedge(state.add_read("c"), state.add_write("sink"), dace.Memlet("c[0:N, 0:4] -> [0:N, 0:4]"))
    body = dace.SDFG("scatter_body")
    for name in ("i", "M", "N"):
        body.add_symbol(name, dace.int64)
    body.add_array("p", [M], dace.int64)
    body.add_array("vv", [M, 4], dace.float64)
    body.add_array("s", [N + 1, 4], dace.float64)
    read = body.add_state("read", is_start_block=True)
    store = body.add_state("store")
    body.add_edge(read, store, dace.InterstateEdge(assignments={"r": "p[i]"}))
    entry, exit_node = store.add_map("cols", {"t": "0:4"})
    tasklet = store.add_tasklet("add", {"a"}, {"b"}, "b = a")
    store.add_memlet_path(store.add_read("vv"), entry, tasklet, dst_conn="a", memlet=dace.Memlet("vv[i, t]"))
    store.add_memlet_path(
        tasklet, exit_node, store.add_write("s"), src_conn="b", memlet=dace.Memlet("s[r, t]", wcr="lambda x, y: x + y")
    )
    if second_row is not None:
        second = store.add_tasklet("put", {}, {"b"}, "b = 1.0")
        store.add_edge(second, "b", store.add_write("s"), None, dace.Memlet(f"s[{second_row}, 0]"))
    state = sdfg.add_state_after(state, "scatter")
    outer_entry, outer_exit = state.add_map("scatter", {"i": "0:M"})
    nested = state.add_nested_sdfg(body, {"p", "vv"}, {"s"}, symbol_mapping={"i": "i", "M": "M", "N": "N"})
    state.add_memlet_path(state.add_read("pos"), outer_entry, nested, dst_conn="p", memlet=dace.Memlet("pos[0:M]"))
    state.add_memlet_path(state.add_read("v"), outer_entry, nested, dst_conn="vv", memlet=dace.Memlet("v[0:M, 0:4]"))
    state.add_memlet_path(
        nested,
        outer_exit,
        state.add_write("sink"),
        src_conn="s",
        memlet=dace.Memlet("sink[0:N + 1, 0:4]", wcr="lambda x, y: x + y", dynamic=True),
    )
    state = sdfg.add_state_after(state, "back")
    copy = f"sink[{read_rows}, 0:4] -> [{read_rows}, 0:4]"
    state.add_nedge(state.add_read("sink"), state.add_write("c"), dace.Memlet(copy))
    sdfg.validate()
    return sdfg


def test_dump_row_fill_is_dead_and_store_is_guarded():
    sdfg = dump_row_sdfg()
    assert len(dead_of(sdfg, "sink")) == 1
    guarded = [found for found in element_liveness(sdfg) if found.guard is not None]
    assert len(guarded) == 1
    assert guarded[0].container == "s"
    assert guarded[0].live and "r" in str(guarded[0].live[0])


def test_dump_row_read_keeps_every_write():
    sdfg = dump_row_sdfg("0:N + 1")
    assert not [found for found in element_liveness(sdfg) if not found.live or found.guard is not None]


def fill_then_read(fill: str, read: str) -> dace.SDFG:
    """``sink[fill] = 1`` over a map, then ``c[read] = sink[read]``."""
    sdfg = dace.SDFG("rows_affine")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("c", [N + 1, 4], dace.float64)
    sdfg.add_transient("sink", [N + 1, 4], dace.float64)
    state = sdfg.add_state("fill", is_start_block=True)
    state.add_mapped_tasklet(
        "ones", {"i": "0:N", "t": "0:4"}, {}, "o = 1.0", {"o": dace.Memlet(f"sink[{fill}, t]")}, external_edges=True
    )
    state = sdfg.add_state_after(state, "back")
    state.add_nedge(state.add_read("sink"), state.add_write("c"), dace.Memlet(f"sink[{read}, 0:4] -> [{read}, 0:4]"))
    sdfg.validate()
    return sdfg


def test_affine_row_map_shrinks_to_the_live_rows():
    sdfg = fill_then_read("i + 1", "2:N")
    rows = entries_of(sdfg, "sink")
    assert len(rows) == 1
    assert rows[0].live != [whole_of(sdfg, "sink")] and rows[0].guard is None


def test_rows_all_read_keep_the_write():
    assert_all_live(fill_then_read("i", "0:N"), "sink")


@dace.program
def two_scans_last(a: dace.float64[N], b: dace.float64[N], out: dace.float64[2]):
    first_scan = np.zeros(N, dtype=np.float64)
    second_scan = np.zeros(N, dtype=np.float64)
    first_acc = 0.0
    second_acc = 0.0
    for i in range(N):
        first_acc = first_acc + a[i] * a[i]
        second_acc = second_acc + a[i] * b[i]
        first_scan[i] = first_acc
        second_scan[i] = second_acc
    out[0] = first_scan[N - 1]
    out[1] = second_scan[N - 1]


@dace.program
def scan_middle_read(a: dace.float64[N], out: dace.float64[2]):
    scan = np.zeros(N, dtype=np.float64)
    acc = 0.0
    for i in range(N):
        acc = acc + a[i]
        scan[i] = acc
    out[0] = scan[N - 1]
    out[1] = scan[N // 2]


def test_scan_store_is_live_only_at_its_last_element():
    sdfg = two_scans_last.to_sdfg(simplify=True)
    for container in ("first_scan", "second_scan"):
        stores = [found for found in entries_of(sdfg, container) if isinstance(found.write.src, dace.nodes.Tasklet)]
        assert len(stores) == 1
        assert len(stores[0].live) == 1 and str(stores[0].live[0]) == "N - 1"
        assert stores[0].guard is None


def test_scan_read_in_the_middle_keeps_every_store():
    sdfg = scan_middle_read.to_sdfg(simplify=True)
    assert_all_live(sdfg, "scan")


@dace.program
def carried_into_arguments(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N], d: dace.float64[N]):
    for i in range(N - 1):
        a[i] = b[i] + c[i] * d[i]
        b[i] = c[i] + b[i]
        a[i + 1] = b[i] + a[i + 1] * d[i]


def test_carried_store_into_arguments_is_dead():
    # The peel case kills stores into program arguments: the killed edge is reported dead.
    sdfg = carried_into_arguments.to_sdfg(simplify=False)
    dead = [found for found in element_liveness(sdfg) if not found.live]
    assert len(dead) == 1
    assert dead[0].container == "a" and dead[0].guard is None


def test_only_transients_are_reported_and_ordering_edges_are_not():
    for sdfg in (
        simplified(overwritten_by_two_writes),
        zeroed_then_written(),
        dump_row_sdfg(),
        carried_into_arguments.to_sdfg(simplify=False),
    ):
        killed: dict[int, bool] = {}
        for sd in sdfg.all_sdfgs_recursive():
            killed.update(peeled_edges(sd))
        for found in element_liveness(sdfg):
            assert not found.write.data.is_empty()
            owner = next(sd for sd in sdfg.all_sdfgs_recursive() if found.container in sd.arrays)
            if owner is sdfg and not is_transient_array(owner, found.container):
                # A peel-killed store into a program argument.
                assert id(found.write) in killed
            # A nested interface array (like the scatter body's ``s``) is reported together with the
            # transient outer container it carries.


def map_range(sdfg: dace.SDFG) -> str:
    """The range of the one map of ``sdfg``."""
    return next(str(node.map.range) for node, _ in sdfg.all_nodes_recursive() if isinstance(node, nodes.MapEntry))


def test_covered_write_is_removed_and_values_hold():
    sdfg = simplified(overwritten_by_two_writes)
    assert EliminateDeadStores().apply_pass(sdfg, {}) is not None
    assert not dead_of(sdfg, "tmp")
    assert EliminateDeadStores().apply_pass(sdfg, {}) is None
    a = np.arange(6.0)
    b = np.zeros(6)
    sdfg(a=a, b=b, N=6)
    expected = a + 1
    expected[0] = 7.0
    assert np.allclose(b, expected)


def test_map_body_write_covered_in_scope_is_removed():
    sdfg = scope_overwritten()
    assert EliminateDeadStores().apply_pass(sdfg, {}) is not None
    assert not dead_of(sdfg, "t")
    assert EliminateDeadStores().apply_pass(sdfg, {}) is None


def test_overwritten_fill_is_removed_and_values_hold():
    sdfg = zeroed_then_written()
    assert EliminateDeadStores().apply_pass(sdfg, {}) is not None
    assert not dead_of(sdfg, "tmp")
    assert EliminateDeadStores().apply_pass(sdfg, {}) is None
    n = 6
    b = np.arange(float(n))
    out = np.zeros(n)
    sdfg(b=b, idx=np.zeros(n, dtype=np.int64), out=out, N=n)
    assert np.allclose(out, b)


def test_dump_row_fill_is_removed_and_store_is_guarded():
    sdfg = dump_row_sdfg()
    assert EliminateDeadStores().apply_pass(sdfg, {}) is not None
    assert not dead_of(sdfg, "sink")
    assert not dead_of(sdfg, "s")
    body = next(nested.sdfg for nested, _ in sdfg.all_nodes_recursive() if isinstance(nested, nodes.NestedSDFG))
    blocks = [block for block in body.nodes() if isinstance(block, ConditionalBlock)]
    assert len(blocks) == 1 and "r" in blocks[0].branches[0][0].as_string
    assert EliminateDeadStores().apply_pass(sdfg, {}) is None
    n, m = 7, 40
    rng = np.random.default_rng(3)
    pos = rng.integers(0, n + 1, m).astype(np.int64)
    v = rng.random((m, 4))
    gave = rng.random((n + 1, 4))
    c = gave.copy()
    sink = np.zeros((n + 1, 4))
    sink[:n] = gave[:n]
    np.add.at(sink, pos, v)
    want = gave.copy()
    want[:n] = sink[:n]
    sdfg(pos=pos, v=v, c=c, N=n, M=m)
    assert np.allclose(c, want)


def test_affine_row_map_shrinks_and_values_hold():
    sdfg = fill_then_read("i + 1", "2:N")
    assert EliminateDeadStores().apply_pass(sdfg, {}) == 1
    assert map_range(sdfg) == "1:N - 1, 0:4"
    assert EliminateDeadStores().apply_pass(sdfg, {}) is None
    n = 6
    c = np.zeros((n + 1, 4))
    sdfg(c=c, N=n)
    assert np.allclose(c[2:n], 1.0) and np.allclose(c[:2], 0.0) and np.allclose(c[n], 0.0)


def test_scan_store_moves_after_the_loop_and_values_hold():
    sdfg = two_scans_last.to_sdfg(simplify=True)
    assert EliminateDeadStores().apply_pass(sdfg, {}) is not None
    assert not dead_of(sdfg, "first_scan")
    assert not dead_of(sdfg, "second_scan")
    assert EliminateDeadStores().apply_pass(sdfg, {}) is None
    a = np.arange(1.0, 6.0)
    b = np.arange(6.0, 1.0, -1.0)
    out = np.zeros(2)
    sdfg(a=a, b=b, out=out, N=5)
    assert np.allclose(out, [(a * a).sum(), (a * b).sum()])


# Reproducer (never remove): the search reported a scan store that the rewrite then refused, because its loop may be
# empty and leaves over a conditional edge (review finding dead-stores-4)
def test_a_scan_store_behind_a_conditional_exit_is_not_reported_as_sinkable():
    sdfg = two_scans_last.to_sdfg(simplify=True)
    (loop,) = [region for region in sdfg.all_control_flow_regions() if isinstance(region, LoopRegion)]
    assert len(scan_sink_stores(sdfg)) == 2
    (leaving,) = loop.parent_graph.out_edges(loop)
    leaving.data.condition = dace.properties.CodeBlock("N > 3")
    assert scan_sink_stores(sdfg) == {}


@dace.program
def peel_transient(b: dace.float64[N], c: dace.float64[N], d: dace.float64[N], out: dace.float64[N]):
    tmp = np.zeros(N)
    for i in range(N - 1):
        tmp[i] = b[i] + c[i] * d[i]
        tmp[i + 1] = b[i] + tmp[i + 1] * d[i]
    out[:] = tmp


def test_loop_carried_argument_store_peels_and_transient_stays():
    # The peel case kills stores into program arguments (find_killed_store marks every transient
    # ambiguous, so the transient loop stays alone); peel=False keeps the argument store too.
    for peel in (True, False):
        sdfg = peel_transient.to_sdfg(simplify=False)
        before = sdfg.to_json()
        assert EliminateDeadStores(peel=peel).apply_pass(sdfg, {}) is None
        assert sdfg.to_json() == before
    sdfg = carried_into_arguments.to_sdfg(simplify=False)
    before = sdfg.to_json()
    assert EliminateDeadStores(peel=False).apply_pass(sdfg, {}) is None
    assert sdfg.to_json() == before
    sdfg = carried_into_arguments.to_sdfg(simplify=False)
    assert EliminateDeadStores(peel=True).apply_pass(sdfg, {}) == 1
    n = 51
    rng = np.random.default_rng(4)
    a0, b0, c0, d0 = (rng.random(n) for arg in range(4))
    want_a, want_b = a0.copy(), b0.copy()
    for i in range(n - 1):
        want_a[i] = want_b[i] + c0[i] * d0[i]
        want_b[i] = c0[i] + want_b[i]
        want_a[i + 1] = want_b[i] + want_a[i + 1] * d0[i]
    got_a, got_b, got_c, got_d = a0.copy(), b0.copy(), c0.copy(), d0.copy()
    sdfg(a=got_a, b=got_b, c=got_c, d=got_d, N=n)
    assert np.allclose(got_a, want_a) and np.allclose(got_b, want_b)


def overwritten_copies(count: int) -> dace.SDFG:
    """``t = a; t = b; out = t`` for ``count`` transients in one state: every first copy is dead."""
    sdfg = dace.SDFG("overwritten_copies")
    for name in ("a", "b", "out"):
        sdfg.add_array(name, [count, 4], dace.float64)
    state = sdfg.add_state()
    for row in range(count):
        name, _ = sdfg.add_transient(f"t{row}", [4], dace.float64)
        first, second = state.add_access(name), state.add_access(name)
        state.add_nedge(state.add_read("a"), first, dace.Memlet(f"a[{row}, 0:4] -> [0:4]"))
        state.add_nedge(first, second, dace.Memlet())
        state.add_nedge(state.add_read("b"), second, dace.Memlet(f"b[{row}, 0:4] -> [0:4]"))
        state.add_nedge(second, state.add_write("out"), dace.Memlet(f"{name}[0:4] -> [{row}, 0:4]"))
    return sdfg


def test_the_dead_writes_of_one_analysis_go_together():
    sdfg = overwritten_copies(5)
    assert len([found for found in element_liveness(sdfg) if not found.live]) == 5
    with mock.patch.object(dead_stores, "element_liveness", autospec=True, side_effect=element_liveness) as analyses:
        assert EliminateDeadStores().apply_pass(sdfg, {}) == 5
    assert analyses.call_count == 2
    a, b, out = np.zeros((5, 4)), np.random.rand(5, 4), np.zeros((5, 4))
    sdfg(a=a, b=b, out=out)
    assert np.array_equal(out, b)


def unread_copy_chain() -> dace.SDFG:
    """``t1 = 3; t2 = t1; t3 = t2`` with nothing reading ``t3``: only DeadDataflowElimination observes it."""
    sdfg = dace.SDFG("unread_copy_chain")
    for name in ("t1", "t2", "t3"):
        sdfg.add_transient(name, [4], dace.float64)
    state = sdfg.add_state()
    fill = FillLibraryNode("memset_t1", value=3)
    state.add_node(fill)
    first = state.add_access("t1")
    state.add_edge(fill, FillLibraryNode.OUTPUT_CONNECTOR_NAME, first, None, dace.Memlet("t1[0:4]"))
    second = state.add_access("t2")
    state.add_nedge(first, second, dace.Memlet("t1[0:4] -> [0:4]"))
    third = state.add_access("t3")
    state.add_nedge(second, third, dace.Memlet("t2[0:4] -> [0:4]"))
    sdfg.validate()
    return sdfg


def test_dead_dataflow_result_is_counted_not_added_as_a_dict():
    # DeadDataflowElimination reports a per-state dict; the final count must sum it, never add the dict.
    sdfg = unread_copy_chain()
    assert EliminateDeadStores().apply_pass(sdfg, {}) is not None
    assert EliminateDeadStores().apply_pass(sdfg, {}) is None


# Reproducer: dead_stores: analyse each nested parent once per sweep in scan_sink_stores (617c21235a)
def test_scan_sink_stores_analyses_the_parent_once_for_many_outputs():
    outer, inner = dace.SDFG("outer"), dace.SDFG("inner")
    outputs = [f"c{k}" for k in range(5)]
    state = outer.add_state("o")
    inner_state = inner.add_state("i")
    for name in outputs:
        inner.add_array(name, [8], dace.float64)
        outer.add_transient(f"p_{name}", [8], dace.float64)
        task = inner_state.add_tasklet(f"t_{name}", {}, {"o"}, "o = 1")
        inner_state.add_edge(task, "o", inner_state.add_write(name), None, dace.Memlet(f"{name}[0]"))
    nested = state.add_nested_sdfg(inner, set(), set(outputs))
    for name in outputs:
        state.add_edge(nested, name, state.add_write(f"p_{name}"), None, dace.Memlet(f"p_{name}[0:8]"))

    with mock.patch.object(
        dead_stores, "control_flow_reads", autospec=True, side_effect=dead_stores.control_flow_reads
    ) as reads:
        scan_sink_stores(inner)

    # Once for ``inner`` itself and once for the parent all five outputs share
    assert reads.call_count == 2


def test_the_liveness_reads_the_control_flow_of_each_sdfg_once():
    """Two nests share their parent; the analysis of one is kept for the other and for the parent itself."""
    outer = dace.SDFG("outer_of_two")
    state = outer.add_state("o")
    outer.add_transient("kept", [8], dace.float64)
    state.add_edge(
        state.add_tasklet("t", {}, {"o"}, "o = 1"), "o", state.add_write("kept"), None, dace.Memlet("kept[0]")
    )
    for name in ("c", "d"):
        inner = dace.SDFG(f"inner_{name}")
        inner.add_array(name, [8], dace.float64)
        inner_state = inner.add_state("i")
        task = inner_state.add_tasklet("t", {}, {"o"}, "o = 1")
        inner_state.add_edge(task, "o", inner_state.add_write(name), None, dace.Memlet(f"{name}[0]"))
        outer.add_transient(f"p_{name}", [8], dace.float64)
        nested = state.add_nested_sdfg(inner, set(), {name})
        state.add_edge(nested, name, state.add_write(f"p_{name}"), None, dace.Memlet(f"p_{name}[0:8]"))

    with mock.patch.object(
        dead_stores, "control_flow_reads", autospec=True, side_effect=dead_stores.control_flow_reads
    ) as reads:
        element_liveness(outer)

    assert sorted(call.args[0].name for call in reads.call_args_list) == ["inner_c", "inner_d", "outer_of_two"]


@dace.program
def row_loops(a: dace.float64[N, M], b: dace.float64[N, M]):
    for i in range(N):
        for j in range(1, M):
            a[i, j] = a[i, j - 1] + b[i, j]


def test_one_analysis_derives_the_facts_of_each_sdfg_once():
    sdfg = row_loops.to_sdfg(simplify=True)
    ParallelizeLoops().apply_pass(sdfg, {})
    tree = list(sdfg.all_sdfgs_recursive())
    assert len(tree) > 1, "no nested SDFG, so nothing is asked twice"
    derive = dace.SDFG.derive_facts
    with mock.patch.object(dace.SDFG, "derive_facts", autospec=True, side_effect=derive) as counted:
        assert EliminateDeadStores().apply_pass(sdfg, {}) is None
    asked = [call.args[0] for call in counted.call_args_list]
    assert len(asked) == len(set(asked)), [sd.label for sd in asked]


def overwritten_map_with_a_chained_body() -> dace.SDFG:
    """``D = A * 0.5 + C`` by two tasklets in a map, then ``D = C`` before anything reads ``D``."""
    sdfg = dace.SDFG("dead_map_with_a_chained_body")
    for name in ("A", "C", "E"):
        sdfg.add_array(name, [9], dace.float64)
    sdfg.add_array("D", [9], dace.float64, transient=True)
    sdfg.add_scalar("half", dace.float64, transient=True)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("first", {"i": "0:9"})
    scale = state.add_tasklet("scale", {"a"}, {"o"}, "o = a * 0.5")
    add = state.add_tasklet("add", {"h", "c"}, {"o"}, "o = h + c")
    half, first = state.add_access("half"), state.add_access("D")
    state.add_memlet_path(state.add_read("A"), entry, scale, dst_conn="a", memlet=dace.Memlet("A[i]"))
    state.add_edge(scale, "o", half, None, dace.Memlet("half[0]"))
    state.add_edge(half, None, add, "h", dace.Memlet("half[0]"))
    state.add_memlet_path(state.add_read("C"), entry, add, dst_conn="c", memlet=dace.Memlet("C[i]"))
    state.add_memlet_path(add, exit_node, first, src_conn="o", memlet=dace.Memlet("D[i]"))
    second = state.add_access("D")
    state.add_nedge(first, second, dace.Memlet())
    state.add_edge(state.add_read("C"), None, second, None, dace.Memlet("D[0:9]"))
    state.add_edge(second, None, state.add_write("E"), None, dace.Memlet("D[0:9]"))
    sdfg.validate()
    return sdfg


# Reproducer (never remove): removing a map's dead store left the tasklet that fed the stored one without a path to the
# map exit, and the next analysis failed with "Leftover nodes in queue" (random array programs, canonicalize)
def test_a_dead_map_store_takes_the_body_that_only_fed_it():
    sdfg = overwritten_map_with_a_chained_body()
    EliminateDeadStores().apply_pass(sdfg, {})
    sdfg.validate()
    assert not [node for node, _ in sdfg.all_nodes_recursive() if isinstance(node, (nodes.MapEntry, nodes.Tasklet))]
    c, e = np.arange(9.0), np.zeros(9)
    sdfg(A=np.ones(9), C=c, E=e)
    assert np.array_equal(e, c)


# Reproducer (never remove): the same with a body that reads one element twice, through two copies ordered by an empty
# edge, which the removal left without a path to the map exit (random array programs, seed 431)
def test_a_dead_map_store_after_a_body_reading_one_element_twice():
    n = dace.symbol("N")

    @dace.program
    def doubled_then_overwritten(A: dace.float64[n], C: dace.float64[n]):
        for i in dace.map[0:n]:
            A[i] = A[i] * 0.5 + A[i]
        for i in dace.map[0:n]:
            A[i] = C[i] * 0.5

    sdfg = doubled_then_overwritten.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    a, c = np.ones(9), np.arange(9.0)
    sdfg(A=a, C=c, N=9)
    assert np.array_equal(a, c * 0.5)


def dead_output_beside_a_live_one() -> tuple[dace.SDFG, nodes.AccessNode, nodes.AccessNode]:
    """``C = 2 A``, then a map storing ``T = C`` (overwritten unread) and ``G = A``, then ``T = C + 1``. The second
    read of ``C`` is ordered behind its write only through the dead store. Returns the two access nodes of ``C``."""
    sdfg = dace.SDFG("dead_output_beside_a_live_one")
    for name in ("A", "E", "G"):
        sdfg.add_array(name, [9], dace.float64)
    for name in ("C", "T"):
        sdfg.add_array(name, [9], dace.float64, transient=True)
    state = sdfg.add_state()
    a = state.add_read("A")
    written, read, dead, last = (state.add_access(name) for name in ("C", "C", "T", "T"))
    state.add_mapped_tasklet(
        "fill",
        {"i": "0:9"},
        {"a": dace.Memlet("A[i]")},
        "c = 2 * a",
        {"c": dace.Memlet("C[i]")},
        input_nodes={"A": a},
        output_nodes={"C": written},
        external_edges=True,
    )
    entry, exit_node = state.add_map("both", {"j": "0:9"})
    for source, sink, label in ((written, dead, "copy"), (a, state.add_write("G"), "keep")):
        tasklet = state.add_tasklet(label, {"v"}, {"o"}, "o = v")
        state.add_memlet_path(source, entry, tasklet, dst_conn="v", memlet=dace.Memlet(f"{source.data}[j]"))
        state.add_memlet_path(tasklet, exit_node, sink, src_conn="o", memlet=dace.Memlet(f"{sink.data}[j]"))
    state.add_nedge(dead, read, dace.Memlet())
    state.add_mapped_tasklet(
        "again",
        {"k": "0:9"},
        {"c": dace.Memlet("C[k]")},
        "t = c + 1",
        {"t": dace.Memlet("T[k]")},
        input_nodes={"C": read},
        output_nodes={"T": last},
        external_edges=True,
    )
    state.add_edge(last, None, state.add_write("E"), None, dace.Memlet("T[0:9]"))
    sdfg.validate()
    return sdfg, written, read


# Reproducer (never remove): removing the dead store also removed what its tasklet read, and with it the only order
# between a write and a later read of the same data (random array programs, seed 1144)
def test_removing_a_dead_output_keeps_the_order_of_what_its_tasklet_read():
    sdfg, written, read = dead_output_beside_a_live_one()
    EliminateDeadStores().apply_pass(sdfg, {})
    sdfg.validate()
    state = next(iter(sdfg.states()))
    assert read in set(state.bfs_nodes(written))
    a, e, g = np.arange(9.0), np.zeros(9), np.zeros(9)
    sdfg(A=a, E=e, G=g)
    assert np.array_equal(e, 2 * a + 1) and np.array_equal(g, a)


def nest_storing_three_elements(inner_origin: int, outer_origin: int) -> dace.SDFG:
    """A nest stores elements 0, 1, 2 of the transient ``T`` in three states, then only element 2 is read. ``T`` and
    the nest index them from their own origin."""
    sdfg = dace.SDFG(f"nest_origins_{inner_origin}_{outer_origin}")
    sdfg.add_array("E", [1], dace.float64)
    sdfg.add_array("T", [10], dace.float64, transient=True, offset=[-outer_origin])
    inner = dace.SDFG("nest")
    inner.add_array("o", [10], dace.float64, offset=[-inner_origin])
    previous = None
    for k in range(3):
        state = inner.add_state(f"s{k}", is_start_block=k == 0)
        tasklet = state.add_tasklet(f"t{k}", {}, {"v"}, f"v = {k + 1}.0")
        state.add_edge(tasklet, "v", state.add_write("o"), None, dace.Memlet(f"o[{k + inner_origin}]"))
        if previous is not None:
            inner.add_edge(previous, state, dace.InterstateEdge())
        previous = state
    first = sdfg.add_state()
    nest = first.add_nested_sdfg(inner, {}, {"o"})
    first.add_edge(nest, "o", first.add_write("T"), None, dace.Memlet(f"T[{outer_origin}:{outer_origin + 10}]"))
    second = sdfg.add_state_after(first)
    second.add_edge(second.add_read("T"), None, second.add_write("E"), None, dace.Memlet(f"T[{2 + outer_origin}]"))
    sdfg.validate()
    return sdfg


# Reproducer (never remove): the rows of the container were compared with the indices of the nest, which count from
# another origin when the two descriptors differ in offset, so the store that is read was removed
@pytest.mark.parametrize("inner_origin, outer_origin", [(1, 0), (0, 1)])
def test_a_nest_store_is_matched_to_rows_across_index_origins(inner_origin, outer_origin):
    sdfg = nest_storing_three_elements(inner_origin, outer_origin)
    EliminateDeadStores().apply_pass(sdfg, {})
    e = np.zeros(1)
    sdfg(E=e)
    assert e[0] == 3.0


def store_value(state: dace.SDFGState, name: str, index: int, value: str) -> None:
    """``name[index] = value``, a literal or a symbol."""
    task = state.add_tasklet("store", {}, {"v"}, f"v = {value}")
    state.add_edge(task, "v", state.add_write(name), None, dace.Memlet(f"{name}[{index}]"))


# Reproducer (never remove): a store only the nest's own interstate edge read was dropped as dead (canonicalize review)
def test_a_nested_store_the_nest_reads_on_an_edge_stays():
    child = dace.SDFG("child")
    child.add_array("t", [4], dace.float64)
    child.add_array("o", [1], dace.float64)
    child.add_symbol("s_", dace.float64)
    first = child.add_state("a", is_start_block=True)
    store_value(first, "t", 0, "1.0")
    second = child.add_state_after(first, "b")
    store_value(second, "t", 1, "7.0")
    third = child.add_state("c")
    child.add_edge(second, third, dace.InterstateEdge(assignments={"s_": "t[1]"}))
    store_value(third, "o", 0, "s_")
    sdfg = dace.SDFG("nested_store_read_on_an_edge")
    sdfg.add_transient("t", [4], dace.float64)
    sdfg.add_array("o", [1], dace.float64)
    sdfg.add_array("r", [1], dace.float64)
    state = sdfg.add_state("s", is_start_block=True)
    nest = state.add_nested_sdfg(child, {}, {"t", "o"})
    t = state.add_access("t")
    state.add_edge(nest, "t", t, None, dace.Memlet("t[0:4]"))
    state.add_edge(nest, "o", state.add_write("o"), None, dace.Memlet("o[0]"))
    state.add_edge(t, None, state.add_write("r"), None, dace.Memlet("t[0]", other_subset="0"))
    EliminateDeadStores().apply_pass(sdfg, {})
    o = np.zeros(1)
    sdfg(o=o, r=np.zeros(1))
    np.testing.assert_array_equal(o, [7.0])


if __name__ == "__main__":
    test_covered_write_is_dead_and_covering_writes_stay()
    test_partly_covered_write_stays()
    test_write_read_before_the_overwrite_stays()
    test_accumulating_write_stays()
    test_reduce_seed_stays()
    test_zeroing_map_before_a_reduce_without_identity_stays()
    for in_loop in (False, True):
        test_a_fill_that_nested_products_add_to_stays(in_loop)
    test_map_body_write_covered_in_scope_is_dead()
    test_overwritten_fill_is_dead()
    test_fill_kept_when_the_map_misses_elements()
    test_fill_kept_under_an_indirect_write()
    test_a_fill_stays_when_each_row_gets_one_element()
    test_a_nest_that_stores_one_element_of_its_output_does_not_cover_it()
    test_fill_kept_when_the_map_reads_it()
    test_dump_row_fill_is_dead_and_store_is_guarded()
    test_dump_row_read_keeps_every_write()
    test_affine_row_map_shrinks_to_the_live_rows()
    test_rows_all_read_keep_the_write()
    test_scan_store_is_live_only_at_its_last_element()
    test_scan_read_in_the_middle_keeps_every_store()
    test_carried_store_into_arguments_is_dead()
    test_only_transients_are_reported_and_ordering_edges_are_not()
    test_covered_write_is_removed_and_values_hold()
    test_map_body_write_covered_in_scope_is_removed()
    test_overwritten_fill_is_removed_and_values_hold()
    test_dump_row_fill_is_removed_and_store_is_guarded()
    test_affine_row_map_shrinks_and_values_hold()
    test_scan_store_moves_after_the_loop_and_values_hold()
    test_a_scan_store_behind_a_conditional_exit_is_not_reported_as_sinkable()
    test_loop_carried_argument_store_peels_and_transient_stays()
    test_the_dead_writes_of_one_analysis_go_together()
    test_scan_sink_stores_analyses_the_parent_once_for_many_outputs()
    test_the_liveness_reads_the_control_flow_of_each_sdfg_once()
    test_one_analysis_derives_the_facts_of_each_sdfg_once()
    test_a_dead_map_store_takes_the_body_that_only_fed_it()
    for origins in ((1, 0), (0, 1)):
        test_a_nest_store_is_matched_to_rows_across_index_origins(*origins)
    test_a_dead_map_store_after_a_body_reading_one_element_twice()
    test_removing_a_dead_output_keeps_the_order_of_what_its_tasklet_read()
    test_a_nested_store_the_nest_reads_on_an_edge_stays()
