# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The shared dead-store analysis finds every member's candidate without rewriting.

Each test builds the SDFG the way the member's own test builds it (the same program, the same
simplify-and-lift prefix where the member's test uses one), then calls
:func:`element_liveness` and asserts the candidate the member rewrites is reported with the
expected fields: ``[]`` for a dead write, ``[whole]`` for a kept one, a narrowed box for a
shrink, and a condition for the guard case. The SDFG is never rewritten here.
"""

import numpy as np

import dace
from dace import subsets
from dace.libraries.standard.nodes.fill import FillLibraryNode
from dace.transformation.passes.assignment_and_copy_kernel_to_memset_and_memcpy import (
    AssignmentAndCopyKernelToMemsetAndMemcpy,
)
from dace.transformation.passes.canonicalize.dead_stores import element_liveness, is_transient_array
from dace.transformation.passes.simplify import SimplifyPass

N = dace.symbol("N")
M = dace.symbol("M")
NE, NB, BS = dace.symbol("NE"), dace.symbol("NB"), dace.symbol("BS")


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
    body.add_symbol("i", dace.int64)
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
def sweeps(a: dace.float64[NE, NB, BS], out: dace.float64[NE, NB, BS]):
    work = np.zeros((NB, BS), dtype=np.float64)
    for e in range(NE):
        work[0, :] = a[e, 0, :]
        for i in range(NB - 1):
            work[i + 1, :] = work[i, :] * 0.5 + a[e, i + 1, :]
        for i in range(NB - 1):
            work[NB - i - 2, :] = work[NB - i - 2, :] + work[NB - i - 1, :]
        out[e, :, :] = work[:, :]


@dace.program
def partial_rows(a: dace.float64[NE, NB, BS], out: dace.float64[NE, NB, BS]):
    work = np.zeros((NB, BS), dtype=np.float64)
    for e in range(NE):
        for i in range(NB - 1):
            work[i + 1, :] = a[e, i + 1, :]
        out[e, :, :] = work[:, :]


def prepared(program, lifted: bool = True) -> dace.SDFG:
    """The member test's prefix: simplified, with zero-fill maps lifted to fill nodes when asked."""
    sdfg = program.to_sdfg(simplify=False)
    SimplifyPass().apply_pass(sdfg, {})
    if lifted:
        AssignmentAndCopyKernelToMemsetAndMemcpy().apply_pass(sdfg, {})
    return sdfg


def test_workspace_tiled_every_iteration_loses_its_fill():
    for lifted in (True, False):
        sdfg = prepared(sweeps, lifted)
        dead = dead_of(sdfg, "work")
        assert len(dead) == 1, lifted


def test_workspace_with_an_unwritten_row_keeps_its_fill():
    for lifted in (True, False):
        assert_all_live(prepared(partial_rows, lifted), "work")


@dace.program
def carried_into_arguments(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N], d: dace.float64[N]):
    for i in range(N - 1):
        a[i] = b[i] + c[i] * d[i]
        b[i] = c[i] + b[i]
        a[i + 1] = b[i] + a[i + 1] * d[i]


def test_carried_store_into_arguments_is_out_of_scope():
    # The peel case kills stores into program arguments; this analysis tracks transients only, so the
    # member's positive case reports nothing dead here.
    sdfg = carried_into_arguments.to_sdfg(simplify=False)
    assert not [found for found in element_liveness(sdfg) if not found.live]


def test_only_transients_are_reported_and_ordering_edges_are_not():
    for sdfg in (
        simplified(overwritten_by_two_writes),
        zeroed_then_written(),
        dump_row_sdfg(),
        carried_into_arguments.to_sdfg(simplify=False),
    ):
        for found in element_liveness(sdfg):
            assert not found.write.data.is_empty()
            owner = next(sd for sd in sdfg.all_sdfgs_recursive() if found.container in sd.arrays)
            if owner is sdfg:
                assert is_transient_array(owner, found.container)
            # A nested interface array (like the scatter body's ``s``) is reported together with the
            # transient outer container it carries.


if __name__ == "__main__":
    test_covered_write_is_dead_and_covering_writes_stay()
    test_partly_covered_write_stays()
    test_write_read_before_the_overwrite_stays()
    test_accumulating_write_stays()
    test_reduce_seed_stays()
    test_map_body_write_covered_in_scope_is_dead()
    test_overwritten_fill_is_dead()
    test_fill_kept_when_the_map_misses_elements()
    test_fill_kept_under_an_indirect_write()
    test_fill_kept_when_the_map_reads_it()
    test_dump_row_fill_is_dead_and_store_is_guarded()
    test_dump_row_read_keeps_every_write()
    test_affine_row_map_shrinks_to_the_live_rows()
    test_rows_all_read_keep_the_write()
    test_scan_store_is_live_only_at_its_last_element()
    test_scan_read_in_the_middle_keeps_every_store()
    test_workspace_tiled_every_iteration_loses_its_fill()
    test_workspace_with_an_unwritten_row_keeps_its_fill()
    test_carried_store_into_arguments_is_out_of_scope()
    test_only_transients_are_reported_and_ordering_edges_are_not()
