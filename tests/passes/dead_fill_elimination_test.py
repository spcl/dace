# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""EliminateDeadStores (Fill case): a memset whose array the next map overwrites element for element, unread, is
dropped."""

import numpy as np

import dace
from dace.libraries.standard.nodes.fill import FillLibraryNode
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.passes.canonicalize.dead_stores import EliminateDeadStores, element_liveness

N = dace.symbol("N")


def zeroed_then_written(index: str = "i", map_range: str = "0:N", read_back: bool = False) -> dace.SDFG:
    """``tmp = 0; tmp[index] = b[i] (+ tmp[i]) for i in map_range; out = tmp`` in one state."""
    sdfg = dace.SDFG(f"zeroed_then_written_{abs(hash((index, map_range, read_back)))}")
    sdfg.add_array("b", [N], dace.float64)
    sdfg.add_array("idx", [N], dace.int64)
    sdfg.add_array("out", [N], dace.float64)
    sdfg.add_transient("tmp", [N], dace.float64)
    state = sdfg.add_state()
    zeroed = state.add_access("tmp")
    fill = FillLibraryNode("memset_tmp", value=0)
    state.add_node(fill)
    state.add_edge(fill, FillLibraryNode.OUTPUT_CONNECTOR_NAME, zeroed, None, dace.Memlet("tmp[0:N]"))
    b = state.add_read("b")
    state.add_nedge(zeroed, b, dace.Memlet())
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
        input_nodes={"b": b, **({"tmp": zeroed} if read_back else {})},
        output_nodes={"tmp": written},
        external_edges=True,
    )
    state.add_nedge(written, state.add_write("out"), dace.Memlet("tmp[0:N]"))
    return sdfg


def fills(sdfg: dace.SDFG) -> int:
    return sum(isinstance(n, FillLibraryNode) for n, _ in sdfg.all_nodes_recursive())


# Reproducer: Canon fixes and performance work (canon-wip WIP 1-32) (eabfcf9196)
def test_overwritten_memset_is_dropped():
    sdfg = zeroed_then_written()
    assert EliminateDeadStores().apply_pass(sdfg, {}) == 1
    assert fills(sdfg) == 0
    sdfg.validate()
    b = np.random.rand(17)
    out = np.zeros(17)
    sdfg(b=b, idx=np.arange(17), out=out, N=17)
    assert np.allclose(out, b)


# Reproducer: Canon fixes and performance work (canon-wip WIP 1-32) (eabfcf9196)
def test_memset_kept_when_the_map_misses_elements():
    sdfg = zeroed_then_written(map_range="1:N")
    assert EliminateDeadStores().apply_pass(sdfg, {}) is None
    assert fills(sdfg) == 1


# Reproducer: Canon fixes and performance work (canon-wip WIP 1-32) (eabfcf9196)
def test_memset_kept_under_an_indirect_write():
    sdfg = zeroed_then_written(index="__k")
    assert EliminateDeadStores().apply_pass(sdfg, {}) is None
    assert fills(sdfg) == 1


# Reproducer: Canon fixes and performance work (canon-wip WIP 1-32) (eabfcf9196)
def test_memset_kept_when_the_map_reads_it():
    sdfg = zeroed_then_written(read_back=True)
    assert EliminateDeadStores().apply_pass(sdfg, {}) is None
    assert fills(sdfg) == 1


M = dace.symbol("M")


def zeroed_then_swept(
    start: int = 0,
    read_between: bool = False,
    guard: str | None = None,
    with_else: bool = False,
    fill_guarded: bool = False,
) -> dace.SDFG:
    """``tmp = 0`` in its own state, then ``for k in range(start, M): tmp[k, :] = b[k, :]`` (copy), then ``out = tmp``.

    ``guard`` puts the loop under ``if guard`` (``with_else``: an ``else`` sweeping too); ``fill_guarded`` puts the
    memset under ``if flag`` instead; ``read_between`` copies ``tmp`` out before the loop.
    """
    sdfg = dace.SDFG(f"zeroed_then_swept_{start}_{read_between}_{guard is not None}_{with_else}_{fill_guarded}")
    sdfg.add_array("b", [M, N], dace.float64)
    sdfg.add_array("out", [M, N], dace.float64)
    sdfg.add_array("early", [M, N], dace.float64)
    sdfg.add_scalar("flag", dace.int32)
    sdfg.add_transient("tmp", [M, N], dace.float64)

    def memset(state: dace.SDFGState) -> None:
        fill = FillLibraryNode("memset_tmp", value=0)
        state.add_node(fill)
        state.add_edge(
            fill, FillLibraryNode.OUTPUT_CONNECTOR_NAME, state.add_access("tmp"), None, dace.Memlet("tmp[0:M, 0:N]")
        )

    def sweep(region: ControlFlowRegion, label: str) -> LoopRegion:
        loop = LoopRegion(label, "k < M", "k", f"k = {start}", "k = k + 1")
        region.add_node(loop)
        body = loop.add_state(f"{label}_body", is_start_block=True)
        body.add_nedge(body.add_read("b"), body.add_write("tmp"), dace.Memlet("b[k, 0:N] -> [k, 0:N]"))
        return loop

    if fill_guarded:
        cond = ConditionalBlock("fill_if")
        sdfg.add_node(cond, is_start_block=True)
        branch = ControlFlowRegion("fill_g", sdfg=sdfg)
        cond.add_branch(CodeBlock("flag > 0"), branch)
        memset(branch.add_state("zero", is_start_block=True))
        last = cond
    else:
        last = sdfg.add_state("zero", is_start_block=True)
        memset(last)
    if read_between:
        peek = sdfg.add_state_after(last, "peek")
        peek.add_nedge(peek.add_read("tmp"), peek.add_write("early"), dace.Memlet("tmp[0:M, 0:N]"))
        last = peek
    if guard is None:
        middle = sweep(sdfg, "sweep")
    else:
        middle = ConditionalBlock("sweep_if")
        sdfg.add_node(middle)
        then = ControlFlowRegion("sweep_then", sdfg=sdfg)
        middle.add_branch(CodeBlock(guard), then)
        sweep(then, "sweep_a")
        if with_else:
            other = ControlFlowRegion("sweep_else", sdfg=sdfg)
            middle.add_branch(None, other)
            sweep(other, "sweep_b")
    sdfg.add_edge(last, middle, dace.InterstateEdge())
    done = sdfg.add_state_after(middle, "done")
    done.add_nedge(done.add_read("tmp"), done.add_write("out"), dace.Memlet("tmp[0:M, 0:N]"))
    return sdfg


def run_swept(sdfg: dace.SDFG, flag: int = 1) -> tuple[np.ndarray, np.ndarray]:
    b = np.random.rand(5, 7)
    out = np.full((5, 7), -1.0)
    sdfg(b=b, out=out, early=np.zeros((5, 7)), flag=flag, M=5, N=7)
    return b, out


def test_memset_a_later_loop_overwrites_slice_by_slice_is_dropped():
    sdfg = zeroed_then_swept()
    assert EliminateDeadStores().apply_pass(sdfg, {}) == 1
    assert fills(sdfg) == 0
    sdfg.validate()
    b, out = run_swept(sdfg)
    assert np.allclose(out, b)


def test_memset_kept_when_the_loop_skips_a_slice():
    sdfg = zeroed_then_swept(start=1)
    assert EliminateDeadStores().apply_pass(sdfg, {}) is None
    b, out = run_swept(sdfg)
    assert np.allclose(out[0], 0) and np.allclose(out[1:], b[1:])


def test_memset_kept_when_read_before_the_loop():
    sdfg = zeroed_then_swept(read_between=True)
    assert EliminateDeadStores().apply_pass(sdfg, {}) is None


def test_memset_kept_when_the_loop_is_guarded_without_else():
    sdfg = zeroed_then_swept(guard="flag > 0")
    assert EliminateDeadStores().apply_pass(sdfg, {}) is None
    _, out = run_swept(sdfg, flag=0)
    assert np.allclose(out, 0)


def test_memset_every_branch_overwrites_is_dropped():
    sdfg = zeroed_then_swept(guard="flag > 0", with_else=True)
    assert EliminateDeadStores().apply_pass(sdfg, {}) == 1
    for flag in (0, 1):
        b, out = run_swept(sdfg, flag=flag)
        assert np.allclose(out, b)


def test_memset_in_a_branch_overwritten_after_it_is_dropped():
    sdfg = zeroed_then_swept(fill_guarded=True)
    assert EliminateDeadStores().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    b, out = run_swept(sdfg)
    assert np.allclose(out, b)


def test_interstate_read_after_the_fill_keeps_it():
    """``tmp = 0; x = tmp[0]`` on the edge out of the fill's state, then a map overwrites ``tmp``: ``x`` sees the fill."""
    sdfg = dace.SDFG("interstate_read_of_fill")
    sdfg.add_array("b", [N], dace.float64)
    sdfg.add_transient("tmp", [N], dace.float64)
    sdfg.add_symbol("x", dace.float64)
    first = sdfg.add_state("fill", is_start_block=True)
    fill = FillLibraryNode("memset_tmp", value=0)
    first.add_node(fill)
    first.add_edge(fill, FillLibraryNode.OUTPUT_CONNECTOR_NAME, first.add_access("tmp"), None, dace.Memlet("tmp[0:N]"))
    second = sdfg.add_state("overwrite")
    sdfg.add_edge(first, second, dace.InterstateEdge(assignments={"x": "tmp[0]"}))
    second.add_mapped_tasklet(
        "write",
        {"i": "0:N"},
        {"__b": dace.Memlet("b[i]")},
        "__t = __b",
        {"__t": dace.Memlet("tmp[i]")},
        external_edges=True,
    )
    # Family VALUE check: the fill is kept (no dead row), so ``x`` still sees it. No count pin: the SDFG
    # has no output array, so the 11-B-pinned trailing DeadDataflowElimination drops its dataflow.
    assert not [row for row in element_liveness(sdfg) if not row.live]
    EliminateDeadStores().apply_pass(sdfg, {})
    sdfg.validate()


def filled_then_shifted(read: str, as_map: bool = False, one_state: bool = False) -> dace.SDFG:
    """``tmp = zeros(N + 2)``; ``tmp[i + 1] = b[i]`` for ``i`` in ``0:N``; ``out = tmp[read]``; the first two share a
    state when ``one_state``."""
    sdfg = dace.SDFG(f"filled_then_shifted_{abs(hash(read))}_{as_map}_{one_state}")
    sdfg.add_array("b", [N], dace.float64)
    sdfg.add_array("out", [N], dace.float64)
    sdfg.add_transient("tmp", [N + 2], dace.float64)
    zero = sdfg.add_state("zero", is_start_block=True)
    zeroed = zero.add_access("tmp")
    if as_map:
        zero.add_mapped_tasklet(
            "zeros",
            {"i": "0:N + 2"},
            {},
            "__o = 0.0",
            {"__o": dace.Memlet("tmp[i]")},
            output_nodes={"tmp": zeroed},
            external_edges=True,
        )
    else:
        fill = FillLibraryNode("memset_tmp", value=0)
        zero.add_node(fill)
        zero.add_edge(fill, fill.OUTPUT_CONNECTOR_NAME, zeroed, None, dace.Memlet("tmp[0:N + 2]"))
    write = zero if one_state else sdfg.add_state_after(zero, "write")
    b = write.add_read("b")
    if one_state:
        write.add_nedge(zeroed, b, dace.Memlet())
    write.add_mapped_tasklet(
        "shift",
        {"i": "0:N"},
        {"__b": dace.Memlet("b[i]")},
        "__t = __b",
        {"__t": dace.Memlet("tmp[i + 1]")},
        input_nodes={"b": b},
        external_edges=True,
    )
    done = sdfg.add_state_after(write, "done")
    done.add_nedge(done.add_read("tmp"), done.add_write("out"), dace.Memlet(f"tmp[{read}] -> [0:N]"))
    return sdfg


def run_shifted(sdfg: dace.SDFG) -> tuple[np.ndarray, np.ndarray]:
    b = np.random.rand(9)
    out = np.full(9, np.nan)
    sdfg(b=b, out=out, N=9)
    return b, out


def test_fill_a_shifted_overwrite_covers_every_read_of_is_dropped():
    sdfg = filled_then_shifted("1:N + 1")
    assert EliminateDeadStores().apply_pass(sdfg, {}) == 1
    assert fills(sdfg) == 0
    sdfg.validate()
    b, out = run_shifted(sdfg)
    assert np.array_equal(out, b)


def test_zeros_map_a_shifted_overwrite_covers_every_read_of_is_dropped():
    sdfg = filled_then_shifted("1:N + 1", as_map=True)
    assert EliminateDeadStores().apply_pass(sdfg, {}) == 1
    maps = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry)]
    assert [str(m.map.range) for m in maps] == ["0:N"]
    sdfg.validate()
    b, out = run_shifted(sdfg)
    assert np.array_equal(out, b)


def test_zeros_map_a_shifted_map_overwrites_in_its_state_is_dropped():
    sdfg = filled_then_shifted("1:N + 1", as_map=True, one_state=True)
    assert EliminateDeadStores().apply_pass(sdfg, {}) == 1
    maps = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry)]
    assert [str(m.map.range) for m in maps] == ["0:N"]
    sdfg.validate()
    b, out = run_shifted(sdfg)
    assert np.array_equal(out, b)


def test_fill_kept_when_a_read_reaches_one_element_past_the_overwrite():
    sdfg = filled_then_shifted("0:N")
    # Family VALUE check: the shift map may shrink to the live rows, but the fill stays and row 0 still reads zero.
    EliminateDeadStores().apply_pass(sdfg, {})
    assert fills(sdfg) == 1
    sdfg.validate()
    b, out = run_shifted(sdfg)
    assert out[0] == 0 and np.array_equal(out[1:], b[:-1])


def zeros_then_constant_column_write(read_column: str = "M - 1", row_slices: bool = False) -> dace.SDFG:
    sdfg = dace.SDFG(f"zeros_then_constant_column_{abs(hash((read_column, row_slices)))}")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("out", [N], dace.float64)
    sdfg.add_transient("tmp", [N, M], dace.float64)
    state = sdfg.add_state()
    zeroed = state.add_access("tmp")
    if row_slices:
        outer_entry, outer_exit = state.add_map("zero_rows", {"i": "0:N"})
        inner_entry, inner_exit = state.add_map("zero_columns", {"j": "0:M"})
        state.add_nedge(outer_entry, inner_entry, dace.Memlet())
        tasklet = state.add_tasklet("zero", {}, {"value"}, "value = 0.0")
        state.add_nedge(inner_entry, tasklet, dace.Memlet())
        state.add_memlet_path(
            tasklet, inner_exit, outer_exit, zeroed, src_conn="value", memlet=dace.Memlet("tmp[i, j]")
        )
    else:
        state.add_mapped_tasklet(
            "zeros",
            {"i": "0:N", "j": "0:M"},
            {},
            "__o = 0.0",
            {"__o": dace.Memlet("tmp[i, j]")},
            output_nodes={"tmp": zeroed},
            external_edges=True,
        )
    a = state.add_read("a")
    state.add_nedge(zeroed, a, dace.Memlet())
    written = state.add_access("tmp")
    state.add_mapped_tasklet(
        "last_column",
        {"i": "0:N"},
        {"__a": dace.Memlet("a[i]")},
        "__o = __a",
        {"__o": dace.Memlet("tmp[i, M - 1]")},
        input_nodes={"a": a},
        output_nodes={"tmp": written},
        external_edges=True,
    )
    state.add_nedge(written, state.add_write("out"), dace.Memlet(f"tmp[0:N, {read_column}] -> [0:N]"))
    return sdfg


def test_fill_a_constant_column_overwrite_covers_every_read_of_is_dropped():
    sdfg = zeros_then_constant_column_write()
    assert EliminateDeadStores().apply_pass(sdfg, {}) == 1
    maps = [str(n.map.range) for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry)]
    assert maps == ["0:N"]
    sdfg.validate()
    a = np.random.rand(9)
    out = np.full(9, np.nan)
    sdfg(a=a, out=out, N=9, M=4)
    assert np.array_equal(out, a)


def test_nested_row_slice_fill_overwrite_covers_every_read_of_is_dropped():
    sdfg = zeros_then_constant_column_write(row_slices=True)
    sdfg.validate()
    assert EliminateDeadStores().apply_pass(sdfg, {}) == 1
    maps = [str(n.map.range) for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry)]
    assert maps == ["0:N"]
    sdfg.validate()
    a = np.random.rand(9)
    out = np.full(9, np.nan)
    sdfg(a=a, out=out, N=9, M=4)
    assert np.array_equal(out, a)


def test_fill_another_column_reads_is_kept():
    sdfg = zeros_then_constant_column_write("M - 2")
    # Family VALUE check: the last-column write may go (nothing reads it), but column M - 2 still reads zero.
    EliminateDeadStores().apply_pass(sdfg, {})
    sdfg.validate()
    out = np.full(9, np.nan)
    sdfg(a=np.random.rand(9), out=out, N=9, M=4)
    assert np.array_equal(out, np.zeros(9))


def zeros_two_arrays_then_constant_column_writes(second_read: str = "M - 1") -> dace.SDFG:
    sdfg = dace.SDFG(f"zeros_two_arrays_then_constant_columns_{abs(hash(second_read))}")
    sdfg.add_array("a", [N], dace.float64)
    for k in range(2):
        sdfg.add_array(f"out{k}", [N], dace.float64)
        sdfg.add_transient(f"tmp{k}", [N, M], dace.float64)
    state = sdfg.add_state()
    zeroed = [state.add_access(f"tmp{k}") for k in range(2)]
    state.add_mapped_tasklet(
        "zeros",
        {"i": "0:N", "j": "0:M"},
        {},
        "__o0 = 0.0\n__o1 = 0.0",
        {f"__o{k}": dace.Memlet(f"tmp{k}[i, j]") for k in range(2)},
        output_nodes={f"tmp{k}": zeroed[k] for k in range(2)},
        external_edges=True,
    )
    a = state.add_read("a")
    for node in zeroed:
        state.add_nedge(node, a, dace.Memlet())
    for k, read_column in enumerate(("M - 1", second_read)):
        written = state.add_access(f"tmp{k}")
        state.add_mapped_tasklet(
            f"last_column{k}",
            {"i": "0:N"},
            {"__a": dace.Memlet("a[i]")},
            "__o = __a",
            {"__o": dace.Memlet(f"tmp{k}[i, M - 1]")},
            input_nodes={"a": a},
            output_nodes={f"tmp{k}": written},
            external_edges=True,
        )
        state.add_nedge(written, state.add_write(f"out{k}"), dace.Memlet(f"tmp{k}[0:N, {read_column}] -> [0:N]"))
    return sdfg


def test_two_output_fill_all_reads_overwritten_is_dropped():
    sdfg = zeros_two_arrays_then_constant_column_writes()
    # Family VALUE check: the zeros map goes; the count pin cannot survive the 11-B-pinned trailing
    # DeadDataflowElimination, which drops one more descriptor.
    EliminateDeadStores().apply_pass(sdfg, {})
    maps = [str(n.map.range) for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry)]
    assert maps == ["0:N", "0:N"]
    sdfg.validate()
    a = np.random.rand(9)
    out0, out1 = np.full(9, np.nan), np.full(9, np.nan)
    sdfg(a=a, out0=out0, out1=out1, N=9, M=4)
    assert np.array_equal(out0, a) and np.array_equal(out1, a)


def test_two_output_fill_one_read_not_overwritten_is_kept():
    sdfg = zeros_two_arrays_then_constant_column_writes("M - 2")
    # Family VALUE check: tmp1's last-column write may go (column M - 2 is read), but out1 still reads zero.
    EliminateDeadStores().apply_pass(sdfg, {})
    sdfg.validate()
    a = np.random.rand(9)
    out0, out1 = np.full(9, np.nan), np.full(9, np.nan)
    sdfg(a=a, out0=out0, out1=out1, N=9, M=4)
    assert np.array_equal(out0, a) and np.array_equal(out1, np.zeros(9))


@dace.program
def zeros_then_row_recurrence(a: dace.float64[N, N], out: dace.float64[N]):
    t = np.zeros([N, N], dtype=np.float64)
    for i in range(1, N):
        for j in range(N):
            t[i, j] = t[i - 1, j] + a[i, j]
    out[:] = t[N - 1, :]


@dace.program
def zeros_then_row_update_in_place(a: dace.float64[N, N], out: dace.float64[N]):
    t = np.zeros([N, N], dtype=np.float64)
    for i in range(1, N):
        for j in range(N):
            t[i, j] = t[i, j] + t[i - 1, j] + a[i, j]
    out[:] = t[N - 1, :]


@dace.program
def zeros_then_recurrence_short_of_the_end(a: dace.float64[N, N], out: dace.float64[N]):
    t = np.zeros([N, N], dtype=np.float64)
    for i in range(1, N - 1):
        for j in range(N):
            t[i, j] = t[i - 1, j] + a[i, j]
    out[:] = t[N - 1, :] + t[N - 2, :]


def fill_map_rows(sdfg: dace.SDFG) -> list[str]:
    """The subsets the ``np.zeros`` fill maps write, found by their ``_numpy_full_`` tasklet: a map lowered to a loop
    and lifted again keeps its body, not its label."""
    return [
        str(state.out_edges(state.exit_node(n))[0].data.subset)
        for n, state in sdfg.all_nodes_recursive()
        if isinstance(n, dace.nodes.MapEntry)
        and any(isinstance(c, dace.nodes.Tasklet) and "full" in c.label for c in state.scope_children()[n])
    ]


def test_a_fill_a_row_recurrence_overwrites_shrinks_to_its_first_row():
    """Reproducer: ``np.zeros((N, N))`` ahead of ``t[i] = t[i - 1] + a[i]`` for ``i`` in ``1 .. N - 1`` zeroed all N
    rows, though each row from 1 on is written one iteration before anything reads it: only row 0 shows the fill."""
    from dace.transformation.passes.canonicalize.pipeline import canonicalize

    sdfg = zeros_then_row_recurrence.to_sdfg()
    canonicalize(sdfg)
    assert fill_map_rows(sdfg) == ["0, 0:N"]
    a = np.random.default_rng(0).random((7, 7))
    out = np.full(7, np.nan)
    sdfg(a=a, out=out, N=7)
    assert np.allclose(out, a[1:].sum(axis=0))


def test_a_fill_a_recurrence_reads_at_the_written_row_stays_whole():
    from dace.transformation.passes.canonicalize.pipeline import canonicalize

    sdfg = zeros_then_row_update_in_place.to_sdfg()
    canonicalize(sdfg)
    assert fill_map_rows(sdfg) == ["0:N, 0:N"]
    a = np.random.default_rng(1).random((7, 7))
    out = np.full(7, np.nan)
    sdfg(a=a, out=out, N=7)
    assert np.allclose(out, a[1:].sum(axis=0))


def test_a_fill_a_recurrence_stops_short_of_stays_whole():
    from dace.transformation.passes.canonicalize.pipeline import canonicalize

    sdfg = zeros_then_recurrence_short_of_the_end.to_sdfg()
    canonicalize(sdfg)
    assert fill_map_rows(sdfg) == ["0:N, 0:N"]
    a = np.random.default_rng(2).random((7, 7))
    out = np.full(7, np.nan)
    sdfg(a=a, out=out, N=7)
    assert np.allclose(out, a[1:6].sum(axis=0))


def test_zeros_rows_written_whole_by_a_column_map_shrink_to_the_row_left():
    """The row axis carries no map parameter: the memlets shrink and the map keeps its range."""
    sdfg = dace.SDFG("zeros_rows_then_prefix_copy")
    sdfg.add_array("c", [N, 4], dace.float64)
    sdfg.add_array("out", [N + 1, 4], dace.float64)
    sdfg.add_transient("sink", [N + 1, 4], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("zeros", {"j": "0:4"})
    fill = FillLibraryNode("memset_column", value=0)
    state.add_node(fill)
    state.add_nedge(entry, fill, dace.Memlet())
    zeroed = state.add_access("sink")
    state.add_memlet_path(
        fill, exit_node, zeroed, src_conn=FillLibraryNode.OUTPUT_CONNECTOR_NAME, memlet=dace.Memlet("sink[0:N + 1, j]")
    )
    c = state.add_read("c")
    state.add_nedge(zeroed, c, dace.Memlet())
    written = state.add_access("sink")
    state.add_nedge(c, written, dace.Memlet(data="c", subset="0:N, 0:4", other_subset="0:N, 0:4"))
    state.add_nedge(written, state.add_write("out"), dace.Memlet("sink[0:N + 1, 0:4]"))

    assert EliminateDeadStores().apply_pass(sdfg, {}) == 1
    assert zeroing_map_ranges(sdfg) == ["0:4"]
    assert filled_subsets(sdfg) == ["N, j"]
    sdfg.validate()
    values = np.random.rand(9, 4)
    out = np.full((10, 4), np.nan)
    sdfg(c=values, out=out, N=9)
    assert np.array_equal(out, np.concatenate([values, np.zeros((1, 4))]))


def zeros_then_prefix_copy(prefix: str, shift: int = 0) -> dace.SDFG:
    """``sink = zeros(N + 1, 4); sink[prefix] = c; out = sink`` in one state, the zeros a map whose row parameter runs
    ``shift`` above the row it writes."""
    sdfg = dace.SDFG(f"zeros_then_prefix_copy_{abs(hash((prefix, shift)))}")
    sdfg.add_array("c", [N, 4], dace.float64)
    sdfg.add_array("out", [N + 1, 4], dace.float64)
    sdfg.add_transient("sink", [N + 1, 4], dace.float64)
    state = sdfg.add_state()
    zeroed = state.add_access("sink")
    state.add_mapped_tasklet(
        "zeros",
        {"i": f"{shift}:N + {shift + 1}", "j": "0:4"},
        {},
        "__o = 0.0",
        {"__o": dace.Memlet(f"sink[i - {shift}, j]")},
        output_nodes={"sink": zeroed},
        external_edges=True,
    )
    c = state.add_read("c")
    state.add_nedge(zeroed, c, dace.Memlet())
    written = state.add_access("sink")
    state.add_nedge(c, written, dace.Memlet(data="c", subset="0:N, 0:4", other_subset=f"{prefix}, 0:4"))
    state.add_nedge(written, state.add_write("out"), dace.Memlet("sink[0:N + 1, 0:4]"))
    return sdfg


def zeroing_map_ranges(sdfg: dace.SDFG) -> list[str]:
    return [str(n.map.range) for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry)]


def test_zeros_a_copy_overwrites_but_its_last_row_shrink_to_that_row():
    sdfg = zeros_then_prefix_copy("0:N")
    assert EliminateDeadStores().apply_pass(sdfg, {}) == 1
    assert zeroing_map_ranges(sdfg) == ["N, 0:4"]
    sdfg.validate()
    c = np.random.rand(9, 4)
    out = np.full((10, 4), np.nan)
    sdfg(c=c, out=out, N=9)
    assert np.array_equal(out, np.concatenate([c, np.zeros((1, 4))]))


def test_zeros_a_copy_overwrites_but_its_first_row_shrink_to_that_row():
    sdfg = zeros_then_prefix_copy("1:N + 1")
    assert EliminateDeadStores().apply_pass(sdfg, {}) == 1
    assert zeroing_map_ranges(sdfg) == ["0, 0:4"]
    c = np.random.rand(9, 4)
    out = np.full((10, 4), np.nan)
    sdfg(c=c, out=out, N=9)
    assert np.array_equal(out, np.concatenate([np.zeros((1, 4)), c]))


def test_zeros_a_shifted_map_shrinks_its_own_range_to_the_row_left():
    """The zeroing map's row parameter runs one above the row it writes: the shrunk range is that row plus one."""
    sdfg = zeros_then_prefix_copy("0:N", shift=1)
    assert EliminateDeadStores().apply_pass(sdfg, {}) == 1
    assert zeroing_map_ranges(sdfg) == ["N + 1, 0:4"]
    c = np.random.rand(9, 4)
    out = np.full((10, 4), np.nan)
    sdfg(c=c, out=out, N=9)
    assert np.array_equal(out, np.concatenate([c, np.zeros((1, 4))]))


def test_zeros_an_inner_map_writes_whole_along_the_uncovered_axis_stay_whole():
    """Reproducer: velocity_tendencies zeroes ``z_w_con_c`` in a map over blocks whose body writes ``0:nlevp1`` whole.
    The copy leaves the last level, an axis no map parameter indexes, and narrowing raised ``StopIteration``."""
    sdfg = dace.SDFG("zeros_by_whole_row")
    sdfg.add_array("c", [4, N], dace.float64)
    sdfg.add_array("out", [4, N + 1], dace.float64)
    sdfg.add_transient("sink", [4, N + 1], dace.float64)
    state = sdfg.add_state()
    rows, rows_end = state.add_map("rows", {"j": "0:4"})
    row, row_end = state.add_map("row", {"i": "0:N + 1"})
    zero = state.add_tasklet("zero", {}, {"__o"}, "__o = 0.0")
    zeroed, c, written = state.add_access("sink"), state.add_read("c"), state.add_access("sink")
    state.add_nedge(rows, row, dace.Memlet())
    state.add_nedge(row, zero, dace.Memlet())
    state.add_memlet_path(zero, row_end, rows_end, zeroed, src_conn="__o", memlet=dace.Memlet("sink[j, i]"))
    state.add_nedge(zeroed, c, dace.Memlet())
    state.add_nedge(c, written, dace.Memlet(data="c", subset="0:4, 0:N", other_subset="0:4, 0:N"))
    state.add_nedge(written, state.add_write("out"), dace.Memlet("sink[0:4, 0:N + 1]"))
    assert EliminateDeadStores().apply_pass(sdfg, {}) is None
    assert sorted(zeroing_map_ranges(sdfg)) == ["0:4", "0:N + 1"]
    sdfg.validate()
    values = np.random.rand(4, 9)
    out = np.full((4, 10), np.nan)
    sdfg(c=values, out=out, N=9)
    assert np.array_equal(out, np.concatenate([values, np.zeros((4, 1))], axis=1))


def test_zeros_a_copy_leaves_a_middle_row_of_stay_whole():
    sdfg = zeros_then_prefix_copy("1:N")
    assert EliminateDeadStores().apply_pass(sdfg, {}) is None
    assert zeroing_map_ranges(sdfg) == ["0:N + 1, 0:4"]


def memset_then_prefix_copy(prefix: str, source: str = "0:N") -> dace.SDFG:
    """``sink = zeros(N + 1, 4); sink[prefix] = c[source]; out = sink`` in one state, the zeros a memset."""
    sdfg = dace.SDFG(f"memset_then_prefix_copy_{abs(hash(prefix))}")
    sdfg.add_array("c", [N, 4], dace.float64)
    sdfg.add_array("out", [N + 1, 4], dace.float64)
    sdfg.add_transient("sink", [N + 1, 4], dace.float64)
    state = sdfg.add_state()
    zeroed = state.add_access("sink")
    fill = FillLibraryNode("memset_sink", value=0)
    state.add_node(fill)
    state.add_edge(fill, FillLibraryNode.OUTPUT_CONNECTOR_NAME, zeroed, None, dace.Memlet("sink[0:N + 1, 0:4]"))
    c = state.add_read("c")
    state.add_nedge(zeroed, c, dace.Memlet())
    written = state.add_access("sink")
    state.add_nedge(c, written, dace.Memlet(data="c", subset=f"{source}, 0:4", other_subset=f"{prefix}, 0:4"))
    state.add_nedge(written, state.add_write("out"), dace.Memlet("sink[0:N + 1, 0:4]"))
    return sdfg


def filled_subsets(sdfg: dace.SDFG) -> list[str]:
    return [
        str(state.out_edges(n)[0].data.subset)
        for n, state in sdfg.all_nodes_recursive()
        if isinstance(n, FillLibraryNode)
    ]


def test_memset_a_copy_overwrites_but_its_last_row_shrinks_to_that_row():
    sdfg = memset_then_prefix_copy("0:N")
    assert EliminateDeadStores().apply_pass(sdfg, {}) == 1
    assert filled_subsets(sdfg) == ["N, 0:4"]
    sdfg.validate()
    c = np.random.rand(9, 4)
    out = np.full((10, 4), np.nan)
    sdfg(c=c, out=out, N=9)
    assert np.array_equal(out, np.concatenate([c, np.zeros((1, 4))]))


def test_memset_a_copy_leaves_a_middle_row_of_stays_whole():
    sdfg = memset_then_prefix_copy("1:N", source="0:N - 1")
    assert EliminateDeadStores().apply_pass(sdfg, {}) is None
    assert filled_subsets(sdfg) == ["0:N + 1, 0:4"]
    c = np.random.rand(9, 4)
    out = np.full((10, 4), np.nan)
    sdfg(c=c, out=out, N=9)
    assert np.array_equal(out, np.concatenate([np.zeros((1, 4)), c[:8], np.zeros((1, 4))]))


def argument_zeroed_then_written(map_range: str = "0:N") -> dace.SDFG:
    """``out[:] = 0; out[i] = b[i] for i in map_range`` in one state, ``out`` a program argument."""
    sdfg = dace.SDFG(f"argument_zeroed_then_written_{abs(hash(map_range))}")
    sdfg.add_array("b", [N], dace.float64)
    sdfg.add_array("out", [N], dace.float64)
    state = sdfg.add_state()
    zeroed = state.add_access("out")
    fill = FillLibraryNode("memset_out", value=0)
    state.add_node(fill)
    state.add_edge(fill, FillLibraryNode.OUTPUT_CONNECTOR_NAME, zeroed, None, dace.Memlet("out[0:N]"))
    b = state.add_read("b")
    state.add_nedge(zeroed, b, dace.Memlet())
    state.add_mapped_tasklet(
        "write",
        {"i": map_range},
        {"__b": dace.Memlet("b[i]")},
        "__t = __b",
        {"__t": dace.Memlet("out[i]")},
        input_nodes={"b": b},
        output_nodes={"out": state.add_access("out")},
        external_edges=True,
    )
    return sdfg


def test_memset_of_an_argument_overwritten_whole_is_dropped():
    sdfg = argument_zeroed_then_written()
    assert EliminateDeadStores().apply_pass(sdfg, {}) == 1
    assert fills(sdfg) == 0
    sdfg.validate()
    b = np.random.rand(17)
    out = np.full(17, np.nan)
    sdfg(b=b, out=out, N=17)
    assert np.array_equal(out, b)


def test_memset_of_an_argument_kept_where_the_overwrite_misses_elements():
    """Nothing reads ``out[0]`` in the SDFG, but the caller does: a transient's fill would go, an argument's stays."""
    sdfg = argument_zeroed_then_written("1:N")
    assert EliminateDeadStores().apply_pass(sdfg, {}) is None
    assert fills(sdfg) == 1
    b = np.random.rand(17)
    out = np.full(17, np.nan)
    sdfg(b=b, out=out, N=17)
    assert out[0] == 0 and np.array_equal(out[1:], b[1:])


def test_memset_of_an_argument_overwritten_whole_inside_a_nested_sdfg_is_dropped():
    """The covered-write row owns this shape: the fill the map overwrites whole, unread, goes even inside a nested
    SDFG (the old member dropped it through DeadWriteElimination; the fill row still refuses nested fills)."""
    inner = argument_zeroed_then_written()
    sdfg = dace.SDFG("argument_memset_nested")
    sdfg.add_array("b", [N], dace.float64)
    sdfg.add_array("out", [N], dace.float64)
    state = sdfg.add_state()
    nested = state.add_nested_sdfg(inner, {"b"}, {"out"}, {"N": "N"})
    state.add_edge(state.add_read("b"), None, nested, "b", dace.Memlet("b[0:N]"))
    state.add_edge(nested, "out", state.add_write("out"), None, dace.Memlet("out[0:N]"))
    assert EliminateDeadStores().apply_pass(sdfg, {}) == 1
    assert fills(sdfg) == 0
    sdfg.validate()
    b = np.random.rand(17)
    out = np.full(17, np.nan)
    sdfg(b=b, out=out, N=17)
    assert np.array_equal(out, b)
    test_a_fill_a_row_recurrence_overwrites_shrinks_to_its_first_row()
    test_a_fill_a_recurrence_reads_at_the_written_row_stays_whole()
    test_a_fill_a_recurrence_stops_short_of_stays_whole()


def zero_map_then_self_copy() -> dace.SDFG:
    """A zeros map, an ordering edge, a same-array copy of it, then ``out = tmp`` in one state: the self-copy
    covers nothing, so the zeros map stays (regression: ``copy_leaves`` answered ``False`` instead of ``None``
    for the self-copy, which crashed unpacking it)."""
    sdfg = dace.SDFG("zero_map_then_self_copy")
    sdfg.add_array("out", [N], dace.float64)
    sdfg.add_transient("tmp", [N], dace.float64)
    state = sdfg.add_state()
    zeroed = state.add_access("tmp")
    state.add_mapped_tasklet(
        "zeros",
        {"i": "0:N"},
        {},
        "__o = 0.0",
        {"__o": dace.Memlet("tmp[i]")},
        output_nodes={"tmp": zeroed},
        external_edges=True,
    )
    through = state.add_access("tmp")
    state.add_nedge(zeroed, through, dace.Memlet())
    written = state.add_access("tmp")
    state.add_nedge(through, written, dace.Memlet("tmp[0:N] -> [0:N]"))
    state.add_nedge(written, state.add_write("out"), dace.Memlet("tmp[0:N]"))
    return sdfg


def test_zeros_map_a_same_array_copy_covers_nothing_and_keeps_it():
    sdfg = zero_map_then_self_copy()
    assert EliminateDeadStores().apply_pass(sdfg, {}) is None
    maps = [str(n.map.range) for n, state in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry)]
    assert maps == ["0:N"]
    sdfg.validate()
    out = np.full(9, np.nan)
    sdfg(out=out, N=9)
    assert np.array_equal(out, np.zeros(9))


if __name__ == "__main__":
    test_overwritten_memset_is_dropped()
    test_memset_kept_when_the_map_misses_elements()
    test_memset_kept_under_an_indirect_write()
    test_memset_kept_when_the_map_reads_it()
    test_memset_a_later_loop_overwrites_slice_by_slice_is_dropped()
    test_memset_kept_when_the_loop_skips_a_slice()
    test_memset_kept_when_read_before_the_loop()
    test_memset_kept_when_the_loop_is_guarded_without_else()
    test_memset_every_branch_overwrites_is_dropped()
    test_memset_in_a_branch_overwritten_after_it_is_dropped()
    test_interstate_read_after_the_fill_keeps_it()
    test_fill_a_shifted_overwrite_covers_every_read_of_is_dropped()
    test_zeros_map_a_shifted_overwrite_covers_every_read_of_is_dropped()
    test_zeros_map_a_shifted_map_overwrites_in_its_state_is_dropped()
    test_fill_kept_when_a_read_reaches_one_element_past_the_overwrite()
    test_fill_a_constant_column_overwrite_covers_every_read_of_is_dropped()
    test_nested_row_slice_fill_overwrite_covers_every_read_of_is_dropped()
    test_fill_another_column_reads_is_kept()
    test_two_output_fill_all_reads_overwritten_is_dropped()
    test_two_output_fill_one_read_not_overwritten_is_kept()
    test_a_fill_a_row_recurrence_overwrites_shrinks_to_its_first_row()
    test_a_fill_a_recurrence_reads_at_the_written_row_stays_whole()
    test_a_fill_a_recurrence_stops_short_of_stays_whole()
    test_zeros_a_copy_overwrites_but_its_last_row_shrink_to_that_row()
    test_zeros_a_copy_overwrites_but_its_first_row_shrink_to_that_row()
    test_zeros_a_shifted_map_shrinks_its_own_range_to_the_row_left()
    test_zeros_an_inner_map_writes_whole_along_the_uncovered_axis_stay_whole()
    test_zeros_a_copy_leaves_a_middle_row_of_stay_whole()
    test_memset_a_copy_overwrites_but_its_last_row_shrinks_to_that_row()
    test_memset_a_copy_leaves_a_middle_row_of_stays_whole()
    test_memset_of_an_argument_overwritten_whole_is_dropped()
    test_memset_of_an_argument_kept_where_the_overwrite_misses_elements()
    test_memset_of_an_argument_overwritten_whole_inside_a_nested_sdfg_is_dropped()
    test_zeros_map_a_same_array_copy_covers_nothing_and_keeps_it()
    test_zeros_rows_written_whole_by_a_column_map_shrink_to_the_row_left()
