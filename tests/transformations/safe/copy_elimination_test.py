# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Tests of the two safe changes that eliminate a copy: a transient that only holds a copy becomes a view, and a view is
taken out by renaming its memlets.
"""

import numpy
import pytest

import dace
from dace import SDFG, InterstateEdge, Memlet, SDFGState, data, serialize
from dace.sdfg import nodes
from dace.transformation import safe
from dace.transformation.safe.containers import (
    eliminate_container,
    inline_view,
    insert_copy,
    turn_copy_into_view,
    turn_copy_into_view_of_its_destination,
    turn_copy_into_view_of_its_source,
)

N = dace.symbol("N")


def make_copy_in_program(name: str, region: str = "2:N + 2", shape: tuple = (N + 4,)) -> tuple[SDFG, SDFGState]:
    """
    Builds an SDFG that copies a region of ``A`` into the transient ``window`` and computes ``B`` from neighbouring
    elements of the window.

    :param name: The name of the SDFG.
    :param region: The region of ``A`` that is copied.
    :param shape: The shape of ``A``.
    """
    sdfg = SDFG(name)
    sdfg.add_array("A", shape, dace.float64)
    sdfg.add_array("B", [N - 1], dace.float64)
    sdfg.add_transient("window", [N], dace.float64)
    state = sdfg.add_state("compute", is_start_block=True)
    window = state.add_access("window")
    state.add_edge(state.add_read("A"), None, window, None, Memlet(f"A[{region}]"))
    state.add_mapped_tasklet(
        "combine",
        {"i": "0:N - 1"},
        {"left": Memlet("window[i]"), "right": Memlet("window[i + 1]")},
        "result = left + 10 * right",
        {"result": Memlet("B[i]")},
        input_nodes={"window": window},
        external_edges=True,
    )
    sdfg.validate()
    return sdfg, state


def run_copy_in(sdfg: SDFG, A: numpy.ndarray, size: int = 6) -> numpy.ndarray:
    sdfg.validate()
    B = numpy.zeros(size - 1)
    sdfg(A=A.copy(), B=B, N=size)
    return B


def make_copy_out_program(name: str, region: str = "1:N + 1") -> tuple[SDFG, SDFGState]:
    """
    Builds an SDFG that computes the transient ``result`` from ``A`` and copies it into a region of ``B``, whose
    other elements keep their values.
    """
    sdfg = SDFG(name)
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("B", [2 * N + 2], dace.float64)
    sdfg.add_transient("result", [N], dace.float64)
    state = sdfg.add_state("compute", is_start_block=True)
    result = state.add_access("result")
    state.add_mapped_tasklet(
        "scale",
        {"i": "0:N"},
        {"value": Memlet("A[i]")},
        "scaled = 3 * value + i",
        {"scaled": Memlet("result[i]")},
        output_nodes={"result": result},
        external_edges=True,
    )
    state.add_edge(result, None, state.add_write("B"), None, Memlet(f"B[{region}]"))
    sdfg.validate()
    return sdfg, state


def run_copy_out(sdfg: SDFG, size: int = 5) -> tuple[numpy.ndarray, numpy.ndarray]:
    sdfg.validate()
    A = numpy.random.default_rng(2).random(size)
    B = numpy.full(2 * size + 2, -1.0)
    sdfg(A=A, B=B, N=size)
    return A, B


@pytest.mark.parametrize("region", ["2:N + 2", "0:N", "1:2 * N:2"])
def test_copy_of_a_source_becomes_a_view_and_is_inlined(region: str):
    label = region.replace(":", "_").replace(" ", "").replace("+", "p").replace("*", "x")
    sdfg, state = make_copy_in_program(f"copy_in_{label}", region, (2 * N + 4,))
    A = numpy.random.default_rng(4).random(16)
    reference = run_copy_in(sdfg, A)

    assert turn_copy_into_view_of_its_source(sdfg, "window") is True
    assert isinstance(sdfg.arrays["window"], data.ArrayView)
    assert numpy.allclose(run_copy_in(sdfg, A), reference)

    assert inline_view(sdfg, "window") is True
    assert "window" not in sdfg.arrays
    assert all(node.data != "window" for node in state.data_nodes())
    assert len([node for node in state.data_nodes() if node.data == "A"]) == 1
    assert numpy.allclose(run_copy_in(sdfg, A), reference)


def test_asking_changes_nothing():
    """Asking whether the changes apply makes them and undoes them, the new descriptor and connector included."""
    for make_program, name in ((make_copy_in_program, "window"), (make_copy_out_program, "result")):
        sdfg, _ = make_program(f"asking_{name}")
        before = serialize.dumps(sdfg.to_json())
        assert safe.can_be_applied(turn_copy_into_view, sdfg, name)
        assert safe.can_be_applied(eliminate_container, sdfg, name)
        assert not safe.can_be_applied(inline_view, sdfg, name)
        assert type(sdfg.arrays[name]) is data.Array
        assert serialize.dumps(sdfg.to_json()) == before


def test_copy_of_a_row_is_eliminated():
    """The region has a dimension with a single element, which the transient does not have."""
    sdfg, state = make_copy_in_program("copy_in_row", "1, 0:N", (3, N))
    A = numpy.random.default_rng(6).random((3, 6))
    reference = run_copy_in(sdfg, A)
    assert eliminate_container(sdfg, "window") is True
    assert "window" not in sdfg.arrays
    memlets = sorted(str(edge.data) for edge in state.edges() if isinstance(edge.dst, nodes.Tasklet))
    assert memlets == ["A[1, i + 1]", "A[1, i]"]
    assert numpy.allclose(run_copy_in(sdfg, A), reference)


def test_copy_into_a_destination_becomes_a_view_and_is_inlined():
    sdfg, state = make_copy_out_program("copy_out")
    A, reference = run_copy_out(sdfg)
    assert numpy.allclose(reference[1:6], 3 * A + numpy.arange(5))
    assert numpy.all(reference[[0, 6, 7, 8, 9, 10, 11]] == -1)

    assert turn_copy_into_view_of_its_destination(sdfg, "result") is True
    assert isinstance(sdfg.arrays["result"], data.ArrayView)
    assert numpy.allclose(run_copy_out(sdfg)[1], reference)

    assert inline_view(sdfg, "result") is True
    assert "result" not in sdfg.arrays
    assert numpy.allclose(run_copy_out(sdfg)[1], reference)


def test_copy_into_a_strided_destination_is_eliminated():
    sdfg, _ = make_copy_out_program("copy_out_strided", "0:2 * N:2")
    _, reference = run_copy_out(sdfg)
    assert eliminate_container(sdfg, "result") is True
    assert "result" not in sdfg.arrays
    assert numpy.allclose(run_copy_out(sdfg)[1], reference)


@pytest.mark.parametrize("shape, index", [((1, N), "0, i"), ((N, 1), "i, 0"), ((1, N, 1), "0, i, 0")])
def test_copy_with_dimensions_of_size_one_is_eliminated(shape: tuple, index: str):
    """
    A transient that has dimensions of a single element which the copied region does not have holds the same
    elements in the same order: it gives way to the region.
    """
    sdfg = SDFG("copy_with_unit_dimensions_" + str(len(shape)) + str(shape.index(N)))
    sdfg.add_array("A", [N + 4], dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    sdfg.add_transient("window", list(shape), dace.float64)
    state = sdfg.add_state("compute", is_start_block=True)
    window = state.add_access("window")
    state.add_edge(state.add_read("A"), None, window, None, Memlet("A[2:N + 2]"))
    state.add_mapped_tasklet(
        "scale",
        {"i": "0:N"},
        {"value": Memlet(f"window[{index}]")},
        "scaled = 3 * value + i",
        {"scaled": Memlet("B[i]")},
        input_nodes={"window": window},
        external_edges=True,
    )
    sdfg.validate()

    def check() -> None:
        sdfg.validate()
        A = numpy.random.default_rng(4).random(9)
        B = numpy.zeros(5)
        sdfg(A=A, B=B, N=5)
        assert numpy.allclose(B, 3 * A[2:7] + numpy.arange(5))

    check()
    assert eliminate_container(sdfg, "window") is True
    assert "window" not in sdfg.arrays
    assert [str(edge.data) for edge in state.edges() if isinstance(edge.dst, nodes.Tasklet)] == ["A[i + 2]"]
    check()


def test_source_written_after_the_copy_is_refused():
    """``A`` is overwritten in the same state, in no order with the readers of the copy."""
    sdfg, state = make_copy_in_program("copy_in_source_overwritten")
    clear = state.add_tasklet("clear", {}, {"result"}, "result = 0")
    state.add_edge(clear, "result", state.add_write("A"), None, Memlet("A[3]"))
    sdfg.validate()
    before = serialize.dumps(sdfg.to_json())
    refusal = turn_copy_into_view(sdfg, "window")
    assert "The other container may be written after the copy was made" in str(refusal)
    assert not eliminate_container(sdfg, "window")
    assert serialize.dumps(sdfg.to_json()) == before


def test_destination_read_by_the_writers_is_refused():
    """
    The transient is computed from neighbouring elements of ``B`` and copied back into ``B``. Written directly into
    ``B``, an element would be read after its neighbour was overwritten.
    """
    sdfg = SDFG("copy_out_destination_read")
    sdfg.add_array("B", [N + 1], dace.float64)
    sdfg.add_transient("result", [N], dace.float64)
    state = sdfg.add_state("compute", is_start_block=True)
    result = state.add_access("result")
    state.add_mapped_tasklet(
        "sum_neighbours",
        {"i": "0:N"},
        {"here": Memlet("B[i]"), "next": Memlet("B[i + 1]")},
        "summed = here + next",
        {"summed": Memlet("result[i]")},
        output_nodes={"result": result},
        external_edges=True,
        schedule=dace.ScheduleType.Sequential,
    )
    state.add_edge(result, None, state.add_write("B"), None, Memlet("B[1:N + 1]"))
    sdfg.validate()
    before = serialize.dumps(sdfg.to_json())
    refusal = turn_copy_into_view(sdfg, "result")
    assert "The other container may be used before the copy was made" in str(refusal)
    assert serialize.dumps(sdfg.to_json()) == before


def test_container_used_elsewhere_is_refused():
    sdfg, state = make_copy_in_program("copy_in_used_elsewhere")
    after = sdfg.add_state("after")
    sdfg.add_edge(state, after, InterstateEdge(condition="window[0] > 0"))
    before = serialize.dumps(sdfg.to_json())
    refusal = turn_copy_into_view(sdfg, "window")
    assert "used by more than access nodes and memlets" in str(refusal)
    assert serialize.dumps(sdfg.to_json()) == before

    sdfg, state = make_copy_in_program("copy_in_used_in_another_state")
    sdfg.add_array("C", [N], dace.float64)
    after = sdfg.add_state_after(state, "after")
    after.add_edge(after.add_read("window"), None, after.add_write("C"), None, Memlet("window[0:N]"))
    refusal = turn_copy_into_view(sdfg, "window")
    assert "not used in exactly one state" in str(refusal)

    sdfg, state = make_copy_in_program("copy_in_interface")
    sdfg.arrays["window"].transient = False
    assert "part of the interface" in str(turn_copy_into_view(sdfg, "window"))


def test_other_names_for_the_source_are_refused():
    """A view of ``A`` in the same state is another way to write ``A`` after the copy was made."""
    sdfg, state = make_copy_in_program("copy_in_source_viewed")
    sdfg.add_view("alias", [N + 4], dace.float64)
    sdfg.add_array("first", [1], dace.float64)
    alias = state.add_access("alias")
    source = next(node for node in state.data_nodes() if node.data == "A")
    state.add_edge(source, None, alias, "views", Memlet("A[0:N + 4]"))
    alias.add_in_connector("views")
    take = state.add_tasklet("take", {"value"}, {"result"}, "result = value")
    state.add_edge(alias, None, take, "value", Memlet("alias[0]"))
    state.add_edge(take, "result", state.add_write("first"), None, Memlet("first[0]"))
    sdfg.validate()
    before = serialize.dumps(sdfg.to_json())
    refusal = turn_copy_into_view(sdfg, "window")
    assert "The state uses a view of the container" in str(refusal)
    assert serialize.dumps(sdfg.to_json()) == before

    sdfg, state = make_copy_in_program("copy_in_may_alias")
    sdfg.arrays["A"].may_alias = True
    assert "may share its memory" in str(turn_copy_into_view(sdfg, "window"))

    sdfg, state = make_copy_in_program("copy_in_stream")
    sdfg.add_stream("queue", dace.float64, transient=True)
    assert "not a plain array or scalar" in str(turn_copy_into_view(sdfg, "queue"))


def halve_the_writes(state: SDFGState) -> None:
    """Lets the program of :func:`make_copy_out_program` write only the first half of its transient."""
    for node in state.nodes():
        if isinstance(node, nodes.MapEntry):
            node.map.range = dace.subsets.Range([(0, N // 2 - 1, 1)])
    for edge in state.edges():
        if edge.data.data == "result" and isinstance(edge.src, nodes.MapExit):
            edge.data.subset = dace.subsets.Range([(0, N // 2 - 1, 1)])


def test_partly_written_container_is_eliminated():
    """
    Only half of the transient is written. The copy also moved the other half, which has no defined value; without
    the transient, these elements of the region keep what they held. All defined elements are the same.
    """
    sdfg, state = make_copy_out_program("copy_out_partly_written")
    halve_the_writes(state)
    A, reference = run_copy_out(sdfg, 6)
    assert numpy.allclose(reference[1:4], 3 * A[:3] + numpy.arange(3))

    assert eliminate_container(sdfg, "result") is True
    assert "result" not in sdfg.arrays
    _, result = run_copy_out(sdfg, 6)
    defined = [0, 1, 2, 3, 7, 8, 9, 10, 11, 12, 13]
    assert numpy.allclose(result[defined], reference[defined])
    assert numpy.all(result[4:7] == -1)


def test_container_that_keeps_its_values_between_runs():
    """
    Elements of a persistent transient that a run does not write hold the values of the last run. Writing into the
    destination directly would lose them, so that form is refused; a persistent transient that is filled by a copy
    is overwritten as a whole before it is read, and is eliminated.
    """
    sdfg, state = make_copy_out_program("copy_out_persistent")
    halve_the_writes(state)
    sdfg.arrays["result"].lifetime = dace.AllocationLifetime.Persistent
    sdfg.validate()
    before = serialize.dumps(sdfg.to_json())
    refusal = turn_copy_into_view(sdfg, "result")
    assert "keep their values of the last run" in str(refusal)
    assert serialize.dumps(sdfg.to_json()) == before

    sdfg, _ = make_copy_out_program("copy_out_persistent_whole")
    sdfg.arrays["result"].lifetime = dace.AllocationLifetime.Persistent
    assert "keep their values of the last run" in str(turn_copy_into_view(sdfg, "result"))

    sdfg, _ = make_copy_in_program("copy_in_persistent")
    sdfg.arrays["window"].lifetime = dace.AllocationLifetime.Persistent
    A = numpy.random.default_rng(10).random(10)
    reference = run_copy_in(sdfg, A)
    assert eliminate_container(sdfg, "window") is True
    assert numpy.allclose(run_copy_in(sdfg, A), reference)


def test_column_handed_to_a_nested_sdfg_is_not_made_a_view():
    """
    A nested SDFG gets the whole transient and expects its elements next to each other. In the column of ``A`` that
    the transient is a copy of, they are a row apart.
    """
    inner = SDFG("inner")
    inner.add_array("values", [N], dace.float64)
    inner.add_array("total", [1], dace.float64)
    inner_state = inner.add_state("sum", is_start_block=True)
    inner_state.add_mapped_tasklet(
        "sum",
        {"i": "0:N"},
        {"value": Memlet("values[i]")},
        "result = value",
        {"result": Memlet("total[0]", wcr="lambda old, new: old + new")},
        external_edges=True,
        schedule=dace.ScheduleType.Sequential,
    )

    sdfg = SDFG("copy_in_column")
    sdfg.add_array("A", [N, 3], dace.float64)
    sdfg.add_array("total", [1], dace.float64)
    sdfg.add_transient("column", [N], dace.float64)
    state = sdfg.add_state("compute", is_start_block=True)
    column = state.add_access("column")
    state.add_edge(state.add_read("A"), None, column, None, Memlet("A[0:N, 1]"))
    nested = state.add_nested_sdfg(inner, {"values"}, {"total"}, {"N": "N"})
    state.add_edge(column, None, nested, "values", Memlet("column[0:N]"))
    state.add_edge(nested, "total", state.add_write("total"), None, Memlet("total[0]"))
    sdfg.validate()

    def run() -> float:
        A = numpy.arange(12, dtype=numpy.float64).reshape(4, 3).copy()
        total = numpy.zeros(1)
        sdfg(A=A, total=total, N=4)
        return total[0]

    assert run() == 1 + 4 + 7 + 10
    before = serialize.dumps(sdfg.to_json())
    refusal = eliminate_container(sdfg, "column")
    assert "lie differently in the region" in str(refusal)
    assert serialize.dumps(sdfg.to_json()) == before
    assert run() == 1 + 4 + 7 + 10


def test_inline_view_of_the_frontend():
    """A view that the Python frontend makes for a slice is taken out in the same way."""

    @dace.program
    def add_window(A: dace.float64[N + 4], B: dace.float64[N]):
        window = A[2 : N + 2]
        B[:] = window + 1

    sdfg = add_window.to_sdfg(simplify=False)
    views = [name for name, descriptor in sdfg.arrays.items() if isinstance(descriptor, data.ArrayView)]
    assert views
    A = numpy.random.default_rng(8).random(10)
    reference = numpy.zeros(6)
    sdfg(A=A.copy(), B=reference, N=6)
    assert numpy.allclose(reference, A[2:8] + 1)

    for name in views:
        assert inline_view(sdfg, name) is True
    assert not any(isinstance(descriptor, data.ArrayView) for descriptor in sdfg.arrays.values())
    sdfg.validate()
    result = numpy.zeros(6)
    sdfg(A=A.copy(), B=result, N=6)
    assert numpy.allclose(result, reference)


def make_direct_program(name: str) -> tuple[SDFG, SDFGState]:
    """
    Builds an SDFG without copies: ``B[i] = A[i + 2] + 10 * A[i + 3]`` in a map, and ``B[N - 1] = 5 * A[0]`` in a
    tasklet after it.
    """
    sdfg = SDFG(name)
    sdfg.add_array("A", [N + 4], dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    state = sdfg.add_state("compute", is_start_block=True)
    source = state.add_read("A")
    written = state.add_access("B")
    state.add_mapped_tasklet(
        "combine",
        {"i": "0:N - 1"},
        {"left": Memlet("A[i + 2]"), "right": Memlet("A[i + 3]")},
        "result = left + 10 * right",
        {"result": Memlet("B[i]")},
        input_nodes={"A": source},
        output_nodes={"B": written},
        external_edges=True,
    )
    last = state.add_tasklet("last", {"value"}, {"result"}, "result = 5 * value")
    state.add_edge(source, None, last, "value", Memlet("A[0]"))
    state.add_edge(last, "result", state.add_write("B"), None, Memlet("B[N - 1]"))
    state.add_nedge(written, last, Memlet())
    sdfg.validate()
    return sdfg, state


def run_direct(sdfg: SDFG) -> numpy.ndarray:
    sdfg.validate()
    A = numpy.random.default_rng(12).random(10)
    B = numpy.zeros(6)
    sdfg(A=A, B=B, N=6)
    expected = numpy.empty(6)
    expected[:5] = A[2:7] + 10 * A[3:8]
    expected[5] = 5 * A[0]
    assert numpy.allclose(B, expected)
    return B


def test_insert_copy_and_eliminate_it_again():
    """
    A read of a map, a read of a tasklet and a write of a tasklet each go through a new transient. Eliminating the
    transients gives back a program without copies.
    """
    sdfg, state = make_direct_program("insert_copies")
    reference = run_direct(sdfg)
    map_read = next(edge for edge in state.edges() if isinstance(edge.dst, nodes.MapEntry))
    tasklet_read = next(
        edge
        for edge in state.edges()
        if isinstance(edge.dst, nodes.Tasklet) and edge.dst.label == "last" and not edge.data.is_empty()
    )
    tasklet_write = next(
        edge for edge in state.edges() if isinstance(edge.src, nodes.Tasklet) and edge.src.label == "last"
    )
    inserted = []
    for edge in (map_read, tasklet_read, tasklet_write):
        node = insert_copy(state, edge)
        assert isinstance(node, nodes.AccessNode)
        inserted.append(node.data)
        assert numpy.allclose(run_direct(sdfg), reference)
    assert [tuple(sdfg.arrays[name].shape) for name in inserted] == [(N,), (1,), (1,)]
    inner = sorted(
        str(edge.data) for edge in state.edges() if isinstance(edge.dst, nodes.Tasklet) and edge.dst.label == "combine"
    )
    assert inner == [f"{inserted[0]}[i + 1]", f"{inserted[0]}[i]"]

    for name in inserted:
        assert eliminate_container(sdfg, name) is True
        assert numpy.allclose(run_direct(sdfg), reference)
    assert not any(descriptor.transient for descriptor in sdfg.arrays.values())


def make_nested_maps_program(name: str, columns: str = "0:4", output: str = "C") -> tuple[SDFG, SDFGState]:
    """
    Builds an SDFG with a map over the rows of ``A`` that contains a map over the columns:
    ``output[i, j] = 2 * A[i, 3 - j]``.

    :param name: The name of the SDFG.
    :param columns: The range of the inner map.
    :param output: The container to write.
    :return: The SDFG and its state.
    """
    sdfg = SDFG(name)
    sdfg.add_array("A", [N, 4], dace.float64)
    sdfg.add_array("C", [N, 4], dace.float64)
    state = sdfg.add_state("compute", is_start_block=True)
    outer_entry, outer_exit = state.add_map("rows", {"i": "0:N"})
    inner_entry, inner_exit = state.add_map("columns", {"j": columns})
    tasklet = state.add_tasklet("double", {"value"}, {"result"}, "result = 2 * value")
    state.add_memlet_path(
        state.add_read("A"), outer_entry, inner_entry, tasklet, dst_conn="value", memlet=Memlet("A[i, 3 - j]")
    )
    state.add_memlet_path(
        tasklet, inner_exit, outer_exit, state.add_write(output), src_conn="result", memlet=Memlet(f"{output}[i, j]")
    )
    sdfg.validate()
    return sdfg, state


def test_insert_copy_inside_of_a_scope():
    """The row that an inner map reads is copied into a transient inside of the outer map, once per iteration."""
    sdfg, state = make_nested_maps_program("insert_copy_in_scope")
    A = numpy.random.default_rng(5).random((5, 4))

    def run() -> numpy.ndarray:
        sdfg.validate()
        C = numpy.zeros((5, 4))
        sdfg(A=A.copy(), C=C, N=5)
        return C

    assert numpy.allclose(run(), 2 * A[:, ::-1])
    edge = next(
        edge for edge in state.edges() if isinstance(edge.src, nodes.MapEntry) and isinstance(edge.dst, nodes.MapEntry)
    )
    before = serialize.dumps(sdfg.to_json())
    with safe.Transaction(sdfg, check_rollback=True) as transaction:
        assert isinstance(insert_copy(state, edge), nodes.AccessNode)
        transaction.rollback()
    assert serialize.dumps(sdfg.to_json()) == before

    node = insert_copy(state, edge, "row")
    assert isinstance(node, nodes.AccessNode) and state.entry_node(node) is edge.src
    assert tuple(sdfg.arrays[node.data].shape) == (1, 4)
    assert [str(inner.data) for inner in state.in_edges(node)] == ["A[i, 0:4] -> [0, 0:4]"]
    # The edge that brings the container to the scope still names the container
    assert [str(outer.data) for outer in state.in_edges(edge.src)] == ["A[0:N, 0:4]"]
    read = next(inner for inner in state.edges() if isinstance(inner.dst, nodes.Tasklet))
    assert str(read.data) == f"{node.data}[0, 3 - j]"
    assert numpy.allclose(run(), 2 * A[:, ::-1])


def test_insert_copy_inside_of_a_scope_refuses():
    # A region whose size depends on the iteration: the transient has one size
    sdfg, state = make_nested_maps_program("insert_copy_in_scope_of_changing_size", "0:i + 1")
    edge = next(
        edge for edge in state.edges() if isinstance(edge.src, nodes.MapEntry) and isinstance(edge.dst, nodes.MapEntry)
    )
    before = serialize.dumps(sdfg.to_json())
    assert "The size of the region differs between the iterations of the scope" in str(insert_copy(state, edge))
    assert serialize.dumps(sdfg.to_json()) == before

    # A memlet outside of the inner scope that names less than the scope reads: the copy would be too small
    sdfg, state = make_nested_maps_program("insert_copy_in_scope_of_too_small_a_region")
    edge = next(
        edge for edge in state.edges() if isinstance(edge.src, nodes.MapEntry) and isinstance(edge.dst, nodes.MapEntry)
    )
    edge.data = Memlet("A[i, 0:2]")
    before = serialize.dumps(sdfg.to_json())
    assert "not known to stay inside of the region that is copied" in str(insert_copy(state, edge))
    assert serialize.dumps(sdfg.to_json()) == before

    # A scope that writes what it reads: the copy is made before the writes, the reads were not
    sdfg, state = make_nested_maps_program("insert_copy_in_scope_in_place", output="A")
    edge = next(
        edge for edge in state.edges() if isinstance(edge.src, nodes.MapEntry) and isinstance(edge.dst, nodes.MapEntry)
    )
    before = serialize.dumps(sdfg.to_json())
    assert "The scope writes the container that it would read a copy of" in str(insert_copy(state, edge))
    assert serialize.dumps(sdfg.to_json()) == before


def test_insert_copy_refusals():
    sdfg, state = make_direct_program("insert_copy_refusals")
    before = serialize.dumps(sdfg.to_json())
    map_write = next(edge for edge in state.edges() if isinstance(edge.src, nodes.MapExit))
    assert "Only a write that a tasklet always makes" in str(insert_copy(state, map_write))
    inner_write = next(edge for edge in state.edges() if isinstance(edge.dst, nodes.MapExit))
    assert "does not connect an access node with a computation" in str(insert_copy(state, inner_write))
    assert serialize.dumps(sdfg.to_json()) == before

    sdfg, state = make_copy_in_program("insert_copy_between_access_nodes")
    copy_edge = next(edge for edge in state.edges() if isinstance(edge.dst, nodes.AccessNode))
    assert "does not connect an access node with a computation" in str(insert_copy(state, copy_edge))


def make_copy_through_other_memory(name: str, read_by_tasklet: bool) -> SDFG:
    """
    Builds ``A -> on_device -> B``, where ``on_device`` is a transient in the memory of a GPU and ``A`` and ``B``
    are in the memory of the host.

    :param name: The name of the SDFG.
    :param read_by_tasklet: If True, a tasklet that runs on the host also reads one element of the transient.
    :return: The SDFG.
    """
    sdfg = SDFG(name)
    sdfg.add_array("A", [N], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("B", [N], dace.float64, storage=dace.StorageType.CPU_Heap)
    sdfg.add_array("C", [1], dace.float64, storage=dace.StorageType.CPU_Heap)
    sdfg.add_transient("on_host", [N], dace.float64, storage=dace.StorageType.CPU_Heap)
    state = sdfg.add_state("copy", is_start_block=True)
    middle = state.add_access("on_host")
    state.add_edge(state.add_read("A"), None, middle, None, Memlet("A[0:N]"))
    state.add_edge(middle, None, state.add_write("B"), None, Memlet("on_host[0:N]"))
    if read_by_tasklet:
        tasklet = state.add_tasklet("first", {"value"}, {"result"}, "result = value")
        state.add_edge(middle, None, tasklet, "value", Memlet("on_host[0]"))
        state.add_edge(tasklet, "result", state.add_write("C"), None, Memlet("C[0]"))
    return sdfg


def test_copy_through_other_memory():
    """
    Where a copy lies does not change what is computed: a transient on the host that holds a copy of an array on a
    GPU goes, if everything that read it can reach the memory of the GPU.
    """
    sdfg = make_copy_through_other_memory("copy_through_other_memory", read_by_tasklet=False)
    assert eliminate_container(sdfg, "on_host") is True
    assert "on_host" not in sdfg.arrays
    (edge,) = sdfg.nodes()[0].edges()
    assert edge.src.data == "A" and edge.dst.data == "B"

    sdfg = make_copy_through_other_memory("copy_through_other_memory_read_on_host", read_by_tasklet=True)
    before = serialize.dumps(sdfg.to_json())
    refusal = eliminate_container(sdfg, "on_host")
    assert "A tasklet that runs on the host cannot access a container on a GPU" in str(refusal)
    assert serialize.dumps(sdfg.to_json()) == before


def test_inline_view_refuses_other_containers():
    sdfg, _ = make_copy_in_program("inline_view_refuses")
    assert "not a view of an array" in str(inline_view(sdfg, "window"))
    assert "no container of this name" in str(inline_view(sdfg, "missing"))


if __name__ == "__main__":
    for copied_region in ("2:N + 2", "0:N", "1:2 * N:2"):
        test_copy_of_a_source_becomes_a_view_and_is_inlined(copied_region)
    test_asking_changes_nothing()
    test_copy_of_a_row_is_eliminated()
    test_copy_into_a_destination_becomes_a_view_and_is_inlined()
    test_copy_into_a_strided_destination_is_eliminated()
    test_copy_with_dimensions_of_size_one_is_eliminated((1, N), "0, i")
    test_copy_with_dimensions_of_size_one_is_eliminated((N, 1), "i, 0")
    test_copy_with_dimensions_of_size_one_is_eliminated((1, N, 1), "0, i, 0")
    test_source_written_after_the_copy_is_refused()
    test_destination_read_by_the_writers_is_refused()
    test_container_used_elsewhere_is_refused()
    test_other_names_for_the_source_are_refused()
    test_partly_written_container_is_eliminated()
    test_container_that_keeps_its_values_between_runs()
    test_column_handed_to_a_nested_sdfg_is_not_made_a_view()
    test_inline_view_of_the_frontend()
    test_insert_copy_and_eliminate_it_again()
    test_insert_copy_inside_of_a_scope()
    test_insert_copy_inside_of_a_scope_refuses()
    test_insert_copy_refusals()
    test_copy_through_other_memory()
    test_inline_view_refuses_other_containers()
