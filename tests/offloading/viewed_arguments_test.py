# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Offloading programs that call a nested program with a slice or a reshaped array: the argument is a view."""

import numpy as np
import pytest

import dace
from dace import nodes
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.offloading.viewed_arguments import inline_nested_sdfgs

N = dace.symbol("N")


@dace.program
def add_steps(a: dace.float64[N]):
    for t in range(3):
        for i in dace.map[0:N]:
            a[i] = a[i] + t


@dace.program
def sum_three_times(x: dace.float64[N], out: dace.float64[1]):
    for t in range(3):
        for i in dace.map[0:N]:
            out[0] += x[i]


@dace.program
def of_a_column(A: dace.float64[N, 10], out: dace.float64[5], c: dace.int64):
    add_steps(A[:, c])


@dace.program
def of_a_row_and_an_element(A: dace.float64[N, 10], out: dace.float64[5], c: dace.int64):
    sum_three_times(A[c, :], out[c : c + 1])


@dace.program
def of_a_reshaped_array(A: dace.float64[20, 10], out: dace.float64[5], c: dace.int64):
    add_steps(np.reshape(A, [200]))


@dace.program
def of_every_column(A: dace.float64[N, 10], out: dace.float64[5], c: dace.int64):
    for k in dace.map[0:10]:
        add_steps(A[:, k])


PROGRAMS = (of_a_column, of_a_row_and_an_element, of_a_reshaped_array, of_every_column)


def expected(program: dace.frontend.python.parser.DaceProgram, a: np.ndarray, out: np.ndarray, c: int) -> None:
    if program is of_a_column:
        a[:, c] += 3
    elif program is of_a_row_and_an_element:
        out[c] += 3 * a[c].sum()
    else:
        a += 3


def is_kernel(node: nodes.Node) -> bool:
    return isinstance(node, nodes.MapEntry) and node.schedule == dace.ScheduleType.GPU_Device


# Reproducer (never remove): offloading refused every nested program that gets a slice (review of #2553)
@pytest.mark.parametrize("simplify", (True, False))
@pytest.mark.parametrize("program", PROGRAMS, ids=lambda program: program.name)
def test_a_program_called_with_a_view_becomes_a_kernel_in_its_loop(
    program: dace.frontend.python.parser.DaceProgram, simplify: bool
):
    sdfg = program.to_sdfg(simplify=simplify)
    sdfg.apply_gpu_transformations(simplify=False)
    assert [node for node, _ in sdfg.all_nodes_recursive() if is_kernel(node)]
    loops = [region for region in sdfg.all_control_flow_regions() if isinstance(region, LoopRegion)]
    assert loops and not [state.label for loop in loops for state in loop.states() if state.label.startswith("copy_")]
    with dace.config.set_temporary("compiler", "cuda", "backend", value="cuda"):
        assert sdfg.generate_code()


@pytest.mark.parametrize("program", PROGRAMS, ids=lambda program: program.name)
def test_inlining_through_a_view_keeps_the_values(program: dace.frontend.python.parser.DaceProgram):
    sdfg = program.to_sdfg()
    sdfg.name = f"inlined_{sdfg.name}"
    inline_nested_sdfgs(sdfg)
    sdfg.validate()
    assert not [n for state in sdfg.states() for n in state.scope_children()[None] if isinstance(n, nodes.NestedSDFG)]
    check_values(program, sdfg)


@pytest.mark.gpu
@pytest.mark.parametrize("program", PROGRAMS, ids=lambda program: program.name)
def test_a_program_called_with_a_view_computes_the_same_on_the_gpu(program: dace.frontend.python.parser.DaceProgram):
    sdfg = program.to_sdfg()
    sdfg.name = f"offloaded_{sdfg.name}"
    sdfg.apply_gpu_transformations()
    check_values(program, sdfg)


def check_values(program: dace.frontend.python.parser.DaceProgram, sdfg: dace.SDFG) -> None:
    rows = 10 if program is of_a_row_and_an_element else 20
    a, out = np.random.default_rng(0).random((rows, 10)), np.ones(5)
    want_a, want_out = a.copy(), out.copy()
    expected(program, want_a, want_out, 2)
    symbols = {"N": rows} if "N" in sdfg.free_symbols else {}
    sdfg(**{name: value for name, value in dict(A=a, out=out, c=2).items() if name in sdfg.arglist()}, **symbols)
    np.testing.assert_allclose(a, want_a)
    np.testing.assert_allclose(out, want_out)


def test_a_view_that_is_written_and_read_in_one_node_is_formed_twice():
    inner = dace.SDFG("inner")
    inner.add_array("a", [N], dace.float64, strides=[2])
    inner.add_array("b", [N], dace.float64)
    first = inner.add_state(is_start_block=True)
    both = first.add_access("a")
    first.add_mapped_tasklet(
        "fill", {"i": "0:N"}, {}, "o = 1.0", {"o": dace.Memlet("a[i]")}, output_nodes={"a": both}, external_edges=True
    )
    first.add_mapped_tasklet(
        "use",
        {"i": "0:N"},
        {"v": dace.Memlet("a[i]")},
        "o = v",
        {"o": dace.Memlet("b[i]")},
        input_nodes={"a": both},
        external_edges=True,
    )
    inner.add_state_after(first).add_mapped_tasklet(
        "again", {"i": "0:N"}, {"v": dace.Memlet("b[i]")}, "o = v + 1", {"o": dace.Memlet("b[i]")}, external_edges=True
    )
    sdfg = dace.SDFG("written_and_read")
    sdfg.add_array("A", [N, 2], dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    sdfg.add_view("column", [N], dace.float64, strides=[2])
    state = sdfg.add_state()
    call = state.add_nested_sdfg(inner, {"b"}, {"a", "b"}, symbol_mapping={"N": N})
    view = state.add_access("column")
    state.add_edge(state.add_read("B"), None, call, "b", dace.Memlet("B[0:N]"))
    state.add_edge(call, "b", state.add_write("B"), None, dace.Memlet("B[0:N]"))
    state.add_edge(call, "a", view, None, dace.Memlet("column[0:N]"))
    state.add_edge(view, "views", state.add_write("A"), None, dace.Memlet("A[0:N, 1]"))
    assert inline_nested_sdfgs(sdfg) == 1
    sdfg.validate()
    a, b = np.zeros((20, 2)), np.zeros(20)
    sdfg(A=a, B=b, N=20)
    np.testing.assert_array_equal(a, np.repeat([[0.0, 1.0]], 20, axis=0))
    np.testing.assert_array_equal(b, np.full(20, 2.0))


if __name__ == "__main__":
    for program in PROGRAMS:
        for simplify in (True, False):
            test_a_program_called_with_a_view_becomes_a_kernel_in_its_loop(program, simplify)
        test_inlining_through_a_view_keeps_the_values(program)
        # test_a_program_called_with_a_view_computes_the_same_on_the_gpu(program)  # needs a GPU
    test_a_view_that_is_written_and_read_in_one_node_is_formed_twice()
