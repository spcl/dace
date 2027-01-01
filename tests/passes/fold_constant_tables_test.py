# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""FoldConstantTables on its own: which fills become constants, and that the program still computes the same."""

import numpy as np
import pytest

import dace
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.passes import FoldConstantTables


def fill(state: dace.SDFGState, literals: list[str], name: str = "table"):
    """One input-less tasklet per element, ``name[i] = literal``, as a Fortran ``DATA`` statement gives."""
    table = state.add_write(name)
    for i, literal in enumerate(literals):
        tasklet = state.add_tasklet(f"fill_{i}", {}, {"o"}, f"o = {literal}")
        state.add_edge(tasklet, "o", table, None, dace.Memlet(f"{name}[{i}]"))


def filled_table(name: str, literals: list[str], dtype: dace.dtypes.typeclass, table: str):
    """An SDFG that fills ``table`` in its first state and copies it to ``out`` in the second one."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("out", [len(literals)], dtype)
    sdfg.add_array(table, [len(literals)], dtype, transient=True)
    state = sdfg.add_state("fill", is_start_block=True)
    fill(state, literals, table)
    use = sdfg.add_state_after(state, "use")
    use.add_mapped_tasklet(
        "copy",
        {"i": f"0:{len(literals)}"},
        {"inp": dace.Memlet(f"{table}[i]")},
        "o = inp",
        {"o": dace.Memlet("out[i]")},
        external_edges=True,
    )
    return sdfg


VALUES = [
    (dace.float64, ["0.1", "-0.0", "1e999", "5e-324"], [0.1, -0.0, np.inf, 5e-324]),
    (dace.float32, ["0.1", "-1e999"], [0.1, -np.inf]),
    (dace.int64, ["-9223372036854775808", "9223372036854775807"], [-(2**63), 2**63 - 1]),
    # A negative literal stored in an unsigned integer wraps around, as the assignment in the tasklet does
    (dace.uint64, ["-1", "0"], [2**64 - 1, 0]),
    (dace.bool_, ["True", "False"], [True, False]),
]


# Reproducer (never remove): a folded table named like a C function did not compile, and -0.0, int64 minimum and a
# negative literal in an unsigned table changed or failed (#2827)
@pytest.mark.parametrize("dtype,literals,expected", VALUES, ids=[str(case[0]) for case in VALUES])
def test_a_table_filled_once_with_literals_becomes_a_constant_of_the_same_bits(dtype, literals, expected):
    # A constant of the table's own name would redeclare the C library's ``exp``
    sdfg = filled_table(f"exact_{dtype}", literals, dtype, table="exp")

    assert FoldConstantTables().apply_pass(sdfg, {}) == {"exp": "const_exp"}
    sdfg.validate()
    assert next(state for state in sdfg.states() if state.label == "fill").number_of_nodes() == 0

    expected = np.array(expected, dtype=dtype.as_numpy_dtype())
    out = np.zeros_like(expected)
    sdfg(out=out)
    assert out.tobytes() == expected.tobytes(), out


def test_a_folded_table_keeps_its_layout():
    """The table has Fortran order, padding, a lower bound of one and a persistent lifetime."""
    values = np.arange(6, dtype=np.float64).reshape(2, 3) + 0.5
    sdfg = dace.SDFG("layout")
    sdfg.add_array("out", [2, 3], dace.float64)
    sdfg.add_array(
        "table",
        [2, 3],
        dace.float64,
        transient=True,
        strides=[1, 4],
        total_size=12,
        offset=[-1, -1],
        lifetime=dace.AllocationLifetime.Persistent,
    )
    state = sdfg.add_state("fill", is_start_block=True)
    table = state.add_write("table")
    for (i, j), value in np.ndenumerate(values):
        tasklet = state.add_tasklet(f"fill_{i}_{j}", {}, {"o"}, f"o = {value}")
        state.add_edge(tasklet, "o", table, None, dace.Memlet(f"table[{i + 1}, {j + 1}]"))
    use = sdfg.add_state_after(state, "use")
    use.add_mapped_tasklet(
        "copy",
        {"i": "0:2", "j": "0:3"},
        {"inp": dace.Memlet("table[i + 1, j + 1]")},
        "o = inp",
        {"o": dace.Memlet("out[i, j]")},
        external_edges=True,
    )

    assert FoldConstantTables().apply_pass(sdfg, {}) == {"table": "const_table"}
    sdfg.validate()
    out = np.zeros((2, 3))
    sdfg(out=out)
    np.testing.assert_array_equal(out, values)


def filled_in(region_of) -> dace.SDFG:
    """A table of two elements, filled in the state that ``region_of`` makes, then read."""
    sdfg = dace.SDFG("filled_in")
    sdfg.add_symbol("s", dace.int32)
    sdfg.add_array("out", [2], dace.float64)
    sdfg.add_array("table", [2], dace.float64, transient=True)
    block, state = region_of(sdfg)
    fill(state, ["1.0", "2.0"])
    use = sdfg.add_state_after(block, "use")
    use.add_edge(use.add_read("table"), None, use.add_write("out"), None, dace.Memlet("table[0:2] -> [0:2]"))
    return sdfg


def in_a_loop(sdfg: dace.SDFG):
    loop = LoopRegion("loop", "r < 2", "r", "r = 0", "r = r + 1")
    sdfg.add_node(loop, is_start_block=True)
    return loop, loop.add_state("fill", is_start_block=True)


def in_a_branch(sdfg: dace.SDFG):
    block = ConditionalBlock("branch")
    sdfg.add_node(block, is_start_block=True)
    body = ControlFlowRegion("then", sdfg)
    block.add_branch("s > 0", body)
    return block, body.add_state("fill", is_start_block=True)


def top_level(sdfg: dace.SDFG):
    state = sdfg.add_state("fill", is_start_block=True)
    return state, state


def partial_fill(sdfg: dace.SDFG):
    state = list(sdfg.states())[0]
    state.remove_node(next(node for node in state.nodes() if isinstance(node, dace.nodes.Tasklet)))


def second_write(sdfg: dace.SDFG):
    use = list(sdfg.states())[-1]
    fill(sdfg.add_state_after(use, "rewrite"), ["7.0"])


def accumulating_fill(sdfg: dace.SDFG):
    list(sdfg.states())[0].edges()[0].data.wcr = "lambda a, b: a + b"


def symbol_fill(sdfg: dace.SDFG):
    list(sdfg.states())[0].source_nodes()[0].code.as_string = "o = s"


def fill_with_two_statements(sdfg: dace.SDFG):
    list(sdfg.states())[0].source_nodes()[0].code.as_string = "t = 1.0\no = t"


def external_lifetime(sdfg: dace.SDFG):
    sdfg.arrays["table"].lifetime = dace.AllocationLifetime.External


def half_precision(sdfg: dace.SDFG):
    sdfg.arrays["table"].dtype = dace.float16  # CUDA has no constexpr constructor for it, nor for complex numbers


def reference_to_it(sdfg: dace.SDFG):
    sdfg.add_reference("ref", [2], dace.float64)
    use = list(sdfg.states())[-1]
    use.add_edge(use.add_read("table"), None, use.add_access("ref"), "set", dace.Memlet("table[0:2]"))


def cpp_tasklet(state: dace.SDFGState, name: str):
    tasklet = state.add_tasklet("cpp", {"p": dace.pointer(dace.float64)}, {}, "p[0] = 3;", language=dace.Language.CPP)
    state.add_edge(state.add_read(name), None, tasklet, "p", dace.Memlet(f"{name}[0:2]"))


def cpp_reader(sdfg: dace.SDFG):
    cpp_tasklet(list(sdfg.states())[-1], "table")


def cpp_reader_of_a_view(sdfg: dace.SDFG):
    sdfg.add_view("view", [2], dace.float64)
    use = list(sdfg.states())[-1]
    entry, exit_node = use.add_map("map", {"i": "0:1"})  # the pass refuses every view outside a map
    view = use.add_access("view")
    use.add_memlet_path(use.add_read("table"), entry, view, dst_conn="views", memlet=dace.Memlet("table[0:2]"))
    tasklet = use.add_tasklet("cpp", {"p": dace.pointer(dace.float64)}, {}, "p[0] = 3;", language=dace.Language.CPP)
    use.add_edge(view, None, tasklet, "p", dace.Memlet("view[0:2]"))
    use.add_nedge(tasklet, exit_node, dace.Memlet())


def cpp_reader_in_a_nested_sdfg(sdfg: dace.SDFG):
    nested = dace.SDFG("nested")
    nested.add_array("inner", [2], dace.float64)
    cpp_tasklet(nested.add_state(), "inner")
    use = list(sdfg.states())[-1]
    node = use.add_nested_sdfg(nested, {"inner"}, {})
    use.add_edge(use.add_read("table"), None, node, "inner", dace.Memlet("table[0:2]"))


def library_node(sdfg: dace.SDFG):
    use = list(sdfg.states())[-1]
    reduce = use.add_reduce("lambda a, b: a + b", None, 0)
    use.add_edge(use.add_read("table"), None, reduce, None, dace.Memlet("table[0:2]"))
    use.add_edge(reduce, None, use.add_write("out"), None, dace.Memlet("out[0]"))


REFUSED = [
    (in_a_loop, None),
    (in_a_branch, None),
    (top_level, partial_fill),
    (top_level, second_write),
    (top_level, accumulating_fill),
    (top_level, symbol_fill),
    (top_level, fill_with_two_statements),
    (top_level, external_lifetime),
    (top_level, half_precision),
    (top_level, reference_to_it),
    (top_level, cpp_reader),
    (top_level, cpp_reader_of_a_view),
    (top_level, cpp_reader_in_a_nested_sdfg),
    (top_level, library_node),
]


def test_the_table_of_the_refused_cases_folds_without_their_change():
    assert FoldConstantTables().apply_pass(filled_in(top_level), {}) == {"table": "const_table"}


# Reproducer (never remove): a table filled in a branch or written through a reference or a C++ tasklet became a
# constant, so the program did not compile or wrote read-only memory (#2827)
@pytest.mark.parametrize("region_of,change", REFUSED, ids=[(change or region).__name__ for region, change in REFUSED])
def test_a_table_that_may_hold_other_values_is_left_alone(region_of, change):
    sdfg = filled_in(region_of)
    if change is not None:
        change(sdfg)
    assert FoldConstantTables().apply_pass(sdfg, {}) is None
    assert "table" in sdfg.arrays and not sdfg.constants


# Reproducer (never remove): one literal written to an array of symbolic size crashed the folding (#2553)
def test_an_array_of_symbolic_size_is_no_constant_table():
    sdfg = dace.SDFG("symbolic_size")
    sdfg.add_symbol("N", dace.int32)
    sdfg.add_transient("table", ["N"], dace.float64)
    fill(sdfg.add_state(), ["3.0"])
    assert FoldConstantTables().apply_pass(sdfg, {}) is None


# Reproducer (never remove): a kernel got a host pointer to the folded table through this view (review of #2553)
def test_a_table_viewed_outside_a_map_is_not_folded():
    sdfg = dace.SDFG("viewed_table")
    sdfg.add_array("A", [2], dace.float64)
    sdfg.add_transient("T", [2], dace.float64)
    sdfg.add_view("V", [2], dace.float64)
    fill = sdfg.add_state(is_start_block=True)
    table = fill.add_access("T")
    for index, value in enumerate((0.5, 1.5)):
        store = fill.add_tasklet(f"store_{index}", {}, {"o"}, f"o = {value}")
        fill.add_edge(store, "o", table, None, dace.Memlet(f"T[{index}]"))
    use = sdfg.add_state_after(fill)
    view = use.add_access("V")
    use.add_edge(use.add_read("T"), None, view, "views", dace.Memlet("T[0:2]"))
    use.add_mapped_tasklet(
        "read",
        {"i": "0:2"},
        {"v": dace.Memlet("V[i]")},
        "o = v",
        {"o": dace.Memlet("A[i]")},
        input_nodes={"V": view},
        external_edges=True,
    )
    assert FoldConstantTables().apply_pass(sdfg, {}) is None


if __name__ == "__main__":
    for case in VALUES:
        test_a_table_filled_once_with_literals_becomes_a_constant_of_the_same_bits(*case)
    test_a_folded_table_keeps_its_layout()
    test_the_table_of_the_refused_cases_folds_without_their_change()
    for case in REFUSED:
        test_a_table_that_may_hold_other_values_is_left_alone(*case)
    test_an_array_of_symbolic_size_is_no_constant_table()
    test_a_table_viewed_outside_a_map_is_not_folded()
