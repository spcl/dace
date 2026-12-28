# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests for the demotion of symbols that hold data to scalars."""

import ast
import copy

import numpy as np
import pytest

import dace
from dace.autodiff import add_backward_pass
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.passes.demote_non_structural_symbols import DemoteNonStructuralSymbols


def interstate_assignments(sdfg: dace.SDFG) -> dict[str, str]:
    return {k: v for edge in sdfg.all_interstate_edges() for k, v in edge.data.assignments.items()}


def assert_edges_only_read(sdfg: dace.SDFG) -> None:
    """Every interstate assignment is ``symbol = scalar`` or ``symbol = array[index]``."""
    for sd in sdfg.all_sdfgs_recursive():
        for edge in sd.all_interstate_edges():
            for name, value in edge.data.assignments.items():
                tree = ast.parse(value, mode="eval").body
                if isinstance(tree, ast.Subscript):
                    index = {n.id for n in ast.walk(tree.slice) if isinstance(n, ast.Name)}
                    allowed = ast.unparse(tree.value) in sd.arrays and not index & sd.arrays.keys()
                else:
                    allowed = isinstance(sd.arrays.get(value), dace.data.Scalar)
                assert allowed, f"{name} = {value}"


def demote_and_compare(sdfg: dace.SDFG, *calls: dict) -> None:
    """Demotes the symbols of ``sdfg``, and checks the edge rule, idempotence, and the results of ``calls``."""
    original = copy.deepcopy(sdfg)
    original.name = f"{sdfg.name}_original"
    sdfg.validate()
    assert DemoteNonStructuralSymbols().apply_pass(sdfg, {})
    sdfg.validate()
    assert_edges_only_read(sdfg)

    once = sdfg.to_json()
    assert DemoteNonStructuralSymbols().apply_pass(sdfg, {}) is None
    assert sdfg.to_json() == once

    run_original, run_demoted = original.compile(), sdfg.compile()
    for arguments in calls:
        expected, result = copy.deepcopy(arguments), copy.deepcopy(arguments)
        run_original(**expected)
        run_demoted(**result)
        for name in arguments:
            assert np.array_equal(result[name], expected[name]), name
        assert any(not np.array_equal(result[name], arguments[name]) for name in arguments)


def store(state: dace.SDFGState, code: str, memlet: str) -> None:
    """Writes ``code``, an expression of symbols, to ``memlet``."""
    tasklet = state.add_tasklet("store", {}, {"o": None}, f"o = {code}")
    state.add_edge(tasklet, "o", state.add_write(dace.Memlet(memlet).data), None, dace.Memlet(memlet))


def add_path(sdfg: dace.SDFG, src: dace.SDFGState, dst: dace.SDFGState, *edge) -> None:
    """Joins ``src`` and ``dst``, which other paths may join too, by ``InterstateEdge(*edge)`` and an empty state."""
    path = sdfg.add_state()
    sdfg.add_edge(src, path, dace.InterstateEdge(*edge))
    sdfg.add_edge(path, dst, dace.InterstateEdge())


def load(state: dace.SDFGState, source: str, target: str) -> None:
    state.add_nedge(
        state.add_read(dace.Memlet(source).data), state.add_write("R"), dace.Memlet(f"{source} -> [{target}]")
    )


def symbol_program(name: str, symbols: dict[str, dace.typeclass], results: int = 1) -> dace.SDFG:
    """An empty SDFG with ``symbols``, the inputs ``A``, ``B`` and ``k``, and the output ``R``."""
    sdfg = dace.SDFG(name)
    for symbol, dtype in {"k": dace.int64, **symbols}.items():
        sdfg.add_symbol(symbol, dtype)
    sdfg.add_array("A", [6], dace.float64)
    sdfg.add_array("B", [6], dace.int64)
    sdfg.add_array("R", [results], dace.float64)
    return sdfg


def inputs(k: int = 2, results: int = 1) -> dict:
    A = np.random.default_rng(0).random(6) + 1.0
    return {"A": A, "B": np.array([3, 5, 1, 0, 2, 4]), "R": np.zeros(results), "k": k}


@pytest.mark.parametrize(
    "form, value, computed",
    [
        ("symbol", "k", True),
        ("constant", "0", True),
        ("symbol_expression", "k + 1", True),
        ("array_expression", "B[k] * 2 - 1", True),
        ("indirect", "B[B[k]]", True),
        ("indirect_offset", "B[B[k] - k + 1]", True),
        ("array_element", "B[k + 1]", False),
        ("array_end", "B[-1]", False),
    ],
)
def test_index_stays_a_symbol(form, value, computed):
    """``j`` indexes ``A``, so only the computation of its value moves."""
    sdfg = symbol_program(f"demote_index_{form}", {"j": dace.int64})
    use = sdfg.add_state_after(sdfg.add_state(is_start_block=True), assignments={"j": value})
    load(use, "A[j]", "0")
    if not computed:
        assert DemoteNonStructuralSymbols().apply_pass(sdfg, {}) is None
        assert interstate_assignments(sdfg) == {"j": value}
        return
    demote_and_compare(sdfg, inputs(k=2))
    assert "j" in sdfg.symbols
    assert interstate_assignments(sdfg) == {"j": "j_value"}
    assert sdfg.arrays["j_value"].dtype == dace.int64


@pytest.mark.parametrize(
    "form, value",
    [
        ("expression", "0.3 + (1.0 - 0.3) * ((A[0] - 0.8) / 0.2) ** 2 - A[1]"),
        ("array_element", "A[k]"),
        ("indirect", "A[B[k]]"),
        ("symbol", "k"),
    ],
)
def test_data_becomes_a_scalar(form, value):
    sdfg = symbol_program(f"demote_data_{form}", {"z": dace.float64})
    use = sdfg.add_state_after(sdfg.add_state(is_start_block=True), assignments={"z": value})
    store(use, "3.0 - z + 1e-3", "R[0]")
    demote_and_compare(sdfg, inputs())
    assert "z" in sdfg.arrays and "z" not in sdfg.symbols
    assert not interstate_assignments(sdfg)


def test_symbol_used_as_index_and_as_data():
    sdfg = symbol_program("demote_both", {"j": dace.int64}, results=2)
    use = sdfg.add_state_after(sdfg.add_state(is_start_block=True), assignments={"j": "B[k]"})
    load(use, "A[j]", "0")
    store(use, "j * 0.5", "R[1]")
    demote_and_compare(sdfg, inputs(results=2))
    assert "j" in sdfg.symbols
    assert all("j" not in n.free_symbols for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.Tasklet))


def test_computation_that_reads_a_symbol_of_an_earlier_edge():
    """``i`` is only used to compute ``j``, so it becomes a scalar."""
    sdfg = symbol_program("demote_chain", {"i": dace.int64, "j": dace.int64})
    middle = sdfg.add_state_after(sdfg.add_state(is_start_block=True), assignments={"i": "B[k]"})
    use = sdfg.add_state_after(middle, assignments={"j": "i + 1"})
    load(use, "A[j]", "0")
    demote_and_compare(sdfg, inputs(k=0))
    assert "i" in sdfg.arrays and "j" in sdfg.symbols


def test_condition_symbols_stay():
    """``h`` and ``w`` are read by conditions only. Neither condition changes."""
    sdfg = symbol_program("demote_guards", {"h": dace.bool, "w": dace.float64})
    start = sdfg.add_state(is_start_block=True)
    block = ConditionalBlock("guarded")
    branch = ControlFlowRegion("branch", sdfg=sdfg)
    store(branch.add_state(is_start_block=True), "1.0", "R[0]")
    block.add_branch(CodeBlock("h and w < 1.5"), branch)
    otherwise = ControlFlowRegion("otherwise", sdfg=sdfg)
    store(otherwise.add_state(is_start_block=True), "2.0", "R[0]")
    block.add_branch(None, otherwise)
    sdfg.add_node(block)
    sdfg.add_edge(start, block, dace.InterstateEdge(assignments={"h": "A[0] > 1.2", "w": "A[0]"}))
    low, middle, high = inputs(), inputs(), inputs()
    low["A"][0], middle["A"][0], high["A"][0] = 1.1, 1.3, 1.7
    demote_and_compare(sdfg, low, middle, high)
    assert interstate_assignments(sdfg) == {"h": "h_value", "w": "A[0]"}
    assert block.branches[0][0].as_string == CodeBlock("h and w < 1.5").as_string


def test_condition_reads_the_value_from_before_the_edge():
    """The condition of an edge sees the old ``i``, and the assignment runs only if the edge is taken."""
    sdfg = symbol_program("demote_old_value", {"i": dace.int64}, results=2)
    start = sdfg.add_state(is_start_block=True)
    decide = sdfg.add_state_after(start, assignments={"i": "k"})
    join = sdfg.add_state()
    add_path(sdfg, decide, join, "i > 2", {"i": "i - 2"})
    add_path(sdfg, decide, join, "i <= 2 and i > 0", {"i": "i + 3"})
    add_path(sdfg, decide, join, "i <= 0")
    load(join, "A[i]", "0")
    store(join, "i", "R[1]")
    demote_and_compare(sdfg, *(inputs(k, results=2) for k in range(6)))


def test_read_out_of_bounds_does_not_run_on_a_path_not_taken():
    """The edge that reads ``A[B[k]]`` is taken only if ``k`` is an index."""
    sdfg = symbol_program("demote_guarded_read", {"z": dace.float64})
    start = sdfg.add_state(is_start_block=True)
    use = sdfg.add_state()
    add_path(sdfg, start, use, "k < 6", {"z": "A[B[k]]"})
    add_path(sdfg, start, use, "k >= 6", {"z": "-1.0"})
    store(use, "z", "R[0]")
    demote_and_compare(sdfg, inputs(3), inputs(2**40))


@pytest.mark.parametrize(
    "form, value",
    [
        ("and", "k < 6 and A[k] > 1.0"),
        ("ifexp", "A[k] if k < 6 else 7.0"),
        ("indirect", "A[B[k]] if k < 6 else 7.0"),
    ],
)
def test_read_out_of_bounds_does_not_run_if_the_expression_skips_it(form, value):
    sdfg = symbol_program(f"demote_skipped_read_{form}", {"z": dace.float64})
    use = sdfg.add_state_after(sdfg.add_state(is_start_block=True), assignments={"z": value})
    store(use, "z + 1", "R[0]")
    demote_and_compare(sdfg, inputs(3), inputs(2**40))


def test_loop():
    """``n`` bounds the loop and stays, ``c`` only counts. The loop itself does not change."""
    sdfg = symbol_program("demote_loop", {"n": dace.int64, "c": dace.int64})
    start = sdfg.add_state(is_start_block=True)
    loop = LoopRegion("loop", "i < n", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(start, loop, dace.InterstateEdge(assignments={"n": "k + 1", "c": "0"}))
    block = ConditionalBlock("above")
    loop.add_node(block, is_start_block=True)
    branch = ControlFlowRegion("count", sdfg=sdfg)
    branch.add_state_after(branch.add_state(is_start_block=True), assignments={"c": "c + i"})
    block.add_branch(CodeBlock("A[i] > 1.5"), branch)
    store(sdfg.add_state_after(loop), "c", "R[0]")
    demote_and_compare(sdfg, inputs(k=5))
    assert interstate_assignments(sdfg) == {"n": "n_value"}
    assert "c" in sdfg.arrays
    assert [code.as_string for code in loop.get_meta_codeblocks()] == ["(i < n)", "i = 0", "i = (i + 1)"]


def test_counter_of_a_state_machine_loop():
    """``i`` is an index, a loop counter, and data."""
    sdfg = symbol_program("demote_state_machine", {"i": dace.int64}, results=6)
    guard = sdfg.add_state_after(sdfg.add_state(is_start_block=True), assignments={"i": "0"})
    body = sdfg.add_state()
    sdfg.add_edge(guard, body, dace.InterstateEdge("i < k"))
    sdfg.add_edge(body, guard, dace.InterstateEdge(assignments={"i": "i + 1"}))
    sdfg.add_edge(guard, sdfg.add_state(), dace.InterstateEdge("i >= k"))
    store(body, "i * 0.5", "R[i]")
    demote_and_compare(sdfg, inputs(k=5, results=6))


def test_reassigned_argument():
    """``k`` has a value on entry, which one path keeps."""
    sdfg = symbol_program("demote_argument", {}, results=2)
    start = sdfg.add_state(is_start_block=True)
    use = sdfg.add_state()
    add_path(sdfg, start, use, "k > 3", {"k": "k - 3"})
    add_path(sdfg, start, use, "k <= 3")
    load(use, "A[k]", "0")
    store(use, "k", "R[1]")
    demote_and_compare(sdfg, inputs(2, results=2), inputs(5, results=2))
    assert "k" in sdfg.free_symbols


def test_nested_sdfg_receives_data_through_connectors():
    """The nested SDFG computes with ``a``, ``b`` and ``m``, reassigns ``m``, and uses ``j`` as index and as data."""
    inner = dace.SDFG("inner")
    for name in ("a", "b", "m", "own"):
        inner.add_symbol(name, dace.float64)
    for name in ("j", "p"):
        inner.add_symbol(name, dace.int64)
    inner.add_array("A", [6], dace.float64)
    inner.add_array("r", [3], dace.float64)
    first = inner.add_state(is_start_block=True)
    last = inner.add_state_after(first, assignments={"m": "m * 2.0", "own": "a - 1.0"})
    tasklet = last.add_tasklet("combine", {"x": None}, {"o": None}, "o = x * a + b * m + own + j")
    last.add_edge(last.add_read("A"), None, tasklet, "x", dace.Memlet("A[j]"))
    last.add_edge(tasklet, "o", last.add_write("r"), None, dace.Memlet("r[p]"))

    sdfg = symbol_program("demote_nested", {"z": dace.float64, "y": dace.float64, "j": dace.int64}, results=3)
    start = sdfg.add_state(is_start_block=True)
    state = sdfg.add_state_after(start, assignments={"z": "A[0] * 3.0", "j": "2", "y": "A[1]"})
    entry, exit = state.add_map("rows", {"p": "0:3"})
    mapping = {"a": "z", "b": "z * y + p", "j": "j", "m": "y", "p": "p"}
    node = state.add_nested_sdfg(inner, {"A": None}, {"r": None}, mapping)
    state.add_memlet_path(state.add_read("A"), entry, node, dst_conn="A", memlet=dace.Memlet("A[0:6]"))
    state.add_memlet_path(node, exit, state.add_write("R"), src_conn="r", memlet=dace.Memlet("R[0:3]"))

    demote_and_compare(sdfg, inputs(results=3))
    assert node.symbol_mapping.keys() == {"j", "p"}
    assert node.in_connectors.keys() == {"A", "a", "b", "m", "j_value"}


@pytest.mark.parametrize("language", [dace.Language.Python, dace.Language.CPP])
def test_tasklet_in_a_map_reads_the_scalar(language):
    """``p`` is assigned on the edge too, but the map defines the ``p`` its tasklet reads."""
    sdfg = symbol_program(f"demote_map_{language.name}", {"z": dace.float64, "p": dace.int64}, results=6)
    start = sdfg.add_state(is_start_block=True)
    state = sdfg.add_state_after(start, assignments={"z": "A[1]", "p": "7"})
    code = "o = z * p" if language is dace.Language.Python else "o = z * p;"
    state.add_mapped_tasklet(
        "scale", {"p": "0:6"}, {}, code, {"o": dace.Memlet("R[p]")}, external_edges=True, language=language
    )
    demote_and_compare(sdfg, inputs(results=6))
    assert "z" in sdfg.arrays and "p" in sdfg.symbols


def test_none_check_of_an_argument():
    sdfg = symbol_program("demote_none_check", {"given": dace.bool})
    sdfg.arrays["A"].optional = True
    use = sdfg.add_state_after(sdfg.add_state(is_start_block=True), assignments={"given": "A is not None"})
    store(use, "3.0 if given else 4.0", "R[0]")
    demote_and_compare(sdfg, inputs(), {**inputs(), "A": None})


@pytest.mark.autodiff
def test_gradient_of_a_program_with_a_promoted_scalar():
    """Simplification promotes ``z``, as a condition reads it. Its gradient is then lost, unless ``z`` is demoted."""

    @dace.program
    def limiter(X: dace.float64[3], S: dace.float64[1]):
        z = X[0] * X[1]
        if z > 0.5:
            S[0] = z * z * X[2]
        else:
            S[0] = z + X[2]

    def gradient(sdfg: dace.SDFG, X: np.ndarray) -> np.ndarray:
        add_backward_pass(sdfg, outputs=["S"], inputs=["X"], simplify=False)
        result = np.zeros(3)
        sdfg(X=X.copy(), S=np.zeros(1), gradient_X=result, gradient_S=np.ones(1))
        return result

    def value(X: np.ndarray) -> float:
        S = np.zeros(1)
        limiter.f(X, S)
        return S[0]

    promoted = limiter.to_sdfg(simplify=True)
    assert promoted.symbols
    demoted = copy.deepcopy(promoted)
    demoted.name = "limiter_demoted"
    assert DemoteNonStructuralSymbols().apply_pass(demoted, {})
    assert_edges_only_read(demoted)

    step = 1e-6
    for X in (np.array([0.9, 1.3, 0.7]), np.array([0.4, 0.3, 0.7])):
        differences = np.array([(value(X + d) - value(X - d)) / (2 * step) for d in step * np.eye(3)])
        assert np.allclose(gradient(copy.deepcopy(demoted), X), differences, rtol=1e-6)
        assert not np.allclose(gradient(copy.deepcopy(promoted), X), differences, rtol=1e-2)


if __name__ == "__main__":
    test_index_stays_a_symbol("symbol", "k", True)
    test_index_stays_a_symbol("constant", "0", True)
    test_index_stays_a_symbol("symbol_expression", "k + 1", True)
    test_index_stays_a_symbol("array_expression", "B[k] * 2 - 1", True)
    test_index_stays_a_symbol("indirect", "B[B[k]]", True)
    test_index_stays_a_symbol("indirect_offset", "B[B[k] - k + 1]", True)
    test_index_stays_a_symbol("array_element", "B[k + 1]", False)
    test_index_stays_a_symbol("array_end", "B[-1]", False)
    test_data_becomes_a_scalar("expression", "0.3 + (1.0 - 0.3) * ((A[0] - 0.8) / 0.2) ** 2 - A[1]")
    test_data_becomes_a_scalar("array_element", "A[k]")
    test_data_becomes_a_scalar("indirect", "A[B[k]]")
    test_data_becomes_a_scalar("symbol", "k")
    test_symbol_used_as_index_and_as_data()
    test_computation_that_reads_a_symbol_of_an_earlier_edge()
    test_condition_symbols_stay()
    test_condition_reads_the_value_from_before_the_edge()
    test_read_out_of_bounds_does_not_run_on_a_path_not_taken()
    test_read_out_of_bounds_does_not_run_if_the_expression_skips_it("and", "k < 6 and A[k] > 1.0")
    test_read_out_of_bounds_does_not_run_if_the_expression_skips_it("ifexp", "A[k] if k < 6 else 7.0")
    test_read_out_of_bounds_does_not_run_if_the_expression_skips_it("indirect", "A[B[k]] if k < 6 else 7.0")
    test_loop()
    test_counter_of_a_state_machine_loop()
    test_reassigned_argument()
    test_nested_sdfg_receives_data_through_connectors()
    test_tasklet_in_a_map_reads_the_scalar(dace.Language.Python)
    test_tasklet_in_a_map_reads_the_scalar(dace.Language.CPP)
    test_none_check_of_an_argument()
    test_gradient_of_a_program_with_a_promoted_scalar()
