# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Contains test cases for the work depth analysis."""

import warnings

import numpy as np
import pytest
import sympy as sp
from pytest import raises

import dace
from dace import symbolic
from dace.frontend.python.parser import DaceProgram
from dace.libraries.blas import Ger
from dace.libraries.linalg import TensorTranspose
from dace.libraries.sort import IntegerSort, ScatterConflictCheck, Sort
from dace.libraries.standard import ArgMax, CountLibraryNode, CShift, FindFirst, Norm2, Scan, ScanOp
from dace.libraries.standard.nodes.find_first import INDEX_NAME as FIND_FIRST_INDEX
from dace.libraries.standard.nodes.state_scan import StateScan, StateScanKind
from dace.sdfg.performance_evaluation.helpers import get_static_symbols, get_uuid
from dace.sdfg.performance_evaluation.work_depth import (
    analyze_sdfg,
    count_arithmetic_ops_code,
    count_depth_code,
    get_tasklet_avg_par,
    get_tasklet_work_depth,
    maximize_over_range,
)
from dace.sdfg.state import LoopRegion
from dace.sdfg.utils import inline_control_flow_regions
from dace.symbolic import SymbolicType, pystr_to_symbolic, simplify
from dace.transformation.dataflow import MapExpansion
from dace.transformation.interstate import NestSDFG

N = dace.symbol("N")
M = dace.symbol("M")
K = dace.symbol("K")


@dace.program
def single_map(x: dace.float64[N], y: dace.float64[N], z: dace.float64[N]):
    z[:] = x + y


@dace.program
def single_for_loop(x: dace.float64[N], y: dace.float64[N]):
    for i in range(N):
        x[i] += y[i]


@dace.program
def if_else(x: dace.int64[1000], y: dace.int64[1000], z: dace.int64[1000], sum: dace.int64[1]):
    if x[10] > 50:
        z[:] = x + y  # 1000 work, 1 depth
    else:
        for i in range(100):  # 100 work, 100 depth
            sum += x[i]


@dace.program
def if_else_sym(x: dace.int64[N], y: dace.int64[N], z: dace.int64[N], sum: dace.int64[1]):
    if x[10] > 50:
        z[:] = x + y  # N work, 1 depth
    else:
        for i in range(K):  # K work, K depth
            sum += x[i]


@dace.program
def nested_sdfg(x: dace.float64[N], y: dace.float64[N], z: dace.float64[N]):
    single_map(x, y, z)
    single_for_loop(x, y)


@dace.program
def nested_maps(x: dace.float64[N, M], y: dace.float64[N, M], z: dace.float64[N, M]):
    z[:, :] = x + y


@dace.program
def nested_for_loops(x: dace.float64[N], y: dace.float64[K]):
    for i in range(N):
        for j in range(K):
            x[i] += y[j]


@dace.program
def nested_if_else(x: dace.int64[N], y: dace.int64[N], z: dace.int64[N], sum: dace.int64[1]):
    if x[10] > 50:
        if x[9] > 40:
            z[:] = x + y  # N work, 1 depth
        z[:] += 2 * x  # 2*N work, 2 depth     --> total outer if: 3*N work, 3 depth
    elif y[9] > 30:
        for i in range(K):
            sum += x[i]  # K work, K depth
    else:
        for j in range(M):
            sum += x[j]  # M work, M depth
        z[:] = x + y  # N work, depth 1       --> total inner else: M+N work, M+1 depth
        # --> total outer else: Max(K, M+N) work, Max(K, M+1) depth
        # --> total over both branches: Max(K, M+N, 3*N) work, Max(K, M+1, 3) depth


@dace.program
def max_of_positive_symbol(x: dace.float64[N]):
    if x[0] > 0:
        for i in range(2 * N):  # work 2*N^2, depth 2*N
            x += 1
    else:
        for j in range(3 * N):  # work 3*N^2, depth 3*N
            x += 1
            # total is work 3*N^2, depth 3*N without any max


@dace.program
def multiple_array_sizes(
    x: dace.int64[N],
    y: dace.int64[N],
    z: dace.int64[N],
    x2: dace.int64[M],
    y2: dace.int64[M],
    z2: dace.int64[M],
    x3: dace.int64[K],
    y3: dace.int64[K],
    z3: dace.int64[K],
):
    if x[0] > 0:
        z[:] = 2 * x + y  # work 2*N, depth 2
    elif x[1] > 0:
        z2[:] = 2 * x2 + y2  # work 2*M + 3, depth 5
        z2[0] += 3 + z[1] + z[2]
    elif x[2] > 0:
        z3[:] = 2 * x3 + y3  # work 2*K, depth 2
    elif x[3] > 0:
        z[:] = 3 * x + y + 1  # work 3*N, depth 3
        # --> work= Max(3*N, 2*M, 2*K) and depth = 5


@dace.program
def unbounded_while_do(x: dace.float64[N]):
    while x[0] < 100:
        x += 1


@dace.program
def unbounded_nonnegify(x: dace.float64[N]):
    while x[0] < 100:
        if x[1] < 42:
            x += 3 * x
        else:
            x += x


@dace.program
def break_for_loop(x: dace.float64[N]):
    for i in range(N):
        if x[i] > 100:
            break
        x += 1


@dace.program
def break_while_loop(x: dace.float64[N]):
    while x[0] > 10:
        if x[1] > 100:
            break
        x += 1


@dace.program
def early_return(x: dace.float64[N]):
    if x[0] > 0:
        return
    x += 1


@dace.program
def sequntial_ifs(x: dace.float64[N + 1], y: dace.float64[M + 1]):  # --> cannot assume N, M to be positive
    if x[0] > 5:
        x[:] += 1  # N+1 work, 1 depth
    else:
        for i in range(M):  # M work, M depth
            y[i + 1] += y[i]
    if M > N:
        y[: N + 1] += x[:]  # N+1 work, 1 depth
    else:
        x[: M + 1] += y[:]  # M+1 work, 1 depth
    # -->   Work:  Max(N+1, M) + Max(N+1, M+1)
    #       Depth: Max(1, M) + 1


@dace.program
def reduction_library_node(x: dace.float64[456]):
    return np.sum(x)


@dace.program
def reduction_library_node_symbolic(x: dace.float64[N]):
    return np.sum(x)


@dace.program
def gemm_library_node(x: dace.float64[456, 200], y: dace.float64[200, 111], z: dace.float64[456, 111]):
    z[:] = x @ y


@dace.program
def gemm_library_node_symbolic(x: dace.float64[M, K], y: dace.float64[K, N], z: dace.float64[M, N]):
    z[:] = x @ y


@dace.program
def loop_var_dependent_work(x: dace.float64[N], y: dace.float64[N], z: dace.float64[N]):
    for i in range(1, N + 1):
        z[i - 1] = np.dot(x[:i], y[:i])


# (sdfg, (expected_work, expected_depth))
work_depth_test_cases: dict[str, tuple[DaceProgram, tuple[SymbolicType, SymbolicType]]] = {
    "single_map": (single_map, (N, 1)),
    "single_for_loop": (single_for_loop, (N, N)),
    "if_else": (if_else, (1000, 100)),
    "if_else_sym": (if_else_sym, (sp.Max(K, N), sp.Max(1, K))),
    "nested_sdfg": (nested_sdfg, (2 * N, N + 1)),
    "nested_maps": (nested_maps, (M * N, 1)),
    "nested_for_loops": (nested_for_loops, (K * N, K * N)),
    "nested_if_else": (nested_if_else, (sp.Max(K, 3 * N, M + N), sp.Max(3, K, M + 1))),
    "max_of_positive_symbols": (max_of_positive_symbol, (3 * N**2, 3 * N)),
    "multiple_array_sizes": (multiple_array_sizes, (sp.Max(2 * K, 3 * N, 2 * M + 3), 5)),
    "unbounded_while_do": (
        unbounded_while_do,
        (dace.symbol("num_execs_0_0", nonnegative=True) * N, dace.symbol("num_execs_0_0", nonnegative=True)),
    ),
    # We get this Max(1, num_execs), since it is a do-while loop, but the num_execs symbol does not capture this.
    "unbounded_nonnegify": (
        unbounded_nonnegify,
        (2 * dace.symbol("num_execs_0_0", nonnegative=True) * N, 2 * dace.symbol("num_execs_0_0", nonnegative=True)),
    ),
    "sequential_ifs": (sequntial_ifs, (sp.Max(N + 1, M) + sp.Max(N + 1, M + 1), sp.Max(1, M) + 1)),
    "reduction_library_node": (reduction_library_node, (456, sp.log(456) / sp.log(2))),
    "reduction_library_node_symbolic": (reduction_library_node_symbolic, (N, sp.log(N) / sp.log(2))),
    "gemm_library_node": (gemm_library_node, (2 * 456 * 200 * 111, sp.log(200) / sp.log(2))),
    "gemm_library_node_symbolic": (gemm_library_node_symbolic, (2 * M * K * N, sp.Max(1, sp.log(K) / sp.log(2)))),
    "loop_var_dependent_work": (
        loop_var_dependent_work,
        (N**2, N + sp.Sum(sp.log(dace.symbol("i") + 1), (dace.symbol("i"), 0, N - 1)) / sp.log(2)),
    ),
}


def assert_symbolically_equal(res: sp.Expr, correct: sp.Expr) -> None:
    """Assert that an analysis result is exactly the expected value, whatever shape sympy left it in."""
    # sympy.simplify is not idempotent on logs of composite integers (log(456)/log(2) and
    # 3 + log(57)/log(2) map to each other), so the shape of a result depends on how many times the
    # traversal simplified it, which in turn depends on the SDFG's state count. Compare values.
    assert res.expand() == correct.expand() or simplify(res - correct) == 0


@pytest.mark.parametrize("test_name", list(work_depth_test_cases.keys()))
def test_work_depth(test_name):
    if dace.Config.get_bool("optimizer", "automatic_simplification") == False and test_name in [
        "unbounded_while_do",
        "unbounded_nonnegify",
    ]:
        pytest.skip("Malformed loop when not simplifying")
    test, correct = work_depth_test_cases[test_name]
    w_d_map: dict[str, sp.Expr] = {}
    sdfg = test.to_sdfg()
    if "nested_sdfg" in test.name:
        sdfg.apply_transformations(NestSDFG)
    if "nested_maps" in test.name:
        sdfg.apply_transformations(MapExpansion)

    analyze_sdfg(sdfg, w_d_map, get_tasklet_work_depth, [], False)
    res = w_d_map[get_uuid(sdfg)]
    correct = (pystr_to_symbolic(correct[0]), pystr_to_symbolic(correct[1]))
    assert_symbolically_equal(res[0], correct[0])
    assert_symbolically_equal(res[1], correct[1])


# (sdfg, expected_avg_par)
tests_cases_avg_par = {
    "single_map": (single_map, N),
    "single_for_loop": (single_for_loop, 1),
    "if_else": (if_else, 1),
    "nested_sdfg": (nested_sdfg, 2 * N / (N + 1)),
    "nested_maps": (nested_maps, N * M),
    "nested_for_loops": (nested_for_loops, 1),
    "max_of_positive_symbol": (max_of_positive_symbol, N),
    "unbounded_while_do": (unbounded_while_do, N),
    "unbounded_nonnegify": (unbounded_nonnegify, N),
    "reduction_library_node": (reduction_library_node, 456 / (sp.log(456) / sp.log(2))),
    "reduction_library_node_symbolic": (reduction_library_node_symbolic, N * sp.log(2) / sp.log(N)),
    "gemm_library_node": (gemm_library_node, 2 * 456 * 200 * 111 / (sp.log(200) / sp.log(2))),
    "gemm_library_node_symbolic": (gemm_library_node_symbolic, 2 * K * M * N / sp.Max(1, sp.log(K) / sp.log(2))),
}


@pytest.mark.parametrize("test_name", list(tests_cases_avg_par.keys()))
def test_avg_par(test_name: str):
    if dace.Config.get_bool("optimizer", "automatic_simplification") == False and test_name in [
        "unbounded_while_do",
        "unbounded_nonnegify",
    ]:
        pytest.skip("Malformed loop when not simplifying")

    test, correct = tests_cases_avg_par[test_name]
    w_d_map: dict[str, tuple[sp.Expr, sp.Expr]] = {}
    sdfg = test.to_sdfg()
    if "nested_sdfg" in test_name:
        sdfg.apply_transformations(NestSDFG)
    if "nested_maps" in test_name:
        sdfg.apply_transformations(MapExpansion)

    analyze_sdfg(sdfg, w_d_map, get_tasklet_avg_par, [], False)
    res = w_d_map[get_uuid(sdfg)]
    correct = pystr_to_symbolic(correct)
    assert_symbolically_equal(res, correct)


@pytest.mark.parametrize("prog", [break_for_loop, break_while_loop, early_return])
def test_work_depth_bails_on_nonlocal_exit(prog: DaceProgram):
    """``break`` / ``continue`` / ``return`` are not supported (non-local exits are not modeled);
    the analysis must warn and produce a zero (work, depth) result rather than a wrong one."""
    sdfg = prog.to_sdfg()
    w_d_map: dict[str, sp.Expr] = {}
    with pytest.warns(UserWarning, match="structured control flow"):
        analyze_sdfg(sdfg, w_d_map, get_tasklet_work_depth, [], False)
    assert w_d_map[get_uuid(sdfg)] == (0, 0)


@pytest.mark.parametrize("outer_only", [False, True])
def test_map_write_conflict_work(outer_only: bool):
    """Count the reduction recorded only after the map exit in #2755."""
    sdfg = dace.SDFG("map_write_conflict_work")
    sdfg.add_array("x", [4], dace.float64)
    sdfg.add_array("out", [1], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("accumulate", {"i": "0:4"})
    tasklet = state.add_tasklet("multiply", {"value"}, {"product"}, "product = 2 * value")
    state.add_memlet_path(state.add_read("x"), entry, tasklet, dst_conn="value", memlet=dace.Memlet("x[i]"))
    state.add_memlet_path(
        tasklet,
        exit_node,
        state.add_write("out"),
        src_conn="product",
        memlet=dace.Memlet("out[0]", wcr="lambda a, b: a + b"),
    )
    if outer_only:
        state.out_edges(tasklet)[0].data.wcr = None
    sdfg.validate()

    results = {}
    analyze_sdfg(sdfg, results, get_tasklet_work_depth, [], False)
    assert results[get_uuid(sdfg)] == (8, 5)
    assert results[get_uuid(tasklet, state)][1] == 2


def test_work_depth_bails_on_unstructured_control_flow():
    """Inlined control flow (LoopRegions / ConditionalBlocks flattened to a legacy state machine)
    is not supported; the analysis must warn and produce a zero (work, depth) result."""
    sdfg = single_for_loop.to_sdfg()
    inline_control_flow_regions(sdfg)
    for sd in sdfg.all_sdfgs_recursive():
        sd.using_explicit_control_flow = False
    w_d_map: dict[str, sp.Expr] = {}
    with pytest.warns(UserWarning, match="structured control flow"):
        analyze_sdfg(sdfg, w_d_map, get_tasklet_work_depth, [], False)
    assert w_d_map[get_uuid(sdfg)] == (0, 0)


@dace.program
def two_loops(x: dace.float64[N], y: dace.float64[M]):
    for i in range(N):
        x[i] += 1.0
    for j in range(M):
        y[j] = y[j] * 2.0 + 1.0


def test_each_loop_records_its_own_work_and_depth():
    """Every block is keyed by its region and index, so two loops never share one entry of the map."""
    sdfg = two_loops.to_sdfg()
    loops = [b for b in sdfg.nodes() if isinstance(b, LoopRegion)]
    assert len(loops) == 2, "the frontend keeps both loops as LoopRegions, else this tests nothing"
    w_d_map: dict[str, tuple[sp.Expr, sp.Expr]] = {}

    analyze_sdfg(sdfg, w_d_map, get_tasklet_work_depth, [], False)

    assert [w_d_map[get_uuid(loop)] for loop in loops] == [(N, N), (2 * M, 2 * M)]


x, y, z, a = dace.symbol("x"), dace.symbol("y"), dace.symbol("z"), dace.symbol("a")

# (expr, assumptions, result)
assumptions_tests = [
    (sp.Max(x, y), ["x>y"], x),
    (sp.Max(x, y, z), ["x>y"], sp.Max(x, z)),
    (sp.Max(x, y), ["x==y"], y),
    (sp.Max(x, 11) + sp.Max(x, 3), ["x<11"], 11 + sp.Max(x, 3)),
    (sp.Max(x, 11) + sp.Max(x, 3), ["x<11", "x>3"], 11 + x),
    (sp.Max(x, 11), ["x>5", "x>3", "x>11"], x),
    (sp.Max(x, 11), ["x==y", "x>11"], y),
    (sp.Max(x, 11) + sp.Max(a, 5), ["a==b", "b==c", "c==x", "a<11", "c>7"], x + 11),
    (sp.Max(x, 11) + sp.Max(a, 5), ["a==b", "b==c", "c==x", "b==7"], 18),
    (sp.Max(x, y), ["y>x", "y==1000"], 1000),
    (sp.Max(x, y), ["y<x", "y==1000"], x),
    # Needs the deduced M > N
    (sp.Max(M, N), ["N>0", "N<5", "M>5"], M),
]

# These assumptions contradict each other.
tests_for_exception = [
    ["x>10", "x<9"],
    ["x==y", "x>10", "y<9"],
    ["a==b", "b==c", "c==d", "d==e", "e==f", "x==y", "y==z", "z>b", "x==5", "d==100"],
    ["x==5", "x<4"],
]


@pytest.mark.parametrize("expr,assums,res", assumptions_tests)
def test_assumption_system(expr: sp.Expr, assums: list[str], res: sp.Expr):
    facts = symbolic.Facts(map(symbolic.as_relation, assums), frozenset())
    simplified, res = simplify(expr, facts), sp.sympify(res)
    # Equal under the assumptions, whichever of equal symbols the result is written in
    assert not (simplified.atoms(sp.Max) | simplified.atoms(sp.Min)) - (res.atoms(sp.Max) | res.atoms(sp.Min))
    assert symbolic.ask(symbolic.Relation(symbolic.RelationKind.EQ, simplified, res), facts) is symbolic.Truth.TRUE


@pytest.mark.parametrize("assumptions", tests_for_exception)
def test_assumption_system_contradictions(assumptions):
    with raises(symbolic.InconsistentPremisesError):
        symbolic.Facts(map(symbolic.as_relation, assumptions), frozenset())


def test_depth_counter_vs_work_counter():
    """
    Test that the DepthCounter correctly computes depth (longest chain of dependent operations)
    which can differ from work (total number of operations).
    Depth measures the critical path through the expression tree, while work measures
    the total number of operations.
    """
    # Test case 1: (a + b) * (c + d)
    # Work = 3 (two additions + one multiplication)
    # Depth = 2 (additions can be parallel, then multiplication)
    code1 = "(a + b) * (c + d)"
    assert count_arithmetic_ops_code(code1) == 3, "Work should be 3"
    assert count_depth_code(code1) == 2, "Depth should be 2"

    # Test case 2: a + b + c + d (left-associative: ((a + b) + c) + d)
    # Work = 3 (three additions)
    # Depth = 3 (sequential chain of additions)
    code2 = "a + b + c + d"
    assert count_arithmetic_ops_code(code2) == 3, "Work should be 3"
    assert count_depth_code(code2) == 3, "Depth should be 3"

    # Test case 3: (a + b) * (c + d) + (e + f) * (g + h)
    # Work = 7 (4 additions + 2 multiplications + 1 addition)
    # Depth = 3 (parallel adds, then parallel mults, then final add)
    code3 = "(a + b) * (c + d) + (e + f) * (g + h)"
    assert count_arithmetic_ops_code(code3) == 7, "Work should be 7"
    assert count_depth_code(code3) == 3, "Depth should be 3"

    # Test case 4: Simple single operation
    # Work = 1, Depth = 1
    code4 = "a + b"
    assert count_arithmetic_ops_code(code4) == 1, "Work should be 1"
    assert count_depth_code(code4) == 1, "Depth should be 1"

    # Test case 5: Unary operation with binary operation
    # -a + b: Work = 2, Depth = 2 (unary then add, but unary on a, so depth is 1+1=2)
    code5 = "-a + b"
    assert count_arithmetic_ops_code(code5) == 2, "Work should be 2"
    assert count_depth_code(code5) == 2, "Depth should be 2"

    # Test case 6: Function call with independent arguments
    # max(a + b, c + d): Work = 2 (two adds, max is 0), Depth = 1 (parallel adds, max is 0)
    code6 = "max(a + b, c + d)"
    assert count_arithmetic_ops_code(code6) == 2, "Work should be 2"
    assert count_depth_code(code6) == 1, "Depth should be 1"

    # Test case 7: Nested function calls
    # sqrt(a + b): Work = 2 (add + sqrt), Depth = 2 (add then sqrt)
    code7 = "sqrt(a + b)"
    assert count_arithmetic_ops_code(code7) == 2, "Work should be 2"
    assert count_depth_code(code7) == 2, "Depth should be 2"

    # Test case 8: AugAssign with parallel sub-expressions
    # x += a * b + c * d: Work = 4 (2 mults + 1 add + 1 augassign), Depth = 3
    code8 = "x += a * b + c * d"
    assert count_arithmetic_ops_code(code8) == 4, "Work should be 4"
    assert count_depth_code(code8) == 3, "Depth should be 3"

    # Test case 9: Multiple independent statements (no data dependency)
    # a = x + y; b = z + w  --> Work = 2, Depth = 1 (parallel, no dependency)
    code9 = """
a = x + y
b = z + w
"""
    assert count_arithmetic_ops_code(code9) == 2, "Work should be 2"
    assert count_depth_code(code9) == 1, "Depth should be 1 (independent statements)"

    # Test case 10: Multiple statements WITH data dependency
    # a = x + y; b = a + z  --> Work = 2, Depth = 2 (b depends on a)
    code10 = """
a = x + y
b = a + z
"""
    assert count_arithmetic_ops_code(code10) == 2, "Work should be 2"
    assert count_depth_code(code10) == 2, "Depth should be 2 (b depends on a)"

    # Test case 11: Chain of 3 dependent statements
    # a = x + y; b = a * 2; c = b + z  --> Work = 3, Depth = 3
    code11 = """
a = x + y
b = a * 2
c = b + z
"""
    assert count_arithmetic_ops_code(code11) == 3, "Work should be 3"
    assert count_depth_code(code11) == 3, "Depth should be 3 (chain: a -> b -> c)"

    # Test case 12: Diamond dependency pattern
    # a = x + y; b = a + 1; c = a + 2; d = b + c  --> Work = 4, Depth = 3
    # a has depth 1, b and c both have depth 2 (depend on a), d has depth 3
    code12 = """
a = x + y
b = a + 1
c = a + 2
d = b + c
"""
    assert count_arithmetic_ops_code(code12) == 4, "Work should be 4"
    assert count_depth_code(code12) == 3, "Depth should be 3 (diamond: a -> b,c -> d)"

    # Test case 13: AugAssign chain
    # x += 1; x += 2; x += 3  --> Work = 3, Depth = 3 (each depends on previous x)
    code13 = """
x += 1
x += 2
x += 3
"""
    assert count_arithmetic_ops_code(code13) == 3, "Work should be 3"
    assert count_depth_code(code13) == 3, "Depth should be 3 (augassign chain)"

    # Test case 14: Single complex statement with tree structure
    # result = (a+b)*(c+d) + (e+f)*(g+h) + (i+j)*(k+l)
    # The AST is left-associative: ((prod1 + prod2) + prod3)
    # prod1 has depth 2, prod2 has depth 2, prod3 has depth 2
    # (prod1 + prod2) = max(2,2) + 1 = 3
    # ((prod1 + prod2) + prod3) = max(3, 2) + 1 = 4
    code14 = "(a+b)*(c+d) + (e+f)*(g+h) + (i+j)*(k+l)"
    assert count_arithmetic_ops_code(code14) == 11, "Work should be 11"
    assert count_depth_code(code14) == 4, "Depth should be 4"


def test_recognized_call_names_not_truncated():
    """``astutils.unparse`` returns no trailing newline, so the callee name must not be sliced with ``[:-1]``;
    otherwise every recognized intrinsic (``sin``, ``math.sqrt``, ...) becomes an unrecognized call."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert count_arithmetic_ops_code("y = sin(x) + math.sqrt(z)") == 3
        assert count_depth_code("y = sin(x) + math.sqrt(z)") == 2
    assert not [w for w in caught if "Unrecognized function" in str(w.message)]


def one_node_sdfg(node: dace.nodes.LibraryNode, inputs: dict[str, str], outputs: dict[str, str]) -> dace.SDFG:
    """An SDFG holding only ``node``, each connector wired to its own array; ``inputs``/``outputs`` map connector
    to the array's memlet over a ``float64[N]`` (``int32[N]`` for an ``idx``/``keys`` array)."""
    sdfg = dace.SDFG(f"one_{type(node).__name__}")
    state = sdfg.add_state()
    state.add_node(node)
    for connector, memlet in {**inputs, **outputs}.items():
        name = memlet.split("[")[0]
        if name not in sdfg.arrays:
            dtype = dace.int32 if name in ("idx", "keys", "keys_out", "count", "pos") else dace.float64
            sdfg.add_array(name, [N], dtype)
    for connector, memlet in inputs.items():
        state.add_edge(state.add_read(memlet.split("[")[0]), None, node, connector, dace.Memlet(memlet))
    for connector, memlet in outputs.items():
        state.add_edge(node, connector, state.add_write(memlet.split("[")[0]), None, dace.Memlet(memlet))
    return sdfg


def finite_state_scan() -> StateScan:
    node = StateScan("dfa")
    node.kind, node.begin, node.end, node.count = StateScanKind.FINITE, 0, N, M
    return node


def segmented_scan() -> Scan:
    node = Scan("scan")
    node.segments = 4
    return node


def find_first() -> FindFirst:
    node = FindFirst("search", predicate=f"_a[{FIND_FIRST_INDEX}] > 0", begin=0, end=N)
    node.add_in_connector("_a")
    return node


log2N = sp.log(N) / sp.log(2)

# (node factory, inputs, outputs, work, depth): scans and reductions take the work-efficient tree algorithms.
library_node_cases = {
    "scan_sum": (lambda: Scan("scan"), {"_scan_in": "x[0:N]"}, {"_scan_out": "y[0:N]"}, 2 * (N - 1), 2 * log2N),
    "scan_affine": (
        lambda: Scan("scan", op=ScanOp.AFFINE),
        {"_scan_in": "x[0:N]", "_scan_coef": "c[0:N]"},
        {"_scan_out": "y[0:N]"},
        6 * (N - 1),
        4 * log2N,
    ),
    "scan_segments": (
        segmented_scan,
        {"_scan_in": "x[0:N]"},
        {"_scan_out": "y[0:N]"},
        2 * (N - 4),
        sp.Max(0, 2 * log2N - 4),
    ),
    "state_scan": (finite_state_scan, {}, {}, 2 * (N - 1) * M, 2 * log2N),
    "find_first": (find_first, {"_a": "x[0:N]"}, {"_out_idx": "pos[0]"}, N, 1 + log2N),
    "arg_max": (lambda: ArgMax("argmax"), {"_x": "x[0:N]"}, {"_idx": "pos[0]"}, N - 1, log2N),
    "count": (lambda: CountLibraryNode("count"), {"_cnt_in": "x[0:N]"}, {"_cnt_out": "y[0]"}, N - 1, log2N),
    "norm2": (lambda: Norm2("norm2"), {"_x": "x[0:N]"}, {"_out": "y[0]"}, 2 * N, 2 + log2N),
    "integer_sort": (
        lambda: IntegerSort("sort"),
        {"_keys_in": "keys[0:N]"},
        {"_keys_out": "keys_out[0:N]"},
        8 * N,
        8 * log2N,
    ),
    "sort_of_integers": (
        lambda: Sort("sort"),
        {"_keys_in": "keys[0:N]"},
        {"_out": "keys_out[0:N]"},
        8 * N,
        8 * log2N,
    ),
    "sort_of_floats": (
        lambda: Sort("sort"),
        {"_keys_in": "x[0:N]"},
        {"_out": "y[0:N]"},
        N * log2N,
        log2N**2,
    ),
    "scatter_conflict_check": (
        lambda: ScatterConflictCheck("check"),
        {"_idx_in": "idx[0:N]"},
        {"_count_out": "count[0]"},
        3 * N - 1,
        2 + log2N,
    ),
    "cshift": (lambda: CShift("cshift", shift=1), {"_x": "x[0:N]"}, {"_out": "y[0:N]"}, 0, 0),
    # spcl/dace#2753: a plain permutation moves data like a copy; alpha and beta add their flops per element
    "tensor_transpose": (
        lambda: TensorTranspose("transpose", axes=[0]),
        {"_inp_tensor": "x[0:N]"},
        {"_out_tensor": "y[0:N]"},
        0,
        0,
    ),
    "tensor_transpose_accumulates": (
        lambda: TensorTranspose("transpose", axes=[0], beta=1),
        {"_inp_tensor": "x[0:N]"},
        {"_out_tensor": "y[0:N]"},
        N,
        1,
    ),
    "tensor_transpose_scales": (
        lambda: TensorTranspose("transpose", axes=[0], alpha=2, beta=3),
        {"_inp_tensor": "x[0:N]"},
        {"_out_tensor": "y[0:N]"},
        3 * N,
        2,
    ),
}


@pytest.mark.parametrize("case", list(library_node_cases))
def test_library_node_is_costed_by_its_parallel_algorithm(case: str):
    make_node, inputs, outputs, work, depth = library_node_cases[case]
    sut = one_node_sdfg(make_node(), inputs, outputs)
    w_d_map: dict[str, sp.Expr] = {}

    analyze_sdfg(sut, w_d_map, get_tasklet_work_depth, ["N>4"])

    result = w_d_map[get_uuid(sut)]
    assert_symbolically_equal(result[0], sp.sympify(work))
    assert_symbolically_equal(result[1], sp.sympify(depth))


def test_a_map_depth_is_its_deepest_iteration_not_the_map_parameter() -> None:
    """spcl/dace#2754: a map over ``i`` whose body scans the prefix ``x[0:i+1]`` (a triangular recurrence after the
    scan lifting). The work sums over ``i``; the depth is the deepest iteration's, with no ``i`` left free."""
    sdfg = dace.SDFG("prefix_scans")
    sdfg.add_array("x", [N], dace.float64)
    sdfg.add_array("y", [N, N], dace.float64)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("rows", {"i": "0:N"})
    scan = Scan("scan")
    state.add_memlet_path(state.add_read("x"), entry, scan, dst_conn="_scan_in", memlet=dace.Memlet("x[0:i+1]"))
    state.add_memlet_path(scan, exit_, state.add_write("y"), src_conn="_scan_out", memlet=dace.Memlet("y[i, 0:i+1]"))
    w_d_map: dict[str, sp.Expr] = {}

    analyze_sdfg(sdfg, w_d_map, get_tasklet_work_depth, ["N>4"])

    work, depth = w_d_map[get_uuid(sdfg)]
    assert pystr_to_symbolic("i") not in depth.free_symbols
    assert_symbolically_equal(work, N * (N - 1))
    assert_symbolically_equal(depth, 2 * log2N)


def test_a_map_depth_stops_at_the_last_iteration_a_negative_step_reaches() -> None:
    i = pystr_to_symbolic("i")
    assert maximize_over_range(-i, i, 10, -1, -2) == 0


def test_an_access_node_ordered_by_an_empty_tasklet_is_not_assigned_by_it() -> None:
    """An empty tasklet that only orders (``__x_order -> x`` over an empty memlet, as inlining a nest ordered by empty
    memlets leaves it) assigns nothing: the scalar it orders is no static symbol, and the analysis does not fail."""
    sdfg = dace.SDFG("ordered_by_an_empty_tasklet")
    sdfg.add_scalar("x", dace.float64, transient=True)
    sdfg.add_array("out", [1], dace.float64)
    state = sdfg.add_state("s", is_start_block=True)
    x = state.add_access("x")
    state.add_edge(state.add_tasklet("x_order", {}, {}, ""), None, x, None, dace.Memlet())
    copy = state.add_tasklet("copy", {"i": None}, {"o": None}, "o = i")
    state.add_edge(x, None, copy, "i", dace.Memlet("x[0]"))
    state.add_edge(copy, "o", state.add_write("out"), None, dace.Memlet("out[0]"))
    sdfg.validate()

    static = get_static_symbols(sdfg)

    assert "x" not in static


def updated_scalars_sdfg(updates: dict[str, tuple[str, str]]) -> dace.SDFG:
    """One state that runs ``written = expression`` for each ``written: (read, expression)``; ``i`` is the read value."""
    sdfg = dace.SDFG("updated_scalars")
    state = sdfg.add_state(is_start_block=True)
    for name in updates:
        sdfg.add_array(name, [1], dace.float64)
    for written, (read, expression) in updates.items():
        tasklet = state.add_tasklet(f"update_{written}", {"i"}, {"o"}, f"o = {expression}")
        state.add_edge(state.add_read(read), None, tasklet, "i", dace.Memlet(f"{read}[0]"))
        state.add_edge(tasklet, "o", state.add_write(written), None, dace.Memlet(f"{written}[0]"))
    return sdfg


# Reproducer: a counter written once from its own value (``steps[0] += 1.0`` in a CG loop) was substituted into itself
# forever, and the work-depth analysis never returned.
@pytest.mark.timeout(60)
@pytest.mark.parametrize(
    "updates, static",
    [
        ({"steps": ("steps", "i + 1.0")}, {}),
        ({"a": ("b", "i + 1.0"), "b": ("a", "i * 2.0")}, {}),
        ({"steps": ("steps", "i + 1.0"), "twice": ("steps", "i * 2.0")}, {"twice": "2.0*steps"}),
    ],
)
def test_a_scalar_updated_from_its_own_value_is_not_static(updates, static) -> None:
    found = get_static_symbols(updated_scalars_sdfg(updates))
    assert {name: str(value) for name, value in found.items() if str(value) != name} == static


# Reproducer: equality assumptions left sums and maxima unevaluated (work_depth.py, symbolic.simplify)
def test_equality_assumptions_evaluate_the_result():
    n = dace.symbol("n")

    @dace.program
    def program(A: dace.float64[n], B: dace.float64[n]):
        for i in range(n):
            if A[0] > 0:
                for j in range(i):
                    B[j] = A[j] * 2
            else:
                for j in range(5):
                    B[j] = A[j] + 1

    assert analyze_sdfg(program.to_sdfg(), {}, get_tasklet_work_depth, ["n==8"]) == (43, 43)
    facts = symbolic.Facts(map(symbolic.as_relation, ["y<x", "y==3"]), frozenset())
    assert simplify(sp.Max(x, y), facts) == x


# Reproducer: the depth of a library node in a nested SDFG lost its sign (work_depth.py)
def test_unknown_depth_of_a_nested_library_node_stays_positive():
    inner = dace.SDFG("inner")
    outer = dace.SDFG("outer")
    for sdfg in (inner, outer):
        sdfg.add_symbol("n", dace.int64)
        for name in ("x", "y"):
            sdfg.add_array(name, ["n"], dace.float64)
        for name in ("A", "R"):
            sdfg.add_array(name, ["n", "n"], dace.float64)

    state = inner.add_state()
    ger = Ger("ger", n="n", m="n")
    for name in ("x", "y", "A"):
        state.add_edge(state.add_read(name), None, ger, f"_{name}", inner.make_array_memlet(name))
    state.add_edge(ger, "_res", state.add_write("R"), None, inner.make_array_memlet("R"))

    state = outer.add_state()
    node = state.add_nested_sdfg(inner, {"x", "y", "A"}, {"R"}, {"n": "n"})
    for name in ("x", "y", "A"):
        state.add_edge(state.add_read(name), None, node, name, outer.make_array_memlet(name))
    state.add_edge(node, "R", state.add_write("R"), None, outer.make_array_memlet("R"))

    result = analyze_sdfg(outer, {}, get_tasklet_work_depth, [])
    assert result == (dace.symbol("ger_work"), dace.symbol("ger_depth"))


# Reproducer (never remove): assumptions no longer decided comparisons (work_depth.py) (#2673)
@pytest.mark.parametrize("assumption, avg_par, work", [("N>M", M, N), ("M>N", N, M)])
def test_assumptions_decide_comparisons(assumption: str, avg_par: sp.Expr, work: sp.Expr):
    @dace.program
    def larger_branch(x: dace.float64[N], y: dace.float64[M]):
        if N > M:
            for i in dace.map[0:N]:
                x[i] = x[i] + 1
        else:
            for i in dace.map[0:M]:
                y[i] = y[i] + 1

    sdfg = larger_branch.to_sdfg()
    assert analyze_sdfg(sdfg, {}, get_tasklet_avg_par, [assumption]) == avg_par
    assert analyze_sdfg(sdfg, {}, get_tasklet_work_depth, [assumption], detailed_analysis=True) == (work, 1)


if __name__ == "__main__":
    test_map_write_conflict_work(False)
    test_map_write_conflict_work(True)
    for test_name in work_depth_test_cases.keys():
        test_work_depth(test_name)

    for test_name in tests_cases_avg_par.keys():
        test_avg_par(test_name)

    for expr, assums, res in assumptions_tests:
        test_assumption_system(expr, assums, res)

    for assumptions in tests_for_exception:
        test_assumption_system_contradictions(assumptions)

    test_depth_counter_vs_work_counter()
    test_a_map_depth_is_its_deepest_iteration_not_the_map_parameter()
    test_an_access_node_ordered_by_an_empty_tasklet_is_not_assigned_by_it()
    test_a_map_depth_stops_at_the_last_iteration_a_negative_step_reaches()
    test_equality_assumptions_evaluate_the_result()
    test_unknown_depth_of_a_nested_library_node_stays_positive()
    test_assumptions_decide_comparisons("N>M", M, N)
    test_assumptions_decide_comparisons("M>N", N, M)
