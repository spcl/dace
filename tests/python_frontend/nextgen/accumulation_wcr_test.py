# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Conflict resolution for accumulations lowered inside dataflow scopes.

An augmented assignment inside a map is executed concurrently by every
iteration, so its write must carry a conflict-resolution function. Getting this
wrong is a *silent* miscompilation: the tree still lowers to an SDFG with no
callbacks, and the program simply returns a wrong answer, so the callback
discrepancy check cannot observe it.

**Where the decision lives.** The frontend no longer makes it. Whether a write
collides is a property of the emitted dataflow, and
:class:`~dace.transformation.passes.write_conflict_resolution.ResolveWriteConflicts`
decides it on the finished graph, which ``from_schedule_tree`` runs as part of
conversion. These tests therefore assert on the SDFG, not on the schedule tree
-- the tree deliberately carries the plain read-modify-write. The one exception
is an accumulation into a data-dependent target (``hist[bin] += 1``), which no
graph analysis can settle and the frontend still decides.

A race is only probabilistically observable at runtime (measured: ~7 of 8 runs
at 65536 elements, and never at small sizes), which makes an execution-only
check an unreliable gate. These tests therefore assert the *structural*
property -- the presence, absence, and form of the conflict resolution on the
write memlet -- and the numerical end-to-end behaviour is covered by the
accumulation entries of ``differential_test.py::EXECUTION_CORPUS``.
"""

import ast
import warnings

import numpy as np
import pytest

import dace
from dace.frontend.python import nextgen
from dace.frontend.python.nextgen.canonical import passes
from dace.frontend.python.nextgen.pipeline import PipelineContext
from dace.sdfg.analysis.schedule_tree import treenodes as tn

N = dace.symbol("N")


def _tree_wcrs(root: tn.ScheduleTreeRoot):
    """The ``wcr`` of every tasklet write in a schedule tree, in emission order."""
    found = []

    def walk(node):
        for child in getattr(node, "children", None) or []:
            if isinstance(child, tn.TaskletNode):
                found.extend(memlet.wcr for memlet in child.out_memlets.values())
            walk(child)

    walk(root)
    return found


def _write_wcrs(program, *arguments):
    """The conflict-resolution functions on the writes of a program's SDFG,
    including inside the nested SDFGs map bodies become."""
    from dace.sdfg.analysis.schedule_tree.tree_to_sdfg import from_schedule_tree

    sdfg = from_schedule_tree(nextgen.parse_program(program, *arguments))
    found = []
    stack = [sdfg]
    while stack:
        current = stack.pop()
        for state in current.states():
            for edge in state.edges():
                found.append(edge.data.wcr)
                stack.extend(node.sdfg for node in (edge.src, edge.dst) if isinstance(node, dace.nodes.NestedSDFG))
    return found


@dace.program
def _accumulate_scalar(A: dace.float64[N]):
    b = np.zeros([1], dtype=np.float64)
    for i in dace.map[0:N]:
        b[0] += A[i]
    return b


@dace.program
def _accumulate_indexed(A: dace.float64[N], B: dace.float64[N]):
    for i in dace.map[0:N]:
        B[i] += A[i]


@dace.program
def _accumulate_nested(A: dace.float64[N], B: dace.float64[N]):
    b = np.zeros([1], dtype=np.float64)
    for i in dace.map[0:N]:
        for j in dace.map[0:N]:
            b[0] += A[i] * B[j]
    return b


@dace.program
def _accumulate_outside_map(A: dace.float64[N]):
    b = np.zeros([1], dtype=np.float64)
    b[0] += A[0]
    return b


@dace.program
def _plain_assign_in_map(A: dace.float64[N], B: dace.float64[N]):
    for i in dace.map[0:N]:
        B[i] = A[i] + 1.0


@dace.program
def _accumulate_product(A: dace.float64[N]):
    b = np.ones([1], dtype=np.float64)
    for i in dace.map[0:N]:
        b[0] *= A[i]
    return b


@dace.program
def _accumulate_spelled_out(A: dace.float64[N]):
    b = np.zeros([1], dtype=np.float64)
    for i in dace.map[0:N]:
        b[0] = b[0] + A[i]
    return b


@dace.program
def _accumulate_commuted(A: dace.float64[N]):
    b = np.zeros([1], dtype=np.float64)
    for i in dace.map[0:N]:
        b[0] = A[i] + b[0]
    return b


@dace.program
def _accumulate_maximum(A: dace.float64[N]):
    b = np.full([1], -1e30, dtype=np.float64)
    for i in dace.map[0:N]:
        b[0] = max(b[0], A[i])
    return b


@dace.program
def _accumulate_minimum(A: dace.float64[N]):
    b = np.full([1], 1e30, dtype=np.float64)
    for i in dace.map[0:N]:
        b[0] = min(A[i], b[0])
    return b


@dace.program
def _accumulate_commuted_chain(A: dace.float64[N], B: dace.float64[N]):
    b = np.zeros([1], dtype=np.float64)
    for i in dace.map[0:N]:
        b[0] = A[i] + B[i] + b[0]
    return b


@dace.program
def _accumulate_wrong_operand_position(A: dace.float64[N]):
    b = np.zeros([1], dtype=np.float64)
    for i in dace.map[0:N]:
        b[0] = A[i] - b[0]
    return b


@dace.program
def _accumulate_needs_reassociation(A: dace.float64[N], B: dace.float64[N]):
    b = np.zeros([1], dtype=np.float64)
    for i in dace.map[0:N]:
        b[0] = b[0] + A[i] + B[i]
    return b


@dace.program
def _self_referential_outside_map(A: dace.float64[N]):
    b = np.zeros([1], dtype=np.float64)
    b[0] = A[0] - b[0]
    return b


def test_accumulation_into_map_invariant_target_uses_wcr():
    """``b[0] += A[i]`` inside a map races without conflict resolution."""
    wcrs = _write_wcrs(_accumulate_scalar, np.zeros(8))
    assert "lambda x, y: x + y" in wcrs


def test_partitioned_accumulation_needs_no_wcr():
    """``B[i] += A[i]`` under ``map i`` writes a different element in every
    iteration, so there is nothing to resolve.

    This is a deliberate divergence from the classic frontend, which
    conflict-resolves any in-map accumulation unless ``frontend.avoid_wcr`` is
    set: deciding from the emitted dataflow can see that the write is
    partitioned, and skipping the atomic is both correct and cheaper. Classic's
    own ``avoid_wcr`` option exists to ask for exactly this.
    """
    wcrs = _write_wcrs(_accumulate_indexed, np.zeros(8), np.zeros(8))
    assert all(wcr is None for wcr in wcrs)


def test_accumulation_under_nested_maps_uses_wcr():
    """Conflict resolution must survive more than one enclosing dataflow scope."""
    wcrs = _write_wcrs(_accumulate_nested, np.zeros(8), np.zeros(8))
    assert "lambda x, y: x + y" in wcrs


def test_accumulation_operator_selects_matching_wcr():
    """The conflict-resolution function follows the augmented operator."""
    wcrs = _write_wcrs(_accumulate_product, np.zeros(8))
    assert "lambda x, y: x * y" in wcrs


def test_accumulation_outside_dataflow_scope_has_no_wcr():
    """Outside a map there is no concurrency, so no conflict resolution."""
    wcrs = _write_wcrs(_accumulate_outside_map, np.zeros(8))
    assert all(wcr is None for wcr in wcrs)


def test_plain_assignment_in_map_has_no_wcr():
    """Only *augmented* assignments accumulate; a plain write must not."""
    wcrs = _write_wcrs(_plain_assign_in_map, np.zeros(8), np.zeros(8))
    assert all(wcr is None for wcr in wcrs)


@pytest.mark.parametrize(
    "program, arguments",
    [
        (_accumulate_scalar, (np.zeros(8),)),
        (_plain_assign_in_map, (np.zeros(8), np.zeros(8))),
    ],
)
def test_matches_classic_wcr_decision(program, arguments):
    """The nextgen and classic frontends must agree on whether a write in a
    map carries conflict resolution.

    Two deliberate divergences are excluded. For ``b = b + x`` and friends
    classic keys its decision off the ``AugAssign`` token alone and races on
    every other spelling of the same reduction. For a PARTITIONED accumulation
    (``B[i] += A[i]``) classic is conservative and emits an atomic anyway --
    see ``test_partitioned_accumulation_needs_no_wcr``.
    """
    from dace.sdfg.analysis.schedule_tree.sdfg_to_tree import as_schedule_tree

    nextgen_has_wcr = any(wcr is not None for wcr in _write_wcrs(program, *arguments))
    classic_has_wcr = "CR:" in as_schedule_tree(program.to_sdfg(simplify=False)).as_string()
    assert nextgen_has_wcr == classic_has_wcr


# --- Normalized accumulations: reductions not spelled with an augmented operator


@pytest.mark.parametrize(
    "program, arguments",
    [
        (_accumulate_spelled_out, (np.zeros(8),)),
        (_accumulate_commuted, (np.zeros(8),)),
        (_accumulate_commuted_chain, (np.zeros(8), np.zeros(8))),
    ],
)
def test_normalized_accumulation_uses_wcr(program, arguments):
    """``b = b + x``, ``b = x + b`` and ``b = x + y + b`` are the same reduction
    as ``b += x`` and must be conflict-resolved identically."""
    wcrs = _write_wcrs(program, *arguments)
    assert "lambda x, y: x + y" in wcrs


@pytest.mark.parametrize(
    "program, combiner, reference",
    [
        (_accumulate_maximum, "max", np.max),
        (_accumulate_minimum, "min", np.min),
    ],
)
def test_combiner_call_accumulation_uses_wcr(program, combiner, reference):
    """``b = max(b, x)`` inside a map is a reduction like ``b += x``: the write
    must carry a ``max`` WCR instead of lowering as a racing read-modify-write.

    Checked structurally AND numerically, per the standing lesson that a race
    is only probabilistically observable, so a numerical check alone proves
    nothing about synchronization.
    """
    rng = np.random.default_rng(0)
    data = rng.random(64)

    wcrs = _write_wcrs(program, data)
    assert f"lambda x, y: {combiner}(x, y)" in wcrs

    from dace.sdfg.analysis.schedule_tree.tree_to_sdfg import from_schedule_tree

    sdfg = from_schedule_tree(nextgen.parse_program(program, data))
    sdfg.validate()
    assert np.allclose(np.asarray(sdfg(A=data, N=data.size)), reference(data))


def _conflict_warnings(program, *arguments):
    """The conflict reports raised while converting a program to an SDFG."""
    from dace.sdfg.analysis.schedule_tree.tree_to_sdfg import from_schedule_tree

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        from_schedule_tree(nextgen.parse_program(program, *arguments))
    return [
        str(warning.message)
        for warning in caught
        if "write conflict" in str(warning.message) or "Order-dependent" in str(warning.message)
    ]


def test_non_commuting_update_runs_in_order():
    """``b[0] = A[i] - b[0]`` depends on the order of the iterations, which no conflict resolution preserves."""
    A = np.random.default_rng(0).random(9)
    warned = _conflict_warnings(_accumulate_wrong_operand_position, A)
    assert any("runs sequentially" in message for message in warned)
    expected = 0.0
    for value in A:
        expected = value - expected
    assert np.allclose(_accumulate_wrong_operand_position(A), expected)


def test_chain_becomes_one_contribution():
    """``b[0] = b[0] + A[i] + B[i]`` adds ``A[i] + B[i]`` to the element."""
    assert not _conflict_warnings(_accumulate_needs_reassociation, np.zeros(8), np.zeros(8))
    assert "lambda x, y: x + y" in _write_wcrs(_accumulate_needs_reassociation, np.zeros(8), np.zeros(8))


# --- Forms of updates in maps


@dace.program
def _element_in_the_middle(a: dace.float64[4], b: dace.float64[64], c: dace.float64[64], k: dace.int64[64]):
    for i in dace.map[0:64]:
        a[0] = b[i] + c[i] * 2 + a[0] - i


@dace.program
def _element_in_parentheses(a: dace.float64[4], b: dace.float64[64], c: dace.float64[64], k: dace.int64[64]):
    for i in dace.map[0:64]:
        a[0] = b[i] - (c[i] - a[0])


@dace.program
def _chain_of_products(a: dace.float64[4], b: dace.float64[64], c: dace.float64[64], k: dace.int64[64]):
    for i in dace.map[0:64]:
        a[0] = (b[i] + 1) * a[0] * (c[i] + 1)


@dace.program
def _maximum_of_several(a: dace.float64[4], b: dace.float64[64], c: dace.float64[64], k: dace.int64[64]):
    for i in dace.map[0:64]:
        a[0] = max(b[i], a[0], c[i])


@dace.program
def _nested_maximum(a: dace.float64[4], b: dace.float64[64], c: dace.float64[64], k: dace.int64[64]):
    for i in dace.map[0:64]:
        a[0] = np.maximum(np.maximum(a[0], b[i]), c[i])


@dace.program
def _maximum_as_branch(a: dace.float64[4], b: dace.float64[64], c: dace.float64[64], k: dace.int64[64]):
    for i in dace.map[0:64]:
        if b[i] + c[i] > a[0]:
            a[0] = b[i] + c[i]


@dace.program
def _minimum_as_branch(a: dace.float64[4], b: dace.float64[64], c: dace.float64[64], k: dace.int64[64]):
    for i in dace.map[0:64]:
        if a[0] >= b[i]:
            a[0] = b[i]


@dace.program
def _maximum_as_expression(a: dace.float64[4], b: dace.float64[64], c: dace.float64[64], k: dace.int64[64]):
    for i in dace.map[0:64]:
        a[0] = b[i] if b[i] > a[0] else a[0]


@dace.program
def _minimum_that_keeps_the_element(a: dace.float64[4], b: dace.float64[64], c: dace.float64[64], k: dace.int64[64]):
    for i in dace.map[0:64]:
        a[0] = a[0] if a[0] < b[i] else b[i]


@dace.program
def _sum_at_index(a: dace.float64[4], b: dace.float64[64], c: dace.float64[64], k: dace.int64[64]):
    for i in dace.map[0:64]:
        a[k[i]] = b[i] + a[k[i]] - c[i]


@dace.program
def _sum_at_variable_index(a: dace.float64[4], b: dace.float64[64], c: dace.float64[64], k: dace.int64[64]):
    for i in dace.map[0:64]:
        j = k[i]
        a[j] = b[i] + a[j] + c[i]


@dace.program
def _maximum_at_index(a: dace.float64[4], b: dace.float64[64], c: dace.float64[64], k: dace.int64[64]):
    for i in dace.map[0:64]:
        a[k[i]] = max(a[k[i]], b[i])


@dace.program
def _maximum_at_index_as_branch(a: dace.float64[4], b: dace.float64[64], c: dace.float64[64], k: dace.int64[64]):
    for i in dace.map[0:64]:
        if a[k[i]] < b[i]:
            a[k[i]] = b[i]


@dace.program
def _sum_of_slices(a: dace.float64[4], b: dace.float64[64], c: dace.float64[64], k: dace.int64[64]):
    for i in dace.map[0:64]:
        a[:] = b[i] + a + c[i]


UPDATES = [
    _element_in_the_middle,
    _element_in_parentheses,
    _maximum_of_several,
    _nested_maximum,
    _maximum_as_branch,
    _minimum_as_branch,
    _maximum_as_expression,
    _minimum_that_keeps_the_element,
    _sum_at_index,
    _sum_at_variable_index,
    _maximum_at_index,
    _maximum_at_index_as_branch,
    _sum_of_slices,
    _chain_of_products,
]


def _update_arguments():
    generator = np.random.default_rng(0)
    b, c = generator.integers(-100, 100, 64) / 128, generator.integers(-100, 100, 64) / 128
    return np.ones(4), b, c, generator.integers(0, 4, 64)


@pytest.mark.parametrize("program", UPDATES)
def test_update_forms_are_atomic(program):
    """All of these are reductions, however they are written."""
    from dace.sdfg.analysis.schedule_tree.tree_to_sdfg import from_schedule_tree

    arguments, expected = _update_arguments(), _update_arguments()
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # No reports of races or callbacks
        warnings.filterwarnings("ignore", message=".*negative values at run time")
        sdfg = from_schedule_tree(nextgen.parse_program(program, *arguments))
    assert any(wcr is not None for wcr in _write_wcrs(program, *arguments))
    program.f(*expected)
    sdfg(**dict(zip("abck", arguments)))
    assert np.allclose(arguments[0], expected[0])


@pytest.mark.parametrize("program", [_maximum_as_expression, _maximum_as_branch, _maximum_at_index, _minimum_as_branch])
def test_extrema_ignore_nan(program):
    arguments, expected = _update_arguments(), _update_arguments()
    for values in (arguments, expected):
        values[1][::3] = np.nan
        values[1][-1] = np.nan
    program.f(*expected)
    program(*arguments)
    assert np.allclose(arguments[0], expected[0])


@dace.program
def _small_operands(a: dace.int64[1], b: dace.uint8[64], c: dace.uint8[64]):
    for i in dace.map[0:64]:
        a[0] = a[0] + b[i] + c[i]


def test_chain_is_computed_in_the_type_of_the_element():
    """``b[i] + c[i]`` would overflow in the type of the operands."""
    from dace.sdfg.analysis.schedule_tree.tree_to_sdfg import from_schedule_tree

    a, b = np.zeros(1, np.int64), np.full(64, 200, np.uint8)
    from_schedule_tree(nextgen.parse_program(_small_operands, a, b, b))(a=a, b=b, c=b)
    assert a[0] == 64 * 400


@dace.program
def _single_precision(a: dace.float32[1], b: dace.float64[64]):
    for i in dace.map[0:64]:
        a[0] = a[0] + b[i]


def test_cast_of_the_element_is_not_part_of_the_resolution():
    assert "lambda x, y: x + y" in _write_wcrs(_single_precision, np.zeros(1, np.float32), np.zeros(64))
    assert not _conflict_warnings(_single_precision, np.zeros(1, np.float32), np.zeros(64))


@dace.program
def _recurrence(a: dace.float64[4], b: dace.float64[64], c: dace.float64[64], k: dace.int64[64]):
    for i in dace.map[0:64]:
        a[0] = a[0] * 2 + b[i]


@dace.program
def _recurrence_at_index(a: dace.float64[4], b: dace.float64[64], c: dace.float64[64], k: dace.int64[64]):
    for i in dace.map[0:64]:
        a[k[i]] = a[k[i]] * 2 + b[i]


@dace.program
def _index_of_maximum(a: dace.float64[4], b: dace.float64[64], c: dace.float64[64], k: dace.int64[64]):
    for i in dace.map[0:64]:
        if b[i] > a[0]:
            a[0] = b[i]
            a[1] = i


@dace.program
def _reads_another_element(a: dace.float64[4], b: dace.float64[64], c: dace.float64[64], k: dace.int64[64]):
    for i in dace.map[0:64]:
        a[k[i]] = b[i] + a[k[i]] + a[0]


@pytest.mark.parametrize("program", [_recurrence, _recurrence_at_index, _index_of_maximum, _reads_another_element])
def test_updates_without_resolution_run_in_order(program):
    arguments, expected = _update_arguments(), _update_arguments()
    assert any("runs sequentially" in message for message in _conflict_warnings(program, *arguments))
    program.f(*expected)
    program(*arguments)
    assert np.allclose(arguments[0], expected[0])


@dace.program
def _flag(a: dace.float64[4], b: dace.float64[64], c: dace.float64[64], k: dace.int64[64]):
    for i in dace.map[0:64]:
        if b[i] > 0:
            a[0] = 1


@dace.program
def _scatter(a: dace.float64[4], b: dace.float64[64], c: dace.float64[64], k: dace.int64[64]):
    for i in dace.map[0:64]:
        a[k[i]] = b[i]


@pytest.mark.parametrize("program", [_flag, _scatter])
def test_harmless_writes_are_not_reported(program):
    """Writing the same value is not a race, and one of the values remains in a scatter, as in NumPy."""
    assert not _conflict_warnings(program, *_update_arguments())


@pytest.mark.parametrize(
    "source",
    [
        "if f(x) > a[0]: a[0] = f(x)",  # Would call the function a different number of times
        "if x > a[0]: a[0] = y",
        "if x > a[0]: a[1] = x",
        "if x == a[0]: a[0] = x",
        "a[0] = x if x > y else a[0]",
        "a[0] = max(a[0], b[0], key=f)",
        "a[0] = max(a[0], *b)",
        "a[j] = x + a[j] + a[0]",
        "a[j] = x - a[j] + y",
    ],
)
def test_other_updates_are_not_rewritten(source):
    tree = ast.parse(f"def f(a, b, x, y):\n  for i in dace.map[0:8]:\n    j = 0\n    {source}").body[0]
    expected = ast.unparse(tree)
    context = PipelineContext("test", "<test>", {"dace": dace}, {})
    assert ast.unparse(passes.NormalizeMapUpdates().apply(tree, context)) == expected


@pytest.mark.parametrize(
    "program, arguments",
    [
        (_self_referential_outside_map, (np.zeros(8),)),
        (_plain_assign_in_map, (np.zeros(8), np.zeros(8))),
        (_accumulate_spelled_out, (np.zeros(8),)),
    ],
)
def test_no_conflict_report_without_a_race(program, arguments):
    """Reports are limited to writes that actually race: outside a dataflow
    scope, without a self-reference, or once normalized into a WCR."""
    assert not _conflict_warnings(program, *arguments)


# --- The canonicalization pass in isolation


def _detect(source: str) -> ast.stmt:
    """Run only :class:`DetectAccumulations` over a statement."""
    detection = passes.DetectAccumulations()
    detection.context = PipelineContext("f", "<test>", {}, {})
    return detection.transform_statement(ast.parse(source).body[0])


@pytest.mark.parametrize(
    "source",
    [
        "b = b + x",
        "b = x + b",
        "b = x + y + b",
        "b = x - b",
        "b = b + x + y",
        "b = max(b, x)",
        "b = b",
        "b = x + y",
    ],
)
def test_pass_never_rewrites(source):
    """The pass runs over every assignment in the program, including ones that
    can never race, so it must annotate rather than transform: a rewrite of
    ``b = x + b`` would reverse a Python sequence concatenation."""
    assert ast.unparse(_detect(source)) == source


@pytest.mark.parametrize(
    "source, operator, side",
    [
        ("b = b + x", ast.Add, "left"),
        ("b = x + b", ast.Add, "right"),
        ("b = x + y + b", ast.Add, "right"),
        ("b[i] = b[i] * x", ast.Mult, "left"),
        ("b.f = b.f | x", ast.BitOr, "left"),
        ("b = b - x", ast.Sub, "left"),
    ],
)
def test_pass_marks_accumulations(source, operator, side):
    result = _detect(source)
    assert isinstance(result.augmented_op, operator)
    assert result.accumulator_side == side


if __name__ == "__main__":
    test_accumulation_into_map_invariant_target_uses_wcr()
    test_partitioned_accumulation_needs_no_wcr()
    test_accumulation_under_nested_maps_uses_wcr()
    test_accumulation_operator_selects_matching_wcr()
    test_accumulation_outside_dataflow_scope_has_no_wcr()
    test_plain_assignment_in_map_has_no_wcr()
    test_matches_classic_wcr_decision(_accumulate_scalar, (np.zeros(8),))
    test_matches_classic_wcr_decision(_plain_assign_in_map, (np.zeros(8), np.zeros(8)))
    test_normalized_accumulation_uses_wcr(_accumulate_spelled_out, (np.zeros(8),))
    test_normalized_accumulation_uses_wcr(_accumulate_commuted, (np.zeros(8),))
    test_normalized_accumulation_uses_wcr(_accumulate_commuted_chain, (np.zeros(8), np.zeros(8)))
    test_combiner_call_accumulation_uses_wcr(_accumulate_maximum, "max", np.max)
    test_combiner_call_accumulation_uses_wcr(_accumulate_minimum, "min", np.min)
    test_non_commuting_update_is_resolved_but_reported()
    test_chain_becomes_one_contribution()
    for _program in UPDATES:
        test_update_forms_are_atomic(_program)
    for _program in [_maximum_as_expression, _maximum_as_branch, _maximum_at_index, _minimum_as_branch]:
        test_extrema_ignore_nan(_program)
    test_chain_is_computed_in_the_type_of_the_element()
    test_cast_of_the_element_is_not_part_of_the_resolution()
    for _program in [_recurrence, _recurrence_at_index, _index_of_maximum, _reads_another_element]:
        test_races_without_resolution_are_reported(_program)
    for _program in [_flag, _scatter]:
        test_harmless_writes_are_not_reported(_program)
    test_no_conflict_report_without_a_race(_self_referential_outside_map, (np.zeros(8),))
    test_no_conflict_report_without_a_race(_plain_assign_in_map, (np.zeros(8), np.zeros(8)))
    test_no_conflict_report_without_a_race(_accumulate_spelled_out, (np.zeros(8),))
    for _source in [
        "b = b + x",
        "b = x + b",
        "b = x + y + b",
        "b = x - b",
        "b = b + x + y",
        "b = max(b, x)",
        "b = b",
        "b = x + y",
    ]:
        test_pass_never_rewrites(_source)
    for _source, _operator, _side in [
        ("b = b + x", ast.Add, "left"),
        ("b = x + b", ast.Add, "right"),
        ("b = x + y + b", ast.Add, "right"),
        ("b[i] = b[i] * x", ast.Mult, "left"),
        ("b.f = b.f | x", ast.BitOr, "left"),
        ("b = b - x", ast.Sub, "left"),
    ]:
        test_pass_marks_accumulations(_source, _operator, _side)
