# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Tests for :class:`~dace.transformation.passes.write_conflict_resolution.ResolveWriteConflicts`.

The pass decides, from the dataflow graph alone, whether concurrent iterations
of a parallel scope can write the same element, resolves the order-independent
read-modify-writes among them into conflict-resolution edges, and reports the
rest.

Two groups of tests, deliberately:

- **hand-built SDFGs**, where no frontend has pre-applied conflict resolution,
  which is what proves the pass can own the policy on its own. Checked
  structurally AND by execution, since a race is only probabilistically
  observable and a numerical check alone proves nothing about synchronization.
- **frontend-produced SDFGs**, the acceptance corpus recorded in ``plan.md``,
  which pins the classification of the shapes a syntactic marker cannot see.
"""

import warnings

import numpy as np
import pytest

import dace
from dace.memlet import Memlet
from dace.sdfg import nodes
from dace.transformation.passes.write_conflict_resolution import ResolveWriteConflicts

N = 16


def _accumulating_map(code: str) -> dace.SDFG:
    """``for i in map: b[0] = <code over __acc = b[0] and __in = a[i]>``, with
    the self-read spelled out and NO conflict resolution on the write."""
    sdfg = dace.SDFG("accumulating_map")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("b", [1], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("m", dict(i=f"0:{N}"))
    tasklet = state.add_tasklet("update", {"__acc", "__in"}, {"__out"}, code)
    state.add_memlet_path(state.add_read("a"), entry, tasklet, dst_conn="__in", memlet=Memlet("a[i]"))
    state.add_memlet_path(state.add_read("b"), entry, tasklet, dst_conn="__acc", memlet=Memlet("b[0]"))
    state.add_memlet_path(tasklet, exit_node, state.add_write("b"), src_conn="__out", memlet=Memlet("b[0]"))
    return sdfg


def _initialized_accumulating_map() -> dace.SDFG:
    """``b[0] = 0; for i in map: b[0] = b[0] + a[i]; out[0] = b[0]``, with the
    initialization and the accumulation in ONE state — the shape a schedule
    tree lowers an accumulator to, where the self-read is the only thing
    ordering the two writes."""
    sdfg = dace.SDFG("initialized_accumulating_map")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("out", [1], dace.float64)
    sdfg.add_transient("b", [1], dace.float64)
    state = sdfg.add_state()

    init = state.add_tasklet("init", {}, {"__out"}, "__out = 0")
    initialized = state.add_access("b")
    state.add_edge(init, "__out", initialized, None, Memlet("b[0]"))

    entry, exit_node = state.add_map("m", dict(i=f"0:{N}"))
    tasklet = state.add_tasklet("update", {"__acc", "__in"}, {"__out"}, "__out = __acc + __in")
    state.add_memlet_path(state.add_read("a"), entry, tasklet, dst_conn="__in", memlet=Memlet("a[i]"))
    state.add_memlet_path(initialized, entry, tasklet, dst_conn="__acc", memlet=Memlet("b[0]"))
    accumulated = state.add_access("b")
    state.add_memlet_path(tasklet, exit_node, accumulated, src_conn="__out", memlet=Memlet("b[0]"))
    state.add_nedge(accumulated, state.add_write("out"), Memlet("b[0] -> [0]"))
    return sdfg


def _partitioned_map() -> dace.SDFG:
    """``for i in map: b[i] = a[i] + 1`` — every iteration writes its own
    element, so there is no conflict to find."""
    sdfg = dace.SDFG("partitioned_map")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("b", [N], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("m", dict(i=f"0:{N}"))
    tasklet = state.add_tasklet("update", {"__in"}, {"__out"}, "__out = __in + 1")
    state.add_memlet_path(state.add_read("a"), entry, tasklet, dst_conn="__in", memlet=Memlet("a[i]"))
    state.add_memlet_path(tasklet, exit_node, state.add_write("b"), src_conn="__out", memlet=Memlet("b[i]"))
    return sdfg


def _apply(sdfg: dace.SDFG):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = ResolveWriteConflicts().apply_pass(sdfg, {})
    warned = [w for w in caught if "write conflict" in str(w.message) or "Order-dependent" in str(w.message)]
    return result or {"resolved": [], "unresolved": []}, warned


def _wcrs(sdfg: dace.SDFG):
    return {edge.data.wcr for state in sdfg.states() for edge in state.edges() if edge.data.wcr}


@pytest.mark.parametrize(
    "code, combiner, reference",
    [
        ("__out = __acc + __in", "lambda x, y: x + y", lambda a: a.sum()),
        ("__out = __in + __acc", "lambda x, y: x + y", lambda a: a.sum()),
        ("__out = max(__acc, __in)", "lambda x, y: max(x, y)", lambda a: max(a.max(), 0.0)),
        ("__out = min(__in, __acc)", "lambda x, y: min(x, y)", lambda a: min(a.min(), 0.0)),
    ],
)
def test_resolves_order_independent_accumulation(code, combiner, reference):
    """An order-independent read-modify-write becomes a conflict-resolved
    write: the self-read is dropped and the combiner moves onto the edge."""
    sdfg = _accumulating_map(code)
    result, warned = _apply(sdfg)

    assert len(result["resolved"]) == 1 and not result["unresolved"] and not warned
    assert _wcrs(sdfg) == {combiner}
    sdfg.validate()

    rng = np.random.default_rng(0)
    a = rng.random(N)
    b = np.zeros(1)
    sdfg(a=a, b=b)
    assert np.allclose(b[0], reference(a))


@pytest.mark.parametrize(
    "code, combiner",
    [
        ("__out = __in - __acc", "lambda x, y: y - x"),
        ("__out = __acc % __in", "lambda x, y: x % y"),
    ],
)
def test_resolves_but_reports_order_dependent_update(code, combiner):
    """A self-referential update whose combiner does not commute is still made
    race-free — an atomic update beats a racing one — but the result depends on
    thread order, which is a property of the PROGRAM that no lowering can fix,
    so it must be reported rather than left looking settled."""
    sdfg = _accumulating_map(code)
    result, warned = _apply(sdfg)

    assert len(result["resolved"]) == 1 and not result["unresolved"]
    assert not result["resolved"][0].order_independent
    assert _wcrs(sdfg) == {combiner}
    assert any("order-dependent" in str(w.message).lower() for w in warned)


def test_modulo_is_not_treated_as_order_independent():
    """``%`` is in the classic frontend's conflict-resolution table, which is
    why that frontend miscompiles it: ``(30 % 17) % 27 == 13`` while
    ``(30 % 27) % 17 == 3``. It may be applied atomically, but never silently."""
    assert (30 % 17) % 27 != (30 % 27) % 17
    result, warned = _apply(_accumulating_map("__out = __acc % __in"))
    assert not result["resolved"][0].order_independent
    assert warned


def test_reports_unresolvable_accumulation():
    """An update that does not reduce to a combiner over the element and ONE
    contribution: conflict resolution passes exactly two values, so two
    independent per-iteration inputs cannot both survive."""
    sdfg = dace.SDFG("two_contributions")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("c", [N], dace.float64)
    sdfg.add_array("b", [1], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("m", dict(i=f"0:{N}"))
    tasklet = state.add_tasklet("update", {"__acc", "__in", "__in2"}, {"__out"}, "__out = __acc * __in + __in2")
    state.add_memlet_path(state.add_read("a"), entry, tasklet, dst_conn="__in", memlet=Memlet("a[i]"))
    state.add_memlet_path(state.add_read("c"), entry, tasklet, dst_conn="__in2", memlet=Memlet("c[i]"))
    state.add_memlet_path(state.add_read("b"), entry, tasklet, dst_conn="__acc", memlet=Memlet("b[0]"))
    state.add_memlet_path(tasklet, exit_node, state.add_write("b"), src_conn="__out", memlet=Memlet("b[0]"))

    result, warned = _apply(sdfg)

    assert not result["resolved"]
    assert len(result["unresolved"]) == 1
    assert warned
    assert not _wcrs(sdfg)


def test_resolves_a_nonlinear_but_factorable_update():
    """``b = b + a * b`` reads the element twice, but still factors into a
    combiner over the element and one contribution (``x + y * x``), so it is
    resolved — order-dependently."""
    sdfg = _accumulating_map("__out = __acc + __in * __acc")
    result, _ = _apply(sdfg)
    assert len(result["resolved"]) == 1
    assert not result["resolved"][0].order_independent
    assert _wcrs(sdfg) == {"lambda x, y: x + y * x"}


def test_write_through_a_data_dependent_index_is_undecidable():
    """A scatter chooses its element in the tasklet's own code, through a
    whole-array pointer connector, so the graph does not say which element each
    iteration writes: reported as undecidable, and NOT warned about by default,
    because a warning on every scatter teaches people to ignore warnings."""
    sdfg = dace.SDFG("scatter")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("idx", [N], dace.int64)
    sdfg.add_array("b", [N], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("m", dict(i=f"0:{N}"))
    tasklet = state.add_tasklet("scatter", {"__in", "__ind"}, {"__arr"}, "__arr[__ind] = __in")
    tasklet.out_connectors["__arr"] = dace.dtypes.pointer(dace.float64)
    state.add_memlet_path(state.add_read("a"), entry, tasklet, dst_conn="__in", memlet=Memlet("a[i]"))
    state.add_memlet_path(state.add_read("idx"), entry, tasklet, dst_conn="__ind", memlet=Memlet("idx[i]"))
    state.add_memlet_path(tasklet, exit_node, state.add_write("b"), src_conn="__arr", memlet=Memlet("b[0:N]"))

    result, warned = _apply(sdfg)
    assert not result["resolved"] and not result["unresolved"]
    assert len(result["undecidable"]) == 1
    assert not warned


def test_writes_to_a_referenced_container_are_undecidable():
    """A reference points wherever it was last set, at runtime. Everything this
    pass does matches reads to writes BY CONTAINER NAME, which does not hold
    once another container can alias this one -- so such writes are reported as
    undecidable instead of being resolved on a name basis."""
    sdfg = dace.SDFG("referenced")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("b", [1], dace.float64)
    sdfg.add_reference("ref", [1], dace.float64)
    setter = sdfg.add_state()
    setter.add_edge(setter.add_read("b"), None, setter.add_access("ref"), "set", Memlet("b[0]"))

    state = sdfg.add_state_after(setter)
    entry, exit_node = state.add_map("m", dict(i=f"0:{N}"))
    tasklet = state.add_tasklet("update", {"__acc", "__in"}, {"__out"}, "__out = __acc + __in")
    state.add_memlet_path(state.add_read("a"), entry, tasklet, dst_conn="__in", memlet=Memlet("a[i]"))
    state.add_memlet_path(state.add_read("b"), entry, tasklet, dst_conn="__acc", memlet=Memlet("b[0]"))
    state.add_memlet_path(tasklet, exit_node, state.add_write("b"), src_conn="__out", memlet=Memlet("b[0]"))

    result, _ = _apply(sdfg)
    assert not result["resolved"], "must not resolve by name while an alias exists"
    assert len(result["undecidable"]) == 1
    assert "reference" in result["undecidable"][0].reason


def test_partitioned_write_is_not_a_conflict():
    sdfg = _partitioned_map()
    result, warned = _apply(sdfg)
    assert not result["resolved"] and not result["unresolved"] and not warned


def test_write_through_a_view_is_not_a_conflict():
    """
    A per-iteration write that reaches its container through a VIEW is
    partitioned like any other.

    The edge leaving a view node carries the view's whole window regardless of
    which element was written, so reading the subset off that edge made every
    such write look like a collision. The per-iteration subset is on the writes
    INTO the view and has to be composed back through the window.
    """
    sdfg = dace.SDFG("through_view")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_view("v", [N], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("m", dict(i=f"0:{N}"))

    # The window is loop-INVARIANT (the whole array) while the write into it
    # varies with the map parameter, so only the composition ``a[0 + i]`` says
    # the iterations are disjoint -- the window edge on its own says they all
    # write ``a[0:N]``.
    view = state.add_access("v")
    state.add_memlet_path(state.add_read("a"), entry, view, dst_conn="views", memlet=Memlet(f"a[0:{N}]"))
    tasklet = state.add_tasklet("increment", {"__in"}, {"__out"}, "__out = __in + 1")
    state.add_memlet_path(state.add_read("a"), entry, tasklet, dst_conn="__in", memlet=Memlet("a[i]"))
    state.add_edge(tasklet, "__out", view, None, Memlet("v[i]"))
    state.add_memlet_path(view, exit_node, state.add_write("a"), memlet=Memlet(f"a[0:{N}]"))

    result, warned = _apply(sdfg)
    assert not result["resolved"] and not result["unresolved"] and not warned


def test_existing_conflict_resolution_is_left_alone():
    """A write that already carries conflict resolution, with no other read of
    the element feeding it, is sound and must not be touched or reported."""
    sdfg = dace.SDFG("already_resolved")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("b", [1], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("m", dict(i=f"0:{N}"))
    tasklet = state.add_tasklet("contribute", {"__in"}, {"__out"}, "__out = __in")
    state.add_memlet_path(state.add_read("a"), entry, tasklet, dst_conn="__in", memlet=Memlet("a[i]"))
    memlet = Memlet("b[0]")
    memlet.wcr = "lambda x, y: x + y"
    state.add_memlet_path(tasklet, exit_node, state.add_write("b"), src_conn="__out", memlet=memlet)

    result, warned = _apply(sdfg)
    assert not result["resolved"] and not result["unresolved"] and not warned


def test_folds_an_existing_conflict_resolution_over_a_self_read():
    """The shape a syntactic marker cannot see: the write IS conflict-resolved,
    but the value it contributes was computed from a separate read of the same
    element, so the combiner folds a stale value. Composing the existing
    conflict resolution with the region gives the true update, ``x + (x + y)``.
    """
    sdfg = dace.SDFG("stale_self_read")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("b", [1], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("m", dict(i=f"0:{N}"))
    tasklet = state.add_tasklet("update", {"__acc", "__in"}, {"__out"}, "__out = __acc + __in")
    state.add_memlet_path(state.add_read("a"), entry, tasklet, dst_conn="__in", memlet=Memlet("a[i]"))
    state.add_memlet_path(state.add_read("b"), entry, tasklet, dst_conn="__acc", memlet=Memlet("b[0]"))
    memlet = Memlet("b[0]")
    memlet.wcr = "lambda x, y: x + y"
    state.add_memlet_path(tasklet, exit_node, state.add_write("b"), src_conn="__out", memlet=memlet)

    result, warned = _apply(sdfg)
    assert len(result["resolved"]) == 1 and not result["unresolved"]
    assert _wcrs(sdfg) == {"lambda x, y: x + (x + y)"}
    assert not result["resolved"][0].order_independent
    assert warned
    sdfg.validate()


def test_reports_conflicting_overwrite():
    """Concurrent iterations writing the same element with values that do not
    depend on it: no conflict resolution can express it, so it is reported."""
    sdfg = dace.SDFG("overwrite")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("b", [1], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("m", dict(i=f"0:{N}"))
    tasklet = state.add_tasklet("overwrite", {"__in"}, {"__out"}, "__out = __in")
    state.add_memlet_path(state.add_read("a"), entry, tasklet, dst_conn="__in", memlet=Memlet("a[i]"))
    state.add_memlet_path(tasklet, exit_node, state.add_write("b"), src_conn="__out", memlet=Memlet("b[0]"))

    result, warned = _apply(sdfg)
    assert not result["resolved"]
    assert len(result["unresolved"]) == 1
    assert "overwrite" in result["unresolved"][0].reason
    assert warned


def test_accumulator_initialization_survives_resolution():
    """Dropping the self-read must not orphan the write that produced the
    accumulator's starting value.

    That read is the only edge ordering ``b[0] = 0`` before the map that folds
    into ``b[0]``. Removing it with nothing in its place leaves two unordered
    writes to the same element in one state, and dead-dataflow elimination then
    removes the initialization outright — the accumulation folds into
    uninitialized memory, which surfaces as a nondeterministic garbage result
    rather than as a compile-time error.
    """
    sdfg = _initialized_accumulating_map()
    result, warned = _apply(sdfg)
    assert len(result["resolved"]) == 1 and not result["unresolved"] and not warned

    state = sdfg.start_block
    init = next(node for node in state.nodes() if isinstance(node, nodes.Tasklet) and node.label == "init")
    initialized = next(iter(state.successors(init)))
    entry = next(node for node in state.nodes() if isinstance(node, nodes.MapEntry))
    assert entry in state.successors(initialized), "the initialization no longer precedes the accumulation"
    sdfg.validate()

    # The ordering is what keeps the initialization from looking dead.
    sdfg.simplify()
    assert any(
        isinstance(node, nodes.Tasklet) and node.label == "init" for state in sdfg.states() for node in state.nodes()
    ), "the initialization was eliminated as dead"

    rng = np.random.default_rng(0)
    a = rng.random(N)
    out = np.full(1, np.nan)
    sdfg(a=a, out=out)
    assert np.allclose(out[0], a.sum())


def test_per_iteration_transient_is_not_a_conflict():
    """A transient used only inside the scope is allocated per scope instance
    (``AllocationLifetime.Scope``), so concurrent writes to it cannot collide.
    Reporting these would bury the real conflicts in noise."""
    sdfg = dace.SDFG("scope_local_transient")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("b", [N], dace.float64)
    sdfg.add_transient("tmp", [1], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("m", dict(i=f"0:{N}"))
    stage = state.add_tasklet("stage", {"__in"}, {"__out"}, "__out = __in * 2")
    use = state.add_tasklet("use", {"__in"}, {"__out"}, "__out = __in + 1")
    tmp = state.add_access("tmp")
    state.add_memlet_path(state.add_read("a"), entry, stage, dst_conn="__in", memlet=Memlet("a[i]"))
    state.add_edge(stage, "__out", tmp, None, Memlet("tmp[0]"))
    state.add_edge(tmp, None, use, "__in", Memlet("tmp[0]"))
    state.add_memlet_path(use, exit_node, state.add_write("b"), src_conn="__out", memlet=Memlet("b[i]"))

    result, warned = _apply(sdfg)
    assert not result["resolved"] and not result["unresolved"] and not warned


# --- The acceptance corpus, as produced by the Python frontend


def _frontend_sdfg(program, *arguments) -> dace.SDFG:
    from dace.frontend.python import nextgen
    from dace.sdfg.analysis.schedule_tree.tree_to_sdfg import from_schedule_tree

    return from_schedule_tree(nextgen.parse_program(program, *arguments))


M = 12
_matrix = (np.zeros((M, M)), np.zeros((M, M)))


@dace.program
def _augmented(a: dace.float64[M, M], b: dace.float64[M, M]):
    for i in dace.map[0:M]:
        for j in dace.map[0:M]:
            b[i, 0] += a[i, j]


@dace.program
def _spelled_out(a: dace.float64[M, M], b: dace.float64[M, M]):
    for i in dace.map[0:M]:
        for j in dace.map[0:M]:
            b[i, 0] = b[i, 0] + a[i, j]


@dace.program
def _combiner_call(a: dace.float64[M, M], b: dace.float64[M, M]):
    for i in dace.map[0:M]:
        for j in dace.map[0:M]:
            b[i, 0] = max(b[i, 0], a[i, j])


@dace.program
def _chained_self_reference(a: dace.float64[M, M], b: dace.float64[M, M]):
    for i in dace.map[0:M]:
        for j in dace.map[0:M]:
            b[i, 0] += b[i, 0] + a[i, j]


@dace.program
def _partitioned_replacement(A: dace.float64[4, 8], out: dace.float64[4]):
    for i in dace.map[0:4]:
        out[i] = np.mean(A[i])


@dace.program
def _map_invariant_replacement(A: dace.float64[4, 8], out: dace.float64[1]):
    for i in dace.map[0:4]:
        out[0] = np.mean(A[i])


@pytest.mark.parametrize(
    "program, arguments",
    [
        (_augmented, _matrix),
        (_spelled_out, _matrix),
        (_combiner_call, _matrix),
        (_partitioned_replacement, (np.zeros((4, 8)), np.zeros(4))),
    ],
)
def test_corpus_sound_programs_are_clean(program, arguments):
    """Shapes the frontend already resolves (or that never conflict) must come
    out of the pass with nothing to say -- no double resolution, no noise."""
    result, warned = _apply(_frontend_sdfg(program, *arguments))
    assert not result["resolved"] and not result["unresolved"] and not warned


def test_corpus_chained_self_reference_is_resolved():
    """``b += b + a``: ANF hoists the extra self-read into its own statement, so
    the frontend's marker sees a plain accumulation and emits a conflict
    resolution that folds a stale value — measured at ``769756.8`` where the
    serial answer is ~``10``. Composing the region recovers the true update,
    ``x + (x + y)``.

    Verified by EXECUTION under a sequential schedule: the update does not
    commute, so under a parallel schedule there is no single right answer to
    compare against, but with one iteration order there is exactly one, and the
    composed atomic update must reproduce it.
    """
    from dace import dtypes
    from dace.sdfg import nodes as sdfg_nodes

    # ``from_schedule_tree`` runs the pass itself, so the conversion already
    # carries the resolution -- applying it again must find nothing left.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sdfg = _frontend_sdfg(_chained_self_reference, *_matrix)
    assert any("Order-dependent" in str(w.message) for w in caught)
    assert "lambda x, y: x + (x + y)" in _wcrs(sdfg)

    result, _ = _apply(sdfg)
    assert not result["resolved"] and not result["unresolved"]
    sdfg.validate()

    for state in sdfg.states():
        for node in state.nodes():
            if isinstance(node, sdfg_nodes.MapEntry):
                node.map.schedule = dtypes.ScheduleType.Sequential

    rng = np.random.default_rng(0)
    a = rng.random((M, M))
    b = rng.random((M, M))
    expected = b.copy()
    for i in range(M):
        for j in range(M):
            expected[i, 0] = expected[i, 0] + (expected[i, 0] + a[i, j])

    result_b = b.copy()
    sdfg(a=a, b=result_b)
    assert np.allclose(result_b[:, 0], expected[:, 0])


def test_corpus_replacement_overwrite_is_reported():
    """A registry replacement expanded inside a map writing a map-invariant
    element: there is no Python statement to mark, because the writes come from
    the replacement's own subgraph."""
    result, warned = _apply(_frontend_sdfg(_map_invariant_replacement, np.zeros((4, 8)), np.zeros(1)))
    assert len(result["unresolved"]) == 1
    assert "overwrite" in result["unresolved"][0].reason
    assert warned


# Several writes in one iteration


def _neighboring_updates(a, b):
    for i in dace.map[1 : N - 1]:
        a[i - 1] += 1
        a[i] += b[i]
        a[i + 1] += 3


def _updates_in_branches(a, b):
    for i in dace.map[0 : N - 1]:
        if b[i] > 0.5:
            a[i] += 1
        else:
            a[i + 1] += 2


def _updates_in_a_loop(a, b):
    for i in dace.map[0 : N - 3]:
        for j in range(3):
            a[i + j] += b[i]
        a[i + 3] += 1


def _transposed_updates(a, b):
    for i, j in dace.map[0:4, 0:4]:
        a[4 * i + j] += b[j]
        a[4 * j + i] += 1


def _even_and_odd_updates(a, b):
    for i in dace.map[0 : N // 2]:
        a[2 * i] += 1
        a[2 * i + 1] += b[i]


def _updates_of_halves(a, b):
    for i in dace.map[0 : N // 2]:
        a[i] += 1
        a[i + N // 2] += b[i]


def _updates_of_one_element(a, b):
    for i in dace.map[0:N]:
        a[i] += 1
        a[i] += b[i]


@pytest.mark.parametrize(
    "function, resolved",
    [
        (_neighboring_updates, True),
        (_updates_in_branches, True),
        (_updates_in_a_loop, True),
        (_transposed_updates, True),
        (_even_and_odd_updates, False),
        (_updates_of_halves, False),
        (_updates_of_one_element, False),
    ],
)
def test_updates_of_elements_of_other_iterations(function, resolved):
    """Each update writes another element in every iteration, but some also write the elements of another update."""
    a, b = np.zeros(N), np.random.default_rng(0).random(N)
    expected = a.copy()
    function(expected, b)
    program = dace.program(function)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*write conflict.*")
        sdfg = program.to_sdfg(a, b, simplify=True)
    updates = [
        edge.data
        for nested_sdfg in sdfg.all_sdfgs_recursive()
        for state in nested_sdfg.states()
        for edge in state.edges()
        if isinstance(edge.src, nodes.Tasklet) and not edge.data.is_empty()
    ]
    writes = [memlet for memlet in updates if memlet.data == "a"]
    assert writes
    assert all((memlet.wcr is not None) == resolved for memlet in writes)
    program(a, b)
    assert np.allclose(a, expected)


def _two_writes(first: str, second: str) -> dace.SDFG:
    """``for i, j in map: a[first] = b[i, j]; a[second] = 2 * b[i, j]``"""
    sdfg = dace.SDFG("two_writes")
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_array("a", ["M", "M"], dace.float64)
    sdfg.add_array("b", ["M", "M"], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("m", dict(i="1:M-1", j="1:M-1"))
    read, write = state.add_read("b"), state.add_write("a")
    for name, subset, code in (("first", first, "__out = __in"), ("second", second, "__out = 2 * __in")):
        tasklet = state.add_tasklet(name, {"__in"}, {"__out"}, code)
        state.add_memlet_path(read, entry, tasklet, dst_conn="__in", memlet=Memlet("b[i, j]"))
        state.add_memlet_path(tasklet, exit_node, write, src_conn="__out", memlet=Memlet(f"a[{subset}]"))
    return sdfg


@pytest.mark.parametrize("first, second", [("i, j", "i, j + 1"), ("i, j", "i - 1, j"), ("i, j", "i + 1, j - 1")])
def test_reports_writes_to_elements_of_other_iterations(first, second):
    sdfg = _two_writes(first, second)
    with pytest.warns(UserWarning, match="another iteration can write the same element"):
        result = ResolveWriteConflicts().apply_pass(sdfg, {})
    assert len(result["unresolved"]) == 1 and not result["resolved"]


def test_reports_undecidable_neighbors_without_a_warning():
    sdfg = _two_writes("i, j", "j, i")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = ResolveWriteConflicts().apply_pass(sdfg, {})
    assert len(result["undecidable"]) == 1 and not result["resolved"] and not result["unresolved"]


if __name__ == "__main__":
    for _code, _combiner, _reference in [
        ("__out = __acc + __in", "lambda x, y: x + y", lambda a: a.sum()),
        ("__out = __in + __acc", "lambda x, y: x + y", lambda a: a.sum()),
        ("__out = max(__acc, __in)", "lambda x, y: max(x, y)", lambda a: max(a.max(), 0.0)),
        ("__out = min(__in, __acc)", "lambda x, y: min(x, y)", lambda a: min(a.min(), 0.0)),
    ]:
        test_resolves_order_independent_accumulation(_code, _combiner, _reference)
    for _code, _combiner in [
        ("__out = __in - __acc", "lambda x, y: y - x"),
        ("__out = __acc % __in", "lambda x, y: x % y"),
    ]:
        test_resolves_but_reports_order_dependent_update(_code, _combiner)
    test_reports_unresolvable_accumulation()
    test_resolves_a_nonlinear_but_factorable_update()
    test_modulo_is_not_treated_as_order_independent()
    test_write_through_a_data_dependent_index_is_undecidable()
    test_writes_to_a_referenced_container_are_undecidable()
    test_partitioned_write_is_not_a_conflict()
    test_write_through_a_view_is_not_a_conflict()
    test_existing_conflict_resolution_is_left_alone()
    test_folds_an_existing_conflict_resolution_over_a_self_read()
    test_reports_conflicting_overwrite()
    test_accumulator_initialization_survives_resolution()
    test_per_iteration_transient_is_not_a_conflict()
    for _program, _arguments in [
        (_augmented, _matrix),
        (_spelled_out, _matrix),
        (_combiner_call, _matrix),
        (_partitioned_replacement, (np.zeros((4, 8)), np.zeros(4))),
    ]:
        test_corpus_sound_programs_are_clean(_program, _arguments)
    test_corpus_chained_self_reference_is_resolved()
    test_corpus_replacement_overwrite_is_reported()
    for function, resolved in (
        (_neighboring_updates, True),
        (_updates_in_branches, True),
        (_updates_in_a_loop, True),
        (_transposed_updates, True),
        (_even_and_odd_updates, False),
        (_updates_of_halves, False),
        (_updates_of_one_element, False),
    ):
        test_updates_of_elements_of_other_iterations(function, resolved)
    for first, second in (("i, j", "i, j + 1"), ("i, j", "i - 1, j"), ("i, j", "i + 1, j - 1")):
        test_reports_writes_to_elements_of_other_iterations(first, second)
    test_reports_undecidable_neighbors_without_a_warning()
