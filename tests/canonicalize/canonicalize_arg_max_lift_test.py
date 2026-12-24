# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for the arg-reduction phase of :class:`~dace.transformation.passes.canonicalize.idiom_recognition.carried.LiftReductions`.

Covers TSVC s314 (max), s316 (min), and refusals on the v1 out-of-scope shapes
(s3113 -- unary transform on the gather; s315 -- index-tracking variant).
"""

import copy
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import dace
from dace.libraries.standard.nodes import Reduce
from dace.libraries.standard.nodes.scan import Scan
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.passes.canonicalize.idiom_recognition.carried import LiftReductions
from dace.transformation.passes.canonicalize.idiom_recognition.lift_preprocess import LiftPreprocess
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.loop_to_reduce import lift_scalar_reductions
from tests.sdfg.cfg_list_in_place_test import assert_tree_consistent


def assert_cfg_list_matches_reset(sdfg: dace.SDFG) -> None:
    """The kept CFG list and ids equal a fresh copy's after ``reset_cfg_list``, and every parent pointer holds."""
    fresh = copy.deepcopy(sdfg)
    fresh.reset_cfg_list()
    kept = [(type(r).__name__, r.label, r.cfg_id) for r in sdfg.cfg_list]
    assert kept == [(type(r).__name__, r.label, r.cfg_id) for r in fresh.cfg_list]
    assert_tree_consistent(sdfg)


def _num_scan_nodes(sdfg) -> int:
    return sum(1 for n, _ in sdfg.all_nodes_recursive() if isinstance(n, Scan))


N = dace.symbol("N")


def _num_loops(sdfg):
    return sum(1 for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion) and r.loop_variable)


def _num_reduces(sdfg):
    return sum(1 for n, _ in sdfg.all_nodes_recursive() if isinstance(n, Reduce))


# Positive: TSVC s314 (max) and s316 (min).


def test_tsvc_s314_max_value_only() -> None:
    """``x = a[0]; for i in range(1, N): if a[i] > x: x = a[i]`` lifts to a
    ``Reduce(Max)`` libnode. The pre-loop init ``x = a[0]`` is preserved as
    the seed via the libnode's ``identity=None`` semantics (WCR-Max folds the
    output's existing value into the reduction).
    """

    @dace.program
    def s314_tsvc_s314_max_value_only(a: dace.float64[N], result: dace.float64[1]):
        x = a[0]
        for i in range(1, N):
            if a[i] > x:
                x = a[i]
        result[0] = x

    sdfg = s314_tsvc_s314_max_value_only.to_sdfg(simplify=True)
    assert _num_loops(sdfg) == 1
    res = LiftReductions().apply_arg_reductions(sdfg, {})
    sdfg.validate()
    assert res == 1
    assert_cfg_list_matches_reset(sdfg)
    assert _num_loops(sdfg) == 0
    assert _num_reduces(sdfg) == 1

    n = 16
    rng = np.random.default_rng(314)
    a = rng.standard_normal(n)
    out = np.zeros(1)
    sdfg(a=a, result=out, N=n)
    assert np.isclose(out[0], np.max(a)), f"got {out[0]}, expected {np.max(a)}"


def test_the_lift_on_a_split_takes_the_loops_it_is_given() -> None:
    """``IdiomRecognition(only=...)`` re-lifts the segments of a split, and no other loop."""

    @dace.program
    def max_fold(a: dace.float64[20], x: dace.float64[1]):
        x[0] = a[0]
        for i in range(1, 20):
            if a[i] > x[0]:
                x[0] = a[i]

    sdfg = max_fold.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    loops = [r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion)]
    assert LiftReductions(only=[]).apply_arg_reductions(sdfg, {}) is None
    assert LiftReductions(only=[sdfg]).apply_arg_reductions(sdfg, {}) is None
    assert LiftReductions(only=loops).apply_arg_reductions(sdfg, {}) == 1


def test_tsvc_s316_min_value_only() -> None:
    """``<`` instead of ``>`` → ``Reduce(Min)``."""

    @dace.program
    def s316(a: dace.float64[N], result: dace.float64[1]):
        x = a[0]
        for i in range(1, N):
            if a[i] < x:
                x = a[i]
        result[0] = x

    sdfg = s316.to_sdfg(simplify=True)
    res = LiftReductions().apply_arg_reductions(sdfg, {})
    sdfg.validate()
    assert res == 1

    n = 12
    rng = np.random.default_rng(316)
    a = rng.standard_normal(n)
    out = np.zeros(1)
    sdfg(a=a, result=out, N=n)
    assert np.isclose(out[0], np.min(a)), f"got {out[0]}, expected {np.min(a)}"


def test_max_corner_first_element_is_max() -> None:
    """``a[0]`` is the maximum -- the libnode's pre-existing-output seed picks
    it up even though the input slice ``a[1:N]`` excludes index 0."""

    @dace.program
    def kernel_max_corner_first_element_is_max(a: dace.float64[N], result: dace.float64[1]):
        x = a[0]
        for i in range(1, N):
            if a[i] > x:
                x = a[i]
        result[0] = x

    sdfg = kernel_max_corner_first_element_is_max.to_sdfg(simplify=True)
    LiftReductions().apply_arg_reductions(sdfg, {})
    sdfg.validate()
    a = np.array([100.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    out = np.zeros(1)
    sdfg(a=a, result=out, N=6)
    assert np.isclose(out[0], 100.0)


# Refusals: v1 out-of-scope shapes.


def test_lifts_abs_transform_s3113() -> None:
    """TSVC s3113: ``av = abs(a[i]); if av > maxv: maxv = av`` -- a max reduction
    over the ABS-transformed gather. The abs path materialises ``buf[j] =
    abs(a[j])`` into a contiguous transient, then a ``Reduce(Max)`` over ``buf``;
    the result is ``max(|a|)``."""

    @dace.program
    def s3113(a: dace.float64[N], b: dace.float64[2]):
        maxv = abs(a[0])
        for i in range(N):
            av = abs(a[i])
            if av > maxv:
                maxv = av
        b[0] = maxv

    sdfg = s3113.to_sdfg(simplify=True)
    res = LiftReductions().apply_arg_reductions(sdfg, {})
    assert res == 1, "abs-transform max reduction should lift"
    sdfg.validate()
    assert _num_loops(sdfg) == 0 and _num_reduces(sdfg) == 1

    n = 20
    rng = np.random.default_rng(3113)
    a = rng.standard_normal(n)  # mixed signs -> abs matters
    out = np.zeros(2)
    sdfg(a=a, b=out, N=n)
    assert np.isclose(out[0], np.max(np.abs(a))), f"got {out[0]}, expected {np.max(np.abs(a))}"


def test_a_length_named_like_the_parameter_of_the_transform_map_keeps_its_value() -> None:
    """The map that fills the buffer of ``abs(a[_j])`` runs over ``_j``: a length ``_j`` was hidden by it."""
    size = dace.symbol("_j")

    @dace.program
    def largest_magnitude(a: dace.float64[size], b: dace.float64[2]):
        largest = abs(a[0])
        for i in range(size):
            magnitude = abs(a[i])
            if magnitude > largest:
                largest = magnitude
        b[0] = largest

    sdfg = largest_magnitude.to_sdfg(simplify=True)
    assert LiftReductions().apply_arg_reductions(sdfg, {}) == 1
    sdfg.validate()
    a = np.random.default_rng(3113).standard_normal(20)
    a[13] = -9.0
    out = np.zeros(2)
    sdfg(a=a, b=out, _j=20)
    assert out[0] == 9.0


# Reproducer: Fix the extended canon/vectorize corpus failures: dominators, distribution order, renamed... (a4cd2cc99f)
def test_lifts_a_seed_bound_through_a_renamed_copy():
    """TSVC s3113 as the corpus spells it: a dead ``maxv = 0`` renames the live seed, ``maxv := maxv_0``."""
    from dace.transformation.passes.canonicalize.pipeline import canonicalize

    @dace.program
    def s3113_reseeded(a: dace.float64[N], b: dace.float64[2]):
        maxv = dace.float64(0)
        maxv = abs(a[0])
        for i in range(N):
            av = abs(a[i])
            if av > maxv:
                maxv = av
        b[0] = maxv

    sdfg = s3113_reseeded.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    assert _num_loops(sdfg) == 0, "the max reduction stays a sequential loop"

    a = np.random.default_rng(3114).standard_normal(20)
    out = np.zeros(2)
    sdfg(a=a, b=out, N=a.size)
    assert out[0] == np.max(np.abs(a))


def test_refuses_index_tracking_s315() -> None:
    """TSVC s315 in its DATA-carrier form (``x`` / ``index`` as Scalars, the
    shape ``to_sdfg(simplify=True)`` produces): the true-branch writes BOTH the
    value carrier and an index, so the data-carrier path sees two terminal
    AccessNodes and refuses. (The SYMBOL-carrier form -- what full canonicalize
    produces -- DOES lift to an ``ArgReduce`` libnode; see
    ``test_symbol_carrier_argmax_with_index``.)"""

    @dace.program
    def s315(a: dace.float64[N], result: dace.float64[1]):
        x = a[0]
        index = 0
        for i in range(N):
            if a[i] > x:
                x = a[i]
                index = i
        result[0] = x + float(index)

    sdfg = s315.to_sdfg(simplify=True)
    res = LiftReductions().apply_arg_reductions(sdfg, {})
    assert res is None, "index-tracking variant should be refused in v1"


def test_refuses_non_comparison_condition() -> None:
    """The body's condition must be a single ``a OP b`` comparison; bitwise/
    boolean operators are out of scope."""

    @dace.program
    def kernel_refuses_non_comparison_condition(a: dace.float64[N], b: dace.int64[N], result: dace.float64[1]):
        x = a[0]
        for i in range(1, N):
            if b[i] != 0 and a[i] > x:
                x = a[i]
        result[0] = x

    sdfg = kernel_refuses_non_comparison_condition.to_sdfg(simplify=True)
    res = LiftReductions().apply_arg_reductions(sdfg, {})
    # The compound condition is wrapped in a chain of iedges that the matcher
    # can't trace back to a single ``Compare`` AST node. Refuse.
    assert res is None


def test_refuses_subtraction_op() -> None:
    """``Sub`` is not in :data:`~dace.transformation.passes.analysis.recurrence.GUARDED_FOLDS`; only ``>``, ``<``, ``>=``, ``<=``."""

    @dace.program
    def kernel_refuses_subtraction_op(a: dace.float64[N], result: dace.float64[1]):
        x = a[0]
        for i in range(1, N):
            if a[i] != x:  # ``!=`` not in the set
                x = a[i]
        result[0] = x

    sdfg = kernel_refuses_subtraction_op.to_sdfg(simplify=True)
    res = LiftReductions().apply_arg_reductions(sdfg, {})
    assert res is None


# Look-alike refusals: shapes that pattern-match argmax superficially but
# don't actually compute argmax. The matcher must refuse all of these.


def test_strided_value_fold_reads_only_the_visited_elements() -> None:
    """``range(1, N, 2)`` folds ``a[1:N:2]``.

    The global minimum sits on the even slots the loop never reads, so a fold over ``a[1:N]`` returns ``-100``.
    """

    @dace.program
    def strided_min(a: dace.float64[N], out: dace.float64[1]):
        x = a[1]
        for i in range(1, N, 2):
            if a[i] < x:
                x = a[i]
        out[0] = x

    sdfg = strided_min.to_sdfg(simplify=True)
    assert LiftReductions().apply_arg_reductions(sdfg, {}) == 1
    sdfg.validate()
    assert _num_loops(sdfg) == 0
    steps = [
        str(rng[2])
        for node, state in sdfg.all_nodes_recursive()
        if isinstance(node, Reduce)
        for rng in state.in_edges(node)[0].data.subset.ndrange()
    ]
    assert steps == ["2"]
    a = np.array([-100.0 if k % 2 == 0 else float(k) for k in range(16)])
    out = np.zeros(1)
    sdfg(a=a.copy(), out=out, N=16)
    assert out[0] == a[1:16:2].min()


def test_lookalike_refuses_symbolic_stride() -> None:
    """``for i in range(0, N, K)`` with symbolic ``K``; the
    integer-stride check throws ``TypeError`` on the symbol and the matcher
    refuses."""
    K = dace.symbol("K_arg_stride")

    @dace.program
    def kernel_lookalike_refuses_symbolic_stride(a: dace.float64[N], result: dace.float64[1]):
        x = a[0]
        for i in range(0, N, K):
            if a[i] > x:
                x = a[i]
        result[0] = x

    res = LiftReductions().apply_arg_reductions(kernel_lookalike_refuses_symbolic_stride.to_sdfg(simplify=True), {})
    assert res is None, "symbolic stride must be refused"


def test_lookalike_refuses_carrier_written_to_constant() -> None:
    """``if a[i] > x: x = 0.0`` -- the write doesn't read ``a[i]``; this is a
    threshold reset, not argmax. The true-branch state writes ``x`` from a
    constant tasklet, so the gather-resolver fails to find ``a[loop_var]``
    on the source side."""

    @dace.program
    def kernel_lookalike_refuses_carrier_written_to_constant(a: dace.float64[N], result: dace.float64[1]):
        x = a[0]
        for i in range(1, N):
            if a[i] > x:
                x = 0.0
        result[0] = x

    res = LiftReductions().apply_arg_reductions(
        kernel_lookalike_refuses_carrier_written_to_constant.to_sdfg(simplify=True), {}
    )
    assert res is None, "constant write under cond is not argmax"


def test_lookalike_refuses_cond_doesnt_reference_carrier() -> None:
    """``if a[i] > b[i]: x = a[i]`` -- the comparison reads ``b[i]`` instead
    of the carrier. The carrier-name extracted from the comparison RHS would
    be ``b_index`` (the b-gather symbol), not ``x``, so the carrier classifier
    refuses (``b_index`` is not in ``sdfg.arrays`` as a scalar carrier)."""

    @dace.program
    def kernel_lookalike_refuses_cond_doesnt_reference_carrier(
        a: dace.float64[N], b: dace.float64[N], result: dace.float64[1]
    ):
        x = a[0]
        for i in range(1, N):
            if a[i] > b[i]:
                x = a[i]
        result[0] = x

    res = LiftReductions().apply_arg_reductions(
        kernel_lookalike_refuses_cond_doesnt_reference_carrier.to_sdfg(simplify=True), {}
    )
    assert res is None, "cond reading a different array is not argmax"


def test_lookalike_refuses_body_after_conditional() -> None:
    """``if a[i] > x: x = a[i]; b[i] = x`` -- the loop body has additional
    work *after* the conditional (writes to ``b``). Lifting would drop the
    ``b`` write; the matcher must refuse. (The body of the loop has more
    blocks than just the ConditionalBlock + empty wrappers.)"""

    @dace.program
    def kernel_lookalike_refuses_body_after_conditional(
        a: dace.float64[N], b: dace.float64[N], result: dace.float64[1]
    ):
        x = a[0]
        for i in range(1, N):
            if a[i] > x:
                x = a[i]
            b[i] = x  # extra unconditional body work
        result[0] = x

    res = LiftReductions().apply_arg_reductions(
        kernel_lookalike_refuses_body_after_conditional.to_sdfg(simplify=True), {}
    )
    assert res is None, "unconditional body work alongside the cond is not pure argmax"


@dace.program
def constant_init_carrier(a: dace.float64[N], result: dace.float64[1]):
    """``x = 0.0`` -- a constant pre-loop init instead of ``a[0]``."""
    x = 0.0
    for i in range(N):
        if a[i] > x:
            x = a[i]
    result[0] = x


def test_constant_init_carrier_lifts_and_keeps_the_seed() -> None:
    """A constant carrier init is lifted, with the seed kept as the WCR identity."""
    sdfg = constant_init_carrier.to_sdfg(simplify=True)
    assert LiftReductions().apply_arg_reductions(sdfg, {}) == 1, "a constant carrier init is in scope for the lift"
    sdfg.validate()
    a = np.array([1.0, 5.0, -3.0, 2.0])
    out = np.zeros(1)
    sdfg(a=a, result=out, N=4)
    assert np.isclose(out[0], 5.0)


def test_constant_init_carrier_matches_the_sequential_loop_on_all_negative_data() -> None:
    """All-negative data: the lifted reduce must answer the seed, exactly as the loop does."""
    a = np.array([-1.0, -5.0, -3.0, -2.0])

    ref_sdfg = constant_init_carrier.to_sdfg(simplify=True)
    ref = np.zeros(1)
    ref_sdfg(a=a.copy(), result=ref, N=4)

    sdfg = constant_init_carrier.to_sdfg(simplify=True)
    assert LiftReductions().apply_arg_reductions(sdfg, {}) == 1
    sdfg.validate()
    out = np.zeros(1)
    sdfg(a=a.copy(), result=out, N=4)
    assert np.isclose(out[0], ref[0]) and np.isclose(out[0], 0.0), (
        f"the seed is part of the program: `x = 0.0` with all-negative data answers 0.0 both ways, "
        f"got lifted={out[0]} sequential={ref[0]}"
    )


# Cross-pass non-interference: ArgMax/Reduce/Scan look-alikes mustn't trigger
# the wrong pass.


def test_argmax_doesnt_lift_a_plain_reduction_loop() -> None:
    """``for i: s = s + a[i]`` -- this is a Reduce shape (handled by
    ``LoopToReduce`` / ``AccumulatorToMapAndReduce``), NOT an argmax. The
    body has no ConditionalBlock, so LiftReductions must refuse."""

    @dace.program
    def kernel_argmax_doesnt_lift_a_plain_reduction_loop(a: dace.float64[N], result: dace.float64[1]):
        s = 0.0
        for i in range(N):
            s = s + a[i]
        result[0] = s

    res = LiftReductions().apply_arg_reductions(
        kernel_argmax_doesnt_lift_a_plain_reduction_loop.to_sdfg(simplify=True), {}
    )
    assert res is None, "plain reduction is not argmax"


def test_argmax_doesnt_lift_a_scan_loop() -> None:
    """``for i: out[i+1] = out[i] + a[i]`` -- Scan shape; out is array-write
    indexed by loop var. No ConditionalBlock; LiftReductions must refuse."""

    @dace.program
    def kernel_argmax_doesnt_lift_a_scan_loop(a: dace.float64[N], out: dace.float64[N + 1]):
        for i in range(N):
            out[i + 1] = out[i] + a[i]

    res = LiftReductions().apply_arg_reductions(kernel_argmax_doesnt_lift_a_scan_loop.to_sdfg(simplify=True), {})
    assert res is None, "scan recurrence is not argmax"


def test_loop_to_reduce_doesnt_lift_an_argmax_loop() -> None:
    """A real argmax loop (track BOTH the max value AND its index) must NOT
    be lifted by ``LoopToReduce``. The branch body writes TWO accumulators
    inside the conditional (``x = a[i]`` AND ``idx = i``); a single
    ``Reduce`` libnode can carry only one fold. ``LiftReductions`` is the right handler for this shape -- it
    materialises the index/value pair into a paired libnode that the
    standard ``Reduce`` cannot express.

    Note: the prior version of this test used the TSVC s314 ``max`` kernel
    (no index tracking); the slice 2a branched-min/max extension to
    ``_extract`` deliberately lifts that shape because ``max(x, a[i])`` is
    idempotent. The intent of THIS test is the argmax contract -- two
    accumulators inside the guard -- so the kernel updated to actually
    exercise that.
    """

    @dace.program
    def argmax_kernel(a: dace.float64[N], val_out: dace.float64[1], idx_out: dace.int64[1]):
        x = a[0]
        idx = 0
        for i in range(1, N):
            if a[i] > x:
                x = a[i]
                idx = i
        val_out[0] = x
        idx_out[0] = idx

    sdfg = argmax_kernel.to_sdfg(simplify=True)
    res = lift_scalar_reductions(sdfg)
    assert res is None, "LoopToReduce must not lift conditional argmax loops (two accumulators in the branch)"


def test_loop_to_scan_doesnt_lift_an_argmax_loop():
    """And LoopToScan must also leave argmax loops alone."""
    from dace.transformation.passes.canonicalize.idiom_recognition.lift_scans import LiftScans

    @dace.program
    def s314_loop_to_scan_doesnt_lift_an_argmax_loop(a: dace.float64[N], result: dace.float64[1]):
        x = a[0]
        for i in range(1, N):
            if a[i] > x:
                x = a[i]
        result[0] = x

    sdfg = s314_loop_to_scan_doesnt_lift_an_argmax_loop.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    assert LiftScans().apply_pass(sdfg, {}) is None
    assert _num_scan_nodes(sdfg) == 0, "LoopToScan must not lift conditional argmax loops"


def test_loop_to_reduce_doesnt_lift_a_scan_loop() -> None:
    """Cross-check the other direction: a scan loop must not be picked up by
    LoopToReduce."""

    @dace.program
    def scan(a: dace.float64[N], out: dace.float64[N + 1]):
        for i in range(N):
            out[i + 1] = out[i] + a[i]

    res = lift_scalar_reductions(scan.to_sdfg(simplify=True))
    assert res is None, "LoopToReduce must not lift scan recurrences"


def test_loop_to_scan_doesnt_lift_a_reduction_loop():
    """And LoopToScan must not pick up plain reductions."""
    from dace.transformation.passes.canonicalize.idiom_recognition.lift_scans import LiftScans

    @dace.program
    def reduce_loop(a: dace.float64[N], result: dace.float64[1]):
        s = 0.0
        for i in range(N):
            s = s + a[i]
        result[0] = s

    sdfg = reduce_loop.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    LiftScans().apply_pass(sdfg, {})
    assert _num_scan_nodes(sdfg) == 0, "LoopToScan must not lift plain reductions"


# Symbol-carrier tests: the carrier ``x`` lives on interstate-edge assignments,
# not as a Scalar / length-1 array. Constructed manually because the Python
# frontend doesn't naturally produce symbol-bound argmax carriers; ``x``-as-
# symbol is the cloudsc / ICON shape (e.g. iter counters bound via iedges).


def _build_symbol_argmax_sdfg(
    label: str, in_loop_write_rhs: str, op: str = ">", inline_cond: bool = False, dtype: dace.typeclass = dace.float64
):
    """Construct an SDFG where the argmax carrier ``x`` is a symbol.

    :param op: comparison operator in the guard (``'>'`` -> Max, ``'<'`` -> Min).
    :param dtype: element type of the gathered array, the result and the carrier symbols.
    :param inline_cond: when True the comparison ``(a_index OP x)`` sits directly
        in the ConditionalBlock condition (the shape full canonicalize produces
        for TSVC s314/s316); when False it is indirected through a ``__tmp0``
        symbol bound by an upstream iedge (the older frontend shape).

    Structure::

        [init]
            | iedge: x := a[0]
            v
        [LoopRegion(loop_var=i, range(1, N))]
            body:
                [start (empty)]
                    | iedge: a_index := a[i]
                    v
                [cond_prep (empty)]
                    | iedge: __tmp := (a_index > x)
                    v
                [ConditionalBlock(__tmp)]
                    true-branch:
                        [t1 (empty)]
                            | iedge: x := <in_loop_write_rhs>
                            v
                        [t2 (empty)]
            v
        [post]
            (carrier ``x`` is read here as a symbol)

    :param in_loop_write_rhs: RHS of the carrier-write iedge inside the
        true-branch. Use ``'a[i]'`` for the positive test (real argmax shape)
        and ``'i'`` for the look-alike (wrong RHS) refusal test.
    """
    from dace.properties import CodeBlock
    from dace.sdfg.state import ControlFlowRegion

    sdfg = dace.SDFG(label)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [N], dtype)
    sdfg.add_array("result", [1], dtype)
    # Symbol carriers + helper symbols.
    sdfg.add_symbol("x", dtype)
    sdfg.add_symbol("a_index", dtype)
    sdfg.add_symbol("__tmp0", dace.bool)

    init_state = sdfg.add_state("init", is_start_block=True)

    loop = LoopRegion(
        label + "_loop", initialize_expr="i = 1", condition_expr="i < N", update_expr="i = i + 1", loop_var="i"
    )
    sdfg.add_node(loop)
    # Pre-loop iedge seeds the symbol from ``a[0]``.
    sdfg.add_edge(init_state, loop, dace.InterstateEdge(assignments={"x": "a[0]"}))

    # Loop body structure mirrors the Python-frontend lowering shape.
    start_blk = loop.add_state("start", is_start_block=True)
    cond_prep = loop.add_state("cond_prep")
    cond_block = ConditionalBlock("cond_block")
    loop.add_node(cond_block)

    loop.add_edge(start_blk, cond_prep, dace.InterstateEdge(assignments={"a_index": "a[i]"}))
    if inline_cond:
        # Comparison inlined directly in the condition (post-canonicalize shape).
        loop.add_edge(cond_prep, cond_block, dace.InterstateEdge())
        cond_code = f"(a_index {op} x)"
    else:
        # Comparison indirected through a ``__tmp0`` iedge (older frontend shape).
        loop.add_edge(cond_prep, cond_block, dace.InterstateEdge(assignments={"__tmp0": f"(a_index {op} x)"}))
        cond_code = "__tmp0"

    # True-branch: empty states with the carrier-write iedge between them.
    true_branch = ControlFlowRegion(label + "_true")
    cond_block.add_branch(CodeBlock(cond_code), true_branch)
    t1 = true_branch.add_state("t1", is_start_block=True)
    t2 = true_branch.add_state("t2")
    true_branch.add_edge(t1, t2, dace.InterstateEdge(assignments={"x": in_loop_write_rhs}))

    # Post-loop state: emit ``result[0] = x`` via a tasklet reading the symbol.
    post = sdfg.add_state("post")
    sdfg.add_edge(loop, post, dace.InterstateEdge())
    w = post.add_write("result")
    t = post.add_tasklet("write_result", {}, {"__out"}, "__out = x", language=dace.dtypes.Language.Python)
    post.add_edge(t, "__out", w, None, dace.Memlet(data="result", subset="0"))

    return sdfg


def test_symbol_carrier_positive() -> None:
    """Symbol-carrier argmax: ``x`` is a symbol bound by iedges (pre-loop
    init + in-loop write under the conditional). LiftReductions should:

    * detect the symbol carrier,
    * allocate a fresh transient scalar for the Reduce output,
    * extend the input slice down to ``start - 1`` to include the seed
      (``a[0]``) since the pre-loop iedge ``x := a[0]`` is dropped,
    * plant a bind iedge ``x := _arg_max_buf[0]`` after the reduce so the
      downstream state reads the correct symbol value.
    """
    sdfg = _build_symbol_argmax_sdfg("s_arg_pos", in_loop_write_rhs="a[i]")
    sdfg.validate()
    res = LiftReductions().apply_arg_reductions(sdfg, {})
    assert res == 1, "symbol-carrier argmax must lift"
    sdfg.validate()
    assert _num_loops(sdfg) == 0
    assert _num_reduces(sdfg) == 1

    n = 16
    rng = np.random.default_rng(1011)
    a = rng.standard_normal(n)
    out = np.zeros(1)
    sdfg(a=a, result=out, N=n)
    assert np.isclose(out[0], np.max(a)), f"got {out[0]}, expected {np.max(a)}"


@pytest.mark.parametrize("op, reduce_fn", [(">", np.max), ("<", np.min)])
def test_symbol_carrier_over_integers(op: str, reduce_fn: Callable[[np.ndarray], Any]) -> None:
    """An integer array lifts like a floating one. Regression: the reduction identity of an integer type was read
    from ``np.iinfo``, whose limits are Python ints and have no ``.item()``, so every integer symbol carrier
    crashed the pass."""
    sdfg = _build_symbol_argmax_sdfg("s_arg_int", in_loop_write_rhs="a[i]", op=op, dtype=dace.int32)
    sdfg.validate()
    assert LiftReductions().apply_arg_reductions(sdfg, {}) == 1, "integer symbol-carrier argmax must lift"
    sdfg.validate()
    assert _num_loops(sdfg) == 0

    n = 16
    a = np.random.default_rng(1011).integers(-100, 100, size=n).astype(np.int32)
    out = np.zeros(1, dtype=np.int32)
    sdfg(a=a, result=out, N=n)
    assert out[0] == reduce_fn(a), f"got {out[0]}, expected {reduce_fn(a)}"


def test_symbol_carrier_negative_wrong_rhs() -> None:
    """Look-alike with symbol carrier: the in-loop write is ``x := i`` instead
    of ``x := a[i]``. The carrier is updated to the index, not the value, so
    this is NOT argmax. The matcher's symbol-true-branch check verifies the
    RHS is ``arr[loop_var]`` or the gather symbol; ``i`` matches neither, so
    the lift is refused and the loop stays sequential.
    """
    sdfg = _build_symbol_argmax_sdfg("s_arg_neg", in_loop_write_rhs="i")
    sdfg.validate()
    res = LiftReductions().apply_arg_reductions(sdfg, {})
    assert res is None, "wrong-RHS symbol-carrier write must be refused"


def build_symbol_argmax_index_sdfg(label: str, op: str = ">", inline_cond: bool = True) -> dace.SDFG:
    """Symbol-carrier argmax/argmin that ALSO tracks the index (TSVC s315).

    Mirrors :func:`_build_symbol_argmax_sdfg` but the true-branch binds BOTH the
    value carrier ``x := a[i]`` and the index carrier ``index := i``; the pre-loop
    seeds are ``x := a[0]`` / ``index := 0``. The post state reads both symbols
    into ``result`` (value) and ``idx_result`` (index) so the lift can be
    verified end to end. LiftReductions must lift this to an ``ArgReduce`` libnode.
    """
    from dace.properties import CodeBlock
    from dace.sdfg.state import ControlFlowRegion

    sdfg = dace.SDFG(label)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("result", [1], dace.float64)
    sdfg.add_array("idx_result", [1], dace.int64)
    sdfg.add_symbol("x", dace.float64)
    sdfg.add_symbol("index", dace.int64)
    sdfg.add_symbol("a_index", dace.float64)
    sdfg.add_symbol("__tmp0", dace.bool)

    init_state = sdfg.add_state("init", is_start_block=True)
    loop = LoopRegion(
        label + "_loop", initialize_expr="i = 1", condition_expr="i < N", update_expr="i = i + 1", loop_var="i"
    )
    sdfg.add_node(loop)
    sdfg.add_edge(init_state, loop, dace.InterstateEdge(assignments={"x": "a[0]", "index": "0"}))

    start_blk = loop.add_state("start", is_start_block=True)
    cond_prep = loop.add_state("cond_prep")
    cond_block = ConditionalBlock("cond_block")
    loop.add_node(cond_block)
    loop.add_edge(start_blk, cond_prep, dace.InterstateEdge(assignments={"a_index": "a[i]"}))
    if inline_cond:
        loop.add_edge(cond_prep, cond_block, dace.InterstateEdge())
        cond_code = f"(a_index {op} x)"
    else:
        loop.add_edge(cond_prep, cond_block, dace.InterstateEdge(assignments={"__tmp0": f"(a_index {op} x)"}))
        cond_code = "__tmp0"

    true_branch = ControlFlowRegion(label + "_true")
    cond_block.add_branch(CodeBlock(cond_code), true_branch)
    t1 = true_branch.add_state("t1", is_start_block=True)
    t2 = true_branch.add_state("t2")
    true_branch.add_edge(t1, t2, dace.InterstateEdge(assignments={"x": "a[i]", "index": "i"}))

    post = sdfg.add_state("post")
    sdfg.add_edge(loop, post, dace.InterstateEdge())
    wv = post.add_write("result")
    tv = post.add_tasklet("write_val", {}, {"__o"}, "__o = x", language=dace.dtypes.Language.Python)
    post.add_edge(tv, "__o", wv, None, dace.Memlet(data="result", subset="0"))
    wi = post.add_write("idx_result")
    ti = post.add_tasklet("write_idx", {}, {"__o"}, "__o = index", language=dace.dtypes.Language.Python)
    post.add_edge(ti, "__o", wi, None, dace.Memlet(data="idx_result", subset="0"))
    return sdfg


@pytest.mark.parametrize("op,reducer", [(">", np.argmax), ("<", np.argmin)])
def test_symbol_carrier_argmax_with_index(op: str, reducer: Callable[[np.ndarray], Any]) -> None:
    """``if a[i] OP x: x = a[i]; index = i`` lifts to an ``ArgReduce`` libnode
    (two scalar outputs) whose value/index are bound back to the ``x`` / ``index``
    symbols. Verifies BOTH the extreme value and its (first-occurrence) index."""
    from dace.libraries.standard.nodes import ArgReduce

    sdfg = build_symbol_argmax_index_sdfg("s_argidx_" + ("max" if op == ">" else "min"), op=op)
    sdfg.validate()
    res = LiftReductions().apply_arg_reductions(sdfg, {})
    assert res == 1, "argmax-with-index must lift"
    sdfg.validate()
    assert _num_loops(sdfg) == 0
    assert sum(1 for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ArgReduce)) == 1

    n = 24
    rng = np.random.default_rng(815 if op == ">" else 816)
    a = rng.standard_normal(n)
    val = np.zeros(1)
    idx = np.zeros(1, dtype=np.int64)
    sdfg(a=a, result=val, idx_result=idx, N=n)
    expected_idx = int(reducer(a))
    expected_val = a[expected_idx]
    assert np.isclose(val[0], expected_val), f"value: got {val[0]}, expected {expected_val}"
    assert idx[0] == expected_idx, f"index: got {idx[0]}, expected {expected_idx}"


def test_symbol_carrier_inline_condition_max() -> None:
    """The comparison is inlined directly in the ConditionalBlock condition
    (``(a_index > x)``) rather than indirected through a ``__tmp0`` iedge. This
    is the shape full canonicalize produces for TSVC s314; the matcher must
    parse the comparison straight off the condition codeblock."""
    sdfg = _build_symbol_argmax_sdfg("s_arg_inline_max", in_loop_write_rhs="a[i]", op=">", inline_cond=True)
    sdfg.validate()
    res = LiftReductions().apply_arg_reductions(sdfg, {})
    assert res == 1, "inline-condition symbol-carrier argmax must lift"
    sdfg.validate()
    assert _num_loops(sdfg) == 0 and _num_reduces(sdfg) == 1

    n = 16
    rng = np.random.default_rng(701)
    a = rng.standard_normal(n)
    out = np.zeros(1)
    sdfg(a=a, result=out, N=n)
    assert np.isclose(out[0], np.max(a)), f"got {out[0]}, expected {np.max(a)}"


def test_symbol_carrier_min_inline_all_positive() -> None:
    """Min reduction (``<``) with a symbol carrier, inline condition, over
    ALL-POSITIVE data. Regression for the identity bug: a fresh symbol-carrier
    Reduce with ``identity=None`` defaults the accumulator to ``0``, so
    ``min(0, positives) == 0`` would wrongly return 0. The fix seeds the
    accumulator with the dtype's most-positive value, so the true minimum is
    returned (it is the TSVC s316 shape)."""
    sdfg = _build_symbol_argmax_sdfg("s_arg_inline_min", in_loop_write_rhs="a[i]", op="<", inline_cond=True)
    sdfg.validate()
    res = LiftReductions().apply_arg_reductions(sdfg, {})
    assert res == 1, "inline-condition symbol-carrier argmin must lift"
    sdfg.validate()

    n = 16
    rng = np.random.default_rng(702)
    a = rng.random(n) + 0.5  # strictly positive, so a wrong identity=0 would surface
    out = np.zeros(1)
    sdfg(a=a, result=out, N=n)
    assert np.isclose(out[0], np.min(a)), f"got {out[0]}, expected {np.min(a)} (identity bug returns 0)"


# Strided transform+index argmax/argmin (TSVC s318): ``maxv = max(|a[k]|)`` over
# a strided gather ``k = inc*i`` with an index carrier. After
# ``InductionVariableSubstitution`` closes the secondary IV ``k``, the gather is
# an affine ``a[base + coeff*i]``, which LiftReductions hands to an ArgReduce as a
# strided slice with ``transform='abs'`` -- one streaming pass, no staged copy
# (value + slice-local index). Built manually (mirrors the post-IV-subst frontend
# shape; ``a`` is given its own length symbol ``AL`` so the strided positions
# ``coeff*j`` stay in bounds).

_AL = dace.symbol("AL")


def _build_strided_abs_argmax_index_sdfg(label: str, op: str = ">", gather_form: str = "iv"):
    """s318 shape: abs-transformed argmax/argmin WITH index over a strided gather.

    :param gather_form: ``'closed'`` -> the clean closed form ``a[inc*i]``
        (``base=0``); ``'iv'`` -> the exact shape ``InductionVariableSubstitution``
        leaves, ``a[k + (i-1)*inc]`` (``base = k-inc`` with ``k`` bound pre-loop
        to ``inc``). Both decompose to ``coeff=inc``.
    """
    from dace.properties import CodeBlock
    from dace.sdfg.state import ControlFlowRegion

    sdfg = dace.SDFG(label)
    sdfg.add_symbol("AL", dace.int64)
    sdfg.add_array("a", [_AL], dace.float64)
    sdfg.add_array("result", [1], dace.float64)
    sdfg.add_array("idx_result", [1], dace.int64)
    sdfg.add_symbol("N", dace.int64)
    for s, t in (
        ("x", dace.float64),
        ("index", dace.int64),
        ("a_index", dace.float64),
        ("inc", dace.int32),
        ("k", dace.int32),
    ):
        sdfg.add_symbol(s, t)

    init = sdfg.add_state("init", is_start_block=True)
    loop = LoopRegion(
        label + "_loop", initialize_expr="i = 1", condition_expr="i < N", update_expr="i = i + 1", loop_var="i"
    )
    sdfg.add_node(loop)
    # Pre-loop seed: maxv = |a[0]|; index = 0; k = inc (the secondary-IV init).
    sdfg.add_edge(init, loop, dace.InterstateEdge(assignments={"x": "abs(a[0])", "index": "0", "k": "inc"}))

    sb = loop.add_state("start", is_start_block=True)
    cp = loop.add_state("cond_prep")
    cb = ConditionalBlock("cb")
    loop.add_node(cb)
    gather = "a[k + (i - 1) * inc]" if gather_form == "iv" else "a[inc * i]"
    loop.add_edge(sb, cp, dace.InterstateEdge(assignments={"a_index": gather}))
    loop.add_edge(cp, cb, dace.InterstateEdge())
    tb = ControlFlowRegion(label + "_true")
    cb.add_branch(CodeBlock(f"(abs(a_index) {op} x)"), tb)
    t1 = tb.add_state("t1", is_start_block=True)
    t2 = tb.add_state("t2")
    tb.add_edge(t1, t2, dace.InterstateEdge(assignments={"x": "abs(a_index)", "index": "i"}))

    post = sdfg.add_state("post")
    sdfg.add_edge(loop, post, dace.InterstateEdge())
    tv = post.add_tasklet("wv", {}, {"__o"}, "__o = x", language=dace.dtypes.Language.Python)
    post.add_edge(tv, "__o", post.add_write("result"), None, dace.Memlet("result[0]"))
    ti = post.add_tasklet("wi", {}, {"__o"}, "__o = index", language=dace.dtypes.Language.Python)
    post.add_edge(ti, "__o", post.add_write("idx_result"), None, dace.Memlet("idx_result[0]"))
    return sdfg


@pytest.mark.parametrize("op,reducer", [(">", np.argmax), ("<", np.argmin)])
@pytest.mark.parametrize("gather_form", ["closed", "iv"])
def test_strided_abs_argmax_with_index_s318(op: str, reducer: Callable[[np.ndarray], Any], gather_form: str) -> None:
    """``if |a[inc*i]| OP maxv: maxv = |a[inc*i]|; index = i`` lifts to one
    ``ArgReduce`` reading ``a`` strided, with the abs applied as it reads. Verifies
    BOTH the extreme |value| and its iteration index, for the clean closed form and
    the exact ``InductionVariableSubstitution`` output, max and min."""
    from dace.libraries.standard.nodes import ArgReduce

    sdfg = _build_strided_abs_argmax_index_sdfg(
        f"s318_{gather_form}_{'max' if op == '>' else 'min'}", op=op, gather_form=gather_form
    )
    sdfg.validate()
    res = LiftReductions().apply_arg_reductions(sdfg, {})
    assert res == 1, f"strided abs-argmax-with-index ({gather_form}) must lift"
    sdfg.validate()
    assert _num_loops(sdfg) == 0
    assert sum(1 for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ArgReduce)) == 1

    inc, n = 2, 8
    al = inc * (n - 1) + 4
    rng = np.random.default_rng(318 + (op == "<") + 10 * (gather_form == "iv"))
    a = rng.standard_normal(al)
    val = np.zeros(1)
    idx = np.zeros(1, dtype=np.int64)
    sdfg(a=a, result=val, idx_result=idx, N=n, inc=inc, AL=al)
    # Reduction set: |a[inc*j]| for j in 0..n-1 (seed j=0 plus loop i=1..n-1).
    strided = np.abs(a[[inc * j for j in range(n)]])
    ej = int(reducer(strided))
    assert np.isclose(val[0], strided[ej]), f"value: got {val[0]}, expected {strided[ej]}"
    assert idx[0] == ej, f"index: got {idx[0]}, expected {ej}"


def _scaling_transients(sdfg):
    """Transients whose allocation grows with a program symbol -- i.e. a copy of the input."""
    return sorted(
        name for name, desc in sdfg.arrays.items() if desc.transient and dace.symbolic.symlist(desc.total_size)
    )


@pytest.mark.parametrize("gather_form", ["closed", "iv"])
def test_s318_lift_streams_the_gather_rather_than_staging_it(gather_form: str) -> None:
    """The lift must not stage ``|a[inc*j]|`` into a transient the arg-reduction reads back.

    This is a property of the canonical FORM, not a speed knob: the staged copy is a full extra
    write plus a full extra read of the input to hold a value the scan computes in a register
    (4.2 GB each way at the corpus's XL size). So the assertions are that nothing of problem size
    is allocated, that the producing map is gone, and that the ArgReduce reads ``a`` itself with
    the abs as its own operand transform.
    """
    from dace.libraries.standard.nodes import ArgReduce

    sdfg = _build_strided_abs_argmax_index_sdfg(f"s318_stream_{gather_form}", gather_form=gather_form)
    assert LiftReductions().apply_arg_reductions(sdfg, {}) == 1
    sdfg.validate()

    assert _scaling_transients(sdfg) == [], "the lift allocated a problem-sized buffer"
    assert not [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.sdfg.nodes.MapEntry)], (
        "the producing map must be fused into the arg-reduction, not left beside it"
    )
    node, state = next((n, st) for n, st in sdfg.all_nodes_recursive() if isinstance(n, ArgReduce))
    assert node.transform == "abs", "the abs must be the arg-reduction's own transform"
    in_edge = next(e for e in state.in_edges(node) if e.dst_conn == "_in")
    assert in_edge.data.data == "a", f"the arg-reduction must read the input array, not {in_edge.data.data!r}"


@pytest.mark.parametrize("op,reducer", [(">", np.argmax), ("<", np.argmin)])
def test_s318_streamed_lift_keeps_the_first_extreme_on_ties(op: str, reducer: Callable[[np.ndarray], Any]) -> None:
    """Fusing the gather in must not move which occurrence of a repeated extreme wins.

    The guard is strict, so the sequential loop never updates on a tie and the FIRST |extreme|
    stands. Inputs are rounded so equal extremes actually occur -- random draws would never
    exercise the rule.
    """
    inc, n = 2, 12
    al = inc * (n - 1) + 4
    sdfg = _build_strided_abs_argmax_index_sdfg(
        f"s318_ties_{'max' if op == '>' else 'min'}", op=op, gather_form="closed"
    )
    assert LiftReductions().apply_arg_reductions(sdfg, {}) == 1
    sdfg.validate()

    a = np.zeros(al)
    for j, v in enumerate([3.0, -1.0, 3.0, 1.0, -3.0, 1.0, 2.0, -2.0, 3.0, 1.0, -1.0, 2.0]):
        a[inc * j] = v
    strided = np.abs(a[[inc * j for j in range(n)]])
    expected = int(reducer(strided))  # numpy also returns the FIRST occurrence
    assert sum(strided == strided[expected]) > 1, "the fixture must actually contain a tie"

    val = np.zeros(1)
    idx = np.zeros(1, dtype=np.int64)
    sdfg(a=a.copy(), result=val, idx_result=idx, N=n, inc=inc, AL=al)
    assert val[0] == strided[expected], f"value: got {val[0]}, expected {strided[expected]}"
    assert idx[0] == expected, f"index: got {idx[0]}, expected the first extreme at {expected}"


# False-positive guards for the strided transform+index path.


def test_strided_refuses_nonaffine_gather() -> None:
    """A non-affine gather index (``a[i*i]``) is not a strided IV gather; the
    affine decomposition rejects it and the loop stays sequential."""
    sdfg = _build_strided_abs_argmax_index_sdfg("s318_nonaffine", op=">", gather_form="closed")
    # Rewrite the gather to a quadratic index.
    for e in sdfg.all_interstate_edges():
        if e.data.assignments and "a_index" in e.data.assignments:
            e.data.assignments["a_index"] = "a[i * i]"
    sdfg.validate()
    assert LiftReductions().apply_arg_reductions(sdfg, {}) is None, "non-affine gather must be refused"


def test_strided_refuses_loop_variant_base() -> None:
    """The gather index ``a[m + inc*i]`` with ``m`` ALSO written on a body iedge
    is not loop-invariant in its base -- the closed form would be wrong, so
    refuse."""
    sdfg = _build_strided_abs_argmax_index_sdfg("s318_variant_base", op=">", gather_form="closed")
    sdfg.add_symbol("m", dace.int64)
    loop = next(n for n in sdfg.nodes() if isinstance(n, LoopRegion))
    # Seed ``m`` pre-loop and reassign it on a body iedge (the cond-prep edge) so
    # ``m`` is loop-variant; the gather reads it on a different edge (no race).
    for e in sdfg.in_edges(loop):
        if "x" in (e.data.assignments or {}):
            e.data.assignments["m"] = "0"
    for e in loop.all_interstate_edges():
        if e.data.assignments and "a_index" in e.data.assignments:
            e.data.assignments["a_index"] = "a[m + inc * i]"
        elif not e.data.assignments and getattr(e.src, "label", "") == "cond_prep":
            e.data.assignments["m"] = "m + 1"  # m reassigned in the body -> loop-variant
    sdfg.validate()
    assert LiftReductions().apply_arg_reductions(sdfg, {}) is None, "loop-variant gather base must be refused"


def test_strided_refuses_seed_position_mismatch() -> None:
    """The pre-loop seed reads ``a[5]`` but the gather's seed-iteration position
    is ``a[0]`` -- the buffer's first element would not match the real seed, so
    refuse (guards :meth:`_verify_affine_seed`)."""
    sdfg = _build_strided_abs_argmax_index_sdfg("s318_seed_mismatch", op=">", gather_form="closed")
    for e in sdfg.in_edges(next(n for n in sdfg.nodes() if isinstance(n, LoopRegion))):
        if "x" in (e.data.assignments or {}):
            e.data.assignments["x"] = "abs(a[5])"  # seed at the wrong position
    sdfg.validate()
    assert LiftReductions().apply_arg_reductions(sdfg, {}) is None, "seed-position mismatch must be refused"


def test_strided_refuses_index_init_mismatch() -> None:
    """The index carrier's pre-loop init is ``3`` (not ``start-1 == 0``); the
    ``index := (start-1) + idx`` bind would be wrong when the seed wins, so
    refuse."""
    sdfg = _build_strided_abs_argmax_index_sdfg("s318_idxinit", op=">", gather_form="closed")
    for e in sdfg.in_edges(next(n for n in sdfg.nodes() if isinstance(n, LoopRegion))):
        if "index" in (e.data.assignments or {}):
            e.data.assignments["index"] = "3"
    sdfg.validate()
    assert LiftReductions().apply_arg_reductions(sdfg, {}) is None, "index-init != start-1 must be refused"


def test_strided_refuses_value_only_no_transform_no_index() -> None:
    """A strided gather with NEITHER a transform NOR an index carrier (plain
    ``x := a[inc*i]``) is not handled by the combined path and is not unit
    stride, so it is refused (no value-only strided lift)."""
    from dace.properties import CodeBlock
    from dace.sdfg.state import ControlFlowRegion

    sdfg = dace.SDFG("s318_value_only_strided")
    sdfg.add_symbol("AL", dace.int64)
    sdfg.add_array("a", [_AL], dace.float64)
    sdfg.add_array("result", [1], dace.float64)
    sdfg.add_symbol("N", dace.int64)
    for s, t in (("x", dace.float64), ("a_index", dace.float64), ("inc", dace.int32)):
        sdfg.add_symbol(s, t)
    init = sdfg.add_state("init", is_start_block=True)
    loop = LoopRegion("vo_loop", initialize_expr="i = 1", condition_expr="i < N", update_expr="i = i + 1", loop_var="i")
    sdfg.add_node(loop)
    sdfg.add_edge(init, loop, dace.InterstateEdge(assignments={"x": "a[0]"}))
    sb = loop.add_state("start", is_start_block=True)
    cp = loop.add_state("cond_prep")
    cb = ConditionalBlock("cb")
    loop.add_node(cb)
    loop.add_edge(sb, cp, dace.InterstateEdge(assignments={"a_index": "a[inc * i]"}))
    loop.add_edge(cp, cb, dace.InterstateEdge())
    tb = ControlFlowRegion("vo_true")
    cb.add_branch(CodeBlock("(a_index > x)"), tb)
    t1 = tb.add_state("t1", is_start_block=True)
    t2 = tb.add_state("t2")
    tb.add_edge(t1, t2, dace.InterstateEdge(assignments={"x": "a_index"}))
    post = sdfg.add_state("post")
    sdfg.add_edge(loop, post, dace.InterstateEdge())
    tv = post.add_tasklet("wv", {}, {"__o"}, "__o = x", language=dace.dtypes.Language.Python)
    post.add_edge(tv, "__o", post.add_write("result"), None, dace.Memlet("result[0]"))
    sdfg.validate()
    assert LiftReductions().apply_arg_reductions(sdfg, {}) is None, "value-only strided gather must be refused"


# 2-D contiguous nested argmax (TSVC s3110 / s13110).


def test_2d_contiguous_argmax_with_two_indices():
    """``for i: for j: if aa[i, j] > maxv: maxv = aa[i, j]; xindex = i;
    yindex = j`` over the full (contiguous) array lifts to a single flat
    ``ArgReduce`` whose flat index is decomposed back into ``xindex = m // ncols``
    / ``yindex = m % ncols``. Verifies the lift fires and the value + BOTH indices
    match numpy's 2-D argmax end to end (TSVC s3110 / s13110)."""
    from dace.libraries.standard.nodes import ArgReduce
    from dace.transformation.passes.canonicalize.pipeline import canonicalize

    M = dace.symbol("M")

    @dace.program
    def argmax2d(aa: dace.float64[M, M], out: dace.float64[3]):
        maxv = aa[0, 0]
        xindex = 0
        yindex = 0
        for i in range(M):
            for j in range(M):
                if aa[i, j] > maxv:
                    maxv = aa[i, j]
                    xindex = i
                    yindex = j
        out[0] = maxv
        out[1] = float(xindex)
        out[2] = float(yindex)

    sdfg = argmax2d.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    assert sum(1 for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ArgReduce)) == 1
    assert _num_loops(sdfg) == 0

    m = 7
    rng = np.random.default_rng(3110)
    aa = rng.standard_normal((m, m))
    out = np.zeros(3)
    sdfg(aa=aa, out=out, M=m)
    flat = int(np.argmax(aa))
    xi, yi = flat // m, flat % m
    assert np.isclose(out[0], aa[xi, yi]), f"value: got {out[0]}, expected {aa[xi, yi]}"
    assert int(out[1]) == xi and int(out[2]) == yi, f"index: got ({out[1]}, {out[2]}), expected ({xi}, {yi})"


def test_2d_argmax_refuses_non_contiguous_partial_rows():
    """A nested argmax that scans only a partial, non-full inner range (``j`` up
    to ``M - 1``, skipping the last column) is NOT the whole contiguous array, so
    the 2-D lift is refused (left sequential) -- the flat-index equivalence does
    not hold for a strided/partial subset."""
    from dace.libraries.standard.nodes import ArgReduce
    from dace.transformation.passes.canonicalize.pipeline import canonicalize

    M = dace.symbol("M")

    @dace.program
    def partial2d(aa: dace.float64[M, M], out: dace.float64[3]):
        maxv = aa[0, 0]
        xindex = 0
        yindex = 0
        for i in range(M):
            for j in range(M - 1):  # partial inner range -> not the full array
                if aa[i, j] > maxv:
                    maxv = aa[i, j]
                    xindex = i
                    yindex = j
        out[0] = maxv
        out[1] = float(xindex)
        out[2] = float(yindex)

    sdfg = partial2d.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    assert sum(1 for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ArgReduce)) == 0

    m = 7
    rng = np.random.default_rng(13110)
    aa = rng.standard_normal((m, m))
    out = np.zeros(3)
    sdfg(aa=aa, out=out, M=m)
    ref = aa[:, : m - 1]
    flat = int(np.argmax(ref))
    xi, yi = flat // (m - 1), flat % (m - 1)
    assert np.isclose(out[0], ref[xi, yi])
    assert int(out[1]) == xi and int(out[2]) == yi


# Shifted gather: ``a[i + b]`` over a 0-based loop. Same reduced element set as
# the unshifted ``a[i]`` over ``b:N``, which is exactly what rebasing a loop's
# origin to 0 (``NormalizeLoopAndMapOrigin``) leaves behind.


def test_shifted_gather_max_value_only_lifts() -> None:
    """``x = a[0]; for i in range(0, N - 1): if a[i + 1] > x: x = a[i + 1]``
    gathers ``a[1:N]`` -- exactly what ``range(1, N)`` / ``a[i]`` gathers -- so
    it lifts to the same value-only ``Reduce(Max)``. The base is folded into the
    emitted slice; the seed sits at position 0, one gather-step below the loop's
    first."""

    @dace.program
    def shifted_max(a: dace.float64[N], result: dace.float64[1]):
        x = a[0]
        for i in range(0, N - 1):
            if a[i + 1] > x:
                x = a[i + 1]
        result[0] = x

    sdfg = shifted_max.to_sdfg(simplify=True)
    assert _num_loops(sdfg) == 1
    assert LiftReductions().apply_arg_reductions(sdfg, {}) == 1, "shifted gather must lift"
    sdfg.validate()
    assert _num_loops(sdfg) == 0
    assert _num_reduces(sdfg) == 1

    n = 16
    rng = np.random.default_rng(3141)
    a = rng.standard_normal(n)
    out = np.zeros(1)
    sdfg(a=a, result=out, N=n)
    assert np.isclose(out[0], np.max(a)), f"got {out[0]}, expected {np.max(a)}"


def test_shifted_gather_min_value_only_lifts() -> None:
    """``<`` sibling of :func:`test_shifted_gather_max_value_only_lifts` --
    ``Reduce(Min)`` over the same shifted slice."""

    @dace.program
    def shifted_min(a: dace.float64[N], result: dace.float64[1]):
        x = a[0]
        for i in range(0, N - 1):
            if a[i + 1] < x:
                x = a[i + 1]
        result[0] = x

    sdfg = shifted_min.to_sdfg(simplify=True)
    assert LiftReductions().apply_arg_reductions(sdfg, {}) == 1
    sdfg.validate()
    assert _num_loops(sdfg) == 0
    assert _num_reduces(sdfg) == 1

    n = 16
    rng = np.random.default_rng(3161)
    a = rng.standard_normal(n)
    out = np.zeros(1)
    sdfg(a=a, result=out, N=n)
    assert np.isclose(out[0], np.min(a)), f"got {out[0]}, expected {np.min(a)}"


def test_shifted_gather_seed_element_is_the_extreme() -> None:
    """The dropped pre-loop seed ``x = a[0]`` must stay inside the shifted
    slice: with ``a[0]`` the maximum, a slice starting one element too high
    would return the wrong value."""

    @dace.program
    def shifted_seed(a: dace.float64[N], result: dace.float64[1]):
        x = a[0]
        for i in range(0, N - 1):
            if a[i + 1] > x:
                x = a[i + 1]
        result[0] = x

    sdfg = shifted_seed.to_sdfg(simplify=True)
    assert LiftReductions().apply_arg_reductions(sdfg, {}) == 1
    sdfg.validate()
    a = np.array([100.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    out = np.zeros(1)
    sdfg(a=a, result=out, N=6)
    assert np.isclose(out[0], 100.0)


def test_shifted_gather_refuses_mismatched_value_write() -> None:
    """``if a[i] > x: x = a[i + 1]`` compares one element and stores ANOTHER --
    not a reduction. The carrier write is matched by its affine index against
    the compared gather's, so the mismatch is refused."""

    @dace.program
    def mismatched(a: dace.float64[N], result: dace.float64[1]):
        x = a[0]
        for i in range(0, N - 1):
            if a[i] > x:
                x = a[i + 1]
        result[0] = x

    assert LiftReductions().apply_arg_reductions(mismatched.to_sdfg(simplify=True), {}) is None


def test_shifted_gather_with_index_refused() -> None:
    """The index-tracking variant of the shifted gather is NOT lifted: the
    tracked position would have to be recovered in the gather's shifted space,
    which neither the true-branch matcher (it accepts only ``idx := i``) nor the
    ``ArgReduce`` index recovery (it equates position with iteration) does. It
    must stay a loop rather than lift with a wrong index."""
    from dace.libraries.standard.nodes import ArgReduce

    @dace.program
    def shifted_idx(a: dace.float64[N], result: dace.float64[1], idx_result: dace.int64[1]):
        x = a[0]
        idx = 0
        for i in range(0, N - 1):
            if a[i + 1] > x:
                x = a[i + 1]
                idx = i + 1
        result[0] = x
        idx_result[0] = idx

    sdfg = shifted_idx.to_sdfg(simplify=True)
    assert LiftReductions().apply_arg_reductions(sdfg, {}) is None, "shifted gather with index must be refused"
    assert sum(1 for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ArgReduce)) == 0

    n = 12
    rng = np.random.default_rng(3152)
    a = rng.standard_normal(n)
    out = np.zeros(1)
    out_idx = np.zeros(1, dtype=np.int64)
    sdfg(a=a, result=out, idx_result=out_idx, N=n)
    assert np.isclose(out[0], np.max(a))
    assert int(out_idx[0]) == int(np.argmax(a))


# Predicate index, no value carrier (TSVC s331).


def _num_wcr_max_maps(sdfg) -> int:
    """Maps whose exit carries a max-WCR write -- the parallel form the s331 lift emits."""
    count = 0
    for state in sdfg.states():
        for node in state.nodes():
            if not isinstance(node, dace.sdfg.nodes.MapExit):
                continue
            if any(e.data.wcr is not None and "max" in e.data.wcr for e in state.out_edges(node)):
                count += 1
    return count


def _run_s331(sdfg, a, n):
    out = np.zeros(2)
    sdfg(a=a.copy(), b=out, N=n)
    return int(out[0])


def _reference_last_index(a) -> int:
    """The sequential loop's answer: last index with ``a[i] < 0``, else -1."""
    hits = np.nonzero(a < 0.0)[0]
    return int(hits[-1]) if len(hits) else -1


def test_tsvc_s331_predicate_index_lifts_to_wcr_max_map() -> None:
    """``j = -1; for i: if a[i] < 0.0: j = i`` is ``j = max{i : a[i] < 0}`` and lifts
    to a parallel WCR-max map over the masked iteration index."""

    @dace.program
    def s331(a: dace.float64[N], b: dace.float64[2]):
        j = -1
        j = -1
        for i in range(N):
            if a[i] < 0.0:
                j = i
        b[0] = j

    sdfg = s331.to_sdfg(simplify=True)
    assert _num_loops(sdfg) == 1
    assert LiftReductions().apply_arg_reductions(sdfg, {}) == 1
    sdfg.validate()
    assert _num_loops(sdfg) == 0
    assert _num_wcr_max_maps(sdfg) == 1

    # Matches at both ends of the range plus one in the middle: a first-match lowering
    # answers 5 and a min-reduction answers 5, only the max-reduction answers ``n - 2``.
    n = 37
    rng = np.random.default_rng(331)
    a = np.abs(rng.standard_normal(n))
    a[5] = -1.0
    a[19] = -2.0
    a[n - 2] = -1.0
    assert _run_s331(sdfg, a, n) == _reference_last_index(a) == n - 2


def test_predicate_index_empty_predicate_set_yields_the_seed() -> None:
    """No element satisfies the predicate -> the result is the pre-loop seed, and the
    seed is READ from the source, not assumed to be -1."""

    @dace.program
    def s331_seed(a: dace.float64[N], b: dace.float64[2]):
        j = -7
        for i in range(N):
            if a[i] < 0.0:
                j = i
        b[0] = j

    sdfg = s331_seed.to_sdfg(simplify=True)
    assert LiftReductions().apply_arg_reductions(sdfg, {}) == 1
    sdfg.validate()
    assert _num_loops(sdfg) == 0

    n = 24
    a = np.abs(np.random.default_rng(3311).standard_normal(n)) + 1.0
    assert _run_s331(sdfg, a, n) == -7, "empty predicate set must return the seed verbatim"
    # ... and a single match still beats the seed.
    a[11] = -0.5
    assert _run_s331(sdfg, a, n) == 11


def test_predicate_index_offset_loop_and_threshold_scalar() -> None:
    """A non-zero loop start with a runtime threshold read from a scalar container:
    the threshold is wired as a second tasklet input, and the seed check is against
    the loop's own start."""

    @dace.program
    def s331_thr(a: dace.float64[N], thr: dace.float64[1], b: dace.float64[2]):
        j = -3
        for i in range(2, N):
            if a[i] > thr[0]:
                j = i
        b[0] = j

    sdfg = s331_thr.to_sdfg(simplify=True)
    assert LiftReductions().apply_arg_reductions(sdfg, {}) == 1
    sdfg.validate()
    assert _num_loops(sdfg) == 0

    n = 21
    a = np.linspace(-1.0, 1.0, n)
    thr = np.array([0.5])
    out = np.zeros(2)
    sdfg(a=a.copy(), thr=thr.copy(), b=out, N=n)
    hits = np.nonzero(a[2:] > thr[0])[0]
    assert int(out[0]) == (int(hits[-1]) + 2 if len(hits) else -3)

    out = np.zeros(2)
    sdfg(a=a.copy(), thr=np.array([5.0]), b=out, N=n)
    assert int(out[0]) == -3, "no element above the threshold must return the seed"


def test_predicate_index_refuses_seed_above_the_loop_start() -> None:
    """``j = 5`` over ``range(N)``: masking non-matching iterations with the seed would
    let the seed WIN over a real match below it (``max(5, 2) == 5`` where the loop says
    ``2``). The pass must refuse, and the untouched loop must still be correct."""

    @dace.program
    def high_seed_predicate_index_refuses_seed_above_the_loop_start(a: dace.float64[N], b: dace.float64[2]):
        j = 5
        for i in range(N):
            if a[i] < 0.0:
                j = i
        b[0] = j

    sdfg = high_seed_predicate_index_refuses_seed_above_the_loop_start.to_sdfg(simplify=True)
    assert LiftReductions().apply_arg_reductions(sdfg, {}) is None
    assert _num_loops(sdfg) == 1

    n = 16
    a = np.abs(np.random.default_rng(3313).standard_normal(n)) + 1.0
    a[2] = -1.0
    assert _run_s331(sdfg, a, n) == 2, "sequential answer is the last match, not the seed"


def test_predicate_index_refuses_guard_reading_the_carrier() -> None:
    """``if a[i] < 0 and j < 0`` is a find-FIRST search -- the guard stops firing after
    the first hit -- so it is NOT a max over positions and must be refused."""

    @dace.program
    def first_match(a: dace.float64[N], b: dace.float64[2]):
        j = -1
        for i in range(N):
            if a[i] < 0.0 and j < 0:
                j = i
        b[0] = j

    sdfg = first_match.to_sdfg(simplify=True)
    assert LiftReductions().apply_arg_reductions(sdfg, {}) is None
    assert _num_loops(sdfg) == 1

    n = 16
    a = np.abs(np.random.default_rng(3314).standard_normal(n)) + 1.0
    a[4] = -1.0
    a[9] = -1.0
    assert _run_s331(sdfg, a, n) == 4, "find-first keeps the FIRST match"


def test_predicate_index_refuses_extra_true_branch_write() -> None:
    """A second write in the true branch is dropped by the rewrite, so it is refused."""

    @dace.program
    def two_writes(a: dace.float64[N], b: dace.float64[2]):
        j = -1
        k = -1
        for i in range(N):
            if a[i] < 0.0:
                j = i
                k = i
        b[0] = j + k

    sdfg = two_writes.to_sdfg(simplify=True)
    assert LiftReductions().apply_arg_reductions(sdfg, {}) is None
    assert _num_loops(sdfg) == 1


def test_predicate_index_refuses_break() -> None:
    """A break makes the loop a find-FIRST search, which no arg-reduce can express."""

    @dace.program
    def with_break(a: dace.float64[N], b: dace.float64[2]):
        j = -1
        for i in range(N):
            if a[i] < 0.0:
                j = i
                break
        b[0] = j

    sdfg = with_break.to_sdfg(simplify=True)
    assert LiftReductions().apply_arg_reductions(sdfg, {}) is None
    assert _num_loops(sdfg) == 1


def test_predicate_index_refuses_indirect_guard_read() -> None:
    """``a[b[i]]`` in the guard is not expressible as one memlet subset."""

    @dace.program
    def indirect(a: dace.float64[N], idx: dace.int64[N], b: dace.float64[2]):
        j = -1
        for i in range(N):
            if a[idx[i]] < 0.0:
                j = i
        b[0] = j

    sdfg = indirect.to_sdfg(simplify=True)
    assert LiftReductions().apply_arg_reductions(sdfg, {}) is None
    assert _num_loops(sdfg) == 1


def test_predicate_index_refuses_stale_seed_behind_a_prior_loop() -> None:
    """A LOOP sits between the ``j = -1`` seed and the matched loop and can rebind
    ``j`` to a value above the iteration range. The collected pre-loop binding is then
    stale, so the seed check must refuse rather than trust it. The prior loop stores
    ``2 * k + 5``, which no lift takes (``k + 5`` is an index offset the lift now takes)."""

    @dace.program
    def stale_seed(a: dace.float64[N], b: dace.float64[2]):
        j = -1
        for k in range(N):
            if a[k] > 100.0:
                j = 2 * k + 5
        for i in range(N):
            if a[i] < 0.0:
                j = i
        b[0] = j

    sdfg = stale_seed.to_sdfg(simplify=True)
    assert _num_loops(sdfg) == 2
    assert LiftReductions().apply_arg_reductions(sdfg, {}) is None
    assert _num_loops(sdfg) == 2

    n = 12
    a = np.abs(np.random.default_rng(3315).standard_normal(n)) + 1.0
    a[3] = 200.0
    assert _run_s331(sdfg, a, n) == 11, "the live seed comes from the prior loop, not from -1"


def test_predicate_index_does_not_mutate_on_refusal() -> None:
    """A refused match must leave the SDFG byte-identical -- the pass decides before
    it touches anything."""

    @dace.program
    def high_seed_predicate_index_does_not_mutate_on_refusal(a: dace.float64[N], b: dace.float64[2]):
        j = 5
        for i in range(N):
            if a[i] < 0.0:
                j = i
        b[0] = j

    sdfg = high_seed_predicate_index_does_not_mutate_on_refusal.to_sdfg(simplify=True)
    before = sdfg.to_json()
    assert LiftReductions().apply_arg_reductions(sdfg, {}) is None
    assert sdfg.to_json() == before


# FRONTEND-shaped argmax coverage (TSVC s318) and the value+index / index-only
# contrast.
#
# The s318 fixtures above are hand-built and hand ``a[inc*i]`` to the pass --
# i.e. the gather ALREADY closed. The kernel as the frontend actually lowers it
# still carries the secondary induction variable ``k += inc`` as a dataflow
# tasklet (``inc`` is a scalar CONTAINER, so the step is not symbolic), which
# ``InductionVariableSubstitution`` cannot close. These tests pin both ends: the
# closed-form gather lifts, the un-closed frontend shape does not, and the
# un-lifted loop still computes the right answer.

NA = dace.symbol("NA")
NI = dace.symbol("NI")
INC = dace.symbol("INC")


def _abs_argmax_reference(a, inc, n_iter):
    """The sequential kernel's answer: (max |a[inc*i]|, first argmax i) over i in 0:n_iter."""
    vals = np.abs(a[[inc * i for i in range(n_iter)]])
    return float(vals.max()), int(vals.argmax())


def test_tsvc_s318_closed_form_gather_lifts_with_value_and_index() -> None:
    """s318's argmax -- max VALUE and its INDEX over a strided, abs-transformed
    gather -- lifts once the gather is a closed affine form ``a[INC*i]``. Both
    outputs are checked, since an index-only or value-only lowering would still
    match the value."""

    @dace.program
    def s318_closed_tsvc_s318_closed_form_gather_lifts_with_value_and_index(
        a: dace.float64[NA], result: dace.float64[1], idx_result: dace.int64[1]
    ):
        index = 0
        maxv = abs(a[0])
        for i in range(1, NI):
            v = abs(a[INC * i])
            if v > maxv:
                index = i
                maxv = v
        result[0] = maxv
        idx_result[0] = index

    sdfg = s318_closed_tsvc_s318_closed_form_gather_lifts_with_value_and_index.to_sdfg(simplify=True)
    assert _num_loops(sdfg) == 1
    assert LiftReductions().apply_arg_reductions(sdfg, {}) == 1, "closed-form strided abs-argmax with index must lift"
    sdfg.validate()
    assert _num_loops(sdfg) == 0

    inc, n_iter = 3, 9
    rng = np.random.default_rng(318)
    a = rng.standard_normal(inc * n_iter)
    out_v = np.zeros(1)
    out_i = np.zeros(1, dtype=np.int64)
    sdfg(a=a.copy(), result=out_v, idx_result=out_i, NA=a.size, NI=n_iter, INC=inc)
    ref_v, ref_i = _abs_argmax_reference(a, inc, n_iter)
    assert out_v[0] == ref_v, f"value {out_v[0]} != {ref_v}"
    assert int(out_i[0]) == ref_i, f"index {int(out_i[0])} != {ref_i}"


def test_tsvc_s318_frontend_shape_is_refused_pending_iv_closure() -> None:
    """TSVC s318 EXACTLY as written: the stride comes in as a scalar container, and the
    secondary IV update ``k = k + inc`` is promoted to interstate assignments, so the
    body holds no dataflow and :meth:`LiftReductions.guarded_loop_skeleton` accepts it.
    ``k`` is still carried rather than closed into ``a[inc*i]``, and the lift refuses
    that. The argmax analysis itself is NOT the gap -- the closed-form test above lifts
    the same reduction -- so this pins the cause, and the un-lifted loop must still be
    numerically right.
    """

    @dace.program
    def s318(a: dace.float64[NA], result: dace.float64[1], idx_result: dace.int64[1], inc: dace.int32):
        k = 0
        index = 0
        maxv = abs(a[0])
        k = k + inc
        for i in range(1, NI):
            v = abs(a[k])
            if v > maxv:
                index = i
                maxv = v
            k = k + inc
        result[0] = maxv
        idx_result[0] = index

    sdfg = s318.to_sdfg(simplify=True)
    loops = [r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion) and r.loop_variable]
    assert len(loops) == 1
    # The cause, asserted rather than described: the skeleton matches, the IV ``k`` is still carried.
    assert not any(isinstance(b, dace.SDFGState) and len(b.nodes()) > 0 for b in loops[0].nodes())
    assert LiftReductions().guarded_loop_skeleton(loops[0]) is not None
    assert any("k" in e.data.assignments for e in loops[0].edges())
    assert LiftReductions().apply_arg_reductions(sdfg, {}) is None
    assert _num_loops(sdfg) == 1

    inc, n_iter = 2, 11
    rng = np.random.default_rng(3181)
    a = rng.standard_normal(inc * n_iter)
    out_v = np.zeros(1)
    out_i = np.zeros(1, dtype=np.int64)
    sdfg(a=a.copy(), result=out_v, idx_result=out_i, inc=inc, NA=a.size, NI=n_iter)
    ref_v, ref_i = _abs_argmax_reference(a, inc, n_iter)
    assert out_v[0] == ref_v and int(out_i[0]) == ref_i


def test_argmax_no_match_keeps_the_seed_value_and_index() -> None:
    """The guard never fires (the seed element IS the strict maximum), so the lifted
    form must return the seed's value and its index 0 -- the value-carrier analogue
    of the predicate-index empty-set case."""

    @dace.program
    def s318_closed_argmax_no_match_keeps_the_seed_value_and_index(
        a: dace.float64[NA], result: dace.float64[1], idx_result: dace.int64[1]
    ):
        index = 0
        maxv = abs(a[0])
        for i in range(1, NI):
            v = abs(a[INC * i])
            if v > maxv:
                index = i
                maxv = v
        result[0] = maxv
        idx_result[0] = index

    sdfg = s318_closed_argmax_no_match_keeps_the_seed_value_and_index.to_sdfg(simplify=True)
    assert LiftReductions().apply_arg_reductions(sdfg, {}) == 1
    sdfg.validate()

    inc, n_iter = 2, 8
    a = np.linspace(0.1, 0.8, inc * n_iter)
    a[0] = 99.0  # seed dominates -> no iteration updates the carriers
    out_v = np.zeros(1)
    out_i = np.zeros(1, dtype=np.int64)
    sdfg(a=a.copy(), result=out_v, idx_result=out_i, NA=a.size, NI=n_iter, INC=inc)
    assert out_v[0] == 99.0 and int(out_i[0]) == 0


def test_value_and_index_versus_index_only_lift_to_different_reductions():
    """The two shapes this pass carries, on the same data.

    ``if a[i] > maxv: index = i; maxv = a[i]`` tracks a VALUE and its position and
    lowers to an ``ArgReduce``; ``if a[i] < 0: j = i`` has no value carrier at all
    and lowers to a WCR-max map over the masked index. Both must lift, and each
    must agree with its own sequential reference -- the argmax is FIRST-wins under
    the strict guard, the predicate index is LAST-wins by construction.

    Driven through the full pipeline rather than ``apply_pass`` alone: the frontend
    seeds ``maxv`` from ``a[0]``, which leaves it a data SCALAR, and the
    data-carrier path refuses a true-branch ``index = i``. An earlier canonicalize
    stage promotes the carrier to a symbol first -- which is how TSVC s315 reaches
    this pass -- so a bare ``apply_pass`` would be testing a shape the corpus never
    presents.
    """
    from dace.libraries.standard.nodes import ArgReduce
    from dace.transformation.passes.canonicalize.pipeline import canonicalize

    @dace.program
    def value_and_index(a: dace.float64[N], result: dace.float64[1], idx_result: dace.int64[1]):
        index = 0
        maxv = a[0]
        for i in range(1, N):
            if a[i] > maxv:
                index = i
                maxv = a[i]
        result[0] = maxv
        idx_result[0] = index

    @dace.program
    def index_only(a: dace.float64[N], b: dace.float64[2]):
        j = -1
        for i in range(N):
            if a[i] < 0.0:
                j = i
        b[0] = j

    n = 32
    rng = np.random.default_rng(31831)
    a = rng.standard_normal(n)

    sdfg_vi = value_and_index.to_sdfg(simplify=True)
    canonicalize(sdfg_vi, validate=True)
    assert _num_loops(sdfg_vi) == 0
    assert sum(1 for nd, _ in sdfg_vi.all_nodes_recursive() if isinstance(nd, ArgReduce)) == 1
    out_v = np.zeros(1)
    out_i = np.zeros(1, dtype=np.int64)
    sdfg_vi(a=a.copy(), result=out_v, idx_result=out_i, N=n)
    assert out_v[0] == a.max() and int(out_i[0]) == int(a.argmax())

    sdfg_io = index_only.to_sdfg(simplify=True)
    canonicalize(sdfg_io, validate=True)
    assert _num_loops(sdfg_io) == 0
    assert sum(1 for nd, _ in sdfg_io.all_nodes_recursive() if isinstance(nd, ArgReduce)) == 0
    assert _run_s331(sdfg_io, a, n) == _reference_last_index(a)


def test_arg_max_lift_doesnt_lift_break_loop() -> None:
    """The break refusal also holds for a loop whose body is an elementwise store, not a carrier.

    ``_contains_break`` refuses ahead of every payload analysis, so the shape of the body never
    gets a chance to matter: an early exit is a find-FIRST search whose body runs over a prefix
    the pass cannot know."""

    @dace.program
    def s481(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N], d: dace.float64[N]):
        for i in range(N):
            if d[i] < 0.0:
                break
            a[i] = a[i] + b[i] * c[i]

    res = LiftReductions().apply_arg_reductions(s481.to_sdfg(simplify=True), {})
    assert res is None


def test_index_argmax_refuses_a_constant_seed():
    """A constant seed is not ``a[start-1]``, and the index rewrite rebuilds the seed from that position.

    On all-negative data the sequential loop never updates the carriers and returns the seed
    ``(0.0, -1)``; a lift that dropped the seed would return the in-range maximum instead."""
    from dace.libraries.standard.nodes import ArgReduce
    from dace.transformation.passes.canonicalize.pipeline import canonicalize

    @dace.program
    def index_argmax_constant_seed(a: dace.float64[N], out: dace.float64[1], idx: dace.int64[1]):
        x = 0.0
        j = -1
        for i in range(N):
            if a[i] > x:
                x = a[i]
                j = i
        out[0] = x
        idx[0] = j

    sdfg = index_argmax_constant_seed.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    assert sum(1 for nd, _ in sdfg.all_nodes_recursive() if isinstance(nd, ArgReduce)) == 0

    a = -np.arange(1.0, 9.0)
    out = np.zeros(1)
    idx = np.zeros(1, dtype=np.int64)
    sdfg(a=a.copy(), out=out, idx=idx, N=a.size)
    assert out[0] == 0.0 and int(idx[0]) == -1


# Partial (kept-axis) max/min/any reduction nests of any depth: HPCAgent-Bench emits every
# ``x.max(axis=...)`` / ``x.any(axis=...)`` as such a nest (velocity_tendencies' CFL section).

B = dace.symbol("B")
J = dace.symbol("J")
K = dace.symbol("K")


def _reduced_loops(sdfg, names):
    """The loop regions of ``sdfg`` whose loop variable is one of ``names``."""
    return [r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion) and r.loop_variable in names]


def _nan_max_reference(a, out):
    """``nan_propagating_max_3d``'s loop, run in Python on a copy of ``out``."""
    ref = out.copy()
    for k0 in range(a.shape[0]):
        ref[k0] = a[k0, 0, 0]
        for j1 in range(a.shape[1]):
            for j2 in range(a.shape[2]):
                x = a[k0, j1, j2]
                if x != x or x > ref[k0]:
                    ref[k0] = x
    return ref


@dace.program
def nan_propagating_max_3d(a: dace.float64[B, J, K], out: dace.float64[B]):
    for k0 in range(B):
        out[k0] = a[k0, 0, 0]
        for j1 in range(J):
            for j2 in range(K):
                if a[k0, j1, j2] != a[k0, j1, j2] or a[k0, j1, j2] > out[k0]:
                    out[k0] = a[k0, j1, j2]


def _assert_bits_equal(got, want):
    """Bit-for-bit equality, NaN payloads and signed zeros included."""
    assert np.array_equal(got.view(np.uint64), want.view(np.uint64)), (got, want)


def test_partial_nan_propagating_max_3d_lifts() -> None:
    """``a.max(axis=(1, 2))`` as HPCAgent-Bench emits it: the kept axis ``k0`` seeds ``out[k0]`` from the first
    element, then a 2-D nest folds ``out[k0]`` with ``x != x or x > out[k0]``, which propagates a NaN. The nest
    becomes ONE reduction whose combine is that update verbatim, so the result is bit-identical, NaNs, ties and
    signed zeros included."""
    sdfg = nan_propagating_max_3d.to_sdfg(simplify=True)
    assert LiftReductions().apply_arg_reductions(sdfg, {}) == 1
    sdfg.validate()
    assert_cfg_list_matches_reset(sdfg)
    assert not _reduced_loops(sdfg, {"j1", "j2"})
    assert _num_reduces(sdfg) == 1

    rng = np.random.default_rng(1)
    a = rng.standard_normal((5, 4, 7))
    a[1, 2, 3] = np.nan  # a NaN after the maximum: still the result
    a[2, 0, 0] = np.nan  # a NaN seed
    a[3] = 0.0
    a[3, 1, 1] = -0.0  # a tie that must keep the first (positive) zero
    a[4, 0, 0] = -0.0
    a[4, 2, 2] = 0.0  # ... and one that must keep the first (negative) zero
    out = np.zeros(5)
    sdfg(a=a.copy(), out=out, B=5, J=4, K=7)
    _assert_bits_equal(out, _nan_max_reference(a, np.zeros(5)))


def test_partial_nan_propagating_min_4d_lifts() -> None:
    """Two kept axes and two reduced ones, a mirrored NaN-propagating ``out[i, l] > x`` guard: one reduction."""

    @dace.program
    def nan_propagating_min_4d(a: dace.float64[B, J, K, B], out: dace.float64[B, B]):
        for i in range(B):
            for l in range(B):
                out[i, l] = a[i, 0, 0, l]
                for j in range(J):
                    for k in range(K):
                        if a[i, j, k, l] != a[i, j, k, l] or out[i, l] > a[i, j, k, l]:
                            out[i, l] = a[i, j, k, l]

    sdfg = nan_propagating_min_4d.to_sdfg(simplify=True)
    assert LiftReductions().apply_arg_reductions(sdfg, {}) == 1
    sdfg.validate()
    assert not _reduced_loops(sdfg, {"j", "k"})
    rng = np.random.default_rng(2)
    a = rng.standard_normal((3, 4, 5, 3))
    a[1, 3, 4, 2] = np.nan
    out = np.zeros((3, 3))
    sdfg(a=a.copy(), out=out, B=3, J=4, K=5)
    want = np.where(np.isnan(a).any(axis=(1, 2)), np.nan, a.min(axis=(1, 2)))
    _assert_bits_equal(out, want)


def test_partial_strict_max_over_three_reduced_axes_lifts() -> None:
    """A plain ``x > out[k0]`` fold over three reduced axes is a ``max`` reduction: ``max(acc, x)`` keeps the
    accumulator on a tie and on a NaN ``x``, exactly as the strict guard does."""

    @dace.program
    def strict_max_4d(a: dace.float64[B, J, K, J], out: dace.float64[B]):
        for k0 in range(B):
            out[k0] = a[k0, 0, 0, 0]
            for j1 in range(J):
                for j2 in range(K):
                    for j3 in range(J):
                        if a[k0, j1, j2, j3] > out[k0]:
                            out[k0] = a[k0, j1, j2, j3]

    sdfg = strict_max_4d.to_sdfg(simplify=True)
    assert LiftReductions().apply_arg_reductions(sdfg, {}) == 1
    sdfg.validate()
    assert not _reduced_loops(sdfg, {"j1", "j2", "j3"})
    rng = np.random.default_rng(3)
    a = rng.standard_normal((4, 3, 5, 3))
    a[1, 1, 1, 1] = np.nan  # skipped by the strict guard
    out = np.zeros(4)
    sdfg(a=a.copy(), out=out, B=4, J=3, K=5)
    _assert_bits_equal(out, np.nanmax(a.reshape(4, -1), axis=1))


def test_partial_any_3d_lifts() -> None:
    """``a.any(axis=(0, 2))`` as emitted -- ``out[l] = False``, then ``if a[b, l, k]: out[l] = True`` over the
    other two axes -- is a logical-or reduction; velocity_tendencies' ``levelmask`` stayed a sequential 3-D
    nest without it."""

    @dace.program
    def any_3d(a: dace.bool_[B, J, K], out: dace.bool_[J]):
        for l in range(J):
            out[l] = False
            for b in range(B):
                for k in range(K):
                    if a[b, l, k]:
                        out[l] = True

    sdfg = any_3d.to_sdfg(simplify=True)
    assert LiftReductions().apply_arg_reductions(sdfg, {}) == 1
    sdfg.validate()
    assert not _reduced_loops(sdfg, {"b", "k"})
    a = np.random.default_rng(4).random((5, 6, 7)) > 0.98
    a[:, 0, :] = False
    out = np.ones(6, dtype=np.bool_)
    sdfg(a=a.copy(), out=out, B=5, J=6, K=7)
    assert np.array_equal(out, a.any(axis=(0, 2)))


def test_partial_reduction_over_an_empty_range_keeps_the_seed() -> None:
    """A reduced loop that runs zero times leaves ``out[k0]`` as it was, as the nest did -- also when two extents
    are empty, whose product a box would count as a positive volume."""

    @dace.program
    def fold_into(a: dace.float64[B, J, K], out: dace.float64[B], lo: dace.int64, hi: dace.int64):
        for k0 in range(B):
            for j1 in range(lo, hi):
                for j2 in range(lo, hi):
                    if a[k0, j1, j2] != a[k0, j1, j2] or a[k0, j1, j2] > out[k0]:
                        out[k0] = a[k0, j1, j2]

    sdfg = fold_into.to_sdfg(simplify=True)
    assert LiftReductions().apply_arg_reductions(sdfg, {}) == 1
    sdfg.validate()
    a = np.random.default_rng(5).standard_normal((3, 4, 4))
    for lo, hi in ((0, 0), (3, 1), (1, 3)):
        out = np.full(3, -7.0)
        sdfg(a=a.copy(), out=out, lo=lo, hi=hi, B=3, J=4, K=4)
        want = np.maximum(-7.0, a[:, lo:hi, lo:hi].max(axis=(1, 2))) if hi > lo else np.full(3, -7.0)
        _assert_bits_equal(out, want)


def test_partial_refuses_a_nan_resetting_guard() -> None:
    """``not (x <= out[k0])`` replaces a NaN accumulator with the next element, so the result depends on where
    the last NaN sits: no reduction computes it. Refused."""

    @dace.program
    def nan_resetting(a: dace.float64[B, J, K], out: dace.float64[B]):
        for k0 in range(B):
            out[k0] = a[k0, 0, 0]
            for j1 in range(J):
                for j2 in range(K):
                    if not (a[k0, j1, j2] <= out[k0]):
                        out[k0] = a[k0, j1, j2]

    sdfg = nan_resetting.to_sdfg(simplify=True)
    assert LiftReductions().apply_arg_reductions(sdfg, {}) is None
    assert len(_reduced_loops(sdfg, {"j1", "j2"})) == 2


def test_partial_refuses_a_non_strict_guard_on_floats() -> None:
    """``x >= out[k0]`` keeps the LAST of equal values, ``-0.0`` after ``0.0``; ``max`` keeps the first. Refused
    on floating-point data, where the two are distinguishable."""

    @dace.program
    def non_strict(a: dace.float64[B, J, K], out: dace.float64[B]):
        for k0 in range(B):
            out[k0] = a[k0, 0, 0]
            for j1 in range(J):
                for j2 in range(K):
                    if a[k0, j1, j2] >= out[k0]:
                        out[k0] = a[k0, j1, j2]

    sdfg = non_strict.to_sdfg(simplify=True)
    assert LiftReductions().apply_arg_reductions(sdfg, {}) is None


def test_partial_refuses_a_carrier_of_another_type() -> None:
    """A ``float32`` accumulator over ``float64`` data compares before the store rounds; a reduction would round
    every element first. Refused rather than argued equal."""

    @dace.program
    def mixed(a: dace.float64[B, J, K], out: dace.float32[B]):
        for k0 in range(B):
            for j1 in range(J):
                for j2 in range(K):
                    if a[k0, j1, j2] > out[k0]:
                        out[k0] = a[k0, j1, j2]

    sdfg = mixed.to_sdfg(simplify=True)
    assert LiftReductions().apply_arg_reductions(sdfg, {}) is None


def test_partial_refuses_a_diagonal_gather() -> None:
    """``a[k0, j, j]`` visits a diagonal, not a box of ``a``. Refused."""

    @dace.program
    def diagonal(a: dace.float64[B, J, J], out: dace.float64[B]):
        for k0 in range(B):
            out[k0] = a[k0, 0, 0]
            for j1 in range(J):
                for j2 in range(J):
                    if a[k0, j1, j1] > out[k0]:
                        out[k0] = a[k0, j1, j1]

    sdfg = diagonal.to_sdfg(simplify=True)
    assert LiftReductions().apply_arg_reductions(sdfg, {}) is None


def test_partial_lifts_only_the_loops_the_carrier_does_not_move_with() -> None:
    """``out[j1]`` moves with ``j1``, so only ``j2`` folds into one element: the ``k0`` and ``j1`` loops stay, and
    the ``j2`` loop becomes the reduction of a row of ``a`` into ``out[j1]``."""

    @dace.program
    def moving_carrier(a: dace.float64[B, J, K], out: dace.float64[J]):
        for k0 in range(B):
            for j1 in range(J):
                for j2 in range(K):
                    if a[k0, j1, j2] > out[j1]:
                        out[j1] = a[k0, j1, j2]

    sdfg = moving_carrier.to_sdfg(simplify=True)
    assert LiftReductions().apply_arg_reductions(sdfg, {}) == 1
    sdfg.validate()
    assert len(_reduced_loops(sdfg, {"k0", "j1"})) == 2 and not _reduced_loops(sdfg, {"j2"})
    rng = np.random.default_rng(7)
    a = rng.standard_normal((3, 4, 5))
    out = rng.standard_normal(4)
    want = np.maximum(out, a.max(axis=(0, 2)))
    sdfg(a=a.copy(), out=out, B=3, J=4, K=5)
    _assert_bits_equal(out, want)


def test_partial_nan_propagating_max_canonicalizes_to_parallel_code():
    """Through the whole pipeline: the lifted nest compiles to a parallel loop over the kept axis whose combine
    is never vectorized with ``omp simd`` (a custom combine read-modify-writes one accumulator), and the result
    stays bit-identical."""
    from dace.transformation.passes.canonicalize.pipeline import canonicalize
    from dace.transformation.passes.finalize.finalize import finalize_for_target

    sdfg = nan_propagating_max_3d.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    finalize_for_target(sdfg, "cpu")
    assert not [r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion) and r.loop_variable]
    code = sdfg.generate_code()[0].clean_code
    assert "#pragma omp parallel for" in code
    assert "#pragma omp simd" not in code
    rng = np.random.default_rng(6)
    a = rng.standard_normal((9, 5, 33))
    a[4, 2, 7] = np.nan
    out = np.zeros(9)
    sdfg(a=a.copy(), out=out, B=9, J=5, K=33)
    _assert_bits_equal(out, _nan_max_reference(a, np.zeros(9)))


def test_value_fold_keeps_a_seed_that_is_no_element_of_the_array() -> None:
    """``x = 0.25; if x < a[i]: x = a[i]`` folds into the seed, whichever side of the guard the carrier sits on."""

    @dace.program
    def seeded_max(a: dace.float64[N], out: dace.float64[1]):
        x = 0.25
        for i in range(1, N):
            if x < a[i]:
                x = a[i]
        out[0] = x

    sdfg = seeded_max.to_sdfg(simplify=True)
    assert LiftReductions().apply_arg_reductions(sdfg, {}) == 1
    assert _num_loops(sdfg) == 0
    for a, expected in (([9.0, 0.5, 0.75], 0.75), ([9.0, -1.0, -2.0], 0.25)):
        out = np.zeros(1)
        sdfg(a=np.array(a), out=out, N=3)
        assert out[0] == expected


def test_scaled_update_is_no_fold_of_the_array() -> None:
    """``if a[i] > x: x = 2.0 * a[i]`` updates with another value than it compares, so it stays a loop."""

    @dace.program
    def scaled_symbol(a: dace.float64[N], out: dace.float64[1]):
        x = 0.25
        for i in range(N):
            if a[i] > x:
                x = 2.0 * a[i]
        out[0] = x

    @dace.program
    def scaled_data(a: dace.float64[N], out: dace.float64[1]):
        for i in range(N):
            if a[i] > out[0]:
                out[0] = 2.0 * a[i]

    for program in (scaled_symbol, scaled_data):
        sdfg = program.to_sdfg(simplify=True)
        assert not LiftReductions().apply_arg_reductions(sdfg, {})
        out = np.array([0.25])
        sdfg(a=np.array([5.0, 7.0, 3.0]), out=out, N=3)
        assert out[0] == 10.0


def guarded_scan_sdfg(name: str) -> tuple[dace.SDFG, LoopRegion, ConditionalBlock, ControlFlowRegion]:
    """``x = a[0]; c = 0; for i in 1..11: if a[i] > x: x = a[i]``, then ``O = (x, c)``."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("a", [12], dace.float64)
    sdfg.add_array("O", [2], dace.float64)
    sdfg.add_scalar("x", dace.float64, transient=True)
    sdfg.add_symbol("c", dace.int64)
    seed = sdfg.add_state("seed", is_start_block=True)
    seed.add_nedge(seed.add_read("a"), seed.add_write("x"), dace.Memlet("a[0] -> [0]"))
    loop = LoopRegion("scan", "i < 12", "i", "i = 1", "i = i + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(seed, loop, dace.InterstateEdge(assignments={"c": "0"}))
    entry = loop.add_state("entry", is_start_block=True)
    block = ConditionalBlock("pick", sdfg=sdfg, parent=loop)
    loop.add_node(block)
    loop.add_edge(entry, block, dace.InterstateEdge())
    taken = ControlFlowRegion("taken", sdfg=sdfg, parent=block)
    block.add_branch(CodeBlock("a[i] > x"), taken)
    write = taken.add_state("write", is_start_block=True)
    copy_tasklet = write.add_tasklet("carry", {"q"}, {"o"}, "o = q")
    write.add_edge(write.add_read("a"), None, copy_tasklet, "q", dace.Memlet("a[i]"))
    write.add_edge(copy_tasklet, "o", write.add_write("x"), None, dace.Memlet("x[0]"))
    after = sdfg.add_state_after(loop, "after")
    out = after.add_write("O")
    for k, code in enumerate(("o = q", "o = c")):
        store = after.add_tasklet(f"store{k}", {"q": None} if k == 0 else {}, {"o": None}, code)
        if k == 0:
            after.add_edge(after.add_read("x"), None, store, "q", dace.Memlet("x[0]"))
        after.add_edge(store, "o", out, None, dace.Memlet(f"O[{k}]"))
    sdfg.reset_cfg_list()
    return sdfg, loop, block, taken


# Reproducer: LiftReductions: a loop edge binding what the guard does not read keeps the loop (7c50a08732)
def test_a_guarded_scan_lifts() -> None:
    assert LiftReductions().apply_arg_reductions(guarded_scan_sdfg("guarded_scan")[0], {})


# Reproducer: LiftReductions: a loop edge binding what the guard does not read keeps the loop (7c50a08732)
def test_a_loop_edge_binding_what_the_guard_ignores_keeps_the_loop() -> None:
    sdfg, loop, block, _ = guarded_scan_sdfg("guarded_scan_counter")
    loop.edges_between(loop.start_block, block)[0].data.assignments["c"] = "c + 2"
    assert not LiftReductions().apply_arg_reductions(sdfg, {})


def test_an_else_assignment_keeps_the_loop() -> None:
    sdfg, _, block, _ = guarded_scan_sdfg("guarded_scan_else")
    other = ControlFlowRegion("other", sdfg=sdfg, parent=block)
    block.add_branch(None, other)
    first = other.add_state("first", is_start_block=True)
    other.add_edge(first, other.add_state("second"), dace.InterstateEdge(assignments={"c": "c + 1"}))
    sdfg.reset_cfg_list()
    assert not LiftReductions().apply_arg_reductions(sdfg, {})


def test_a_block_beside_the_carrier_write_keeps_the_loop() -> None:
    sdfg, _, _, taken = guarded_scan_sdfg("guarded_scan_beside")
    extra = ConditionalBlock("extra", sdfg=sdfg, parent=taken)
    taken.add_node(extra)
    taken.add_edge(taken.start_block, extra, dace.InterstateEdge())
    inner = ControlFlowRegion("inner", sdfg=sdfg, parent=extra)
    extra.add_branch(CodeBlock("i > 0"), inner)
    store = inner.add_state("store", is_start_block=True)
    seven = store.add_tasklet("seven", {}, {"o"}, "o = 7.0")
    store.add_edge(seven, "o", store.add_write("O"), None, dace.Memlet("O[1]"))
    sdfg.reset_cfg_list()
    assert not LiftReductions().apply_arg_reductions(sdfg, {})


@dace.program
def seed_then_conditional_overwrite(a: dace.float64[N], c: dace.float64[N], out: dace.float64[1]):
    x = a[0]
    for k in range(N):
        if c[k] > 0.5:
            x = 10.0
    for i in range(1, N):
        if a[i] > x:
            x = a[i]
    out[0] = x


@dace.program
def seed_then_array_overwrite(a: dace.float64[N], out: dace.float64[1]):
    x = a[0]
    a[0] = 50.0
    for i in range(1, N):
        if a[i] > x:
            x = a[i]
    out[0] = x


def test_a_seed_overwritten_before_the_loop_stays_the_real_seed():
    a, c = np.array([0.5, 0.7, 0.2, 0.1]), np.array([0.1, 0.9, 0.1, 0.1])
    sdfg = seed_then_conditional_overwrite.to_sdfg(simplify=False)
    canonicalize(sdfg, validate=True)
    out = np.zeros(1)
    sdfg(a=a.copy(), c=c, out=out, N=4)
    assert out[0] == 10.0
    sdfg = seed_then_array_overwrite.to_sdfg(simplify=False)
    canonicalize(sdfg, validate=True)
    sdfg(a=a.copy(), out=out, N=4)
    assert out[0] == 0.7


@dace.program
def nest_seeded_above_the_data(m: dace.float64[N, N], out: dace.float64[3]):
    v = 100.0
    xi = -1
    yi = -1
    for i in range(N):
        for j in range(N):
            if m[i, j] > v:
                v = m[i, j]
                xi = i
                yi = j
    out[0] = v
    out[1] = xi
    out[2] = yi


def test_a_nest_with_a_literal_seed_keeps_its_seed():
    sdfg = nest_seeded_above_the_data.to_sdfg(simplify=False)
    canonicalize(sdfg, validate=True)
    m, out = np.arange(16.0).reshape(4, 4).copy(), np.zeros(3)
    sdfg(m=m, out=out, N=4)
    assert out.tolist() == [100.0, -1.0, -1.0]


def test_all_scalar_carriers_lift_to_one_argreduce():
    """Scalar value and index carriers reach the same ArgReduce as the symbol form."""
    from dace.libraries.standard.nodes import ArgReduce

    @dace.program
    def all_scalar_argmax(a: dace.float64[N], out: dace.float64[1], idx: dace.int64[1]):
        maxv = a[0]
        index = 0
        for i in range(1, N):
            if a[i] > maxv:
                maxv = a[i]
                index = i
        out[0] = maxv
        idx[0] = index

    sdfg = all_scalar_argmax.to_sdfg(simplify=True)
    canonicalize(sdfg, stages=["ingest", "normalize_statements"])
    assert "maxv" in sdfg.arrays and "index" in sdfg.arrays
    assert "maxv" not in sdfg.symbols and "index" not in sdfg.symbols
    assert LiftReductions().apply_arg_reductions(sdfg, {}) == 1
    sdfg.validate()
    assert _num_loops(sdfg) == 0
    assert sum(1 for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ArgReduce)) == 1
    a = np.random.default_rng(315).standard_normal(37)
    out, idx = np.zeros(1), np.zeros(1, dtype=np.int64)
    sdfg(a=a, out=out, idx=idx, N=a.size)
    assert out[0] == a.max() and int(idx[0]) == int(np.argmax(a))


def test_a_live_prep_scalar_keeps_the_loop():
    """A scalar written before the guard and read after the loop is not a guard temp."""

    @dace.program
    def live_prep_scalar(a: dace.float64[N], out: dace.float64[1], idx: dace.int64[1], tmp_out: dace.float64[1]):
        maxv = a[0]
        index = 0
        tmp = 0.0
        for i in range(1, N):
            tmp = maxv + a[i]
            if a[i] > maxv:
                maxv = a[i]
                index = i
        out[0] = maxv
        idx[0] = index
        tmp_out[0] = tmp

    sdfg = live_prep_scalar.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    assert _num_loops(sdfg) == 1
    a = np.array([1.0, 5.0, 2.0, 7.0, 3.0])
    out, idx, tmp = np.zeros(1), np.zeros(1, dtype=np.int64), np.zeros(1)
    sdfg(a=a, out=out, idx=idx, tmp_out=tmp, N=a.size)
    assert out[0] == 7.0 and idx[0] == 3 and tmp[0] == 10.0


@dace.program
def first_negative(d: dace.float64[N], pos: dace.int64[1]):
    p = -1
    for i in range(N):
        if d[i] < 0.0 and p < 0:
            p = i
    pos[0] = p


# Reproducer: the guard's read of the carrier was wired as a value from before the loop, which made it the last index
def test_a_guard_that_reads_the_index_carrier_keeps_the_first_index():
    sdfg = first_negative.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    for hits, expected in ([2, 5], 2), ([], -1), ([0], 0):
        d, pos = np.ones(8), np.zeros(1, dtype=np.int64)
        d[hits] = -1.0
        sdfg(d=d, pos=pos, N=d.size)
        assert pos[0] == expected, (hits, pos[0])


# Reproducer: ArgMaxLift dropped a pre-guard state writing a caller-visible length-1 array (97ab6cdd1b)
def test_a_pre_guard_write_to_an_argument_keeps_the_loop():
    @dace.program
    def argmax_with_last(a: dace.float64[N], out: dace.float64[1], idx: dace.int64[1], last: dace.float64[1]):
        maxv = a[0]
        index = 0
        for i in range(1, N):
            last[0] = a[i]
            if a[i] > maxv:
                maxv = a[i]
                index = i
        out[0] = maxv
        idx[0] = index

    for simplify in (True, False):
        sdfg = argmax_with_last.to_sdfg(simplify=simplify)
        sdfg.name += f"_{simplify}"
        canonicalize(sdfg, target="cpu", validate=True)
        a = np.array([1.0, 5.0, 2.0, 7.0, 3.0])
        out, idx, last = np.zeros(1), np.zeros(1, dtype=np.int64), np.full(1, -9.0)
        sdfg(a=a, out=out, idx=idx, last=last, N=a.size)
        assert out[0] == a.max() and idx[0] == np.argmax(a) and last[0] == a[-1]


# Reproducer: ArgMaxLift seeded from a pre-loop scalar whose source array is overwritten before the loop (d4721af59c)
def test_a_seed_read_from_an_array_overwritten_before_the_loop_is_refused():
    @dace.program
    def seed_overwritten(a: dace.float64[N], out: dace.float64[1], idx: dace.int64[1]):
        maxv = a[0]
        index = 0
        for i in range(1, N):
            if a[i] > maxv:
                maxv = a[i]
                index = i
        out[0] = maxv
        idx[0] = index

    sdfg = seed_overwritten.to_sdfg(simplify=True)
    canonicalize(sdfg, stages=["ingest", "normalize_statements"])
    loop = next(b for b in sdfg.nodes() if isinstance(b, LoopRegion))
    into = sdfg.in_edges(loop)[0]
    clobber = sdfg.add_state("clobber")
    sdfg.remove_edge(into)
    sdfg.add_edge(into.src, clobber, dace.InterstateEdge(assignments=into.data.assignments))
    sdfg.add_edge(clobber, loop, dace.InterstateEdge())
    store = clobber.add_tasklet("clobber", {}, {"o"}, "o = 100.0")
    clobber.add_edge(store, "o", clobber.add_write("a"), None, dace.Memlet("a[0]"))
    sdfg.validate()
    LiftReductions().apply_arg_reductions(sdfg, {})
    # The seed reads a[0] before the clobber stores 100 there.
    a = np.array([1.0, 5.0, 2.0, 7.0, 3.0])
    want_value, want_index = a.max(), np.argmax(a)
    out, idx = np.zeros(1), np.zeros(1, dtype=np.int64)
    sdfg(a=a, out=out, idx=idx, N=a.size)
    assert out[0] == want_value and idx[0] == want_index


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
