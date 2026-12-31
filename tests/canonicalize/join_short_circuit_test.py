# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``if a and b`` is one condition again where every read of ``b`` is proven in bounds."""

import numpy as np

import dace
from dace.sdfg.state import ConditionalBlock
from dace.transformation.passes.canonicalize.guards import merge_equal_or_opposite_guards
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.cpu_specialization.interchange_column_folds import InterchangeColumnFolds

N = dace.symbol("N", positive=True)


@dace.program
def largest(a: dace.float64[N], out: dace.float64[1]):
    size = a.shape[0]  # not resolved while the frontend parses the loop: it guards the second operand
    best = a[0]
    for i in range(1, size):
        if best == best and (a[i] != a[i] or a[i] > best):
            best = a[i]
    out[0] = best


@dace.program
def rises(a: dace.float64[N], count: dace.int64[1]):
    for i in range(N):
        if i < N - 1 and a[i + 1] > a[i]:
            count[0] += 1


@dace.program
def column_argmax(scores: dace.float64[N, N], out: dace.int64[N]):
    rows = scores.shape[0]
    for k in range(N):
        best = scores[0, k]
        out[k] = 0
        for r in range(1, rows):
            if best == best and (scores[r, k] != scores[r, k] or scores[r, k] > best):
                best = scores[r, k]
                out[k] = r


def merged(program: dace.frontend.python.parser.DaceProgram) -> tuple[dace.SDFG, int]:
    """The simplified ``program`` after the guard merge, and how many guards it has left."""
    sdfg = program.to_sdfg(simplify=True)
    sdfg.name = f"{sdfg.name}_merged"
    merge_equal_or_opposite_guards(sdfg)
    sdfg.validate()
    return sdfg, sum(isinstance(block, ConditionalBlock) for block in sdfg.all_control_flow_blocks())


def test_a_second_operand_in_bounds_joins_the_first():
    """The NaN test and the comparison of an argmax are one guard, and the first NaN still wins."""
    sdfg, guards = merged(largest)
    assert guards == 1
    for values in ([1.0, 3.0, 2.0], [1.0, np.nan, 5.0], [np.nan, 1.0, 2.0]):
        out = np.zeros(1)
        sdfg(a=np.array(values), out=out, N=3)
        np.testing.assert_array_equal(out[0], np.max(values))


def test_an_operand_that_may_read_out_of_bounds_keeps_its_guard():
    """``a[i + 1]`` is read only where ``i < N - 1`` holds."""
    sdfg, guards = merged(rises)
    assert guards == 2
    count = np.zeros(1, np.int64)
    sdfg(a=np.array([1.0, 2.0, 1.0, 4.0]), count=count, N=4)
    assert count[0] == 2


def test_a_column_argmax_of_a_named_extent_moves_its_rows_outside():
    """viterbi's argmax: the fold over the rows is recognized, so the threads share the contiguous columns."""
    sdfg = column_argmax.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    assert InterchangeColumnFolds().apply_pass(sdfg, {}) == 1
    scores, out = np.random.default_rng(3).integers(0, 5, (40, 40)).astype(np.float64), np.full(40, -1, np.int64)
    sdfg(scores=scores, out=out, N=40)
    np.testing.assert_array_equal(out, np.argmax(scores, axis=0))


if __name__ == "__main__":
    test_a_second_operand_in_bounds_joins_the_first()
    test_an_operand_that_may_read_out_of_bounds_keeps_its_guard()
    test_a_column_argmax_of_a_named_extent_moves_its_rows_outside()
