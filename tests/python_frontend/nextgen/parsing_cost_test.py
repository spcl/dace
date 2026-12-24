# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Tests that the frontend does not repeat analyses. The tests count analyses, as the time depends on the machine.
"""

from collections import Counter

import numpy as np
import pytest

import dace
from dace.frontend.python.nextgen.semantics import accesses, context


def _counted(monkeypatch: pytest.MonkeyPatch, module, name: str) -> Counter:
    """Counts the calls of a function in a module."""
    function = getattr(module, name)
    calls = Counter()

    def counted(*args, **kwargs):
        calls[name] += 1
        return function(*args, **kwargs)

    monkeypatch.setattr(module, name, counted)
    return calls


def test_signs_of_indices_are_analyzed_once():
    @dace.program
    def one_statement(a: dace.float64[20, 20], k: dace.int64):
        for i in range(1, 20):
            for j in range(i, 20):
                if k > 2 and k < i:
                    a[i, j] = a[i - 1, j] + a[i, j]

    @dace.program
    def four_statements(a: dace.float64[20, 20], k: dace.int64):
        for i in range(1, 20):
            for j in range(i, 20):
                if k > 2 and k < i:
                    a[i, j] = a[i - 1, j] + a[i, j]
                    a[i, j] = a[i - 1, j] * a[i, j]
                    a[i, j] = a[i - 1, j] - a[i, j]
                    a[i, j] = a[i - 1, j] / a[i, j]

    analyses = []
    for program in (one_statement, four_statements):
        context.index_sign.cache_clear()
        program.to_schedule_tree()
        analyses.append(context.index_sign.cache_info().misses)
    assert 0 < analyses[1] == analyses[0]


def test_accesses_are_parsed_once_per_statement(monkeypatch):
    @dace.program
    def program(a: dace.float64[20], b: dace.float64[20]):
        for i in range(1, 19):
            a[i] = b[i - 1] + b[i + 1]

    calls = _counted(monkeypatch, accesses, "ParseMemlet")
    program.to_schedule_tree()
    assert 0 < calls["ParseMemlet"] <= 8


def test_changed_names_are_analyzed_again():
    """The same expression has another meaning after the names in it change."""

    @dace.program
    def program(a: dace.float64[20], b: dace.float64[20]):
        k = 2
        a[0] = b[k] + b[k]
        k = 5
        a[1] = b[k] + b[k]
        c = a
        a[2] = c[k] + c[1]
        c = b
        a[3] = c[k] + c[1]
        for k in range(3):
            a[4 + k] = c[k] + c[k]
        a[8] = c[k]

    expected, result = (np.arange(20.0), np.arange(20.0) + 100), (np.arange(20.0), np.arange(20.0) + 100)
    program.f(*expected)
    program(*result)
    assert np.array_equal(expected[0], result[0])


def test_reversed_slice_reads_the_size():
    """The index does not contain the size, but the forward slice that replaces it does."""
    N = dace.symbol("N")

    @dace.program
    def program(a: dace.float64[N], b: dace.float64[N], k: dace.int64):
        b[:] = 0
        b[k:0:-2] = a[k:0:-2]

    a, expected, result = np.arange(9.0), np.zeros(9), np.zeros(9)
    program.f(a, expected, 6)
    program(a, result, 6)
    assert np.array_equal(expected, result)


def test_labels_do_not_depend_on_the_run():
    @dace.program
    def callee(a):
        for i in range(10):
            if a[i] > 5:
                continue
            a[i] += 1

    @dace.program
    def program(a: dace.float64[10]):
        callee(a)
        with dace.named("part"):
            callee(a)
        while a[0] < 3:
            a[0] += 1
            if a[1] > 2:
                break

    def labels():
        sdfg = program.to_schedule_tree().as_sdfg(simplify=False)
        return [block.label for block in sdfg.all_control_flow_blocks()]

    kept = labels()
    assert labels() == kept


if __name__ == "__main__":
    test_signs_of_indices_are_analyzed_once()
    test_changed_names_are_analyzed_again()
    test_reversed_slice_reads_the_size()
    test_labels_do_not_depend_on_the_run()
    with pytest.MonkeyPatch.context() as monkeypatch:
        test_accesses_are_parsed_once_per_statement(monkeypatch)
