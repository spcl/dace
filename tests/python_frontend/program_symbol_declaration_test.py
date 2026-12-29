# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A program declares its symbols from its globals, not from same-named objects inside annotations."""

import pytest

import dace
from dace.symbolic import Predicate, predicate_relation

# Another module's ``N`` in a cached ``2 * N``
2 * dace.symbol("N")

N = dace.symbol("N", dtype=dace.int64, positive=True)


@dace.program
def doubled(a: dace.float64[2 * N]):
    a[:] = 1.0


# Reproducer: Registry on extended: fix the #2475 CI failures (04dbb5035f)
def test_an_annotation_does_not_replace_the_declared_global():
    sdfg = doubled.to_sdfg()
    assert predicate_relation(Predicate.POSITIVE, N) in sdfg.facts().relations, sdfg.facts().relations


@dace.program
def read_in_a_map(a: dace.float64[20]):
    for i in dace.map[0:N]:
        a[i] = N


@dace.program
def read_in_a_condition(a: dace.float64[20]):
    if N > 1:
        a[0] = 1


@dace.program
def read_in_a_tasklet(a: dace.float64[20]):
    with dace.tasklet:
        out >> a[0]
        out = N


# Reproducer (never remove): the first read of a symbol declared it without its predicates (newast.py) (#2673)
@pytest.mark.parametrize("program", [read_in_a_map, read_in_a_condition, read_in_a_tasklet])
def test_a_read_symbol_keeps_its_predicates(program):
    sdfg = program.to_sdfg(simplify=False)
    assert sdfg.symbol_repo.predicates["N"] == {Predicate.POSITIVE}


if __name__ == "__main__":
    test_an_annotation_does_not_replace_the_declared_global()
    test_a_read_symbol_keeps_its_predicates(read_in_a_map)
    test_a_read_symbol_keeps_its_predicates(read_in_a_condition)
    test_a_read_symbol_keeps_its_predicates(read_in_a_tasklet)
