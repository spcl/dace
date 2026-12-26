# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A program declares its symbols from its globals, not from same-named objects inside annotations."""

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


if __name__ == "__main__":
    test_an_annotation_does_not_replace_the_declared_global()
