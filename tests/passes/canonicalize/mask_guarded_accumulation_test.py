# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""MaskGuardedAccumulation drops a guard only where the guarded body is an accumulation whose term vanishes with the
coefficient. A guarded store of another value keeps its guard."""

import numpy as np

import dace
from dace.libraries.standard.nodes.arg_reduce import ArgReduce
from dace.transformation.passes.canonicalize.pipeline import canonicalize

N = dace.symbol("N")


@dace.program
def guarded_argmax(a: dace.float64[N], out: dace.float64[2]):
    maxv = a[0]
    index = 0
    for i in range(N):
        if a[i] > maxv:
            maxv = a[i]
            index = i
    out[0] = maxv
    out[1] = float(index)


@dace.program
def guarded_copy(a: dace.float64[N], b: dace.float64[N], x: dace.float64[4]):
    for i in range(N):
        if a[i] > 0.5:
            x[1] = a[i]
        b[i] = x[1] * 3.0


def canonical(program) -> dace.SDFG:
    sdfg = program.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    return sdfg


# Reproducer: MaskGuardedAccumulation dropped an argmax guard whose body sets maxv and index on interstate edges, so the ArgReduce lift saw no guard (tsvc s13110/s3110, CI 5b74516f70)
def test_a_body_that_assigns_symbols_keeps_its_guard():
    sdfg = canonical(guarded_argmax)
    assert any(isinstance(n, ArgReduce) for n, owner in sdfg.all_nodes_recursive()), "the argmax must lift"
    a = np.random.default_rng(0).random(50)
    out = np.zeros(2)
    sdfg(a=a, out=out, N=50)
    assert out[0] == a.max() and out[1] == float(a.argmax())


# Reproducer: MaskGuardedAccumulation read a copy x_slice[0] -> x[1] as rewriting x[1], so the guarded copy wrote zeros where the guard skipped (test_race_free_forms carried varying guard, CI 5b74516f70)
def test_a_guarded_copy_of_the_coefficient_keeps_its_guard():
    sdfg = canonical(guarded_copy)
    a = np.random.default_rng(1).random(64)
    b, x = np.zeros(64), np.arange(4.0)
    want_b, want_x = np.zeros(64), np.arange(4.0)
    for i in range(64):
        if a[i] > 0.5:
            want_x[1] = a[i]
        want_b[i] = want_x[1] * 3.0
    sdfg(a=a, b=b, x=x, N=64)
    assert np.allclose(b, want_b) and np.allclose(x, want_x)


if __name__ == "__main__":
    test_a_body_that_assigns_symbols_keeps_its_guard()
    test_a_guarded_copy_of_the_coefficient_keeps_its_guard()
