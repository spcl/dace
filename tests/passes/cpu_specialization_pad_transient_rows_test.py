# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests for the CPU specialization PadTransientRows (a cache line of padding per row of a per-iteration table)."""

import numpy as np

import dace
from dace.transformation.passes.cpu_specialization.pad_transient_rows import PadTransientRows

N = dace.symbol("N")


@dace.program
def tap_table(x: dace.float64[N], out: dace.float64[N]):
    s = dace.define_local([3, N], dace.float64)
    for i in dace.map[0:N]:
        s[0, i] = x[i]
        s[1, i] = x[i] * 2.0
        s[2, i] = x[i] * 3.0
    for i in dace.map[0:N]:
        out[i] = s[0, i] + s[1, i] * s[2, i]


@dace.program
def short_tap_table(x: dace.float64[100], out: dace.float64[100]):
    s = dace.define_local([3, 100], dace.float64)
    for i in dace.map[0:100]:
        s[0, i] = x[i]
        s[1, i] = x[i] * 2.0
        s[2, i] = x[i] * 3.0
    for i in dace.map[0:100]:
        out[i] = s[0, i] + s[1, i] * s[2, i]


@dace.program
def elementwise_table(x: dace.float64[3, N], out: dace.float64[3, N]):
    t = dace.define_local([3, N], dace.float64)
    for k, i in dace.map[0:3, 0:N]:
        t[k, i] = x[k, i] * 2.0
    for k, i in dace.map[0:3, 0:N]:
        out[k, i] = t[k, i] + 1.0


def transient(sdfg: dace.SDFG) -> str:
    names = [n for n, d in sdfg.arrays.items() if d.transient and len(d.shape) == 2]
    assert len(names) == 1, names
    return names[0]


# Reproducer: warpx_field_gather's (taps, n) shape-factor tables kept rows n apart, so at a power-of-two n every row a
# particle reads hit one L1 set (IPC 0.16, 6x the time of n = 2^22 + 29) (warpx_field_gather, job 926904)
def test_pads_rows_one_iteration_reads_together():
    sdfg = tap_table.to_sdfg(simplify=True)
    name = transient(sdfg)
    assert PadTransientRows().apply_pass(sdfg, {}) == 1
    desc = sdfg.arrays[name]
    assert tuple(str(s) for s in desc.strides) == ("N + 8", "1")
    assert str(desc.total_size) == "3*N + 24"
    x = np.random.default_rng(0).random(512)
    out = np.zeros(512)
    sdfg(x=x, out=out, N=512)
    np.testing.assert_allclose(out, x + 6.0 * x * x)


def test_elementwise_table_keeps_layout():
    sdfg = elementwise_table.to_sdfg(simplify=True)
    name = transient(sdfg)
    assert PadTransientRows().apply_pass(sdfg, {}) is None
    assert tuple(str(s) for s in sdfg.arrays[name].strides) == ("N", "1")


def test_rows_off_the_set_period_keep_layout():
    sdfg = short_tap_table.to_sdfg(simplify=True)
    name = transient(sdfg)
    assert PadTransientRows().apply_pass(sdfg, {}) is None
    assert tuple(str(s) for s in sdfg.arrays[name].strides) == ("100", "1")


if __name__ == "__main__":
    test_pads_rows_one_iteration_reads_together()
    test_rows_off_the_set_period_keep_layout()
    test_elementwise_table_keeps_layout()
