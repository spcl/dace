# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The warning about uninitialized transients: silent where one iteration stores each element before it reads it, and
only there."""

import warnings

import numpy as np
import pytest

import dace
from dace.transformation.passes.canonicalize.pipeline import canonicalize

N = dace.symbol("N")
K, M, S = (dace.symbol(name, dtype=dace.int64, positive=True) for name in "KMS")


@dace.program
def stored_before_read(p0: dace.float64[N], q: dace.float64[N, N]):
    p = np.empty((N, N), dtype=np.float64)
    for i in dace.map[0:N]:
        p[i, 0] = p0[i]
        for j in range(1, N):
            p[i, j] = 0.5 * p[i, j - 1] + 1.0
    for i in dace.map[0:N]:
        for j in range(1, N):
            q[i, j] = q[i, j - 1] + p[i, j - 1]


@dace.program
def first_element_missing(q: dace.float64[N, N]):
    p = np.empty((N, N), dtype=np.float64)
    for i in dace.map[0:N]:
        for j in range(1, N):
            p[i, j] = 0.5 * p[i, j - 1] + 1.0
    for i in dace.map[0:N]:
        for j in range(1, N):
            q[i, j] = q[i, j - 1] + p[i, j]


@dace.program
def second_element_missing(p0: dace.float64[N], q: dace.float64[N, N]):
    p = np.empty((N, N), dtype=np.float64)
    for i in dace.map[0:N]:
        p[i, 0] = p0[i]
        for j in range(2, N):
            p[i, j] = 0.5 * p[i, j - 1] + 1.0
    for i in dace.map[0:N]:
        for j in range(2, N):
            q[i, j] = q[i, j - 1] + p[i, j]


@dace.program
def filled_behind_its_reader(a: dace.float64[N, N], q: dace.float64[N, N]):
    """The level mask of ICON's velocity tendencies with the fill moved behind the map that reads the old values."""
    mask = np.empty((N, N), dtype=np.bool_)
    for i in dace.map[0:N]:
        for j in range(N):
            mask[i, j] = mask[i, j] | (a[i, j] > 0.5)
    for i in dace.map[0:N]:
        for j in range(N):
            mask[i, j] = False
    for i in dace.map[0:N]:
        for j in range(N):
            if mask[i, j]:
                q[i, j] = a[i, j]


@dace.program
def physics_into_scan(
    x: dace.float64[K, M], t: dace.float64[K, M], s0: dace.float64[M], s: dace.float64[K, M], y: dace.float64[K, M]
):
    """fuse_physics_into_scan of HPCAgent-Bench."""
    carry = np.zeros((M,), dtype=np.float64)
    carry[:] = s0
    for step in range(S):
        p1 = np.empty((K, M), dtype=np.float64)
        p2 = np.empty((K, M), dtype=np.float64)
        for k in range(K):
            p1[k, :] = np.sqrt(1.0 + x[k, :] * x[k, :] + t[k, :] * t[k, :])
        for k in range(K):
            p2[k, :] = 1.0 / (1.0 + x[k, :] * x[k, :] * t[k, :] * t[k, :])
        for k in range(K):
            if k == 0:
                s[k, :] = 0.9 * p2[k, :] * carry + (p1[k, :] - 1.0)
            else:
                s[k, :] = 0.9 * p2[k, :] * s[k - 1, :] + (p1[k, :] - 1.0)
        for k in range(K):
            y[k, :] = s[k, :] + p1[k, :] * p2[k, :]
        carry[:] = s[K - 1, :]


def warned(program, canonical: bool = False) -> list[str]:
    """The transients the validation of ``program`` calls uninitialized."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("ignore")
        sdfg = program.to_sdfg(simplify=True)
        if canonical:
            canonicalize(sdfg, target="cpu")
        warnings.simplefilter("always")
        sdfg.validate()
    messages = [str(w.message) for w in caught]
    return [message.split('"')[1] for message in messages if "Use of uninitialized transient" in message]


def test_an_element_the_iteration_stored_is_initialized() -> None:
    assert warned(stored_before_read) == []


def test_an_edge_that_only_orders_reads_nothing() -> None:
    """Canonicalization leaves an access of ``carry`` that only comes before the copy of ``s0``."""
    assert warned(physics_into_scan, canonical=True) == []


@pytest.mark.parametrize(
    "program, name", [(first_element_missing, "p"), (second_element_missing, "p"), (filled_behind_its_reader, "mask")]
)
def test_a_read_of_an_element_the_iteration_did_not_store_warns(program, name: str) -> None:
    assert warned(program) == [name]


if __name__ == "__main__":
    pytest.main([__file__])
