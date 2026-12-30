# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Validation of a dynamic memlet that a read below the container propagates out of a nested SDFG."""

import warnings

import pytest

import dace

N = dace.symbol("N")
M = dace.symbol("M")


@dace.program
def guarded(s: dace.float64[N, M], c: dace.float64[M]):
    for i in dace.map[0:M]:
        for k in range(N):
            if k == 0:
                s[k, i] = c[i]
            else:
                s[k, i] = s[k - 1, i] + 1


@dace.program
def unguarded(s: dace.float64[N, M], c: dace.float64[M]):
    for i in dace.map[0:M]:
        for k in range(N):
            s[k, i] = s[k - 1, i] + c[i]


def out_of_bounds_warnings(sdfg: dace.SDFG) -> list[str]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sdfg.validate()
    return [str(w.message) for w in caught if "out-of-bounds" in str(w.message)]


# Reproducer (never remove): a read of s[k - 1] guarded by k != 0 warned about a negative out-of-bounds memlet
# (CloudSC fuse_physics_into_scan).
def test_a_guarded_read_of_the_previous_level_does_not_warn():
    assert out_of_bounds_warnings(guarded.to_sdfg(simplify=True)) == []


def test_an_unguarded_read_of_the_previous_level_is_reported():
    with pytest.raises(dace.sdfg.InvalidSDFGError, match="out-of-bounds"):
        unguarded.to_sdfg(simplify=True).validate()


if __name__ == "__main__":
    test_a_guarded_read_of_the_previous_level_does_not_warn()
    test_an_unguarded_read_of_the_previous_level_is_reported()
