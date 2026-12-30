# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A standalone unit declares the reduction of a NaN-keeping fold itself, so the fold stays a clause."""

import numpy as np
import pytest

import dace
from dace.codegen import cpf
from tests.codegen.cpf.conftest import build_standalone, call_standalone


def mapped_maximum(name: str) -> dace.SDFG:
    """``out[0] = max(A[i])`` over a parallel map, keeping a NaN."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [64], dace.float64)
    sdfg.add_array("out", [1], dace.float64)
    state = sdfg.add_state()
    state.add_mapped_tasklet(
        "take",
        {"i": "0:64"},
        {"a": dace.Memlet("A[i]")},
        "o = a",
        {"o": dace.Memlet("out[0]", wcr="lambda x, y: y if (y != y or y > x) else x")},
        external_edges=True,
    )
    return sdfg


# Reproducer (never remove): a NaN-keeping fold of a map had no clause in a standalone unit and took an atomic per
# iteration (CI cpf-codegen, test_a_reduction_over_a_strided_slab_forks_once_over_its_rows)
@pytest.mark.parametrize("language", ["c", "c++"])
@pytest.mark.parametrize("nan_at", [None, 0, 40])
def test_a_nan_keeping_fold_of_a_map_is_a_declared_reduction(language, nan_at):
    name = f"nan_fold_{len(language)}_{nan_at}"
    rendering = cpf.render(mapped_maximum(name), language=language)
    assert "reduction(cpf_max_or_nan:" in rendering.code and "atomic" not in rendering.code, rendering.code
    a = np.random.default_rng(1).random(64)
    if nan_at is not None:
        a[nan_at] = np.nan
    out = np.full(1, -np.inf)
    call_standalone(build_standalone(rendering.code, name, language=language), rendering.sdfg, {"A": a, "out": out})
    assert np.array_equal(out, [a.max()], equal_nan=True)


if __name__ == "__main__":
    for language in ("c", "c++"):
        for nan_at in (None, 0, 40):
            test_a_nan_keeping_fold_of_a_map_is_a_declared_reduction(language, nan_at)
