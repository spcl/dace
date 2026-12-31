# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A reference reads an array under its own name: writes of the array stay, keep their name and stay ahead of the read."""

import numpy as np
import pytest

import dace
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.canonicalize.dead_stores import EliminateDeadStores
from dace.transformation.passes.dead_dataflow_elimination import DeadDataflowElimination
from dace.transformation.passes.fusion_inline import FuseStates
from dace.transformation.passes.scalar_fission import PrivatizeScalarsAndArrays
from dace.transformation.passes.simplify import SimplifyPass


def overwritten_behind_a_reference() -> dace.SDFG:
    """``tmp = x``, ``r`` refers to ``tmp``, ``tmp = 2 * x``, ``y = r``."""
    sdfg = dace.SDFG("overwritten_behind_a_reference")
    for name in ("x", "y"):
        sdfg.add_array(name, [10], dace.float64)
    sdfg.add_transient("tmp", [10], dace.float64)
    sdfg.add_reference("r", [10], dace.float64)
    first = sdfg.add_state("first", is_start_block=True)
    tmp = first.add_access("tmp")
    first.add_nedge(first.add_read("x"), tmp, dace.Memlet("tmp[0:10]"))
    first.add_edge(tmp, None, first.add_access("r"), "set", dace.Memlet("tmp[0:10]"))
    second = sdfg.add_state_after(first, "second")
    second.add_mapped_tasklet(
        "double",
        {"i": "0:10"},
        {"v": dace.Memlet("x[i]")},
        "o = 2 * v",
        {"o": dace.Memlet("tmp[i]")},
        external_edges=True,
    )
    third = sdfg.add_state_after(second, "third")
    third.add_nedge(third.add_read("r"), third.add_write("y"), dace.Memlet("r[0:10]"))
    sdfg.validate()
    return sdfg


# Reproducer (never remove): passes lost the second write or its order, and simplify() returned x
@pytest.mark.parametrize(
    "applied", [DeadDataflowElimination, EliminateDeadStores, FuseStates, PrivatizeScalarsAndArrays, SimplifyPass]
)
def test_a_reference_reads_the_last_write(applied: type[ppl.Pass]) -> None:
    sdfg = overwritten_behind_a_reference()

    ppl.Pipeline([applied()]).apply_pass(sdfg, {})

    x, y = np.arange(1.0, 11.0), np.zeros(10)
    sdfg(x=x, y=y)
    np.testing.assert_array_equal(y, 2 * x)


if __name__ == "__main__":
    for applied in (
        DeadDataflowElimination,
        EliminateDeadStores,
        FuseStates,
        PrivatizeScalarsAndArrays,
        SimplifyPass,
    ):
        test_a_reference_reads_the_last_write(applied)
