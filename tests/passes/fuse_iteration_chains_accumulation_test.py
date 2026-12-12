# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A map that accumulates into its own iteration's element joins an iteration chain; one that accumulates into an
element every iteration shares does not (warpx_field_gather lost its fused chain once ``out[p] += acc`` became a
``+`` accumulation)."""

import numpy as np

import dace
from dace.transformation.passes.cpu_specialization.fuse_iteration_chains import FuseIterationChains

N = dace.symbol("N", dtype=dace.int64, positive=True)


def accumulation_chain(target: str) -> dace.SDFG:
    """``t = 2a``, then ``target += t[i]`` with a ``+`` accumulation, then ``out = t + 1``."""
    sdfg = dace.SDFG(f"accumulation_chain_{target.split('[')[0]}")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("acc", [N], dace.float64)
    sdfg.add_array("out", [N], dace.float64)
    sdfg.add_transient("t", [N], dace.float64)
    first = sdfg.add_state(is_start_block=True)
    first.add_mapped_tasklet(
        "p", {"i": "0:N"}, {"x": dace.Memlet("a[i]")}, "y = 2 * x", {"y": dace.Memlet("t[i]")}, external_edges=True
    )
    second = sdfg.add_state_after(first)
    second.add_mapped_tasklet(
        "q",
        {"i": "0:N"},
        {"x": dace.Memlet("t[i]")},
        "y = x",
        {"y": dace.Memlet(target, wcr="lambda l, r: l + r")},
        external_edges=True,
    )
    third = sdfg.add_state_after(second)
    third.add_mapped_tasklet(
        "r", {"i": "0:N"}, {"x": dace.Memlet("t[i]")}, "y = x + 1", {"y": dace.Memlet("out[i]")}, external_edges=True
    )
    return sdfg


def test_accumulation_into_own_element_joins_the_chain():
    sdfg = accumulation_chain("acc[i]")
    sdfg.validate()
    assert FuseIterationChains().apply_pass(sdfg, {})
    a = np.arange(5, dtype=np.float64)
    acc = np.ones(5)
    out = np.zeros(5)
    sdfg(a=a, acc=acc, out=out, N=5)
    assert np.allclose(acc, 1 + 2 * a)
    assert np.allclose(out, 2 * a + 1)


def test_accumulation_into_a_shared_element_stays_apart():
    sdfg = accumulation_chain("acc[0]")
    sdfg.validate()
    assert FuseIterationChains().apply_pass(sdfg, {}) is None


if __name__ == "__main__":
    test_accumulation_into_own_element_joins_the_chain()
    test_accumulation_into_a_shared_element_stays_apart()
