# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Unit test for :class:`EliminateCommonSubexpressions` (values): two scalars computed alike from one unwritten input are one."""

import numpy as np

import dace
from dace.sdfg import nodes
from dace.transformation.passes.canonicalize.common_subexpressions import EliminateCommonSubexpressions

N = dace.symbol("N")


def test_duplicate_invariant_scalars_merge() -> None:
    """Two transient scalars computed alike from one unwritten input are one; their readers read the first."""
    sdfg = dace.SDFG("duplicate_scalars")
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("b", [N], dace.float64)
    sdfg.add_scalar("k", dace.float64)
    state = sdfg.add_state()
    b = state.add_write("b")
    for name, rng in (("s0", "0:M"), ("s1", "M:N")):
        sdfg.add_scalar(name, dace.float64, transient=True)
        negate = state.add_tasklet(f"neg_{name}", {"inp"}, {"out"}, "out = -inp")
        state.add_edge(state.add_read("k"), None, negate, "inp", dace.Memlet("k[0]"))
        value = state.add_access(name)
        state.add_edge(negate, "out", value, None, dace.Memlet(f"{name}[0]"))
        state.add_mapped_tasklet(
            f"scale_{name}",
            {"i": rng},
            {"x": dace.Memlet("a[i]"), "s": dace.Memlet(f"{name}[0]")},
            "y = s * x",
            {"y": dace.Memlet("b[i]")},
            input_nodes={name: value},
            output_nodes={"b": b},
            external_edges=True,
        )
    assert EliminateCommonSubexpressions(reads=False).apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert "s1" not in sdfg.arrays
    assert sum(isinstance(n, nodes.Tasklet) and n.label.startswith("neg_") for n in state.nodes()) == 1
    a = np.random.default_rng(2).random(9)
    b_out = np.zeros(9)
    sdfg(a=a, b=b_out, k=np.float64(1.5), N=9, M=4)
    np.testing.assert_allclose(b_out, -1.5 * a)


if __name__ == "__main__":
    test_duplicate_invariant_scalars_merge()
