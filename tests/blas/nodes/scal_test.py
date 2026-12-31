# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for the ``Scal`` BLAS library node (``dace.libraries.blas.nodes.scal``)."""

import pytest

import dace
import dace.libraries.blas as blas
from dace.memlet import Memlet


# Reproducer: fix(libraries): library node validate compares dims by symbol name (259c250d59)
def test_validate_accepts_reparsed_symbol_instances():
    """Same-named ``N`` reaching Scal.validate as two symbol objects, one of them
    declared positive, must compare equal by name. A length that
    cannot be proved equal warns (as Gemm does); one proved different is rejected."""
    plain = dace.symbol("N")
    positive = dace.symbol("N", positive=True)
    sdfg = dace.SDFG("scal_validate_symbol_identity")
    sdfg.add_array("x", [plain], dace.float64)
    sdfg.add_array("res", [positive], dace.float64)
    state = sdfg.add_state()
    node = blas.Scal("scal")
    state.add_node(node)
    state.add_edge(state.add_read("x"), None, node, "_x", Memlet.from_array("x", sdfg.arrays["x"]))
    state.add_edge(node, "_res", state.add_write("res"), None, Memlet.from_array("res", sdfg.arrays["res"]))
    node.validate(sdfg, state)  # must not raise

    res_edge = next(e for e in state.out_edges(node) if e.src_conn == "_res")
    sdfg.arrays["res"].shape = (dace.symbol("P"),)
    res_edge.data = Memlet.from_array("res", sdfg.arrays["res"])
    with pytest.warns(UserWarning, match="may not match"):
        node.validate(sdfg, state)

    sdfg.arrays["res"].shape = (plain + 1,)
    res_edge.data = Memlet.from_array("res", sdfg.arrays["res"])
    with pytest.raises(ValueError):
        node.validate(sdfg, state)


if __name__ == "__main__":
    test_validate_accepts_reparsed_symbol_instances()
