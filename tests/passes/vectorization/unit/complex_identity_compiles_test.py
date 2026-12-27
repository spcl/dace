# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A complex reduction identity, as a seed tasklet writes it, has to compile."""

import numpy as np

import dace
from dace.memlet import Memlet
from dace.transformation.passes.canonicalize.normalization.normalize_wcr import NormalizeWCR


def test_a_complex_reduction_identity_compiles():
    sdfg = dace.SDFG("complex_identity")
    sdfg.add_array("out", [1], dace.complex128)
    state = sdfg.add_state()
    literal = NormalizeWCR.identity_literal(0j, dace.complex128)
    seed = state.add_tasklet("seed", {}, {"__out"}, f"__out = {literal}")
    state.add_edge(seed, "__out", state.add_write("out"), None, Memlet("out[0]"))

    out = np.full(1, 1 + 1j)
    sdfg(out=out)
    assert out[0] == 0


if __name__ == "__main__":
    test_a_complex_reduction_identity_compiles()
