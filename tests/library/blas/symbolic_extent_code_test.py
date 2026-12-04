# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A BLAS call over an extent that is a power of a symbol (ls3df_scf's ``Lb**3``) is emitted as C++, not Python."""

import numpy as np
import pytest

import dace
from dace.libraries.blas.environments import openblas
from dace.sdfg import nodes

Lb = dace.symbol("Lb")


@dace.program
def dot_over_cube(x: dace.float64[Lb**3], r: dace.float64[1]):
    r[0] = np.dot(x, x)


@pytest.mark.skipif(not openblas.OpenBLAS.is_installed(), reason="needs OpenBLAS")
def test_blas_extents_are_cpp():
    sdfg = dot_over_cube.to_sdfg()
    for node, state in list(sdfg.all_nodes_recursive()):
        if isinstance(node, nodes.LibraryNode):
            node.implementation = "OpenBLAS"
    sdfg.expand_library_nodes()
    calls = [
        n.code.as_string
        for n, _ in sdfg.all_nodes_recursive()
        if isinstance(n, nodes.Tasklet) and "cblas_" in n.code.as_string
    ]
    assert len(calls) == 1 and not any("**" in c for c in calls), calls

    x, r = np.arange(8.0), np.zeros(1)
    sdfg(x=x, r=r, Lb=2)
    assert np.isclose(r[0], x @ x)


if __name__ == "__main__":
    test_blas_extents_are_cpp()
