# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``Transpose`` must decline OpenBLAS when the linked CBLAS has no ``?omatcopy``.

``cblas_domatcopy`` is an OpenBLAS/MKL extension, not part of CBLAS. Where the BLAS that gets
linked is a reference netlib build, every gemm in the graph resolves and this one symbol does not,
so the kernel configures, compiles, and dies at link time with "undefined reference to
`cblas_domatcopy'". That took banded_mmt's whole canonicalized CPU form down while its GPU form
(a vendor ``geam``) ran, so the CPU expansion asks whether the symbol exists before using it and raises when it does not.
"""

from unittest import mock

import numpy as np
import pytest

import dace
from dace.libraries.blas.environments import openblas
from dace.libraries.linalg import Transpose
from dace.transformation.auto.auto_optimize import set_fast_implementations

ROWS, COLUMNS = 6, 4


def transpose_sdfg(name: str) -> dace.SDFG:
    sdfg = dace.SDFG(name)
    sdfg.add_array("a", [ROWS, COLUMNS], dace.float64)
    sdfg.add_array("out", [COLUMNS, ROWS], dace.float64)
    state = sdfg.add_state()
    node = Transpose("t", dace.float64)
    node.implementation = "OpenBLAS"
    state.add_node(node)
    state.add_edge(state.add_read("a"), None, node, "_inp", dace.Memlet.from_array("a", sdfg.arrays["a"]))
    state.add_edge(node, "_out", state.add_write("out"), None, dace.Memlet.from_array("out", sdfg.arrays["out"]))
    return sdfg


def expanded_code(sdfg: dace.SDFG) -> str:
    sdfg.expand_library_nodes()
    sdfg.validate()
    return sdfg.generate_code()[0].clean_code


def test_openblas_transpose_is_refused_when_the_extension_is_absent():
    """A machine without the extension cannot link the call: the expansion raises instead of emitting the pure one."""
    with mock.patch.object(openblas, "exports_symbol", lambda symbol: False):
        with pytest.raises(NotImplementedError, match="does not export cblas_domatcopy"):
            transpose_sdfg("transpose_no_extension").expand_library_nodes()


def test_pure_transpose_is_correct_without_the_extension():
    sdfg = transpose_sdfg("transpose_no_extension_pure")
    next(n for n, state in sdfg.all_nodes_recursive() if isinstance(n, Transpose)).implementation = "pure"
    with mock.patch.object(openblas, "exports_symbol", lambda symbol: False):
        code = expanded_code(sdfg)
    assert "cblas_domatcopy" not in code
    a = np.arange(ROWS * COLUMNS, dtype=np.float64).reshape(ROWS, COLUMNS)
    out = np.zeros((COLUMNS, ROWS))
    sdfg(a=a.copy(), out=out)
    assert np.array_equal(out, a.T)


def integer_transpose_sdfg(name: str, implementation: str) -> dace.SDFG:
    sdfg = transpose_sdfg(name)
    sdfg.arrays["a"].dtype = sdfg.arrays["out"].dtype = dace.int64
    node = next(n for n, state in sdfg.all_nodes_recursive() if isinstance(n, Transpose))
    node.dtype = dace.int64
    node.implementation = implementation
    return sdfg


def test_openblas_transpose_is_refused_for_an_integer_type():
    with pytest.raises(NotImplementedError, match="no omatcopy for int64"):
        integer_transpose_sdfg("transpose_integer", "OpenBLAS").expand_library_nodes()


def test_pure_transpose_is_correct_for_an_integer_type():
    sdfg = integer_transpose_sdfg("transpose_integer_pure", "pure")
    code = expanded_code(sdfg)
    assert "cblas_" not in code
    a = np.arange(ROWS * COLUMNS, dtype=np.int64).reshape(ROWS, COLUMNS)
    out = np.zeros((COLUMNS, ROWS), dtype=np.int64)
    sdfg(a=a.copy(), out=out)
    assert np.array_equal(out, a.T)


def test_the_chooser_skips_openblas_transpose_for_an_integer_type():
    sdfg = integer_transpose_sdfg("transpose_integer_chosen", None)
    node = next(n for n, state in sdfg.all_nodes_recursive() if isinstance(n, Transpose))
    set_fast_implementations(sdfg, dace.DeviceType.CPU, find_fast_library_fn=lambda device: ["OpenBLAS"])
    assert node.implementation != "OpenBLAS"


def test_openblas_transpose_keeps_the_call_when_the_symbol_resolves():
    """An unprobeable or present symbol leaves the BLAS call in place."""
    with mock.patch.object(openblas, "exports_symbol", lambda symbol: True):
        assert "cblas_domatcopy" in expanded_code(transpose_sdfg("transpose_extension_present"))
    with mock.patch.object(openblas, "exports_symbol", lambda symbol: None):
        assert "cblas_domatcopy" in expanded_code(transpose_sdfg("transpose_unprobeable"))


def test_probe_reports_an_unprobeable_library_set_as_unknown():
    """``exports_symbol`` answers ``None`` only when no library could be loaded at all."""
    openblas.exports_symbol.cache_clear()
    with mock.patch.object(openblas.OpenBLAS, "cmake_libraries", staticmethod(lambda: [])):
        assert openblas.exports_symbol("cblas_domatcopy") is None
    openblas.exports_symbol.cache_clear()


if __name__ == "__main__":
    test_openblas_transpose_is_refused_when_the_extension_is_absent()
    test_pure_transpose_is_correct_without_the_extension()
    test_openblas_transpose_is_refused_for_an_integer_type()
    test_pure_transpose_is_correct_for_an_integer_type()
    test_the_chooser_skips_openblas_transpose_for_an_integer_type()
    test_openblas_transpose_keeps_the_call_when_the_symbol_resolves()
    test_probe_reports_an_unprobeable_library_set_as_unknown()
