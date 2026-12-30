# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A CPF unit writes an access's offset inline, so it converts a floating index as the ``<array>_idx`` helper's
``int64_t`` parameter did."""

import numpy as np

import dace
from dace.codegen.cpf import render
from tests.codegen.cpf.conftest import build_standalone, call_standalone


# Reproducer (never remove): a power left as ``pow`` in an index gave "array subscript is not an integer"
# (stockham_fft, HIP standalone rendering, job 832022)
def test_an_index_with_an_unlowered_power_is_converted_to_an_integer():
    name = "cpf_index_power"
    sdfg = dace.SDFG(name)
    for symbol in ("N", "R", "E"):
        sdfg.add_symbol(symbol, dace.int64)
    sdfg.add_array("x", [dace.symbol("N", dace.int64)], dace.float64)
    sdfg.add_array("y", [dace.symbol("N", dace.int64)], dace.float64)
    # ``E`` has no known sign, so ``R ** E`` stays a ``pow``
    sdfg.add_state().add_mapped_tasklet(
        "repeat",
        {"l": "0:N"},
        {"a": dace.Memlet("x[l // R**E]")},
        "b = a",
        {"b": dace.Memlet("y[l]")},
        external_edges=True,
    )
    rendering = render(sdfg, language="c++", hints="none")
    library = build_standalone(rendering.code, name, language="c++")
    x = np.arange(12, dtype=np.float64)
    y = np.zeros_like(x)
    call_standalone(library, rendering.sdfg, {"x": x, "y": y, "N": 12, "R": 2, "E": 2})
    np.testing.assert_array_equal(y, x[np.arange(12) // 4])


if __name__ == "__main__":
    test_an_index_with_an_unlowered_power_is_converted_to_an_integer()
