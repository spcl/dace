# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A struct built in a Python tasklet is stored through every form of an output connector."""

import numpy as np
import pytest

import dace

PAIR = dace.dtypes.struct("InitializedPair", x=dace.float64, y=dace.float64)


# Reproducer (never remove): ``o[i] = InitializedPair(x=..., y=...)`` stopped with "Invalid C++" (spcl/dace #2769)
@pytest.mark.parametrize("implementation", ["legacy", "experimental_readable"])
@pytest.mark.parametrize("target, memlet", [("o", "O[i]"), ("o[i]", "O[0:8]")])
def test_a_struct_initializer_is_stored(target, memlet, implementation):
    sdfg = dace.SDFG(f"struct_store_{len(target)}_{implementation}")
    sdfg.add_array("A", [8, 2], dace.float64)
    sdfg.add_array("B", [8], dace.float64)
    sdfg.add_transient("O", [8], PAIR)
    write = sdfg.add_state()
    write.add_mapped_tasklet(
        "write",
        {"i": "0:8"},
        {"a": dace.Memlet("A[i, 1]")},
        f"{target} = InitializedPair(x=a + 1, y=i)",
        {"o": dace.Memlet(memlet)},
        external_edges=True,
    )
    sdfg.add_state_after(write).add_mapped_tasklet(
        "read",
        {"i": "0:8"},
        {"p": dace.Memlet("O[i]")},
        "b = p.x + p.y;",
        {"b": dace.Memlet("B[i]")},
        external_edges=True,
        language=dace.Language.CPP,
    )
    a, b = np.random.default_rng(1).random((8, 2)), np.zeros(8)
    with dace.config.set_temporary("compiler", "cpu", "implementation", value=implementation):
        sdfg(A=a, B=b)
    assert np.array_equal(b, a[:, 1] + 1 + np.arange(8))


if __name__ == "__main__":
    for kind in ("legacy", "experimental_readable"):
        test_a_struct_initializer_is_stored("o", "O[i]", kind)
        test_a_struct_initializer_is_stored("o[i]", "O[0:8]", kind)
