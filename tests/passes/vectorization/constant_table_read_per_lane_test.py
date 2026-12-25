# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A lane reads its own element of a constant table.

The table is an SDFG constant (``constants_prop``) with a transient descriptor in the map body, which made the vectorizer
take it for a buffer of the lanes. Its read was widened to ``[0:8]`` of a table of five elements and never loaded.
"""

import os

os.environ.setdefault("MPI4PY_RC_INITIALIZE", "0")

import copy

import numpy as np
import pytest

import dace
from dace.libraries.tileops.dispatch import detect_host_isa
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.enums import ISA
from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeCPUMultiDim
from tests.passes.vectorization.tile_assertions import assert_tiled


def scaled_by_a_table(size: int, copied: bool, name_target: bool = False) -> tuple[dace.SDFG, np.ndarray]:
    """``out[i] = 2 table[i] + x[i]`` over a constant ``table`` of ``size`` elements, read by the tasklet or ``copied``
    into a scalar before, by a memlet that names the scalar if ``name_target``."""
    table = np.linspace(-1.0, 3.0, size)
    sdfg = dace.SDFG(f"scaled_by_a_table_{size}_{copied}_{name_target}")
    for name in ("x", "out"):
        sdfg.add_array(name, [size], dace.float64)
    sdfg.add_array("table", [size], dace.float64, transient=True)
    sdfg.add_constant("table", table, dace.data.Array(dace.float64, [size]))
    state = sdfg.add_state()
    entry, exit_ = state.add_map("m", dict(i=f"0:{size}"))
    scale = state.add_tasklet("scale", {"t", "a"}, {"r"}, "r = 2.0 * t + a")
    read = state.add_access("table")
    state.add_nedge(entry, read, dace.Memlet())
    if copied:
        sdfg.add_scalar("value", dace.float64, transient=True)
        value = state.add_access("value")
        named = dace.Memlet(data="value", subset="0", other_subset="i") if name_target else dace.Memlet("table[i]")
        state.add_edge(read, None, value, None, named)
        state.add_edge(value, None, scale, "t", dace.Memlet("value[0]"))
    else:
        state.add_edge(read, None, scale, "t", dace.Memlet("table[i]"))
    state.add_memlet_path(state.add_read("x"), entry, scale, dst_conn="a", memlet=dace.Memlet("x[i]"))
    state.add_memlet_path(scale, exit_, state.add_write("out"), src_conn="r", memlet=dace.Memlet("out[i]"))
    sdfg.validate()
    return sdfg, table


@pytest.mark.parametrize("isa", [ISA.SCALAR, detect_host_isa()])
@pytest.mark.parametrize("copied, name_target", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("size", [5, 8, 21])
def test_every_lane_reads_its_own_element_of_the_table(size: int, copied: bool, name_target: bool, isa: ISA):
    sdfg, table = scaled_by_a_table(size, copied, name_target)
    scalar = copy.deepcopy(sdfg)
    VectorizeCPUMultiDim(VectorizeConfig(widths=(8,), target_isa=isa, validate=True)).apply_pass(sdfg, {})
    assert_tiled(sdfg, scalar)
    x, out = np.arange(size, dtype=np.float64), np.zeros(size)
    sdfg(x=x, out=out)
    np.testing.assert_allclose(out, 2.0 * table + x, rtol=1e-14)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-p", "no:cacheprovider"]))
