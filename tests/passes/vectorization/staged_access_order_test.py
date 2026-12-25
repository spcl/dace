# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""An ordering edge between two tasklets also orders the loads and stores the vectorizer gives them."""

import numpy as np
import pytest

import dace
from dace import graphlib as nx
from dace.sdfg import nodes
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.enums import ISA
from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeCPUMultiDim

N = dace.symbol("N")
SIZE = 37


def ordered_tasklets(second: str, first_is_added_first: bool) -> dace.SDFG:
    """``v[i] = x[i] + 1`` and then, behind an empty edge, ``out[i] = 2 v[i]`` (``read``), ``v[i] = 2 x[i]``
    (``write``) or ``v[i] = 2 v[i]`` (``update``), in one map. Every access goes through the map's own ends."""
    sdfg = dace.SDFG(f"ordered_tasklets_{second}_{first_is_added_first}")
    for name in ("x", "v", "out"):
        sdfg.add_array(name, [N], dace.float64)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("m", {"i": "0:N"})
    codes = {"one": "r = a + 1.0", "two": "r = 2.0 * a"}
    tasklets = {
        name: state.add_tasklet(name, {"a"}, {"r"}, codes[name])
        for name in (("one", "two") if first_is_added_first else ("two", "one"))
    }
    ends = {"one": ("x", "v"), "two": {"read": ("v", "out"), "write": ("x", "v"), "update": ("v", "v")}[second]}
    for name, tasklet in tasklets.items():
        source, target = ends[name]
        state.add_memlet_path(state.add_read(source), entry, tasklet, dst_conn="a", memlet=dace.Memlet(f"{source}[i]"))
    for name, tasklet in tasklets.items():
        source, target = ends[name]
        state.add_memlet_path(tasklet, exit_, state.add_write(target), src_conn="r", memlet=dace.Memlet(f"{target}[i]"))
    state.add_nedge(tasklets["one"], tasklets["two"], dace.Memlet())
    sdfg.validate()
    return sdfg


@pytest.mark.parametrize("first_is_added_first", [True, False])
@pytest.mark.parametrize("second", ["read", "write", "update"])
def test_the_store_of_a_tasklet_comes_before_what_follows_the_tasklet(second: str, first_is_added_first: bool):
    sdfg = ordered_tasklets(second, first_is_added_first)
    VectorizeCPUMultiDim(VectorizeConfig(widths=(8,), target_isa=ISA.SCALAR, validate=True)).apply_pass(sdfg, {})
    sdfg.validate()
    checked = 0
    for nested in sdfg.all_sdfgs_recursive():
        for state in nested.states():
            tiles = [node for node in state.nodes() if isinstance(node, nodes.LibraryNode)]
            loads = [n for n in tiles for e in state.in_edges(n) if e.data.data and e.data.data.startswith("v")]
            loads = [n for n in loads if n.label.startswith("load")]
            stores = [n for n in tiles if n.label.startswith("store") and "store_v" in n.label]
            if not stores:
                continue
            checked += 1
            assert any(all(o is n or nx.has_path(state.nx, n, o) for o in [*loads, *stores]) for n in stores)
    assert checked
    rng = np.random.default_rng(0)
    x, v, out = rng.random(SIZE), rng.random(SIZE) + 10.0, np.zeros(SIZE)
    expected = {
        "read": (x + 1.0, 2.0 * (x + 1.0)),
        "write": (2.0 * x, out.copy()),
        "update": (2.0 * (x + 1.0), out.copy()),
    }[second]
    sdfg(x=x, v=v, out=out, N=SIZE)
    np.testing.assert_array_equal(v, expected[0])
    np.testing.assert_array_equal(out, expected[1])
