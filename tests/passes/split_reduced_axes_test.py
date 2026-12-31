# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np

import dace
from dace import Memlet
from dace.sdfg import nodes
from dace.transformation.passes.split_reduced_axes import split_off_reduced_axes


def two_sums_into_one_element() -> tuple[dace.SDFG, dace.SDFGState, nodes.MapEntry]:
    """``out[i] += a[i, r]`` and ``out[i] += b[i, r]`` in one map, each through its own exit connector."""
    sdfg = dace.SDFG("two_sums_into_one_element")
    for name, shape in (("a", (6, 5)), ("b", (6, 5)), ("out", (6,))):
        sdfg.add_array(name, shape, dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("sums", dict(i="0:6", r="0:5"))
    out = state.add_write("out")
    for name in ("a", "b"):
        tasklet = state.add_tasklet(f"add_{name}", {"__in"}, {"__out"}, "__out = __in")
        state.add_memlet_path(state.add_read(name), entry, tasklet, dst_conn="__in", memlet=Memlet(f"{name}[i, r]"))
        exit_node.add_in_connector(f"IN_{name}")
        exit_node.add_out_connector(f"OUT_{name}")
        state.add_edge(tasklet, "__out", exit_node, f"IN_{name}", Memlet("out[i]", wcr="lambda x, y: x + y"))
        state.add_edge(exit_node, f"OUT_{name}", out, None, Memlet("out[0:6]", wcr="lambda x, y: x + y"))
    sdfg.validate()
    return sdfg, state, entry


def test_two_sums_into_one_element_share_a_register():
    """The reduced axis accumulates both sums in one register and resolves it into ``out[i]`` once."""
    sdfg, state, entry = two_sums_into_one_element()

    split_off_reduced_axes(state, entry, {"i"}, [])

    sdfg.validate()
    into_exit = [e for e in state.in_edges(state.exit_node(entry)) if not e.data.is_empty()]
    assert len(into_exit) == 1
    assert sdfg.arrays[into_exit[0].src.data].storage == dace.StorageType.Register
    rng = np.random.default_rng(0)
    a, b, out = rng.random((6, 5)), rng.random((6, 5)), rng.random(6)
    expected = out + a.sum(axis=1) + b.sum(axis=1)
    sdfg(a=a, b=b, out=out)
    assert np.allclose(out, expected)


if __name__ == "__main__":
    test_two_sums_into_one_element_share_a_register()
