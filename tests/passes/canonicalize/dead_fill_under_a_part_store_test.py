# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The memlet a nested SDFG writes through bounds what its body stores: a fill under a store of a part stays."""

import numpy as np
import pytest

import dace
from dace.transformation.passes.canonicalize.dead_stores import EliminateDeadStores

ROWS, COLUMNS = 6, 10


def rows_over_a_fill(stored: str) -> dace.SDFG:
    """``t[:] = 1; for i in map: t[i, 0:stored] = a[i, 0:stored]; b = t``. Each row is stored by a nested SDFG whose
    connector stands for the whole array."""
    sdfg = dace.SDFG(f"rows_over_a_fill_{stored}")
    sdfg.add_symbol("n", dace.int64)
    for name in ("a", "b"):
        sdfg.add_array(name, [ROWS, COLUMNS], dace.float64)
    sdfg.add_transient("t", [ROWS, COLUMNS], dace.float64)
    fill = sdfg.add_state("fill", is_start_block=True)
    ones = {"o": dace.Memlet("t[i, j]")}
    fill.add_mapped_tasklet("ones", {"i": f"0:{ROWS}", "j": f"0:{COLUMNS}"}, {}, "o = 1.0", ones, external_edges=True)

    row = dace.SDFG("row")
    for name in ("n", "i"):
        row.add_symbol(name, dace.int64)
    for name in ("x", "y"):
        row.add_array(name, [ROWS, COLUMNS], dace.float64)
    copy = {"v": dace.Memlet("x[i, j]")}, "o = v", {"o": dace.Memlet("y[i, j]")}
    row.add_state("copy").add_mapped_tasklet("copy", {"j": f"0:{stored}"}, *copy, external_edges=True)

    store = sdfg.add_state_after(fill, "store")
    entry, leave = store.add_map("rows", {"i": f"0:{ROWS}"})
    node = store.add_nested_sdfg(row, {"x"}, {"y"}, {"n": "n", "i": "i"})
    store.add_memlet_path(store.add_read("a"), entry, node, dst_conn="x", memlet=dace.Memlet(f"a[i, 0:{COLUMNS}]"))
    store.add_memlet_path(node, leave, store.add_write("t"), src_conn="y", memlet=dace.Memlet(f"t[i, 0:{COLUMNS}]"))
    last = sdfg.add_state_after(store, "last")
    last.add_nedge(last.add_read("t"), last.add_write("b"), dace.Memlet(f"t[0:{ROWS}, 0:{COLUMNS}]"))
    sdfg.validate()
    return sdfg


@pytest.mark.parametrize("stored", ["n", str(COLUMNS)])
def test_a_fill_goes_only_under_a_store_of_the_whole_row(stored):
    sdfg = rows_over_a_fill(stored)
    EliminateDeadStores().apply_pass(sdfg, {})
    filled = any(node.data == "t" and state.label == "fill" for state in sdfg.states() for node in state.data_nodes())
    assert filled == (stored == "n")
    a, b = np.random.default_rng(0).random((ROWS, COLUMNS)), np.zeros((ROWS, COLUMNS))
    sdfg(a=a, b=b, n=4)
    expected = a if stored != "n" else np.hstack([a[:, :4], np.ones((ROWS, COLUMNS - 4))])
    assert np.array_equal(b, expected)


if __name__ == "__main__":
    pytest.main([__file__])
