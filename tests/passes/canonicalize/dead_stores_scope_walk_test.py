# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Dead-store liveness changes no scope: the facts of nested SDFGs share one walk of their parent's scopes."""

from unittest import mock

import dace
from dace.sdfg import sdfg as sdfg_module
from dace.transformation.passes.canonicalize.dead_stores import EliminateDeadStores


def nests(count: int) -> dace.SDFG:
    """``count`` maps, each around a nested SDFG that writes one element of ``A``."""
    sdfg = dace.SDFG(f"nests_{count}")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", ["N"], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    for k in range(count):
        body = dace.SDFG(f"body{k}")
        body.add_array("b", [1], dace.float64)
        inner = body.add_state(is_start_block=True)
        tasklet = inner.add_tasklet("write", {}, {"o"}, "o = 1.0")
        inner.add_edge(tasklet, "o", inner.add_write("b"), None, dace.Memlet("b[0]"))
        entry, exit = state.add_map(f"m{k}", {"i": "0:N"})
        nest = state.add_nested_sdfg(body, set(), {"b"}, symbol_mapping={"N": "N"})
        state.add_nedge(entry, nest, dace.Memlet())
        state.add_memlet_path(nest, exit, state.add_write("A"), src_conn="b", memlet=dace.Memlet("A[i]"))
    return sdfg


def walks(count: int) -> int:
    sdfg = nests(count)
    with mock.patch.object(sdfg_module, "scope_bound_names", wraps=sdfg_module.scope_bound_names) as walked:
        EliminateDeadStores().apply_pass(sdfg, {})
    return walked.call_count


def test_the_parent_is_walked_as_often_for_many_nests_as_for_few():
    few, many = walks(2), walks(6)
    assert few == many, (few, many)


if __name__ == "__main__":
    test_the_parent_is_walked_as_often_for_many_nests_as_for_few()
