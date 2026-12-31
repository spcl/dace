# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Fusing two device kernels over their shared axes does not serialize the axis only one of them has."""

import pytest

import dace
from dace import dtypes
from dace.sdfg import nodes
from dace.transformation.passes.canonicalize.fuse_scopes import FuseScopes

N, M = dace.symbol("N"), dace.symbol("M")


def rows_then_columns(schedule: dtypes.ScheduleType) -> dace.SDFG:
    """``s[j]`` and ``first[j]`` per row, then every ``a[j, i]`` divided by ``s[j]``."""
    sdfg = dace.SDFG("rows_then_columns")
    sdfg.add_array("y", [N], dace.float64)
    sdfg.add_array("first", [N], dace.float64)
    sdfg.add_array("a", [N, M], dace.float64)
    sdfg.add_transient("s", [N], dace.float64)
    state = sdfg.add_state()
    scale = state.add_access("s")
    state.add_mapped_tasklet(
        "rows",
        {"j": "0:N"},
        {"v": dace.Memlet("y[j]")},
        "o = v + 1.0; f = v",
        {"o": dace.Memlet("s[j]"), "f": dace.Memlet("first[j]")},
        schedule=schedule,
        output_nodes={"s": scale, "first": state.add_write("first")},
        external_edges=True,
    )
    state.add_mapped_tasklet(
        "columns",
        {"j": "0:N", "i": "0:M"},
        {"v": dace.Memlet("a[j, i]"), "d": dace.Memlet("s[j]")},
        "o = v / d",
        {"o": dace.Memlet("a[j, i]")},
        schedule=schedule,
        input_nodes={"a": state.add_read("a"), "s": scale},
        external_edges=True,
    )
    return sdfg


@pytest.mark.parametrize("schedule, kernels", [(dtypes.ScheduleType.GPU_Device, 2), (dtypes.ScheduleType.Default, 1)])
def test_row_work_that_leaves_the_map_stays_out_of_the_column_kernel(schedule, kernels):
    sdfg = rows_then_columns(schedule)
    FuseScopes().apply_pass(sdfg, {})
    state = list(sdfg.states())[0]
    top = [n for n in state.nodes() if isinstance(n, nodes.MapEntry) and state.entry_node(n) is None]
    assert len(top) == kernels, [n.map.params for n in top]


if __name__ == "__main__":
    test_row_work_that_leaves_the_map_stays_out_of_the_column_kernel(dtypes.ScheduleType.GPU_Device, 2)
    test_row_work_that_leaves_the_map_stays_out_of_the_column_kernel(dtypes.ScheduleType.Default, 1)
