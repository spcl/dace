# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A sum a kernel thread computes in a loop accumulates in a register and is stored once.

ICON's indirect gather adds one product per neighbour; writing the element inside that loop cost two atomic adds to
device memory per neighbour.
"""

import numpy as np
import pytest

from dace import SDFG, Memlet, dtypes
from dace.transformation.passes.gpu_specialization.gpu_specialization_pipeline import gpu_specialize_offloaded

CELLS, NEIGHBOURS = 40, 3


def gather(seeded: bool) -> SDFG:
    """``for i: [out[i] = 0.0;] for n: out[i] += a[nbr[n, i]]`` with the loop over ``i`` as the kernel."""
    sdfg = SDFG(f"gather_{'seeded' if seeded else 'unseeded'}")
    sdfg.add_array("a", [CELLS], dtypes.float64)
    sdfg.add_array("nbr", [NEIGHBOURS, CELLS], dtypes.int64)
    sdfg.add_array("out", [CELLS], dtypes.float64)
    state = sdfg.add_state()
    cells, cells_exit = state.add_map("cells", {"i": f"0:{CELLS}"}, schedule=dtypes.ScheduleType.GPU_Device)
    loop, loop_exit = state.add_map("nbrs", {"n": f"0:{NEIGHBOURS}"}, schedule=dtypes.ScheduleType.Sequential)
    pick = state.add_tasklet("pick", {"__a", "__n"}, {"__out"}, "__out = __a[__n]")
    for name, conn, subset in (("a", "__a", f"0:{CELLS}"), ("nbr", "__n", "n, i")):
        state.add_memlet_path(
            state.add_read(name), cells, loop, pick, dst_conn=conn, memlet=Memlet(f"{name}[{subset}]")
        )
    out = state.add_write("out")
    state.add_memlet_path(
        pick, loop_exit, cells_exit, out, src_conn="__out", memlet=Memlet("out[i]", wcr="lambda x, y: x + y")
    )
    if seeded:
        zero = state.add_tasklet("zero", {}, {"__out"}, "__out = 0.0")
        state.add_nedge(cells, zero, Memlet())
        state.add_nedge(zero, loop, Memlet())
        state.add_memlet_path(zero, cells_exit, out, src_conn="__out", memlet=Memlet("out[i]"))
    sdfg.validate()
    return sdfg


@pytest.mark.parametrize("seeded", [True, False])
def test_the_loop_reduces_into_a_register_and_the_element_is_written_once(seeded):
    sdfg = gather(seeded)
    gpu_specialize_offloaded(sdfg)
    sdfg.validate()

    into_memory = [
        (e.data.data, e.data.wcr)
        for state in sdfg.states()
        for e in state.edges()
        if e.data.data == "out" and e.data.wcr is not None
    ]
    registers = [d for d in sdfg.arrays.values() if d.transient and d.storage == dtypes.StorageType.Register]
    (state,) = sdfg.states()
    assert len(registers) == 1
    assert bool(into_memory) is not seeded, into_memory
    for node in state.nodes():
        if getattr(node, "map", None) is not None and node.map.schedule == dtypes.ScheduleType.Sequential:
            assert not [e for e in state.out_edges(node) if e.data.data == "out"]

    for node in state.nodes():
        if getattr(node, "map", None) is not None:
            node.map.schedule = dtypes.ScheduleType.Sequential
    a = np.arange(CELLS, dtype=np.float64)
    nbr = np.array([[(i + n) % CELLS for i in range(CELLS)] for n in range(NEIGHBOURS)], dtype=np.int64)
    out = np.full(CELLS, 100.0)
    sdfg(a=a, nbr=nbr, out=out)
    np.testing.assert_array_equal(out, a[nbr].sum(axis=0) + (0.0 if seeded else 100.0))
