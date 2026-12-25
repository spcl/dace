# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Regression test: ``get_target_name()`` must not warn in the MPI ``_isend`` path."""

import numpy as np
import pytest

import dace
from dace.sdfg import utils


@pytest.mark.mpi
def test_isend_nonarray_dst_tag_no_target_name_warning():
    from mpi4py import MPI

    commworld = MPI.COMM_WORLD

    @dace.program
    def prog(rank: dace.int32, size: dace.int32):
        src = (rank - 1) % size
        dst = (rank + 1) % size
        req = np.empty((2,), dtype=MPI.Request)
        sbuf = np.full((1,), rank, dtype=np.int32)
        req[0] = commworld.Isend(sbuf, dst, tag=0)
        rbuf = np.empty((1,), dtype=np.int32)
        req[1] = commworld.Irecv(rbuf, src, tag=0)
        MPI.Request.Waitall(req)
        return rbuf

    rank = commworld.Get_rank()
    size = commworld.Get_size()
    sdfg = None
    if rank == 0:
        sdfg = prog.to_sdfg(rank=0, size=size, simplify=True)
    func = utils.distributed_compile(sdfg, commworld)
    val = func(rank=rank, size=size)
    ref = prog.f(rank=rank, size=size)
    assert val[0] == ref[0]


if __name__ == "__main__":
    test_isend_nonarray_dst_tag_no_target_name_warning()
