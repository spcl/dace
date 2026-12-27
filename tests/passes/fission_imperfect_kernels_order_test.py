# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Sinking the work of a map into its inner map gives the same graph in every process."""

import os
import subprocess
import sys

import dace
from dace import Memlet
from dace.transformation.passes.gpu_specialization.fission_imperfect_kernels import sink_inner_prep

LOADS = 8


def shared_loads_sdfg() -> tuple[dace.SDFG, dace.SDFGState, dace.nodes.MapEntry]:
    """``for i: s = a_k[i]; out_k[i] = s; for j: c_k[i, j] = s`` for several ``k``: every ``s`` is read on both sides."""
    sdfg = dace.SDFG("shared_loads")
    state = sdfg.add_state()
    outer, outer_exit = state.add_map("rows", dict(i="0:4"))
    inner, inner_exit = state.add_map("columns", dict(j="0:4"))
    for k in range(LOADS):
        sdfg.add_array(f"a{k}", [4], dace.float64)
        sdfg.add_array(f"out{k}", [4], dace.float64)
        sdfg.add_array(f"c{k}", [4, 4], dace.float64)
        sdfg.add_scalar(f"s{k}", dace.float64, transient=True)
        load = state.add_tasklet(f"load{k}", {"__in"}, {"__out"}, "__out = __in")
        keep = state.add_tasklet(f"keep{k}", {"__in"}, {"__out"}, "__out = __in")
        use = state.add_tasklet(f"use{k}", {"__in"}, {"__out"}, "__out = __in")
        scalar = state.add_access(f"s{k}")
        state.add_memlet_path(state.add_read(f"a{k}"), outer, load, dst_conn="__in", memlet=Memlet(f"a{k}[i]"))
        state.add_edge(load, "__out", scalar, None, Memlet(f"s{k}[0]"))
        state.add_edge(scalar, None, keep, "__in", Memlet(f"s{k}[0]"))
        state.add_memlet_path(scalar, inner, use, dst_conn="__in", memlet=Memlet(f"s{k}[0]"))
        state.add_memlet_path(
            keep, outer_exit, state.add_write(f"out{k}"), src_conn="__out", memlet=Memlet(f"out{k}[i]")
        )
        state.add_memlet_path(
            use, inner_exit, outer_exit, state.add_write(f"c{k}"), src_conn="__out", memlet=Memlet(f"c{k}[i, j]")
        )
    return sdfg, state, outer


def sunk_order() -> str:
    sdfg, state, outer = shared_loads_sdfg()
    sink_inner_prep(sdfg, state, outer)
    sdfg.validate()
    inner = next(n for n in state.nodes() if isinstance(n, dace.nodes.MapEntry) and n is not outer)
    reads = [e.data.data for e in sorted(state.in_edges(inner), key=lambda e: e.dst_conn or "")]
    return " ".join([*sdfg.arrays, "|", *reads])


def test_sunk_copies_are_named_and_ordered_alike_in_every_process():
    # Reproducer (never remove): sinking walked a set of nodes, so copy names and kernel order changed per run
    # (bout_elm_pb, GPU code of commits 1c258edf08 and e74f4cd74d)
    orders = []
    checkout = os.path.dirname(os.path.dirname(dace.__file__))
    for seed in ("0", "1", "2"):
        run = subprocess.run(
            [sys.executable, __file__, "print"],
            env=os.environ | {"PYTHONHASHSEED": seed, "PYTHONPATH": checkout},
            capture_output=True,
            text=True,
            check=True,
        )
        orders.append(run.stdout.strip().splitlines()[-1])
    assert len(set(orders)) == 1, "\n".join(orders)


if __name__ == "__main__":
    if sys.argv[1:] == ["print"]:
        print(sunk_order())
    else:
        test_sunk_copies_are_named_and_ordered_alike_in_every_process()
