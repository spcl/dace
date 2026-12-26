# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""ChooseStateScanChunks gives a top-level StateScan the chunk count of the target machine, built from the node's own
symbols."""

import os
import pathlib
import subprocess
import sys
import tempfile

import numpy as np
import pytest

import dace
from dace.libraries.standard.nodes.state_scan import StateScan, StateScanKind
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.choose_state_scan_chunks import capped, machine_chunks
from dace.transformation.passes.finalize.finalize import finalize_for_target

#: The scan is under test here; ``state_scan_team_test`` tests when a loop runs it.
pytestmark = pytest.mark.usefixtures("scan_on_every_team")

# int64, as HPCAgent-Bench declares its kernels' extents: a name re-parsed alone comes back int
N, NS, NA = (dace.symbol(name, dace.int64) for name in ("N", "NS", "NA"))


@dace.program
def dfa64(trans: dace.int64[NS, NA], symbols: dace.int64[N], counts: dace.int64[NS]):
    state = 0
    for i in range(N):
        state = trans[state, symbols[i]]
        counts[state] += 1


def scan_of(sdfg: dace.SDFG) -> StateScan:
    (node,) = [n for n, owner in sdfg.all_nodes_recursive() if isinstance(n, StateScan)]
    return node


def test_the_chunk_count_keeps_the_dtype_of_the_extent_it_reads():
    sdfg = dfa64.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    finalize_for_target(sdfg, "cpu")
    node = scan_of(sdfg)

    assert node.chunks == capped(node, machine_chunks(dace.DeviceType.CPU))
    for sym in node.chunks.free_symbols:
        assert sym.dtype == sdfg.symbols[str(sym)], f"{sym}: {sym.dtype} against {sdfg.symbols[str(sym)]}"

    trans = np.random.default_rng(3).integers(0, 8, (8, 3)).astype(np.int64)
    symbols = np.random.default_rng(4).integers(0, 3, 3000).astype(np.int64)
    counts = np.zeros(8, np.int64)
    sdfg(trans=trans, symbols=symbols, counts=counts, N=symbols.size, NS=8, NA=3)
    want = np.zeros(8, np.int64)
    state = 0
    for symbol in symbols:
        state = trans[state, symbol]
        want[state] += 1
    np.testing.assert_array_equal(counts, want)


# Reproducer: 200000 iterations over 256 states were cut into 512 chunks of 391 on 128 cores. Runs of a random automaton of
# 256 states meet after up to 2000 iterations, so the speculation failed: 1.7 times the loop's time on 4 threads
@pytest.mark.parametrize(("states", "longest"), [(4, 391), (16, 391), (256, 2000)])
def test_a_chunk_is_long_enough_for_the_runs_of_a_large_automaton_to_meet(states, longest):
    node = StateScan("dfa")
    node.kind, node.begin, node.end, node.count = StateScanKind.FINITE, 0, N, NS

    chunks = int(capped(node, 512).subs({N: 200000, NS: states}))

    assert -(-200000 // chunks) >= longest


# Reproducer: another test module's int32 ``N`` (a module-level ``dace.symbol("N")``) came back from SymPy's construction
# cache inside the chunk count and the loop bound, so the count read ``N`` as ``int`` (CI General Tests, 86d06d8388)
def test_a_same_named_int32_symbol_built_first_does_not_retype_the_chunk_count():
    # A fresh interpreter, where another module's ``a: dace.float64[N]`` (``N`` the default int32) comes first
    script = (
        "import dace; dace.float64[dace.symbol('N')]; "
        "import tests.passes.choose_state_scan_chunks_test as t; "
        "t.test_the_chunk_count_keeps_the_dtype_of_the_extent_it_reads()"
    )
    root = pathlib.Path(__file__).resolve().parents[2]
    # Its own build folder: built beside the in-process test on another xdist worker, the same SDFG name would rewrite
    #  the library that worker has loaded (the worker crashed on ault, 12-01)
    with tempfile.TemporaryDirectory() as build:
        env = {**os.environ, "DACE_default_build_folder": build}
        done = subprocess.run(
            [sys.executable, "-c", script], cwd=root, env=env, capture_output=True, text=True, check=False
        )
    assert done.returncode == 0, done.stderr[-2000:]


if __name__ == "__main__":
    test_the_chunk_count_keeps_the_dtype_of_the_extent_it_reads()
    test_a_same_named_int32_symbol_built_first_does_not_retype_the_chunk_count()
