# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""ChooseStateScanChunks gives a top-level StateScan the chunk count of the target machine, built from the node's own
symbols."""

import numpy as np

import dace
from dace.libraries.standard.nodes.state_scan import StateScan
from dace.transformation.passes.canonicalize.finalize import finalize_for_target
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.choose_state_scan_chunks import capped, machine_chunks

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


if __name__ == "__main__":
    test_the_chunk_count_keeps_the_dtype_of_the_extent_it_reads()
