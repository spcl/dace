# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""TSVC ``s118``: its inner loop ``for j < i: a[i] += bb[j, i] * a[i - j - 1]`` reads only elements below ``i``, and
only z3 proves that the reads never meet the write ``a[i]``, which makes the inner loop a parallel reduction."""

import pytest

from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.analysis import smt_dependence
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from tests.corpus.parallelism import cpu_params
from tests.corpus.tsvc import tsvc

pytestmark = pytest.mark.skipif(not smt_dependence.has_z3(), reason="needs z3")


def loops_and_maps(sdfg) -> tuple[int, int]:
    loops = sum(1 for region in sdfg.all_control_flow_regions() if isinstance(region, LoopRegion))
    return loops, sum(1 for node, parent in sdfg.all_nodes_recursive() if isinstance(node, nodes.MapEntry))


def test_s118_inner_loop_is_parallel_with_the_solver():
    kernel = tsvc.collect(name="s118_d_single")[0]
    sdfg = tsvc.to_sdfg(kernel, tag="smt_on", simplify=True)
    canonicalize(sdfg, validate=True, validate_all=False, **cpu_params(4))
    assert loops_and_maps(sdfg) == (1, 1), "the outer loop, and the inner loop as a map"


if __name__ == "__main__":
    test_s118_inner_loop_is_parallel_with_the_solver()
