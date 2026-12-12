# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A loop bound spelled with ``py_mod``/``c_mod`` (``RewriteModuloToPyMod`` spells ``Mod`` so) is arithmetic, not a
data read: ``LoopToMap`` lifts the loop (qe_vexx_k's inlined newdxx block loop)."""

import numpy as np
import pytest

import dace
from dace.sdfg.state import LoopRegion
from dace.symbolic import Predicate
from dace.transformation.interstate.loop_to_map import LoopToMap


def modulo_bounded(head: str) -> dace.SDFG:
    sdfg = dace.SDFG(f"modulo_bounded_{head}")
    sdfg.add_symbol("N", dace.int64, predicates=frozenset({Predicate.NONNEGATIVE}))
    sdfg.add_array("a", ["N"], dace.float64)
    loop = LoopRegion("loop", f"i < {head}(N, 4)", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    tasklet = body.add_tasklet("inc", {"x"}, {"y"}, "y = x + 1.0")
    body.add_edge(body.add_read("a"), None, tasklet, "x", dace.Memlet("a[i]"))
    body.add_edge(tasklet, "y", body.add_write("a"), None, dace.Memlet("a[i]"))
    return sdfg


@pytest.mark.parametrize("head", ["py_mod", "c_mod"])
def test_a_modulo_bound_lifts_to_a_map(head: str):
    assert not dace.symbolic.contains_sympy_functions(dace.symbolic.pystr_to_symbolic(f"{head}(N, 4)"))
    sdfg = modulo_bounded(head)
    assert sdfg.apply_transformations(LoopToMap) == 1
    a = np.zeros(11)
    sdfg(a=a, N=11)
    assert np.array_equal(a, np.array([1.0 if i < 3 else 0.0 for i in range(11)]))


if __name__ == "__main__":
    test_a_modulo_bound_lifts_to_a_map("py_mod")
    test_a_modulo_bound_lifts_to_a_map("c_mod")
