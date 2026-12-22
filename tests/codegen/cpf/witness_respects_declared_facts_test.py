# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A counterexample chooses the elements of the free inputs its branch conditions read. It may choose only contents the
program declares possible: a guard ``p[i] < 0`` on a ``p`` declared nonnegative never fires, so the carried update
under it is no witness of a carried dependence.
"""

import sympy

import dace
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.canonicalize.annotate_loop_kinds import witnessed_carrying_access

N = dace.symbol("N")


@dace.program
def carried_under_a_sign_test(a: dace.float64[N + 1], p: dace.int64[N]):
    for i in range(N):
        if p[i] < 0:
            a[0] = a[0] + 1.0


def the_loop(sdfg: dace.SDFG) -> LoopRegion:
    (loop,) = [r for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion)]
    return loop


# Reproducer (never remove): the counterexample search ignored Declared facts on free inputs and could name a witness
# whose guard inputs violate them (camera-ready item 2, cpf-workspace notes/TODO.md sec. 3)
def test_a_witness_chooses_only_declared_guard_inputs():
    undeclared = carried_under_a_sign_test.to_sdfg(simplify=True)
    assert witnessed_carrying_access(the_loop(undeclared)) is not None, "the undeclared guard input can fire"

    declared = carried_under_a_sign_test.to_sdfg(simplify=True)
    declared.add_premise("p", dace.symbolic.Premise(dace.symbolic.FactKind.BOUND, sympy.Integer(0)))
    assert witnessed_carrying_access(the_loop(declared)) is None, "p >= 0 is declared: p[i] < 0 never holds"


if __name__ == "__main__":
    test_a_witness_chooses_only_declared_guard_inputs()
