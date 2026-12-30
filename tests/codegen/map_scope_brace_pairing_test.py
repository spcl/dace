# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A map's encapsulating C scope must open and close as a pair.

The readable CPU generator elides that scope when it would bound nothing
(:meth:`ExperimentalCPUCodeGen.map_scope_needs_brace`). The ``MapEntry`` and the ``MapExit`` both ask, so both
must get the same answer, also for a map whose reductions the entry declared names for.
"""

import copy

import numpy as np
import pytest

import dace
from dace.config import set_temporary
from dace.sdfg import nodes

IMPLEMENTATIONS = ("legacy", "experimental_readable")


def _map_sdfg(name: str) -> dace.SDFG:
    """``B[i] = A[i] + 1`` over one OpenMP map -- a map whose scope declares nothing, so the readable
    generator elides its braces and the pairing is actually exercised."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [20], dace.float64)
    sdfg.add_array("B", [20], dace.float64)
    state = sdfg.add_state()
    tasklet, _, _ = state.add_mapped_tasklet(
        "m", dict(i="0:20"), dict(a=dace.Memlet("A[i]")), "b = a + 1", dict(b=dace.Memlet("B[i]")), external_edges=True
    )
    return sdfg


def _balance(code: str) -> int:
    return code.count("{") - code.count("}")


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_map_scope_braces_balanced(implementation):
    with set_temporary("compiler", "cpu", "implementation", value=implementation):
        code = _map_sdfg(f"balanced_{implementation}").generate_code()[0].clean_code
    assert _balance(code) == 0
    assert "Indentation failure" not in code


def _split_map_identity(sdfg: dace.SDFG) -> None:
    """Give the MapExit its own copy of the Map -- exactly what a per-node deepcopy produces."""
    state = sdfg.nodes()[0]
    exit_node = next(n for n in state.nodes() if isinstance(n, nodes.MapExit))
    exit_node.map = copy.deepcopy(state.entry_node(exit_node).map)
    assert state.entry_node(exit_node).map is not exit_node.map


def test_split_map_identity_is_rejected_by_validation():
    """An entry and an exit with two Map objects are invalid, and validate_state says so by name."""
    sdfg = _map_sdfg("split_identity_validation")
    sdfg.validate()  # sound before the split
    _split_map_identity(sdfg)
    with pytest.raises(dace.sdfg.validation.InvalidSDFGNodeError, match="same scope object"):
        sdfg.validate()


@pytest.mark.parametrize("schedule", [dace.ScheduleType.CPU_Multicore, dace.ScheduleType.Sequential])
@pytest.mark.parametrize("lifetime", [dace.AllocationLifetime.Persistent, dace.AllocationLifetime.SDFG])
@pytest.mark.parametrize("dtype", [dace.float64, dace.complex128])
def test_a_reducing_map_stays_balanced(schedule, lifetime, dtype):
    """The entry declares an alias, an OpenMP reduction or a register: the exit answers as the entry did."""
    sdfg = dace.SDFG("reducing_map_braces")
    sdfg.add_array("A", [20], dtype)
    sdfg.add_array("B", [4], dtype)
    sdfg.add_transient("total", [4], dtype, lifetime=lifetime)
    state = sdfg.add_state()
    total = state.add_access("total")
    total.setzero = True
    state.add_mapped_tasklet(
        "sum",
        dict(i="0:20"),
        dict(a=dace.Memlet("A[i]")),
        "t = a",
        dict(t=dace.Memlet("total[1]", wcr="lambda x, y: x + y")),
        schedule=schedule,
        external_edges=True,
        output_nodes={"total": total},
    )
    state.add_nedge(total, state.add_write("B"), dace.Memlet("total[0:4]"))
    sdfg.validate()
    with set_temporary("compiler", "cpu", "implementation", value="experimental_readable"):
        code = sdfg.generate_code()[0].clean_code
    assert _balance(code) == 0
    assert "Indentation failure" not in code


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_sibling_maps_in_one_state_stay_balanced(implementation):
    """Two maps in one state: the second must not inherit the first's brace record."""
    sdfg = dace.SDFG(f"siblings_{implementation}")
    sdfg.add_array("A", [20], dace.float64)
    sdfg.add_array("B", [20], dace.float64)
    sdfg.add_array("C", [20], dace.float64)
    state = sdfg.add_state()
    state.add_mapped_tasklet(
        "m1", dict(i="0:20"), dict(a=dace.Memlet("A[i]")), "b = a + 1", dict(b=dace.Memlet("B[i]")), external_edges=True
    )
    state.add_mapped_tasklet(
        "m2", dict(i="0:20"), dict(b=dace.Memlet("B[i]")), "c = b * 2", dict(c=dace.Memlet("C[i]")), external_edges=True
    )

    with set_temporary("compiler", "cpu", "implementation", value=implementation):
        code = sdfg.generate_code()[0].clean_code
    assert _balance(code) == 0
    assert "Indentation failure" not in code


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_map_compiles_and_runs(implementation):
    """The balance check above is structural; this one proves the emitted code is real C++."""
    rng = np.random.default_rng(42)
    with set_temporary("compiler", "cpu", "implementation", value=implementation):
        csdfg = _map_sdfg(f"runs_{implementation}").compile()
    A = rng.random(20)
    B = np.zeros(20)
    csdfg(A=A, B=B)
    assert np.allclose(B, A + 1)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
