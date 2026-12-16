# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.

import numpy as np
import pytest

import dace
from dace import symbolic


def _arguments(**changes):
    return {"used": 1, "M": 5, "N": 8, "s": 1, "L": 8, **changes}


def test_entry_assumptions_are_enforced_on_every_call():
    sdfg = dace.SDFG("runtime_symbol_assumptions")
    sdfg.add_symbol("s", dace.int64, scale=symbolic.Scale.SMALL)
    for name in ("L", "M", "N", "used"):
        sdfg.add_symbol(name, dace.int64)
    sdfg.add_array("A", [1], dace.int64)
    state = sdfg.add_state(is_start_block=True)
    tasklet = state.add_tasklet("write", {}, {"out"}, "out = used + M + N")
    state.add_edge(tasklet, "out", state.add_write("A"), None, dace.Memlet("A[0]"))

    s, large, m, n = (symbolic.symbol(name) for name in ("s", "L", "M", "N"))
    derived = symbolic.Relation(symbolic.RelationKind.LT, s, large)
    declared = symbolic.Relation(symbolic.RelationKind.LE, m, n)
    sdfg.add_symbol_relation(declared)
    assert symbolic.ask(derived, sdfg.facts()) is symbolic.Truth.TRUE
    assert list(sdfg.symbol_repo.runtime_assumptions) == [derived]
    assert list(sdfg.symbol_repo.params.relations) == [declared]
    # s and L occur only in the scale-derived assumption, not in the dataflow.
    assert set(sdfg.arglist()) == {"A", "L", "M", "N", "s", "used"}

    compiled = sdfg.compile()
    with pytest.raises(RuntimeError, match="failed to initialize"):
        compiled.initialize(A=np.zeros(1, dtype=np.int64), **_arguments(s=9))

    A = np.zeros(1, dtype=np.int64)
    compiled(A=A, **_arguments())
    assert A[0] == 14

    with pytest.raises(ValueError) as first_failure:
        compiled(A=A, **_arguments(used=2, s=9))
    message = str(first_failure.value)
    assert "s < L" in message
    assert "s=9" in message and "L=8" in message

    with pytest.raises(ValueError) as repeated_failure:
        compiled(A=A, **_arguments(used=3, s=8, L=7))
    message = str(repeated_failure.value)
    assert "s=8" in message and "L=7" in message

    with pytest.raises(ValueError) as declared_failure:
        compiled(A=A, **_arguments(used=4, M=9))
    message = str(declared_failure.value)
    assert "M <= N" in message
    assert "M=9" in message and "N=8" in message


if __name__ == "__main__":
    test_entry_assumptions_are_enforced_on_every_call()
