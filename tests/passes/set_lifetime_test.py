# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests for ``SetLifetime`` / ``set_lifetime``."""

import numpy as np
import pytest

import dace
from dace import dtypes
from dace.sdfg import SDFG
from dace.transformation.passes.set_lifetime import SetLifetime, set_lifetime


def make_program(name: str, reassign_n: bool = False) -> SDFG:
    """``B[i] = A[i] + 1`` through a transient ``t[N]``. With ``reassign_n``, ``N`` is set on an interstate edge."""
    sdfg = SDFG(name)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", ["N"], dace.float64)
    sdfg.add_array("B", ["N"], dace.float64)
    sdfg.add_transient("t", ["N"], dace.float64)
    state = sdfg.add_state("compute", is_start_block=not reassign_n)
    state.add_mapped_tasklet(
        "inc", {"i": "0:N"}, {"a": dace.Memlet("A[i]")}, "b = a + 1", {"b": dace.Memlet("t[i]")}, external_edges=True
    )
    t_node = next(n for n in state.data_nodes() if n.data == "t")
    state.add_nedge(t_node, state.add_write("B"), dace.Memlet("t[0:N]"))
    if reassign_n:
        init = sdfg.add_state("init", is_start_block=True)
        sdfg.add_edge(init, state, dace.InterstateEdge(assignments={"N": "4"}))
    return sdfg


def test_set_lifetime_persistent_and_program():
    sut = make_program("set_lifetime_persistent_and_program")

    program_report = set_lifetime(sut, "program")
    assert program_report.changed == [(sut.label, "t")]
    assert program_report.refused == {}
    assert sut.arrays["t"].lifetime == dtypes.AllocationLifetime.SDFG

    persistent_report = set_lifetime(sut, "persistent", ["t"])
    assert persistent_report.changed == [(sut.label, "t")]
    assert sut.arrays["t"].lifetime == dtypes.AllocationLifetime.Persistent

    a = np.arange(5, dtype=np.float64)
    b = np.zeros(5, dtype=np.float64)
    sut(A=a, B=b, N=5)
    assert np.array_equal(b, a + 1)


def test_set_lifetime_refuses_shape_on_reassigned_symbol():
    sut = make_program("set_lifetime_reassigned", reassign_n=True)

    report = set_lifetime(sut, "program", ["t"])

    assert report.changed == []
    assert "'N'" in report.refused[(sut.label, "t")]
    assert "interstate edge" in report.refused[(sut.label, "t")]
    assert sut.arrays["t"].lifetime == dtypes.AllocationLifetime.Scope


def test_set_lifetime_refuses_shape_on_iterator_symbol():
    sut = make_program("set_lifetime_iterator")
    sut.add_transient("per_i", ["i + 1"], dace.float64)

    report = set_lifetime(sut, "persistent")

    assert report.changed == [(sut.label, "t")]
    assert "'i'" in report.refused[(sut.label, "per_i")]
    assert "map iterator" in report.refused[(sut.label, "per_i")]
    assert sut.arrays["per_i"].lifetime == dtypes.AllocationLifetime.Scope


def test_set_lifetime_scope_is_always_allowed():
    sut = make_program("set_lifetime_scope", reassign_n=True)
    sut.arrays["t"].lifetime = dtypes.AllocationLifetime.Persistent

    report = set_lifetime(sut, "scope", ["t"])

    assert report.changed == [(sut.label, "t")]
    assert sut.arrays["t"].lifetime == dtypes.AllocationLifetime.Scope


def test_set_lifetime_refuses_unchanged_lifetime():
    sut = make_program("set_lifetime_unchanged")

    report = set_lifetime(sut, "scope", ["t"])

    assert report.changed == []
    assert "already has lifetime" in report.refused[(sut.label, "t")]


def test_set_lifetime_refuses_argument_array():
    sut = make_program("set_lifetime_argument")

    report = set_lifetime(sut, "program", ["A"])

    assert "not transient" in report.refused[(sut.label, "A")]
    assert sut.arrays["A"].lifetime == dtypes.AllocationLifetime.Scope


def test_set_lifetime_raises_on_unknown_array():
    sut = make_program("set_lifetime_unknown")

    with pytest.raises(ValueError, match="no array named"):
        set_lifetime(sut, "program", ["missing"])


def test_set_lifetime_pass_returns_report():
    sut = make_program("set_lifetime_pass")

    report = SetLifetime("program").apply_pass(sut, {})

    assert report is not None
    assert report.changed == [(sut.label, "t")]


if __name__ == "__main__":
    test_set_lifetime_persistent_and_program()
    test_set_lifetime_refuses_shape_on_reassigned_symbol()
    test_set_lifetime_refuses_shape_on_iterator_symbol()
    test_set_lifetime_scope_is_always_allowed()
    test_set_lifetime_refuses_unchanged_lifetime()
    test_set_lifetime_refuses_argument_array()
    test_set_lifetime_raises_on_unknown_array()
    test_set_lifetime_pass_returns_report()
