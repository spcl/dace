# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Loop-carried transient reads that are guarded on the first iteration.

A transient written unconditionally at the tail of a loop body and read under a
guard that provably excludes the first iteration is defined on every read that
executes (the previous iteration's covering write). Validation must stay silent
for that pattern only: unguarded reads, unknown loop starts, conditional or
partial writes, views and references must keep warning (or raising).
"""

import warnings

import numpy as np
import pytest

import dace
from dace.sdfg import nodes as nd
from dace.sdfg import validation


def uninitialized_messages(sdfg):
    """Uninitialized-transient warnings recorded from one validation pass."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sdfg.validate()
    return [str(w.message) for w in caught if "uninitialized transient" in str(w.message)]


def build_sdfg(program):
    """Frontend SDFG without simplify (build warnings are not the subject here)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return program.to_sdfg(simplify=False)


def validate_strict(sdfg):
    """Validation with warnings as errors: must not raise for an exempted read."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sdfg.validate()


@dace.program
def guarded_carried(out: dace.float64[17]):
    tmp = dace.define_local([8], dtype=dace.float64)
    for i in range(15, 33):
        if i > 15:
            out[i - 16] = tmp[2] * 2.0
        for j in range(8):
            tmp[j] = i * 10 + j


@dace.program
def unguarded_carried(out: dace.float64[17]):
    tmp = dace.define_local([8], dtype=dace.float64)
    for i in range(15, 33):
        out[i - 16] = tmp[2] * 2.0
        for j in range(8):
            tmp[j] = i * 10 + j


@dace.program
def guard_holds_on_first_trip(out: dace.float64[17]):
    tmp = dace.define_local([8], dtype=dace.float64)
    for i in range(16, 33):
        if i > 15:
            out[i - 16] = tmp[2] * 2.0
        for j in range(8):
            tmp[j] = i * 10 + j


@dace.program
def unknown_start_carried(out: dace.float64[17], n: dace.int64):
    tmp = dace.define_local([8], dtype=dace.float64)
    for i in range(n, 33):
        if i > 15:
            out[i - 16] = tmp[2] * 2.0
        for j in range(8):
            tmp[j] = i * 10 + j


@dace.program
def conditional_write_carried(out: dace.float64[17]):
    tmp = dace.define_local([8], dtype=dace.float64)
    for i in range(15, 33):
        if i > 15:
            out[i - 16] = tmp[2] * 2.0
        if i < 32:
            for j in range(8):
                tmp[j] = i * 10 + j


@dace.program
def partial_write_carried(out: dace.float64[17]):
    tmp = dace.define_local([8], dtype=dace.float64)
    for i in range(15, 33):
        if i > 15:
            out[i - 16] = tmp[2] * 2.0
        for j in range(2):
            tmp[j] = i * 10 + j


@dace.program
def nested_sweep_carried(out: dace.float64[8]):
    tmp = dace.define_local([8], dtype=dace.float64)
    for i in range(15, 33):
        if i > 15:
            for j in range(8):
                out[j] = tmp[j] * 2.0
        for k in range(8):
            tmp[k] = i * 10 + k


@dace.program
def view_carried(out: dace.float64[17]):
    tmp = dace.define_local([8], dtype=dace.float64)
    for i in range(15, 33):
        if i > 15:
            v = tmp[0:4]
            out[i - 16] = v[2] * 2.0
        for j in range(8):
            tmp[j] = i * 10 + j


def test_guarded_loop_carried_transient_validates_without_warning():
    sdfg = build_sdfg(guarded_carried)
    assert uninitialized_messages(sdfg) == []
    validate_strict(sdfg)


def test_guarded_loop_carried_transient_numeric():
    out = np.empty(17, dtype=np.float64)
    guarded_carried(out)
    expected = np.array([(i - 1) * 10 + 2 for i in range(16, 33)], dtype=np.float64) * 2.0
    np.testing.assert_array_equal(out, expected)


def test_nested_sweep_loop_carried_transient_validates_and_runs():
    sdfg = build_sdfg(nested_sweep_carried)
    assert uninitialized_messages(sdfg) == []
    validate_strict(sdfg)
    out = np.empty(8, dtype=np.float64)
    nested_sweep_carried(out)
    expected = np.array([2.0 * (31 * 10 + j) for j in range(8)], dtype=np.float64)
    np.testing.assert_array_equal(out, expected)


def test_unguarded_loop_carried_read_still_warns():
    sdfg = build_sdfg(unguarded_carried)
    messages = uninitialized_messages(sdfg)
    assert len(messages) == 1 and '"tmp"' in messages[0]


def test_guard_holding_on_first_trip_still_warns():
    sdfg = build_sdfg(guard_holds_on_first_trip)
    messages = uninitialized_messages(sdfg)
    assert len(messages) == 1 and '"tmp"' in messages[0]


def test_unknown_loop_start_still_warns():
    sdfg = build_sdfg(unknown_start_carried)
    messages = uninitialized_messages(sdfg)
    assert len(messages) == 1 and '"tmp"' in messages[0]


def test_conditional_write_still_warns():
    sdfg = build_sdfg(conditional_write_carried)
    messages = uninitialized_messages(sdfg)
    assert len(messages) == 1 and '"tmp"' in messages[0]


def test_partial_write_still_warns():
    sdfg = build_sdfg(partial_write_carried)
    messages = uninitialized_messages(sdfg)
    assert len(messages) == 1 and '"tmp"' in messages[0]


def test_view_carried_read_still_warns():
    sdfg = build_sdfg(view_carried)
    messages = uninitialized_messages(sdfg)
    assert len(messages) == 1 and "uninitialized transient" in messages[0]


def test_unset_reference_still_raises_and_is_not_exempted():
    sdfg = dace.SDFG("unset_reference")
    sdfg.add_reference("ref", [20], dace.float64)
    state = sdfg.add_state()
    tasklet = state.add_tasklet("doit", {"a"}, {"b"}, "b = a + 1")
    read = state.add_read("ref")
    state.add_edge(read, None, tasklet, "a", dace.Memlet("ref[0]"))
    state.add_edge(tasklet, "b", state.add_write("ref"), None, dace.Memlet("ref[1]"))
    assert validation.loop_carried_transient_is_defined(sdfg, state, read, {}) is False
    with pytest.raises(validation.InvalidSDFGNodeError):
        sdfg.validate()


def test_exemption_helper_refuses_plain_uninitialized_read():
    sdfg = build_sdfg(unguarded_carried)
    for state in sdfg.states():
        for node in state.nodes():
            if isinstance(node, nd.AccessNode) and node.data == "tmp" and state.in_degree(node) == 0:
                assert validation.loop_carried_transient_is_defined(sdfg, state, node, {}) is False
                return
    raise AssertionError("unguarded tmp read node not found")


@pytest.mark.integration
def test_cloudsc_sdfg_validates_strict():
    """CloudSC's guarded, loop-carried ``zqxnm1`` read must validate warning-free."""
    from tests.corpus.cloudsc.generate_data_for_cloudsc import build_cloudsc_sdfg

    sdfg = build_cloudsc_sdfg(simplify=True)
    validate_strict(sdfg)
