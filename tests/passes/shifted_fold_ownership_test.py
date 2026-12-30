# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``a[j] += ...`` beside ``a[j + 1] += ...``: each fold is distinct per iteration of ``j``, and two threads still meet."""

import numpy as np
import pytest

import dace
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.cpu_specialization.decide_cpu_parallel_axes import mark_segment_folds_nonatomic
from dace.transformation.passes.finalize.finalize import finalize_for_target
from dace.transformation.passes.gpu_specialization.owner_axes_to_threads import owner_axes

N = dace.symbol("N", dtype=dace.int64)
K = dace.symbol("K", dtype=dace.int64)


@dace.program
def shifted_folds(x: dace.float64[K, N], b: dace.float64[N], a: dace.float64[N + 1]):
    for k in range(K):
        for j in dace.map[0:N]:
            b[j] = b[j] * 0.5 + x[k, j]
            a[j] += b[j]
            a[j + 1] += b[j] * 2


def test_shifted_folds_in_one_map_stay_atomic():
    sdfg = shifted_folds.to_sdfg(simplify=True)
    sdfg.name = "shifted_folds_cpu"
    canonicalize(sdfg)
    finalize_for_target(sdfg, "cpu")
    code = sdfg.generate_code()[0].clean_code
    assert "reduce_atomic" in code, code

    rng = np.random.default_rng(0)
    k, n = 40, 4096
    x, a, b = rng.random((k, n)), rng.random(n + 1), rng.random(n)
    expected_a, expected_b = a.copy(), b.copy()
    for i in range(k):
        expected_b = expected_b * 0.5 + x[i]
        expected_a[:n] += expected_b
        expected_a[1:] += 2 * expected_b
    sdfg(x=x, b=b, a=a, K=k, N=n)
    np.testing.assert_allclose(a, expected_a, rtol=1e-12)
    np.testing.assert_allclose(b, expected_b, rtol=1e-12)


@dace.program
def shifted_maps(x: dace.float64[K, N], y: dace.float64[K, N], a: dace.float64[N + 1]):
    for k in range(K):
        for j in dace.map[0:N]:
            a[j] += x[k, j]
        for j in dace.map[0:N]:
            a[j + 1] += y[k, j]


# Reproducer: canonicalize raised "Leftover nodes in queue" from the range-private scatter's pre-pass, and the stripes
# of the two maps folded without atomics, so neighbouring threads lost updates
def test_two_maps_folding_shifted_positions_stay_atomic():
    sdfg = shifted_maps.to_sdfg(simplify=True)
    sdfg.name = "shifted_maps_cpu"
    canonicalize(sdfg)
    finalize_for_target(sdfg, "cpu")
    code = sdfg.generate_code()[0].clean_code
    assert "reduce_atomic" in code, code

    rng = np.random.default_rng(0)
    k, n = 40, 4096
    x, y, a = rng.random((k, n)), rng.random((k, n)), rng.random(n + 1)
    expected = a.copy()
    expected[:n] += x.sum(axis=0)
    expected[1:] += y.sum(axis=0)
    sdfg(x=x, y=y, a=a, K=k, N=n)
    np.testing.assert_allclose(a, expected, rtol=1e-12)


def fold_kernel(offset: int) -> tuple[dace.SDFGState, dace.nodes.MapEntry]:
    """A kernel over ``(k, j)`` folding into ``a[j]`` and ``a[j + offset]``."""
    sdfg = dace.SDFG(f"fold_kernel_{offset}")
    sdfg.add_array("x", [K, N], dace.float64)
    sdfg.add_array("a", [N + 1], dace.float64)
    state = sdfg.add_state()
    state.add_mapped_tasklet(
        "fold",
        {"k": "0:K", "j": "0:N"},
        {"v": dace.Memlet("x[k, j]")},
        "p = v\nq = v",
        {
            "p": dace.Memlet("a[j]", wcr="lambda s, t: s + t"),
            "q": dace.Memlet(f"a[j + {offset}]", wcr="lambda s, t: s + t"),
        },
        external_edges=True,
    )
    return state, next(n for n in state.nodes() if isinstance(n, dace.nodes.MapEntry))


def test_a_kernel_with_shifted_folds_has_no_owner_axis():
    assert owner_axes(*fold_kernel(1)) is None


def test_a_kernel_folding_twice_into_one_element_keeps_its_owner_axis():
    found = owner_axes(*fold_kernel(0))
    assert found is not None and found[0] == {"j"}


@pytest.mark.parametrize("offset", [0, 1])
def test_folds_of_a_nested_body_drop_their_atomics_only_at_one_position(offset):
    """A nested body of a map over ``j`` folding into ``a[j]`` and ``a[j + offset]``: each is injective in ``j``."""
    sdfg = dace.SDFG(f"nested_folds_{offset}")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [N + 1], dace.float64)
    state = sdfg.add_state()
    inner = dace.SDFG("body")
    for name in ("N", "j"):
        inner.add_symbol(name, dace.int64)
    inner.add_array("o", [N + 1], dace.float64)
    inner_state = inner.add_state()
    for index in ("j", f"j + {offset}"):
        task = inner_state.add_tasklet("f", {}, {"r"}, "r = 1.0")
        memlet = dace.Memlet(f"o[{index}]", wcr="lambda s, t: s + t")
        inner_state.add_edge(task, "r", inner_state.add_write("o"), None, memlet)
    entry, exit_node = state.add_map("cols", {"j": "0:N"}, schedule=dace.ScheduleType.CPU_Multicore)
    body = state.add_nested_sdfg(inner, {}, {"o"}, symbol_mapping={"j": "j", "N": "N"})
    state.add_nedge(entry, body, dace.Memlet())
    memlet = dace.Memlet("a[0:N + 1]", wcr="lambda s, t: s + t")
    state.add_memlet_path(body, exit_node, state.add_write("a"), src_conn="o", memlet=memlet)
    sdfg.validate()
    mark_segment_folds_nonatomic(state, entry)
    marks = [e.data.wcr_nonatomic for e in inner_state.edges()]
    assert marks == [offset == 0] * 2, marks


@pytest.mark.parametrize("offset", [0, 1])
def test_bodies_with_a_symbol_of_the_same_name_fold_at_the_positions_they_are_given(offset):
    """Two nested bodies both fold into ``a[k]``, their own ``k`` being ``j`` in one and ``j + offset`` in the other."""
    sdfg = dace.SDFG(f"named_folds_{offset}")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [N + 1], dace.float64)
    state = sdfg.add_state()
    body = dace.SDFG("body")
    body.add_array("a", [N + 1], dace.float64)
    body.add_symbol("j", dace.int64)
    body.add_symbol("N", dace.int64)
    body_state = body.add_state()
    add = "lambda s, t: s + t"
    for position in ("j", f"j + {offset}"):
        leaf = dace.SDFG("leaf")
        leaf.add_array("a", [N + 1], dace.float64)
        leaf.add_symbol("k", dace.int64)
        leaf.add_symbol("N", dace.int64)
        leaf_state = leaf.add_state()
        task = leaf_state.add_tasklet("f", {}, {"r"}, "r = 1.0")
        leaf_state.add_edge(task, "r", leaf_state.add_write("a"), None, dace.Memlet("a[k]", wcr=add))
        node = body_state.add_nested_sdfg(leaf, {}, {"a"}, symbol_mapping={"k": position, "N": "N"})
        memlet = dace.Memlet(f"a[{position}]", wcr=add)
        body_state.add_edge(node, "a", body_state.add_write("a"), None, memlet)
    entry, exit_node = state.add_map("cols", {"j": "0:N"}, schedule=dace.ScheduleType.CPU_Multicore)
    node = state.add_nested_sdfg(body, {}, {"a"}, symbol_mapping={"j": "j", "N": "N"})
    state.add_nedge(entry, node, dace.Memlet())
    memlet = dace.Memlet("a[0:N + 1]", wcr=add)
    state.add_memlet_path(node, exit_node, state.add_write("a"), src_conn="a", memlet=memlet)
    sdfg.validate()
    mark_segment_folds_nonatomic(state, entry)
    marks = [e.data.wcr_nonatomic for nested in body.all_sdfgs_recursive() for s in nested.states() for e in s.edges()]
    assert marks == [offset == 0] * 4, marks
