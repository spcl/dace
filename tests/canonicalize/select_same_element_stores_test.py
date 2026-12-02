# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""An if/else-if chain whose arms all store one element is one select (ICON's CFL clip of ``z_w_con_c``):
``z[c] = A if c1 else (B if c2 else z[c])``, the old value kept when no arm runs."""

import numpy as np

import dace
from dace.sdfg.state import ConditionalBlock
from dace.transformation.passes.canonicalize.select_same_element_stores import SelectSameElementStores
from tests.codegen.cpf.conftest import assert_matches

NC = dace.symbol("NC")


@dace.program
def clip_chain(z: dace.float64[NC], dd: dace.float64[NC], dtime: dace.float64):
    for c in range(NC):
        vcfl = z[c] * dtime / dd[c]
        if vcfl < -0.85:
            z[c] = -0.85 * dd[c] / dtime
        elif vcfl > 0.85:
            z[c] = 0.85 * dd[c] / dtime


def test_an_if_else_if_chain_storing_one_element_is_one_select():
    sdfg = clip_chain.to_sdfg(simplify=True)
    sdfg.name = "guarded_clip_chain"
    assert SelectSameElementStores().apply_pass(sdfg, {}) == 1
    assert not any(isinstance(b, ConditionalBlock) for b in sdfg.all_control_flow_blocks()), sdfg
    rng = np.random.default_rng(2)
    z, dd = 3.0 * rng.normal(size=64), rng.random(64) + 0.5
    got = z.copy()
    sdfg(z=got, dd=dd, dtime=2.0, NC=64)
    vcfl = z * 2.0 / dd
    want = np.where(vcfl < -0.85, -0.85 * dd / 2.0, np.where(vcfl > 0.85, 0.85 * dd / 2.0, z))
    assert_matches({"z": want}, {"z": got})


@dace.program
def guarded_store(z: dace.float64[NC], g: dace.bool_[NC]):
    for c in range(NC):
        if g[c]:
            z[c] = 1.0


def test_a_lone_guarded_store_is_left_to_the_masked_lifts():
    sdfg = guarded_store.to_sdfg(simplify=True)
    assert SelectSameElementStores().apply_pass(sdfg, {}) is None


@dace.program
def abs_and_square(a: dace.float64[NC], out: dace.float64[NC], sq: dace.float64[NC]):
    for i in dace.map[0:NC]:
        if a[i] > 0:
            out[i] = a[i]
            sq[i] = a[i] * a[i]
        else:
            out[i] = -a[i]
            sq[i] = 0.0


def test_an_if_else_whose_arm_copies_the_element_is_a_select_after_canonicalize():
    # Reproducer: the copy tasklet of ``out[i] = a[i]`` was gone by the select pass (an arm without a tasklet), and
    # the two-store arms split into one chain per element only after it ran: the map body stayed a nested SDFG
    # holding two conditional blocks
    from dace.sdfg import nodes
    from dace.transformation.passes.canonicalize.pipeline import canonicalize

    sdfg = abs_and_square.to_sdfg(simplify=True)
    sdfg.name = "select_abs_and_square"
    canonicalize(sdfg, target="cpu")
    assert not any(isinstance(b, ConditionalBlock) for b in sdfg.all_control_flow_blocks(recursive=True)), sdfg
    assert not any(isinstance(n, nodes.NestedSDFG) for n, parent in sdfg.all_nodes_recursive())
    rng = np.random.default_rng(3)
    a = rng.normal(size=64)
    out, sq = np.zeros(64), np.zeros(64)
    sdfg(a=a, out=out, sq=sq, NC=64)
    assert_matches({"out": np.abs(a), "sq": np.where(a > 0, a * a, 0.0)}, {"out": out, "sq": sq})


K = dace.symbol("K")


@dace.program
def stride_pick(a: dace.float64[NC], b: dace.float64[NC], c: dace.float64[NC]):
    for i in dace.map[0:NC]:
        if (i % K) == 0:
            a[i] = b[i] * 2.0
        else:
            a[i] = c[i]


@dace.program
def guarded_next(a: dace.float64[NC], b: dace.float64[NC], c: dace.float64[NC]):
    for i in dace.map[0:NC]:
        if i < NC - 1:
            a[i] = b[i + 1]
        else:
            a[i] = c[i]


def select_form(prog: dace.frontend.python.parser.DaceProgram) -> dace.SDFG:
    from dace.transformation.passes.canonicalize.pipeline import canonicalize

    sdfg = prog.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    return sdfg


def test_an_if_else_on_the_map_index_reading_in_range_is_a_select():
    """Reproducer: ``b[i]`` is indexed by the tested ``i``, so the chain was taken for one whose guard keeps the read
    in range, though ``map[0:NC]`` alone does; the body stayed a nested SDFG holding the branch."""
    from dace.sdfg import nodes

    sdfg = select_form(stride_pick)
    assert not any(isinstance(b, ConditionalBlock) for b in sdfg.all_control_flow_blocks(recursive=True)), sdfg
    assert not any(isinstance(n, nodes.NestedSDFG) for n, parent in sdfg.all_nodes_recursive())
    rng = np.random.default_rng(4)
    b, c = rng.normal(size=30), rng.normal(size=30)
    a = np.zeros(30)
    sdfg(a=a, b=b, c=c, NC=30, K=4)
    assert_matches({"a": np.where(np.arange(30) % 4 == 0, 2.0 * b, c)}, {"a": a})


def test_an_if_else_whose_guard_keeps_a_read_in_range_stays_a_branch():
    sdfg = select_form(guarded_next)
    assert any(isinstance(b, ConditionalBlock) for b in sdfg.all_control_flow_blocks(recursive=True)), sdfg
    rng = np.random.default_rng(5)
    b, c = rng.normal(size=30), rng.normal(size=30)
    a = np.zeros(30)
    sdfg(a=a, b=b, c=c, NC=30)
    assert_matches({"a": np.append(b[1:], c[-1])}, {"a": a})


@dace.program
def arms_store_apart(
    a: dace.float64[NC], b: dace.float64[NC], c: dace.float64[NC], d: dace.float64[NC], e: dace.float64[NC]
):
    for i in range(NC):
        if c[i] < 0.0:
            b[i] = a[i] + d[i] * d[i]
        else:
            a[i] = c[i] + d[i] * e[i]


@dace.program
def arm_recurs_on_its_store(a: dace.float64[NC], b: dace.float64[NC], c: dace.float64[NC]):
    for i in range(1, NC):
        if c[i] < 0.0:
            b[i] = b[i - 1] + 1.0
        else:
            a[i] = c[i]


def test_an_if_else_storing_different_arrays_is_one_map_of_selects():
    """Reproducer (tsvc s1161, s253): the arms store ``b[i]`` and ``a[i]``, so the chain was refused as not one
    element; statement distribution then split it into two guarded maps, each a nested SDFG loading ``c[i]``, that
    never fused. Owner ruling 12-02: one map, each arm a masked store (the old value where it does not run)."""
    from dace.sdfg import nodes

    sdfg = select_form(arms_store_apart)
    assert not any(isinstance(n, nodes.NestedSDFG) for n, parent in sdfg.all_nodes_recursive())
    assert sum(isinstance(n, nodes.MapEntry) for n, parent in sdfg.all_nodes_recursive()) == 1
    rng = np.random.default_rng(6)
    a, c, d, e = (rng.normal(size=40) for index in range(4))
    b = rng.normal(size=40)
    expected_a, expected_b = a.copy(), b.copy()
    negative = c < 0.0
    expected_b[negative] = a[negative] + d[negative] ** 2
    expected_a[~negative] = c[~negative] + d[~negative] * e[~negative]
    sdfg(a=a, b=b, c=c, d=d, e=e, NC=40)
    assert_matches({"a": expected_a, "b": expected_b}, {"a": a, "b": b})


def test_an_arm_reading_its_own_store_keeps_the_branch():
    sdfg = select_form(arm_recurs_on_its_store)
    rng = np.random.default_rng(7)
    a, b, c = rng.normal(size=30), rng.normal(size=30), rng.normal(size=30)
    expected_a, expected_b = a.copy(), b.copy()
    for i in range(1, 30):
        if c[i] < 0.0:
            expected_b[i] = expected_b[i - 1] + 1.0
        else:
            expected_a[i] = c[i]
    sdfg(a=a, b=b, c=c, NC=30)
    assert_matches({"a": expected_a, "b": expected_b}, {"a": a, "b": b})


if __name__ == "__main__":
    test_an_if_else_if_chain_storing_one_element_is_one_select()
    test_a_lone_guarded_store_is_left_to_the_masked_lifts()
    test_an_if_else_whose_arm_copies_the_element_is_a_select_after_canonicalize()
    test_an_if_else_on_the_map_index_reading_in_range_is_a_select()
    test_an_if_else_whose_guard_keeps_a_read_in_range_stays_a_branch()
    test_an_if_else_storing_different_arrays_is_one_map_of_selects()
    test_an_arm_reading_its_own_store_keeps_the_branch()
