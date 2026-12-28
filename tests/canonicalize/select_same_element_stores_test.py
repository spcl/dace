# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""An if/else-if chain whose arms all store one element is one select (ICON's CFL clip of ``z_w_con_c``):
``z[c] = A if c1 else (B if c2 else z[c])``, the old value kept when no arm runs."""

import numpy as np

import dace
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion
from dace.transformation.passes.canonicalize.guards import NormalizeGuards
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
    assert NormalizeGuards().if_convert(sdfg) == 1
    assert not any(isinstance(b, ConditionalBlock) for b in sdfg.all_control_flow_blocks()), sdfg
    rng = np.random.default_rng(2)
    z, dd = 3.0 * rng.normal(size=64), rng.random(64) + 0.5
    got = z.copy()
    sdfg(z=got, dd=dd, dtime=2.0, NC=64)
    vcfl = z * 2.0 / dd
    want = np.where(vcfl < -0.85, -0.85 * dd / 2.0, np.where(vcfl > 0.85, 0.85 * dd / 2.0, z))
    assert_matches({"z": want}, {"z": got})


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


def scalar_copy_chain() -> dace.SDFG:
    sdfg = dace.SDFG("select_scalar_copy_chain")
    sdfg.add_array("x", [1], dace.float64)
    sdfg.add_array("y", [1], dace.float64)
    sdfg.add_scalar("df", dace.float64, transient=True)
    sdfg.add_scalar("e", dace.float64, transient=True)
    sdfg.add_symbol("n", dace.int64)
    first = sdfg.add_state("double_x", is_start_block=True)
    twice = first.add_tasklet("twice", {"v": None}, {"o": None}, "o = 2.0 * v")
    first.add_edge(first.add_read("x"), None, twice, "v", dace.Memlet("x[0]"))
    first.add_edge(twice, "o", first.add_write("df"), None, dace.Memlet("df[0]"))
    chain = ConditionalBlock("pick")
    sdfg.add_node(chain)
    sdfg.add_edge(first, chain, dace.InterstateEdge())
    copy_arm = ControlFlowRegion("copy_arm", sdfg=sdfg)
    copy_state = copy_arm.add_state("copy_df", is_start_block=True)
    # The memlet names the destination only: the copy reads the same subset of ``df``
    copy_state.add_nedge(copy_state.add_read("df"), copy_state.add_write("e"), dace.Memlet("e[0]"))
    chain.add_branch(CodeBlock("n > 0"), copy_arm)
    fill_arm = ControlFlowRegion("fill_arm", sdfg=sdfg)
    fill_state = fill_arm.add_state("fill_e", is_start_block=True)
    fill = fill_state.add_tasklet("fill", {}, {"o": None}, "o = -1.0")
    fill_state.add_edge(fill, "o", fill_state.add_write("e"), None, dace.Memlet("e[0]"))
    chain.add_branch(None, fill_arm)
    last = sdfg.add_state("store_y")
    sdfg.add_edge(chain, last, dace.InterstateEdge())
    last.add_nedge(last.add_read("e"), last.add_write("y"), dace.Memlet("y[0]"))
    return sdfg


def test_an_arm_copying_a_scalar_through_a_destination_memlet_is_a_select():
    # Reproducer (E1 canon, distribution_search): the copy ``df -> e`` names only ``e``, so its source subset is
    # None and the pass raised AttributeError reading its size
    sdfg = scalar_copy_chain()
    sdfg.validate()
    assert NormalizeGuards().if_convert(sdfg) == 1
    assert not any(isinstance(b, ConditionalBlock) for b in sdfg.all_control_flow_blocks()), sdfg
    for n, want in ((1, 6.0), (0, -1.0)):
        y = np.zeros(1)
        sdfg(x=np.array([3.0]), y=y, n=n)
        assert_matches({"y": np.array([want])}, {"y": y})


@dace.program
def two_demoted_guards(
    a: dace.float64[NC],
    b: dace.float64[NC],
    c: dace.float64[NC],
    d: dace.float64[NC],
    g_arr: dace.float64[NC],
    h_arr: dace.float64[NC],
):
    for i in range(NC):
        lo = g_arr[i]
        hi = h_arr[i]
        if lo < 0.0:
            b[i] = a[i] + d[i] * d[i]
        elif hi > 0.0:
            a[i] = c[i] + d[i] * d[i]


def test_two_demoted_guards_wire_connectors_in_sorted_order():
    """The demoted guards of one chain wire in sorted order: ``demoted_guards`` iterated the plain ``tested``
    set, so two guards wired their connectors in a hash-seed dependent order (a private probe read a
    different key order per seed). A select's input connectors are the mapping's value order."""
    from dace.sdfg import nodes

    sdfg = select_form(two_demoted_guards)
    selects = [
        n for n, parent in sdfg.all_nodes_recursive() if isinstance(n, nodes.Tasklet) and n.label.startswith("select_")
    ]
    assert selects, sdfg
    for select in selects:
        wired = [str(conn) for conn in select.in_connectors if str(conn).startswith("_in_")]
        assert wired == ["_in_hi", "_in_lo"], wired
    rng = np.random.default_rng(8)
    a, c, d, g_arr, h_arr = (rng.normal(size=48) for index in range(5))
    b = rng.normal(size=48)
    negative, other = g_arr < 0.0, (~(g_arr < 0.0)) & (h_arr > 0.0)
    expected_a, expected_b = a.copy(), b.copy()
    expected_b[negative] = a[negative] + d[negative] ** 2
    expected_a[other] = c[other] + d[other] ** 2
    sdfg(a=a, b=b, c=c, d=d, g_arr=g_arr, h_arr=h_arr, NC=48)
    assert_matches({"a": expected_a, "b": expected_b}, {"a": a, "b": b})


@dace.program
def late_guard(a: dace.float64[NC], b: dace.float64[NC], c: dace.float64[NC], d: dace.float64[NC], e: dace.float64[NC]):
    g = 0.0
    for i in range(NC):
        if g < 0.0:
            b[i] = a[i] + d[i] * d[i]
        else:
            a[i] = c[i] + d[i] * e[i]
        g = c[i]


def test_a_guard_written_after_the_conditional_keeps_the_branch():
    """A guard whose only write follows the conditional is not fresh per iteration: the existential loop-wide
    write scan accepted it anyway, so the conversion wired a read of a not-yet-written scalar. The branch
    stays and no select carries a guard connector."""
    from dace.sdfg import nodes

    sdfg = select_form(late_guard)
    assert any(isinstance(b, ConditionalBlock) for b in sdfg.all_control_flow_blocks(recursive=True)), sdfg
    assert not any(
        isinstance(n, nodes.Tasklet) and any(str(conn).startswith("_in_") for conn in n.in_connectors)
        for n, parent in sdfg.all_nodes_recursive()
    ), sdfg
    rng = np.random.default_rng(9)
    a, c, d, e = (rng.normal(size=40) for index in range(4))
    b = rng.normal(size=40)
    expected_a, expected_b = a.copy(), b.copy()
    g = 0.0
    for i in range(40):
        if g < 0.0:
            expected_b[i] = expected_a[i] + d[i] * d[i]
        else:
            expected_a[i] = c[i] + d[i] * e[i]
        g = c[i]
    sdfg(a=a, b=b, c=c, d=d, e=e, NC=40)
    assert_matches({"a": expected_a, "b": expected_b}, {"a": a, "b": b})


@dace.program
def one_path_guard(
    a: dace.float64[NC],
    b: dace.float64[NC],
    c: dace.float64[NC],
    d: dace.float64[NC],
    e: dace.float64[NC],
    f: dace.float64[NC],
):
    g = -1.0
    for i in range(NC):
        if f[i] > 0.5:
            g = c[i]
        if g < 0.0:
            b[i] = a[i] + d[i] * d[i]
        else:
            a[i] = c[i] + d[i] * e[i]


def test_a_guard_written_on_one_path_only_keeps_the_branch():
    """A guard written on one branch of an earlier conditional is not fresh on every path: the conversion
    declined, so no select carries a guard connector and the guarded read stays conditional."""
    from dace.sdfg import nodes

    sdfg = select_form(one_path_guard)
    assert not any(
        isinstance(n, nodes.Tasklet) and any(str(conn).startswith("_in_") for conn in n.in_connectors)
        for n, parent in sdfg.all_nodes_recursive()
    ), sdfg
    rng = np.random.default_rng(10)
    a, c, d, e, f = (rng.normal(size=40) for index in range(5))
    b = rng.normal(size=40)
    expected_a, expected_b = a.copy(), b.copy()
    g = -1.0
    for i in range(40):
        if f[i] > 0.5:
            g = c[i]
        if g < 0.0:
            expected_b[i] = expected_a[i] + d[i] * d[i]
        else:
            expected_a[i] = c[i] + d[i] * e[i]
    sdfg(a=a, b=b, c=c, d=d, e=e, f=f, NC=40)
    assert_matches({"a": expected_a, "b": expected_b}, {"a": a, "b": b})


def test_an_arm_reducing_over_a_map_keeps_its_map_whole():
    """QE vexx: the arm was copied node by node, so the entry and exit of its map no longer shared their map."""
    sdfg = dace.SDFG("select_of_reduced_arms")
    sdfg.add_array("a", [3], dace.float64)
    sdfg.add_array("out", [1], dace.float64)
    sdfg.add_symbol("c", dace.int64)
    block = ConditionalBlock("pick")
    sdfg.add_node(block, is_start_block=True)
    for condition, factor in (("c > 0", 2), (None, 3)):
        name = f"sum_{factor}"
        sdfg.add_scalar(name, dace.float64, transient=True)
        arm = ControlFlowRegion(f"arm_{factor}")
        block.add_branch(None if condition is None else CodeBlock(condition), arm)
        state = arm.add_state(is_start_block=True)
        total = state.add_access(name)
        total.setzero = True
        state.add_mapped_tasklet(
            "scale",
            {"k": "0:3"},
            {"x": dace.Memlet("a[k]")},
            f"y = x * {factor}",
            {"y": dace.Memlet(f"{name}[0]", wcr="lambda p, q: p + q")},
            output_nodes={name: total},
            external_edges=True,
        )
        state.add_nedge(total, state.add_write("out"), dace.Memlet("out[0]"))
    sdfg.validate()

    assert NormalizeGuards().if_convert(sdfg) == 1

    sdfg.validate()
    for c, factor in ((1, 2), (0, 3)):
        a, out = np.arange(1.0, 4.0), np.zeros(1)
        sdfg(a=a, out=out, c=c)
        assert_matches({"out": np.array([6.0 * factor])}, {"out": out})


@dace.program
def far_read(a: dace.float64[NC], b: dace.float64[NC], m: dace.int32[NC]):
    for i in dace.map[0:NC]:
        if m[i] > 0:
            b[i] = a[i + K] * 2.0
        else:
            b[i] = a[i] * 3.0


# Reproducer (never remove): a guard on data hid an out-of-bounds read the select made every time (canonicalize review)
def test_an_arm_read_the_guard_alone_keeps_in_bounds_stays_guarded():
    sdfg = far_read.to_sdfg(simplify=True)
    assert NormalizeGuards().if_convert(sdfg) == 0
    a, b = np.arange(64.0), np.zeros(64)
    sdfg(a=a, b=b, m=np.zeros(64, np.int32), NC=64, K=10**8)
    assert_matches({"b": a * 3.0}, {"b": b})


if __name__ == "__main__":
    test_an_if_else_if_chain_storing_one_element_is_one_select()
    test_an_if_else_whose_arm_copies_the_element_is_a_select_after_canonicalize()
    test_an_if_else_on_the_map_index_reading_in_range_is_a_select()
    test_an_if_else_whose_guard_keeps_a_read_in_range_stays_a_branch()
    test_an_if_else_storing_different_arrays_is_one_map_of_selects()
    test_an_arm_reading_its_own_store_keeps_the_branch()
    test_an_arm_copying_a_scalar_through_a_destination_memlet_is_a_select()
    test_two_demoted_guards_wire_connectors_in_sorted_order()
    test_a_guard_written_after_the_conditional_keeps_the_branch()
    test_a_guard_written_on_one_path_only_keeps_the_branch()
    test_an_arm_reducing_over_a_map_keeps_its_map_whole()
    test_an_arm_read_the_guard_alone_keeps_in_bounds_stays_guarded()
