# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import argparse
import copy
import os

import numpy as np
import pytest

import dace
from dace import graphlib as nx
from dace.sdfg.state import StateSubgraphView
from dace.transformation.dataflow import PruneConnectors
from dace.transformation.helpers import nest_state_subgraph


def make_sdfg():
    """Creates three SDFG nested within each other, where two input arrays and
    two output arrays are fed throughout the hierarchy. One input and one
    output are not used for anything in the innermost SDFG, and can thus be
    removed in all nestings.
    """

    n = dace.symbol("N")

    sdfg_outer = dace.SDFG("prune_connectors_test")
    sdfg_outer.set_global_code("#include <fstream>\n#include <mutex>")
    state_outer = sdfg_outer.add_state("state_outer")
    sdfg_outer.add_symbol("N", dace.int32)

    sdfg_middle = dace.SDFG("middle")
    sdfg_middle.add_symbol("N", dace.int32)
    nsdfg_middle = state_outer.add_nested_sdfg(
        sdfg_middle,
        {"read_used_middle", "read_unused_middle"},
        {"write_used_middle", "write_unused_middle"},
        name="middle",
    )
    state_middle = sdfg_middle.add_state("middle")

    entry_middle, exit_middle = state_middle.add_map("map_middle", {"i": "0:N"})

    sdfg_inner = dace.SDFG("inner")
    sdfg_inner.add_symbol("N", dace.int32)
    nsdfg_inner = state_middle.add_nested_sdfg(
        sdfg_inner, {"read_used_inner", "read_unused_inner"}, {"write_used_inner", "write_unused_inner"}, name="inner"
    )
    state_inner = sdfg_inner.add_state("inner")

    entry_inner, exit_inner = state_inner.add_map("map_inner", {"j": "0:N"})
    tasklet = state_inner.add_tasklet(
        "tasklet", {"read_tasklet"}, {"write_tasklet"}, "write_tasklet = read_tasklet + 1"
    )

    for s in ["unused", "used"]:
        # Read

        sdfg_outer.add_array(f"read_{s}", [n, n], dace.uint16)
        sdfg_outer.add_array(f"read_{s}_outer", [n, n], dace.uint16)
        sdfg_middle.add_array(f"read_{s}_middle", [n, n], dace.uint16)
        sdfg_inner.add_array(f"read_{s}_inner", [n], dace.uint16)

        read_outer = state_outer.add_read(f"read_{s}")
        read_middle = state_middle.add_read(f"read_{s}_middle")

        state_outer.add_memlet_path(
            read_outer, nsdfg_middle, dst_conn=f"read_{s}_middle", memlet=dace.Memlet(f"read_{s}[0:N, 0:N]")
        )
        state_middle.add_memlet_path(
            read_middle,
            entry_middle,
            nsdfg_inner,
            dst_conn=f"read_{s}_inner",
            memlet=dace.Memlet(f"read_{s}_middle[i, 0:N]"),
        )

        # Write

        sdfg_outer.add_array(f"write_{s}", [n, n], dace.uint16)
        sdfg_outer.add_array(f"write_{s}_outer", [n, n], dace.uint16)
        sdfg_middle.add_array(f"write_{s}_middle", [n, n], dace.uint16)
        sdfg_inner.add_array(f"write_{s}_inner", [n], dace.uint16)

        write_outer = state_outer.add_write(f"write_{s}")
        write_middle = state_middle.add_write(f"write_{s}_middle")

        state_outer.add_memlet_path(
            nsdfg_middle, write_outer, src_conn=f"write_{s}_middle", memlet=dace.Memlet(f"write_{s}[0:N, 0:N]")
        )
        state_middle.add_memlet_path(
            nsdfg_inner,
            exit_middle,
            write_middle,
            src_conn=f"write_{s}_inner",
            memlet=dace.Memlet(f"write_{s}_middle[i, 0:N]"),
        )

    read_inner = state_inner.add_read("read_used_inner")
    write_inner = state_inner.add_write("write_used_inner")

    state_inner.add_memlet_path(
        read_inner, entry_inner, tasklet, dst_conn="read_tasklet", memlet=dace.Memlet(f"read_{s}_inner[j]")
    )

    state_inner.add_memlet_path(
        tasklet, exit_inner, write_inner, src_conn="write_tasklet", memlet=dace.Memlet(f"write_{s}_inner[j]")
    )

    # Create mapped nested SDFG where the map entry and exit would be orphaned
    # by pruning the read and write, and must have nedges added to them

    isolated_read = state_outer.add_read("read_unused_outer")
    isolated_write = state_outer.add_write("write_unused_outer")
    isolated_sdfg = dace.SDFG("isolated_sdfg")
    isolated_nsdfg = state_outer.add_nested_sdfg(
        isolated_sdfg, {"read_unused_isolated"}, {"write_unused_isolated"}, name="isolated"
    )
    isolated_sdfg.add_array("read_unused_isolated", shape=(n, n), dtype=dace.uint16, transient=False)
    isolated_sdfg.add_array("write_unused_isolated", shape=(n, n), dtype=dace.uint16, transient=False)

    isolated_sdfg.add_symbol("i", dace.int32)
    isolated_nsdfg.symbol_mapping["i"] = "i"
    isolated_nsdfg.symbol_mapping["N"] = "N"
    isolated_entry, isolated_exit = state_outer.add_map("isolated", {"i": "0:N"})
    state_outer.add_memlet_path(
        isolated_read,
        isolated_entry,
        isolated_nsdfg,
        dst_conn="read_unused_isolated",
        memlet=dace.Memlet("read_unused_outer[0:N, 0:N]"),
    )
    state_outer.add_memlet_path(
        isolated_nsdfg,
        isolated_exit,
        isolated_write,
        src_conn="write_unused_isolated",
        memlet=dace.Memlet("write_unused_outer[0:N, 0:N]"),
    )
    isolated_state = isolated_sdfg.add_state("isolated")
    isolated_state.add_tasklet(
        "isolated",
        {},
        {},
        """\
static std::mutex mutex;
std::unique_lock<std::mutex> lock(mutex);
std::ofstream of("prune_connectors_test.txt", std::ofstream::app);
of << i << "\\n";""",
        language=dace.Language.CPP,
    )

    nsdfg_inner.integrate_into_parent()
    nsdfg_middle.integrate_into_parent()
    isolated_nsdfg.integrate_into_parent()

    sdfg_outer.validate()

    return sdfg_outer


def _make_read_write_sdfg(
    conforming_memlet: bool,
) -> tuple[dace.SDFG, dace.nodes.NestedSDFG]:
    """Creates an SDFG for the `test_read_write_{1, 2}` tests.

    The SDFG is rather synthetic, it has an input `in_arg` and adds to every element
    10 and stores that in array `A`, through access node `A1`. From this access node
    the data flows into a nested SDFG. However, the data is not read but overwritten,
    through a map that writes through access node `inner_A`. That access node
    then writes into container `inner_B`. Both `inner_A` and `inner_B` are outputs
    of the nested SDFG and are written back into data container `A` and `B`.

    Depending on `conforming_memlet` the memlet that copies `inner_A` into `inner_B`
    will either be associated to `inner_A` (`True`) or `inner_B` (`False`).

    Notes:
        This is most likely a bug, see [issue#1643](https://github.com/spcl/dace/issues/1643),
        however, it is the historical behaviour.
    """

    # Creating the outer SDFG.
    osdfg = dace.SDFG("Outer_sdfg")
    ostate = osdfg.add_state(is_start_block=True)

    osdfg.add_array("in_arg", dtype=dace.float64, shape=(4, 4), transient=False)
    osdfg.add_array("A", dtype=dace.float64, shape=(4, 4), transient=False)
    osdfg.add_array("B", dtype=dace.float64, shape=(4, 4), transient=False)
    in_arg, A1, A2, B = (ostate.add_access(name) for name in ["in_arg", "A", "A", "B"])

    ostate.add_mapped_tasklet(
        "producer",
        map_ranges={"i": "0:4", "j": "0:4"},
        inputs={"__in": dace.Memlet("in_arg[i, j]")},
        code="__out = __in + 10.",
        outputs={"__out": dace.Memlet("A[i, j]")},
        input_nodes={in_arg},
        output_nodes={A1},
        external_edges=True,
    )

    # Creating the inner SDFG
    isdfg = dace.SDFG("Inner_sdfg")
    istate = isdfg.add_state(is_start_block=True)

    isdfg.add_array("inner_A", dtype=dace.float64, shape=(4, 4), transient=False)
    isdfg.add_array("inner_B", dtype=dace.float64, shape=(4, 4), transient=False)
    inner_A, inner_B = (istate.add_access(name) for name in ["inner_A", "inner_B"])

    istate.add_mapped_tasklet(
        "inner_consumer",
        map_ranges={"i": "0:4", "j": "0:4"},
        inputs={},
        code="__out = 10",
        outputs={"__out": dace.Memlet("inner_A[i, j]")},
        output_nodes={inner_A},
        external_edges=True,
    )

    # Depending on to which data container this memlet is associated,
    #  the transformation will apply or it will not apply.
    if conforming_memlet:
        # Because the `data` field of the inncoming and outgoing memlet are both
        #  set to `inner_A` the read to `inner_A` will be removed and the
        #  transformation can apply.
        istate.add_nedge(
            inner_A,
            inner_B,
            dace.Memlet("inner_A[0:4, 0:4] -> [0:4, 0:4]"),
        )
    else:
        # Because the `data` filed of the involved memlets differs the read to
        #  `inner_A` will not be removed thus the transformation can not remove
        #  the incoming `inner_A`.
        istate.add_nedge(
            inner_A,
            inner_B,
            dace.Memlet("inner_B[0:4, 0:4] -> [0:4, 0:4]"),
        )

    # Add the nested SDFG
    nsdfg = ostate.add_nested_sdfg(
        sdfg=isdfg,
        inputs={"inner_A"},
        outputs={"inner_A", "inner_B"},
    )

    # Connecting the nested SDFG
    ostate.add_edge(A1, None, nsdfg, "inner_A", dace.Memlet("A[0:4, 0:4]"))
    ostate.add_edge(nsdfg, "inner_A", A2, None, dace.Memlet("A[0:4, 0:4]"))
    ostate.add_edge(nsdfg, "inner_B", B, None, dace.Memlet("B[0:4, 0:4]"))

    return osdfg, nsdfg


def test_prune_connectors(n=None):
    if n is None:
        n = 64

    sdfg = make_sdfg()

    assert sdfg.apply_transformations_repeated(PruneConnectors) == 3

    arr_in = np.zeros((n, n), dtype=np.uint16)
    arr_out = np.empty((n, n), dtype=np.uint16)

    try:
        os.remove("prune_connectors_test.txt")
    except FileNotFoundError:
        pass

    # The pruned connectors are not removed so they have to be supplied.
    sdfg(
        read_used=arr_in,
        read_unused=arr_in,
        read_used_outer=arr_in,
        read_unused_outer=arr_in,
        write_used=arr_out,
        write_unused=arr_out,
        write_used_outer=arr_out,
        write_unused_outer=arr_out,
        N=n,
    )

    assert np.allclose(arr_out, arr_in + 1)

    with open("prune_connectors_test.txt") as f:
        numbers_written = [int(line.strip()) for line in f]
    assert all(sorted(numbers_written) == np.arange(n))

    os.remove("prune_connectors_test.txt")


def test_unused_retval():
    sdfg = dace.SDFG("tester")
    sdfg.add_transient("tmp", [1], dace.float64)
    sdfg.add_array("output", [1], dace.float64)
    state = sdfg.add_state()
    nsdfg = dace.SDFG("nester")
    nsdfg.add_array("used", [1], dace.float64)
    nsdfg.add_array("__return", [1], dace.float64)
    nstate = nsdfg.add_state()
    a = nstate.add_access("used")
    nstate.add_edge(nstate.add_tasklet("do", {}, {"out"}, "out = 1"), "out", a, None, dace.Memlet("used[0]"))
    nstate.add_nedge(a, nstate.add_write("__return"), dace.Memlet("__return[0]"))
    nsnode = state.add_nested_sdfg(nsdfg, {}, {"used", "__return"})
    state.add_edge(nsnode, "used", state.add_write("output"), None, dace.Memlet("output[0]"))
    state.add_edge(nsnode, "__return", state.add_write("tmp"), None, dace.Memlet("tmp[0]"))

    # Mark nested SDFG to not be inlineable
    nsnode.no_inline = True

    sdfg.simplify()
    assert len(sdfg.arrays) == 1
    assert len(nsdfg.arrays) == 1

    a = np.random.rand(1)
    sdfg(output=a)
    assert np.allclose(a, 1)


def test_unused_retval_2():
    sdfg = dace.SDFG("tester")
    sdfg.add_transient("tmp", [2], dace.float64)
    sdfg.add_array("output", [2], dace.float64)
    state = sdfg.add_state()
    nsdfg = dace.SDFG("nester")
    nsdfg.add_array("used", [1], dace.float64)
    nsdfg.add_array("__return", [1], dace.float64)
    nstate = nsdfg.add_state()
    a = nstate.add_access("used")
    nstate.add_edge(nstate.add_tasklet("do", {}, {"out"}, "out = 1"), "out", a, None, dace.Memlet("used[0]"))
    nstate.add_nedge(a, nstate.add_write("__return"), dace.Memlet("__return[0]"))
    nsnode = state.add_nested_sdfg(nsdfg, {}, {"used", "__return"})
    me, mx = state.add_map("doit", dict(i="0:2"))
    state.add_nedge(me, nsnode, dace.Memlet())
    state.add_memlet_path(nsnode, mx, state.add_write("output"), memlet=dace.Memlet("output[i]"), src_conn="used")
    state.add_memlet_path(nsnode, mx, state.add_write("tmp"), memlet=dace.Memlet("tmp[i]"), src_conn="__return")

    nsnode.integrate_into_parent()

    # Mark nested SDFG to not be inlineable
    nsnode.no_inline = True

    sdfg.simplify()
    assert len(sdfg.arrays) == 1
    assert len(nsdfg.arrays) == 1

    a = np.random.rand(2)
    sdfg(output=a)
    assert np.allclose(a, 1)


def test_prune_connectors_with_dependencies():
    sdfg = dace.SDFG("tester")
    A, A_desc = sdfg.add_array("A", [4], dace.float64)
    B, B_desc = sdfg.add_array("B", [4], dace.float64)
    C, C_desc = sdfg.add_array("C", [4], dace.float64)
    D, D_desc = sdfg.add_array("D", [4], dace.float64)

    state = sdfg.add_state()
    a = state.add_access("A")
    b1 = state.add_access("B")
    b2 = state.add_access("B")
    c1 = state.add_access("C")
    c2 = state.add_access("C")
    d = state.add_access("D")

    _, map_entry_a, map_exit_a = state.add_mapped_tasklet(
        "a",
        map_ranges={"i": "0:4"},
        inputs={"_in": dace.Memlet(data="A", subset="i")},
        outputs={"_out": dace.Memlet(data="B", subset="i")},
        code="_out = _in + 1",
    )
    state.add_edge(a, None, map_entry_a, None, dace.Memlet(data="A", subset="0:4"))
    state.add_edge(map_exit_a, None, b1, None, dace.Memlet(data="B", subset="0:4"))

    tasklet_c, map_entry_c, map_exit_c = state.add_mapped_tasklet(
        "c",
        map_ranges={"i": "0:4"},
        inputs={"_in": dace.Memlet(data="C", subset="i")},
        outputs={"_out": dace.Memlet(data="C", subset="i")},
        code="_out = _in + 1",
    )
    state.add_edge(c1, None, map_entry_c, None, dace.Memlet(data="C", subset="0:4"))
    state.add_edge(map_exit_c, None, c2, None, dace.Memlet(data="C", subset="0:4"))

    _, map_entry_d, map_exit_d = state.add_mapped_tasklet(
        "d",
        map_ranges={"i": "0:4"},
        inputs={"_in": dace.Memlet(data="B", subset="i")},
        outputs={"_out": dace.Memlet(data="D", subset="i")},
        code="_out = _in + 1",
    )
    state.add_edge(b2, None, map_entry_d, None, dace.Memlet(data="B", subset="0:4"))
    state.add_edge(map_exit_d, None, d, None, dace.Memlet(data="D", subset="0:4"))

    sdfg.fill_scope_connectors()

    subgraph = StateSubgraphView(state, subgraph_nodes=[map_entry_c, map_exit_c, tasklet_c])
    nsdfg_node = nest_state_subgraph(sdfg, state, subgraph=subgraph)

    nsdfg_node.sdfg.add_datadesc("B1", datadesc=copy.deepcopy(B_desc))
    nsdfg_node.sdfg.arrays["B1"].transient = False
    nsdfg_node.sdfg.add_datadesc("B2", datadesc=copy.deepcopy(B_desc))
    nsdfg_node.sdfg.arrays["B2"].transient = False

    nsdfg_node.add_in_connector("B1")
    state.add_edge(b1, None, nsdfg_node, "B1", dace.Memlet.from_array(dataname="B", datadesc=B_desc))
    nsdfg_node.add_out_connector("B2")
    state.add_edge(nsdfg_node, "B2", b2, None, dace.Memlet.from_array(dataname="B", datadesc=B_desc))

    np_a = np.random.random(4)
    np_a_ = np.copy(np_a)
    np_b = np.random.random(4)
    np_b_ = np.copy(np_b)
    np_c = np.random.random(4)
    np_c_ = np.copy(np_c)
    np_d = np.random.random(4)
    np_d_ = np.copy(np_d)

    sdfg(A=np_a, B=np_b, C=np_c, D=np_d)

    applied = sdfg.apply_transformations_repeated(PruneConnectors)
    assert applied == 1
    assert sdfg.num_states() == 3
    assert "B1" not in nsdfg_node.in_connectors
    assert "B2" not in nsdfg_node.out_connectors

    sdfg(A=np_a_, B=np_b_, C=np_c_, D=np_d_)
    assert np.allclose(np_a, np_a_)
    assert np.allclose(np_b, np_b_)
    assert np.allclose(np_c, np_c_)
    assert np.allclose(np_d, np_d_)


def test_pruning_the_only_input_keeps_the_body_in_its_map():
    inner = dace.SDFG("prune_only_input_inner")
    inner.add_array("unused", [4], dace.float64)
    inner.add_array("out", [4], dace.float64)
    inner.add_symbol("i", dace.int64)
    body = inner.add_state()
    body.add_edge(
        body.add_tasklet("one", {}, {"o"}, "o = 1.0"), "o", body.add_write("out"), None, dace.Memlet("out[i]")
    )

    sdfg = dace.SDFG("prune_only_input")
    sdfg.add_array("A", [4], dace.float64)
    sdfg.add_array("B", [4], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("m", dict(i="0:4"))
    nsdfg = state.add_nested_sdfg(inner, {"unused": None}, {"out": None}, symbol_mapping={"i": "i"})
    state.add_memlet_path(state.add_read("A"), entry, nsdfg, dst_conn="unused", memlet=dace.Memlet("A[0:4]"))
    state.add_memlet_path(nsdfg, exit_node, state.add_write("B"), src_conn="out", memlet=dace.Memlet("B[0:4]"))
    sdfg.validate()

    assert sdfg.apply_transformations(PruneConnectors) == 1
    assert state.scope_dict()[nsdfg] is entry
    sdfg.validate()


def test_read_write():
    sdfg, nsdfg = _make_read_write_sdfg(True)
    assert not PruneConnectors.can_be_applied_to(nsdfg=nsdfg, sdfg=sdfg, expr_index=0, permissive=False)

    sdfg, nsdfg = _make_read_write_sdfg(False)
    assert not PruneConnectors.can_be_applied_to(nsdfg=nsdfg, sdfg=sdfg, expr_index=0, permissive=False)


def test_prune_connectors_with_conditional_block():
    """
    Verifies that a connector to scalar data (here 'cond') in a NestedSDFG is not removed,
    when this data is only accessed by condition expressions in ControlFlowRegion nodes.
    """
    sdfg = dace.SDFG("tester")
    A, A_desc = sdfg.add_array("A", [4], dace.float64)
    B, B_desc = sdfg.add_array("B", [4], dace.float64)
    COND, COND_desc = sdfg.add_array("COND", [4], dace.bool_)
    OUT, OUT_desc = sdfg.add_array("OUT", [4], dace.float64)

    nsdfg = dace.SDFG("nested")
    a, _ = nsdfg.add_scalar("a", A_desc.dtype)
    b, _ = nsdfg.add_scalar("b", B_desc.dtype)
    cond, _ = nsdfg.add_scalar("cond", COND_desc.dtype)
    out, _ = nsdfg.add_scalar("out", OUT_desc.dtype)

    if_region = dace.sdfg.state.ConditionalBlock("if")
    nsdfg.add_node(if_region)
    entry_state = nsdfg.add_state("entry", is_start_block=True)
    nsdfg.add_edge(entry_state, if_region, dace.InterstateEdge())

    then_body = dace.sdfg.state.ControlFlowRegion("then_body", sdfg=nsdfg)
    a_state = then_body.add_state("true_branch", is_start_block=True)
    if_region.add_branch(dace.sdfg.state.CodeBlock(cond), then_body)
    a_state.add_nedge(a_state.add_access(a), a_state.add_access(out), dace.Memlet(out))

    else_body = dace.sdfg.state.ControlFlowRegion("else_body", sdfg=nsdfg)
    b_state = else_body.add_state("false_branch", is_start_block=True)
    if_region.add_branch(dace.sdfg.state.CodeBlock(f"not ({cond})"), else_body)
    b_state.add_nedge(b_state.add_access(b), b_state.add_access(out), dace.Memlet(out))

    state = sdfg.add_state()
    nsdfg_node = state.add_nested_sdfg(nsdfg, inputs={a, b, cond}, outputs={out})
    me, mx = state.add_map("map", dict(i="0:4"))
    state.add_memlet_path(state.add_access(A), me, nsdfg_node, dst_conn=a, memlet=dace.Memlet(f"{A}[i]"))
    state.add_memlet_path(state.add_access(B), me, nsdfg_node, dst_conn=b, memlet=dace.Memlet(f"{B}[i]"))
    state.add_memlet_path(state.add_access(COND), me, nsdfg_node, dst_conn=cond, memlet=dace.Memlet(f"{COND}[i]"))
    state.add_memlet_path(nsdfg_node, mx, state.add_access(OUT), src_conn=out, memlet=dace.Memlet(f"{OUT}[i]"))

    nsdfg_node.integrate_into_parent()

    assert 0 == sdfg.apply_transformations_repeated(PruneConnectors)


def test_prune_connectors_keeps_inner_wcr_accumulator():
    """An in/out connector whose read is materialised by a WCR INSIDE the nested SDFG must survive.

    ``a (CR: Sum)= b`` reads ``a``, but ``read_and_write_sets`` is pure dataflow and reports ``a``
    write-only, so the accumulator lands in the prune set. The pre-existing WCR exemption only
    inspects the OUTER boundary edge, which carries no WCR here. Pruning ``a`` silently turns
    ``a[i] += b[i]`` into ``a[i] = b[i]`` (tsvc ``vpv`` miscompiled exactly this way).
    """
    sdfg = dace.SDFG("inner_wcr_tester")
    A, A_desc = sdfg.add_array("A", [4], dace.float64)
    B, B_desc = sdfg.add_array("B", [4], dace.float64)

    nsdfg = dace.SDFG("nested")
    a, _ = nsdfg.add_scalar("a", A_desc.dtype)
    b, _ = nsdfg.add_scalar("b", B_desc.dtype)
    nstate = nsdfg.add_state("body", is_start_block=True)
    tasklet = nstate.add_tasklet("copy", {"__in"}, {"__out"}, "__out = __in")
    nstate.add_edge(nstate.add_access(b), None, tasklet, "__in", dace.Memlet("b[0]"))
    # The WCR lives on this INNER edge; nothing on the outer boundary carries it.
    nstate.add_edge(tasklet, "__out", nstate.add_access(a), None, dace.Memlet("a[0]", wcr="lambda x, y: x + y"))

    state = sdfg.add_state()
    nsdfg_node = state.add_nested_sdfg(nsdfg, inputs={a, b}, outputs={a})
    me, mx = state.add_map("map", dict(i="0:4"))
    state.add_memlet_path(state.add_access(A), me, nsdfg_node, dst_conn=a, memlet=dace.Memlet(f"{A}[i]"))
    state.add_memlet_path(state.add_access(B), me, nsdfg_node, dst_conn=b, memlet=dace.Memlet(f"{B}[i]"))
    state.add_memlet_path(nsdfg_node, mx, state.add_access(A), src_conn=a, memlet=dace.Memlet(f"{A}[i]"))

    assert 0 == sdfg.apply_transformations_repeated(PruneConnectors)
    assert a in nsdfg_node.in_connectors


def test_prune_connectors_keeps_memlet_subset_index():
    """A connector used ONLY as an index inside a memlet subset must survive.

    ``src[idx]`` never names ``idx`` as the memlet's data, so ``read_and_write_sets`` cannot see
    it. ``SDFG.free_symbols`` does not catch it either: while the connector exists the name is a
    DESCRIPTOR, not a symbol -- it only becomes a free symbol once the data is removed, which is
    when ``NestedSDFG.validate`` raises "Missing symbols on nested SDFG" (tsvc_2_5 gather kernels).
    """
    sdfg = dace.SDFG("subset_index_tester")
    SRC, SRC_desc = sdfg.add_array("SRC", [4], dace.float64)
    IDX, IDX_desc = sdfg.add_array("IDX", [4], dace.int64)
    OUT, OUT_desc = sdfg.add_array("OUT", [4], dace.float64)

    nsdfg = dace.SDFG("nested")
    src, _ = nsdfg.add_array("src", [4], SRC_desc.dtype)
    idx, _ = nsdfg.add_scalar("idx", IDX_desc.dtype)
    out, _ = nsdfg.add_scalar("out", OUT_desc.dtype)
    nstate = nsdfg.add_state("body", is_start_block=True)
    tasklet = nstate.add_tasklet("gather", {"__in"}, {"__out"}, "__out = __in")
    # ``idx`` appears only here, inside the SUBSET -- never as the memlet's data.
    nstate.add_edge(nstate.add_access(src), None, tasklet, "__in", dace.Memlet(f"{src}[{idx}]"))
    nstate.add_edge(tasklet, "__out", nstate.add_access(out), None, dace.Memlet("out[0]"))

    state = sdfg.add_state()
    nsdfg_node = state.add_nested_sdfg(nsdfg, inputs={src, idx}, outputs={out})
    me, mx = state.add_map("map", dict(i="0:4"))
    state.add_memlet_path(state.add_access(SRC), me, nsdfg_node, dst_conn=src, memlet=dace.Memlet(f"{SRC}[0:4]"))
    outer_idx, _ = sdfg.add_scalar(idx, IDX_desc.dtype, transient=True)
    idx_access = state.add_access(outer_idx)
    state.add_memlet_path(state.add_access(IDX), me, idx_access, memlet=dace.Memlet(f"{IDX}[i]"))
    state.add_edge(idx_access, None, nsdfg_node, idx, dace.Memlet(f"{outer_idx}[0]"))
    sdfg.add_scalar(out, OUT_desc.dtype, transient=True)
    out_access = state.add_access(out)
    state.add_edge(nsdfg_node, out, out_access, None, dace.Memlet(f"{out}[0]"))
    state.add_memlet_path(out_access, mx, state.add_access(OUT), memlet=dace.Memlet(f"{OUT}[i]"))

    assert 0 == sdfg.apply_transformations_repeated(PruneConnectors)
    assert idx in nsdfg_node.in_connectors
    sdfg.validate()


def test_prune_connectors_keeps_tasklet_code_reference():
    """A connector named only by a TASKLET's code must survive.

    A scalar NSDFG input can be consumed symbolically -- bound into an interstate assignment that
    symbol/constant propagation then folds into the tasklet's code (``__out = a * b``, the shape an
    integer explicit-map elementwise kernel lowers to). No memlet names ``a``/``b`` any more, so
    ``read_and_write_sets`` reports them dead; pruning them drops the operands and leaves the
    tasklet reading two undefined names, which surfaces much later as a ``KeyError`` while
    ``SDFG.arglist`` builds the scalar arguments.
    """
    sdfg = dace.SDFG("tasklet_code_tester")
    A, A_desc = sdfg.add_array("A", [4], dace.int64)
    B, B_desc = sdfg.add_array("B", [4], dace.int64)
    C, C_desc = sdfg.add_array("C", [4], dace.int64)

    nsdfg = dace.SDFG("nested")
    a, _ = nsdfg.add_scalar("a", A_desc.dtype)
    b, _ = nsdfg.add_scalar("b", B_desc.dtype)
    c, _ = nsdfg.add_scalar("c", C_desc.dtype)
    nstate = nsdfg.add_state("body", is_start_block=True)
    # ``a`` and ``b`` appear only inside the tasklet CODE -- no connector, no memlet names them.
    tasklet = nstate.add_tasklet("folded", {}, {"__out"}, f"__out = ({a} * {b})")
    nstate.add_edge(tasklet, "__out", nstate.add_access(c), None, dace.Memlet("c[0]"))

    state = sdfg.add_state()
    nsdfg_node = state.add_nested_sdfg(nsdfg, inputs={a, b}, outputs={c})
    me, mx = state.add_map("map", dict(i="0:4"))
    for outer, inner in ((A, a), (B, b)):
        sdfg.add_scalar(inner, nsdfg.arrays[inner].dtype, transient=True)
        scalar_access = state.add_access(inner)
        state.add_memlet_path(state.add_access(outer), me, scalar_access, memlet=dace.Memlet(f"{outer}[i]"))
        state.add_edge(scalar_access, None, nsdfg_node, inner, dace.Memlet(f"{inner}[0]"))
    sdfg.add_scalar(c, C_desc.dtype, transient=True)
    c_access = state.add_access(c)
    state.add_edge(nsdfg_node, c, c_access, None, dace.Memlet(f"{c}[0]"))
    state.add_memlet_path(c_access, mx, state.add_access(C), memlet=dace.Memlet(f"{C}[i]"))

    assert 0 == sdfg.apply_transformations_repeated(PruneConnectors)
    assert a in nsdfg_node.in_connectors
    assert b in nsdfg_node.in_connectors
    sdfg.validate()


def test_prune_connectors_drops_input_the_body_only_writes():
    """An in/out container the body only writes loses its input connector: an access node is not a read."""
    sdfg = dace.SDFG("write_only_tester")
    A, A_desc = sdfg.add_array("A", [4], dace.float64)
    B, B_desc = sdfg.add_array("B", [4], dace.float64)

    nsdfg = dace.SDFG("nested")
    a, _ = nsdfg.add_scalar("a", A_desc.dtype)
    b, _ = nsdfg.add_scalar("b", B_desc.dtype)
    nstate = nsdfg.add_state("body", is_start_block=True)
    tasklet = nstate.add_tasklet("copy", {"__in": None}, {"__out": None}, "__out = __in")
    nstate.add_edge(nstate.add_access(b), None, tasklet, "__in", dace.Memlet("b[0]"))
    nstate.add_edge(tasklet, "__out", nstate.add_access(a), None, dace.Memlet("a[0]"))

    state = sdfg.add_state()
    nsdfg_node = state.add_nested_sdfg(nsdfg, inputs={a: None, b: None}, outputs={a: None})
    me, mx = state.add_map("map", dict(i="0:4"))
    for outer, inner in ((A, a), (B, b)):
        sdfg.add_scalar(inner, nsdfg.arrays[inner].dtype, transient=True)
        scalar_access = state.add_access(inner)
        state.add_memlet_path(state.add_access(outer), me, scalar_access, memlet=dace.Memlet(f"{outer}[i]"))
        state.add_edge(scalar_access, None, nsdfg_node, inner, dace.Memlet(f"{inner}[0]"))
    a_written = state.add_access(a)
    state.add_edge(nsdfg_node, a, a_written, None, dace.Memlet(f"{a}[0]"))
    state.add_memlet_path(a_written, mx, state.add_access(A), memlet=dace.Memlet(f"{A}[i]"))

    assert 1 == sdfg.apply_transformations_repeated(PruneConnectors)
    assert a not in nsdfg_node.in_connectors
    assert a in nsdfg_node.out_connectors
    assert b in nsdfg_node.in_connectors
    sdfg.validate()

    np_a = np.zeros(4)
    np_b = np.random.random(4)
    sdfg(A=np_a, B=np_b)
    assert np.array_equal(np_a, np_b)


def _map_with_unwritten_output_through_access_node(read_after: bool) -> tuple[dace.SDFG, dace.SDFGState]:
    """``map i: body -> b_local -> exit -> B``, where ``body`` declares ``out`` but never writes it."""
    inner = dace.SDFG("prune_unwritten_via_node_inner")
    inner.add_array("inp", [4], dace.float64)
    inner.add_array("res", [4], dace.float64)
    inner.add_array("out", [4], dace.float64)
    inner.add_symbol("i", dace.int64)
    body = inner.add_state()
    copy_tasklet = body.add_tasklet("copy", {"x"}, {"y"}, "y = x")
    body.add_edge(body.add_read("inp"), None, copy_tasklet, "x", dace.Memlet("inp[i]"))
    body.add_edge(copy_tasklet, "y", body.add_write("res"), None, dace.Memlet("res[i]"))

    sdfg = dace.SDFG("prune_unwritten_via_node")
    for name in ("A", "B", "C", "D"):
        sdfg.add_array(name, [4], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("m", dict(i="0:4"))
    nsdfg = state.add_nested_sdfg(inner, {"inp": None}, {"res": None, "out": None}, symbol_mapping={"i": "i"})
    state.add_memlet_path(state.add_read("A"), entry, nsdfg, dst_conn="inp", memlet=dace.Memlet("A[0:4]"))
    state.add_memlet_path(nsdfg, exit_node, state.add_write("C"), src_conn="res", memlet=dace.Memlet("C[0:4]"))
    local = state.add_access("B")
    state.add_edge(nsdfg, "out", local, None, dace.Memlet("B[0:4]"))
    state.add_memlet_path(local, exit_node, state.add_write("B"), memlet=dace.Memlet("B[i]"))
    if read_after:
        t = state.add_tasklet("use", {"v"}, {"w"}, "w = v")
        state.add_edge(local, None, t, "v", dace.Memlet("B[i]"))
        state.add_memlet_path(t, exit_node, state.add_write("D"), src_conn="w", memlet=dace.Memlet("D[i]"))
    sdfg.validate()
    return sdfg, state


def test_pruning_an_output_drops_its_write_back_through_an_access_node():
    """The pruned output fed an access node inside the map that only wrote back through the exit: that node and its
    write-back go, instead of staying as an input-less node inside the scope (``scope_dict`` raised)."""
    sdfg, state = _map_with_unwritten_output_through_access_node(read_after=False)
    assert sdfg.apply_transformations(PruneConnectors) == 1
    state.scope_dict()
    sdfg.validate()
    assert not any(isinstance(n, dace.nodes.AccessNode) and n.data == "B" for n in state.nodes())
    A = np.arange(4, dtype=np.float64)
    B = np.full(4, 7.0)
    C = np.zeros(4)
    D = np.zeros(4)
    sdfg(A=A, B=B, C=C, D=D)
    assert np.array_equal(C, A) and np.array_equal(B, np.full(4, 7.0))


def test_pruning_an_output_keeps_an_access_node_the_body_reads():
    """An access node the map body still reads after the pruned output reads the container's current value: it stays,
    tied to the map entry, so it remains inside the scope."""
    sdfg, state = _map_with_unwritten_output_through_access_node(read_after=True)
    assert sdfg.apply_transformations(PruneConnectors) == 1
    sd = state.scope_dict()
    entry = next(n for n in state.nodes() if isinstance(n, dace.nodes.MapEntry))
    local = next(
        n for n in state.nodes() if isinstance(n, dace.nodes.AccessNode) and n.data == "B" and sd[n] is not None
    )
    assert sd[local] is entry
    sdfg.validate()
    A = np.arange(4, dtype=np.float64)
    B = np.full(4, 7.0)
    C = np.zeros(4)
    D = np.zeros(4)
    sdfg(A=A, B=B, C=C, D=D)
    assert np.array_equal(C, A) and np.array_equal(D, np.full(4, 7.0))


def test_pruning_an_input_keeps_the_access_node_it_read_inside_the_scope():
    """An access node the map body writes, whose only reader was a pruned input, still reaches the map exit: a
    dead end inside the scope made the scope's exit unreachable from it, and the experimental CUDA codegen took
    the node for the scope's exit."""
    inner = dace.SDFG("prune_unread_input_inner")
    inner.add_array("inp", [4], dace.float64)
    inner.add_array("unused", [1], dace.float64)
    inner.add_array("res", [4], dace.float64)
    inner.add_symbol("i", dace.int64)
    body = inner.add_state()
    copy_tasklet = body.add_tasklet("copy", {"x"}, {"y"}, "y = x")
    body.add_edge(body.add_read("inp"), None, copy_tasklet, "x", dace.Memlet("inp[i]"))
    body.add_edge(copy_tasklet, "y", body.add_write("res"), None, dace.Memlet("res[i]"))

    sdfg = dace.SDFG("prune_unread_input")
    for name in ("A", "C"):
        sdfg.add_array(name, [4], dace.float64)
    sdfg.add_scalar("t", dace.float64, transient=True)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("m", dict(i="0:4"))
    nsdfg = state.add_nested_sdfg(inner, {"inp", "unused"}, {"res"}, symbol_mapping={"i": "i"})
    read_a = state.add_read("A")
    state.add_memlet_path(read_a, entry, nsdfg, dst_conn="inp", memlet=dace.Memlet("A[0:4]"))
    double = state.add_tasklet("double", {"v"}, {"w"}, "w = 2 * v")
    state.add_memlet_path(read_a, entry, double, dst_conn="v", memlet=dace.Memlet("A[i]"))
    t = state.add_access("t")
    state.add_edge(double, "w", t, None, dace.Memlet("t[0]"))
    state.add_edge(t, None, nsdfg, "unused", dace.Memlet("t[0]"))
    state.add_memlet_path(nsdfg, exit_node, state.add_write("C"), src_conn="res", memlet=dace.Memlet("C[0:4]"))
    sdfg.validate()

    assert sdfg.apply_transformations(PruneConnectors) == 1
    assert "unused" not in nsdfg.in_connectors
    entry = next(n for n in state.nodes() if isinstance(n, dace.nodes.MapEntry))
    assert state.scope_subgraph(entry).sink_nodes() == [state.exit_node(entry)]
    sdfg.validate()
    A = np.arange(4, dtype=np.float64)
    C = np.zeros(4)
    sdfg(A=A, C=C)
    assert np.array_equal(C, A)


def test_prune_connectors_keeps_an_input_whose_access_node_only_orders():
    """An input whose inner access node only orders other nodes through empty memlets (nbody's ``softening`` between a
    map and ``G``) reads nothing, yet its container cannot be removed under the node: the connector stays."""
    sdfg = dace.SDFG("ordering_only_tester")
    sdfg.add_array("A", [4], dace.float64)
    sdfg.add_scalar("s", dace.float64)
    nsdfg = dace.SDFG("nested")
    nsdfg.add_array("a", [4], dace.float64)
    nsdfg.add_scalar("s", dace.float64)
    nstate = nsdfg.add_state("body", is_start_block=True)
    t = nstate.add_tasklet("one", {}, {"o"}, "o = 1.0")
    nstate.add_edge(t, "o", nstate.add_write("a"), None, dace.Memlet("a[0]"))
    order = nstate.add_access("s")
    nstate.add_nedge(order, t, dace.Memlet())
    state = sdfg.add_state()
    node = state.add_nested_sdfg(nsdfg, inputs={"s"}, outputs={"a"})
    state.add_edge(state.add_read("s"), None, node, "s", dace.Memlet("s[0]"))
    state.add_edge(node, "a", state.add_write("A"), None, dace.Memlet("A[0:4]"))
    sdfg.validate()

    assert sdfg.apply_transformations_repeated(PruneConnectors) == 0
    assert "s" in node.in_connectors
    sdfg.validate()


@pytest.mark.parametrize("conflict", [True, False])
def test_an_unused_input_keeps_the_scope_behind_what_reads_its_output(conflict: bool):
    """Reproducer (12-25): ``m[0] = k[0]``, then a map with ``m`` as an input its body does not read writes ``k``. Only
    ``m`` holds the write of ``k`` behind the read. Without a common container (the read is of ``r``) no edge stays."""
    sdfg = dace.SDFG(f"unused_input_order_{conflict}")
    for name in "kmr":
        sdfg.add_array(name, [4], dace.float64)
    read = "k" if conflict else "r"
    state = sdfg.add_state()
    copy = state.add_tasklet("copy", {"a"}, {"b"}, "b = a")
    state.add_edge(state.add_read(read), None, copy, "a", dace.Memlet(f"{read}[0]"))
    middle = state.add_access("m")
    state.add_edge(copy, "b", middle, None, dace.Memlet("m[0]"))
    inner = dace.SDFG("inner")
    for name in "km":
        inner.add_array(name, [4], dace.float64)
    body = inner.add_state()
    five = body.add_tasklet("five", {}, {"o"}, "o = 5")
    body.add_edge(five, "o", body.add_write("k"), None, dace.Memlet("k[j]"))
    inner.add_symbol("j", dace.int64)
    entry, exit_node = state.add_map("fill", {"j": "0:4"})
    nested = state.add_nested_sdfg(inner, {"m"}, {"k"}, {"j": "j"})
    state.add_memlet_path(middle, entry, nested, dst_conn="m", memlet=dace.Memlet("m[0:4]"))
    state.add_memlet_path(nested, exit_node, state.add_write("k"), src_conn="k", memlet=dace.Memlet("k[0:4]"))
    sdfg.validate()

    assert sdfg.apply_transformations(PruneConnectors) == 1
    sdfg.validate()
    assert not nested.in_connectors
    assert nx.has_path(state.nx, copy, entry) == conflict


def test_a_nested_sdfg_whose_only_input_goes_stays_in_its_scope():
    """``t`` is written in the map and only named by an unused connector: nothing else ties the nested SDFG to it."""
    inner = dace.SDFG("ones")
    inner.add_array("t", [1], dace.float64)
    inner.add_array("b", [8], dace.float64)
    inner.add_symbol("i", dace.int64)
    body = inner.add_state()
    one = body.add_tasklet("one", {}, {"out"}, "out = 1.0")
    body.add_edge(one, "out", body.add_write("b"), None, dace.Memlet("b[i]"))
    sdfg = dace.SDFG("prune_only_input_in_scope")
    sdfg.add_array("B", [8], dace.float64)
    sdfg.add_transient("t", [1], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("elements", {"i": "0:8"})
    fill = state.add_tasklet("fill", {}, {"out"}, "out = 2.0")
    unused = state.add_access("t")
    nested = state.add_nested_sdfg(inner, {"t"}, {"b"}, {"i": "i"})
    state.add_nedge(entry, fill, dace.Memlet())
    state.add_edge(fill, "out", unused, None, dace.Memlet("t[0]"))
    state.add_edge(unused, None, nested, "t", dace.Memlet("t[0]"))
    state.add_memlet_path(nested, exit_node, state.add_write("B"), src_conn="b", memlet=dace.Memlet("B[0:8]"))
    sdfg.validate()

    assert sdfg.apply_transformations_repeated(PruneConnectors) == 1

    sdfg.validate()
    assert not nested.in_connectors
    b = np.zeros(8)
    sdfg(B=b)
    assert np.all(b == 1.0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--N", default=64)
    args = parser.parse_args()

    n = np.int32(args.N)

    test_prune_connectors(n=n)
    test_unused_retval()
    test_unused_retval_2()
    test_prune_connectors_with_dependencies()
    test_read_write()
    test_prune_connectors_with_conditional_block()
    test_prune_connectors_keeps_inner_wcr_accumulator()
    test_prune_connectors_keeps_memlet_subset_index()
    test_prune_connectors_keeps_tasklet_code_reference()
    test_prune_connectors_drops_input_the_body_only_writes()
    test_pruning_the_only_input_keeps_the_body_in_its_map()
    test_pruning_an_output_drops_its_write_back_through_an_access_node()
    test_pruning_an_output_keeps_an_access_node_the_body_reads()
    test_pruning_an_input_keeps_the_access_node_it_read_inside_the_scope()
    test_prune_connectors_keeps_an_input_whose_access_node_only_orders()
    test_a_nested_sdfg_whose_only_input_goes_stays_in_its_scope()
