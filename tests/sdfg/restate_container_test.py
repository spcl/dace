# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests for changing the layout of a container by defining how one memlet moves (``dace.sdfg.dealias``)."""

import copy

import numpy as np

import dace
from dace import dtypes
from dace.sdfg import dealias
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion

M, N = (dace.symbol(name) for name in "MN")


def _transpose(name, old_desc, new_desc):
    def move(memlet):
        result = copy.deepcopy(memlet)
        result.data = name
        result.subset = dace.subsets.Range(memlet.subset.ranges[::-1])
        return result

    return move


def _nested_condition_sdfg() -> dace.SDFG:
    """Copies the elements of ``A`` that are larger than one half, in a nested SDFG with a condition."""
    nested = dace.SDFG("nested")
    for name in "AB":
        nested.add_array(name, [M, N], dace.float64)
    for name in "ij":
        nested.add_symbol(name, dace.int64)
    conditional = ConditionalBlock("conditional")
    nested.add_node(conditional, is_start_block=True)
    branch = ControlFlowRegion("branch")
    conditional.add_branch("A[i, j] > 0.5", branch)
    body = branch.add_state(is_start_block=True)
    tasklet = body.add_tasklet("copy", {"a"}, {"b"}, "b = a")
    body.add_edge(body.add_read("A"), None, tasklet, "a", dace.Memlet("A[i, j]"))
    body.add_edge(tasklet, "b", body.add_write("B"), None, dace.Memlet("B[i, j]"))

    sdfg = dace.SDFG("restate_nested_condition")
    for name in "AB":
        sdfg.add_array(name, [M, N], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("outer", dict(i="0:M", j="0:N"))
    node = state.add_nested_sdfg(nested, {"A"}, {"B"}, {name: name for name in "MNij"})
    whole = {name: dace.Memlet.from_array(name, sdfg.arrays[name]) for name in "AB"}
    state.add_memlet_path(state.add_read("A"), entry, node, dst_conn="A", memlet=whole["A"])
    state.add_memlet_path(node, exit_node, state.add_write("B"), src_conn="B", memlet=whole["B"])
    return sdfg


def test_restate_container_in_nested_sdfg():
    """Memlets, conditions, and descriptors in nested SDFGs follow the container."""
    sdfg = _nested_condition_sdfg()
    old_desc = sdfg.arrays["A"]
    new_desc = dace.data.Array(dace.float64, [N, M])
    dealias.restate_container(sdfg, "A", old_desc, new_desc, _transpose, {"M", "N"}, {})
    sdfg.validate()
    A, B = np.random.rand(5, 4), np.zeros([4, 5])
    sdfg(A=A, B=B, M=4, N=5)
    assert np.array_equal(B, np.where(A.T > 0.5, A.T, 0))


def test_restate_accesses_in_scope():
    """Only the accesses in one of two maps change, including a memlet that is named after another container."""
    sdfg = dace.SDFG("restate_scope")
    sdfg.add_array("A", [M, N], dace.float64)
    sdfg.add_array("A_transposed", [N, M], dace.float64)
    for name in "BC":
        sdfg.add_array(name, [M, N], dace.float64)
    sdfg.add_transient("tmp", [1], dace.float64)
    state = sdfg.add_state()
    entries = []
    for output, source in (("B", "A_transposed"), ("C", "A")):
        entry, exit_node = state.add_map(f"copy_{output}", dict(i="0:M", j="0:N"))
        tmp = state.add_access("tmp")
        entry.add_scope_connectors("A")
        exit_node.add_scope_connectors(output)
        # The accesses are written for ``A``, also in the first map
        state.add_edge(state.add_read("A"), None, entry, "IN_A", dace.Memlet("A[0:M, 0:N]"))
        state.add_edge(entry, "OUT_A", tmp, None, dace.Memlet(data="tmp", subset="0", other_subset="i, j"))
        state.add_edge(tmp, None, exit_node, f"IN_{output}", dace.Memlet(f"{output}[i, j]"))
        state.add_edge(exit_node, f"OUT_{output}", state.add_write(output), None, dace.Memlet(f"{output}[0:M, 0:N]"))
        entries.append(entry)

    scope = state.scope_subgraph(entries[0])
    dealias.restate_accesses(
        scope, "A", sdfg.arrays["A"], sdfg.arrays["A_transposed"], _transpose, set(), {}, new_name="A_transposed"
    )
    subsets = [str(state.out_edges(entry)[0].data.other_subset) for entry in entries]
    assert subsets == ["j, i", "i, j"]

    state.remove_node(state.in_edges(entries[0])[0].src)
    whole = dace.Memlet.from_array("A_transposed", sdfg.arrays["A_transposed"])
    state.add_edge(state.add_read("A_transposed"), None, entries[0], "IN_A", whole)
    sdfg.validate()

    A, A_transposed = np.random.rand(4, 5), np.random.rand(5, 4)
    B, C = np.zeros([4, 5]), np.zeros([4, 5])
    sdfg(A=A, A_transposed=A_transposed, B=B, C=C, M=4, N=5)
    assert np.array_equal(B, A_transposed.T) and np.array_equal(C, A)


def test_names_in_subtree_of_scope():
    """Variables and connectors of tasklets are names as well, and names outside of the scope are not included."""
    sdfg = dace.SDFG("names")
    sdfg.add_array("A", [4], dace.float64)
    state = sdfg.add_state()
    entries = []
    for param, code, language in (
        ("i", "local = 1\na = local", dtypes.Language.Python),
        ("j", "int other = 1; a = other;", dtypes.Language.CPP),
    ):
        _, entry, _ = state.add_mapped_tasklet(
            "compute",
            {param: "0:4"},
            {},
            code,
            {"a": dace.Memlet(f"A[{param}]")},
            language=language,
            external_edges=True,
        )
        entries.append(entry)
    names = [dealias.names_in_subtree(state.scope_subgraph(entry)) for entry in entries]
    assert {"i", "a", "local"} <= names[0] and not {"j", "other", "A"} & names[0]
    assert {"j", "a", "other"} <= names[1] and not {"i", "local", "A"} & names[1]
    assert names[0] | names[1] | {"A"} <= dealias.names_in_subtree(sdfg)


if __name__ == "__main__":
    test_restate_container_in_nested_sdfg()
    test_restate_accesses_in_scope()
    test_names_in_subtree_of_scope()
