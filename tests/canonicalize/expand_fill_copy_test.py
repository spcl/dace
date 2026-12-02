# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""``ExpandFillCopy``: fill and copy library nodes become maps before fusion, so fusion joins them with their
neighbours; a rank-changing copy stays a library call."""

import numpy as np

import dace
from dace.libraries.standard.nodes.copy.node import CopyLibraryNode
from dace.libraries.standard.nodes.fill.node import FillLibraryNode
from dace.transformation.passes.canonicalize.expand_fill_copy import ExpandFillCopy
from dace.transformation.passes.canonicalize.pipeline import canonicalize

N = dace.symbol("N")


def fill_then_accumulate() -> dace.SDFG:
    """``t[:] = 0; b[i] = 2 * (t[i] + a[i])``, the fill a library node."""
    sdfg = dace.SDFG("fill_then_accumulate")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("b", [N], dace.float64)
    sdfg.add_transient("t", [N], dace.float64)
    state = sdfg.add_state()
    filled = state.add_access("t")
    fill = FillLibraryNode("fill_t", value=0)
    state.add_node(fill)
    state.add_edge(fill, FillLibraryNode.OUTPUT_CONNECTOR_NAME, filled, None, dace.Memlet("t[0:N]"))
    state.add_mapped_tasklet(
        "use",
        {"i": "0:N"},
        {"x": dace.Memlet("t[i]"), "y": dace.Memlet("a[i]")},
        "o = 2 * (x + y)",
        {"o": dace.Memlet("b[i]")},
        external_edges=True,
        input_nodes={"t": filled},
    )
    sdfg.validate()
    return sdfg


def copy_between_maps(target_shape: tuple = (N,)) -> dace.SDFG:
    """``t[i] = 2 * a[i]; u = copy(t); b[...] = u[...] + 1``; ``target_shape`` other than ``(N,)`` reshapes."""
    sdfg = dace.SDFG(f"copy_between_maps_{len(target_shape)}")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("b", list(target_shape), dace.float64)
    sdfg.add_transient("t", [N], dace.float64)
    sdfg.add_transient("u", list(target_shape), dace.float64)
    state = sdfg.add_state()
    produced, copied = state.add_access("t"), state.add_access("u")
    state.add_mapped_tasklet(
        "produce",
        {"i": "0:N"},
        {"x": dace.Memlet("a[i]")},
        "o = 2 * x",
        {"o": dace.Memlet("t[i]")},
        external_edges=True,
        output_nodes={"t": produced},
    )
    copy = CopyLibraryNode("copy_t_u")
    state.add_node(copy)
    state.add_edge(produced, None, copy, CopyLibraryNode.INPUT_CONNECTOR_NAME, dace.Memlet("t[0:N]"))
    full = ", ".join(f"0:{s}" for s in target_shape)
    state.add_edge(copy, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, copied, None, dace.Memlet(f"u[{full}]"))
    params = {f"i{d}": f"0:{s}" for d, s in enumerate(target_shape)}
    index = ", ".join(params)
    state.add_mapped_tasklet(
        "consume",
        params,
        {"x": dace.Memlet(f"u[{index}]")},
        "o = x + 1",
        {"o": dace.Memlet(f"b[{index}]")},
        external_edges=True,
        input_nodes={"u": copied},
    )
    sdfg.validate()
    return sdfg


def count(sdfg: dace.SDFG, kind: type) -> int:
    return sum(isinstance(n, kind) for n, _ in sdfg.all_nodes_recursive())


def top_maps(sdfg: dace.SDFG) -> int:
    return sum(isinstance(n, dace.nodes.MapEntry) and s.entry_node(n) is None for s in sdfg.states() for n in s.nodes())


def test_fill_expands_and_fuses_with_its_reader():
    sdfg = fill_then_accumulate()
    assert ExpandFillCopy().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert count(sdfg, FillLibraryNode) == 0
    canonicalize(sdfg)
    assert count(sdfg, FillLibraryNode) == 0
    assert top_maps(sdfg) == 1
    a = np.random.default_rng(0).random(37)
    b = np.full(37, np.nan)
    sdfg(a=a, b=b, N=37)
    assert np.allclose(b, 2 * a)


def test_copy_expands_and_fuses_producer_and_consumer():
    sdfg = copy_between_maps()
    canonicalize(sdfg)
    assert count(sdfg, CopyLibraryNode) == 0
    assert top_maps(sdfg) == 1
    a = np.random.default_rng(1).random(37)
    b = np.full(37, np.nan)
    sdfg(a=a, b=b, N=37)
    assert np.allclose(b, 2 * a + 1)


def test_rank_changing_copy_stays_a_library_call():
    """A reshape walks one flattened index no neighbouring map shares: it stays a copy and stays correct."""
    sdfg = copy_between_maps(target_shape=(2, N // 2))
    assert ExpandFillCopy().apply_pass(sdfg, {}) is None
    assert count(sdfg, CopyLibraryNode) == 1
    canonicalize(sdfg)
    a = np.random.default_rng(2).random(36)
    b = np.full((2, 18), np.nan)
    sdfg(a=a, b=b, N=36)
    assert np.allclose(b, (2 * a + 1).reshape(2, 18))


def test_fill_inside_a_parallel_map_becomes_a_map():
    """Inside a parallel map the fill becomes a map as well, so fusion can join it with the maps beside it."""
    sdfg = dace.SDFG("fill_in_map")
    sdfg.add_array("b", [N, 8], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("rows", {"i": "0:N"})
    fill = FillLibraryNode("fill_row", value=0)
    state.add_node(fill)
    state.add_nedge(entry, fill, dace.Memlet())
    state.add_memlet_path(
        fill,
        exit_node,
        state.add_write("b"),
        src_conn=FillLibraryNode.OUTPUT_CONNECTOR_NAME,
        memlet=dace.Memlet("b[i, 0:8]"),
    )
    sdfg.validate()
    assert ExpandFillCopy().apply_pass(sdfg, {}) == 1
    assert count(sdfg, FillLibraryNode) == 0
    sdfg.validate()
    b = np.ones((5, 8))
    sdfg(b=b, N=5)
    assert np.all(b == 0)


K = dace.symbol("K")


@dace.program
def level_accumulate(a: dace.float64[K, 4, N], w: dace.float64[4, N], out: dace.float64[K, N]):
    for k in range(K):
        acc = np.zeros(N, dtype=np.float64)
        for n in range(4):
            acc += a[k, n, :] * w[n, :]
        out[k, :] = acc


def test_a_per_level_accumulator_fuses_into_one_map_per_level():
    """Reproducer: velocity_tendencies' ``acc = zeros; acc += ...; vt[:, jk, :] = acc`` per level kept a level-sized
    accumulator, zeroed by a memset and copied out, because the fill inside the level map stayed a library node."""
    sdfg = level_accumulate.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu", validate=True)
    assert count(sdfg, FillLibraryNode) == 0 and count(sdfg, CopyLibraryNode) == 0
    level_sized = [
        name
        for sd in sdfg.all_sdfgs_recursive()
        for name, desc in sd.arrays.items()
        if desc.transient and N in desc.free_symbols
    ]
    assert not level_sized, level_sized
    rng = np.random.default_rng(0)
    a, w = rng.random((3, 4, 7)), rng.random((4, 7))
    out = np.zeros((3, 7))
    sdfg(a=a, w=w, out=out, K=3, N=7)
    assert np.allclose(out, np.einsum("knj,nj->kj", a, w))


def test_a_copy_edge_becomes_a_map_and_a_one_element_copy_stays():
    """The frontend's ``b[1:N] = a[0:N - 1]`` is a copy edge, which no fusion joins: it becomes a copy map. A copy of
    one element stays an edge, the scalar folds' to remove."""
    sdfg = dace.SDFG("copy_edges")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("b", [N], dace.float64)
    sdfg.add_array("c", [1], dace.float64)
    state = sdfg.add_state()
    a = state.add_read("a")
    state.add_nedge(a, state.add_write("b"), dace.Memlet("a[0:N - 1]", other_subset="1:N"))
    state.add_nedge(a, state.add_write("c"), dace.Memlet("a[0]", other_subset="0"))
    sdfg.validate()
    assert ExpandFillCopy().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert len([n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry)]) == 1
    arrays = [n for n in state.data_nodes() if not isinstance(n.desc(sdfg), dace.data.View)]
    copies = [e for n in arrays for e in state.out_edges(n) if e.dst in arrays]
    assert [(e.src.data, e.dst.data) for e in copies] == [("a", "c")], copies
    x = np.arange(6.0)
    b, c = np.zeros(6), np.zeros(1)
    sdfg(a=x, b=b, c=c, N=6)
    np.testing.assert_array_equal(b[1:], x[:-1])
    assert c[0] == x[0]


@dace.program
def returns_its_argument(a: dace.float64[N], b: dace.float64[N]):
    b[:] = a * 2.0
    return b


def test_a_returned_argument_stays_a_copy_edge_the_entry_can_drop():
    """``return b`` copies an argument into ``__return``: a map there would pay for what the entry signature drops."""
    sdfg = returns_its_argument.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    written = [(state, node) for node, state in sdfg.all_nodes_recursive() if isinstance(node, dace.nodes.AccessNode)]
    returned = [(s, n) for s, n in written if n.data == "__return"]
    assert returned, "the program no longer returns a copy; the test is vacuous"
    for state, node in returned:
        assert [type(e.src) for e in state.in_edges(node)] == [dace.nodes.AccessNode], "a map writes __return"


if __name__ == "__main__":
    test_fill_expands_and_fuses_with_its_reader()
    test_copy_expands_and_fuses_producer_and_consumer()
    test_rank_changing_copy_stays_a_library_call()
    test_fill_inside_a_parallel_map_becomes_a_map()
    test_a_per_level_accumulator_fuses_into_one_map_per_level()
    test_a_copy_edge_becomes_a_map_and_a_one_element_copy_stays()
    test_a_returned_argument_stays_a_copy_edge_the_entry_can_drop()
