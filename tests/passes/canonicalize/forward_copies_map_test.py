# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``ForwardValues``: a transposed column copy (nbody's ``x.T``) read element by element is read from the column; a
reader that also writes the column keeps the copy. A clamped halo gather (hotspot's ``padded``) is read from its source
at the clamped index, in its own state and in later ones."""

import copy

import numpy as np
import pytest

import dace
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion, SDFGState
from dace.transformation.passes.canonicalize.value_forwarding import ForwardValues

N = dace.symbol("N")


def column_copy_sdfg(name: str, reader_writes_source: bool = False) -> dace.SDFG:
    """``t[0, i] = pos[i, 2]``; ``out[i, j] = t[0, j] - pos[i, 2]``; then ``pos[i, 2] = out[i, 0]`` (``2 * t[0, i]``
    with ``reader_writes_source``)."""
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("pos", [N, 3], dace.float64)
    sdfg.add_array("out", [N, N], dace.float64)
    sdfg.add_transient("t", [1, N], dace.float64)
    state = sdfg.add_state("main")
    pos, t, out = state.add_read("pos"), state.add_access("t"), state.add_access("out")
    state.add_mapped_tasklet(
        "copy",
        {"i": "0:N"},
        {"v": dace.Memlet("pos[i, 2]")},
        "o = v",
        {"o": dace.Memlet("t[0, i]")},
        external_edges=True,
        input_nodes={"pos": pos},
        output_nodes={"t": t},
    )
    state.add_mapped_tasklet(
        "diff",
        {"i": "0:N", "j": "0:N"},
        {"a": dace.Memlet("t[0, j]"), "b": dace.Memlet("pos[i, 2]")},
        "o = a - b",
        {"o": dace.Memlet("out[i, j]")},
        external_edges=True,
        input_nodes={"t": t, "pos": pos},
        output_nodes={"out": out},
    )
    updated = state.add_write("pos")
    source, code, memlet = (t, "o = 2.0 * v", "t[0, i]") if reader_writes_source else (out, "o = v", "out[i, 0]")
    state.add_mapped_tasklet(
        "update",
        {"i": "0:N"},
        {"v": dace.Memlet(memlet)},
        code,
        {"o": dace.Memlet("pos[i, 2]")},
        external_edges=True,
        input_nodes={source.data: source},
        output_nodes={"pos": updated},
    )
    sdfg.validate()
    return sdfg


def run(sdfg: dace.SDFG, pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pos, out = pos.copy(), np.zeros((pos.shape[0], pos.shape[0]))
    sdfg(pos=pos, out=out, N=pos.shape[0])
    return pos, out


# Reproducer: CPF: render and canonicalization fixes for v1.0.1 (6db8721f3d)
def test_a_transposed_column_copy_is_read_from_the_column():
    sdfg = column_copy_sdfg("column_copy")
    # ForwardValues counts forwarded reads, not maps: one copy map, two reader edges.
    assert ForwardValues().apply_pass(sdfg, {}) == 2
    sdfg.validate()
    assert "t" not in sdfg.arrays
    state = sdfg.start_block
    assert [n.map.label for n in state.nodes() if isinstance(n, nodes.MapEntry)] == ["diff_map", "update_map"]
    pos = np.random.default_rng(3).random((5, 3))
    new_pos, out = run(sdfg, pos)
    assert np.allclose(out, pos[:, 2][None, :] - pos[:, 2][:, None])
    assert np.allclose(new_pos[:, 2], pos[0, 2] - pos[:, 2]) and np.allclose(new_pos[:, :2], pos[:, :2])


# Reproducer: CPF: render and canonicalization fixes for v1.0.1 (6db8721f3d)
def test_a_reader_that_writes_the_column_keeps_the_copy():
    sdfg = column_copy_sdfg("column_copy_rewritten", reader_writes_source=True)
    reference = copy.deepcopy(sdfg)
    reference.name = "column_copy_rewritten_reference"
    assert ForwardValues().apply_pass(sdfg, {}) is None
    assert "t" in sdfg.arrays
    pos = np.random.default_rng(4).random((5, 3))
    new_pos, out = run(sdfg, pos)
    assert np.allclose(out, pos[:, 2][None, :] - pos[:, 2][:, None])
    assert np.allclose(new_pos[:, 2], 2.0 * pos[:, 2])
    ref_pos, ref_out = run(reference, pos)
    assert np.allclose(new_pos, ref_pos) and np.allclose(out, ref_out)


def halo_sdfg(name: str, body: str = "copy", in_place: bool = False) -> dace.SDFG:
    """``padded[i, j] = T[clamp(i - 1), clamp(j - 1)]`` by a two-map nest (``body``: a one-element ``copy`` node, or a
    tasklet with that code); ``out = padded`` centre plus west in the same state, ``out += north + south`` in the next
    (``in_place``: the next state writes ``T``)."""
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("T", [N, N], dace.float64)
    sdfg.add_array("out", [N, N], dace.float64)
    sdfg.add_transient("padded", [N + 2, N + 2], dace.float64)
    sdfg.add_scalar("element", dace.float64, transient=True)
    first = sdfg.add_state("pad")
    source, padded = first.add_read("T"), first.add_access("padded")
    outer, outer_exit = first.add_map("rows", {"i": "0:N+2"})
    inner, inner_exit = first.add_map("cols", {"j": "0:N+2"})
    clamped = "min(max(i - 1, 0), N - 1), min(max(j - 1, 0), N - 1)"
    if body == "copy":
        mid, out_conn, in_conn = first.add_access("element"), None, None
        read, write = dace.Memlet(data="T", subset=clamped, other_subset="0"), dace.Memlet("padded[i, j]")
    else:
        mid, out_conn, in_conn = first.add_tasklet("pad", {"v"}, {"o"}, body), "o", "v"
        read, write = dace.Memlet(f"T[{clamped}]"), dace.Memlet("padded[i, j]")
    first.add_memlet_path(source, outer, inner, mid, memlet=read, dst_conn=in_conn)
    first.add_memlet_path(mid, inner_exit, outer_exit, padded, memlet=write, src_conn=out_conn)
    out = first.add_access("out")
    first.add_mapped_tasklet(
        "centre",
        {"i": "0:N", "j": "0:N"},
        {"c": dace.Memlet("padded[i + 1, j + 1]"), "w": dace.Memlet("padded[i + 1, j]")},
        "o = c + w",
        {"o": dace.Memlet("out[i, j]")},
        external_edges=True,
        input_nodes={"padded": padded},
        output_nodes={"out": out},
    )
    second = sdfg.add_state_after(first, "stencil")
    target = "T" if in_place else "out"
    second.add_mapped_tasklet(
        "north_south",
        {"i": "0:N", "j": "0:N"},
        {
            "n": dace.Memlet("padded[i, j + 1]"),
            "s": dace.Memlet("padded[i + 2, j + 1]"),
            "x": dace.Memlet(f"{target}[i, j]"),
        },
        "o = x + n + s",
        {"o": dace.Memlet(f"{target}[i, j]")},
        external_edges=True,
    )
    sdfg.validate()
    return sdfg


def halo_reference(t: np.ndarray, in_place: bool = False) -> tuple[np.ndarray, np.ndarray]:
    padded = np.pad(t, 1, mode="edge")
    out = padded[1:-1, 1:-1] + padded[1:-1, :-2]
    north_south = padded[:-2, 1:-1] + padded[2:, 1:-1]
    return (t + north_south, out) if in_place else (t, out + north_south)


def run_halo(sdfg: dace.SDFG, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    t, out = t.copy(), np.zeros_like(t)
    sdfg(T=t, out=out, N=t.shape[0])
    return t, out


# Reproducer: hotspot's clamped halo gather kept a padded (N+2)^2 copy and a second map per stencil
def test_a_clamped_halo_gather_is_read_from_its_source_in_every_state():
    sdfg = halo_sdfg("halo_gather")
    # ForwardValues counts forwarded reads, not maps: one copy map, six reader edges.
    assert ForwardValues().apply_pass(sdfg, {}) == 6
    sdfg.validate()
    assert "padded" not in sdfg.arrays
    assert not any(isinstance(n, nodes.MapEntry) and n.map.label in ("rows", "cols") for n in sdfg.start_block.nodes())
    reads = [str(e.data.subset) for st in sdfg.states() for e in st.edges() if isinstance(e.dst, nodes.Tasklet)]
    # The reader's map ranges drop the clamps that cannot bind
    assert "i, j" in reads and "Max(0, i - 1), j" in reads and "Min(N - 1, i + 1), j" in reads
    t = np.random.default_rng(5).random((6, 6))
    new_t, out = run_halo(sdfg, t)
    ref_t, ref_out = halo_reference(t)
    assert np.allclose(out, ref_out) and np.allclose(new_t, ref_t)


def test_a_halo_gather_through_an_identity_tasklet_is_forwarded():
    sdfg = halo_sdfg("halo_gather_tasklet", body="o = v")
    # ForwardValues counts forwarded reads, not maps: one copy map, six reader edges.
    assert ForwardValues().apply_pass(sdfg, {}) == 6
    assert "padded" not in sdfg.arrays
    t = np.random.default_rng(6).random((5, 5))
    assert all(np.allclose(a, b) for a, b in zip(run_halo(sdfg, t), halo_reference(t)))


@pytest.mark.parametrize(
    "body, in_place",
    [
        ("o = v", True),  # a later state writes the source: its old values are gone
        ("o = 2.0 * v", False),  # not a copy
        ("o = math.sqrt(v) * math.exp(v)", False),  # an expensive producer stays materialized
    ],
)
def test_a_halo_gather_the_readers_cannot_recompute_is_kept(body: str, in_place: bool):
    sdfg = halo_sdfg(f"halo_kept_{len(body)}_{in_place}", body=body, in_place=in_place)
    reference = copy.deepcopy(sdfg)
    reference.name += "_reference"
    assert ForwardValues().apply_pass(sdfg, {}) is None
    assert "padded" in sdfg.arrays
    t = np.random.default_rng(7).random((5, 5))
    assert all(np.allclose(a, b) for a, b in zip(run_halo(sdfg, t), run_halo(reference, t)))


def test_a_halo_gather_written_with_wcr_is_kept():
    sdfg = halo_sdfg("halo_wcr", body="o = v")
    for edge in sdfg.start_block.edges():
        if edge.data.data == "padded" and isinstance(edge.src, nodes.Tasklet):
            edge.data.wcr = "lambda a, b: a + b"
    assert ForwardValues().apply_pass(sdfg, {}) is None
    assert "padded" in sdfg.arrays


def test_a_seed_copy_folded_into_by_a_wcr_state_is_kept():
    """``peak = src`` in one state, ``peak = max(peak, rows)`` as a WCR then a read in the next (jagged_softmax)."""
    sdfg = dace.SDFG("seed_then_wcr_max")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("src", [N], dace.float64)
    sdfg.add_array("rows", [N], dace.float64)
    sdfg.add_array("out", [N], dace.float64)
    sdfg.add_transient("peak", [N], dace.float64)
    seed, fold = sdfg.add_state("seed"), sdfg.add_state("fold")
    sdfg.add_edge(seed, fold, dace.InterstateEdge())
    seed.add_mapped_tasklet(
        "copy", {"i": "0:N"}, {"v": dace.Memlet("src[i]")}, "o = v", {"o": dace.Memlet("peak[i]")}, external_edges=True
    )
    peak = fold.add_access("peak")
    fold.add_mapped_tasklet(
        "fold",
        {"i": "0:N"},
        {"v": dace.Memlet("rows[i]")},
        "o = v",
        {"o": dace.Memlet("peak[i]", wcr="lambda a, b: max(a, b)")},
        external_edges=True,
        output_nodes={"peak": peak},
    )
    fold.add_mapped_tasklet(
        "store",
        {"i": "0:N"},
        {"v": dace.Memlet("peak[i]")},
        "o = v",
        {"o": dace.Memlet("out[i]")},
        external_edges=True,
        input_nodes={"peak": peak},
    )
    sdfg.validate()
    ForwardValues().apply_pass(sdfg, {})
    src, rows = np.arange(6.0), np.full(6, 2.5)
    out = np.zeros(6)
    sdfg(src=src, rows=rows, out=out, N=6)
    assert np.array_equal(out, np.maximum(src, rows))


def add_map(state: SDFGState, name: str, reads: dict[str, str], code: str, write: str, **access: dict) -> None:
    """A map over ``i`` with one tasklet: ``reads`` by connector, one ``write``."""
    inputs = {connector: dace.Memlet(read) for connector, read in reads.items()}
    state.add_mapped_tasklet(name, {"i": "0:N"}, inputs, code, {"o": dace.Memlet(write)}, external_edges=True, **access)


def advection_sdfg(update: str) -> dace.SDFG:
    """Two steps of ``s = q[1:N + 1]``, a branch that reads ``s`` in both arms, then ``flux = a + s`` and an update of
    ``q``. The ``update`` runs ``behind`` the last read of ``s``, ``between`` the copy and its reads, ``beside`` the last
    read without an order, or behind it with a copy that only the first step makes (``once``)."""
    sdfg = dace.SDFG(f"advection_{update}")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("flag", dace.int64)
    sdfg.add_array("q", [N + 1], dace.float64)
    for name in ("w", "flux"):
        sdfg.add_array(name, [N], dace.float64)
    for name in ("s", "a"):
        sdfg.add_transient(name, [N], dace.float64)
    steps = LoopRegion("steps", "t < 2", "t", "t = 0", "t = t + 1", sdfg=sdfg)
    sdfg.add_node(steps, is_start_block=True)
    first = steps.add_state("first", is_start_block=True)
    copied, middle = steps.add_state("copied"), steps.add_state("middle")
    steps.add_edge(first, copied, dace.InterstateEdge("t < 1" if update == "once" else None))
    if update == "once":
        steps.add_edge(first, middle, dace.InterstateEdge("t >= 1"))
    steps.add_edge(copied, middle, dace.InterstateEdge())
    add_map(copied, "copy", {"v": "q[i + 1]"}, "o = v", "s[i]")
    if update == "between":
        add_map(middle, "early", {"v": "w[i]"}, "o = v", "q[i + 1]")
    branch = ConditionalBlock("limiter")
    steps.add_node(branch)
    steps.add_edge(middle, branch, dace.InterstateEdge())
    for condition, factor in (("flag > 0", 2), (None, 3)):
        arm = ControlFlowRegion(f"times_{factor}", sdfg=sdfg)
        branch.add_branch(None if condition is None else CodeBlock(condition), arm)
        state = arm.add_state(f"scale_{factor}", is_start_block=True)
        add_map(state, f"scale_{factor}", {"v": "s[i]"}, f"o = {factor} * v", "a[i]")
        # State fusion leaves such edges out of a node that nothing runs before
        reader = next(node for node in state.data_nodes() if node.data == "s")
        weights = state.add_read("w")
        state.add_nedge(reader, weights, dace.Memlet())
        extra = state.add_access("flux")
        add_map(
            state, "seed", {"v": "w[i]"}, "o = v", "flux[i]", input_nodes={"w": weights}, output_nodes={"flux": extra}
        )
    last = steps.add_state("last")
    steps.add_edge(branch, last, dace.InterstateEdge())
    flux = last.add_access("flux")
    add_map(last, "sum", {"u": "a[i]", "v": "s[i]"}, "o = u + v", "flux[i]", output_nodes={"flux": flux})
    if update == "beside":
        add_map(last, "update", {"v": "w[i]"}, "o = v", "q[i + 1]")
    else:
        add_map(last, "update", {"v": "flux[i]"}, "o = 0.5 * v", "q[i + 1]", input_nodes={"flux": flux})
    sdfg.validate()
    return sdfg


# Reproducer: a write of q anywhere in the step kept the copies of its slices, two whole arrays per step (fv3_xppm, 64
# threads: 1424 ms, 1137 ms in 1.1.10)
@pytest.mark.parametrize(
    ("update", "forwarded"), [("behind", True), ("between", False), ("beside", False), ("once", False)]
)
def test_a_copy_is_forwarded_past_a_write_behind_its_readers_only(update: str, forwarded: bool):
    sdfg = advection_sdfg(update)
    reference = copy.deepcopy(sdfg)
    reference.name = f"{sdfg.name}_reference"

    ForwardValues().apply_pass(sdfg, {})
    sdfg.validate()

    assert ("s" not in sdfg.arrays) == forwarded
    if update == "beside":
        return  # the order of the update and the last read is open, so there is no one result
    rng = np.random.default_rng(11)
    q, w = rng.random(7), rng.random(6)
    results = []
    for program in (sdfg, reference):
        for flag in (0, 1):
            values, flux = q.copy(), np.zeros(6)
            program(q=values, w=w, flux=flux, N=6, flag=flag)
            results.append(np.concatenate([values, flux]))
    np.testing.assert_allclose(results[:2], results[2:], rtol=1e-14)


if __name__ == "__main__":
    test_a_transposed_column_copy_is_read_from_the_column()
    test_a_reader_that_writes_the_column_keeps_the_copy()
    test_a_clamped_halo_gather_is_read_from_its_source_in_every_state()
    test_a_halo_gather_through_an_identity_tasklet_is_forwarded()
    test_a_halo_gather_the_readers_cannot_recompute_is_kept("o = v", True)
    test_a_halo_gather_the_readers_cannot_recompute_is_kept("o = 2.0 * v", False)
    test_a_halo_gather_the_readers_cannot_recompute_is_kept("o = math.sqrt(v) * math.exp(v)", False)
    test_a_halo_gather_written_with_wcr_is_kept()
    test_a_seed_copy_folded_into_by_a_wcr_state_is_kept()
    for update, forwarded in (("behind", True), ("between", False), ("beside", False), ("once", False)):
        test_a_copy_is_forwarded_past_a_write_behind_its_readers_only(update, forwarded)
