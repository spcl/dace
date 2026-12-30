# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for :class:`~dace.transformation.passes.buffer_expansion.BufferExpansion`.

The pass privatises a loop-local transient scratch buffer -- one that is fully (re)written and
then read on every iteration, so it carries no value across iterations -- by giving it an extra
loop-indexed dimension. The tests cover:

* ``_loop_index`` sizing (the new dimension must hold one slot *per iteration*, an off-by-one here
  under-sizes the axis and the last iteration accesses out of bounds);
* the soundness guard ``defined_before_read`` -- it must credit a buffer defined before it is read
  each iteration (including a fill spread across several statements) and REFUSE a genuinely
  loop-carried buffer (accumulator / recurrence / reduction / partially-written);
* the ``_expand`` primitive -- expanding a scratch buffer that ``LoopToMap`` refuses turns the loop
  into a validated, bit-exact ``Map``;
* the pass as a whole -- it never grows an SDFG whose loop ``LoopToMap`` already accepts, and it is
  value-preserving.

SDFGs are built with the frontend where a ``@dace.program`` expresses the shape and by hand where a
specific edge topology (an accumulator's read-before-write, a WCR edge) is needed.
"""

import sys

import numpy as np
import pytest

import dace
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.buffer_expansion import BufferExpansion, iteration_private_buffers, rescues
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import finalize_for_target

N = dace.symbol("N")
M = dace.symbol("M")


# helpers
def _num_maps(sdfg: dace.SDFG) -> int:
    return len([n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry)])


def _num_loops(sdfg: dace.SDFG) -> int:
    return len([r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion) and r.loop_variable])


def _apply_loop_to_map(sdfg: dace.SDFG) -> int:
    from dace.transformation.interstate.loop_to_map import LoopToMap

    return sdfg.apply_transformations_repeated([LoopToMap])


def _single_loop(sdfg: dace.SDFG) -> LoopRegion:
    loops = [r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion) and r.loop_variable]
    assert len(loops) == 1, f"expected exactly one loop, found {len(loops)}"
    return loops[0]


def _expand_buffer(sdfg: dace.SDFG, loop: LoopRegion, name: str):
    """Invoke the pass's expansion primitive on ``name`` exactly as ``apply_pass`` would."""
    pass_obj = BufferExpansion()
    index, size = BufferExpansion._loop_index(loop)
    order = BufferExpansion._ambient_order(sdfg)
    return pass_obj._expand(sdfg, loop, name, index, size, order)


def _scratch_sdfg(buf_transient: bool, ndim: int = 1, base: int = 0):
    """A loop that fully overwrites a scratch buffer, then reads it back into ``out[i]``.

    ``for i in range(N): buf[base:base+M(,base:base+M)] = 2*a[i,...]; out[i] = sum(buf[...])``.
    With ``buf_transient=False`` the buffer is a plain array, so ``LoopToMap`` refuses the loop (the
    buffer write is not indexed by ``i``); expanding it unblocks the map. ``ndim`` picks a 1-D or
    2-D buffer; ``base`` shifts the accessed slice off zero.
    """
    sdfg = dace.SDFG(f"scratch_{ndim}d_b{base}_{'t' if buf_transient else 'n'}")
    if ndim == 1:
        sdfg.add_array("a", [N, M], dace.float64)
        sdfg.add_array("buf", [M + base], dace.float64, transient=buf_transient)
        buf_r = f"buf[{base} + j]"  # live slice is buf[base:base+M]
        a_r = "a[i, j]"
        wmap = rmap = dict(j="0:M")
    else:
        sdfg.add_array("a", [N, M, M], dace.float64)
        sdfg.add_array("buf", [M, M], dace.float64, transient=buf_transient)
        buf_r = "buf[j, k]"
        a_r = "a[i, j, k]"
        wmap = rmap = dict(j="0:M", k="0:M")
    sdfg.add_array("out", [N], dace.float64)

    loop = LoopRegion("lp", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    ws = loop.add_state("write", is_start_block=True)
    rs = loop.add_state("read")
    loop.add_edge(ws, rs, dace.InterstateEdge())

    ar = ws.add_read("a")
    bw = ws.add_access("buf")
    wme, wmx = ws.add_map("wmap", wmap)
    wt = ws.add_tasklet("w", {"x"}, {"y"}, "y = 2.0 * x")
    ws.add_memlet_path(ar, wme, wt, dst_conn="x", memlet=dace.Memlet(a_r))
    ws.add_memlet_path(wt, wmx, bw, src_conn="y", memlet=dace.Memlet(buf_r))

    br = rs.add_read("buf")
    ow = rs.add_access("out")
    rme, rmx = rs.add_map("rmap", rmap)
    rt = rs.add_tasklet("r", {"x"}, {"y"}, "y = x")
    rs.add_memlet_path(br, rme, rt, dst_conn="x", memlet=dace.Memlet(buf_r))
    rs.add_memlet_path(rt, rmx, ow, src_conn="y", memlet=dace.Memlet("out[i]", wcr="lambda p, q: p + q"))
    sdfg.validate()
    return sdfg, loop


# _loop_index -- the off-by-one guard
@pytest.mark.parametrize("lo,hi,count", [(0, 8, 8), (3, 11, 8), (0, 1, 1)])
# Reproducer: buffer_expansion: fix off-by-one OOB + probe mappability before scanning buffers (93540823cf)
def test_loop_index_reports_one_slot_per_iteration(lo, hi, count):
    """The private dimension must hold exactly one slot per iteration. ``get_loop_end`` returns the
    INCLUSIVE last value, so ``size`` is ``end - start + 1`` -- dropping the ``+1`` under-sizes the
    axis by one and the final iteration writes/reads out of bounds."""

    @dace.program
    def kern_loop_index_reports_one_slot_per_iteration(a: dace.float64[64], b: dace.float64[64]):
        for i in range(lo, hi):
            b[i] = a[i] * 2.0

    sdfg = kern_loop_index_reports_one_slot_per_iteration.to_sdfg(simplify=True)
    loop = _single_loop(sdfg)
    index, size = BufferExpansion._loop_index(loop)
    assert size == count, f"size {size} != iteration count {count} for range({lo},{hi})"
    # The index is 0-based (``i - start``) so it addresses [0, size).
    assert (index.subs(dace.symbol("i"), hi - 1) if hasattr(index, "subs") else index) == count - 1


# Reproducer: buffer_expansion: fix off-by-one OOB + probe mappability before scanning buffers (93540823cf)
def test_loop_index_symbolic_bound_full_count():
    """``for i in range(N)`` needs ``N`` slots (indices 0..N-1), not ``N-1``."""

    @dace.program
    def kern_loop_index_symbolic_bound_full_count(a: dace.float64[N], b: dace.float64[N]):
        for i in range(N):
            b[i] = a[i] * 2.0

    loop = _single_loop(kern_loop_index_symbolic_bound_full_count.to_sdfg(simplify=True))
    _, size = BufferExpansion._loop_index(loop)
    assert (size - N).simplify() == 0, f"symbolic size {size} should equal N"


# Reproducer: buffer_expansion: fix off-by-one OOB + probe mappability before scanning buffers (93540823cf)
def test_loop_index_refuses_non_unit_step():
    """Only unit-step loops qualify (the private dimension is indexed by ``i - start``)."""

    @dace.program
    def kern_loop_index_refuses_non_unit_step(a: dace.float64[64], b: dace.float64[64]):
        for i in range(0, 64, 2):
            b[i] = a[i] * 2.0

    loop = _single_loop(kern_loop_index_refuses_non_unit_step.to_sdfg(simplify=True))
    assert BufferExpansion._loop_index(loop) is None


# _expand -- expansion is bit-exact, correctly sized, and unblocks LoopToMap
# Reproducer: buffer_expansion: fix off-by-one OOB + probe mappability before scanning buffers (93540823cf)
def test_expand_1d_scratch_unblocks_loop_to_map_bit_exact():
    """A 1-D scratch buffer that ``LoopToMap`` refuses (non-iter-indexed write) becomes a validated
    ``Map`` after expansion, and the run matches the sequential baseline at full precision."""
    from dace.transformation.interstate.loop_to_map import LoopToMap

    n, m = 7, 5
    rng = np.random.default_rng(0)
    a = rng.random((n, m))
    expected = (2.0 * a).sum(axis=1)

    baseline, loop = _scratch_sdfg(buf_transient=False)
    assert not LoopToMap.can_be_applied_to(baseline, loop=loop), "baseline loop should be L2M-refused"
    out_base = np.zeros(n)
    baseline(a=a.copy(), buf=np.zeros(m), out=out_base, N=n, M=m)
    assert np.allclose(out_base, expected)

    sdfg, loop = _scratch_sdfg(buf_transient=False)
    _expand_buffer(sdfg, loop, "buf")
    exp_shape = list(sdfg.arrays["buf"].shape)
    assert len(exp_shape) == 2 and (exp_shape[0] - N).simplify() == 0, f"expected [N, M], got {exp_shape}"
    assert _apply_loop_to_map(sdfg) >= 1, "expansion should let LoopToMap fire"
    sdfg.validate()
    assert _num_maps(sdfg) >= 1 and _num_loops(sdfg) == 0
    out_map = np.zeros(n)
    sdfg(a=a.copy(), buf=np.zeros((n, m)), out=out_map, N=n, M=m)
    assert np.allclose(out_map, expected), f"expanded map result diverged: {out_map} vs {expected}"


# Reproducer: buffer_expansion: fix off-by-one OOB + probe mappability before scanning buffers (93540823cf)
def test_expand_places_axis_and_sizes_to_iteration_count():
    """C-order expansion prepends the new (slowest) axis, sized to the iteration count -- so the
    final iteration's slice is in bounds (the off-by-one regression)."""
    sdfg, loop = _scratch_sdfg(buf_transient=True)
    assert list(sdfg.arrays["buf"].shape) == [M]
    _expand_buffer(sdfg, loop, "buf")
    shape = list(sdfg.arrays["buf"].shape)
    assert len(shape) == 2, f"buffer should gain one dimension, got {shape}"
    assert (shape[0] - N).simplify() == 0, f"new leading axis must be N slots, got {shape[0]}"
    assert shape[1] == M


# Reproducer: buffer_expansion: fix off-by-one OOB + probe mappability before scanning buffers (93540823cf)
def test_expand_multidim_scratch_bit_exact():
    """A 2-D scratch buffer expands to 3-D and stays bit-exact through LoopToMap."""
    n, m = 4, 3
    rng = np.random.default_rng(1)
    a = rng.random((n, m, m))
    expected = (2.0 * a).sum(axis=(1, 2))

    from dace.transformation.interstate.loop_to_map import LoopToMap

    baseline, bloop = _scratch_sdfg(buf_transient=False, ndim=2)
    assert not LoopToMap.can_be_applied_to(baseline, loop=bloop), "baseline loop should be L2M-refused"
    out_base = np.zeros(n)
    baseline(a=a.copy(), buf=np.zeros((m, m)), out=out_base, N=n, M=m)
    assert np.allclose(out_base, expected)

    sdfg, loop = _scratch_sdfg(buf_transient=False, ndim=2)
    _expand_buffer(sdfg, loop, "buf")
    assert len(sdfg.arrays["buf"].shape) == 3
    assert _apply_loop_to_map(sdfg) >= 1, "expansion should let LoopToMap fire"
    sdfg.validate()
    out_map = np.zeros(n)
    sdfg(a=a.copy(), buf=np.zeros((n, m, m)), out=out_map, N=n, M=m)
    assert np.allclose(out_map, expected)


# Reproducer: buffer_expansion: fix off-by-one OOB + probe mappability before scanning buffers (93540823cf)
def test_expand_offset_base_subset_bit_exact():
    """A buffer whose live slice is offset off zero (``buf[2:2+M]``) expands and stays bit-exact --
    the new dimension is orthogonal to the existing (non-zero-based) access."""
    n, m, base = 6, 4, 2
    rng = np.random.default_rng(2)
    a = rng.random((n, m))
    expected = (2.0 * a).sum(axis=1)

    from dace.transformation.interstate.loop_to_map import LoopToMap

    baseline, bloop = _scratch_sdfg(buf_transient=False, base=base)
    assert not LoopToMap.can_be_applied_to(baseline, loop=bloop), "baseline loop should be L2M-refused"
    out_base = np.zeros(n)
    baseline(a=a.copy(), buf=np.zeros(m + base), out=out_base, N=n, M=m)
    assert np.allclose(out_base, expected)

    sdfg, loop = _scratch_sdfg(buf_transient=False, base=base)
    _expand_buffer(sdfg, loop, "buf")
    assert _apply_loop_to_map(sdfg) >= 1, "expansion should let LoopToMap fire"
    sdfg.validate()
    out_map = np.zeros(n)
    sdfg(a=a.copy(), buf=np.zeros((n, m + base)), out=out_map, N=n, M=m)
    assert np.allclose(out_map, expected)


# defined_before_read / _privatizable_buffers -- the soundness guard
def _fill(state, lo, hi, name="buf"):
    w = state.add_access(name)
    me, mx = state.add_map("wm", dict(j=f"{lo}:{hi}"))
    t = state.add_tasklet("t", {}, {"y"}, "y = 1.0")
    state.add_edge(me, None, t, None, dace.Memlet())
    state.add_memlet_path(t, mx, w, src_conn="y", memlet=dace.Memlet(f"{name}[j]"))


def _read(state, lo, hi, name="buf"):
    r = state.add_read(name)
    ow = state.add_access("out")
    me, mx = state.add_map("rm", dict(j=f"{lo}:{hi}"))
    t = state.add_tasklet("t", {"x"}, {"y"}, "y = x")
    state.add_memlet_path(r, me, t, dst_conn="x", memlet=dace.Memlet(f"{name}[j]"))
    state.add_memlet_path(t, mx, ow, src_conn="y", memlet=dace.Memlet("out[i]", wcr="lambda p, q: p + q"))


def _fill_read_loop(fills, read_hi):
    """Build a loop that ``_fill``s ``buf`` over the given ``(lo, hi)`` chunks (each in its own
    state), then reads ``buf[0:read_hi]``. Returns ``(sdfg, loop)``."""
    sdfg = dace.SDFG("fr")
    sdfg.add_array("out", [N], dace.float64)
    sdfg.add_symbol("M", dace.int32)
    sdfg.add_transient("buf", [2 * M], dace.float64)
    loop = LoopRegion("lp", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    prev = None
    for idx, (lo, hi) in enumerate(fills):
        st = loop.add_state(f"w{idx}", is_start_block=(idx == 0))
        _fill(st, lo, hi)
        if prev is not None:
            loop.add_edge(prev, st, dace.InterstateEdge())
        prev = st
    rd = loop.add_state("rd")
    loop.add_edge(prev, rd, dace.InterstateEdge())
    _read(rd, 0, read_hi)
    sdfg.validate()
    return sdfg, loop


# Reproducer: buffer_expansion: fix off-by-one OOB + probe mappability before scanning buffers (93540823cf)
def test_guard_accepts_multi_statement_union_fill():
    """``buf[0:M] = ...; buf[M:2*M] = ...`` read back as ``buf[0:2*M]``: the two writes TOGETHER
    cover the read, so the buffer is defined-before-read and privatisable. This is the pass's
    ``defined_before_read`` extension for multi-statement fills.

    Detection is widened, but the ``LoopToMap`` oracle still gates *expansion*: this buffer is a
    loop-local transient that ``LoopToMap`` already privatises, so the loop is already a Map
    candidate and the pass must NOT grow it (no needless expansion)."""
    sdfg, loop = _fill_read_loop([(0, "M"), ("M", "2*M")], "2*M")
    assert BufferExpansion.defined_before_read(loop, "buf") is True
    assert "buf" in BufferExpansion()._privatizable_buffers(sdfg, loop)
    shape_before = list(sdfg.arrays["buf"].shape)
    assert BufferExpansion().apply_pass(sdfg, {}) is None, "already-mappable loop must not be grown"
    assert list(sdfg.arrays["buf"].shape) == shape_before


# Reproducer: buffer_expansion: fix off-by-one OOB + probe mappability before scanning buffers (93540823cf)
def test_guard_refuses_partial_fill_uninitialized_read():
    """Only ``buf[0:M]`` is written but ``buf[0:2*M]`` is read -- the upper half is uninitialised
    (carried across iterations). The guard must refuse."""
    sdfg, loop = _fill_read_loop([(0, "M")], "2*M")
    assert BufferExpansion.defined_before_read(loop, "buf") is False
    assert "buf" not in BufferExpansion()._privatizable_buffers(sdfg, loop)


@pytest.mark.parametrize("filled, private", [("N", False), ("M", True)])
def test_guard_reads_the_stores_inside_a_map(filled, private):
    """The memlet behind the map names all of ``buf``, whatever part the map fills."""
    sdfg, loop = _scratch_sdfg(buf_transient=True)
    state = next(state for state in loop.states() if state.label == "write")
    entry = next(node for node in state.nodes() if isinstance(node, nodes.MapEntry))
    entry.map.range = dace.subsets.Range.from_string(f"0:{filled}")
    store = next(e for e in state.edges() if isinstance(e.src, nodes.MapExit))
    store.data = dace.Memlet("buf[0:M]")
    sdfg.validate()
    assert BufferExpansion.defined_before_read(loop, "buf") is private


# Reproducer: buffer_expansion: fix off-by-one OOB + probe mappability before scanning buffers (93540823cf)
def test_guard_refuses_gap_tiling():
    """``buf[0:M]`` and ``buf[M+1:2*M]`` leave a hole at index ``M``; the union does not cover
    ``buf[0:2*M]`` so the guard refuses (no inequality is allowed to paper over the gap)."""
    sdfg, loop = _fill_read_loop([(0, "M"), ("M + 1", "2*M")], "2*M")
    assert BufferExpansion.defined_before_read(loop, "buf") is False


def _rmw_accumulator_sdfg():
    """A read-before-write scalar accumulator: ``for i: t = s; s = t + a[i]`` -- ``s`` carries its
    value across iterations through transient ``t`` (two body states)."""
    sdfg = dace.SDFG("rmw_rmw_accumulator_sdfg")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_transient("s", [1], dace.float64)
    sdfg.add_transient("t", [1], dace.float64)
    loop = LoopRegion("lp", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    ra = loop.add_state("read_s", is_start_block=True)
    sr = ra.add_read("s")
    tw = ra.add_write("t")
    tr = ra.add_tasklet("mv", {"x"}, {"y"}, "y = x")
    ra.add_edge(sr, None, tr, "x", dace.Memlet("s[0]"))
    ra.add_edge(tr, "y", tw, None, dace.Memlet("t[0]"))
    wb = loop.add_state("write_s")
    trr = wb.add_read("t")
    arr = wb.add_read("a")
    sw = wb.add_write("s")
    at = wb.add_tasklet("acc", {"p", "q"}, {"r"}, "r = p + q")
    wb.add_edge(trr, None, at, "p", dace.Memlet("t[0]"))
    wb.add_edge(arr, None, at, "q", dace.Memlet("a[i]"))
    wb.add_edge(at, "r", sw, None, dace.Memlet("s[0]"))
    loop.add_edge(ra, wb, dace.InterstateEdge())
    sdfg.validate()
    return sdfg, loop


# Reproducer: buffer_expansion: fix off-by-one OOB + probe mappability before scanning buffers (93540823cf)
def test_guard_refuses_read_before_write_accumulator():
    """The canonical accumulator (``s`` read at the top of the iteration, before it is written)
    carries a value across iterations. The guard must refuse ``s`` -- privatising it would drop the
    accumulation -- while still recognising the genuinely-scratch transient ``t`` (written then read
    each iteration) as privatisable. Expanding ``t`` cannot make the ``s``-carried loop mappable, so
    the pass's oracle keeps no expansion and ``apply_pass`` returns ``None``."""
    sdfg, loop = _rmw_accumulator_sdfg()
    assert BufferExpansion.defined_before_read(loop, "s") is False, "carried accumulator must be refused"
    assert BufferExpansion.defined_before_read(loop, "t") is True, "written-then-read scratch is fine"
    assert BufferExpansion()._privatizable_buffers(sdfg, loop) == ["t"]
    # The loop is not parallelisable (``s`` is carried); expanding ``t`` does not change that, so the
    # speculative expansion is reverted and nothing is kept.
    assert BufferExpansion().apply_pass(sdfg, {}) is None
    assert list(sdfg.arrays["t"].shape) == [1], "reverted expansion must restore the buffer shape"


# Reproducer: buffer_expansion: fix off-by-one OOB + probe mappability before scanning buffers (93540823cf)
def test_guard_refuses_wcr_reduction_edge():
    """A write-conflict (WCR/reduction) edge on the buffer is a genuine accumulation, not a scratch
    fill; the guard refuses immediately."""
    sdfg = dace.SDFG("wcr")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("out", [N], dace.float64)
    sdfg.add_transient("acc", [1], dace.float64)
    loop = LoopRegion("lp", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("b", is_start_block=True)
    ar = body.add_read("a")
    aw = body.add_access("acc")
    ow = body.add_access("out")
    t = body.add_tasklet("r", {"x"}, {"y"}, "y = x")
    body.add_edge(ar, None, t, "x", dace.Memlet("a[i]"))
    body.add_edge(t, "y", aw, None, dace.Memlet("acc[0]", wcr="lambda p, q: p + q"))
    t2 = body.add_tasklet("u", {"x"}, {"y"}, "y = x")
    body.add_edge(aw, None, t2, "x", dace.Memlet("acc[0]"))
    body.add_edge(t2, "y", ow, None, dace.Memlet("out[i]"))
    sdfg.validate()
    assert BufferExpansion.defined_before_read(loop, "acc") is False


# Reproducer: buffer_expansion: fix off-by-one OOB + probe mappability before scanning buffers (93540823cf)
def test_recurrence_a_i_from_a_i_minus_one_not_expanded_and_preserved():
    """A first-order recurrence ``a[i] = a[i-1] + b[i]`` carries a value across iterations through
    ``a``. The pass must not expand it, and the loop must stay sequential + value-preserving."""

    @dace.program
    def kern_recurrence_a_i_from_a_i_minus_one_not_expanded_and_preserved(a: dace.float64[N], b: dace.float64[N]):
        for i in range(1, N):
            a[i] = a[i - 1] + b[i]

    n = 16
    rng = np.random.default_rng(3)
    a0 = rng.random(n)
    b = rng.random(n)
    ref = a0.copy()
    for i in range(1, n):
        ref[i] = ref[i - 1] + b[i]

    sdfg = kern_recurrence_a_i_from_a_i_minus_one_not_expanded_and_preserved.to_sdfg(simplify=True)
    loops_before = _num_loops(sdfg)
    assert BufferExpansion().apply_pass(sdfg, {}) is None, "a recurrence must not be expanded"
    assert _num_loops(sdfg) == loops_before
    out = a0.copy()
    sdfg(a=out, b=b.copy(), N=n)
    assert np.allclose(out, ref)


# pass-level behaviour -- no needless growth, value-preserving
# Reproducer: buffer_expansion: fix off-by-one OOB + probe mappability before scanning buffers (93540823cf)
def test_no_growth_when_loop_to_map_already_accepts():
    """A loop-local *transient* scratch buffer is one ``LoopToMap`` already privatises on its own,
    so expanding it would only grow the SDFG. The pass must leave it untouched (return ``None`` and
    keep the buffer's shape)."""
    sdfg, loop = _scratch_sdfg(buf_transient=True)
    shape_before = list(sdfg.arrays["buf"].shape)
    assert BufferExpansion().apply_pass(sdfg, {}) is None
    assert list(sdfg.arrays["buf"].shape) == shape_before, "buffer must not grow when it does not help"


# Reproducer: buffer_expansion: fix off-by-one OOB + probe mappability before scanning buffers (93540823cf)
def test_pass_is_value_preserving_end_to_end():
    """Running the pass (a no-op here, since ``LoopToMap`` accepts the transient scratch loop) then
    ``LoopToMap`` compiles to a map whose result matches the sequential baseline."""

    @dace.program
    def kern_pass_is_value_preserving_end_to_end(a: dace.float64[N, M], out: dace.float64[N]):
        for i in range(N):
            buf = np.empty(M, dace.float64)
            for j in range(M):
                buf[j] = a[i, j] * 2.0
            acc = 0.0
            for j in range(M):
                acc += buf[j]
            out[i] = acc

    n, m = 5, 4
    rng = np.random.default_rng(4)
    a = rng.random((n, m))
    expected = (2.0 * a).sum(axis=1)

    sdfg = kern_pass_is_value_preserving_end_to_end.to_sdfg(simplify=True)
    BufferExpansion().apply_pass(sdfg, {})
    sdfg.validate()
    _apply_loop_to_map(sdfg)
    sdfg.validate()
    out = np.zeros(n)
    sdfg(a=a.copy(), out=out, N=n, M=m)
    assert np.allclose(out, expected)


# Reproducer: buffer_expansion: fix off-by-one OOB + probe mappability before scanning buffers (93540823cf)
def test_view_operand_is_not_expanded():
    """A ``data.View`` (a reshape/alias of another array) must never be expanded -- widening the
    dimension it presents to its consumer corrupts the aliased shape."""

    @dace.program
    def kern_view_operand_is_not_expanded(a: dace.float64[N, M], out: dace.float64[N]):
        for i in range(N):
            row = a[i]  # a view onto a[i, :]
            out[i] = np.sum(row * 2.0)

    sdfg = kern_view_operand_is_not_expanded.to_sdfg(simplify=True)
    views = [name for name, d in sdfg.arrays.items() if isinstance(d, dace.data.View)]
    result = BufferExpansion().apply_pass(sdfg, {})
    # No view may appear in any expansion result.
    if result:
        for arrs in result.values():
            assert not (set(arrs) & set(views))


def forked_body_sdfg(name: str):
    """``for i: m = M; buf[0:m] = 2 * a[i, :]; if i % 2 == 0: pass; out[i] = sum(buf[0:m])``, the ``if`` a fork of
    interstate edges. ``LoopToMap`` follows no fork back to the store and counts ``buf`` as carried, the
    define-before-read guard follows every path and proves it private."""
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("m", dace.int64)
    sdfg.add_array("a", [N, M], dace.float64)
    sdfg.add_array("out", [N], dace.float64)
    sdfg.add_transient("buf", [M], dace.float64)
    loop = LoopRegion("lp", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    head = loop.add_state("head", is_start_block=True)
    ws, even, odd, rs = (loop.add_state(label) for label in ("write", "even", "odd", "read"))
    loop.add_edge(head, ws, dace.InterstateEdge(assignments={"m": "M"}))
    loop.add_edge(ws, even, dace.InterstateEdge("i % 2 == 0"))
    loop.add_edge(ws, odd, dace.InterstateEdge("i % 2 != 0"))
    loop.add_edge(even, rs, dace.InterstateEdge())
    loop.add_edge(odd, rs, dace.InterstateEdge())
    source, target = {"x": dace.Memlet("a[i, j]")}, {"y": dace.Memlet("buf[j]")}
    ws.add_mapped_tasklet("w", {"j": "0:m"}, source, "y = 2.0 * x", target, external_edges=True)
    source, target = {"x": dace.Memlet("buf[j]")}, {"y": dace.Memlet("out[i]", wcr="lambda p, q: p + q")}
    rs.add_mapped_tasklet("r", {"j": "0:m"}, source, "y = x", target, external_edges=True)
    sdfg.validate()
    return sdfg


def test_parallelize_loops_lifts_a_loop_refused_on_its_scratch_buffer_by_expanding_it():
    """The loop maps only once the buffer has one copy per iteration, which the lift makes."""
    from dace.transformation.passes.parallelization.parallelize_loops import ParallelizeLoops, loop_parallelizes

    sdfg = forked_body_sdfg("pl_expands_buffers")
    loop = next(b for b in sdfg.nodes() if isinstance(b, LoopRegion))
    assert not loop_parallelizes(loop)
    ParallelizeLoops().apply_pass(sdfg, {})
    sdfg.validate()
    assert _num_loops(sdfg) == 0 and [str(d) for d in sdfg.arrays["buf"].shape] == ["N", "M"]
    n, m = 6, 5
    a = np.random.default_rng(7).random((n, m))
    out = np.zeros(n)
    sdfg(a=a, out=out, N=n, M=m)
    assert np.allclose(out, 2.0 * a.sum(axis=1))


@pytest.mark.parametrize("nested", [False, True])
def test_a_buffer_a_nested_sdfg_reads_is_not_expanded(nested):
    """The nested SDFG declares ``buf`` as ``[M]``: with ``buf`` expanded to ``[N, M]`` its connector named another
    shape and propagation raised."""
    sdfg = dace.SDFG(f"buffer_into_nested_{nested}")
    sdfg.add_symbol("M", dace.int64)
    for name in ("a", "out"):
        sdfg.add_array(name, [N, M], dace.float64)
    sdfg.add_transient("buf", [M], dace.float64)
    loop = LoopRegion("rows", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    fill = loop.add_state("fill", is_start_block=True)
    source, target = {"x": dace.Memlet("a[i, k]")}, {"y": dace.Memlet("buf[k]")}
    fill.add_mapped_tasklet("fill", {"k": "0:M"}, source, "y = x", target, external_edges=True)
    use = loop.add_state_after(fill, "use")
    source, target = {"x": dace.Memlet("buf[k]")}, {"y": dace.Memlet("out[i, k]")}
    if not nested:
        use.add_mapped_tasklet("use", {"k": "0:M"}, source, "y = x", target, external_edges=True)
    else:
        body = dace.SDFG("body")
        body.add_symbol("i", dace.int64)
        body.add_symbol("M", dace.int64)
        body.add_array("buf", [M], dace.float64)
        body.add_array("out", [N, M], dace.float64)
        body.add_state().add_mapped_tasklet("use", {"k": "0:M"}, source, "y = x", target, external_edges=True)
        node = use.add_nested_sdfg(body, {"buf"}, {"out"}, {"i": "i", "N": "N", "M": "M"})
        use.add_edge(use.add_read("buf"), None, node, "buf", dace.Memlet("buf[0:M]"))
        use.add_edge(node, "out", use.add_write("out"), None, dace.Memlet("out[0:N, 0:M]"))
    sdfg.validate()
    assert rescues(sdfg, loop, "buf") != nested


def test_expansion_gives_a_copy_that_names_only_its_target_its_own_slot():
    """``flat[0:2 * M]`` on the edge ``table -> flat`` says nothing of ``table``: expanded, the copy reads slot ``i``."""
    sdfg = dace.SDFG("expand_raveled_copy")
    sdfg.add_array("a", [N, 2, M], dace.float64)
    sdfg.add_array("out", [N, 2 * M], dace.float64)
    sdfg.add_transient("table", [2, M], dace.float64)
    loop = LoopRegion("rows", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    fill = loop.add_state("fill", is_start_block=True)
    fill.add_nedge(fill.add_read("a"), fill.add_write("table"), dace.Memlet("a[i, 0:2, 0:M] -> [0:2, 0:M]"))
    ravel = loop.add_state_after(fill, "ravel")
    ravel.add_nedge(ravel.add_read("table"), ravel.add_write("out"), dace.Memlet("out[i, 0:2*M]"))
    sdfg.validate()
    _expand_buffer(sdfg, loop, "table")
    sdfg.validate()
    (edge,) = ravel.edges()
    assert str(edge.data.other_subset) == "i, 0:2, 0:M"


def growing_scratch_sdfg(size: str) -> dace.SDFG:
    """``for i in range(N): buf[0:size] = 2 * a[0:size]; out[i, 0:size] = buf[0:size]``, ``buf`` of ``size``."""
    sdfg = dace.SDFG("growing_scratch")
    sdfg.add_array("a", [M], dace.float64)
    sdfg.add_array("out", [N, M], dace.float64)
    sdfg.add_array("buf", [size], dace.float64, transient=True)
    loop = LoopRegion("steps", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    fill = loop.add_state("fill", is_start_block=True)
    fill.add_mapped_tasklet(
        "twice",
        {"k": f"0:{size}"},
        {"x": dace.Memlet("a[k]")},
        "y = 2 * x",
        {"y": dace.Memlet("buf[k]")},
        external_edges=True,
    )
    use = loop.add_state_after(fill, "use")
    use.add_nedge(use.add_read("buf"), use.add_write("out"), dace.Memlet(f"buf[0:{size}] -> [i, 0:{size}]"))
    sdfg.validate()
    return sdfg


@pytest.mark.parametrize("size, admitted", [("i + 1", False), ("2**i", False), ("M", True)])
def test_a_buffer_sized_by_the_loop_variable_is_not_expanded(size, admitted):
    """``buf[N, i + 1]`` ahead of the loop has no size, and each iteration would index it with other strides."""
    sdfg = growing_scratch_sdfg(size)
    loop = _single_loop(sdfg)
    assert rescues(sdfg, loop, "buf") == admitted
    assert (iteration_private_buffers(sdfg, loop, {"buf"}) is not None) == admitted


def test_a_buffer_sized_by_a_symbol_the_loop_assigns_is_not_expanded():
    sdfg = growing_scratch_sdfg("i + 1")
    loop = _single_loop(sdfg)
    sdfg.add_symbol("n", dace.int64)
    head = loop.add_state_before(loop.start_block, "head", is_start_block=True, assignments={"n": "i + 1"})
    assert head is loop.start_block
    sdfg.arrays["buf"].set_shape([dace.symbol("n")])
    assert not rescues(sdfg, loop, "buf")


R = dace.symbol("R", dace.int64, positive=True)
K = dace.symbol("K", dace.int64, positive=True)


@dace.program
def growing_powers(a: dace.float64[R**K], y: dace.float64[R**K]):
    """stockham_fft's twiddle factors: a step fills a buffer of ``R**i`` values, and the loop carries ``y``."""
    for i in range(K):
        factor = np.exp(a[: R**i] / (i + 2))
        total = 0.0
        for k in range(R**i):
            total = total * 0.5 + factor[k] * y[k]
        y[i] = total


@dace.program
def growing_rows(a: dace.float64[N], y: dace.float64[N]):
    for i in range(N):
        factor = np.exp(a[: i + 1] / (i + 2))
        total = 0.0
        for k in range(i + 1):
            total = total * 0.5 + factor[k] * y[k]
        y[i] = total


# Reproducer: the buffer became ``factor[N, i + 1]``, allocated ahead of the loop with a size that had no value
@pytest.mark.parametrize(
    "program, symbols, sizes",
    [
        (growing_powers, {"R": 2, "K": 6}, [2**i for i in range(6)]),
        (growing_rows, {"N": 40}, [i + 1 for i in range(40)]),
    ],
)
def test_a_buffer_that_grows_with_the_loop_keeps_the_values(program, symbols, sizes):
    sdfg = program.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    expanded = [
        (name, desc.shape)
        for sd in sdfg.all_sdfgs_recursive()
        for name, desc in sd.arrays.items()
        if desc.transient and len(desc.shape) > 1
    ]
    assert not expanded
    finalize_for_target(sdfg, "cpu")
    rng = np.random.default_rng(1)
    length = 64 if program is growing_powers else 40
    a, y = rng.random(length), rng.random(length)
    expected = y.copy()
    for i, size in enumerate(sizes):
        total = 0.0
        for k in range(size):
            total = total * 0.5 + np.exp(a[k] / (i + 2)) * expected[k]
        expected[i] = total
    sdfg(a=a, y=y, **symbols)
    np.testing.assert_allclose(y, expected, rtol=1e-12)


# Reproducer (never remove): the loop temporary a later `if` reads was widened to one slot per iteration, which
# left the condition naming a value nothing defines.
def test_a_temporary_read_by_a_later_condition_stays_a_scalar():
    @dace.program
    def later_condition(a: dace.float64[20], b: dace.float64[20], out: dace.float64[1]):
        t = 0.0
        for i in range(20):
            t = a[i] * 2
            b[i] = t
        if t > 5:
            out[0] = 1.0

    a, b, out = np.arange(20.0), np.zeros(20), np.zeros(1)
    sdfg = later_condition.to_sdfg()
    canonicalize(sdfg, target="cpu")
    sdfg(a=a, b=b, out=out)
    assert out[0] == 1.0
    assert np.array_equal(b, 2 * a)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
