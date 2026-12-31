# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A loop-carried buffer indexed by a periodic subscript must never be split as if per-iteration.

``buf[j % 4]`` aliases every fourth iteration, so distributing the recurrence into a
read loop and a write loop drops the carried shift and changes every later row value.
Only an affine point index (``buf[j]``) names a different element per iteration.
"""

import numpy as np
import pytest
import sympy

import dace
from dace.sdfg.nodes import AccessNode
from dace.sdfg.state import LoopRegion
from dace.subsets import Range
from dace.transformation.passes.canonicalize.loop_distribution import DistributeLoops, iteration_distinct
from dace.transformation.passes.canonicalize.pipeline import canonicalize


@dace.program
def mod_recurrence(img: dace.float64[16, 16], y1: dace.float64[16, 16]):
    buf = dace.define_local([4], dace.float64)
    for i in range(16):

        @dace.tasklet
        def reset():
            o0 >> buf[0]
            o1 >> buf[1]
            o2 >> buf[2]
            o3 >> buf[3]
            o0 = 0
            o1 = 0
            o2 = 0
            o3 = 0

        for j in range(16):

            @dace.tasklet
            def comp():
                in_img << img[i, j]
                in_b << buf[j % 4]
                out_y >> y1[i, j]
                out_y = in_img + in_b

            @dace.tasklet
            def shift():
                in_y << y1[i, j]
                out_b >> buf[j % 4]
                out_b = in_y


@dace.program
def mod3_recurrence(img: dace.float64[16, 16], y1: dace.float64[16, 16]):
    buf = dace.define_local([3], dace.float64)
    for i in range(16):

        @dace.tasklet
        def reset():
            o0 >> buf[0]
            o1 >> buf[1]
            o2 >> buf[2]
            o0 = 0
            o1 = 0
            o2 = 0

        for j in range(16):

            @dace.tasklet
            def comp():
                in_img << img[i, j]
                in_b << buf[j % 3]
                out_y >> y1[i, j]
                out_y = in_img + in_b

            @dace.tasklet
            def shift():
                in_y << y1[i, j]
                out_b >> buf[j % 3]
                out_b = in_y


@dace.program
def offset_recurrence(img: dace.float64[16, 16], y1: dace.float64[16, 16]):
    buf = dace.define_local([4], dace.float64)
    for i in range(16):

        @dace.tasklet
        def reset():
            o0 >> buf[0]
            o1 >> buf[1]
            o2 >> buf[2]
            o3 >> buf[3]
            o0 = 0
            o1 = 0
            o2 = 0
            o3 = 0

        for j in range(16):

            @dace.tasklet
            def comp():
                in_img << img[i, j]
                in_b << buf[(j + 1) % 4]
                out_y >> y1[i, j]
                out_y = in_img + in_b

            @dace.tasklet
            def shift():
                in_y << y1[i, j]
                out_b >> buf[(j + 1) % 4]
                out_b = in_y


@dace.program
def tail_recurrence(img: dace.float64[18, 16], y1: dace.float64[18, 16], tail: dace.float64[18]):
    buf = dace.define_local([4], dace.float64)
    for i in range(18):

        @dace.tasklet
        def reset():
            o0 >> buf[0]
            o1 >> buf[1]
            o2 >> buf[2]
            o3 >> buf[3]
            o0 = 0
            o1 = 0
            o2 = 0
            o3 = 0

        for j in range(16):

            @dace.tasklet
            def comp():
                in_img << img[i, j]
                in_b << buf[j % 4]
                out_y >> y1[i, j]
                out_y = in_img + in_b

            @dace.tasklet
            def shift():
                in_y << y1[i, j]
                out_b >> buf[j % 4]
                out_b = in_y

        @dace.tasklet
        def tailuse():
            in_b0 << buf[0]
            in_b1 << buf[1]
            in_b2 << buf[2]
            in_b3 << buf[3]
            out_t >> tail[i]
            out_t = in_b0 + in_b1 + in_b2 + in_b3


@dace.program
def affine_recurrence(img: dace.float64[16, 16], y1: dace.float64[16, 16]):
    buf = dace.define_local([16], dace.float64)
    for i in range(16):
        for k in range(16):

            @dace.tasklet
            def rset():
                o >> buf[k]
                o = 0

        for j in range(16):

            @dace.tasklet
            def comp():
                in_img << img[i, j]
                in_b << buf[j]
                out_y >> y1[i, j]
                out_y = in_img + in_b

            @dace.tasklet
            def shift():
                in_y << y1[i, j]
                out_b >> buf[j]
                out_b = in_y


K = dace.symbol("K")


@dace.program
def zero_slope_recurrence(img: dace.float64[16, 16], y1: dace.float64[16, 16], stride: dace.float64[K]):
    buf = dace.define_local([16], dace.float64)
    for i in range(16):
        for k in range(16):

            @dace.tasklet
            def rset():
                o >> buf[k]
                o = 0

        for j in range(16):

            @dace.tasklet
            def comp():
                in_img << img[i, j]
                in_b << buf[(K - 1) * j]
                out_y >> y1[i, j]
                out_y = in_img + in_b

            @dace.tasklet
            def shift():
                in_y << y1[i, j]
                out_b >> buf[(K - 1) * j]
                out_b = in_y


@dace.program
def view_recurrence(img: dace.float64[16, 16], y1: dace.float64[16, 16]):
    buf = dace.define_local([4], dace.float64)
    for i in range(16):
        vw = buf[0:2]

        @dace.tasklet
        def reset():
            o0 >> buf[0]
            o1 >> buf[1]
            o2 >> buf[2]
            o3 >> buf[3]
            o0 = 0
            o1 = 0
            o2 = 0
            o3 = 0

        for j in range(16):

            @dace.tasklet
            def comp():
                in_img << img[i, j]
                in_b << vw[j % 2]
                out_y >> y1[i, j]
                out_y = in_img + in_b

            @dace.tasklet
            def shift():
                in_y << y1[i, j]
                out_b >> buf[j % 4]
                out_b = in_y


@dace.program
def unreset_recurrence(img: dace.float64[16, 16], y1: dace.float64[16, 16]):
    buf = dace.define_local([4], dace.float64)
    for i in range(16):
        for j in range(16):

            @dace.tasklet
            def comp():
                in_img << img[i, j]
                in_b << buf[j % 4]
                out_y >> y1[i, j]
                out_y = in_img + in_b

            @dace.tasklet
            def shift():
                in_y << y1[i, j]
                out_b >> buf[j % 4]
                out_b = in_y


def _ref_mod(img, width, offset=0):
    out = np.zeros_like(img)
    for i in range(img.shape[0]):
        buf = [0.0] * width
        for j in range(img.shape[1]):
            k = (j + offset) % width
            y = img[i, j] + buf[k]
            buf[k] = y
            out[i, j] = y
    return out


def _run_exact(sdfg, call, expected):
    sdfg.validate()
    sdfg(**call)
    for name, want in expected.items():
        assert np.array_equal(call[name], want), name


def _buf_write_subsets(sdfg):
    """Subsets addressing ``buf`` as a destination, either side of the memlet."""
    found = []
    for sd in sdfg.all_sdfgs_recursive():
        for st in sd.states():
            for e in st.edges():
                if e.data is None or not (isinstance(e.dst, AccessNode) and e.dst.data == "buf"):
                    continue
                found.extend(str(side) for side in (e.data.subset, e.data.other_subset) if side is not None)
    return found


def _sequential_loops(sdfg):
    return [r for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion)]


def test_mod_recurrence_keeps_carried_write_and_exact_values():
    """Canonicalize keeps the sequential recurrence, its reset and its periodic carried write."""
    img = np.arange(256, dtype=np.float64).reshape(16, 16) / 256.0
    expected = _ref_mod(img, 4)
    for simplify in (True, False):
        sdfg = mod_recurrence.to_sdfg(simplify=simplify)
        if simplify:
            sdfg.simplify()
        got = np.zeros_like(img)
        sdfg(img=img, y1=got)
        assert np.array_equal(got, expected)
    sdfg = mod_recurrence.to_sdfg(simplify=True)
    sdfg.simplify()
    canonicalize(sdfg, validate_all=False)
    sdfg.validate()
    assert [r.loop_variable for r in _sequential_loops(sdfg)] == ["j"]
    writes = _buf_write_subsets(sdfg)
    for name in ("0", "1", "2", "3"):
        assert name in writes
    assert any("mod" in w.lower() for w in writes), writes
    got = np.zeros_like(img)
    _run_exact(sdfg, {"img": img, "y1": got}, {"y1": expected})
    canonicalize(sdfg, validate_all=False)
    sdfg.validate()
    assert [r.loop_variable for r in _sequential_loops(sdfg)] == ["j"]
    assert any("mod" in w.lower() for w in _buf_write_subsets(sdfg))
    got2 = np.zeros_like(img)
    _run_exact(sdfg, {"img": img, "y1": got2}, {"y1": expected})


def test_distribute_loops_refuses_mod_without_mutating():
    """The pass itself declines the periodic recurrence and leaves the graph bit-identical."""
    sdfg = mod_recurrence.to_sdfg(simplify=True)
    sdfg.simplify()
    before = sdfg.to_json()
    assert DistributeLoops().apply_pass(sdfg, {}) is None
    assert sdfg.to_json() == before
    sdfg.validate()


@pytest.mark.parametrize(
    "program,width,offset",
    [(mod3_recurrence, 3, 0), (offset_recurrence, 4, 1)],
)
def test_other_moduli_keep_exact_values(program, width, offset):
    """Other positive moduli and offsets stay exact through canonicalize."""
    img = np.arange(256, dtype=np.float64).reshape(16, 16) / 256.0
    sdfg = program.to_sdfg(simplify=True)
    sdfg.simplify()
    canonicalize(sdfg, validate_all=False)
    got = np.zeros_like(img)
    _run_exact(sdfg, {"img": img, "y1": got}, {"y1": _ref_mod(img, width, offset)})


def test_tail_use_after_mod_recurrence_is_exact():
    """A non-multiple row count with a post-loop read of the whole buffer stays exact."""
    img = np.arange(18 * 16, dtype=np.float64).reshape(18, 16) / (18 * 16)
    y1 = _ref_mod(img, 4)
    tail = np.zeros(18)
    for i in range(18):
        # Recompute the final buffer independently: last write to slot k is row element j=12+k.
        tail[i] = sum(y1[i, 12 + k] for k in range(4))
    sdfg = tail_recurrence.to_sdfg(simplify=True)
    sdfg.simplify()
    canonicalize(sdfg, validate_all=False)
    got_y1 = np.zeros_like(img)
    got_tail = np.zeros(18)
    _run_exact(sdfg, {"img": img, "y1": got_y1, "tail": got_tail}, {"y1": y1, "tail": tail})


def test_affine_recurrence_still_parallelizes():
    """The affine control is not over-refused: canonicalize leaves no sequential loop."""
    img = np.arange(256, dtype=np.float64).reshape(16, 16) / 256.0
    sdfg = affine_recurrence.to_sdfg(simplify=True)
    sdfg.simplify()
    canonicalize(sdfg, validate_all=False)
    sdfg.validate()
    assert _sequential_loops(sdfg) == []
    got = np.zeros_like(img)
    _run_exact(sdfg, {"img": img, "y1": got}, {"y1": _ref_mod(img, 16)})


AFFINE_POINT_CASES = [
    ("j", True),
    ("2 * j", True),
    ("j % 4", False),
    ("Mod(j, 4)", False),
    ("py_mod(j, 4)", False),
    ("Mod(j, m)", False),
    ("(j + 1) % 4", False),
    ("0:4", False),
    ("m * j", False),
    ("(m - 1) * j", False),
]


@pytest.mark.parametrize("text,distinct", AFFINE_POINT_CASES)
def test_iteration_distinct_only_for_affine_points(text, distinct):
    """Only an injective affine point index names a different element per iteration; a symbolic slope may be zero."""
    assert iteration_distinct([Range.from_string(text)], "j") is distinct


def test_iteration_distinct_accepts_a_provably_positive_slope():
    """A slope whose symbol is declared positive is nonzero, so the stores stay distinct."""
    m = sympy.Symbol("m", positive=True)
    j = dace.symbol("j")
    assert iteration_distinct([Range([(m * j, m * j, 1)])], "j")


# Reproducer (never remove): DistributeLoops took a symbolic slope ``(K - 1) * j`` as iteration-distinct; at K = 1
# every store aliases buf[0] and 239/256 cells came out wrong (v1.2.0 RC handoff P0-1)
def test_zero_slope_at_run_time_keeps_exact_values():
    img = np.arange(256, dtype=np.float64).reshape(16, 16) / 256.0
    sdfg = zero_slope_recurrence.to_sdfg(simplify=True)
    sdfg.simplify()
    canonicalize(sdfg, validate_all=False)
    got = np.zeros_like(img)
    _run_exact(sdfg, {"img": img, "y1": got, "stride": np.zeros(1), "K": 1}, {"y1": _ref_mod(img, 1)})


@pytest.mark.parametrize("program", [offset_recurrence, view_recurrence, unreset_recurrence])
def test_aliasing_variants_refuse_without_mutating(program):
    """Offset, view and uninitialized-recurrence shapes decline distribution intact."""
    sdfg = program.to_sdfg(simplify=True)
    sdfg.simplify()
    before = sdfg.to_json()
    assert DistributeLoops().apply_pass(sdfg, {}) is None
    assert sdfg.to_json() == before


if __name__ == "__main__":
    test_mod_recurrence_keeps_carried_write_and_exact_values()
    test_distribute_loops_refuses_mod_without_mutating()
    test_other_moduli_keep_exact_values(mod3_recurrence, 3, 0)
    test_other_moduli_keep_exact_values(offset_recurrence, 4, 1)
    test_tail_use_after_mod_recurrence_is_exact()
    test_affine_recurrence_still_parallelizes()
    for text, distinct in AFFINE_POINT_CASES:
        test_iteration_distinct_only_for_affine_points(text, distinct)
    test_iteration_distinct_accepts_a_provably_positive_slope()
    test_zero_slope_at_run_time_keeps_exact_values()
    for program in (offset_recurrence, view_recurrence, unreset_recurrence):
        test_aliasing_variants_refuse_without_mutating(program)
