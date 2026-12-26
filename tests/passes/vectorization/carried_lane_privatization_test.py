# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Lane-private carried registers: one independent inner-loop-carried register per i-tile lane.

Tiling an outer parallel map whose body holds a sequential recurrence widens the
recurrence's size-1 carried transients to a tile: every lane owns its element, the
register lifetime stays inside the tile body, and elementwise tile ops keep the lanes
independent with the original FP order. Shapes Convert cannot lower (multi-output
shift registers, cross-lane reads) must keep refusing loudly with the graph intact.
"""

import warnings

import numpy as np
import pytest

import dace
from dace.libraries.tileops.dispatch import detect_host_isa
from dace.sdfg.nodes import Tasklet
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.enums import ISA
from dace.transformation.passes.vectorization.nest_innermost_map_body import NestInnermostMapBodyIntoNSDFG
from dace.transformation.passes.vectorization.utils.map_predicates import tile_body_nsdfgs
from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeCPUMultiDim
from dace.transformation.passes.vectorization.widen_accesses import WidenAccesses

N = 16
W = 8


@dace.program
def shift_recurrence(img: dace.float64[N, N], y1: dace.float64[N, N]):
    ym1 = dace.define_local([1], dace.float64)
    for i in range(N):

        @dace.tasklet
        def reset():
            out >> ym1
            out = 0

        for j in range(N):

            @dace.tasklet
            def comp():
                in_img << img[i, j]
                in_ym1 << ym1
                out_y >> y1[i, j]
                out_y = in_img + in_ym1

            @dace.tasklet
            def shift():
                in_y << y1[i, j]
                out_ym1 >> ym1
                out_ym1 = in_y


@dace.program
def deriche_four_output(img: dace.float64[N, N], y1: dace.float64[N, N]):
    xm1 = dace.define_local([1], dace.float64)
    ym1 = dace.define_local([1], dace.float64)
    ym2 = dace.define_local([1], dace.float64)
    for i in range(N):

        @dace.tasklet
        def reset():
            in_x >> xm1
            in_y1 >> ym1
            in_y2 >> ym2
            in_x = 0
            in_y1 = 0
            in_y2 = 0

        for j in range(N):

            @dace.tasklet
            def comp():
                in_img << img[i, j]
                in_xm1 << xm1
                in_ym1 << ym1
                in_ym2 << ym2
                out_y1 >> y1[i, j]
                out_xm1 >> xm1
                out_ym1 >> ym1
                out_ym2 >> ym2
                out_y1 = 0.5 * in_img + 0.25 * in_xm1 + 0.1 * in_ym1 + 0.2 * in_ym2
                out_xm1 = in_img
                out_ym2 = in_ym1
                out_ym1 = out_y1


@dace.program
def cross_lane_stencil(img: dace.float64[N, N], y1: dace.float64[N, N]):
    ym1 = dace.define_local([1], dace.float64)
    for i in range(1, N):

        @dace.tasklet
        def reset():
            out >> ym1
            out = 0

        for j in range(N):

            @dace.tasklet
            def comp():
                in_img << img[i, j]
                in_prev << y1[i - 1, j]
                in_ym1 << ym1
                out_y >> y1[i, j]
                out_y = in_img + in_prev + in_ym1

            @dace.tasklet
            def shift():
                in_y << y1[i, j]
                out_ym1 >> ym1
                out_ym1 = in_y


def _sequential_shift_reference(img):
    ref = np.zeros_like(img)
    for i in range(N):
        ym1 = 0.0
        for j in range(N):
            ym1 = img[i, j] + ym1
            ref[i, j] = ym1
    return ref


def _sequential_deriche_reference(img):
    ref = np.zeros_like(img)
    for i in range(N):
        xm1 = ym1 = ym2 = 0.0
        for j in range(N):
            y = 0.5 * img[i, j] + 0.25 * xm1 + 0.1 * ym1 + 0.2 * ym2
            xm1 = img[i, j]
            ym2 = ym1
            ym1 = y
            ref[i, j] = y
    return ref


def _sequential_stencil_reference(img):
    ref = np.zeros_like(img)
    for i in range(1, N):
        ym1 = 0.0
        for j in range(N):
            ym1 = img[i, j] + ref[i - 1, j] + ym1
            ref[i, j] = ym1
    return ref


def _tile_body_carried_shape(sdfg, name, widths):
    """The descriptor shape of carried transient ``name`` in every tile-tagged body."""
    shapes = []
    for _, nsdfg_node, _ in tile_body_nsdfgs(sdfg, widths):
        desc = nsdfg_node.sdfg.arrays.get(name)
        if desc is not None:
            shapes.append(tuple(desc.shape))
    return shapes


def _tile_body_tasklet_labels(sdfg, widths):
    """Labels of Python tasklets left in tile-tagged bodies."""
    labels = []
    for _, nsdfg_node, _ in tile_body_nsdfgs(sdfg, widths):
        for state in nsdfg_node.sdfg.states():
            labels.extend(
                node.label
                for node in state.nodes()
                if isinstance(node, Tasklet) and node.language is dace.dtypes.Language.Python
            )
    return labels


def _count_tile_nodes(sdfg):
    """Tile lib nodes in tile-tagged bodies (states()-walk: it recurses into LoopRegions)."""
    found = 0
    for _, nsdfg_node, _ in tile_body_nsdfgs(sdfg, (W,)):
        for state in nsdfg_node.sdfg.states():
            for node in state.nodes():
                if type(node).__name__.startswith("Tile"):
                    found += 1
    return found


def _vectorize(prog, widths=(W,), target_isa=ISA.SCALAR):
    sdfg = prog.to_sdfg(simplify=True)
    sdfg.simplify()
    canonicalize(sdfg, validate_all=False)
    cfg = VectorizeConfig(widths=tuple(widths), target_isa=target_isa)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        VectorizeCPUMultiDim(cfg).apply_pass(sdfg, {})
    return sdfg


@pytest.mark.parametrize("target_isa", [ISA.SCALAR, detect_host_isa()])
def test_lane_private_shift_recurrence_tiles_with_exact_numerics(target_isa):
    """A single-output inner shift recurrence widens its carried scalar to one register per lane and tiles exactly."""
    sdfg = _vectorize(shift_recurrence, target_isa=target_isa)
    sdfg.validate()
    shapes = _tile_body_carried_shape(sdfg, "ym1", (W,))
    assert shapes and all(s == (W,) for s in shapes)
    assert _count_tile_nodes(sdfg) > 0, "shift body did not lower to a tile op"
    assert _tile_body_tasklet_labels(sdfg, (W,)) == []
    img = np.arange(N * N, dtype=np.float64).reshape(N, N) / (N * N)
    got = np.zeros_like(img)
    sdfg(img=img, y1=got)
    assert np.allclose(got, _sequential_shift_reference(img))


def _python_tasklets_on_widened_tiles(sdfg, widths):
    """Python tasklets in tile-tagged bodies still touching a tile-shaped transient.

    The lane-private contract in either direction: a tiled body never leaves a
    scalar tasklet reading or writing a widened tile (that would share one value
    across lanes); it either lowers every touch or leaves every touch scalar.
    """
    bad = []
    for _, nsdfg_node, map_entry in tile_body_nsdfgs(sdfg, widths):
        inner = nsdfg_node.sdfg
        map_widths = tuple(map_entry.map.range.size())[-len(widths) :]
        for state in inner.states():
            for node in state.nodes():
                if not isinstance(node, Tasklet) or node.language is not dace.dtypes.Language.Python:
                    continue
                for edge in list(state.in_edges(node)) + list(state.out_edges(node)):
                    if edge.data is None or edge.data.data is None:
                        continue
                    desc = inner.arrays.get(edge.data.data)
                    if desc is None or not desc.transient:
                        continue
                    try:
                        shape = tuple(desc.shape)
                    except Exception:  # noqa: BLE001
                        continue
                    if len(shape) == len(map_widths) and all(
                        dace.symbolic.simplify(s - w) == 0 for s, w in zip(shape, map_widths)
                    ):
                        bad.append((nsdfg_node.sdfg.name, state.label, node.label, edge.data.data))
    return bad


def test_multioutput_shift_never_miscompiles():
    """The deriche 4-output shift (output reading a sibling output) never miscompiles.

    Either it lowers completely through tile ops, or it skips tiling cleanly with
    the carried registers still scalar: both directions keep every lane independent
    and the fallback numerically exact.
    """
    sdfg = _vectorize(deriche_four_output)
    sdfg.validate()
    assert _python_tasklets_on_widened_tiles(sdfg, (W,)) == []
    tiled = _count_tile_nodes(sdfg) > 0
    shapes = _tile_body_carried_shape(sdfg, "ym1", (W,))
    if tiled:
        assert shapes and all(s == (W,) for s in shapes)
    else:
        assert shapes in ([], [(1,)])
    img = np.arange(N * N, dtype=np.float64).reshape(N, N) / (N * N)
    got = np.zeros_like(img)
    sdfg(img=img, y1=got)
    assert np.allclose(got, _sequential_deriche_reference(img))


def test_cross_lane_stencil_read_refused_at_gate():
    """A read across the tiled dimension refuses at the tile-candidate gate, loudly and intact."""
    sdfg = cross_lane_stencil.to_sdfg(simplify=True)
    sdfg.simplify()
    canonicalize(sdfg, validate_all=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        VectorizeCPUMultiDim(VectorizeConfig(widths=(W,), target_isa=ISA.SCALAR)).apply_pass(sdfg, {})
    assert any("tile-candidate gate" in str(w.message) for w in caught)
    assert _count_tile_nodes(sdfg) == 0
    sdfg.validate()
    img = np.arange(N * N, dtype=np.float64).reshape(N, N) / (N * N)
    got = np.zeros_like(img)
    sdfg(img=img, y1=got)
    assert np.allclose(got, _sequential_stencil_reference(img))


def test_widen_accesses_is_idempotent_on_tiled_body():
    """Re-running WidenAccesses over a widened body changes nothing and reports None."""
    sdfg = shift_recurrence.to_sdfg(simplify=True)
    sdfg.simplify()
    canonicalize(sdfg, validate_all=False)
    NestInnermostMapBodyIntoNSDFG(nest_provably_divisible=True, tiled_dims=1).apply_pass(sdfg, {})
    assert WidenAccesses(widths=(W,)).apply_pass(sdfg, {}) is not None
    for _, nsdfg_node, _ in tile_body_nsdfgs(sdfg, (W,)):
        assert tuple(nsdfg_node.sdfg.arrays["ym1"].shape) == (W,)
        for state in nsdfg_node.sdfg.states():
            for edge in state.edges():
                if edge.data is not None and edge.data.data == "ym1" and not edge.data.is_empty():
                    assert edge.data.subset.num_elements() == W
    snapshot = sdfg.to_json()
    assert WidenAccesses(widths=(W,)).apply_pass(sdfg, {}) is None
    assert sdfg.to_json() == snapshot


if __name__ == "__main__":
    test_lane_private_shift_recurrence_tiles_with_exact_numerics(ISA.SCALAR)
    test_lane_private_shift_recurrence_tiles_with_exact_numerics(detect_host_isa())
    test_multioutput_shift_never_miscompiles()
    test_cross_lane_stencil_read_refused_at_gate()
    test_widen_accesses_is_idempotent_on_tiled_body()
