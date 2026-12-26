# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A refusal raised after the tile passes began mutating propagates, naming the map; nothing is restored.

The vectorizer used to snapshot the SDFG and restore it on any refusal. The gate is patched here so the refused
map is known; which gate fires is not the property.
"""

from unittest import mock

import pytest

import dace
from dace.libraries.tileops.alignment import TILE_MAIN_MARKER
from dace.libraries.tileops.dispatch import detect_host_isa
from dace.sdfg import nodes
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.vectorization import vectorize_multi_dim
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.utils.errors import VectorizeUnsupported
from dace.transformation.passes.vectorization.utils.map_predicates import innermost_enclosing_map_label
from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeCPUMultiDim

N = dace.symbol("N")
M = dace.symbol("M")


@dace.program
def two_maps(a: dace.float64[N], b: dace.float64[N], c: dace.float64[M], d: dace.float64[M]):
    """Two extents, so canonicalize cannot fuse the maps into one."""
    for i in dace.map[0:N]:
        b[i] = a[i] * 2.0
    for j in dace.map[0:M]:
        d[j] = c[j] + 1.0


def label_of_map_writing(sdfg: dace.SDFG, name: str) -> str:
    for node, state in sdfg.all_nodes_recursive():
        if isinstance(node, nodes.MapExit) and any(e.data.data == name for e in state.out_edges(node)):
            return node.map.label
    raise LookupError(name)


def refuse_once(label: str):
    """A stand-in gate refusing the body of the map labelled ``label``, found as a real gate finds it."""

    def gate(sdfg: dace.SDFG, widths, tile_widths):
        for node, _ in sdfg.all_nodes_recursive():
            if isinstance(node, nodes.NestedSDFG) and innermost_enclosing_map_label(node.sdfg) == (label,):
                return node.sdfg.start_block, f"test refusal of {label}"
        return None

    return gate


def labels_starting_with(sdfg: dace.SDFG, label: str) -> tuple[str, ...]:
    """Current labels of the maps descended from ``label``."""
    return tuple(
        sorted(
            {
                n.map.label
                for n, _ in sdfg.all_nodes_recursive()
                if isinstance(n, nodes.MapEntry) and n.map.label.startswith(label)
            }
        )
    )


def refuse_always(sdfg: dace.SDFG, widths, tile_widths):
    """A stand-in gate that refuses on every attempt; paired with :func:`labels_starting_with`."""
    return sdfg.start_block, "test refusal on every attempt"


def vectorize(sdfg: dace.SDFG) -> None:
    VectorizeCPUMultiDim(VectorizeConfig(widths=(8,), target_isa=detect_host_isa())).apply_pass(sdfg, {})


def canonical_two_maps() -> tuple[dace.SDFG, str]:
    sdfg = two_maps.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    return sdfg, label_of_map_writing(sdfg, "b")


def test_a_refusal_after_tiling_began_raises_naming_its_map():
    """The exit gate cannot run before the tile passes mutate, so its refusal propagates with the map it names."""
    sdfg, label = canonical_two_maps()
    message = f"lane-varying guard over an interstate assignment: test refusal of {label}"
    with mock.patch.object(vectorize_multi_dim, "lane_varying_interstate_guard", refuse_once(label)):
        with pytest.raises(VectorizeUnsupported, match=message) as refused:
            vectorize(sdfg)
    assert refused.value.maps == (label,)


def test_a_refusal_on_every_map_raises_instead_of_handing_back_the_input():
    """A refusal that used to restore the input after every retry now raises."""
    sdfg, label = canonical_two_maps()
    with (
        mock.patch.object(vectorize_multi_dim, "lane_varying_interstate_guard", refuse_always),
        mock.patch.object(
            vectorize_multi_dim, "innermost_enclosing_map_label", lambda graph: labels_starting_with(graph, label)
        ),
    ):
        with pytest.raises(VectorizeUnsupported, match="test refusal on every attempt"):
            vectorize(sdfg)


def test_a_refusal_naming_a_tiled_region_raises_with_that_region():
    """The gate runs after the remainder split, so the refusal names the region (``..._map__tile_main``), not the
    map it was split from, and nothing is marked or restored."""
    sdfg, label = canonical_two_maps()
    real = vectorize_multi_dim.innermost_enclosing_map_label
    with (
        mock.patch.object(vectorize_multi_dim, "lane_varying_interstate_guard", refuse_once(label)),
        mock.patch.object(
            vectorize_multi_dim,
            "innermost_enclosing_map_label",
            lambda graph: tuple(f"{one}{TILE_MAIN_MARKER}" for one in real(graph)),
        ),
    ):
        with pytest.raises(VectorizeUnsupported, match="test refusal of") as refused:
            vectorize(sdfg)
    assert refused.value.maps == (f"{label}{TILE_MAIN_MARKER}",)


if __name__ == "__main__":
    test_a_refusal_after_tiling_began_raises_naming_its_map()
    test_a_refusal_on_every_map_raises_instead_of_handing_back_the_input()
    test_a_refusal_naming_a_tiled_region_raises_with_that_region()
