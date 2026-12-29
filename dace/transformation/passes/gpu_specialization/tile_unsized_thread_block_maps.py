# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Give the thread-block maps of a kernel a block that its launch can name and the device can start."""

import math
import numbers
from collections.abc import Iterable
from typing import Any

import sympy

from dace import SDFG, dtypes, properties, symbolic
from dace.config import Config
from dace.sdfg import nodes
from dace.sdfg.state import SDFGState
from dace.sdfg.symbol_scopes import interstate_bound_names
from dace.transformation import gpu_helpers, transformation
from dace.transformation import pass_pipeline as ppl
from dace.transformation.dataflow.add_threadblock_map import to_3d_dims
from dace.transformation.dataflow.tiling import MapTiling


def scope_bound_names(state: SDFGState, node: nodes.Node, kernel: nodes.MapEntry | None) -> set[str]:
    """The names the maps around ``node`` in ``state`` define, up to ``kernel``: parameters and range connectors."""
    names: set[str] = set()
    entry = state.entry_node(node)
    while entry is not None:
        names.update(entry.map.params)
        if entry is kernel:
            break
        names.update(entry.in_connectors)
        entry = state.entry_node(entry)
    return names


def restated(size: sympy.Basic, values: dict[str, Any]) -> sympy.Basic:
    """``size`` with the names of a nested SDFG replaced by the ``values`` its caller gives them."""
    replaced = {sym: symbolic.pystr_to_symbolic(values[str(sym)]) for sym in size.free_symbols if str(sym) in values}
    return symbolic.overapproximate(size.subs(replaced, simultaneous=True))


def unsized_dimensions(
    found: Iterable[nodes.Node], state: SDFGState, kernel: nodes.MapEntry | None, known: set[str]
) -> list[tuple[SDFGState, nodes.MapEntry, dict[int, sympy.Basic]]]:
    """The thread-block maps among the nodes ``found`` of ``state`` and in the nested SDFGs there, each with the sizes
    that name something, by dimension. A size stays as it is in ``state`` where only the names in ``known`` occur, and
    becomes ``nan`` where a name in it gets its value inside the kernel."""
    result: list[tuple[SDFGState, nodes.MapEntry, dict[int, sympy.Basic]]] = []

    def checked(size: sympy.Basic, node: nodes.Node, own: Iterable[str] = ()) -> sympy.Basic:
        names = {str(sym) for sym in size.free_symbols} | symbolic.arrays(size)
        inside = scope_bound_names(state, node, kernel) | set(own)
        return size if names <= known - inside else sympy.nan

    for node in found:
        if isinstance(node, nodes.MapEntry) and node.map.schedule == dtypes.ScheduleType.GPU_ThreadBlock:
            sizes = [symbolic.overapproximate(symbolic.pystr_to_symbolic(size)) for size in node.map.range.size()]
            own = node.in_connectors.keys()
            result.append((state, node, {i: checked(s, node, own) for i, s in enumerate(sizes) if not s.is_number}))
        elif isinstance(node, nodes.NestedSDFG):
            constants = {name: int(v) for name, v in node.sdfg.constants.items() if isinstance(v, numbers.Integral)}
            values = {**node.symbol_mapping, **constants}
            fixed = values.keys() - interstate_bound_names(node.sdfg)
            for inner in node.sdfg.states():
                for owner, entry, sizes in unsized_dimensions(inner.nodes(), inner, None, fixed):
                    outer = {i: size if size is sympy.nan else restated(size, values) for i, size in sizes.items()}
                    checks = {i: size if size is sympy.nan else checked(size, node) for i, size in outer.items()}
                    result.append(
                        (owner, entry, {i: s for i, s in checks.items() if s is sympy.nan or not s.is_number})
                    )
    return result


def fits_block(shape: list) -> bool:
    """Whether the device can start a block of ``shape`` threads."""
    total = int(Config.get("compiler", "cuda", "block_size_limit"))
    last = int(Config.get("compiler", "cuda", "block_size_lastdim_limit"))
    return math.prod(shape) <= total and shape[-1] <= last


def tile_to_one_dimension(state: SDFGState, entry: nodes.MapEntry, dimension: int, threads: int) -> None:
    """Make ``entry`` a sequential map over tiles of a thread-block map in which only ``dimension`` spans threads."""
    tile_sizes = [1] * len(entry.map.params)
    tile_sizes[dimension] = threads
    MapTiling.apply_to(
        state.sdfg, options={"prefix": "b", "tile_sizes": tile_sizes, "tile_trivial": True}, map_entry=entry
    )
    state.entry_node(entry).map.schedule = dtypes.ScheduleType.Sequential


def shrink_joint_block(maps: list[tuple[SDFGState, nodes.MapEntry]]) -> int:
    """
    A block takes the largest size of its thread-block maps in each dimension, which can exceed the device limit although
    every map fits: ``[32]`` beside ``[6, 7, 5]`` asks for 1120 threads. Every map then keeps one dimension on threads,
    its innermost one of more than one point, and runs the others in sequence.

    :returns: the number of maps tiled.
    """
    extents = [to_3d_dims([symbolic.overapproximate(n) for n in entry.map.range.size()[::-1]]) for _, entry in maps]
    # A size only the launch knows is checked by no one, and one map that does not fit alone stays an error
    if not maps or any(symbolic.issymbolic(size) for extent in extents for size in extent):
        return 0
    extents = [[int(size) for size in extent] for extent in extents]
    if fits_block([max(sizes) for sizes in zip(*extents)]) or not all(fits_block(extent) for extent in extents):
        return 0
    tiled = 0
    for (state, entry), extent in zip(maps, extents):
        if sum(size > 1 for size in extent) > 1:
            sizes = [int(symbolic.overapproximate(size)) for size in entry.map.range.size()]
            dimension = max(i for i, size in enumerate(sizes) if size != 1)
            tile_to_one_dimension(state, entry, dimension, sizes[dimension])
            tiled += 1
    return tiled


@properties.make_properties
@transformation.explicit_cf_compatible
class TileUnsizedThreadBlockMaps(ppl.Pass):
    """Tile each ``GPU_ThreadBlock`` map whose size the launch of its kernel cannot evaluate, and those of a kernel whose
    joint block exceeds the device limit (:func:`shrink_joint_block`).

    A launch fixes the block size, but the range of a map in a kernel may name a symbol that gets its value inside the
    kernel, on an interstate edge or from a range connector: the launch would name a symbol nothing declares there.
    Such a map becomes a sequential map over tiles of ``gpu_block_size`` (else the default block size) with a
    thread-block map over one tile inside. What the threads of a block share, and its barriers, stay as they are.
    """

    CATEGORY: str = "Lowering"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes | ppl.Modifies.Edges

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """:returns: the number of maps tiled, or ``None`` if there was none."""
        tiled = 0
        for owner, state, kernel in gpu_helpers.gpu_kernels(sdfg):
            if kernel.map.schedule != dtypes.ScheduleType.GPU_Device:
                continue
            scope = [node for node in state.scope_subgraph(kernel).nodes() if node is not kernel]
            # The launch stands ahead of the kernel, where the range connectors of its own map are read
            known = state.symbols_defined_at(kernel).keys() | owner.constants.keys() | kernel.in_connectors.keys()
            default = [int(size) for size in Config.get("compiler", "cuda", "default_block_size").split(",")]
            threads = math.prod(kernel.map.gpu_block_size or default)
            found = unsized_dimensions(scope, state, kernel, set(known))
            for inner, entry, sizes in found:
                unsized = [i for i, size in sizes.items() if size is sympy.nan]
                if unsized:
                    # One dimension spans the block, as the last one of a kernel does: the others run in sequence
                    tile_to_one_dimension(inner, entry, unsized[-1], threads)
                    tiled += 1
            # A given block size names the block itself
            if kernel.map.gpu_block_size is None:
                scope = [node for node in state.scope_subgraph(kernel).nodes() if node is not kernel]
                maps = unsized_dimensions(scope, state, kernel, set(known))
                tiled += shrink_joint_block([(inner, entry) for inner, entry, _ in maps])
        return tiled or None
