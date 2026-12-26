# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The CUDA Tile C++ kernels of an SDFG: the maps the CUDA generator writes as tile kernels.

With ``compiler.cuda.tile_backend: cuda_tile``, a ``GPU_Device`` map over BLOCK tile nodes becomes a CUDA Tile C++
``__tile_global__`` kernel (see :mod:`dace.codegen.targets.cuda_tile`), one tile block per map iteration. The GPU
preprocessing passes leave those maps alone (:func:`is_tile_kernel`), library expansion skips the nodes the kernels
write themselves (:func:`expand_outside_tile_kernels`), and a build takes the tile flags only when it holds tile code
(:func:`check_tile_toolchain`)."""

import re
from collections.abc import Callable

from dace import SDFG, dtypes
from dace.codegen.exceptions import CodegenError
from dace.codegen.python.kernel import holds_tile_ops
from dace.config import Config
from dace.libraries.standard.nodes.copy.node import CopyLibraryNode
from dace.libraries.tileops.nodes.tile_op import TileOp
from dace.sdfg import SDFGState, nodes


def is_tile_kernel(state: SDFGState, entry: nodes.MapEntry) -> bool:
    """Whether the CUDA generator writes the map at ``entry`` as a CUDA Tile C++ kernel, which the GPU preprocessing
    passes leave alone: a ``GPU_Device`` map over BLOCK tile nodes under ``compiler.cuda.tile_backend: cuda_tile``."""
    return (
        Config.get("compiler", "cuda", "tile_backend") == "cuda_tile"
        and entry.map.schedule is dtypes.ScheduleType.GPU_Device
        and holds_tile_ops(state.sdfg, state, entry)
    )


def tile_kernels(sdfg: SDFG) -> list[tuple[nodes.MapEntry, SDFGState]]:
    """The maps of ``sdfg`` the CUDA generator writes as CUDA Tile C++ kernels (:func:`is_tile_kernel`)."""
    if Config.get("compiler", "cuda", "tile_backend") != "cuda_tile":
        return []
    return [
        (node, state)
        for node, state in sdfg.all_nodes_recursive()
        if isinstance(node, nodes.MapEntry) and is_tile_kernel(state, node)
    ]


def tile_kernel_nodes(sdfg: SDFG) -> set[nodes.LibraryNode]:
    """The library nodes a CUDA Tile C++ kernel writes itself, which stay unexpanded: the tile nodes and the copies of
    a ``GPU_Device`` map over BLOCK tiles."""
    found: set[nodes.LibraryNode] = set()
    for entry, state in tile_kernels(sdfg):
        for inner in state.scope_subgraph(entry).nodes():
            nested = inner.sdfg.all_nodes_recursive() if isinstance(inner, nodes.NestedSDFG) else [(inner, state)]
            found |= {n for n, _ in nested if isinstance(n, (TileOp, CopyLibraryNode))}
    return found


def expand_outside_tile_kernels(sdfg: SDFG, predicate: Callable[[nodes.LibraryNode], bool] | None = None) -> None:
    """Expand the library nodes ``predicate`` selects, all by default, except the nodes of :func:`tile_kernel_nodes`."""
    kept = tile_kernel_nodes(sdfg)
    if kept:
        selected = predicate or (lambda node: True)
        predicate = lambda node: node not in kept and selected(node)  # noqa: E731
    sdfg.expand_library_nodes(predicate=predicate)


def check_tile_toolchain(needed: bool) -> None:
    """Refuse a configuration tile code cannot build in: it takes C++20 and sm_80 or newer."""
    if not needed:
        return
    architectures = [a for a in Config.get("compiler", "cuda", "cuda_arch").replace(";", ",").split(",") if a.strip()]
    if any(int(re.sub(r"\D", "", a)) < 80 for a in architectures):
        raise CodegenError(f"CUDA Tile C++ needs sm_80 or newer, not compiler.cuda.cuda_arch={architectures}")
    if int(Config.get("compiler", "cpp_standard")) < 20:
        raise CodegenError("CUDA Tile C++ needs compiler.cpp_standard 20 or newer")
