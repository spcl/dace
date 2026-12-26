# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Lower an SDFG to the form the Python emitter takes."""

from dace import SDFG, Memlet, data, dtypes
from dace.codegen.codegen import inline_host_nested_sdfgs
from dace.codegen.exceptions import CodegenError
from dace.codegen.python.emit import kernel_only_containers
from dace.libraries import tile_expansions
from dace.libraries.python_expansions import IMPLEMENTATION
from dace.libraries.tileops.nodes.tile_op import TileOp
from dace.sdfg import infer_types, nodes
from dace.sdfg.scope import is_devicelevel_gpu
from dace.sdfg.state import ControlFlowRegion, SDFGState
from dace.transformation.dataflow.prune_connectors import PruneConnectors
from dace.transformation.pass_pipeline import FixedPointPipeline
from dace.transformation.passes.inline_tasklet_connectors import InlineTaskletConnectors
from dace.transformation.passes.move_array_out_of_kernel import MoveArrayOutOfKernel
from dace.transformation.passes.simplification.control_flow_raising import ControlFlowRaising
from dace.transformation.passes.unique_names import UniqueNames


def require_structured(sdfg: SDFG) -> None:
    """Raise unless every region of ``sdfg`` is a chain of blocks joined by unconditional edges."""
    for region in sdfg.all_control_flow_regions(recursive=True):
        if not isinstance(region, ControlFlowRegion):
            continue
        for block in region.nodes():
            out_edges = region.out_edges(block)
            if len(out_edges) > 1 or any(not edge.data.is_unconditional() for edge in out_edges):
                raise CodegenError(
                    f"Python backend: block {block.label!r} of {region.label!r} branches on an interstate edge; "
                    "it needs structured control flow (ControlFlowRaising)"
                )


def require_python_tasklets(sdfg: SDFG) -> None:
    """Raise on any node the emitter has no Python form for."""
    for node, _ in sdfg.all_nodes_recursive():
        if isinstance(node, nodes.Tasklet) and node.language is not dtypes.Language.Python:
            raise CodegenError(f"Python backend: tasklet {node.label!r} is {node.language.name}, not Python")
        if isinstance(node, nodes.LibraryNode) and not isinstance(node, TileOp):
            raise CodegenError(f"Python backend: library node {node.label!r} has no Python expansion")


def on_gpu_from_host(state: SDFGState, node: nodes.LibraryNode) -> bool:
    """Whether ``node`` runs from host code over a GPU array."""
    if is_devicelevel_gpu(state.sdfg, state, node):
        return False
    edges = [*state.in_edges(node), *state.out_edges(node)]
    return any(
        not e.data.is_empty() and state.sdfg.arrays[e.data.data].storage is dtypes.StorageType.GPU_Global for e in edges
    )


def expand_library_nodes(sdfg: SDFG) -> None:
    """Expand every library node, one level at a time: by its ``TileOps`` expansion where it has one that takes the
    node, else by its ``CuPy`` expansion where it has one, else its ``pure`` one."""
    while True:
        # A tile node is a statement of its tile kernel, never expanded
        pending = [
            (n, s)
            for n, s in sdfg.all_nodes_recursive()
            if isinstance(n, nodes.LibraryNode) and not isinstance(n, TileOp)
        ]
        if not pending:
            return
        for node, state in pending:
            if tile_expansions.IMPLEMENTATION in node.implementations:
                node.implementation = tile_expansions.IMPLEMENTATION
                try:
                    node.expand(state)
                    continue
                except NotImplementedError:
                    pass  # no kernel takes this node: the CuPy call runs it
            if IMPLEMENTATION in node.implementations:
                node.implementation = IMPLEMENTATION
            elif "CUDA" in node.implementations and on_gpu_from_host(state, node):
                # Pure maps are host loops, which cannot read the GPU arrays; the device expansion's maps are kernels
                node.implementation = "CUDA"
            elif "pure" in node.implementations:
                # Pure expansions are SDFG components with Python tasklets; the default may be C++
                node.implementation = "pure"
            node.expand(state)


def demote_kernel_scalars(sdfg: SDFG) -> None:
    """Make the global scalars only kernels access registers: each program holds its own value, which a tile makes one
    per lane. A scalar the programs accumulate into stays in memory."""
    accumulated = {
        e.data.data for e, owner in sdfg.all_edges_recursive() if isinstance(e.data, Memlet) and e.data.wcr is not None
    }
    for name in kernel_only_containers(sdfg) - accumulated:
        desc = sdfg.arrays[name]
        if isinstance(desc, data.Scalar) and desc.transient and desc.storage is dtypes.StorageType.GPU_Global:
            desc.storage = dtypes.StorageType.Register


def place_kernel_constants(sdfg: SDFG) -> None:
    """Put the array constants only kernels read in GPU memory: a tile kernel has no array literal, and takes them as
    arguments."""
    for name in kernel_only_containers(sdfg):
        if name in sdfg.constants_prop and isinstance(sdfg.arrays[name], data.Array):
            sdfg.arrays[name].storage = dtypes.StorageType.GPU_Global


def prepare(sdfg: SDFG) -> None:
    """Expand, raise, flatten and rename ``sdfg`` in place so every name of it lives in one Python namespace."""
    expand_library_nodes(sdfg)
    FixedPointPipeline([ControlFlowRaising()]).apply_pass(sdfg, {})
    infer_types.infer_connector_types(sdfg)
    infer_types.set_default_schedule_and_storage_types(sdfg, None)
    require_structured(sdfg)
    require_python_tasklets(sdfg)
    inline_host_nested_sdfgs(sdfg, validate=False)
    # A tile kernel allocates nothing: its arrays live on the host, one slice per program
    mover = MoveArrayOutOfKernel()
    mover.raise_on_unsupported = False
    if mover.apply_pass(sdfg, {}) is not None:
        infer_types.infer_connector_types(sdfg)
        infer_types.set_default_schedule_and_storage_types(sdfg, None)
    demote_kernel_scalars(sdfg)
    place_kernel_constants(sdfg)
    InlineTaskletConnectors().apply_pass(sdfg, {})
    # A nested connector the body no longer reads or writes would still bind its container, a dead load in a kernel
    sdfg.apply_transformations_repeated([PruneConnectors], validate=False)
    UniqueNames().apply_pass(sdfg, {})
    sdfg.validate()
