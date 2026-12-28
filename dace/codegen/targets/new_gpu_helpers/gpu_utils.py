# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Helpers of the new GPU codegen."""

from dace import Config
from dace.codegen import common
from dace.sdfg import SDFG, nodes
from dace.transformation.passes.gpu_specialization.helpers.gpu_helpers import GPU_STREAM_ARRAY


def generate_sync_debug_call() -> str:
    if not Config.get_bool("compiler", "cuda", "syncdebug"):
        return ""
    backend: str = common.get_gpu_backend()
    return f"DACE_GPU_CHECK({backend}GetLastError());\nDACE_GPU_CHECK({backend}DeviceSynchronize());\n"


def assigned_stream_expr(node: nodes.Node) -> str:
    """The GPU stream expression of ``node``; raises ``ValueError`` if it has none."""
    if node.gpu_stream_id is None:
        raise ValueError(
            f"No GPU stream assigned to node {node}. Check whether the node is relevant for GPU "
            "stream assignment and, if it is, why the GPU stream pipeline assigned none."
        )
    return common.gpu_stream_expr(node.gpu_stream_id)


def num_gpu_streams(sdfg: SDFG) -> int:
    """The length of the ``gpu_streams`` array."""
    return int(sdfg.arrays[GPU_STREAM_ARRAY].shape[0]) if GPU_STREAM_ARRAY in sdfg.arrays else 0
