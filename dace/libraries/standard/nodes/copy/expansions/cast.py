# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``Cast``: the one ``CopyLibraryNode`` implementation that changes dtype."""

import copy

import dace
from dace import dtypes, library
from dace.libraries.standard.helper import GPU_RESIDENT_STORAGES
from dace.libraries.standard.nodes.copy.common import (
    INPUT_CONNECTOR_NAME,
    OUTPUT_CONNECTOR_NAME,
    _is_cross_cpu_gpu,
    _make_expansion_sdfg,
    _make_mapped_tasklet_expansion,
    cast_body,
)
from dace.libraries.standard.nodes.copy.expansions.tasklet import make_single_element_tasklet
from dace.libraries.standard.nodes.copy.node import CopyLibraryNode
from dace.libraries.standard.nodes.copy.select import is_block_collective
from dace.sdfg.scope import is_devicelevel_gpu
from dace.sdfg.symbol_scopes import declare_parent_symbols
from dace.transformation.transformation import ExpandTransformation


@library.register_expansion(CopyLibraryNode, "Cast")
class ExpandCast(ExpandTransformation):
    """Element-wise copy converting to the destination dtype.

    On one side of the CPU/GPU boundary: a tasklet, mapped for more than one element. Across it at host level:
    two chained copies through a pooled device buffer in the host side's dtype and shape, so the bytes cross
    unchanged and the GPU casts (``src -> stage`` memcpy then ``stage -> dst`` cast to the device, the reverse
    from it). The pool (``cudaMallocAsync`` on the copy's stream) holds the buffer only while the copy runs.
    """

    environments = []

    @staticmethod
    def expansion(node, parent_state, parent_sdfg):
        _, inp, in_subset, _, out, out_subset = node.validate(parent_sdfg, parent_state, allow_cross_storage=True)
        if is_block_collective(inp, out, node, parent_state):
            raise ValueError(
                f"Cast '{node.label}': a block-level GPU_Shared copy cannot convert {inp.dtype} to {out.dtype}; "
                "cast in a thread-level copy (a Register endpoint or inside a GPU_ThreadBlock map)."
            )
        single_elt = in_subset.num_elements_exact() == 1 and out_subset.num_elements_exact() == 1
        in_kernel = is_devicelevel_gpu(parent_sdfg, parent_state, node)
        if _is_cross_cpu_gpu(inp.storage, out.storage, node, parent_state):
            if not in_kernel:
                return staged_cast(node, parent_state)
            if not single_elt:
                raise ValueError(
                    f"No copy implementation crosses the CPU/GPU boundary inside a kernel "
                    f"(got {inp.storage} -> {out.storage} for '{node.label}'); place the copy outside the kernel."
                )
        body = cast_body(out.dtype)
        if single_elt:
            return make_single_element_tasklet(node, parent_state, body)
        return _make_mapped_tasklet_expansion(node, parent_state, allow_cross_storage=True, body=body)


def staged_cast(node: CopyLibraryNode, parent_state: dace.SDFGState) -> dace.SDFG:
    """Host/device ``Cast``: a memcpy and a GPU-side ``Cast`` chained through the pooled device buffer."""
    ctx = _make_expansion_sdfg(node, parent_state, allow_cross_storage=True)
    to_device = ctx.out.storage in GPU_RESIDENT_STORAGES
    host, shape = (ctx.inp, ctx.in_shape_collapsed) if to_device else (ctx.out, ctx.out_shape_collapsed)

    # The inner copies' connectors are named like the wrapper's arrays, so they live one level down.
    inner = dace.SDFG(f"{ctx.sdfg.name}_cast")
    ends = [ctx.sdfg.arrays[ctx.inp_name], ctx.sdfg.arrays[ctx.out_name]]
    extents = [extent for end in ends for extent in (*end.shape, *end.strides)]
    declare_parent_symbols(inner, parent_state.sdfg, [*extents, *shape], parent_state, node)
    inner.add_datadesc("src", copy.deepcopy(ctx.sdfg.arrays[ctx.inp_name]))
    inner.add_datadesc("dst", copy.deepcopy(ctx.sdfg.arrays[ctx.out_name]))
    _, stage = inner.add_transient("stage", shape, host.dtype, dtypes.StorageType.GPU_Global)
    stage.pool = True
    state = inner.add_state(is_start_block=True)
    src, mid, dst = state.add_read("src"), state.add_access("stage"), state.add_write("dst")
    # Auto lowers the leg that keeps the dtype to a memcpy and sends the converting one back to Cast.
    for label, a, b in ((f"{node.label}_in", src, mid), (f"{node.label}_out", mid, dst)):
        cpy = CopyLibraryNode(label)
        state.add_edge(a, None, cpy, INPUT_CONNECTOR_NAME, inner.make_array_memlet(a.data))
        state.add_edge(cpy, OUTPUT_CONNECTOR_NAME, b, None, inner.make_array_memlet(b.data))

    nsdfg = ctx.state.add_nested_sdfg(inner, {"src": None}, {"dst": None})
    ctx.state.add_edge(ctx.state.add_read(ctx.inp_name), None, nsdfg, "src", ctx.sdfg.make_array_memlet(ctx.inp_name))
    ctx.state.add_edge(nsdfg, "dst", ctx.state.add_write(ctx.out_name), None, ctx.sdfg.make_array_memlet(ctx.out_name))
    return ctx.sdfg
