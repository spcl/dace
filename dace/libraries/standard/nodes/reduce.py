# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""File defining the reduction library node."""

import ast
import functools
import operator
import platform
import re
from collections.abc import Callable
from copy import deepcopy as dcpy

import numpy
import sympy

import dace
import dace.library
import dace.serialize
from dace import dtypes, subsets, symbolic
from dace.codegen.common import global_code_id, sym2cpp
from dace.codegen.prettycode import CodeIOStream
from dace.frontend.operations import detect_reduction_type
from dace.frontend.python.astutils import unparse
from dace.libraries.standard import block_reduce
from dace.libraries.standard import reduction_planner as red_planner
from dace.libraries.standard.block_reduce import (
    BLOCK_COLLECTIVE_THREADS,
    in_kernel_block_implementation,
    refuse_fold_on_every_thread,
    release_kernel_block_size,
)
from dace.libraries.standard.environments.cub import ReduceScratch
from dace.libraries.standard.environments.cuda import CUDA
from dace.libraries.standard.helper import (
    GPU_RESIDENT_STORAGES,
    connector_array,
    free_parameters,
    single_core_expansion,
)
from dace.libraries.standard.pure_components import chain, counted_loop, tasklet_state
from dace.properties import LambdaProperty, ListProperty, Property
from dace.sdfg import SDFG, SDFGState, dealias, devicelevel_block_size, graph, propagation, scope
from dace.sdfg import nodes as nd
from dace.sdfg.state import ControlFlowBlock, SymbolResolver
from dace.sdfg.symbol_scopes import declare_parent_symbols
from dace.sdfg.utils import data_in_edges, data_out_edges, get_last_view_node
from dace.symbolic import SymbolicType, issymbolic, simplify, symstr
from dace.transformation import transformation as pm

#: Output storage locations a GPU device reduction (a CUB ``DeviceReduce`` launch or a device-map
#: reduction schedule) can write into directly. ``GPU_Global`` is device memory; ``CPU_Pinned`` is
#: page-locked host memory that is device-addressable. Any other storage
#: (``Register`` / ``CPU_Heap`` / ``Default`` / ...) is host-only: a device reduction must then write
#: a ``GPU_Global`` scratch and copy the result out at the storage boundary (see
#: :func:`route_gpu_reduce_result_to_host_output`).
GPU_REDUCE_DEVICE_WRITABLE_STORAGE = (dtypes.StorageType.GPU_Global, dtypes.StorageType.CPU_Pinned)


def route_gpu_reduce_result_to_host_output(
    nsdfg: SDFG, last_state: SDFGState, dtype, out_shape, out_strides, host_storage: dtypes.StorageType
) -> None:
    """Rewire a GPU-reduction nested SDFG whose result was written into a device array named ``_out``
    so that ``_out`` becomes the real (host) output connector, fed by a device->host copy.

    The reduction body built ``_out`` as ``GPU_Global`` device memory (a device kernel cannot write
    host memory). This renames that device buffer to a ``GPU_Global`` transient scratch, adds a fresh
    non-transient ``_out`` in the real output's (host) storage, and appends a state copying the
    scratch to it -- the device->host copy DaCe emits at the storage boundary. Value-exact: the whole
    reduced result is copied, and any WCR the reduction applied is already folded into the scratch.

    :param nsdfg: the reduction nested SDFG whose current ``_out`` array holds the device result.
    :param last_state: the terminal state that wrote the device result (the copy is appended after it).
    :param dtype: the output element type.
    :param out_shape: the reduced-output shape (the scratch and host ``_out`` share it).
    :param out_strides: the host output's strides.
    :param host_storage: the real output's (host) storage type.
    """
    nsdfg.replace("_out", "_out_gpu")
    scratch = nsdfg.arrays["_out_gpu"]
    scratch.transient = True
    scratch.storage = dtypes.StorageType.GPU_Global
    nsdfg.add_array("_out", out_shape, dtype, strides=out_strides, storage=host_storage)
    copy_state = nsdfg.add_state_after(last_state)
    copy_state.add_nedge(
        copy_state.add_read("_out_gpu"),
        copy_state.add_write("_out"),
        dace.Memlet.from_array("_out", nsdfg.arrays["_out"]),
    )


def folded_output_strides(out_shape, subset: subsets.Range, strides) -> list | None:
    """The strides of ``out_shape`` in the memory ``subset`` of an array with ``strides`` selects: each extent of
    ``out_shape`` is the product of consecutive output extents. ``None`` where no strides can express that."""
    dims = [(size, stride * step) for size, stride, (_, _, step) in zip(subset.size(), strides, subset) if size != 1]
    folded = []
    for extent in out_shape:
        covered, stride = 1, None
        while dims and symbolic.equal(covered, extent) is not True:
            size, next_stride = dims.pop(0)
            if stride is not None and symbolic.equal(stride, next_stride * size) is not True:
                return None
            covered, stride = covered * size, next_stride
        if symbolic.equal(covered, extent) is not True:
            return None
        folded.append(1 if stride is None else stride)
    return None if dims else folded


def scatter_reduce_result(
    nsdfg: SDFG, last_state: SDFGState, dtype, subset: subsets.Range, strides, storage: dtypes.StorageType
) -> None:
    """Make ``_out``, a device array the reduction wrote, a contiguous scratch that one kernel then stores in the
    real output region: the extents of ``subset`` at ``strides``, which the scratch's shape cannot express."""
    nsdfg.replace("_out", "_out_folded")
    scratch = nsdfg.arrays["_out_folded"]
    scratch.transient = True
    scratch.storage = dtypes.StorageType.GPU_Global

    kept = [(size, stride * step) for size, stride, (_, _, step) in zip(subset.size(), strides, subset) if size != 1]
    nsdfg.add_array("_out", [size for size, _ in kept], dtype, strides=[s for _, s in kept], storage=storage)
    params = free_parameters([f"__c{i}" for i in range(len(kept))], nsdfg.arrays.values())
    # The output element's position in each extent of the scratch, the last output parameter running fastest
    indices, position = [], len(kept)
    for extent in reversed(scratch.shape):
        index, covered = [], 1
        while position and symbolic.equal(covered, extent) is not True:
            position -= 1
            index.append(f"{params[position]}*({covered})")
            covered *= kept[position][0]
        indices.append(" + ".join(reversed(index)) or "0")
    copy_state = nsdfg.add_state_after(last_state)
    copy_state.add_mapped_tasklet(
        "reduce_scatter",
        {param: subsets.Range([(0, size - 1, 1)]) for param, (size, _) in zip(params, kept)},
        {"__in": dace.Memlet(f"_out_folded[{', '.join(reversed(indices))}]")},
        "__out = __in",
        {"__out": dace.Memlet(f"_out[{', '.join(params)}]")},
        external_edges=True,
        schedule=dtypes.ScheduleType.GPU_Device,
    )


#: Namespaced tasklet connector names: after nested-SDFG inlining a bare ``a``/``b``/``o`` would
#: collide with the ``AllNode``/``AnyNode`` ``_out`` array and fail validation.
_IN = "_reduce_in"
_OUT = "_reduce_out"
_ACC = "_reduce_acc"

#: ``Reduce``'s data connectors. Module-level as in ``copy/common.py`` and ``scan``, so an expansion
#: or a caller can name them without importing the node class.
INPUT_CONNECTOR_NAME = "_in"
OUTPUT_CONNECTOR_NAME = "_out"


def degenerate_reduction(node: "Reduce", state: SDFGState) -> bool:
    """Whether no reduced axis has an extent above one: the node copies its input, and has nothing to schedule."""
    inedge = node.input_edge(state)
    isqdim = dcpy(inedge.data.subset).squeeze()
    axes = node.axes if node.axes is not None else list(range(len(inedge.data.subset)))
    return not [axis for axis in axes if axis in isqdim]


@dace.library.expansion
class ExpandReducePure(pm.ExpandTransformation):
    """
    Pure SDFG Reduce expansion replaces a reduce node with nested maps and
    edges with WCR.
    """

    environments = []

    @staticmethod
    def map_schedules(node: "Reduce", state: SDFGState, sdfg: SDFG):
        """``(outermost, inner)`` schedule for the maps this expansion builds.

        Schedule inference has already run by the time a library node expands, so a map left at the
        default schedule is whatever the code around it happens to be -- and on device-resident data
        at host level that is a host loop over ``GPU_Global`` memory (npbench nbody, where the GPU
        expansion declines a node carrying no identity and lands here). Inside a kernel the opposite
        holds: everything below is device code already and a nested device map is not allowed.
        """
        default = (dtypes.ScheduleType.Default, dtypes.ScheduleType.Default)
        if scope.is_devicelevel_gpu(sdfg, state, node):
            return dtypes.ScheduleType.Sequential, dtypes.ScheduleType.Sequential
        operands = [node.input_edge(state).data.data, node.output_edge(state).data.data]
        if any(sdfg.arrays[name].storage in GPU_RESIDENT_STORAGES for name in operands):
            return dtypes.ScheduleType.GPU_Device, dtypes.ScheduleType.Sequential
        return default

    @staticmethod
    def row_major(shape: list[SymbolicType | int], strides: list[SymbolicType | int]) -> bool:
        """Whether ``strides`` lay ``shape`` out as one row-major block: each axis steps over the whole of the next
        one, so element ``k`` of the flattened block sits at ``k * strides[-1]``."""
        return all(
            dace.symbolic.provably_equal(strides[i], strides[i + 1] * shape[i + 1]) for i in range(len(shape) - 1)
        )

    #: Upper bound on the blocks of a whole-array device reduction: about seven per compute unit of
    #: an MI300X (304) and fifteen per SM of an H100 (132), enough to keep the loads in flight.
    GRID_STRIDE_BLOCKS = 2048

    @classmethod
    def add_grid_stride_reduction(
        cls, nstate: SDFGState, param: str, extent, inmm: dace.Memlet, outm: dace.Memlet, suffix: str
    ) -> None:
        """A whole-array reduction on the device, as a bounded grid of blocks striding over ``_in``.

        One map over the whole range made one block per 128 elements, and each block commits its
        ``gpucub::BlockReduce`` total with one atomic on the single accumulator. A product has no
        native atomic, so that is a CAS loop, and 2.5 million of them on one address cost 8.5 s
        for tsvc s312's 3.2e8 elements. Here at most :data:`GRID_STRIDE_BLOCKS` blocks of
        :data:`~dace.libraries.standard.block_reduce.BLOCK_COLLECTIVE_THREADS` threads each fold a
        strided share in a register first; the code generator folds the block with a warp-shuffle
        ``gpucub::BlockReduce``, so the accumulator sees at most that many atomics -- for a sum
        (native atomic) and a product (CAS) alike.
        """
        lanes = BLOCK_COLLECTIVE_THREADS
        blocks = dace.symbolic.pystr_to_symbolic(f"Min(int_ceil({symstr(extent)}, {lanes}), {cls.GRID_STRIDE_BLOCKS})")
        block, lane = "_rb" + suffix, "_rl" + suffix
        gme, gmx = nstate.add_map(
            "reduce_grid", {block: subsets.Range([(0, blocks - 1, 1)])}, schedule=dtypes.ScheduleType.GPU_Device
        )
        tme, tmx = nstate.add_map("reduce_lanes", {lane: f"0:{lanes}"}, schedule=dtypes.ScheduleType.GPU_ThreadBlock)
        first = dace.symbolic.pystr_to_symbolic(f"{block} * {lanes} + {lane}")
        ime, imx = nstate.add_map(
            "reduce_values",
            {param: subsets.Range([(first, extent - 1, blocks * lanes)])},
            schedule=dtypes.ScheduleType.Sequential,
        )
        t = nstate.add_tasklet("identity", {"__inp": None}, {"__out": None}, "__out = __inp")
        nstate.add_memlet_path(nstate.add_read("_in"), gme, tme, ime, t, dst_conn="__inp", memlet=inmm)
        nstate.add_memlet_path(t, imx, tmx, gmx, nstate.add_write("_out"), src_conn="__out", memlet=outm)

    #: Outputs below which one thread per output cannot fill the device: a quarter of a GH200's resident threads.
    SPLIT_MAX_OUTPUTS = 65536
    #: Blocks a split partial reduction aims for when it has few outputs, so a handful of outputs still spreads.
    SPLIT_TARGET_BLOCKS = 8192

    @classmethod
    def add_split_reduction(
        cls,
        nsdfg: SDFG,
        nstate: SDFGState,
        outputs: dict[str, str],
        extent: SymbolicType | int,
        inmm: dace.Memlet,
        outm: dace.Memlet,
        param: str,
        suffix: str,
    ) -> None:
        """A partial reduction over one axis on the device, with each output's values split over whole blocks.

        One thread per output leaves a device nearly idle when there are few outputs (8192 threads for viterbi's step),
        and when the reduced axis is the contiguous one the threads of a warp also read a whole row apart. Here a block
        of :data:`~dace.libraries.standard.block_reduce.BLOCK_COLLECTIVE_THREADS` threads folds one output's
        chunk of values in registers and commits it with one atomic, the code generator's block reduction, since
        every thread of the block writes the same output. When the sizes are symbolic the choice is made at run time:
        with many outputs the old map already fills the device and stays. ``nstate`` holds that map."""
        from dace.libraries.standard.block_reduce import BLOCK_COLLECTIVE_THREADS

        lanes = BLOCK_COLLECTIVE_THREADS
        count = functools.reduce(operator.mul, [dace.symbolic.pystr_to_symbolic(r) for r in outputs.values()])
        split = sympy.And(sympy.Le(count, cls.SPLIT_MAX_OUTPUTS), sympy.Ge(extent, lanes))
        if split is sympy.false:
            return
        chunks = dace.symbolic.pystr_to_symbolic(
            f"Max(1, Min(int_ceil({symstr(extent)}, {lanes}), int_ceil({cls.SPLIT_TARGET_BLOCKS}, {symstr(count)})))"
        )
        length = dace.symbolic.pystr_to_symbolic(f"int_ceil({symstr(extent)}, {symstr(chunks)})")
        chunk, lane = "_rc" + suffix, "_rl" + suffix
        sstate = nsdfg.add_state("reduce_split")
        grid = {name: subsets.Range([(0, dace.symbolic.pystr_to_symbolic(r) - 1, 1)]) for name, r in outputs.items()}
        grid[chunk] = subsets.Range([(0, chunks - 1, 1)])
        gme, gmx = sstate.add_map("reduce_split_grid", grid, schedule=dtypes.ScheduleType.GPU_Device)
        tme, tmx = sstate.add_map("reduce_lanes", {lane: f"0:{lanes}"}, schedule=dtypes.ScheduleType.GPU_ThreadBlock)
        first = dace.symbolic.pystr_to_symbolic(f"{chunk} * {symstr(length)} + {lane}")
        last = dace.symbolic.pystr_to_symbolic(f"Min(({chunk} + 1) * {symstr(length)}, {symstr(extent)}) - 1")
        ime, imx = sstate.add_map(
            "reduce_values", {param: subsets.Range([(first, last, lanes)])}, schedule=dtypes.ScheduleType.Sequential
        )
        t = sstate.add_tasklet("identity", {"__inp": None}, {"__out": None}, "__out = __inp")
        sstate.add_memlet_path(sstate.add_read("_in"), gme, tme, ime, t, dst_conn="__inp", memlet=dcpy(inmm))
        shared = dcpy(outm)
        shared.wcr_nonatomic = False  # every lane of a block writes the same output
        sstate.add_memlet_path(t, imx, tmx, gmx, sstate.add_write("_out"), src_conn="__out", memlet=shared)

        before = list(nsdfg.in_edges(nstate))
        if split is sympy.true:
            nsdfg.remove_node(nstate)
            for edge in before:
                nsdfg.add_edge(edge.src, sstate, dace.InterstateEdge())
            if not before:
                nsdfg.start_block = nsdfg.node_id(sstate)
            return
        choose = None
        if not before:
            choose = nsdfg.add_state("reduce_choose", is_start_block=True)
            before = [graph.Edge(choose, nstate, dace.InterstateEdge())]
        condition = symstr(split)
        for edge in before:
            if choose is None:
                nsdfg.remove_edge(edge)
            nsdfg.add_edge(edge.src, sstate, dace.InterstateEdge(condition=condition))
            nsdfg.add_edge(edge.src, nstate, dace.InterstateEdge(condition=f"not ({condition})"))

    @staticmethod
    def expansion(node: "Reduce", state: SDFGState, sdfg: SDFG):
        node.validate(sdfg, state)
        # A reduction of single elements is a plain copy, unless it has to take in the output's value (no identity) or
        # an initial value that is not the operator's neutral one
        dtype = sdfg.arrays[node.output_edge(state).data.data].dtype
        folds = node.identity is None or node.identity != dtypes.reduction_identity(
            dtype, detect_reduction_type(node.wcr)
        )
        if folds or not degenerate_reduction(node, state):  # a copy: every thread would store the same value
            refuse_fold_on_every_thread(node, state)
        stage_reduce_output_wcr(node, state)
        outer_schedule, inner_schedule = ExpandReducePure.map_schedules(node, state, sdfg)
        inedge: graph.MultiConnectorEdge = node.input_edge(state)
        outedge: graph.MultiConnectorEdge = node.output_edge(state)
        insubset = dcpy(inedge.data.subset)
        isqdim = insubset.squeeze()
        outsubset = dcpy(outedge.data.subset)
        osqdim = outsubset.squeeze()
        input_dims = len(insubset)
        output_dims = len(outsubset)
        input_data = sdfg.arrays[inedge.data.data]
        output_data = sdfg.arrays[outedge.data.data]

        if len(osqdim) == 0:  # Fix for scalars
            osqdim = [0]

        # Standardize and squeeze axes
        axes = node.axes if node.axes is not None else list(range(len(inedge.data.subset)))
        axes = [axis for axis in axes if axis in isqdim]

        # The maps below are named ``_o<n>`` / ``_i<n>``. When a symbol of that name is already defined
        # where this node sits -- a reduce nested inside a map over ``_o0``, which is what
        # ReduceExpansion's out-transient path builds -- the inner map rebinds it, and the boundary
        # memlet naming the OUTER symbol then reads the inner map's value. That is silent: every output
        # element comes out as the first one. Suffix the names until they are free at this scope.
        # `defined` is computed once and shared with the symbol declaration below, never per symbol.
        defined = state.symbols_defined_at(node)
        taken = {str(s) for s in defined.keys()}
        suffix = ""
        while any(
            "_o%d%s" % (i, suffix) in taken or "_i%d%s" % (i, suffix) in taken
            for i in range(max(input_dims, output_dims) + 1)
        ):
            suffix += "_"

        def oname(i: int) -> str:
            return "_o%d%s" % (i, suffix)

        def iname(i: int) -> str:
            return "_i%d%s" % (i, suffix)

        # Create nested SDFG
        nsdfg = SDFG("reduce")

        # Kept-dim stride = ARRAY stride × input subset STEP → strided input (a[0:2N:2])
        # indexes right elements; subset begin folded into _in ptr by caller. Step-1 unchanged.
        in_shape = insubset.size()
        in_strides = [input_data.strides[orig] * insubset[j][2] for j, orig in enumerate(isqdim)]
        # A whole reduction over several axes of a row-major block is the one-axis case over its elements: seen
        # flat, it takes the bounded grid-stride launch below instead of one block (and one atomic) per 128 elements.
        flat = (
            len(axes) > 1
            and len(axes) == len(in_shape)
            and outer_schedule == dtypes.ScheduleType.GPU_Device
            and ExpandReducePure.row_major(in_shape, in_strides)
        )
        if flat:
            in_shape, in_strides = [functools.reduce(operator.mul, in_shape)], [in_strides[-1]]
        out_shape = outsubset.size()
        # The step of a strided output as well, for the input's reason
        out_strides = [output_data.strides[d] * outedge.data.subset[d][2] for d in osqdim]
        declare_parent_symbols(nsdfg, sdfg, [in_shape, in_strides, out_shape, out_strides], state, node)
        nsdfg.add_array("_in", in_shape, input_data.dtype, strides=in_strides, storage=input_data.storage)

        nsdfg.add_array(
            "_out",
            out_shape,
            output_data.dtype,
            strides=out_strides,
            storage=output_data.storage,
        )

        if len(axes) == 0 and not folds:
            # Degenerate reduction, do nothing
            nstate = nsdfg.add_state()
            r = nstate.add_read("_in")
            w = nstate.add_write("_out")
            nstate.add_edge(
                r,
                None,
                w,
                None,
                dace.Memlet(
                    data="_in",
                    subset=dace.subsets.Range.from_array(nsdfg.arrays["_in"]),
                    other_subset=dace.subsets.Range.from_array(nsdfg.arrays["_out"]),
                ),
            )
            return nsdfg

        # If identity is defined, add an initialization state
        if node.identity is not None:
            init_state = nsdfg.add_state()
            nstate = nsdfg.add_state()
            nsdfg.add_edge(init_state, nstate, dace.InterstateEdge())

            # Add initialization as a map
            init_state.add_mapped_tasklet(
                "reduce_init",
                {oname(i): "0:%s" % symstr(d) for i, d in enumerate(outedge.data.subset.size())},
                {},
                "__out = %s" % node.identity,
                {"__out": dace.Memlet.simple("_out", ",".join([oname(i) for i in osqdim]))},
                external_edges=True,
            )
        else:
            nstate = nsdfg.add_state()
        # END OF INIT

        if len(axes) == 0:
            nstate.add_edge(
                nstate.add_read("_in"),
                None,
                nstate.add_write("_out"),
                None,
                dace.Memlet(
                    data="_out",
                    subset=dace.subsets.Range.from_array(nsdfg.arrays["_out"]),
                    other_subset=dace.subsets.Range.from_array(nsdfg.arrays["_in"]),
                    wcr=node.wcr,
                ),
            )
            return nsdfg

        # (If axes != all) Add outer map, which corresponds to the output range
        if len(axes) != input_dims:
            # Interleave input and output axes to match input memlet
            ictr, octr = 0, 0
            input_subset = []
            for i in isqdim:
                if i in axes:
                    input_subset.append(iname(ictr))
                    ictr += 1
                else:
                    input_subset.append(oname(octr))
                    octr += 1

            ome, omx = nstate.add_map(
                "reduce_output",
                {oname(i): "0:%s" % symstr(sz) for i, sz in enumerate(outsubset.size())},
                schedule=outer_schedule,
            )
            outm = dace.Memlet.simple("_out", ",".join([oname(i) for i in range(output_dims)]), wcr_str=node.wcr)
            # On the device the outer map gives each output one thread, which folds its rows in a Sequential map: no
            # other thread writes that element. With symbolic sizes the outer map is later grid-stride tiled, the
            # conflict check can no longer tie the element to one thread, and every element became a CAS loop
            # (8.82 ms against 0.45 ms with plain writes for a max over axis 0 of 8192^2, GH200).
            outm.wcr_nonatomic = outer_schedule == dtypes.ScheduleType.GPU_Device
            inmm = dace.Memlet.simple("_in", ",".join(input_subset))
        else:
            ome, omx = None, None
            outm = dace.Memlet.simple("_out", "0", wcr_str=node.wcr)
            inmm = dace.Memlet.simple("_in", ",".join([iname(i) for i in range(len(axes))]))

        if flat:
            ExpandReducePure.add_grid_stride_reduction(
                nstate, iname(0), in_shape[0], dace.Memlet.simple("_in", iname(0)), outm, suffix
            )
            return nsdfg
        if ome is None and len(axes) == 1 and outer_schedule == dtypes.ScheduleType.GPU_Device:
            ExpandReducePure.add_grid_stride_reduction(
                nstate, iname(0), insubset.size()[isqdim.index(axes[0])], inmm, outm, suffix
            )
            return nsdfg

        # Add inner map, which corresponds to the range to reduce, containing
        # an identity tasklet
        # With no outer map the inner one IS the outermost scope, so it carries that schedule.
        ime, imx = nstate.add_map(
            "reduce_values",
            {iname(i): "0:%s" % symstr(insubset.size()[isqdim.index(axis)]) for i, axis in enumerate(sorted(axes))},
            schedule=inner_schedule if ome is not None else outer_schedule,
        )

        # Add identity tasklet for reduction
        t = nstate.add_tasklet("identity", {"__inp": None}, {"__out": None}, "__out = __inp")

        # Connect everything
        r = nstate.add_read("_in")
        w = nstate.add_read("_out")
        if ome:
            nstate.add_memlet_path(r, ome, ime, t, dst_conn="__inp", memlet=inmm)
            nstate.add_memlet_path(t, imx, omx, w, src_conn="__out", memlet=outm)
        else:
            nstate.add_memlet_path(r, ime, t, dst_conn="__inp", memlet=inmm)
            nstate.add_memlet_path(t, imx, w, src_conn="__out", memlet=outm)

        from dace.transformation import dataflow

        # ``validate=False``: this SDFG is still DETACHED, so nothing here can see the scope it is
        # about to be placed in. A device-resident operand read by the Sequential maps above then
        # reads as a host access of GPU memory -- which it is not, because the node these maps
        # replace is inside a kernel. The graph is validated in context by the caller.
        nsdfg.apply_transformations_repeated(dataflow.MapCollapse, validate=False)

        # Few outputs split whatever the layout. When the outputs are the contiguous axis one thread per output reads
        # coalesced, but 8192 outputs are 8192 threads, and how fast they go is up to the launch: 0.38 ms in 32-thread
        # blocks, 1.66 ms in the 64 blocks of 128 threads CPF launches, against 0.51 ms split (viterbi, GH200).
        if ome is not None and len(axes) == 1 and outer_schedule == dtypes.ScheduleType.GPU_Device:
            ExpandReducePure.add_split_reduction(
                nsdfg,
                nstate,
                {oname(i): symstr(sz) for i, sz in enumerate(outsubset.size())},
                insubset.size()[isqdim.index(axes[0])],
                inmm,
                outm,
                iname(0),
                suffix,
            )
        return nsdfg


@dace.library.expansion
class ExpandReducePureSequentialDim(pm.ExpandTransformation):
    """
    Pure SDFG Reduce expansion replaces a reduce node with nested maps and
    edges with WCR.
    """

    environments = []

    @classmethod
    def unsupported(cls, node, state, sdfg):
        if degenerate_reduction(node, state):
            return "a degenerate reduction (no axis of extent above one) is a copy"
        if node.identity is None:
            return "the accumulator needs an identity to start from"
        return None

    @staticmethod
    def expansion(node: "Reduce", state: SDFGState, sdfg: SDFG):
        node.validate(sdfg, state)
        ExpandReducePureSequentialDim.require_supported(node, state, sdfg)
        refuse_fold_on_every_thread(node, state)
        stage_reduce_output_wcr(node, state)
        inedge: graph.MultiConnectorEdge = node.input_edge(state)
        outedge: graph.MultiConnectorEdge = node.output_edge(state)
        insubset = dcpy(inedge.data.subset)
        isqdim = insubset.squeeze()
        input_data = sdfg.arrays[inedge.data.data]
        output_data = sdfg.arrays[outedge.data.data]

        # Standardize and squeeze axes
        axes = node.axes if node.axes is not None else list(range(len(inedge.data.subset)))
        axes = [axis for axis in axes if axis in isqdim]

        # Create nested SDFG. The connectors are the outer containers themselves and every memlet inside is
        # absolute, as the nested SDFG contract requires: a dimension that is not iterated keeps its begin.
        nsdfg = SDFG("reduce")
        defined = state.symbols_defined_at(node)
        declare_parent_symbols(
            nsdfg, sdfg, [input_data.shape, input_data.strides, output_data.shape, output_data.strides], state, node
        )
        nsdfg.add_datadesc("_in", dcpy(input_data))
        nsdfg.add_datadesc("_out", dcpy(output_data))
        nsdfg.arrays["_in"].transient = False
        nsdfg.arrays["_out"].transient = False

        # The accumulator is the OUTPUT element type, as in ``dace::reduce``: an int8 mask summed into an int64
        # total must not wrap at 127.
        nsdfg.add_transient("acc", [1], output_data.dtype, dtypes.StorageType.Register)

        nstate = nsdfg.add_state()

        # The memlets carry the outer subsets verbatim, so the nested map parameters must not shadow a symbol they
        # use (an enclosing map's ``_o0``, for one)
        taken = {str(s) for s in inedge.data.subset.free_symbols | outedge.data.subset.free_symbols}
        taken |= {str(sym) for sym in defined.keys()}
        prefix = "_"
        while any(name.startswith((prefix + "i", prefix + "o")) for name in taken):
            prefix += "_"

        # Interleave input and output axes to match input memlet
        def absolute(subset: subsets.Range, dim: int, param: str) -> str:
            begin, _, step = subset[dim]
            return f"{symstr(begin)} + ({symstr(step)}) * {param}"

        input_size = inedge.data.subset.size()
        ictr, octr = 0, 0
        input_subset = []
        for i in range(len(input_size)):
            if i in axes:
                input_subset.append(absolute(inedge.data.subset, i, f"{prefix}i{ictr}"))
                ictr += 1
            elif input_size[i] != 1:
                input_subset.append(absolute(inedge.data.subset, i, f"{prefix}o{octr}"))
                octr += 1
            else:
                input_subset.append(symstr(inedge.data.subset[i][0]))

        output_subset = []
        output_ranges = {}
        for i, size in enumerate(outedge.data.subset.size()):
            if size != 1:
                param = f"{prefix}o{len(output_ranges)}"
                output_subset.append(absolute(outedge.data.subset, i, param))
                output_ranges[param] = f"0:{symstr(size)}"
            else:
                output_subset.append(symstr(outedge.data.subset[i][0]))

        # A single output element still gets the map that scopes the accumulator reset
        ome, omx = nstate.add_map("reduce_output", output_ranges or {f"{prefix}o0": "0:1"})
        outm = dace.Memlet.simple("_out", ",".join(output_subset))
        inmm = dace.Memlet.simple("_in", ",".join(input_subset))

        idt = nstate.add_tasklet("reset", {}, {_OUT}, f"{_OUT} = {node.identity}")
        nstate.add_edge(ome, None, idt, None, dace.Memlet())

        accread = nstate.add_access("acc")
        accwrite = nstate.add_access("acc")
        nstate.add_edge(idt, _OUT, accread, None, dace.Memlet("acc"))

        # Add inner map, which corresponds to the range to reduce, containing
        # an identity tasklet
        ime, imx = nstate.add_map(
            "reduce_values",
            {
                f"{prefix}i{i}": "0:%s" % symstr(insubset.size()[isqdim.index(axis)])
                for i, axis in enumerate(sorted(axes))
            },
            schedule=dtypes.ScheduleType.Sequential,
        )

        # Add identity tasklet for reduction
        t = nstate.add_tasklet("identity", {_ACC: None, _IN: None}, {_OUT: None}, f"{_OUT} = {_IN}")

        # Connect everything
        r = nstate.add_read("_in")
        w = nstate.add_write("_out")
        nstate.add_memlet_path(r, ome, ime, t, dst_conn=_IN, memlet=inmm)
        nstate.add_memlet_path(accread, ime, t, dst_conn=_ACC, memlet=dace.Memlet("acc[0]"))
        nstate.add_memlet_path(t, imx, accwrite, src_conn=_OUT, memlet=dace.Memlet("acc[0]", wcr=node.wcr))
        # Same dtype by construction now, so the store is a plain copy edge; the cast tasklet the
        # input-typed accumulator needed is gone with it. The widening happens per element instead,
        # on the identity tasklet's connectors, which is where it belongs.
        nstate.add_memlet_path(accwrite, omx, w, memlet=outm)

        from dace.transformation import dataflow

        # ``validate=False``: this SDFG is still DETACHED, so nothing here can see the scope it is
        # about to be placed in. A device-resident operand read by the Sequential maps above then
        # reads as a host access of GPU memory -- which it is not, because the node these maps
        # replace is inside a kernel. The graph is validated in context by the caller.
        nsdfg.apply_transformations_repeated(dataflow.MapCollapse, validate=False)

        return nsdfg


def stage_gpu_reduction_output(node: "Reduce", state: SDFGState, sdfg: SDFG):
    """Route a GPU reduction whose destination is not device-resident through a device transient.

    The device expansions write through a device pointer, so a host destination -- typically a
    scalar reduced over every axis -- reaches codegen as an illegal copy. Reduce into a one-element
    GPU_Global transient instead and let the edge out of it lower to the device-to-host copy.
    """
    outedge = node.output_edge(state)
    desc = sdfg.arrays[outedge.data.data]
    if desc.storage in (dtypes.StorageType.GPU_Global, dtypes.StorageType.GPU_Shared):
        return

    name, _ = sdfg.add_array(
        f"{node.label}_gpu_out",
        [1],
        desc.dtype,
        storage=dtypes.StorageType.GPU_Global,
        transient=True,
        find_new_name=True,
    )
    staged = state.add_access(name)
    state.add_edge(node, outedge.src_conn, staged, None, dace.Memlet(f"{name}[0:1]"))
    state.add_edge(staged, None, outedge.dst, outedge.dst_conn, dcpy(outedge.data))
    state.remove_edge(outedge)


def stage_reduce_output_wcr(node: "Reduce", state: SDFGState) -> None:
    """Stage a WCR-carrying Reduce output through a same-storage transient.

    A WCR on a Reduce output edge folds the old destination value in:
    ``dst = wcr(dst, identity (+) fold(inputs))``. The expansions below
    overwrite the output slot with the identity-seeded fold and emit a plain
    final write, silently dropping the old value. Staging the node output into
    a fresh transient keeps every expansion byte-identical (they see a plain
    out edge), while the staged transient drains into the destination through
    the original WCR memlet, which generic codegen folds correctly. Inside a
    scope the transient is scope-local (allocated per iteration, so a parallel
    map does not share it) and drains through the edge to the scope exit. No-op
    unless the out edge carries a WCR, the node has an identity, and the edge
    writes its array directly or leaves through a map exit. Identity-free nodes
    keep their legacy fold-onto-output behavior.
    """
    outedge = node.output_edge(state)
    if outedge.data is None or outedge.data.wcr is None:
        return
    if node.identity is None:
        return
    dst = outedge.dst
    writes_array = isinstance(dst, dace.nodes.AccessNode) and dst.data == outedge.data.data
    if not writes_array and not isinstance(dst, dace.nodes.MapExit):
        return
    sdfg = state.sdfg
    out_desc = sdfg.arrays[outedge.data.data]
    in_scope = state.entry_node(node) is not None
    name, _ = sdfg.add_transient(
        f"{node.label}_wcr_out",
        outedge.data.subset.size(),
        out_desc.dtype,
        storage=dtypes.StorageType.Default if in_scope else out_desc.storage,
        find_new_name=True,
    )
    staged = state.add_access(name)
    node_memlet = dcpy(outedge.data)
    node_memlet.data = name
    node_memlet.subset = dace.subsets.Range.from_array(sdfg.arrays[name])
    node_memlet.other_subset = None
    node_memlet.wcr = None
    state.add_edge(node, outedge.src_conn, staged, None, node_memlet)
    state.add_edge(staged, None, outedge.dst, outedge.dst_conn, dcpy(outedge.data))
    state.remove_edge(outedge)


@dace.library.expansion
class ExpandReduceAuto(pm.ExpandTransformation):
    """
    Dispatches to one of the existing expansions based on the node's schedule, which
    ``set_default_schedule_and_storage_types`` assigns before expansion:

    * inside a GPU kernel, outside thread-level code -> the thread-block collective
      (:func:`~dace.libraries.standard.block_reduce.in_kernel_block_implementation`).

    * ``Sequential`` (the node is nested in a parallel map) -> the sequential accumulator,
      whose combination order is fixed and therefore independent of the thread count. It needs
      an identity to seed the accumulator, so a node without one goes the parallel way.
    * a GPU schedule -> ``ExpandReduceGPUAuto``, which plans the device schedule itself, or the pure expansion
      for a node it refuses.
    * ``Default``, i.e. nobody inferred one -> the pure map+WCR expansion. This is not codegen
      (``codegen.py`` infers schedules *before* it expands), it is a caller running
      ``expand_library_nodes()`` on a graph it still intends to transform, and the OpenMP
      expansion returns an opaque C++ tasklet that no dataflow transformation can see into
      (``LiftContractions`` stops recognising the reduction, fusion stops fusing it).
    * any other concrete schedule -> OpenMP (the pure expansion for a node it refuses), which emits a real ``reduction()`` clause instead
      of a per-element atomic. It reassociates, so it is not reproducible across thread counts;
      that is the accepted cost of a parallel reduction.
    """

    environments = []

    @staticmethod
    def expansion(node: "Reduce", state: SDFGState, sdfg: SDFG):
        block = in_kernel_block_implementation(node, state)
        if block is not None:
            stage_reduce_output_wcr(node, state)
            node.implementation = block
            release_kernel_block_size(node, state)
            return Reduce.implementations[block].delegate(node, state, sdfg)
        if (
            node.schedule == dtypes.ScheduleType.Sequential
            and ExpandReducePureSequentialDim.unsupported(node, state, sdfg) is None
        ):
            return ExpandReducePureSequentialDim.delegate(node, state, sdfg)
        if node.schedule in dtypes.GPU_SCHEDULES:
            if ExpandReduceGPUAuto.unsupported(node, state, sdfg) is not None:
                return ExpandReducePure.delegate(node, state, sdfg)
            stage_gpu_reduction_output(node, state, sdfg)
            return ExpandReduceGPUAuto.delegate(node, state, sdfg)
        # Un-inferred (``Default``): stay in dataflow form so later passes can still match the reduction.
        if (
            node.schedule == dtypes.ScheduleType.Default
            or ExpandReduceOpenMP.unsupported(node, state, sdfg) is not None
        ):
            return ExpandReducePure.delegate(node, state, sdfg)
        return ExpandReduceOpenMP.delegate(node, state, sdfg)


def openmp_reducible_types(input_type: dtypes.typeclass, output_type: dtypes.typeclass) -> bool:
    """Whether an OpenMP reduction takes these element types: scalars only, no struct / vector / pointer."""
    return type(input_type) is dtypes.typeclass and type(output_type) is dtypes.typeclass


def loops_around(block: ControlFlowBlock, variables: list[str], sizes: list) -> ControlFlowBlock:
    """``block`` in sequential loops from zero over ``sizes``, the first the outermost."""
    for variable, size in reversed(list(zip(variables, sizes))):
        loop = counted_loop(f"rows{variable}", variable, "0", symstr(size, cpp_mode=False))
        chain(loop, [block])
        block = loop
    return block


@dace.library.expansion
class ExpandReduceOpenMP(pm.ExpandTransformation):
    """CPU lowering of the ``Reduce`` node onto the ``dace::reduce`` runtime facility.

    One call per output element into ``dace/reduction.h``: ``::dace::reduce::<op>`` only when this
    node IS the outermost parallel work, ``::dace::reduce::seq::<op>`` under an enclosing
    ``omp parallel for`` over the kept axes or any enclosing parallel map / loop -- the entries have
    no runtime nesting check, so SCOPE decides that here, statically. The ``reduction`` clause is the
    header's -- no pragma, no per-element atomic here. SHAPES: the reduced axes split into the
    innermost CONTIGUOUS run (consecutive indices whose strides nest exactly, hence one
    ``count``/``stride`` walk) plus the rest; the run is the call, the rest are plain C loops around
    it -- shared out under one ``reduction`` clause, each folding its run with the ``seq`` entry, when the node
    opens the region -- and no strided input is ever packed, so a single-axis reduction (the ``LoopToReduce`` shape)
    and a full dense reduction are each ONE call with no loops. A degenerate reduction, unrecognised
    WCR, non-scalar dtype or Windows is refused.
    """

    environments = []

    #: ReductionType -> (``dace::reduce`` entry point, seed expression, statement applying the call).
    #: ``{s}`` is the initial value, the identity or the output element, and ``{o}`` the output element. An associative
    #: op seeds from the initial value, so an empty range yields it. ``Sub`` is ``initial - sum(x)`` (what
    #: OpenMP's deprecated ``-`` does), ``Div`` is ``initial / prod(x)``, the only parallel ``/``.
    _REDUCTION_TYPE_TO_RUNTIME = {
        dtypes.ReductionType.Max: ("max", "{s}", "{o} = {call};"),
        dtypes.ReductionType.Min: ("min", "{s}", "{o} = {call};"),
        dtypes.ReductionType.Sum: ("sum", "{s}", "{o} = {call};"),
        dtypes.ReductionType.Product: ("product", "{s}", "{o} = {call};"),
        dtypes.ReductionType.Bitwise_And: ("bitwise_and", "{s}", "{o} = {call};"),
        dtypes.ReductionType.Logical_And: ("logical_and", "{s}", "{o} = {call};"),
        dtypes.ReductionType.Bitwise_Or: ("bitwise_or", "{s}", "{o} = {call};"),
        dtypes.ReductionType.Logical_Or: ("logical_or", "{s}", "{o} = {call};"),
        dtypes.ReductionType.Bitwise_Xor: ("bitwise_xor", "{s}", "{o} = {call};"),
        dtypes.ReductionType.Sub: ("sum", "({t})0", "{o} = {s} - {call};"),
        dtypes.ReductionType.Div: ("product", "({t})1", "{o} = {s} / {call};"),
    }

    #: Integer-only: no ``&`` / ``|`` / ``^`` exists on a floating-point operand, in C++ or in OpenMP.
    BITWISE_REDUCTIONS = (
        dtypes.ReductionType.Bitwise_And,
        dtypes.ReductionType.Bitwise_Or,
        dtypes.ReductionType.Bitwise_Xor,
    )

    #: Real-only: a complex operand has neither an ordering nor a boolean conversion, so C++ has no
    #: ``<`` / ``&&`` for it and OpenMP no ``min`` / ``max`` reduction. ``+`` and ``*`` are the only
    #: reductions defined on complex -- the same policy ``dace::reduce::detail::real_seed`` asserts.
    REAL_ONLY_REDUCTIONS = (
        dtypes.ReductionType.Min,
        dtypes.ReductionType.Max,
        dtypes.ReductionType.Logical_And,
        dtypes.ReductionType.Logical_Or,
    )

    @staticmethod
    def contiguous_tail(raxes, sizes, strides):
        """Longest suffix of ``raxes`` that is one contiguous walk: consecutive indices whose strides
        nest exactly (``stride[a] == stride[a + 1] * size[a + 1]``), so the run is addressable as
        ``count`` elements ``stride`` apart. An unprovable symbolic pair ends it (more loops)."""
        cut = len(raxes) - 1
        while cut > 0:
            outer, inner = raxes[cut - 1], raxes[cut]
            if inner != outer + 1:
                break
            try:
                if bool(simplify(strides[outer] - strides[inner] * sizes[inner]) != 0):
                    break
            except TypeError:
                break
            cut -= 1
        return raxes[cut:]

    #: How the output element ``{a}`` takes in the input element ``{x}`` in the column form, as Python; min and
    #: max order NaN as ``std::min`` / ``std::max`` do, as the ``dace::reduce`` entries do.
    COLUMN_FOLDS = {
        dtypes.ReductionType.Sum: "{a} + {x}",
        dtypes.ReductionType.Product: "{a} * {x}",
        dtypes.ReductionType.Min: "{x} if {x} < {a} else {a}",
        dtypes.ReductionType.Max: "{x} if {a} < {x} else {a}",
    }

    #: Output elements per block of the column form: eight cache lines of doubles, one block per thread at a time.
    COLUMN_BLOCK = 64

    @staticmethod
    def operand_sdfg(node: "Reduce", state: SDFGState, sdfg: SDFG) -> SDFG:
        """An empty SDFG over ``_in`` and ``_out``, the operands of ``node`` as its memlets see them."""
        nsdfg = SDFG("reduce")
        memlets = {"_in": node.input_edge(state).data, "_out": node.output_edge(state).data}
        shapes = [memlet.subset.size() for memlet in memlets.values()]
        strides = [sdfg.arrays[memlet.data].strides for memlet in memlets.values()]
        steps = [[step for _, _, step in memlet.subset] for memlet in memlets.values()]
        declare_parent_symbols(nsdfg, sdfg, [*shapes, *strides, *steps], state, node)
        for name, memlet in memlets.items():
            connector_array(nsdfg, name, memlet, sdfg)
        return nsdfg

    @staticmethod
    def over_outputs(body: SDFG, ranges: dict[str, tuple], schedule: dtypes.ScheduleType, reads_output: bool) -> SDFG:
        """``body``, an SDFG over whole ``_in`` and ``_out``, once per point of a map over ``ranges``."""
        nsdfg = SDFG("reduce_outputs")
        for name, dtype in body.symbols.items():
            if name not in ranges:
                nsdfg.add_symbol(name, dtype)
        for name in ("_in", "_out"):
            nsdfg.add_datadesc(name, dcpy(body.arrays[name]))
        state = nsdfg.add_state("outputs")
        entry, leave = state.add_map("reduce_output", ranges, schedule=schedule)
        if entry.map.schedule == dtypes.ScheduleType.CPU_Multicore:
            entry.map.schedule = entry.map.schedule.replace(collapse=len(ranges))
        inputs = ["_in", "_out"] if reads_output else ["_in"]
        nested = state.add_nested_sdfg(body, dict.fromkeys(inputs), {"_out": None})
        for name in inputs:
            whole = dace.Memlet.from_array(name, nsdfg.arrays[name])
            state.add_memlet_path(state.add_read(name), entry, nested, dst_conn=name, memlet=whole)
        whole = dace.Memlet.from_array("_out", nsdfg.arrays["_out"])
        state.add_memlet_path(nested, leave, state.add_write("_out"), src_conn="_out", memlet=whole)
        return nsdfg

    @staticmethod
    def columns(node: "Reduce", state: SDFGState, sdfg: SDFG, redtype, nan_type, parallel: bool) -> SDFG | None:
        """The column form of a partial reduction, or ``None`` where it does not apply.

        Reducing the strided axes of ``in[r, o]`` into a contiguous ``out[o]`` one output element at a time walks a
        column per element, a cache line per input. The column form interchanges the loops: per block of outputs, the
        reduced axes in order outside and the kept axis contiguous inside, so every input line is read whole and the
        fold vectorizes across outputs. It applies to one kept axis of unit input stride, reduced axes that are one
        strided walk, and a sum, product, min or max.
        """
        inedge, outedge = node.input_edge(state), node.output_edge(state)
        input_data, output_data = sdfg.arrays[inedge.data.data], sdfg.arrays[outedge.data.data]
        if redtype not in ExpandReduceOpenMP.COLUMN_FOLDS:
            return None
        if numpy.issubdtype(output_data.dtype.type, numpy.complexfloating):
            return None
        subset = inedge.data.subset
        input_dims = len(subset)
        axes = node.axes if node.axes is not None else list(range(input_dims))
        sizes = subset.size()
        kept = [i for i in range(input_dims) if i not in axes and sizes[i] != 1]
        raxes = sorted(a for a in axes if sizes[a] != 1)
        if len(kept) != 1 or not raxes:
            return None
        (axis,) = kept
        strides = {a: input_data.strides[a] * subset[a][2] for a in range(input_dims)}
        group = ExpandReduceOpenMP.contiguous_tail(raxes, {a: sizes[a] for a in raxes}, strides)
        if len(group) != len(raxes) or simplify(strides[axis] - 1) != 0 or simplify(strides[group[-1]] - 1) == 0:
            return None
        out_dims = [i for i, size in enumerate(outedge.data.subset.size()) if size != 1]
        if len(out_dims) != 1:
            return None

        body = ExpandReduceOpenMP.operand_sdfg(node, state, sdfg)
        b, o, *rows = free_parameters(
            ["_b", "_o", *(f"_r{i}" for i in range(len(raxes)))], [*body.arrays.values(), node]
        )
        index = {axis: o, **dict(zip(raxes, rows))}
        element = dace.Memlet(f"_in[{', '.join(index.get(i, '0') for i in range(input_dims))}]")
        out = f"_out[{', '.join(o if i == out_dims[0] else '0' for i in range(len(outedge.data.subset)))}]"
        width = sizes[axis]
        start = symbolic.pystr_to_symbolic(b)
        block = {o: (start, sympy.Min(start + ExpandReduceOpenMP.COLUMN_BLOCK, width) - 1, 1)}

        def outputs_map(label: str, code: str, reads: dict[str, dace.Memlet]) -> SDFGState:
            step = SDFGState(label, sdfg=body)
            tasklet, entry, _ = step.add_mapped_tasklet(
                label, block, reads, code, {_OUT: dace.Memlet(out)}, dtypes.ScheduleType.Sequential, external_edges=True
            )
            entry.map.omp_simd = True
            if _IN in reads and redtype in (dtypes.ReductionType.Min, dtypes.ReductionType.Max):
                tasklet.add_in_connector(_IN, output_data.dtype, force=True)
            return step

        fold = ExpandReduceOpenMP.COLUMN_FOLDS[redtype]
        if nan_type is not None:  # the new element also wins when it is NaN
            fold = fold.replace(" if ", " if {x} != {x} or ")
        step: ControlFlowBlock = outputs_map(
            "fold", f"{_OUT} = {fold.format(a=_ACC, x=_IN)}", {_IN: element, _ACC: dace.Memlet(out)}
        )
        step = loops_around(step, rows, [sizes[a] for a in raxes])
        seed = [] if node.identity is None else [outputs_map("seed", f"{_OUT} = {node.identity}", {})]
        chain(body, [*seed, step])

        schedule = dtypes.ScheduleType.CPU_Multicore if parallel else dtypes.ScheduleType.Sequential
        nsdfg = ExpandReduceOpenMP.over_outputs(
            body, {b: (0, width - 1, ExpandReduceOpenMP.COLUMN_BLOCK)}, schedule, node.identity is None
        )
        # Without ``restrict`` GCC keeps one row per pass: its unroll-and-jam folds two rows at once, which is slower on
        # rows that come from memory (column_sum, 128 ms against 109 ms). The inner loop carries ``omp simd`` itself.
        for desc in body.arrays.values():
            desc.may_alias = True
        if parallel:
            entry = next(n for n in nsdfg.start_state.nodes() if isinstance(n, nd.MapEntry))
            entry.map.schedule = entry.map.schedule.replace(schedule=dtypes.OMPScheduleType.Static)
        return nsdfg

    @staticmethod
    def reduction_type(node: "Reduce") -> dtypes.ReductionType:
        """The recognised NaN-propagating folds lower exactly (inline fold); every other reduction type goes through
        the detected builtin."""
        return nan_propagating_type(node.wcr) or detect_reduction_type(node.wcr, openmp=True)

    @classmethod
    def unsupported(cls, node, state, sdfg):
        if platform.system() == "Windows":
            return "OpenMP reduction expansion is not supported on Visual C++"
        input_data = sdfg.arrays[node.input_edge(state).data.data]
        output_data = sdfg.arrays[node.output_edge(state).data.data]
        # Scalar element types only; a struct / vector / pointer dtype has no OpenMP reduction.
        if not openmp_reducible_types(input_data.dtype, output_data.dtype):
            return f"OpenMP takes scalar element types, got {input_data.dtype} -> {output_data.dtype}"
        if cls.reduction_type(node) not in cls._REDUCTION_TYPE_TO_RUNTIME:
            return f'the reduction type of "{node.wcr}" is not supported'
        if degenerate_reduction(node, state):
            return "a degenerate reduction (no axis of extent above one) is a copy"
        return None

    @staticmethod
    def expansion(node: "Reduce", state: SDFGState, sdfg: SDFG):
        node.validate(sdfg, state)
        ExpandReduceOpenMP.require_supported(node, state, sdfg)
        stage_reduce_output_wcr(node, state)
        inedge: graph.MultiConnectorEdge = node.input_edge(state)
        outedge: graph.MultiConnectorEdge = node.output_edge(state)
        input_dims = len(inedge.data.subset)
        output_dims = len(outedge.data.subset)
        input_data = sdfg.arrays[inedge.data.data]
        output_data = sdfg.arrays[outedge.data.data]

        nan_type = nan_propagating_type(node.wcr)
        redtype = ExpandReduceOpenMP.reduction_type(node)

        if redtype in ExpandReduceOpenMP.BITWISE_REDUCTIONS:
            elemtype = output_data.dtype
            if not numpy.issubdtype(elemtype.type, numpy.integer) and elemtype != dtypes.bool_:
                raise ValueError(
                    'Bitwise reduction "%s" is not defined for non-integral data type %s '
                    '(reducing into "%s"). Bitwise operators do not exist for floating-point '
                    "or complex operands in C++, and OpenMP has no reduction for them either. "
                    "Use a logical reduction (&&, ||) or an integer dtype." % (node.wcr, elemtype, outedge.data.data)
                )

        if redtype in ExpandReduceOpenMP.REAL_ONLY_REDUCTIONS:
            for elemtype, name in ((input_data.dtype, inedge.data.data), (output_data.dtype, outedge.data.data)):
                if numpy.issubdtype(elemtype.type, numpy.complexfloating):
                    raise ValueError(
                        'Reduction "%s" is not defined for complex data type %s (on "%s"). '
                        "A complex operand has no ordering and no boolean conversion, so C++ has "
                        'no "<" / "&&" for it and OpenMP no min/max reduction. Only sum and '
                        "product are defined on complex." % (node.wcr, elemtype, name)
                    )

        fname, seed_fmt, stmt = ExpandReduceOpenMP._REDUCTION_TYPE_TO_RUNTIME[redtype]

        axes = node.axes if node.axes is not None else list(range(input_dims))
        raxes = sorted(axes)
        sizes = {a: inedge.data.subset.size()[a] for a in raxes}
        strides = {a: input_data.strides[a] * inedge.data.subset[a][2] for a in raxes}
        group = ExpandReduceOpenMP.contiguous_tail(raxes, sizes, strides)
        outer_red = raxes[: len(raxes) - len(group)]

        outer_loops = len(axes) != input_dims

        # SCOPE decides the shape, not ``node.schedule``: that is storage-derived, so a Reduce nested
        # in a parallel map arrives carrying ``CPU_Multicore``. A re-entered node opens no region.
        from dace.transformation.passes.canonicalize.libnode_parallelism import libnode_is_sequential

        reentered = libnode_is_sequential(node, state, sdfg)

        columns = ExpandReduceOpenMP.columns(node, state, sdfg, redtype, nan_type, not reentered)
        if columns is not None:
            inedge.dst_conn, outedge.src_conn = "_in", "_out"
            return columns

        # The contiguous run is one ``dace::reduce`` call. The reduced axes outside of it are loops, in order, or one
        # parallel map where no kept axis is; the kept axes are a map around everything.
        ctype = output_data.dtype.ctype
        count = sym2cpp(functools.reduce(operator.mul, [sizes[a] for a in group], 1))
        stride = sym2cpp(strides[group[-1]])

        def reduce_code(out: str, element: str | None) -> str:
            """The statement folding the run into ``out``, from ``element`` or, without one, from the identity."""
            initial = element if element is not None else f"({ctype})({sym2cpp(node.identity)})"
            call = "::dace::reduce::{seq}{fn}({x}, (long)({count}), (long)({stride}), {seed})".format(
                seq="seq::" if outer_loops or reentered or outer_red or nan_type is not None else "",
                fn=fname if nan_type is None else f"{fname}_or_nan",
                x=_IN,
                count=count,
                stride=stride,
                seed=seed_fmt.format(s=initial, t=ctype),
            )
            return stmt.format(o=out, s=initial, call=call)

        types = {_IN: dace.pointer(input_data.dtype), _ACC: output_data.dtype}
        if not outer_loops and not outer_red:
            code = "" if node.identity is None else f"{_OUT}[0] = {sym2cpp(node.identity)};\n"
            inedge._dst_conn, outedge._src_conn = _IN, _OUT
            node.add_in_connector(_IN)
            node.add_out_connector(_OUT)
            return dace.nodes.Tasklet(
                "reduce",
                {_IN: types[_IN]},
                {_OUT: dace.pointer(output_data.dtype)},
                code + reduce_code(f"{_OUT}[0]", f"{_OUT}[0]"),
                language=dace.Language.CPP,
            )

        body = ExpandReduceOpenMP.operand_sdfg(node, state, sdfg)
        used = [*body.arrays.values(), node]
        outputs = free_parameters([f"_o{i}" for i in range(output_dims)], used)
        reduced = free_parameters([f"_i{i}" for i in range(len(outer_red))], used)
        # A slice's kept unit dimension (``P[1, 0:M, 0:K]``) has no output dimension, and an output unit dimension (a
        # View's dropped one) is no loop an input dimension walks.
        in_sizes, out_sizes = inedge.data.subset.size(), outedge.data.subset.size()
        kept = [i for i in range(input_dims) if i not in axes]
        out_loops = list(range(output_dims))
        if len(kept) != output_dims:
            kept = [i for i in kept if in_sizes[i] != 1]
            out_loops = [i for i in out_loops if out_sizes[i] != 1]
        index = dict.fromkeys(range(input_dims), "0")
        index.update({i: f"0:{symstr(sizes[i], cpp_mode=False)}" for i in group})
        index.update(zip(outer_red, reduced))
        index.update({i: outputs[dim] for i, dim in zip(kept, out_loops)} if outer_loops else {})
        run = dace.Memlet(f"_in[{', '.join(index.values())}]")
        out = f"_out[{', '.join(outputs if outer_loops else ['0'] * output_dims)}]"

        from_identity = node.identity is not None and not outer_red
        # A NaN-propagating or complex fold has no reduction clause
        is_complex = numpy.issubdtype(output_data.dtype.type, numpy.complexfloating)
        if outer_loops or reentered or nan_type is not None or is_complex:
            reads = {_IN: run} if from_identity else {_IN: run, _ACC: dace.Memlet(out)}
            code = reduce_code(_OUT, None if from_identity else _ACC)
            fold: ControlFlowBlock = tasklet_state(
                body, "reduce", code, reads, {_OUT: dace.Memlet(out)}, dtypes.Language.CPP
            )
            tasklet = next(n for n in fold.nodes() if isinstance(n, nd.Tasklet))
            tasklet.in_connectors = {name: types[name] for name in reads}
            blocks = [loops_around(fold, reduced, [sizes[axis] for axis in outer_red])]
        else:
            # The team folds the runs into a total from the neutral element, and the output element takes the total in
            partial, wcr = {
                dtypes.ReductionType.Sub: (dtypes.ReductionType.Sum, "lambda x, y: x + y"),
                dtypes.ReductionType.Div: (dtypes.ReductionType.Product, "lambda x, y: x * y"),
            }.get(redtype, (redtype, node.wcr))
            neutral = dtypes.reduction_identity(output_data.dtype, partial)
            if numpy.issubdtype(output_data.dtype.type, numpy.floating):  # a run may hold nothing but infinities
                infinities = {dtypes.ReductionType.Min: numpy.inf, dtypes.ReductionType.Max: -numpy.inf}
                neutral = infinities.get(redtype, neutral)
            body.add_scalar("total", output_data.dtype, transient=True)
            total = {_OUT: dace.Memlet("total[0]")}
            start = tasklet_state(body, "start", f"{_OUT} = {neutral}", {}, total)
            taken = {_OUT: dace.Memlet(out, wcr=node.wcr)}
            take = tasklet_state(body, "take_total", f"{_OUT} = {_IN}", {_IN: dace.Memlet("total[0]")}, taken)
            fold = SDFGState("fold", sdfg=body)
            tasklet, entry, _ = fold.add_mapped_tasklet(
                "reduce",
                {p: (0, sizes[axis] - 1, 1) for p, axis in zip(reduced, outer_red)},
                {_IN: run},
                f"{_OUT} = ::dace::reduce::seq::{fname}({_IN}, (long)({count}), (long)({stride}), ({ctype})({sym2cpp(neutral)}));",
                {_OUT: dace.Memlet("total[0]", wcr=wcr)},
                schedule=dtypes.ScheduleType.CPU_Multicore,
                language=dtypes.Language.CPP,
                external_edges=True,
            )
            entry.map.schedule = entry.map.schedule.replace(collapse=len(outer_red))
            tasklet.in_connectors[_IN] = types[_IN]
            blocks = [start, fold, take]
        seed = tasklet_state(body, "seed", f"{_OUT} = {node.identity}", {}, {_OUT: dace.Memlet(out)})
        chain(body, blocks if from_identity or node.identity is None else [seed, *blocks])
        inedge.dst_conn, outedge.src_conn = "_in", "_out"
        if not outer_loops:
            return body
        schedule = dtypes.ScheduleType.Sequential if reentered else dtypes.ScheduleType.CPU_Multicore
        ranges = {p: (0, size - 1, 1) for p, size in zip(outputs, out_sizes)}
        return ExpandReduceOpenMP.over_outputs(body, ranges, schedule, node.identity is None)


@dace.library.expansion
class ExpandReduceCUDADevice(pm.ExpandTransformation):
    """Device-wide CUB reduce (whole array).

    Temp storage from per-stream CUB scratch pool tagged ``ReduceTag`` (see
    ``cub_scratch.cuh``, :class:`~dace.libraries.standard.environments.cub.ReduceScratch`):
    default-stream entry pre-allocated 128 MB at SDFG init, other streams lazily; reused
    per stream, grown in place on demand, freed at SDFG exit. ``__dace_current_stream``
    threads both scratch lookup and CUB call → no cross-stream race on the pool.
    """

    @classmethod
    def _resolve_environments(cls):
        # Lazy import: ReduceScratch lives in dace.libraries.standard.environments.cub, whose
        # __init__ pulls in standard.environments.cuda → avoid standard↔sort import race.
        if cls.environments is None or len(cls.environments) < 2:
            cls.environments = [CUDA, ReduceScratch]
        return cls.environments

    environments = [CUDA]

    _SPECIAL_RTYPES = {
        dtypes.ReductionType.Min_Location: "ArgMin",
        dtypes.ReductionType.Max_Location: "ArgMax",
    }

    @classmethod
    def unsupported(cls, node, state, sdfg):
        input_edge = node.input_edge(state)
        input_dims = len(input_edge.data.subset)
        if degenerate_reduction(node, state):
            return "a degenerate reduction (no axis of extent above one) is a copy"
        # CUB writes the output, so a Reduce accumulating onto it (no identity) has no device form
        if node.identity is None:
            return "a device reduce needs an identity to start from"
        if node.axes is not None and len(node.axes) != input_dims:
            if sorted(node.axes) != list(range(input_dims - len(node.axes), input_dims)):
                return "CUB reduces all axes or the last ones, not multiple other axes"
        # A host input cannot feed a device reduce: CUB DeviceReduce reads a device/pinned pointer
        if sdfg.arrays[input_edge.data.data].storage not in GPU_REDUCE_DEVICE_WRITABLE_STORAGE:
            return "the input of a GPU reduction must either reside in global GPU memory or pinned CPU memory"
        # CUB takes a bare pointer and walks memory element by element, segment after segment
        output_edge = node.output_edge(state)
        walked = [input_edge]
        if sdfg.arrays[output_edge.data.data].storage in GPU_REDUCE_DEVICE_WRITABLE_STORAGE:
            walked.append(output_edge)
        for edge in walked:
            if not edge.data.subset.is_contiguous_subset(sdfg.arrays[edge.data.data]):
                return f"CUB cannot step over the gaps of the slice of {edge.data.data}"
        operand = sdfg.arrays[input_edge.data.data]
        partial = node.axes is not None and len(node.axes) != input_dims
        if partial and not ExpandReducePure.row_major(operand.shape, operand.strides):
            return f"CUB reduces the last axes of a row-major array, which {input_edge.data.data} is not"
        return None

    @staticmethod
    def expansion(node: "Reduce", state: SDFGState, sdfg: SDFG):
        from dace.codegen.prettycode import CodeIOStream
        from dace.codegen.targets.cpp import mangle_dace_state_struct_name, unparse_cr_split

        node.validate(sdfg, state)
        ExpandReduceCUDADevice.require_supported(node, state, sdfg)
        input_edge: graph.MultiConnectorEdge = node.input_edge(state)
        output_edge: graph.MultiConnectorEdge = node.output_edge(state)
        insubset = dcpy(input_edge.data.subset)
        isqdim = insubset.squeeze()
        input_dims = len(input_edge.data.subset)
        output_dims = len(output_edge.data.subset)
        input_data = sdfg.arrays[input_edge.data.data]
        output_data = sdfg.arrays[output_edge.data.data]

        # Code sinks. No per-libnode init/exit: the per-stream ReduceTag pool
        # (ReduceScratch) owns scratch lifecycle for all CUB reduce calls.
        cuda_globalcode = CodeIOStream()
        host_globalcode = CodeIOStream()
        host_localcode = CodeIOStream()
        output_memlet = output_edge.data

        # Try to autodetect reduction type
        redtype = detect_reduction_type(node.wcr)

        node_id = state.node_id(node)
        state_id = state.parent_graph.node_id(state)
        idstr = global_code_id(sdfg, state, node)

        # Element type comes from the memlet's data descriptor, never from a connector: a library
        # node connector types the tasklet INTERFACE, which the frame hands a pointer.
        output_type = output_data.dtype.ctype

        # Create a functor or use an existing one for reduction
        if redtype == dtypes.ReductionType.Custom:
            body, [arg1, arg2] = unparse_cr_split(sdfg, node.wcr)
            cuda_globalcode.write(
                f"""
        struct __reduce_{idstr} {{
            template <typename T>
            DACE_HDFI T operator()(const T &{arg1}, const T &{arg2}) const {{
                {body}
            }}
        }};""",
                state.parent_graph,
                state_id,
                node_id,
            )
            reduce_op = ", __reduce_" + idstr + "(), " + sym2cpp(node.identity)
        elif redtype in ExpandReduceCUDADevice._SPECIAL_RTYPES:
            reduce_op = ""
        else:
            credtype = "dace::ReductionType::" + str(redtype)[str(redtype).find(".") + 1 :]
            reduce_op = (f", dace::_wcr_fixed<{credtype}, {output_type}>()") + ", " + sym2cpp(node.identity)

        # Obtain some SDFG-related information
        input_memlet = input_edge.data
        reduce_shape = input_memlet.subset.bounding_box_size()
        num_items = " * ".join(symstr(s) for s in reduce_shape)
        overapprox_memlet = dcpy(input_memlet)
        if any(
            str(s) not in sdfg.free_symbols.union(sdfg.constants.keys()) for s in overapprox_memlet.subset.free_symbols
        ):
            propagation.propagate_states(sdfg)
            facts = state.facts_at(node)
            for p, r in state.ranges.items():
                overapprox_memlet = propagation.propagate_subset([overapprox_memlet], input_data, [p], r, facts)
        overapprox_shape = overapprox_memlet.subset.bounding_box_size()
        overapprox_items = " * ".join(symstr(s) for s in overapprox_shape)

        input_dims = input_memlet.subset.dims()
        output_dims = output_memlet.subset.data_dims()

        reduce_all_axes = node.axes is None or len(node.axes) == input_dims
        if reduce_all_axes:
            reduce_last_axes = False
        else:
            reduce_last_axes = sorted(node.axes) == list(range(input_dims - len(node.axes), input_dims))

        # Storage-aware OUTPUT: CUB writes a raw device pointer. A device-writable output
        # (GPU_Global / CPU_Pinned) is written directly (the tasklet is returned as-is). A host output
        # is NOT a reason to refuse -- instead CUB writes a GPU_Global len-1
        # scratch and a trailing device->host copy moves the result to the real output (built below).
        output_on_device = output_data.storage in GPU_REDUCE_DEVICE_WRITABLE_STORAGE

        # Determine reduction type
        kname = (
            ExpandReduceCUDADevice._SPECIAL_RTYPES[redtype]
            if redtype in ExpandReduceCUDADevice._SPECIAL_RTYPES
            else "Reduce"
        )

        # Pull in per-stream CUB scratch pool env (ReduceScratch, cub_scratch.cuh).
        ExpandReduceCUDADevice._resolve_environments()

        if reduce_all_axes:
            reduce_type = "DeviceReduce"
            reduce_range = overapprox_items
            reduce_range_def = "size_t num_items"
            reduce_range_use = "num_items"
            reduce_range_call = num_items
        elif reduce_last_axes:
            num_reduce_axes = len(node.axes)
            not_reduce_axes = reduce_shape[:-num_reduce_axes]
            reduce_axes = reduce_shape[-num_reduce_axes:]
            overapprox_not_reduce_axes = overapprox_shape[:-num_reduce_axes]
            overapprox_reduce_axes = overapprox_shape[-num_reduce_axes:]

            num_segments = " * ".join([symstr(s) for s in not_reduce_axes])
            segment_size = " * ".join([symstr(s) for s in reduce_axes])
            overapprox_num_segments = " * ".join([symstr(s) for s in overapprox_not_reduce_axes])
            overapprox_segment_size = " * ".join([symstr(s) for s in overapprox_reduce_axes])

            reduce_type = "DeviceSegmentedReduce"
            iterator = f"dace::stridedIterator({overapprox_segment_size})"
            reduce_range = f"{overapprox_num_segments}, {iterator}, {iterator} + 1"
            reduce_range_def = "size_t num_segments, size_t segment_size"
            iterator_use = "dace::stridedIterator(segment_size)"
            reduce_range_use = f"num_segments, {iterator_use}, {iterator_use} + 1"
            reduce_range_call = f"{num_segments}, {segment_size}"

        # Reduce fn: query temp-storage size, fetch from per-stream ReduceTag pool
        # (lazy alloc new streams, grow in place on demand), then run CUB. Every step reports its
        # status rather than dropping it: CUB reads a null workspace as "only report the size", so a
        # failed query leaves the size unset and a failed allocation hands back a null pointer -- and
        # either turns the reduction below into a silent no-op that leaves the output untouched.
        # ``__state`` is threaded in (the caller already has it) so the query can go through the
        # standard ``DACE_GPU_CHECK`` -- which only records, never returns -- so the early ``return``
        # right after it is what actually stops a failed query from reaching CUB with a null workspace.
        state_t = mangle_dace_state_struct_name(sdfg)
        cuda_globalcode.write(
            f"""
DACE_EXPORTED gpuError_t __dace_reduce_{idstr}({input_data.dtype.ctype} *input, {output_data.dtype.ctype} *output, {reduce_range_def}, gpuStream_t stream, {state_t} *__state);
gpuError_t __dace_reduce_{idstr}({input_data.dtype.ctype} *input, {output_data.dtype.ctype} *output, {reduce_range_def}, gpuStream_t stream, {state_t} *__state)
{{
    size_t _cub_needed = 0;
    gpuError_t _cub_status;
    DACE_GPU_CHECK(_cub_status = gpucub::{reduce_type}::{kname}(nullptr, _cub_needed,
                                input, output, {reduce_range_use}{reduce_op}, stream));
    if (_cub_status != gpuSuccess) return _cub_status;
    void* _cub_scratch = ::dace::cub::get_scratch<::dace::cub::ReduceTag>(_cub_needed, stream, &_cub_status);
    if (_cub_scratch == nullptr) return _cub_status != gpuSuccess ? _cub_status : gpuErrorMemoryAllocation;
    return gpucub::{reduce_type}::{kname}(_cub_scratch, _cub_needed,
                                input, output, {reduce_range_use}{reduce_op}, stream);
}}
        """
        )

        # Write reduction function definition in caller file
        host_globalcode.write(
            f"""
DACE_EXPORTED gpuError_t __dace_reduce_{idstr}({input_data.dtype.ctype} *input, {output_data.dtype.ctype} *output, {reduce_range_def}, gpuStream_t stream, {state_t} *__state);
        """,
            state.parent_graph,
            state_id,
            node,
        )

        # Storage-aware tasklet connector names. A device-writable output returns the tasklet
        # directly, so its connectors must be the outer ``_in`` / ``_out`` the node exposes. A host
        # output wraps the tasklet in a nested SDFG whose boundary arrays are named ``_in`` / ``_out``;
        # the tasklet's connectors must therefore NOT collide with those array names, so use
        # ``_cub_in`` / ``_cub_out`` and wire the output to the GPU scratch.
        if output_on_device:
            tin, tout = "_in", "_out"
        else:
            tin, tout = "_cub_in", "_cub_out"

        # Call reduction function where necessary
        host_localcode.write(
            f"DACE_GPU_CHECK(__dace_reduce_{idstr}({tin}, {tout}, {reduce_range_call}, __dace_current_stream, __state));"
        )

        # Make tasklet
        tnode = dace.nodes.Tasklet(
            "reduce",
            {tin: dace.pointer(input_data.dtype)},
            {tout: dace.pointer(output_data.dtype)},
            host_localcode.getvalue(),
            language=dace.Language.CPP,
        )

        # Add the rest of the code (scratch init/exit lives in the env).
        sdfg.append_global_code(host_globalcode.getvalue())
        sdfg.append_global_code(cuda_globalcode.getvalue(), "cuda")

        # Rename outer connectors and add to node

        # Device-writable output: CUB writes the output pointer directly.
        if output_on_device:
            return tnode

        # Host output: wrap the CUB tasklet in a nested SDFG that reduces into a GPU_Global scratch
        # and copies it to the real (host) ``_out`` -- a device->host copy at the storage boundary.
        # The tasklet's ``_cub_out`` connector is wired to the scratch, never to host memory.
        outsubset = dcpy(output_edge.data.subset)
        osqdim = outsubset.squeeze()
        if len(osqdim) == 0:  # scalar output
            osqdim = [0]

        nsdfg = SDFG("reduce_cub")
        nsdfg.add_array(
            "_in",
            insubset.size(),
            input_data.dtype,
            strides=[input_data.strides[orig] * insubset[j][2] for j, orig in enumerate(isqdim)],
            storage=input_data.storage,
        )
        nsdfg.add_transient("_out_gpu", outsubset.size(), output_data.dtype, storage=dtypes.StorageType.GPU_Global)
        nsdfg.add_array(
            "_out",
            outsubset.size(),
            output_data.dtype,
            strides=[output_data.strides[d] * output_edge.data.subset[d][2] for d in osqdim],
            storage=output_data.storage,
        )

        nstate = nsdfg.add_state()
        rin = nstate.add_read("_in")
        nstate.add_node(tnode)
        nstate.add_edge(rin, None, tnode, tin, dace.Memlet.from_array("_in", nsdfg.arrays["_in"]))
        scratch_write = nstate.add_write("_out_gpu")
        nstate.add_edge(tnode, tout, scratch_write, None, dace.Memlet.from_array("_out_gpu", nsdfg.arrays["_out_gpu"]))

        copy_state = nsdfg.add_state_after(nstate)
        copy_state.add_nedge(
            copy_state.add_read("_out_gpu"),
            copy_state.add_write("_out"),
            dace.Memlet.from_array("_out", nsdfg.arrays["_out"]),
        )
        return nsdfg


@dace.library.expansion
class ExpandReduceCUDABlock(pm.ExpandTransformation):
    """
    GPU implementation of the reduce node across a thread-block (uses CUB).
    """

    runs_inside_kernel = True
    environments = [CUDA]

    _SPECIAL_RTYPES = {
        dtypes.ReductionType.Min_Location: "ArgMin",
        dtypes.ReductionType.Max_Location: "ArgMax",
    }

    @staticmethod
    def expansion(node: "Reduce", state: SDFGState, sdfg: SDFG):
        from dace.codegen.prettycode import CodeIOStream
        from dace.codegen.targets.cpp import cpp_array_expr, unparse_cr_split

        node.validate(sdfg, state)
        input_edge: graph.MultiConnectorEdge = node.input_edge(state)
        output_edge: graph.MultiConnectorEdge = node.output_edge(state)
        input_dims = len(input_edge.data.subset)
        input_data = sdfg.arrays[input_edge.data.data]
        output_data = sdfg.arrays[output_edge.data.data]

        # Setup all locations in which code will be written
        cuda_globalcode = CodeIOStream()
        localcode = CodeIOStream()

        # Try to autodetect reduction type
        redtype = detect_reduction_type(node.wcr)

        node_id = state.node_id(node)
        state_id = state.parent_graph.node_id(state)
        idstr = global_code_id(sdfg, state, node)

        # Obtain some SDFG-related information
        input_memlet = input_edge.data
        output_memlet = output_edge.data

        # Element type comes from the memlet's data descriptor, never from a connector: a library
        # node connector types the tasklet INTERFACE, which the frame hands a pointer. It is the
        # OUTPUT descriptor's -- a reduction accumulates at the type it was asked to produce.
        output_type = output_data.dtype.ctype

        if node.identity is None:
            raise ValueError("For device reduce nodes, initial value must be specified")

        # Create a functor or use an existing one for reduction
        if redtype == dtypes.ReductionType.Custom:
            body, [arg1, arg2] = unparse_cr_split(sdfg, node.wcr)
            cuda_globalcode.write(
                f"""
        struct __reduce_{idstr} {{
            template <typename T>
            DACE_HDFI T operator()(const T &{arg1}, const T &{arg2}) const {{
                {body}
            }}
        }};""",
                state.parent_graph,
                state_id,
                node_id,
            )

        # Try to obtain the number of threads in the block, or use the default
        # configuration
        block_threads = devicelevel_block_size(sdfg, state, node)
        if block_threads is not None:
            block_threads = functools.reduce(lambda a, b: a * b, block_threads, 1)

        # Checks
        if block_threads is None:
            raise ValueError("Block-wide GPU reduction must occur within a GPU kernel")
        if issymbolic(block_threads, sdfg.constants):
            raise ValueError(f"Block size has to be constant for block-wide reduction (got {str(block_threads)})")
        if node.axes is not None and len(node.axes) < input_dims:
            raise ValueError("Only full reduction is supported for block-wide reduce, please use the pure expansion")
        if input_data.storage != dtypes.StorageType.Register or output_data.storage != dtypes.StorageType.Register:
            raise ValueError("Block-wise reduction only supports GPU register inputs and outputs")
        if redtype in ExpandReduceCUDABlock._SPECIAL_RTYPES:
            raise ValueError(f"{redtype} block reduction not supported")

        credtype = "dace::ReductionType::" + str(redtype)[str(redtype).find(".") + 1 :]
        if redtype == dtypes.ReductionType.Custom:
            redop = f"__reduce_{idstr}()"
        else:
            redop = f"dace::_wcr_fixed<{credtype}, {output_type}>()"

        # Allocate shared memory for block reduce
        localcode.write(
            f"""
        typedef gpucub::BlockReduce<{output_type}, {block_threads}> BlockReduce_{idstr};
        __shared__ typename BlockReduce_{idstr}::TempStorage temp_storage_{idstr};
            """
        )

        input = input_memlet.data + " + " + cpp_array_expr(sdfg, input_memlet, with_brackets=False)
        output = cpp_array_expr(sdfg, output_memlet)
        total = f"BlockReduce_{idstr}(temp_storage_{idstr}).Reduce({input_memlet.data}, {redop})"
        if node.identity != dtypes.reduction_identity(output_data.dtype, redtype):
            # CUB folds the threads' values only: an initial value of its own goes on top of the total
            total = f"{redop}(static_cast<{output_type}>({sym2cpp(node.identity)}), {total})"
        localcode.write(
            f"""
            {output} = {total};
            """
        )

        # Make tasklet
        tnode = dace.nodes.Tasklet(
            "reduce",
            {"_in": dace.pointer(input_data.dtype)},
            {"_out": dace.pointer(output_data.dtype)},
            localcode.getvalue(),
            language=dace.Language.CPP,
        )

        # Add the rest of the code
        sdfg.append_global_code(cuda_globalcode.getvalue(), "cuda")

        # Rename outer connectors and add to node

        return tnode


def nan_propagating_type(wcr: str) -> dtypes.ReductionType | None:
    """``Max`` / ``Min`` when ``wcr`` is ``LiftReductions``' NaN-propagating fold of that reduction, else ``None``."""
    # Avoid import loop
    from dace.transformation.passes.canonicalize.idiom_recognition.arg_max_lift import NAN_PROPAGATING_WCR

    spelled = ast.unparse(ast.parse(wcr))
    return next((rt for rt, fold in NAN_PROPAGATING_WCR.items() if ast.unparse(ast.parse(fold)) == spelled), None)


def block_reduction_type(wcr: str) -> dtypes.ReductionType:
    """The reduction type the block lowering folds ``wcr`` as: a NaN-propagating fold is its ``Max`` / ``Min``."""
    return nan_propagating_type(wcr) or detect_reduction_type(wcr)


def block_strided_refusal(node: "Reduce", state: SDFGState, sdfg: SDFG) -> str | None:
    """Why :class:`ExpandReduceCUDABlockStrided` cannot lower ``node``, or ``None`` if it can.

    The reduced region must be ONE run for a strided walk to cover it exactly (``squeeze`` drops the
    axes the subset pins to a point, and one axis must remain), the output one element, and the op a
    built-in (or a NaN-propagating max / min) with an identity to pad the final partial chunk with.
    """
    redtype = block_reduction_type(node.wcr)
    if redtype == dtypes.ReductionType.Custom:
        return "a Custom WCR is not supported."
    if redtype in ExpandReduceCUDABlock._SPECIAL_RTYPES:
        return f"{redtype} is not supported."
    if node.output_edge(state).data.subset.num_elements() != 1:
        return "only a full reduction to a scalar."
    kept = dcpy(node.input_edge(state).data.subset).squeeze()
    if len(kept) != 1:
        return f"the reduced region is not a single 1-D run (kept axes: {kept})."
    dtype = sdfg.arrays[node.output_edge(state).data.data].dtype.base_type
    if dtypes.reduction_identity(dtype, redtype) is None:
        return f"{redtype} has no neutral value to pad the final partial chunk with."
    return None


@dace.library.expansion
class ExpandReduceCUDABlockStrided(pm.ExpandTransformation):
    """Reduce ``M`` elements with the ``B`` threads of ONE block: block-strided loop into CUB.

    :class:`ExpandReduceCUDABlock` is the one-element-per-thread form -- register in, register out,
    ``M == B``. That is not the shape a kernel presents. Measured over the ML/scientific-computing
    tracks, an in-kernel ``Reduce`` runs along a feature axis of 10^2 to 10^4 elements
    (``cross_entropy_loss``: 46,341 classes) with a 256-wide block, and until now fell back to
    ``pure`` -- ONE thread walking all of them.

    The reduced region is a one-dimensional run with a stride, which is the general case rather than
    a special one: contiguous is simply ``stride == 1``. Both forms occur (``[i, 0:num_classes]`` at
    stride 1, ``[i, 0:out_channels, j, k]`` at stride ``(h-k+1)*(w-k+1)``).

    Refuses -- and so falls back to ``pure``, slower but never wrong -- when the reduced region is
    not a single run, when the reduction is ``Custom`` (but a NaN-propagating max / min) or a ``*_Location``
    argmin/argmax, or when the op has no identity to pad the final partial chunk with.
    """

    runs_inside_kernel = True

    environments = [CUDA]

    @staticmethod
    def expansion(node: "Reduce", state: SDFGState, sdfg: SDFG):
        from dace.libraries.standard.block_reduce import (
            FOLDS,
            NAN_PROPAGATING_FOLDS,
            add_block_lane_map,
            block_redop,
            block_reduce_code,
            kernel_lanes,
        )

        node.validate(sdfg, state)
        reason = block_strided_refusal(node, state, sdfg)
        if reason is not None:
            raise NotImplementedError(f"Reduce(CUDA (block strided)): {reason}")
        in_edge = node.input_edge(state)
        out_edge = node.output_edge(state)
        in_desc = sdfg.arrays[in_edge.data.data]
        out_desc = sdfg.arrays[out_edge.data.data]
        redtype = block_reduction_type(node.wcr)
        insubset = dcpy(in_edge.data.subset)
        kept = insubset.squeeze()
        count = insubset.num_elements()
        # ``kept`` indexes the unsqueezed subset: ``[i, 0:N]`` keeps axis 1, which the squeezed one lacks
        stride = in_desc.strides[kept[0]] * in_edge.data.subset[kept[0]][2]
        dtype = out_desc.dtype.base_type
        ctype = dtype.ctype
        identity = dtypes.reduction_identity(dtype, redtype)
        # Without an identity the fold starts from the output (``folds_onto_output``), which lane 0 alone reads
        initial = "__brout[0]" if node.folds_onto_output() else f"static_cast<{ctype}>({sym2cpp(node.identity)})"
        lanes = kernel_lanes(node, state)
        nan_propagating = nan_propagating_type(node.wcr) is not None
        redop = block_redop(redtype, ctype, NAN_PROPAGATING_FOLDS if nan_propagating else FOLDS)

        idstr = global_code_id(sdfg, state, node)
        code = block_reduce_code(
            idstr=idstr,
            ctype=ctype,
            lanes=lanes,
            count_expr=symstr(count),
            element_expr=f"__brin[__bri * ({symstr(stride)})]",
            redop=redop,
            identity=f"static_cast<{ctype}>({sym2cpp(identity)})",
            out_expr="__brout[0]",
            initial=initial,
        )

        nsdfg = dace.SDFG(node.label + "_block")
        nsdfg.add_array("_in", [count], in_desc.dtype, strides=[stride], storage=in_desc.storage)
        nsdfg.add_array("_out", [1], out_desc.dtype, storage=out_desc.storage)
        nstate = nsdfg.add_state(node.label + "_block_state")
        tasklet = nstate.add_tasklet(
            node.label + "_block_reduce",
            inputs={"__brin": dace.pointer(in_desc.dtype.base_type)},
            outputs={"__brout": dace.pointer(out_desc.dtype.base_type)},
            code=code,
            language=dace.Language.CPP,
        )
        entry, exit_node = add_block_lane_map(nstate, node.label + "_block_lanes", lanes)
        # EVERY lane sees the WHOLE run: the map supplies threads, it does not partition the data.
        nstate.add_memlet_path(
            nstate.add_read("_in"),
            entry,
            tasklet,
            dst_conn="__brin",
            memlet=dace.Memlet.simple("_in", f"0:{symstr(count)}"),
        )
        nstate.add_memlet_path(
            tasklet, exit_node, nstate.add_write("_out"), src_conn="__brout", memlet=dace.Memlet.simple("_out", "0")
        )
        return nsdfg


@dace.library.expansion
class ExpandReduceCUDABlockAtomic(pm.ExpandTransformation):
    """Thread-block reduce committing ONE atomic per block to a global output.

    ``gpucub::BlockReduce`` folds the block to a single value (thread 0); thread 0 does one
    ``reduce_atomic`` into the length-1 global output. Grid-of-blocks shape for the GPU
    tile path: many blocks → one output, one atomic each (vs device-wide CUB scratch).
    Unlike :class:`ExpandReduceCUDABlock` (register output, one block per output), output
    is GPU-global length-1 so every block's atomic hits the same element. ``__shared__``
    temp storage + atomic emitted inside the tasklet → stateless ``tile -> global`` node.
    """

    runs_inside_kernel = True
    environments = [CUDA]

    @staticmethod
    def expansion(node: "Reduce", state: SDFGState, sdfg: SDFG):
        from dace.codegen.targets.cpp import cpp_array_expr, unparse_cr_split

        node.validate(sdfg, state)
        input_edge: graph.MultiConnectorEdge = node.input_edge(state)
        output_edge: graph.MultiConnectorEdge = node.output_edge(state)
        input_dims = len(input_edge.data.subset)
        input_data = sdfg.arrays[input_edge.data.data]
        output_data = sdfg.arrays[output_edge.data.data]

        cuda_globalcode = CodeIOStream()
        localcode = CodeIOStream()

        redtype = detect_reduction_type(node.wcr)
        node_id = state.node_id(node)
        state_id = state.parent_graph.node_id(state)
        idstr = global_code_id(sdfg, state, node)

        output_memlet = output_edge.data
        # Element type comes from the memlet's data descriptor, never from a connector: a library
        # node connector types the tasklet INTERFACE, which the frame hands a pointer. It is the
        # OUTPUT descriptor's -- both the CUB fold and the atomic it feeds work at that type.
        output_type = output_data.dtype.ctype

        if node.identity is None:
            raise ValueError("For block-atomic reduce nodes, the initial value (identity) must be specified")

        # Build the reduce functor (block fold) and pick the matching atomic.
        if redtype == dtypes.ReductionType.Custom:
            body, [arg1, arg2] = unparse_cr_split(sdfg, node.wcr)
            cuda_globalcode.write(
                f"""
        struct __reduce_{idstr} {{
            template <typename T>
            DACE_HDFI T operator()(const T &{arg1}, const T &{arg2}) const {{
                {body}
            }}
        }};""",
                state.parent_graph,
                state_id,
                node_id,
            )
            redop = "__reduce_%s()" % idstr
            atomic = "dace::wcr_custom<%s>::template reduce_atomic(__reduce_%s(), %%s, %%s)" % (output_type, idstr)
        else:
            credtype = "dace::ReductionType::" + str(redtype)[str(redtype).find(".") + 1 :]
            redop = "dace::_wcr_fixed<%s, %s>()" % (credtype, output_type)
            atomic = "dace::_wcr_fixed<%s, %s>::reduce_atomic(%%s, %%s)" % (credtype, output_type)

        # BlockReduce thread count = flattened GPU-device-map block dims (via
        # devicelevel_block_size), emitted as symbolic template arg → specializes to a
        # constant at codegen but stays symbolic-tolerant (unlike constant-only block expansion).
        block_dims = devicelevel_block_size(sdfg, state, node)
        if block_dims is None:
            raise ValueError("Block-atomic GPU reduction must occur within a GPU kernel")
        num_threads = symstr(functools.reduce(lambda a, b: a * b, block_dims, 1))
        if node.axes is not None and len(node.axes) < input_dims:
            raise ValueError("Only full reduction is supported for block-atomic reduce; use the pure expansion")
        if input_data.storage != dtypes.StorageType.Register:
            raise ValueError("Block-atomic reduction requires a GPU register input (the per-thread partial)")

        # ``_out`` addresses the global length-1 output element; take its address for the atomic.
        out_ref = cpp_array_expr(sdfg, output_memlet)
        localcode.write(
            """
        typedef gpucub::BlockReduce<{type}, {numthreads}> BlockReduce_{id};
        __shared__ typename BlockReduce_{id}::TempStorage temp_storage_{id};
        {type} __block_result_{id} = BlockReduce_{id}(temp_storage_{id}).Reduce({input}, {redop});
        if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {{
            {atomic};
        }}
            """.format(
                id=idstr,
                type=output_type,
                numthreads=num_threads,
                # One value per thread: the Register partial is length 1 by the guard above, and
                # no BlockReduce::Reduce overload takes it as the ``const T[1]`` the frame emits.
                input="*(%s)" % input_edge.data.data,
                redop=redop,
                atomic=atomic % ("&(%s)" % out_ref, "__block_result_%s" % idstr),
            )
        )

        tnode = dace.nodes.Tasklet(
            "reduce",
            {"_in": dace.pointer(input_data.dtype)},
            {"_out": dace.pointer(output_data.dtype)},
            localcode.getvalue(),
            language=dace.Language.CPP,
        )
        sdfg.append_global_code(cuda_globalcode.getvalue(), "cuda")
        return tnode


@dace.library.expansion
class ExpandReduceCUDABlockAll(pm.ExpandTransformation):
    """One thread block reduces a slice, and every lane in the block ends up holding the result.

    Lowered through :class:`ExpandReduceCUDABlockStrided`, which is the only reduce lowering here
    whose CUB width is a constant AND is the width of the thread-block map it builds. The wrapper
    this expansion used to build put one thread per reduced element, so the kernel was launched with
    the reduced extent as its block width while the collective was instantiated at
    ``compiler.cuda.default_block_size`` -- and a CUB block collective is only defined when the
    block really holds that many threads.
    """

    runs_inside_kernel = True

    environments = [CUDA]

    @staticmethod
    def expansion(node: "Reduce", state: SDFGState, sdfg: SDFG):
        return ExpandReduceCUDABlockStrided.delegate(node, state, sdfg)


def storage_behind_views(state: SDFGState, node, declared: dtypes.StorageType) -> dtypes.StorageType:
    """Where a reduce operand's bytes live, asked of the container rather than of an alias.

    A view owns no storage, so what its descriptor declares is whatever it was built with and is
    right only where some other pass has since matched it to the container it aliases. Reading it
    directly makes this expansion decide on that second-hand answer: a view of a ``GPU_Global``
    array still declaring ``Default`` sends a reduction that belongs on the device down the Pure
    fallback, and the nested operands are then built for the wrong side.
    """
    if not isinstance(node, nd.AccessNode):
        return declared
    viewed = get_last_view_node(state, node)
    if viewed is None:
        return declared
    return state.sdfg.arrays[viewed.data].storage


def folds_lanes(redtype: dtypes.ReductionType, dtype: dtypes.typeclass) -> bool:
    """Whether the runtime folds two device vectors of ``dtype`` lane by lane: ``cuda/vectype.cuh`` defines ``+`` and
    ``*`` for every vector type, and ``max`` and ``min`` for floating point only."""
    if redtype in (dtypes.ReductionType.Sum, dtypes.ReductionType.Product):
        return True
    return redtype in (dtypes.ReductionType.Max, dtypes.ReductionType.Min) and dtype in (dtypes.float32, dtypes.float64)


@dace.library.expansion
class ExpandReduceGPUAuto(pm.ExpandTransformation):
    """
    GPU implementation of the reduce node. This expansion aims to map the reduction inputs to an optimal GPU schedule.
    """

    environments = []

    @staticmethod
    def plan(node: "Reduce", state: SDFGState, sdfg: SDFG):
        """Why ``node`` has no device schedule (or None), the axes it reduces, the region the planner sees and the
        planned schedule. A custom reduction takes the CUB expansion, so it is planned no schedule."""
        from dace.codegen import common

        inedge: graph.MultiConnectorEdge = node.input_edge(state)
        outedge: graph.MultiConnectorEdge = node.output_edge(state)
        isqdim = dcpy(inedge.data.subset).squeeze()
        raw_input_data = sdfg.arrays[inedge.data.data]
        raw_output_data = sdfg.arrays[outedge.data.data]

        # Through the alias rather than off it -- see ``storage_behind_views``.
        in_storage = storage_behind_views(state, inedge.src, raw_input_data.storage)
        if in_storage != dtypes.StorageType.GPU_Global:
            return "the input data does not reside on GPU", None, None, None
        if scope.is_devicelevel_gpu_kernel(sdfg, state, node):
            return "the node is already inside a GPU kernel", None, None, None
        if node.identity is None:
            return "node.identity is None", None, None, None

        # A Custom WCR (e.g. an ITE ``a if a > b else b`` -- argmax/argmin-style tiebreak) cannot be
        # expressed through the ``dace::warpReduce<ReductionType, T>`` primitive this expansion uses
        # (that primitive is templated on a FIXED reduction type, with no Custom variant). It is lowered by the CUB
        # ``DeviceReduce`` expansion instead, which lowers a Custom op as a device functor (``struct __reduce_{id}``)
        # -- an efficient device reduction that is storage-aware (host output via a GPU scratch + copy). Identity is
        # guaranteed set here (checked above), which CUB device requires.
        redtype = detect_reduction_type(node.wcr)
        if redtype == dtypes.ReductionType.Custom:
            return ExpandReduceCUDADevice.unsupported(node, state, sdfg), None, None, None

        partial_identity = dtypes.reduction_identity(raw_output_data.dtype.base_type, redtype)
        if partial_identity is None:
            return (
                f"the GPUAuto expansion needs a neutral partial value, {redtype} on "
                f"{raw_output_data.dtype.base_type} has none",
                None,
                None,
                None,
            )

        # Standardize and squeeze axes
        axes = node.axes if node.axes is not None else list(range(len(inedge.data.subset)))
        # this removes reduction of size 1 axes from the list
        axes = [axis for axis in axes if axis in isqdim]
        if not axes:
            return "a degenerate reduction is a copy, with no device schedule to plan", None, None, None

        # Describe the actual input region to the planner, whether it is an array or a view. The
        # connector supplies the subset's starting offset; its shape and descriptor-stride × memlet-step
        # products describe every logical element (exactly like :class:`ExpandReducePure`).
        in_subset = inedge.data.subset
        planner_input = dace.data.Array(
            raw_input_data.dtype,
            in_subset.size(),
            storage=raw_input_data.storage,
            strides=[raw_input_data.strides[i] * in_subset[i][2] for i in range(len(in_subset))],
        )

        # call the planner script. The vectorized path accumulates in ``vec_len`` INPUT-typed
        # lanes, which cannot hold a wider accumulator, so a widening reduction is scheduled
        # scalar -- the lanes have no widening form to fall back on.
        facts = SymbolResolver().facts_at(state, node)
        schedule = red_planner.get_reduction_schedule(
            planner_input,
            axes,
            use_vectorization=planner_input.dtype == raw_output_data.dtype
            and folds_lanes(redtype, planner_input.dtype),
            warp_size=common.gpu_warp_size(),
            facts=facts,
        )
        return (schedule.error or None), axes, planner_input, schedule

    @classmethod
    def unsupported(cls, node, state, sdfg):
        return cls.plan(node, state, sdfg)[0]

    @staticmethod
    def expansion(node: "Reduce", state: SDFGState, sdfg: SDFG):
        """
        Expands the Reduce node.

        :param node: the node to expand
        :param state: the state in which the node is in
        :param sdfg: the SDFG in which the node is in
        """
        from dace.codegen import common

        node.validate(sdfg, state)
        reason, axes, planner_input, schedule = ExpandReduceGPUAuto.plan(node, state, sdfg)
        if reason is not None:
            raise NotImplementedError(f"Reduce {node.label}: the GPUAuto expansion cannot plan it: {reason}")
        inedge: graph.MultiConnectorEdge = node.input_edge(state)
        outedge: graph.MultiConnectorEdge = node.output_edge(state)
        raw_input_data = sdfg.arrays[inedge.data.data]
        raw_output_data = sdfg.arrays[outedge.data.data]
        in_type = raw_input_data.dtype
        in_storage = storage_behind_views(state, inedge.src, raw_input_data.storage)
        out_storage = storage_behind_views(state, outedge.dst, raw_output_data.storage)
        redtype = detect_reduction_type(node.wcr)
        if redtype == dtypes.ReductionType.Custom:
            # The delegation carries CUB's environments, the per-stream scratch pool (ReduceScratch) included.
            return ExpandReduceCUDADevice.delegate(node, state, sdfg)
        partial_identity = dtypes.reduction_identity(raw_output_data.dtype.base_type, redtype)
        warp_size = common.gpu_warp_size()

        # Create nested SDFG
        nsdfg = SDFG("reduce")

        # Built rather than cloned. A clone carries the caller's descriptor CLASS, so a reduce reading
        # an ``ArrayView`` -- lenet's second one reads a view of the maxpool input -- gives the nested
        # SDFG a ``_in`` that is a view of nothing: inside, it is a plain buffer reached through a
        # connector and read by several edges, which validation refuses ("Ambiguous or invalid edge
        # to/from a View access node"). Building it also keeps ``offset`` at the rank of the shape,
        # which a cloned-then-reshaped descriptor loses.
        nsdfg.add_array("_in", schedule.in_shape, in_type, strides=schedule.in_strides, storage=in_storage)

        # The reduction body writes ``_out`` from GPU device maps, so ``_out`` must be device-writable.
        # If the real output already lives in device memory, ``_out`` IS that output (written directly).
        # If it lives on the host (Register / CPU_Heap / Default / ...), ``_out`` is built as a
        # GPU_Global scratch here and, once the reduction body is complete, renamed to a transient and
        # copied to the real host output by :func:`route_gpu_reduce_result_to_host_output` -- so the GPU
        # kernels never write host memory (and no slow pure fallback is taken). Asked of ``out_storage``
        # rather than of the descriptor: an output reached through a view declares whatever the view was
        # built with, and deciding on that answer writes device memory through a host copy, or the
        # reverse.
        output_on_device = out_storage in GPU_REDUCE_DEVICE_WRITABLE_STORAGE

        # ``_out``'s declared strides are those of the memory it is written into, the output's own: the planner folds
        # axes that are adjacent in the INPUT, and the output (a window of a larger array) need not be laid out so.
        # Where no strides express the folded shape there, the reduction writes a contiguous scratch.
        physical_out_strides = folded_output_strides(schedule.out_shape, outedge.data.subset, raw_output_data.strides)
        scattered = physical_out_strides is None
        if scattered and not output_on_device:
            raise NotImplementedError(
                f"Reduce {node.label}: the GPUAuto expansion cannot lay its result out in the host output"
            )
        written_on_device = output_on_device and not scattered
        out_strides = physical_out_strides
        if scattered:
            out_strides = [
                functools.reduce(operator.mul, schedule.out_shape[i + 1 :], 1) for i in range(len(schedule.out_shape))
            ]
        nsdfg.add_array(
            "_out",
            schedule.out_shape,
            raw_output_data.dtype,
            strides=out_strides,
            storage=(out_storage if written_on_device else dtypes.StorageType.GPU_Global),
        )

        nstate = nsdfg.add_state()

        # Every map parameter below but ``tid`` starts with ``p``. The strides and extents come from outside of the
        # maps, and may name a parameter of a map around the node
        (tid,) = free_parameters(["tid"], nsdfg.arrays.values())
        taken = {str(symbol) for desc in nsdfg.arrays.values() for symbol in desc.free_symbols}
        p = "_"
        while any(re.fullmatch(p + r"([abgijo]|bb|mwid|chunk)\d*", name) for name in taken):
            p += "_"

        # Interleave input and output axes to match input memlet
        ictr, octr, actr = 0, 0, 0
        input_subset = []
        dims = list(range(len(schedule.in_shape)))
        for i in dims:
            if i in schedule.axes:
                if i == schedule.axes[-1]:
                    input_subset.append(f"{p}i%d" % ictr)
                    ictr += 1
                else:
                    input_subset.append(f"{p}a%d" % actr)
                    actr += 1
            else:
                input_subset.append(f"{p}o%d" % octr)
                octr += 1

        vectorize = schedule.vectorize
        mini_warps = schedule.mini_warps

        # produce the SDFG depending on schedule.contiguous_dim
        if schedule.contiguous_dim:
            # we are reducing the contiguous dimension

            outm = dace.Memlet(
                f"_out[{','.join([f'{p}o%d' % i for i in range(len(schedule.out_shape))])}]", dynamic=True
            )
            outm_wcr = dace.Memlet(
                f"_out[{','.join([f'{p}o%d' % i for i in range(len(schedule.out_shape))])}]", dynamic=True, wcr=node.wcr
            )
            inmm = dace.Memlet(f"_in[{','.join(input_subset)}]")

            if schedule.one_d_reduction:
                outm = dace.Memlet("_out[0]", dynamic=True, wcr=node.wcr)

                # initialize output to zero
                init_state = nsdfg.add_state()
                nsdfg.add_edge(init_state, nstate, dace.InterstateEdge())

                # Add initialization as a map
                init_state.add_mapped_tasklet(
                    "reduce_init",
                    {f"{p}o": "0:1"},
                    {},
                    f"__out = {node.identity}",
                    {"__out": dace.Memlet("_out[0]")},
                    external_edges=True,
                    schedule=dtypes.ScheduleType.GPU_Device,
                )

            if schedule.multi_axes or schedule.split_contiguous:
                # initialize output to zero
                init_state = nsdfg.add_state()
                nsdfg.add_edge(init_state, nstate, dace.InterstateEdge())

                # Add initialization as a map
                init_state.add_mapped_tasklet(
                    "reduce_init",
                    {f"{p}o{i}": subsets.Range([(0, sz - 1, 1)]) for i, sz in enumerate(schedule.out_shape)},
                    {},
                    f"__out = {node.identity}",
                    {"__out": outm},
                    external_edges=True,
                    schedule=dtypes.ScheduleType.GPU_Device,
                )

                # additional grid dims
                add_prefix = f"{p}chunk" if schedule.split_contiguous else f"{p}a"
                add_me, add_mx = nstate.add_map(
                    "grid",
                    {
                        f"{add_prefix}{i}": subsets.Range([(0, sz - 1, 1)])
                        for i, sz in enumerate(schedule.additional_grid)
                    },
                    schedule=dtypes.ScheduleType.GPU_Device,
                )

            # add map, which corresponds to the CUDA grid
            ome, omx = nstate.add_map(
                "grid",
                {f"{p}o{i}": subsets.Range([(0, sz - 1, 1)]) for i, sz in enumerate(schedule.grid)},
                schedule=dtypes.ScheduleType.GPU_Device,
            )

            # warpReduce uses every physical lane. Pad a partial block with neutral-initialized lanes;
            # they skip the input loops, while every real warp now executes the same shuffles.
            reduction_block = list(schedule.block)
            if len(reduction_block) == 1 and reduction_block[0] % warp_size != 0:
                reduction_block[0] += warp_size - reduction_block[0] % warp_size
            bme, bmx = nstate.add_map(
                "thread_block",
                {tid: subsets.Range([(0, sz - 1, 1)]) for sz in reduction_block},
                schedule=dtypes.ScheduleType.GPU_ThreadBlock,
            )

            if vectorize:
                nsdfg.add_scalar("acc_vec", dace.vector(in_type, schedule.vec_len), dtypes.StorageType.Register, True)
                acc_vec_1 = nstate.add_access("acc_vec")
                acc_vec_2 = nstate.add_access("acc_vec")

                if schedule.vec_len == 2:
                    init_vec = nstate.add_tasklet(
                        "init_vec",
                        {},
                        {"__o_out"},
                        f"__o_out.x = {partial_identity}\n__o_out.y = {partial_identity}",
                    )
                elif schedule.vec_len == 4:
                    init_vec = nstate.add_tasklet(
                        "init_vec",
                        {},
                        {"__o_out"},
                        f"__o_out.x = {partial_identity}\n__o_out.y = {partial_identity}\n"
                        f"__o_out.z = {partial_identity}\n__o_out.w = {partial_identity}",
                    )
                else:
                    raise ValueError(f"Vector length of {schedule.vec_len} not supported")

                nstate.add_edge(bme, None, init_vec, None, dace.Memlet())
                nstate.add_edge(init_vec, "__o_out", acc_vec_1, None, dace.Memlet("acc_vec"))

            # The reduction's OWN type, not the element type it reads: a Sum over int8 masks
            # accumulates into the int64 it is declared to produce, and typing the register from
            # ``_in`` wraps every partial at 127 while ``warpReduce`` below already widens.
            nsdfg.add_scalar("acc", raw_output_data.dtype, dtypes.StorageType.Register, True)
            acc_1 = nstate.add_access("acc")
            acc_2 = nstate.add_access("acc")
            acc_3 = nstate.add_access("acc")

            output_is_seeded = schedule.one_d_reduction or schedule.multi_axes or schedule.split_contiguous
            lane_identity = (
                partial_identity if output_is_seeded else f"{node.identity} if {tid} == 0 else {partial_identity}"
            )
            init_scalar = nstate.add_tasklet("init_scalar", {}, {"__o_out"}, f"__o_out = {lane_identity}")
            nstate.add_edge(bme, None, init_scalar, None, dace.Memlet())
            nstate.add_edge(init_scalar, "__o_out", acc_1, None, dace.Memlet("acc[0]"))

            # Add inner map, which corresponds to the range to reduce, containing an identity tasklet
            # with vectorization we simply have different start and stride
            if schedule.one_d_reduction or schedule.split_contiguous:
                chunk_var = f"{p}o0" if schedule.one_d_reduction else f"{p}chunk0"
                chunks = schedule.grid[0] if schedule.one_d_reduction else schedule.additional_grid[0]
                red_len = schedule.in_shape[0] if schedule.one_d_reduction else schedule.sequential[0][1]
                ime, imx = nstate.add_map(
                    "reduce_values",
                    {
                        f"{p}j0": subsets.Range([(f"{chunk_var}*1024", red_len - 1, 1024 * chunks)]),
                        f"{p}i0": subsets.Range(
                            [
                                (
                                    f"{schedule.vec_len if vectorize else 1}*{tid}+{p}j0",
                                    f"Min({p}j0+1023, {red_len - 1})",
                                    schedule.sequential[0][2],
                                )
                            ]
                        ),
                    },
                    schedule=dtypes.ScheduleType.Sequential,
                )
            else:
                ime, imx = nstate.add_map(
                    "reduce_values",
                    {
                        f"{p}i{i}": subsets.Range([(f"{schedule.vec_len if vectorize else 1}*{tid}", s[1] - 1, s[2])])
                        for i, s in enumerate(schedule.sequential)
                    },
                    schedule=dtypes.ScheduleType.Sequential,
                )

            # Add identity tasklet for reduction
            if vectorize:
                id = nstate.add_tasklet(
                    "identity",
                    {
                        "__a_in": dace.vector(in_type, schedule.vec_len),
                        "__b_in": dace.vector(in_type, schedule.vec_len),
                    },
                    {"__o_out"},
                    "__o_out = __b_in",
                )
            else:
                id = nstate.add_tasklet(
                    "identity", {"__a_in": None, "__b_in": None}, {"__o_out": None}, "__o_out = __b_in"
                )

            if vectorize:
                # add a vec_reduce tasklet
                vr = nstate.add_tasklet(
                    "vec_reduce",
                    {"__a_in": in_type, "__b_in": dace.vector(in_type, schedule.vec_len)},
                    {"__o_out": dace.vector(in_type, schedule.vec_len)},
                    "__o_out = __b_in",
                )

            # add warpReduce tasklet
            ctype = raw_output_data.dtype
            if redtype == dtypes.ReductionType.Custom:
                # Unreachable: a Custom WCR is delegated to the CUB DeviceReduce functor path at the
                # top of this expansion (``dace::warpReduce`` has no Custom variant).
                raise NotImplementedError(
                    "Custom WCR must be delegated to ExpandReduceCUDADevice; reached the warpReduce path unexpectedly"
                )
            credtype = "dace::ReductionType::" + str(redtype)[str(redtype).find(".") + 1 :]
            wr = nstate.add_tasklet(
                "warp_reduce",
                {"__a"},
                {"__out"},
                f"__out = dace::warpReduce<{credtype}, {ctype}>::reduce(__a);",
                dtypes.Language.CPP,
            )

            cond_tasklet = nstate.add_tasklet(
                "cond_write", {"_input"}, {"_output"}, "if threadIdx.x == 0: _output = _input"
            )

            # Connect everything
            r = nstate.add_read("_in")
            w = nstate.add_write("_out")

            if schedule.multi_axes or schedule.split_contiguous:
                nstate.add_memlet_path(r, add_me, ome, bme, ime, id, dst_conn="__b_in", memlet=inmm)
            else:
                nstate.add_memlet_path(r, ome, bme, ime, id, dst_conn="__b_in", memlet=inmm)

            if vectorize:
                nstate.add_memlet_path(acc_vec_1, ime, id, dst_conn="__a_in", memlet=dace.Memlet("acc_vec[0]"))
                nstate.add_memlet_path(
                    id, imx, acc_vec_2, src_conn="__o_out", memlet=dace.Memlet("acc_vec[0]", wcr=node.wcr)
                )
                nstate.add_memlet_path(acc_vec_2, vr, dst_conn="__b_in", memlet=dace.Memlet("acc_vec[0]"))
                nstate.add_memlet_path(acc_1, vr, dst_conn="__a_in", memlet=dace.Memlet("acc[0]"))
                nstate.add_memlet_path(vr, acc_2, src_conn="__o_out", memlet=dace.Memlet("acc[0]", wcr=node.wcr))
            else:
                nstate.add_memlet_path(acc_1, ime, id, dst_conn="__a_in", memlet=dace.Memlet("acc[0]"))
                nstate.add_memlet_path(id, imx, acc_2, src_conn="__o_out", memlet=dace.Memlet("acc[0]", wcr=node.wcr))

            nstate.add_memlet_path(acc_2, wr, dst_conn="__a", memlet=dace.Memlet("acc[0]"))
            nstate.add_memlet_path(wr, bmx, acc_3, src_conn="__out", memlet=dace.Memlet("acc[0]"))

            nstate.add_memlet_path(acc_3, cond_tasklet, dst_conn="_input", memlet=dace.Memlet("acc[0]"))
            if schedule.multi_axes or schedule.split_contiguous:
                nstate.add_memlet_path(cond_tasklet, omx, add_mx, w, src_conn="_output", memlet=outm_wcr)
            else:
                nstate.add_memlet_path(cond_tasklet, omx, w, src_conn="_output", memlet=outm)

        else:  # we are reducing a non-contiguous dimension
            nested_sdfg = dace.SDFG("nested_sdfg")
            start_state = nested_sdfg.add_state("start_state")
            real_state = nested_sdfg.add_state("real_state")

            nested_sdfg.add_edge(
                start_state, real_state, dace.InterstateEdge(f"{p}b1 + {warp_size} * {p}g < {schedule.in_shape[-1]}")
            )

            reset_outm = dace.Memlet(f"_out[{','.join([f'{p}o%d' % i for i in range(len(schedule.out_shape))])}]")
            if len(schedule.out_shape) > 1:
                outm = dace.Memlet(
                    f"_out[{','.join([f'{p}o%d' % i for i in range(len(schedule.out_shape) - 1)])},{p}g * {warp_size} + {p}b]",
                    dynamic=True,
                )
                outm_wcr = dace.Memlet(
                    f"_out[{','.join([f'{p}o%d' % i for i in range(len(schedule.out_shape) - 1)])},{p}g * {warp_size} + {p}b]",
                    dynamic=True,
                    wcr=node.wcr,
                )

            else:
                outm = dace.Memlet(f"_out[{p}g * {warp_size} + {p}b]", dynamic=True)
                outm_wcr = dace.Memlet(f"_out[{p}g * {warp_size} + {p}b]", dynamic=True, wcr=node.wcr)

            input_subset = input_subset[:-2]
            input_subset.append(f"0:{schedule.sequential[0]}")
            input_subset.append(f"{p}g * {warp_size} + {p}b1")
            inmm = dace.Memlet(f"_in[{','.join(input_subset)}]", dynamic=True)

            if schedule.multi_axes:
                # Add initialization
                init_state = nsdfg.add_state()
                nsdfg.add_edge(init_state, nstate, dace.InterstateEdge())
                init_state.add_mapped_tasklet(
                    "reduce_init",
                    {f"{p}o{i}": subsets.Range([(0, sz - 1, 1)]) for i, sz in enumerate(schedule.out_shape)},
                    {},
                    f"__out = {node.identity}",
                    {"__out": reset_outm},
                    external_edges=True,
                    schedule=dtypes.ScheduleType.GPU_Device,
                )

                # additional grid dims
                add_me, add_mx = nstate.add_map(
                    "grid",
                    {f"{p}a{i}": subsets.Range([(0, sz - 1, 1)]) for i, sz in enumerate(schedule.additional_grid)},
                    schedule=dtypes.ScheduleType.GPU_Device,
                )

            if len(schedule.grid) == 1:
                ome, omx = nstate.add_map(
                    "grid", {f"{p}g": f"0:{schedule.grid[0]}"}, schedule=dtypes.ScheduleType.GPU_Device
                )

            else:
                grid_dict = {f"{p}o{i}": f"0:{sz}" for i, sz in enumerate(schedule.grid[:-1])}
                grid_dict.update({f"{p}g": f"0:{schedule.grid[-1]}"})
                ome, omx = nstate.add_map("grid", grid_dict, schedule=dtypes.ScheduleType.GPU_Device)

            if mini_warps:
                bme1, bmx1 = nstate.add_map(
                    "block", {f"{p}b": f"0:{schedule.block[1]}"}, schedule=dtypes.ScheduleType.GPU_ThreadBlock
                )

                bme2, bmx2 = nstate.add_map(
                    "block",
                    {
                        f"{p}b0": f"0:{schedule.block[0]}",
                        f"{p}mwid": f"0:{schedule.num_mini_warps}",
                        f"{p}b1": f"0:{schedule.block[1]}",
                    },
                    schedule=dtypes.ScheduleType.GPU_ThreadBlock,
                )

            else:
                bme1, bmx1 = nstate.add_map(
                    "block", {f"{p}b": f"0:{warp_size}"}, schedule=dtypes.ScheduleType.GPU_ThreadBlock
                )

                bme2, bmx2 = nstate.add_map(
                    "block",
                    {f"{p}b{i}": f"0:{sz}" for i, sz in enumerate(schedule.block)},
                    schedule=dtypes.ScheduleType.GPU_ThreadBlock,
                )

            # add shared memory of warp size to outer sdfg
            nsdfg.add_array(
                "s_mem",
                [schedule.shared_mem_size],
                raw_output_data.dtype,
                dtypes.StorageType.GPU_Shared,
                transient=True,
            )
            s_mem1 = nstate.add_access("s_mem")
            nstate.add_edge(ome, None, s_mem1, None, dace.Memlet())

            nested_sdfg.add_scalar("s_mem", raw_output_data.dtype, dtypes.StorageType.GPU_Shared)
            if schedule.multi_axes:
                stride = schedule.changed_in_strides[schedule.changed_axes[0]]
            else:
                stride = schedule.in_strides[schedule.axes[0]]
            for name in sorted(symbolic.symlist([schedule.sequential[0], stride]).keys() & nsdfg.symbols.keys()):
                nested_sdfg.add_symbol(name, nsdfg.symbols[name])
            nested_sdfg.add_array(
                "_in",
                [schedule.sequential[0]],
                nsdfg.arrays["_in"].dtype,
                dtypes.StorageType.GPU_Global,
                strides=[stride],
            )

            # thread local accumulator in nested sdfg
            nested_sdfg.add_scalar("acc", raw_output_data.dtype, dtypes.StorageType.Register, True)
            accread = real_state.add_access("acc")
            accwrite = real_state.add_access("acc")
            final_inner_smem = real_state.add_access("s_mem")

            init_scalar = real_state.add_tasklet("reset_acc", {}, {"__o_out"}, f"__o_out = {partial_identity}")
            real_state.add_edge(init_scalar, "__o_out", accread, None, dace.Memlet("acc"))

            shared_identity = partial_identity if schedule.multi_axes else node.identity
            init_smem = nstate.add_tasklet("reset_smem", {"__a_in"}, {"__o_out"}, f"__o_out = {shared_identity}")
            s_mem2 = nstate.add_access("s_mem")

            nstate.add_memlet_path(s_mem1, bme1, init_smem, dst_conn="__a_in", memlet=dace.Memlet(f"s_mem[{p}b]"))
            nstate.add_memlet_path(init_smem, bmx1, s_mem2, src_conn="__o_out", memlet=dace.Memlet(f"s_mem[{p}b]"))

            s_mem3 = nstate.add_access("s_mem")

            # Add inner map, which corresponds to the range to reduce, containing an identity tasklet
            if mini_warps:
                ime, imx = real_state.add_map(
                    "reduce_values",
                    {
                        f"{p}i": f"{p}b0*{schedule.num_mini_warps}+{p}mwid:{schedule.sequential[0]}:"
                        f"{schedule.block[0] * schedule.num_mini_warps}"
                    },
                    schedule=dtypes.ScheduleType.Sequential,
                )
            else:
                # Strided by the number of threads cooperating on one output (``_b0``'s extent), or
                # a block covers only part of the reduced axis and the rest is never summed.
                ime, imx = real_state.add_map(
                    "reduce_values",
                    {f"{p}i": f"{p}b0:{schedule.sequential[0]}:{schedule.block[0]}"},
                    schedule=dtypes.ScheduleType.Sequential,
                )

            id = real_state.add_tasklet(
                "identity", {"__a_in": None, "__b_in": None}, {"__o_out": None}, "__o_out = __b_in"
            )
            # tasklet for reducing partial results to shared memory
            id_smem = real_state.add_tasklet(
                "identity_smem", {"__a_in": None, "__b_in": None}, {"__o_out": None}, "__o_out = __b_in"
            )

            # Connect everything
            r = nstate.add_read("_in")
            w = nstate.add_write("_out")

            actual_nested_sdfg = nstate.add_nested_sdfg(nested_sdfg, {"s_mem": None, "_in": None}, {"s_mem"})

            inner_in = real_state.add_access("_in")
            inner_smem = real_state.add_access("s_mem")

            if schedule.multi_axes:
                nstate.add_memlet_path(r, add_me, ome, bme2, actual_nested_sdfg, dst_conn="_in", memlet=inmm)
            else:
                nstate.add_memlet_path(r, ome, bme2, actual_nested_sdfg, dst_conn="_in", memlet=inmm)

            nstate.add_memlet_path(
                s_mem2, bme2, actual_nested_sdfg, dst_conn="s_mem", memlet=dace.Memlet(f"s_mem[{p}b1]")
            )

            nstate.add_memlet_path(
                actual_nested_sdfg, bmx2, s_mem3, src_conn="s_mem", memlet=dace.Memlet(f"s_mem[{p}b1]")
            )

            real_state.add_memlet_path(inner_in, ime, id, dst_conn="__b_in", memlet=dace.Memlet(f"_in[{p}i]"))

            if mini_warps:
                cond_tasklet = nstate.add_tasklet(
                    "cond_write",
                    {"_input"},
                    {"_output"},
                    f"if {p}b + {warp_size} * {p}g < {schedule.out_shape[-1]} and {p}bb == 0 and {p}mwid == 0: _output = _input",
                )
            else:
                cond_tasklet = nstate.add_tasklet(
                    "cond_write",
                    {"_input"},
                    {"_output"},
                    f"if {p}b + {warp_size} * {p}g < {schedule.out_shape[-1]} and {p}bb == 0: _output = _input",
                )

            # connect accumulator to identity tasklet
            real_state.add_memlet_path(accread, ime, id, dst_conn="__a_in", memlet=dace.Memlet("acc[0]"))
            # connect output of id tasklet
            real_state.add_memlet_path(
                id, imx, accwrite, src_conn="__o_out", memlet=dace.Memlet("acc[0]", wcr=node.wcr)
            )

            # connect to and from smem reduction tasklet
            real_state.add_memlet_path(inner_smem, id_smem, dst_conn="__a_in", memlet=dace.Memlet("s_mem[0]"))
            real_state.add_memlet_path(accwrite, id_smem, dst_conn="__b_in", memlet=dace.Memlet("acc[0]"))
            real_state.add_memlet_path(
                id_smem, final_inner_smem, src_conn="__o_out", memlet=dace.Memlet("s_mem[0]", wcr=node.wcr)
            )

            # Integrate only once every inner access node is connected
            dealias.integrate_nested_sdfg(nested_sdfg)

            if mini_warps:
                bme3, bmx3 = nstate.add_map(
                    "block",
                    {
                        f"{p}bb": f"0:{schedule.block[0]}",
                        f"{p}mwid": f"0:{schedule.num_mini_warps}",
                        f"{p}b": f"0:{schedule.block[1]}",
                    },
                    schedule=dtypes.ScheduleType.GPU_ThreadBlock,
                )
                nstate.add_memlet_path(
                    s_mem3, bme3, cond_tasklet, dst_conn="_input", memlet=dace.Memlet(f"s_mem[{p}b]")
                )
            else:
                bme3, bmx3 = nstate.add_map(
                    "block",
                    {f"{p}bb": f"0:{512 // warp_size}", f"{p}b": f"0:{warp_size}"},
                    schedule=dtypes.ScheduleType.GPU_ThreadBlock,
                )
                nstate.add_memlet_path(
                    s_mem3, bme3, cond_tasklet, dst_conn="_input", memlet=dace.Memlet(f"s_mem[{p}b]")
                )

            if schedule.multi_axes:
                nstate.add_memlet_path(cond_tasklet, bmx3, omx, add_mx, w, src_conn="_output", memlet=outm_wcr)
            else:
                nstate.add_memlet_path(cond_tasklet, bmx3, omx, w, src_conn="_output", memlet=outm)

        # Host output: the reduction wrote a GPU_Global ``_out`` scratch; route it to the real
        # (host) output via a device->host copy so a device kernel never writes host memory.
        if not output_on_device:
            route_gpu_reduce_result_to_host_output(
                nsdfg, nstate, raw_output_data.dtype, schedule.out_shape, physical_out_strides, out_storage
            )
        elif scattered:
            scatter_reduce_result(
                nsdfg, nstate, raw_output_data.dtype, outedge.data.subset, raw_output_data.strides, out_storage
            )

        # Rename outer connectors and add to node

        from dace.transformation import dataflow

        # ``validate=False``: this SDFG is still DETACHED, so nothing here can see the scope it is
        # about to be placed in. A device-resident operand read by the Sequential maps above then
        # reads as a host access of GPU memory -- which it is not, because the node these maps
        # replace is inside a kernel. The graph is validated in context by the caller.
        nsdfg.apply_transformations_repeated(dataflow.MapCollapse, validate=False)

        return nsdfg


@dace.library.node
class Reduce(dace.sdfg.nodes.LibraryNode):
    """An SDFG node that reduces an N-dimensional array to an
    (N-k)-dimensional array, with a list of axes to reduce and
    a reduction binary function."""

    #: The node's data connectors, spelled the way ``CopyLibraryNode`` and ``Scan`` spell theirs.
    #: Named here rather than at each expansion so a caller wiring a ``Reduce`` and an expansion
    #: consuming one agree by construction.
    INPUT_CONNECTOR_NAME = INPUT_CONNECTOR_NAME
    OUTPUT_CONNECTOR_NAME = OUTPUT_CONNECTOR_NAME

    # Global properties
    implementations = {
        "Auto": ExpandReduceAuto,
        "pure": ExpandReducePure,
        "sequential": single_core_expansion(ExpandReducePure),
        "pure-seq": ExpandReducePureSequentialDim,
        "CPU": ExpandReduceOpenMP,
        "CUDA (device)": ExpandReduceCUDADevice,
        "CUDA (block)": ExpandReduceCUDABlock,
        "CUDA (block strided)": ExpandReduceCUDABlockStrided,
        "CUDA (block atomic)": ExpandReduceCUDABlockAtomic,
        "CUDA (block allreduce)": ExpandReduceCUDABlockAll,
        "GPUAuto": ExpandReduceGPUAuto,
        # 'CUDA (warp)': ExpandReduceCUDAWarp,
        # 'CUDA (warp allreduce)': ExpandReduceCUDAWarpAll
    }

    default_implementation = "Auto"

    # Properties
    axes = ListProperty(element_type=int, allow_none=True, category="Semantics")

    operand_subsets = "squeeze"

    def rebind_operand(self, connector: str, dims: list[int]) -> None:
        # ``axes`` numbers the input's dimensions only
        if connector != INPUT_CONNECTOR_NAME:
            return
        # Every axis of the operand stays a full reduction (``None``), which the vendor expansions match on
        if self.axes is not None:
            self.axes = None if len(self.axes) == len(dims) else [dims[a] for a in self.axes]

    def folds_onto_output(self) -> bool:
        # Without an identity the fold starts from the output: the expansion emits no init.
        return self.wcr is not None and self.identity is None

    wcr = LambdaProperty(default="lambda a, b: a", category="Semantics")
    identity = Property(allow_none=True, to_json=lambda x: str(x), category="Semantics")

    def __init__(
        self,
        name,
        wcr="lambda a, b: a",
        axes=None,
        identity=None,
        schedule=dtypes.ScheduleType.Default,
        debuginfo=None,
        **kwargs,
    ):
        # Declared like every other library node's: data flows in through ``_in`` and out through
        # ``_out``, and an expansion replaces the node with a tasklet or nested SDFG carrying the
        # same two. Reduce used to declare neither, so each of its expansions renamed the edges at
        # expansion time -- the same three lines copied into eight places.
        super().__init__(name=name, inputs={INPUT_CONNECTOR_NAME}, outputs={OUTPUT_CONNECTOR_NAME}, **kwargs)
        self.wcr = wcr
        self.axes = axes
        self.identity = identity
        self.debuginfo = debuginfo
        self.schedule = schedule

    @staticmethod
    def from_json(json_obj, context=None):
        ret = Reduce("reduce", "lambda a, b: a", None)
        dace.serialize.set_properties_from_json(ret, json_obj, context=context)
        return ret

    def __str__(self):
        # Autodetect reduction type
        redtype = detect_reduction_type(self.wcr)
        if redtype == dtypes.ReductionType.Custom:
            wcrstr = unparse(ast.parse(self.wcr).body[0].value.body)
        else:
            wcrstr = str(redtype)
            wcrstr = wcrstr[wcrstr.find(".") + 1 :]  # Skip "ReductionType."

        return "Reduce ({op}), Axes: {axes}".format(axes=("all" if self.axes is None else str(self.axes)), op=wcrstr)

    def __label__(self, sdfg, state):
        return str(self).replace(" Axes", "\nAxes")

    def input_edge(self, state) -> graph.MultiConnectorEdge:
        """The one edge carrying the reduced data in; an ordering edge (empty memlet) beside it carries none."""
        (edge,) = data_in_edges(state, self)
        return edge

    def output_edge(self, state) -> graph.MultiConnectorEdge:
        """The one edge carrying the result out; an ordering edge (empty memlet) beside it carries none."""
        (edge,) = data_out_edges(state, self)
        return edge

    def validate(self, sdfg, state):
        if sum(1 for e in state.in_edges(self) if not e.data.is_empty()) != 1:
            raise ValueError("Reduce node must have one input")
        if sum(1 for e in state.out_edges(self) if not e.data.is_empty()) != 1:
            raise ValueError("Reduce node must have one output")


block_reduce.BLOCK_REFUSALS[Reduce] = block_strided_refusal


def restate_reduce_axes(
    state: SDFGState,
    edge: graph.MultiConnectorEdge,
    old_ndim: int,
    new_ndim: int,
    restated: Callable[[list[int]], list[int]] | None,
) -> None:
    """The axes a ``Reduce`` reading the container at ``edge`` folds, restated (:data:`~dace.sdfg.dealias.DIM_RESTATERS`)."""
    if restated is not None and isinstance(edge.dst, Reduce) and edge.dst.axes is not None:
        edge.dst.axes = restated(edge.dst.axes)


dealias.DIM_RESTATERS.append(restate_reduce_axes)
