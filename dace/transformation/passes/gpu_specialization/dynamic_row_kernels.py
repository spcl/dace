# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Load-balance a kernel's inner map whose range is read from memory: a ``GPU_ThreadBlock_Dynamic`` map.

After the device offload a CSR kernel runs one thread per row, and the row's range is read from ``row_ptr``::

    GPU_Device map j:                         # one thread per row
        lo = row_ptr[j]; hi = row_ptr[j + 1]
        priv = s[j]
        map k = 0 : hi - lo (Sequential):     # the whole row, serially
            priv += val[lo + k] * x[col[lo + k]]
        s[j] = priv

:class:`~dace.transformation.passes.gpu_specialization.block_tile_kernels.BlockTileKernels` would give every row a
whole thread block, most of whose lanes idle on a short row. This pass makes the row map dynamic instead: the block
keeps one thread per row, and :class:`~dace.transformation.passes.lower_dynamic_thread_block_maps.
LowerDynamicThreadBlockMaps` shares the rows' iterations out at run time (a long row over the block, a medium one
over its warp, short ones over the warp's lanes or their own thread). An iteration may then run on another thread
than its row's, so the row's private accumulator becomes the accumulation into its container, ``s[j] += ...``
(atomic), which the accumulator was initialized from and written back to.

The block size is ``compiler.cuda.dynamic_map_block_size``. The pass runs only when
``optimizer.canonicalization.gpu_dynamic_maps`` is set, before ``BlockTileKernels``, which then leaves the kernel
alone.
"""

import copy
from typing import Any

from dace import SDFG, Memlet, SDFGState, dtypes, symbolic
from dace.config import Config
from dace.sdfg import nodes
from dace.transformation import helpers as xfh
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.gpu_specialization.block_tile_kernels import is_kernel, lane_strided_hint

#: How the CPF comment says the iterations are shared out.
DYNAMIC_SPREAD = (
    "dynamic, a work queue per thread block: a long range runs over the block, a medium one over its warp, the "
    "short ones over the warp's lanes; the partials accumulate atomically"
)


def enabled() -> bool:
    return Config.get_bool("optimizer", "canonicalization", "gpu_dynamic_maps")


def kernel_sdfgs(state: SDFGState, kernel: nodes.MapEntry) -> list[SDFG]:
    """The SDFGs nested in ``kernel``'s scope, at any depth, each once."""
    found: list[SDFG] = []
    pending = [n.sdfg for n in state.scope_subgraph(kernel).nodes() if isinstance(n, nodes.NestedSDFG)]
    while pending:
        inner = pending.pop()
        found.append(inner)
        pending.extend(n.sdfg for block in inner.states() for n in block.nodes() if isinstance(n, nodes.NestedSDFG))
    return found


def loaded_symbols(sdfg: SDFG) -> set[str]:
    """The symbols an interstate edge of ``sdfg`` assigns from a container (``lo = row_ptr[j]``)."""
    names = set(sdfg.arrays)
    loaded: set[str] = set()
    for edge in sdfg.all_interstate_edges():
        for symbol, value in edge.data.assignments.items():
            if names & set(symbolic.symbols_in_code(value)):
                loaded.add(symbol)
    return loaded


def private_accumulator(state: SDFGState, entry: nodes.MapEntry) -> tuple[nodes.AccessNode, Memlet] | None:
    """The one output of the map at ``entry``: a scalar register it accumulates into (``priv``) and the container
    element it is written back to (``s[j]``); ``None`` for any other output."""
    exit_node = state.exit_node(entry)
    outputs = [edge for edge in state.out_edges(exit_node) if not edge.data.is_empty()]
    if len(outputs) != 1 or outputs[0].data.wcr is None or not isinstance(outputs[0].dst, nodes.AccessNode):
        return None
    priv = outputs[0].dst
    desc = state.sdfg.arrays[priv.data]
    if not desc.transient or desc.storage != dtypes.StorageType.Register or desc.total_size != 1:
        return None
    backs = [edge for edge in state.out_edges(priv) if not edge.data.is_empty()]
    if len(backs) != 1 or not isinstance(backs[0].dst, nodes.AccessNode):
        return None
    target = backs[0].dst
    if state.sdfg.arrays[target.data].storage != dtypes.StorageType.GPU_Global:
        return None
    element = Memlet(data=target.data, subset=backs[0].data.get_dst_subset(backs[0], state))
    if element.subset.num_elements() != 1 or set(map(str, element.subset.free_symbols)) & set(entry.map.params):
        return None
    return target, element


def initialized_from(state: SDFGState, priv: nodes.AccessNode, element: Memlet) -> list[nodes.AccessNode] | None:
    """The other access nodes of ``priv``'s register in ``state``: each must be read from ``element``
    (``priv = s[j]``)."""
    nodes_in: list[nodes.AccessNode] = []
    for node in state.data_nodes():
        if node is priv or node.data != priv.data or state.in_degree(node) == 0:
            continue
        sources = [edge for edge in state.in_edges(node) if not edge.data.is_empty()]
        if len(sources) != 1 or not isinstance(sources[0].src, nodes.AccessNode):
            return None
        if sources[0].src.data != element.data or sources[0].data.get_src_subset(sources[0], state) != element.subset:
            return None
        nodes_in.append(node)
    return nodes_in


def accumulate_in_place(state: SDFGState, entry: nodes.MapEntry, target: nodes.AccessNode, element: Memlet) -> None:
    """Make the map at ``entry`` accumulate into ``element`` of ``target`` instead of its private register."""
    exit_node = state.exit_node(entry)
    out = next(edge for edge in state.out_edges(exit_node) if not edge.data.is_empty())
    priv = out.dst
    wcr = out.data.wcr
    for edge in state.in_edges(exit_node):
        if edge.dst_conn == out.src_conn.replace("OUT_", "IN_", 1) and not edge.data.is_empty():
            edge.data = Memlet(data=element.data, subset=copy.deepcopy(element.subset), wcr=wcr)
    readers = initialized_from(state, priv, element)
    for node in readers or []:
        (source,) = [edge.src for edge in state.in_edges(node) if not edge.data.is_empty()]
        for edge in state.out_edges(node):
            state.add_edge(source, None, edge.dst, None, Memlet())
        state.remove_node(node)
    state.add_edge(
        exit_node, out.src_conn, target, None, Memlet(data=element.data, subset=copy.deepcopy(element.subset), wcr=wcr)
    )
    state.remove_node(priv)
    if not any(
        isinstance(node, nodes.AccessNode) and node.data == priv.data
        for block in state.sdfg.states()
        for node in block.nodes()
    ):
        state.sdfg.remove_data(priv.data, validate=False)


def row_start(entry: nodes.MapEntry, loaded: set[str]) -> symbolic.SymbolicType | None:
    """The loaded symbol a normalized row map's trip count subtracts (``lo`` of ``0 : hi - lo``), or ``None``."""
    begin, end, step = entry.map.range[0]
    if begin != 0 or step != 1:
        return None
    size = symbolic.pystr_to_symbolic(str(end + 1))
    starts = [sym for sym in size.free_symbols if str(sym) in loaded and size.coeff(sym) == -1]
    return starts[0] if len(starts) == 1 else None


def dynamic_row_map(sdfg: SDFG) -> tuple[SDFGState, nodes.MapEntry] | None:
    """The one inner map of the kernel's nested ``sdfg`` whose range a loaded symbol bounds, and that only
    accumulates into a private register."""
    found = []
    loaded = loaded_symbols(sdfg) | (loaded_symbols(sdfg.parent_sdfg) if sdfg.parent_sdfg is not None else set())
    for state in sdfg.states():
        for node in state.nodes():
            if not isinstance(node, nodes.MapEntry) or len(node.map.params) != 1:
                continue
            if {str(s) for s in node.map.range.free_symbols} & loaded:
                found.append((state, node))
    return found[0] if len(found) == 1 else None


class DynamicRowKernels(ppl.Pass):
    """Make the data-bounded inner map of each one-dimensional kernel a ``GPU_ThreadBlock_Dynamic`` map."""

    CATEGORY: str = "Device Specialization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes | ppl.Modifies.Edges | ppl.Modifies.Descriptors

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """:returns: how many kernels became dynamic, or ``None`` if none did."""
        if not enabled():
            return None
        kernels = [
            (node, state)
            for node, state in sdfg.all_nodes_recursive()
            if isinstance(node, nodes.MapEntry) and is_kernel(state, node) and len(node.map.params) == 1
        ]
        changed = 0
        for kernel, state in kernels:
            inner = [dynamic_row_map(nested) for nested in kernel_sdfgs(state, kernel)]
            inner = [found for found in inner if found is not None]
            if len(inner) != 1:
                continue
            owner, entry = inner[0]
            if entry.map.schedule not in (dtypes.ScheduleType.Sequential, dtypes.ScheduleType.Default):
                continue
            accumulator = private_accumulator(owner, entry)
            if accumulator is None:
                continue
            target, element = accumulator
            priv = next(e.dst for e in owner.out_edges(owner.exit_node(entry)) if not e.data.is_empty())
            if initialized_from(owner, priv, element) is None:
                continue
            loaded = loaded_symbols(owner.sdfg)
            if owner.sdfg.parent_sdfg is not None:
                loaded |= loaded_symbols(owner.sdfg.parent_sdfg)
            start = row_start(entry, loaded)
            if start is None:
                continue
            accumulate_in_place(owner, entry, target, element)
            # The queue runs an iteration on any thread of the block, which only knows the iteration itself: the
            # map walks the row's own indices (``lo : hi``), so no body reads another row's ``lo``
            xfh.offset_map(owner, entry, 0, start, negative=False)
            entry.map.schedule = dtypes.ScheduleType.GPU_ThreadBlock_Dynamic
            entry.specialization_hint = lane_strided_hint(owner, entry, DYNAMIC_SPREAD)
            kernel.map.gpu_block_size = None
            changed += 1
        return changed or None
