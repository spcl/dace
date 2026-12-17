# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The passes of :class:`~dace.libraries.standard.nodes.scatter_reduce.ScatterReduce`, in the order they run:

* :class:`LiftScatterToScatterReduce` replaces each GPU kernel with a scatter reduction by the node.
* :class:`SpecializeScatterReduce` picks the implementation of each node by the size of its targets: a copy of the
  targets in shared memory when they hold at most ``SHARED_PRIVATE_ELEMENTS`` elements, in global memory when at most
  ``GLOBAL_PRIVATE_ELEMENTS`` and a block covers many more writes than they have elements, else the atomics. Targets of
  a size known at run time get one version of the node per implementation their size allows.
* :class:`ExpandScatterReduce` expands the nodes into plain SDFG nodes.
"""

import copy
from typing import Any

from dace import SDFG, dtypes, properties, symbolic
from dace.frontend import operations
from dace.libraries.standard.nodes.scatter_reduce import ScatterReduce
from dace.sdfg import nodes
from dace.sdfg.construction_utils import copy_state_contents
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, SDFGState
from dace.transformation import helpers
from dace.transformation import pass_pipeline as ppl
from dace.transformation.interstate.sdfg_nesting import InlineSDFG
from dace.transformation.passes.analysis import block_private_scatter as bps
from dace.transformation.passes.analysis import scatter_privatization
from dace.transformation.passes.gpu_specialization import scatter_reduce_lowering as lowering
from dace.transformation.passes.gpu_specialization.coarsen_scatter_kernels import COVERAGE
from dace.transformation.passes.gpu_specialization.grid_stride_kernels import as_int
from dace.transformation.passes.gpu_specialization.resident_blocks import device_limits

ATOMICS = "atomics"
SHARED = "block_private_shared"
GLOBAL = "block_private_global"


def is_walk(shape: lowering.KernelShape, memlet) -> bool:
    """Whether ``memlet`` is indexed by a parameter of the device map of a kernel that is not yet grid-strided: the
    grid-stride tiling turns that parameter into the walk of one block, which then folds many elements."""
    return not shape.strided and any(str(sym) in shape.entry.map.params for sym in memlet.subset.free_symbols)


def scatter_targets(shape: lowering.KernelShape) -> list[str]:
    """The arrays the kernel of ``shape`` reduces into at an index its threads of a block pick differently, or that a
    block walks over (:func:`is_walk`), and a private copy per block can take. A walked array that fits shared memory
    is no scatter: its element is block-invariant and folds as a tree reduction."""
    state, sdfg = shape.state, shape.state.sdfg
    lanes_exit = state.exit_node(shape.lanes)
    targets: list[str] = []
    for edge in state.in_edges(lanes_exit):
        name = edge.data.data
        if edge.data.wcr is None or not name or name in targets:
            continue
        desc = sdfg.arrays[name]
        if isinstance(desc.dtype, dtypes.vector) or not bps.packed(desc):
            continue
        redtype = operations.detect_reduction_type(edge.data.wcr)
        if redtype == dtypes.ReductionType.Custom or dtypes.reduction_identity(desc.dtype, redtype) is None:
            continue
        if any(
            out.dst is not state.exit_node(shape.entry) for out in state.out_edges(lanes_exit) if out.data.data == name
        ):
            continue
        scatter = bps.is_scatter(state, shape.lanes, edge.data, shape.dims)
        if not scatter:
            size = desc.total_size
            if not is_walk(shape, edge.data) or (
                not symbolic.issymbolic(size, sdfg.constants)
                and int(size) <= scatter_privatization.SHARED_PRIVATE_ELEMENTS
            ):
                continue
        if bps.block_private_target(sdfg, state, shape.lanes, name, desc):
            targets.append(name)
    return targets


@properties.make_properties
class LiftScatterToScatterReduce(ppl.Pass):
    """Replace every GPU kernel with a scatter reduction by a :class:`ScatterReduce` holding it (module docstring)."""

    CATEGORY: str = "Device Specialization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes | ppl.Modifies.Edges | ppl.Modifies.Descriptors

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """:returns: The number of kernels lifted, or ``None`` if none."""
        kernels = [
            (n, s)
            for n, s in sdfg.all_nodes_recursive()
            if isinstance(n, nodes.MapEntry) and n.map.schedule == dtypes.ScheduleType.GPU_Device
        ]
        count = sum(self.lift(state, entry) for entry, state in kernels)
        return count or None

    def lift(self, state: SDFGState, entry: nodes.MapEntry) -> int:
        # Cheapest first: a reduction leaves the kernel
        if not any(e.data.wcr is not None and e.data.data for e in state.in_edges(state.exit_node(entry))):
            return 0
        shape = lowering.kernel_shape(state, entry)
        targets = [] if shape is None else scatter_targets(shape)
        if not targets:
            return 0
        sdfg = state.sdfg
        nested = helpers.nest_state_subgraph(sdfg, state, state.scope_subgraph(entry))
        # The connector of each target: the kernel's boundary names it as the array it was nested over
        connectors = [
            edge.src_conn for target in targets for edge in state.out_edges(nested) if edge.data.data == target
        ]
        body = nested.sdfg
        if any(key != str(value) for key, value in nested.symbol_mapping.items()):
            raise NotImplementedError(
                f"The kernel {entry.label} is nested over renamed symbols: {nested.symbol_mapping}"
            )
        body.parent = body.parent_sdfg = body.parent_nsdfg_node = None
        body.reset_cfg_list()
        node = ScatterReduce(entry.label, body, connectors, dict(nested.in_connectors), dict(nested.out_connectors))
        state.add_node(node)
        for edge in state.in_edges(nested):
            state.add_edge(edge.src, edge.src_conn, node, edge.dst_conn, edge.data)
        for edge in state.out_edges(nested):
            state.add_edge(node, edge.src_conn, edge.dst, edge.dst_conn, edge.data)
        state.remove_node(nested)
        return 1


@properties.make_properties
class SpecializeScatterReduce(ppl.Pass):
    """Set the implementation of every :class:`ScatterReduce` by the size of its targets (module docstring)."""

    CATEGORY: str = "Device Specialization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes | ppl.Modifies.States | ppl.Modifies.Edges

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """:returns: The number of nodes specialized, or ``None`` if none."""
        count = 0
        while True:
            pending = next(
                (
                    (node, state)
                    for node, state in sdfg.all_nodes_recursive()
                    if isinstance(node, ScatterReduce) and node.implementation is None
                ),
                None,
            )
            if pending is None:
                break
            self.specialize(*pending)
            count += 1
        if count:
            sdfg.reset_cfg_list()
        return count or None

    def specialize(self, node: ScatterReduce, state: SDFGState) -> None:
        body = node.body
        shape = lowering.kernel_shape(*lowering.find_kernel(body))
        if shape is None:
            raise ValueError(f"The kernel of {node.label} has no thread-block map of known size")
        sizes = [body.arrays[target].total_size for target in node.targets]
        shared_possible = all(
            bps.is_scatter(shape.state, shape.lanes, edge.data, shape.dims)
            for edge in shape.state.in_edges(shape.state.exit_node(shape.lanes))
            if edge.data.data in node.targets
        )
        symbolic_sizes = [size for size in sizes if symbolic.issymbolic(size, state.sdfg.constants)]
        global_possible = lowering.global_unsupported(shape) is None
        if not symbolic_sizes:
            node.implementation = self.by_size(
                shape, max(int(size) for size in sizes), global_possible, shared_possible
            )
            return
        self.version(node, state, sizes, global_possible, shared_possible)

    def by_size(self, shape: lowering.KernelShape, size: int, global_possible: bool, shared_possible: bool) -> str:
        if size <= scatter_privatization.SHARED_PRIVATE_ELEMENTS:
            return SHARED if shared_possible else ATOMICS
        if size > scatter_privatization.GLOBAL_PRIVATE_ELEMENTS or not global_possible:
            return ATOMICS
        # A block must cover many more iterations than its slice has elements
        grid = None if shape.strided else as_int(shape.entry.map.range.num_elements())
        blocks = device_limits().resident_blocks(shape.threads)
        if grid is not None and grid * shape.threads < COVERAGE * size * min(blocks, grid):
            return ATOMICS
        return GLOBAL

    def version(
        self, node: ScatterReduce, state: SDFGState, sizes: list, global_possible: bool, shared_possible: bool
    ) -> None:
        """Replace ``state`` by a conditional block of one version per implementation the sizes allow: the first of
        the shared and the global copy whose capacity holds every target, else the atomics."""
        cfg = state.parent_graph
        branches = ConditionalBlock(f"{state.label}_block_private")
        cfg.add_node(branches, is_start_block=cfg.start_block is state)
        for edge in cfg.in_edges(state):
            cfg.add_edge(edge.src, branches, copy.deepcopy(edge.data))
        for edge in cfg.out_edges(state):
            cfg.add_edge(branches, edge.dst, copy.deepcopy(edge.data))
        candidates = [(SHARED, scatter_privatization.SHARED_PRIVATE_ELEMENTS)] if shared_possible else []
        if global_possible:
            candidates.append((GLOBAL, scatter_privatization.GLOBAL_PRIVATE_ELEMENTS))
        for implementation, capacity in candidates:
            if any(not symbolic.issymbolic(size) and int(size) > capacity for size in sizes):
                continue
            checks = [f"{symbolic.symstr(size)} <= {capacity}" for size in sizes if symbolic.issymbolic(size)]
            self.add_version(branches, state, node, implementation, " and ".join(checks))
        self.add_version(branches, state, node, ATOMICS, None)
        cfg.remove_node(state)

    def add_version(
        self,
        branches: ConditionalBlock,
        state: SDFGState,
        node: ScatterReduce,
        implementation: str,
        condition: str | None,
    ) -> None:
        region = ControlFlowRegion(f"{state.label}_{implementation}")
        branches.add_branch(condition, region)
        copied = region.add_state(f"{state.label}_{implementation}", is_start_block=True)
        copy_state_contents(state, copied)[node].implementation = implementation


@properties.make_properties
class ExpandScatterReduce(ppl.Pass):
    """Expand every :class:`ScatterReduce` into the SDFG nodes of its implementation. The atomics keep the kernel as it
    was before the lift: the node is replaced by its kernel inlined."""

    CATEGORY: str = "Device Specialization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes | ppl.Modifies.Edges | ppl.Modifies.Descriptors | ppl.Modifies.Scopes

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """:returns: The number of nodes expanded, or ``None`` if none."""
        scatters = [(node, state) for node, state in sdfg.all_nodes_recursive() if isinstance(node, ScatterReduce)]
        for node, state in scatters:
            if node.implementation == ATOMICS:
                self.inline(node, state)
        sdfg.expand_library_nodes(predicate=lambda node: isinstance(node, ScatterReduce))
        return len(scatters) or None

    def inline(self, node: ScatterReduce, state: SDFGState) -> None:
        """Replace ``node`` by the kernel it holds, in ``state``."""
        nested = state.add_nested_sdfg(
            copy.deepcopy(node.body),
            dict(node.in_connectors),
            dict(node.out_connectors),
            symbol_mapping={symbol: symbol for symbol in sorted(node.free_symbols)},
            name=node.label,
        )
        for edge in state.in_edges(node):
            state.add_edge(edge.src, edge.src_conn, nested, edge.dst_conn, edge.data)
        for edge in state.out_edges(node):
            state.add_edge(nested, edge.src_conn, edge.dst, edge.dst_conn, edge.data)
        state.remove_node(node)
        if not InlineSDFG.can_be_applied_to(state.sdfg, nested_sdfg=nested):
            raise NotImplementedError(f"The kernel of {node.label} cannot be inlined back into its state")
        InlineSDFG.apply_to(state.sdfg, nested_sdfg=nested, save=False, annotate=False)


__all__ = ["LiftScatterToScatterReduce", "SpecializeScatterReduce", "ExpandScatterReduce"]
