# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The kinds of expansion of a tile node.

DaCe ties an expansion class to the one node it expands, so a node declares its own subclass of each backend; the
lowering itself is the node's ``pure_tasklet`` and ``isa_tasklet``. The ``CUDA (block)`` expansion is registered for every
node at once (:mod:`dace.libraries.tileops.nodes`).
"""

import dataclasses
import re
from copy import deepcopy as dcpy
from typing import NamedTuple

import dace
from dace import data, dtypes
from dace.libraries.standard.helper import collapse_shape_and_strides
from dace.libraries.tileops.dispatch import TileGroup, lane_implementation
from dace.libraries.tileops.isa import CHUNK_OFFSET
from dace.libraries.tileops.lanes import SEQUENTIAL, LaneBounds, LaneDistribution, TileLowering
from dace.memlet import Memlet
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.symbolic import symstr
from dace.transformation.transformation import ExpandTransformation

#: The thread index of a ``block`` lowering, the parameter of its thread-block map.
THREAD_INDEX = "__tile_t"
#: The name prefix of the nested SDFG and of the thread-block map of a ``block`` lowering, whose barriers the tile
#: synchronization places.
TILE_THREADS_MAP = "tile_threads_"


class ExpandTilePure(ExpandTransformation):
    """The per-lane C++ loop, which the compiler can still vectorize."""

    runs_inside_kernel = True

    environments: list[type] = []

    @classmethod
    def expansion(cls, node: nodes.LibraryNode, parent_state: dace.SDFGState, parent_sdfg: dace.SDFG) -> nodes.Tasklet:
        tasklet = node.pure_tasklet(parent_state, parent_sdfg)
        if all(width == 1 for width in node.widths):
            # A one-lane tile moves single elements, which codegen passes by value; the lane loop indexes them
            code = tasklet.code.as_string
            for edge in (*parent_state.in_edges(node), *parent_state.out_edges(node)):
                conn = edge.dst_conn if edge.dst is node else edge.src_conn
                if edge.data.is_empty() or not re.search(rf"\b{conn}\[", code):
                    continue
                connectors = tasklet.in_connectors if edge.dst is node else tasklet.out_connectors
                connectors[conn] = dtypes.pointer(parent_sdfg.arrays[edge.data.data].dtype)
        return tasklet


class ExpandTileIsa(ExpandTransformation):
    """A call into one ISA backend (a CPU tile function, or the SVE or CUDA header); a subclass names the backend and
    its environment."""

    runs_inside_kernel = True

    backend: str

    @classmethod
    def expansion(cls, node: nodes.LibraryNode, parent_state: dace.SDFGState, parent_sdfg: dace.SDFG) -> nodes.Tasklet:
        return node.isa_tasklet(parent_state, parent_sdfg, cls.backend)


class ExpandTileBlock(ExpandTransformation):
    """A ``BLOCK`` node in a GPU kernel: a thread-block map whose thread ``t`` runs its share of the output elements
    (:func:`block_layout`).

    The map ranges over the threads the kernel launches
    (:func:`~dace.transformation.passes.tile_synchronization.block_threads`), so all its nodes declare one block size:
    a thread past the shares of a node runs no lane, and a node that runs on one thread runs on thread 0.

    The register tiles the node touches move to shared memory, where every thread of the block sees them. The barriers
    between the nodes come from :class:`~dace.transformation.passes.tile_synchronization.InsertTileSync`. The lanes
    past the ``lane_bounds`` of the node, which a tile at the end of its map has, are skipped.
    """

    environments: list[type] = []
    runs_inside_kernel = True

    @classmethod
    def expansion(cls, node: nodes.LibraryNode, parent_state: dace.SDFGState, parent_sdfg: dace.SDFG) -> dace.SDFG:
        if node.group is TileGroup.WARP:
            raise NotImplementedError(f"{node.label}: a WARP group has no lowering yet, use BLOCK or THREAD")
        # Avoid import loop
        from dace.transformation.passes.tile_synchronization import block_threads

        layout = block_layout(node, parent_state)
        bounds = LaneBounds(tuple(node.widths), tuple(node.lane_bounds)) if node.lane_bounds else None
        lowering = TileLowering(bounds=bounds)
        collective = node.block_collective(parent_state, parent_sdfg, lowering)
        if collective is not None:
            threads, tasklet = node.group_threads(), renamed_connectors(collective)
            tasklet.environments = set(collective.environments)
        elif layout.isa is not None:
            expansion = node.implementations[layout.isa]
            tasklet = chunked_isa_tasklet(node, parent_state, parent_sdfg, expansion, layout, lowering)
            threads = layout.threads
        else:
            threads, tasklet = distributed_pure_tasklet(node, parent_state, parent_sdfg, layout.threads, lowering)

        # An empty memlet only orders the node (a barrier before it), and stays on the expanded node
        edges = [
            edge for edge in (*parent_state.in_edges(node), *parent_state.out_edges(node)) if not edge.data.is_empty()
        ]
        # A node run on one thread that writes only scalars writes each thread's own register: every thread runs it
        written = [parent_sdfg.arrays[edge.data.data] for edge in edges if edge.src is node]
        writes_registers = bool(written) and all(isinstance(desc, data.Scalar) for desc in written)
        if threads == 1 and not writes_registers:
            tasklet.code = CodeBlock(f"if ({THREAD_INDEX} == 0) {{\n{tasklet.code.as_string}\n}}", dtypes.Language.CPP)
        share_tiles(node, parent_state)

        nsdfg = dace.SDFG(f"{TILE_THREADS_MAP}{node.label}")
        defined = parent_state.symbols_defined_at(node)
        state = nsdfg.add_state(is_start_block=True)
        entry, exit_node = state.add_map(
            f"{TILE_THREADS_MAP}{node.label}",
            {THREAD_INDEX: f"0:{block_threads(node, parent_state)}"},
            schedule=dtypes.ScheduleType.GPU_ThreadBlock,
        )
        state.add_node(tasklet)
        free = set()
        outputs = []
        for edge in edges:
            conn = edge.dst_conn if edge.dst is node else edge.src_conn
            desc = dcpy(parent_sdfg.arrays[edge.data.data])
            desc.transient = False
            nsdfg.add_datadesc(conn, desc)
            # The connector is the outer container, so the memlet keeps the outer subset
            memlet = Memlet(data=conn, subset=dcpy(edge.data.subset))
            free |= {str(s) for s in edge.data.subset.free_symbols} | {str(s) for s in desc.free_symbols}
            if edge.dst is node and lane_connector(conn) in tasklet.in_connectors:
                state.add_memlet_path(
                    state.add_read(conn), entry, tasklet, dst_conn=lane_connector(conn), memlet=memlet
                )
            elif edge.src is node and lane_connector(conn) in tasklet.out_connectors:
                outputs.append((conn, memlet))
        # The tasklet joins the map scope before its outputs leave it
        if state.in_degree(tasklet) == 0:
            state.add_nedge(entry, tasklet, Memlet())
        for conn, memlet in outputs:
            state.add_memlet_path(
                tasklet, exit_node, state.add_write(conn), src_conn=lane_connector(conn), memlet=memlet
            )
        # The code names symbols too (a mask's iteration variable and bound, a broadcast scalar expression), which no
        # memlet carries into the nested SDFG
        free |= set(re.findall(r"[A-Za-z_]\w*", tasklet.code.as_string)) & defined.keys()
        # A descriptor declares the symbols of its shape when it is added
        for name in sorted(free - nsdfg.symbols.keys()):
            nsdfg.add_symbol(name, defined.get(name, dace.int64))
        return nsdfg


def distributed_pure_tasklet(
    node: nodes.LibraryNode,
    state: dace.SDFGState,
    sdfg: dace.SDFG,
    threads: int,
    lowering: TileLowering = SEQUENTIAL,
) -> tuple[int, nodes.Tasklet]:
    """The threads and the pure tasklet of ``node`` spread one lane at a time over ``threads`` threads; a node that
    computes nothing per lane runs on one thread."""
    if threads > 1:
        distribution = LaneDistribution(THREAD_INDEX, threads)
        tasklet = node.pure_tasklet(state, sdfg, dataclasses.replace(lowering, distribution=distribution))
        if distribution.loops > 0:
            return threads, renamed_connectors(tasklet)
    return 1, renamed_connectors(node.pure_tasklet(state, sdfg, dataclasses.replace(lowering, distribution=None)))


class BlockLayout(NamedTuple):
    """How a ``block`` lowering spreads the ``elements`` output elements of a node: thread ``t`` takes ``chunk``
    consecutive elements from ``t * chunk``, then every ``threads * chunk``-th. ``isa`` runs each chunk when set."""

    threads: int
    chunk: int
    elements: int
    isa: str | None


def block_layout(node: nodes.LibraryNode, state: dace.SDFGState) -> BlockLayout:
    """The layout the ``block`` expansion gives ``node``, which the tile synchronization reads as well.

    A node whose lanes depend on each other, or whose output is not a tile of its elements (a lane-invariant output
    combines every lane), runs on one thread. A one-dim node with a target ISA runs it on ``lanes_per_thread``
    consecutive lanes per thread; the rest spread one lane at a time.
    """
    elements = node.output_elements()
    if not node.lanes_independent or any(
        edge.data.subset.num_elements() != elements for edge in state.out_edges(node) if not edge.data.is_empty()
    ):
        return BlockLayout(1, elements, elements, None)
    chunk = node.lanes_per_thread
    if chunk > 1 and len(node.widths) == 1 and elements % chunk == 0:
        isa = lane_implementation(node, state)
        if isa != "pure":
            return BlockLayout(min(elements // chunk, node.group_threads()), chunk, elements, isa)
    return BlockLayout(min(elements, node.group_threads()), 1, elements, None)


def chunked_isa_tasklet(
    node: nodes.LibraryNode,
    state: dace.SDFGState,
    sdfg: dace.SDFG,
    expansion: type[ExpandTileIsa],
    layout: BlockLayout,
    lowering: TileLowering = SEQUENTIAL,
) -> nodes.Tasklet:
    """The ISA call of ``node`` on the chunks of its ``layout``. A tile operand, or a window of an array the tile
    copies, is offset to the chunk, by the stride of its lanes; a broadcast one is read whole.

    :raises ValueError: The lanes of an operand span more than one dimension of its array."""
    width, chunk, threads = node.widths[0], layout.chunk, layout.threads
    call = node.isa_tasklet(state, sdfg, expansion.backend, dataclasses.replace(lowering, chunk=chunk))
    edges = {edge.dst_conn: edge for edge in state.in_edges(node)} | {
        edge.src_conn: edge for edge in state.out_edges(node)
    }

    def offset_of(conn: str) -> str:
        memlet = edges[conn].data
        strides = collapse_shape_and_strides(memlet.subset, sdfg.arrays[memlet.data].strides)[1]
        if len(strides) > 1:
            raise ValueError(
                f"{node.label}: the lanes of {conn!r} span {len(strides)} dimensions of {memlet}, which one stride "
                "cannot offset"
            )
        # A single-element window has no dimension left
        stride = symstr(strides[0], cpp_mode=True) if strides else "1"
        return CHUNK_OFFSET if stride == "1" else f"{CHUNK_OFFSET} * ({stride})"

    def chunk_body(chunk_call: nodes.Tasklet) -> str:
        views = [
            f"auto {conn} = {lane_connector(conn)} + {offset_of(conn)};"
            if edges[conn].data.subset.num_elements() == width
            else f"auto {conn} = {lane_connector(conn)};"
            for conn in (*chunk_call.in_connectors, *chunk_call.out_connectors)
        ]
        return "\n".join(f"        {line}" for line in (*views, *chunk_call.code.as_string.splitlines()))

    body = chunk_body(call)
    c = CHUNK_OFFSET
    end = f"{c} < {width}" + (f" && {c} < ({node.lane_bounds[0]})" if node.lane_bounds else "")
    if node.lane_bounds:
        full = f"{c} + {chunk} <= {width} && {c} + {chunk} <= ({node.lane_bounds[0]})"
        tail_call = node.isa_tasklet(state, sdfg, expansion.backend, dataclasses.replace(lowering, chunk=1))
        tail = (
            f"const std::size_t __tail = {c};\n"
            f"        for (std::size_t {c} = __tail; {c} < __tail + {chunk} && {end}; ++{c}) {{\n"
            f"{chunk_body(tail_call)}\n        }}"
        )
        body = f"if ({full}) {{\n{body}\n        }} else {{\n        {tail}\n        }}"
    code = f"for (std::size_t {c} = {THREAD_INDEX} * {chunk}; {end}; {c} += {threads * chunk}) {{\n    {body}\n}}"
    tasklet = nodes.Tasklet(
        call.label,
        inputs={lane_connector(conn): None for conn in call.in_connectors},
        outputs={lane_connector(conn): None for conn in call.out_connectors},
        code=code,
        language=dtypes.Language.CPP,
    )
    # The flag or header of the backend comes with its environment
    tasklet.environments = {env.full_class_path() for env in expansion.environments}
    return tasklet


def lane_connector(conn: str) -> str:
    """The tasklet connector of the node connector ``conn``, which names an array in the nested SDFG."""
    return f"{conn}_lanes"


def renamed_connectors(tasklet: nodes.Tasklet) -> nodes.Tasklet:
    """``tasklet`` with every connector renamed by :func:`lane_connector`, in its code too."""
    code = tasklet.code.as_string
    for conn in (*tasklet.in_connectors, *tasklet.out_connectors):
        code = re.sub(rf"(?<!\w){re.escape(conn)}(?!\w)", lane_connector(conn), code)
    return nodes.Tasklet(
        tasklet.label,
        inputs={lane_connector(conn): ctype for conn, ctype in tasklet.in_connectors.items()},
        outputs={lane_connector(conn): ctype for conn, ctype in tasklet.out_connectors.items()},
        code=code,
        language=tasklet.language,
    )


def share_tiles(node: nodes.LibraryNode, state: dace.SDFGState) -> None:
    """Move the register tiles ``node`` touches to shared memory, where the threads that each compute some of their
    lanes all see them. The tile synchronization does so before it looks for write conflicts; a node expanded without
    it does so itself."""
    for edge in state.all_edges(node):
        desc = None if edge.data.is_empty() else state.sdfg.arrays[edge.data.data]
        if (
            isinstance(desc, data.Array)
            and not isinstance(desc, data.View)
            and desc.transient
            and desc.storage in (dtypes.StorageType.Register, dtypes.StorageType.Default)
        ):
            desc.storage = dtypes.StorageType.GPU_Shared
