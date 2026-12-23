# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The ``TileOps`` expansions of the BLAS and reduction nodes: one GPU map of BLOCK tile ops.

A GPU library node is no GPU map, so the Python backend ran it as a CuPy call, which leaves the generated module
without a tile kernel. These expansions build a nested SDFG holding a ``GPU_Device`` map over BLOCK tile ops
(``TileMMA``, ``TileReduce``, ``TileBinop``, ``TileGather``, ``TileIota``, ``MaskedCopy``), the form ``VectorizeGPU``
produces, so the shared tile walker writes it in every dialect (Triton, cuTile, TileLang).

Each expansion refuses with ``NotImplementedError`` what no kernel covers, and the caller falls back to the ``CuPy``
expansion: an integer or complex type, mixed precisions, an unexpected rank, a one-element operand where a tile is
needed, a host operand, a runtime ``_alpha`` / ``_beta`` connector, or a TileLang product reduction (which that DSL
has no spelling for). A mixed host/device operand is refused the same way.
"""

import math
from collections.abc import Callable

import dace
from dace import dtypes, library, symbolic
from dace.codegen.python.emit import expr
from dace.config import Config
from dace.frontend.operations import detect_reduction_type
from dace.libraries.blas.nodes.axpy import Axpy
from dace.libraries.blas.nodes.batched_matmul import BatchedMatMul
from dace.libraries.blas.nodes.dot import Dot
from dace.libraries.blas.nodes.gemm import Gemm
from dace.libraries.blas.nodes.gemv import Gemv
from dace.libraries.blas.nodes.ger import Ger
from dace.libraries.python_expansions import REDUCTIONS
from dace.libraries.standard.helper import free_parameters
from dace.libraries.standard.nodes.copy.node import CopyLibraryNode
from dace.libraries.standard.nodes.reduce import Reduce
from dace.libraries.tileops.dispatch import TileGroup
from dace.libraries.tileops.kinds import SYMBOL
from dace.libraries.tileops.nodes import (
    MaskedCopyLibraryNode,
    TileBinop,
    TileGather,
    TileIota,
    TileMMA,
    TileReduce,
)
from dace.libraries.tileops.nodes.tile_mask_gen import TileMaskGen
from dace.libraries.tileops.nodes.tile_op import TileOp
from dace.memlet import Memlet
from dace.sdfg import SDFG, SDFGState, nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.subsets import Range
from dace.transformation.transformation import ExpandTransformation

#: The name every expansion here registers under.
IMPLEMENTATION = "TileOps"

#: The element types the kernels compute in, float32 and float64 as the hand-written Triton kernels did.
FLOATS = (dtypes.float32, dtypes.float64)

#: The ``(BM, BN, BK)`` tile of a matrix product, by dtype, as the hand-written Triton kernels used.
PRODUCT_TILES = {dtypes.float32: (64, 64, 32), dtypes.float64: (32, 32, 16)}

#: The tile of each kept dim of a reduction, the chunk each reduced dim streams at a time, and the per-tile element
#: budget that keeps 3-D reductions within GPU register/SRAM limits (while preserving 2-D ``(64, 64)`` tiles).
REDUCE_TILE = 32
REDUCE_CHUNK = 64
REDUCE_MAX_ELEMENTS = 4096

#: The elements a dot reduces per chunk, and an axpy maps per program.
DOT_CHUNK = 1024
AXPY_TILE = 1024

#: The ``(M, N)`` tile of a rank-one update, as the hand-written Triton kernel used.
GER_TILE = 32

#: The rows of each matrix-vector product tile.
GEMV_TILE = 32

Edge = MultiConnectorEdge


def refuse(node: nodes.LibraryNode, reason: str) -> None:
    """Refuse ``node`` for ``reason``: the caller falls back to the ``CuPy`` expansion."""
    raise NotImplementedError(f"{node.label}: {reason}")


def input_edges(node: nodes.LibraryNode, state: SDFGState) -> dict[str, Edge]:
    """The data in-edges of ``node`` by connector."""
    return {e.dst_conn: e for e in state.in_edges(node) if not e.data.is_empty()}


def output_edges(node: nodes.LibraryNode, state: SDFGState) -> dict[str, Edge]:
    """The data out-edges of ``node`` by connector."""
    return {e.src_conn: e for e in state.out_edges(node) if not e.data.is_empty()}


def take(
    node: nodes.LibraryNode,
    state: SDFGState,
    sdfg: SDFG,
    in_edges: dict[str, Edge],
    out_edges: dict[str, Edge],
    conn: str,
) -> Edge:
    """The edge of ``conn``: a GPU float array, else the node is refused.

    A view is refused (its descriptor cannot be mirrored into the nested SDFG), and so is any storage but
    ``GPU_Global``: the kernel takes its operands as device arrays.
    """
    edge = in_edges.get(conn, out_edges.get(conn))
    if edge is None:
        refuse(node, f"connector {conn!r} is not wired")
    assert edge is not None
    desc = sdfg.arrays[edge.data.data]
    if not isinstance(desc, dace.data.Array) or isinstance(desc, dace.data.View):
        refuse(node, f"{conn} is not a plain array")
    if desc.storage is not dtypes.StorageType.GPU_Global:
        refuse(node, f"{conn} is on {desc.storage}, not the GPU")
    if desc.dtype not in FLOATS:
        refuse(node, f"{conn} is {desc.dtype}, not float32 or float64")
    return edge


def uniform_dtype(node: nodes.LibraryNode, sdfg: SDFG, edges: list[tuple[Edge, str]]) -> dtypes.typeclass:
    """The dtype every edge holds, refused unless all agree."""
    dtype = sdfg.arrays[edges[0][0].data.data].dtype
    for edge, conn in edges[1:]:
        if sdfg.arrays[edge.data.data].dtype != dtype:
            refuse(node, f"{conn} has another type than the operands")
    return dtype


def exact_rank(node: nodes.LibraryNode, edge: Edge, conn: str, rank: int) -> list[symbolic.SymbolicType]:
    """The sizes of the subset of ``edge``: a ``rank``-dim window of more than one element, else refused."""
    if edge.data.subset.dims() != rank or edge.data.subset.num_elements() == 1:
        refuse(node, f"{conn} is not a rank {rank} operand")
    return list(edge.data.subset.size())


def least_rank(node: nodes.LibraryNode, edge: Edge, conn: str, least: int) -> list[symbolic.SymbolicType]:
    """The sizes of the subset of ``edge``: at least ``least`` dims of more than one element, else refused."""
    if edge.data.subset.dims() < least or edge.data.subset.num_elements() == 1:
        refuse(node, f"{conn} is not a rank {least} or higher operand")
    return list(edge.data.subset.size())


def window_starts(edge: Edge) -> list[tuple[symbolic.SymbolicType, symbolic.SymbolicType]]:
    """The ``(begin, step)`` of every dim of the subset of ``edge``."""
    return [(entry[0], entry[2]) for entry in edge.data.subset.ndrange()]


def scalar_text(node: nodes.LibraryNode, value: object) -> str:
    """``value`` (a number or a symbol) as host Python, for a ``Symbol`` operand; anything else is refused."""
    try:
        return expr(value)
    except (AttributeError, TypeError, ValueError):
        refuse(node, f"coefficient {value!r} is not a number or a symbol")
    raise AssertionError("unreachable")


def is_zero(value: object) -> bool:
    """Whether ``value`` is the number zero; anything undecidable counts as nonzero (the safe side)."""
    try:
        return bool(symbolic.equal_valued(0, value))
    except (AttributeError, TypeError, ValueError):
        # ``equal_valued``'s ``SympifyError`` is a ``ValueError``; converter ``TypeError``/``AttributeError`` likewise.
        return False


def is_one(value: object) -> bool:
    """Whether ``value`` is the number one; anything undecidable counts as not one (the safe side)."""
    try:
        return bool(symbolic.equal_valued(1, value))
    except (AttributeError, TypeError, ValueError):
        return False


def tile_range(
    begin: symbolic.SymbolicType, step: symbolic.SymbolicType, start: str, width: symbolic.SymbolicType | int | str
) -> tuple[symbolic.SymbolicType, symbolic.SymbolicType, symbolic.SymbolicType]:
    """The inclusive ``(begin, end, step)`` range of ``width`` logical elements from tile ``start``.

    The tile ``start`` is a map parameter (a string); ``begin`` and ``step`` are the window's own.
    """
    first = begin + symbolic.pystr_to_symbolic(start) * step
    count = symbolic.pystr_to_symbolic(width) if isinstance(width, str) else width
    return (first, first + (count - 1) * step, step)


def tile_window(
    triples: list[tuple[symbolic.SymbolicType, symbolic.SymbolicType]],
    mapping: dict[int, tuple[str | None, symbolic.SymbolicType | int | str]],
) -> Range:
    """The subset of the tile ``mapping`` names: dim ``d`` runs ``width`` elements from tile ``start``.

    ``mapping`` maps each window dim to ``(start, width)``, where ``start`` is a map parameter naming the tile;
    a dim missing from it (or mapped to ``(None, ...)``) is a single element at the window begin.
    """
    parts = []
    for dim, (begin, step) in enumerate(triples):
        entry = mapping.get(dim)
        if entry is None or entry[0] is None:
            parts.append((begin, begin, step))
        else:
            parts.append(tile_range(begin, step, entry[0], entry[1]))
    return Range(parts)


def as_block(node: TileOp) -> TileOp:
    """``node`` as a node of the ``BLOCK`` group, which a tile kernel runs."""
    node.group = TileGroup.BLOCK
    return node


class Expander:
    """The nested SDFG of one expansion: mirrored operands, register tiles, and a GPU map over tile nodes."""

    __slots__ = ("node", "state", "sdfg", "params", "inner", "body", "known")

    def __init__(self, node: nodes.LibraryNode, state: SDFGState, sdfg: SDFG) -> None:
        """Remember ``node`` with the empty nested SDFG its expansion fills."""
        self.node: nodes.LibraryNode = node
        self.state: SDFGState = state
        self.sdfg: SDFG = sdfg
        self.params: list[str] = []
        self.inner: SDFG = dace.SDFG(f"{node.label}_tiles")
        self.body: SDFGState = self.inner.add_state(is_start_block=True)
        known = dict(sdfg.symbols)
        known.update(state.symbols_defined_at(node))
        self.known: dict[str, object] = known

    def declare(self, *texts: str) -> None:
        """Declare every symbol ``texts`` names that a map parameter does not bind."""
        names: set[str] = set()
        for text in texts:
            try:
                names |= {str(sym) for sym in symbolic.pystr_to_symbolic(text).free_symbols}
            except (AttributeError, NotImplementedError, SyntaxError, TypeError, ValueError):
                # Dropping the text would drop its symbols: refuse the expansion instead.
                refuse(self.node, f"symbol text {text!r} does not parse")
        for name in sorted(names):
            if name in self.params or name in self.inner.symbols:
                continue
            if name not in self.known:
                refuse(self.node, f"symbol {name!r} is not defined")
            self.inner.add_symbol(name, self.known[name])

    def mirror(self, conn: str, edge: Edge) -> str:
        """Mirror the outer array of ``edge`` as the inner array ``conn``, and declare its symbols."""
        desc = self.sdfg.arrays[edge.data.data]
        self.inner.add_array(conn, desc.shape, desc.dtype, strides=desc.strides, storage=desc.storage)
        self.declare(*(str(sym) for sym in desc.shape), *(str(sym) for sym in desc.strides))
        return conn

    def names(self, *wanted: str) -> list[str]:
        """``wanted`` as the parameters of the maps, each changed if a mirrored operand, a window of one or a property
        of the node names it."""
        edges = [e for e in self.state.all_edges(self.node) if not e.data.is_empty()]
        return free_parameters(wanted, [*self.inner.arrays.values(), *(e.data.subset for e in edges), self.node])

    def tile(self, name: str, shape: tuple[int, ...], dtype: dtypes.typeclass) -> str:
        """A register tile ``name`` of ``shape``."""
        return self.inner.add_array(name, shape, dtype, transient=True, storage=dtypes.StorageType.Register)[0]

    def mask_tile(self, name: str, shape: tuple[int, ...]) -> str:
        """A boolean register tile ``name`` of ``shape`` for a masked reduction."""
        return self.inner.add_array(name, shape, dace.bool_, transient=True, storage=dtypes.StorageType.Register)[0]

    def read(self, name: str) -> nodes.AccessNode:
        """A read of ``name``."""
        return self.body.add_read(name)

    def write(self, name: str) -> nodes.AccessNode:
        """A write of ``name``."""
        return self.body.add_write(name)

    def gpu_map(self, label: str, ranges: dict[str, str]) -> tuple[nodes.MapEntry, nodes.MapExit]:
        """A ``GPU_Device`` map over ``ranges``, whose parameters join the declared scope."""
        entry, exit_node = self.body.add_map(label, ranges, schedule=dtypes.ScheduleType.GPU_Device)
        self.params.extend(ranges.keys())
        for bound in ranges.values():
            # A range text is two or three expressions (``begin:end[:step]``); declare each one's symbols.
            self.declare(*bound.split(":"))
        return entry, exit_node

    def seq_map(self, label: str, ranges: dict[str, str]) -> tuple[nodes.MapEntry, nodes.MapExit]:
        """A sequential map over ``ranges`` (a loop inside the kernel), whose parameters join the scope."""
        entry, exit_node = self.body.add_map(label, ranges, schedule=dtypes.ScheduleType.Sequential)
        self.params.extend(ranges.keys())
        for bound in ranges.values():
            self.declare(*bound.split(":"))
        return entry, exit_node

    def path(
        self,
        *path_nodes: nodes.Node,
        name: str = "",
        subset: Range | None = None,
        src_conn: str | None = None,
        dst_conn: str | None = None,
    ) -> None:
        """A memlet path through map entries, with the innermost memlet over ``subset`` of ``name``."""
        memlet = Memlet(data=name, subset=subset, allow_oob=True)
        if subset is not None:
            # ``str(subset)`` is a range text, not an expression; declare the symbols of each bound/step.
            self.declare(*(str(value) for entry in subset.ndrange() for value in entry))
        self.body.add_memlet_path(*path_nodes, memlet=memlet, src_conn=src_conn, dst_conn=dst_conn)

    def order(self, first: nodes.MapEntry, second: nodes.Node) -> None:
        """An ordering edge from ``first`` to ``second``, placing ``second`` in the scope of ``first``."""
        self.body.add_edge(first, None, second, None, Memlet())


def full_tile(expander: Expander, name: str) -> Range:
    """The whole tile ``name``."""
    return Range.from_array(expander.inner.arrays[name])


def masked_copy(
    expander: Expander, label: str, widths: tuple[int, ...], name: str, subset: Range, bounds: list[str]
) -> MaskedCopyLibraryNode:
    """A bounds-masked copy node moving the tile ``subset`` of ``name``.

    The bounds mask the lanes past the end of the window (a ragged tail), so no mask tile is needed: loads zero the
    inactive lanes, stores leave them. The memlets the callers wire may hang over the end of the window; the bounds
    mask the lanes past it, so the ``allow_oob`` waiver on them only silences validation of the overrunning memlet,
    never an actual out-of-bounds access.
    """
    node = as_block(MaskedCopyLibraryNode(label, widths=tuple(widths), has_mask=False))
    node.lane_bounds = list(bounds)
    expander.declare(*bounds)
    expander.body.add_node(node)
    return node


def build_gemm(node: Gemm, state: SDFGState, sdfg: SDFG) -> SDFG:
    """Expand ``C = alpha * A @ B + beta * C`` into tiles: one program per output tile, streaming ``K``."""
    in_edges, out_edges = input_edges(node, state), output_edges(node, state)
    if set(node.in_connectors) - {"_a", "_b", "_c", "_alpha", "_beta"}:
        refuse(node, f"connectors {sorted(node.in_connectors)} are not a plain product")
    if "_alpha" in in_edges or "_beta" in in_edges:
        refuse(node, "a runtime alpha or beta connector runs as CuPy")
    edge_a = take(node, state, sdfg, in_edges, out_edges, "_a")
    edge_b = take(node, state, sdfg, in_edges, out_edges, "_b")
    edge_c = take(node, state, sdfg, in_edges, out_edges, "_c")
    dtype = uniform_dtype(node, sdfg, [(edge_a, "_a"), (edge_b, "_b"), (edge_c, "_c")])
    sizes_a = exact_rank(node, edge_a, "_a", 2)
    sizes_b = exact_rank(node, edge_b, "_b", 2)
    sizes_c = exact_rank(node, edge_c, "_c", 2)
    has_c_in = "_c" in in_edges
    if has_c_in:
        if in_edges["_c"].data.data != edge_c.data.data or in_edges["_c"].data.subset != edge_c.data.subset:
            refuse(node, "beta scales an array other than the output")
        if is_zero(node.beta):
            refuse(node, "a beta of zero with a wired _c input runs as CuPy")
    if node.transA:
        dim_m, dim_k_a = sizes_a[1], sizes_a[0]
    else:
        dim_m, dim_k_a = sizes_a[0], sizes_a[1]
    if node.transB:
        dim_k_b, dim_n = sizes_b[1], sizes_b[0]
    else:
        dim_k_b, dim_n = sizes_b[0], sizes_b[1]
    if str(dim_m) != str(sizes_c[0]) or str(dim_n) != str(sizes_c[1]):
        refuse(node, "the output does not match the product")
    starts_a = window_starts(edge_a)
    starts_b = window_starts(edge_b)
    starts_c = window_starts(edge_c)
    use_beta = has_c_in and not is_zero(node.beta)
    alpha_text = scalar_text(node, node.alpha)
    beta_text = scalar_text(node, node.beta)
    tile_m, tile_n, tile_k = PRODUCT_TILES[dtype]

    expander = Expander(node, state, sdfg)
    expander.mirror("_a", edge_a)
    expander.mirror("_b", edge_b)
    expander.mirror("_c", edge_c)
    at_i, at_j, at_k = expander.names("tile_i", "tile_j", "tile_k")
    reg_a = expander.tile("tile_a", (tile_m, tile_k), dtype)
    reg_b = expander.tile("tile_b", (tile_k, tile_n), dtype)
    reg_acc = expander.tile("tile_acc", (tile_m, tile_n), dtype)
    entry, exit_node = expander.gpu_map("gemm", {at_i: f"0:{expr(dim_m)}:{tile_m}", at_j: f"0:{expr(dim_n)}:{tile_n}"})
    iota = as_block(TileIota("zero", widths=(tile_m, tile_n), expr="0.0"))
    expander.body.add_node(iota)
    subset_acc = full_tile(expander, reg_acc)
    acc_in = expander.read(reg_acc)
    acc_out = expander.write(reg_acc)
    expander.path(iota, acc_in, name=reg_acc, subset=subset_acc, src_conn="_dst")
    expander.order(entry, iota)
    k_entry, k_exit = expander.seq_map("gemm_k", {at_k: f"0:{expr(dim_k_a)}:{tile_k}"})

    if node.transA:
        range_a = tile_window(starts_a, {0: (at_k, tile_k), 1: (at_i, tile_m)})
        bounds_a = [f"{expr(dim_m)} - {at_i}", f"{expr(dim_k_a)} - {at_k}"]
        gather_a = as_block(
            TileGather(
                "gather_a",
                widths=(tile_m, tile_k),
                src_dims=[1, 0],
                dim_strides=[starts_a[1][1], starts_a[0][1]],
            )
        )
        gather_a.lane_bounds = bounds_a
        expander.declare(*bounds_a)
        expander.body.add_node(gather_a)
        load_a = gather_a
        conn_a_in, conn_a_out = "_src", "_dst"
    else:
        range_a = tile_window(starts_a, {0: (at_i, tile_m), 1: (at_k, tile_k)})
        bounds_a = [f"{expr(dim_m)} - {at_i}", f"{expr(dim_k_a)} - {at_k}"]
        load_a = masked_copy(expander, "load_a", (tile_m, tile_k), "_a", range_a, bounds_a)
        conn_a_in, conn_a_out = CopyLibraryNode.INPUT_CONNECTOR_NAME, CopyLibraryNode.OUTPUT_CONNECTOR_NAME
    if node.transB:
        range_b = tile_window(starts_b, {0: (at_j, tile_n), 1: (at_k, tile_k)})
        bounds_b = [f"{expr(dim_k_b)} - {at_k}", f"{expr(dim_n)} - {at_j}"]
        gather_b = as_block(
            TileGather(
                "gather_b",
                widths=(tile_k, tile_n),
                src_dims=[1, 0],
                dim_strides=[starts_b[1][1], starts_b[0][1]],
            )
        )
        gather_b.lane_bounds = bounds_b
        expander.declare(*bounds_b)
        expander.body.add_node(gather_b)
        load_b = gather_b
        conn_b_in, conn_b_out = "_src", "_dst"
    else:
        range_b = tile_window(starts_b, {0: (at_k, tile_k), 1: (at_j, tile_n)})
        bounds_b = [f"{expr(dim_k_b)} - {at_k}", f"{expr(dim_n)} - {at_j}"]
        load_b = masked_copy(expander, "load_b", (tile_k, tile_n), "_b", range_b, bounds_b)
        conn_b_in, conn_b_out = CopyLibraryNode.INPUT_CONNECTOR_NAME, CopyLibraryNode.OUTPUT_CONNECTOR_NAME
    range_c = tile_window(starts_c, {0: (at_i, tile_m), 1: (at_j, tile_n)})
    bounds_c = [f"{expr(sizes_c[0])} - {at_i}", f"{expr(sizes_c[1])} - {at_j}"]

    mma = as_block(TileMMA("mma", widths=(tile_m, tile_k, tile_n), alpha=1, beta=1))
    expander.body.add_node(mma)
    subset_a = full_tile(expander, reg_a)
    subset_b = full_tile(expander, reg_b)
    tile_a = expander.read(reg_a)
    tile_b = expander.read(reg_b)
    expander.path(expander.read("_a"), entry, k_entry, load_a, name="_a", subset=range_a, dst_conn=conn_a_in)
    expander.path(load_a, tile_a, name=reg_a, subset=subset_a, src_conn=conn_a_out)
    expander.path(expander.read("_b"), entry, k_entry, load_b, name="_b", subset=range_b, dst_conn=conn_b_in)
    expander.path(load_b, tile_b, name=reg_b, subset=subset_b, src_conn=conn_b_out)
    expander.path(tile_a, mma, name=reg_a, subset=subset_a, dst_conn="_a")
    expander.path(tile_b, mma, name=reg_b, subset=subset_b, dst_conn="_b")
    expander.path(acc_in, k_entry, mma, name=reg_acc, subset=subset_acc, dst_conn="_cin")
    expander.path(mma, k_exit, acc_out, name=reg_acc, subset=subset_acc, src_conn="_c")

    current, current_subset = acc_out, subset_acc
    if not is_one(node.alpha):
        expander.declare(alpha_text)
        reg_scaled = expander.tile("tile_scaled", (tile_m, tile_n), dtype)
        subset_scaled = full_tile(expander, reg_scaled)
        scale = as_block(TileBinop("scale", widths=(tile_m, tile_n), op="*", kind_b=SYMBOL, expr_b=alpha_text))
        expander.body.add_node(scale)
        scaled = expander.read(reg_scaled)
        expander.path(acc_out, scale, name=reg_acc, subset=subset_acc, dst_conn="_a")
        expander.path(scale, scaled, name=reg_scaled, subset=subset_scaled, src_conn="_c")
        current, current_subset = scaled, subset_scaled
    if use_beta:
        expander.declare(beta_text)
        reg_old = expander.tile("tile_old", (tile_m, tile_n), dtype)
        reg_out = expander.tile("tile_out", (tile_m, tile_n), dtype)
        subset_old = full_tile(expander, reg_old)
        subset_out = full_tile(expander, reg_out)
        load_c = masked_copy(expander, "load_c", (tile_m, tile_n), "_c", range_c, bounds_c)
        expander.path(
            expander.read("_c"), entry, load_c, name="_c", subset=range_c, dst_conn=CopyLibraryNode.INPUT_CONNECTOR_NAME
        )
        old = expander.read(reg_old)
        expander.path(load_c, old, name=reg_old, subset=subset_old, src_conn=CopyLibraryNode.OUTPUT_CONNECTOR_NAME)
        if is_one(node.beta):
            reg_weighted, weighted_subset, weighted = reg_old, subset_old, old
        else:
            reg_weighted = expander.tile("tile_weighted", (tile_m, tile_n), dtype)
            weighted_subset = full_tile(expander, reg_weighted)
            weigh = as_block(TileBinop("weigh", widths=(tile_m, tile_n), op="*", kind_b=SYMBOL, expr_b=beta_text))
            expander.body.add_node(weigh)
            weighted = expander.read(reg_weighted)
            expander.path(old, weigh, name=reg_old, subset=subset_old, dst_conn="_a")
            expander.path(
                weigh,
                weighted,
                name=reg_weighted,
                subset=weighted_subset,
                src_conn="_c",
            )
        add = as_block(TileBinop("add", widths=(tile_m, tile_n), op="+"))
        expander.body.add_node(add)
        out = expander.read(reg_out)
        expander.path(current, add, name=current.data, subset=current_subset, dst_conn="_a")
        expander.path(weighted, add, name=reg_weighted, subset=weighted_subset, dst_conn="_b")
        expander.path(add, out, name=reg_out, subset=subset_out, src_conn="_c")
        current, current_subset = out, subset_out
    store = masked_copy(expander, "store", (tile_m, tile_n), "_c", range_c, bounds_c)
    expander.path(
        current, store, name=current.data, subset=current_subset, dst_conn=CopyLibraryNode.INPUT_CONNECTOR_NAME
    )
    expander.path(
        store,
        exit_node,
        expander.write("_c"),
        name="_c",
        subset=range_c,
        src_conn=CopyLibraryNode.OUTPUT_CONNECTOR_NAME,
    )
    return expander.inner


def build_batched(node: BatchedMatMul, state: SDFGState, sdfg: SDFG) -> SDFG:
    """Expand a stack of matrix products into tiles: one program per batch element and output tile."""
    in_edges, out_edges = input_edges(node, state), output_edges(node, state)
    if set(node.in_connectors) - {"_a", "_b"}:
        refuse(node, f"connectors {sorted(node.in_connectors)} are not a plain product")
    edge_a = take(node, state, sdfg, in_edges, out_edges, "_a")
    edge_b = take(node, state, sdfg, in_edges, out_edges, "_b")
    edge_c = take(node, state, sdfg, in_edges, out_edges, "_c")
    dtype = uniform_dtype(node, sdfg, [(edge_a, "_a"), (edge_b, "_b"), (edge_c, "_c")])
    if node.vector_rank(state) != 2:
        refuse(node, "not a stack of matrix products")
    sizes_a = least_rank(node, edge_a, "_a", 3)
    sizes_c = least_rank(node, edge_c, "_c", 3)
    dims_b = edge_b.data.subset.dims()
    if edge_b.data.subset.num_elements() == 1:
        refuse(node, "_b is not a rank 2 or higher operand")
    if dims_b not in (2, len(sizes_a)) or len(sizes_c) != len(sizes_a):
        refuse(node, "not a stack of matrix products")
    if node.transA:
        dim_m, dim_k_a = sizes_a[-1], sizes_a[-2]
    else:
        dim_m, dim_k_a = sizes_a[-2], sizes_a[-1]
    if dims_b == 2:
        sizes_b = exact_rank(node, edge_b, "_b", 2)
        dim_k_b, dim_n = (sizes_b[1], sizes_b[0]) if node.transB else (sizes_b[0], sizes_b[1])
    else:
        sizes_b = least_rank(node, edge_b, "_b", 3)
        if len(sizes_b) != len(sizes_a):
            refuse(node, "not a stack of matrix products")
        if node.transB:
            dim_k_b, dim_n = sizes_b[-1], sizes_b[-2]
        else:
            dim_k_b, dim_n = sizes_b[-2], sizes_b[-1]
    if str(dim_m) != str(sizes_c[-2]) or str(dim_n) != str(sizes_c[-1]):
        refuse(node, "the output does not match the product")
    for batch_dim, (size_a, size_c) in enumerate(zip(sizes_a[:-2], sizes_c[:-2])):
        if str(size_a) != str(size_c):
            refuse(node, f"batch dim {batch_dim} differs between the operands")
    if dims_b > 2:
        for batch_dim, (size_a, size_b) in enumerate(zip(sizes_a[:-2], sizes_b[:-2])):
            if str(size_a) != str(size_b):
                refuse(node, f"batch dim {batch_dim} differs between the operands")
    starts_a = window_starts(edge_a)
    starts_b = window_starts(edge_b)
    starts_c = window_starts(edge_c)
    use_beta = not is_zero(node.beta)
    alpha_text = scalar_text(node, node.alpha)
    beta_text = scalar_text(node, node.beta)
    tile_m, tile_n, tile_k = PRODUCT_TILES[dtype]

    expander = Expander(node, state, sdfg)
    expander.mirror("_a", edge_a)
    expander.mirror("_b", edge_b)
    expander.mirror("_c", edge_c)
    batch = len(sizes_a) - 2
    at_i, at_j, at_k, *at_batch = expander.names(
        "tile_i", "tile_j", "tile_k", *(f"tile_b{dim}" for dim in range(batch))
    )
    reg_a = expander.tile("tile_a", (tile_m, tile_k), dtype)
    reg_b = expander.tile("tile_b", (tile_k, tile_n), dtype)
    reg_acc = expander.tile("tile_acc", (tile_m, tile_n), dtype)
    ranges = {at: f"0:{expr(size)}" for at, size in zip(at_batch, sizes_a)}
    ranges[at_i] = f"0:{expr(sizes_c[-2])}:{tile_m}"
    ranges[at_j] = f"0:{expr(sizes_c[-1])}:{tile_n}"
    entry, exit_node = expander.gpu_map("batched", ranges)
    iota = as_block(TileIota("zero", widths=(tile_m, tile_n), expr="0.0"))
    expander.body.add_node(iota)
    subset_acc = full_tile(expander, reg_acc)
    acc_in = expander.read(reg_acc)
    acc_out = expander.write(reg_acc)
    expander.path(iota, acc_in, name=reg_acc, subset=subset_acc, src_conn="_dst")
    expander.order(entry, iota)
    k_entry, k_exit = expander.seq_map("batched_k", {at_k: f"0:{expr(dim_k_a)}:{tile_k}"})

    mapping_a = {dim: (at_batch[dim], 1) for dim in range(batch)}
    if node.transA:
        mapping_a.update({batch: (at_k, tile_k), batch + 1: (at_i, tile_m)})
        bounds_a = [f"{expr(dim_m)} - {at_i}", f"{expr(dim_k_a)} - {at_k}"]
        src_a = [batch + 1, batch]
        gather_a = as_block(
            TileGather(
                "gather_a",
                widths=(tile_m, tile_k),
                src_dims=src_a,
                dim_strides=[starts_a[src_a[0]][1], starts_a[src_a[1]][1]],
            )
        )
        gather_a.lane_bounds = bounds_a
        expander.declare(*bounds_a)
        expander.body.add_node(gather_a)
        load_a = gather_a
        range_a = tile_window(starts_a, mapping_a)
        conn_a_in, conn_a_out = "_src", "_dst"
    else:
        mapping_a.update({batch: (at_i, tile_m), batch + 1: (at_k, tile_k)})
        bounds_a = [f"{expr(dim_m)} - {at_i}", f"{expr(dim_k_a)} - {at_k}"]
        range_a = tile_window(starts_a, mapping_a)
        load_a = masked_copy(expander, "load_a", (tile_m, tile_k), "_a", range_a, bounds_a)
        conn_a_in, conn_a_out = CopyLibraryNode.INPUT_CONNECTOR_NAME, CopyLibraryNode.OUTPUT_CONNECTOR_NAME
    if dims_b == 2:
        if node.transB:
            mapping_b = {0: (at_j, tile_n), 1: (at_k, tile_k)}
            bounds_b = [f"{expr(dim_k_b)} - {at_k}", f"{expr(dim_n)} - {at_j}"]
        else:
            mapping_b = {0: (at_k, tile_k), 1: (at_j, tile_n)}
            bounds_b = [f"{expr(dim_k_b)} - {at_k}", f"{expr(dim_n)} - {at_j}"]
    else:
        mapping_b = {dim: (at_batch[dim], 1) for dim in range(batch)}
        if node.transB:
            mapping_b.update({batch: (at_j, tile_n), batch + 1: (at_k, tile_k)})
            bounds_b = [f"{expr(dim_k_b)} - {at_k}", f"{expr(dim_n)} - {at_j}"]
        else:
            mapping_b.update({batch: (at_k, tile_k), batch + 1: (at_j, tile_n)})
            bounds_b = [f"{expr(dim_k_b)} - {at_k}", f"{expr(dim_n)} - {at_j}"]
    use_gather_b = (dims_b == 2 and node.transB) or (dims_b > 2 and node.transB)
    if use_gather_b:
        src_b = [dims_b - 1, dims_b - 2] if dims_b == 2 else [batch + 1, batch]
        gather_b = as_block(
            TileGather(
                "gather_b",
                widths=(tile_k, tile_n),
                src_dims=src_b,
                dim_strides=[starts_b[src_b[0]][1], starts_b[src_b[1]][1]],
            )
        )
        gather_b.lane_bounds = bounds_b
        expander.declare(*bounds_b)
        expander.body.add_node(gather_b)
        load_b = gather_b
        conn_b_in, conn_b_out = "_src", "_dst"
    else:
        load_b = None
        conn_b_in, conn_b_out = CopyLibraryNode.INPUT_CONNECTOR_NAME, CopyLibraryNode.OUTPUT_CONNECTOR_NAME
    mapping_c = {dim: (at_batch[dim], 1) for dim in range(batch)}
    mapping_c.update({batch: (at_i, tile_m), batch + 1: (at_j, tile_n)})
    bounds_c = [f"{expr(sizes_c[-2])} - {at_i}", f"{expr(sizes_c[-1])} - {at_j}"]
    range_b = tile_window(starts_b, mapping_b)
    range_c = tile_window(starts_c, mapping_c)

    if load_b is None:
        load_b = masked_copy(expander, "load_b", (tile_k, tile_n), "_b", range_b, bounds_b)
    mma = as_block(TileMMA("mma", widths=(tile_m, tile_k, tile_n), alpha=1, beta=1))
    expander.body.add_node(mma)
    subset_a = full_tile(expander, reg_a)
    subset_b = full_tile(expander, reg_b)
    tile_a = expander.read(reg_a)
    tile_b = expander.read(reg_b)
    expander.path(expander.read("_a"), entry, k_entry, load_a, name="_a", subset=range_a, dst_conn=conn_a_in)
    expander.path(load_a, tile_a, name=reg_a, subset=subset_a, src_conn=conn_a_out)
    expander.path(expander.read("_b"), entry, k_entry, load_b, name="_b", subset=range_b, dst_conn=conn_b_in)
    expander.path(load_b, tile_b, name=reg_b, subset=subset_b, src_conn=conn_b_out)
    expander.path(tile_a, mma, name=reg_a, subset=subset_a, dst_conn="_a")
    expander.path(tile_b, mma, name=reg_b, subset=subset_b, dst_conn="_b")
    expander.path(acc_in, k_entry, mma, name=reg_acc, subset=subset_acc, dst_conn="_cin")
    expander.path(mma, k_exit, acc_out, name=reg_acc, subset=subset_acc, src_conn="_c")

    current, current_subset = acc_out, subset_acc
    if not is_one(node.alpha):
        expander.declare(alpha_text)
        reg_scaled = expander.tile("tile_scaled", (tile_m, tile_n), dtype)
        subset_scaled = full_tile(expander, reg_scaled)
        scale = as_block(TileBinop("scale", widths=(tile_m, tile_n), op="*", kind_b=SYMBOL, expr_b=alpha_text))
        expander.body.add_node(scale)
        scaled = expander.read(reg_scaled)
        expander.path(acc_out, scale, name=reg_acc, subset=subset_acc, dst_conn="_a")
        expander.path(scale, scaled, name=reg_scaled, subset=subset_scaled, src_conn="_c")
        current, current_subset = scaled, subset_scaled
    if use_beta:
        expander.declare(beta_text)
        reg_old = expander.tile("tile_old", (tile_m, tile_n), dtype)
        reg_out = expander.tile("tile_out", (tile_m, tile_n), dtype)
        subset_old = full_tile(expander, reg_old)
        subset_out = full_tile(expander, reg_out)
        load_c = masked_copy(expander, "load_c", (tile_m, tile_n), "_c", range_c, bounds_c)
        expander.path(
            expander.read("_c"), entry, load_c, name="_c", subset=range_c, dst_conn=CopyLibraryNode.INPUT_CONNECTOR_NAME
        )
        old = expander.read(reg_old)
        expander.path(load_c, old, name=reg_old, subset=subset_old, src_conn=CopyLibraryNode.OUTPUT_CONNECTOR_NAME)
        if is_one(node.beta):
            reg_weighted, weighted_subset, weighted = reg_old, subset_old, old
        else:
            reg_weighted = expander.tile("tile_weighted", (tile_m, tile_n), dtype)
            weighted_subset = full_tile(expander, reg_weighted)
            weigh = as_block(TileBinop("weigh", widths=(tile_m, tile_n), op="*", kind_b=SYMBOL, expr_b=beta_text))
            expander.body.add_node(weigh)
            weighted = expander.read(reg_weighted)
            expander.path(old, weigh, name=reg_old, subset=subset_old, dst_conn="_a")
            expander.path(
                weigh,
                weighted,
                name=reg_weighted,
                subset=weighted_subset,
                src_conn="_c",
            )
        add = as_block(TileBinop("add", widths=(tile_m, tile_n), op="+"))
        expander.body.add_node(add)
        out = expander.read(reg_out)
        expander.path(current, add, name=current.data, subset=current_subset, dst_conn="_a")
        expander.path(weighted, add, name=reg_weighted, subset=weighted_subset, dst_conn="_b")
        expander.path(add, out, name=reg_out, subset=subset_out, src_conn="_c")
        current, current_subset = out, subset_out
    store = masked_copy(expander, "store", (tile_m, tile_n), "_c", range_c, bounds_c)
    expander.path(
        current, store, name=current.data, subset=current_subset, dst_conn=CopyLibraryNode.INPUT_CONNECTOR_NAME
    )
    expander.path(
        store,
        exit_node,
        expander.write("_c"),
        name="_c",
        subset=range_c,
        src_conn=CopyLibraryNode.OUTPUT_CONNECTOR_NAME,
    )
    return expander.inner


def build_gemv(node: Gemv, state: SDFGState, sdfg: SDFG) -> SDFG:
    """Expand ``y = alpha * A @ x + beta * y`` into tiles: one program per rows tile, streaming ``K``."""
    in_edges, out_edges = input_edges(node, state), output_edges(node, state)
    edge_a = take(node, state, sdfg, in_edges, out_edges, "_A")
    edge_x = take(node, state, sdfg, in_edges, out_edges, "_x")
    edge_y = take(node, state, sdfg, in_edges, out_edges, "_y")
    dtype = uniform_dtype(node, sdfg, [(edge_a, "_A"), (edge_x, "_x"), (edge_y, "_y")])
    sizes_a = exact_rank(node, edge_a, "_A", 2)
    exact_rank(node, edge_x, "_x", 1)
    exact_rank(node, edge_y, "_y", 1)
    has_y_in = "_y" in in_edges
    if has_y_in and (in_edges["_y"].data.data != edge_y.data.data or in_edges["_y"].data.subset != edge_y.data.subset):
        refuse(node, "beta scales an array other than the output")
    if has_y_in and is_zero(node.beta):
        refuse(node, "a beta of zero with a wired _y input runs as CuPy")
    if node.transA:
        dim_m, dim_k = sizes_a[1], sizes_a[0]
    else:
        dim_m, dim_k = sizes_a[0], sizes_a[1]
    starts_a = window_starts(edge_a)
    starts_x = window_starts(edge_x)
    starts_y = window_starts(edge_y)
    use_beta = has_y_in and not is_zero(node.beta)
    alpha_text = scalar_text(node, node.alpha)
    beta_text = scalar_text(node, node.beta)
    tile_k = PRODUCT_TILES[dtype][2]
    tile_m = GEMV_TILE

    expander = Expander(node, state, sdfg)
    expander.mirror("_A", edge_a)
    expander.mirror("_x", edge_x)
    expander.mirror("_y", edge_y)
    at_i, at_k = expander.names("tile_i", "tile_k")
    reg_a = expander.tile("tile_a", (tile_m, tile_k), dtype)
    reg_acc = expander.tile("tile_acc", (tile_m,), dtype)
    reg_gx = expander.tile("tile_gx", (tile_m, tile_k), dtype)
    reg_mul = expander.tile("tile_mul", (tile_m, tile_k), dtype)
    reg_partial = expander.tile("tile_partial", (tile_m,), dtype)
    entry, exit_node = expander.gpu_map("gemv", {at_i: f"0:{expr(dim_m)}:{tile_m}"})
    iota = as_block(TileIota("zero", widths=(tile_m,), expr="0.0"))
    expander.body.add_node(iota)
    subset_acc = full_tile(expander, reg_acc)
    acc_in = expander.read(reg_acc)
    acc_out = expander.write(reg_acc)
    expander.path(iota, acc_in, name=reg_acc, subset=subset_acc, src_conn="_dst")
    expander.order(entry, iota)
    k_entry, k_exit = expander.seq_map("gemv_k", {at_k: f"0:{expr(dim_k)}:{tile_k}"})

    range_x = tile_window(starts_x, {0: (at_k, tile_k)})
    range_y = tile_window(starts_y, {0: (at_i, tile_m)})
    bounds_y = [f"{expr(dim_m)} - {at_i}"]
    if node.transA:
        range_a = tile_window(starts_a, {0: (at_k, tile_k), 1: (at_i, tile_m)})
        bounds_a = [f"{expr(dim_m)} - {at_i}", f"{expr(dim_k)} - {at_k}"]
        gather_a = as_block(
            TileGather(
                "gather_a",
                widths=(tile_m, tile_k),
                src_dims=[1, 0],
                dim_strides=[starts_a[1][1], starts_a[0][1]],
            )
        )
        gather_a.lane_bounds = bounds_a
        expander.declare(*bounds_a)
        expander.body.add_node(gather_a)
        load_a = gather_a
        conn_a_in, conn_a_out = "_src", "_dst"
    else:
        range_a = tile_window(starts_a, {0: (at_i, tile_m), 1: (at_k, tile_k)})
        bounds_a = [f"{expr(dim_m)} - {at_i}", f"{expr(dim_k)} - {at_k}"]
        load_a = masked_copy(expander, "load_a", (tile_m, tile_k), "_A", range_a, bounds_a)
        conn_a_in, conn_a_out = CopyLibraryNode.INPUT_CONNECTOR_NAME, CopyLibraryNode.OUTPUT_CONNECTOR_NAME
    gather = as_block(TileGather("gather_x", widths=(tile_m, tile_k), src_dims=[0, 0], dim_strides=[0, starts_x[0][1]]))
    gather.lane_bounds = [str(tile_m), f"{expr(dim_k)} - {at_k}"]
    expander.declare(gather.lane_bounds[0], gather.lane_bounds[1])
    expander.body.add_node(gather)
    subset_a = full_tile(expander, reg_a)
    subset_gx = full_tile(expander, reg_gx)
    subset_mul = full_tile(expander, reg_mul)
    subset_partial = full_tile(expander, reg_partial)
    tile_a = expander.read(reg_a)
    tile_gx = expander.read(reg_gx)
    tile_mul = expander.read(reg_mul)
    tile_partial = expander.read(reg_partial)
    expander.path(expander.read("_A"), entry, k_entry, load_a, name="_A", subset=range_a, dst_conn=conn_a_in)
    expander.path(load_a, tile_a, name=reg_a, subset=subset_a, src_conn=conn_a_out)
    expander.path(expander.read("_x"), entry, k_entry, gather, name="_x", subset=range_x, dst_conn="_src")
    expander.path(gather, tile_gx, name=reg_gx, subset=subset_gx, src_conn="_dst")
    mul = as_block(TileBinop("mul", widths=(tile_m, tile_k), op="*"))
    expander.body.add_node(mul)
    expander.path(tile_a, mul, name=reg_a, subset=subset_a, dst_conn="_a")
    expander.path(tile_gx, mul, name=reg_gx, subset=subset_gx, dst_conn="_b")
    expander.path(mul, tile_mul, name=reg_mul, subset=subset_mul, src_conn="_c")
    fold = as_block(TileReduce("fold", widths=(tile_m, tile_k), op="+", axis=1))
    expander.body.add_node(fold)
    expander.path(tile_mul, fold, name=reg_mul, subset=subset_mul, dst_conn="_src")
    expander.path(fold, tile_partial, name=reg_partial, subset=subset_partial, src_conn="_dst")
    combine = as_block(TileBinop("combine", widths=(tile_m,), op="+"))
    expander.body.add_node(combine)
    expander.path(acc_in, k_entry, combine, name=reg_acc, subset=subset_acc, dst_conn="_a")
    expander.path(tile_partial, combine, name=reg_partial, subset=subset_partial, dst_conn="_b")
    expander.path(combine, k_exit, acc_out, name=reg_acc, subset=subset_acc, src_conn="_c")

    current, current_subset = acc_out, subset_acc
    if not is_one(node.alpha):
        expander.declare(alpha_text)
        reg_scaled = expander.tile("tile_scaled", (tile_m,), dtype)
        subset_scaled = full_tile(expander, reg_scaled)
        scale = as_block(TileBinop("scale", widths=(tile_m,), op="*", kind_b=SYMBOL, expr_b=alpha_text))
        expander.body.add_node(scale)
        scaled = expander.read(reg_scaled)
        expander.path(acc_out, scale, name=reg_acc, subset=subset_acc, dst_conn="_a")
        expander.path(scale, scaled, name=reg_scaled, subset=subset_scaled, src_conn="_c")
        current, current_subset = scaled, subset_scaled
    if use_beta:
        expander.declare(beta_text)
        reg_old = expander.tile("tile_old", (tile_m,), dtype)
        reg_out = expander.tile("tile_out", (tile_m,), dtype)
        subset_old = full_tile(expander, reg_old)
        subset_out = full_tile(expander, reg_out)
        load_y = masked_copy(expander, "load_y", (tile_m,), "_y", range_y, bounds_y)
        expander.path(
            expander.read("_y"), entry, load_y, name="_y", subset=range_y, dst_conn=CopyLibraryNode.INPUT_CONNECTOR_NAME
        )
        old = expander.read(reg_old)
        expander.path(load_y, old, name=reg_old, subset=subset_old, src_conn=CopyLibraryNode.OUTPUT_CONNECTOR_NAME)
        if is_one(node.beta):
            weighted_subset, weighted = subset_old, old
        else:
            reg_weighted = expander.tile("tile_weighted", (tile_m,), dtype)
            weighted_subset = full_tile(expander, reg_weighted)
            weigh = as_block(TileBinop("weigh", widths=(tile_m,), op="*", kind_b=SYMBOL, expr_b=beta_text))
            expander.body.add_node(weigh)
            weighted = expander.read(reg_weighted)
            expander.path(old, weigh, name=reg_old, subset=subset_old, dst_conn="_a")
            expander.path(
                weigh,
                weighted,
                name=reg_weighted,
                subset=weighted_subset,
                src_conn="_c",
            )
        add = as_block(TileBinop("add", widths=(tile_m,), op="+"))
        expander.body.add_node(add)
        out = expander.read(reg_out)
        expander.path(current, add, name=current.data, subset=current_subset, dst_conn="_a")
        expander.path(weighted, add, name=weighted.data, subset=weighted_subset, dst_conn="_b")
        expander.path(add, out, name=reg_out, subset=subset_out, src_conn="_c")
        current, current_subset = out, subset_out
    store = masked_copy(expander, "store", (tile_m,), "_y", range_y, bounds_y)
    expander.path(
        current, store, name=current.data, subset=current_subset, dst_conn=CopyLibraryNode.INPUT_CONNECTOR_NAME
    )
    expander.path(
        store,
        exit_node,
        expander.write("_y"),
        name="_y",
        subset=range_y,
        src_conn=CopyLibraryNode.OUTPUT_CONNECTOR_NAME,
    )
    return expander.inner


def build_dot(node: Dot, state: SDFGState, sdfg: SDFG) -> SDFG:
    """Expand ``out[0] = x . y`` into tiles: one program streaming the vectors in chunks, folding into a scalar."""
    in_edges, out_edges = input_edges(node, state), output_edges(node, state)
    edge_x = take(node, state, sdfg, in_edges, out_edges, "_x")
    edge_y = take(node, state, sdfg, in_edges, out_edges, "_y")
    edge_r = take(node, state, sdfg, in_edges, out_edges, "_result")
    dtype = uniform_dtype(node, sdfg, [(edge_x, "_x"), (edge_y, "_y"), (edge_r, "_result")])
    sizes_x = exact_rank(node, edge_x, "_x", 1)
    sizes_y = exact_rank(node, edge_y, "_y", 1)
    if str(sizes_x[0]) != str(sizes_y[0]):
        refuse(node, "the vectors have different lengths")
    if edge_r.data.subset.dims() != 1 or edge_r.data.subset.num_elements() != 1:
        refuse(node, "an array result runs as CuPy")
    if node.conjugate:
        refuse(node, "a conjugate dot runs as CuPy")
    starts_x = window_starts(edge_x)
    starts_y = window_starts(edge_y)
    starts_r = window_starts(edge_r)
    dim_n = sizes_x[0]

    expander = Expander(node, state, sdfg)
    expander.mirror("_x", edge_x)
    expander.mirror("_y", edge_y)
    expander.mirror("_result", edge_r)
    at_p, at_c = expander.names("tile_p", "tile_c")
    reg_x = expander.tile("tile_x", (DOT_CHUNK,), dtype)
    reg_y = expander.tile("tile_y", (DOT_CHUNK,), dtype)
    reg_mul = expander.tile("tile_mul", (DOT_CHUNK,), dtype)
    reg_part = expander.tile("tile_part", (1,), dtype)
    reg_acc = expander.tile("tile_acc", (1,), dtype)
    entry, exit_node = expander.gpu_map("dot", {at_p: "0:1"})
    iota = as_block(TileIota("zero", widths=(1,), expr="0.0"))
    expander.body.add_node(iota)
    subset_acc = full_tile(expander, reg_acc)
    acc_in = expander.read(reg_acc)
    acc_out = expander.write(reg_acc)
    expander.path(iota, acc_in, name=reg_acc, subset=subset_acc, src_conn="_dst")
    expander.order(entry, iota)
    c_entry, c_exit = expander.seq_map("dot_c", {at_c: f"0:{expr(dim_n)}:{DOT_CHUNK}"})
    range_x = tile_window(starts_x, {0: (at_c, DOT_CHUNK)})
    range_y = tile_window(starts_y, {0: (at_c, DOT_CHUNK)})
    bounds = [f"{expr(dim_n)} - {at_c}"]
    load_x = masked_copy(expander, "load_x", (DOT_CHUNK,), "_x", range_x, bounds)
    load_y = masked_copy(expander, "load_y", (DOT_CHUNK,), "_y", range_y, bounds)
    expander.path(
        expander.read("_x"),
        entry,
        c_entry,
        load_x,
        name="_x",
        subset=range_x,
        dst_conn=CopyLibraryNode.INPUT_CONNECTOR_NAME,
    )
    expander.path(
        expander.read("_y"),
        entry,
        c_entry,
        load_y,
        name="_y",
        subset=range_y,
        dst_conn=CopyLibraryNode.INPUT_CONNECTOR_NAME,
    )
    subset_x = full_tile(expander, reg_x)
    subset_y = full_tile(expander, reg_y)
    subset_mul = full_tile(expander, reg_mul)
    subset_part = full_tile(expander, reg_part)
    tile_x = expander.read(reg_x)
    tile_y = expander.read(reg_y)
    tile_mul = expander.read(reg_mul)
    tile_part = expander.read(reg_part)
    expander.path(load_x, tile_x, name=reg_x, subset=subset_x, src_conn=CopyLibraryNode.OUTPUT_CONNECTOR_NAME)
    expander.path(load_y, tile_y, name=reg_y, subset=subset_y, src_conn=CopyLibraryNode.OUTPUT_CONNECTOR_NAME)
    mul = as_block(TileBinop("mul", widths=(DOT_CHUNK,), op="*"))
    expander.body.add_node(mul)
    expander.path(tile_x, mul, name=reg_x, subset=subset_x, dst_conn="_a")
    expander.path(tile_y, mul, name=reg_y, subset=subset_y, dst_conn="_b")
    expander.path(mul, tile_mul, name=reg_mul, subset=subset_mul, src_conn="_c")
    fold = as_block(TileReduce("fold", widths=(DOT_CHUNK,), op="+", axis=None))
    expander.body.add_node(fold)
    expander.path(tile_mul, fold, name=reg_mul, subset=subset_mul, dst_conn="_src")
    expander.path(fold, tile_part, name=reg_part, subset=subset_part, src_conn="_dst")
    combine = as_block(TileBinop("combine", widths=(1,), op="+"))
    expander.body.add_node(combine)
    expander.path(acc_in, c_entry, combine, name=reg_acc, subset=subset_acc, dst_conn="_a")
    expander.path(tile_part, combine, name=reg_part, subset=subset_part, dst_conn="_b")
    expander.path(combine, c_exit, acc_out, name=reg_acc, subset=subset_acc, src_conn="_c")
    range_r = tile_window(starts_r, {})
    store = masked_copy(expander, "store", (1,), "_result", range_r, ["1"])
    expander.path(acc_out, store, name=reg_acc, subset=subset_acc, dst_conn=CopyLibraryNode.INPUT_CONNECTOR_NAME)
    expander.path(
        store,
        exit_node,
        expander.write("_result"),
        name="_result",
        subset=range_r,
        src_conn=CopyLibraryNode.OUTPUT_CONNECTOR_NAME,
    )
    return expander.inner


def build_ger(node: Ger, state: SDFGState, sdfg: SDFG) -> SDFG:
    """Expand ``res = alpha * outer(x, y) + A`` into tiles: one program per tile, no accumulation."""
    in_edges, out_edges = input_edges(node, state), output_edges(node, state)
    edge_x = take(node, state, sdfg, in_edges, out_edges, "_x")
    edge_y = take(node, state, sdfg, in_edges, out_edges, "_y")
    edge_a = take(node, state, sdfg, in_edges, out_edges, "_A")
    edge_r = take(node, state, sdfg, in_edges, out_edges, "_res")
    dtype = uniform_dtype(node, sdfg, [(edge_x, "_x"), (edge_y, "_y"), (edge_a, "_A"), (edge_r, "_res")])
    sizes_x = exact_rank(node, edge_x, "_x", 1)
    sizes_y = exact_rank(node, edge_y, "_y", 1)
    sizes_a = exact_rank(node, edge_a, "_A", 2)
    sizes_r = exact_rank(node, edge_r, "_res", 2)
    dim_m, dim_n = sizes_a
    if str(sizes_x[0]) != str(dim_m) or str(sizes_y[0]) != str(dim_n):
        refuse(node, "the vectors do not match the matrix")
    if str(sizes_r[0]) != str(dim_m) or str(sizes_r[1]) != str(dim_n):
        refuse(node, "the output does not match the matrix")
    starts_x = window_starts(edge_x)
    starts_y = window_starts(edge_y)
    starts_a = window_starts(edge_a)
    starts_r = window_starts(edge_r)
    alpha_text = scalar_text(node, node.alpha)
    tile = GER_TILE

    expander = Expander(node, state, sdfg)
    expander.mirror("_x", edge_x)
    expander.mirror("_y", edge_y)
    expander.mirror("_A", edge_a)
    expander.mirror("_res", edge_r)
    at_i, at_j = expander.names("tile_i", "tile_j")
    reg_gx = expander.tile("tile_gx", (tile, tile), dtype)
    reg_gy = expander.tile("tile_gy", (tile, tile), dtype)
    reg_a = expander.tile("tile_a", (tile, tile), dtype)
    reg_mul = expander.tile("tile_mul", (tile, tile), dtype)
    entry, exit_node = expander.gpu_map("ger", {at_i: f"0:{expr(dim_m)}:{tile}", at_j: f"0:{expr(dim_n)}:{tile}"})
    range_x = tile_window(starts_x, {0: (at_i, tile)})
    range_y = tile_window(starts_y, {0: (at_j, tile)})
    range_a = tile_window(starts_a, {0: (at_i, tile), 1: (at_j, tile)})
    range_store = tile_window(starts_r, {0: (at_i, tile), 1: (at_j, tile)})
    bounds = [f"{expr(dim_m)} - {at_i}", f"{expr(dim_n)} - {at_j}"]
    gather_x = as_block(TileGather("gather_x", widths=(tile, tile), src_dims=[0, 0], dim_strides=[starts_x[0][1], 0]))
    gather_x.lane_bounds = [bounds[0], str(tile)]
    gather_y = as_block(TileGather("gather_y", widths=(tile, tile), src_dims=[0, 0], dim_strides=[0, starts_y[0][1]]))
    gather_y.lane_bounds = [str(tile), bounds[1]]
    expander.declare(bounds[0], bounds[1])
    expander.body.add_node(gather_x)
    expander.body.add_node(gather_y)
    subset_gx = full_tile(expander, reg_gx)
    subset_gy = full_tile(expander, reg_gy)
    tile_gx = expander.read(reg_gx)
    tile_gy = expander.read(reg_gy)
    expander.path(expander.read("_x"), entry, gather_x, name="_x", subset=range_x, dst_conn="_src")
    expander.path(gather_x, tile_gx, name=reg_gx, subset=subset_gx, src_conn="_dst")
    expander.path(expander.read("_y"), entry, gather_y, name="_y", subset=range_y, dst_conn="_src")
    expander.path(gather_y, tile_gy, name=reg_gy, subset=subset_gy, src_conn="_dst")
    load_a = masked_copy(expander, "load_a", (tile, tile), "_A", range_a, bounds)
    expander.path(
        expander.read("_A"), entry, load_a, name="_A", subset=range_a, dst_conn=CopyLibraryNode.INPUT_CONNECTOR_NAME
    )
    subset_a = full_tile(expander, reg_a)
    subset_mul = full_tile(expander, reg_mul)
    tile_a = expander.read(reg_a)
    tile_mul = expander.read(reg_mul)
    expander.path(load_a, tile_a, name=reg_a, subset=subset_a, src_conn=CopyLibraryNode.OUTPUT_CONNECTOR_NAME)
    mul = as_block(TileBinop("mul", widths=(tile, tile), op="*"))
    expander.body.add_node(mul)
    expander.path(tile_gx, mul, name=reg_gx, subset=subset_gx, dst_conn="_a")
    expander.path(tile_gy, mul, name=reg_gy, subset=subset_gy, dst_conn="_b")
    expander.path(mul, tile_mul, name=reg_mul, subset=subset_mul, src_conn="_c")
    current, current_subset = tile_mul, subset_mul
    if not is_one(node.alpha):
        expander.declare(alpha_text)
        reg_scaled = expander.tile("tile_scaled", (tile, tile), dtype)
        subset_scaled = full_tile(expander, reg_scaled)
        scale = as_block(TileBinop("scale", widths=(tile, tile), op="*", kind_b=SYMBOL, expr_b=alpha_text))
        expander.body.add_node(scale)
        scaled = expander.read(reg_scaled)
        expander.path(tile_mul, scale, name=reg_mul, subset=subset_mul, dst_conn="_a")
        expander.path(scale, scaled, name=reg_scaled, subset=subset_scaled, src_conn="_c")
        current, current_subset = scaled, subset_scaled
    add = as_block(TileBinop("add", widths=(tile, tile), op="+"))
    expander.body.add_node(add)
    reg_out = expander.tile("tile_out", (tile, tile), dtype)
    subset_out = full_tile(expander, reg_out)
    out = expander.read(reg_out)
    expander.path(current, add, name=current.data, subset=current_subset, dst_conn="_a")
    expander.path(tile_a, add, name=reg_a, subset=subset_a, dst_conn="_b")
    expander.path(add, out, name=reg_out, subset=subset_out, src_conn="_c")
    store = masked_copy(expander, "store", (tile, tile), "_res", range_store, bounds)
    expander.path(out, store, name=reg_out, subset=subset_out, dst_conn=CopyLibraryNode.INPUT_CONNECTOR_NAME)
    expander.path(
        store,
        exit_node,
        expander.write("_res"),
        name="_res",
        subset=range_store,
        src_conn=CopyLibraryNode.OUTPUT_CONNECTOR_NAME,
    )
    return expander.inner


def build_axpy(node: Axpy, state: SDFGState, sdfg: SDFG) -> SDFG:
    """Expand ``res = a * x + y`` into tiles: one program per tile of elements."""
    in_edges, out_edges = input_edges(node, state), output_edges(node, state)
    edge_x = take(node, state, sdfg, in_edges, out_edges, "_x")
    edge_y = take(node, state, sdfg, in_edges, out_edges, "_y")
    edge_r = take(node, state, sdfg, in_edges, out_edges, "_res")
    dtype = uniform_dtype(node, sdfg, [(edge_x, "_x"), (edge_y, "_y"), (edge_r, "_res")])
    sizes_x = exact_rank(node, edge_x, "_x", 1)
    sizes_y = exact_rank(node, edge_y, "_y", 1)
    sizes_r = exact_rank(node, edge_r, "_res", 1)
    if str(sizes_x[0]) != str(sizes_y[0]) or str(sizes_x[0]) != str(sizes_r[0]):
        refuse(node, "the vectors have different lengths")
    starts_x = window_starts(edge_x)
    starts_y = window_starts(edge_y)
    starts_r = window_starts(edge_r)
    dim_n = sizes_x[0]
    alpha_text = scalar_text(node, node.a)
    tile = AXPY_TILE

    expander = Expander(node, state, sdfg)
    expander.mirror("_x", edge_x)
    expander.mirror("_y", edge_y)
    expander.mirror("_res", edge_r)
    (at_i,) = expander.names("tile_i")
    reg_x = expander.tile("tile_x", (tile,), dtype)
    reg_y = expander.tile("tile_y", (tile,), dtype)
    entry, exit_node = expander.gpu_map("axpy", {at_i: f"0:{expr(dim_n)}:{tile}"})
    range_x = tile_window(starts_x, {0: (at_i, tile)})
    range_y = tile_window(starts_y, {0: (at_i, tile)})
    range_store = tile_window(starts_r, {0: (at_i, tile)})
    bounds = [f"{expr(dim_n)} - {at_i}"]
    load_x = masked_copy(expander, "load_x", (tile,), "_x", range_x, bounds)
    load_y = masked_copy(expander, "load_y", (tile,), "_y", range_y, bounds)
    expander.path(
        expander.read("_x"), entry, load_x, name="_x", subset=range_x, dst_conn=CopyLibraryNode.INPUT_CONNECTOR_NAME
    )
    expander.path(
        expander.read("_y"), entry, load_y, name="_y", subset=range_y, dst_conn=CopyLibraryNode.INPUT_CONNECTOR_NAME
    )
    subset_x = full_tile(expander, reg_x)
    subset_y = full_tile(expander, reg_y)
    tile_x = expander.read(reg_x)
    tile_y = expander.read(reg_y)
    expander.path(load_x, tile_x, name=reg_x, subset=subset_x, src_conn=CopyLibraryNode.OUTPUT_CONNECTOR_NAME)
    expander.path(load_y, tile_y, name=reg_y, subset=subset_y, src_conn=CopyLibraryNode.OUTPUT_CONNECTOR_NAME)
    current, current_subset = tile_x, subset_x
    if not is_one(node.a):
        expander.declare(alpha_text)
        reg_scaled = expander.tile("tile_scaled", (tile,), dtype)
        subset_scaled = full_tile(expander, reg_scaled)
        scale = as_block(TileBinop("scale", widths=(tile,), op="*", kind_b=SYMBOL, expr_b=alpha_text))
        expander.body.add_node(scale)
        scaled = expander.read(reg_scaled)
        expander.path(tile_x, scale, name=reg_x, subset=subset_x, dst_conn="_a")
        expander.path(scale, scaled, name=reg_scaled, subset=subset_scaled, src_conn="_c")
        current, current_subset = scaled, subset_scaled
    reg_out = expander.tile("tile_out", (tile,), dtype)
    subset_out = full_tile(expander, reg_out)
    add = as_block(TileBinop("add", widths=(tile,), op="+"))
    expander.body.add_node(add)
    out = expander.read(reg_out)
    expander.path(current, add, name=current.data, subset=current_subset, dst_conn="_a")
    expander.path(tile_y, add, name=reg_y, subset=subset_y, dst_conn="_b")
    expander.path(add, out, name=reg_out, subset=subset_out, src_conn="_c")
    store = masked_copy(expander, "store", (tile,), "_res", range_store, bounds)
    expander.path(out, store, name=reg_out, subset=subset_out, dst_conn=CopyLibraryNode.INPUT_CONNECTOR_NAME)
    expander.path(
        store,
        exit_node,
        expander.write("_res"),
        name="_res",
        subset=range_store,
        src_conn=CopyLibraryNode.OUTPUT_CONNECTOR_NAME,
    )
    return expander.inner


def reduce_op(node: Reduce) -> str:
    """The tile op of the reduction ``node``: ``+``, ``*``, ``min`` or ``max``."""
    kind = REDUCTIONS.get(detect_reduction_type(node.wcr))
    if kind == "sum":
        return "+"
    if kind == "prod":
        return "*"
    if kind == "min":
        return "min"
    if kind == "max":
        return "max"
    refuse(node, f"no tile reduction for {node.wcr}")
    raise AssertionError("unreachable")


def reduce_tile_shape(sizes_in: list, kept: list[int]) -> tuple[int, ...]:
    """Power-of-two tile shape per dim, capped by known dim sizes and ``REDUCE_MAX_ELEMENTS``."""
    widths: list[int] = []
    for dim, size in enumerate(sizes_in):
        cap = REDUCE_TILE if dim in kept else REDUCE_CHUNK
        try:
            extent = int(size)
        except (TypeError, ValueError):
            extent = None
        if extent is not None and extent > 0:
            cap = min(cap, 1 << (extent - 1).bit_length())
        widths.append(cap)
    while math.prod(widths) > REDUCE_MAX_ELEMENTS:
        widest = max(range(len(widths)), key=lambda i: widths[i])
        widths[widest] //= 2
    return tuple(widths)


def build_reduce(node: Reduce, state: SDFGState, sdfg: SDFG) -> SDFG:
    """Expand a reduction over any axes into tiles: one program per kept tile, streaming the reduced dims."""
    in_edges, out_edges = input_edges(node, state), output_edges(node, state)
    edge_in = take(node, state, sdfg, in_edges, out_edges, node.INPUT_CONNECTOR_NAME)
    edge_out = take(node, state, sdfg, in_edges, out_edges, node.OUTPUT_CONNECTOR_NAME)
    dtype = uniform_dtype(node, sdfg, [(edge_in, node.INPUT_CONNECTOR_NAME), (edge_out, node.OUTPUT_CONNECTOR_NAME)])
    rank = edge_in.data.subset.dims()
    if rank < 1 or edge_in.data.subset.num_elements() == 1:
        refuse(node, f"{node.INPUT_CONNECTOR_NAME} is not a reduction operand")
    axes = tuple(range(rank)) if node.axes is None else tuple(node.axes)
    normalized: list[int] = []
    for axis in axes:
        wrapped = int(axis) % rank
        if wrapped not in normalized:
            normalized.append(wrapped)
    kept = [dim for dim in range(rank) if dim not in normalized]
    reduced = [dim for dim in range(rank) if dim in normalized]
    if not reduced:
        refuse(node, "no axes to reduce")
    if len(kept) + len(reduced) > 3:
        refuse(node, "a tile reduction covers three dims at most")
    op = reduce_op(node)
    if node.identity is None:
        refuse(node, "a reduction without an identity folds into the output in CuPy")
    if op == "*" and Config.get("compiler", "python", "tile_dialect") == "tilelang":
        refuse(node, "TileLang has no tile product reduction")
    starts_in = window_starts(edge_in)
    starts_out = window_starts(edge_out)
    sizes_in = list(edge_in.data.subset.size())
    identity = {"+": "0", "*": "1", "min": "inf", "max": "-inf"}[op]

    expander = Expander(node, state, sdfg)
    expander.mirror(node.INPUT_CONNECTOR_NAME, edge_in)
    expander.mirror(node.OUTPUT_CONNECTOR_NAME, edge_out)
    at_p, *at = expander.names("tile_p", *(f"tile_{'t' if dim in kept else 'c'}{dim}" for dim in range(len(sizes_in))))
    load_shape = reduce_tile_shape(sizes_in, kept)
    acc_shape = tuple(load_shape[dim] for dim in kept) or (1,)
    reg_load = expander.tile("tile_load", load_shape, dtype)
    ranges = {at[dim]: f"0:{expr(sizes_in[dim])}:{load_shape[dim]}" for dim in kept}
    entry, exit_node = expander.gpu_map("reduce", ranges or {at_p: "0:1"})
    chunk_ranges = {at[dim]: f"0:{expr(sizes_in[dim])}:{load_shape[dim]}" for dim in reduced}
    chunk_entry, chunk_exit = expander.seq_map("reduce_c", chunk_ranges)

    load_mapping: dict[int, tuple[str, object]] = {}
    for dim in kept:
        load_mapping[dim] = (at[dim], load_shape[dim])
    for dim in reduced:
        load_mapping[dim] = (at[dim], load_shape[dim])
    range_load = tile_window(starts_in, load_mapping)
    ordered_bounds = [f"{expr(sizes_in[dim])} - {at[dim]}" for dim in range(rank)]
    load = masked_copy(expander, "load", load_shape, node.INPUT_CONNECTOR_NAME, range_load, ordered_bounds)
    subset_load = full_tile(expander, reg_load)
    tile_load = expander.read(reg_load)
    expander.path(
        expander.read(node.INPUT_CONNECTOR_NAME),
        entry,
        chunk_entry,
        load,
        name=node.INPUT_CONNECTOR_NAME,
        subset=range_load,
        dst_conn=CopyLibraryNode.INPUT_CONNECTOR_NAME,
    )
    expander.path(load, tile_load, name=reg_load, subset=subset_load, src_conn=CopyLibraryNode.OUTPUT_CONNECTOR_NAME)

    remaining = sorted(reduced, reverse=True)
    if op == "+":
        # Every tile dialect zero-pads out-of-bounds lanes on masked loads (0 is the additive identity), so sum
        # reductions accumulate at ``load_shape`` inside the chunk loop and run the ``TileReduce`` chain once outside.
        reg_acc = expander.tile("tile_acc", load_shape, dtype)
        iota = as_block(TileIota("identity", widths=tuple(load_shape), expr=identity))
        expander.body.add_node(iota)
        expander.order(entry, iota)
        subset_acc = full_tile(expander, reg_acc)
        acc_in = expander.read(reg_acc)
        acc_out = expander.write(reg_acc)
        expander.path(iota, acc_in, name=reg_acc, subset=subset_acc, src_conn="_dst")
        combine = as_block(TileBinop("combine", widths=tuple(load_shape), op="+"))
        expander.body.add_node(combine)
        expander.path(acc_in, chunk_entry, combine, name=reg_acc, subset=subset_acc, dst_conn="_a")
        expander.path(tile_load, combine, name=reg_load, subset=subset_load, dst_conn="_b")
        expander.path(combine, chunk_exit, acc_out, name=reg_acc, subset=subset_acc, src_conn="_c")
        current, current_dims = acc_out, list(range(rank))
        for step, dim in enumerate(remaining):
            axis = current_dims.index(dim)
            shape_now = [load_shape[pos] for pos in current_dims]
            next_dims = [other for other in current_dims if other != dim]
            reg_next = expander.tile(f"tile_fold{step}", tuple(load_shape[pos] for pos in next_dims) or (1,), dtype)
            fold = as_block(TileReduce(f"fold{step}", widths=tuple(shape_now), op="+", axis=axis, has_mask=False))
            expander.body.add_node(fold)
            subset_now = full_tile(expander, current.data)
            subset_next = full_tile(expander, reg_next)
            nxt = expander.read(reg_next)
            expander.path(current, fold, name=current.data, subset=subset_now, dst_conn="_src")
            expander.path(fold, nxt, name=reg_next, subset=subset_next, src_conn="_dst")
            current, current_dims = nxt, next_dims
        if not kept:
            # Reducing the last axis yields a scalar in Triton; broadcast into a 1-wide block for the masked store.
            reg_zero = expander.tile("tile_zero_out", (1,), dtype)
            reg_packed = expander.tile("tile_out", (1,), dtype)
            zero_out = as_block(TileIota("zero_out", widths=(1,), expr="0"))
            expander.body.add_node(zero_out)
            expander.order(entry, zero_out)
            subset_zero = full_tile(expander, reg_zero)
            subset_packed = full_tile(expander, reg_packed)
            zero_node = expander.read(reg_zero)
            expander.path(zero_out, zero_node, name=reg_zero, subset=subset_zero, src_conn="_dst")
            pack = as_block(TileBinop("pack", widths=(1,), op="+"))
            expander.body.add_node(pack)
            packed = expander.read(reg_packed)
            expander.path(zero_node, pack, name=reg_zero, subset=subset_zero, dst_conn="_a")
            expander.path(current, pack, name=current.data, subset=full_tile(expander, current.data), dst_conn="_b")
            expander.path(pack, packed, name=reg_packed, subset=subset_packed, src_conn="_c")
            final_node, final_name, final_subset = packed, reg_packed, subset_packed
        else:
            final_node, final_name, final_subset = current, current.data, full_tile(expander, current.data)
    else:
        reg_mask = expander.mask_tile("tile_mask", load_shape)
        reg_acc = expander.tile("tile_acc", acc_shape, dtype)
        iota = as_block(TileIota("identity", widths=tuple(acc_shape), expr=identity))
        expander.body.add_node(iota)
        expander.order(entry, iota)
        subset_acc = full_tile(expander, reg_acc)
        acc_in = expander.read(reg_acc)
        acc_out = expander.write(reg_acc)
        expander.path(iota, acc_in, name=reg_acc, subset=subset_acc, src_conn="_dst")
        mask = as_block(
            TileMaskGen(
                "mask",
                widths=tuple(load_shape),
                iter_vars=at,
                global_ubs=[expr(sizes_in[dim]) for dim in range(rank)],
            )
        )
        expander.body.add_node(mask)
        subset_mask = full_tile(expander, reg_mask)
        tile_mask = expander.read(reg_mask)
        expander.order(chunk_entry, mask)
        expander.path(mask, tile_mask, name=reg_mask, subset=subset_mask, src_conn="_o")
        current, current_dims = tile_load, list(range(rank))
        for step, dim in enumerate(remaining):
            axis = current_dims.index(dim)
            shape_now = [load_shape[pos] for pos in current_dims]
            next_dims = [other for other in current_dims if other != dim]
            reg_next = expander.tile(f"tile_fold{step}", tuple(load_shape[pos] for pos in next_dims) or (1,), dtype)
            fold = as_block(TileReduce(f"fold{step}", widths=tuple(shape_now), op=op, axis=axis, has_mask=step == 0))
            expander.body.add_node(fold)
            subset_now = full_tile(expander, current.data)
            subset_next = full_tile(expander, reg_next)
            nxt = expander.read(reg_next)
            expander.path(current, fold, name=current.data, subset=subset_now, dst_conn="_src")
            if step == 0:
                expander.path(tile_mask, fold, name=reg_mask, subset=subset_mask, dst_conn="_mask")
            expander.path(fold, nxt, name=reg_next, subset=subset_next, src_conn="_dst")
            current, current_dims = nxt, next_dims
        combine = as_block(TileBinop("combine", widths=tuple(acc_shape), op=op))
        expander.body.add_node(combine)
        subset_current = full_tile(expander, current.data)
        expander.path(acc_in, chunk_entry, combine, name=reg_acc, subset=subset_acc, dst_conn="_a")
        expander.path(current, combine, name=current.data, subset=subset_current, dst_conn="_b")
        expander.path(combine, chunk_exit, acc_out, name=reg_acc, subset=subset_acc, src_conn="_c")
        final_node, final_name, final_subset = acc_out, reg_acc, subset_acc

    store_mapping: dict[int, tuple[str, object]] = {}
    for pos, dim in enumerate(kept):
        store_mapping[pos] = (at[dim], load_shape[dim])
    range_store = tile_window(starts_out, store_mapping)
    bounds_store = [f"{expr(sizes_in[dim])} - {at[dim]}" for dim in kept] or ["1"]
    store = masked_copy(expander, "store", acc_shape, node.OUTPUT_CONNECTOR_NAME, range_store, bounds_store)
    expander.path(
        final_node, store, name=final_name, subset=final_subset, dst_conn=CopyLibraryNode.INPUT_CONNECTOR_NAME
    )
    expander.path(
        store,
        exit_node,
        expander.write(node.OUTPUT_CONNECTOR_NAME),
        name=node.OUTPUT_CONNECTOR_NAME,
        subset=range_store,
        src_conn=CopyLibraryNode.OUTPUT_CONNECTOR_NAME,
    )
    return expander.inner


def register(node_type: type, builder: Callable[[nodes.LibraryNode, SDFGState, SDFG], SDFG]) -> None:
    """Register ``builder`` as the ``TileOps`` expansion of ``node_type``: a nested SDFG of BLOCK tile ops."""

    def expansion(node: nodes.LibraryNode, state: SDFGState, sdfg: SDFG) -> SDFG:
        """Build the nested SDFG of BLOCK tile ops the node becomes."""
        return builder(node, state, sdfg)

    name = f"Expand{node_type.__name__}{IMPLEMENTATION}"
    members = {"environments": [], "runs_inside_kernel": True, "expansion": staticmethod(expansion)}
    library.register_expansion(node_type, IMPLEMENTATION)(type(name, (ExpandTransformation,), members))


for node_class, build in (
    (Gemm, build_gemm),
    (BatchedMatMul, build_batched),
    (Gemv, build_gemv),
    (Dot, build_dot),
    (Ger, build_ger),
    (Axpy, build_axpy),
    (Reduce, build_reduce),
):
    register(node_class, build)
