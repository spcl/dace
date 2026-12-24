# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tile kernels: a GPU map over BLOCK tile nodes, written in a tile DSL (Triton, cuTile, TileLang).

One program of the kernel runs one iteration of the map, whose parameters it recovers from its program id. The body is
walked as the host function is (:class:`~dace.codegen.python.emit.Emitter`), with three differences: a register
container is a value, not an array, so a copy rebinds it; a global array is the pointer or tensor the DSL takes and
only a tile node reads or writes it; a tile node is one statement of the :class:`Dialect`.
"""

import ast
import contextlib
import io
import itertools
import re
import textwrap
import tokenize
from collections.abc import Callable, Iterator
from collections.abc import Set as AbstractSet
from typing import NamedTuple

import numpy as np

from dace import SDFG, data, dtypes, subsets, symbolic
from dace.codegen.exceptions import CodegenError
from dace.codegen.python import CUPY_STORAGES
from dace.codegen.python.emit import Emitter, ScalarReads, c_modulo, expr, used_names
from dace.frontend.operations import detect_reduction_type
from dace.libraries.standard.nodes.copy.node import CopyLibraryNode
from dace.libraries.tileops import ops
from dace.libraries.tileops.dispatch import TileGroup
from dace.libraries.tileops.kinds import SCALAR, SYMBOL, TILE
from dace.libraries.tileops.lanes import resolve_gather_deps
from dace.libraries.tileops.nodes import (
    MaskedCopyLibraryNode,
    TileBinop,
    TileFMA,
    TileGather,
    TileIota,
    TileITE,
    TileMaskGen,
    TileMMA,
    TileReduce,
    TileScan,
    TileScatter,
    TileUnop,
)
from dace.libraries.tileops.nodes.tile_op import TileOp
from dace.libraries.tileops.ops import TYPECLASS_BY_NAME
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.sdfg import interstate_bound_names
from dace.sdfg.state import LoopRegion, SDFGState, is_read
from dace.transformation.passes.unique_names import (
    NameRenamer,
    fresh_name,
    rename_connector,
    sdfg_names,
    tasklet_locals,
)

__all__ = [
    "CPP_CAST",
    "C_TYPECLASSES",
    "Dialect",
    "Element",
    "FLOAT_CONSTANT",
    "HELPERS",
    "HELPER_ALIASES",
    "HELPER_CALL",
    "IDENTITIES",
    "INTEGER_HELPERS",
    "KERNEL_STORAGES",
    "KernelAccesses",
    "KernelEmitter",
    "LANE",
    "MASKED_NODE_TYPES",
    "MAX_GRID_AXES",
    "REDUCTIONS",
    "SCANS",
    "TileStatement",
    "accumulates",
    "code_only_sub",
    "combined",
    "element_at",
    "element_subsets",
    "global_store",
    "holds_tile_ops",
    "indexed_at_run_time",
    "is_float_literal",
    "is_host_value",
    "is_literal",
    "is_register",
    "node_has_mask",
    "per_lane",
    "register_element",
    "register_index_params",
    "scalar",
    "scope_tile_ops",
    "tile_expr",
    "tile_extent",
    "tiles",
]

#: The prelude functions SymPy prints, which a kernel calls under the dialect's own name.
HELPERS = symbolic.TILE_HELPERS
#: The integer helpers: floored and ceiled division, floored and truncating modulo.
INTEGER_HELPERS = symbolic.TILE_INTEGER_HELPERS
#: The other spellings of a helper: the C++ runtime's name of the floored division, which vectorizer bounds carry,
#: the name DaCe prints for a ``//`` it parsed (a data-dependent index, xsbench's bisection midpoint), SymPy's and
#: the frontends' names of the floored modulo, and Fortran's truncating MOD.
HELPER_ALIASES = symbolic.TILE_HELPER_ALIASES
HELPER_CALL = re.compile(rf"(?<![\w.])({'|'.join((*HELPERS, *HELPER_ALIASES))})\(")
#: The prelude's ``inf`` and ``nan``, globals a DSL kernel cannot read: it spells them as float literals.
FLOAT_CONSTANT = re.compile(r"(?<![\w.'\"])(inf|nan)(?![\w('\"])")
#: The lane index ``__l<k>`` of a per-lane expression of a tile node.
LANE = re.compile(r"__l(\d+)")
#: A C++ function-style cast, ``double(x)``: the statement casts its result to the output type anyway.
#: The axes of a kernel launch
MAX_GRID_AXES = 3
#: The dtype each sized or floating C type name spells, as ``int64_t`` does ``int64``.
C_TYPECLASSES = {
    dtype.ctype: dtype
    for dtype in TYPECLASS_BY_NAME.values()
    if dtype.ctype.endswith("_t") or dtype.ctype in ("double", "float", "bool")
} | {
    # The C base types on the LP64 targets the backend runs on
    "char": dtypes.int8,
    "short": dtypes.int16,
    "int": dtypes.int32,
    "unsigned": dtypes.uint32,
    "long": dtypes.int64,
}
CPP_CAST = re.compile(r"\b(?:double|float|bool|char|short|int|long|unsigned|u?int(?:8|16|32|64)_t|dace::\w+)\s*\(")
#: What a masked lane of a reduction contributes.
IDENTITIES = {"+": "0", "*": "1", "min": "float('inf')", "max": "float('-inf')"}
#: The dialect function of each reduction and inclusive scan over a tile.
REDUCTIONS = {"+": "sum", "*": "prod", "min": "min", "max": "max"}
SCANS = {"+": "cumsum", "*": "cumprod"}


def code_only_sub(pattern: re.Pattern, replacement: str | Callable[[re.Match], str], text: str) -> str:
    """Replace ``pattern`` by ``replacement`` only outside string literals and comments."""
    if not text or pattern.search(text) is None:
        return text
    indents = [found.group(0) for line in text.splitlines() if (found := re.match(r"[ \t]*", line)) and line.strip()]
    prefix = indents[0] if indents else ""
    for indent in indents[1:]:
        size = min(len(prefix), len(indent))
        common = 0
        while common < size and prefix[common] == indent[common]:
            common += 1
        prefix = prefix[:common]
        if not prefix:
            break
    dedented = textwrap.dedent(text)
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(dedented).readline))
    except (tokenize.TokenError, SyntaxError, IndentationError):
        return text
    offsets = [0]
    for line in dedented.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))
    shielded = (
        tokenize.STRING,
        tokenize.COMMENT,
        getattr(tokenize, "FSTRING_START", -1),
        getattr(tokenize, "FSTRING_MIDDLE", -1),
        getattr(tokenize, "FSTRING_END", -1),
        getattr(tokenize, "TSTRING_START", -1),
        getattr(tokenize, "TSTRING_MIDDLE", -1),
        getattr(tokenize, "TSTRING_END", -1),
    )
    protected: list[tuple[int, int]] = []
    for token in tokens:
        if token.type in shielded:
            (first_row, first_col), (last_row, last_col) = token.start, token.end
            if first_row - 1 < len(offsets) - 1 and last_row - 1 < len(offsets) - 1:
                protected.append((offsets[first_row - 1] + first_col, offsets[last_row - 1] + last_col))
    protected.sort()
    merged: list[tuple[int, int]] = []
    for start, end in protected:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    parts: list[str] = []
    position = 0
    for start, end in merged:
        parts.append(pattern.sub(replacement, dedented[position:start]))
        parts.append(dedented[start:end])
        position = end
    parts.append(pattern.sub(replacement, dedented[position:]))
    replaced = "".join(parts)
    if not prefix:
        return replaced
    return "\n".join(f"{prefix}{line}" if line.strip() else line for line in replaced.split("\n"))


class Element(NamedTuple):
    """The elements of a global array an access addresses: the index along each of its dims, a lane tensor along
    the dims a tile spans, and the strides of the array. A DSL that takes pointers flattens them (:meth:`flat`)."""

    indices: list[str]
    strides: list[str]
    #: Whether a lane tensor spans a dim, so the access moves a tile rather than one element.
    tile: bool = False

    def flat(self) -> str:
        return " + ".join(f"({index}) * {stride}" for index, stride in zip(self.indices, self.strides))


class Dialect:
    """What one tile DSL spells its own way. ``dialect[name]`` is the DSL's function ``name``."""

    #: The module the generated code imports, and the helpers its kernels call.
    imports = ""
    #: The decorator of a kernel function.
    decorator = ""
    #: The module whose functions ``dialect[name]`` names by default.
    module = ""
    #: The functions spelled other than ``<module>.<name>``.
    functions: dict[str, str] = {}
    #: The decorator of a device function the kernels call (the integer helpers).
    function_decorator = ""
    #: For a DSL without the integer helpers built in: its expressions over integers ``a`` and ``b`` of the floored
    #: division (``py_floor``), the floored modulo (``py_mod``) and the truncating one (``c_mod``). They become the
    #: functions of :meth:`integer_helpers`; ``int_ceil`` derives from ``py_floor``.
    integer_ops: dict[str, str] = {}
    #: The axes of a kernel launch; a map with more dims fuses the rest into the last axis.
    max_grid_axes = MAX_GRID_AXES
    #: The indentation of the kernel body: one under the ``def``, more under a launch context.
    body_depth = 1
    #: Whether a double scalar argument arrives as a single-precision one (Triton types every Python float so).
    narrows_doubles = False
    #: Whether the DSL splits a pair tile ``(widths..., 2)`` into its two parts and joins two tiles into one.
    pairs = False

    @property
    def emitter_type(self) -> type["KernelEmitter"]:
        """The walker of a kernel body; a dialect that holds tiles in buffers walks its own way."""
        return KernelEmitter

    @property
    def statement_type(self) -> type["TileStatement"]:
        """The statement a tile node is; a dialect that holds tiles in buffers writes its own."""
        return TileStatement

    def define(self, name: str, kernel: "KernelEmitter", arrays: list[str], symbols: list[str], grid: list[str]) -> str:
        """The source of the kernel function ``name`` around the body ``kernel`` wrote."""
        return "\n".join([self.decorator, f"def {name}({', '.join(arrays + symbols)}):", *kernel.lines])

    def __getitem__(self, name: str) -> str:
        if name in INTEGER_HELPERS and self.integer_ops:
            return f"tile_{name}"
        return self.functions.get(name, f"{self.module}.{name}")

    def integer_helpers(self) -> str:
        """The ``tile_*`` device functions of the integer helpers, written from :attr:`integer_ops`."""
        bodies = {**self.integer_ops, "int_ceil": "-tile_py_floor(-a, b)"}
        return "\n\n\n".join(
            f"{self.function_decorator}\ndef tile_{name}(a, b):\n    return {bodies[name]}" for name in INTEGER_HELPERS
        )

    def program_id(self, axis: int) -> str:
        raise NotImplementedError

    def lane(self, widths: list[int], dim: int) -> str:
        """The index of each lane along ``dim``, broadcast over a tile of ``widths``."""
        raise NotImplementedError

    def load(self, base: str, at: "Element", mask: str | None, dtype: dtypes.typeclass) -> str:
        """The elements ``at`` addresses of ``base``, whose elements are ``dtype``; masked lanes read 0."""
        raise NotImplementedError

    def store(self, base: str, at: "Element", value: str, mask: str | None) -> str:
        raise NotImplementedError

    def stored_array(self, line: str) -> str | None:
        """The global array a plain store ``line`` writes, when this dialect's threads must then meet at a barrier
        before one of them reads what another stored; ``None`` for any other line or dialect."""
        return None

    #: The statement after which every thread of a program sees what the others stored.
    barrier = ""

    def cast(self, value: str, dtype: dtypes.typeclass) -> str:
        raise NotImplementedError

    def select(self, condition: str, value: str, otherwise: str) -> str:
        """``value`` where ``condition`` holds, else ``otherwise``."""
        return f"{self['where']}({condition}, {value}, {otherwise})"

    def index_tile(self, name: str, shape: list[int], widths: list[int]) -> str:
        """The index tile ``name`` of ``shape``, extent 1 on the dims it does not vary over, added to lanes of
        ``widths``. It is loaded over the dims it varies on only, so it is reshaped to broadcast."""
        if len(widths) == 1 or shape == widths:
            return name
        return f"{self['reshape']}({name}, {tuple(shape)})"

    def lane_quotient(self, lane: str, factor: str) -> str:
        """The lanes ``lane`` divided by ``factor``, rounded down; lanes are never negative."""
        return f"({lane} // {factor})"

    def full(self, widths: list[int], value: str, dtype: dtypes.typeclass) -> str:
        """A tile of ``widths`` every lane of which is the scalar ``value``."""
        raise NotImplementedError

    def dot(self, a: str, b: str) -> str:
        raise NotImplementedError

    def identity(self, op: str) -> str:
        """What a masked lane contributes to a reduction with ``op``."""
        return IDENTITIES[op]

    def reduce(self, op: str, value: str, axis: int | None, rank: int) -> str:
        """``value``, a tile of ``rank`` dims, reduced with ``op`` along ``axis``, or fully."""
        return f"{self[REDUCTIONS[op]]}({value}{'' if axis is None else f', {axis}'})"

    def scan(self, op: str, value: str) -> str:
        """The inclusive scan of the one-dim tile ``value`` with ``op``."""
        if op not in SCANS:
            raise CodegenError(f"Python backend: no tile scan combines with {op!r}")
        return f"{self[SCANS[op]]}({value}, 0)"

    def atomic_add(self, base: str, at: "Element", value: str, mask: str | None) -> str:
        """Add ``value`` to the elements ``at`` addresses, atomically against the other programs."""
        raise NotImplementedError

    def atomic(self, reduction: dtypes.ReductionType):
        """The store that combines a value into global memory by ``reduction``, atomically against the other
        programs; a sum in every dialect."""
        if reduction is dtypes.ReductionType.Sum:
            return self.atomic_add
        raise CodegenError(f"Python backend: a tile kernel combines into global memory by sums only, not {reduction}")

    def launch(self, kernel: str, grid: list[str], arrays: list[str], symbols: list[str], serial: bool = False) -> str:
        raise NotImplementedError


def scope_tile_ops(state: SDFGState, entry: nodes.MapEntry) -> Iterator[TileOp]:
    """The tile nodes in the scope of ``entry``, nested SDFGs included."""
    for node in state.scope_subgraph(entry).nodes():
        if isinstance(node, TileOp):
            yield node
        elif isinstance(node, nodes.NestedSDFG):
            for nested, _ in node.sdfg.all_nodes_recursive():
                if isinstance(nested, TileOp):
                    yield nested


def tiles(begin, end, step) -> str:
    """The number of programs a map dim of this range launches."""
    return f"int_ceil({expr(end - begin + 1)}, {expr(step)})"


def tile_expr(dialect: Dialect, value) -> str:
    """A symbolic expression as tile-DSL Python, with helper names read from the dialect.

    What :func:`~dace.codegen.python.emit.expr` prints bare (``Max``, ``int_floor``, ``py_mod``)
    the kernel then maps to the dialect; this prints the dialect spelling directly, so that repair
    is a no-op for SymPy-derived text. Host-side text (the launch grid from :func:`tiles`) keeps
    the host prelude's bare names and still uses ``expr``.
    """
    return symbolic.symstr(value, dialect=dialect)


def holds_tile_ops(sdfg: SDFG, state: SDFGState, entry: nodes.MapEntry) -> bool:
    """Whether the scope of ``entry``, nested SDFGs included, holds a BLOCK tile node."""
    groups = {node.group for node in scope_tile_ops(state, entry)}
    if TileGroup.WARP in groups:
        raise CodegenError(
            "Python backend: tile kernels support BLOCK tiles, not WARP; use BLOCK or native THREAD lowering"
        )
    return TileGroup.BLOCK in groups


#: The storages of a container a tile kernel holds itself, as a value or a buffer of its own.
KERNEL_STORAGES = (dtypes.StorageType.Register, dtypes.StorageType.Default, dtypes.StorageType.GPU_Shared)


def tile_extent(extent) -> int:
    """A register tile extent; the ``ONE`` broadcast marker an index tile has on a dim it does not vary over is one."""
    return 1 if symbolic.has_one_marker(extent) else int(extent)


def is_host_value(desc: data.Data) -> bool:
    """Whether ``desc``, which enters a kernel from outside, is one element in host memory: a kernel takes it by value."""
    return desc.total_size == 1 and desc.storage not in CUPY_STORAGES


def is_register(desc: data.Data) -> bool:
    # A non-transient register is the connector of a nested SDFG that a kernel register binds (``nested``)
    return desc.storage in KERNEL_STORAGES and (desc.transient or desc.storage is dtypes.StorageType.Register)


def element_subsets(subset: subsets.Range) -> Iterator[subsets.Range]:
    """The one-element subsets of ``subset``, in row-major order."""
    sizes = subset.size()
    if any(symbolic.issymbolic(size) for size in sizes):
        raise CodegenError("Python backend: a tile kernel copies a symbolic-size slice between a global and a register")
    for index in itertools.product(*(range(int(size)) for size in sizes)):
        yield subsets.Range([(b + i * step, b + i * step, 1) for (b, _, step), i in zip(subset.ndrange(), index)])


class KernelEmitter(Emitter):
    """Writes the kernel of one tile map in a :class:`Dialect`."""

    __slots__ = ("dialect", "arrays", "values", "doubles", "unrolled", "bound", "rewritten", "iterators")

    def __init__(self, sdfg: SDFG, dialect: Dialect):
        super().__init__(sdfg)
        self.dialect = dialect
        #: The global arrays the kernel takes.
        self.arrays: set[str] = set()
        #: The host scalars the kernel reads, which it takes by value as a CUDA kernel does.
        self.values: set[str] = set()
        #: The double host scalars a dialect that narrows them as arguments takes as one-element arrays.
        self.doubles: set[str] = set()
        #: The value of each parameter of the sequential maps being unrolled.
        self.unrolled: dict[str, int] = {}
        #: The connectors and locals the tasklets of the kernel bind so far.
        self.bound: set[str] = set()
        #: The global arrays the kernel both reads and writes.
        self.rewritten: set[str] = set()
        #: The map parameters and loop iterators of the SDFG, integers that are no SDFG symbols; found once.
        self.iterators: frozenset[str] | None = None

    def line(self, text: str) -> None:
        for part in text.split("\n"):
            part = code_only_sub(FLOAT_CONSTANT, lambda m: f'float("{m[1]}")', part)
            super().line(code_only_sub(HELPER_CALL, lambda m: f"{self.dialect[HELPER_ALIASES.get(m[1], m[1])]}(", part))
            # The threads of a program run its scalar code alike, but one stores an element and another may load it:
            # a store into an array the kernel reads back is followed by a barrier (spgemm_hash's hash table)
            if self.dialect.stored_array(part) in self.rewritten:
                super().line(part[: len(part) - len(part.lstrip())] + self.dialect.barrier)

    def code(self, sdfg: SDFG, text: str) -> str:
        # A scalar is a value in a kernel; an interstate read of a global element is a load as in a tasklet body
        text = c_modulo(text)
        # A nested connector bound to a global one-element array (cp2k's ``span1``) is read bare: a load of it
        aliases = {
            name
            for name, desc in sdfg.arrays.items()
            if desc.total_size == 1 and not is_register(desc) and name not in self.values | self.doubles
        }
        if aliases & used_names(text):
            text = ast.unparse(ScalarReads(aliases).visit(ast.parse(text)))
        return self.accesses(sdfg, text)

    def assign(self, sdfg: SDFG, name: str, value: str) -> None:
        if name not in sdfg.symbols:
            super().assign(sdfg, name, value)
            return
        # At the symbol's own type: a DSL fixes a loop-carried value's type at its first assignment
        self.line(f"{name} = {self.dialect.cast(self.code(sdfg, value), sdfg.symbols[name])}")

    def accesses(
        self, sdfg: SDFG, code: str, windows: dict | None = None, written: dict[str, dtypes.typeclass] | None = None
    ) -> str:
        """``code`` with its global elements read and written by the loads and stores of the dialect; ``written`` types
        the output connectors of a tasklet body."""
        if self.iterators is None:
            self.iterators = frozenset(
                [
                    p
                    for n, parent in self.sdfg.all_nodes_recursive()
                    if isinstance(n, nodes.MapEntry)
                    for p in n.map.params
                ]
                + [
                    r.loop_variable
                    for r in self.sdfg.all_control_flow_regions(recursive=True)
                    if isinstance(r, LoopRegion) and r.loop_variable
                ]
            )
        accesses = KernelAccesses(
            sdfg, self.dialect, self.values, windows or {}, self.unrolled, self.iterators, written or {}
        )
        tree = accesses.visit(ast.parse(code))
        return ast.unparse(ast.fix_missing_locations(tree))

    def constant(self, sdfg: SDFG, name: str, value: object) -> None:
        if not isinstance(value, np.ndarray):
            super().constant(sdfg, name, value)
            return
        # A kernel builds no array; the SDFG's constants include its parents', which the kernel need not read
        texts = [n.code.as_string for n, parent in sdfg.all_nodes_recursive() if isinstance(n, nodes.Tasklet)]
        texts += [e.data.condition.as_string for e in sdfg.all_interstate_edges(recursive=True)]
        texts += [str(v) for e in sdfg.all_interstate_edges(recursive=True) for v in e.data.assignments.values()]
        if any(name in used_names(text) for text in texts) or any(
            n.data == name for n, parent in sdfg.all_nodes_recursive() if isinstance(n, nodes.AccessNode)
        ):
            raise CodegenError(f"Python backend: a tile kernel reads the constant array {name!r}")

    def allocate(self, name: str, desc: data.Data) -> None:
        if not is_register(desc):
            raise CodegenError(f"Python backend: a tile kernel cannot allocate {name!r} in {desc.storage}")
        self.allocated.add(name)

    def kernel(
        self, sdfg: SDFG, state: SDFGState, scope: dict, order: list, entry: nodes.MapEntry
    ) -> tuple[list[str], list[str]]:
        """Write the body of the kernel of the map at ``entry``; return its global arrays and its symbols."""
        written = {e.data.data for e in state.out_edges(state.exit_node(entry))}
        self.rewritten = written & {e.data.data for e in state.in_edges(entry)} - {None}
        # A nested body may read back what it writes through an output connector alone (a hash table it probes)
        for node in state.scope_subgraph(entry).nodes():
            if not isinstance(node, nodes.NestedSDFG):
                continue
            for edge in state.out_edges(node):
                if any(
                    isinstance(n, nodes.AccessNode) and n.data == edge.src_conn and is_read(parent, n)
                    for n, parent in node.sdfg.all_nodes_recursive()
                ):
                    self.rewritten.add(edge.data.data)
        for name in ({e.data.data for e in state.in_edges(entry)} | written) - {None}:
            if not is_host_value(sdfg.arrays[name]):
                self.arrays.add(name)
            elif name in written:
                raise CodegenError(f"Python backend: a tile kernel writes the host scalar {name!r}")
            elif self.dialect.narrows_doubles and sdfg.arrays[name].dtype == dtypes.float64:
                self.arrays.add(name)
                self.doubles.add(name)
            else:
                self.values.add(name)
        self.depth = self.dialect.body_depth
        # A double host scalar a register holds is read from its array once
        for name in sorted(self.doubles):
            if is_register(sdfg.arrays[name]):
                self.line(f"{name} = {self.dialect.load(name, Element(['0'], ['1']), None, dtypes.float64)}")
        # The registers of the map scope itself; a nested SDFG's states allocate their own
        scope_nodes = state.scope_subgraph(entry)
        for name in sorted({n.data for n in scope_nodes.data_nodes()} - self.allocated):
            desc = sdfg.arrays[name]
            if desc.storage is dtypes.StorageType.GPU_Global:
                # A global array, an argument or one the host allocates, the kernel reaches through an access node of
                # its body (a fused map writes and reads back an argument inside)
                self.arrays.add(name)
                continue
            if not desc.transient:
                continue
            produced = any(
                not e.data.is_empty()
                for n in scope_nodes.data_nodes()
                if n.data == name
                for e in scope_nodes.in_edges(n)
            )
            if isinstance(desc, data.Scalar) and not produced and name not in self.values:
                # Read by the scope and written by none of it: a value an earlier state of the host computed
                self.values.add(name)
            else:
                self.allocate(name, desc)
        params = list(entry.map.params)
        # A launch has a few axes: the outer map dims share the last one, the first of them fastest
        fused = self.dialect.program_id(self.dialect.max_grid_axes - 1)
        for axis, (param, (begin, end, step)) in enumerate(zip(reversed(params), reversed(entry.map.range))):
            if axis < self.dialect.max_grid_axes - 1 or len(params) <= self.dialect.max_grid_axes:
                self.line(
                    f"{param} = {tile_expr(self.dialect, begin)} + {self.dialect.program_id(axis)} * {tile_expr(self.dialect, step)}"
                )
            elif axis < len(params) - 1:
                self.line(
                    f"{param} = {tile_expr(self.dialect, begin)} + ({fused} % {tiles(begin, end, step)}) * {tile_expr(self.dialect, step)}"
                )
                fused = f"({fused} // {tiles(begin, end, step)})"
            else:
                self.line(f"{param} = {tile_expr(self.dialect, begin)} + {fused} * {tile_expr(self.dialect, step)}")
        self.scope(sdfg, state, scope, order, entry)
        names, assigned = self.bindings()
        # The grid is the map range, which a dialect may compute in the kernel
        names |= {str(s) for s in entry.map.range.free_symbols}
        # A loop iterator or an interstate assignment of the host is a scope symbol, not in ``sdfg.symbols``
        loops = {r.loop_variable for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion)}
        # So is the parameter of a host map around the kernel's map
        outer: set[str] = set()
        parent = scope[entry]
        while isinstance(parent, nodes.MapEntry):
            outer |= set(parent.map.params)
            parent = scope[parent]
        host = set(sdfg.symbols) | set(sdfg.arglist()) | interstate_bound_names(sdfg) | loops | outer
        symbols = ((names & host) - self.arrays - assigned) | self.values
        return sorted(self.arrays), sorted(symbols)

    def bindings(self) -> tuple[set[str], set[str]]:
        """The names the kernel body reads or writes, and those it assigns."""
        tree = ast.parse(textwrap.dedent("\n".join(self.lines)))
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        return names, {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}

    def scope(self, sdfg, state, scope, order, entry) -> None:
        for node in order:
            if scope[node] is entry and isinstance(node, TileOp) and node.group is not TileGroup.BLOCK:
                raise CodegenError(
                    f"Python backend: tile kernels take BLOCK tiles; {node.label!r} is {node.group.name}; "
                    "use BLOCK or native THREAD lowering"
                )
        super().scope(sdfg, state, scope, order, entry)

    def library(self, sdfg: SDFG, state: SDFGState, node: nodes.LibraryNode) -> None:
        if isinstance(node, CopyLibraryNode) and not isinstance(node, TileOp):
            # A copy the copy lowering inserted, which moves a register or one global element
            source, target = state.in_edges(node)[0].data, state.out_edges(node)[0].data
            self.move(sdfg, source.data, source.subset, target.data, target.subset, target)
            return
        if not isinstance(node, TileOp):
            raise CodegenError(f"Python backend: no tile kernel form for {type(node).__name__} {node.label!r}")
        self.dialect.statement_type(self, sdfg, state, node).emit()

    def map(self, sdfg, state, scope, order, entry) -> None:
        if entry.map.schedule in dtypes.GPU_SCHEDULES:
            raise CodegenError(f"Python backend: map {entry.map.label!r} nests a GPU schedule in a tile kernel")
        indexing = register_index_params(sdfg, state, entry)
        if not indexing:
            super().map(sdfg, state, scope, order, entry)
            return
        # A DSL tensor has no dynamic element index: the map runs once per iteration of the parameters that index a
        # register, each register element a scalar; the other parameters stay loops
        unrolled = [(p, r) for p, r in zip(entry.map.params, entry.map.range) if p in indexing]
        looped = [(p, r) for p, r in zip(entry.map.params, entry.map.range) if p not in indexing]
        try:
            ranges = [
                range(
                    symbolic.evaluate(begin, sdfg.constants),
                    symbolic.evaluate(end, sdfg.constants) + 1,
                    symbolic.evaluate(step, sdfg.constants),
                )
                for param, (begin, end, step) in unrolled
            ]
        except TypeError as error:
            raise CodegenError(
                f"Python backend: map {entry.map.label!r} indexes a register tile over a range that is not constant"
            ) from error
        for edge in state.in_edges(entry):
            if edge.dst_conn and not edge.dst_conn.startswith("IN_"):
                self.line(f"{edge.dst_conn} = {self.read(sdfg, state, edge)}")
        for values in itertools.product(*ranges):
            for param, value in zip([p for p, r in unrolled], values):
                self.unrolled[param] = int(value)
                self.line(f"{param} = {int(value)}")
            with contextlib.ExitStack() as stack:
                for param, (begin, end, step) in looped:
                    stride = "" if step == 1 else f", {tile_expr(self.dialect, step)}"
                    bounds = self.code(
                        sdfg, f"range({tile_expr(self.dialect, begin)}, {tile_expr(self.dialect, end + 1)}{stride})"
                    )
                    stack.enter_context(self.block(f"for {param} in {bounds}:"))
                self.scope(sdfg, state, scope, order, entry)
        for param in indexing:
            del self.unrolled[param]

    def element(self, name: str, desc: data.Data, subset) -> str:
        """The scalar that holds the one element ``subset`` of a register of several; else the register itself, which a
        whole-tile copy moves."""
        if desc.total_size == 1 or subset is None or subset.num_elements() != 1:
            return name
        return register_element(name, desc, [begin for begin, _, _ in subset.ndrange()], self.unrolled)

    def read(self, sdfg, state, edge) -> str:
        name, desc = edge.data.data, sdfg.arrays[edge.data.data]
        if is_register(desc):
            return self.element(name, desc, edge.data.subset)
        if name in self.values or self.is_window(sdfg, edge):
            return name
        return self.dialect.load(name, self.element_offset(desc, edge.data.subset), None, desc.dtype)

    def write(self, sdfg, edge) -> None:
        name, desc = edge.data.data, sdfg.arrays[edge.data.data]
        if self.is_window(sdfg, edge):
            return  # the body stored the window element by element
        if is_register(desc):
            target = self.element(name, desc, edge.data.subset)
            # A fold into a fresh private (``_wcr_priv``) no earlier line of the kernel assigned starts it: outside a
            # loop it runs once, so the identity it would fold into is the value itself
            assigned = re.compile(rf"\s*{re.escape(target)} = ")
            fresh = not self.loops and not any(assigned.match(text) for text in self.lines)
            folds = edge.data.wcr is not None and not fresh
            value = combined(edge.data.wcr, target, edge.src_conn) if folds else edge.src_conn
            # At the register's own type: a DSL fixes a loop-carried value's type at its first assignment
            self.line(f"{target} = {self.dialect.cast(value, desc.dtype)}")
            return
        store = global_store(self.dialect, edge.data)
        self.line(store(name, self.element_offset(desc, edge.data.subset), edge.src_conn, None))

    def element_offset(self, desc: data.Data, subset) -> Element:
        """The one element ``subset`` reads; a kernel moves a global array one element at a time
        outside tile nodes."""
        if subset.num_elements() != 1:
            raise CodegenError("Python backend: outside tile nodes a tile kernel moves one global element at a time")
        return element_at(
            desc, [self.index(tile_expr(self.dialect, begin)) for begin, _, _ in subset.ndrange()], self.dialect
        )

    def index(self, text: str) -> str:
        """An index expression with its conditionals as dialect selects: an index is pure arithmetic, and a DSL ternary
        refuses branches of two integer widths (a clamp of an int64 element to an int32 symbol)."""
        if " if " not in text:
            return text
        where = ast.parse(self.dialect["where"], mode="eval").body

        class Selects(ast.NodeTransformer):
            def visit_IfExp(self, node: ast.IfExp) -> ast.AST:
                self.generic_visit(node)
                return ast.Call(where, [node.test, node.body, node.orelse], [])

        return ast.unparse(Selects().visit(ast.parse(text, mode="eval")))

    def tasklet(self, sdfg, state, node) -> None:
        # A DSL fixes a name's type at its first binding, so a name an earlier tasklet bound before a loop and this
        # one rebinds in it at another type is a loop-carried type change: each tasklet binds names of its own
        if node.language is dtypes.Language.Python:
            names = {*node.in_connectors, *node.out_connectors, *tasklet_locals(node.code.as_string)}
            taken = self.bound | names | sdfg_names(sdfg)
            repl = {name: fresh_name(name, taken) for name in sorted(names & self.bound)}
            for old, new in repl.items():
                rename_connector(state, node, old, new)
            if repl:
                tree = NameRenamer(repl).visit(ast.parse(node.code.as_string))
                node.code = CodeBlock(ast.unparse(tree), dtypes.Language.Python)
            self.bound |= names - repl.keys() | set(repl.values())
        super().tasklet(sdfg, state, node)

    def body(self, sdfg, state, node) -> str:
        if node.language is not dtypes.Language.Python:
            raise CodegenError(f"Python backend: tasklet {node.label!r} is {node.language.name}, not Python")
        # A connector over several elements of a global array is a window the body indexes: a gather or an
        # indirection. Its subscripts are loads of the array.
        windows = {
            e.dst_conn: (e.data.data, e.data.subset, False) for e in state.in_edges(node) if self.is_window(sdfg, e)
        }
        # An output window (a complex element's two parts) is stored, or added to, element by element in the body
        windows |= {
            e.src_conn: (e.data.data, e.data.subset, accumulates(e.data))
            for e in state.out_edges(node)
            if self.is_window(sdfg, e)
        }
        # An output connector holds an element of its array: a literal it takes is of the element's type
        written = {
            e.src_conn: sdfg.arrays[e.data.data].dtype
            for e in state.out_edges(node)
            if e.src_conn is not None and not e.data.is_empty()
        }
        # An inlined connector reads its array in the body, which the kernel spells as the dialect does
        return self.accesses(sdfg, super().body(sdfg, state, node), windows, written)

    def is_window(self, sdfg, edge) -> bool:
        if (edge.dst_conn is None and edge.src_conn is None) or edge.data.is_empty():
            return False
        if edge.data.subset.num_elements() == 1:
            return False
        desc = sdfg.arrays[edge.data.data]
        return not (is_register(desc) or edge.data.data in self.values)

    def copy(self, sdfg, state, edge) -> None:
        path = state.memlet_path(edge)
        src, dst = path[0].src.data, path[-1].dst.data
        memlet = edge.data
        if src == dst and memlet.other_subset is None:
            return  # an array to itself over one subset names what the kernel already holds
        # A memlet without the other side's subset copies the whole of that array, as the host copy reads it
        src_subset = memlet.get_src_subset(edge, state) or subsets.Range.from_array(sdfg.arrays[src])
        dst_subset = memlet.get_dst_subset(edge, state) or subsets.Range.from_array(sdfg.arrays[dst])
        self.move(sdfg, src, src_subset, dst, dst_subset, memlet)

    def move(self, sdfg, src: str, src_subset, dst: str, dst_subset, memlet) -> None:
        """Copy ``src`` to ``dst``: a register rebinds, a global element or slice moves by dialect loads and stores."""
        src_desc, dst_desc = sdfg.arrays[src], sdfg.arrays[dst]
        if src == dst and src_subset == dst_subset:
            return  # an access node of the body names an array the kernel already holds
        if is_register(src_desc) != is_register(dst_desc) and src_subset.num_elements() != 1:
            # A few elements between a global array and a register (a complex element's two parts) move one by one
            for src_at, dst_at in zip(element_subsets(src_subset), element_subsets(dst_subset)):
                self.move(sdfg, src, src_at, dst, dst_at, memlet)
            return
        if is_register(dst_desc):
            dst = self.element(dst, dst_desc, dst_subset)
        if is_register(src_desc):
            src = self.element(src, src_desc, src_subset)
        if (is_register(src_desc) or src in self.values) and is_register(dst_desc):
            # A copy out of a sequential map in the kernel that resolves a conflict folds into its target
            self.line(f"{dst} = {src}" if memlet.wcr is None else f"{dst} = {combined(memlet.wcr, dst, src)}")
        elif is_register(dst_desc):
            at = self.element_offset(src_desc, src_subset)
            self.line(f"{dst} = {self.dialect.load(src, at, None, src_desc.dtype)}")
        elif is_register(src_desc):
            store = global_store(self.dialect, memlet)
            self.line(store(dst, self.element_offset(dst_desc, dst_subset), src, None))
        else:
            self.move_global(src, src_subset, dst, dst_subset, src_desc, dst_desc, memlet)

    def move_global(self, src: str, src_subset, dst: str, dst_subset, src_desc, dst_desc, memlet) -> None:
        """Copy a slice of a global array into another: a loop of element loads and stores over the dims it spans."""
        src_sizes, dst_sizes = src_subset.size(), dst_subset.size()
        src_dims = [dim for dim, size in enumerate(src_sizes) if size != 1]
        dst_dims = [dim for dim, size in enumerate(dst_sizes) if size != 1]
        if len(src_dims) != len(dst_dims):
            raise CodegenError(f"Python backend: a tile kernel copies the slice of {src!r} into one of another rank")
        src_at = [tile_expr(self.dialect, dim[0]) for dim in src_subset.ndrange()]
        dst_at = [tile_expr(self.dialect, dim[0]) for dim in dst_subset.ndrange()]
        with contextlib.ExitStack() as stack:
            for k, (src_dim, dst_dim) in enumerate(zip(src_dims, dst_dims)):
                lane = f"{dst}_copy{k}"
                stack.enter_context(self.block(f"for {lane} in range({tile_expr(self.dialect, src_sizes[src_dim])}):"))
                src_at[src_dim] += f" + {lane} * {tile_expr(self.dialect, src_subset.ndrange()[src_dim][2])}"
                dst_at[dst_dim] += f" + {lane} * {tile_expr(self.dialect, dst_subset.ndrange()[dst_dim][2])}"
            value = self.dialect.load(src, element_at(src_desc, src_at, self.dialect), None, src_desc.dtype)
            self.line(global_store(self.dialect, memlet)(dst, element_at(dst_desc, dst_at, self.dialect), value, None))

    def view(self, sdfg, state, node) -> None:
        raise CodegenError(f"Python backend: a tile kernel cannot take the view {node.data!r}")

    def binds(self, sdfg, node, edge, conn) -> bool:
        # A register output the body writes before it reads has nothing to bind in
        return not (edge.src is node and conn not in node.in_connectors and is_register(sdfg.arrays[edge.data.data]))

    def nested(self, sdfg, state, node) -> None:
        # A register is a value: the connector it binds is one too, read in if the body reads it and written back
        # after. The connector must match the outer descriptor, which a pass that privatized the register into a
        # value outside the nested SDFG may have left on the global storage it replaced.
        outputs = []
        for edge in (*state.in_edges(node), *state.out_edges(node)):
            conn = edge.dst_conn if edge.dst is node else edge.src_conn
            outer = edge.data.data
            if conn is None or edge.data.is_empty() or not (is_register(sdfg.arrays[outer]) or outer in self.values):
                continue
            node.sdfg.arrays[conn].storage = dtypes.StorageType.Register
            if edge.src is not node:
                continue
            if leaves_by_value(node, edge):
                # Every body assigns the connector its own value, which may be the outer register's name
                self.line(f"{outer}_before = {outer}")
                value = self.dialect.cast(combined(edge.data.wcr, f"{outer}_before", conn), sdfg.arrays[outer].dtype)
                outputs.append((outer, value))
            elif conn != outer:
                outputs.append((outer, conn))
        super().nested(sdfg, state, node)
        for outer, value in outputs:
            self.line(f"{outer} = {value}")


def leaves_by_value(node: nodes.NestedSDFG, edge) -> bool:
    """Whether the body of ``node`` assigns the output of ``edge`` a value the conflict resolution of ``edge`` folds. A
    body that reads the output back or resolves the conflict itself holds the fold already."""
    if edge.data.wcr is None or edge.src_conn in node.in_connectors:
        return False
    inner = [
        e
        for state in node.sdfg.states()
        for n in state.data_nodes()
        if n.data == edge.src_conn
        for e in state.all_edges(n)
        if not e.data.is_empty()
    ]
    return not any(isinstance(e.src, nodes.AccessNode) and e.src.data == edge.src_conn for e in inner) and all(
        e.data.wcr is None for e in inner
    )


def combined(wcr: str, current: str, value: str) -> str:
    """The body of the conflict resolution ``wcr`` over ``current`` and ``value``: a DSL kernel calls no lambda."""
    function = ast.parse(wcr, mode="eval").body
    if not isinstance(function, ast.Lambda) or len(function.args.args) != 2:
        raise CodegenError(f"Python backend: a tile kernel resolves a conflict by a two-argument lambda, not {wcr}")
    names = {function.args.args[0].arg: current, function.args.args[1].arg: value}

    class Bind(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.AST:
            return ast.Name(id=names.get(node.id, node.id), ctx=node.ctx)

    return f"({ast.unparse(Bind().visit(function.body))})"


def global_store(dialect: Dialect, memlet):
    """The dialect store of one element of a scalar kernel's write ``memlet``: plain, or atomic by its conflict
    resolution."""
    if memlet.wcr is None:
        return dialect.store
    return dialect.atomic(detect_reduction_type(memlet.wcr))


def accumulates(memlet) -> bool:
    """Whether ``memlet`` adds into a global array, which programs of a kernel must do atomically."""
    if memlet.wcr is None:
        return False
    if detect_reduction_type(memlet.wcr) is not dtypes.ReductionType.Sum:
        raise CodegenError(
            f"Python backend: a tile kernel accumulates into global memory by sums only, not {memlet.wcr}"
        )
    return True


def register_index_params(sdfg: SDFG, state: SDFGState, entry: nodes.MapEntry) -> set[str]:
    """The parameters of the map at ``entry`` by which its body reaches one element of a register of several."""
    params = set(entry.map.params)
    found: set[str] = set()
    for edge in state.scope_subgraph(entry).edges():
        if edge.data.is_empty() or edge.data.data not in sdfg.arrays:
            continue
        desc = sdfg.arrays[edge.data.data]
        if is_register(desc) and desc.total_size != 1:
            found |= {str(s) for s in edge.data.subset.free_symbols} & params
    return found


def indexed_at_run_time(sdfg: SDFG, name: str) -> bool:
    """Whether a memlet of ``sdfg`` or of a nested SDFG reaches ``name`` by a symbol no map binds, such as a hash slot
    a loop computes: a register takes constant or map parameter indices only."""
    params = {
        p for state in sdfg.states() for n in state.nodes() if isinstance(n, nodes.MapEntry) for p in n.map.params
    }
    for state in sdfg.states():
        for edge in state.edges():
            if edge.data.is_empty() or edge.data.data != name:
                continue
            if any(str(s) not in params for s in edge.data.subset.free_symbols):
                return True
            inner = edge.dst if isinstance(edge.dst, nodes.NestedSDFG) else edge.src
            conn = edge.dst_conn if inner is edge.dst else edge.src_conn
            if isinstance(inner, nodes.NestedSDFG) and conn is not None and indexed_at_run_time(inner.sdfg, conn):
                return True
    return False


def register_element(name: str, desc: data.Data, indices: list, unrolled: dict[str, int]) -> str:
    """The scalar that holds one element of the register ``name`` of several: every index is a constant once the
    parameters of the unrolled maps take their values."""
    flat = 0
    for index, stride, offset in zip(indices, desc.strides, desc.offset):
        value = symbolic.pystr_to_symbolic(str(index))
        value = value.subs({s: unrolled[str(s)] for s in value.free_symbols if str(s) in unrolled})
        position = symbolic.evaluate(value + offset, {}) if not value.free_symbols else None
        if position is None:
            raise CodegenError(
                f"Python backend: a kernel indexes the register tile {name!r} by {index}, not a constant"
            )
        flat += int(position) * int(symbolic.evaluate(stride, {}))
    return f"{name}_e{flat}"


def element_at(desc: data.Data, indices: list[str], dialect: Dialect) -> Element:
    """The element at ``indices`` of ``desc``, with its index offset applied."""
    shifted = [
        index if offset == 0 else f"{index} + {tile_expr(dialect, offset)}"
        for index, offset in zip(indices, desc.offset)
    ]
    return Element(shifted, [tile_expr(dialect, stride) for stride in desc.strides])


class KernelAccesses(ast.NodeTransformer):
    """A tasklet body in a kernel: a register scalar is a value, a global element is a dialect load or store."""

    def __init__(
        self,
        sdfg: SDFG,
        dialect: Dialect,
        values: AbstractSet[str] = frozenset(),
        windows: dict | None = None,
        unrolled: dict[str, int] | None = None,
        iterators: AbstractSet[str] = frozenset(),
        written: dict[str, dtypes.typeclass] | None = None,
    ):
        self.sdfg, self.dialect, self.values, self.windows = sdfg, dialect, values, windows or {}
        #: The value of each parameter of the sequential maps being unrolled.
        self.unrolled = unrolled or {}
        #: The map parameters and loop iterators, integers that are no SDFG symbols.
        self.iterators = iterators
        #: The element type of each output connector of the tasklet body.
        self.written = written or {}

    def container(self, node: ast.AST) -> tuple[str, data.Data] | None:
        if not (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)):
            return None
        if node.value.id in self.windows:
            name = self.windows[node.value.id][0]
            return name, self.sdfg.arrays[name]
        if node.value.id in self.sdfg.arrays:
            return node.value.id, self.sdfg.arrays[node.value.id]
        return None

    def offset(self, node: ast.Subscript, desc: data.Data) -> Element:
        index = node.slice
        indices = [ast.unparse(self.visit(i)) for i in (index.elts if isinstance(index, ast.Tuple) else [index])]
        if node.value.id not in self.windows:
            return element_at(desc, indices, self.dialect)
        # The window's own indices run over its dims of more than one element, each from its begin by its step
        free = iter(indices)
        at = []
        for begin, end, step in self.windows[node.value.id][1].ndrange():
            at.append(
                tile_expr(self.dialect, begin)
                if end == begin
                else f"{tile_expr(self.dialect, begin)} + ({next(free)}) * {tile_expr(self.dialect, step)}"
            )
        return element_at(desc, at, self.dialect)

    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        func = node.func
        if isinstance(func, ast.Name) and func.id == "ITE" and len(node.args) == 3:
            return ast.Call(ast.parse(self.dialect["where"], mode="eval").body, node.args, [])
        # A DSL has no truncating division: the tile printer floors where the operands prove it agrees, else refuses
        if isinstance(func, ast.Name) and func.id == "int_floor" and len(node.args) == 2:
            return ast.parse(scalar(ast.unparse(node), self.dialect), mode="eval").body
        # A tensor has no builtin extremum or abs; a DSL extremum takes two operands, so Max(a, b, c) nests
        if isinstance(func, ast.Name) and func.id in ("min", "max", "Min", "Max") and len(node.args) >= 2:
            name = ast.Name(func.id.capitalize(), ast.Load())
            folded = node.args[0]
            for argument in node.args[1:]:
                folded = ast.Call(name, [folded, argument], [])
            return folded
        if isinstance(func, ast.Name) and func.id == "abs" and len(node.args) == 1:
            return ast.Call(ast.Name("Abs", ast.Load()), node.args, [])
        # ``dace.float32(x)``, ``float32(x)`` and ``double(x)`` are the explicit conversion; a kernel has neither the
        # module nor C
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == "dace":
            dtype = TYPECLASS_BY_NAME.get(func.attr)
        elif isinstance(func, ast.Name):
            dtype = C_TYPECLASSES.get(func.id) or TYPECLASS_BY_NAME.get(func.id)
        else:
            dtype = None
        if dtype is None or len(node.args) != 1 or node.keywords:
            return node
        return ast.parse(self.dialect.cast(ast.unparse(node.args[0]), dtype), mode="eval").body

    def integral(self, node: ast.AST) -> bool:
        """Whether ``node`` is integer arithmetic: integer literals and integer symbols or containers only."""
        functions = {id(n.func) for n in ast.walk(node) if isinstance(n, ast.Call)}
        for n in ast.walk(node):
            if isinstance(n, ast.Constant) and (not isinstance(n.value, int) or isinstance(n.value, bool)):
                return False
            if isinstance(n, ast.Name) and id(n) not in functions and n.id not in self.iterators:
                desc = self.sdfg.arrays.get(n.id)
                dtype = desc.dtype if desc is not None else self.sdfg.symbols.get(n.id)
                if dtype is None or dtype not in dtypes.INTEGER_TYPES:
                    return False
        return True

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        # A power of two in integer arithmetic (a doubling loop's ``2 ** b`` bound, which SymPy may spell ``2.0 ** b``)
        # is a shift: the dialect's power is floating-point and takes no literal base
        shift = (
            isinstance(node.op, ast.Pow)
            and isinstance(node.left, ast.Constant)
            and not isinstance(node.left.value, bool)
            and node.left.value == 2
            and self.integral(node.right)
        )
        # A float literal is a double, which a DSL makes its default float against an integer (raman_fitting's
        # ``200.0 * i + 1200.0`` an fp32): it takes the double's type
        arithmetic = isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div))
        promote_left = arithmetic and is_float_literal(node.left) and self.integral(node.right)
        promote_right = arithmetic and is_float_literal(node.right) and self.integral(node.left)
        self.generic_visit(node)
        if shift:
            return ast.BinOp(ast.Constant(1), ast.LShift(), node.right)
        if promote_left:
            node.left = ast.parse(self.dialect.cast(ast.unparse(node.left), dtypes.float64), mode="eval").body
        if promote_right:
            node.right = ast.parse(self.dialect.cast(ast.unparse(node.right), dtypes.float64), mode="eval").body
        # A tensor has no ``**``: a small integer power is a product, which keeps an integer base integral; any other
        # power is the dialect's (floating-point) function
        if not isinstance(node.op, ast.Pow) or (
            isinstance(node.left, ast.Constant) and isinstance(node.right, ast.Constant)
        ):
            return node
        exponent = node.right.value if isinstance(node.right, ast.Constant) else None
        if isinstance(exponent, int) and not isinstance(exponent, bool) and 1 <= exponent <= 4:
            product = node.left
            while exponent > 1:
                product = ast.BinOp(product, ast.Mult(), node.left)
                exponent -= 1
            return product
        return ast.Call(ast.parse(self.dialect["pow"], mode="eval").body, [node.left, node.right], [])

    def element_type(self, node: ast.AST) -> dtypes.typeclass | None:
        """The type of the value ``node`` computes from array elements and registers, through nested ternaries and
        arithmetic; ``None`` where the DSL's own literal rules decide it."""
        found = self.container(node)
        if found is not None:
            return found[1].dtype
        if isinstance(node, ast.Name) and node.id in self.sdfg.arrays:
            return self.sdfg.arrays[node.id].dtype
        if isinstance(node, ast.IfExp):
            return self.element_type(node.body) or self.element_type(node.orelse)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            return self.element_type(node.operand)
        if isinstance(node, ast.BinOp):
            left, right = self.element_type(node.left), self.element_type(node.right)
            if left is not None and right is not None:
                return dtypes.result_type_of(left, right)
            typed, other = (left, node.right) if left is not None else (right, node.left)
            # A float literal against an integer is the DSL's default float, which this cannot name
            if typed is None or (typed not in dtypes.FLOAT_TYPES and is_float_literal(other)):
                return None
            return typed
        return None

    def visit_IfExp(self, node: ast.IfExp) -> ast.AST:
        # A DSL ternary takes one type on both sides: a literal side takes the type of an element on the other
        dtype = self.element_type(node)
        loads = any(isinstance(n, ast.Subscript) for n in ast.walk(node))
        self.generic_visit(node)
        if dtype is None:
            # A literal against a computed value (``0 if s + 1 == n else s + 1``): a select, which evaluates both pure
            # arms, promotes the literal as a ternary does not
            if not loads and isinstance(node.body, ast.Constant) != isinstance(node.orelse, ast.Constant):
                return ast.Call(
                    ast.parse(self.dialect["where"], mode="eval").body, [node.test, node.body, node.orelse], []
                )
            return node
        node.body, node.orelse = self.typed_arm(node.body, dtype), self.typed_arm(node.orelse, dtype)
        return node

    def typed_arm(self, arm: ast.expr, dtype: dtypes.typeclass) -> ast.expr:
        """``arm`` with its literals cast to ``dtype``, through the arms of a nested ternary (``(1e-12 if a >= 0 else
        -1e-12) if |a| < 1e-12 else a``), whose literals would otherwise take the DSL's default float type."""
        if isinstance(arm, ast.IfExp):
            arm.body, arm.orelse = self.typed_arm(arm.body, dtype), self.typed_arm(arm.orelse, dtype)
            return arm
        if isinstance(arm, ast.Constant) or (
            isinstance(arm, ast.UnaryOp) and isinstance(arm.op, ast.USub) and isinstance(arm.operand, ast.Constant)
        ):
            return ast.parse(self.dialect.cast(ast.unparse(arm), dtype), mode="eval").body
        return arm

    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        found = self.container(node)
        if found is None:
            return self.generic_visit(node)
        name, desc = found
        if name in self.values:
            return ast.Name(id=name, ctx=node.ctx)  # a host scalar the kernel takes by value
        if is_register(desc):
            if desc.total_size != 1:
                index = node.slice
                indices = [ast.unparse(i) for i in (index.elts if isinstance(index, ast.Tuple) else [index])]
                name = register_element(name, desc, indices, self.unrolled)
            return ast.Name(id=name, ctx=node.ctx)
        return ast.parse(self.dialect.load(name, self.offset(node, desc), None, desc.dtype), mode="eval").body

    def visit_Assign(self, node: ast.Assign) -> ast.AST:
        node.value = self.visit(node.value)
        found = self.container(node.targets[0]) if len(node.targets) == 1 else None
        if found is not None and is_register(found[1]) and isinstance(node.value, ast.Constant):
            # A literal takes the register's type: a DSL fixes a loop-carried value's type at its first assignment
            node.value = ast.parse(self.dialect.cast(ast.unparse(node.value), found[1].dtype), mode="eval").body
        target = node.targets[0] if len(node.targets) == 1 else None
        if isinstance(target, ast.Name) and target.id in self.written and is_literal(node.value):
            # So does one an output connector takes: a conditional write rebinds the element it preloaded
            node.value = ast.parse(
                self.dialect.cast(ast.unparse(node.value), self.written[target.id]), mode="eval"
            ).body
        if found is None or is_register(found[1]):
            node.targets = [self.visit(target) for target in node.targets]
            return node
        name, desc = found
        target = node.targets[0].value.id
        store = self.dialect.atomic_add if target in self.windows and self.windows[target][2] else self.dialect.store
        text = store(name, self.offset(node.targets[0], desc), ast.unparse(node.value), None)
        return ast.parse(text, mode="exec").body[0]


def is_literal(node: ast.AST) -> bool:
    """Whether ``node`` is a number literal, signed or not."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        node = node.operand
    return isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool)


def is_float_literal(node: ast.AST) -> bool:
    """Whether ``node`` is a float number literal, signed or not."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        node = node.operand
    return isinstance(node, ast.Constant) and isinstance(node.value, float)


def per_lane(text: str, dialect: Dialect, widths: list[int]) -> str:
    """A per-lane C++ expression of a tile node over whole tiles: lanes become lane tensors, logic becomes bitwise."""
    text = CPP_CAST.sub("(", text).replace("&&", " & ").replace("||", " | ")
    text = re.sub(r"!(?!=)", "~", text)
    return LANE.sub(lambda m: dialect.lane(widths, int(m.group(1))), text)


def scalar(text: str, dialect: Dialect) -> str:
    """A scalar expression of the symbols in scope, with dtype calls spelled by the tile dialect."""

    class Casts(ast.NodeTransformer):
        def visit_Call(self, node: ast.Call) -> ast.AST:
            self.generic_visit(node)
            # A cast is spelled by the dace type name (``int64(x)``) or the C one (``int64_t(x)``)
            if not (isinstance(node.func, ast.Name) and node.func.id in ops.CAST_OPS | C_TYPECLASSES):
                return node
            if len(node.args) != 1 or node.keywords:
                raise CodegenError(f"Python backend: invalid dtype cast {ast.unparse(node)!r}")
            value = ast.unparse(node.args[0])
            dtype = TYPECLASS_BY_NAME.get(node.func.id) or C_TYPECLASSES[node.func.id]
            return ast.parse(dialect.cast(value, dtype), mode="eval").body

    # A C++ cast of a known int or float type (``int64_t(0)``, ``int(x)``, ``dace::float64(x)``) becomes the dialect
    # cast below; any other one is dropped: the tile node types its operands itself.
    def drop_unknown(match: re.Match) -> str:
        name = match.group(0)[:-1].strip()
        if name in C_TYPECLASSES:
            return match.group(0)
        name = name.removeprefix("dace::")
        return f"{name}(" if name in TYPECLASS_BY_NAME else "("

    # Symbols are integers, so the printer spells a power of two as a shift; the cast pass then
    # gives the dialect's spelling to what is left.
    tree = ast.parse(tile_expr(dialect, symbolic.pystr_to_symbolic(CPP_CAST.sub(drop_unknown, text))), mode="eval")
    return ast.unparse(Casts().visit(tree))


#: The tile nodes that take a ``_mask`` input; every other tile node computes all its lanes.
MASKED_NODE_TYPES: tuple[type, ...] = (
    MaskedCopyLibraryNode,
    TileBinop,
    TileUnop,
    TileFMA,
    TileGather,
    TileReduce,
    TileScatter,
)


def node_has_mask(node: TileOp) -> bool:
    """Whether ``node`` masks its lanes: a node of ``MASKED_NODE_TYPES`` whose ``has_mask`` holds."""
    return isinstance(node, MASKED_NODE_TYPES) and node.has_mask


class TileStatement:
    """The statement one tile node is in a kernel."""

    __slots__ = ("emitter", "dialect", "sdfg", "state", "node", "inputs", "outputs")

    def __init__(self, emitter: KernelEmitter, sdfg: SDFG, state: SDFGState, node: TileOp):
        self.emitter, self.dialect, self.sdfg, self.state, self.node = emitter, emitter.dialect, sdfg, state, node
        self.inputs = {e.dst_conn: e for e in state.in_edges(node) if not e.data.is_empty()}
        self.outputs = {e.src_conn: e for e in state.out_edges(node) if not e.data.is_empty()}
        if self.pairs() and not self.dialect.pairs:
            raise CodegenError(f"Python backend: {node.label!r} moves a pair tile, which this tile DSL cannot split")

    def pairs(self) -> bool:
        """Whether the node reads or writes a pair tile ``(widths..., 2)``: a complex number as its two float parts."""
        shape = [*self.node.widths, 2]
        edges = [*self.inputs.values(), *self.outputs.values()]
        return any(
            is_register(self.sdfg.arrays[e.data.data]) and list(self.sdfg.arrays[e.data.data].shape) == shape
            for e in edges
        )

    def lanes(self) -> list[int]:
        """The widths of the lanes of the node; a pair tile has its two parts after them."""
        return [*self.node.widths, 2] if self.pairs() else list(self.node.widths)

    def emit(self) -> None:
        node = self.node
        if isinstance(node, MaskedCopyLibraryNode):
            self.masked_copy()
            return
        if isinstance(node, TileScatter):
            self.scatter()
            return
        if isinstance(node, TileGather):
            out, value = "_dst", self.gather()
        elif isinstance(node, (TileBinop, TileUnop, TileFMA, TileITE)):
            out, value = self.elementwise()
        elif isinstance(node, TileMaskGen):
            out, value = "_o", self.mask_gen()
        elif isinstance(node, TileIota):
            if node.extra_inputs:
                raise CodegenError(f"Python backend: {node.label!r} is an indirect iota; tile kernels take affine ones")
            out, value = "_dst", per_lane(node.expr, self.dialect, node.widths)
            if not LANE.search(node.expr):
                value = self.dialect.full(node.widths, value, self.sdfg.arrays[self.outputs[out].data.data].dtype)
        elif isinstance(node, TileReduce):
            out, value = "_dst", self.reduce()
        elif isinstance(node, TileScan):
            out, value = "_dst", self.dialect.scan(node.op, self.input("_src"))
        elif isinstance(node, TileMMA):
            out, value = "_c", self.mma()
        else:
            raise CodegenError(f"Python backend: no tile kernel form for {type(node).__name__} {node.label!r}")
        self.assign(out, value)

    def input(self, conn: str) -> str:
        name = self.inputs[conn].data.data
        if not is_register(self.sdfg.arrays[name]):
            raise CodegenError(f"Python backend: {self.node.label!r} reads the global array {name!r} as an operand")
        return name

    def assign(self, conn: str, value: str) -> None:
        edge = self.outputs[conn]
        name, desc = edge.data.data, self.sdfg.arrays[edge.data.data]
        if is_register(desc):
            self.bind(name, value)
            return
        # A node writing a global array stores its lanes; every lane of a lane-invariant output, which validation
        # requires of a one-element one, stores its one value. A broadcast gather is one (a one-lane tile's copy)
        broadcast = isinstance(self.node, TileGather) and self.node.src_kind in (SCALAR, SYMBOL)
        # A full reduction is one value: it stores (or combines into) its one element, as a scalar kernel's write does
        if isinstance(self.node, TileReduce) and self.node.axis is None and edge.data.subset.num_elements() == 1:
            store = global_store(self.dialect, edge.data)
            at = self.emitter.element_offset(desc, edge.data.subset)
            self.emitter.line(store(name, at, self.dialect.cast(value, desc.dtype), None))
            return
        if not (broadcast or isinstance(self.node, (TileBinop, TileUnop, TileFMA, TileITE))):
            raise CodegenError(f"Python backend: {self.node.label!r} writes the global array {name!r} directly")
        if edge.data.subset.num_elements() != 1:
            at = self.offsets(name, edge.data.subset)
        else:
            at = self.broadcast_element(name, edge.data.subset)
        self.write(name, at, self.dialect.cast(value, desc.dtype), accumulates(edge.data))

    def bind(self, name: str, value: str) -> None:
        """Assign the register ``name`` the value of a node."""
        self.emitter.line(f"{name} = {self.dialect.cast(value, self.sdfg.arrays[name].dtype)}")

    def operand(self, conn: str, kind: str, text: str | None) -> str:
        return f"({scalar(text, self.dialect)})" if kind == SYMBOL else self.input(conn)

    def masked(self, value: str, zero: str = "0", pair: bool = False) -> str:
        """``value``, a tile or with ``pair`` a pair tile, where the lanes are active, else ``zero``."""
        if not node_has_mask(self.node):
            return value
        return self.dialect.select(self.pair_mask() if pair else self.input("_mask"), value, zero)

    def pair_mask(self) -> str:
        """The ``_mask`` of the lanes, which both parts of a pair take."""
        return f"{self.input('_mask')}[{', '.join([':'] * len(self.node.widths))}, None]"

    def elementwise(self) -> tuple[str, str]:
        node = self.node
        values = {o.conn: self.operand(o.conn, o.kind, o.expr) for o in node.operands()}
        if isinstance(node, TileBinop):
            value, out = ops.BINARY_OPS[node.op].python.format(a=values["_a"], b=values["_b"], f=self.dialect), "_c"
        elif isinstance(node, TileUnop):
            out = "_c"
            value = (
                values["_a"]
                if node.op in ops.CAST_OPS
                else ops.UNARY_OPS[node.op].python.format(a=values["_a"], f=self.dialect)
            )
        elif isinstance(node, TileFMA):
            value, out = f"{self.dialect['fma']}({values['_a']}, {values['_b']}, {values['_c']})", "_o"
        else:
            value, out = f"{self.dialect['where']}({values['_mask']}, {values['_t']}, {values['_e']})", "_o"
        # A lane-invariant output is one value every active lane agrees on; masked lanes only consume it. A one-element
        # register holds that value, which a later broadcast splats over the lanes
        desc = self.sdfg.arrays[self.outputs[out].data.data]
        invariant = all(o.kind != TILE for o in node.operands())
        if isinstance(desc, data.Scalar) or (invariant and is_register(desc) and desc.total_size == 1):
            return out, value
        if all(o.kind != TILE for o in node.operands()):
            value = self.dialect.full(node.widths, value, self.sdfg.arrays[self.outputs[out].data.data].dtype)
        # The store of a joined pair tile masks its lanes
        return out, value if isinstance(node, TileBinop) and node.op == "pair_join" else self.masked(value)

    def lane_mask(self) -> str | None:
        """The lanes in range: ``_mask`` and the ``lane_bounds`` of a tile at the end of its map."""
        widths = self.lanes()
        terms = [
            f"({self.dialect.lane(widths, k)} < ({scalar(b, self.dialect)}))"
            for k, b in enumerate(self.node.lane_bounds)
        ]
        if node_has_mask(self.node):
            terms.append(self.pair_mask() if self.pairs() else self.input("_mask"))
        return " & ".join(terms) or None

    def offsets(self, name: str, subset) -> Element:
        """The elements of the lanes of a window ``subset`` of the global array ``name``: the dims of extent other
        than 1 are the lanes of the tile, in order. A one-wide tile dim has no such dim; its lane, always 0, is added
        to the last index for the shape."""
        desc = self.sdfg.arrays[name]
        widths, lane, indices, added = self.lanes(), 0, [], []
        for (begin, end, step), offset in zip(subset.ndrange(), desc.offset):
            index = tile_expr(self.dialect, begin + offset)
            if (end - begin + 1) != 1:
                while widths[lane] == 1 and lane + 1 < len(widths):
                    lane += 1
                index = f"{index} + {self.dialect.lane(widths, lane)}" + (
                    "" if step == 1 else f" * {tile_expr(self.dialect, step)}"
                )
                added.append(lane)
                lane += 1
            indices.append(index)
        # A pointer is a tile whenever its value is (Triton refuses a tile value through a scalar pointer), so the
        # lanes of a one-wide tile dim no window dim took are added to the last index even in a one-dim tile
        if indices:
            indices[-1] += "".join(
                f" + {self.dialect.lane(widths, d)}" for d in range(len(widths)) if widths[d] == 1 and d not in added
            )
        return Element(indices, [tile_expr(self.dialect, stride) for stride in desc.strides], tile=True)

    def masked_copy(self) -> None:
        source, target = (
            self.inputs[CopyLibraryNode.INPUT_CONNECTOR_NAME],
            self.outputs[CopyLibraryNode.OUTPUT_CONNECTOR_NAME],
        )
        src, dst = source.data.data, target.data.data
        src_register, dst_register = is_register(self.sdfg.arrays[src]), is_register(self.sdfg.arrays[dst])
        if src_register and dst_register:
            self.emitter.line(f"{dst} = {self.masked(src, pair=self.pairs())}")
        elif dst_register:
            offsets = self.offsets(src, source.data.subset)
            self.emitter.line(
                f"{dst} = {self.dialect.load(src, offsets, self.lane_mask(), self.sdfg.arrays[src].dtype)}"
            )
        else:
            subset = target.data.subset if target.data.data == dst else target.data.other_subset
            self.write(dst, self.offsets(dst, subset), src, accumulates(target.data))

    def write(self, name: str, at: Element, value: str, accumulate: bool) -> None:
        """Store the tile ``value`` to the lanes of ``at`` in the global array ``name``, or add it atomically."""
        store = self.dialect.atomic_add if accumulate else self.dialect.store
        self.emitter.line(store(name, at, value, self.lane_mask()))

    def index_tile(self, dim: int) -> str:
        name = self.input(f"_idx_{dim}")
        shape = self.sdfg.arrays[name].shape
        if resolve_gather_deps(shape, self.node.widths) is None:
            raise CodegenError(f"Python backend: {self.node.label!r} indexes with a tile of shape {shape}")
        return self.dialect.index_tile(name, [tile_extent(extent) for extent in shape], list(self.node.widths))

    def addressed(self, name: str, subset, tile_dims: list[int], replicate: list) -> Element:
        """The lanes of a gather or scatter in the global array ``name``. From the ``subset`` begin, a gather dim
        steps by its index tile, a dim a tile dim maps to by the lane times ``dim_strides``, over the replicate
        factor."""
        node, desc = self.node, self.sdfg.arrays[name]
        widths, ndim = list(node.widths), len(desc.shape)
        # Several tile dims may step along one array dim (a row value replicated over the columns of a 2-D tile)
        tile_of: dict[int, list[int]] = {}
        for d, dim in enumerate(tile_dims or range(ndim - len(widths), ndim)):
            tile_of.setdefault(dim, []).append(d)
        indices = []
        for dim, ((begin, _, _), offset) in enumerate(zip(subset.ndrange(), desc.offset)):
            index = tile_expr(self.dialect, begin + offset)
            if dim in node.gather_dims:
                index = f"{index} + {self.index_tile(dim)}"
            for d in [] if dim in node.gather_dims else tile_of.get(dim, []):
                lane = self.dialect.lane(widths, d)
                factor = symbolic.pystr_to_symbolic(replicate[d]) if replicate else 1
                if factor != 1:
                    if not (factor.is_Integer and widths[d] % int(factor) == 0):
                        raise CodegenError(f"Python backend: {node.label!r} replicates by {factor}, no divisor")
                    lane = self.dialect.lane_quotient(lane, str(factor))
                index = f"{index} + ({tile_expr(self.dialect, node.dim_strides[d])}) * {lane}"
            indices.append(index)
        return Element(indices, [tile_expr(self.dialect, stride) for stride in desc.strides], tile=True)

    def broadcast_source(self, name: str, subset, dtype: dtypes.typeclass) -> str:
        """The one element ``subset`` of ``name`` names, in every lane."""
        desc = self.sdfg.arrays[name]
        if is_register(desc):
            # A register a constant broadcast widened to a tile already holds the value in every lane
            return self.dialect.full(self.node.widths, name, dtype) if desc.total_size == 1 else name
        return self.dialect.load(name, self.broadcast_element(name, subset), None, self.sdfg.arrays[name].dtype)

    def broadcast_element(self, name: str, subset) -> Element:
        """The one element ``subset`` of the global array ``name`` names, addressed by every lane."""
        at = self.emitter.element_offset(self.sdfg.arrays[name], subset)
        lanes = " + ".join(f"0 * {self.dialect.lane(self.node.widths, d)}" for d in range(len(self.node.widths)))
        return Element([f"{at.indices[0]} + {lanes}", *at.indices[1:]], at.strides, tile=True)

    def gather(self) -> str:
        node = self.node
        dtype = self.sdfg.arrays[self.outputs["_dst"].data.data].dtype
        if node.src_kind == SYMBOL:
            return self.dialect.full(node.widths, scalar(node.src_expr, self.dialect), dtype)
        source = self.inputs["_src"]
        name = source.data.data
        if node.src_kind == SCALAR:
            return self.broadcast_source(name, source.data.subset, dtype)
        if is_register(self.sdfg.arrays[name]):
            raise CodegenError(f"Python backend: {node.label!r} gathers from the register tile {name!r}")
        at = self.addressed(name, source.data.subset, node.src_dims, node.replicate_factor_per_dim)
        return self.dialect.load(name, at, self.lane_mask(), self.sdfg.arrays[name].dtype)

    def scatter(self) -> None:
        node, target = self.node, self.outputs["_dst"]
        name = target.data.data
        if is_register(self.sdfg.arrays[name]):
            raise CodegenError(f"Python backend: {node.label!r} scatters into the register tile {name!r}")
        dtype = self.sdfg.arrays[name].dtype
        if node.src_kind == SYMBOL:
            value = self.dialect.full(node.widths, scalar(node.src_expr, self.dialect), dtype)
        elif node.src_kind == SCALAR:
            value = self.broadcast_source(self.inputs["_src"].data.data, self.inputs["_src"].data.subset, dtype)
        else:
            value = self.input("_src")
        if node.wcr is not None and detect_reduction_type(node.wcr) is not dtypes.ReductionType.Sum:
            raise CodegenError(f"Python backend: {node.label!r} accumulates into global memory by sums only")
        subset = target.data.subset if target.data.data == name else target.data.other_subset
        at = self.addressed(name, subset, node.dst_dims, [])
        self.write(name, at, value, node.wcr is not None or accumulates(target.data))

    def mask_gen(self) -> str:
        node, lanes = self.node, []
        for k, (var, bound) in enumerate(zip(node.iter_vars, node.global_ubs)):
            lanes.append(
                f"(({scalar(var, self.dialect)}) + {self.dialect.lane(node.widths, k)} < ({scalar(bound, self.dialect)}))"
            )
        return " & ".join(lanes)

    def reduce(self) -> str:
        node = self.node
        if node.op not in REDUCTIONS:
            raise CodegenError(f"Python backend: no tile reduction combines with {node.op!r}")
        source = self.masked(self.input("_src"), self.dialect.identity(node.op))
        return self.dialect.reduce(node.op, source, node.axis, len(node.widths))

    def mma(self) -> str:
        node = self.node
        value = f"({node.alpha}) * {self.dialect.dot(self.input('_a'), self.input('_b'))}"
        if "_cin" in self.inputs:
            value += f" + ({node.beta}) * {self.input('_cin')}"
        return value
