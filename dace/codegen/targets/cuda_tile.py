# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""CUDA Tile C++: a ``__tile_global__`` kernel of the C++/CUDA code generator, one tile block per map iteration.

The kernel body is walked as the Python backend walks a tile kernel (:class:`~dace.codegen.python.kernel.
KernelEmitter`), which writes Python; :class:`CppKernelEmitter` turns each statement into C++ as it is written. The
dialect spells the Tile C++ API in Python a parser accepts and the emitter's transformer
qualifies structurally: ``ct.sum[0](x)`` is ``ct::sum<0>(x)``, ``ct.tile[float, ct.shape[16, 16]]`` is
``ct::tile<float, ct::shape<16, 16>>``. Tiles are
immutable values, as in Triton, and a pointer plus an offset tile is the tile of pointers ``ct::load`` reads.
"""

import ast
import collections
import contextlib
import copy
import re
from collections.abc import Iterable, Iterator

import dace.library
from dace import SDFG, dtypes
from dace.codegen import cppunparse
from dace.codegen.exceptions import CodegenError
from dace.codegen.python.kernel import Dialect, Element, KernelEmitter, is_register
from dace.sdfg import nodes
from dace.sdfg.state import SDFGState
from dace.symbolic import TileCppPrinter

#: A name the dialect spells with template arguments in brackets, ``ct::sum[0]``.
TEMPLATED = re.compile(r"\b(?:(?:ct|dace_tile)::\w+|static_cast)\[")
#: The lane of a one-element access, which Tile C++ moves as a one-lane tile.
ONE_LANE = "ct.iota[ct.tile[std.int64_t, ct.shape[1]]]()"
#: Written ahead of the tile kernels of a translation unit, once: the header, a cast that takes a scalar (a C++
#: ``static_cast``) or a tile (``element_cast``), one that makes either a tile without dims (a reduction keeps a dim of
#: 1), and the floored integer division and modulo of the scalar index expressions, which tile code cannot take from the
#: host and device ones of the DaCe runtime.
PRELUDE = """\
#ifndef DACE_TILE_PRELUDE
#define DACE_TILE_PRELUDE
#include "cuda_tile.h"
#include <type_traits>
namespace dace_tile {
template <typename T, typename X>
__tile__ inline auto cast(X x) {
    if constexpr (std::is_arithmetic_v<X>) {
        return static_cast<T>(x);
    } else {
        return cuda::tiles::element_cast<T>(x);
    }
}
template <typename T, typename X>
__tile__ inline cuda::tiles::tile<T, cuda::tiles::shape<>> element(X x) {
    if constexpr (std::is_arithmetic_v<X>) {
        return static_cast<T>(x);
    } else {
        return cuda::tiles::reshape<cuda::tiles::shape<>>(cuda::tiles::element_cast<T>(x));
    }
}
template <typename C, typename T>
__tile__ inline auto select(C condition, T value, T otherwise) {
    if constexpr (std::is_arithmetic_v<T>) {
        return condition ? value : otherwise;
    } else {
        return cuda::tiles::select(condition, value, otherwise);
    }
}
template <typename A, typename B>
__tile__ inline auto int_floor(A a, B b) {
    return a / b;
}
template <typename A, typename B>
__tile__ inline auto py_floor(A a, B b) {
    auto quotient = a / b;
    return select(a % b != 0 && ((a < 0) != (b < 0)), quotient - 1, quotient);
}
template <typename A, typename B>
__tile__ inline auto py_mod(A a, B b) {
    auto remainder = a % b;
    return select(remainder != 0 && ((remainder < 0) != (b < 0)), remainder + b, remainder);
}
template <typename A, typename B>
__tile__ inline auto c_mod(A a, B b) {
    return a % b;
}
template <typename A, typename B>
__tile__ inline auto int_ceil(A a, B b) {
    return -py_floor(-a, b);
}
}  // namespace dace_tile
#endif
"""
#: The bare helper calls a kernel body may contain, mapped to the canonical helper they name.
#: ``cppunparse`` lowers ``py_floor`` calls and ``//`` itself, so those spell the prelude too.
LEGACY_HELPER_CALLS = {
    "py_floor": "py_floor",
    "py_mod": "py_mod",
    "c_mod": "c_mod",
    "int_ceil": "int_ceil",
    "int_floor": "int_floor",
    "Mod": "py_mod",
    "PyMod": "py_mod",
    "CMod": "c_mod",
}
#: The C++ element type of each DaCe type, spelled so a Python parser takes it (``std.int64_t``).
CPP_TYPES = {
    dtypes.float32: "float",
    dtypes.float64: "double",
    dtypes.bool_: "bool",
    dtypes.int8: "std.int8_t",
    dtypes.int16: "std.int16_t",
    dtypes.int32: "std.int32_t",
    dtypes.int64: "std.int64_t",
    dtypes.uint8: "std.uint8_t",
    dtypes.uint16: "std.uint16_t",
    dtypes.uint32: "std.uint32_t",
    dtypes.uint64: "std.uint64_t",
}


def matching(text: str, start: int) -> int:
    """The index of the bracket closing the one at ``start``."""
    depth = 0
    for index in range(start, len(text)):
        depth += {"[": 1, "]": -1}.get(text[index], 0)
        if depth == 0:
            return index
    raise CodegenError(f"Python backend: unbalanced brackets in {text!r}")


def cpp(text: str) -> str:
    """C++ from the qualified Tile C++ API: template brackets, after ``cppunparse``.

    The names reaching here are already qualified (``ct::load``, ``dace_tile::py_mod``): the
    emitter's transformer spells them structurally on the parsed tree, so only the
    template-bracket mapping still fires, for the type names (``ct::tile[...]``).
    """
    found = TEMPLATED.search(text)
    while found is not None:
        close = matching(text, found.end() - 1)
        inner = text[found.end() : close]
        if inner.startswith("std::make_tuple(") and inner.endswith(")"):
            inner = inner[len("std::make_tuple(") : -1]
        text = f"{text[: found.end() - 1]}<{inner}>{text[close + 1 :]}"
        found = TEMPLATED.search(text)
    return text


def cpp_type(dtype: dtypes.typeclass) -> str:
    """The C++ element type of ``dtype``, spelled so a Python parser takes it."""
    if dtype not in CPP_TYPES:
        raise CodegenError(f"Python backend: CUDA Tile C++ takes no {dtype} elements")
    return CPP_TYPES[dtype]


class TileScopeQualifier(ast.NodeTransformer):
    """Qualify tile API and helper names in a kernel-body AST before ``cppunparse`` renders it.

    The walker spells the Tile C++ API dotted (``ct.load``) and the integer helpers bare
    (``py_mod``), which C++ reads as ``::``. This pass maps those names structurally on the parsed tree.
    Dotted API roots take ``::``, bare legacy helper calls take the ``dace_tile::`` prelude, ``%`` takes ``c_mod`` and
    ``//`` takes ``py_floor`` -- so the text ``cpp()`` sees is already qualified and only its
    template-bracket mapping still fires. Everything else (operators, comparisons, calls such as
    ``sin`` or ``decltype``) is left for ``cppunparse``.
    """

    def __init__(self, dialect: Dialect) -> None:
        self.dialect = dialect

    def qualified(self, canonical: str) -> str:
        """The CUDA Tile C++ spelling of the helper ``canonical``, read from the dialect."""
        return TileCppPrinter.qualify(self.dialect[LEGACY_HELPER_CALLS.get(canonical, canonical)])

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        self.generic_visit(node)
        if not isinstance(node.ctx, ast.Load):
            return node
        value = node.value
        if isinstance(value, ast.Name) and any(
            value.id == root or value.id.startswith(root + "::") for root in TileCppPrinter.scope_roots
        ):
            return ast.copy_location(ast.Name(id="%s::%s" % (value.id, node.attr), ctx=node.ctx), node)
        return node

    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        func = node.func
        if isinstance(func, ast.Name) and func.id in LEGACY_HELPER_CALLS:
            node.func = ast.copy_location(ast.Name(id=self.qualified(LEGACY_HELPER_CALLS[func.id]), ctx=func.ctx), func)
        return node

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.op, ast.Mod):
            # C has no ``%`` on floating point; tasklet code calls ``c_mod`` unconditionally here.
            return ast.copy_location(
                ast.Call(
                    func=ast.Name(id=self.qualified("c_mod"), ctx=ast.Load()),
                    args=[node.left, node.right],
                    keywords=[],
                ),
                node,
            )
        if isinstance(node.op, ast.FloorDiv):
            left, right = node.left, node.right
            if (
                isinstance(left, ast.Constant)
                and isinstance(left.value, int)
                and not isinstance(left.value, bool)
                and left.value >= 0
                and isinstance(right, ast.Constant)
                and isinstance(right.value, int)
                and not isinstance(right.value, bool)
                and right.value > 0
            ):
                # A nonnegative literal over a positive one: C's ``/`` agrees, as ``cppunparse`` prints.
                return ast.copy_location(ast.BinOp(left=left, op=ast.Div(), right=right), node)
            return ast.copy_location(
                ast.Call(
                    func=ast.Name(id=self.qualified("py_floor"), ctx=ast.Load()),
                    args=[left, right],
                    keywords=[],
                ),
                node,
            )
        return node


def rebound_registers(state: SDFGState, entry: nodes.MapEntry) -> dict[str, dtypes.typeclass]:
    """The one-element registers the scope of ``entry``, nested SDFGs included, binds more than once, with their types."""
    bindings: collections.Counter[str] = collections.Counter()
    types: dict[str, set[dtypes.typeclass]] = collections.defaultdict(set)

    def visit(parent: SDFGState, scope_nodes: Iterable[nodes.Node]) -> None:
        for node in scope_nodes:
            if isinstance(node, nodes.AccessNode):
                bound = [(node.data, node.desc(parent.sdfg))] * sum(
                    not e.data.is_empty() for e in parent.in_edges(node)
                )
            elif isinstance(node, nodes.NestedSDFG):
                conns = [e.dst_conn for e in parent.in_edges(node) if e.dst_conn in node.sdfg.arrays]
                bound = [(conn, node.sdfg.arrays[conn]) for conn in conns]
                for inner in node.sdfg.states():
                    visit(inner, inner.nodes())
            else:
                continue
            for name, desc in bound:
                if is_register(desc) and desc.total_size == 1:
                    bindings[name] += 1
                    types[name].add(desc.dtype)

    visit(state, state.scope_subgraph(entry, include_entry=False, include_exit=False).nodes())
    return {name: next(iter(types[name])) for name in sorted(bindings) if bindings[name] > 1 and len(types[name]) == 1}


class CppKernelEmitter(KernelEmitter):
    """Writes the kernel body in C++: each Python statement of the walker becomes one C++ statement."""

    __slots__ = ("declared", "python", "rebound")

    def __init__(self, sdfg: SDFG, dialect: Dialect) -> None:
        super().__init__(sdfg, dialect)
        #: Per open C++ block, the names it declares; a name is declared ``auto`` where it is first assigned.
        self.declared: list[set[str]] = [set()]
        #: The Python statements the body was translated from, which say what the kernel binds.
        self.python: list[ast.AST] = []
        #: The one-element registers bound more than once, with their types (:meth:`kernel`).
        self.rebound: dict[str, dtypes.typeclass] = {}

    def kernel(
        self, sdfg: SDFG, state: SDFGState, scope: dict, order: list, entry: nodes.MapEntry
    ) -> tuple[list[str], list[str]]:
        # ``auto`` takes the type of the first value. A register that starts as a C++ scalar (a seed of 0) and is bound
        # to a tile of one element next (a sum, a load) is declared a tile, which a scalar converts to but not back
        outside = {e.data.data for e in state.in_edges(entry)}
        self.rebound = {n: t for n, t in rebound_registers(state, entry).items() if n not in outside and t in CPP_TYPES}
        self.depth = 1
        for name, dtype in self.rebound.items():
            element = cpp_type(dtype).replace(".", "::")
            self.raw(f"ct::tile<{element}, ct::shape<>> {name};")
            self.declared[0].add(name)
        return super().kernel(sdfg, state, scope, order, entry)

    def raw(self, text: str) -> None:
        self.lines.append("    " * self.depth + text)

    def known(self, name: str) -> bool:
        return any(name in scope for scope in self.declared)

    def line(self, text: str) -> None:
        for part in text.split("\n"):
            tree = ast.parse(part.strip())
            self.python.append(tree)
            self.statement(tree.body[0])

    def statement(self, node: ast.stmt) -> None:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name, value = node.targets[0].id, self.expression(self.element_of(node))
            if self.known(name):
                self.raw(f"{name} = {value};")
            else:
                self.declared[-1].add(name)
                self.raw(f"auto {name} = {value};")
        elif isinstance(node, (ast.Break, ast.Continue, ast.Return)):
            self.raw(f"{type(node).__name__.lower()};")
        elif isinstance(node, ast.Pass):
            return
        elif isinstance(node, ast.Expr):
            self.raw(f"{self.expression(node.value)};")
        else:
            raise CodegenError(f"Python backend: no CUDA Tile C++ form for {ast.unparse(node)!r}")

    def element_of(self, node: ast.Assign) -> ast.expr:
        """The value ``node`` assigns, made the one-element tile a register bound more than once is declared as."""
        target = node.targets[0]
        if len(node.targets) != 1 or not isinstance(target, ast.Name) or target.id not in self.rebound:
            return node.value
        dtype = self.rebound[target.id]
        value = ast.unparse(node.value)
        return ast.parse(f"dace_tile.element[{cpp_type(dtype)}]({value})", mode="eval").body

    def qualify(self, node: ast.AST) -> ast.AST:
        """``node`` with the tile API and helper names spelled as CUDA Tile C++ takes them."""
        return TileScopeQualifier(self.dialect).visit(copy.deepcopy(node))

    def expression(self, node: ast.expr) -> str:
        return cpp(cppunparse.py2cpp(self.qualify(node), expr_semicolon=False))

    @contextlib.contextmanager
    def block(self, header: str) -> Iterator[None]:
        self.raw(f"{self.header(header)} {{")
        self.depth += 1
        self.declared.append(set())
        yield
        self.declared.pop()
        self.depth -= 1
        self.raw("}")

    def bindings(self) -> tuple[set[str], set[str]]:
        found = [n for tree in self.python for n in ast.walk(tree) if isinstance(n, ast.Name)]
        return {n.id for n in found}, {n.id for n in found if isinstance(n.ctx, ast.Store)}

    def header(self, header: str) -> str:
        """The C++ head of a block the walker opens with the Python ``header``."""
        if header not in ("else:", "while True:"):
            self.python.append(ast.parse(f"{header.removeprefix('el')}\n    pass"))
        header = header.rstrip(":")
        if header == "else":
            return "else"
        if header == "while True":
            return "while (true)"
        if header.startswith("elif "):
            return f"else if ({self.expression(ast.parse(header[5:], mode='eval').body)})"
        if header.startswith("if "):
            return f"if ({self.expression(ast.parse(header[3:], mode='eval').body)})"
        loop = ast.parse(f"{header}:\n    pass").body[0]
        if isinstance(loop, ast.For) and isinstance(loop.iter, ast.Call) and len(loop.iter.args) >= 2:
            variable = loop.target.id
            start, stop, *step = (self.expression(arg) for arg in loop.iter.args)
            step = step[0] if step else "1"
            compare = ">" if step.lstrip("(").startswith("-") else "<"
            self.declared[-1].add(variable)
            return f"for (auto {variable} = {start}; {variable} {compare} {stop}; {variable} += {step})"
        raise CodegenError(f"Python backend: no CUDA Tile C++ form for the block {header!r}")

    def statements(self, body: str) -> None:
        # A tasklet body is compound Python: cppunparse translates it whole, declaring its new locals.
        # The recorded tree stays Python (it says what the kernel binds); the translated one is qualified.
        tree = ast.parse(body)
        self.python.append(tree)
        known = dict.fromkeys(set().union(*self.declared))
        tree = copy.deepcopy(tree)
        for node in [n for n in ast.walk(tree) if isinstance(n, ast.Assign)]:
            node.value = self.element_of(node)
        for text in cppunparse.py2cpp(self.qualify(tree), defined_symbols=known).splitlines():
            self.raw(cpp(text))


class CudaTileCpp(Dialect):
    """The Tile C++ API, spelled in Python a parser accepts; the emitter qualifies it structurally."""

    module = "ct"
    functions = {
        "minimum": "ct.min",
        "maximum": "ct.max",
        "where": "ct.select",
        "Min": "ct.min",
        "Max": "ct.max",
        "Abs": "ct.abs",
        "ipow": "ct.pow",
        "py_floor": "py_floor",
        "int_ceil": "int_ceil",
        "py_mod": "py_mod",
        "c_mod": "c_mod",
    }

    @property
    def emitter_type(self) -> type[KernelEmitter]:
        return CppKernelEmitter

    def program_id(self, axis: int) -> str:
        # ``bid`` is unsigned; indices are the signed 64-bit integers of the symbols and the lane tiles
        return f"static_cast[std.int64_t](ct.bid().{'xyz'[axis]})"

    def tile_type(self, widths: list[int], dtype: dtypes.typeclass) -> str:
        return f"ct.tile[{cpp_type(dtype)}, ct.shape[{', '.join(map(str, widths))}]]"

    def lane(self, widths: list[int], dim: int) -> str:
        lanes = f"ct.iota[ct.tile[std.int64_t, ct.shape[{widths[dim]}]]]()"
        if len(widths) == 1:
            return lanes
        column = ", ".join(str(width) if k == dim else "1" for k, width in enumerate(widths))
        return f"ct.broadcast[ct.shape[{', '.join(map(str, widths))}]](ct.reshape[ct.shape[{column}]]({lanes}))"

    def index_tile(self, name: str, shape: list[int], widths: list[int]) -> str:
        # Tile C++ broadcasts no shape implicitly; the index tile keeps its 64-bit elements
        value = name
        if shape == list(widths):
            return value
        if len(shape) != len(widths):
            value = f"ct.reshape[ct.shape[{', '.join('1' for _ in widths)}]]({value})"
        return f"ct.broadcast[ct.shape[{', '.join(map(str, widths))}]]({value})"

    def lane_quotient(self, lane: str, factor: str) -> str:
        # C++ division truncates, which floors the non-negative lanes
        return f"({lane} / {factor})"

    def pointers(self, base: str, at: Element) -> str:
        """The pointer tile of ``at``; one element is a one-lane tile, since a bare pointer is no storeable tile."""
        return f"{base} + {at.flat()}" + ("" if at.tile else f" + {ONE_LANE}")

    def load(self, base: str, at: Element, mask: str | None, dtype: dtypes.typeclass) -> str:
        if not at.tile:
            return f"ct.reshape[ct.shape[()]](ct.load({self.pointers(base, at)}))"
        if mask is None:
            return f"ct.load({self.pointers(base, at)})"
        return f"ct.load_masked({self.pointers(base, at)}, {mask}, static_cast[{cpp_type(dtype)}](0))"

    def store(self, base: str, at: Element, value: str, mask: str | None) -> str:
        if not at.tile:
            value = f"ct.broadcast[ct.shape[1]]({value})"
        if mask is None:
            return f"ct.store({self.pointers(base, at)}, {value})"
        return f"ct.store_masked({self.pointers(base, at)}, {value}, {mask})"

    def cast(self, value: str, dtype: dtypes.typeclass) -> str:
        return f"dace_tile.cast[{cpp_type(dtype)}]({value})"

    def select(self, condition: str, value: str, otherwise: str) -> str:
        # Both arms are one tile type: the other arm is a tile of that type
        return f"ct.select({condition}, {value}, ct.full[decltype({value})]({otherwise}))"

    def full(self, widths: list[int], value: str, dtype: dtypes.typeclass) -> str:
        return f"ct.full[{self.tile_type(widths, dtype)}](static_cast[{cpp_type(dtype)}]({value}))"

    def dot(self, a: str, b: str) -> str:
        return f"ct.matmul({a}, {b})"

    def identity(self, op: str) -> str:
        return {"min": "INFINITY", "max": "-INFINITY"}.get(op, super().identity(op))

    def reduce(self, op: str, value: str, axis: int | None, rank: int) -> str:
        function = {"+": "sum", "*": "prod", "max": "reduce_max", "min": "reduce_min"}[op]
        # A full reduction folds the last dim first, so each fold leaves the dims before it in place
        for dim in [axis] if axis is not None else reversed(range(rank)):
            value = f"ct.{function}[{dim}]({value})"
        return value

    def scan(self, op: str, value: str) -> str:
        if op not in ("+", "*"):
            raise CodegenError(f"Python backend: CUDA Tile C++ has no tile scan with {op!r}")
        return f"ct.partial_{'sum' if op == '+' else 'prod'}[0]({value})"

    def atomic_add(self, base: str, at: Element, value: str, mask: str | None) -> str:
        function = "atomic_add" if mask is None else "atomic_add_masked"
        masked = "" if mask is None else f", {mask}"
        if not at.tile:
            value = f"ct.broadcast[ct.shape[1]]({value})"
        return f"ct.{function}[ct.memory_order.relaxed]({self.pointers(base, at)}, {value}{masked})"


@dace.library.environment
class CudaTileCppFlags:
    """The nvcc arguments of tile code (``compiler.cuda.tile_args``), which a build takes only when the CUDA
    generator writes a tile kernel into it."""

    cmake_minimum_version = None
    cmake_packages: list[str] = []
    cmake_includes: list[str] = []
    cmake_libraries: list[str] = []
    cmake_compile_flags: list[str] = []
    cmake_link_flags: list[str] = []
    cmake_files: list[str] = []
    headers: dict[str, list[str]] = {}
    state_fields: list[str] = []
    init_code = ""
    finalize_code = ""
    dependencies: list[str] = []

    @staticmethod
    def cmake_variables() -> dict[str, str]:
        return {"CMAKE_CUDA_FLAGS": "_DACE_CMAKE_EXPAND{CMAKE_CUDA_FLAGS} --enable-tile"}
