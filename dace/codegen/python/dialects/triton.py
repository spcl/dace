# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Triton: a kernel takes pointers, a tile is a ``tl.tensor`` over ``tl.arange`` lanes."""

import ast
import re

from dace import dtypes
from dace.codegen.python.kernel import Dialect, Element, KernelEmitter
from dace.transformation.passes.unique_names import fresh_name

#: A plain store statement and the array it writes; an atomic is ordered by itself.
STORE_INTO = re.compile(r"\s*tl\.store\((\w+) ")

#: Imported by the generated module: Triton, its math library, the kernel spellings of the SymPy helpers and the
#: pointer a CuPy array passes as (Triton takes any object with ``data_ptr()`` and a ``dtype``).
IMPORTS = """\
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def tile_int_floor(a, b):
    return (a - ((a % b) + b) % b) // b


@triton.jit
def tile_int_ceil(a, b):
    return -tile_int_floor(-a, b)


@triton.jit
def tile_py_mod(a, b):
    return ((a % b) + b) % b


@triton.jit
def tile_c_mod(a, b):
    return a % b


@triton.jit
def tile_abort():
    tl.device_assert(False, "an assumption of the program does not hold")


@triton.jit
def tile_multiply(a, b):
    return a * b


@triton.jit
def tile_maximum(a, b):
    return tl.maximum(a, b)


@triton.jit
def tile_minimum(a, b):
    return tl.minimum(a, b)


@triton.jit
def tile_pow(a, b):
    # libdevice.pow takes one type; a Python float exponent is float32
    return libdevice.pow(a, tl.cast(b, a.dtype))


class TritonPointer:
    __slots__ = ("array", "pointer", "dtype")

    def __init__(self, array):
        # The array stays alive with its pointer: a temporary copy would hand its memory to the next one
        self.array, self.pointer, self.dtype = array, array.data.ptr, array.dtype

    def data_ptr(self):
        return self.pointer


def triton_scalar(value):
    return value.item() if isinstance(value, np.generic) else value
"""


def is_constant(text: str) -> bool:
    """Whether ``text`` is a number literal."""
    try:
        return isinstance(ast.literal_eval(text), (int, float))
    except (ValueError, SyntaxError):
        return False


#: The locals of the argument binder ``triton.jit`` generates for a kernel, bound before it reads the arguments: a
#: kernel parameter of such a name arrives as the binder's own value (``params`` as a dict).
BINDER_LOCALS = frozenset({"params", "specialization", "options", "backend", "specialize_impl"})


class Triton(Dialect):
    imports = IMPORTS
    decorator = "@triton.jit"
    narrows_doubles = True
    pairs = True
    # Only the first launch axis takes more than 65535 programs; the map dims share it
    max_grid_axes = 1
    module = "tl"

    def define(self, name: str, kernel: KernelEmitter, arrays: list[str], symbols: list[str], grid: list[str]) -> str:
        # A parameter the binder shadows takes another name and is rebound to its own first
        shadowed = [p for p in arrays + symbols if p in BINDER_LOCALS]
        if not shadowed:
            return super().define(name, kernel, arrays, symbols, grid)
        taken = set(arrays + symbols)
        alias = {p: fresh_name(f"{p}_arg", taken) for p in shadowed}
        parameters = [alias.get(p, p) for p in arrays + symbols]
        rebinds = [f"{' ' * 4 * self.body_depth}{p} = {alias[p]}" for p in shadowed]
        return "\n".join([self.decorator, f"def {name}({', '.join(parameters)}):", *rebinds, *kernel.lines])

    functions = {
        "int_floor": "tile_int_floor",
        "int_ceil": "tile_int_ceil",
        "py_mod": "tile_py_mod",
        "c_mod": "tile_c_mod",
        "abort": "tile_abort",
        "Min": "tl.minimum",
        "Max": "tl.maximum",
        "Abs": "tl.abs",
        "ipow": "libdevice.pow",
        "pow": "tile_pow",
        "fmod": "libdevice.fmod",
        "atan2": "libdevice.atan2",
        **{name: f"libdevice.{name}" for name in ("tan", "asin", "acos", "atan", "sinh", "cosh", "tanh")},
    }

    def program_id(self, axis: int) -> str:
        return f"tl.program_id({axis})"

    def lane(self, widths: list[int], dim: int) -> str:
        lanes = f"tl.arange(0, {widths[dim]})"
        if len(widths) == 1:
            return lanes
        return f"{lanes}[{', '.join(':' if k == dim else 'None' for k in range(len(widths)))}]"

    def load(self, base: str, at: Element, mask: str | None, dtype: dtypes.typeclass) -> str:
        pointers = f"{base} + {at.flat()}"
        return f"tl.load({pointers})" if mask is None else f"tl.load({pointers}, mask={mask}, other=0)"

    barrier = "tl.debug_barrier()"

    def stored_array(self, line: str) -> str | None:
        found = STORE_INTO.match(line)
        return found[1] if found else None

    def store(self, base: str, at: Element, value: str, mask: str | None) -> str:
        masked = "" if mask is None else f", mask={mask}"
        return f"tl.store({base} + {at.flat()}, {value}{masked})"

    def cast_type(self, dtype: dtypes.typeclass) -> str:
        return f"tl.{ {dtypes.bool_: 'int1'}.get(dtype, dtype.to_string()) }"

    def cast(self, value: str, dtype: dtypes.typeclass) -> str:
        if dtype == dtypes.float64 and is_constant(value) and isinstance(ast.literal_eval(value), float):
            # A float literal is a constexpr, which ``tl.cast`` makes an fp32 first: 1e-12 would arrive as 9.99999996e-13
            return f"tl.full([], {value}, tl.float64)"
        return f"tl.cast({value}, {self.cast_type(dtype)})"

    def full(self, widths: list[int], value: str, dtype: dtypes.typeclass) -> str:
        if is_constant(value):
            return f"tl.full({list(widths)}, {value}, {self.cast_type(dtype)})"
        if dtype == dtypes.bool_:
            # A condition computed from tiles is a tile already, which ``tl.full`` refuses (fv3_dycore): an or with
            # false lanes broadcasts a scalar and a tile alike
            return f"(tl.zeros({list(widths)}, tl.int1) | ({value}))"
        # A lane-invariant value computed from tiles is a tile already, which ``tl.full`` refuses; a sum with zeros
        # broadcasts a scalar and a tile alike
        return f"tl.cast({value} + tl.zeros({list(widths)}, {self.cast_type(dtype)}), {self.cast_type(dtype)})"

    def dot(self, a: str, b: str) -> str:
        return f"tl.dot({a}, {b})"

    def reduce(self, op: str, value: str, axis: int | None, rank: int) -> str:
        if op == "*":
            return f"tl.reduce({value}, {axis}, tile_multiply)"
        return super().reduce(op, value, axis, rank)

    def scan(self, op: str, value: str) -> str:
        combine = {"*": "tile_multiply", "max": "tile_maximum", "min": "tile_minimum"}.get(op)
        return f"tl.associative_scan({value}, 0, {combine})" if combine else super().scan(op, value)

    def atomic_add(self, base: str, at: Element, value: str, mask: str | None) -> str:
        masked = "" if mask is None else f", mask={mask}"
        return f"tl.atomic_add({base} + {at.flat()}, {value}{masked})"

    def atomic(self, reduction: dtypes.ReductionType):
        # A logical and or or of booleans changes an element only to the one value that decides it, so every program
        # that changes it stores that same value: a masked store, which a one-byte boolean takes and no atomic does
        decides = {dtypes.ReductionType.Logical_And: "== 0", dtypes.ReductionType.Logical_Or: "!= 0"}.get(reduction)
        if decides is not None:

            def decide(base: str, at: Element, value: str, mask: str | None) -> str:
                deciding = f"({value}) {decides}"
                return self.store(base, at, value, deciding if mask is None else f"({mask}) & {deciding}")

            return decide
        function = {
            dtypes.ReductionType.Min: "tl.atomic_min",
            dtypes.ReductionType.Max: "tl.atomic_max",
            dtypes.ReductionType.Bitwise_And: "tl.atomic_and",
            dtypes.ReductionType.Bitwise_Or: "tl.atomic_or",
            dtypes.ReductionType.Bitwise_Xor: "tl.atomic_xor",
        }.get(reduction)
        if function is None:
            return super().atomic(reduction)

        def store(base: str, at: Element, value: str, mask: str | None) -> str:
            masked = "" if mask is None else f", mask={mask}"
            return f"{function}({base} + {at.flat()}, {value}{masked})"

        return store

    def launch(self, kernel: str, grid: list[str], arrays: list[str], symbols: list[str], serial: bool = False) -> str:
        args = [f"TritonPointer({name})" for name in arrays] + [f"triton_scalar({name})" for name in symbols]
        # A kernel that reads back what it stored runs on one warp: the warps of a program each run its scalar code,
        # and a barrier between them did not make one warp's stores visible to another's tile loads (spgemm_hash)
        if serial:
            args.append("num_warps=1")
        return f"{kernel}[({', '.join(grid)},)]({', '.join(args)})"
