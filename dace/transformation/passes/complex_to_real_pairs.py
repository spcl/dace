# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``ComplexToRealPairs``: complex data as float pairs, for tile DSLs without a complex type (Triton).

Every complex container becomes a float container with a trailing dimension of 2 (index 0 the real part, 1 the
imaginary part): ``complex64[..]`` is ``float32[.., 2]``, a complex scalar ``float[2]``. That is the interleaved layout
NumPy and CuPy store complex arrays in, so a caller's buffer is reinterpreted, never copied. Every memlet on such a
container takes the whole trailing range ``0:2``, tasklet connectors included: a tasklet ``r = c[0]`` reads one part of
an element into a float scalar, a tasklet ``o[0] = p``, ``o[1] = q`` writes an element from two, and a complex window
``w`` indexed as ``w[i]`` is read as ``w[i, 0]``, ``w[i, 1]``. Between them the tasklet bodies become float arithmetic
on the parts, which ``SplitTasklets`` splits into one tasklet per part and the vectorizer into operations; there a pair
is a ``(widths..., 2)`` tile, split and joined by the tile DSL. A complex sum WCR sums both parts, a complex matrix
product becomes four real ones. Anything else complex refuses the whole SDFG, which stays unchanged. The part index
stays the last one, so a split re/im layout would only change the descriptors and the memlets, not the code rewrite.
"""

import ast
import copy
import operator
import warnings
from collections.abc import Iterator

from ordered_set import OrderedSet

from dace import SDFG, data, dtypes, subsets
from dace.frontend.operations import detect_reduction_type
from dace.libraries import python_expansions
from dace.libraries.blas.nodes.einsum import Einsum
from dace.libraries.blas.nodes.gemm import Gemm
from dace.libraries.blas.nodes.matmul import MatMul
from dace.libraries.fft.nodes.fft import FFT, IFFT
from dace.libraries.linalg.nodes.cholesky import Cholesky
from dace.libraries.linalg.nodes.eigh import Eigh
from dace.libraries.linalg.nodes.inv import Inv
from dace.libraries.linalg.nodes.lu import LU, LUSolve
from dace.libraries.linalg.nodes.solve import Solve
from dace.libraries.linalg.nodes.transpose import Transpose
from dace.libraries.linalg.nodes.triangular_solve import TriangularSolve
from dace.libraries.linalg.nodes.ttranspose import TensorTranspose
from dace.libraries.standard.nodes.reduce import Reduce
from dace.libraries.tileops.ops import TYPECLASS_BY_NAME
from dace.memlet import Memlet
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, LoopRegion, SDFGState
from dace.sdfg.utils import drop_operand
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.helpers import names_in
from dace.transformation.passes.split_tasklets import SplitTasklets
from dace.transformation.passes.vectorization.split_constant_indexed_buffers import split_constant_indexed_buffer

#: The float type of each component of a complex type.
COMPONENT_TYPES = {dtypes.complex64: dtypes.float32, dtypes.complex128: dtypes.float64}

#: Library nodes the Python backend runs as array calls over the caller's complex buffers. They expand to host tasklets
#: that view the pair containers as complex arrays, before the containers change.
HOSTED_NODES = (
    FFT,
    IFFT,
    Eigh,
    Reduce,
    Transpose,
    TensorTranspose,
    Einsum,
    Cholesky,
    Inv,
    Solve,
    TriangularSolve,
    LU,
    LUSolve,
)

CONJUGATES = frozenset({"conj", "conjugate", "np.conj", "np.conjugate", "numpy.conj", "numpy.conjugate"})
REALS = frozenset({"real", "np.real", "numpy.real"})
IMAGS = frozenset({"imag", "np.imag", "numpy.imag"})
ABSOLUTES = frozenset({"abs", "Abs", "np.abs", "np.absolute", "numpy.abs", "numpy.absolute"})
EXPONENTIALS = frozenset({"exp", "np.exp", "numpy.exp", "cmath.exp"})
COMPLEX_CASTS = frozenset(
    {"complex", "dace.complex64", "dace.complex128", "np.complex64", "np.complex128", "numpy.complex64"}
    | {"numpy.complex128"}
)

Pair = tuple[ast.expr, ast.expr]

#: The operators folded over two numbers.
FOLDED = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


class Refused(Exception):
    """Something complex the pass has no float form for; the SDFG stays unchanged."""


def is_complex(desc: data.Data) -> bool:
    return desc.dtype in COMPONENT_TYPES


def constant(value: float) -> ast.expr:
    return ast.Constant(value)


def component(base: ast.expr, index: list[ast.expr], part: int) -> ast.expr:
    """``base[index..., part]``: one component of an element of a pair container."""
    elements = [*index, constant(part)]
    return ast.Subscript(base, elements[0] if len(elements) == 1 else ast.Tuple(elements, ast.Load()), ast.Load())


def binary(left: ast.expr, op: ast.operator, right: ast.expr) -> ast.expr:
    """``left op right``, folded when both are numbers: a statement of constants alone splits into a tasklet with no
    input."""
    function = FOLDED.get(type(op))
    numbers = isinstance(left, ast.Constant) and isinstance(right, ast.Constant)
    if numbers and function is not None and not (isinstance(op, ast.Div) and right.value == 0):
        return ast.Constant(function(left.value, right.value))
    return ast.BinOp(left, op, right)


def negated(value: ast.expr) -> ast.expr:
    if isinstance(value, ast.Constant):
        return ast.Constant(-value.value)
    return ast.UnaryOp(ast.USub(), value)


def call(name: str, *args: ast.expr) -> ast.expr:
    return ast.Call(ast.parse(name, mode="eval").body, list(args), [])


class TaskletRewrite:
    """The float form of one tasklet body: a complex element connector is read as its two component connectors, a
    complex window ``w[i]`` as ``w[i, 0]``, ``w[i, 1]``, and a complex output is written as two outputs."""

    def __init__(
        self,
        inputs: dict[str, tuple[str, str]],
        windows: OrderedSet,
        outputs: dict[str, tuple[str, str]],
        reals: OrderedSet,
    ):
        #: The value of each complex name: an input connector, or a local the body assigned a complex value.
        self.pairs: dict[str, Pair] = {c: (ast.Name(re), ast.Name(im)) for c, (re, im) in inputs.items()}
        self.windows = windows
        self.outputs = outputs
        #: The connectors that keep a real value: real inputs and real outputs.
        self.reals = reals
        self.statements: list[ast.stmt] = []
        self.taken: OrderedSet = OrderedSet()

    def fresh(self) -> str:
        """A local name for a complex local of the body."""
        return fresh_connector("cplx", self.taken)

    def rewrite(self, code: str) -> str:
        tree = ast.parse(code)
        self.taken = names_in(tree) | OrderedSet(self.pairs) | OrderedSet(n for o in self.outputs.values() for n in o)
        for statement in tree.body:
            self.statement(statement)
        return "\n".join(ast.unparse(ast.fix_missing_locations(s)) for s in self.statements)

    def assign(self, name: str, value: ast.expr) -> None:
        self.statements.append(ast.Assign([ast.Name(name, ast.Store())], value))

    def statement(self, node: ast.stmt) -> None:
        if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
            node = ast.Assign([node.target], ast.BinOp(ast.Name(node.target.id), node.op, node.value))
        target = node.targets[0] if isinstance(node, ast.Assign) and len(node.targets) == 1 else None
        if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name) and target.value.id in self.windows:
            # A store into a complex window (a scatter ``w[i] = v``) writes each component
            index = target.slice.elts if isinstance(target.slice, ast.Tuple) else [target.slice]
            index = [self.real(i) for i in index]
            value = self.value(node.value)
            pair = value if isinstance(value, tuple) else (value, constant(0.0))
            for part in (0, 1):
                store = component(ast.Name(target.value.id), index, part)
                store.ctx = ast.Store()
                self.statements.append(ast.Assign([store], pair[part]))
            return
        if not (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)):
            if names_in(node) & (OrderedSet(self.pairs) | self.windows | OrderedSet(self.outputs)):
                raise Refused(f"statement {ast.unparse(node)!r}")
            self.statements.append(node)
            return
        name = node.targets[0].id
        value = self.value(node.value)
        if name in self.outputs:
            pair = value if isinstance(value, tuple) else (value, constant(0.0))
            self.assign(self.outputs[name][0], pair[0])
            self.assign(self.outputs[name][1], pair[1])
        elif name in self.reals or name in self.windows:
            if isinstance(value, tuple) or name in self.windows:
                raise Refused(f"a complex value assigned to {name!r}")
            self.assign(name, value)
        elif isinstance(value, tuple):
            local = self.fresh()
            self.assign(f"{local}_re", value[0])
            self.assign(f"{local}_im", value[1])
            self.pairs[name] = (ast.Name(f"{local}_re"), ast.Name(f"{local}_im"))
        elif name in self.pairs:
            raise Refused(f"local {name!r} is complex and real")
        else:
            self.assign(name, value)

    def real(self, node: ast.expr) -> ast.expr:
        value = self.value(node)
        if isinstance(value, tuple):
            raise Refused(f"a complex operand of {ast.unparse(node)!r}")
        return value

    def value(self, node: ast.expr) -> ast.expr | Pair:
        """``node`` in float form: a real expression, or the pair of expressions of a complex one."""
        if isinstance(node, ast.Name):
            if node.id in self.windows:
                raise Refused(f"the complex window {node.id!r} used unindexed")
            return self.pairs.get(node.id, node)
        if isinstance(node, ast.Constant) and isinstance(node.value, complex):
            return constant(node.value.real), constant(node.value.imag)
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id in self.windows:
            index = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
            index = [self.real(i) for i in index]
            return component(node.value, index, 0), component(node.value, index, 1)
        if isinstance(node, ast.Attribute) and node.attr in ("real", "imag"):
            return self.part(self.value(node.value), node.attr == "real")
        if isinstance(node, ast.BinOp):
            return self.binop(node)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            operand = self.value(node.operand)
            if not isinstance(operand, tuple):
                return ast.UnaryOp(node.op, operand)
            if isinstance(node.op, ast.UAdd):
                return operand
            return negated(operand[0]), negated(operand[1])
        if isinstance(node, ast.Call):
            return self.call(node)
        if isinstance(node, ast.IfExp):
            test, body, orelse = self.real(node.test), self.value(node.body), self.value(node.orelse)
            if not isinstance(body, tuple) and not isinstance(orelse, tuple):
                return ast.IfExp(test, body, orelse)
            body, orelse = self.promote(body), self.promote(orelse)
            return ast.IfExp(test, body[0], orelse[0]), ast.IfExp(test, body[1], orelse[1])
        return self.generic(node)

    def generic(self, node: ast.expr) -> ast.expr:
        """Any other expression: every operand real."""
        for field, old in ast.iter_fields(node):
            if isinstance(old, ast.expr):
                setattr(node, field, self.real(old))
            elif isinstance(old, list):
                setattr(node, field, [self.real(e) if isinstance(e, ast.expr) else self.plain(e) for e in old])
            elif isinstance(old, ast.AST):
                self.plain(old)
        return node

    def plain(self, node: ast.AST) -> ast.AST:
        if names_in(node) & (OrderedSet(self.pairs) | self.windows):
            raise Refused(f"a complex operand of {ast.unparse(node)!r}")
        return node

    @staticmethod
    def promote(value: ast.expr | Pair) -> Pair:
        return value if isinstance(value, tuple) else (value, constant(0.0))

    @staticmethod
    def part(value: ast.expr | Pair, real: bool) -> ast.expr:
        if isinstance(value, tuple):
            return value[0] if real else value[1]
        return value if real else constant(0.0)

    def binop(self, node: ast.BinOp) -> ast.expr | Pair:
        left, right = self.value(node.left), self.value(node.right)
        if not isinstance(left, tuple) and not isinstance(right, tuple):
            return binary(left, node.op, right)
        if isinstance(node.op, (ast.Add, ast.Sub)):
            if not isinstance(right, tuple):
                return binary(left[0], node.op, right), left[1]
            if not isinstance(left, tuple):
                im = right[1] if isinstance(node.op, ast.Add) else negated(right[1])
                return binary(left, node.op, right[0]), im
            return binary(left[0], node.op, right[0]), binary(left[1], node.op, right[1])
        if isinstance(node.op, ast.Mult):
            if not isinstance(left, tuple) or not isinstance(right, tuple):
                scale, pair = (left, right) if not isinstance(left, tuple) else (right, left)
                return binary(scale, ast.Mult(), pair[0]), binary(scale, ast.Mult(), pair[1])
            (ar, ai), (br, bi) = left, right
            return (
                binary(binary(ar, ast.Mult(), br), ast.Sub(), binary(ai, ast.Mult(), bi)),
                binary(binary(ar, ast.Mult(), bi), ast.Add(), binary(ai, ast.Mult(), br)),
            )
        if isinstance(node.op, ast.Div):
            if not isinstance(right, tuple):
                return binary(left[0], ast.Div(), right), binary(left[1], ast.Div(), right)
            br, bi = right
            norm = binary(binary(br, ast.Mult(), br), ast.Add(), binary(bi, ast.Mult(), bi))
            if not isinstance(left, tuple):
                re = binary(left, ast.Mult(), br)
                im = negated(binary(left, ast.Mult(), bi))
            else:
                ar, ai = left
                re = binary(binary(ar, ast.Mult(), br), ast.Add(), binary(ai, ast.Mult(), bi))
                im = binary(binary(ai, ast.Mult(), br), ast.Sub(), binary(ar, ast.Mult(), bi))
            return binary(re, ast.Div(), norm), binary(im, ast.Div(), norm)
        raise Refused(f"complex operator {type(node.op).__name__} in {ast.unparse(node)!r}")

    def call(self, node: ast.Call) -> ast.expr | Pair:
        name = ast.unparse(node.func)
        method = isinstance(node.func, ast.Attribute) and node.func.attr == "conjugate" and not node.args
        if method:
            value = self.value(node.func.value)
            return (value[0], negated(value[1])) if isinstance(value, tuple) else value
        if name in COMPLEX_CASTS and not node.keywords and len(node.args) in (1, 2):
            target = COMPONENT_TYPES.get(TYPECLASS_BY_NAME.get(name.split(".")[-1]))
            parts = [self.value(a) for a in node.args]
            if len(parts) == 2 and any(isinstance(p, tuple) for p in parts):
                raise Refused(f"a complex operand of {ast.unparse(node)!r}")
            pair = (parts[0], parts[1]) if len(parts) == 2 else self.promote(parts[0])
            if target is None:
                return pair
            return call(f"dace.{target.to_string()}", pair[0]), call(f"dace.{target.to_string()}", pair[1])
        if len(node.args) != 1 or node.keywords or name not in CONJUGATES | REALS | IMAGS | ABSOLUTES | EXPONENTIALS:
            return self.generic(node)
        value = self.value(node.args[0])
        if not isinstance(value, tuple):
            if name in REALS | IMAGS:
                return self.part(value, name in REALS)
            return value if name in CONJUGATES else call(name, value)
        if name in CONJUGATES:
            return value[0], negated(value[1])
        if name in REALS | IMAGS:
            return self.part(value, name in REALS)
        re, im = value
        if name in ABSOLUTES:
            return call("sqrt", binary(binary(re, ast.Mult(), re), ast.Add(), binary(im, ast.Mult(), im)))
        scale = call("exp", re)
        return binary(scale, ast.Mult(), call("cos", im)), binary(scale, ast.Mult(), call("sin", im))


def fresh_connector(base: str, taken: OrderedSet) -> str:
    name, count = base, 0
    while name in taken:
        count += 1
        name = f"{base}{count}"
    taken.add(name)
    return name


def complex_containers(sdfg: SDFG) -> OrderedSet:
    return OrderedSet(name for name, desc in sdfg.arrays.items() if is_complex(desc))


def control_flow_code(sdfg: SDFG) -> Iterator[str]:
    """The interstate code of ``sdfg``, which may read a container by name."""
    for edge in sdfg.all_interstate_edges():
        yield edge.data.condition.as_string
        yield from edge.data.assignments.values()
    for region in sdfg.all_control_flow_regions():
        if isinstance(region, LoopRegion):
            for code in (region.loop_condition, region.init_statement, region.update_statement):
                if code is not None:
                    yield code.as_string
        elif isinstance(region, ConditionalBlock):
            yield from (condition.as_string for condition, branch in region.branches if condition is not None)


def real_interstate_code(code: str, names: OrderedSet) -> str:
    """``code``, interstate code of a real value, reading each complex element of ``names`` by its components:
    ``abs(ys[i, j])`` as ``sqrt(ys[i, j, 0] * ys[i, j, 0] + ys[i, j, 1] * ys[i, j, 1])``."""
    try:
        tree = ast.parse(code, mode="eval")
    except SyntaxError:
        tree = None
    used = names_in(ast.parse(code)) & names
    if not used:
        return code
    if tree is None:
        raise Refused(f"interstate statement {code!r} reads {list(used)}")
    return ast.unparse(ast.fix_missing_locations(TaskletRewrite({}, used, {}, OrderedSet()).real(tree.body)))


def lower_interstate_code(sdfg: SDFG, names: OrderedSet) -> None:
    """Rewrite the interstate code of ``sdfg`` that reads complex elements as :func:`real_interstate_code` does."""
    for edge in sdfg.all_interstate_edges():
        edge.data.condition.as_string = real_interstate_code(edge.data.condition.as_string, names)
        edge.data.assignments = {k: real_interstate_code(v, names) for k, v in edge.data.assignments.items()}
    for region in sdfg.all_control_flow_regions():
        if isinstance(region, LoopRegion):
            blocks = [region.loop_condition, region.init_statement, region.update_statement]
        elif isinstance(region, ConditionalBlock):
            blocks = [condition for condition, branch in region.branches]
        else:
            continue
        for block in blocks:
            if block is not None:
                block.as_string = real_interstate_code(block.as_string, names)


class Plan:
    """What the pass changes, collected before it changes anything so a refusal leaves the SDFG as it was."""

    def __init__(self) -> None:
        #: Per SDFG, its complex containers.
        self.containers: dict[SDFG, OrderedSet] = {}
        #: Per tasklet: its state, new body, complex windows and the component connectors of its complex elements.
        self.tasklets: list[tuple[nodes.Tasklet, SDFGState, str, OrderedSet, dict, dict]] = []
        #: The complex matrix products and their states.
        self.products: list[tuple[nodes.LibraryNode, SDFGState]] = []
        #: The library nodes that stay complex calls, and their states.
        self.hosted: list[tuple[nodes.LibraryNode, SDFGState]] = []


def plan(sdfg: SDFG) -> Plan:
    """Everything the pass changes in ``sdfg``; raises :class:`Refused` on anything it has no float form for."""
    result = Plan()
    for nested in sdfg.all_sdfgs_recursive():
        names = complex_containers(nested)
        result.containers[nested] = names
        for name in names:
            desc = nested.arrays[name]
            if type(desc) not in (data.Array, data.ArrayView, data.Scalar):
                raise Refused(f"{type(desc).__name__} {name!r}")
            if nested is sdfg and not desc.transient and isinstance(desc, data.Scalar):
                raise Refused(f"the complex scalar argument {name!r}")
            if name.startswith("__return"):
                raise Refused(f"the complex return value {name!r}")
        if any(isinstance(desc, data.Data) and is_complex(desc) for desc, value in nested.constants_prop.values()):
            raise Refused("a complex constant")
        for code in control_flow_code(nested):
            real_interstate_code(code, names)
        for state in nested.states():
            plan_state(nested, state, names, result)
    return result


def plan_state(sdfg: SDFG, state: SDFGState, names: OrderedSet, result: Plan) -> None:
    for edge in state.edges():
        if edge.data.data in names and not isinstance(edge.data.subset, subsets.Range):
            raise Refused(f"the subset {edge.data.subset} of {edge.data.data!r}")
        if edge.data.data in names and edge.data.wcr is not None:
            if detect_reduction_type(edge.data.wcr) is not dtypes.ReductionType.Sum:
                raise Refused(f"the complex write-conflict resolution {edge.data.wcr}")
    for node in state.nodes():
        touched = [e for e in state.all_edges(node) if e.data.data in names]
        if isinstance(node, nodes.Tasklet) and touched:
            result.tasklets.append((node, state, *plan_tasklet(node, state, names)))
        elif isinstance(node, MatMul) and touched and not is_matrix_product(state, node):
            # A batched product (qe_vexx_k's einsum) runs as one array call over the pairs
            result.hosted.append((node, state))
        elif isinstance(node, (MatMul, Gemm)) and touched:
            plan_product(node, state, names)
            result.products.append((node, state))
        elif isinstance(node, HOSTED_NODES) and touched:
            result.hosted.append((node, state))
        elif isinstance(node, nodes.LibraryNode) and touched:
            raise Refused(f"the library node {type(node).__name__} {node.label!r} on complex data")
        elif isinstance(node, nodes.AccessNode) and isinstance(node.desc(sdfg), data.View) and node.data not in names:
            raise Refused(f"the view {node.data!r}")


def plan_tasklet(
    node: nodes.Tasklet, state: SDFGState, names: OrderedSet
) -> tuple[str, OrderedSet, dict[str, tuple[str, str]], dict[str, tuple[str, str]]]:
    """The float body of ``node``, its complex windows, and the component connectors of its complex element inputs
    and outputs."""
    if node.language is not dtypes.Language.Python:
        raise Refused(f"the {node.language.name} tasklet {node.label!r}")
    body = ast.parse(node.code.as_string)
    taken = OrderedSet(node.in_connectors) | OrderedSet(node.out_connectors) | names_in(body)
    if (names_in(body) & names) - OrderedSet(node.in_connectors) - OrderedSet(node.out_connectors):
        raise Refused(f"tasklet {node.label!r} names a complex container in its body")
    windows, reals = OrderedSet(), OrderedSet()
    inputs: dict[str, tuple[str, str]] = {}
    outputs: dict[str, tuple[str, str]] = {}
    for edge, conn, parts in [(e, e.dst_conn, inputs) for e in state.in_edges(node)] + [
        (e, e.src_conn, outputs) for e in state.out_edges(node)
    ]:
        if conn is None:
            continue
        if edge.data.data not in names:
            reals.add(conn)
        elif edge.data.subset.num_elements() != 1:
            windows.add(conn)
        else:
            parts[conn] = (fresh_connector(f"{conn}_re", taken), fresh_connector(f"{conn}_im", taken))
    code = TaskletRewrite(inputs, windows, outputs, reals).rewrite(node.code.as_string)
    return code, windows, inputs, outputs


def is_matrix_product(state: SDFGState, node: nodes.LibraryNode) -> bool:
    """Whether every operand of the product ``node`` is a matrix."""
    edges = [e for e in state.all_edges(node) if not e.data.is_empty()]
    return all(len([s for s in e.data.subset.size() if s != 1]) == 2 for e in edges)


def plan_product(node: nodes.LibraryNode, state: SDFGState, names: OrderedSet) -> None:
    edges = {e.dst_conn: e for e in state.in_edges(node)} | {e.src_conn: e for e in state.out_edges(node)}
    operands = [edges.get(conn) for conn in ("_a", "_b", "_c")]
    if any(e is None for e in operands) or operands[2].data.data not in names:
        raise Refused(f"{node.label!r} has a real result of complex operands")
    if any(e.dst_conn == "_c" and e.data.data not in names for e in state.in_edges(node)):
        raise Refused(f"{node.label!r} adds a real matrix to a complex result")
    if operands[0].data.data not in names and operands[1].data.data not in names:
        raise Refused(f"{node.label!r} is a real product into a complex result")
    if any(len([s for s in e.data.subset.size() if s != 1]) != 2 for e in operands):
        raise Refused(f"{node.label!r} is no product of two matrices")
    if any(complex(v).imag != 0 for v in (node.alpha, node.beta)):
        raise Refused(f"{node.label!r} has a complex alpha or beta")
    if set(node.in_connectors) - {"_a", "_b", "_c"} or edges["_c"].data.wcr is not None:
        raise Refused(f"{node.label!r} takes runtime coefficients or accumulates")


def pair_descriptor(desc: data.Data) -> data.Array:
    """``desc`` with float components along a new trailing dimension of 2."""
    real = COMPONENT_TYPES[desc.dtype]
    if isinstance(desc, data.Scalar):
        return data.Array(
            real, (2,), transient=desc.transient, storage=desc.storage, lifetime=desc.lifetime, debuginfo=desc.debuginfo
        )
    pair = copy.deepcopy(desc)
    pair.dtype = real
    pair.set_shape(
        (*desc.shape, 2),
        strides=(*(stride * 2 for stride in desc.strides), 1),
        total_size=desc.total_size * 2,
        offset=(*desc.offset, 0),
    )
    pair.start_offset = desc.start_offset * 2
    return pair


def match_outer_kinds(nested: SDFG, names: OrderedSet) -> None:
    """Give each complex connector of ``nested`` the kind of the outer container it binds. A complex scalar may bind a
    one-element array, but their pairs differ (``(2,)`` and ``(1, 2)``), and a connector must equal its outer pair."""
    node = nested.parent_nsdfg_node
    if node is None:
        return
    state, outer = nested.parent, nested.parent_sdfg
    for edge in [*state.in_edges(node), *state.out_edges(node)]:
        conn = edge.dst_conn if edge.dst is node else edge.src_conn
        if conn not in names or edge.data.is_empty():
            continue
        inner, bound = nested.arrays[conn], outer.arrays[edge.data.data]
        if inner.transient or isinstance(inner, data.Scalar) == isinstance(bound, data.Scalar):
            continue
        if isinstance(bound, data.Scalar):
            nested.arrays[conn] = data.Scalar(inner.dtype, storage=inner.storage, transient=False)
        else:
            nested.arrays[conn] = data.Array(inner.dtype, bound.shape, storage=inner.storage, transient=False)


def with_part(subset: subsets.Subset, part: int | None, scalar: bool = False) -> subsets.Range:
    """``subset`` extended by the trailing component dimension: both components, or the one ``part``. The index of a
    scalar, which becomes the pair itself, is dropped."""
    ranges = [] if scalar else list(subset.ranges)
    ranges.append((0, 1, 1) if part is None else (part, part, 1))
    return subsets.Range(ranges)


def widen_memlets(sdfg: SDFG, state: SDFGState, names: OrderedSet) -> None:
    """Every memlet on a complex container takes both components; run before the descriptors change."""
    for edge in state.edges():
        memlet = edge.data
        if memlet.data not in names:
            continue
        memlet.subset = with_part(memlet.subset, None, isinstance(sdfg.arrays[memlet.data], data.Scalar))
        if memlet.other_subset is not None:
            path = state.memlet_path(edge)
            ends = [path[0].src, path[-1].dst]
            other = ends[1] if isinstance(ends[0], nodes.AccessNode) and ends[0].data == memlet.data else ends[0]
            if isinstance(other, nodes.AccessNode) and other.data in names:
                scalar = isinstance(sdfg.arrays[other.data], data.Scalar)
                memlet.other_subset = with_part(memlet.other_subset, None, scalar)
        for end in (edge.src, edge.dst):
            # A copy naming the other container leaves a scalar end implicit; a pair end is the whole pair
            if isinstance(end, nodes.AccessNode) and end.data != memlet.data and end.data in names:
                if memlet.other_subset is None and isinstance(sdfg.arrays[end.data], data.Scalar):
                    memlet.other_subset = subsets.Range([(0, 1, 1)])
        memlet.volume = memlet.volume * 2


def lower_tasklet(
    state: SDFGState,
    node: nodes.Tasklet,
    code: str,
    windows: OrderedSet,
    inputs: dict[str, tuple[str, str]],
    outputs: dict[str, tuple[str, str]],
    scalars: OrderedSet,
) -> None:
    """Give ``node`` its float body. A complex element input reaches it through a tasklet per part (``r = c[0]``), a
    complex output leaves it through a join tasklet (``o[0] = p``, ``o[1] = q``); both move the whole pair ``0:2``.
    A one-element complex transient of ``scalars`` is read, also through scopes, and written by its access node per
    part instead, so the pair splits into two scalars."""
    node.code = nodes.CodeBlock(code, dtypes.Language.Python)
    for edge in state.in_edges(node):
        if edge.dst_conn in windows:
            node.in_connectors[edge.dst_conn] = dtypes.pointer(edge_component_type(state, edge))
    for edge in state.out_edges(node):
        if edge.src_conn in windows:
            node.out_connectors[edge.src_conn] = dtypes.pointer(edge_component_type(state, edge))
    used = names_in(ast.parse(code))
    for edge in [e for e in state.in_edges(node) if e.dst_conn in inputs]:
        node.remove_in_connector(edge.dst_conn)
        real = edge_component_type(state, edge)
        source, source_conn = edge.src, edge.src_conn
        for part, conn in enumerate(inputs[edge.dst_conn]):
            # A part the body does not read is not extracted; the real one stays if neither is read
            if conn not in used and (part == 1 or inputs[edge.dst_conn][1] in used):
                continue
            node.add_in_connector(conn, real)
            origin = state.memlet_path(edge)[0].src
            if isinstance(origin, nodes.AccessNode) and origin.data in scalars:
                state.add_edge(edge.src, edge.src_conn, node, conn, component_memlet(edge.data, part))
                continue
            pair, result = tasklet_names(state.sdfg, "pair", "part")
            extract = state.add_tasklet(
                f"{node.label}_{conn}", {pair: dtypes.pointer(real)}, {result: real}, f"{result} = {pair}[{part}]"
            )
            state.add_edge(source, source_conn, extract, pair, copy.deepcopy(edge.data))
            value = part_scalar(state, conn, real)
            state.add_edge(extract, result, value, None, Memlet(value.data))
            state.add_edge(value, None, node, conn, Memlet(value.data))
        state.remove_edge(edge)
    for edge in [e for e in state.out_edges(node) if e.src_conn in outputs]:
        node.remove_out_connector(edge.src_conn)
        real = edge_component_type(state, edge)
        if isinstance(edge.dst, nodes.AccessNode) and edge.dst.data in scalars:
            for part, conn in enumerate(outputs[edge.src_conn]):
                node.add_out_connector(conn, real)
                state.add_edge(node, conn, edge.dst, edge.dst_conn, component_memlet(edge.data, part))
            state.remove_edge(edge)
            continue
        re, im, pair = tasklet_names(state.sdfg, "re", "im", "pair")
        join = state.add_tasklet(
            f"{node.label}_{edge.src_conn}",
            {re: real, im: real},
            {pair: dtypes.pointer(real)},
            f"{pair}[0] = {re}\n{pair}[1] = {im}",
        )
        for conn, part in zip(outputs[edge.src_conn], (re, im)):
            value = part_scalar(state, conn, real)
            node.add_out_connector(conn, real)
            state.add_edge(node, conn, value, None, Memlet(value.data))
            state.add_edge(value, None, join, part, Memlet(value.data))
        state.add_edge(join, pair, edge.dst, edge.dst_conn, edge.data)
        state.remove_edge(edge)


def tasklet_names(sdfg: SDFG, *bases: str) -> list[str]:
    """Connector names for a new tasklet, none of them a container or symbol of ``sdfg``, which validation refuses."""
    taken = OrderedSet(sdfg.arrays) | OrderedSet(sdfg.symbols) | OrderedSet(sdfg.constants_prop)
    return [fresh_connector(base, taken) for base in bases]


def part_scalar(state: SDFGState, name: str, real: dtypes.typeclass) -> nodes.AccessNode:
    """A new register scalar for one part of a complex value."""
    added = state.sdfg.add_scalar(
        f"{name}_value", real, transient=True, storage=dtypes.StorageType.Register, find_new_name=True
    )
    return state.add_access(added[0])


def edge_component_type(state: SDFGState, edge) -> dtypes.typeclass:
    return state.sdfg.arrays[edge.data.data].dtype


def lower_product(state: SDFGState, node: nodes.LibraryNode, names: OrderedSet) -> None:
    """``C = alpha * A @ B + beta * C`` over pairs as four real products: ``Cr = alpha*Ar@Br - alpha*Ai@Bi
    (+ beta*Cr)`` and ``Ci = alpha*Ar@Bi + alpha*Ai@Br (+ beta*Ci)``, the first product of each into a transient. A real
    ``A`` or ``B`` has no imaginary part, so each part is one product: ``Cr = alpha*Ar@B``, ``Ci = alpha*Ai@B``."""
    sdfg = state.sdfg
    edges = {e.dst_conn: e for e in state.in_edges(node)}
    real = tuple(conn for conn in ("_a", "_b") if edges[conn].data.data not in names)
    out = next(e for e in state.out_edges(node) if e.src_conn == "_c")
    alpha, beta = complex(node.alpha).real, complex(node.beta).real
    if beta != 0 and "_c" not in edges:
        # ``beta`` scales what the output holds, and the first product of a part may go into a transient instead
        python_expansions.read_output(state, node, out, "_c")
    cin = next((e for e in state.in_edges(node) if e.dst_conn == "_c"), None)
    if cin is not None and beta == 0:
        drop_operand(state, node, "_c")
        cin = None
    desc = sdfg.arrays[out.data.data]
    shape = [size for size in out.data.subset.size()[:-1] if size != 1]
    before, after = state.ordering_neighbors(node)
    products: list[nodes.LibraryNode] = []
    for part, all_terms in ((0, ((0, 0, alpha), (1, 1, -alpha))), (1, ((0, 1, alpha), (1, 0, alpha)))):
        terms = [(a, b, scale) for a, b, scale in all_terms if not ("_a" in real and a or "_b" in real and b)]
        # Two terms stage the first product; one writes the part itself
        staged = None
        if len(terms) == 2:
            name, partial = sdfg.add_transient(
                f"{node.label}_{('re', 'im')[part]}", shape, desc.dtype, storage=desc.storage, find_new_name=True
            )
            staged = state.add_access(name)
        for index, (a_part, b_part, scale) in enumerate(terms):
            source = cin if index == 0 else None
            gemm = Gemm(
                f"{node.label}_{('re', 'im')[part]}{index}",
                alpha=scale,
                beta=(beta if source is not None else 0.0) if index == 0 else 1.0,
                cin=index == 1 or source is not None,
                transA=node.transA,
                transB=node.transB,
            )
            gemm.schedule = node.schedule
            state.add_node(gemm)
            for conn, edge, which in (("_a", edges["_a"], a_part), ("_b", edges["_b"], b_part)):
                memlet = copy.deepcopy(edge.data) if conn in real else component_memlet(edge.data, which)
                state.add_edge(edge.src, edge.src_conn, gemm, conn, memlet)
            if source is not None:
                state.add_edge(source.src, source.src_conn, gemm, "_c", component_memlet(source.data, part))
            if index == 1:
                state.add_edge(staged, None, gemm, "_c", Memlet.from_array(name, partial))
            if staged is None or index == 1:
                state.add_edge(gemm, "_c", out.dst, out.dst_conn, component_memlet(out.data, part))
            else:
                state.add_edge(gemm, "_c", staged, None, Memlet.from_array(name, partial))
            products.append(gemm)
    # The products take over every data edge, and the order (empty edges and tokens) the node carried
    state.detach_node(node)
    state.carry_order(before, after, products, products)


def expand_hosted(node: nodes.LibraryNode, state: SDFGState, names: OrderedSet) -> None:
    """Expand ``node`` to its Python tasklet, which views its connectors on complex containers as complex arrays; run
    before the descriptors and memlets change."""
    if isinstance(node, MatMul):
        # A matrix product has no array call of its own: it specializes to the batched product, which has one
        before = OrderedSet(state.nodes())
        node.implementation = "specialize"
        node.expand(state)
        (node,) = [n for n in state.nodes() if n not in before]
    node.implementation = python_expansions.IMPLEMENTATION
    node.expand(state, pairs=names)


def component_memlet(memlet: Memlet, part: int) -> Memlet:
    """``memlet``, which takes both components, narrowed to the component ``part``."""
    narrowed = copy.deepcopy(memlet)
    narrowed.subset = with_part(subsets.Range(memlet.subset.ranges[:-1]), part)
    narrowed.other_subset = None
    narrowed.volume = narrowed.subset.num_elements()
    return narrowed


@transformation.explicit_cf_compatible
class ComplexToRealPairs(ppl.Pass):
    """Store every complex container as float pairs along a trailing dimension of 2 and rewrite the code on it.

    Refuses, with a warning naming the cause, any SDFG with a complex operation it has no float form for; such an
    SDFG is left unchanged. Returns the names of the converted top-level containers, or ``None``.
    """

    CATEGORY: str = "Lowering"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict) -> OrderedSet | None:
        if not any(complex_containers(nested) for nested in sdfg.all_sdfgs_recursive()):
            return None
        try:
            changes = plan(sdfg)
        except Refused as refusal:
            warnings.warn(f"ComplexToRealPairs: {sdfg.name} left complex: no float form for {refusal}")
            return None
        for nested, names in changes.containers.items():
            match_outer_kinds(nested, names)
        # A one-element transient, scalar or array, is read and written per part: two scalars where it can be
        singles = {
            nested: OrderedSet(
                name for name in names if nested.arrays[name].transient and nested.arrays[name].total_size == 1
            )
            for nested, names in changes.containers.items()
        }
        for node, state in changes.hosted:
            expand_hosted(node, state, changes.containers[state.sdfg])
        for nested, names in changes.containers.items():
            lower_interstate_code(nested, names)
            for state in nested.states():
                widen_memlets(nested, state, names)
            for name in names:
                nested.arrays[name] = pair_descriptor(nested.arrays[name])
        for node, state, code, windows, inputs, outputs in changes.tasklets:
            lower_tasklet(state, node, code, windows, inputs, outputs, singles[state.sdfg])
        for node, state in changes.products:
            lower_product(state, node, changes.containers[state.sdfg])
        # One tasklet per output, so each computes one part; the vectorizer splits them into operations
        SplitTasklets(split_operations=False).apply_pass(sdfg, {})
        # A split can enable another
        changed = True
        while changed:
            changed = False
            for nested, names in singles.items():
                for name in names:
                    if name in nested.arrays:
                        changed |= split_constant_indexed_buffer(nested, name, scopes=True, nested=True)
        return OrderedSet(changes.containers[sdfg]) or None
