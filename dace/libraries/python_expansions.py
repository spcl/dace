# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The ``CuPy`` expansions of the common library nodes: one Python tasklet over NumPy or CuPy arrays.

The array module follows the storage of the operands: ``cupy`` when they are on the GPU, ``numpy`` when they are on
the host; a node that mixes the two is refused, except a copy, which moves its data across. The tasklet keeps the
node's connectors. The Python backend binds an operand of several elements as a view of its subset, so the tasklet
copies its result into that view, and an operand of one element as its value. A subset dim of extent 1 is squeezed
away, as the einsum expansion squeezes it.
"""

import ast
import copy as copy_module
from collections.abc import Callable, Collection

import numpy as np

from dace import dtypes, library, symbolic
from dace.codegen.python import CUPY_STORAGES
from dace.codegen.python.emit import expr
from dace.frontend.operations import detect_reduction_type
from dace.libraries.blas.nodes.axpy import Axpy
from dace.libraries.blas.nodes.batched_matmul import BatchedMatMul
from dace.libraries.blas.nodes.dot import Dot
from dace.libraries.blas.nodes.einsum import Einsum
from dace.libraries.blas.nodes.gemm import Gemm
from dace.libraries.blas.nodes.gemv import Gemv
from dace.libraries.blas.nodes.ger import Ger
from dace.libraries.fft.nodes.fft import FFT, IFFT, normalize_fft_axes
from dace.libraries.linalg.nodes.cholesky import Cholesky
from dace.libraries.linalg.nodes.eigh import Eigh
from dace.libraries.linalg.nodes.inv import Inv
from dace.libraries.linalg.nodes.lu import LU, LUSolve
from dace.libraries.linalg.nodes.solve import Solve
from dace.libraries.linalg.nodes.tensordot import TensorDot
from dace.libraries.linalg.nodes.transpose import Transpose
from dace.libraries.linalg.nodes.triangular_solve import TriangularSolve
from dace.libraries.linalg.nodes.ttranspose import TensorTranspose
from dace.libraries.sort.nodes.scatter_conflict_check import ScatterConflictCheck
from dace.libraries.standard.nodes import scan as scan_node
from dace.libraries.standard.nodes.arg_reduce import ArgReduce
from dace.libraries.standard.nodes.copy.node import CopyLibraryNode
from dace.libraries.standard.nodes.fill.node import FillLibraryNode
from dace.libraries.standard.nodes.find_first import INDEX_NAME, FindFirst
from dace.libraries.standard.nodes.reduce import Reduce
from dace.memlet import Memlet
from dace.sdfg import SDFG, SDFGState, nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.transformation.transformation import ExpandTransformation

#: The name every expansion here registers under.
IMPLEMENTATION = "CuPy"

#: The array function of each reduction a ``Reduce`` node's lambda can name.
REDUCTIONS = {
    dtypes.ReductionType.Sum: "sum",
    dtypes.ReductionType.Product: "prod",
    dtypes.ReductionType.Min: "min",
    dtypes.ReductionType.Max: "max",
    dtypes.ReductionType.Min_Or_NaN: "min",
    dtypes.ReductionType.Max_Or_NaN: "max",
    dtypes.ReductionType.Logical_And: "all",
    dtypes.ReductionType.Logical_Or: "any",
}


class Operands:
    """The operands of a library node as the expressions its Python tasklet reads and writes."""

    __slots__ = ("node", "state", "sdfg", "pairs", "inputs", "outputs", "xp", "reads")

    def __init__(self, node: nodes.LibraryNode, state: SDFGState, sdfg: SDFG, pairs: Collection[str] = ()):
        self.node, self.state, self.sdfg = node, state, sdfg
        #: The containers that hold float pairs of complex numbers (``ComplexToRealPairs``): their connectors are arrays
        self.pairs = pairs
        #: The outputs whose value before the node runs the tasklet reads (:meth:`current`)
        self.reads: list[str] = []
        self.inputs = {e.dst_conn: e for e in state.in_edges(node) if not e.data.is_empty()}
        self.outputs = {e.src_conn: e for e in state.out_edges(node) if not e.data.is_empty()}
        self.xp = self.module([*self.inputs.values(), *self.outputs.values()])

    def on_gpu(self, edge: MultiConnectorEdge[Memlet]) -> bool:
        return self.sdfg.arrays[edge.data.data].storage in CUPY_STORAGES

    def module(self, edges: list[MultiConnectorEdge[Memlet]]) -> str:
        """``cupy`` or ``np``, from where the operands of ``edges`` live."""
        sides = {self.on_gpu(edge) for edge in edges}
        if len(sides) > 1:
            raise ValueError(f"{self.node.label}: operands on both the host and the GPU; copy them to one side first")
        return "cupy" if True in sides else "np"

    def connector_type(self, edge: MultiConnectorEdge[Memlet] | None) -> dtypes.pointer | None:
        """A pointer for one GPU element: the CuPy call takes it on the device, the host never dereferences it."""
        if edge is None or edge.data.subset.num_elements() != 1 or not self.on_gpu(edge):
            return None
        return dtypes.pointer(self.sdfg.arrays[edge.data.data].dtype)

    def squeezed(self, name: str, edge: MultiConnectorEdge[Memlet]) -> str:
        """The tasklet connector ``name`` with the extent-1 dims of its subset squeezed away."""
        subset = edge.data.subset
        if subset.num_elements() == 1:
            return name
        axes = tuple(i for i, size in enumerate(subset.size()) if size == 1)
        return f"{self.xp}.squeeze({name}, axis={axes})" if axes else name

    def __getitem__(self, conn: str) -> str:
        """The input ``conn`` as the tasklet reads it."""
        return self.squeezed(self.inputs[conn].dst_conn, self.inputs[conn])

    def coefficient(self, value, conn: str | None = None) -> str:
        """A ``value`` property and the runtime scalar of ``conn`` when it is connected, which multiplies the property
        or replaces it (``LibraryNode.composed_coefficients``)."""
        if conn not in self.inputs:
            return expr(value)
        return f"({expr(value)}) * {conn}" if conn in self.node.composed_coefficients else conn

    def single(self, conn: str) -> bool:
        """Whether the output ``conn`` is one element, which the tasklet assigns rather than copies into."""
        edge = self.outputs[conn]
        return edge.data.subset.num_elements() == 1 and edge.data.data not in self.pairs

    def current(self, conn: str) -> str:
        """The value the output ``conn`` holds before the node runs, read through an input connector of its own."""
        self.reads.append(conn)
        return f"{conn}_in"

    def prior(self, conn: str) -> str:
        """The value ``beta`` scales: what comes in on the input ``conn``, else what the output ``conn`` holds."""
        if conn in self.inputs:
            # The read of an in-out connector is renamed ``<conn>_in`` (``register``); its source may be another array
            return self.squeezed(f"{conn}_in", self.inputs[conn])
        return self.current(conn) if self.single(conn) else self.squeezed(conn, self.outputs[conn])

    def scaled_prior(self, conn: str, beta, beta_conn: str | None = None) -> str:
        """The term ``+ beta * C`` of an expression, empty for a ``beta`` of 0."""
        if beta_conn not in self.inputs and symbolic.equal_valued(0, beta):
            return ""
        return f" + {self.coefficient(beta, beta_conn)} * {self.prior(conn)}"

    def store(self, conn: str, value: str) -> str:
        """The statement that writes ``value`` to the output ``conn``."""
        if self.single(conn):
            return f"{conn} = {value}"
        return f'{self.xp}.copyto({self.squeezed(conn, self.outputs[conn])}, {value}, casting="unsafe")'


def pair_views(node: nodes.LibraryNode, state: SDFGState, names: Collection[str]) -> str:
    """The statements that view each connector of ``node`` on a container of ``names``, which ``ComplexToRealPairs``
    turns into float pairs ``(.., 2)``, as the complex array the node's code takes."""
    sdfg = state.sdfg
    edges = [(e.dst_conn, e) for e in state.in_edges(node)] + [(e.src_conn, e) for e in state.out_edges(node)]
    return "".join(
        f"{conn} = {conn}.view(np.{sdfg.arrays[e.data.data].dtype.as_numpy_dtype().name})[..., 0]\n"
        for conn, e in edges
        if conn is not None and e.data.data in names
    )


def register(
    node_type: type,
    body: Callable[[Operands], str],
    operands_type: type[Operands],
    implementation: str = IMPLEMENTATION,
) -> None:
    """Register ``body``, the code of the tasklet a node of ``node_type`` expands to, as its ``implementation``."""

    def expansion(node: nodes.LibraryNode, state: SDFGState, sdfg: SDFG, pairs: Collection[str] = ()) -> nodes.Tasklet:
        operands = operands_type(node, state, sdfg, pairs)
        # The body may refuse the node, so the graph changes only after it returns
        code = pair_views(node, state, pairs) + body(operands)
        # A tasklet cannot read and write one connector name, so the read edge of an in-out connector is renamed in
        # place before the edges move over to the tasklet; ``operands`` keeps it under the node's connector name
        for edge in state.in_edges(node):
            if edge.dst_conn in node.out_connectors:
                edge.dst_conn = f"{edge.dst_conn}_in"
        inputs = {
            f"{conn}_in" if conn in node.out_connectors else conn: operands.connector_type(operands.inputs.get(conn))
            for conn in node.in_connectors
        }
        for conn in operands.reads:
            read_output(state, node, operands.outputs[conn], f"{conn}_in")
            inputs[f"{conn}_in"] = operands.connector_type(operands.outputs[conn])
        outputs = {conn: operands.connector_type(operands.outputs.get(conn)) for conn in node.out_connectors}
        return nodes.Tasklet(node.label, inputs, outputs, code, language=dtypes.Language.Python)

    name = f"Expand{node_type.__name__}{implementation}"
    members = {"environments": [], "expansion": staticmethod(expansion), "reads_prior_operand": True}
    library.register_expansion(node_type, implementation)(type(name, (ExpandTransformation,), members))


def read_output(state: SDFGState, node: nodes.LibraryNode, edge: MultiConnectorEdge[Memlet], conn: str) -> None:
    """Wire the elements the output ``edge`` writes into ``node`` as the input ``conn``, through the node's scopes."""
    scopes = []
    entry = state.entry_node(node)
    while entry is not None:
        scopes.append(entry)
        entry = state.entry_node(entry)
    node.add_in_connector(conn)
    memlet = Memlet(data=edge.data.data, subset=copy_module.deepcopy(edge.data.subset))
    state.add_memlet_path(state.add_read(edge.data.data), *reversed(scopes), node, dst_conn=conn, memlet=memlet)


def literal(value, dtype: dtypes.typeclass) -> str:
    """A number property as a scalar of ``dtype``, so an integer seed stays exact; SymPy spells infinity ``oo``."""
    text = str(int(value)) if isinstance(value, (int, np.integer)) else str(value).replace("oo", "inf")
    number = dtype.as_numpy_dtype().type(text)
    return f"np.{number.dtype.name}({str(number)!r})"


def transposed(operand: str, transpose: bool) -> str:
    return f"{operand}.swapaxes(-1, -2)" if transpose else operand


def gemm(o: Operands) -> str:
    node = o.node
    value = f"{o.coefficient(node.alpha, '_alpha')} * ({transposed(o['_a'], node.transA)} @ {transposed(o['_b'], node.transB)})"
    return o.store("_c", value + o.scaled_prior("_c", node.beta, "_beta"))


def gemv(o: Operands) -> str:
    value = f"{o.coefficient(o.node.alpha, '_alpha')} * ({transposed(o['_A'], o.node.transA)} @ {o['_x']})"
    return o.store("_y", value + o.scaled_prior("_y", o.node.beta, "_beta"))


def dot(o: Operands) -> str:
    x = f"{o.xp}.conj({o['_x']})" if o.node.conjugate else o["_x"]
    return o.store("_result", f"{o.xp}.dot({x}, {o['_y']})")


def axpy(o: Operands) -> str:
    return o.store("_res", f"{o.coefficient(o.node.a)} * {o['_x']} + {o['_y']}")


def ger(o: Operands) -> str:
    return o.store("_res", f"{o.coefficient(o.node.alpha, '_alpha')} * {o.xp}.outer({o['_x']}, {o['_y']}) + {o['_A']}")


def batched_matmul(o: Operands) -> str:
    node = o.node
    value = f"{o.coefficient(node.alpha, '_alpha')} * ({transposed(o['_a'], node.transA)} @ {transposed(o['_b'], node.transB)})"
    return o.store("_c", value + o.scaled_prior("_c", node.beta, "_beta"))


def einsum(o: Operands) -> str:
    node = o.node
    inputs = ", ".join(o[conn] for conn in sorted(o.node.in_connectors) if conn not in ("_alpha", "_beta"))
    (output,) = node.out_connectors
    value = f"{o.coefficient(node.alpha, '_alpha')} * {o.xp}.einsum({node.einsum_str!r}, {inputs})"
    return o.store(output, value + o.scaled_prior(output, node.beta, "_beta"))


def cholesky(o: Operands) -> str:
    factor = f"{o.xp}.linalg.cholesky({o['_a']})"
    return o.store("_b", factor if o.node.lower else f"{factor}.conj().T")


def eigh(o: Operands) -> str:
    code = f"__w, __v = {o.xp}.linalg.eigh({o['_a']}, UPLO={'L' if o.node.lower else 'U'!r})"
    return "\n".join([code, *(o.store(conn, f"__{conn[1]}") for conn in ("_w", "_v") if conn in o.outputs)])


def triangular_solve(o: Operands) -> str:
    node = o.node
    module = "cupyx.scipy.linalg" if o.xp == "cupy" else "scipy.linalg"
    flags = f"trans={node.trans}, lower={node.lower}, unit_diagonal={node.unit_diagonal}"
    return o.store("_x", f"{module}.solve_triangular({o['_a']}, {o['_b']}, {flags})")


def lu(o: Operands) -> str:
    module = "cupyx.scipy.linalg" if o.xp == "cupy" else "scipy.linalg"
    factors = f"{module}.lu_factor({o['_a']})"
    return "\n".join((f"__lu, __piv = {factors}", o.store("_lu", "__lu"), o.store("_piv", "__piv")))


def lu_solve(o: Operands) -> str:
    module = "cupyx.scipy.linalg" if o.xp == "cupy" else "scipy.linalg"
    return o.store("_x", f"{module}.lu_solve(({o['_lu']}, {o['_piv']}), {o['_b']}, trans={o.node.trans})")


def inv(o: Operands) -> str:
    return o.store("_aout", f"{o.xp}.linalg.inv({o['_ain']})")


def solve(o: Operands) -> str:
    return o.store("_bout", f"{o.xp}.linalg.solve({o['_ain']}, {o['_bin']})")


def reduce(o: Operands) -> str:
    node = o.node
    kind = detect_reduction_type(node.wcr)
    if kind not in REDUCTIONS:
        raise NotImplementedError(f"{node.label}: no array function reduces with {node.wcr}")
    function = f"{o.xp}.{REDUCTIONS[kind]}"
    source, out = node.INPUT_CONNECTOR_NAME, node.OUTPUT_CONNECTOR_NAME
    axes = tuple(range(o.inputs[source].data.subset.dims())) if node.axes is None else tuple(node.axes)
    value = f"{function}({source}, axis={axes})"
    if not o.single(out):
        value = f"{o.xp}.reshape({value}, {out}.shape)"
    if node.identity is None:
        # Without an identity the reduction folds into what the output holds
        value = f"{function}({o.xp}.stack(({o.xp}.asarray({o.current(out)}), {value})), axis=0)"
    return f"{out} = {value}" if o.single(out) else f'{o.xp}.copyto({out}, {value}, casting="unsafe")'


def copy(o: Operands) -> str:
    src, dst = CopyLibraryNode.INPUT_CONNECTOR_NAME, CopyLibraryNode.OUTPUT_CONNECTOR_NAME
    value = src
    src_gpu, dst_gpu = o.on_gpu(o.inputs[src]), o.on_gpu(o.outputs[dst])
    if src_gpu and not dst_gpu:
        value = f"cupy.asnumpy({src})"
    elif dst_gpu and not src_gpu:
        value = f"cupy.asarray({src})"
    if o.single(dst):
        return f"{dst} = {value}"
    xp = "cupy" if dst_gpu else "np"
    return f'{xp}.copyto({dst}, {xp}.reshape({value}, {dst}.shape), casting="unsafe")'


def fill(o: Operands) -> str:
    out = FillLibraryNode.OUTPUT_CONNECTOR_NAME
    value = (
        FillLibraryNode.VALUE_CONNECTOR_NAME if FillLibraryNode.VALUE_CONNECTOR_NAME in o.inputs else repr(o.node.value)
    )
    return f"{out} = {value}" if o.single(out) else f'{o.xp}.copyto({out}, {value}, casting="unsafe")'


def tensor_transpose(o: Operands) -> str:
    # The axes name the dims of the operand as wired; only an operand of more dims has extent-1 dims to drop
    node, source, target = o.node, o.inputs["_inp_tensor"], o.outputs["_out_tensor"]
    whole = source.data.subset.dims() == len(node.axes)
    operand = "_inp_tensor" if whole else o["_inp_tensor"]
    value = f"{o.coefficient(node.alpha)} * {o.xp}.transpose({operand}, {tuple(node.axes)})"
    if symbolic.symstr(node.beta, cpp_mode=False) not in ("0", "0.0"):
        value += f" + {o.coefficient(node.beta)} * {'_out_tensor' if whole else o.squeezed('_out_tensor', target)}"
    if o.single("_out_tensor") or not whole:
        return o.store("_out_tensor", value)
    return f'{o.xp}.copyto(_out_tensor, {value}, casting="unsafe")'


def transpose(o: Operands) -> str:
    # Extent-1 dims drop on both sides, so a row or a column transposes as itself
    return o.store("_out", f"{o['_inp']}.T")


def tensor_dot(o: Operands) -> str:
    # The axes name the dims of the operands as wired, so the operands keep their extent-1 dims
    node = o.node
    axes = f"({list(node.left_axes)}, {list(node.right_axes)})"
    value = f"{o.xp}.tensordot(_left_tensor, _right_tensor, axes={axes})"
    if node.permutation:
        value = f"{o.xp}.transpose({value}, {list(node.permutation)})"
    if o.single("_out_tensor"):
        return f"_out_tensor = {value}"
    return f'{o.xp}.copyto(_out_tensor, {value}, casting="unsafe")'


def fourier_transform(o: Operands) -> str:
    # The node's factor scales the transform; the inverse is unnormalized, so it undoes the library's 1 / n
    node = o.node
    axes = normalize_fft_axes(o.inputs["_inp"].data.subset.dims(), node.axes)
    fft, factor = f"{o.xp}.fft", o.coefficient(node.factor)
    if isinstance(node, IFFT):
        name = "irfftn" if node.half_spectrum else "ifftn"
        value = f"{factor} * np.prod(__s) * {fft}.{name}(_inp, s=__s, axes={axes})"
        code = f"__s = ({', '.join(f'_out.shape[{a}]' for a in axes)},)\n"
    else:
        value = f"{factor} * {fft}.{'rfftn' if node.half_spectrum else 'fftn'}(_inp, axes={axes})"
        code = ""
    return code + f'{o.xp}.copyto(_out, {value}, casting="unsafe")'


def scatter_conflict_check(o: Operands) -> str:
    # The flag is a host value whatever side the indices live on
    indices = o[ScatterConflictCheck.INPUT_CONNECTOR_NAME]
    return f"{ScatterConflictCheck.OUTPUT_CONNECTOR_NAME} = int({o.xp}.unique({indices}).size != {indices}.size)"


#: The array function of each scan op that has one; the others fold by doubling.
CUMULATIVE = {scan_node.ScanOp.SUM: "cumsum", scan_node.ScanOp.PRODUCT: "cumprod"}
#: Each scalar scan op as the elementwise function folding two arrays.
SCAN_FOLDS = {
    scan_node.ScanOp.SUM: "{xp}.add",
    scan_node.ScanOp.PRODUCT: "{xp}.multiply",
    scan_node.ScanOp.MIN: "{xp}.minimum",
    scan_node.ScanOp.MAX: "{xp}.maximum",
}
SCAN_IDENTITIES = {scan_node.ScanOp.SUM: "0", scan_node.ScanOp.PRODUCT: "1"}
AFFINE = scan_node.ScanOp.AFFINE


def doubling(update: str, stride: str = "1") -> str:
    """A prefix fold in log2(n) whole-array steps (Hillis-Steele), ``update`` run at each shift ``__ss``. From the
    shift ``stride``, each residue class of the index modulo ``stride`` folds on its own."""
    return f"__ss = {stride}\nwhile __ss < __sy.shape[0]:\n    {update}\n    __ss *= 2\n"


def scan_seed(node: scan_node.Scan, dtype: dtypes.typeclass, chain: int = 0) -> str | None:
    """The value the scan starts from, in the order :func:`~dace.libraries.standard.nodes.scan.chain_seed` picks it."""
    if scan_node.init_connector(chain) in node.in_connectors:
        return scan_node.init_connector(chain)
    if node.op is scan_node.ScanOp.AFFINE:
        return "0"
    if node.identity is not None:
        return literal(node.identity, dtype)
    return SCAN_IDENTITIES.get(node.op)


def value_scan(node: scan_node.Scan, xp: str, seed: str | None, stride: str) -> str:
    """The code scanning ``__sy`` in place with one of the scalar ops, from ``seed``."""
    fold = SCAN_FOLDS[node.op].format(xp=xp)
    if stride != "1":
        # Each residue class starts from its first element, as the pure expansion's class loop does
        return doubling(f"__sy[__ss:] = {fold}(__sy[__ss:], __sy[:-__ss])", stride)
    if node.op in CUMULATIVE:
        code = f"__sy = {xp}.{CUMULATIVE[node.op]}(__sy)\n"
    else:
        code = doubling(f"__sy[__ss:] = {fold}(__sy[__ss:], __sy[:-__ss])")
    if seed is not None:
        code += f"__sy = {fold}({seed}, __sy)\n"
    if node.exclusive:
        if seed is None:
            raise ValueError(f"{node.label}: an exclusive {node.op.value} scan needs an identity")
        code += f"__sy = {xp}.concatenate(({xp}.full(1, {seed}, __sy.dtype), __sy))[:__sy.shape[0]]\n"
    return code


def scan(o: Operands) -> str:
    node = o.node
    strided = not symbolic.equal_valued(1, node.stride)
    if node.op in (scan_node.ScanOp.LINEAR2, scan_node.ScanOp.MOEBIUS):
        raise NotImplementedError(f"{node.label}: a {node.op.value} scan has no CuPy form")
    if (node.chains != 1 and strided) or not symbolic.equal_valued(1, node.segments):
        raise NotImplementedError(f"{node.label}: the CuPy scan takes unit-stride chains or one strided chain")
    return "\n".join(chain_scan(o, chain) for chain in range(node.chains))


def chain_scan(o: Operands, chain: int) -> str:
    """The code of the independent scan chain ``chain`` of ``o.node``."""
    node, xp = o.node, o.xp
    out = scan_node.out_connector(chain)
    seed = scan_seed(node, o.sdfg.arrays[o.outputs[out].data.data].dtype, chain)
    stride = symbolic.symstr(node.stride, cpp_mode=False)
    if stride != "1" and (node.exclusive or (seed == scan_node.init_connector(chain) and node.op is not AFFINE)):
        raise NotImplementedError(f"{node.label}: a strided CuPy scan is inclusive and takes no seed but an affine one")
    # One element binds as its value; the scan walks a one-dim array
    code = f"__sy = {xp}.array({o[scan_node.in_connector(chain)]}, ndmin=1)\n"
    if node.op is AFFINE:
        if node.exclusive:
            raise NotImplementedError(f"{node.label}: an exclusive affine scan has no CuPy form")
        # The doubling composes the affine maps ``x -> a*x + b``; the seed enters through the composed slope
        code += f"__sa = {xp}.array({o[scan_node.coef_connector(chain)]}, ndmin=1)\n"
        code += doubling(
            "__sy[__ss:] = __sa[__ss:] * __sy[:-__ss] + __sy[__ss:]\n    __sa[__ss:] = __sa[__ss:] * __sa[:-__ss]",
            stride,
        )
        if stride != "1" and seed == scan_node.init_connector(chain):
            # One seed per residue class, the carrier's element before the class starts
            seed = f"{xp}.asarray({o[seed]})[{xp}.arange(__sy.shape[0]) % ({stride})]"
        code += f"__sy = __sy + __sa * ({seed})\n"
    else:
        code += value_scan(node, xp, seed, stride)
    return code + o.store(out, "__sy[0]" if o.single(out) else "__sy")


def arg_reduce(o: Operands) -> str:
    # Both answers are host values whatever side the operand lives on. The loop seeds from element 0 and a NaN never
    # compares true, so a NaN seed is the answer and any other NaN is skipped (``nanarg``); ``tie='last'`` keeps the
    # last extreme, the first one of the reversed scan.
    node = o.node
    values = o["_in"] if not node.transform else f"{node.transform}({o['_in']})"
    find = f"{o.xp}.nanarg{node.op}"
    pick = f"{find}(__arv)" if node.tie == "first" else f"__arv.size - 1 - {find}(__arv[::-1])"
    code = f"__arv = {o.xp}.ravel({values})\n_out_idx = 0 if __arv[0] != __arv[0] else int({pick})\n"
    return code + ("_out_val = __arv[_out_idx].item()" if "_out_val" in o.outputs else "")


class Elementwise(ast.NodeTransformer):
    """A predicate over a whole index range: ``and`` / ``or`` / ``not`` and a chained comparison become the logical
    array functions, a conditional expression ``where``, and an array subscript is clamped into the array, since a
    guard such as ``i > 0 and a[i - 1]`` no longer short-circuits the read it guards; the guard still decides the
    lanes it covered."""

    def __init__(self, xp: str, arrays: set[str]) -> None:
        self.xp, self.arrays = xp, arrays

    def call(self, function: str, args: list[ast.expr]) -> ast.Call:
        return ast.Call(ast.Attribute(ast.Name(self.xp, ast.Load()), function, ast.Load()), args, [])

    def fold(self, function: str, values: list[ast.expr]) -> ast.expr:
        result = values[0]
        for value in values[1:]:
            result = self.call(function, [result, value])
        return result

    def visit_BoolOp(self, node: ast.BoolOp) -> ast.expr:
        self.generic_visit(node)
        return self.fold("logical_and" if isinstance(node.op, ast.And) else "logical_or", node.values)

    def visit_Compare(self, node: ast.Compare) -> ast.expr:
        self.generic_visit(node)
        operands = [node.left, *node.comparators]
        pairs = [ast.Compare(left, [op], [right]) for left, op, right in zip(operands, node.ops, operands[1:])]
        return self.fold("logical_and", pairs)

    def visit_IfExp(self, node: ast.IfExp) -> ast.expr:
        self.generic_visit(node)
        return self.call("where", [node.test, node.body, node.orelse])

    def visit_UnaryOp(self, node: ast.UnaryOp) -> ast.expr:
        self.generic_visit(node)
        return self.call("logical_not", [node.operand]) if isinstance(node.op, ast.Not) else node

    def visit_Subscript(self, node: ast.Subscript) -> ast.expr:
        self.generic_visit(node)
        if not (isinstance(node.value, ast.Name) and node.value.id in self.arrays):
            return node
        index = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
        clamped = [
            self.call("clip", [i, ast.Constant(0), ast.parse(f"{node.value.id}.shape[{dim}] - 1", mode="eval").body])
            for dim, i in enumerate(index)
        ]
        node.slice = ast.Tuple(clamped, ast.Load()) if len(clamped) > 1 else clamped[0]
        return node


def find_first(o: Operands) -> str:
    # The predicate is tested over the whole range at once; the answer is a host value
    node, xp = o.node, o.xp
    begin, end = (symbolic.symstr(bound, cpp_mode=False) for bound in (node.begin, node.end))
    arrays = {conn for conn, edge in o.inputs.items() if edge.data.subset.num_elements() != 1}
    predicate = ast.unparse(Elementwise(xp, arrays).visit(ast.parse(node.predicate, mode="eval")))
    return (
        f"{INDEX_NAME} = {xp}.arange({begin}, max({begin}, {end}), dtype={xp}.int64)\n"
        f"__ffm = {xp}.broadcast_to({xp}.asarray({predicate}, dtype={xp}.bool_), {INDEX_NAME}.shape)\n"
        f"_out_idx = int({INDEX_NAME}[{xp}.argmax(__ffm)]) if bool(__ffm.any()) else ({end})"
    )


class CrossDeviceOperands(Operands):
    """A copy, a node whose answers stay on the host, or a scan seeded from a host scalar may read on one side and
    write on the other."""

    def module(self, edges: list[MultiConnectorEdge[Memlet]]) -> str:
        return "cupy" if any(self.on_gpu(edge) for edge in edges) else "np"


for node_type, body in (
    (Gemm, gemm),
    (Gemv, gemv),
    (Dot, dot),
    (Axpy, axpy),
    (Ger, ger),
    (BatchedMatMul, batched_matmul),
    (Einsum, einsum),
    (Cholesky, cholesky),
    (Eigh, eigh),
    (Inv, inv),
    (Solve, solve),
    (TriangularSolve, triangular_solve),
    (LU, lu),
    (LUSolve, lu_solve),
    (Reduce, reduce),
    (FillLibraryNode, fill),
    (TensorTranspose, tensor_transpose),
    (Transpose, transpose),
    (TensorDot, tensor_dot),
    (FFT, fourier_transform),
    (IFFT, fourier_transform),
):
    register(node_type, body, Operands)
register(CopyLibraryNode, copy, CrossDeviceOperands)
register(ScatterConflictCheck, scatter_conflict_check, CrossDeviceOperands)
register(scan_node.Scan, scan, CrossDeviceOperands)
register(ArgReduce, arg_reduce, CrossDeviceOperands)
register(FindFirst, find_first, CrossDeviceOperands)
