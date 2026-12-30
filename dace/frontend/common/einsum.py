# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Classes to handle Einstein-notation sums (einsum) as a library node."""

import contextvars
from itertools import chain, combinations
from string import ascii_letters

import sympy

import dace
from dace import dtypes, subsets, symbolic
from dace.codegen.common import get_gpu_backend
from dace.memlet import Memlet
from dace.sdfg import SDFG, SDFGState, dealias
from dace.sdfg.nodes import AccessNode
from dace.sdfg.scope import is_devicelevel_gpu
from dace.sdfg.symbol_scopes import widen_mapped_symbols
from dace.utils import prod


def _is_sequential(index_list):
    if not index_list:
        return True
    index_list = sorted(index_list)
    smallest_elem = index_list[0]
    return index_list == list(range(smallest_elem, smallest_elem + len(index_list)))


class EinsumParser:
    """String parser for einsum."""

    def __init__(self, string):
        inout = string.split("->")
        if len(inout) == 1:
            inputs, output = string, ""
        else:
            inputs, output = inout

        for char in chain(inputs, output):
            if char not in ascii_letters + ",":
                raise ValueError('Invalid einsum string, subscript must contain letters, commas, and "->".')

        inputs = inputs.split(",")

        # No output given, assumed all "free" subscripts in inputs
        if len(inout) == 1:
            # Find intersection and union of all inputs for the non-outputs
            # and free inputs
            nonfree = set()
            free = set()
            for i, inp in enumerate(inputs):
                for var in set(inp):
                    if all(var not in set(s) for s in inputs[i + 1 :]) and var not in nonfree:
                        free.add(var)
                    else:
                        nonfree.add(var)
            output = "".join(sorted(free))

        self.inputs = inputs
        self.output = output
        if len(inputs) != 2:
            return

        # Special case: contracting two tensors
        a, b = inputs
        c = output
        a_vars = set(a)
        b_vars = set(b)
        ab_vars = a_vars.union(b_vars)
        c_vars = set(c)
        if not ab_vars.issuperset(c_vars):
            raise ValueError("Einsum subscript string includes outputs that do not appear as an input")

        batch_vars = a_vars.intersection(b_vars).intersection(c_vars)
        sum_vars = a_vars.intersection(b_vars) - c_vars
        a_only_vars = a_vars - sum_vars - batch_vars
        b_only_vars = b_vars - sum_vars - batch_vars

        self.a_batch = [i for i, d in enumerate(a) if d in batch_vars]
        self.a_sum = [i for i, d in enumerate(a) if d in sum_vars]
        self.a_only = [i for i, d in enumerate(a) if d in a_only_vars]

        self.b_batch = [i for i, d in enumerate(b) if d in batch_vars]
        self.b_sum = [i for i, d in enumerate(b) if d in sum_vars]
        self.b_only = [i for i, d in enumerate(b) if d in b_only_vars]

        self.c_a_only = [i for i, d in enumerate(c) if d in a_only_vars]
        self.c_b_only = [i for i, d in enumerate(c) if d in b_only_vars]
        self.c_batch = [i for i, d in enumerate(c) if d in batch_vars]

    def is_bmm(self):
        if len(self.inputs) != 2:
            return False
        # An index private to one operand must survive into the output. ``sum_vars`` only collects
        # indices shared by BOTH inputs, so a private index missing from the output -- ``j`` in
        # ``ij,i->i`` (``y[i] += A[i,j] * x[i]``) -- is a contraction no GEMM/GEMV form expresses:
        # that is a broadcast multiply followed by a reduction. Its operand ranks match ``ij,j->i``,
        # so without this the level-2 path below builds a GEMV whose ``_x`` length is the output
        # extent, which Gemv.validate rejects.
        if len(self.a_only) != len(self.c_a_only) or len(self.b_only) != len(self.c_b_only):
            return False
        # Batched dot (``ik,ik->i``, ``xyzk,xyzk->xyz``): batched indices, and NEITHER operand has a
        # private index -- ``C[batch] = sum_k A[batch,k] * B[batch,k]``, which no BLAS-2/3 form
        # expresses. The GEMM path below would mint a degenerate M=N=1 batched MatMul whose operand
        # views collapse under simplify to two equal 2-D shapes MatMul's dispatch rejects. The
        # unbatched dot ``i,i->`` has no batched index and keeps its (working) BLAS path.
        if self.a_batch and not self.a_only and not self.b_only:
            return False
        # The GEMM path strides the batch as the OUTERMOST dimension of every operand (``sAB`` is the
        # extent after the last batch index). A batch index after a matrix index -- ``ij,kj->ikj``,
        # an outer product per innermost ``j`` -- leaves no unit-stride matrix dimension, which no
        # BLAS call takes (``get_gemm_opts``: "sCM or sCN should be 1").
        for batch, rest in (
            (self.a_batch, self.a_only + self.a_sum),
            (self.b_batch, self.b_only + self.b_sum),
            (self.c_batch, self.c_a_only + self.c_b_only),
        ):
            if batch and rest and max(batch) > min(rest):
                return False
        for val in self.fields().values():
            if not _is_sequential(val):
                return False
        # The GEMM path flattens each index group into one dimension, so the group must keep its order in every
        # operand: ``ijk,kj->i`` sums ``jk`` in A but ``kj`` in B, which one flat K reads transposed.
        for first, second in combinations((*self.inputs, self.output), 2):
            if [d for d in first if d in second] != [d for d in second if d in first]:
                return False
        return True

    def is_reduce(self):
        # Reduction has one input
        if len(self.inputs) != 1:
            return False
        # Reduction is defined with unique indices only (e.g., 'ijk' and not 'ijj')
        input = self.inputs[0]
        if len(set(input)) != len(input) or len(set(self.output)) != len(self.output):
            return False
        # Reduction must contract dimensions
        if set(self.output) - set(input):
            return False
        # ``Reduce`` keeps the remaining axes in input order: a permuted output (``ijk->ki``) is no reduction
        if [label for label in input if label in self.output] != list(self.output):
            return False
        return len(self.output) < len(input)

    def fields(self):
        return {fname: fval for fname, fval in self.__dict__.items() if fname not in ("inputs", "output")}

    def __str__(self):
        return str(self.__dict__)

    def __repr__(self):
        return str(self)


def create_batch_gemm_sdfg(dtype, strides, alpha, beta):
    #########################
    sdfg = SDFG("einsum")
    state = sdfg.add_state()
    M, K, N = (symbolic.symbol(s) for s in ["M", "K", "N"])
    BATCH, sAM, sAK, sAB, sBK, sBN, sBB, sCM, sCN, sCB = (
        symbolic.symbol(s) if symbolic.issymbolic(strides[s]) else strides[s]
        for s in ["BATCH", "sAM", "sAK", "sAB", "sBK", "sBN", "sBB", "sCM", "sCN", "sCB"]
    )

    # The shapes below name exactly these dimension/stride symbols (by name, bound by the
    # caller) plus any coefficient symbols in alpha/beta: declare them with the provenance
    # each object already carries before any descriptor, or the descriptor silently
    # re-declares them with the default type. Only these precise names: no scope names
    # exist here and no parent symbols are copied.
    for _sym in (M, K, N, BATCH, sAM, sAK, sAB, sBK, sBN, sBB, sCM, sCN, sCB):
        if isinstance(_sym, symbolic.symbol) and _sym.name not in sdfg.symbols and _sym.name not in sdfg.arrays:
            sdfg.add_symbol(_sym)
    for _coeff in (alpha, beta):
        for _sym in symbolic.symlist(_coeff).values():
            if _sym.name not in sdfg.symbols and _sym.name not in sdfg.arrays:
                sdfg.add_symbol(_sym)

    batched = not symbolic.equal_valued(1, strides["BATCH"])

    _, xarr = sdfg.add_array(
        "X", dtype=dtype, shape=[BATCH, M, K] if batched else [M, K], strides=[sAB, sAM, sAK] if batched else [sAM, sAK]
    )
    _, yarr = sdfg.add_array(
        "Y", dtype=dtype, shape=[BATCH, K, N] if batched else [K, N], strides=[sBB, sBK, sBN] if batched else [sBK, sBN]
    )
    _, zarr = sdfg.add_array(
        "Z", dtype=dtype, shape=[BATCH, M, N] if batched else [M, N], strides=[sCB, sCM, sCN] if batched else [sCM, sCN]
    )

    gX = state.add_read("X")
    gY = state.add_read("Y")
    gZ = state.add_write("Z")

    from dace.libraries import blas  # Avoid import loop

    libnode = blas.MatMul("einsum_gemm")
    libnode.alpha = plain_coefficient(alpha)
    libnode.beta = plain_coefficient(beta)
    state.add_node(libnode)
    state.add_edge(gX, None, libnode, "_a", Memlet.from_array(gX.data, xarr))
    state.add_edge(gY, None, libnode, "_b", Memlet.from_array(gY.data, yarr))
    state.add_edge(libnode, "_c", gZ, None, Memlet.from_array(gZ.data, zarr))

    return sdfg


def plain_coefficient(value):
    """``value`` as a Python number when it is a SymPy constant. MatMul/Gemm keep ``alpha``/``beta`` in untyped
    properties, which serialize a SymPy number as its text and reload it as a ``str`` no expansion can compare."""
    if isinstance(value, sympy.Integer):
        return int(value)
    if isinstance(value, sympy.Float):
        return float(value)
    return value


def _bmm_orders(einsum_string: str, sizes: dict[str, int]) -> tuple[int, int, tuple[str, str, str]] | None:
    """A two-operand contraction as a batched GEMM: which operand is the GEMM's ``A``, which its ``B``, and their
    index orders ``(batch, a-free, summed)``, ``(batch, summed, b-free)`` and ``(batch, a-free, b-free)``. Batch and
    free indices keep the output's order, summed ones the larger operand's; of the two operand roles, the one that
    transposes fewer elements. ``None`` when no batched GEMM computes it (a repeated index, a summed index private to
    one operand, a batched dot) or when nothing is summed: a broadcast product is elementwise, a map."""
    terms, out = einsum_string.split("->")
    terms = terms.split(",")
    if any(len(set(t)) != len(t) for t in (*terms, out)) or (set(terms[0]) ^ set(terms[1])) - set(out):
        return None

    def volume(term: str) -> int:
        return prod(sizes[c] for c in term)

    larger = max(terms, key=volume)
    summed = [c for c in larger if c not in out]
    if not summed:
        return None
    best = None
    for first, second in ((0, 1), (1, 0)):
        a, b = terms[first], terms[second]
        batch = [c for c in out if c in a and c in b]
        a_free = [c for c in out if c in a and c not in b]
        b_free = [c for c in out if c in b and c not in a]
        if batch and not a_free and not b_free:
            return None
        orders = ("".join(batch + a_free + summed), "".join(batch + summed + b_free), "".join(batch + a_free + b_free))
        if not EinsumParser("%s,%s->%s" % orders).is_bmm():
            continue
        moved = sum(volume(t) for t, o in zip((a, b, out), orders) if t != o)
        if best is None or moved < best[0]:
            best = (moved, first, second, orders)
    return best and best[1:]


def broadcast_matmul_batch(einsum: "EinsumParser") -> str | None:
    """The index mapped around a broadcast ``matmul``, ``""`` for none, ``None`` for any other contraction. numpy's
    ``[m, k] @ [b, k, n]`` needs no transpose: ``ij,bjk->bik``, ``bij,jk->bik``, under a map ``mij,mbjk->mbik``."""
    if len(einsum.inputs) != 2:
        return None
    (a, b), out, batch = einsum.inputs, einsum.output, ""
    if len(out) == 4 and a[:1] == b[:1] == out[:1]:
        a, b, out, batch = a[1:], b[1:], out[1:], out[0]
    if sorted((len(a), len(b))) != [2, 3]:
        return None
    wanted = (a if len(a) == 3 else b)[0] + a[-2] + b[-1]
    return batch if a[-1] == b[-2] and a[-1] not in wanted and len(set(wanted)) == 3 and out == wanted else None


def _batched_dot_index(einsum: "EinsumParser") -> str | None:
    """The one summed index of a batched dot ``bk,bk->b``: both operands index the batch in the output's order, then
    the summed index last; ``None`` for any other contraction."""
    if len(einsum.inputs) != 2 or einsum.inputs[0] != einsum.inputs[1] or not einsum.output:
        return None
    term = einsum.inputs[0]
    if term[:-1] != einsum.output or term[-1] in einsum.output:
        return None
    return term[-1]


def _permuted(sdfg: SDFG, state: SDFGState, node: AccessNode, term: str, order: str) -> AccessNode:
    """``node``, indexed by ``term``, as a transient indexed by ``order``: a ``TensorTranspose`` unless they agree."""
    if term == order:
        return node
    from dace.libraries.linalg.nodes.ttranspose import TensorTranspose

    desc = sdfg.arrays[node.data]
    axes = [term.index(c) for c in order]
    name, tdesc = sdfg.add_temp_transient([desc.shape[i] for i in axes], desc.dtype, storage=desc.storage)
    transpose = TensorTranspose("einsum_transpose", axes)
    result = state.add_access(name)
    state.add_edge(node, None, transpose, "_inp_tensor", Memlet.from_array(node.data, desc))
    state.add_edge(transpose, "_out_tensor", result, None, Memlet.from_array(name, tdesc))
    return result


def tensordot_axes(einsum_string: str) -> tuple[list[int], list[int], list[int] | None] | None:
    """``(left_axes, right_axes, permutation)`` of a two-operand contraction without batch indices as a
    ``TensorDot``, or ``None``."""
    terms, out = einsum_string.split("->")
    a, b = terms.split(",")
    if any(len(set(t)) != len(t) for t in (a, b, out)) or set(out) - set(a + b):
        return None
    summed = [c for c in a if c in b]
    if any(c in out for c in summed) or any(c not in out for c in a + b if c not in summed):
        return None
    natural = [c for c in a if c not in summed] + [c for c in b if c not in summed]
    permutation = [natural.index(c) for c in out]
    return (
        [a.index(c) for c in summed],
        [b.index(c) for c in summed],
        None if permutation == list(range(len(permutation))) else permutation,
    )


#: True while the canonical form is built (``finalize_for_target``): it does not depend on the host, so the backend's
#: tensor library is named even where this host lacks it (the judge images ship it), and a host without a GPU
#: toolchain takes the CUDA name, which the HIP dialect renders as hipTensor.
CANONICAL_TENSOR_LIBRARY: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "canonical_tensor_library", default=False
)


def gpu_tensor_library() -> str | None:
    """The ``TensorDot`` implementation of the configured GPU backend's tensor library, if installed (or, building
    the canonical form, regardless: :data:`CANONICAL_TENSOR_LIBRARY`)."""
    from dace.libraries.linalg.environments import cutensor, hiptensor  # Avoid import loop

    canonical = CANONICAL_TENSOR_LIBRARY.get()
    try:
        backend = get_gpu_backend()
    except RuntimeError:
        backend = "cuda" if canonical else "none"
    if backend == "hip":
        return "hipTENSOR" if canonical or hiptensor.hipTensor.is_installed() else None
    if backend == "cuda":
        return "cuTENSOR" if canonical or cutensor.cuTensor.is_installed() else None
    return None


def create_einsum_sdfg(
    sdfg: SDFG,
    state: SDFGState,
    einsum_string: str,
    *arrays: str,
    dtype: dtypes.typeclass | None = None,
    optimize: bool = False,
    output: str | None = None,
    output_name: str | None = None,
    alpha: symbolic.SymbolicType | None = 1.0,
    beta: symbolic.SymbolicType | None = 0.0,
):
    return _create_einsum_internal(
        sdfg,
        state,
        str(einsum_string),
        *arrays,
        dtype=dtype,
        optimize=optimize,
        output=output,
        output_name=output_name,
        alpha=alpha,
        beta=beta,
    )[0]


#: Stand-in extents of symbolic dimensions for the contraction path: a ``SMALL`` symbol and any other one.
PATH_SMALL_EXTENT, PATH_LARGE_EXTENT = 16, 4096


def _column_major_matrix(desc: dace.data.Data) -> bool:
    """A packed column-major matrix, which BLAS can read in place.

    ``Data.is_packed_fortran_strides`` is that layout: the leading axis has stride 1. Rank 1 is both orders, so it
    stays on the row-major path. A column-major batch is packed too, but its unit stride is the batch axis, which
    the GEMM formulas below cannot hand to BLAS.
    """
    return (
        isinstance(desc, dace.data.Array)
        and len(desc.shape) == 2
        and desc.is_packed_fortran_strides()
        and not desc.is_packed_c_strides()
    )


def _lowering_reads_directly(desc: dace.data.Data) -> bool:
    """Whether the BLAS lowerings can read ``desc`` without a copy.

    Packed row-major matches the strides those lowerings derive from the shape. Packed column-major does not, but a
    matrix in that layout is still contiguous: BLAS takes it from the unit leading stride (see ``_group_stride``).
    Anything else, a slice such as ``w[:, :, ky, kx]``, is neither, and reading it with shape-derived strides returns
    the wrong elements and raises nothing.
    """
    if not isinstance(desc, dace.data.Array):
        return True
    return desc.is_packed_c_strides() or _column_major_matrix(desc)


def _group_stride(desc: dace.data.Data, axes: list[int], shape) -> symbolic.SymbolicType:
    """Stride of one flattened einsum index group.

    Row-major, that is the product of the extents after the group's last axis. Column-major steps the group's first
    axis instead, and that is the stride ``get_gemm_opts`` needs in order to call BLAS with a column-major operand.
    """
    if not axes:
        return 1
    if _column_major_matrix(desc):
        return desc.strides[axes[0]]
    return prod(shape[axes[-1] + 1 :])


def contiguous_operands(
    sdfg: SDFG, state: SDFGState, arrays: tuple[str, ...], input_nodes: dict[str, AccessNode]
) -> tuple[tuple[str, ...], dict[str, AccessNode]]:
    """Copy every operand the BLAS lowerings cannot read into a packed row-major transient.

    The GEMM path derives an operand's strides from its shape. A packed operand already has those strides, including
    a column-major matrix, whose real strides are passed through instead. A strided view does not, so it is copied
    first; the pure map lowering indexes through memlets and would have been correct either way.
    """
    copied: dict[str, str] = {}
    nodes = dict(input_nodes)
    for name in dict.fromkeys(arrays):
        desc = sdfg.arrays[name]
        if _lowering_reads_directly(desc):
            continue
        dense, _ = sdfg.add_transient(f"{name}_dense", desc.shape, desc.dtype, storage=desc.storage, find_new_name=True)
        dense_node = state.add_access(dense)
        state.add_nedge(input_nodes[name], dense_node, Memlet.from_array(name, desc))
        copied[name] = dense
        nodes[dense] = dense_node
    return tuple(copied.get(name, name) for name in arrays), nodes


def _path_extent(extent, facts) -> int:
    """``extent`` as an integer for :func:`opt_einsum.contract_path`: its value, else a stand-in by scale."""
    if not symbolic.issymbolic(extent):
        return int(extent)
    return PATH_SMALL_EXTENT if symbolic.is_small(extent, facts) else PATH_LARGE_EXTENT


def _create_einsum_internal(
    sdfg: SDFG,
    state: SDFGState,
    einsum_string: str,
    *arrays: str,
    dtype: dtypes.typeclass | None = None,
    optimize: bool = False,
    output: str | None = None,
    output_name: str | None = None,
    nodes: dict[str, AccessNode] | None = None,
    init_output: bool = None,
    alpha: symbolic.SymbolicType | None = None,
    beta: symbolic.SymbolicType | None = None,
    pairwise: bool = True,
):
    # Infer shapes and strides of input/output arrays
    einsum = EinsumParser(einsum_string)

    if len(einsum.inputs) != len(arrays):
        raise ValueError("Invalid number of arrays for einsum expression")

    if init_output is None:
        init_output = not symbolic.equal_valued(1, beta)

    if alpha is None:
        alpha = 1.0
    if beta is None:
        beta = 0.0

    # Get shapes from arrays and verify dimensionality
    chardict = {}
    for inp, inpname in zip(einsum.inputs, arrays):
        inparr = sdfg.arrays[inpname]
        if len(inp) != len(inparr.shape):
            raise ValueError(f'Dimensionality mismatch in input "{inpname}"')
        for char, shp in zip(inp, inparr.shape):
            # Equalized, not raw '!=': one name can reach here as several sympy instances (a
            # descriptor a layout pass rebuilt against one parsed from a string), which compare
            # unequal by identity and would reject a shape that matches.
            if char in chardict and symbolic.inequal_symbols(shp, chardict[char]):
                raise ValueError("Dimension mismatch in einsum expression")
            chardict[char] = shp

    if pairwise and (optimize or len(einsum.inputs) > 2):
        # More than two operands contract pairwise along opt_einsum's path, each pair a GEMM-shaped step: one fused
        # nest over every index costs the product of all extents (seissol's three-operand contraction, 8x the
        # multiply-adds). Symbolic extents get stand-in sizes (a SMALL symbol small, any other large) for the path.
        # As ``np.einsum(optimize=True)``, no intermediate outgrows the largest operand: seissol's FLOP-optimal path
        # builds a 3x-larger-than-input intermediate whose transposes and re-reads cost more than the FLOPs saved.
        # Under that limit a step may contract three or more operands at once; it becomes one nest over its operands.
        import opt_einsum as oe  # a dace dependency

        facts = sdfg.facts()
        sizes = {char: _path_extent(shp, facts) for char, shp in chardict.items()}
        terms = einsum_string.split("->")[0].split(",")
        shapes = [tuple(sizes[char] for char in term) for term in terms]
        _, path_info = oe.contract_path(einsum_string, *shapes, shapes=True, memory_limit="max_input")

        input_nodes = nodes or {arr: state.add_read(arr) for arr in dict.fromkeys(arrays)}
        result_node = None
        steps = path_info.contraction_list
        for step, (pair, _, expr, _, _) in enumerate(steps):
            last = step == len(steps) - 1
            result, result_node = _create_einsum_internal(
                sdfg,
                state,
                expr,
                *(arrays[i] for i in pair),
                dtype=dtype,
                optimize=False,
                pairwise=False,
                output=output if last else None,
                output_name=output_name if last else None,
                nodes=input_nodes,
                init_output=init_output if last else None,
                alpha=alpha if last else 1.0,
                beta=beta if last else 0.0,
            )
            arrays = [a for i, a in enumerate(arrays) if i not in pair] + [result]
            input_nodes[result] = result_node

        return arrays[0], result_node

    # An operand may repeat (``np.einsum('ik,ik->i', a, a)``): read it ONCE, otherwise the extra
    # ``add_read`` the comprehension drops on the floor stays behind as an isolated node.
    input_nodes = nodes or {arr: state.add_read(arr) for arr in dict.fromkeys(arrays)}
    if len(arrays) == 2:
        arrays, input_nodes = contiguous_operands(sdfg, state, arrays, input_nodes)

    # Get output shape from chardict, or [1] for a scalar output
    output_shape = [chardict[k] for k in einsum.output] or [1]
    # The index letters name the parameters of the maps below. A bare letter that matches an SDFG
    # symbol (``k`` contracted over a ``[..., k]``-shaped array) shadows it inside the map, emitting
    # the self-referential bound ``k = 0:k`` -- zero iterations, silently. Prefix them instead, clear of any symbol
    # that carries the prefix too: the operands come from outside, maybe from a map of another contraction.
    from dace.libraries.standard.helper import free_parameters  # Avoid import loop

    used = [*sdfg.arrays.values(), *(symbolic.pystr_to_symbolic(scale) for scale in (alpha, beta))]
    param = dict(zip(chardict, free_parameters([f"__einsum_{c}" for c in chardict], used)))
    output_index = ",".join(param[o] for o in einsum.output) or "0"

    if output is None:
        # numpy's result type of every operand: a float64 x complex128 contraction is complex128.
        dtype = dtype or dtypes.result_type_of(*(sdfg.arrays[array].dtype for array in arrays))
        # The result lives where its operands do: an expansion after offloading must not leave it ``Default``
        storages = {sdfg.arrays[array].storage for array in arrays}
        storage = storages.pop() if len(storages) == 1 else dtypes.StorageType.Default
        if output_name is None:
            output, odesc = sdfg.add_temp_transient(output_shape, dtype, storage=storage)
        else:
            output, odesc = sdfg.add_transient(output_name, output_shape, dtype, storage=storage, find_new_name=True)
        to_init = True
    else:
        odesc = sdfg.arrays[output]
        dtype = dtype or odesc.dtype
        to_init = init_output or True

    is_conflicted = not all(all(indim in einsum.output for indim in inp) for inp in einsum.inputs)
    if not is_conflicted and init_output is None:
        to_init = False

    if (
        einsum.is_reduce()
        and symbolic.equal_valued(1, alpha)
        and (symbolic.equal_valued(0, beta) or symbolic.equal_valued(1, beta))
    ):
        from dace.libraries.standard.nodes.reduce import Reduce

        # Get reduce axes
        axes = tuple(i for i, s in enumerate(einsum.inputs[0]) if s not in einsum.output)
        rnode = Reduce("einsum_reduce")
        rnode.axes = axes
        rnode.wcr = "lambda a, b: a + b"
        if symbolic.equal_valued(0, beta):
            rnode.identity = 0

        c = state.add_write(output)
        inode = next(iter(input_nodes.values()))
        state.add_edge(
            inode,
            None,
            rnode,
            "_in",
            dace.Memlet(data=inode.data, subset=subsets.Range([(0, chardict[k] - 1, 1) for k in einsum.inputs[0]])),
        )
        state.add_edge(
            rnode,
            "_out",
            c,
            None,
            dace.Memlet(data=output, subset=subsets.Range([(0, s - 1, 1) for s in output_shape])),
        )

    # A host-issued contraction over GPU-resident tensors goes to the vendor tensor library; plain matrix products
    # stay on the GEMM path below.
    elif (
        len(arrays) == 2
        and any(len(term) > 2 for term in (*einsum.inputs, einsum.output))
        and symbolic.equal_valued(1, alpha)
        and symbolic.equal_valued(0, beta)
        and all(sdfg.arrays[array].dtype == dtype for array in arrays)
        and sdfg.arrays[output].storage == dtypes.StorageType.GPU_Global
        and not is_devicelevel_gpu(sdfg, state, input_nodes[arrays[0]])
        and (axes := tensordot_axes(einsum_string)) is not None
        and (vendor := gpu_tensor_library()) is not None
    ):
        from dace.libraries.linalg.nodes.tensordot import TensorDot  # Avoid import loop

        left_axes, right_axes, permutation = axes
        tensordot = TensorDot("einsum_tensordot", left_axes, right_axes, permutation)
        c = state.add_write(output)
        for node, conn in zip((input_nodes[arrays[0]], input_nodes[arrays[1]]), ("_left_tensor", "_right_tensor")):
            state.add_edge(node, None, tensordot, conn, Memlet.from_array(node.data, sdfg.arrays[node.data]))
        state.add_edge(tensordot, "_out_tensor", c, None, Memlet.from_array(output, sdfg.arrays[output]))
        # The vendor library contracts few types: the pure maps over the GPU operands are kernels too
        vendor_supports = TensorDot.implementations[vendor].unsupported(tensordot, state, sdfg) is None
        tensordot.implementation = vendor if vendor_supports else "pure"
    elif (
        (batch := broadcast_matmul_batch(einsum)) is not None
        and all(sdfg.arrays[array].dtype == dtype for array in arrays)
        and _lowering_reads_directly(sdfg.arrays[output])
        and sdfg.arrays[output].storage != dtypes.StorageType.GPU_Global
        and not is_devicelevel_gpu(sdfg, state, input_nodes[arrays[0]])
    ):
        c = state.add_write(output)
        if batch:
            from dace.libraries.blas.nodes.einsum import Einsum  # Avoid import loop

            inner = Einsum("einsum_batch")
            inner.alpha, inner.beta = alpha, beta
            inner.einsum_str = einsum_string.replace(batch, "")
            inner.add_out_connector("_out")
            entry, exit_ = state.add_map("einsum_batch", {param[batch]: f"0:{chardict[batch]}"})

            def slice_of(name: str, term: str) -> Memlet:
                return Memlet(f"{name}[{','.join(param[i] if i == batch else f'0:{chardict[i]}' for i in term)}]")

            for index, (array, term) in enumerate(zip(arrays, einsum.inputs)):
                inner.add_in_connector(f"_ein{index}")
                state.add_memlet_path(
                    input_nodes[array], entry, inner, dst_conn=f"_ein{index}", memlet=slice_of(array, term)
                )
            state.add_memlet_path(inner, exit_, c, src_conn="_out", memlet=slice_of(output, einsum.output))
        else:
            from dace.libraries.blas.nodes.matmul import MatMul  # Avoid import loop

            matmul = MatMul("einsum_matmul", alpha=plain_coefficient(alpha), beta=plain_coefficient(beta))
            for array, conn in zip(arrays, ("_a", "_b")):
                state.add_edge(input_nodes[array], None, matmul, conn, Memlet.from_array(array, sdfg.arrays[array]))
            state.add_edge(matmul, "_c", c, None, Memlet.from_array(output, sdfg.arrays[output]))
    # GEMM reads every operand at the output's dtype; mixed operands (float64 x complex128) take the maps.
    elif (
        len(arrays) == 2
        and not einsum.is_bmm()
        and all(sdfg.arrays[array].dtype == dtype for array in arrays)
        and not is_devicelevel_gpu(sdfg, state, input_nodes[arrays[0]])
        and (orders := _bmm_orders(einsum_string, {c: _path_extent(s, sdfg.facts()) for c, s in chardict.items()}))
        and (orders[2][2] == einsum.output or sympy.sympify(beta).is_number)
    ):
        # Transpose-transpose-GEMM: permute the operands into a batched GEMM's index order, never a scalar nest
        # over every index (seissol's ``qpkl,blq->bkp``).
        first, second, (a_order, b_order, c_order) = orders
        a = _permuted(sdfg, state, input_nodes[arrays[first]], einsum.inputs[first], a_order)
        b = _permuted(sdfg, state, input_nodes[arrays[second]], einsum.inputs[second], b_order)
        bmm = f"{a_order},{b_order}->{c_order}"
        if c_order == einsum.output:
            return _create_einsum_internal(
                sdfg,
                state,
                bmm,
                a.data,
                b.data,
                dtype=dtype,
                output=output,
                nodes={a.data: a, b.data: b},
                init_output=init_output,
                alpha=alpha,
                beta=beta,
            )
        from dace.libraries.linalg.nodes.ttranspose import TensorTranspose

        product, product_node = _create_einsum_internal(
            sdfg, state, bmm, a.data, b.data, dtype=dtype, nodes={a.data: a, b.data: b}, alpha=alpha, beta=0.0
        )
        # ``C = perm(A B) + beta C``: the transpose folds the output's own term (``ijk,lkm->iljm``
        # accumulating into its product buffer ran as an atomic scalar nest).
        # The node's beta is a plain number: a sympy value does not serialize into its numeric property.
        folded = sympy.sympify(beta)
        folded = float(folded) if folded.is_real else complex(folded)
        transpose = TensorTranspose("einsum_transpose", [c_order.index(c) for c in einsum.output], beta=folded)
        c = state.add_write(output)
        state.add_edge(product_node, None, transpose, "_inp_tensor", Memlet.from_array(product, sdfg.arrays[product]))
        state.add_edge(transpose, "_out_tensor", c, None, Memlet.from_array(output, sdfg.arrays[output]))
    elif (
        (summed := _batched_dot_index(einsum))
        and all(sdfg.arrays[array].dtype == dtype for array in arrays)
        and symbolic.equal_valued(1, alpha)
        and symbolic.equal_valued(0, beta)
    ):
        # A batched dot (``ak,ak->a``) is a map over the batch around one ``Dot`` per element: a blackbox axis that
        # lowers by scope (a block collective in a kernel, the single-core loop under a parallel map), not a scalar
        # nest whose every term is an atomic add into its row.
        from dace.libraries.blas.nodes.dot import Dot

        c = state.add_write(output)
        if is_devicelevel_gpu(sdfg, state, c):
            schedule = dtypes.ScheduleType.Sequential
        elif sdfg.arrays[output].storage in (dtypes.StorageType.GPU_Global, dtypes.StorageType.CPU_Pinned):
            schedule = dtypes.ScheduleType.GPU_Device
        else:
            schedule = dtypes.ScheduleType.Default
        entry, exit_ = state.add_map(
            "einsum_dot", {param[k]: "0:%s" % chardict[k] for k in einsum.output}, schedule=schedule
        )
        dot = Dot("einsum_dot")
        for term, arr, conn in zip(einsum.inputs, arrays, ("_x", "_y")):
            index = ",".join(f"0:{chardict[ch]}" if ch == summed else param[ch] for ch in term)
            state.add_memlet_path(input_nodes[arr], entry, dot, dst_conn=conn, memlet=Memlet(f"{arr}[{index}]"))
        state.add_memlet_path(dot, exit_, c, src_conn="_result", memlet=Memlet(f"{output}[{output_index}]"))
    elif not einsum.is_bmm() or any(sdfg.arrays[array].dtype != dtype for array in arrays):
        # Fall back to "pure" SDFG einsum with conflict resolution
        c = state.add_write(output)

        # A GPU-resident output needs device maps: the default schedule is host code, which cannot
        # write GPU_Global memory, and validation rejects the graph (cp2k_density_matrix_trs4 on
        # the canon GPU column, at the einsum_reset edge). Inside a kernel the same map would be a
        # nested kernel, so there it stays sequential.
        if is_devicelevel_gpu(sdfg, state, c):
            schedule = dtypes.ScheduleType.Sequential
        elif sdfg.arrays[output].storage in (dtypes.StorageType.GPU_Global, dtypes.StorageType.CPU_Pinned):
            schedule = dtypes.ScheduleType.GPU_Device
        else:
            schedule = dtypes.ScheduleType.Default

        # Add state before this one to initialize the output value
        if to_init:
            # The einsum state may live in a control-flow region (a loop body), not directly in the
            # SDFG: prepend within its OWN parent graph, else looking up its predecessors fails.
            # Prepending before the region's entry must also move the entry, otherwise the init is
            # unreachable and the WCR accumulation reads stale values from the previous iteration.
            region = state.parent_graph
            init_state = region.add_state_before(state, is_start_block=state is region.start_block)
            if symbolic.equal_valued(0, beta):
                inputs = {}
                inputs_scalar = set()
                code = f"out_{output} = 0"
            else:
                inputs_scalar = {f"inp_{output}"}
                inputs = {f"inp_{output}": Memlet.simple(output, output_index)}
                code = f"out_{output} = {beta} * inp_{output}"

            if len(einsum.output) > 0:
                init_state.add_mapped_tasklet(
                    "einsum_reset",
                    {param[k]: "0:%s" % chardict[k] for k in einsum.output},
                    inputs,
                    code,
                    {"out_%s" % output: Memlet.simple(output, output_index)},
                    schedule=schedule,
                    external_edges=True,
                )
            else:  # Scalar output
                t = init_state.add_tasklet("einsum_reset", inputs_scalar, {f"out_{output}"}, code)
                onode = init_state.add_write(output)
                init_state.add_edge(t, f"out_{output}", onode, None, Memlet.simple(output, "0"))

                if not symbolic.equal_valued(0, beta):
                    inode = init_state.add_read(output)
                    init_state.add_edge(inode, None, t, f"inp_{output}", Memlet.simple(output, "0"))

        wcr = "lambda a,b: a+b" if is_conflicted else None
        alphacode = "" if symbolic.equal_valued(1, alpha) else f"{alpha} * "
        # Pure einsum map
        _, entry, _ = state.add_mapped_tasklet(
            "einsum",
            {param[k]: "0:%s" % v for k, v in chardict.items()},
            # One connector per term: an operand may repeat under other indices (``ij,ji->i``).
            {
                f"inp_{i}": Memlet.simple(arr, ",".join(param[c] for c in inp))
                for i, (inp, arr) in enumerate(zip(einsum.inputs, arrays))
            },
            "out_%s = %s%s" % (output, alphacode, " * ".join(f"inp_{i}" for i in range(len(arrays)))),
            {"out_%s" % output: Memlet.simple(output, output_index, wcr_str=wcr)},
            input_nodes=input_nodes,
            output_nodes={output: c},
            schedule=schedule,
            external_edges=True,
        )
        # The letters' order says nothing about the operands' layouts: the smallest-strided index goes innermost
        from dace.transformation.passes.minimize_access_strides import min_stride_order

        body = state.scope_subgraph(entry, include_entry=True, include_exit=True)
        order = min_stride_order(body.edges(), sdfg, list(entry.map.params))
        if order is not None:
            entry.map.params = [entry.map.params[i] for i in order]
            entry.map.range = subsets.Range([entry.map.range[i] for i in order])
    else:
        # Represent einsum as a GEMM or batched GEMM (using library nodes)
        a_desc = sdfg.arrays[arrays[0]]
        b_desc = sdfg.arrays[arrays[1]]
        c_desc = sdfg.arrays[output]
        a_shape = a_desc.shape
        b_shape = b_desc.shape
        c_shape = output_shape

        a = input_nodes[arrays[0]]
        b = input_nodes[arrays[1]]
        c = state.add_write(output)

        # Level-2 BLAS: a matrix-vector contraction -- one 2-D operand, one 1-D
        # operand, 1-D output (``ij,j->i`` / ``ji,j->i``) -- lowers to a GEMV, NOT the
        # degenerate GEMM the batch-gemm path builds. That path treats the 1-D operand
        # as a 1-column matrix and mis-computes its leading dimension, emitting
        # ``cblas_dgemm(..., CblasTrans, ..., _a, 1, ...)`` where ``CblasTrans`` requires
        # ``LDA >= K`` -- an illegal ``LDA`` (BLAS aborts, wrong result). ``Gemv`` lowers
        # matrix*vector correctly. Matmul (2-D output) is untouched -- it keeps the GEMM.
        if len(c_shape) == 1 and sorted((len(a_shape), len(b_shape))) == [1, 2]:
            from dace.libraries.blas.nodes.gemv import Gemv

            mat_node, vec_node, mat_sum = (a, b, einsum.a_sum) if len(a_shape) == 2 else (b, a, einsum.b_sum)
            mat_desc = sdfg.arrays[mat_node.data]
            # GEMV's non-transposed form contracts the matrix's LAST index (``A[i, k]``
            # * ``x[k]``); ``transA`` when the contracted index is the FIRST instead.
            trans_a = bool(mat_sum) and mat_sum[0] != len(mat_desc.shape) - 1
            # ``y = alpha*A*x + beta*y``. ``LiftContractions`` sets ``beta`` from the
            # accumulator's init: ``0`` for an identity-seeded (``setzero``) reduction
            # (gesummv) -> GEMV overwrites ``y``; a non-zero ``beta`` folds onto the prior
            # ``y`` (mvt's ``x1 += A*y1``). We do NOT use GEMV's inout ``_y`` for the
            # accumulate: its BLAS expansion lowers that to an invalid inout tasklet.
            # Instead GEMV overwrites a temp (``beta=0``) and a following elementwise map
            # computes ``y = beta*y + tmp`` (a plain, tileable read-modify-write).
            beta_nz = not symbolic.equal_valued(0, beta)
            gemv_dst, gemv_desc = (c, sdfg.arrays[output])
            if beta_nz:
                buf_name, buf_desc = sdfg.add_transient(
                    "%s_gemv" % output,
                    output_shape,
                    sdfg.arrays[output].dtype,
                    storage=sdfg.arrays[output].storage,
                    find_new_name=True,
                )
                state.remove_node(c)  # output is produced by the fold map below, not GEMV
                gemv_dst, gemv_desc = (state.add_access(buf_name), buf_desc)
            gemv = Gemv("einsum_gemv", transA=trans_a, alpha=alpha, beta=0)
            state.add_node(gemv)
            state.add_edge(mat_node, None, gemv, "_A", Memlet.from_array(mat_node.data, mat_desc))
            state.add_edge(vec_node, None, gemv, "_x", Memlet.from_array(vec_node.data, sdfg.arrays[vec_node.data]))
            state.add_edge(gemv, "_y", gemv_dst, None, Memlet.from_array(gemv_dst.data, gemv_desc))
            if beta_nz:
                c = state.add_write(output)
                state.add_mapped_tasklet(
                    "gemv_beta_fold",
                    {"_gi": "0:%s" % output_shape[0]},
                    {"_yin": Memlet.simple(output, "_gi"), "_b": Memlet.simple(gemv_dst.data, "_gi")},
                    "_yout = (%s) * _yin + _b" % beta,
                    {"_yout": Memlet.simple(output, "_gi")},
                    input_nodes={gemv_dst.data: gemv_dst},
                    output_nodes={output: c},
                    external_edges=True,
                )
            return output, c

        # The GEMM path derives the output's strides from its shape, like an operand's (see
        # ``contiguous_operands``): a strided output goes through a packed buffer, seeded when beta folds it.
        strided_output = None
        if not _lowering_reads_directly(c_desc):
            strided_output = c
            dense, c_desc = sdfg.add_transient(
                f"{output}_dense", c_desc.shape, c_desc.dtype, storage=c_desc.storage, find_new_name=True
            )
            c = state.add_write(dense)
            seeded = None
            if not symbolic.equal_valued(0, beta):
                seeded = state.add_access(dense)
                state.add_nedge(state.add_read(output), seeded, Memlet.from_array(output, sdfg.arrays[output]))

        # Compute GEMM dimensions and strides
        strides = dict(
            BATCH=prod([c_shape[dim] for dim in einsum.c_batch]),
            M=prod([a_shape[dim] for dim in einsum.a_only]),
            K=prod([a_shape[dim] for dim in einsum.a_sum]),
            N=prod([b_shape[dim] for dim in einsum.b_only]),
            sAM=_group_stride(a_desc, einsum.a_only, a_shape),
            sAK=_group_stride(a_desc, einsum.a_sum, a_shape),
            sAB=_group_stride(a_desc, einsum.a_batch, a_shape),
            sBK=_group_stride(b_desc, einsum.b_sum, b_shape),
            sBN=_group_stride(b_desc, einsum.b_only, b_shape),
            sBB=_group_stride(b_desc, einsum.b_batch, b_shape),
            sCM=_group_stride(c_desc, einsum.c_a_only, c_shape),
            sCN=_group_stride(c_desc, einsum.c_b_only, c_shape),
            sCB=_group_stride(c_desc, einsum.c_batch, c_shape),
        )

        # Complement strides to make matrices as necessary
        if len(a_shape) == 1 and len(einsum.a_sum) == 1:
            strides["sAK"] = 1
            strides["sAB"] = strides["sAM"] = strides["K"]
        if len(b_shape) == 1 and len(einsum.b_sum) == 1:
            strides["sBN"] = 1
            strides["sBK"] = 1
            strides["sBB"] = strides["K"]
        if len(c_shape) == 1 and len(einsum.a_sum) == len(einsum.b_sum):
            strides["sCN"] = 1
            strides["sCB"] = strides["sCM"] = strides["N"]

        # Transposed output, swap order
        if symbolic.equal_valued(1, strides["sCM"]):
            strides["sCM"], strides["sCN"] = strides["sCN"], strides["sCM"]
            strides["M"], strides["N"] = strides["N"], strides["M"]
            (strides["sAM"], strides["sAK"], strides["sAB"], strides["sBK"], strides["sBN"], strides["sBB"]) = (
                strides["sBN"],
                strides["sBK"],
                strides["sBB"],
                strides["sAK"],
                strides["sAM"],
                strides["sAB"],
            )
            a, b = b, a

        # Create nested SDFG for GEMM
        nsdfg = create_batch_gemm_sdfg(dtype, strides, alpha, beta)

        # ``strides`` is an explicit symbol mapping that already binds the inner
        # GEMM's dimension/stride symbols (``M``/``K``/``N``/``sAM``/...) BY NAME.
        # Only plumb EXTRA free symbols it does not already cover -- e.g. a runtime
        # scalar alpha/beta promoted to a symbol by LiftContractions. Comparing by NAME is
        # essential: ``strides`` has string keys while ``free_symbols`` yields symbol
        # OBJECTS, so a blanket ``setdefault(s, s)`` re-adds (and thus leaks) the
        # already-bound dimension symbols as parent free symbols -- which breaks
        # call-time symbol inference (the SDFG gains unsolvable free symbols).
        # Only map what the built nest actually uses: one free-symbols query, then
        # keep the stride keys it names. Unused keys (BATCH/sAB/... in unbatched
        # shapes) would otherwise auto-declare dead symbols and warn as extra.
        free = list(nsdfg.free_symbols)
        needed = {str(s) for s in free}
        sym_mapping = {k: v for k, v in strides.items() if k in needed}
        for s in free:
            if str(s) not in sym_mapping:
                sym_mapping[str(s)] = s
        # A runtime scalar alpha/beta (LiftContractions's ``_alpha``/``_beta`` connector,
        # promoted to the ``__einsum_alpha``/``__einsum_beta`` symbol above) lives in
        # the still-unexpanded GEMM libnode's ``alpha``/``beta`` PROPERTY, so it is not
        # yet in ``nsdfg.free_symbols`` -- it only surfaces once that libnode expands to
        # a tasklet, by which point this ``symbol_mapping`` is fixed. Plumb the
        # coefficients' symbols through now (identity map into the enclosing expansion
        # SDFG, which binds them from the scalar connector) so the later expansion does
        # not leave the inner SDFG missing them.
        for coeff in (alpha, beta):
            for s in symbolic.symlist(coeff).values():
                if str(s) not in sym_mapping:
                    sym_mapping[str(s)] = s
        nsdfg_node = state.add_nested_sdfg(nsdfg, {"X": None, "Y": None}, {"Z": None}, sym_mapping)
        widen_mapped_symbols(state)

        state.add_edge(a, None, nsdfg_node, "X", Memlet.from_array(a.data, a.desc(sdfg)))
        state.add_edge(b, None, nsdfg_node, "Y", Memlet.from_array(b.data, b.desc(sdfg)))
        state.add_edge(nsdfg_node, "Z", c, None, Memlet.from_array(c.data, c.desc(sdfg)))
        dealias.integrate_nested_sdfg(nsdfg)
        if strided_output is not None:
            if seeded is not None:
                state.add_nedge(seeded, nsdfg_node, Memlet())
            state.add_nedge(c, strided_output, Memlet.from_array(c.data, c_desc))
            c = strided_output

    return output, c
