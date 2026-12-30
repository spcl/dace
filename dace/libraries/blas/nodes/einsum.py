# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""
General purpose Einstein sum (einsum) library node.

Specialization expansions of this node convert it to fast BLAS operations (e.g., matrix multiplications) if possible.
"""

from math import prod

from dace import SDFG, Memlet, SDFGState, dtypes, library, nodes, properties, symbolic
from dace import transformation as xf
from dace.frontend.common import einsum
from dace.libraries.blas import blas_helpers, block
from dace.libraries.blas.blas_helpers import folds_by_beta, stepped_strides
from dace.libraries.blas.nodes.dot import Dot
from dace.libraries.standard.environments.cuda import CUDA
from dace.libraries.standard.helper import free_parameters
from dace.sdfg.scope import is_devicelevel_gpu
from dace.sdfg.symbol_scopes import declare_parent_symbols


def _is_dot_einsum(einsum_str: str, num_tensor_inputs: int) -> bool:
    """True for a 2-operand full contraction onto a scalar with the same subscripts on both sides (``i,i->``,
    ``ak,ak->``). Such a contraction is a DDOT, not a GEMM -- the degenerate 1x1 GEMM the contraction path would
    emit carries an illegal BLAS leading dimension for a strided operand, and its threaded partial sums cost a
    parallel region per call. Several subscripts take the DDOT only over operands packed alike
    (:func:`_flatten_dot_operands`)."""
    lhs, sep, rhs = einsum_str.partition("->")
    terms = [t.strip() for t in lhs.split(",")]
    return (
        sep == "->"
        and rhs.strip() == ""
        and num_tensor_inputs == 2
        and len(terms) == 2
        and len(set(terms[0])) == len(terms[0])
        and terms[0] == terms[1]
    )


def _flatten_dot_operands(sdfg: SDFG, inputs: list[str]) -> bool:
    """Redeclare the operands of a several-subscript dot as one vector each, when both are packed in the same order
    with the same shape: element ``i`` of one flat vector then pairs with element ``i`` of the other. A one-subscript
    dot is already a vector; ``False`` when the operands are not packed alike."""
    descs = [sdfg.arrays[name] for name in inputs]
    if all(len(d.shape) == 1 for d in descs):
        return True
    shape = descs[0].shape
    same_shape = all(
        len(d.shape) == len(shape) and all(symbolic.equal(a, b) is True for a, b in zip(d.shape, shape)) for d in descs
    )
    if not same_shape:
        return False
    if not (all(d.is_packed_c_strides() for d in descs) or all(d.is_packed_fortran_strides() for d in descs)):
        return False
    for name, desc in zip(inputs, descs):
        sdfg.remove_data(name, validate=False)
        sdfg.add_array(name, [prod(desc.shape)], desc.dtype, storage=desc.storage)
    return True


def _transpose_specialization(sdfg: SDFG, state: SDFGState, term: str, out_term: str, inp: str, out: str) -> bool:
    """Emit a ``Transpose`` (2-D) or ``TensorTranspose`` (N-D) for ``term -> out_term``."""
    from dace.libraries.linalg.nodes.transpose import Transpose
    from dace.libraries.linalg.nodes.ttranspose import TensorTranspose

    dtype = sdfg.arrays[inp].dtype
    if dtype != sdfg.arrays[out].dtype:
        return False
    if len(term) == 2:
        node = Transpose("einsum_transpose", dtype=dtype)
        state.add_node(node)
        state.add_edge(state.add_read(inp), None, node, "_inp", Memlet.from_array(inp, sdfg.arrays[inp]))
        state.add_edge(node, "_out", state.add_write(out), None, Memlet.from_array(out, sdfg.arrays[out]))
        return True
    node = TensorTranspose("einsum_transpose", axes=[term.index(c) for c in out_term])
    state.add_node(node)
    state.add_edge(state.add_read(inp), None, node, "_inp_tensor", Memlet.from_array(inp, sdfg.arrays[inp]))
    state.add_edge(node, "_out_tensor", state.add_write(out), None, Memlet.from_array(out, sdfg.arrays[out]))
    return True


def _batched_specialization(
    sdfg: SDFG,
    state: SDFGState,
    terms: list[str],
    out_term: str,
    ordered: list[str],
    output: str,
    coeffs: dict,
    batch: str,
) -> bool:
    """Emit a ``BatchedMatMul`` for one leading batch axis followed by one free and one summed index per operand."""
    from dace.libraries.blas.nodes.batched_matmul import BatchedMatMul

    if len(terms) != 2 or len(sdfg.arrays[ordered[0]].shape) != 3 or len(sdfg.arrays[ordered[1]].shape) != 3:
        return False
    if len(sdfg.arrays[output].shape) != 3 or len(out_term) != 3 or out_term[0] != batch:
        return False
    trans = []
    for role, term in enumerate(terms):
        if len(term) != 3 or term[0] != batch:
            return False
        free = [c for c in term[1:] if c in out_term]
        summed = [c for c in term[1:] if c not in out_term]
        if len(free) != 1 or len(summed) != 1:
            return False
        # First operand is ``batch, free, summed``; the second ``batch, summed, free``.
        trans.append(
            (term.index(summed[0]) < term.index(free[0]))
            if role == 0
            else (term.index(free[0]) < term.index(summed[0]))
        )
    dtype = sdfg.arrays[output].dtype
    if any(sdfg.arrays[c].dtype != dtype for c in ordered):
        return False
    node = BatchedMatMul("einsum_batched")
    node.transA, node.transB = trans
    node.alpha, node.beta = coeffs["alpha"], coeffs["beta"]
    state.add_node(node)
    for conn, target in zip(ordered, ("_a", "_b")):
        state.add_edge(state.add_read(conn), None, node, target, Memlet.from_array(conn, sdfg.arrays[conn]))
    state.add_edge(node, "_c", state.add_write(output), None, Memlet.from_array(output, sdfg.arrays[output]))
    return True


# Define the library node itself
@library.node
class Einsum(nodes.LibraryNode):
    # Set the default expansion of the node to 'specialize' (registered below)
    expansions_overwrite_outputs = True
    implementations = {}
    default_implementation = "specialize"
    coefficient_properties = {"_alpha": "alpha", "_beta": "beta"}
    composed_coefficients = frozenset({"_alpha", "_beta"})

    # Configurable properties of the einsum node
    einsum_str = properties.Property(
        dtype=str, default="", category="Semantics", desc="The Einstein notation string that describes this einsum"
    )

    alpha = properties.SymbolicProperty(
        category="Semantics", desc="The coefficient to multiply the inputs with", default=1.0
    )

    operand_subsets = "squeeze"

    #: The dimensions of each operand's memlet subset that are the dimensions of its subscript term, where a View
    #: that dropped a unit dimension was removed. A connector missing from it keeps the dimensions of extent other
    #: than 1.
    kept_dimensions = properties.DictProperty(
        str, list, default={}, category="Semantics", desc="Dimensions of each operand's subset that its term names"
    )

    def rebind_operand(self, connector: str, dims: list[int]) -> None:
        self.kept_dimensions = {**self.kept_dimensions, connector: dims}

    def term_of(self, connector: str) -> str:
        """The subscript term of the operand on ``connector``: the inputs by sorted connector name, then the output."""
        parsed = einsum.EinsumParser(self.einsum_str)
        inputs = sorted(c for c in self.in_connectors if c not in ("_alpha", "_beta"))
        if connector in inputs:
            return parsed.inputs[inputs.index(connector)]
        return parsed.output

    def validate(self, sdfg: SDFG, state: SDFGState) -> None:
        """An output that shares elements with an input is refused: every lowering writes it while it still reads.
        An elementwise term on exactly the output's subset reads each element before it is written."""
        inputs = [c for c in self.in_connectors if c not in ("_alpha", "_beta")]
        parsed = einsum.EinsumParser(self.einsum_str) if self.einsum_str else None
        if parsed is None or len(inputs) != len(parsed.inputs):
            return
        elementwise = [c for c in inputs if self.term_of(c) == parsed.output]
        for output in self.out_connectors:
            blas_helpers.reject_overlapping_output(self, state, output, *elementwise)

    def operand_window(self, connector: str, subset) -> tuple[list, list[int]]:
        """The extents of the dimensions of ``subset`` the operand on ``connector`` reads, and those dimensions: the
        ones of extent other than 1 and as many unit ones as its term has letters more."""
        size = subset.size()
        dims = self.kept_dimensions.get(connector)
        if dims is None:
            units = [i for i, n in enumerate(size) if symbolic.equal(n, 1) is True]
            moving = [i for i in range(len(size)) if i not in units]
            fill = units[: max(len(self.term_of(connector)) - len(moving), 0)]
            dims = sorted(moving + fill) or [0]
        return [size[d] for d in dims], dims

    def folds_onto_output(self) -> bool:
        return folds_by_beta(self.beta)

    def expand(self, state_or_sdfg, state_or_impl=None, **kwargs) -> str:
        # linalg registers the TBLIS/cuTENSOR/hipTENSOR expansions; importing it here, not at module load, keeps
        # LAPACK -> BLAS -> linalg -> LAPACK from forming an import cycle
        import dace.libraries.linalg  # noqa: F401

        return super().expand(state_or_sdfg, state_or_impl, **kwargs)

    beta = properties.SymbolicProperty(
        category="Semantics", desc="The coefficient to multiply the output with when added to the product", default=0.0
    )


# Define the expansion, which specializes the einsum by lowering it to either a BLAS operation or a direct contraction
@library.register_expansion(Einsum, "specialize")
class SpecializeEinsum(xf.ExpandTransformation):
    # Define environments necessary for this expansion (optional, can be an empty list)
    environments = []

    # The following method returns the SDFG that results from expanding the library node.
    # Upon expansion, DaCe will insert the returned SDFG into the graph as a nested SDFG node (which can be inlined).
    @staticmethod
    def expansion(node: Einsum, parent_state: SDFGState, parent_sdfg: SDFG) -> SDFG:
        # Make an SDFG for the expansion
        sdfg = SDFG("einsum")
        state = sdfg.add_state()

        # The contraction coefficients alpha/beta may be supplied either as the
        # symbolic ``alpha``/``beta`` node properties (default) or as explicit
        # scalar input connectors ``_alpha``/``_beta`` (data-driven coefficients,
        # e.g. gemm's runtime ``alpha`` argument). For a connector, the scalar is
        # added as an input array and promoted to an SDFG-internal symbol bound
        # from its single element (BLAS/contraction consume a scalar value); the
        # effective coefficient is ``property * connector`` so the two compose.
        # The promoted symbol is local to this expansion and never leaks into the
        # parent SDFG, keeping the data read explicit at the node boundary.
        coeff_of = {"_alpha": "alpha", "_beta": "beta"}
        coeffs = {"alpha": node.alpha, "beta": node.beta}
        coeff_assignments = {}

        # Add the given arrays (as given by memlets) to the expansion SDFG.
        # Descriptors reuse the true post-squeeze subset sizes/strides; declare only those
        # symbols (plus alpha/beta) with the parent's dtype/predicates/scale before any
        # add_array, so no EXTRA_UNUSED parent symbol leaks and assumptions are kept.
        inputs = []
        output = None
        in_infos: list = []
        out_infos: list = []
        for e in parent_state.in_edges(node):
            if e.data.is_empty():
                continue
            desc = parent_sdfg.arrays[e.data.data]
            if e.dst_conn in coeff_of:
                which = coeff_of[e.dst_conn]
                sym = f"__einsum_{which}"
                sdfg.add_array(e.dst_conn, [1], desc.dtype, storage=desc.storage)
                sdfg.add_symbol(sym, desc.dtype)
                coeffs[which] = coeffs[which] * symbolic.symbol(sym)
                coeff_assignments[sym] = e.dst_conn
                continue
            inputs.append(e.dst_conn)
            size, isqdim = node.operand_window(e.dst_conn, e.data.src_subset)
            steps = stepped_strides(desc, e.data.src_subset)
            strides = [steps[i] for i in isqdim]
            in_infos.append((e.dst_conn, size, desc.dtype, strides, desc.storage))
        for e in parent_state.out_edges(node):
            if e.data.is_empty():
                continue
            output = e.src_conn
            desc = parent_sdfg.arrays[e.data.data]
            size, osqdim = node.operand_window(output, e.data.dst_subset)
            steps = stepped_strides(desc, e.data.dst_subset)
            strides = [steps[i] for i in osqdim]
            out_infos.append((output, size, desc.dtype, strides, desc.storage))

        declare_parent_symbols(
            sdfg,
            parent_sdfg,
            [size for _, size, _, _, _ in in_infos + out_infos]
            + [strides for _, _, _, strides, _ in in_infos + out_infos]
            + [node.alpha, node.beta]
            + sorted(node.free_symbols),
            parent_state,
            node,
        )
        for conn, size, dtype, strides, storage in in_infos:
            sdfg.add_array(conn, size, dtype, strides=strides, storage=storage)
        for conn, size, dtype, strides, storage in out_infos:
            sdfg.add_array(conn, size, dtype, strides=strides, storage=storage)
        #######################################

        # Bind each promoted coefficient symbol from its scalar array before the einsum.
        if coeff_assignments:
            before = sdfg.add_state_before(state, "einsum_coeffs", assignments=coeff_assignments)
            (coeff_edge,) = sdfg.out_edges(before)
            # An interstate edge reads on the host, so a device coefficient is copied there first
            for sym, connector in coeff_assignments.items():
                device = blas_helpers.on_device(sdfg.arrays[connector])
                source = blas_helpers.host_scale(sdfg, connector) if device else f"{connector}[0]"
                coeff_edge.data.assignments[sym] = source

        # Contraction properties (transpose, batch) specialize to their BLAS nodes before the generic
        # contraction path below. Whole-array Symm/Syrk/Syr2k are deliberately absent: that route cannot
        # establish value symmetry, the two-summand structure, or triangular output, so the universal generic
        # lowering handles those shapes. The loop-form lifters keep the optimized routes with proven premises.
        # The analysis import is local: that module reaches this one through the contraction lift, so a top-level
        # import would cycle.
        from dace.transformation.passes.canonicalize.idiom_recognition import contraction as analysis

        contraction = analysis.contraction_from_einsum(node, parent_state, parent_sdfg)
        if contraction is not None and output is not None:
            split = analysis.split_terms(contraction.einsum_str)
            ordered = sorted(inputs)
            if split is not None and len(ordered) == len(split[0]):
                terms, out_term = split
                if analysis.is_permutation(contraction):
                    if _transpose_specialization(sdfg, state, terms[0], out_term, ordered[0], output):
                        return sdfg
                batch = analysis.shared_batch_axis(contraction)
                if batch is not None and any(c not in out_term for term in terms for c in term):
                    if _batched_specialization(sdfg, state, terms, out_term, ordered, output, coeffs, batch):
                        return sdfg

        # A scalar-output dot ``i,i->`` lowers to a stride-aware DDOT (``Dot`` node), NOT the
        # degenerate 1x1 GEMM the contraction path emits (whose leading dimension ``lda=1`` is
        # illegal for a strided operand -> DGEMM no-ops, silently dropping the contraction).
        # ``out = alpha * dot(x, y) + beta * out_prior``.
        if _is_dot_einsum(node.einsum_str, len(inputs)) and _flatten_dot_operands(sdfg, sorted(inputs)):
            x_conn, y_conn = sorted(inputs)
            dtype = sdfg.arrays[output].dtype
            sdfg.add_scalar("__dot_res", dtype, transient=True, storage=sdfg.arrays[output].storage)
            dot = Dot("dot")
            state.add_node(dot)
            state.add_edge(state.add_read(x_conn), None, dot, "_x", Memlet.from_array(x_conn, sdfg.arrays[x_conn]))
            state.add_edge(state.add_read(y_conn), None, dot, "_y", Memlet.from_array(y_conn, sdfg.arrays[y_conn]))
            result = state.add_access("__dot_res")
            state.add_edge(dot, "_result", result, None, Memlet("__dot_res[0]"))

            alpha, beta = coeffs["alpha"], coeffs["beta"]
            # ``symbolic.equal_valued`` (not ``beta == 0``): a ``sympy.Float(0.0)`` -- what the
            # SymbolicProperty stores for a ``0.0`` beta -- compares UNEQUAL to the Python/int
            # ``0`` under sympy's structural ``__eq__``, so ``beta == 0`` is ``False`` even for a
            # zero beta. That would emit the fold branch's ``__oin = output[0]`` read-back of an
            # uninitialized reduction temp (``0.0 * NaN = NaN`` -> nondeterministic garbage). This
            # is the value-aware zero test gemm/``create_einsum_sdfg`` use.
            scale_inputs = {"__d": Memlet("__dot_res[0]")}
            code = f"__o = ({alpha}) * __d"
            if not symbolic.equal_valued(0, beta):
                scale_inputs["__oin"] = Memlet(f"{output}[0]")
                code += f" + ({beta}) * __oin"
            # A device-resident result is scaled by a one-element device map, host code cannot touch it; inside a
            # kernel already, the map is sequential.
            on_device = sdfg.arrays[output].storage == dtypes.StorageType.GPU_Global and not is_devicelevel_gpu(
                parent_sdfg, parent_state, node
            )
            (single,) = free_parameters(["__s"], [*sdfg.arrays.values(), node])
            state.add_mapped_tasklet(
                "dot_scale",
                {single: "0:1"},
                scale_inputs,
                code,
                {"__o": Memlet(f"{output}[0]")},
                schedule=dtypes.ScheduleType.GPU_Device if on_device else dtypes.ScheduleType.Sequential,
                input_nodes={"__dot_res": result},
                external_edges=True,
            )
            return sdfg

        # Fill SDFG with einsum contents
        einsum.create_einsum_sdfg(
            sdfg,
            state,
            node.einsum_str,
            *sorted(inputs),
            output=output,
            output_name=output,
            alpha=coeffs["alpha"],
            beta=coeffs["beta"],
        )
        return sdfg


def served_by_specialize(parsed: einsum.EinsumParser, einsum_str: str) -> bool:
    """Whether ``specialize`` lowers the contraction to a library that is already good: a DOT, a GEMV, a (batched)
    GEMM, or a reduction (the OpenMP ``Reduce``)."""
    return (
        parsed.is_reduce()
        or parsed.is_bmm()
        or _is_dot_einsum(einsum_str, len(parsed.inputs))
        or einsum.broadcast_matmul_batch(parsed) is not None
    )


@library.register_expansion(Einsum, "CUDA (block strided)")
class ExpandEinsumCUDABlock(xf.ExpandTransformation):
    """In-kernel contraction by ONE thread block: each lane computes elements of the output, strided over the block,
    summing the product of the operands over every index the output does not name. Runtime coefficients
    (``_alpha`` / ``_beta``) and operands whose rank the subscripts do not match are refused."""

    runs_inside_kernel = True
    environments = [CUDA]

    @staticmethod
    def lane_operands(node: Einsum, state: SDFGState, sdfg: SDFG) -> tuple[list, str | None]:
        """The operands the lanes read, and why they cannot, if so."""
        parsed = einsum.EinsumParser(node.einsum_str)
        inputs = sorted(c for c in node.in_connectors if c not in ("_alpha", "_beta"))
        outputs = list(node.out_connectors)
        if len(inputs) != len(node.in_connectors) or len(inputs) != len(parsed.inputs) or len(outputs) != 1:
            return [], "a runtime coefficient or an operand count not matching the subscripts"
        infos: list = []
        for conn, term in zip(inputs + outputs, parsed.inputs + [parsed.output]):
            edge = next(e for e in state.all_edges(node) if conn in (e.dst_conn, e.src_conn))
            desc = sdfg.arrays[edge.data.data]
            shape, dims = node.operand_window(conn, edge.data.subset)
            strides = [desc.strides[d] * edge.data.subset[d][2] for d in dims]
            if len(shape) != len(term) or desc.dtype.veclen > 1:
                return [], f"operand {conn} has a rank not matching its subscripts, or vector elements"
            infos.append((conn, term, shape, strides, desc.dtype, desc.storage))
        return infos, None

    @classmethod
    def unsupported(cls, node, state, sdfg):
        return cls.lane_operands(node, state, sdfg)[1]

    @staticmethod
    def expansion(node: Einsum, parent_state: SDFGState, parent_sdfg: SDFG) -> SDFG:
        ExpandEinsumCUDABlock.require_supported(node, parent_state, parent_sdfg)
        parsed = einsum.EinsumParser(node.einsum_str)
        sdfg = SDFG(node.label + "_block")
        infos = ExpandEinsumCUDABlock.lane_operands(node, parent_state, parent_sdfg)[0]
        inputs = [info[0] for info in infos[:-1]]
        outputs = [infos[-1][0]]

        declare_parent_symbols(
            sdfg,
            parent_sdfg,
            [shape for _, _, shape, _, _, _ in infos]
            + [strides for _, _, _, strides, _, _ in infos]
            + [node.alpha, node.beta]
            + sorted(node.free_symbols),
            parent_state,
            node,
        )
        extents = {}
        for conn, term, shape, strides, dtype, storage in infos:
            sdfg.add_array(conn, shape, dtype, strides=strides, storage=storage)
            for letter, extent in zip(term, shape):
                extents.setdefault(letter, extent)
        names = free_parameters([f"__e{letter}" for letter in extents], [*sdfg.arrays.values(), node])
        index = dict(zip(extents, names))
        reduced = [letter for letter in extents if letter not in parsed.output]
        term = " * ".join(block.at(sdfg, c, *(index[x] for x in t)) for c, t in zip(inputs, parsed.inputs))
        out = block.at(sdfg, outputs[0], *(index[x] for x in parsed.output))
        zero = symbolic.equal_valued(0, node.beta)
        values = {"alpha": node.alpha} if zero else {"alpha": node.alpha, "beta": node.beta}
        dtype = sdfg.arrays[outputs[0]].dtype
        code = block.coefficients(dtype, **values) + block.block_contraction_code(
            [(index[x], extents[x]) for x in parsed.output],
            [(index[x], extents[x]) for x in reduced],
            term,
            f"{out} = __alpha * __acc;" if zero else f"{out} = __alpha * __acc + __beta * {out};",
            dtype.ctype,
        )
        return block.block_sdfg(node, parent_state, sdfg, code, tuple(values.values()))
