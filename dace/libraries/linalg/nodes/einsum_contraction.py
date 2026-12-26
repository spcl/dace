# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The ``Einsum`` expansions to one vendor tensor-library contraction: TBLIS on the host, cuTENSOR and hipTENSOR on
the device. They live with the linalg tensor libraries, not with ``Einsum`` in BLAS: BLAS importing the linalg
environments would import linalg's LAPACK-backed nodes while LAPACK, which imports BLAS, is still initializing."""

from math import prod

from ordered_set import OrderedSet

from dace import SDFG, Memlet, SDFGState, dtypes, library, nodes, symbolic
from dace import transformation as xf
from dace.frontend.common import einsum
from dace.libraries.blas.nodes.einsum import Einsum, served_by_specialize
from dace.libraries.linalg.environments.cutensor import cuTensor
from dace.libraries.linalg.environments.hiptensor import hipTensor
from dace.libraries.linalg.environments.tblis import TBLIS
from dace.libraries.linalg.nodes.tensordot import (
    ContractionOperand,
    ExpandCuTensor,
    ExpandHipTensorDot,
    ExpandTBLIS,
    TBLISOperand,
)
from dace.sdfg.scope import is_devicelevel_gpu


def contraction_operands(node: Einsum, state: SDFGState, sdfg: SDFG) -> tuple[list, list] | None:
    """The operands of ``node`` as one library contraction takes them, inputs first, with their containers, or
    ``None``: ``specialize`` serves it well (:func:`served_by_specialize`), a coefficient is data, an operand is a
    single element, a term repeats a label, the node is inside a kernel, or the dtypes differ."""
    parsed = einsum.EinsumParser(node.einsum_str)
    inputs = sorted(node.in_connectors)
    if (
        not 1 <= len(inputs) <= 2
        or len(inputs) != len(parsed.inputs)
        or len(node.out_connectors) != 1
        or served_by_specialize(parsed, node.einsum_str)
        or is_devicelevel_gpu(sdfg, state, node)
    ):
        return None
    terms = parsed.inputs + [parsed.output]
    if any(len(set(term)) != len(term) for term in terms) or set(parsed.output) - set("".join(parsed.inputs)):
        return None
    operands, descs = [], []
    (output,) = node.out_connectors
    for conn, term in zip(inputs + [output], terms):
        edge = next(e for e in state.all_edges(node) if conn in (e.dst_conn, e.src_conn))
        desc = sdfg.arrays[edge.data.data]
        lens, dims = node.operand_window(conn, edge.data.subset)
        if len(dims) != len(term) or not term:
            return None
        strides = [desc.strides[d] * edge.data.subset[d][2] for d in dims]
        scale = node.alpha if conn == inputs[0] and not symbolic.equal_valued(1, node.alpha) else None
        operands.append(TBLISOperand(conn, lens, strides, term, node.beta if conn == output else scale))
        descs.append(desc)
    if len({desc.dtype for desc in descs}) != 1:
        return None
    return operands, descs


def tblis_operands(node: Einsum, state: SDFGState, sdfg: SDFG) -> list | None:
    """The TBLIS operands of ``node``, inputs first, or ``None`` where TBLIS does not take it: no single contraction
    (:func:`contraction_operands`), an operand on the device, or a dtype TBLIS does not contract."""
    found = contraction_operands(node, state, sdfg)
    if found is None:
        return None
    operands, descs = found
    if (
        any(desc.storage == dtypes.StorageType.GPU_Global for desc in descs)
        or descs[0].dtype not in ExpandTBLIS.TYPE_MAP
    ):
        return None
    return operands


@library.register_expansion(Einsum, "TBLIS")
class ExpandEinsumTBLIS(xf.ExpandTransformation):
    """The contraction as one TBLIS call (``tblis_tensor_mult``, or ``tblis_tensor_add`` summing the labels the
    output lacks): native strided contraction, no loop nest with atomic accumulation. The shapes TBLIS does not
    take (:func:`tblis_operands`) are refused."""

    environments = [TBLIS]

    @classmethod
    def unsupported(cls, node, state, sdfg):
        if tblis_operands(node, state, sdfg) is None:
            return "TBLIS takes a single contraction of host operands of a type it contracts"
        return None

    @staticmethod
    def expansion(node: Einsum, parent_state: SDFGState, parent_sdfg: SDFG):
        ExpandEinsumTBLIS.require_supported(node, parent_state, parent_sdfg)
        operands = tblis_operands(node, parent_state, parent_sdfg)
        *inputs, output = operands
        (edge,) = [e for e in parent_state.out_edges(node) if e.src_conn == output.connector]
        dtype = parent_sdfg.arrays[edge.data.data].dtype
        sdfg = SDFG(node.label + "_tblis")
        state = sdfg.add_state()
        for operand in operands:
            sdfg.add_array(operand.connector, operand.lens, dtype, strides=operand.strides)

        def call(name: str, sources: list, target) -> None:
            # One tasklet: ``target = contract(sources)`` through TBLIS, each tensor behind connector ``_t<i>``
            conns = [f"_t{i}" for i in range(len(sources))]
            code = ExpandTBLIS.call(
                dtype, [op._replace(connector=c) for op, c in zip(sources, conns)], target._replace(connector="_r")
            )
            tasklet = state.add_tasklet(
                name, OrderedSet(conns), OrderedSet(["_r"]), code, dtypes.Language.CPP, side_effects=True
            )
            for op, conn in zip(sources, conns):
                desc = sdfg.arrays[op.connector]
                state.add_edge(state.add_read(op.connector), None, tasklet, conn, Memlet.from_array(op.connector, desc))
            desc = sdfg.arrays[target.connector]
            state.add_edge(
                tasklet, "_r", state.add_write(target.connector), None, Memlet.from_array(target.connector, desc)
            )

        # ``tblis_tensor_mult`` takes no label private to one operand: sum those out first, into a transient
        if len(inputs) == 2:
            for index, operand in enumerate(inputs):
                others = inputs[1 - index].labels + output.labels
                kept = "".join(label for label in operand.labels if label in others)
                if kept == operand.labels:
                    continue
                lens = [operand.lens[operand.labels.index(label)] for label in kept]
                name, desc = sdfg.add_temp_transient(lens, dtype)
                partial = TBLISOperand(name, lens, list(desc.strides), kept, 0)
                call(f"{node.label}_sum{index}", [operand._replace(scale=None)], partial)
                inputs[index] = partial._replace(scale=operand.scale)
        call(node.label, inputs, output)
        return sdfg


class ExpandEinsumGPUTensor(xf.ExpandTransformation):
    """The contraction of device memory as one vendor tensor-library call (the TensorDot expansion :meth:`contract`). A
    label only one operand carries, a dtype the library does not contract, host memory, and a hipTensor output it
    cannot zero in one memset are refused."""

    environments = []

    @classmethod
    def unsupported(cls, node, state, sdfg):
        found = contraction_operands(node, state, sdfg)
        if found is None or len(found[0]) != 3:
            return "the einsum is not a single contraction of two operands"
        operands, descs = found
        contract = cls.contract()
        labels = "".join(operand.labels for operand in operands)
        out_edge = next(e for e in state.out_edges(node) if e.src_conn == operands[2].connector)
        if any(desc.storage != dtypes.StorageType.GPU_Global for desc in descs):
            return "an operand is not in GPU_Global"
        if descs[0].dtype not in contract.environments[0].CONTRACTION_TYPE_MAP:
            return f"the tensor library does not contract {descs[0].dtype}"
        if any(labels.count(label) < 2 for label in labels):
            return "a label is carried by one operand only"
        if contract.reads_c_at_zero_beta and not out_edge.data.subset.is_contiguous_subset(descs[2]):
            return "the output cannot be zeroed in one memset"
        return None

    @classmethod
    def expansion(cls, node: Einsum, parent_state: SDFGState, parent_sdfg: SDFG):
        cls.require_supported(node, parent_state, parent_sdfg)
        operands, descs = contraction_operands(node, parent_state, parent_sdfg)
        contract = cls.contract()
        labels = "".join(operand.labels for operand in operands)
        modes = {label: index for index, label in enumerate(dict.fromkeys(labels))}
        contraction = [
            ContractionOperand(op.connector, [modes[label] for label in op.labels], op.lens, op.strides)
            for op in operands
        ]
        code = contract.contraction(node, descs[0].dtype, contraction, node.alpha, node.beta, prod(operands[2].lens))
        return nodes.Tasklet(node.name, node.in_connectors, node.out_connectors, code, language=dtypes.Language.CPP)


@library.register_expansion(Einsum, "cuTENSOR")
class ExpandEinsumCuTensor(ExpandEinsumGPUTensor):
    environments = [cuTensor]

    @staticmethod
    def contract() -> type:
        return ExpandCuTensor


@library.register_expansion(Einsum, "hipTENSOR")
class ExpandEinsumHipTensor(ExpandEinsumGPUTensor):
    environments = [hipTensor]

    @staticmethod
    def contract() -> type:
        return ExpandHipTensorDot
