# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Backward pass implementation for :class:`~dace.libraries.standard.nodes.copy.CopyLibraryNode`."""

import functools
import operator

import dace
import dace.autodiff.utils as ad_utils
from dace import SDFG, Memlet, dtypes, subsets, symbolic
from dace.autodiff.base_abc import AutoDiffException, BackwardContext, BackwardImplementation, BackwardResult
from dace.libraries.standard.helper import (
    GPU_RESIDENT_STORAGES,
    collapse_shape_and_strides,
    is_in_parallel_scope,
    is_parallel_cpu_transfer_size,
)
from dace.libraries.standard.nodes.copy import CopyLibraryNode
from dace.libraries.standard.nodes.copy.common import (
    _both_packed_same_layout,
    _copy_codegen_label,
    _copy_waives_volume_check,
    _delinearized_index,
    _is_cross_cpu_gpu,
)
from dace.registry import autoregister_params
from dace.sdfg import SDFGState, nodes
from dace.sdfg.scope import is_devicelevel_gpu, is_in_scope


@autoregister_params(node_type=CopyLibraryNode, name="pure")
class ReverseCopy(BackwardImplementation):
    """Backward implementation for :class:`~dace.libraries.standard.nodes.copy.CopyLibraryNode`.

    For ``y[out_subset] = x[in_subset]``, accumulate ``grad_x[in_subset] += grad_y[out_subset]``.
    The backward pass generator handles clearing overwritten parts of ``grad_y`` when it
    reverses the destination access node. A single-use temporary needs no extra fill.

    This rule avoids expanding the forward copy into a C++ ``MemcpyCPU`` tasklet that
    autodiff cannot differentiate.
    """

    @staticmethod
    def backward_can_be_applied(node: nodes.Node, state: SDFGState, sdfg: SDFG) -> bool:
        if not isinstance(node, CopyLibraryNode):
            return False
        _, inp, in_subset, _, out, out_subset = node.validate(sdfg, state, allow_cross_storage=True)
        if inp.storage == dtypes.StorageType.GPU_Shared or out.storage == dtypes.StorageType.GPU_Shared:
            thread_level = (
                inp.storage == dtypes.StorageType.Register
                or out.storage == dtypes.StorageType.Register
                or is_in_scope(sdfg, state, node, [dtypes.ScheduleType.GPU_ThreadBlock])
            )
            if not thread_level:
                return False
        single_elt = in_subset.num_elements_exact() == 1 and out_subset.num_elements_exact() == 1
        if single_elt and is_devicelevel_gpu(sdfg, state, node):
            return True
        return not _is_cross_cpu_gpu(inp.storage, out.storage, node, state)

    @staticmethod
    def backward(
        forward_node: nodes.Node,
        context: BackwardContext,
        given_gradients: list[str | None],
        required_gradients: list[str | None],
    ) -> tuple[nodes.Node, BackwardResult]:
        if len(given_gradients) != 1:
            raise AutoDiffException(
                f"Invalid SDFG: copy node {forward_node} should have exactly one output gradient, "
                f"got {len(given_gradients)}"
            )
        if len(required_gradients) != 1:
            raise AutoDiffException(
                f"Invalid SDFG: copy node {forward_node} should have exactly one input gradient, "
                f"got {len(required_gradients)}"
            )

        output_name = given_gradients[0]
        input_name = required_gradients[0]

        _, inp, in_subset, _, out, out_subset = forward_node.validate(
            context.forward_sdfg, context.forward_state, allow_cross_storage=True
        )

        rev_in_conn = "input_gradient"
        rev_out_conn = "output_gradient"
        result = BackwardResult(
            given_grad_names={output_name: rev_in_conn},
            required_grad_names={input_name: rev_out_conn},
        )

        label = _copy_codegen_label(forward_node)
        in_kernel = is_devicelevel_gpu(context.forward_sdfg, context.forward_state, forward_node)
        on_gpu = inp.storage in GPU_RESIDENT_STORAGES or out.storage in GPU_RESIDENT_STORAGES

        if in_subset.num_elements_exact() == 1 and out_subset.num_elements_exact() == 1 and (in_kernel or not on_gpu):
            tasklet = context.backward_state.add_tasklet(
                f"_reverse_{label}",
                inputs={rev_in_conn: out.dtype},
                outputs={rev_out_conn: inp.dtype},
                code=f"{rev_out_conn} = {rev_in_conn}",
                language=dace.Language.Python,
            )
            return tasklet, result

        in_shape, in_strides = collapse_shape_and_strides(in_subset, inp.strides)
        out_shape, out_strides = collapse_shape_and_strides(out_subset, out.strides)
        if not in_shape:
            in_shape, in_strides = [1], [1]
        if not out_shape:
            out_shape, out_strides = [1], [1]

        total = functools.reduce(operator.mul, in_shape, 1)
        zero_size = any(symbolic.equal(s, 0, is_length=False) is True for s in in_shape + out_shape)
        waives_vol = _copy_waives_volume_check(forward_node, context.forward_state)

        same_rank = len(in_shape) == len(out_shape)
        if same_rank:
            if (
                not zero_size
                and not waives_vol
                and any(symbolic.equal(a, b) is False for a, b in zip(in_shape, out_shape))
            ):
                raise AutoDiffException(
                    f"CopyLibraryNode same-rank copy requires matching per-dim shapes; "
                    f"got src {tuple(in_shape)} vs dst {tuple(out_shape)}."
                )
        else:
            if not _both_packed_same_layout(inp, out):
                raise AutoDiffException(
                    f"CopyLibraryNode rank-mismatched copy ({tuple(in_shape)} -> {tuple(out_shape)}) "
                    f"requires both endpoints to be packed in the same major order."
                )
            if not inp.is_packed_c_strides() and not (
                in_subset.is_contiguous_subset(inp) and out_subset.is_contiguous_subset(out)
            ):
                raise AutoDiffException(
                    f"CopyLibraryNode rank-mismatched copy ({tuple(in_shape)} -> {tuple(out_shape)}) "
                    f"requires contiguous subsets on both endpoints in Fortran layout."
                )

        storages = {inp.storage, out.storage}
        is_thread_local = dtypes.StorageType.Register in storages and storages <= {
            dtypes.StorageType.Register,
            dtypes.StorageType.GPU_Shared,
        }
        if is_thread_local or in_kernel:
            schedule = dtypes.ScheduleType.Sequential
        elif on_gpu:
            schedule = dtypes.ScheduleType.GPU_Device
        elif is_in_parallel_scope(forward_node, context.forward_state) or not is_parallel_cpu_transfer_size(total):
            schedule = dtypes.ScheduleType.Sequential
        else:
            schedule = dtypes.ScheduleType.Default

        both_contiguous = (
            not zero_size
            and not waives_vol
            and _both_packed_same_layout(inp, out)
            and in_subset.is_contiguous_subset(inp)
            and out_subset.is_contiguous_subset(out)
        )

        sdfg = SDFG(f"_reverse_{label}_sdfg")
        state = sdfg.add_state(f"_reverse_{label}_state", is_start_block=True)
        wcr = "lambda x, y: x + y"

        if both_contiguous:
            sdfg.add_array(rev_in_conn, [total], out.dtype, out.storage, strides=[1])
            sdfg.add_array(rev_out_conn, [total], inp.dtype, inp.storage, strides=[1])
            map_rng = {"__b_i": (0, total - 1, 1)}
            inputs = {"_in": Memlet(f"{rev_in_conn}[__b_i]")}
            outputs = {"_out": Memlet(f"{rev_out_conn}[__b_i]", wcr=wcr)}
        else:
            sdfg.add_array(rev_in_conn, out_shape, out.dtype, out.storage, strides=out_strides)
            sdfg.add_array(rev_out_conn, in_shape, inp.dtype, inp.storage, strides=in_strides)
            map_params = [f"__i{i}" for i in range(len(in_shape))]
            access_expr = ",".join(map_params)
            outputs = {"_out": Memlet(f"{rev_out_conn}[{access_expr}]", wcr=wcr)}
            if same_rank:
                # Keep unit-stride axes innermost for CPU SIMD / cache locality and GPU warp coalescing.
                axis_order = sorted(
                    range(len(in_shape)),
                    key=lambda d: (
                        (symbolic.equal(in_strides[d], 1) is True) + (symbolic.equal(out_strides[d], 1) is True),
                        symbolic.equal(in_strides[d], 1) is True,
                        d,
                    ),
                )
                map_rng = {map_params[d]: (0, in_shape[d] - 1, 1) for d in axis_order}
                inputs = {"_in": Memlet(f"{rev_in_conn}[{access_expr}]")}
            else:
                # Iterate over in_shape so the WCR write stays affine (provably conflict-free, no spurious atomics).
                map_rng = {p: (0, s - 1, 1) for p, s in zip(map_params, in_shape)}
                flat_i = 0
                for p, s in zip(map_params, in_shape):
                    flat_i = flat_i * s + symbolic.symbol(p)
                read_idx = [flat_i] if len(out_shape) == 1 else _delinearized_index(flat_i, out_shape, "C")
                inputs = {"_in": Memlet(data=rev_in_conn, subset=subsets.Range([(e, e, 1) for e in read_idx]))}

        state.add_mapped_tasklet(
            f"_reverse_{label}_tasklet",
            map_rng,
            inputs,
            "_out = _in",
            outputs,
            schedule=schedule,
            external_edges=True,
        )

        nsdfg = context.backward_state.add_nested_sdfg(
            sdfg,
            [rev_in_conn],
            [rev_out_conn],
            symbol_mapping=ad_utils.backward_symbol_mapping(sdfg, context.backward_state),
        )
        return nsdfg, result
