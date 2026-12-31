# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``"vectorized"`` implementation for the standard ``Reduce`` library node.

Schedule-aware dispatcher: Sequential/Default -> vectorized sequential fold;
CPU_Multicore -> OpenMP expansion; any other schedule or unsupported op raises
instead of mis-lowering.
"""

from copy import deepcopy as dcpy

import dace
import dace.library
from dace import dtypes
from dace.codegen.common import sym2cpp
from dace.frontend.operations import detect_reduction_type
from dace.libraries.standard.nodes.reduce import (
    ExpandReduceOpenMP,
    Reduce,
    stage_reduce_output_wcr,
)
from dace.optionals import required
from dace.sdfg import SDFG, SDFGState
from dace.subsets import as_range
from dace.symbolic import symstr
from dace.transformation import transformation as pm

#: The associative reductions a lane fold takes: the C++ neutral element of type ``{T}`` and the fold of ``{x}`` and
#: ``{y}``. Any other type raises.
LANE_FOLDS: dict[dtypes.ReductionType, tuple[str, str]] = {
    dtypes.ReductionType.Sum: ("0", "{x} + {y}"),
    dtypes.ReductionType.Product: ("1", "{x} * {y}"),
    dtypes.ReductionType.Max: ("-INFINITY", "std::max({x}, {y})"),
    dtypes.ReductionType.Min: ("INFINITY", "std::min({x}, {y})"),
    dtypes.ReductionType.Bitwise_And: ("~(({T})0)", "{x} & {y}"),
    dtypes.ReductionType.Bitwise_Or: ("0", "{x} | {y}"),
    dtypes.ReductionType.Bitwise_Xor: ("0", "{x} ^ {y}"),
}

_VECTORIZED_SEQUENTIAL_SCHEDULES: tuple[dtypes.ScheduleType, ...] = (
    dtypes.ScheduleType.Default,
    dtypes.ScheduleType.Sequential,
)

#: Lanes of the fold, the default width of the vectorization pipeline.
_VEC_W = 8


def _build_vectorized_full_reduction(node: Reduce, state: SDFGState, sdfg: SDFG, redtype: dtypes.ReductionType) -> SDFG:
    # Vectorized 1-D full-reduction nested SDFG, ``NotImplementedError`` if out of scope.
    node.validate(sdfg, state)
    inedge = node.input_edge(state)
    outedge = node.output_edge(state)
    insubset = dcpy(inedge.data.subset)
    isqdim = as_range(insubset).squeeze()
    outsubset = dcpy(outedge.data.subset)
    as_range(outsubset).squeeze()
    input_data = sdfg.arrays[required(inedge.data.data)]
    output_data = sdfg.arrays[required(outedge.data.data)]

    axes = node.axes if node.axes is not None else list(range(len(inedge.data.subset)))
    in_sizes = as_range(insubset).size()
    out_elems = 1
    for s in as_range(outsubset).size():
        out_elems *= s

    # Only contiguous 1-D full-reduction-to-scalar. Non-unit step (strided input
    # ``a[0:2N:2]``) can't use the contiguous SIMD load of ``horizontal_fold``.
    if (
        len(axes) != len(inedge.data.subset)
        or len(in_sizes) != 1
        or out_elems != 1
        or any(str(step) != "1" for (_, _, step) in as_range(insubset).ranges)
    ):
        raise NotImplementedError(
            f"ExpandReduceVectorized: node {node.label} reduces axes {axes} of input subset {insubset} into "
            f"{out_elems} output elements, but only a contiguous 1-D full reduction to a scalar is vectorized. "
            "Select the 'pure' implementation for this node."
        )

    ctype = output_data.dtype.ctype
    m_expr = symstr(in_sizes[0])

    nsdfg = dace.SDFG("reduce_vectorized")
    nsdfg.add_array(
        "_in",
        as_range(insubset).size(),
        input_data.dtype,
        strides=[s for i, s in enumerate(input_data.strides) if i in isqdim],
        storage=input_data.storage,
    )
    nsdfg.add_array("_out", as_range(outsubset).size(), output_data.dtype, storage=output_data.storage)
    nsdfg.append_global_code('#include "dace/horizontal_reduce.h"')

    inedge.dst_conn = "_in"
    outedge.src_conn = "_out"
    node.add_in_connector("_in")
    node.add_out_connector("_out")

    neutral, fold = LANE_FOLDS[redtype]
    initial = f"({ctype})__out" if node.identity is None else f"({ctype})({sym2cpp(node.identity)})"
    combined = fold.format(x="__fold_l", y="__fold_r")
    code = (
        f"__out = horizontal_fold<{_VEC_W}>(__inp, (long long)({m_expr}), {initial}, ({ctype})({neutral.format(T=ctype)}), "
        f"[]({ctype} __fold_l, {ctype} __fold_r) {{ return ({ctype})({combined}); }});"
    )

    nstate = nsdfg.add_state()
    r = nstate.add_read("_in")
    w = nstate.add_write("_out")
    t = nstate.add_tasklet("reduce_vectorized", {"__inp"}, {"__out"}, code, dace.dtypes.Language.CPP)
    nstate.add_edge(r, None, t, "__inp", dace.Memlet(data="_in", subset=f"0:{m_expr}"))
    nstate.add_edge(t, "__out", w, None, dace.Memlet(data="_out", subset="0"))
    return nsdfg


@dace.library.expansion
class ExpandReduceVectorized(pm.ExpandTransformation):
    """Schedule-aware ``"vectorized"`` expansion of a ``Reduce`` node."""

    environments: list[type] = []

    @staticmethod
    def expansion(node: Reduce, state: SDFGState, sdfg: SDFG) -> SDFG:
        """Dispatch the reduction by operator and schedule.

        :param node: the ``Reduce`` library node.
        :param state: state containing ``node``.
        :param sdfg: SDFG containing ``state``.
        :returns: expanded nested SDFG (delegated).
        :raises NotImplementedError: reduction op is not associative with a
            horizontal-reduce primitive, or schedule is neither sequential/default
            nor CPU multicore.
        """
        redtype = detect_reduction_type(node.wcr)
        if redtype not in LANE_FOLDS:
            raise NotImplementedError(
                f"ExpandReduceVectorized: reduction operator {redtype} has no associative "
                f"horizontal-reduce lowering; supported: {sorted(t.name for t in LANE_FOLDS)}. "
                f"wcr={node.wcr!r}"
            )

        schedule = node.schedule
        if schedule in _VECTORIZED_SEQUENTIAL_SCHEDULES:
            # Vectorized kernel for the full reduction; stage an out-edge WCR first so the builder sees a plain edge.
            stage_reduce_output_wcr(node, state)
            return _build_vectorized_full_reduction(node, state, sdfg, redtype)
        if schedule == dtypes.ScheduleType.CPU_Multicore:
            # OpenMP owns thread split + cross-thread combine via its reduction
            # clause; per-thread chunk is the inner kernel.
            return ExpandReduceOpenMP.delegate(node, state, sdfg)

        raise NotImplementedError(
            f"ExpandReduceVectorized: schedule {schedule} is not supported in the CPU "
            f"vectorization pipeline (expected Sequential/Default or CPU_Multicore). "
            f"A GPU/MPI/other-scheduled reduction must use its own implementation, "
            f"not 'vectorized'."
        )


Reduce.register_implementation("vectorized", ExpandReduceVectorized)
