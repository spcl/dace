# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``Scan`` library node: in-place / out-of-place prefix scan over a 1-D array.

A *scan* (also "prefix-reduction") computes per-position partial reductions of an
input array: for an inclusive scan with op ``+``::

    out[k] = in[0] + in[1] + ... + in[k]    for k in 0..N-1

For an exclusive scan with identity ``e``::

    out[k] = e + in[0] + ... + in[k-1]      for k in 0..N-1  (out[0] == e)

This is the canonical *parallel-prefix* primitive: a true scan keeps every
partial sum visible, so a downstream consumer can read any ``out[k]``. It is
*not* equivalent to a single ``Reduce`` -- that collapses to one scalar and
loses the per-position values.

Why a library node, not a transformation: GPU implementations (Blelloch upsweep
+ downsweep) have O(N log N) work / O(log N) depth and are non-trivial to
emit from generic SDFG primitives; the CPU implementation is a tight
memory-bandwidth-bound sequential loop. Both already exist as battle-tested
library functions (``gpucub::DeviceScan`` on GPU, ``std::partial_sum`` /
``std::inclusive_scan`` / ``std::exclusive_scan`` on CPU). The libnode is the
right level of abstraction.

Implementations:

- ``CPU`` -- ``dace::scan::*`` from :file:`dace/runtime/include/dace/scan.hpp`: a
  blocked three-phase scan over one OpenMP region, each phase vectorised by an
  OpenMP 5.0 ``simd`` ``inscan``. Below the header's element threshold it is that
  same vectorised pass on one thread, which is what the cloudsc-style
  vertical-flux pattern (N ~ 137) gets.
- ``CUDA`` -- ``gpucub::DeviceScan::InclusiveScan`` / ``ExclusiveScan`` (Blelloch
  upsweep + downsweep; memory-bandwidth-bound on modern NVIDIA GPUs at
  GKeys/s rates).
- ``sequential`` -- portable single-loop fallback (used when neither CPU nor CUDA
  expansion applies, e.g. for FPGA backends in v1).
- ``pure`` -- the same single-loop scan built from SDFG components (loop regions and Python
  tasklets), for consumers that read the SDFG rather than compile it.

For supported binary ops, see :func:`_combine_expr` and :data:`_OP_TO_CUB`. The
op must be associative -- ``+``, ``*``, ``min``, ``max`` -- so the order of the
partial reductions does not change the result.
"""

import enum
import re

import numpy
import sympy

import dace
from dace import cpf_lowering, dtypes, library, nodes, symbolic
from dace.codegen.common import global_code_id, sym2cpp

# CUB env is imported lazily inside ``ExpandCUDA.expansion`` to break the
# ``dace.libraries.standard.nodes.scan`` <-> ``dace.libraries.standard.environments.cub``
# circular import (cub.py pulls in standard.environments, which loads this module).
from dace.libraries.standard import block_reduce
from dace.libraries.standard.block_reduce import schedule_dispatch
from dace.libraries.standard.environments.cpu import CPU as CPUEnv
from dace.libraries.standard.environments.cub import BlockCollectives, ScanScratch
from dace.libraries.standard.helper import GPU_RESIDENT_STORAGES, free_parameters, single_core_expansion
from dace.libraries.standard.pure_components import chain as chain_blocks
from dace.libraries.standard.pure_components import counted_loop, element, operand_array, tasklet_state
from dace.memlet import Memlet
from dace.optionals import required
from dace.properties import CodeBlock, EnumProperty, Property, SymbolicProperty
from dace.sdfg.state import LoopRegion
from dace.sdfg.tasklet_utils import add_abort_guard
from dace.transformation.transformation import ExpandTransformation

# Connector names exposed for library-node builders.
INPUT_CONNECTOR_NAME = "_scan_in"
OUTPUT_CONNECTOR_NAME = "_scan_out"
#: Optional seed input. When wired, the expansion emits an inclusive scan
#: with an initial accumulator value (``out[k] = init OP in[0] OP ... OP in[k]``),
#: which lets the LiftScans rewrite skip its separate seed-add Map. At ``stride = S > 1``
#: it carries ``S`` values, one per residue class: class ``k`` starts at ``init[k] OP in[k]``.
INIT_CONNECTOR_NAME = "_scan_init"

#: Second input array, wired only when ``op is ScanOp.AFFINE``: the per-element
#: coefficient ``c`` of ``out[k] = c[k] * out[k-1] + d[k]``. ``_scan_in`` carries ``d``.
COEF_CONNECTOR_NAME = "_scan_coef"
#: Wired only when ``op is ScanOp.LINEAR2``: the coefficient ``c2`` of the ``out[k-2]`` term.
COEF2_CONNECTOR_NAME = "_scan_coef2"
#: Wired only when ``op is ScanOp.MOEBIUS``: the constant ``q0`` of the denominator.
DEN_CONNECTOR_NAME = "_scan_den"


def in_connector(chain: int = 0) -> str:
    """Input connector of scan chain ``chain`` (chain 0 keeps the bare name)."""
    return INPUT_CONNECTOR_NAME if chain == 0 else f"{INPUT_CONNECTOR_NAME}_{chain}"


def out_connector(chain: int = 0) -> str:
    """Output connector of scan chain ``chain``."""
    return OUTPUT_CONNECTOR_NAME if chain == 0 else f"{OUTPUT_CONNECTOR_NAME}_{chain}"


def coef_connector(chain: int = 0) -> str:
    """Coefficient-input connector name for ``chain`` (affine scans only)."""
    return COEF_CONNECTOR_NAME if chain == 0 else f"{COEF_CONNECTOR_NAME}_{chain}"


def init_connector(chain: int = 0) -> str:
    """Optional init connector of scan chain ``chain``."""
    return INIT_CONNECTOR_NAME if chain == 0 else f"{INIT_CONNECTOR_NAME}_{chain}"


class ScanOp(enum.Enum):
    """Associative binary operations supported by the :class:`Scan` libnode."""

    SUM = "sum"
    PRODUCT = "product"
    MIN = "min"
    MAX = "max"
    #: ``out[k] = c[k] * out[k-1] + d[k]`` -- a first-order LINEAR recurrence. The four ops above
    #: carry a value; this one carries the affine map ``x -> a*x + b``, and its monoid is map
    #: composition. It is a scan in every structural sense (associative, fixed-width carry, same
    #: blocked lowering) but it reads a SECOND array through ``_scan_coef`` and cannot borrow any
    #: of the scalar-op plumbing: no ``std`` functor, no OpenMP built-in reduction identifier, no
    #: CUB functor. Every shape that would need one refuses it explicitly rather than KeyError.
    #:
    #: Only linearity in the carry makes the map close under composition. ``out[k] = f(out[k-1])``
    #: for a nonlinear ``f`` is still associative under composition, but the carry is then the
    #: whole function and there is nothing of bounded width to scan over; ``LiftScans``'s matcher
    #: proves linearity symbolically before it ever builds these buffers.
    AFFINE = "affine"
    #: ``out[k] = c[k] * out[k-1] + c2[k] * out[k-2] + d[k]`` -- the SECOND-order linear recurrence.
    #: Its carry is the affine map of the pair ``(out[k-1], out[k-2])``: a 2x2 matrix and a 2-vector.
    #: Reads ``_scan_coef`` and ``_scan_coef2``, and ``_scan_init`` holds ``(out[-2], out[-1])``.
    #: Inclusive, single-chain and unit-stride: the CPU, sequential, pure and CUDA expansions.
    LINEAR2 = "linear2"
    #: ``out[k] = (p1[k] * out[k-1] + p0[k]) / (q1[k] * out[k-1] + q0[k])`` -- the first-order linear-fractional
    #: (Moebius) recurrence. Its carry is the projective 2x2 matrix ``[[p1, p0], [q1, q0]]``, composed as a
    #: product rescaled by its largest entry. ``_scan_coef`` is ``p1``, ``_scan_in`` is ``p0``, ``_scan_coef2`` is
    #: ``q1``, ``_scan_den`` is ``q0`` and ``_scan_init`` holds ``out[-1]``. Inclusive, single-chain, unit-stride.
    MOEBIUS = "moebius"


#: Map op enum to the suffix of the OpenMP-scan function in ``dace/scan.hpp``.
#: The ``CPU`` expansion emits ``dace::scan::inclusive_<suffix>`` / ``exclusive_<suffix>``.
_OP_TO_OMP_SUFFIX = {
    ScanOp.SUM: "sum",
    ScanOp.PRODUCT: "product",
    ScanOp.MIN: "min",
    ScanOp.MAX: "max",
    ScanOp.AFFINE: "affine",
}

#: Map op enum to the OpenMP reduction identifier used by the ``reduction(inscan, <id>: ...)``
#: clause the multi-chain expansion emits. All four are OpenMP built-ins, so no
#: ``declare reduction`` is needed.
_OP_TO_OMP_REDUCTION = {
    ScanOp.SUM: "+",
    ScanOp.PRODUCT: "*",
    ScanOp.MIN: "min",
    ScanOp.MAX: "max",
}

#: Map op enum to the CUB-side binary functor for ``gpucub::DeviceScan::InclusiveScan``.
#: Routed through the ``DACE_CUB_*_OP`` macros from ``dace/cub_compat.cuh`` so the
#: same SDFG source builds against CUDA Toolkit 12 (CUB <= 2.x has ``gpucub::Sum`` /
#: ``gpucub::Min`` / ``gpucub::Max``) and 13 (CCCL 3.x dropped those in favour of
#: ``cuda::std::plus`` + device lambdas).
_OP_TO_CUB = {
    ScanOp.SUM: "DACE_CUB_SUM_OP",
    ScanOp.PRODUCT: "DACE_CUB_MUL_OP",
    ScanOp.MIN: "DACE_CUB_MIN_OP",
    ScanOp.MAX: "DACE_CUB_MAX_OP",
}

#: Fold identity per op as a C++ expression at element type ``{ct}``. The blocked
#: parallel shape needs one for its per-block reduce pass; ``min``/``max`` take the
#: runtime's neutral elements, which are what OpenMP seeds a reduction private copy
#: to, so a block that the fold skips cannot move the result.
_OP_TO_FOLD_IDENTITY = {
    ScanOp.SUM: "static_cast<{ct}>(0)",
    ScanOp.PRODUCT: "static_cast<{ct}>(1)",
    ScanOp.MIN: "::dace::scan::detail::min_identity<{ct}>()",
    ScanOp.MAX: "::dace::scan::detail::max_identity<{ct}>()",
}

#: Default identity literal for ``exclusive`` scans, per op.
_OP_TO_IDENTITY_CPP = {
    ScanOp.SUM: "0",
    ScanOp.PRODUCT: "1",
    # ``min``/``max`` have no universal identity in C++ literal form -- callers must
    # supply ``identity`` explicitly for exclusive ``min``/``max`` scans.
    ScanOp.MIN: None,
    ScanOp.MAX: None,
}


def _validate_chain(node: "Scan", state: dace.SDFGState, sdfg: dace.SDFG, chain: int):
    """Resolve and validate one chain's in/out/init edges; raise on any wiring/shape/dtype
    mismatch. ``_scan_init`` is optional; when present it holds one seed (``stride`` seeds when strided)
    whose dtype matches the output array's element type.
    """
    in_conn, out_conn, init_conn = in_connector(chain), out_connector(chain), init_connector(chain)
    in_edges = [e for e in state.in_edges(node) if e.dst_conn == in_conn]
    out_edges = [e for e in state.out_edges(node) if e.src_conn == out_conn]
    init_edges = [e for e in state.in_edges(node) if e.dst_conn == init_conn]
    if len(in_edges) != 1 or len(out_edges) != 1:
        raise ValueError(
            f"Scan node {node.label} expects exactly one ``{in_conn}`` in-edge and one ``{out_conn}`` out-edge."
        )
    if len(init_edges) > 1:
        raise ValueError(
            f"Scan node {node.label}: ``{init_conn}`` is optional but at "
            f"most one in-edge is allowed; got {len(init_edges)}."
        )
    in_desc = sdfg.arrays[required(in_edges[0].data.data)]
    out_desc = sdfg.arrays[required(out_edges[0].data.data)]
    if not isinstance(in_desc, dace.data.Array) or not isinstance(out_desc, dace.data.Array):
        raise ValueError(
            f"Scan requires Array inputs/outputs; got {type(in_desc).__name__} -> {type(out_desc).__name__}."
        )
    if in_desc.dtype != out_desc.dtype and not widening_is_value_preserving(in_desc.dtype, out_desc.dtype):
        raise ValueError(
            f"Scan input/output dtype mismatch: {in_desc.dtype} vs {out_desc.dtype}. Only a "
            f"value-preserving integer WIDENING is allowed, and only on the unit-stride "
            f"single-chain host expansions."
        )
    coef_edges = [e for e in state.in_edges(node) if e.dst_conn == coef_connector(chain)]
    if node.op in (ScanOp.LINEAR2, ScanOp.MOEBIUS):
        validate_linear2(node, state, sdfg, out_desc)
    if node.op in (ScanOp.AFFINE, ScanOp.LINEAR2, ScanOp.MOEBIUS):
        if len(coef_edges) != 1:
            raise ValueError(
                f"Scan node {node.label}: ``op={node.op.name}`` requires exactly one "
                f"``{coef_connector(chain)}`` in-edge; got {len(coef_edges)}."
            )
        coef_desc = sdfg.arrays[required(coef_edges[0].data.data)]
        if not isinstance(coef_desc, dace.data.Array):
            raise ValueError(
                f"Scan node {node.label}: ``{coef_connector(chain)}`` must be an Array; got {type(coef_desc).__name__}."
            )
        # The ACCUMULATOR's type: the coefficient multiplies the carry, so a coefficient in a
        # different type would silently pick the promotion C++ happens to give it.
        if coef_desc.dtype != out_desc.dtype:
            raise ValueError(
                f"Scan node {node.label}: ``{coef_connector(chain)}`` dtype "
                f"{coef_desc.dtype} must match output dtype {out_desc.dtype}."
            )
        if (
            symbolic.equal(
                required(coef_edges[0].data.subset).num_elements(), required(in_edges[0].data.subset).num_elements()
            )
            is False
        ):
            raise ValueError(
                f"Scan node {node.label}: ``{coef_connector(chain)}`` spans "
                f"{required(coef_edges[0].data.subset).num_elements()} elements against "
                f"``{in_conn}``'s {required(in_edges[0].data.subset).num_elements()}."
            )
    elif coef_edges:
        raise ValueError(
            f"Scan node {node.label}: ``{coef_connector(chain)}`` is wired but ``op`` is {node.op.value!r}, not AFFINE."
        )
    if init_edges:
        init_desc = sdfg.arrays[required(init_edges[0].data.data)]
        # The OUTPUT dtype, not the input's: ``_scan_init`` is the accumulator's entry value, and
        # the accumulator is the output element type (identical to the input's unless widening).
        if init_desc.dtype != out_desc.dtype:
            raise ValueError(
                f"Scan node {node.label}: ``{init_conn}`` dtype "
                f"{init_desc.dtype} must match output dtype {out_desc.dtype}."
            )
    return in_desc, out_desc, in_edges[0], out_edges[0], (init_edges[0] if init_edges else None)


def validate_linear2(node: "Scan", state: dace.SDFGState, sdfg: dace.SDFG, out_desc) -> None:
    """The second-order and linear-fractional shapes: one inclusive unit-stride chain, ``_scan_coef2`` (and for
    ``MOEBIUS`` ``_scan_den``) beside ``_scan_coef``, and the seeds (two, or one for ``MOEBIUS``)."""
    op = node.op.name
    if node.chains != 1 or node.exclusive or segmented(node) or not symbolic.equal_valued(1, node.stride):
        raise ValueError(f"Scan node {node.label}: ``op={op}`` is inclusive, single-chain and unit-stride.")
    operands = [COEF2_CONNECTOR_NAME] + ([DEN_CONNECTOR_NAME] if node.op is ScanOp.MOEBIUS else [])
    # Each extra operand the op reads: one edge, of the accumulator's dtype
    for conn in operands:
        wired = [e for e in state.in_edges(node) if e.dst_conn == conn]
        if len(wired) != 1 or sdfg.arrays[required(wired[0].data.data)].dtype != out_desc.dtype:
            raise ValueError(f"Scan node {node.label}: ``op={op}`` needs one ``{conn}`` of the output dtype.")
    seeds = 1 if node.op is ScanOp.MOEBIUS else 2
    init = [e for e in state.in_edges(node) if e.dst_conn == INIT_CONNECTOR_NAME]
    if len(init) != 1 or symbolic.equal(required(init[0].data.subset).num_elements(), seeds) is False:
        raise ValueError(f"Scan node {node.label}: ``op={op}`` needs {seeds} seed(s) in ``{INIT_CONNECTOR_NAME}``.")


def linear2_tasklet(node: "Scan", state: dace.SDFGState, sdfg: dace.SDFG, out_desc, parallel: bool) -> nodes.Tasklet:
    """The second-order recurrence: the blocked runtime call, or the naked two-accumulator loop."""
    n_expr = _resolve_length(node, state, sdfg)
    c1, c2, d, o, init = (
        COEF_CONNECTOR_NAME,
        COEF2_CONNECTOR_NAME,
        INPUT_CONNECTOR_NAME,
        OUTPUT_CONNECTOR_NAME,
        INIT_CONNECTOR_NAME,
    )
    if parallel:
        code = f"::dace::scan::inclusive_linear2({c1}, {c2}, {d}, {o}, static_cast<long>({n_expr}), {init});"
        language = dace.Language.CPP
    else:
        code = (
            f"_n = {n_expr}\n"
            f"_p = {init}[1]\n"
            f"_q = {init}[0]\n"
            f"for _k in range(_n):\n"
            f"    _y = {c1}[_k] * _p + {c2}[_k] * _q + {d}[_k]\n"
            f"    {o}[_k] = _y\n"
            f"    _q = _p\n"
            f"    _p = _y"
        )
        language = dace.Language.Python
    return nodes.Tasklet(
        node.name,
        inputs=dict.fromkeys([d, c1, c2, init]),
        outputs={o: None},
        code=code,
        language=language,
    )


def moebius_tasklet(node: "Scan", state: dace.SDFGState, sdfg: dace.SDFG, out_desc, parallel: bool) -> nodes.Tasklet:
    """The linear-fractional recurrence: the blocked runtime call, or the naked loop."""
    n_expr = _resolve_length(node, state, sdfg)
    p1, p0, q1, q0, o, init = (
        COEF_CONNECTOR_NAME,
        INPUT_CONNECTOR_NAME,
        COEF2_CONNECTOR_NAME,
        DEN_CONNECTOR_NAME,
        OUTPUT_CONNECTOR_NAME,
        INIT_CONNECTOR_NAME,
    )
    # The sequential form walks the positions in order, one division each
    if parallel:
        code = f"::dace::scan::inclusive_moebius({p1}, {p0}, {q1}, {q0}, {o}, static_cast<long>({n_expr}), {init});"
        language = dace.Language.CPP
    else:
        code = (
            f"_n = {n_expr}\n"
            f"_x = {init}\n"
            f"for _k in range(_n):\n"
            f"    _x = ({p1}[_k] * _x + {p0}[_k]) / ({q1}[_k] * _x + {q0}[_k])\n"
            f"    {o}[_k] = _x"
        )
        language = dace.Language.Python
    return nodes.Tasklet(
        node.name,
        inputs=dict.fromkeys([p0, p1, q1, q0, init]),
        outputs={o: None},
        code=code,
        language=language,
    )


def moebius_pure_sdfg(node: "Scan", state: dace.SDFGState, sdfg: dace.SDFG) -> dace.SDFG:
    """:func:`moebius_tasklet`'s loop as SDFG components: one accumulator, seeded from ``_scan_init``."""
    nsdfg = dace.SDFG(f"{node.label}_pure")
    # Each wired connector of the libnode: an array of the nested SDFG
    for edge in [*state.in_edges(node), *state.out_edges(node)]:
        operand_array(nsdfg, edge.dst_conn if edge.dst is node else edge.src_conn, edge, sdfg)
    n = symbolic.symstr(
        required(next(e for e in state.in_edges(node) if e.dst_conn == INPUT_CONNECTOR_NAME).data.subset).num_elements()
    )
    acc = accumulator(nsdfg, 0)
    seed = seed_state(nsdfg, 0, acc, "init", "0")
    (k,) = free_parameters([SCAN_INDEX], [*nsdfg.arrays.values(), node])
    reads = {
        X: Memlet(element(nsdfg, INPUT_CONNECTOR_NAME, k)),
        COEF: Memlet(element(nsdfg, COEF_CONNECTOR_NAME, k)),
        COEF2: Memlet(element(nsdfg, COEF2_CONNECTOR_NAME, k)),
        DEN: Memlet(element(nsdfg, DEN_CONNECTOR_NAME, k)),
        ACC: Memlet(f"{acc}[0]"),
    }
    writes = {NEXT: Memlet(f"{acc}[0]"), Y: Memlet(element(nsdfg, OUTPUT_CONNECTOR_NAME, k))}
    code = f"{Y} = ({COEF} * {ACC} + {X}) / ({COEF2} * {ACC} + {DEN})\n{NEXT} = {Y}"
    loop = counted_loop("scan_0", k, "0", n, "1")
    chain_blocks(loop, [tasklet_state(nsdfg, "step_0", code, reads, writes)])
    chain_blocks(nsdfg, [seed, loop])
    return nsdfg


def linear2_pure_sdfg(node: "Scan", state: dace.SDFGState, sdfg: dace.SDFG) -> dace.SDFG:
    """:func:`linear2_tasklet`'s loop as SDFG components: two accumulators, seeded from ``_scan_init``."""
    nsdfg = dace.SDFG(f"{node.label}_pure")
    # Mirror each operand of the library node as an array of the nested SDFG
    for edge in [*state.in_edges(node), *state.out_edges(node)]:
        operand_array(nsdfg, edge.dst_conn if edge.dst is node else edge.src_conn, edge, sdfg)
    n = symbolic.symstr(
        required(next(e for e in state.in_edges(node) if e.dst_conn == INPUT_CONNECTOR_NAME).data.subset).num_elements()
    )
    prev = accumulator(nsdfg, 0)
    prev2 = nsdfg.add_scalar("acc_2", nsdfg.arrays[prev].dtype, transient=True, storage=dtypes.StorageType.Register)[0]
    seed = tasklet_state(
        nsdfg,
        "seed",
        f"{NEXT} = {X}[1]\n{NEXT2} = {X}[0]",
        {X: Memlet(f"{INIT_CONNECTOR_NAME}[0:2]")},
        {NEXT: Memlet(f"{prev}[0]"), NEXT2: Memlet(f"{prev2}[0]")},
    )
    (k,) = free_parameters([SCAN_INDEX], [*nsdfg.arrays.values(), node])
    reads = {
        X: Memlet(element(nsdfg, INPUT_CONNECTOR_NAME, k)),
        COEF: Memlet(element(nsdfg, COEF_CONNECTOR_NAME, k)),
        COEF2: Memlet(element(nsdfg, COEF2_CONNECTOR_NAME, k)),
        ACC: Memlet(f"{prev}[0]"),
        ACC2: Memlet(f"{prev2}[0]"),
    }
    writes = {
        NEXT: Memlet(f"{prev}[0]"),
        NEXT2: Memlet(f"{prev2}[0]"),
        Y: Memlet(element(nsdfg, OUTPUT_CONNECTOR_NAME, k)),
    }
    code = f"{Y} = {COEF} * {ACC} + {COEF2} * {ACC2} + {X}\n{NEXT2} = {ACC}\n{NEXT} = {Y}"
    loop = counted_loop("scan_0", k, "0", n, "1")
    chain_blocks(loop, [tasklet_state(nsdfg, "step_0", code, reads, writes)])
    chain_blocks(nsdfg, [seed, loop])
    return nsdfg


def segmented(node: "Scan") -> bool:
    """Whether ``node`` scans several consecutive segments rather than its whole input."""
    return not symbolic.equal_valued(1, node.segments)


def refuse_segments(node: "Scan", expansion: str) -> None:
    """Only ``CUDA`` lowers a segmented scan; every other expansion would scan across the segment boundaries."""
    if segmented(node):
        raise NotImplementedError(f"Scan({expansion}): ``segments`` != 1 is lowered by the CUDA expansion only.")


def _validate_inputs_and_outputs(node: "Scan", state: dace.SDFGState, sdfg: dace.SDFG):
    """Validate every chain and return chain 0's ``(in_desc, out_desc, in_edge, out_edge)``.

    The chains are INDEPENDENT scans sharing one libnode (and, on the parallel CPU
    schedule, one OpenMP region), so they must agree on element count and dtype --
    they are lowered as list items of a single ``reduction(inscan, ...)`` clause.
    """
    if segmented(node) and (
        node.chains != 1
        or node.exclusive
        or node.op is ScanOp.AFFINE
        or _has_init(node)
        or not symbolic.equal_valued(1, node.stride)
    ):
        raise ValueError(
            f"Scan node {node.label}: ``segments`` != 1 needs an inclusive, single-chain, unit-stride, "
            f"unseeded scan that is not AFFINE."
        )
    first = None
    for chain in range(node.chains):
        in_desc, out_desc, in_edge, out_edge, _ = _validate_chain(node, state, sdfg, chain)
        if first is None:
            first = (in_desc, out_desc, in_edge, out_edge)
            continue
        if in_desc.dtype != first[0].dtype or out_desc.dtype != first[1].dtype:
            raise ValueError(
                f"Scan node {node.label}: chain {chain} dtypes {in_desc.dtype} -> "
                f"{out_desc.dtype} differ from chain 0's {first[0].dtype} -> "
                f"{first[1].dtype}; chains share one scan loop."
            )
        if (
            symbolic.equal(required(in_edge.data.subset).num_elements(), required(first[2].data.subset).num_elements())
            is False
        ):
            raise ValueError(
                f"Scan node {node.label}: chain {chain} spans "
                f"{required(in_edge.data.subset).num_elements()} elements against chain 0's "
                f"{required(first[2].data.subset).num_elements()}; chains share one scan loop."
            )
    if segmented(node):
        count = symbolic.simplify(node.segments)
        if isinstance(count, sympy.Integer) and int(count) <= 0:
            raise ValueError(f"Scan node {node.label}: ``segments`` must be positive; got {count}.")
        length = symbolic.simplify(required(first[2].data.subset).num_elements())
        if (
            isinstance(count, sympy.Integer)
            and int(count) > 0
            and isinstance(length, sympy.Integer)
            and int(length) % int(count) != 0
        ):
            raise ValueError(
                f"Scan node {node.label}: ``segments`` must evenly divide the scan length; got {length} % {count} != 0."
            )
    return first


def widening_is_value_preserving(in_dtype, out_dtype) -> bool:
    """Whether a scan may read ``in_dtype`` and accumulate into a wider ``out_dtype``.

    The accumulator is the OUTPUT element type, so a narrow input is read and widened per element.
    That is what lets stream compaction carry its predicate mask as ``int8`` -- one byte per
    element instead of eight -- while the ranks it prefix-sums into stay ``int64``, which they must
    (a rank is an index). Summing in the input type would wrap at 127.

    Only integers, only strictly wider, and never signed -> unsigned: every other pair either loses
    range (``float64 -> float32``) or reinterprets negatives, and a scan that silently changes a
    value is worse than one that refuses.

    :param in_dtype: the input array's element type.
    :param out_dtype: the output array's element type, which is also the accumulator's.
    :returns: True if the widening is value-preserving.
    """
    if not (numpy.issubdtype(in_dtype.type, numpy.integer) and numpy.issubdtype(out_dtype.type, numpy.integer)):
        return False
    if out_dtype.bytes <= in_dtype.bytes:
        return False
    return not (
        numpy.issubdtype(in_dtype.type, numpy.signedinteger) and numpy.issubdtype(out_dtype.type, numpy.unsignedinteger)
    )


def refuse_widening(node: "Scan", in_desc, out_desc, shape: str) -> None:
    """Raise when a widening scan reaches a shape that has no widening implementation.

    The widening accumulator lives in the unit-stride single-chain host routines only. The strided
    form carries one accumulator per residue class seeded from the input, the multi-chain form
    spells K accumulators into one ``inscan`` clause at a single ctype, and ``gpucub::DeviceScan``
    deduces its accumulator from the input iterator -- each would need its own widening design.
    Refuse loudly; a silent narrow accumulator is a wrong answer, not a slow one.
    """
    if in_desc.dtype != out_desc.dtype:
        raise NotImplementedError(
            f"Scan {node.label}: a widening scan ({in_desc.dtype} -> {out_desc.dtype}) is not supported with {shape}."
        )


def refuse_affine_shape(node: "Scan", shape: str) -> None:
    """Raise when an affine scan reaches a shape whose lowering only exists for the scalar ops.

    The affine carry is a PAIR, so every place the scalar plumbing names a single accumulator has
    to be redesigned rather than reused: an ``inscan`` reduction needs a built-in or declared
    identifier for the pair, and a residue-class split needs one pair per class. The unit-stride
    CUDA path has its pair and its functor (``dace/cuda/scan_affine.cuh``); the shapes still listed
    here do not, and a silent fallback to a scalar op would compute a different function. Refuse.
    """
    if node.op is ScanOp.AFFINE:
        raise NotImplementedError(f"Scan {node.label}: ``op=AFFINE`` is not supported with {shape}.")


def _has_init(node: "Scan", chain: int = 0) -> bool:
    """``True`` iff chain ``chain`` has the optional ``_scan_init`` connector wired."""
    return init_connector(chain) in node.in_connectors


def seed_desc(node: "Scan", state: dace.SDFGState, sdfg: dace.SDFG, chain: int):
    """Descriptor behind chain ``chain``'s wired ``_scan_init``, or None when it carries no seed."""
    conn = init_connector(chain)
    edge = next((e for e in state.in_edges(node) if e.dst_conn == conn), None)
    return None if edge is None else sdfg.arrays[required(edge.data.data)]


def coef_desc(node: "Scan", state: dace.SDFGState, sdfg: dace.SDFG, chain: int = 0):
    """Descriptor behind chain ``chain``'s ``_scan_coef``; affine scans always wire one."""
    conn = coef_connector(chain)
    edge = next(e for e in state.in_edges(node) if e.dst_conn == conn)
    return sdfg.arrays[required(edge.data.data)]


def _resolve_length(node: "Scan", state: dace.SDFGState, _sdfg: dace.SDFG) -> str:
    """C++ expression for the number of elements ``N`` in the input edge."""
    in_edges = [e for e in state.in_edges(node) if e.dst_conn == INPUT_CONNECTOR_NAME]
    return sym2cpp(required(in_edges[0].data.subset).num_elements())


def _is_length_one(node: "Scan", state: dace.SDFGState) -> bool:
    """``True`` if the input subset is statically a single element. Single-element scans
    degenerate to a trivial copy (inclusive) or identity write (exclusive) -- no array
    iteration, no iterator-based template instantiation that would conflict with the
    codegen's scalar-typing of single-element subsets."""
    in_edges = [e for e in state.in_edges(node) if e.dst_conn == INPUT_CONNECTOR_NAME]
    n = symbolic.simplify(required(in_edges[0].data.subset).num_elements())
    return isinstance(n, sympy.Integer) and int(n) == 1


def degenerate_scan_tasklet(node: "Scan", state: dace.SDFGState) -> nodes.Tasklet:
    """The one-element scan of a scalar op, every chain, as a PYTHON tasklet.

    A statically length-1 subset arrives at the codegen scalar-typed, so the loop and runtime-call
    shapes would index a scalar. Each chain writes what the N-element loop writes at position 0:
    inclusive ``init OP in``, or ``in`` when unseeded; exclusive the seed :func:`chain_seed` picks.
    """
    inputs: dict[str, None] = {}
    lines: list[str] = []
    for chain in range(node.chains):
        in_conn, out_conn, init_conn = in_connector(chain), out_connector(chain), init_connector(chain)
        inputs[in_conn] = None
        init = init_conn
        init_edge = next((e for e in state.in_edges(node) if e.dst_conn == init_conn), None)
        if init_edge is not None:
            inputs[init_conn] = None
            # a strided seed carries one entry per residue class; position 0 is class 0
            if not symbolic.equal_valued(1, required(init_edge.data.subset).num_elements()):
                init = f"{init_conn}[0]"
        if node.exclusive:
            seed = chain_seed(node, chain)
            lines.append(f"{out_conn} = {init if seed == 'init' else seed}")
        elif init_edge is not None:
            lines.append(f"{out_conn} = {COMBINE_PY[node.op].format(a=init, x=in_conn)}")
        else:
            lines.append(f"{out_conn} = {in_conn}")
    return nodes.Tasklet(
        node.name,
        inputs=inputs,
        outputs={out_connector(c): None for c in range(node.chains)},
        code="\n".join(lines),
        language=dace.Language.Python,
    )


def device_one_element_scan(node: "Scan", state: dace.SDFGState, sdfg: dace.SDFG) -> dace.SDFG:
    """The one-element tasklet in a one-thread kernel: the operands live in device memory, which a host
    tasklet may not touch. A host-resident seed is copied to the device first."""
    nsdfg = dace.SDFG(f"{node.label}_one")
    seeds = nsdfg.add_state(f"{node.label}_seeds")
    kernel = nsdfg.add_state_after(seeds, f"{node.label}_kernel")
    tasklet = degenerate_affine_tasklet(node) if node.op is ScanOp.AFFINE else degenerate_scan_tasklet(node, state)
    kernel.add_node(tasklet)
    edges = state.in_edges(node) + state.out_edges(node)
    (one,) = free_parameters(["scan_one"], [sdfg.arrays[required(e.data.data)] for e in edges])
    entry, exit_node = kernel.add_map(f"{node.label}_one", {one: "0:1"}, schedule=dtypes.ScheduleType.GPU_Device)
    for edge in edges:
        conn = edge.dst_conn if edge.dst is node else edge.src_conn
        desc = operand_array(nsdfg, conn, edge, sdfg)
        name = conn
        if edge.dst is node and desc.storage not in GPU_RESIDENT_STORAGES:
            name = nsdfg.add_array(
                f"{conn}_device", desc.shape, desc.dtype, storage=dtypes.StorageType.GPU_Global, transient=True
            )[0]
            seeds.add_nedge(seeds.add_read(conn), seeds.add_write(name), Memlet.from_array(conn, desc))
        whole = Memlet.from_array(name, nsdfg.arrays[name])
        if edge.dst is node:
            kernel.add_memlet_path(kernel.add_read(name), entry, tasklet, dst_conn=conn, memlet=whole)
        else:
            kernel.add_memlet_path(tasklet, exit_node, kernel.add_write(name), src_conn=conn, memlet=whole)
    return nsdfg


def _identity_expr(node: "Scan", acc_desc) -> str:
    """C++ expression for the exclusive-scan identity element, at the ACCUMULATOR's type.

    ``acc_desc`` is the OUTPUT descriptor: the identity is the accumulator's entry value, and on a
    widening scan the accumulator is wider than the input.

    The user-supplied ``identity`` property wins. Otherwise the per-op default
    from :data:`_OP_TO_IDENTITY_CPP` is used; if the op has no universal
    identity (``min``/``max``) the user *must* set ``identity``.
    """
    literal = node.identity
    if literal is None:
        literal = _OP_TO_IDENTITY_CPP[node.op]
        if literal is None:
            raise ValueError(
                f"Scan op {node.op.value!r} has no universal identity in C++ literal form; "
                f"set ``identity`` explicitly when using ``exclusive=True``."
            )
    # ALWAYS cast, including a user-supplied identity. Beyond avoiding signed/unsigned warnings, the
    # cast is what pins the accumulator's width: ``gpucub::DeviceScan::ExclusiveScan`` deduces ``AccumT``
    # from the init value, so a bare ``0`` would make an int8 -> int64 scan accumulate in ``int``.
    return f"static_cast<{acc_desc.dtype.ctype}>({literal})"


def _combine_expr(op: ScanOp, ctype: str, a: str, b: str) -> str:
    """C++ expression for ``a OP b`` at element type ``ctype``."""
    if op is ScanOp.SUM:
        return f"{a} + {b}"
    if op is ScanOp.PRODUCT:
        return f"{a} * {b}"
    return f"std::{'min' if op is ScanOp.MIN else 'max'}<{ctype}>({a}, {b})"


def _chain_seed_expr(
    node: "Scan", state: dace.SDFGState, sdfg: dace.SDFG, chain: int, ctype: str, unseeded: str | None = None
) -> str:
    """C++ expression the chain's accumulator starts at.

    A wired ``_scan_init`` wins (inclusive-with-init: ``out[k] = init OP in[0] OP
    ... OP in[k]``). Otherwise an exclusive scan takes the op identity and an
    inclusive one takes ``+``/``*``'s identity, or -- for ``min``/``max``, which
    have none in C++ literal form -- the chain's own first element, exactly as the
    single-chain routines in ``dace/scan.hpp`` do -- or ``unseeded`` when given.
    """
    _, _, _, _, init_edge = _validate_chain(node, state, sdfg, chain)
    if init_edge is not None:
        return init_connector(chain)
    if node.identity is not None or node.op in (ScanOp.SUM, ScanOp.PRODUCT):
        return f"static_cast<{ctype}>({sym2cpp(node.identity) if node.identity is not None else _OP_TO_IDENTITY_CPP[node.op]})"
    if node.exclusive:
        raise ValueError(f"Scan op {node.op.value!r} has no universal identity; set ``identity`` explicitly.")
    return unseeded if unseeded is not None else f"{in_connector(chain)}[0]"


#: Compound assignment per op, for the ``declare reduction`` combiner below.
_OP_TO_COMPOUND = {ScanOp.SUM: "+=", ScanOp.PRODUCT: "*="}


def _multi_chain_udr(op: ScanOp, dtype, ctype: str) -> str:
    """``declare reduction`` for an element type OpenMP has no built-in one for, else ``''``.

    An OpenMP UDR is found by ORDINARY UNQUALIFIED LOOKUP from the point of use, and this
    expansion splices its pragmas into the generated program -- so ``dace/scan.hpp``'s copies,
    which sit inside ``dace::scan::detail``, are unreachable from here and every complex-typed
    chain past the first failed to compile ("user defined reduction not found"). OpenMP allows
    the directive at block scope, so the tasklet declares its own next to the accumulators.

    ``min`` / ``max`` need none: complex has no ordering, and the fold identity
    (``detail::min_identity`` / ``max_identity``) already refuses it with a ``static_assert``.
    """
    if dtype not in (dace.complex64, dace.complex128):
        return ""
    compound = _OP_TO_COMPOUND.get(op)
    if compound is None:
        return ""
    ident = _OP_TO_IDENTITY_CPP[op]
    return (
        f"#pragma omp declare reduction({_OP_TO_OMP_REDUCTION[op]} : {ctype} : omp_out {compound} omp_in) "
        f"initializer(omp_priv = {ctype}({ident}))"
    )


def _multi_chain_parallel_code(
    node: "Scan", ctype: str, n_expr: str, accs, acc_list: str, seeds, first: str, second: str, scan_kind: str, udr: str
) -> str:
    """Blocked three-phase body for ``chains > 1``, K chains wide.

    Same algorithm as ``dace::scan::detail::blocked_scan``; it cannot BE that
    routine, because the ``inscan`` clause needs the K accumulator names spelled
    out and an array section is rejected there. So the scan pass is a lambda and
    the driver around it mirrors the header: one region, tiles sized to keep the
    reduce pass and the scan pass on the same L2-resident block, one padded block
    total per thread carrying all K chains. The lambda is what keeps the emitted
    code to a single ``omp scan`` directive despite the two call sites.

    ``udr`` is the block-scope reduction declaration the element type needs, or ``''``
    -- see :func:`_multi_chain_udr`. It heads the block so both the ``inscan`` pass and
    the fold pass below it are inside its scope.
    """
    k = node.chains
    d = "::dace::scan::detail"
    op = _OP_TO_OMP_REDUCTION[node.op]
    ident = _OP_TO_FOLD_IDENTITY[node.op].format(ct=ctype)
    sums = [f"__s{c}" for c in range(k)]
    alls = [f"__all{c}" for c in range(k)]
    carries = [f"__carry{c}" for c in range(k)]
    offs = [f"__off{c}" for c in range(k)]
    call_offs = ", ".join(offs)
    call_carries = ", ".join(carries)
    call_seeds = ", ".join(seeds)
    return "\n".join(
        [
            "{",
        ]
        + ([udr] if udr else [])
        + [
            f"const long __scan_n = static_cast<long>({n_expr});",
            "if (__scan_n > 0) {",
            "auto __scan_block = [&](long __lo, long __hi, " + ", ".join(f"{ctype} {a}" for a in accs) + ") {",
            f"    #pragma omp simd reduction(inscan, {op}:{acc_list})",
            "    for (long __i = __lo; __i < __hi; ++__i) {",
            first,
            f"        #pragma omp scan {scan_kind}({acc_list})",
            second,
            "    }",
            "};",
            f"const int __want = {d}::team_size();",
            # No size test: the multi-chain shape follows the single-chain one, where whether a
            # scan earns a team is decided ONCE at compile time against the host's calibrated
            # break-even, not re-tested on every call. ``__want > 1`` is not a threshold.
            "if (__want > 1) {",
            f"    {d}::TeamSlot<{ctype}, {k}> __tot[{d}::MAX_TEAM];",
            "    #pragma omp parallel num_threads(__want)",
            "    {",
            f"        const long __team = {d}::team_count();",
            f"        const long __me = {d}::team_rank();",
            f"        const long __per = {d}::block_span(__scan_n, __team, static_cast<long>({k} * sizeof({ctype})));",
            "        const long __tile = __per * __team;",
        ]
        + [f"        {ctype} {carries[c]} = {seeds[c]};" for c in range(k)]
        + [
            "        for (long __base = 0; __base < __scan_n; __base += __tile) {",
            "            const long __end = (__base + __tile < __scan_n) ? __base + __tile : __scan_n;",
            "            const long __lo = (__base + __me * __per < __end) ? __base + __me * __per : __end;",
            "            const long __hi = (__lo + __per < __end) ? __lo + __per : __end;",
            "            if (__team > 1) {",
        ]
        + [f"                {ctype} {sums[c]} = {ident};" for c in range(k)]
        + [
            f"                #pragma omp simd reduction({op}:{', '.join(sums)})",
            "                for (long __i = __lo; __i < __hi; ++__i) {",
        ]
        + [
            f"                    {sums[c]} = {_combine_expr(node.op, ctype, sums[c], f'{in_connector(c)}[__i]')};"
            for c in range(k)
        ]
        + ["                }"]
        + [f"                __tot[__me].v[{c}] = {sums[c]};" for c in range(k)]
        + [
            "                #pragma omp barrier",
        ]
        + [f"                {ctype} {offs[c]} = {carries[c]}, {alls[c]} = {carries[c]};" for c in range(k)]
        + [
            "                for (long __q = 0; __q < __team; ++__q) {",
            "                    if (__q == __me) {",
        ]
        + [f"                        {offs[c]} = {alls[c]};" for c in range(k)]
        + ["                    }"]
        + [
            f"                    {alls[c]} = {_combine_expr(node.op, ctype, alls[c], f'__tot[__q].v[{c}]')};"
            for c in range(k)
        ]
        + ["                }"]
        + [
            f"                __scan_block(__lo, __hi, {call_offs});",
        ]
        + [f"                {carries[c]} = {alls[c]};" for c in range(k)]
        + [
            "                #pragma omp barrier",
            "            } else {",
            f"                __scan_block(__lo, __hi, {call_carries});",
            "            }",
            "        }",
            "    }",
            "} else {",
            f"    __scan_block(0, __scan_n, {call_seeds});",
            "}",
            "}",
            "}",
        ]
    )


def _multi_chain_tasklet(node: "Scan", state: dace.SDFGState, sdfg: dace.SDFG, parallel: bool) -> nodes.Tasklet:
    """``node.chains`` INDEPENDENT scans over the same index range, lowered as ONE loop.

    OpenMP 5.0 allows at most one ``scan`` directive per loop, but places no limit
    on how many list items its ``inclusive``/``exclusive`` clause -- and the
    enclosing ``reduction(inscan, op: ...)`` clause -- may carry, so K independent
    chains fit in a single ``omp parallel for simd`` loop: one fork/join, one pass
    over the index space, K accumulators live in registers. (List items must be
    scalars: an array section is explicitly rejected in an ``inscan`` reduction, so
    the accumulator names are spelled out here at expansion time rather than living
    behind a K-templated routine in ``dace/scan.hpp``.)

    ``parallel=False`` emits the same loop without the pragmas -- the shape used
    when the scan is already inside a parallel scope.

    FP: reassociation happens only WITHIN each chain's own combining op, and only
    on the parallel shape, where the ``inscan`` lowering folds chunk-wise (see the
    header's note); the chains never mix.
    """
    dtype = required(_validate_inputs_and_outputs(node, state, sdfg))[0].dtype
    ctype = dtype.ctype
    if not symbolic.equal_valued(1, node.stride):
        raise NotImplementedError(
            "Scan: ``chains > 1`` with ``stride > 1`` is not supported; emit one Scan libnode per strided chain."
        )
    k = node.chains
    n_expr = _resolve_length(node, state, sdfg)
    accs = [f"__acc{c}" for c in range(k)]
    acc_list = ", ".join(accs)
    seeds = [_chain_seed_expr(node, state, sdfg, c, ctype) for c in range(k)]

    updates = "\n".join(
        f"        {accs[c]} = {_combine_expr(node.op, ctype, accs[c], f'{in_connector(c)}[__i]')};" for c in range(k)
    )
    stores = "\n".join(f"        {out_connector(c)}[__i] = {accs[c]};" for c in range(k))
    if node.exclusive:
        first, second = stores, updates
        scan_kind = "exclusive"
    else:
        first, second = updates, stores
        scan_kind = "inclusive"
    if parallel and cpf_lowering.standalone():
        # A standalone unit has no ``dace/scan.hpp`` team helpers and C has no lambda, so each chain is its own
        # blocked scan through the single-chain entry point CPF defines: K fork/joins instead of one.
        # The identity call seeds an unseeded chain: C cannot type a seed read from the chain's first element.
        entry = f"::dace::scan::{'exclusive' if node.exclusive else 'inclusive'}_{_OP_TO_OMP_SUFFIX[node.op]}"
        identity = _OP_TO_SEED_CPP[node.op].format(ct=ctype)
        code = "\n".join(
            f"{entry}({in_connector(c)}, {in_connector(c)} + ({n_expr}), {out_connector(c)}, "
            f"{_chain_seed_expr(node, state, sdfg, c, ctype, unseeded=identity)});"
            for c in range(k)
        )
    elif not parallel:
        # Sequential shape: the plain loop, no pragmas, no blocking. ``min``/``max``
        # seed from the chain's first element, so an empty range must not run at all.
        decls = "\n".join(f"    {ctype} {accs[c]} = {seeds[c]};" for c in range(k))
        code = (
            f"{{\n"
            f"    const long __scan_n = static_cast<long>({n_expr});\n"
            f"    if (__scan_n > 0) {{\n"
            f"{decls}\n"
            f"    for (long __i = 0; __i < __scan_n; ++__i) {{\n"
            f"{first}\n"
            f"{second}\n"
            f"    }}\n"
            f"    }}\n"
            f"}}"
        )
    else:
        code = _multi_chain_parallel_code(
            node,
            ctype,
            n_expr,
            accs,
            acc_list,
            seeds,
            first,
            second,
            scan_kind,
            _multi_chain_udr(node.op, dtype, ctype),
        )
    inputs = {in_connector(c): None for c in range(node.chains)}
    inputs.update({init_connector(c): None for c in range(node.chains) if init_connector(c) in node.in_connectors})
    return nodes.Tasklet(
        node.name,
        inputs=inputs,
        outputs={out_connector(c): None for c in range(node.chains)},
        code=code,
        language=dace.Language.CPP,
    )


#: Map op enum to the identity the header's single-block scan is seeded with when the caller
#: supplies none. ``min``/``max`` have no C++ literal identity, so the header's own neutral
#: elements are named instead of a number.
_OP_TO_SEED_CPP = {
    ScanOp.SUM: "{ct}(0)",
    ScanOp.PRODUCT: "{ct}(1)",
    ScanOp.MIN: "::dace::scan::detail::min_identity<{ct}>()",
    ScanOp.MAX: "::dace::scan::detail::max_identity<{ct}>()",
}


def affine_scan_body(node: "Scan", ctype: str, n_expr: str, parallel: bool) -> str:
    """Body for ``out[k] = c[k] * out[k-1] + d[k]``, entered at ``_scan_init`` (or 0).

    ``parallel`` picks the blocked runtime entry point over the naked loop. The two agree
    exactly within a block -- the blocked form's seeded pass IS this loop -- so they differ
    only in the association at block boundaries, same contract as every other op here.

    :param node: the Scan node, read for ``_scan_init``.
    :param ctype: the accumulator's C type, which is the output element type.
    :param n_expr: C++ expression for the element count.
    :param parallel: emit the blocked runtime call rather than the sequential loop.
    """
    stride_expr = sym2cpp(node.stride)
    if not symbolic.equal_valued(1, node.stride):
        return strided_affine_scan_body(node, ctype, n_expr, stride_expr, parallel)
    seed = INIT_CONNECTOR_NAME if _has_init(node) else f"static_cast<{ctype}>(0)"
    if parallel:
        return (
            f"::dace::scan::inclusive_affine({COEF_CONNECTOR_NAME}, {INPUT_CONNECTOR_NAME}, "
            f"{OUTPUT_CONNECTOR_NAME}, static_cast<long>({n_expr}), {seed});"
        )
    return (
        f"{{ const long _n = static_cast<long>({n_expr});\n"
        f"  {ctype} _acc = {seed};\n"
        f"  for (long _k = 0; _k < _n; ++_k) {{\n"
        f"      _acc = {COEF_CONNECTOR_NAME}[_k] * _acc + {INPUT_CONNECTOR_NAME}[_k];\n"
        f"      {OUTPUT_CONNECTOR_NAME}[_k] = _acc;\n"
        f"  }}\n"
        f"}}"
    )


def strided_affine_scan_body(node: "Scan", ctype: str, n_expr: str, stride_expr: str, parallel: bool) -> str:
    """Body for ``out[k] = c[k] * out[k - S] + d[k]``, the recurrence at carry distance ``S``.

    That is ``S`` INDEPENDENT unit-stride affine scans, one per residue class of the index mod
    ``S``, and the runtime's ``inclusive_affine_strided`` is exactly that -- the same monoid, the
    same blocked scan, reached through a strided view of the same buffers. So nothing here decides
    an algorithm; it decides which entry point and hands over the per-class seeds.

    ``_scan_init`` carries ``S`` values rather than one: the class entered at index ``r`` starts
    from the carrier's pre-loop element ``r``, and only the caller can read those. Without it every
    class starts at zero, which is the identity for this monoid the same way it is for the
    contiguous form.

    :param node: the Scan node, read for ``_scan_init``.
    :param ctype: the accumulator's C type.
    :param n_expr: C++ expression for the element count.
    :param stride_expr: C++ expression for the carry distance.
    :param parallel: take the runtime entry point rather than the naked class loop.
    """
    if _has_init(node):
        seeds = INIT_CONNECTOR_NAME
        seed_of = f"{INIT_CONNECTOR_NAME}[_r]"
    else:
        # No seed wired: every class enters at the monoid's identity, as the contiguous form does.
        seeds = f"::dace::scan::detail::zero_seeds<{ctype}>()"
        seed_of = f"static_cast<{ctype}>(0)"
    if parallel:
        return (
            f"::dace::scan::inclusive_affine_strided({COEF_CONNECTOR_NAME}, {INPUT_CONNECTOR_NAME}, "
            f"{OUTPUT_CONNECTOR_NAME}, static_cast<long>({n_expr}), "
            f"static_cast<long>({stride_expr}), {seeds});"
        )
    return (
        f"{{ const long _n = static_cast<long>({n_expr});\n"
        f"  const long _s = static_cast<long>({stride_expr});\n"
        f"  for (long _r = 0; _r < _s && _r < _n; ++_r) {{\n"
        f"      {ctype} _acc = {seed_of};\n"
        f"      for (long _k = _r; _k < _n; _k += _s) {{\n"
        f"          _acc = {COEF_CONNECTOR_NAME}[_k] * _acc + {INPUT_CONNECTOR_NAME}[_k];\n"
        f"          {OUTPUT_CONNECTOR_NAME}[_k] = _acc;\n"
        f"      }}\n"
        f"  }}\n"
        f"}}"
    )


def degenerate_affine_tasklet(node: "Scan") -> nodes.Tasklet:
    """The one-element affine scan: ``out[0] = c[0]*seed + d[0]``, as a PYTHON tasklet.

    A statically length-1 subset arrives at the codegen scalar-typed, not as a pointer, so the
    C++ loop shape would index a scalar. The four scalar ops hit the same wall and answer it the
    same way (:func:`degenerate_scan_tasklet`); affine needs its own because the
    answer is an expression over two inputs rather than a copy.
    """
    seed = INIT_CONNECTOR_NAME if _has_init(node) else "0"
    inputs = {INPUT_CONNECTOR_NAME: None, COEF_CONNECTOR_NAME: None}
    if _has_init(node):
        inputs[INIT_CONNECTOR_NAME] = None
    return nodes.Tasklet(
        node.name,
        inputs=inputs,
        outputs={OUTPUT_CONNECTOR_NAME: None},
        code=f"{OUTPUT_CONNECTOR_NAME} = {COEF_CONNECTOR_NAME} * {seed} + {INPUT_CONNECTOR_NAME}",
        language=dace.Language.Python,
    )


def affine_tasklet(
    node: "Scan", state: dace.SDFGState, sdfg: dace.SDFG, out_desc, n_expr: str, parallel: bool
) -> nodes.Tasklet:
    """Assemble the affine-scan tasklet with its coefficient (and optional init) connectors."""
    inputs = {INPUT_CONNECTOR_NAME: None, COEF_CONNECTOR_NAME: None}
    if _has_init(node):
        inputs[INIT_CONNECTOR_NAME] = None
    return nodes.Tasklet(
        node.name,
        inputs=inputs,
        outputs={OUTPUT_CONNECTOR_NAME: None},
        code=affine_scan_body(node, out_desc.dtype.ctype, n_expr, parallel),
        language=dace.Language.CPP,
    )


def refuse_unsupported_affine_flags(node: "Scan") -> None:
    """Refuse the affine shapes whose lowering does not exist, before anything is emitted."""
    if node.op is not ScanOp.AFFINE:
        return
    if node.exclusive:
        refuse_affine_shape(node, "``exclusive=True``")
    if node.chains > 1:
        refuse_affine_shape(node, "``chains > 1``")


def single_block_scan_call(op: ScanOp, exclusive: bool, n_expr: str, seed: str) -> str:
    """A unit-stride scan as ONE call into the runtime header's single-block routine.

    That routine is a ``#pragma omp simd reduction(inscan, op:acc)`` loop and nothing else: no
    parallel region, no allocation, no barrier -- which is what a scan that already sits inside an
    OpenMP region or a loop should be. It is also the SAME function the blocked parallel shape runs
    per block, so there is one implementation of the vector scan rather than one per call site.
    (The four op variants exist because an OpenMP reduction identifier cannot be a template
    parameter; ``complex`` works through them because the header declares its ``+``/``*`` UDRs in
    the same namespace, where unqualified lookup finds them.)

    Measured against the scalar dependent loop, fp64, one thread, GCC 15.2: 2.5x at n=1024, 2.5x at
    n=65536, 1.3x at n=8.4M. Clang 21 declines to vectorize the pragma and stays at 1.0x -- correct
    either way. FP association becomes the vector network's, not left-to-right, so a float result
    moves by ~3e-10 relative; ``min``/``max`` and every integer type stay exact.

    :param op: the scan's binary operator.
    :param exclusive: call the exclusive variant.
    :param n_expr: C++ expression for the element count.
    :param seed: C++ expression the accumulator starts at; it takes part in the prefix.
    :returns: the tasklet body.
    """
    kind = "excl" if exclusive else "incl"
    fn = f"::dace::scan::detail::scan_{kind}_{_OP_TO_OMP_SUFFIX[op]}"
    return f"{fn}({INPUT_CONNECTOR_NAME}, {OUTPUT_CONNECTOR_NAME}, 0L, static_cast<long>({n_expr}), {seed});"


def strided_sequential_body(node: "Scan", ctype: str, n_expr: str) -> str:
    """The strided scan ``out[j] = out[j - K] OP in[j]`` as one pass over the positions.

    Class ``k < K`` opens at its first element (through its ``_scan_init`` entry when wired). A symbolic ``K`` is
    tested once: ``K == 1`` is the unit-stride ``inscan`` pass, a larger ``K`` takes its arm of
    :func:`~dace.cpf_lowering.strided_rescan`; a constant ``K`` takes its arm alone.
    """
    first = f"{INPUT_CONNECTOR_NAME}[_j]"
    if _has_init(node):
        first = _combine_expr(node.op, ctype, f"{INIT_CONNECTOR_NAME}[_j]", first)
    name = sym2cpp(node.stride)
    distance = None if symbolic.issymbolic(node.stride) else int(node.stride)
    rescan = cpf_lowering.strided_rescan(
        OUTPUT_CONNECTOR_NAME,
        INPUT_CONNECTOR_NAME,
        "_s",
        name,
        ("_s", "_n"),
        lambda a, b: _combine_expr(node.op, ctype, a, b),
        ctype,
        "sequential",
        distance,
    )
    lines = [
        f"{{ long _s = (long)({name}); long _n = (long)({n_expr});",
        "  if (_s <= 0) std::abort();",
        f"  for (long _j = 0; _j < _s && _j < _n; ++_j) {OUTPUT_CONNECTOR_NAME}[_j] = {first};",
    ]
    if distance is not None:
        return "\n".join([*lines, *("  " + line for line in rescan), "}"])
    unit = f"::dace::scan::detail::scan_incl_{_OP_TO_OMP_SUFFIX[node.op]}"
    return "\n".join(
        [
            *lines,
            "  if (_s == 1) {",
            f"  // sequential -- scan, the runtime check found {name} == 1: one chain, the unit-stride prefix scan",
            f"  if (_n > 1) {unit}({INPUT_CONNECTOR_NAME}, {OUTPUT_CONNECTOR_NAME}, 1L, _n, {OUTPUT_CONNECTOR_NAME}[0]);",
            "  } else {",
            *("  " + line for line in rescan),
            "  }",
            "}",
        ]
    )


#: The trade a Scan records: canonicalization takes the parallel form. Facts of the two lowerings only.
PARALLEL_SCAN_HINT = (
    "parallel -- scan: each output combines all earlier inputs. Two passes over contiguous chunks on every "
    "thread: fold each chunk, then write the outputs; one thread makes one pass.\n"
    "alt: one sequential pass over the input and the output, faster on few threads. Both are correct."
)

#: The same trade after a sequential expansion: the emitted scan is one loop.
SEQUENTIAL_SCAN_HINT = (
    "sequential -- scan: each output combines all earlier inputs, one pass on one thread.\n"
    "alt: the two-pass parallel scan over contiguous chunks. Both are correct."
)


@library.expansion
class ExpandSequential(ExpandTransformation):
    """Portable fallback: a hand-written single-loop scan."""

    environments = [CPUEnv]

    @staticmethod
    def expansion(node: "Scan", state: dace.SDFGState, sdfg: dace.SDFG) -> nodes.Tasklet:
        refuse_segments(node, "sequential")
        refuse_unsupported_affine_flags(node)
        in_desc, out_desc, in_edge, _out_edge = _validate_inputs_and_outputs(node, state, sdfg)
        # The hint is read after expansion (``dace.codegen.cpf``); a comment claiming the parallel
        # form over this loop would be false.
        if node.specialization_hint == PARALLEL_SCAN_HINT:
            node.specialization_hint = SEQUENTIAL_SCAN_HINT
        if node.op is ScanOp.LINEAR2:
            refuse_widening(node, in_desc, out_desc, "op=LINEAR2")
            return linear2_tasklet(node, state, sdfg, out_desc, parallel=False)
        if node.op is ScanOp.MOEBIUS:
            refuse_widening(node, in_desc, out_desc, "op=MOEBIUS")
            return moebius_tasklet(node, state, sdfg, out_desc, parallel=False)
        if node.op is ScanOp.AFFINE:
            refuse_widening(node, in_desc, out_desc, "op=AFFINE")
            if _is_length_one(node, state):
                return degenerate_affine_tasklet(node)
            return affine_tasklet(node, state, sdfg, out_desc, _resolve_length(node, state, sdfg), parallel=False)
        if node.chains > 1:
            refuse_widening(node, in_desc, out_desc, "chains > 1")
        if _is_length_one(node, state):
            return degenerate_scan_tasklet(node, state)
        if node.chains > 1:
            return _multi_chain_tasklet(node, state, sdfg, parallel=False)
        n_expr = _resolve_length(node, state, sdfg)
        # The ACCUMULATOR's type, which is the output's: a widening scan reads a narrower input.
        ctype = out_desc.dtype.ctype
        is_stride_one = symbolic.equal_valued(1, node.stride)

        if not is_stride_one:
            refuse_widening(node, in_desc, out_desc, "stride > 1")
            if node.exclusive:
                raise NotImplementedError("Scan(pure): exclusive with stride > 1 is not supported.")
            body = strided_sequential_body(node, ctype, n_expr)
        elif node.exclusive:
            body = single_block_scan_call(node.op, True, n_expr, _identity_expr(node, out_desc))
        elif _has_init(node):
            # Inclusive with an explicit init: ``out[k] = init OP in[0] OP ... OP in[k]``. The seed
            # is the accumulator's entry value, which the inscan prefix carries.
            body = single_block_scan_call(node.op, False, n_expr, INIT_CONNECTOR_NAME)
        else:
            body = single_block_scan_call(node.op, False, n_expr, _OP_TO_SEED_CPP[node.op].format(ct=ctype))
        inputs = {INPUT_CONNECTOR_NAME: None}
        if _has_init(node):
            inputs[INIT_CONNECTOR_NAME] = None
        return nodes.Tasklet(
            node.name,
            inputs=inputs,
            outputs={OUTPUT_CONNECTOR_NAME: None},
            code=body,
            language=dace.Language.CPP,
        )


#: ``acc OP x`` in a Python tasklet, per op. ``min`` / ``max`` spell ``std::min`` / ``std::max``'s own
#: comparison, which also keeps a widening accumulator's type out of template deduction.
COMBINE_PY = {
    ScanOp.SUM: "{a} + {x}",
    ScanOp.PRODUCT: "{a} * {x}",
    ScanOp.MIN: "{x} if {x} < {a} else {a}",
    ScanOp.MAX: "{x} if {a} < {x} else {a}",
    ScanOp.AFFINE: "{c} * {a} + {x}",
}
#: Loop variables of the ``pure`` scan: the position, and the residue class of a strided scan.
SCAN_INDEX = "scan_k"
CLASS_INDEX = "scan_r"
#: The ``pure`` scan's tasklet connectors: the element, the accumulator, its update, the output and the
#: affine coefficient. Reserved spellings, because an expansion is inlined into the SDFG around it and a
#: connector may not share a name with that SDFG's data -- bare ``a`` refused a program with an array ``a``.
X, ACC, NEXT, Y, COEF = "__scan_x", "__scan_acc", "__scan_next", "__scan_y", "__scan_coef"
#: The second accumulator, its update and the second coefficient of ``op=LINEAR2``.
ACC2, NEXT2, COEF2 = "__scan_acc2", "__scan_next2", "__scan_coef2"
#: The denominator constant of ``op=MOEBIUS``.
DEN = "__scan_den"


def accumulator(nsdfg: dace.SDFG, chain: int) -> str:
    """The chain's accumulator, a transient scalar of the OUTPUT type, which a widening scan reads into.

    A ``Register`` by what it is: one thread's running value. Left ``Default``, the expansion's inference
    sees only the node's own ``Sequential`` schedule, not the kernel around it, and made it ``CPU_Heap`` --
    allocated outside the kernel and undeclared in it (cp2k_grid_integrate's per-thread ``cumprod``)."""
    name = f"acc_{chain}"
    nsdfg.add_scalar(
        name, nsdfg.arrays[out_connector(chain)].dtype, transient=True, storage=dtypes.StorageType.Register
    )
    return name


def seed_state(nsdfg: dace.SDFG, chain: int, acc: str, seed: str, at: str) -> dace.SDFGState:
    """``acc = seed``, where ``seed`` is a literal, ``'init'`` (the chain's ``_scan_init[at]``) or ``'first'``
    (the chain's input at ``at``)."""
    reads = {}
    if seed == "init":
        reads[X] = Memlet(f"{init_connector(chain)}[{at}]")
    elif seed == "first":
        reads[X] = Memlet(element(nsdfg, in_connector(chain), at))
    code = f"{ACC} = {X}" if reads else f"{ACC} = {seed}"
    return tasklet_state(nsdfg, f"seed_{chain}", code, reads, {ACC: Memlet(f"{acc}[0]")})


def position_loop(nsdfg: dace.SDFG, node: "Scan", chain: int, acc: str, bounds: tuple[str, str, str]) -> LoopRegion:
    """One pass of the recurrence over positions ``range(*bounds)``, writing every prefix to the output."""
    (k,) = free_parameters([SCAN_INDEX], [*nsdfg.arrays.values(), node])
    combined = COMBINE_PY[node.op].format(a=ACC, x=X, c=COEF)
    code = f"{Y} = {ACC}\n{NEXT} = {combined}" if node.exclusive else f"{NEXT} = {combined}\n{Y} = {NEXT}"
    reads = {X: Memlet(element(nsdfg, in_connector(chain), k)), ACC: Memlet(f"{acc}[0]")}
    if node.op is ScanOp.AFFINE:
        reads[COEF] = Memlet(element(nsdfg, coef_connector(chain), k))
    writes = {NEXT: Memlet(f"{acc}[0]"), Y: Memlet(element(nsdfg, out_connector(chain), k))}
    loop = counted_loop(f"scan_{chain}", k, *bounds)
    chain_blocks(loop, [tasklet_state(nsdfg, f"step_{chain}", code, reads, writes)])
    return loop


def chain_seed(node: "Scan", chain: int) -> str:
    """How a unit-stride chain seeds its accumulator, per :func:`seed_state`: the wired init, the identity, or
    -- inclusive ``min`` / ``max`` with neither -- the first element, which the combine then leaves alone."""
    # a single exclusive chain seeds from its identity, not its init, exactly as the sequential loop does
    if _has_init(node, chain) and not (node.chains == 1 and node.exclusive):
        return "init"
    if node.op is ScanOp.AFFINE:
        return "0"
    if node.identity is not None:
        return str(node.identity)
    literal = _OP_TO_IDENTITY_CPP[node.op]
    if literal is not None:
        return literal
    if node.exclusive:
        raise ValueError(f"Scan op {node.op.value!r} has no universal identity; set ``identity`` explicitly.")
    return "first"


def residue_classes(nsdfg: dace.SDFG, node: "Scan", acc: str, n: str) -> LoopRegion:
    """The strided scan: one independent chain per residue class of the position modulo the stride. Each class
    enters at its ``_scan_init`` entry when one is wired; otherwise a scalar op seeds it from its first element
    and the affine one from zero."""
    (r,) = free_parameters([CLASS_INDEX], [*nsdfg.arrays.values(), node])
    stride = symbolic.symstr(node.stride)
    classes = LoopRegion(
        "classes",
        f"{r} < {stride} and {r} < {n}",
        r,
        f"{r} = 0",
        f"{r} = {r} + 1",
    )
    if node.op is ScanOp.AFFINE or _has_init(node):
        seed = seed_state(nsdfg, 0, acc, "init" if _has_init(node) else "0", r)
        chain_blocks(classes, [seed, position_loop(nsdfg, node, 0, acc, (r, n, stride))])
        return classes
    seed = seed_state(nsdfg, 0, acc, "first", r)
    first = tasklet_state(
        nsdfg,
        "first",
        f"{Y} = {ACC}",
        {ACC: Memlet(f"{acc}[0]")},
        {Y: Memlet(element(nsdfg, OUTPUT_CONNECTOR_NAME, r))},
    )
    rest = position_loop(nsdfg, node, 0, acc, (f"{r} + {stride}", n, stride))
    chain_blocks(classes, [seed, first, rest])
    return classes


def pure_scan_sdfg(node: "Scan", state: dace.SDFGState, sdfg: dace.SDFG) -> dace.SDFG:
    """The scan as SDFG components; every refusal and the abort on a non-positive stride match
    :class:`ExpandSequential`."""
    nsdfg = dace.SDFG(f"{node.label}_pure")
    for edge in [*state.in_edges(node), *state.out_edges(node)]:
        operand_array(nsdfg, edge.dst_conn if edge.dst is node else edge.src_conn, edge, sdfg)
    n = symbolic.symstr(
        required(next(e for e in state.in_edges(node) if e.dst_conn == INPUT_CONNECTOR_NAME).data.subset).num_elements()
    )
    if not symbolic.equal_valued(1, node.stride):
        blocks = []
        if node.op is not ScanOp.AFFINE:
            check = dace.SDFGState("check_stride", sdfg=nsdfg)
            add_abort_guard(check, "check_stride", f"{symbolic.symstr(node.stride)} <= 0")
            blocks.append(check)
        chain_blocks(nsdfg, [*blocks, residue_classes(nsdfg, node, accumulator(nsdfg, 0), n)])
        return nsdfg
    blocks = []
    for chain in range(node.chains):
        acc = accumulator(nsdfg, chain)
        seed = chain_seed(node, chain)
        blocks += [seed_state(nsdfg, chain, acc, seed, "0"), position_loop(nsdfg, node, chain, acc, ("0", n, "1"))]
    chain_blocks(nsdfg, blocks)
    return nsdfg


@library.expansion
class ExpandPure(ExpandTransformation):
    """The single-loop scan as SDFG components -- seed states, loop regions and Python tasklets -- for consumers
    that read the SDFG rather than compile it. Slower than :class:`ExpandSequential`, so nothing picks it for
    speed."""

    environments: list[type] = []

    @staticmethod
    def expansion(node: "Scan", state: dace.SDFGState, sdfg: dace.SDFG) -> nodes.Tasklet | dace.SDFG:
        refuse_segments(node, "pure")
        refuse_unsupported_affine_flags(node)
        in_desc, out_desc, _in_edge, _out_edge = _validate_inputs_and_outputs(node, state, sdfg)
        if node.specialization_hint == PARALLEL_SCAN_HINT:
            node.specialization_hint = SEQUENTIAL_SCAN_HINT
        strided = not symbolic.equal_valued(1, node.stride)
        # the same refusals, in the same order, as ExpandSequential
        if node.op is ScanOp.LINEAR2:
            refuse_widening(node, in_desc, out_desc, "op=LINEAR2")
            return linear2_pure_sdfg(node, state, sdfg)
        if node.op is ScanOp.MOEBIUS:
            refuse_widening(node, in_desc, out_desc, "op=MOEBIUS")
            return moebius_pure_sdfg(node, state, sdfg)
        if node.op is ScanOp.AFFINE:
            refuse_widening(node, in_desc, out_desc, "op=AFFINE")
            if _is_length_one(node, state):
                return degenerate_affine_tasklet(node)
            return pure_scan_sdfg(node, state, sdfg)
        if node.chains > 1:
            refuse_widening(node, in_desc, out_desc, "chains > 1")
            if strided:
                raise NotImplementedError(
                    "Scan: ``chains > 1`` with ``stride > 1`` is not supported; emit one "
                    "Scan libnode per strided chain."
                )
        if _is_length_one(node, state):
            return degenerate_scan_tasklet(node, state)
        if strided:
            refuse_widening(node, in_desc, out_desc, "stride > 1")
            if node.exclusive:
                raise NotImplementedError("Scan(pure): exclusive with stride > 1 is not supported.")
        return pure_scan_sdfg(node, state, sdfg)


def scattered_operand(node: "Scan", state: dace.SDFGState, sdfg: dace.SDFG) -> str | None:
    """Why the scan runtimes of the host and the device, which walk every operand through one pointer, element by
    element, cannot take the operands of ``node``, or ``None``."""
    for edge in [*state.in_edges(node), *state.out_edges(node)]:
        if not edge.data.is_empty() and not required(edge.data.subset).is_contiguous_subset(
            sdfg.arrays[required(edge.data.data)]
        ):
            return f"operand {edge.data} is not contiguous in memory"
    return None


def operand_step(edge, sdfg: dace.SDFG):
    """Elements of memory between consecutive elements of the operand on ``edge``: 1 for a contiguous one, ``None``
    where no single step walks it."""
    subset, desc = required(edge.data.subset), sdfg.arrays[required(edge.data.data)]
    if subset.is_contiguous_subset(desc):
        return 1
    axes = [axis for axis, length in enumerate(subset.size()) if not symbolic.equal_valued(1, length)]
    if len(axes) != 1:
        return None
    return subset.ranges[axes[0]][2] * desc.strides[axes[0]]


def walk_stepped_operands(tasklet: nodes.Tasklet, node: "Scan", state: dace.SDFGState, sdfg: dace.SDFG) -> None:
    """Point a C++ ``tasklet`` at an iterator that advances by its step, for each stepped operand."""
    # A Python tasklet is the one-element scan, which reads first elements only
    if tasklet.language != dace.Language.CPP:
        return
    views, code = [], tasklet.code.as_string
    for edge in [*state.in_edges(node), *state.out_edges(node)]:
        if edge.data.is_empty() or symbolic.equal_valued(1, operand_step(edge, sdfg)):
            continue
        conn = edge.dst_conn if edge.dst is node else edge.src_conn
        step = sym2cpp(operand_step(edge, sdfg))
        views.append(f"auto __step{conn} = ::dace::scan::detail::strided({conn}, 0L, static_cast<long>({step}));")
        code = re.sub(rf"\b{conn}\b", f"__step{conn}", code)
    if views:
        tasklet.code = CodeBlock("\n".join([*views, code]), dace.Language.CPP)


@library.expansion
class ExpandCPU(ExpandTransformation):
    """PARALLEL-schedule scan: the blocked ``dace::scan`` runtime header.

    Emits a single call into ``dace::scan::{inclusive,exclusive}_{sum,product,min,max}``
    or ``dace::scan::strided_inclusive_*``. The unit-stride entry points run a
    blocked three-phase scan -- per-thread block folds, a prefix over the block
    totals, then a seeded ``simd`` ``inscan`` pass writing ``out`` -- over one
    parallel region, tiled so the fold pass and the scan pass share an L2-resident
    block. Work O(2N), depth O(N/P + log P), DRAM traffic 1R + 1W.

    NOT ``#pragma omp parallel for simd reduction(inscan, ...)``: GCC lowers that
    composite to a per-thread ``malloc`` of the whole chunk plus a scratch
    round-trip, which measured 0.62x against a plain sequential scan at n=1e6 and
    0.03x at n=137. See the header for the full measurement.

    The blocking makes the floating-point association depend on the team size, so
    results MOVE WITH ``OMP_NUM_THREADS`` above the header's parallel threshold.
    Callers that need a reproducible scan want the SEQUENTIAL shape instead --
    :class:`ExpandSequential`, a plain loop with no pragma and no call into the header.
    """

    environments = [CPUEnv]

    @classmethod
    def unsupported(cls, node: "Scan", state: dace.SDFGState, sdfg: dace.SDFG) -> str | None:
        for edge in [*state.in_edges(node), *state.out_edges(node)]:
            if not edge.data.is_empty() and operand_step(edge, sdfg) is None:
                return f"operand {edge.data} has no single step from element to element"
        return None

    @staticmethod
    def expansion(node: "Scan", state: dace.SDFGState, sdfg: dace.SDFG):
        ExpandCPU.require_supported(node, state, sdfg)
        refuse_segments(node, "CPU")
        refuse_unsupported_affine_flags(node)
        # SCOPE decides the shape, not ``node.schedule``: that is storage-derived, so a Scan
        # nested in a parallel map (directly, or one level down through a NestedSDFG) arrives
        # carrying ``CPU_Multicore``. A re-entered node opens no region of its own.
        from dace.transformation.passes.canonicalize.libnode_parallelism import libnode_is_sequential

        stepped = scattered_operand(node, state, sdfg) is not None
        if libnode_is_sequential(node, state, sdfg):
            # Already inside an OpenMP region or a loop: one thread's loop. The naked-loop shape walks contiguous
            # operands only
            return (ExpandPure if stepped else ExpandSequential).delegate(node, state, sdfg)
        # A standalone unit has no iterator to walk a stepped operand with
        if stepped and cpf_lowering.standalone():
            return ExpandPure.delegate(node, state, sdfg)
        tasklet = ExpandCPU.parallel_tasklet(node, state, sdfg)
        walk_stepped_operands(tasklet, node, state, sdfg)
        return tasklet

    @staticmethod
    def parallel_tasklet(node: "Scan", state: dace.SDFGState, sdfg: dace.SDFG) -> nodes.Tasklet:
        """The call into the blocked runtime, as if every operand were contiguous."""
        in_desc, out_desc, _in_edge, _out_edge = _validate_inputs_and_outputs(node, state, sdfg)
        if node.op is ScanOp.LINEAR2:
            refuse_widening(node, in_desc, out_desc, "op=LINEAR2")
            return linear2_tasklet(node, state, sdfg, out_desc, parallel=True)
        if node.op is ScanOp.MOEBIUS:
            refuse_widening(node, in_desc, out_desc, "op=MOEBIUS")
            return moebius_tasklet(node, state, sdfg, out_desc, parallel=True)
        if node.op is ScanOp.AFFINE:
            refuse_widening(node, in_desc, out_desc, "op=AFFINE")
            if _is_length_one(node, state):
                return degenerate_affine_tasklet(node)
            return affine_tasklet(node, state, sdfg, out_desc, _resolve_length(node, state, sdfg), parallel=True)
        if node.chains > 1:
            refuse_widening(node, in_desc, out_desc, "chains > 1")
        if _is_length_one(node, state):
            return degenerate_scan_tasklet(node, state)
        if node.chains > 1:
            # K independent chains, ONE ``inscan`` loop == one fork/join. See
            # :func:`_multi_chain_tasklet` for the OpenMP-spec argument.
            return _multi_chain_tasklet(node, state, sdfg, parallel=True)
        n_expr = _resolve_length(node, state, sdfg)
        suffix = _OP_TO_OMP_SUFFIX[node.op]
        stride_expr = sym2cpp(node.stride)
        is_stride_one = symbolic.equal_valued(1, node.stride)

        if not is_stride_one:
            refuse_widening(node, in_desc, out_desc, "stride > 1")
            if node.exclusive:
                raise NotImplementedError("Scan: ``exclusive=True`` with ``stride > 1`` is not yet supported.")
            seeds = f", {INIT_CONNECTOR_NAME}" if _has_init(node) else ""
            call = (
                f"::dace::scan::strided_inclusive_{suffix}("
                f"{INPUT_CONNECTOR_NAME}, {OUTPUT_CONNECTOR_NAME}, ({n_expr}), ({stride_expr}){seeds});"
            )
        elif node.exclusive:
            seed = _identity_expr(node, out_desc)
            call = (
                f"::dace::scan::exclusive_{suffix}("
                f"{INPUT_CONNECTOR_NAME}, {INPUT_CONNECTOR_NAME} + ({n_expr}), "
                f"{OUTPUT_CONNECTOR_NAME}, {seed});"
            )
        else:
            # A wired ``_scan_init`` is just the accumulator's starting value, which the
            # runtime's seeded overload takes directly -- it is the SAME blocked parallel
            # scan, not the sequential ``std::inclusive_scan`` this used to fall back to.
            # The seed is always spelled, typed at the output: CPF re-spells this call by its four arguments.
            init = INIT_CONNECTOR_NAME if _has_init(node) else _OP_TO_SEED_CPP[node.op].format(ct=out_desc.dtype.ctype)
            call = (
                f"::dace::scan::inclusive_{suffix}("
                f"{INPUT_CONNECTOR_NAME}, {INPUT_CONNECTOR_NAME} + ({n_expr}), "
                f"{OUTPUT_CONNECTOR_NAME}, {init});"
            )
        inputs = {INPUT_CONNECTOR_NAME: None}
        if _has_init(node):
            inputs[INIT_CONNECTOR_NAME] = None
        return nodes.Tasklet(
            node.name,
            inputs=inputs,
            outputs={OUTPUT_CONNECTOR_NAME: None},
            code=call,
            language=dace.Language.CPP,
        )


def affine_cuda_tasklet(node: "Scan", state: dace.SDFGState, sdfg: dace.SDFG, out_desc) -> nodes.Tasklet:
    """The first-order linear recurrence on the device, as a call into ``dace::cuda_scan``.

    The header's monoid is affine-map composition, so the recurrence is a plain cub prefix scan
    over the maps -- see :file:`dace/runtime/include/dace/cuda/scan_affine.cuh` for why the seed is
    folded into each residue class's first element rather than handed to cub as an init value. Only the
    shape :func:`refuse_unsupported_affine_flags` admits arrives here: one chain, inclusive, at any carry
    distance (the header lays the classes out one after another and scans them as one sequence).

    The seed reaches the wrapper twice over, as a pointer and as a value, and exactly one of the
    two is live: a device-resident seed must not be dereferenced by the host code issuing the
    launch, and a host-readable one has no device address to hand over.
    """
    coef = coef_desc(node, state, sdfg)
    in_desc = sdfg.arrays[
        required(next(e for e in state.in_edges(node) if e.dst_conn == INPUT_CONNECTOR_NAME).data.data)
    ]
    e_ctype = out_desc.dtype.base_type.ctype
    c_ctype = coef.dtype.base_type.ctype
    d_ctype = in_desc.dtype.base_type.ctype

    seed = seed_desc(node, state, sdfg, 0) if _has_init(node) else None
    on_device = seed is not None and seed.storage in GPU_RESIDENT_STORAGES
    s_ctype = seed.dtype.base_type.ctype if seed is not None else e_ctype
    seed_ptr = init_connector(0) if on_device else f"static_cast<const {s_ctype}*>(nullptr)"
    live_seed_value = seed is not None and not on_device
    seed_val = f"static_cast<{e_ctype}>({init_connector(0)})" if live_seed_value else f"static_cast<{e_ctype}>(0)"

    wrapper = f"__dace_scan_affine_{global_code_id(sdfg, state, node)}"
    params = (
        f"const {c_ctype}* __sc_c, const {d_ctype}* __sc_d, const {s_ctype}* __sc_seed_ptr, "
        f"{e_ctype} __sc_seed_val, {e_ctype}* __sc_out, long long __sc_n, long long __sc_stride, "
        f"gpuStream_t __sc_stream"
    )
    prototype = f"DACE_EXPORTED gpuError_t {wrapper}({params});"
    sdfg.append_global_code(prototype + "\n")
    sdfg.append_global_code(
        f"{prototype}\n"
        f"gpuError_t {wrapper}({params}) {{\n"
        f"    return ::dace::cuda_scan::inclusive_affine<{e_ctype}, {c_ctype}, {d_ctype}, {s_ctype}>(\n"
        f"        __sc_c, __sc_d, __sc_seed_ptr, __sc_seed_val, __sc_out, __sc_n, __sc_stride, __sc_stream);\n"
        f"}}\n",
        "cuda",
    )

    inputs = {INPUT_CONNECTOR_NAME: None, COEF_CONNECTOR_NAME: None}
    if _has_init(node):
        inputs[init_connector(0)] = dtypes.pointer(required(seed).dtype.base_type) if on_device else None
    code = (
        f"DACE_GPU_CHECK({wrapper}({COEF_CONNECTOR_NAME}, {INPUT_CONNECTOR_NAME}, {seed_ptr}, {seed_val}, "
        f"{OUTPUT_CONNECTOR_NAME}, ({_resolve_length(node, state, sdfg)}), ({sym2cpp(node.stride)}), "
        f"__dace_current_stream));"
    )
    return nodes.Tasklet(
        node.name, inputs=inputs, outputs={OUTPUT_CONNECTOR_NAME: None}, code=code, language=dace.Language.CPP
    )


def linear2_cuda_tasklet(node: "Scan", state: dace.SDFGState, sdfg: dace.SDFG, out_desc) -> nodes.Tasklet:
    """The second-order recurrence on the device: a cub scan over the pair maps of ``dace::cuda_scan``.

    As in :func:`affine_cuda_tasklet`, the two seeds reach the wrapper as a device pointer or as two host
    values, and exactly one of the two is live.
    """
    seed = required(seed_desc(node, state, sdfg, 0))
    on_device = seed.storage in GPU_RESIDENT_STORAGES
    e_ctype = out_desc.dtype.base_type.ctype
    s_ctype = seed.dtype.base_type.ctype
    seed_ptr = INIT_CONNECTOR_NAME if on_device else f"static_cast<const {s_ctype}*>(nullptr)"
    seeds = (
        f"static_cast<{e_ctype}>(0), static_cast<{e_ctype}>(0)"
        if on_device
        else f"static_cast<{e_ctype}>({INIT_CONNECTOR_NAME}[0]), static_cast<{e_ctype}>({INIT_CONNECTOR_NAME}[1])"
    )
    wrapper = f"__dace_scan_linear2_{global_code_id(sdfg, state, node)}"
    params = (
        f"const {e_ctype}* __sc_c1, const {e_ctype}* __sc_c2, const {e_ctype}* __sc_d, const {s_ctype}* __sc_seed_ptr, "
        f"{e_ctype} __sc_seed0, {e_ctype} __sc_seed1, {e_ctype}* __sc_out, long long __sc_n, gpuStream_t __sc_stream"
    )
    prototype = f"DACE_EXPORTED gpuError_t {wrapper}({params});"
    sdfg.append_global_code(prototype + "\n")
    sdfg.append_global_code(
        f"{prototype}\n"
        f"gpuError_t {wrapper}({params}) {{\n"
        f"    return ::dace::cuda_scan::inclusive_linear2<{e_ctype}, {s_ctype}>(\n"
        f"        __sc_c1, __sc_c2, __sc_d, __sc_seed_ptr, __sc_seed0, __sc_seed1, __sc_out, __sc_n, __sc_stream);\n"
        f"}}\n",
        "cuda",
    )
    inputs = {INPUT_CONNECTOR_NAME: None, COEF_CONNECTOR_NAME: None, COEF2_CONNECTOR_NAME: None}
    inputs[INIT_CONNECTOR_NAME] = dtypes.pointer(seed.dtype.base_type) if on_device else None
    code = (
        f"DACE_GPU_CHECK({wrapper}({COEF_CONNECTOR_NAME}, {COEF2_CONNECTOR_NAME}, {INPUT_CONNECTOR_NAME}, "
        f"{seed_ptr}, {seeds}, {OUTPUT_CONNECTOR_NAME}, ({_resolve_length(node, state, sdfg)}), "
        f"__dace_current_stream));"
    )
    return nodes.Tasklet(
        node.name, inputs=inputs, outputs={OUTPUT_CONNECTOR_NAME: None}, code=code, language=dace.Language.CPP
    )


def moebius_cuda_tasklet(node: "Scan", state: dace.SDFGState, sdfg: dace.SDFG, out_desc) -> nodes.Tasklet:
    """The linear-fractional recurrence on the device: a cub scan over projective 2x2 matrices of
    ``dace::cuda_scan``; the seed reaches the wrapper as a device pointer or a host value, as in
    :func:`affine_cuda_tasklet`."""
    seed = required(seed_desc(node, state, sdfg, 0))
    on_device = seed.storage in GPU_RESIDENT_STORAGES
    e_ctype = out_desc.dtype.base_type.ctype
    s_ctype = seed.dtype.base_type.ctype
    seed_ptr = INIT_CONNECTOR_NAME if on_device else f"static_cast<const {s_ctype}*>(nullptr)"
    seed_val = f"static_cast<{e_ctype}>(0)" if on_device else f"static_cast<{e_ctype}>({INIT_CONNECTOR_NAME})"
    wrapper = f"__dace_scan_moebius_{global_code_id(sdfg, state, node)}"
    params = (
        f"const {e_ctype}* __sc_p1, const {e_ctype}* __sc_p0, const {e_ctype}* __sc_q1, const {e_ctype}* __sc_q0, "
        f"const {s_ctype}* __sc_seed_ptr, {e_ctype} __sc_seed_val, {e_ctype}* __sc_out, long long __sc_n, "
        f"gpuStream_t __sc_stream"
    )
    prototype = f"DACE_EXPORTED gpuError_t {wrapper}({params});"
    sdfg.append_global_code(prototype + "\n")
    sdfg.append_global_code(
        f"{prototype}\n"
        f"gpuError_t {wrapper}({params}) {{\n"
        f"    return ::dace::cuda_scan::inclusive_moebius<{e_ctype}, {s_ctype}>(\n"
        f"        __sc_p1, __sc_p0, __sc_q1, __sc_q0, __sc_seed_ptr, __sc_seed_val, __sc_out, __sc_n, __sc_stream);\n"
        f"}}\n",
        "cuda",
    )
    inputs = dict.fromkeys([INPUT_CONNECTOR_NAME, COEF_CONNECTOR_NAME, COEF2_CONNECTOR_NAME, DEN_CONNECTOR_NAME])
    inputs[INIT_CONNECTOR_NAME] = dtypes.pointer(seed.dtype.base_type) if on_device else None
    code = (
        f"DACE_GPU_CHECK({wrapper}({COEF_CONNECTOR_NAME}, {INPUT_CONNECTOR_NAME}, {COEF2_CONNECTOR_NAME}, "
        f"{DEN_CONNECTOR_NAME}, {seed_ptr}, {seed_val}, {OUTPUT_CONNECTOR_NAME}, "
        f"({_resolve_length(node, state, sdfg)}), __dace_current_stream));"
    )
    return nodes.Tasklet(
        node.name, inputs=inputs, outputs={OUTPUT_CONNECTOR_NAME: None}, code=code, language=dace.Language.CPP
    )


def batched_cuda_tasklet(node: "Scan", state: dace.SDFGState, sdfg: dace.SDFG, out_desc) -> nodes.Tasklet:
    """Many independent scans over one buffer in a fixed number of launches: the ``s`` residue classes of a
    strided scan, or the consecutive rows of a segmented one.

    ``gpucub::DeviceScan`` scans one contiguous sequence, so it cannot serve either: CUB has a
    segmented reduce and a segmented sort but no segmented scan, and driving the scans through
    separate ``DeviceScan`` calls would be one launch per scan for the shapes that produce most of
    them (``LiftScans``'s composite body, where ``s`` is the inner size and runs to 1e5; a map of
    row scans, 13482 rows in ``safety_map_of_scans``). ``dace::cuda_scan::strided_inclusive_<op>`` /
    ``segmented_inclusive_<op>`` (:file:`dace/runtime/include/dace/cuda/scan.cuh`) give many
    interleaved classes one thread each and cut every other scan into chunks scanned in three phases
    (chunk totals, their scan, a seeded rescan), so a symbolic stride of 1..8 (tsvc's
    ``a[i] = a[i-K] + x[i]``) does not run as ``K`` blocks over the whole array.

    Emitted as a wrapper in the CUDA translation unit and CALLED from the host tasklet, the same
    shape :func:`affine_cuda_tasklet` and the cub path use: the kernel launch is nvcc/hipcc-only
    syntax, and the Scan libnode sits at host schedule. Templated at the point of emission, so
    every dtype the header accepts works.
    """
    if node.chains != 1:
        raise NotImplementedError("Scan(CUDA, strided): multi-chain scans are not yet supported.")
    if node.exclusive:
        raise NotImplementedError("Scan(CUDA, strided): ``exclusive=True`` is not yet supported.")
    if _has_init(node):
        raise NotImplementedError("Scan(CUDA, strided): ``_scan_init`` is not yet supported.")
    ctype = out_desc.dtype.base_type.ctype
    suffix = _OP_TO_OMP_SUFFIX[node.op]
    kind, count = ("segmented", node.segments) if segmented(node) else ("strided", node.stride)
    wrapper = f"__dace_scan_{kind}_{global_code_id(sdfg, state, node)}"
    params = f"const {ctype}* __sc_in, {ctype}* __sc_out, long __sc_n, long __sc_s, gpuStream_t __sc_stream"
    prototype = f"DACE_EXPORTED gpuError_t {wrapper}({params});"
    check = ""
    if kind == "segmented":
        check = (
            "    if (__sc_s <= 0 || __sc_n % __sc_s != 0) {\n"
            "#if defined(__HIPCC__) || defined(WITH_HIP)\n"
            "        return hipErrorInvalidValue;\n"
            "#else\n"
            "        return cudaErrorInvalidValue;\n"
            "#endif\n"
            "    }\n"
        )
    sdfg.append_global_code(prototype + "\n")
    sdfg.append_global_code(
        f"{prototype}\n"
        f"gpuError_t {wrapper}({params}) {{\n"
        f"{check}"
        f"    return ::dace::cuda_scan::{kind}_inclusive_{suffix}<{ctype}>("
        f"__sc_in, __sc_out, __sc_n, __sc_s, __sc_stream);\n"
        f"}}\n",
        "cuda",
    )
    code = (
        f"DACE_GPU_CHECK({wrapper}({INPUT_CONNECTOR_NAME}, {OUTPUT_CONNECTOR_NAME}, "
        f"(long)({_resolve_length(node, state, sdfg)}), (long)({sym2cpp(count)}), "
        f"__dace_current_stream));"
    )
    return nodes.Tasklet(
        node.name,
        inputs={INPUT_CONNECTOR_NAME: None},
        outputs={OUTPUT_CONNECTOR_NAME: None},
        code=code,
        language=dace.Language.CPP,
    )


#: Threads per block for the in-kernel collectives. Four wavefronts on CDNA (64 wide), eight warps
#: on NVIDIA (32 wide): wide enough that ``gpucub::BlockScan``'s cross-warp step has work to do,
#: narrow enough that a short row does not leave most of the block idle.
BLOCK_COLLECTIVE_THREADS = 256


def block_refusal(node: "Scan", state: dace.SDFGState | None = None, sdfg: dace.SDFG | None = None) -> str | None:
    """Why :class:`ExpandCUDABlock` cannot lower ``node``, or ``None`` if it can.

    Each refused shape is one no host expansion lowers either, or one the collective has no form for; it
    falls through to another expansion rather than being approximated here. Given the node's ``state`` (and
    ``sdfg``), the operands are checked too.
    """
    strided = not symbolic.equal_valued(1, node.stride)
    if segmented(node):
        return "segmented scans are not supported."
    if node.op in (ScanOp.LINEAR2, ScanOp.MOEBIUS):
        return f"op={node.op.name} has no block collective; the CUDA expansion lowers it."
    if node.op is ScanOp.AFFINE and (node.exclusive or node.chains != 1):
        return "op=AFFINE is inclusive and single-chain."
    if strided and node.chains != 1:
        return "a multi-chain scan has unit stride."
    if strided and node.exclusive:
        return "an exclusive scan has unit stride."
    if strided and node.op is not ScanOp.AFFINE and _has_init(node):
        return "a strided scan of a scalar op takes no ``_scan_init``."
    if node.exclusive and node.identity is None and _OP_TO_IDENTITY_CPP[node.op] is None:
        return f"an exclusive {node.op.value!r} scan needs an ``identity``."
    if state is None:
        return None
    sdfg = sdfg if sdfg is not None else state.sdfg
    in_desc, out_desc, _in_edge, _out_edge = _validate_inputs_and_outputs(node, state, sdfg)
    if in_desc.dtype != out_desc.dtype:
        return "a widening scan accumulates in the output's type, which the collective does not."
    for edge in state.in_edges(node) + state.out_edges(node):
        ranges = required(edge.data.subset).ranges
        if edge.dst_conn != init_connector() and sum(1 for begin, end, _step in ranges if begin != end) > 1:
            return f"operand {edge.data.data} spans more than one dimension."
    return None


def block_operands(node: "Scan", state: dace.SDFGState, sdfg: dace.SDFG, nsdfg: dace.SDFG) -> dict[str, str]:
    """Declare every operand of ``node`` in ``nsdfg`` as the connector sees it and return each one's element
    spacing as C++: the collective walks an operand through one pointer, a column as well as a row."""
    spacing = {}
    for edge in state.in_edges(node) + state.out_edges(node):
        conn = edge.dst_conn if edge.dst is node else edge.src_conn
        desc = operand_array(nsdfg, conn, edge, sdfg)
        spacing[conn] = sym2cpp(desc.strides[-1])
    return spacing


#: The fold of each scalar op, for :func:`~dace.libraries.standard.block_reduce.block_redop`.
BLOCK_SCAN_FOLDS = {
    ScanOp.SUM: dtypes.ReductionType.Sum,
    ScanOp.PRODUCT: dtypes.ReductionType.Product,
    ScanOp.MIN: dtypes.ReductionType.Min,
    ScanOp.MAX: dtypes.ReductionType.Max,
}


def block_scan_code(ctype: str, element: str, pad: str, fold: str, seed: str, scan: str, m: str, store: str) -> str:
    """C++ for one thread block scanning ``m`` elements through ``gpucub::BlockScan``, chunk by chunk, the carry
    entering at ``seed``. The op and CUB's running prefix are local functor structs: the same text builds against the
    DaCe runtime and in a standalone CPF unit, which declares no ``auto``.

    :param ctype: the scanned element type, a value type or the local ``__bs_map_t``.
    :param element: element ``__bs_g`` of the input, as C++.
    :param pad: what a lane past the end scans; it feeds no output, so no op needs an identity.
    :param fold: the op's result over ``__fold_l`` and ``__fold_r``.
    :param seed: the carry entering the first chunk.
    :param scan: ``InclusiveScan`` or ``ExclusiveScan``.
    :param m: the element count, as C++.
    :param store: the statement writing ``__bs_v`` to element ``__bs_g`` of the output.
    """
    return f"""{{
    struct __bs_op_t {{
        __device__ {ctype} operator()(const {ctype} &__fold_l, const {ctype} &__fold_r) const {{ return {fold}; }}
    }};
    // CUB's running prefix: called once per chunk with the chunk's total, returns the chunk's seed
    struct __bs_carry_t {{
        {ctype} run;
        __device__ {ctype} operator()(const {ctype} &__bs_total) {{
            const {ctype} __bs_seed = run;
            run = __bs_op_t()(run, __bs_total);
            return __bs_seed;
        }}
    }};
    typedef gpucub::BlockScan<{ctype}, {BLOCK_COLLECTIVE_THREADS}> __bs_scan_t;
    __shared__ typename __bs_scan_t::TempStorage __bs_storage;
    __bs_carry_t __bs_carry{{{seed}}};
    const long __bs_m = (long)({m});
    for (long __bs_base = 0; __bs_base < __bs_m; __bs_base += {BLOCK_COLLECTIVE_THREADS}) {{
        const long __bs_g = __bs_base + (long)threadIdx.x;
        // every lane reaches the scan, in range or not: it carries a barrier
        {ctype} __bs_v = (__bs_g < __bs_m) ? {element} : {pad};
        __bs_scan_t(__bs_storage).{scan}(__bs_v, __bs_v, __bs_op_t(), __bs_carry);
        if (__bs_g < __bs_m) {{ {store} }}
        __syncthreads();  // before the next chunk reuses the storage
    }}
    __syncthreads();  // the postcondition holds for an empty range too
}}"""


def block_value_scan(
    node: "Scan", ctype: str, src: str, si: str, dst: str, so: str, m: str, seed: str, exclusive: bool
) -> str:
    """:func:`block_scan_code` of a scalar op, ``src`` read ``si`` and ``dst`` written ``so`` apart."""
    seed_value = "__bs_pad"
    body = block_scan_code(
        ctype,
        f"({src})[__bs_g * ({si})]",
        seed_value,
        block_reduce.FOLDS[BLOCK_SCAN_FOLDS[node.op]].format(a="__fold_l", b="__fold_r"),
        seed_value,
        "ExclusiveScan" if exclusive else "InclusiveScan",
        m,
        f"({dst})[__bs_g * ({so})] = __bs_v;",
    )
    return f"{{\n    const {ctype} {seed_value} = {seed};\n{body}\n}}"


def block_affine_scan(ctype: str, coef: str, sc: str, src: str, si: str, dst: str, so: str, m: str, seed: str) -> str:
    """:func:`block_scan_code` of ``out[g] = c[g]*out[g-1] + d[g]`` from ``out[-1] = seed``, over affine maps
    ``x -> a*x + b`` composed left to right. The carry enters as the constant map ``x -> seed``, so every prefix is
    constant and its ``b`` is the value; a lane past the end is the identity map."""
    body = block_scan_code(
        "__bs_map_t",
        f"__bs_map_t{{({coef})[__bs_g * ({sc})], ({src})[__bs_g * ({si})]}}",
        f"__bs_map_t{{static_cast<{ctype}>(1), static_cast<{ctype}>(0)}}",
        "__bs_map_t{__fold_r.a * __fold_l.a, __fold_r.a * __fold_l.b + __fold_r.b}",
        f"__bs_map_t{{static_cast<{ctype}>(0), static_cast<{ctype}>({seed})}}",
        "InclusiveScan",
        m,
        f"({dst})[__bs_g * ({so})] = __bs_v.b;",
    )
    return f"{{\n    struct __bs_map_t {{ {ctype} a; {ctype} b; }};\n{body}\n}}"


def block_chain_call(node: "Scan", chain: int, ctype: str, spacing: dict[str, str], n_expr: str) -> str:
    """The collective scanning chain ``chain`` of a unit-stride ``node``, seeded as :func:`chain_seed` seeds the
    ``pure`` loop."""
    src, dst = in_connector(chain), out_connector(chain)
    ptr = {conn: f"__b{conn}" for conn in spacing}
    seed = chain_seed(node, chain)
    if seed == "init":
        seed = f"static_cast<{ctype}>({ptr[init_connector(chain)]}[0])"
    elif seed == "first":
        # inclusive min / max: the first element folds into itself, so it seeds the chain
        seed = f"(({n_expr}) > 0 ? {ptr[src]}[0] : {ctype}())"
    else:
        seed = f"static_cast<{ctype}>({seed})"
    if node.op is ScanOp.AFFINE:
        coef = coef_connector(chain)
        return block_affine_scan(
            ctype, ptr[coef], spacing[coef], ptr[src], spacing[src], ptr[dst], spacing[dst], n_expr, seed
        )
    return block_value_scan(node, ctype, ptr[src], spacing[src], ptr[dst], spacing[dst], n_expr, seed, node.exclusive)


def block_residue_classes(node: "Scan", ctype: str, spacing: dict[str, str], n_expr: str) -> str:
    """The collective over every residue class of a strided ``node``, one after the other. A scalar op seeds a
    class from its first element as the ``pure`` loop does (through the op's identity where it has one), the
    affine one from its ``_scan_init`` entry or zero. A non-positive stride has no class and writes nothing,
    as on the device-wide path."""
    src, dst, init = in_connector(), out_connector(), init_connector()
    ptr = {conn: f"__b{conn}" for conn in spacing}
    s, r = f"(long)({sym2cpp(node.stride)})", "__bs_r"
    count = f"((long)({n_expr}) - {r} + {s} - 1) / {s}"

    def at(conn: str, index: str = r) -> str:
        return f"{ptr[conn]} + {index} * {spacing[conn]}"

    def step(conn: str) -> str:
        return f"{s} * {spacing[conn]}"

    if node.op is ScanOp.AFFINE:
        coef = coef_connector()
        seed = f"static_cast<{ctype}>({ptr[init]}[{r} * {spacing[init]}])" if init in spacing else f"{ctype}(0)"
        call = block_affine_scan(ctype, at(coef), step(coef), at(src), step(src), at(dst), step(dst), count, seed)
    else:
        identity = _OP_TO_IDENTITY_CPP[node.op]
        seed = f"static_cast<{ctype}>({identity})" if identity is not None else f"{ptr[src]}[{r} * {spacing[src]}]"
        call = block_value_scan(node, ctype, at(src), step(src), at(dst), step(dst), count, seed, False)
    return f"for (long {r} = 0; {r} < {s} && {r} < (long)({n_expr}); ++{r}) {{\n    {call}\n}}"


@library.expansion
class ExpandCUDABlock(ExpandTransformation):
    """One thread BLOCK scans the whole range: ``gpucub::BlockScan`` fed by a block-strided loop.

    :class:`ExpandCUDA` issues ``gpucub::DeviceScan``, which is a HOST call. A ``Scan`` that lands
    INSIDE a kernel therefore had only ``pure`` to fall back on -- one thread walking every element
    -- and that fallback is self-perpetuating: :func:`~dace.transformation.passes.offloading.
    taskloop.encloses_device_wide_libnode` keeps a map on the host precisely BECAUSE it holds a
    device-wide library node, so the per-row scan
    (``for i: for j: b[i, j] = b[i, j - 1] + a[i, j]``) becomes one host-issued ``DeviceScan``
    launch per row rather than one kernel. This expansion is what lets that row map be a kernel.

    The emitted subgraph is a ``GPU_ThreadBlock`` map around inline ``gpucub::BlockScan`` collectives
    (:func:`block_value_scan`, or :func:`block_affine_scan` for ``op=AFFINE``), written out rather than
    called from the runtime headers so a standalone CPF unit renders them too: one per chain, or one per
    residue class of a strided scan, each entered with its seed. The map's
    parameter is deliberately unused: the collective indexes threads through ``threadIdx`` the way
    CUB itself does, and the map is here to tell the code generator two things it can learn no
    other way -- that the enclosing device map runs one iteration per BLOCK rather than per thread,
    and that the block is :data:`BLOCK_COLLECTIVE_THREADS` wide (``get_kernel_dimensions`` reads
    the block size off contained thread-block maps).

    Refuses rather than approximates (:func:`block_refusal`): a refused shape falls through to another
    expansion instead of being silently lowered as something else.
    """

    environments: list[type] = []

    @staticmethod
    def expansion(node: "Scan", state: dace.SDFGState, sdfg: dace.SDFG) -> dace.SDFG:
        if not ExpandCUDABlock.environments:
            ExpandCUDABlock.environments = [BlockCollectives]
        _in_desc, out_desc, _in_edge, _out_edge = _validate_inputs_and_outputs(node, state, sdfg)
        reason = block_refusal(node, state, sdfg)
        if reason is not None:
            raise NotImplementedError(f"Scan(CUDA (block)): {reason}")

        n_expr = _resolve_length(node, state, sdfg)
        ctype = out_desc.dtype.base_type.ctype
        nsdfg = dace.SDFG(node.label + "_block")
        spacing = block_operands(node, state, sdfg, nsdfg)
        if symbolic.equal_valued(1, node.stride):
            code = "\n".join(block_chain_call(node, chain, ctype, spacing, n_expr) for chain in range(node.chains))
        else:
            code = block_residue_classes(node, ctype, spacing, n_expr)

        nstate = nsdfg.add_state(node.label + "_block_state")
        outputs = set(node.out_connectors)
        tasklet = nstate.add_tasklet(
            node.label + "_block_scan",
            inputs={f"__b{c}": dtypes.pointer(nsdfg.arrays[c].dtype.base_type) for c in spacing if c not in outputs},
            outputs={f"__b{c}": dtypes.pointer(nsdfg.arrays[c].dtype.base_type) for c in spacing if c in outputs},
            code=code,
            language=dace.Language.CPP,
        )
        entry, exit_node = block_reduce.add_block_lane_map(nstate, node.label + "_block_lanes")
        # EVERY lane sees the WHOLE range -- the map does not partition the data, it only supplies
        # the threads. Slicing by the lane here would hand each thread its own scan.
        for conn in spacing:
            whole = dace.Memlet.from_array(conn, nsdfg.arrays[conn])
            if conn in outputs:
                nstate.add_memlet_path(tasklet, exit_node, nstate.add_write(conn), src_conn=f"__b{conn}", memlet=whole)
            else:
                nstate.add_memlet_path(nstate.add_read(conn), entry, tasklet, dst_conn=f"__b{conn}", memlet=whole)
        return nsdfg


@library.expansion
class ExpandCUDA(ExpandTransformation):
    """``gpucub::DeviceScan::InclusiveScan`` / ``ExclusiveScan`` over device-global memory.

    Temporary storage is obtained from the per-libnode-class, per-stream CUB scratch pool
    tagged ``ScanTag`` (see :file:`dace/runtime/include/dace/cub_scratch.cuh` and the
    :class:`ScanScratch` environment): the default-stream entry is pre-allocated to 128 MB
    at SDFG init; additional streams allocate lazily on first use. Each per-stream entry is
    reused across every ``Scan`` call on that stream, grown in place if a request exceeds
    the current allocation, and released at SDFG exit. The libnode threads
    ``__dace_current_stream`` to both the scratch lookup and the underlying ``gpucub::DeviceScan``
    call, so concurrent launches on different streams cannot race on the pool.
    """

    # Populated lazily in :meth:`expansion` (and below) to dodge the sort<->standard cycle.
    environments: list[type] = []

    @classmethod
    def unsupported(cls, node: "Scan", state: dace.SDFGState, sdfg: dace.SDFG) -> str | None:
        return scattered_operand(node, state, sdfg)

    @staticmethod
    def expansion(node: "Scan", state: dace.SDFGState, sdfg: dace.SDFG) -> nodes.Tasklet | dace.SDFG:
        ExpandCUDA.require_supported(node, state, sdfg)
        if not ExpandCUDA.environments:
            ExpandCUDA.environments = [ScanScratch]
        in_desc, out_desc, _in_edge, _out_edge = _validate_inputs_and_outputs(node, state, sdfg)
        if node.op is ScanOp.LINEAR2:
            refuse_widening(node, in_desc, out_desc, "op=LINEAR2")
            return linear2_cuda_tasklet(node, state, sdfg, out_desc)
        if node.op is ScanOp.MOEBIUS:
            refuse_widening(node, in_desc, out_desc, "op=MOEBIUS")
            return moebius_cuda_tasklet(node, state, sdfg, out_desc)
        if node.op is ScanOp.AFFINE:
            refuse_unsupported_affine_flags(node)
            if _is_length_one(node, state):
                return device_one_element_scan(node, state, sdfg)
            return affine_cuda_tasklet(node, state, sdfg, out_desc)
        # A widening scan is safe here exactly where the accumulator's type is pinned by an argument
        # this expansion controls. ``ExclusiveScan`` deduces ``AccumT`` from the init value, so
        # seeding at the OUTPUT type accumulates there. An inclusive scan has no such argument -- it
        # deduces from the input iterator, and a device-resident seed arrives as a ``FutureValue`` of
        # the seed's own type -- so that shape still refuses rather than accumulate narrow.
        if not node.exclusive:
            refuse_widening(node, in_desc, out_desc, "the CUDA expansion without an exclusive seed")
        if _is_length_one(node, state):
            return device_one_element_scan(node, state, sdfg)
        n_expr = _resolve_length(node, state, sdfg)
        op_cub = _OP_TO_CUB[node.op]
        stride_expr = sym2cpp(node.stride)
        is_stride_one = symbolic.equal_valued(1, node.stride)

        if not is_stride_one or segmented(node):
            # ``gpucub::DeviceScan`` walks one contiguous sequence and would run past each
            # residue's (or row's) boundary, so these take the batched kernels instead. Same
            # implementation key: a caller that asks for the GPU should not also have to know
            # the stride, and the fast-library priority lists only ever name ``CUDA``.
            return batched_cuda_tasklet(node, state, sdfg, out_desc)

        # The chains are independent, so on the device they stay independent cub
        # launches -- the CPU-side fork/join fusion the multi-chain shape exists for
        # has no GPU analogue (a kernel launch is not a parallel region).
        # ``cub/cub.cuh`` is a CUDA header: the host translation unit is compiled by the host
        # compiler and cannot parse it, which is why the CUB call cannot be emitted here directly.
        # Emit a wrapper into the CUDA unit and CALL it from the host tasklet -- the same shape
        # ``ExpandFindFirstCUDA`` uses for ``dace::find_first_index_device``.
        idstr = global_code_id(sdfg, state, node)
        in_ctype, out_ctype = in_desc.dtype.base_type.ctype, out_desc.dtype.base_type.ctype
        blocks = []
        for chain in range(node.chains):
            in_conn, out_conn = in_connector(chain), out_connector(chain)
            seed_param, seed_expr, seed_actual, seed_prologue = "", "", "", ""
            if node.exclusive:
                # The OUTPUT descriptor, not the input: this argument is what fixes cub's accumulator
                # width, and on a widening scan the accumulator is the output's type.
                seed_expr = _identity_expr(node, out_desc)
                call = "ExclusiveScan"
                extra = f", {seed_expr}"
            elif _has_init(node, chain):
                # Inclusive scan with a seed ``s`` is the plain inclusive scan of ``in`` with
                # ``s op in[0]`` in place of ``in[0]``. A transform iterator computes that element as
                # the scan reads it, so there is no extra kernel and no staging buffer. It is also the
                # same call on every backend: ``DeviceScan::InclusiveScanInit`` exists only from
                # CUB 2.0 / hipCUB on ROCm 7, so ROCm 6.3 failed to compile every seeded scan. A
                # device-resident seed is read by pointer inside the kernel, so the scan orders after
                # whatever wrote it without the host sync a ``FutureValue`` needs on rocPRIM.
                desc = seed_desc(node, state, sdfg, chain)
                seed_ctype = required(desc).dtype.base_type.ctype
                on_device = desc is not None and desc.storage in GPU_RESIDENT_STORAGES
                seed_param = f", const {seed_ctype}* __sc_init" if on_device else f", {seed_ctype} __sc_init"
                seed_value = "*seed" if on_device else "seed"
                seed_field = f"const {seed_ctype}* seed" if on_device else f"{seed_ctype} seed"
                first = f"{idstr}_c{chain}_seeded"
                sdfg.append_global_code(
                    f"struct {first} {{\n"
                    f"    const {in_ctype}* in;\n"
                    f"    {seed_field};\n"
                    f"    __host__ __device__ __forceinline__ {out_ctype} operator()(long long i) const {{\n"
                    f"        {out_ctype} v = static_cast<{out_ctype}>(in[i]);\n"
                    f"        return i == 0 ? {op_cub}(static_cast<{out_ctype}>({seed_value}), v) : v;\n"
                    f"    }}\n"
                    f"}};\n",
                    "cuda",
                )
                # CCCL 3 (CUDA 13) dropped cub's iterators, so CUDA spells the pair with thrust; hipCUB
                # keeps its own and rejects thrust's iterator category.
                functor = f"{first}{{__sc_in, __sc_init}}"
                sdfg.append_global_code(
                    "#if !defined(__HIPCC__)\n"
                    "#include <thrust/iterator/counting_iterator.h>\n"
                    "#include <thrust/iterator/transform_iterator.h>\n"
                    "#endif\n",
                    "cuda",
                )
                count = "::gpucub::CountingInputIterator<long long>"
                seed_prologue = (
                    f"#if defined(__HIPCC__)\n"
                    f"    ::gpucub::TransformInputIterator<{out_ctype}, {first}, {count}> "
                    f"__sc_items({count}(0), {functor});\n"
                    f"#else\n"
                    f"    thrust::transform_iterator<{first}, thrust::counting_iterator<long long>, "
                    f"{out_ctype}> __sc_items(thrust::counting_iterator<long long>(0), {functor});\n"
                    f"#endif\n"
                )
                seed_actual = f", {init_connector(chain)}"
                call = "InclusiveScan"
                extra = ""
                scan_input = "__sc_items"
            else:
                call = "InclusiveScan"
                extra = ""
            if not _has_init(node, chain) or node.exclusive:
                scan_input = "__sc_in"

            wrapper = f"__dace_scan_{idstr}_c{chain}"
            params = (
                f"const {in_ctype}* __sc_in, {out_ctype}* __sc_out{seed_param}, "
                f"long long __sc_n, gpuStream_t __sc_stream"
            )
            prototype = f"DACE_EXPORTED gpuError_t {wrapper}({params});"
            args = f"{scan_input}, __sc_out, {op_cub}{extra}, __sc_n, __sc_stream"
            sdfg.append_global_code(prototype + "\n")
            sdfg.append_global_code(
                f"{prototype}\n"
                f"gpuError_t {wrapper}({params}) {{\n"
                f"{seed_prologue}"
                f"    size_t _sc_needed = 0;\n"
                f"    gpuError_t _sc_status = ::gpucub::DeviceScan::{call}(nullptr, _sc_needed, {args});\n"
                f"    if (_sc_status != gpuSuccess) return _sc_status;\n"
                f"    void* _sc_scratch = ::dace::cub::get_scratch<::dace::cub::ScanTag>("
                f"_sc_needed, __sc_stream, &_sc_status);\n"
                # CUB reads a null workspace as "report the size and return", leaving the output
                # UNTOUCHED -- a failed allocation has to surface as an error, not as a buffer
                # that was silently never scanned.
                f"    if (_sc_scratch == nullptr) return _sc_status != gpuSuccess ? _sc_status : "
                f"gpuErrorMemoryAllocation;\n"
                f"    return ::gpucub::DeviceScan::{call}(_sc_scratch, _sc_needed, {args});\n"
                f"}}\n",
                "cuda",
            )
            blocks.append(
                f"DACE_GPU_CHECK({wrapper}({in_conn}, {out_conn}{seed_actual}, ({n_expr}), __dace_current_stream));"
            )
        inputs = {in_connector(c): None for c in range(node.chains)}
        # A device-resident seed reaches ``FutureValue`` as a POINTER; a scalar connector would be
        # dereferenced by the host code issuing the launch, which validation rejects.
        for chain in range(node.chains):
            if not _has_init(node, chain):
                continue
            desc = seed_desc(node, state, sdfg, chain)
            device = desc is not None and desc.storage in GPU_RESIDENT_STORAGES
            inputs[init_connector(chain)] = dtypes.pointer(required(desc).dtype.base_type) if device else None
        return nodes.Tasklet(
            node.name,
            inputs=inputs,
            outputs={out_connector(c): None for c in range(node.chains)},
            code="\n".join(blocks),
            language=dace.Language.CPP,
        )


@library.expansion
class ExpandAuto(ExpandTransformation):
    """Picks ``CPU``, ``CUDA`` or ``pure`` from the node's schedule (:func:`schedule_dispatch`)."""

    environments: list[type] = []

    @staticmethod
    def expansion(node: "Scan", state: dace.SDFGState, sdfg: dace.SDFG):
        if block_reduce.implementation_by_schedule(node) == "CPU" and ExpandCPU.unsupported(node, state, sdfg):
            return ExpandPure.delegate(node, state, sdfg)
        return schedule_dispatch(node, state)


@library.node
class Scan(nodes.LibraryNode):
    """Per-position prefix reduction over a 1-D array.

    Inputs / outputs:

    - ``_scan_in``:  input 1-D contiguous array of length ``N``. For ``op=AFFINE`` this is the
      recurrence's per-element DELTA ``d``.
    - ``_scan_coef``: (``op=AFFINE`` only) the per-element coefficient ``c``, same length/dtype.
    - ``_scan_out``: output 1-D contiguous array, same dtype, same shape.
    - chain ``c > 0`` (only when ``chains > 1``) adds ``_scan_in_c`` / ``_scan_out_c``
      and the optional ``_scan_init_c``: an INDEPENDENT scan over the same index range,
      lowered into the SAME OpenMP region as chain 0.

    Properties:

    - ``op``: one of :class:`ScanOp` (``SUM`` / ``PRODUCT`` / ``MIN`` / ``MAX`` / ``AFFINE``).
      ``AFFINE`` is the first-order linear recurrence ``out[k] = c[k]*out[k-1] + d[k]``; it
      carries the affine map ``x -> a*x + b`` instead of a value, reads the extra ``_scan_coef``
      array, and is supported on the host expansions at unit stride, single chain, inclusive
      only. Every other shape refuses rather than falling back to a scalar op.
    - ``exclusive``: ``False`` (inclusive: ``out[k] = in[0] OP ... OP in[k]``);
      ``True`` (exclusive: ``out[0] = identity``, ``out[k] = identity OP in[0] OP ... OP in[k-1]``).
    - ``identity``: the exclusive-scan seed. Defaults to ``0`` for ``SUM`` and ``1`` for
      ``PRODUCT``; ``MIN``/``MAX`` exclusive scans require this to be set explicitly.

    Implementations:

    - ``'Auto'`` (default) -- picks one of the below by schedule (:func:`schedule_dispatch`).
    - ``'CPU'``            -- ``std::inclusive_scan`` / ``std::exclusive_scan`` (C++17 ``<numeric>``),
      or ``dace::scan::inclusive_affine`` for ``op=AFFINE``.
    - ``'CUDA'``           -- ``gpucub::DeviceScan::InclusiveScan`` / ``ExclusiveScan``. No ``AFFINE``.
    - ``'pure'``           -- the same loop as SDFG components, for consumers that read the SDFG.

    The libnode is contractually pure: no aliasing between ``in`` and ``out`` is required
    (and not assumed), and no other state is read or written.
    """

    #: Its expansions read the operand from the memlet subset with its unit dimensions dropped
    operand_subsets = "squeeze"

    INPUT_CONNECTOR_NAME = INPUT_CONNECTOR_NAME
    OUTPUT_CONNECTOR_NAME = OUTPUT_CONNECTOR_NAME
    #: Optional scalar input connector; wire to a length-1 / scalar read to make
    #: the inclusive scan fold an explicit init value in (``out[k] = init OP in[0]
    #: OP ... OP in[k]``). Lets LiftScans skip its seed-add Map.
    INIT_CONNECTOR_NAME = INIT_CONNECTOR_NAME

    op = EnumProperty(dtype=ScanOp, default=ScanOp.SUM, desc="Associative binary op for the scan.")
    exclusive = Property(dtype=bool, default=False, desc="If True, output an exclusive scan (out[0] = identity).")
    identity = Property(
        dtype=object,
        default=None,
        allow_none=True,
        desc="Exclusive-scan identity element. Required for MIN/MAX exclusive scans.",
    )
    chains = Property(
        dtype=int,
        default=1,
        desc="Number of INDEPENDENT scan chains carried by this node. Chain ``c > 0`` "
        "uses the suffixed connectors ``_scan_in_c`` / ``_scan_out_c`` / ``_scan_init_c``; "
        "chain 0 keeps the bare names. All chains share op, exclusivity, stride and "
        "element count, and the parallel CPU expansion lowers them as list items of ONE "
        "``reduction(inscan, op: ...)`` clause -- K carry chains, one fork/join, one pass "
        "over the index space. Unit stride only.",
    )

    stride = SymbolicProperty(
        default=1,
        allow_none=False,
        desc="Per-element stride for the scan recurrence. Default ``1`` is the "
        "contiguous case (``out[i+1] = out[i] OP in[i]``). Values ``s > 1`` express "
        "``out[i+s] = out[i] OP in[i]``: the ``s`` residue classes mod ``s`` form "
        "independent scans, the columns of an ``n / s`` by ``s`` row-major matrix. The "
        "runtime picks the split axis from ``n`` and ``s`` (no packed copy, no region "
        "per class): on the CPU the classes when every thread gets a cache-line run of "
        "each row, else the rows (a blocked scan carrying one total per class); on the "
        "GPU a block per class below a warp of classes, class tiles by row chunks above, "
        "one thread per class from a device-full of classes. "
        "The expansion emits a runtime ``s > 0`` ``std::abort()`` check; passing a "
        "non-positive stride at runtime terminates the program before the scan "
        "starts. Exclusive strided scans (``exclusive=True`` with ``stride > 1``) "
        "are not yet supported.",
    )

    segments = SymbolicProperty(
        default=1,
        allow_none=False,
        desc="Number of equal CONSECUTIVE segments the input is cut into, each scanned on "
        "its own: ``out[r*L + k] = in[r*L] OP ... OP in[r*L + k]`` for ``L = N / segments``. "
        "The default ``1`` is one scan over the whole input. ``segments > 1`` batches the "
        "rows of a map of scans into one invocation; it is inclusive, single-chain, "
        "unit-stride, unseeded and not AFFINE, and only the ``CUDA`` expansion lowers it.",
    )

    implementations = {
        "CPU": ExpandCPU,
        "CUDA": ExpandCUDA,
        "CUDA (block)": ExpandCUDABlock,
        "pure": ExpandPure,
        "sequential": single_core_expansion(ExpandPure),
        "Auto": ExpandAuto,
    }
    default_implementation = "Auto"

    def __init__(
        self,
        name: str = "Scan",
        op: ScanOp = ScanOp.SUM,
        exclusive: bool = False,
        identity=None,
        chains: int = 1,
        *args,
        **kwargs,
    ):
        # ``_scan_coef`` is part of the node's shape, not an optional extra like ``_scan_init``:
        # an affine scan with no coefficients is not a scan of some other kind, it is unwired.
        conns = {in_connector(c): None for c in range(chains)}
        if op in (ScanOp.AFFINE, ScanOp.LINEAR2, ScanOp.MOEBIUS):
            conns.update({coef_connector(c): None for c in range(chains)})
        if op in (ScanOp.LINEAR2, ScanOp.MOEBIUS):
            conns[COEF2_CONNECTOR_NAME] = None
        if op is ScanOp.MOEBIUS:
            conns[DEN_CONNECTOR_NAME] = None
        super().__init__(name, *args, inputs=conns, outputs={out_connector(c): None for c in range(chains)}, **kwargs)
        self.op = op
        self.exclusive = exclusive
        self.identity = identity
        # Every Scan carries the same device trade, whichever rewrite produced it, so this is set
        # once here rather than at each of LiftScans' construction sites. A scan does more work
        # than the sequential loop it replaces: it wins where there are threads to spare and loses
        # where the loop was already the cheap way to spend a core. Canonicalization takes the
        # parallel form and records the reverse for a specializing pass to consider.
        self.specialization_hint = PARALLEL_SCAN_HINT
        self.chains = chains

    def validate(self, sdfg: dace.SDFG, state: dace.SDFGState):
        _validate_inputs_and_outputs(self, state, sdfg)


block_reduce.BLOCK_REFUSALS[Scan] = block_refusal
block_reduce.LANE_MAP_NODES.append(Scan)
