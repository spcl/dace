# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Whether a GPU kernel's scatter reduction can fold into a private copy per thread block, and where the copy lives.

:class:`~dace.transformation.passes.gpu_specialization.scatter_reduce_passes.LiftScatterToScatterReduce` lowers the
decision made here, and :class:`~dace.transformation.passes.gpu_specialization.coarsen_scatter_kernels.CoarsenScatterKernels`
sizes the kernel for it.
"""

import numpy as np
from ordered_set import OrderedSet

from dace import SDFG, cpf_lowering, dtypes, subsets, symbolic
from dace import memlet as mmlt
from dace.frontend import operations
from dace.sdfg import SDFGState, nodes
from dace.transformation.passes.analysis import scatter_privatization
from dace.transformation.passes.analysis.scatter_privatization import (
    accumulator_scales_with_map,
    map_reads_accumulator,
    plain_array,
)
from dace.transformation.passes.cpu_specialization import range_privatize_scatter_reductions as rpsr


def indirect_write(memlet: mmlt.Memlet) -> bool:
    """Whether ``memlet`` writes fewer elements than its subset spans, each chosen at run time (``out[ix] = v`` into
    ``h(1)[0:n]``): a scatter, even when no symbol of its subset varies."""
    try:
        return int(memlet.volume) < int(memlet.subset.num_elements())
    except (TypeError, ValueError):
        return False


def block_invariant_params(scope_entry: nodes.MapEntry, block_dims: tuple[int, int, int]) -> OrderedSet[str]:
    """The parameters of a kernel map every thread of one block shares: those whose thread-block extent is 1 (the
    last parameter runs along ``x``, the one before along ``y``, then ``z``), each the block's base. A map of more
    parameters, folded onto the three axes, has none."""
    params = scope_entry.map.params
    if len(params) > 3:
        return OrderedSet()
    return OrderedSet(param for param, extent in zip(reversed(params), block_dims) if extent == 1)


def identity_literal(dtype: dtypes.typeclass, redtype: dtypes.ReductionType) -> str:
    """The C literal of the identity of ``redtype`` over ``dtype``. Integers stay integers: routing a 64-bit extreme
    (a Min identity of INT64_MAX) through ``float`` rounds to 2**63 and overflows the cast."""
    identity = dtypes.reduction_identity(dtype, redtype)
    ctype = dtype.ctype
    if np.issubdtype(dtype.type, np.integer):
        return f"{ctype}({int(identity)})"
    if np.issubdtype(dtype.type, np.complexfloating):
        # Both parts: ``float()`` of a complex identity drops the imaginary part and warns
        return f"{ctype}({complex(identity).real!r}, {complex(identity).imag!r})"
    return f"{ctype}({float(identity)!r})"


def is_scatter(state: SDFGState, scope_entry: nodes.MapEntry, memlet: mmlt.Memlet, block_dims) -> bool:
    """Whether the write ``memlet`` into the exit of the thread-block map ``scope_entry`` lands on elements the threads
    of one block pick differently (an indirect or dynamic subset, or one indexed by something the scope defines), as
    opposed to one block-invariant run the code generator folds by a tree reduction."""
    if memlet.dynamic or indirect_write(memlet):
        return True
    outer = OrderedSet(map(str, state.symbols_defined_at(scope_entry))) - OrderedSet(scope_entry.map.params)
    outer |= block_invariant_params(scope_entry, tuple(block_dims))
    return any(str(sym) not in outer for sym in memlet.subset.free_symbols)


def packed(desc) -> bool:
    """Whether ``desc`` is one contiguous run the copy can take the strides of."""
    return desc.is_packed_c_strides() or desc.is_packed_fortran_strides()


def fixed_size(sdfg: SDFG, desc) -> int | None:
    """``desc.total_size`` when it is a compile-time constant, else ``None``."""
    size = desc.total_size
    return None if symbolic.issymbolic(size, sdfg.constants) else int(size)


def fits_shared(sdfg: SDFG, desc) -> bool:
    """Whether a block-private copy of ``desc`` can live in shared memory: it is at most ``SHARED_PRIVATE_ELEMENTS``
    elements, or of a symbolic size checked against that capacity at run time."""
    shared = scatter_privatization.SHARED_PRIVATE_ELEMENTS
    size = fixed_size(sdfg, desc)
    return shared > 0 and (size is None or size <= shared)


def block_private_target(sdfg: SDFG, state: SDFGState, scope_entry: nodes.MapEntry, name: str, desc) -> bool:
    """Whether the scatter WCR target ``name`` of ``scope_entry`` can be privatized per block: an array with no start
    offset (a copy of ``total_size`` elements addressed by its strides), of a size the scope knows and no enclosing
    map's range grows with (:func:`~dace.transformation.passes.analysis.scatter_privatization.accumulator_scales_with_map`),
    which the scope only reduces into with one operator and does not read, and which a nested SDFG in the scope only
    reduces into with that operator as a whole (it is handed the copy). Not in standalone CPF."""
    if cpf_lowering.standalone() or not plain_array(desc):
        return False

    # A copy sized by the iteration space costs every block as much as the whole kernel does
    scope = scope_entry
    while scope is not None:
        if accumulator_scales_with_map(desc, scope):
            return False
        scope = state.entry_node(scope)
    writes = [e for e in state.in_edges(state.exit_node(scope_entry)) if e.data.data == name]
    if not writes or writes[0].data.wcr is None:
        return False
    # Folding into one element of a larger array, the same for every iteration (VT's vcflmax[jb]), scatters nothing:
    # a copy would move the whole array per block. An element the map's parameters pick (s[j]) is a scatter
    params = OrderedSet(scope_entry.map.params)
    if desc.total_size != 1 and all(
        e.data.subset.num_elements() == 1 and not params & OrderedSet(str(free) for free in e.data.subset.free_symbols)
        for e in writes
    ):
        return False
    redtype = operations.detect_reduction_type(writes[0].data.wcr)
    if any(e.data.wcr is None or operations.detect_reduction_type(e.data.wcr) != redtype for e in writes):
        return False
    if map_reads_accumulator(state, scope_entry, name):
        return False
    scope = state.scope_subgraph(scope_entry)
    if symbolic.issymbolic(desc.total_size, sdfg.constants):
        # The symbols a kernel receives: a shape symbol nothing in the scope uses is not among them
        if not OrderedSet(str(sym) for sym in desc.total_size.free_symbols) <= OrderedSet(scope.arglist()):
            return False
    # A nested SDFG writing the target is handed the block's copy whole, so it must address the whole array and
    # only reduce into it, with the same operator
    for node in scope.nodes():
        if isinstance(node, nodes.NestedSDFG):
            for edge in state.out_edges(node):
                if edge.data.data != name:
                    continue
                if edge.data.subset != subsets.Range.from_array(desc):
                    return False
                analysis = rpsr.ScatterAnalysis(state, scope_entry, name, redtype)
                try:
                    for unused_site in analysis.paths([], state, node, edge.src_conn, desc):
                        pass
                except rpsr.Refuse:
                    return False
    return True
