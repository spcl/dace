# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""GPU thread-block tree reductions and block-private scatter copies, shared by both CUDA code generators."""

import numpy as np
from ordered_set import OrderedSet

from dace import cpf_lowering, data, dtypes, subsets, symbolic
from dace import memlet as mmlt
from dace.codegen.common import cuda_emits_tree_reductions, sym2cpp
from dace.codegen.targets import cpp
from dace.frontend import operations
from dace.sdfg import SDFG, SDFGState, nodes
from dace.transformation.passes import privatize_scatter_reduction
from dace.transformation.passes.cpu_specialization import range_privatize_scatter_reductions as rpsr
from dace.transformation.passes.privatize_scatter_reduction import accumulator_scales_with_map

#: ReductionType -> OpenMP ``reduction(op:var)`` clause operator. Only the
#: ops OpenMP's reduction clause natively supports are listed. ``Custom`` and
#: ``Sub`` / ``Div`` fall through to the atomic emission path.
REDUCTION_TO_OMP_OP = {
    dtypes.ReductionType.Sum: "+",
    dtypes.ReductionType.Product: "*",
    dtypes.ReductionType.Min: "min",
    dtypes.ReductionType.Max: "max",
    dtypes.ReductionType.Logical_And: "&&",
    dtypes.ReductionType.Logical_Or: "||",
    dtypes.ReductionType.Bitwise_And: "&",
    dtypes.ReductionType.Bitwise_Or: "|",
    dtypes.ReductionType.Bitwise_Xor: "^",
}


def contiguous_span(subset, strides):
    """``(start, length)`` of ``subset`` in the flat element order of an array of ``strides``, when it is one
    contiguous run: a single index on every dimension but the last, a unit-step range on the last at unit stride;
    else ``None``. ``length`` is symbolic where the range is."""
    if subset is None or len(subset.ranges) != len(strides) or subset.ranges[-1][2] != 1:
        return None
    if len(subset.ranges) > 1 and (strides[-1] != 1 or any(r[0] != r[1] for r in subset.ranges[:-1])):
        return None
    start = sum(r[0] * stride for r, stride in zip(subset.ranges, strides))
    return start, subset.ranges[-1][1] - subset.ranges[-1][0] + 1


def gpu_block_reduction_write_slot(subset, base, length, strides=(1,)):
    """Register-partial slot for a write to a GPU thread-block tree-reduction accumulator of ``strides``: its flat
    offset from the accumulator's ``base``, or ``None`` when it is not one element of the ``length`` slots."""
    span = contiguous_span(subset, strides)
    if span is None:
        return None
    offset = span[0] - base
    if not symbolic.issymbolic(offset):
        if int(offset) < 0 or int(offset) >= length:
            return None
    return offset


def block_invariant_params(scope_entry: nodes.MapEntry, block_dims: tuple[int, int, int]) -> set[str]:
    """The parameters of a kernel map every thread of one block shares: those whose thread-block extent is 1 (the
    last parameter runs along ``x``, the one before along ``y``, then ``z``), each the block's base. A map of more
    parameters, folded onto the three axes, has none."""
    params = scope_entry.map.params
    if len(params) > 3:
        return set()
    return {param for param, extent in zip(reversed(params), block_dims) if extent == 1}


def union_of_spans(edges: list, strides, base, redtype, invariant: set[str]) -> tuple | None:
    """``(start, length)`` of the run covering every span ``edges`` write, each a contiguous, block-invariant run of
    ``redtype`` a constant number of elements from ``base``; ``None`` if any is not."""
    low = high = None
    for edge in edges:
        span = contiguous_span(edge.data.subset, strides)
        if (
            span is None
            or edge.data.dynamic
            or operations.detect_reduction_type(edge.data.wcr) != redtype
            or any(str(sym) not in invariant for sym in edge.data.subset.free_symbols)
        ):
            return None
        offset = symbolic.simplify(span[0] - base)
        if symbolic.issymbolic(offset) or symbolic.issymbolic(span[1]):
            return None
        low = int(offset) if low is None else min(low, int(offset))
        high = int(offset + span[1]) if high is None else max(high, int(offset + span[1]))
    return base + low, high - low


def collect_gpu_block_reductions(sdfg: SDFG, state: SDFGState, scope_entry: nodes.MapEntry, block_dims, frame) -> list:
    """Scalar/array map-exit WCR accumulators under ``scope_entry`` that fold via ``gpucub::BlockReduce``
    + one atomic per block -- the GPU mirror of an OpenMP ``reduction(op:var)`` clause. Shared by both
    the legacy and the experimental CUDA code generators so the two emit one tree reduction. None where
    :func:`~dace.codegen.common.cuda_emits_tree_reductions` is off.

    Each thread accumulates into a private register partial and cub folds the partials, so thread 0
    commits a single atomic (versus one contended atomic per thread). A scalar accumulator is one slot
    (``m == 1``); a length-``m`` reduced subset is folded element-wise by the drain loop.

    The guard is deliberately narrow: a single, block-invariant, compile-time-length 1-D span (one indexed by a
    parameter the threads of a block vary is a scatter, not a reduction), a scalar (non-vector) built-in op with a
    known identity element, and compile-time-constant block dimensions (cub templates on them). Anything
    else keeps the per-thread atomic fallback.

    :return: one field dict per qualifying accumulator, consumed by :func:`register_gpu_block_reduction`
             and :func:`drain_gpu_block_reduction`.
    """
    out: list = []
    if not cuda_emits_tree_reductions():
        return out
    try:
        map_exit = state.exit_node(scope_entry)
    except (KeyError, StopIteration):
        return out
    # gpucub::BlockReduce templates on the block dimensions, which must be compile-time constants.
    if any(symbolic.issymbolic(b, sdfg.constants) for b in block_dims):
        return out
    # cub reduces over the whole block and must be told each dimension; the 1-D BlockReduce<T, N> form
    # mis-maps threads whenever the block is 2-D/3-D (it assumes threadIdx.y == threadIdx.z == 0).
    block_x, block_y, block_z = (int(block_dims[0]), int(block_dims[1]), int(block_dims[2]))
    map_params = set(scope_entry.map.params)
    outer_symbols: set[str] | None = None
    seen_targets: set[str] = set()
    # Every WCR edge into one accumulator: the components of one row (``f[i, 0]``, ``f[i, 1]``, ``f[i, 2]``) are one
    # register partial spanning them all
    wcr_edges: dict[str, list] = {}
    for iedge in state.in_edges(map_exit):
        if iedge.data is not None and iedge.data.wcr is not None:
            wcr_edges.setdefault(iedge.data.data, []).append(iedge)
    for i, iedge in enumerate(state.in_edges(map_exit)):
        if iedge.data is None or iedge.data.wcr is None:
            continue
        acc_desc = sdfg.arrays.get(iedge.data.data)
        subset = iedge.data.subset
        if acc_desc is None or iedge.data.data in seen_targets or subset is None:
            continue
        # cub, the identity literal and ``_wcr_fixed::reduce_atomic`` all want a scalar ctype.
        if isinstance(acc_desc.dtype, dtypes.vector):
            continue
        redtype = operations.detect_reduction_type(iedge.data.wcr)
        identity = dtypes.reduction_identity(acc_desc.dtype, redtype)
        if redtype == dtypes.ReductionType.Custom or identity is None:
            continue  # only built-in ops with a known identity element
        # Block-invariant target: indexed by nothing this scope defines (its parameters, a value read inside it)
        # but the parameters every thread of one block shares
        if outer_symbols is None:
            outer_symbols = set(map(str, frame.symbols_defined_at(state, scope_entry))) - map_params
            outer_symbols |= block_invariant_params(scope_entry, (block_x, block_y, block_z))
        shared = (
            iedge.data.dynamic
            or any(str(s) not in outer_symbols for s in subset.free_symbols)
            or indirect_write(iedge.data)
        )
        if shared:
            # A scatter: privatized per block, in shared memory or in the block's slice of a global buffer. The
            # copy spans ``total_size`` elements and is drained as one flat run, so only a packed accumulator
            # maps onto it; a strided one (a view ``y[:, i, j, :]``) keeps the per-thread atomics.
            if not (acc_desc.is_packed_c_strides() or acc_desc.is_packed_fortran_strides()):
                continue
            copies = block_private_capacities(sdfg, state, scope_entry, iedge.data.data, acc_desc)
            if not copies:
                continue
            base = 0
            m = max(capacity for unused_buffer, capacity in copies)
            extent = sym2cpp(acc_desc.total_size)
        else:
            # One contiguous run of the accumulator: a 1-D span, or a row of a multi-dimensional one
            span = contiguous_span(subset, acc_desc.strides)
            if span is None:
                continue
            base, length = span
            try:
                m = int(length)
            except (TypeError, ValueError):
                continue  # symbolic length: cannot size the register partial / drain loop
            union = union_of_spans(wcr_edges[iedge.data.data], acc_desc.strides, base, redtype, outer_symbols)
            if union is not None:
                base, m = union
            extent = str(m)
        seen_targets.add(iedge.data.data)
        ctype = acc_desc.dtype.ctype
        partial = f"__bpart_{state.block_id}_{state.node_id(scope_entry)}_{i}"
        # Emit integers as integers: routing a 64-bit extreme (e.g. a Min identity of INT64_MAX)
        # through ``float`` rounds to 2**63 and overflows the cast.
        if np.issubdtype(acc_desc.dtype.type, np.integer):
            identity_literal = f"{ctype}({int(identity)})"
        elif np.issubdtype(acc_desc.dtype.type, np.complexfloating):
            # Emit both parts: ``float()`` of a complex identity drops the imaginary part and warns.
            identity_literal = f"{ctype}({complex(identity).real!r}, {complex(identity).imag!r})"
        else:
            identity_literal = f"{ctype}({float(identity)!r})"
        copies = block_private_copies(partial, ctype, extent, copies, sdfg, frame) if shared else []
        out.append(
            {
                "acc_ptr": cpp.ptr(iedge.data.data, acc_desc, sdfg, frame),
                "partial": partial,
                "ctype": ctype,
                "credtype": "dace::ReductionType::" + str(redtype).split(".")[-1],
                # Kept alongside the runtime's spelling of it because CPF has to write the same
                # operator without ``dace::_wcr_fixed``; Custom never reaches here (filtered above), so
                # standalone_wcr_expression always has a spelling for it.
                "redtype": redtype,
                "identity": identity_literal,
                "block_x": block_x,
                "block_y": block_y,
                "block_z": block_z,
                "m": m,
                "base": base,
                "data": iedge.data.data,
                "shared": shared,
                "extent": extent,
                # The block-private copies of a scatter target, each used while its run-time condition holds
                "copies": copies,
                "sdfg": sdfg,
            }
        )
    return out


def indirect_write(memlet: mmlt.Memlet) -> bool:
    """Whether ``memlet`` writes fewer elements than its subset spans, each chosen at run time (``out[ix] = v`` into
    ``h(1)[0:n]``): a scatter, even when no symbol of its subset varies."""
    try:
        return int(memlet.volume) < int(memlet.subset.num_elements())
    except (TypeError, ValueError):
        return False


#: The flat index of this block within the grid, and the number of blocks in it.
FLAT_BLOCK_ID = "(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z))"
GRID_BLOCKS = "(gridDim.x * gridDim.y * gridDim.z)"


def block_private_copies(partial: str, ctype: str, extent: str, capacities: list, sdfg: SDFG, frame) -> list[dict]:
    """One dict per block-private copy of :func:`block_private_capacities`: the C name ``copy`` of its first element,
    its declaration ``decl``, and the uniform flag ``on`` (``None``: always) under which the block uses it, true at
    most for one copy. A symbolic ``extent`` must fit the capacity; a global slice also needs its block to have one."""
    copies = []
    for buffer, m in capacities:
        conditions = [f"!{c['on']}" for c in copies]
        if extent != str(m):
            conditions.append(f"({extent} <= {m})")
        if buffer is None:
            copy, decl = partial, f"__shared__ {ctype} {partial}[{m}];"
        else:
            desc = sdfg.arrays[buffer]
            conditions.append(f"({GRID_BLOCKS} <= {sym2cpp(desc.shape[0])})")
            copy = f"{partial}_g"
            decl = f"{ctype} * const {copy} = {cpp.ptr(buffer, desc, sdfg, frame)} + (size_t)({FLAT_BLOCK_ID}) * {m};"
        on = f"{copy}_on" if conditions else None
        if on is not None:
            decl += f"\nconst bool {on} = {' && '.join(conditions)};"
        copies.append({"copy": copy, "decl": decl, "on": on})
        if on is None:
            break
    return copies


def block_private_select(copies: list[dict], pick, fallback) -> str:
    """The C expression ``pick(copy)`` of the copy the block uses, ``fallback()`` when it uses none."""
    *conditional, last = copies
    expr = pick(last) if last["on"] is None else f"(({last['on']}) ? ({pick(last)}) : ({fallback()}))"
    for c in reversed(conditional):
        expr = f"(({c['on']}) ? ({pick(c)}) : ({expr}))"
    return expr


def block_private_capacities(
    sdfg: SDFG, state: SDFGState, scope_entry: nodes.MapEntry, name: str, desc
) -> list[tuple[str | None, int]]:
    """The block-private copies the scatter WCR target ``name`` of ``scope_entry`` folds into, in the order a block
    tries them at run time: ``(None, m)`` for an ``m``-element copy in shared memory, ``(buffer, m)`` for the block's
    ``m``-element slice of the global ``[blocks, m]`` ``buffer`` that
    :class:`~dace.transformation.passes.gpu_specialization.privatize_scatter_per_block.PrivatizeScatterPerBlock` named
    for it on the map. A symbolic size gets every capacity and uses the first it fits at run time. Empty when the
    target cannot be privatized (:func:`block_private_target`)."""
    if not block_private_target(sdfg, state, scope_entry, name, desc):
        return []
    size = desc.total_size
    fixed = not symbolic.issymbolic(size, sdfg.constants)
    copies = []
    shared = privatize_scatter_reduction.SHARED_PRIVATE_ELEMENTS
    if shared > 0 and not (fixed and int(size) > shared):
        copies.append((None, int(size) if fixed else shared))
        if fixed:
            return copies
    buffer = scope_entry.map.gpu_block_private.get(name)
    if buffer is not None and buffer in sdfg.arrays:
        copies.append((buffer, int(sdfg.arrays[buffer].shape[1])))
    return copies


def shared_scatter_target(sdfg: SDFG, state: SDFGState, scope_entry: nodes.MapEntry, name: str, desc) -> bool:
    """Whether the scatter WCR target ``name`` of ``scope_entry`` is privatized per block in shared memory: a
    :func:`block_private_target` of at most ``SHARED_PRIVATE_ELEMENTS`` elements, or of a symbolic
    size checked against that capacity at run time."""
    return any(
        buffer is None for buffer, unused_capacity in block_private_capacities(sdfg, state, scope_entry, name, desc)
    )


def block_private_target(sdfg: SDFG, state: SDFGState, scope_entry: nodes.MapEntry, name: str, desc) -> bool:
    """Whether the scatter WCR target ``name`` of ``scope_entry`` can be privatized per block: an array with no start
    offset (a copy of ``total_size`` elements addressed by its strides), of a size the scope knows and no enclosing
    map's range grows with (:func:`~dace.transformation.passes.privatize_scatter_reduction.accumulator_scales_with_map`),
    which the scope only reduces into with one operator and does not read, and which a nested SDFG in the scope only
    reduces into with that operator as a whole (it is handed the copy). Not in standalone CPF."""
    if cpf_lowering.standalone() or type(desc) is not data.Array or desc.start_offset != 0:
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
    if any(e.data.data == name for e in state.in_edges(scope_entry) if not e.data.is_empty()):
        return False
    scope = state.scope_subgraph(scope_entry)
    if symbolic.issymbolic(desc.total_size, sdfg.constants):
        # The symbols a kernel receives: a shape symbol nothing in the scope uses is not among them
        if not {str(sym) for sym in desc.total_size.free_symbols} <= set(scope.arglist()):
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


def register_gpu_block_reduction(red: dict, covered: dict) -> str:
    """Declare the per-thread register partial and identity-init it, and mark the accumulator
    ``covered`` so :meth:`~dace.codegen.targets.experimental_cpu.ExperimentalCPUCodeGen.write_and_resolve_expr` redirects its per-thread WCR writes into
    the partial instead of emitting an atomic. Emit the returned C before the bounds guard so
    out-of-range threads still carry the identity into the barrier fold. Caveman: make partial, mark it.
    """
    covered[red["data"]] = {
        "partial": red["partial"],
        "credtype": red["credtype"],
        "ctype": red["ctype"],
        "base": red["base"],
        "m": red["m"],
        "shared": red["shared"],
        "copies": red["copies"],
        "sdfg": red["sdfg"],
    }
    if red["shared"]:
        # One copy per block, initialized by the block's threads together; the flags choosing it are uniform
        return "\n".join(
            [c["decl"] for c in red["copies"]]
            + [
                for_block_copy(
                    c, f"for (int __bi = {FLAT_THREAD_ID}; __bi < {red['extent']}; __bi += {block_threads(red)})"
                )
                + f" {c['copy']}[__bi] = {red['identity']};"
                for c in red["copies"]
            ]
            + ["__syncthreads();"]
        )
    return (
        f"{red['ctype']} {red['partial']}[{red['m']}];\n"
        f"for (int __bi = 0; __bi < {red['m']}; ++__bi) {red['partial']}[__bi] = {red['identity']};"
    )


def for_block_copy(copy: dict, loop: str) -> str:
    """``loop`` over the elements of the block-private ``copy``, run only when the block uses that copy."""
    return loop if copy["on"] is None else f"if ({copy['on']}) {loop}"


#: The flat thread index within a block.
FLAT_THREAD_ID = "(threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z))"


def block_threads(red: dict) -> int:
    return red["block_x"] * red["block_y"] * red["block_z"]


def standalone_wcr_expression(
    redtype, lhs: str, rhs: str, types: tuple[str | None, str | None] | None = None
) -> str | None:
    """The CPF expression combining ``lhs`` and ``rhs`` under ``redtype``, or ``None``.

    ``None`` means the resolution has no fixed operator spelling -- it is ``Custom``, or one no
    dialect covers -- and the caller decides between unparsing the SDFG's own lambda and refusing.

    ``Exchange`` and ``Logical_Xor`` are here rather than in :data:`REDUCTION_TO_OMP_OP` because no
    OpenMP clause spells either; both are still a plain expression in every dialect, and both match
    the runtime functor exactly (``reduction.h``: Logical_Xor is ``a != b``, Exchange is ``b``).

    :param lhs: the accumulator operand, spelled as the caller wants to read it. Not parenthesized
                here -- the caller passes a primary expression, and adding parentheses would change
                text the emission tests pin.
    :param rhs: the incoming value.
    :param types: the dace type names of ``lhs`` and ``rhs``. The C dialect has no ``std::min`` and
                  names its typed helper after them (``cpf_lowering.c_minmax_call``); C++ never reads them.
    """
    if redtype is dtypes.ReductionType.Exchange:
        return f"({rhs})"
    if redtype is dtypes.ReductionType.Logical_Xor:
        return f"({lhs} != ({rhs}))"
    operator = REDUCTION_TO_OMP_OP.get(redtype)
    if operator in ("+", "*", "&", "|", "^", "&&", "||"):
        return f"{lhs} {operator} ({rhs})"
    if operator in ("min", "max"):
        if cpf_lowering.standalone_c():
            return cpf_lowering.c_minmax_call(f"cpf_{operator}", (lhs, rhs), types)
        return f"std::{operator}({lhs}, {rhs})"
    return None


def standalone_gpu_atomic(operator: str, ptr: str, value: str, redtype, ctype: str) -> str:
    """One atomic read-modify-write on the device, in CPF's own spelling.

    ``cpf_gpu_atomic`` comes from :data:`~dace.cpf_lowering.HIP_DEVICE_BLOCKS` and takes the
    combination as a functor, so ONE helper covers every reduction an SDFG can carry -- HIP itself
    spells only a few operator/type pairs as an intrinsic. A complex element is two words wide, which
    no compare-and-swap covers; its sum is the sum of its parts, so that one takes
    ``cpf_gpu_atomic_add_complex``, and any other complex resolution is refused.

    :param operator: the binary functor, from :meth:`~dace.codegen.targets.experimental_cpu.ExperimentalCPUCodeGen.standalone_wcr_operator`.
    :param ptr: the pointer expression for the accumulated element.
    :param value: the value to fold in.
    :param redtype: the detected reduction type.
    :param ctype: the accumulated element's C type.
    :raises NotImplementedError: for a complex resolution other than a sum.
    """
    if "complex" in ctype:
        if redtype is not dtypes.ReductionType.Sum:
            raise NotImplementedError(f"CPF has no device atomic for a complex {redtype.name} accumulation")
        return f"cpf_gpu_atomic_add_complex({ptr}, {value})"
    return f"cpf_gpu_atomic({ptr}, {value}, {operator})"


def drain_gpu_block_reduction(red: dict, idstr: str, covered: dict) -> str:
    """For each of the ``m`` reduced elements, ``gpucub::BlockReduce`` over each thread's register partial,
    then ONE atomic from thread 0 into that accumulator element (``reduce_atomic`` against the runtime,
    ``cpf_gpu_atomic`` standalone); then un-cover it. Emit the
    returned C after the bounds guard closes so every thread reaches the barrier-using cub call; the
    ``__syncthreads`` between iterations lets the single shared ``TempStorage`` be reused. Caveman: fold
    block, one atomic.
    """
    covered.pop(red["data"], None)
    base_cpp = sym2cpp(red["base"])
    if red["shared"]:
        # After the block's last update of its copy: each element commits with one global atomic
        loop = f"for (int __bk_{idstr} = {FLAT_THREAD_ID}; __bk_{idstr} < {red['extent']}; __bk_{idstr} += {block_threads(red)})"
        commits = [
            for_block_copy(c, loop) + f" dace::wcr_fixed<{red['credtype']}, {red['ctype']}>::reduce_atomic("
            f"{red['acc_ptr']} + __bk_{idstr}, {c['copy']}[__bk_{idstr}]);"
            for c in red["copies"]
        ]
        return "{\n__syncthreads();\n" + "\n".join(commits) + "\n}"
    if cpf_lowering.standalone():
        # Same fold, none of the runtime: the reduction functor becomes a lambda, and the one atomic
        # per block becomes the preamble's CAS loop, which covers every operator rather than the few
        # HIP spells as an intrinsic. ``gpucub`` is aliased to hipcub by HIP_DEVICE_BLOCKS, as
        # ``gpucub.cuh`` aliases it in an ordinary build.
        operator = "[] (const {ctype} &__cpf_acc, const {ctype} &__cpf_val) {{ return {expression}; }}".format(
            ctype=red["ctype"], expression=standalone_wcr_expression(red["redtype"], "__cpf_acc", "__cpf_val")
        )
        fold, commit = (
            operator,
            standalone_gpu_atomic(
                operator,
                "{acc_ptr} + (({base_cpp}) + __bk_{id})".format(id=idstr, base_cpp=base_cpp, **red),
                f"__bres_{idstr}",
                red["redtype"],
                red["ctype"],
            ),
        )
    else:
        functor = "dace::_wcr_fixed<{credtype}, {ctype}>".format(**red)
        fold = f"{functor}()"
        commit = "{functor}::reduce_atomic({acc_ptr} + (({base_cpp}) + __bk_{id}), __bres_{id})".format(
            id=idstr, functor=functor, base_cpp=base_cpp, **red
        )
    return (
        "{{\n"
        "typedef gpucub::BlockReduce<{ctype}, {block_x}, gpucub::BLOCK_REDUCE_WARP_REDUCTIONS, "
        "{block_y}, {block_z}> "
        "__brt_{id};\n"
        "__shared__ typename __brt_{id}::TempStorage __brs_{id};\n"
        "for (int __bk_{id} = 0; __bk_{id} < {m}; ++__bk_{id}) {{\n"
        "    {ctype} __bres_{id} = __brt_{id}(__brs_{id}).Reduce({partial}[__bk_{id}], {fold});\n"
        "    if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {{\n"
        "        {commit};\n"
        "    }}\n"
        "    __syncthreads();\n"
        "}}\n"
        "}}".format(id=idstr, fold=fold, commit=commit, **red)
    )
