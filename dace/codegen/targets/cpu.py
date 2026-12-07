# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
import ast
import collections
import functools
import itertools
import re
import warnings
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import numpy as np

from dace import Config, cpf_lowering, data, dtypes, registry, subsets, symbolic
from dace import memlet as mmlt
from dace.codegen import compiler_family, cppunparse
from dace.codegen import exceptions as cgx
from dace.codegen.common import (
    codeblock_to_cpp,
    emits_tree_reductions,
    sym2cpp,
    unparse_interstate_edge,
    update_persistent_desc,
)
from dace.codegen.dispatcher import DefinedType, TargetDispatcher
from dace.codegen.prettycode import CodeIOStream
from dace.codegen.target import TargetCodeGenerator, make_absolute
from dace.codegen.targets import cpp
from dace.frontend import operations
from dace.ordered import OrderedSet
from dace.sdfg import (
    SDFG,
    NodeNotExpandedError,
    ScopeSubgraphView,
    dynamic_map_inputs,
    is_array_stream_view,
    nodes,
    scope_contains_scope,
)
from dace.sdfg import utils as sdutils
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.scope import is_devicelevel_gpu, is_in_scope
from dace.sdfg.state import ControlFlowRegion, LoopRegion, SDFGState, StateSubgraphView
from dace.sdfg.validation import validate_memlet_data
from dace.transformation.passes.analysis.loop_analysis import counter_used_outside_loop, symbol_use_sites
from dace.transformation.passes.cpu_specialization import range_privatize_scatter_reductions as rpsr

if TYPE_CHECKING:
    from dace.codegen.targets.cuda import CUDACodeGen
    from dace.codegen.targets.experimental_cuda import ExperimentalCUDACodeGen
    from dace.codegen.targets.framecode import DaCeCodeGenerator


def pointee(ptr: str) -> str:
    """The lvalue ``*(ptr)`` names; a standalone unit spells it as its reads do: ``x`` for ``&x``, ``p[0]`` for ``p``
    and ``p[e]`` for ``p + e``."""
    if cpf_lowering.standalone():
        scalar = re.fullmatch(r"(&?)(\w+)", ptr)
        if scalar is not None:
            return scalar[2] if scalar[1] else f"{scalar[2]}[0]"
        element = re.fullmatch(r"(\w+) \+ (.+)", ptr)
        depths = list(itertools.accumulate({"(": 1, ")": -1}.get(char, 0) for char in element[2])) if element else []
        if element is not None and min(depths, default=0) >= 0 and depths[-1] == 0:
            index = element[2]
            group = index.startswith("(") and index.endswith(")") and 0 not in depths[:-1]
            return f"{element[1]}[{index[1:-1] if group else index}]"
    return f"*({ptr})"


def file_scope_constants(nested: SDFG) -> list[str]:
    """The constants of ``nested`` equal to the root SDFG's constant of the same name, which the unit declares once at
    file scope."""
    root = nested.root_sdfg.constants_prop
    return [
        name
        for name, (desc, value) in nested.constants_prop.items()
        if name in root and same_constant(root[name], (desc, value))
    ]


def same_constant(first: tuple[data.Data, object], second: tuple[data.Data, object]) -> bool:
    """Whether two constants print the same ``constexpr``: kind, element type, shape and value. Other descriptor
    properties, such as ``transient`` or the storage, do not reach it."""
    (one, one_value), (other, other_value) = first, second
    if type(one) is not type(other) or one.dtype != other.dtype or tuple(one.shape) != tuple(other.shape):
        return False
    return bool(np.array_equal(np.asarray(one_value), np.asarray(other_value)))


def register_array_on_stack(sdfg: SDFG, nodedesc: data.Data, arrsize, lifetime, declared: bool) -> bool:
    """Whether a register array is declared on the stack rather than allocated on the heap. Under
    ``StorageType.Register(force=True)`` every size is, a symbolic one as a variable-length array; otherwise a
    constant size is up to ``compiler.max_stack_array_size`` bytes and a symbolic one never is. A VLA dies with
    its block, so a lifetime that outlives the block keeps the heap; a split declare/allocate is no VLA either:
    ``declare_array`` has already emitted the pointer at SDFG scope, and a VLA would shadow it. Allocation and
    deallocation both ask here so they cannot disagree.
    """
    if nodedesc.storage != dtypes.StorageType.Register:
        return False
    force = nodedesc.storage.force
    if symbolic.issymbolic(arrsize, sdfg.constants):
        return (
            force
            and not declared
            and lifetime
            in (dtypes.AllocationLifetime.Scope, dtypes.AllocationLifetime.State, dtypes.AllocationLifetime.SDFG)
        )
    if force or isinstance(nodedesc.dtype, dtypes.opaque):
        return True
    if isinstance(arrsize, symbolic.sympy.Basic):
        # By name: the constant's symbol may have another dtype than the one in the shape.
        arrsize = arrsize.subs({sym: sdfg.constants[sym.name] for sym in arrsize.free_symbols})
    return int(arrsize) * nodedesc.dtype.bytes <= Config.get("compiler", "max_stack_array_size")


def restrict_qualifier(desc: data.Data, ctype: str) -> str:
    """``__restrict__ `` for a pointer no other name in the same scope reaches, otherwise ``''``.

    ``may_alias`` marks a descriptor deliberately reachable through a second pointer, so qualifying it promises the
    compiler something the SDFG denies. An opaque handle is not a pointer type to qualify: ``MPI_Comm`` is a struct
    pointer under OpenMPI but an int under MPICH, where the qualifier does not compile. A ctype that already carries
    the qualifier must not get a second one.
    """
    if "__restrict__" in ctype or isinstance(desc.dtype, dtypes.opaque):
        return ""
    if isinstance(desc, data.Array) and desc.may_alias:
        return ""
    return "__restrict__ "


def use_aligned_operator_new(desc: data.Data) -> bool:
    """Whether heap arrays are allocated with aligned ``operator new``.

    The function considers the selected C++ standard and the `alignment` property
    of the data descriptor.
    """
    try:
        if int(Config.get("compiler", "cpp_standard")) < 17:
            return False  # Aligned `new` not supported by the standard.
        if desc.alignment >= 0:
            return True  # Alignment requested either default (0) or concrete value
        return False
    except ValueError:
        return False  # Unknown standard version


def aligned_new_value(desc: data.Data) -> int:
    """Alignment an aligned ``operator new[]`` must request for ``desc``. 0 means "unspecified",
    which still gets the 64-byte default the old ``DACE_ALIGN(64)`` attribute asked for."""
    return 64 if desc.alignment == 0 else desc.alignment


def register_align_attribute(desc: data.Data) -> str:
    """``"  DACE_ALIGN(n)"`` for a Register declaration, or ``""`` when the descriptor asks for none.

    Unlike the heap path, 0 means NO attribute rather than the old blanket 64. A register array is a
    local: over-aligning one costs stack frame for nothing (measured on an sm_89 fp16 tile that
    spills -- 112 B of frame at ``__align__(64)`` against 16 B at 16 or natural, same register
    count), and only a consumer that reinterpret-casts the tile to a wider type actually needs a
    guarantee. That consumer is the vectorizer, which now sets the alignment it needs on the
    descriptor -- so the number travels with the data instead of being assumed here.
    """
    return f"  DACE_ALIGN({desc.alignment})" if desc.alignment > 0 else ""


def standalone_integer_dtype(dtype: dtypes.typeclass) -> dtypes.typeclass:
    """``dtype`` as CPF declares a symbol or induction variable of it: a signed integer widens to ``int64``,
    the width of every index and ``_size`` helper beside it, so no call or comparison narrows."""
    if cpf_lowering.standalone() and dtype in (dtypes.int8, dtypes.int16, dtypes.int32, dtypes.int64):
        return dtypes.int64
    return dtype


def counter_init_assigns_only(loop: LoopRegion) -> bool:
    """Whether ``loop``'s init statement is exactly ``<loop_variable> = <expr>``, the one shape a
    declared-in-place counter can be spelled as (``T i = <expr>``). Any other init (a tuple target, a
    compound statement, an augmented assignment, or one that initialises a DIFFERENT name) has no such
    spelling, so the counter keeps its hoisted declaration."""
    code = loop.init_statement.code
    if not isinstance(code, list) or len(code) != 1:
        return False
    stmt = code[0]
    return (
        isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
        and stmt.targets[0].id == loop.loop_variable
    )


@dataclass(slots=True)
class LoopCounterIndex:
    """What the loop-local counter gates read off one SDFG, for a run of queries the SDFG is not mutated
    during. ``owners`` maps a counter name to its LoopRegions (with an init statement) in region order;
    the symbol use-site index is built on the first query that gets past the cheap gates."""

    sdfg: SDFG
    owners: dict[str, list[LoopRegion]]
    use_sites: dict[str, set[int]] | None = None
    descriptor_symbols: set[str] | None = None


def loop_counter_index(sdfg: SDFG) -> LoopCounterIndex:
    """One region walk of ``sdfg`` answering "which LoopRegions own this counter" for every name."""
    owners: dict[str, list[LoopRegion]] = {}
    for cfr in sdfg.all_control_flow_regions():
        if isinstance(cfr, LoopRegion) and cfr.init_statement is not None:
            owners.setdefault(cfr.loop_variable, []).append(cfr)
    return LoopCounterIndex(sdfg, owners)


def loop_local_counter_loop(name: str, index: LoopCounterIndex) -> LoopRegion | None:
    """The loop whose ``for``-init clause may declare counter ``name``, or ``None`` when no single loop owns it, the
    loop is inverted, its init is not a plain assignment, or the counter is used outside the loop."""
    owners = index.owners.get(name, ())
    if len(owners) != 1:
        return None
    loop = owners[0]
    if loop.inverted or not counter_init_assigns_only(loop):
        return None
    if index.use_sites is None or index.descriptor_symbols is None:
        index.use_sites, index.descriptor_symbols = symbol_use_sites(index.sdfg)
    if counter_used_outside_loop(name, loop, index.sdfg, index.use_sites, index.descriptor_symbols):
        return None
    return loop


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
    the legacy and the experimental CUDA code generators so the two emit one tree reduction.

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
            m = max(capacity for _buffer, capacity in copies)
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
_FLAT_BID = "(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z))"
_GRID_BLOCKS = "(gridDim.x * gridDim.y * gridDim.z)"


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
            conditions.append(f"({_GRID_BLOCKS} <= {sym2cpp(desc.shape[0])})")
            copy = f"{partial}_g"
            decl = f"{ctype} * const {copy} = {cpp.ptr(buffer, desc, sdfg, frame)} + (size_t)({_FLAT_BID}) * {m};"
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
    shared = Config.get("compiler", "cuda", "block_private_shared_elements")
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
    :func:`block_private_target` of at most ``compiler.cuda.block_private_shared_elements`` elements, or of a symbolic
    size checked against that capacity at run time."""
    return any(buffer is None for buffer, _m in block_private_capacities(sdfg, state, scope_entry, name, desc))


def block_private_target(sdfg: SDFG, state: SDFGState, scope_entry: nodes.MapEntry, name: str, desc) -> bool:
    """Whether the scatter WCR target ``name`` of ``scope_entry`` can be privatized per block: an array with no start
    offset (a copy of ``total_size`` elements addressed by its strides), of a size the scope knows and no enclosing
    map's range grows with (:func:`~dace.transformation.passes.privatize_scatter_reduction.accumulator_scales_with_map`),
    which the scope only reduces into with one operator and does not read, and which a nested SDFG in the scope only
    reduces into with that operator as a whole (it is handed the copy). Not in standalone CPF."""
    if cpf_lowering.standalone() or type(desc) is not data.Array or desc.start_offset != 0:
        return False
    from dace.transformation.passes.privatize_scatter_reduction import accumulator_scales_with_map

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
                    for _site in analysis.paths([], state, node, edge.src_conn, desc):
                        pass
                except rpsr.Refuse:
                    return False
    return True


def register_gpu_block_reduction(red: dict, covered: dict) -> str:
    """Declare the per-thread register partial and identity-init it, and mark the accumulator
    ``covered`` so :meth:`CPUCodeGen.write_and_resolve_expr` redirects its per-thread WCR writes into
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
                _for_block_copy(
                    c, f"for (int __bi = {_FLAT_TID}; __bi < {red['extent']}; __bi += {_block_threads(red)})"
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


def _for_block_copy(copy: dict, loop: str) -> str:
    """``loop`` over the elements of the block-private ``copy``, run only when the block uses that copy."""
    return loop if copy["on"] is None else f"if ({copy['on']}) {loop}"


#: The flat thread index within a block.
_FLAT_TID = "(threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z))"


#: Element types an OpenMP ``reduction`` clause combines without a declared reduction.
SIMD_REDUCTION_TYPES = dtypes.INT_TYPES | {dtypes.bool_, dtypes.float32, dtypes.float64}


def _block_threads(red: dict) -> int:
    return red["block_x"] * red["block_y"] * red["block_z"]


#: A thread privatizes its rows while they number at most this many per update (``range_private.h``'s kRowsPerUpdate).
RANGE_PRIVATE_ROWS_PER_UPDATE = 6

#: ``(lowest, highest)`` of an integer element type, as ``<stdint.h>`` spells them in C and C++.
INTEGER_LIMITS = {
    dtypes.int8: ("INT8_MIN", "INT8_MAX"),
    dtypes.int16: ("INT16_MIN", "INT16_MAX"),
    dtypes.int32: ("INT32_MIN", "INT32_MAX"),
    dtypes.int64: ("INT64_MIN", "INT64_MAX"),
    dtypes.uint8: ("0", "UINT8_MAX"),
    dtypes.uint16: ("0", "UINT16_MAX"),
    dtypes.uint32: ("0", "UINT32_MAX"),
    dtypes.uint64: ("0", "UINT64_MAX"),
}


def range_private_identity(redtype: dtypes.ReductionType, dtype: dtypes.typeclass) -> str | None:
    """The C (and C++) value a standalone range-private row starts at under ``redtype``, or ``None``."""
    real = dtype in (dtypes.float32, dtypes.float64)
    if dtype not in INTEGER_LIMITS and not real and dtype != dtypes.bool_:
        return None
    if redtype in (
        dtypes.ReductionType.Sum,
        dtypes.ReductionType.Logical_Or,
        dtypes.ReductionType.Bitwise_Or,
        dtypes.ReductionType.Bitwise_Xor,
    ):
        return "0"
    if redtype in (dtypes.ReductionType.Product, dtypes.ReductionType.Logical_And):
        return "1"
    if redtype is dtypes.ReductionType.Bitwise_And and dtype in INTEGER_LIMITS:
        return f"({dtype.ctype})~({dtype.ctype})0"
    if redtype in (dtypes.ReductionType.Min, dtypes.ReductionType.Max) and dtype != dtypes.bool_:
        low, high = ("-INFINITY", "INFINITY") if real else INTEGER_LIMITS[dtype]
        return high if redtype is dtypes.ReductionType.Min else low
    return None


def node_is_range_private_cached(sdfg: SDFG, node: nodes.Node, stale: str | None) -> bool:
    """Whether ``node`` is a range-privatized map whose pre-pass a loop of ``sdfg`` leaves invariant, flagged by the
    transient scalar ``stale`` (``Persistent``, or ``SDFG`` where a CPF unit demoted it to one call)."""
    desc = sdfg.arrays.get(stale) if stale is not None else None
    return (
        isinstance(node, nodes.MapEntry)
        and node.map.omp_range_privatize
        and desc is not None
        and desc.transient
        and desc.lifetime in (dtypes.AllocationLifetime.Persistent, dtypes.AllocationLifetime.SDFG)
    )


def range_private_free(cache: str) -> str:
    """Frees a standalone range-private cache block ``cache`` (``NULL`` allowed): its private rows, then itself."""
    return (
        f"if ({cache}) {{ for (int64_t {cache}_i = 0; {cache}_i < {cache}[1]; ++{cache}_i) "
        f"free((void*)(intptr_t){cache}[{cache}[2] + {cache}_i]); free({cache}); {cache} = NULL; }}"
    )


def standalone_wcr_expression(
    redtype, lhs: str, rhs: str, types: tuple[str | None, str | None] | None = None
) -> str | None:
    """The CPF expression combining ``lhs`` and ``rhs`` under ``redtype``, or ``None``.

    ``None`` means the resolution has no fixed operator spelling -- it is ``Custom``, or one no
    dialect covers -- and the caller decides between unparsing the SDFG's own lambda and refusing.

    ``Exchange`` and ``Logical_Xor`` are here rather than in :data:`_REDUCTION_TO_OMP_OP` because no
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
    operator = _REDUCTION_TO_OMP_OP.get(redtype)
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

    :param operator: the binary functor, from :meth:`CPUCodeGen.standalone_wcr_operator`.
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
        loop = f"for (int __bk_{idstr} = {_FLAT_TID}; __bk_{idstr} < {red['extent']}; __bk_{idstr} += {_block_threads(red)})"
        commits = [
            _for_block_copy(c, loop) + f" dace::wcr_fixed<{red['credtype']}, {red['ctype']}>::reduce_atomic("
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


def replace_float_literals(expr: str) -> str:
    """
    Replace floating-point literals like 1.0, 2.000, 3., .5 with integer literals.
    Keeps integers untouched.
    """
    float_literal = re.compile(
        r"""
        (?<![\w.])           # no letter before (avoid matching struct.field)
        (                    # start capture group
            \d+\.\d*         # 1.0, 2.   , 3.
        | \d*\.\d+         # .5, 0.25
        )
        (?![\w.])            # no letter after
        """,
        re.VERBOSE,
    )

    def convert(m):
        val = float(m.group(0))
        return str(int(val))

    return float_literal.sub(convert, expr)


#: ReductionType -> OpenMP ``reduction(op:var)`` clause operator. Only the
#: ops OpenMP's reduction clause natively supports are listed. ``Custom`` and
#: ``Sub`` / ``Div`` fall through to the atomic emission path.
_REDUCTION_TO_OMP_OP = {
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

#: Complex element types an OpenMP array/scalar reduction can target -- only via a
#: ``#pragma omp declare reduction`` (OpenMP has no built-in reduction for complex).
_COMPLEX_TYPES = (dtypes.complex64, dtypes.complex128)


def array_reductions_enabled(sdfg: SDFG) -> bool:
    """Whether ``sdfg`` may emit OpenMP array-section and complex ``declare reduction`` clauses: its own
    ``openmp_array_reductions`` or its root's. ``canonicalize`` sets the flag on every SDFG it returns, but a
    nested SDFG made afterwards -- a loop ``finalize_for_target`` outlines, a library node it or codegen
    expands -- starts with the default, and reading only its own flag would send its accumulators to
    atomics."""
    return sdfg.openmp_array_reductions or sdfg.root_sdfg.openmp_array_reductions


def _contiguous_element_count(desc):
    """Element count if ``desc`` is a plain, 0-offset, C-contiguous ``Array`` buffer or ``ArrayView``.

    Only such a buffer can be reduced as one flat ``A[0:count]`` OpenMP array section:
    the section covers the whole allocation contiguously, so the runtime's per-thread
    private copy + final element-wise combine is a faithful whole-buffer reduction. A
    view is a pointer to its first element, so a contiguous one is reduced the same way
    (a ``pure`` Reduce accumulates through a view of its output element, tsvc s311).
    Returns ``None`` (caller falls back to atomics) for strided/padded layouts, other
    subclasses, or anything whose contiguity can't be proven. ``count`` may be symbolic.
    """
    # Exact types only -- other subclasses (Reference, Stream) are not plain buffers.
    if type(desc) not in (data.Array, data.ArrayView):
        return None
    acc = 1
    exp = []
    for s in reversed(list(desc.shape)):
        exp.append(acc)
        acc = acc * s
    if list(desc.strides) != list(reversed(exp)):
        return None
    # No allocation padding beyond the logical element count.
    try:
        # ``total_size`` is reassigned by passes from reparsed map extents while ``shape`` keeps the
        # declared assumptions, so one name reaches here as two sympy instances that never cancel.
        total, count = symbolic.equalize_symbols_across(desc.total_size, acc)
        if bool(symbolic.simplify(total - count) != 0):
            return None
    except TypeError:
        return None
    return acc


def written_span(desc: data.Array, subset: subsets.Subset | None, count):
    """Length of the flat section ``[0:length]`` covering ``subset`` in a C-contiguous ``desc``.

    Elements the body never writes keep their value (identity + combine), so the section only has
    to cover the subset. It starts at 0: GCC 16 drops a ``simd`` reduction over a section with a
    nonzero lower bound (``reduction(+:A[17:1])`` returns ``A`` unchanged, ``A[0:18]`` is right).
    No subset: the whole buffer.
    """
    if subset is None or subset.dims() != len(desc.strides):
        return count
    last = sum(high * stride for high, stride in zip(subset.max_element(), desc.strides))
    return symbolic.simplify(last + 1)


def omp_reduction_writes(sdfg: SDFG, state: SDFGState, map_entry: nodes.MapEntry, map_exit: nodes.MapExit):
    """The WCR writes through ``map_exit`` an OpenMP ``reduction(...)`` clause may take, as ``(edge into the exit,
    edge into the accumulator, accumulator descriptor, OpenMP operator)``: conditions (a)-(d) of
    :meth:`CPUCodeGen._collect_omp_reductions`, none of which depends on the name the accumulator is emitted as.
    """
    for iedge in state.in_edges(map_exit):
        if iedge.data is None or iedge.data.wcr is None:
            continue
        in_conn = iedge.dst_conn
        if not in_conn or not in_conn.startswith("IN_"):
            continue
        out_conn = "OUT_" + in_conn[3:]
        out_edges = [e for e in state.out_edges(map_exit) if e.src_conn == out_conn]
        if len(out_edges) != 1:
            continue
        oedge = out_edges[0]
        # A write marked non-atomic lands on elements no other iteration of this map writes (an injective
        # scatter, ``DecideCpuParallelAxes``): it needs no private copy
        if oedge.data.wcr_nonatomic:
            continue
        # Through the exits of enclosing sequential maps: a loop over a SMALL axis around this map
        # (``DecideCpuParallelAxes``) re-enters it per trip, and each trip is one reduction
        while (
            isinstance(oedge.dst, nodes.MapExit)
            and oedge.dst.map.schedule == dtypes.ScheduleType.Sequential
            and oedge.data.wcr is not None
        ):
            outer_conn = "OUT_" + oedge.dst_conn[3:]
            outer_edges = [e for e in state.out_edges(oedge.dst) if e.src_conn == outer_conn]
            if len(outer_edges) != 1:
                break
            oedge = outer_edges[0]
        if not isinstance(oedge.dst, nodes.AccessNode):
            continue
        desc = sdfg.arrays.get(oedge.dst.data)
        if desc is None:
            continue
        # A persistent accumulator is a state-struct member (``__state->x``), which is no ``reduction(...)``
        # lvalue: an array is named by a local pointer bound around the map (:meth:`_bind_reduction_aliases`) in
        # the clause and the body. A persistent scalar, and an External accumulator (the caller's), stay atomic.
        if desc.lifetime == dtypes.AllocationLifetime.External or (
            desc.lifetime == dtypes.AllocationLifetime.Persistent and not isinstance(desc, data.Array)
        ):
            continue
        # Loop-invariant subset (independent of THIS map's iter variables): the WCR
        # accumulates into the same region every iteration -- a genuine reduction over
        # this map. A param-dependent subset is a scatter, not a reduction: atomic path.
        if iedge.data.subset is not None:
            map_param_set = set(map_entry.map.params)
            if any(s in map_param_set for s in (str(x) for x in iedge.data.subset.free_symbols)):
                continue
        redtype = operations.detect_reduction_type(iedge.data.wcr)
        op_str = _REDUCTION_TO_OMP_OP.get(redtype)
        if op_str is None:
            continue
        # A reduction clause privatizes the target per thread, identity-initialized, for
        # the whole region. If the map body also READS the accumulator, those reads see
        # the private identity instead of the shared value -- silently wrong, and for a
        # Scalar exactly as for an array section. polybench ``trisolv``: the
        # forward-substitution map reduces into ``x[i]`` but also reads ``x[j]`` (j < i);
        # a whole-``x`` reduction makes every ``x[j]`` read ``0``, dropping the sum
        # (``x[i]=b[i]/L[i,i]``). A sound reduction is a WRITE-ONLY accumulate; if the
        # container is also read, fall through to the (correct, contended) atomic path.
        # EMPTY memlets are excluded: an empty edge orders the map after a producer and
        # reads nothing, so it cannot observe the privatized copy. Counting one as a read
        # costs the clause and drops the map onto the atomic path -- measured at 2662 ms
        # against 40 ms on tsvc s319, whose seed ``sum_val = 0`` is held in front of the
        # accumulating map by exactly such an edge.
        # A View accumulator privatizes the memory it views: a read of the viewed array counts too.
        viewed = sdutils.get_last_view_node(state, oedge.dst) if isinstance(desc, data.View) else None
        accumulator_names = {oedge.dst.data} | ({viewed.data} if viewed is not None else set())
        if any(
            isinstance(e.src, nodes.AccessNode)
            and e.src.data in accumulator_names
            and e.data is not None
            and not e.data.is_empty()
            for e in state.in_edges(map_entry)
        ):
            continue
        yield iedge, oedge, desc, op_str


def array_section(
    state: SDFGState,
    map_entry: nodes.MapEntry,
    iedge: MultiConnectorEdge[mmlt.Memlet],
    oedge: MultiConnectorEdge[mmlt.Memlet],
    desc: data.Data,
) -> tuple[symbolic.SymbolicType, symbolic.SymbolicType] | None:
    """``(element count, written span)`` of the OpenMP array section ``A[0:span]`` (``A[0:count]`` when the array
    is reduced through two spans) that reduces the write ``iedge`` of :func:`omp_reduction_writes` into ``desc``;
    ``None`` when the accumulator takes atomics instead."""
    count = _contiguous_element_count(desc)
    if count is None:
        return None
    length = written_span(desc, oedge.data.get_dst_subset(oedge, state), count)
    # A section sized by the iteration space costs every thread a copy of it (scatter_accum_dup's
    # ``bins[ip[i]] += src[i]``: 96 copies of ``LEN_1D`` doubles past any memory cap); atomics instead.
    if symbolic.symlist(length).keys() & map_entry.map.range.free_symbols:
        return None
    # A CPF unit's scatter (rows known only at run time) takes per-element atomics, not a whole-array
    # copy per thread; a complex element, which no one host atomic updates, keeps the clause
    if cpf_lowering.standalone() and iedge.data.dynamic and desc.dtype not in _COMPLEX_TYPES:
        return None
    return count, length


def one_section_per_array(clauses: list[tuple], whole_targets: dict[str, str]) -> list[tuple]:
    """``clauses`` with one section per array: OpenMP refuses an array in two reduction clauses, so an
    array reduced through two different spans falls back to its whole buffer."""
    targets: dict[str, OrderedSet] = {}
    for _op, target, name, _declare in clauses:
        targets.setdefault(name, OrderedSet()).add(target)
    out = []
    seen = OrderedSet()
    for op_str, target, name, declare in clauses:
        if len(targets[name]) > 1:
            target = whole_targets[name]
        if (op_str, target) not in seen:
            seen.add((op_str, target))
            out.append((op_str, target, name, declare))
    return out


def reduction_alias(sdfg: SDFG, name: str) -> str | None:
    """The local pointer a persistent reduction accumulator is named by inside its map, or ``None`` if it needs none."""
    desc = sdfg.arrays[name]
    return (
        f"__rd_{sdfg.cfg_id}_{name}"
        if desc.transient and desc.lifetime == dtypes.AllocationLifetime.Persistent
        else None
    )


def _complex_declare_reduction(op_str: str, ctype: str) -> tuple[str, str] | None:
    """``(identifier, declare line)`` of the OpenMP reduction for a complex element type, or ``None``.

    OpenMP has no built-in complex reduction, and C refuses a ``declare reduction`` of ``+`` / ``*``
    over its predeclared ``double _Complex``, so the combiner takes its own identifier and the clause
    names it. Only ``+`` / ``*`` have an identity (0 / 1); anything else falls back to the atomic path.
    """
    named = {"+": ("cpf_cadd", "+=", 0), "*": ("cpf_cmul", "*=", 1)}.get(op_str)
    if named is None:
        return None
    identifier, combine, identity = named
    initial = str(identity) if cpf_lowering.standalone_c() else f"{ctype}({identity})"
    return identifier, (
        f"#pragma omp declare reduction({identifier} : {ctype} : omp_out {combine} omp_in) "
        f"initializer(omp_priv = {initial})"
    )


def nested_sdfg_fingerprint(nsdfg: SDFG) -> tuple:
    """Block labels and state sizes in region order.

    Two nests ``hash_sdfg`` calls equal have equal fingerprints: labels and the node and edge lists
    are serialized under keys its keyword remover keeps.
    """
    parts = []
    for region in nsdfg.all_control_flow_regions(recursive=True):
        for block in region.nodes():
            if isinstance(block, SDFGState):
                parts.append((block.label, block.number_of_nodes(), block.number_of_edges()))
            else:
                parts.append((block.label,))
    return tuple(parts)


def atomic_hint(memlet: mmlt.Memlet, op: str | None) -> str:
    """The comment above a conflicting accumulation: the operator, the container, and why iterations collide."""
    verb = {"+": "add into", "*": "multiply into", "max": "fold max into", "min": "fold min into"}.get(
        op or "", f"combine ({op}) into" if op else "fold into"
    )
    # Only an index with no name in it is the same element for every iteration; ``out[idx_index]`` moves.
    single = memlet.subset is not None and not memlet.subset.free_symbols and not memlet.dynamic
    where = f"{memlet.data}[{memlet.subset}]" if single else f"an element of {memlet.data}"
    cause = "every iteration writes that element" if single else "the index may repeat across iterations"
    return (
        f"// atomic update: iterations may {verb} {where} ({cause}), so the update is atomic; "
        "alt: per-thread copies combined after the loop, where a copy per thread fits in memory\n"
    )


@registry.autoregister_params(name="cpu")
class CPUCodeGen(TargetCodeGenerator):
    """SDFG CPU code generator."""

    title = "CPU"
    target_name = "cpu"
    language = "cpp"

    #: Legacy target: tree reductions are opt-in. The experimental subclass overrides this.
    experimental_codegen = False

    def _define_sdfg_arguments(self, sdfg, arglist):
        # NOTE: Multi-nesting with container arrays must be further investigated.
        def _visit_structure(struct: data.Structure, args: dict, prefix: str = ""):
            for k, v in struct.members.items():
                if isinstance(v, data.Structure):
                    _visit_structure(v, args, f"{prefix}->{k}")
                elif isinstance(v, data.ContainerArray):
                    _visit_structure(v.stype, args, f"{prefix}->{k}")
                if isinstance(v, data.Data):
                    args[f"{prefix}->{k}"] = v

        # Keeps track of generated connectors, so we know how to access them in nested scopes
        args = dict(arglist)
        for name, arg_type in arglist.items():
            if isinstance(arg_type, data.Structure):
                desc = sdfg.arrays[name]
                _visit_structure(arg_type, args, name)
            elif isinstance(arg_type, data.ContainerArray):
                desc = sdfg.arrays[name]
                desc = desc.stype
                if isinstance(desc, data.Structure):
                    _visit_structure(desc, args, name)

        for name, arg_type in args.items():
            if isinstance(arg_type, data.Scalar):
                # GPU global memory is only accessed via pointers
                # TODO(later): Fix workaround somehow
                if arg_type.storage is dtypes.StorageType.GPU_Global:
                    self._dispatcher.defined_vars.add(name, DefinedType.Pointer, dtypes.pointer(arg_type.dtype).ctype)
                    continue

                self._dispatcher.defined_vars.add(name, DefinedType.Scalar, arg_type.dtype.ctype)
            elif isinstance(arg_type, data.Array):
                self._dispatcher.defined_vars.add(name, DefinedType.Pointer, dtypes.pointer(arg_type.dtype).ctype)
            elif isinstance(arg_type, data.Stream):
                if arg_type.is_stream_array():
                    self._dispatcher.defined_vars.add(name, DefinedType.StreamArray, arg_type.as_arg(name=""))
                else:
                    self._dispatcher.defined_vars.add(name, DefinedType.Stream, arg_type.as_arg(name=""))
            elif isinstance(arg_type, data.Structure):
                self._dispatcher.defined_vars.add(name, DefinedType.Pointer, arg_type.dtype.ctype)
            else:
                raise TypeError(f"Unrecognized argument type: {type(arg_type).__name__} (value {str(arg_type)})")

    def __init__(self, frame_codegen: "DaCeCodeGenerator", sdfg: SDFG):
        self._frame = frame_codegen
        self._dispatcher: TargetDispatcher = frame_codegen.dispatcher
        #: The generator whose file the emitted code lands in: this one, or a GPU generator that delegates here.
        self.calling_codegen: CPUCodeGen | CUDACodeGen | ExperimentalCUDACodeGen = self
        #: Per-SDFG "may be written" sets, for :meth:`standalone_readonly`. Keyed by id because a
        #: descriptor set is asked for once per pointer connector and the walk behind it is not free.
        self._standalone_mutated: dict[int, set[str]] = {}
        #: Per-SDFG :meth:`reduction_section_symbols`, keyed by id like the free-symbol cache of the frame.
        self._section_symbols: dict[int, tuple[SDFG, frozenset[str]]] = {}
        # Root SDFG, kept for get_generated_codeobjects (which runs after frame codegen and has no
        # SDFG argument), mirroring the CUDA target's ``_global_sdfg``.
        self._global_sdfg: SDFG = sdfg
        # Containers the calling code generator passes to nested SDFGs in addition to their connectors
        self.extra_nsdfg_args = []
        dispatcher = self._dispatcher

        self._locals = cppunparse.CPPLocals()
        # Scope depth (for defining locals)
        self._ldepth = 0

        # Keep nested SDFG schedule when descending into it
        self._toplevel_schedule = None

        # Keep track of traversed nodes
        self._generated_nodes = set()

        # Stack of {memlet_data_name -> op_str} -- one frame per enclosing
        # OpenMP-reducible map. ``write_and_resolve_expr`` checks the union
        # of frames before emitting a WCR atomic: if the target is already
        # covered by an ``reduction(op:var)`` clause on an enclosing
        # ``#pragma omp parallel for``, the OMP runtime privatizes + tree-
        # reduces it, and an extra atomic add on the per-thread copy is
        # strictly wasted work (and would be incorrect in the rare case
        # the OMP runtime privatizes-by-value rather than by-pointer).
        self._omp_reduction_scope_stack = []
        self._range_private_maps = {}
        # Team one-trip maps rendered as thread 0's block -> whether the loop they replace had ``nowait``
        self.thread_zero_blocks: dict = {}
        self._range_private_count = 0
        #: Per range-privatized scope: ``{data name: flag variable or None}``, the flag naming whether a thread
        #: updates the shared rows atomically instead (None: it never does).
        self._range_private_flags = []
        #: Per SDFG id: ``{stale flag: (state, map entry)}`` of its cached standalone range-privatized maps.
        self.range_private_stale: dict[int, dict[str, tuple]] = {}
        #: ``(sdfg id, hoisting loop id, pre-pass, trips, team)`` -> ``(stale flag, cache)`` of the map whose
        #: pre-pass a later map with the same index computation reuses.
        self.range_private_donors: dict[tuple, tuple[str, str]] = {}
        #: Per sequential-map scope: ``{data name: {'var', 'op', 'subset', 'target'}}`` for WCR
        #: accumulators hoisted into a local scalar for the duration of the loop nest. Pushed by
        #: ``_generate_MapEntry``, read by ``write_and_resolve_expr``, drained by ``_generate_MapExit``.
        self._seq_accumulator_stack = []

        # id(Map) -> whether its MapEntry opened an encapsulating C scope, so the matching MapExit
        # closes exactly the braces that were opened. Keyed on the Map, which the entry and exit
        # nodes share (they are reached through different subgraph views). See map_scope_needs_brace.
        self._map_scope_braced: dict[tuple, bool] = {}

        #: Map parameter -> the bytes of the integer type its loop declares it with (map_loop_ctypes).
        self.loop_variable_bytes: dict[str, int] = {}

        # Keep track of generated NestedSDG, and the name of the assigned function
        self._generated_nested_sdfg = dict()
        # Fingerprint -> how many nests of the emitted tree carry it; see nested_sdfg_may_repeat.
        self.nested_sdfg_fingerprint_counts: dict[tuple, int] = {}
        self.nested_sdfg_fingerprints_counted = False

        # Accumulator data-names whose map-exit WCR is folded by an enclosing GPU thread-block
        # tree reduction. Maps ``data-name -> {'partial', 'credtype', 'ctype'}``: while a name is
        # present, ``write_and_resolve_expr`` redirects the per-thread atomic into a register
        # accumulate on the named partial (``partial = op(partial, value)``) instead, which the
        # CUDA codegen then folds across the block with ``gpucub::BlockReduce`` (one atomic/block).
        # The CUDA codegen adds/removes the entries around the thread-block body.
        self._gpu_block_reduction_covered = {}

        # Keeps track of generated connectors, so we know how to access them in nested scopes
        arglist = dict(self._frame.arglist)
        self._define_sdfg_arguments(sdfg, arglist)

        # Register dispatchers
        dispatcher.register_node_dispatcher(self)
        dispatcher.register_map_dispatcher(
            [dtypes.ScheduleType.CPU_Multicore, dtypes.ScheduleType.CPU_Persistent, dtypes.ScheduleType.Sequential],
            self,
        )

        cpu_storage = [dtypes.StorageType.CPU_Heap, dtypes.StorageType.CPU_ThreadLocal, dtypes.StorageType.Register]
        dispatcher.register_array_dispatcher(cpu_storage, self)

        # Register CPU copies (all internal pairs)
        for src_storage, dst_storage in itertools.product(cpu_storage, cpu_storage):
            dispatcher.register_copy_dispatcher(src_storage, dst_storage, None, self)

    @staticmethod
    def cmake_options():
        options = []

        # Always pinned, so the compiler the flags were chosen for is the one CMake uses. This wins
        # over a CMAKE_CXX_COMPILER set in a toolchain file passed through extra_cmake_args.
        options.append(f'-DCMAKE_CXX_COMPILER="{make_absolute(compiler_family.host_compiler())}"')

        flags = compiler_family.cpu_args()
        if flags:
            options.append(f'-DCMAKE_CXX_FLAGS="{flags}"')

        return options

    def get_generated_codeobjects(self):
        # The CPU target generates inline code: everything lands in the frame's .cpp.
        return []

    @property
    def has_initializer(self):
        return False

    @property
    def has_finalizer(self):
        return False

    def generate_scope(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg_scope: ScopeSubgraphView,
        state_id: int,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ) -> None:
        entry_node = dfg_scope.source_nodes()[0]
        cpp.presynchronize_streams(sdfg, cfg, dfg_scope, state_id, entry_node, callsite_stream)

        self.generate_node(sdfg, cfg, dfg_scope, state_id, entry_node, function_stream, callsite_stream)
        self._dispatcher.dispatch_subgraph(
            sdfg, cfg, dfg_scope, state_id, function_stream, callsite_stream, skip_entry_node=True
        )

    def generate_node(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: StateSubgraphView,
        state_id: int,
        node: nodes.Node,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ) -> None:
        # Dynamically obtain node generator according to class name
        try:
            gen = getattr(self, "_generate_" + type(node).__name__)
        except AttributeError:
            if isinstance(node, nodes.LibraryNode):
                raise NodeNotExpandedError(sdfg, state_id, dfg.node_id(node))
            raise

        gen(sdfg, cfg, dfg, state_id, node, function_stream, callsite_stream)

        # Mark node as "generated"
        self._generated_nodes.add(node)
        self._locals.clear_scope(self._ldepth + 1)

    def _viewed_data_is_const(self, sdfg: SDFG, viewed_dnode: nodes.AccessNode) -> bool:
        """Whether the data viewed by a ``View`` is already declared ``const`` in the emitted code.

        A view aliasing ``const`` data must itself be ``const`` (mirroring its parent). The viewed
        node is allocated before the view (see :meth:`allocate_view`), so its registered ctype is
        available -- a leading ``const`` qualifier is the signal.
        """
        for key in (self.ptr(viewed_dnode.data, viewed_dnode.desc(sdfg), sdfg), viewed_dnode.data):
            try:
                _, ctype = self._dispatcher.defined_vars.get(key)
            except KeyError:
                continue
            return ctype.strip().startswith("const ")
        return False

    def allocate_view(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: StateSubgraphView,
        state_id: int,
        node: nodes.AccessNode,
        global_stream: CodeIOStream,
        declaration_stream: CodeIOStream,
        allocation_stream: CodeIOStream,
        decouple_array_interfaces: bool = False,
    ) -> None:
        """
        Allocates (creates pointer and refers to original) a view of an
        existing array, scalar, or view.
        """

        name = node.data
        nodedesc = node.desc(sdfg)
        ptrname = self.ptr(name, nodedesc, sdfg)

        # Check if array is already declared
        declared = self._dispatcher.declared_arrays.has(ptrname)

        # Check directionality of view (referencing dst or src)
        edge = sdutils.get_view_edge(dfg, node)

        # We need to know if this is a read or a write variation
        is_write = edge.src is node

        # Allocate the viewed data before the view, if necessary
        mpath = dfg.memlet_path(edge)
        viewed_dnode: nodes.AccessNode = mpath[-1].dst if is_write else mpath[0].src
        viewed_desc = viewed_dnode.desc(sdfg)
        # A declared array is allocated by the state the frame generator chose; a view in a later state must not
        # allocate it again, or it reads a fresh buffer instead of what the earlier state wrote.
        if not self._dispatcher.declared_arrays.has(self.ptr(viewed_dnode.data, viewed_desc, sdfg)):
            self._dispatcher.dispatch_allocate(
                sdfg, cfg, dfg, state_id, viewed_dnode, viewed_desc, global_stream, allocation_stream
            )

        # Memlet points to view, construct mirror memlet
        memlet = edge.data
        if memlet.data == node.data:
            memlet = deepcopy(memlet)
            memlet.data = viewed_dnode.data
            memlet.subset = memlet.dst_subset if is_write else memlet.src_subset
            if memlet.subset is None:
                memlet.subset = subsets.Range.from_array(viewed_dnode.desc(sdfg))

        # Emit memlet as a reference and register defined variable. A view must mirror the const
        # qualifier of the data it views: a ``const`` parent (e.g. a read-only nested-SDFG argument)
        # cannot be aliased by a non-const ``T*`` view (an illegal ``const T* -> T*`` conversion), so
        # the view is emitted pointer-to-const too. A non-const parent must keep non-const views --
        # the view edge's read/write *direction* does not imply the view's contents are never written
        # (reinterpret / same-name views are read-direction yet written), so const-ness is keyed off
        # the parent, not the direction. ``_mutated_descriptors`` guarantees a const parent is never
        # written through any view, so mirroring is always sound. A standalone entry signature gets
        # its ``const`` after generation, so an unwritten entry array is asked about directly.
        const_view = not isinstance(
            sdfg.arrays[viewed_dnode.data], (data.Structure, data.ContainerArray, data.ContainerView)
        ) and (self._viewed_data_is_const(sdfg, viewed_dnode) or self.standalone_readonly(sdfg, viewed_dnode.data))
        atype, aname, value = cpp.emit_memlet_reference(
            self._dispatcher,
            sdfg,
            memlet,
            name,
            dtypes.pointer(nodedesc.dtype),
            codegen=self,
            ancestor=0,
            is_write=is_write,
            use_offset=True,
            const_read_only_array=const_view,
        )

        # Test for views of container arrays and structs
        if isinstance(sdfg.arrays[viewed_dnode.data], (data.Structure, data.ContainerArray, data.ContainerView)):
            vdesc = sdfg.arrays[viewed_dnode.data]
            ptrname = self.ptr(memlet.data, vdesc, sdfg)
            field_name = None
            if is_write and mpath[-1].dst_conn:
                field_name = mpath[-1].dst_conn
            elif not is_write and mpath[0].src_conn:
                field_name = mpath[0].src_conn

            # Plain view into a container array
            if isinstance(vdesc, data.ContainerArray) and not isinstance(vdesc.stype, data.Structure):
                offset = cpp.cpp_offset_expr(vdesc, memlet.subset)
                value = f"{ptrname}[{offset}]"
            elif field_name is not None:
                if isinstance(vdesc, data.ContainerArray):
                    offset = cpp.cpp_offset_expr(vdesc, memlet.subset)
                    arrexpr = f"{ptrname}[{offset}]"
                    stype = vdesc.stype
                else:
                    arrexpr = f"{ptrname}"
                    stype = vdesc

                value = f"{arrexpr}->{field_name}"
                if isinstance(stype.members[field_name], data.Scalar):
                    value = "&" + value

        if not declared:
            ctypedef = dtypes.pointer(nodedesc.dtype).ctype
            if const_view:
                ctypedef = "const " + ctypedef
            self._dispatcher.declared_arrays.add(aname, DefinedType.Pointer, ctypedef)
            if isinstance(nodedesc, data.StructureView):
                for k, v in nodedesc.members.items():
                    if isinstance(v, data.Data):
                        ctypedef = dtypes.pointer(v.dtype).ctype if isinstance(v, data.Array) else v.dtype.ctype
                        defined_type = DefinedType.Scalar if isinstance(v, data.Scalar) else DefinedType.Pointer
                        self._dispatcher.declared_arrays.add(f"{name}->{k}", defined_type, ctypedef)
                        self._dispatcher.defined_vars.add(f"{name}->{k}", defined_type, ctypedef)
                # TODO: Find a better way to do this (the issue is with pointers of pointers)
                atype = atype.removesuffix("*")
                value = value.removeprefix("&")
            declaration_stream.write(f"{atype} {aname};", cfg, state_id, node)
        allocation_stream.write(f"{aname} = {value};", cfg, state_id, node)

    def allocate_reference(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: StateSubgraphView,
        state_id: int,
        node: nodes.AccessNode,
        global_stream: CodeIOStream,
        declaration_stream: CodeIOStream,
        allocation_stream: CodeIOStream,
    ) -> None:
        name = node.data
        nodedesc = node.desc(sdfg)
        ptrname = self.ptr(name, nodedesc, sdfg)

        # Check if reference is already declared
        declared = self._dispatcher.declared_arrays.has(ptrname)

        if not declared:
            declaration_stream.write(f"{nodedesc.dtype.ctype} *{ptrname};", cfg, state_id, node)
            ctypedef = dtypes.pointer(nodedesc.dtype).ctype
            self._dispatcher.declared_arrays.add(ptrname, DefinedType.Pointer, ctypedef)
            self._dispatcher.defined_vars.add(ptrname, DefinedType.Pointer, ctypedef)

    def declare_array(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: StateSubgraphView,
        state_id: int,
        node: nodes.Node,
        nodedesc: data.Data,
        function_stream: CodeIOStream,
        declaration_stream: CodeIOStream,
    ) -> None:
        fsymbols = self._frame.symbols_and_constants(sdfg)
        # NOTE: `dfg` (state) will be None iff `nodedesc` is non-free symbol dependent
        # (see `DaCeCodeGenerator.determine_allocation_lifetime` in `dace.codegen.targets.framecode`).
        # We add the `dfg is not None` check because the `sdutils.is_nonfree_sym_dependent` check will fail if
        # `nodedesc` is a View and `dfg` is None.
        if dfg and not sdutils.is_nonfree_sym_dependent(node, nodedesc, dfg, fsymbols):
            raise NotImplementedError(
                "The declare_array method should only be used for variables "
                "that must have their declaration and allocation separate."
            )

        name = node.root_data
        ptrname = self.ptr(name, nodedesc, sdfg)

        if nodedesc.transient is False:
            return

        # Check if array is already declared
        if self._dispatcher.declared_arrays.has(ptrname):
            return

        # Compute array size
        arrsize = nodedesc.total_size

        if nodedesc.storage == dtypes.StorageType.CPU_Heap or nodedesc.storage == dtypes.StorageType.Register:
            ctypedef = dtypes.pointer(nodedesc.dtype).ctype

            declaration_stream.write(f"{nodedesc.dtype.ctype} *{name} = nullptr;\n", cfg, state_id, node)
            self._dispatcher.declared_arrays.add(name, DefinedType.Pointer, ctypedef)
            return
        elif nodedesc.storage is dtypes.StorageType.CPU_ThreadLocal:
            # Define pointer once
            # NOTE: OpenMP threadprivate storage MUST be declared globally.
            function_stream.write(
                f"{nodedesc.dtype.ctype} *{name} = nullptr;\n#pragma omp threadprivate({name})",
                cfg,
                state_id,
                node,
            )
            self._dispatcher.declared_arrays.add_global(name, DefinedType.Pointer, f"{nodedesc.dtype.ctype} *")
        else:
            raise NotImplementedError("Unimplemented storage type " + str(nodedesc.storage))

    def allocate_array(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: StateSubgraphView,
        state_id: int,
        node: nodes.AccessNode,
        nodedesc: data.Data,
        function_stream: CodeIOStream,
        declaration_stream: CodeIOStream,
        allocation_stream: CodeIOStream,
        allocate_nested_data: bool = True,
    ) -> None:
        alloc_name = self.ptr(node.data, nodedesc, sdfg)
        name = alloc_name

        tokens = node.data.split(".")
        top_desc = sdfg.arrays[tokens[0]]
        # NOTE: Assuming here that all Structure members share transient/storage/lifetime properties.
        # TODO: Study what is needed in the DaCe stack to ensure this assumption is correct.
        top_transient = top_desc.transient
        top_storage = top_desc.storage
        top_lifetime = top_desc.lifetime

        if top_transient is False:
            return

        # Check if array is already allocated
        if self._dispatcher.defined_vars.has(name):
            return

        if len(tokens) > 1:
            for i in range(len(tokens) - 1):
                tmp_name = ".".join(tokens[: i + 1])
                tmp_alloc_name = self.ptr(tmp_name, sdfg.arrays[tmp_name], sdfg)
                if not self._dispatcher.defined_vars.has(tmp_alloc_name):
                    self.allocate_array(
                        sdfg,
                        cfg,
                        dfg,
                        state_id,
                        nodes.AccessNode(tmp_name),
                        sdfg.arrays[tmp_name],
                        function_stream,
                        declaration_stream,
                        allocation_stream,
                        allocate_nested_data=False,
                    )
            declared = True
        else:
            # Check if array is already declared
            declared = self._dispatcher.declared_arrays.has(name)

        define_var = self._dispatcher.defined_vars.add
        if top_lifetime in (dtypes.AllocationLifetime.Persistent, dtypes.AllocationLifetime.External):
            define_var = self._dispatcher.defined_vars.add_global
            nodedesc = update_persistent_desc(nodedesc, sdfg)

        # Compute array size
        arrsize = nodedesc.total_size

        on_stack = register_array_on_stack(sdfg, nodedesc, arrsize, top_lifetime, declared)

        if isinstance(nodedesc, data.Structure) and not isinstance(nodedesc, data.StructureView):
            declaration_stream.write(f"{nodedesc.ctype} {name} = new {nodedesc.dtype.base_type};\n")
            define_var(name, DefinedType.Pointer, nodedesc.ctype)
            if allocate_nested_data:
                for k, v in nodedesc.members.items():
                    if isinstance(v, data.Data):
                        ctypedef = dtypes.pointer(v.dtype).ctype if isinstance(v, data.Array) else v.dtype.ctype
                        defined_type = DefinedType.Scalar if isinstance(v, data.Scalar) else DefinedType.Pointer
                        self._dispatcher.declared_arrays.add(f"{name}->{k}", defined_type, ctypedef)
                        if isinstance(v, data.Scalar):
                            # NOTE: Scalar members are already defined in the struct definition.
                            self._dispatcher.defined_vars.add(f"{name}->{k}", defined_type, ctypedef)
                        else:
                            self.allocate_array(
                                sdfg,
                                cfg,
                                dfg,
                                state_id,
                                nodes.AccessNode(f"{name}.{k}"),
                                v,
                                function_stream,
                                declaration_stream,
                                allocation_stream,
                            )
            return
        if isinstance(nodedesc, data.View):
            return self.allocate_view(
                sdfg, cfg, dfg, state_id, node, function_stream, declaration_stream, allocation_stream
            )
        if isinstance(nodedesc, data.Reference):
            return self.allocate_reference(
                sdfg, cfg, dfg, state_id, node, function_stream, declaration_stream, allocation_stream
            )
        if isinstance(nodedesc, data.Scalar):
            if node.setzero:
                declaration_stream.write(f"{nodedesc.dtype.ctype} {name} = 0;\n", cfg, state_id, node)
            else:
                declaration_stream.write(f"{nodedesc.dtype.ctype} {name};\n", cfg, state_id, node)
            define_var(name, DefinedType.Scalar, nodedesc.dtype.ctype)
            # A CPF unit's range-private cache lives as long as the stale flag that says when to rebuild it
            if cpf_lowering.standalone() and node.data in self.range_private_stale_maps(sdfg):
                declaration_stream.write(f"int64_t* {name}_cache = NULL;\n", cfg, state_id, node)
        elif isinstance(nodedesc, data.Stream):
            ###################################################################
            # Stream directly connected to an array

            if is_array_stream_view(sdfg, dfg, node):
                if state_id is None:
                    raise SyntaxError("Stream-view of array may not be defined in more than one state")

                arrnode = sdfg.arrays[nodedesc.sink]
                state: SDFGState = cfg.nodes()[state_id]
                edges = state.out_edges(node)
                if len(edges) > 1:
                    raise NotImplementedError("Cannot handle streams writing to multiple arrays.")

                memlet_path = state.memlet_path(edges[0])
                # Allocate the array before its stream view, if necessary
                self.allocate_array(
                    sdfg,
                    cfg,
                    dfg,
                    state_id,
                    memlet_path[-1].dst,
                    memlet_path[-1].dst.desc(sdfg),
                    function_stream,
                    declaration_stream,
                    allocation_stream,
                )

                array_expr = cpp.copy_expr(self._dispatcher, sdfg, nodedesc.sink, edges[0].data)
                threadlocal = ""
                threadlocal_stores = [dtypes.StorageType.CPU_ThreadLocal, dtypes.StorageType.Register]
                if sdfg.arrays[nodedesc.sink].storage in threadlocal_stores or nodedesc.storage in threadlocal_stores:
                    threadlocal = "Threadlocal"
                ctype = f"dace::ArrayStreamView{threadlocal}<{arrnode.dtype.ctype}>"
                declaration_stream.write(
                    f"{ctype} {name} ({array_expr});\n",
                    cfg,
                    state_id,
                    node,
                )
                define_var(name, DefinedType.Stream, ctype)
                return

            ###################################################################
            # Regular stream

            dtype = nodedesc.dtype.ctype
            ctypedef = f"dace::Stream<{dtype}>"
            if nodedesc.buffer_size != 0:
                definition = f"{ctypedef} {name}({nodedesc.buffer_size});"
            else:
                definition = f"{ctypedef} {name};"

            declaration_stream.write(definition, cfg, state_id, node)
            define_var(name, DefinedType.Stream, ctypedef)

        elif nodedesc.storage == dtypes.StorageType.CPU_Heap or (
            nodedesc.storage == dtypes.StorageType.Register and not on_stack
        ):
            on_frame = (sdfg, node.data) in self._frame.frame_allocated
            if nodedesc.storage == dtypes.StorageType.Register and not on_frame:
                if symbolic.issymbolic(arrsize, sdfg.constants):
                    warnings.warn(
                        f"Variable-length array {name} with size {cpp.sym2cpp(arrsize)} "
                        "detected and was allocated on the heap instead of "
                        f"{nodedesc.storage}. To force allocation on the stack, set the "
                        "storage type to Register with force=True."
                    )
                else:
                    warnings.warn(
                        f"Register array {name} with {cpp.sym2cpp(arrsize)} elements was allocated on the "
                        "heap instead of the stack"
                    )

            ctypedef = dtypes.pointer(nodedesc.dtype).ctype

            # A generator may fuse the declaration into the allocation, turning the pair into one
            # definition statement; the base never does, so `declarator` is None here and the
            # declaration/allocation split below is unchanged.
            declarator = self.fused_heap_declarator(
                sdfg, name, nodedesc, arrsize, declared, declaration_stream, allocation_stream
            )
            if not declared and declarator is None:
                declaration_stream.write(f"{nodedesc.dtype.ctype} *{name};\n", cfg, state_id, node)
            cast = f"({ctypedef})" if cpf_lowering.standalone_c() else f"static_cast<{ctypedef}>"
            allocation_stream.write(
                f"{alloc_name} = {cast}(__builtin_alloca_with_align("
                f"sizeof({nodedesc.dtype.ctype}) * ({cpp.sym2cpp(arrsize)}), 512));"
                if on_frame
                else self.heap_alloc_stmt(
                    alloc_name if declarator is None else declarator,
                    nodedesc.dtype.ctype,
                    cpp.sym2cpp(arrsize),
                    nodedesc.alignment,
                    sdfg=sdfg,
                    nodedesc=nodedesc,
                    data_name=node.data,
                ),
                cfg,
                state_id,
                node,
            )
            define_var(name, DefinedType.Pointer, ctypedef)

            if node.setzero:
                allocation_stream.write(
                    f"memset({alloc_name}, 0, sizeof({nodedesc.dtype.ctype})*{cpp.sym2cpp(arrsize)});"
                )
            if nodedesc.start_offset != 0:
                allocation_stream.write(f"{alloc_name} += {cpp.sym2cpp(nodedesc.start_offset)};\n", cfg, state_id, node)

            return
        elif nodedesc.storage == dtypes.StorageType.Register:
            # The assignment necessary to unify the explicit streams and streams declared through
            # the state of the SDFG.
            if nodedesc.dtype == dtypes.gpuStream_t:
                ctype = dtypes.gpuStream_t.ctype
                allocation_stream.write(f"{ctype}* {name} = __state->gpu_context->streams;")
                # Local is ``gpuStream_t* {name}`` -- register the matching
                # pointer ctype so consumers (``emit_memlet_reference``) emit
                # ``gpuStream_t* gpu_streams`` in nested-SDFG signatures
                # instead of ``gpuStream_t gpu_streams`` (1 vs. 2 pointer
                # levels).
                define_var(name, DefinedType.Pointer, dtypes.pointer(dtypes.gpuStream_t).ctype)
                return

            ctypedef = dtypes.pointer(nodedesc.dtype).ctype
            if nodedesc.start_offset != 0:
                raise NotImplementedError("Start offset unsupported for registers")
            # A VLA is neither alignable nor brace-initializable, so it zeroes by assignment. Its bound
            # must be positive, while a symbolic extent may evaluate to zero.
            variable_length_array = symbolic.issymbolic(arrsize, sdfg.constants)
            bound = cpp.sym2cpp(symbolic.sympy.Max(1, arrsize) if variable_length_array else arrsize)
            alignment = "" if variable_length_array else "  DACE_ALIGN(64)"
            # ``alignas`` says the same thing without a DaCe macro, and is a keyword in both C++11
            # and C23, so a standalone unit that includes no DaCe header can still be aligned.
            prefix = ""
            if alignment and cpf_lowering.standalone():
                alignment, prefix = "", "alignas(64) "
            if node.setzero and not variable_length_array:
                declaration_stream.write(
                    "%s%s %s[%s]%s = {0};\n" % (prefix, nodedesc.dtype.ctype, name, bound, alignment),
                    cfg,
                    state_id,
                    node,
                )
                define_var(name, DefinedType.Pointer, ctypedef)
                return
            declaration_stream.write(
                "%s%s %s[%s]%s;\n" % (prefix, nodedesc.dtype.ctype, name, bound, alignment),
                cfg,
                state_id,
                node,
            )
            if node.setzero:
                allocation_stream.write(
                    "memset(%s, 0, sizeof(%s)*(%s));\n" % (name, nodedesc.dtype.ctype, bound), cfg, state_id, node
                )
            define_var(name, DefinedType.Pointer, ctypedef)
            return
        elif nodedesc.storage is dtypes.StorageType.CPU_ThreadLocal:
            # Define pointer once
            # NOTE: OpenMP threadprivate storage MUST be declared globally.
            if not declared:
                function_stream.write(
                    f"{nodedesc.dtype.ctype} *{name};\n#pragma omp threadprivate({name})",
                    cfg,
                    state_id,
                    node,
                )
                self._dispatcher.declared_arrays.add_global(name, DefinedType.Pointer, f"{nodedesc.dtype.ctype} *")

            # Allocate in each OpenMP thread, through the same statement builder as CPU_Heap so a
            # generator that spells allocation differently (CPF's C dialect: aligned_alloc) is not
            # bypassed by this branch.
            allocation_stream.write(
                "\n#pragma omp parallel\n{\n"
                + self.heap_alloc_stmt(
                    alloc_name,
                    nodedesc.dtype.ctype,
                    cpp.sym2cpp(arrsize),
                    nodedesc.alignment,
                    sdfg=sdfg,
                    nodedesc=nodedesc,
                    data_name=node.data,
                ),
                cfg,
                state_id,
                node,
            )
            if node.setzero:
                allocation_stream.write(
                    f"memset({alloc_name}, 0, sizeof({nodedesc.dtype.ctype})*{cpp.sym2cpp(arrsize)});"
                )
            if nodedesc.start_offset != 0:
                allocation_stream.write(f"{alloc_name} += {cpp.sym2cpp(nodedesc.start_offset)};\n", cfg, state_id, node)

            # Close OpenMP parallel section
            allocation_stream.write("}")
            self._dispatcher.defined_vars.add_global(name, DefinedType.Pointer, f"{nodedesc.dtype.ctype} *")
        else:
            raise NotImplementedError("Unimplemented storage type " + str(nodedesc.storage))

    def deallocate_array(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: StateSubgraphView,
        state_id: int,
        node: nodes.AccessNode,
        nodedesc: data.Data,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ) -> None:
        arrsize = nodedesc.total_size

        alloc_name = self.ptr(node.data, nodedesc, sdfg)
        if cpf_lowering.standalone() and node.data in self.range_private_stale_maps(sdfg):
            callsite_stream.write(range_private_free(f"{alloc_name}_cache"), cfg, state_id, node)
        if isinstance(nodedesc, data.Array) and nodedesc.start_offset != 0:
            alloc_name = f"({alloc_name} - {cpp.sym2cpp(nodedesc.start_offset)})"

        declared = self._dispatcher.declared_arrays.has(alloc_name)
        if declared:
            is_global = nodedesc.lifetime in (
                dtypes.AllocationLifetime.Global,
                dtypes.AllocationLifetime.Persistent,
                dtypes.AllocationLifetime.External,
            )
            self._dispatcher.declared_arrays.remove(alloc_name, is_global=is_global)

        if released_without_free(nodedesc, alloc_name, callsite_stream):
            return
        elif nodedesc.storage == dtypes.StorageType.CPU_Heap or (
            nodedesc.storage == dtypes.StorageType.Register
            and not register_array_on_stack(sdfg, nodedesc, arrsize, nodedesc.lifetime, declared)
            and (sdfg, node.data) not in self._frame.frame_allocated
        ):
            free_stmt = self.heap_free_stmt(alloc_name, isinstance(nodedesc, data.Array), nodedesc)
            # A free a loop repeats past an allocation it skipped must not free the same pointer twice
            if free_stmt:
                free_stmt += f"{self.ptr(node.data, nodedesc, sdfg)} = nullptr;\n"
            callsite_stream.write(free_stmt, cfg, state_id, node)
        elif nodedesc.storage is dtypes.StorageType.CPU_ThreadLocal:
            # Deallocate in each OpenMP thread, through the same statement builder as the allocation.
            delete_stmt = self.heap_free_stmt(alloc_name, isinstance(nodedesc, data.Array), nodedesc)
            callsite_stream.write(
                f"""#pragma omp parallel
                {{
                    {delete_stmt}
                }}""",
                cfg,
                state_id,
                node,
            )
        else:
            return

    def copy_memory(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: StateSubgraphView,
        state_id: int,
        src_node: nodes.Tasklet | nodes.AccessNode,
        dst_node: nodes.Tasklet | nodes.AccessNode,
        edge: MultiConnectorEdge[mmlt.Memlet],
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ) -> None:
        if hands_on_unchanged(dfg, src_node, dst_node, edge):
            return
        if isinstance(src_node, nodes.Tasklet):
            src_storage = dtypes.StorageType.Register
            try:
                src_parent = dfg.entry_node(src_node)
            except KeyError:
                src_parent = None
            dst_schedule = None if src_parent is None else src_parent.map.schedule
        else:
            src_storage = src_node.desc(sdfg).storage

        if isinstance(dst_node, nodes.Tasklet):
            dst_storage = dtypes.StorageType.Register
        else:
            dst_storage = dst_node.desc(sdfg).storage

        try:
            dst_parent = dfg.entry_node(dst_node)
        except KeyError:
            dst_parent = None
        dst_schedule = None if dst_parent is None else dst_parent.map.schedule

        state_dfg = cfg.node(state_id)

        # Emit actual copy
        self._emit_copy(
            sdfg,
            cfg,
            state_id,
            src_node,
            src_storage,
            dst_node,
            dst_storage,
            dst_schedule,
            edge,
            state_dfg,
            callsite_stream,
        )

    def _emit_copy(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        state_id: int,
        src_node: nodes.Node,
        src_storage: dtypes.StorageType,
        dst_node: nodes.Node,
        dst_storage: dtypes.StorageType,
        dst_schedule: dtypes.ScheduleType,
        edge: MultiConnectorEdge[mmlt.Memlet],
        dfg: StateSubgraphView,
        stream: CodeIOStream,
    ) -> None:
        u, uconn, v, vconn, memlet = edge
        orig_vconn = vconn

        # Determine memlet directionality
        if isinstance(src_node, nodes.AccessNode) and validate_memlet_data(memlet.data, src_node.data):
            write = True
        elif isinstance(dst_node, nodes.AccessNode) and validate_memlet_data(memlet.data, dst_node.data):
            write = False
        elif uconn is None and vconn is None and memlet.data is None and dst_schedule == dtypes.ScheduleType.Sequential:
            # Sequential dependency edge
            return
        else:
            raise LookupError("Memlet does not point to any of the nodes")

        if isinstance(dst_node, nodes.Tasklet):
            # Copy into tasklet
            stream.write(
                "    " + self.memlet_definition(sdfg, memlet, False, vconn, dst_node.in_connectors[vconn]),
                cfg,
                state_id,
                [src_node, dst_node],
            )
            return
        elif isinstance(src_node, nodes.Tasklet):
            # Copy out of tasklet
            stream.write(
                "    " + self.memlet_definition(sdfg, memlet, True, uconn, src_node.out_connectors[uconn]),
                cfg,
                state_id,
                [src_node, dst_node],
            )
            return
        else:  # Copy array-to-array
            src_nodedesc = src_node.desc(sdfg)
            dst_nodedesc = dst_node.desc(sdfg)

            if write:
                vconn = self.ptr(dst_node.data, dst_nodedesc, sdfg)
            ctype = dst_nodedesc.dtype.ctype

            #############################################
            # Corner cases

            # Setting a reference
            if isinstance(dst_nodedesc, data.Reference) and orig_vconn == "set":
                srcptr = self.ptr(src_node.data, src_nodedesc, sdfg)
                defined_type, _ = self._dispatcher.defined_vars.get(srcptr)
                # A reference is a plain pointer, but it may be set from a read-only (const-qualified) argument,
                # e.g. an input array of a nested SDFG; cast to the reference's own pointer type.
                stream.write(
                    "%s = (%s)(%s);"
                    % (
                        vconn,
                        dtypes.pointer(dst_nodedesc.dtype).ctype,
                        cpp.cpp_ptr_expr(sdfg, memlet, defined_type, codegen=self),
                    ),
                    cfg,
                    state_id,
                    [src_node, dst_node],
                )
                return

            # Writing from/to a stream
            if isinstance(sdfg.arrays[memlet.data], data.Stream) or (
                isinstance(src_node, nodes.AccessNode) and isinstance(src_nodedesc, data.Stream)
            ):
                # Identify whether a stream is writing to an array
                if isinstance(dst_nodedesc, (data.Scalar, data.Array)) and isinstance(src_nodedesc, data.Stream):
                    # Stream -> Array - pop bulk
                    if is_array_stream_view(sdfg, dfg, src_node):
                        return  # Do nothing (handled by ArrayStreamView)

                    array_subset = memlet.subset if memlet.data == dst_node.data else memlet.other_subset
                    if array_subset is None:  # Need to use entire array
                        array_subset = subsets.Range.from_array(dst_nodedesc)

                    # stream_subset = (memlet.subset
                    #                  if memlet.data == src_node.data else
                    #                  memlet.other_subset)
                    stream_subset = memlet.subset
                    if memlet.data != src_node.data and memlet.other_subset:
                        stream_subset = memlet.other_subset

                    stream_expr = cpp.cpp_offset_expr(src_nodedesc, stream_subset)
                    array_expr = cpp.cpp_offset_expr(dst_nodedesc, array_subset)
                    assert functools.reduce(lambda a, b: a * b, src_nodedesc.shape, 1) == 1
                    stream.write(
                        f"{self.ptr(src_node.data, src_nodedesc, sdfg)}.pop(&{self.ptr(dst_node.data, dst_nodedesc, sdfg)}[{array_expr}], {cpp.sym2cpp(array_subset.num_elements())});",
                        cfg,
                        state_id,
                        [src_node, dst_node],
                    )
                    return
                # Array -> Stream - push bulk
                if isinstance(src_nodedesc, (data.Scalar, data.Array)) and isinstance(dst_nodedesc, data.Stream):
                    if isinstance(src_nodedesc, data.Scalar):
                        stream.write(
                            f"{self.ptr(dst_node.data, dst_nodedesc, sdfg)}.push({self.ptr(src_node.data, src_nodedesc, sdfg)});",
                            cfg,
                            state_id,
                            [src_node, dst_node],
                        )
                    elif hasattr(src_nodedesc, "src"):  # Array-stream view, ``src`` set by is_array_stream_view
                        stream.write(
                            f"{self.ptr(dst_node.data, dst_nodedesc, sdfg)}.push({self.ptr(src_nodedesc.src, sdfg.arrays[src_nodedesc.src], sdfg)});",
                            cfg,
                            state_id,
                            [src_node, dst_node],
                        )
                    else:
                        # The memlet narrows the connector's container to the element being pushed
                        push_subset = memlet.subset
                        if memlet.data != src_node.data and memlet.other_subset:
                            push_subset = memlet.other_subset
                        if push_subset is None:
                            push_subset = subsets.Range.from_array(src_nodedesc)
                        copysize = " * ".join([cpp.sym2cpp(s) for s in push_subset.size()])
                        stream.write(
                            f"{self.ptr(dst_node.data, dst_nodedesc, sdfg)}.push(&{self.ptr(src_node.data, src_nodedesc, sdfg)}[{cpp.cpp_offset_expr(src_nodedesc, push_subset)}], {copysize});",
                            cfg,
                            state_id,
                            [src_node, dst_node],
                        )
                    return
                else:
                    # Unknown case
                    raise NotImplementedError

            #############################################

            state_dfg: SDFGState = cfg.nodes()[state_id]

            copy_shape, src_strides, dst_strides, src_expr, dst_expr = cpp.memlet_copy_to_absolute_strides(
                self._dispatcher, sdfg, state_dfg, edge, src_node, dst_node
            )

            # Which numbers to include in the variable argument part
            dynshape, dynsrc, dyndst = 1, 1, 1

            # Dynamic copy dimensions
            if any(symbolic.issymbolic(s, sdfg.constants) for s in copy_shape):
                copy_tmpl = "Dynamic<{type}, {veclen}, {aligned}, {dims}>".format(
                    type=ctype,
                    veclen=1,  # Taken care of in "type"
                    aligned="false",
                    dims=len(copy_shape),
                )
            else:  # Static copy dimensions
                copy_tmpl = "<{type}, {veclen}, {aligned}, {dims}>".format(
                    type=ctype,
                    veclen=1,  # Taken care of in "type"
                    aligned="false",
                    dims=", ".join(cpp.sym2cpp(copy_shape)),
                )
                dynshape = 0

            # Constant src/dst dimensions
            if not any(symbolic.issymbolic(s, sdfg.constants) for s in dst_strides):
                # Constant destination
                shape_tmpl = "template ConstDst<{}>".format(", ".join(cpp.sym2cpp(dst_strides)))
                dyndst = 0
            elif not any(symbolic.issymbolic(s, sdfg.constants) for s in src_strides):
                # Constant source
                shape_tmpl = "template ConstSrc<{}>".format(", ".join(cpp.sym2cpp(src_strides)))
                dynsrc = 0
            else:
                # Both dynamic
                shape_tmpl = "Dynamic"

            # Parameter pack handling
            stride_tmpl_args = [0] * (dynshape + dynsrc + dyndst) * len(copy_shape)
            j = 0
            for shape, src, dst in zip(copy_shape, src_strides, dst_strides):
                if dynshape > 0:
                    stride_tmpl_args[j] = shape
                    j += 1
                if dynsrc > 0:
                    stride_tmpl_args[j] = src
                    j += 1
                if dyndst > 0:
                    stride_tmpl_args[j] = dst
                    j += 1

            copy_args = (
                [src_expr, dst_expr]
                + ([] if memlet.wcr is None else [cpp.unparse_cr(sdfg, memlet.wcr, dst_nodedesc.dtype)])
                + cpp.sym2cpp(stride_tmpl_args)
            )

            # Instrumentation: Pre-copy
            for instr in self._dispatcher.instrumentation.values():
                if instr is not None:
                    instr.on_copy_begin(
                        sdfg,
                        cfg,
                        state_dfg,
                        src_node,
                        dst_node,
                        edge,
                        stream,
                        None,
                        copy_shape,
                        src_strides,
                        dst_strides,
                    )

            nc = True
            if memlet.wcr is not None:
                nc = not cpp.is_write_conflicted(dfg, edge, sdfg_schedule=self._toplevel_schedule)
            if nc:
                stream.write(
                    """
                    dace::CopyND{copy_tmpl}::{shape_tmpl}::{copy_func}(
                        {copy_args});""".format(
                        copy_tmpl=copy_tmpl,
                        shape_tmpl=shape_tmpl,
                        copy_func="Copy" if memlet.wcr is None else "Accumulate",
                        copy_args=", ".join(copy_args),
                    ),
                    cfg,
                    state_id,
                    [src_node, dst_node],
                )
            elif dynshape == 1:
                warnings.warn(
                    "Performance warning: Emitting dynamically-shaped atomic write-conflict resolution of an array."
                )
                stream.write(
                    """
                        dace::CopyND{copy_tmpl}::{shape_tmpl}::Accumulate_atomic(
                        {copy_args});""".format(
                        copy_tmpl=copy_tmpl,
                        shape_tmpl=shape_tmpl,
                        copy_args=", ".join(copy_args),
                    ),
                    cfg,
                    state_id,
                    [src_node, dst_node],
                )
            elif copy_shape == [1]:  # Special case: accumulating one element
                dst_expr = self.memlet_view_ctor(sdfg, memlet, dst_nodedesc.dtype, True)
                stream.write(
                    self.write_and_resolve_expr(sdfg, memlet, nc, dst_expr, pointee(src_expr), dtype=dst_nodedesc.dtype)
                    + ";",
                    cfg,
                    state_id,
                    [src_node, dst_node],
                )
            else:
                warnings.warn(
                    "Minor performance warning: Emitting statically-"
                    "shaped atomic write-conflict resolution of an array."
                )
                stream.write(
                    """
                        dace::CopyND{copy_tmpl}::{shape_tmpl}::Accumulate_atomic(
                        {copy_args});""".format(
                        copy_tmpl=copy_tmpl,
                        shape_tmpl=shape_tmpl,
                        copy_args=", ".join(copy_args),
                    ),
                    cfg,
                    state_id,
                    [src_node, dst_node],
                )

        #############################################################
        # Instrumentation: Post-copy
        for instr in self._dispatcher.instrumentation.values():
            if instr is not None:
                instr.on_copy_end(sdfg, cfg, state_dfg, src_node, dst_node, edge, stream, None)
        #############################################################

    ###########################################################################
    # Memlet handling

    def write_and_resolve_expr(
        self, sdfg: SDFG, memlet: mmlt.Memlet, nc: bool, outname: str, inname: str, indices=None, dtype=None
    ):
        """
        Emits a conflict resolution call from a memlet.
        """

        redtype = operations.detect_reduction_type(memlet.wcr)
        # Enclosing GPU thread-block map folds this target via a tree reduction: accumulate the
        # value into this thread's private register partial (no atomic) and let ``gpucub::BlockReduce``
        # at the map exit drain it (one atomic per block). Emitting the per-thread atomic here would
        # both contend and, with the block fold, double-count. The partial is a register array whose
        # index is the accumulator offset relative to the reduced range base, so a single scalar
        # accumulator (``base``-offset 0, one slot) and a length-``m`` subset reduction share a path.
        cover = self._gpu_block_reduction_covered.get(memlet.data)
        if cover is not None and cover["sdfg"] is sdfg:
            slot = gpu_block_reduction_write_slot(
                memlet.subset, cover["base"], cover["m"], sdfg.arrays[memlet.data].strides
            )
            # A vector into the shared copy has no atomic fold here: it commits to memory directly instead
            if cover["shared"] and isinstance(dtype, dtypes.vector):
                slot = None
            # A subscripted write (``o[ix] = v``) lands ``indices`` past the subset's start, as the direct path's
            # pointer does; one subscripted otherwise goes to memory, the partial left at the identity
            if slot is not None and indices is not None and not isinstance(indices, str):
                slot = None
            if slot is not None:
                lhs = f"{cover['partial']}[{sym2cpp(slot)}{'' if indices is None else f' + {indices}'}]"
                # Vector value, scalar partial: horizontal fold first, as the atomic path below does.
                if isinstance(dtype, dtypes.vector):
                    if cpf_lowering.standalone():
                        raise NotImplementedError(
                            f"CPF cannot render the vector WCR on {memlet.data}: the "
                            "horizontal fold is the DaCe runtime template dace::wcr_fixed. "
                            "Scalarize the map before rendering."
                        )
                    return (
                        f"dace::wcr_fixed<{cover['credtype']}, {cover['ctype']}>::"
                        f"vreduce<{dtype.veclen}>(&{lhs}, {inname})"
                    )
                if cpf_lowering.standalone():
                    # The partial is this thread's own REGISTER slot, so the write cannot conflict:
                    # the plain read-modify-write is the whole of it, and the one atomic the fold
                    # needs is emitted by drain_gpu_block_reduction at the map exit.
                    value = self.standalone_wcr_value(
                        sdfg, memlet, redtype, lhs, inname, f"{memlet.data}[{memlet.subset}]"
                    )
                    return f"{lhs} = {value}"
                if cover["shared"]:
                    # The block's copy: other threads of the block update it too
                    element = lhs[len(cover["partial"]) :]

                    def into(copy: dict) -> str:
                        return (
                            f"dace::wcr_fixed<{cover['credtype']}, {cover['ctype']}>::reduce_atomic("
                            f"&{copy['copy']}{element}, {inname})"
                        )

                    def direct() -> str:
                        # No copy fits at run time: the global atomic, as without one
                        del self._gpu_block_reduction_covered[memlet.data]
                        try:
                            return self.write_and_resolve_expr(sdfg, memlet, nc, outname, inname, indices, dtype)
                        finally:
                            self._gpu_block_reduction_covered[memlet.data] = cover

                    return block_private_select(cover["copies"], into, direct)
                return f"{lhs} = dace::_wcr_fixed<{cover['credtype']}, {cover['ctype']}>()({lhs}, {inname})"
        # Skip the atomic call entirely when an enclosing OMP map has put this
        # target in a ``reduction(...)`` clause -- the OMP runtime privatizes
        # the variable per thread and tree-reduces at the end, so adding an
        # atomic on top is strictly wasted work.
        # A sequential map hoisted this accumulator into a local scalar: accumulate there. The
        # subset has to match the one the hoist was taken for -- a different element of the same
        # array is a different location and still goes to memory.
        for frame in reversed(self._seq_accumulator_stack):
            acc = frame.get(memlet.data)
            # Only in the SDFG that holds it: a function a loop body was outlined to names its own container, a
            # pointer to the held variable, and folding into the caller's register name there assigns the pointer
            if acc is not None and acc["sdfg"] is sdfg and str(memlet.subset) == str(acc["subset"]):
                if acc["op"] in ("min", "max"):
                    than = "<" if acc["op"] == "min" else ">"
                    return f"{acc['var']} = ({inname}) {than} {acc['var']} ? ({inname}) : {acc['var']}"
                return f"{acc['var']} = {acc['var']} {acc['op']} ({inname})"
        _omp_covered = any(memlet.data in frame for frame in self._omp_reduction_scope_stack)
        # A range-privatized accumulator a thread may instead update in place: atomic under its flag.
        rp_flag = self._range_private_flag(memlet.data) if _omp_covered else None
        if rp_flag is not None and isinstance(dtype, dtypes.vector):
            _omp_covered, nc = False, False
        atomic = "" if (nc or _omp_covered) else "_atomic"
        wcr_desc = sdfg.arrays[memlet.data]
        ptrname = self.ptr(memlet.data, wcr_desc, sdfg)
        # Readable path inlines pure-Reduce outputs out of their allocating scope, so the target may
        # be declared at a broader scope but absent from the live defined_vars stack at the write
        # site; resolve from declared_arrays first, falling back to defined_vars. Legacy never inlines
        # reductions, so it keeps the original defined_vars lookup -- byte-identical to before.
        if cpp.readable_cpu_codegen_active():
            is_global = wcr_desc.lifetime in (
                dtypes.AllocationLifetime.Global,
                dtypes.AllocationLifetime.Persistent,
                dtypes.AllocationLifetime.External,
            )
            try:
                defined_type, _ = self._dispatcher.declared_arrays.get(ptrname, is_global=is_global)
            except KeyError:
                defined_type, _ = self._dispatcher.defined_vars.get(ptrname, is_global=is_global)
        else:
            defined_type, _ = self._dispatcher.defined_vars.get(ptrname)
        if isinstance(indices, str):
            ptr = f"{cpp.cpp_ptr_expr(sdfg, memlet, defined_type, codegen=self)} + {indices}"
        else:
            ptr = cpp.cpp_ptr_expr(sdfg, memlet, defined_type, indices=indices, codegen=self)
        lvalue = self.memlet_lvalue(sdfg, memlet, ptr)

        # An OMP ``reduction(op:var)`` clause target: the clause privatizes the scalar
        # per thread and tree-reduces at the end, so the body accumulates into the private
        # copy directly. For an op with a plain C++ infix operator (``+``/``*``/bitwise/
        # logical) emit that -- no ``wcr_fixed`` helper, which is redundant machinery on an
        # already-privatized scalar. ``min`` / ``max`` have no infix operator, so they fall
        # through to the ``wcr_fixed<...>::reduce`` emission below, which is already the
        # NON-atomic form here (``atomic`` was cleared to "" for an omp-covered target) and
        # matches the reduction runtime's ``::min`` / ``::max`` bit-for-bit.
        if _omp_covered:
            omp_op = _REDUCTION_TO_OMP_OP.get(redtype)
            if rp_flag is not None and cpf_lowering.standalone():
                # The thread's flag picks the shared rows (atomic) or its private rows (plain update)
                base = dtype.base_type if isinstance(dtype, dtypes.pointer) else dtype
                shared = self.standalone_atomic_wcr(sdfg, memlet, redtype, ptr, inname, base, memlet.data)
                plain = self.standalone_wcr(sdfg, memlet, redtype, ptr, inname, base, False)
                return f"if ({rp_flag}) {{\n{shared};\n}} else {{\n{plain};\n}}"
            if rp_flag is not None:
                credtype = "dace::ReductionType::" + str(redtype)[str(redtype).find(".") + 1 :]
                return (
                    f"({rp_flag} ? (void)dace::wcr_fixed<{credtype}, {wcr_desc.dtype.ctype}>::reduce_atomic("
                    f"{ptr}, {inname}) : (void)({lvalue} = {lvalue} {omp_op} ({inname})))"
                )
            if omp_op in ("+", "*", "&", "|", "^", "&&", "||"):
                return f"{lvalue} = {lvalue} {omp_op} ({inname})"

        if isinstance(dtype, dtypes.pointer):
            dtype = dtype.base_type

        if cpf_lowering.standalone():
            return self.standalone_wcr(sdfg, memlet, redtype, ptr, inname, dtype, bool(atomic))

        # If there is a type mismatch and more than one element is used, cast
        # pointer (vector->vector WCR). Otherwise, generate vector->scalar
        # (horizontal) reduction.
        vec_prefix = ""
        vec_suffix = ""
        dst_dtype = sdfg.arrays[memlet.data].dtype
        if isinstance(dtype, dtypes.vector) and not isinstance(dst_dtype, dtypes.vector):
            if memlet.subset.num_elements() != 1:
                ptr = f"({dtype.ctype} *)({ptr})"
            else:
                vec_prefix = "v"
                vec_suffix = f"<{dtype.veclen}>"
                dtype = dtype.base_type
        func = f"{vec_prefix}reduce{atomic}{vec_suffix}"

        # Special call for detected reduction types
        if redtype != dtypes.ReductionType.Custom:
            credtype = "dace::ReductionType::" + str(redtype)[str(redtype).find(".") + 1 :]
            return f"dace::wcr_fixed<{credtype}, {dtype.ctype}>::{func}({ptr}, {inname})"

        # General reduction
        custom_reduction = cpp.unparse_cr(sdfg, memlet.wcr, dtype)
        # The lambda is an argument, not a named local: two custom reductions in one scope must not redefine a name
        return f"dace::wcr_custom<{dtype.ctype}>::{func}({custom_reduction}, {ptr}, {inname})"

    #: WCR operators ``omp atomic update`` accepts on the ``x = x op expr`` form. ``min``/``max`` take
    #: ``atomic compare`` (``cpf_atomic_max`` / ``cpf_atomic_min``), ``&&``/``||`` an ``atomic write``,
    #: and anything else a compare-and-swap loop: a conflicting accumulation never takes a critical section.
    _CPF_ATOMIC_OPS = ("+", "*", "&", "|", "^")

    def standalone_atomic_wcr(self, sdfg: SDFG, memlet, redtype, ptr: str, inname: str, dtype, target: str) -> str:
        """A conflicting accumulation, in the target's own vocabulary and with the hint that says so.

        See :meth:`standalone_wcr` for why this is rendered rather than refused. The comment is not
        decoration: an atomic accumulation is the shape a program has when its parallelization was
        NOT resolved into a tree reduction, and a reader comparing CPF output across kernels needs
        to see which ones are in that shape.

        On the HOST that vocabulary is OpenMP's. On a DEVICE it cannot be: an ``omp atomic update``
        inside a ``__global__`` function is ignored by the device compiler, so the pragma would
        render a plain racing read-modify-write that still compiles and still produces numbers --
        the exact failure mode CPF's gate exists to prevent. The device spelling is
        :data:`~dace.cpf_lowering.HIP_DEVICE_BLOCKS`'s ``cpf_gpu_atomic``, which applies the same
        combination through one ``atomicCAS`` loop.

        :raises NotImplementedError: for a vector-typed WCR, which has no scalar location to lock, and for a
                                     complex accumulation other than a sum, which no atomic covers.
        """
        if isinstance(dtype, dtypes.vector):
            raise NotImplementedError(
                f"CPF cannot render the conflicting vector WCR on {target}: an atomic needs "
                "one scalar location. Scalarize the map before rendering."
            )
        op = _REDUCTION_TO_OMP_OP.get(redtype)
        hint = atomic_hint(memlet, op) if cpf_lowering.hint_detail() is cpf_lowering.HintDetail.PROOFS else ""
        if cpf_lowering.device():
            return hint + standalone_gpu_atomic(
                self.standalone_wcr_operator(sdfg, memlet, redtype, dtype, target), ptr, inname, redtype, dtype.ctype
            )
        c_dialect = cpf_lowering.standalone_c()
        # Multi-statement forms are one block; the semicolon the caller appends is then an empty statement.
        if dtype.is_complex():
            # OpenMP atomics take real scalars; a sum is one per component, a product or custom fold has none.
            if op != "+":
                raise NotImplementedError(
                    f"CPF has no atomic form for the conflicting {redtype} on complex {target}: only a sum splits "
                    "into per-component atomics. Tree-reduce it before rendering."
                )
            part = "float" if dtype == dtypes.complex64 else "double"
            parts = f"(({part} *)({ptr}))" if c_dialect else f"reinterpret_cast<{part} *>({ptr})"
            real, imag = (
                (f"creal({inname})", f"cimag({inname})") if c_dialect else (f"({inname}).real()", f"({inname}).imag()")
            )
            return (
                f"{hint}{{\n#pragma omp atomic update\n{parts}[0] += {real};\n"
                f"#pragma omp atomic update\n{parts}[1] += {imag};\n}}"
            )
        if op in self._CPF_ATOMIC_OPS:
            body = self.standalone_wcr(sdfg, memlet, redtype, ptr, inname, dtype, atomic=False)
            return f"{hint}#pragma omp atomic update\n{body}"
        if op in ("max", "min"):
            helper = f"cpf_atomic_{op}_{dtype.to_string()}" if c_dialect else f"cpf_atomic_{op}"
            return f"{hint}{helper}({ptr}, {inname})"
        if op in ("&&", "||"):
            # Only a falsy (``&&``) or truthy (``||``) value changes the accumulator, and then to a constant.
            guard, value = (f"!({inname})", 0) if op == "&&" else (f"{inname}", 1)
            return f"{hint}if ({guard}) {{\n#pragma omp atomic write\n{self.memlet_lvalue(sdfg, memlet, ptr)} = {value};\n}}"
        # Any other fold (a custom resolution, ``-``, ``/``): compare-and-swap until no other writer intervened.
        folded = self.standalone_wcr_value(sdfg, memlet, redtype, "cpf_seen", inname, target, dtype)
        ctype = dtype.ctype
        lvalue = self.memlet_lvalue(sdfg, memlet, ptr)
        return (
            f"{hint}{{\n{ctype} cpf_seen, cpf_next;\n"
            "#if defined(__NVCOMPILER)\n"
            f"__atomic_load({ptr}, &cpf_seen, __ATOMIC_RELAXED);\n"
            f"do {{ cpf_next = {folded}; }} while (!__atomic_compare_exchange({ptr}, &cpf_seen, &cpf_next, 0, "
            "__ATOMIC_RELAXED, __ATOMIC_RELAXED));\n"
            "#else\n"
            "int cpf_done = 0;\n"
            "while (!cpf_done) {\n"
            f"#pragma omp atomic read\ncpf_seen = {lvalue};\n"
            f"cpf_next = {folded};\n"
            f"#pragma omp atomic compare capture\n{{ cpf_done = {lvalue} == cpf_seen; if (cpf_done) {{ {lvalue} = cpf_next; }} }}\n"
            "if (cpf_seen != cpf_seen) break;  // a NaN accumulator never compares equal; it stays NaN\n"
            "}\n"
            "#endif\n"
            "}"
        )

    def memlet_lvalue(self, sdfg: SDFG, memlet, ptr: str) -> str:
        """The lvalue ``*(ptr)`` of ``memlet``'s target; the readable generator names an element as its reads do."""
        return pointee(ptr)

    def standalone_wcr_value(
        self,
        sdfg: SDFG,
        memlet,
        redtype,
        lhs: str,
        rhs: str,
        target: str,
        value_dtype: dtypes.typeclass | None = None,
    ) -> str:
        """The CPF expression folding ``rhs`` into ``lhs``, whatever the two operands are.

        Split out of :meth:`standalone_wcr` because the same combination is needed in three places
        that share no pointer: the read-modify-write below, the register partial a GPU block fold
        accumulates into, and the binary operator that fold and its atomic take as an argument.

        :param sdfg: the SDFG owning the memlet, for unparsing a custom resolution.
        :param memlet: the memlet carrying the WCR.
        :param redtype: the detected reduction type.
        :param lhs: the accumulator operand, already spelled as the caller wants to read it.
        :param rhs: the incoming value.
        :param target: the accumulated location, for the message.
        :param value_dtype: the type of ``rhs``. With the accumulator's own type it names the typed C
                            ``min``/``max`` helper; ``None`` where no C rendering reaches.
        :raises NotImplementedError: for a resolution no standalone spelling covers.
        """
        types = None
        if value_dtype is not None:
            accumulator = sdfg.arrays[memlet.data].dtype
            types = (accumulator.to_string(), value_dtype.to_string())
        expression = standalone_wcr_expression(redtype, lhs, rhs, types)
        if expression is not None:
            return expression
        if redtype is dtypes.ReductionType.Custom:
            # Not conflicting by here, so the runtime would take ``wcr_custom<T>::reduce``, which is
            # ``*ptr = wcr(*ptr, value)`` with no critical section. Inlining the body reproduces that
            # without a lambda, which the C dialect could not spell. ``Sub`` and ``Div`` arrive here
            # too: no OpenMP clause names them, so they detect as Custom.
            return cpp.unparse_cr_inline(sdfg, memlet.wcr, (lhs, f"({rhs})"))
        raise NotImplementedError(
            f"CPF has no standalone spelling for the {redtype} write-conflict resolution "
            f"on {target}; it is provided by the DaCe reduction runtime."
        )

    def standalone_wcr_operator(self, sdfg: SDFG, memlet, redtype, dtype, target: str) -> str:
        """The resolution as a C++ BINARY FUNCTOR, for a device fold that takes one as an argument.

        ``gpucub::BlockReduce::Reduce`` and ``cpf_gpu_atomic`` both want an operator object where
        the runtime passes ``dace::_wcr_fixed<...>()``; a lambda over
        :meth:`standalone_wcr_value` is that object with no runtime template behind it.

        :param dtype: the element type, which names the lambda's parameters.
        :returns: the lambda expression.
        """
        value = self.standalone_wcr_value(sdfg, memlet, redtype, "__cpf_acc", "__cpf_val", target)
        return f"[] (const {dtype.ctype} &__cpf_acc, const {dtype.ctype} &__cpf_val) {{ return {value}; }}"

    def standalone_wcr(self, sdfg: SDFG, memlet, redtype, ptr: str, inname: str, dtype, atomic: bool) -> str:
        """The CPF spelling of a conflict resolution, or a refusal.

        Two of the three forms are TREE-reducible: one an enclosing OpenMP map folds through a
        ``reduction(op:...)`` clause, and one that has no conflict at all (``nc``) and so is a plain
        read-modify-write. The third is a per-element atomic, which the runtime provides as
        ``dace::wcr_fixed<...>::reduce_atomic`` -- a symbol CPF does not have.

        That third form is rendered, not refused, from OpenMP's own vocabulary and never as a critical
        section: ``omp atomic update`` where the operator is one atomic admits, ``atomic compare`` for
        min/max, ``atomic write`` for a logical fold, a compare-and-swap loop otherwise. Refusing it
        loses the kernel entirely, and a rendering that drops a kernel says less about the program
        than one that shows an unresolved accumulation and SAYS SO. The hint above the statement is
        the honest part: this accumulation serializes, and reducing it is an optimization the
        canonicalization did not find. llr scatter_accum_dup is the whole of that case here -- a
        scatter whose index array may repeat.

        :param sdfg: the SDFG owning the memlet, for unparsing a custom resolution.
        :param memlet: the memlet carrying the WCR, for the message.
        :param redtype: the detected reduction type.
        :param ptr: the C++ pointer expression for the target element.
        :param inname: the value being accumulated.
        :param dtype: the element type.
        :param atomic: whether the write conflicts (no enclosing fold, more than one writer).
        :returns: the C++ statement performing the accumulation.
        :raises NotImplementedError: for a conflicting, custom or vector-typed WCR.
        """
        target = f"{memlet.data}[{memlet.subset}]"
        if atomic:
            return self.standalone_atomic_wcr(sdfg, memlet, redtype, ptr, inname, dtype, target)
        if isinstance(dtype, dtypes.vector):
            raise NotImplementedError(
                f"CPF cannot render the vector WCR on {target}: the vector type is a DaCe "
                "runtime template. Scalarize the map before rendering."
            )
        lvalue = self.memlet_lvalue(sdfg, memlet, ptr)
        return f"{lvalue} = {self.standalone_wcr_value(sdfg, memlet, redtype, lvalue, inname, target, dtype)}"

    def process_out_memlets(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        state_id: int,
        node: nodes.Node,
        dfg: StateSubgraphView,
        dispatcher: TargetDispatcher,
        result: CodeIOStream,
        locals_defined: bool,
        function_stream: CodeIOStream,
        skip_wcr: bool = False,
        codegen: TargetCodeGenerator | None = None,
    ):
        codegen = codegen if codegen is not None else self
        state: SDFGState = cfg.nodes()[state_id]
        scope_dict = state.scope_dict()

        for edge in dfg.out_edges(node):
            _, uconn, v, _, memlet = edge
            if skip_wcr and memlet.wcr is not None:
                continue
            dst_edge = dfg.memlet_path(edge)[-1]
            dst_node = dst_edge.dst

            # Target is neither a data nor a tasklet node, or a GPU stream handle, which moves no data
            if moves_no_data_to(node, dst_node, state):
                continue

            # Skip array->code (will be handled as a tasklet input)
            if isinstance(node, nodes.AccessNode) and isinstance(v, nodes.CodeNode):
                continue

            # If the memlet is not pointing to a data node (e.g. tasklet), then
            # the tasklet will take care of the copy
            if not isinstance(dst_node, nodes.AccessNode):
                continue
            # If the memlet is pointing into an array in an inner scope, then
            # the inner scope (i.e., the output array) must handle it
            if scope_dict[node] != scope_dict[dst_node] and scope_contains_scope(scope_dict, node, dst_node):
                continue

            # Array to tasklet (path longer than 1, handled at tasklet entry)
            if node == dst_node:
                continue

            # Tasklet -> array with a memlet. Writing to array is emitted only if the memlet is not empty
            if isinstance(node, nodes.CodeNode) and not edge.data.is_empty():
                if uconn and not self._connector_needs_copy(node, uconn):
                    # Inlined by InlineTaskletConnectors: the body writes the array
                    # directly, so no copy-out is emitted.
                    continue
                if not uconn:
                    raise SyntaxError(
                        f"Cannot copy memlet without a local connector: {str(edge.src)} to {str(edge.dst)}"
                    )

                conntype = node.out_connectors[uconn]
                is_scalar = not isinstance(conntype, dtypes.pointer)
                if isinstance(conntype, dtypes.pointer) and sdfg.arrays[memlet.data].dtype == conntype:
                    is_scalar = True  # Pointer to pointer assignment
                is_stream = isinstance(sdfg.arrays[memlet.data], data.Stream)
                is_refset = isinstance(sdfg.arrays[memlet.data], data.Reference) and dst_edge.dst_conn == "set"

                if (is_scalar and not memlet.dynamic and not is_stream) or is_refset:
                    out_local_name = "    __" + uconn
                    in_local_name = uconn
                    if not locals_defined:
                        out_local_name = codegen.memlet_ctor(sdfg, memlet, node.out_connectors[uconn], True)
                        in_memlets = [d for _, _, _, _, d in dfg.in_edges(node)]
                        assert len(in_memlets) == 1
                        in_local_name = codegen.memlet_ctor(sdfg, in_memlets[0], node.out_connectors[uconn], False)

                    if memlet.wcr is not None:
                        nc = not cpp.is_write_conflicted(dfg, edge, sdfg_schedule=self._toplevel_schedule)
                        write_expr = (
                            codegen.write_and_resolve_expr(
                                sdfg, memlet, nc, out_local_name, in_local_name, dtype=node.out_connectors[uconn]
                            )
                            + ";"
                        )
                    else:
                        if isinstance(node, nodes.NestedSDFG):
                            # This case happens with nested SDFG outputs,
                            # which we skip since the memlets are references
                            continue
                        desc = sdfg.arrays[memlet.data]
                        ptrname = codegen.ptr(memlet.data, desc, sdfg)
                        is_global = desc.lifetime in (
                            dtypes.AllocationLifetime.Global,
                            dtypes.AllocationLifetime.Persistent,
                            dtypes.AllocationLifetime.External,
                        )
                        try:
                            defined_type, _ = self._dispatcher.declared_arrays.get(ptrname, is_global=is_global)
                        except KeyError:
                            defined_type, _ = self._dispatcher.defined_vars.get(ptrname, is_global=is_global)

                        if defined_type == DefinedType.Scalar:
                            mname = codegen.ptr(memlet.data, desc, sdfg)
                            write_expr = f"{mname} = {in_local_name};"
                        elif defined_type == DefinedType.Pointer and is_refset:
                            mname = codegen.ptr(memlet.data, desc, sdfg)
                            write_expr = f"{mname} = {in_local_name};"
                        else:
                            desc_dtype = desc.dtype
                            expr = cpp.cpp_array_expr(sdfg, memlet, codegen=codegen)
                            write_expr = codegen.make_ptr_assignment(in_local_name, conntype, expr, desc_dtype)

                    # Write out
                    result.write(write_expr, cfg, state_id, node)

            # Dispatch array-to-array outgoing copies here
            elif isinstance(node, nodes.AccessNode):
                if dst_node != node and not isinstance(dst_node, nodes.Tasklet):
                    dispatcher.dispatch_copy(
                        node,
                        dst_node,
                        edge,
                        sdfg,
                        cfg,
                        dfg,
                        state_id,
                        function_stream,
                        result,
                    )

    def make_ptr_assignment(self, src_expr, src_dtype, dst_expr, dst_dtype, codegen=None):
        """
        Write source to destination, where the source is a scalar, and the
        destination is a pointer.

        :return: String of C++ performing the write.
        """
        codegen = codegen or self
        # If there is a type mismatch, cast pointer
        dst_expr = codegen.make_ptr_vector_cast(dst_expr, dst_dtype, src_dtype, True, DefinedType.Pointer)
        return f"{dst_expr} = {src_expr};"

    def memlet_view_ctor(self, sdfg: SDFG, memlet: mmlt.Memlet, dtype, is_output: bool) -> str:
        memlet_params = []

        memlet_name = self.ptr(memlet.data, sdfg.arrays[memlet.data], sdfg)
        def_type, _ = self._dispatcher.defined_vars.get(memlet_name)

        if def_type == DefinedType.Pointer:
            memlet_expr = memlet_name  # Common case
        elif def_type == DefinedType.Scalar:
            memlet_expr = "&" + memlet_name
        else:
            raise TypeError(f"Unsupported connector type {def_type}")

        if isinstance(memlet.subset, subsets.Range):
            dims = len(memlet.subset.ranges)
            offset = cpp.cpp_offset_expr(sdfg.arrays[memlet.data], memlet.subset)
            if offset == "0":
                memlet_params.append(memlet_expr)
            else:
                if def_type != DefinedType.Pointer:
                    raise cgx.CodegenError(f"Cannot offset address of connector {memlet_name} of type {def_type}")
                memlet_params.append(memlet_expr + " + " + offset)

            # Dimensions to remove from view (due to having one value)
            indexdims = []
            strides = sdfg.arrays[memlet.data].strides

            # Figure out dimensions for scalar version
            dimlen = dtype.veclen if isinstance(dtype, dtypes.vector) else 1
            for dim, (rb, re, rs) in enumerate(memlet.subset.ranges):
                try:
                    # Check for number of elements in contiguous dimension
                    # (with respect to vector length)
                    if strides[dim] == 1 and (re - rb) == dimlen - 1:
                        indexdims.append(dim)
                    elif (re - rb) == 0:  # Elements in other dimensions
                        indexdims.append(dim)
                except TypeError:
                    # Cannot determine truth value of Relational
                    pass

            # Remove index (one scalar) dimensions
            dims -= len(indexdims)

            if dims > 0:
                strides = memlet.subset.absolute_strides(strides)
                # Filter out index dims
                strides = [s for i, s in enumerate(strides) if i not in indexdims]
                # Use vector length to adapt strides
                for i in range(len(strides) - 1):
                    strides[i] /= dimlen
                memlet_params.extend(sym2cpp(strides))
                dims = memlet.subset.data_dims()

        else:
            raise RuntimeError('Memlet type "%s" not implemented' % memlet.subset)

        # If there is a type mismatch, cast pointer (used in vector
        # packing/unpacking)
        if dtype != sdfg.arrays[memlet.data].dtype:
            memlet_params[0] = f"({dtype.ctype} *)({memlet_params[0]})"

        return "dace::ArrayView%s<%s, %d, 1, 1> (%s)" % (
            "Out" if is_output else "In",
            dtype.ctype,
            dims,
            ", ".join(memlet_params),
        )

    def defined_type(self, sdfg: SDFG, ptr: str, desc: data.Data, is_global: bool) -> tuple[DefinedType, str]:
        """The defined type and C type of the container ``ptr`` names. An array sized by a symbol that is not free
        is declared at SDFG scope but allocated where its size is known -- in a state that dominates its
        accesses, whose scope ends before the accesses' states are generated -- so its declaration holds the
        type. A View is looked up the same way: its view edge is not at hand here."""
        dependent_shape = (
            isinstance(desc, data.Array)
            and not isinstance(desc, data.View)
            and any(str(s) not in self._frame.symbols_and_constants(sdfg) for s in self._frame.free_symbols(desc))
        )
        if not ((dependent_shape or isinstance(desc, data.View)) and self._dispatcher.declared_arrays.has(ptr)):
            return self._dispatcher.defined_vars.get(ptr, is_global=is_global)
        var_type, ctypedef = self._dispatcher.declared_arrays.get(ptr)
        # declared_arrays holds the host declaration, which carries no ``const``. A kernel argument that the launch
        # declares ``const`` is registered with that qualifier in defined_vars; spelling it the host way would alias a
        # ``const int*`` parameter as ``int*``, which does not compile (xsbench's index_grid on the canon GPU column).
        if not ctypedef.startswith("const "):
            try:
                defined_ctype = self._dispatcher.defined_vars.get(ptr, is_global=True)[1]
            except KeyError:
                defined_ctype = ctypedef
            if defined_ctype.startswith("const "):
                ctypedef = defined_ctype
        return var_type, ctypedef

    def memlet_definition(
        self,
        sdfg: SDFG,
        memlet: mmlt.Memlet,
        output: bool,
        local_name: str,
        conntype: data.Data | dtypes.typeclass = None,
        allow_shadowing: bool = False,
        codegen: Optional["CPUCodeGen"] = None,
    ):
        # TODO: Robust rule set
        if conntype is None:
            raise ValueError(f'Cannot define memlet for "{local_name}" without connector type')
        codegen = codegen or self
        # Convert from Data to typeclass
        if isinstance(conntype, data.Data):
            if isinstance(conntype, data.Array):
                conntype = dtypes.pointer(conntype.dtype)
            else:
                conntype = conntype.dtype

        desc = sdfg.arrays[memlet.data]

        is_scalar = not isinstance(conntype, dtypes.pointer) or desc.dtype == conntype
        is_pointer = isinstance(conntype, dtypes.pointer)

        # Allocate variable type
        memlet_type = conntype.dtype.ctype

        ptr = codegen.ptr(memlet.data, desc, sdfg)
        var_type, ctypedef = self.defined_type(sdfg, ptr, desc, is_global=True)

        result = ""
        expr = (
            cpp.cpp_array_expr(sdfg, memlet, with_brackets=False, codegen=self)
            if var_type in (DefinedType.Pointer, DefinedType.StreamArray)
            else ptr
        )

        if expr != ptr:
            expr = f"{ptr}[{expr}]"
        # If there is a type mismatch, cast pointer
        expr = codegen.make_ptr_vector_cast(expr, desc.dtype, conntype, is_scalar, var_type)

        defined = None

        if var_type in (DefinedType.Scalar, DefinedType.Pointer):
            if output:
                if not memlet.dynamic or (memlet.dynamic and memlet.wcr is not None):
                    # Dynamic WCR memlets start uninitialized
                    result += f"{memlet_type} {local_name};"
                    defined = DefinedType.Scalar

            else:
                if not memlet.dynamic:
                    if is_scalar:
                        # We can pre-read the value
                        result += f"{memlet_type} {local_name} = {expr};"
                    # constexpr arrays
                    elif memlet.data in self._frame.symbols_and_constants(sdfg):
                        result += f"const {memlet_type} {local_name} = {expr};"
                    elif (
                        var_type == DefinedType.Scalar
                        and isinstance(conntype, dtypes.pointer)
                        and not isinstance(desc.dtype, dtypes.opaque)
                    ):
                        # Scalar source feeding a pointer-typed connector (e.g. CopyLibraryNode
                        # -> cudaMemcpyAsync from a host scalar argument). The connector's
                        # pointer type wins over the source's scalar ctypedef, and the address
                        # of the variable is what the callee wants; `define_out_memlet` already
                        # does this on the write side. Skip opaque dtypes (MPI_Comm /
                        # MPI_Request / GPU handles) -- the value is already a pointer-like
                        # handle, so address-of adds an indirection the callee rejects
                        # (``MPI_Bcast`` expects ``MPI_Comm``, not ``MPI_Comm *``).
                        result += f"{ctypedef}* {local_name} = &{expr};"
                    else:
                        # constexpr arrays
                        if memlet.data in self._frame.symbols_and_constants(sdfg):
                            result += f"const {memlet_type} {local_name} = {expr};"
                        elif (
                            var_type == DefinedType.Scalar
                            and isinstance(conntype, dtypes.pointer)
                            and not isinstance(desc.dtype, dtypes.opaque)
                        ):
                            # Scalar source feeding a pointer-typed connector (e.g. CopyLibraryNode
                            # -> cudaMemcpyAsync from a host scalar argument). The connector's
                            # pointer type wins over the source's scalar ctypedef, and the address
                            # of the variable is what the callee wants; `define_out_memlet` already
                            # does this on the write side. Skip opaque dtypes (MPI_Comm /
                            # MPI_Request / GPU handles) -- the value is already a pointer-like
                            # handle, so address-of adds an indirection the callee rejects
                            # (``MPI_Bcast`` expects ``MPI_Comm``, not ``MPI_Comm *``).
                            result += f"{ctypedef}* {local_name} = &{expr};"
                        else:
                            # Pointer reference. ``ctypedef`` may already include
                            # ``__restrict__`` (from a parent scope's Scalar->Pointer
                            # registration in :func:`emit_memlet_reference` ~line 337),
                            # so don't append a second one — gcc rejects duplicate
                            # cv-qualifiers.
                            pruned_expr = replace_float_literals(expr)
                            _restrict = restrict_qualifier(desc, ctypedef)
                            # A standalone unit gives its read-only parameters ``const`` pointees, so
                            # an alias of one has to carry it too: gcc rejects the assignment as
                            # ``discarded-qualifiers`` and g++ as an invalid conversion. Only
                            # library nodes that lower to a POINTER connector reach this (ArgReduce's
                            # OpenMP form is the first CPF renders), which is why it went unnoticed
                            # while every other rendering reached its arrays through memlets.
                            # A read-only parameter of an outlined nested body is already registered ``const``.
                            readonly = not output and self.standalone_readonly(sdfg, memlet.data)
                            qualifier = "const " if readonly and not ctypedef.startswith("const ") else ""
                            result += f"{qualifier}{ctypedef} {_restrict}{local_name} = {pruned_expr};"
                else:
                    # Variable number of reads: get a const reference that can
                    # be read if necessary.
                    memlet_type = "const %s" % memlet_type
                    if is_pointer:
                        _restrict = restrict_qualifier(desc, memlet_type)
                        result += f"{memlet_type} {_restrict}{local_name} = {expr};"
                    elif cpf_lowering.standalone_c():
                        # C has no references. shortcut: the element is read even on a path that skips it; bind a
                        # pointer instead if a guarded read of an out-of-bounds element turns up.
                        result += f"{memlet_type} {local_name} = {expr};"
                    else:
                        result += f"{memlet_type} &{local_name} = {expr};"
                defined = DefinedType.Scalar if is_scalar else DefinedType.Pointer
        elif var_type in [DefinedType.Stream, DefinedType.StreamArray]:
            if not memlet.dynamic and memlet.num_accesses == 1:
                if not output:
                    if isinstance(desc, data.Stream) and desc.is_stream_array():
                        index = cpp.cpp_offset_expr(desc, memlet.subset)
                        expr = f"{memlet.data}[{index}]"
                    result += f"{memlet_type} {local_name} = ({expr}).pop();"
                    defined = DefinedType.Scalar
            else:
                # Just forward actions to the underlying object
                memlet_type = ctypedef
                result += f"{memlet_type} &{local_name} = {expr};"
                defined = DefinedType.Stream
        else:
            raise TypeError(f"Unknown variable type: {var_type}")

        defined, allow_shadowing = stream_handle_definition(desc, defined, allow_shadowing)

        if defined is not None:
            self._dispatcher.defined_vars.add(local_name, defined, memlet_type, allow_shadowing=allow_shadowing)

        return result

    def memlet_stream_ctor(self, sdfg: SDFG, memlet: mmlt.Memlet) -> str:
        stream = sdfg.arrays[memlet.data]
        return memlet.data + (
            f"[{cpp.cpp_offset_expr(stream, memlet.subset)}]"
            if isinstance(stream, data.Stream) and stream.is_stream_array()
            else ""
        )

    def memlet_ctor(self, sdfg: SDFG, memlet: mmlt.Memlet, dtype, is_output: bool) -> str:
        ptrname = self.ptr(memlet.data, sdfg.arrays[memlet.data], sdfg)
        def_type, _ = self._dispatcher.defined_vars.get(ptrname)

        if def_type in [DefinedType.Stream, DefinedType.Object, DefinedType.StreamArray]:
            return self.memlet_stream_ctor(sdfg, memlet)

        elif def_type in [DefinedType.Pointer, DefinedType.Scalar]:
            return self.memlet_view_ctor(sdfg, memlet, dtype, is_output)

        else:
            raise NotImplementedError(f"Connector type {def_type} not yet implemented")

    #########################################################################
    # Dynamically-called node dispatchers

    def tasklet_body_comment(self, node: nodes.Tasklet) -> str:
        """Comment above a tasklet's unparsed body (overridable; the readable generator drops it)."""
        return "// Tasklet code (%s)\n" % node.label

    def tasklet_body_open_marker(self, node: nodes.Tasklet) -> str:
        """Separator before a tasklet's unparsed body (overridable; the readable generator drops it)."""
        return "\n    ///////////////////\n"

    def tasklet_body_close_marker(self, node: nodes.Tasklet) -> str:
        """Separator after a tasklet's unparsed body."""
        return "    ///////////////////\n\n"

    def emit_tasklet_body_block(
        self,
        callsite_stream: CodeIOStream,
        cfg: ControlFlowRegion,
        state_id: int,
        node: nodes.Tasklet,
        inner_body: str,
        postamble: str,
        has_locals: bool,
    ) -> None:
        """Emit a tasklet body in its own C++ scope block (overridable; the readable generator collapses
        a connector-free single-statement tasklet onto one brace-free line). ``has_locals`` is True when
        copy-in/out or code->code locals were declared, forcing the block."""
        callsite_stream.write("{", cfg, state_id, node)
        callsite_stream.write(inner_body, cfg, state_id, node)
        callsite_stream.write(postamble)
        callsite_stream.write("}", cfg, state_id, node)

    def _generate_Tasklet(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: StateSubgraphView,
        state_id: int,
        node: nodes.Tasklet,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
        codegen=None,
    ):

        # Allow other code generators to call this with a callback
        codegen = codegen or self

        outer_stream_begin = CodeIOStream()
        outer_stream_end = CodeIOStream()
        inner_stream = CodeIOStream()

        # Add code to init and exit functions
        self._frame._initcode.write(codeblock_to_cpp(node.code_init), sdfg)
        self._frame._exitcode.write(codeblock_to_cpp(node.code_exit), sdfg)

        state_dfg: SDFGState = cfg.nodes()[state_id]

        # Free tasklets need to be presynchronized (e.g., CPU tasklet after
        # GPU->CPU copy)
        if state_dfg.entry_node(node) is None:
            cpp.presynchronize_streams(sdfg, cfg, state_dfg, state_id, node, callsite_stream)

        # Prepare preamble and code for after memlets
        after_memlets_stream = CodeIOStream()
        codegen.generate_tasklet_preamble(
            sdfg, cfg, dfg, state_id, node, function_stream, callsite_stream, after_memlets_stream
        )

        self._dispatcher.defined_vars.enter_scope(node)

        arrays = set()
        for edge in state_dfg.in_edges(node):
            u = edge.src
            memlet = edge.data
            src_node = state_dfg.memlet_path(edge)[0].src

            if edge.dst_conn:  # Not (None or "")
                if not self._connector_needs_copy(node, edge.dst_conn):
                    # Inlined by InlineTaskletConnectors: the body accesses the
                    # array directly, so no copy-in temporary is emitted.
                    continue
                if edge.dst_conn in arrays:  # Disallow duplicates
                    raise SyntaxError("Duplicates found in memlets")
                ctype = node.in_connectors[edge.dst_conn].ctype
                self._dispatcher.dispatch_copy(
                    src_node,
                    node,
                    edge,
                    sdfg,
                    cfg,
                    dfg,
                    state_id,
                    function_stream,
                    inner_stream,
                )

                # Also define variables in the C++ unparser scope
                self._locals.define(edge.dst_conn, -1, self._ldepth + 1, ctype)
                arrays.add(edge.dst_conn)

        # Use outgoing edges to preallocate output local vars
        tasklet_out_connectors = set()
        locals_defined = False
        for edge in state_dfg.out_edges(node):
            dst_node = state_dfg.memlet_path(edge)[-1].dst

            if edge.src_conn:
                if not self._connector_needs_copy(node, edge.src_conn):
                    # Inlined by InlineTaskletConnectors: the body writes the
                    # array directly, so no out-connector temporary is declared.
                    continue
                if edge.src_conn in tasklet_out_connectors:  # Disallow duplicates
                    continue

                self._dispatcher.dispatch_output_definition(
                    node, dst_node, edge, sdfg, cfg, dfg, state_id, function_stream, inner_stream
                )

                # Also define variables in the C++ unparser scope
                self._locals.define(edge.src_conn, -1, self._ldepth + 1, node.out_connectors[edge.src_conn].ctype)
                tasklet_out_connectors.add(edge.src_conn)

        # Emit post-memlet tasklet preamble code
        callsite_stream.write(after_memlets_stream.getvalue())

        # Instrumentation: Pre-tasklet
        instr = self._dispatcher.instrumentation.get(tasklet_instrumentation(node, state_dfg))
        if instr is not None:
            instr.on_node_begin(sdfg, cfg, state_dfg, node, outer_stream_begin, inner_stream, function_stream)

        inner_stream.write(codegen.tasklet_body_open_marker(node), cfg, state_id, node)

        codegen.unparse_tasklet(
            sdfg,
            cfg,
            state_id,
            dfg,
            node,
            function_stream,
            inner_stream,
            self._locals,
            self._ldepth,
            self._toplevel_schedule,
        )

        inner_stream.write(codegen.tasklet_body_close_marker(node), cfg, state_id, node)

        # Generate pre-memlet tasklet postamble
        after_memlets_stream = CodeIOStream()
        codegen.generate_tasklet_postamble(
            sdfg, cfg, dfg, state_id, node, function_stream, inner_stream, after_memlets_stream
        )

        # Process outgoing memlets
        codegen.process_out_memlets(
            sdfg,
            cfg,
            state_id,
            node,
            dfg,
            self._dispatcher,
            inner_stream,
            True,
            function_stream,
        )

        # Instrumentation: Post-tasklet
        if instr is not None:
            instr.on_node_end(sdfg, cfg, state_dfg, node, outer_stream_end, inner_stream, function_stream)

        callsite_stream.write(outer_stream_begin.getvalue(), cfg, state_id, node)
        # A tasklet with no copy-in/out temporaries and no code->code locals can be
        # emitted without its own scope block (used by the readable code generator to
        # collapse a connector-free element-wise tasklet onto a single line).
        has_locals = (
            bool(arrays)
            or bool(tasklet_out_connectors)
            or locals_defined
            or bool(after_memlets_stream.getvalue().strip())
        )
        codegen.emit_tasklet_body_block(
            callsite_stream, cfg, state_id, node, inner_stream.getvalue(), after_memlets_stream.getvalue(), has_locals
        )
        callsite_stream.write(outer_stream_end.getvalue(), cfg, state_id, node)

        self._locals.clear_scope(self._ldepth + 1)
        self._dispatcher.defined_vars.exit_scope(node)

    #: ``generate_node`` dispatches on the exact class name; an AI-generated tasklet is generated as a tasklet
    _generate_AITasklet = _generate_Tasklet

    def unparse_tasklet(
        self, sdfg, cfg, state_id, dfg, node, function_stream, inner_stream, locals, ldepth, toplevel_schedule
    ):
        # Call the generic CPP unparse_tasklet method
        cpp.unparse_tasklet(
            sdfg, cfg, state_id, dfg, node, function_stream, inner_stream, locals, ldepth, toplevel_schedule, self
        )

    def make_keyword_remover(self, sdfg, memlets, defined_symbols):
        """AST transformer used to lower a Python tasklet body to C++. A hook so ``cpp.unparse_tasklet``
        does not hard-code the class; the readable generator overrides it to also inline array accesses."""
        return cpp.DaCeKeywordRemover(sdfg, memlets, sdfg.constants, self, defined_symbols)

    def _connector_needs_copy(self, node, conn):
        """Whether a tasklet connector needs a copy-in/out temporary. Always True here; the readable
        generator returns False for connectors InlineTaskletConnectors rewrote into direct accesses."""
        return True

    def fused_heap_declarator(
        self,
        sdfg: SDFG,
        name: str,
        nodedesc: data.Data,
        arrsize,
        declared: bool,
        declaration_stream: CodeIOStream,
        allocation_stream: CodeIOStream,
    ) -> str | None:
        """Declarator that fuses the heap declaration into the allocation statement, or None to keep
        the classic split ``T *name;`` + ``name = new T[...];`` pair.

        Returning a declarator (e.g. ``T* __restrict__ name``) makes :meth:`heap_alloc_stmt` emit a
        single definition instead of an assignment to a previously-declared pointer. The base
        generator never fuses -- its output is the reference the readable generator is compared
        against -- so this returns None; :class:`~dace.codegen.targets.experimental_cpu.
        ExperimentalCPUCodeGen` overrides it and documents when fusing is sound."""
        return None

    def heap_alloc_stmt(
        self,
        alloc_name: str,
        ctype: str,
        arrsize: str,
        alignment: int = 0,
        sdfg: SDFG | None = None,
        nodedesc: data.Data | None = None,
        data_name: str | None = None,
    ) -> str:
        """C++ statement allocating a CPU heap array with aligned ``new[]`` (paired with the
        ``delete[]`` in heap_free_stmt). ``alloc_name`` is the assignment target: either a plain
        pointer name (the classic split form) or a full declarator (see fused_heap_declarator), in
        which case the emitted statement is a definition. The trailing ``sdfg``/``nodedesc``/
        ``data_name`` are unused here; the readable generator overrides this to route the count
        through an ``<array>_size`` helper."""
        if nodedesc is not None and use_aligned_operator_new(nodedesc):
            # Avoid import loop
            from dace.libraries.standard.environments.mimalloc import MiMalloc

            if MiMalloc.enabled():
                self._dispatcher.used_environments.add(MiMalloc.full_class_path())
            return f"{alloc_name} = dace::aligned_new_array<{ctype}>({arrsize}, {aligned_new_value(nodedesc)});\n"
        return f"{alloc_name} = new {ctype}[{arrsize}];\n"

    def heap_free_stmt(self, alloc_name: str, is_array: bool, nodedesc: data.Data | None = None) -> str:
        """C++ statement freeing a CPU heap array (paired with heap_alloc_stmt)."""
        if not is_array:
            return f"delete {alloc_name};\n"
        if nodedesc is not None and use_aligned_operator_new(nodedesc):
            return f"dace::aligned_delete_array({alloc_name}, {aligned_new_value(nodedesc)});\n"
        return f"delete[] {alloc_name};\n"

    def rewrite_cpp_tasklet_body(self, node, sdfg, state_dfg):
        """C++ body of a native (C++/library) tasklet as it should be emitted. Verbatim here; the
        readable generator overrides this to inline connector accesses (direct array/base-pointer)."""
        return type(node).__properties__["code"].to_string(node.code)

    def define_out_memlet(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        state_dfg: StateSubgraphView,
        state_id: int,
        src_node: nodes.Node,
        dst_node: nodes.Node,
        edge: MultiConnectorEdge[mmlt.Memlet],
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ) -> None:
        cdtype = src_node.out_connectors[edge.src_conn]
        if writes_no_data(sdfg, edge, dst_node, state_dfg):
            pass
        elif isinstance(cdtype, dtypes.pointer):  # If pointer, also point to output
            desc = sdfg.arrays[edge.data.data]

            # If reference set, do not emit initial assignment
            is_refset = isinstance(desc, data.Reference) and state_dfg.memlet_path(edge)[-1].dst_conn == "set"

            if not is_refset and not isinstance(desc.dtype, dtypes.pointer):
                ptrname = self.ptr(edge.data.data, desc, sdfg)
                is_global = desc.lifetime in (
                    dtypes.AllocationLifetime.Global,
                    dtypes.AllocationLifetime.Persistent,
                    dtypes.AllocationLifetime.External,
                )
                # A shared transient is declared at SDFG scope (in ``declared_arrays``) but its
                # ``define_var`` runs in the allocating state's scope, which is popped before a
                # pointer-write in a later state / nested control-flow region. Resolve via
                # ``declared_arrays`` first -- mirroring the normal write path in
                # ``process_out_memlets`` -- and only fall back to ``defined_vars`` so the
                # SDFG-scope pointer still resolves.
                try:
                    defined_type, _ = self._dispatcher.declared_arrays.get(ptrname, is_global=is_global)
                except KeyError:
                    defined_type, _ = self._dispatcher.defined_vars.get(ptrname, is_global=is_global)
                base_ptr = cpp.cpp_ptr_expr(sdfg, edge.data, defined_type, codegen=self)
                base_ptr = replace_float_literals(base_ptr)
                # ``may_alias`` data is deliberately reachable through a second pointer, so promising
                # no-alias on this out-connector alias is a miscompile -- same guard as
                # ``generate_nsdfg_header`` and ``ExperimentalCPUCodeGen.array_pointer_declarator``.
                restrict = "" if (isinstance(desc, data.Array) and desc.may_alias) else "__restrict__ "
                callsite_stream.write(
                    f"{cdtype.ctype} {restrict}{edge.src_conn} = {base_ptr};", cfg, state_id, src_node
                )
            else:
                callsite_stream.write(f"{cdtype.as_arg(edge.src_conn)};", cfg, state_id, src_node)
        else:
            callsite_stream.write(f"{cdtype.ctype} {edge.src_conn};", cfg, state_id, src_node)

    @staticmethod
    def nsdfg_symbol_argument(symbol: dtypes.typeclass, name: str) -> str:
        """One nested-SDFG symbol parameter, widened to ``int64_t`` for CPF.

        A loop iterator carries the int32 default symbol type, so a nested body that takes one names
        it ``int`` while every index and ``_size`` helper CPF emits beside it is ``int64_t`` -- the
        call then narrows an EXTENT (a dot product's trip count, in cholesky) and truncates past
        2^31. Only the standalone dialect is widened: main's signatures are not this generator's to
        change.
        """
        return standalone_integer_dtype(symbol).as_arg(name)

    def map_loop_ctypes(self, sdfg: SDFG, state: SDFGState, node: nodes.MapEntry) -> list[str]:
        """The declared type of each induction variable of ``node``: its resolved type, ``auto`` where none resolves.
        CPF writes no ``auto``: there each parameter's resolved type is spelled, widened as a symbol is.

        :raises NotImplementedError: if CPF finds a parameter whose range resolves to no integer type.
        """
        standalone = cpf_lowering.standalone()
        resolved = node.new_symbols(sdfg, state, self._frame.symbols_defined_at(state, node))
        if not standalone:
            return [resolved[p].ctype if resolved.get(p) is not None else "auto" for p in node.map.params]
        ctypes = []
        for param in node.map.params:
            dtype = resolved.get(param)
            if dtype not in dtypes.INTEGER_TYPES:
                raise NotImplementedError(
                    f"CPF cannot declare the induction variable {param!r} of map "
                    f"{node.map.label!r}: its range resolves to {dtype}, not an integer type"
                )
            ctypes.append(standalone_integer_dtype(dtype).ctype)
            self.loop_variable_bytes[param] = standalone_integer_dtype(dtype).bytes
        return ctypes

    def nested_sdfg_may_repeat(self, sdfg: SDFG, nsdfg: SDFG) -> bool:
        """Whether another nest of the emitted tree could hash equal to ``nsdfg``.

        Only a nest sharing its fingerprint can, so a nest alone with its fingerprint skips the whole
        serialization ``hash_sdfg`` is. Counted when the first nest is emitted, after the last lowering
        step; a fingerprint the count never saw answers True, which hashes as before.
        """
        if not self.nested_sdfg_fingerprints_counted:
            for node, parent in sdfg.root_sdfg.all_nodes_recursive():
                if isinstance(node, nodes.NestedSDFG):
                    fingerprint = nested_sdfg_fingerprint(node.sdfg)
                    self.nested_sdfg_fingerprint_counts[fingerprint] = (
                        self.nested_sdfg_fingerprint_counts.get(fingerprint, 0) + 1
                    )
            self.nested_sdfg_fingerprints_counted = True
        return self.nested_sdfg_fingerprint_counts.get(nested_sdfg_fingerprint(nsdfg), 0) != 1

    def nsdfg_symbols(self, nsdfg: SDFG) -> frozenset[str]:
        """The symbols of ``nsdfg`` its function takes (header and call): those its code uses, and those its
        OpenMP array-section reduction clauses spell (:meth:`reduction_section_symbols`)."""
        return self._frame.free_symbols(nsdfg, keep_defined_in_mapping=True) | self.reduction_section_symbols(nsdfg)

    def reduction_section_symbols(self, sdfg: SDFG) -> frozenset[str]:
        """Symbols of ``sdfg`` that the OpenMP array-section reduction clauses in it, or in the SDFGs it nests, spell.

        A section is often the whole accumulator, ``A[0:n]``, and ``n`` the extent of an argument array, which the
        used symbols leave out: the code passes the array's pointer, never its extent. A nested SDFG holding such a
        clause (the body of a ``HoistParallelRegion`` thread team) must take ``n`` too, or the clause names an
        undeclared symbol. The scan applies the clause's structural conditions (:func:`omp_reduction_writes`,
        :func:`array_section`), so a clause the map then drops costs at most one unused argument.
        """
        cached = self._section_symbols.get(id(sdfg))
        if cached is not None and cached[0] is sdfg:
            return cached[1]
        sections = emits_tree_reductions(self.experimental_codegen) and array_reductions_enabled(sdfg)
        result: set[str] = set()
        for state in sdfg.states():
            for node in state.nodes():
                if isinstance(node, nodes.NestedSDFG):
                    inner = self.reduction_section_symbols(node.sdfg)
                    for name in inner & node.symbol_mapping.keys():
                        result |= symbolic.symlist(node.symbol_mapping[name]).keys()
                elif (
                    sections
                    and isinstance(node, nodes.MapExit)
                    and node.map.schedule == dtypes.ScheduleType.CPU_Multicore
                ):
                    entry = state.entry_node(node)
                    for iedge, oedge, desc, _ in omp_reduction_writes(sdfg, state, entry, node):
                        section = array_section(state, entry, iedge, oedge, desc)
                        if section is not None:
                            result |= symbolic.symlist(section).keys()
        frozen = frozenset(result)
        self._section_symbols[id(sdfg)] = (sdfg, frozen)
        return frozen

    def generate_nsdfg_header(self, sdfg, cfg, state, state_id, node, memlet_references, sdfg_label, state_struct=True):
        arguments = []

        # A host CPF emits no state struct (see framecode.generate_fileheader), so a nested function
        # cannot take a pointer to it. Anything that would have been READ through it -- persistent
        # buffers, instrumentation, environment handles -- is refused or demoted before rendering,
        # so dropping the parameter drops nothing the body still needs. A device CPF keeps the struct
        # for its stream context, and the kernel launchers a nested function calls take it.
        if state_struct and cpf_lowering.standalone() and not cpf_lowering.device():
            state_struct = False

        if state_struct:
            toplevel_sdfg: SDFG = sdfg.cfg_list[0]
            arguments.append(f"{cpp.mangle_dace_state_struct_name(toplevel_sdfg)} *__state")

        # Add "__restrict__" keywords to arguments that do not alias with others in the context of this SDFG
        restrict_args = []
        for atype, aname, _ in memlet_references:

            def make_restrict(expr: str) -> str:
                # Check whether "restrict" has already been added before and can be added
                if expr.strip().endswith("*"):
                    return "__restrict__"
                else:
                    return ""

            if aname in node.sdfg.arrays and not node.sdfg.arrays[aname].may_alias:
                restrict_args.append(make_restrict(atype))
            else:
                restrict_args.append("")

        arguments += [
            f"{atype} {restrict} {aname}" for (atype, aname, _), restrict in zip(memlet_references, restrict_args)
        ]
        fsyms = self.nsdfg_symbols(node.sdfg)
        arguments += [
            f"{self.nsdfg_symbol_argument(node.sdfg.symbols[aname], aname)}"
            for aname in sorted(node.symbol_mapping.keys())
            if aname in fsyms and aname not in sdfg.constants
        ]
        arguments = ", ".join(arguments)
        return f"void {sdfg_label}({arguments}) {{"

    def generate_nsdfg_call(self, sdfg, cfg, state, node, memlet_references, sdfg_label, state_struct=True):
        prepend = []
        if state_struct and cpf_lowering.standalone() and not cpf_lowering.device():
            state_struct = False  # matches generate_nsdfg_header, which drops the parameter
        if state_struct:
            prepend = ["__state"]
        fsyms = self.nsdfg_symbols(node.sdfg)
        args = ", ".join(
            prepend
            + [argval for _, _, argval in memlet_references]
            + [
                cpp.sym2cpp(symval)
                for symname, symval in sorted(node.symbol_mapping.items())
                if symname in fsyms and symname not in sdfg.constants
            ]
        )
        return f"{sdfg_label}({args});"

    def standalone_readonly(self, sdfg: SDFG, name: str) -> bool:
        """Whether ``name`` is never written in ``sdfg`` AND this is a standalone rendering.

        Gated on the rendering because ``const`` on an alias is only REQUIRED where the parameter it
        aliases is itself ``const``, which is the standalone unit's signature and no other backend's.
        Answering from :meth:`_mutated_descriptors` keeps one definition of "may be written" for the
        const decision here and the one device-function arguments already make.

        Cached per SDFG: the walk is over every state and memlet, and this is asked once per pointer
        connector, so recomputing it would make emission quadratic in the graph.
        """
        if not cpf_lowering.standalone():
            return False
        mutated = self._standalone_mutated.get(id(sdfg))
        if mutated is None:
            mutated = self._mutated_descriptors(sdfg)
            self._standalone_mutated[id(sdfg)] = mutated
        return name not in mutated

    @staticmethod
    def _mutated_descriptors(nsdfg: SDFG) -> set[str]:
        """Names of descriptors in ``nsdfg`` that may be mutated -- the set that must *not* be
        ``const``-qualified as a device-function argument.

        Beyond data written directly, this propagates non-const *up* a ``View`` chain: a write
        through a view is recorded by :func:`read_and_write_sets` against the *view's* name, so the
        underlying parent it aliases would otherwise look read-only. A written view exposes its
        parent through a non-const pointer, which is the C++ rule made explicit -- a non-const view
        of const data is illegal, while a const (read-only) view of non-const data is fine, so only
        *written* views taint their parent. Propagation runs to a fixpoint to cover view-of-view.
        """
        mutated: set[str] = set()
        # Underlying (parent) descriptor of each *write-direction* view -- the data it aliases and
        # writes through. A view's direction is read off its view edge exactly as ``allocate_view``
        # does (``is_write = view_edge.src is view_node``); a read-direction view never writes its
        # parent and so does not taint it. Note: ``read_and_write_sets`` counts the view-*linking*
        # edge as a write to the view itself, so the view's own name being in the write set is not a
        # reliable signal -- the edge direction is.
        write_view_parent: dict[str, str] = {}
        for nstate in nsdfg.states():
            mutated |= nstate.read_and_write_sets()[1]
            for vn in nstate.nodes():
                if not (isinstance(vn, nodes.AccessNode) and isinstance(nsdfg.arrays[vn.data], data.View)):
                    continue
                view_edge = sdutils.get_view_edge(nstate, vn)
                if view_edge is None or view_edge.src is not vn:
                    continue  # read-direction view (or no view edge) -> does not write its parent
                parent = view_edge.dst
                if isinstance(parent, nodes.AccessNode):
                    write_view_parent[vn.data] = parent.data

        # A write-direction view writes its parent through a non-const pointer, so the parent is
        # mutated. Propagate to a fixpoint so a view-of-view write chain taints the deepest parent.
        changed = True
        while changed:
            changed = False
            for parent in write_view_parent.values():
                if parent not in mutated:
                    mutated.add(parent)
                    changed = True
        return mutated

    def generate_nsdfg_arguments(self, sdfg, cfg, dfg, state, node):
        # Connectors that are both input and output share the same name
        inout = set(node.in_connectors.keys() & node.out_connectors.keys())

        # An input array argument is ``const``-qualifiable only if the callee never mutates its
        # data. ``read_and_write_sets`` records a write against the *written access node's* name,
        # so a write through a ``View`` registers against the view -- not the underlying array.
        # ``_mutated_descriptors`` therefore propagates non-const *up* a view chain (a written
        # view exposes its parent through a non-const pointer), mirroring the C++ rule that a
        # non-const view of const data is illegal while a const view of non-const data is fine.
        written_inside = self._mutated_descriptors(node.sdfg)

        memlet_references = []
        for _, _, _, vconn, in_memlet in sorted(state.in_edges(node), key=lambda e: e.dst_conn or ""):
            if vconn in inout or in_memlet.data is None:
                continue
            memlet_references.append(
                cpp.emit_memlet_reference(
                    self._dispatcher,
                    sdfg,
                    in_memlet,
                    vconn,
                    codegen=self,
                    is_write=vconn in node.out_connectors,
                    const_read_only_array=vconn not in written_inside,
                    conntype=node.in_connectors[vconn],
                )
            )

        for _, uconn, _, _, out_memlet in sorted(state.out_edges(node), key=lambda e: e.src_conn or ""):
            if out_memlet.data is not None:
                reference = cpp.emit_memlet_reference(
                    self._dispatcher, sdfg, out_memlet, uconn, codegen=self, conntype=node.out_connectors[uconn]
                )
                # A target privatized per block in shared memory: the body folds into the block's copy (its own
                # WCR is atomic already), which the kernel exit commits
                cover = self._gpu_block_reduction_covered.get(out_memlet.data)
                if cover is not None and cover["shared"] and cover["sdfg"] is sdfg:
                    copy = block_private_select(cover["copies"], lambda c: f"&{c['copy']}[0]", lambda: reference[2])
                    reference = (reference[0], reference[1], copy)
                memlet_references.append(reference)

        # Transients of the nested SDFG that the frame allocated in an ancestor scope must be passed in
        for aname, adesc in node.sdfg.arrays.items():
            if not adesc.transient or adesc.lifetime in (
                dtypes.AllocationLifetime.Persistent,
                dtypes.AllocationLifetime.External,
            ):
                continue
            allocated_in = self._frame.where_allocated.get((node.sdfg, aname))
            if allocated_in is None or allocated_in is node.sdfg:
                continue
            ptrname = cpp.ptr(aname, adesc, node.sdfg, self._frame)
            if self._dispatcher.defined_vars.has(ptrname):
                continue
            # Already passed in by the calling code generator (e.g., in a GPU kernel)
            if any(ptrname == extra for _, extra, _ in self.calling_codegen.extra_nsdfg_args):
                continue
            try:
                defined_type, ctype = self._dispatcher.defined_vars.get(ptrname, ancestor=1)
            except KeyError:
                continue
            self._dispatcher.defined_vars.add(ptrname, defined_type, ctype, allow_shadowing=True)
            memlet_references.append((ctype, ptrname, ptrname))

        return memlet_references

    def _generate_NestedSDFG(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: StateSubgraphView,
        state_id: int,
        node: nodes.NestedSDFG,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ):
        inline = Config.get_bool("compiler", "inline_sdfgs")
        state_dfg = cfg.nodes()[state_id]
        self._dispatcher.defined_vars.enter_scope(sdfg, can_access_parent=inline)
        self._dispatcher.declared_arrays.enter_scope(sdfg, can_access_parent=inline)

        fsyms = self._frame.free_symbols(node.sdfg)
        arglist = node.sdfg.arglist(scalars_only=False, free_symbols=fsyms)
        self._define_sdfg_arguments(node.sdfg, arglist)

        # Quick sanity check.
        # TODO(later): Is this necessary or "can_access_parent" should always be False?
        if inline:
            for nestedarr, ndesc in node.sdfg.arrays.items():
                if self._dispatcher.defined_vars.has(nestedarr) and ndesc.transient:
                    raise NameError(
                        f'Data name "{nestedarr}" in SDFG "{node.sdfg.name}" '
                        "already defined in higher scopes and will be shadowed. "
                        "Please rename or disable inline_sdfgs in the DaCe "
                        "configuration to compile."
                    )

        # Emit nested SDFG as a separate function
        nested_stream = CodeIOStream()
        nested_global_stream = CodeIOStream()

        unique_functions_conf = Config.get("compiler", "unique_functions")

        # Backwards compatibility
        if unique_functions_conf is True:
            unique_functions_conf = "hash"
        elif unique_functions_conf is False:
            unique_functions_conf = "none"

        if unique_functions_conf == "hash":
            unique_functions = True
            unique_functions_hash = True
        elif unique_functions_conf == "unique_name":
            unique_functions = True
            unique_functions_hash = False
        elif unique_functions_conf == "none":
            unique_functions = False
        else:
            raise ValueError(f"Unknown unique_functions configuration: {unique_functions_conf}")

        if unique_functions and not unique_functions_hash and node.unique_name != "":
            # If the SDFG has a unique name, use it
            sdfg_label = node.unique_name
        else:
            sdfg_label = "%s_%d_%d_%d" % (node.sdfg.name, cfg.cfg_id, state_id, dfg.node_id(node))

        code_already_generated = False
        if unique_functions and not inline and not self._range_private_flags:
            if unique_functions_hash:
                # Use hashing to check whether this Nested SDFG has been already generated. If that is the case,
                # use the saved name to call it, otherwise save the hash and the associated name. A nest no
                # other nest can equal is neither found nor ever looked up, so it is not hashed.
                if self.nested_sdfg_may_repeat(sdfg, node.sdfg):
                    hash = node.sdfg.hash_sdfg()
                    if hash in self._generated_nested_sdfg:
                        code_already_generated = True
                        sdfg_label = self._generated_nested_sdfg[hash]
                    else:
                        self._generated_nested_sdfg[hash] = sdfg_label
            else:
                hash = node.sdfg.hash_sdfg()
                # Use the SDFG label to check if this has been already code generated.
                # Check the hash of the formerly generated SDFG to check that we are not
                # generating different SDFGs with the same name
                if sdfg_label in self._generated_nested_sdfg:
                    code_already_generated = True
                    if hash != self._generated_nested_sdfg[sdfg_label]:
                        raise ValueError(f"Different Nested SDFGs have the same unique name: {sdfg_label}")
                else:
                    self._generated_nested_sdfg[sdfg_label] = hash

        #########################################
        # Take care of nested SDFG I/O (arguments)
        # Arguments are input connectors, output connectors, and symbols
        codegen = self.calling_codegen
        memlet_references = codegen.generate_nsdfg_arguments(sdfg, cfg, dfg, state_dfg, node)
        # Inside a range-privatized region the body writes accumulators by a flag the region owns, so
        # the nest takes the flags and is never shared with a call site outside.
        range_private = self._range_private_nest(state_dfg, node)
        flags = list(OrderedSet(f for f in range_private.values() if f is not None))
        if flags and not inline:
            memlet_references += [("bool", f, f) for f in flags]

        if not inline and (not unique_functions or not code_already_generated):
            # A standalone unit defines and calls the nest in the SAME file, so it takes internal
            # linkage. Plain ``inline`` is not merely redundant there, it is ill-formed C: an inline
            # function with EXTERNAL linkage may not reference an identifier with internal linkage
            # (C11 6.7.4p3), and these bodies may call ``static`` helpers.
            if cpf_lowering.standalone():
                # A GPU codegen prefixes its own DACE_DFI (``__device__ __forceinline__``), which already implies
                # ``inline``; spelling it twice is "duplicate specifier in declaration" under nvcc.
                qualifier = "static inline " if codegen is self else "static "
            else:
                qualifier = "inline " if codegen is self else ""
            nested_stream.write(
                qualifier
                + codegen.generate_nsdfg_header(sdfg, cfg, state_dfg, state_id, node, memlet_references, sdfg_label),
                cfg,
                state_id,
                node,
            )

        #############################
        # Generate function contents

        if inline:
            callsite_stream.write("{", cfg, state_id, node)
            for atype, aname, argval in memlet_references:
                callsite_stream.write("%s %s = %s;" % (atype, aname, argval), cfg, state_id, node)
            # Emit symbol mappings
            # We first emit variables of the form __dacesym_X = Y to avoid
            # overriding symbolic expressions when the symbol names match
            for symname, symval in sorted(node.symbol_mapping.items()):
                if symname in sdfg.constants:
                    continue
                callsite_stream.write(
                    f"{node.sdfg.symbols[symname]} __dacesym_{symname} = {cpp.sym2cpp(symval)};\n",
                    cfg,
                    state_id,
                    node,
                )
            for symname in sorted(node.symbol_mapping.keys()):
                if symname in sdfg.constants:
                    continue
                callsite_stream.write(
                    f"{node.sdfg.symbols[symname]} {symname} = __dacesym_{symname};\n",
                    cfg,
                    state_id,
                    node,
                )
            ## End of symbol mappings
            #############################
            nested_stream = callsite_stream
            nested_global_stream = function_stream

        if range_private:
            self._omp_reduction_scope_stack.append(dict.fromkeys(range_private))
            self._range_private_flags.append(range_private)
        try:
            if not unique_functions or not code_already_generated:
                if not inline:
                    # A standalone unit's helper sees the file-scope constants, so it does not declare them again
                    standalone = cpf_lowering.standalone() and codegen is self
                    shared = file_scope_constants(node.sdfg) if standalone else ()
                    # A constant the nest receives through a connector is already the parameter of that name
                    passed = {name for _, name, _ in memlet_references}
                    self._frame.generate_constants(node.sdfg, nested_stream, skip={*shared, *passed})

                old_schedule = self._toplevel_schedule

                # Generate code for internal SDFG
                global_code, local_code, used_targets, used_environments = self._frame.generate_code(
                    node.sdfg, old_schedule, sdfg_label
                )
                self._dispatcher._used_environments |= used_environments

                self._toplevel_schedule = old_schedule

                nested_stream.write(local_code)

                if inline:
                    # `global_code` -- helpers/globals emitted while generating the inlined nest's OWN
                    # states (e.g. a readable ``<array>_idx``/``_size`` helper first referenced inside
                    # it, registered against the shared per-build registry but flushed into THIS call's
                    # own throwaway global stream) -- is only written out by the ``if not inline:``
                    # block below. An inlined nest never reaches that block, so without this write the
                    # helper text is silently dropped while the shared registry still marks it emitted,
                    # leaving `local_code` (just written above) referencing an undeclared name.
                    nested_global_stream.write(global_code)

                # Process outgoing memlets with the internal SDFG
                codegen.process_out_memlets(
                    sdfg,
                    cfg,
                    state_id,
                    node,
                    state_dfg,
                    self._dispatcher,
                    nested_stream,
                    True,
                    nested_global_stream,
                    skip_wcr=True,
                )

                nested_stream.write("}\n\n", cfg, state_id, node)

            if not inline:
                # Generate function call
                callsite_stream.write(
                    codegen.generate_nsdfg_call(sdfg, cfg, state_dfg, node, memlet_references, sdfg_label),
                    cfg,
                    state_id,
                    node,
                )

                # Write generated code in the proper places (nested SDFG writes location info). With
                # ``unique_functions`` deduplicating this label onto a body already emitted, the streams are empty.
                if not unique_functions or not code_already_generated:
                    function_stream.write(global_code)
                function_stream.write(nested_global_stream.getvalue())
                function_stream.write(nested_stream.getvalue())
        finally:
            if range_private:
                self._omp_reduction_scope_stack.pop()
                self._range_private_flags.pop()

        self._dispatcher.declared_arrays.exit_scope(sdfg)
        self._dispatcher.defined_vars.exit_scope(sdfg)

    def _collect_sequential_accumulators(self, sdfg: SDFG, state: SDFGState, map_entry: nodes.MapEntry):
        """WCR accumulators of a SEQUENTIAL map that can live in a local scalar for the loop's
        duration, as ``(data_name, subset, op_str, ctype, target_expr)`` tuples.

        A sequential map has no concurrency, so its WCR write needs no atomic -- but the plain
        ``wcr_fixed`` form still reads and writes memory every iteration for a location that never
        changes. Accumulating in a register and storing once at the exit is the same arithmetic in
        the same order (bit-identical), with one load and one store instead of ``trip`` of each.

        Eligibility mirrors :meth:`_collect_omp_reductions`, minus what only privatization needs and
        plus the two a live target imposes:

        * the target is a single element (``num_elements() == 1``) whose subset does not mention
          THIS map's parameters -- a param-dependent subset is a scatter, not one accumulator;
        * the operator has a plain C++ infix form (``min`` / ``max`` do not, and keep the
          ``wcr_fixed`` path, which is already the non-atomic one here);
        * the array is not also READ through the map entry. The accumulator holds the running value
          in a register until the exit, so such a read would see the stale memory copy;
        * no other edge into the map exit writes the array: its store at the exit would overwrite that write;
        * the value reaches the exit from a TASKLET. That is the only write resolved through
          :meth:`write_and_resolve_expr`, which is where the accumulation is redirected into the
          register. Every other source writes the destination directly and never sees the
          register, so hoisting one declares an accumulator the loop never adds to and then
          stores the pre-loop value back over the real result at the exit. Two such sources
          exist: an AccessNode is a memlet COPY, emitted as a ``CopyND::Accumulate``; and a
          NestedSDFG resolves the conflict INSIDE its own body -- codegen outlines that body
          into its own function, which calls ``wcr_fixed::reduce`` through the connector
          pointer it was handed.
        """
        out = []
        seen = set()
        try:
            map_exit = state.exit_node(map_entry)
        except (KeyError, StopIteration):
            return out
        # EMPTY memlets excluded: an empty edge is a happens-before ordering (the shape
        # StateFusionExtended and MapFusionVertical leave on a scope entry), and it reads
        # nothing, so it cannot see the privatized copy this rule protects.
        read_names = {
            e.src.data
            for e in state.in_edges(map_entry)
            if isinstance(e.src, nodes.AccessNode) and e.data is not None and not e.data.is_empty()
        }
        map_param_set = set(map_entry.map.params)
        # The exit's writes per array: a register holds an element over the whole loop and stores it at the exit, over
        # anything another write of the loop put in memory meanwhile (``A[k] += x[j]; A[j] += y[j]`` at ``j == k``)
        writers = collections.Counter(
            e.data.data for e in state.in_edges(map_exit) if e.data is not None and not e.data.is_empty()
        )
        for iedge in state.in_edges(map_exit):
            if iedge.data is None or iedge.data.wcr is None or iedge.data.subset is None:
                continue
            if writers[iedge.data.data] != 1:
                continue
            in_conn = iedge.dst_conn
            if not in_conn or not in_conn.startswith("IN_"):
                continue
            out_edges = [e for e in state.out_edges(map_exit) if e.src_conn == "OUT_" + in_conn[3:]]
            # Into an access node, or into the exit of an enclosing map (a row reduction under a parallel map)
            if len(out_edges) != 1 or not isinstance(out_edges[0].dst, (nodes.AccessNode, nodes.MapExit)):
                continue
            # Under a sequential map that holds the register itself (the element does not move with its parameters)
            # two would store over each other; an element that moves with them is this map's to hold
            if (
                isinstance(out_edges[0].dst, nodes.MapExit)
                and out_edges[0].dst.map.schedule in (dtypes.ScheduleType.Sequential, dtypes.ScheduleType.Default)
                and not {str(s) for s in iedge.data.subset.free_symbols} & set(out_edges[0].dst.map.params)
            ):
                continue
            desc = sdfg.arrays.get(iedge.data.data)
            if desc is None or iedge.data.data in read_names:
                continue
            if iedge.data.subset.num_elements() != 1:
                continue
            if any(sname in map_param_set for sname in (str(x) for x in iedge.data.subset.free_symbols)):
                continue
            op_str = _REDUCTION_TO_OMP_OP.get(operations.detect_reduction_type(iedge.data.wcr))
            # An integer minimum or maximum is exact in any order; a floating-point one orders NaN by its operands
            if op_str not in ("+", "*", "&", "|", "^", "&&", "||") and not (
                op_str in ("min", "max") and desc is not None and desc.dtype in dtypes.INT_TYPES
            ):
                continue
            # THIS map being sequential is not enough: an enclosing parallel scope makes the
            # target shared, and a register accumulator would drop every other thread's
            # contribution where the atomic the conflict check asks for would not.
            if cpp.is_write_conflicted(state, iedge, sdfg_schedule=self._toplevel_schedule):
                continue
            # A range-privatized accumulator a thread may update atomically in place is shared too.
            if self._range_private_flag(iedge.data.data) is not None:
                continue
            path = state.memlet_path(iedge)
            if not path or not isinstance(path[0].src, nodes.Tasklet):
                continue
            key = (iedge.data.data, str(iedge.data.subset))
            if key in seen:
                continue
            seen.add(key)
            # Render the destination the way the WCR write itself does: a true ``Scalar`` is a
            # plain C variable, so ``cpp_array_expr``'s ``tmp[0]`` does not compile. The pointer
            # form covers both that and an array element, and it is the same lookup
            # ``write_and_resolve_expr`` performs, so hoisted and un-hoisted name one location.
            ptrname = self.ptr(iedge.data.data, desc, sdfg)
            try:
                defined_type, unused_ctype = self._dispatcher.defined_vars.get(ptrname)
            except KeyError:
                continue  # not in scope where the accumulator would be declared -> leave it alone
            target = self.memlet_lvalue(
                sdfg, iedge.data, cpp.cpp_ptr_expr(sdfg, iedge.data, defined_type, codegen=self)
            )
            var = f"__acc_{len(self._seq_accumulator_stack)}_{len(out)}_{iedge.data.data}"
            # A transient by-value scalar is a register already: CPF accumulates into it in place.
            if cpf_lowering.standalone() and defined_type == DefinedType.Scalar and desc is not None and desc.transient:
                var = target
            out.append((iedge.data.data, iedge.data.subset, op_str, desc.dtype.ctype, target, var))
        return out

    def _simd_reduction_clause(self, state: SDFGState, map_entry: nodes.MapEntry) -> str | None:
        """The ``reduction`` clauses of a sequential map's ``simd`` loop: one variable per accumulation its exit takes,
        each held in a register by this map or one around it (:meth:`_collect_sequential_accumulators`). ``""``
        for a map that accumulates nothing, ``None`` if an accumulation still goes to memory."""
        by_op: dict[str, list[str]] = {}
        for edge in state.in_edges(state.exit_node(map_entry)):
            if edge.data.is_empty() or edge.data.wcr is None:
                continue
            held = next(
                (
                    frame[edge.data.data]
                    for frame in reversed(self._seq_accumulator_stack)
                    if edge.data.data in frame and str(frame[edge.data.data]["subset"]) == str(edge.data.subset)
                ),
                None,
            )
            # OpenMP defines the clause for the arithmetic types only (no std::complex)
            if held is None or state.sdfg.arrays[edge.data.data].dtype not in SIMD_REDUCTION_TYPES:
                return None
            names = by_op.setdefault(held["op"], [])
            if held["var"] not in names:
                names.append(held["var"])
        return "".join(f" reduction({op}:{', '.join(names)})" for op, names in by_op.items())

    def _bind_reduction_aliases(self, sdfg: SDFG, names: list[str]) -> str:
        """Bind each persistent accumulator in ``names`` to its local alias for the map about to open; returns the
        alias declarations, which precede the map's pragma."""
        lines = ""
        for name in dict.fromkeys(names):
            alias = reduction_alias(sdfg, name)
            if alias is None:
                continue
            desc = sdfg.arrays[name]
            lines += f"{desc.dtype.ctype}* {alias} = {self.ptr(name, desc, sdfg)};\n"
            self._frame.reduction_aliases[(sdfg.cfg_id, name)] = alias
            self._dispatcher.defined_vars.add(
                alias, DefinedType.Pointer, dtypes.pointer(desc.dtype).ctype, allow_shadowing=True
            )
        return lines

    def bind_reference_reductions(self, sdfg: SDFG, reductions: list[tuple]) -> tuple[list[tuple], str]:
        """``reductions`` of a worksharing loop under a team, each argument scalar of ``sdfg`` (which the outlined body
        binds by reference) reduced as the one element of a local pointer bound to it; returns them and the pointer
        declarations, which precede the map's pragma."""
        out, lines = [], ""
        for op_str, target, name, declare in reductions:
            desc = sdfg.arrays[name]
            if "[" in target or not isinstance(desc, data.Scalar) or desc.transient:
                out.append((op_str, target, name, declare))
                continue
            alias = f"__rr_{sdfg.cfg_id}_{name}"
            lines += f"{desc.dtype.ctype}* {alias} = &{target};\n"
            self._frame.reduction_aliases[(sdfg.cfg_id, name)] = alias
            self._dispatcher.defined_vars.add(
                alias, DefinedType.Pointer, dtypes.pointer(desc.dtype).ctype, allow_shadowing=True
            )
            out.append((op_str, f"{alias}[0:1]", name, declare))
        return out, lines

    def one_element_reductions(
        self, sdfg: SDFG, state: SDFGState, map_entry: nodes.MapEntry, reductions: list[tuple]
    ) -> tuple[list[tuple], list[tuple]]:
        """``reductions`` with each one-element section ``p[0:1]`` a tasklet accumulates into replaced by a local
        scalar the map holds like a sequential accumulator, and those accumulators: GCC does not vectorize a gather
        reducing into a section (tsvc s4115) and does into a scalar. A persistent or View accumulator keeps its section."""
        out, held = [], []
        exit_edges = [e for e in state.in_edges(state.exit_node(map_entry)) if e.data.wcr is not None]
        for op_str, target, name, declare in reductions:
            desc = sdfg.arrays[name]
            edges = [e for e in exit_edges if e.data.data == name]
            if (
                declare is not None
                or type(desc) is not data.Array
                or not target.endswith("[0:1]")
                or reduction_alias(sdfg, name) is not None
                or desc.dtype not in SIMD_REDUCTION_TYPES
                or not name.isidentifier()
                or len(edges) != 1
                or not isinstance(edges[0].src, nodes.Tasklet)
            ):
                out.append((op_str, target, name, declare))
                continue
            defined_type = self._dispatcher.defined_vars.get(self.ptr(name, desc, sdfg))[0]
            # one per map: sibling maps (a vector body and its remainder) reduce into the same section in one C scope
            var = f"__red_{sdfg.cfg_id}_{state.block_id}_{state.node_id(map_entry)}_{name}"
            value = self.memlet_lvalue(
                sdfg, edges[0].data, cpp.cpp_ptr_expr(sdfg, edges[0].data, defined_type, codegen=self)
            )
            held.append((name, edges[0].data.subset, op_str, desc.dtype.ctype, value, var))
            out.append((op_str, var, name, declare))
        return out, held

    def _collect_omp_reductions(self, sdfg: SDFG, state: SDFGState, map_entry: nodes.MapEntry):
        """Walk the map's WCR-write edges that target an accumulator outside the scope and
        return ``(op_str, clause_target, data_name, declare_line)`` tuples for OpenMP
        ``reduction(...)`` clauses on the ``parallel for`` pragma.

        The WCR target must be (a) an ``AccessNode`` outside the map scope, (b) either a
        true ``Scalar`` (clause ``reduction(op:var)``, always eligible) or -- only when
        ``openmp_array_reductions`` is on (:func:`array_reductions_enabled`) -- a plain 0-offset C-contiguous ``Array``
        buffer (clause ``reduction(op:A[0:n])`` over the whole buffer), (c) non-persistent
        with a subset independent of THIS map's iter variables, (c2) NOT also read by the
        map (a privatized copy starts at the operator identity, so a read inside the region
        would see that instead of the shared value), and (d) a WCR operator
        OpenMP supports (see ``_REDUCTION_TO_OMP_OP``); complex element types additionally
        need a ``#pragma omp declare reduction`` (returned as ``declare_line``, ``+``/``*``
        only). Anything else falls through to the atomic path -- correct but contended.

        (e) Every write of the array through the map exit takes the clause too: a clause privatizes the whole
        name, so any other write would land in the private copy.

        Each returned tuple yields one clause; the caller emits any unique ``declare_line``
        ahead of the pragma and pushes ``data_name`` onto one scope frame so the nested
        ``write_and_resolve_expr`` skips the now-redundant atomic and accumulates into the
        OMP runtime's per-thread private copy (combined at the region barrier). Whole-buffer
        array reduction is safe even when the body touches only a sub-region: untouched
        elements keep their value (reduction identity + combine is a no-op).
        """
        out = []
        seen = set()
        whole_targets: dict[str, str] = {}
        try:
            map_exit = state.exit_node(map_entry)
        except (KeyError, StopIteration):
            return out
        # The exit's writes per array, and those a clause covers: a clause privatizes the whole array name in the
        # region, so a write it does not cover (a scatter ``s[i] += a[i]`` beside ``s[0] += b[i]``) would land in the
        # private section, past its end and lost
        writers = collections.Counter(
            e.data.data for e in state.in_edges(map_exit) if e.data is not None and not e.data.is_empty()
        )
        covered: collections.Counter[str] = collections.Counter()
        written_as: dict[str, str] = {}
        # The reduction targets reachable from the map scope.
        for iedge, oedge, desc, op_str in omp_reduction_writes(sdfg, state, map_entry, map_exit):
            var_name = reduction_alias(sdfg, oedge.dst.data) or self.ptr(oedge.dst.data, desc, sdfg)
            # A true Scalar is always eligible for a plain ``reduction(op:var)`` clause
            # (the pre-existing, flag-independent behavior). A whole contiguous Array
            # buffer is eligible for an array-section clause ``reduction(op:A[0:n])`` ONLY
            # under ``openmp_array_reductions`` (canonicalize turns it on for its output):
            # the runtime privatizes the whole buffer per thread and combines element-wise,
            # so the body's plain ``+=`` into the private copy is race-free and elements the
            # body never touches stay unchanged (identity + combine is a no-op). Anything
            # not provably a plain contiguous buffer falls through to the atomic path.
            is_scalar = isinstance(desc, data.Scalar)
            declare = None
            if is_scalar:
                # A scalar the scope holds by pointer (an outlined body's argument) is reduced as its one element
                try:
                    by_pointer = self._dispatcher.defined_vars.get(var_name)[0] == DefinedType.Pointer
                except KeyError:
                    by_pointer = False
                clause_target = f"{var_name}[0:1]" if by_pointer else var_name
            elif array_reductions_enabled(sdfg):
                # An array-section reduction privatizes its section per thread for the region; only
                # a provably contiguous buffer is eligible, anything else falls through to the atomic
                # path. The section is the written span, not the buffer: ``sum[0]`` of a length-N
                # array reduced as ``sum[0:N]`` gives every thread N private elements (tsvc s311).
                section = array_section(state, map_entry, iedge, oedge, desc)
                if section is None:
                    continue
                count, length = section
                clause_target = "%s[0:%s]" % (var_name, cpp.sym2cpp(length))
                whole_targets[oedge.dst.data] = "%s[0:%s]" % (var_name, cpp.sym2cpp(count))
            else:
                continue

            # Complex element types have no built-in OpenMP reduction: a plain clause does not
            # compile, so emit a ``#pragma omp declare reduction`` (only ``+`` / ``*`` have a
            # defined identity + combiner) whatever the flag says.
            if desc.dtype in _COMPLEX_TYPES:
                named = _complex_declare_reduction(op_str, desc.dtype.ctype)
                if named is None:
                    continue
                op_str, declare = named

            covered[iedge.data.data] += 1
            written_as[oedge.dst.data] = iedge.data.data
            key = (op_str, clause_target)
            if key in seen:
                continue
            seen.add(key)
            out.append((op_str, clause_target, oedge.dst.data, declare))
        out = [clause for clause in out if covered[written_as[clause[2]]] == writers[written_as[clause[2]]]]
        return one_section_per_array(out, whole_targets)

    def _range_private_targets(self, sdfg: SDFG, state: SDFGState, map_entry: nodes.MapEntry) -> dict[str, tuple]:
        """The scatter reductions of a ``Map.omp_range_privatize`` map that lower range-privatized,
        as ``{data name: (reduction type, ScatterIndexSources)}``."""
        if not map_entry.map.omp_range_privatize:
            return {}
        # A standalone unit spells the private rows' identity itself; an element type it cannot keeps the clause
        standalone = cpf_lowering.standalone()
        return {
            name: plan
            for name, plan in rpsr.range_private_accumulators(state, map_entry).items()
            if (reduction_alias(sdfg, name) or self.ptr(name, sdfg.arrays[name], sdfg)).isidentifier()
            and (not standalone or range_private_identity(plan[0], sdfg.arrays[name].dtype) is not None)
        }

    #: ``(operator, element types)`` whose update ``wcr_fixed`` emits as an ``omp atomic`` on the host.
    _HOST_ATOMIC_UPDATES = (
        ({dtypes.ReductionType.Sum, dtypes.ReductionType.Product}, {dtypes.float32, dtypes.float64}),
        (
            {
                dtypes.ReductionType.Sum,
                dtypes.ReductionType.Product,
                dtypes.ReductionType.Bitwise_And,
                dtypes.ReductionType.Bitwise_Or,
                dtypes.ReductionType.Bitwise_Xor,
            },
            {dtypes.int8, dtypes.int16, dtypes.int32, dtypes.int64}
            | {dtypes.uint8, dtypes.uint16, dtypes.uint32, dtypes.uint64},
        ),
    )

    def _range_private_site(self, sdfg: SDFG, stmts: tuple, types: dict, row: str) -> list[str]:
        """C++ of a statement tree of :class:`rpsr.ScatterIndexSources`; ``row`` formats a written row."""

        def expr(e) -> str:
            if isinstance(e, str):
                return unparse_interstate_edge(e, sdfg, symbols=types, codegen=self._frame)
            return cpp.sym2cpp(e)

        lines = []
        for stmt in stmts:
            if isinstance(stmt, rpsr.Let):
                lines.append(f"const {stmt.dtype.ctype} {stmt.name} = {expr(stmt.expr)};")
            elif isinstance(stmt, rpsr.Row):
                lines.append(row.format(expr(stmt.expr), expr(stmt.weight)))
            elif isinstance(stmt, rpsr.Guard):
                lines += [f"if ({expr(stmt.cond)}) {{", *self._range_private_site(sdfg, stmt.body, types, row), "}"]
            elif isinstance(stmt, rpsr.Loop):
                v = stmt.var
                lines.append(
                    f"for ({stmt.dtype.ctype} {v} = {expr(stmt.init)}; {expr(stmt.cond)}; {v} = {expr(stmt.update)}) {{"
                )
                lines += [*self._range_private_site(sdfg, stmt.body, types, row), "}"]
            else:
                for v, dtype, (begin, end, step) in zip(stmt.vars, stmt.dtypes, stmt.ranges):
                    lines.append(
                        f"for ({dtype.ctype} {v} = {expr(begin)}; {v} < {expr(end + 1)}; {v} += {expr(step)}) {{"
                    )
                lines += [*self._range_private_site(sdfg, stmt.body, types, row), *["}"] * len(stmt.vars)]
        return lines

    @staticmethod
    def _range_private_locals(stmts: tuple, types: dict) -> dict:
        for stmt in stmts:
            if isinstance(stmt, rpsr.Let):
                types[stmt.name] = stmt.dtype
            elif isinstance(stmt, rpsr.Loop):
                types[stmt.var] = stmt.dtype
            elif isinstance(stmt, rpsr.MapLoop):
                types.update(zip(stmt.vars, stmt.dtypes))
            if isinstance(stmt, (rpsr.Loop, rpsr.MapLoop, rpsr.Guard)):
                CPUCodeGen._range_private_locals(stmt.body, types)
        return types

    def range_private_params(
        self, sdfg: SDFG, state: SDFGState, node: nodes.MapEntry, index: str, counter: str | None = None
    ) -> list[str]:
        """Declarations of the parameters of ``node`` at the linear iteration ``index`` of its range, the last
        parameter running fastest. With ``counter``, the positions are the counters ``{counter}{d}``."""
        lines, stride = [], ""
        sizes = node.map.range.size(for_codegen=True)
        for d, (var, (begin, end, step), size, ctype) in reversed(
            list(enumerate(zip(node.map.params, node.map.range, sizes, self.map_loop_ctypes(sdfg, state, node))))
        ):
            ctype = "int64_t" if ctype == "auto" else ctype
            if counter is not None:
                position = f"{counter}{d}"
            elif d == 0:
                # the slowest position is below its extent: the linear index is below the trip count
                position = f"({index}{stride})"
            else:
                position = f"(({index}{stride}) % ({cpp.sym2cpp(size)}))"
            lines.append(f"const {ctype} {var} = {cpp.sym2cpp(begin)} + {cpp.sym2cpp(step)} * {position};")
            stride += f" / ({cpp.sym2cpp(size)})"
        return lines[::-1]

    @staticmethod
    def range_private_odometer(
        node: nodes.MapEntry, counter: str, first: str = "", last: str = ""
    ) -> tuple[list[str], str]:
        """``(declarations, step)`` of the positions of ``node``'s parameters over consecutive linear iterations from
        ``first``: one division per parameter before the loop, then the step atop each iteration carries the last
        position into the earlier ones, where the delinearization costs a division per parameter per iteration
        (two 64-bit divisions per pixel of a histogram). The last position starts one below, as the step comes
        first. An empty chunk ``[first, last)`` divides by nothing: an extent may be zero."""
        sizes = [cpp.sym2cpp(size) for size in node.map.range.size(for_codegen=True)]
        final = len(sizes) - 1
        declarations, stride = [], ""
        for d in reversed(range(len(sizes))):
            position = f"({first}{stride})" if d == 0 else f"(({first}{stride}) % ({sizes[d]}))"
            start = f"({first} < {last}) ? {position} : 0"
            declarations.append(f"int64_t {counter}{d} = ({start}){' - 1' if d == final else ''};")
            stride += f" / ({sizes[d]})"
        step = f"++{counter}0;"
        for d in range(1, len(sizes)):
            step = f"if (++{counter}{d} == ({sizes[d]})) {{ {counter}{d} = 0; {step} }}"
        return declarations[::-1], step

    def _open_range_private(
        self,
        sdfg: SDFG,
        state: SDFGState,
        node: nodes.MapEntry,
        targets: dict[str, tuple],
        function_stream: CodeIOStream,
        result: CodeIOStream,
        cfg: ControlFlowRegion,
        state_id: int,
    ) -> dict:
        """Open the parallel region of a range-privatized map: the index pre-pass over each thread's chunk of
        the linearized range, the ``dace::range_private::Order`` that chooses the iteration order from it, then
        each accumulator's private rows shadowing its pointer. Returns the plan :meth:`_close_range_private`
        combines and the body loop iterates."""
        if cpf_lowering.standalone():
            return self.open_standalone_range_private(
                sdfg, state, node, targets, function_stream, result, cfg, state_id
            )
        function_stream.write("#include <omp.h>\n#include <dace/range_private.h>", cfg, state_id, node)
        prefix = f"__rp{self._range_private_count}"
        self._range_private_count += 1
        groups: dict[tuple, list[str]] = {}
        for name, (_redtype, sources) in targets.items():
            groups.setdefault(sources.sites, []).append(name)

        nthreads = str(node.map.omp_num_threads) if node.map.omp_num_threads > 0 else "omp_get_max_threads()"
        parallel_if = node.map.omp_parallel_if
        condition = None if parallel_if is None else sym2cpp(parallel_if)
        if condition is not None:
            nthreads = f"(({condition}) ? {nthreads} : 1)"
        trips = " * ".join(
            f"std::max<int64_t>(0, {cpp.sym2cpp(size)})" for size in node.map.range.size(for_codegen=True)
        )
        order = f"{prefix}_order"
        # A persistent accumulator is named by a local pointer, which its private rows then shadow
        lines = [
            *self._bind_reduction_aliases(sdfg, list(targets)).splitlines(),
            f"const int {prefix}_nt = {nthreads};",
        ]
        plan = {"prefix": prefix, "accumulators": [], "flags": {}, "standalone": False}
        for name, (redtype, _sources) in targets.items():
            desc = sdfg.arrays[name]
            ptr = self.ptr(name, desc, sdfg)
            atomic = any(redtype in ops and desc.dtype in types for ops, types in self._HOST_ATOMIC_UPDATES)
            credtype = "dace::ReductionType::" + str(redtype)[str(redtype).find(".") + 1 :]
            lines.append(
                f"dace::range_private::Accumulator<{credtype}, {desc.dtype.ctype}, {str(atomic).lower()}> "
                f"{prefix}_{ptr}({prefix}_nt, {cpp.sym2cpp(desc.shape[0])}, {cpp.sym2cpp(desc.strides[0])});"
            )
            plan["accumulators"].append(ptr)
            plan["flags"][name] = f"{prefix}_atomic_{ptr}" if atomic else None
        row_bytes = [
            " + ".join(f"{cpp.sym2cpp(sdfg.arrays[n].strides[0])} * {sdfg.arrays[n].dtype.bytes}" for n in names)
            for names in groups.values()
        ]
        atomic_groups = [str(all(plan["flags"][n] is not None for n in names)).lower() for names in groups.values()]
        row_counts = [cpp.sym2cpp(sdfg.arrays[names[0]].shape[0]) for names in groups.values()]
        g = len(groups)
        # An order an enclosing loop leaves invariant lives in the state struct; its pre-pass reruns once a state
        # ahead of that loop sets the stale flag, or for a different team
        stale = node.map.omp_range_privatize_stale
        cached = (
            stale in sdfg.arrays
            and sdfg.arrays[stale].transient
            and sdfg.arrays[stale].lifetime == dtypes.AllocationLifetime.Persistent
        )
        if cached:
            self._frame.statestruct.append(f"std::shared_ptr<void> {prefix}_cache;")
            flag = self.ptr(stale, sdfg.arrays[stale], sdfg)
            lines += [
                f"bool {prefix}_reuse;",
                f"dace::range_private::Order& {order} = dace::range_private::cached_order(__state->{prefix}_cache, "
                f"{flag}, {prefix}_nt, {trips}, {g}, {prefix}_reuse);",
                f"{flag} = false;",
            ]
        else:
            lines.append(f"dace::range_private::Order {order}({prefix}_nt, {trips}, {g});")
        lines += [
            f"const int64_t {prefix}_rb[{g}] = {{{', '.join(f'(int64_t)({b})' for b in row_bytes)}}};",
            f"const bool {prefix}_at[{g}] = {{{', '.join(atomic_groups)}}};",
            f"const int64_t {prefix}_rows[{g}] = {{{', '.join(f'(int64_t)({r})' for r in row_counts)}}};",
            f"#pragma omp parallel num_threads({prefix}_nt)" + ("" if condition is None else f" if({condition})"),
            "{",
            f"const int {prefix}_t = omp_get_thread_num();",
            f"const int {prefix}_T = omp_get_num_threads();",
        ]
        if cached:
            lines += [f"if ({prefix}_T == 1 && {prefix}_reuse) {{", f"{order}.restart();", "}"]
        lines.append(f"if ({prefix}_T > 1) {{")
        if cached:
            lines += [
                f"if (!({prefix}_reuse && {prefix}_T == {order}.teams())) {{",
                f"if ({prefix}_reuse) {{",
                "#pragma omp single",
                f"{order}.restart();",
                "}",
            ]
        # The rows one iteration writes: its parameters at ``{prefix}_k``, then ``lo``, ``hi`` and the update count
        visit = [
            *self.range_private_params(sdfg, state, node, f"{prefix}_k"),
            f"int64_t {prefix}_lo[{g}], {prefix}_hi[{g}], {prefix}_n[{g}];",
        ]
        for i, sites in enumerate(groups):
            lo, hi, count = f"{prefix}_lo[{i}]", f"{prefix}_hi[{i}]", f"{prefix}_n[{i}]"
            visit.append(
                f"{lo} = std::numeric_limits<int64_t>::max(); {hi} = std::numeric_limits<int64_t>::min(); {count} = 0;"
            )
            row = (
                f"{{{{ const int64_t {prefix}_v = (int64_t)({{}}); {lo} = std::min({lo}, {prefix}_v); "
                f"{hi} = std::max({hi}, {prefix}_v); {count} += {{}}; }}}}"
            )
            for site in sites:
                types = self._range_private_locals(site, {})
                visit += ["{", *self._range_private_site(sdfg, site, types, row), "}"]
        # The chunk bounds are locals: a call in the loop condition is reloaded and divided again every iteration,
        # since the accumulator's stores may alias the order's members
        first, last = f"{prefix}_first", f"{prefix}_last"
        lines += [
            f"const int64_t {first} = {order}.first({prefix}_t, {prefix}_T);",
            f"const int64_t {last} = {order}.first({prefix}_t + 1, {prefix}_T);",
            # A sample of the chunk first: where it already spans too many rows for private copies to pay, every
            # thread updates the shared rows atomically, and neither the pre-pass nor an order is needed
            f"int64_t {prefix}_slo[{g}], {prefix}_shi[{g}], {prefix}_sn[{g}];",
            f"for (int {prefix}_g = 0; {prefix}_g < {g}; ++{prefix}_g) {{ {prefix}_slo[{prefix}_g] = "
            f"std::numeric_limits<int64_t>::max(); {prefix}_shi[{prefix}_g] = std::numeric_limits<int64_t>::min(); "
            f"{prefix}_sn[{prefix}_g] = 0; }}",
            f"const int64_t {prefix}_step = dace::range_private::sample_step({last} - {first});",
            f"for (int64_t {prefix}_k = {first}; {prefix}_k < {last}; {prefix}_k += {prefix}_step) {{",
            *visit,
            f"for (int {prefix}_g = 0; {prefix}_g < {g}; ++{prefix}_g) {{ {prefix}_slo[{prefix}_g] = "
            f"std::min({prefix}_slo[{prefix}_g], {prefix}_lo[{prefix}_g]); {prefix}_shi[{prefix}_g] = "
            f"std::max({prefix}_shi[{prefix}_g], {prefix}_hi[{prefix}_g]); {prefix}_sn[{prefix}_g] += "
            f"{prefix}_n[{prefix}_g]; }}",
            "}",
            f"if (!{order}.sampled_atomic({prefix}_t, {prefix}_T, {prefix}_slo, {prefix}_shi, {prefix}_sn, "
            f"{prefix}_step, {prefix}_at, {prefix}_rows)) {{",
            f"for (int64_t {prefix}_k = {first}; {prefix}_k < {last}; ++{prefix}_k) {{",
            *visit,
            f"{order}.note({prefix}_t, {prefix}_k, {prefix}_lo, {prefix}_hi, {prefix}_n);",
            "}",
            f"{order}.arrange({prefix}_t, {prefix}_T, {prefix}_rb, {prefix}_at);",
            "}",
            *(["}"] if cached else []),
            "}",
        ]
        for i, names in enumerate(groups.values()):
            for name in names:
                desc = sdfg.arrays[name]
                ptr, ctype = self.ptr(name, desc, sdfg), desc.dtype.ctype
                flag = f"{prefix}_atomic_{ptr}"
                lines += [
                    f"{ctype}* const {prefix}_shared_{ptr} = {ptr};",
                    f"bool {flag};",
                    f"{ctype}* {ptr} = {prefix}_{ptr}.open({prefix}_t, {prefix}_shared_{ptr}, "
                    f"{order}.lo({prefix}_t, {i}), {order}.hi({prefix}_t, {i}), {order}.updates({prefix}_t, {i}), "
                    f"{prefix}_T == 1 || {order}.owned({prefix}_t, {i}), {flag});",
                ]
        result.write("\n".join(lines), cfg, state_id, node)
        return plan

    def _range_private_loop(self, sdfg: SDFG, state: SDFGState, node: nodes.MapEntry, plan: dict) -> str:
        """The body loop of a range-privatized map: the thread's chunk in the chosen order, one brace per
        parameter as the map exit closes."""
        if plan["standalone"]:
            return self.standalone_range_private_loop(sdfg, state, node, plan)
        p = plan["prefix"]
        # Bounds hoisted as in the pre-pass: the arranged chunk, read once
        bounds = [
            f"const int64_t {p}_first = {p}_order.first({p}_t, {p}_T);",
            f"const int64_t {p}_last = {p}_order.first({p}_t + 1, {p}_T);",
        ]
        if len(node.map.params) == 1:
            lines = [
                *bounds,
                f"for (int64_t {p}_k = {p}_first; {p}_k < {p}_last; ++{p}_k) {{",
                f"const int64_t {p}_i = {p}_order[{p}_k];",
            ]
            return "\n".join(lines + self.range_private_params(sdfg, state, node, f"{p}_i"))
        # A run of consecutive iterations along the last parameter (the rest of its row in index order, one
        # iteration in a sorted order) is an inner loop: one division per run, not two per pixel of a histogram
        sizes = [cpp.sym2cpp(size) for size in node.map.range.size(for_codegen=True)]
        final, outer, stride = len(sizes) - 1, [], f" / ({sizes[-1]})"
        for d in reversed(range(final)):
            position = f"{p}_i{stride}" if d == 0 else f"({p}_i{stride}) % ({sizes[d]})"
            outer.append(f"const int64_t {p}_c{d} = {position};")
            stride += f" / ({sizes[d]})"
        lines = [
            *bounds,
            f"const bool {p}_runs = {p}_order.identity();",
            f"for (int64_t {p}_k = {p}_first, {p}_run = 1; {p}_k < {p}_last; {p}_k += {p}_run) {{",
            f"const int64_t {p}_i = {p}_order[{p}_k];",
            *outer[::-1],
            f"const int64_t {p}_r = {p}_i % ({sizes[final]});",
            f"{p}_run = {p}_runs ? std::min<int64_t>({p}_last - {p}_k, ({sizes[final]}) - {p}_r) : 1;",
            f"for (int64_t {p}_c{final} = {p}_r; {p}_c{final} < {p}_r + {p}_run; ++{p}_c{final}) {{",
            *self.range_private_params(sdfg, state, node, f"{p}_i", f"{p}_c"),
        ]
        return "\n".join(lines + ["{"] * (len(node.map.params) - 2))

    def _close_range_private(
        self, plan: dict, result: CodeIOStream, cfg: ControlFlowRegion, state_id: int, node: nodes.MapExit
    ) -> None:
        """Fold every thread's private rows into the shared accumulators once all bodies are done, and close the
        region."""
        if plan["standalone"]:
            self.close_standalone_range_private(plan, result, cfg, state_id, node)
            return
        p = plan["prefix"]
        lines = [f"if ({p}_T > 1) {{", "#pragma omp barrier"]
        lines += [f"{p}_{ptr}.combine({p}_t, {p}_T, {p}_shared_{ptr});" for ptr in plan["accumulators"]]
        lines += ["}", "}"]
        result.write("\n".join(lines), cfg, state_id, node)

    def range_private_stale_maps(self, sdfg: SDFG) -> dict[str, tuple]:
        """``{stale flag: (state, map entry)}`` of the range-privatized maps of ``sdfg`` whose pre-pass an
        enclosing loop leaves invariant, as :func:`rpsr.mark_stale_ahead` marked them; a CPF unit keeps their
        pre-pass and private rows in a cache the flag's declaration declares and its deallocation frees."""
        found = self.range_private_stale.get(sdfg.cfg_id)
        if found is None:
            found = {}
            for state in sdfg.states():
                for node in state.nodes():
                    stale = node.map.omp_range_privatize_stale if isinstance(node, nodes.MapEntry) else None
                    if node_is_range_private_cached(sdfg, node, stale):
                        found[stale] = (state, node)
            self.range_private_stale[sdfg.cfg_id] = found
        return found

    def range_private_hoist(self, sdfg: SDFG, stale: str) -> LoopRegion | None:
        """The loop ahead of which the state setting ``stale`` runs."""
        for state in sdfg.states():
            if any(
                isinstance(n, nodes.AccessNode) and n.data == stale and state.in_degree(n) > 0 for n in state.nodes()
            ):
                block = state
                while block is not None and not isinstance(block, LoopRegion):
                    following = block.parent_graph.successors(block)
                    block = following[0] if len(following) == 1 else None
                return block
        return None

    def range_private_prepass(
        self, sdfg: SDFG, state: SDFGState, node: nodes.MapEntry, groups: dict[tuple, list[str]], p: str
    ) -> list[str]:
        """The body of the index pre-pass over iteration ``{p}_j``: the map's parameters at that iteration, then
        every write site's index computation folding its row into ``{p}_lo``, ``{p}_hi`` and ``{p}_cnt``."""
        lines = [
            self.range_private_odometer(node, f"{p}_d")[1],
            *self.range_private_params(sdfg, state, node, f"{p}_j", f"{p}_d"),
        ]
        for i, sites in enumerate(groups):
            lo, hi, count = f"{p}_lo[{i}]", f"{p}_hi[{i}]", f"{p}_cnt[{i}]"
            row = (
                f"{{{{ const int64_t {p}_v = (int64_t)({{}}); if ({p}_v < {lo}) {lo} = {p}_v; "
                f"if ({p}_v > {hi}) {hi} = {p}_v; {count} += {{}}; }}}}"
            )
            for site in sites:
                types = self._range_private_locals(site, {})
                lines += ["{", *self._range_private_site(sdfg, site, types, row), "}"]
        return lines

    def open_standalone_range_private(
        self,
        sdfg: SDFG,
        state: SDFGState,
        node: nodes.MapEntry,
        targets: dict[str, tuple],
        function_stream: CodeIOStream,
        result: CodeIOStream,
        cfg: ControlFlowRegion,
        state_id: int,
    ) -> dict:
        """:meth:`_open_range_private` in a CPF unit, which has no ``range_private.h``: plain C that is also C++.
        Each thread takes one static contiguous chunk in index order (no sampling, no sort). The pre-pass and the
        private rows live in a cache block, built once per entry of the loop that leaves the index computation
        invariant (or per execution where none does) and shared with a later map of the same index computation."""
        function_stream.write("#include <omp.h>", cfg, state_id, node)
        p = f"__rp{self._range_private_count}"
        self._range_private_count += 1
        groups: dict[tuple, list[str]] = {}
        for name, (redtype, sources) in targets.items():
            groups.setdefault(sources.sites, []).append(name)
        g, a = len(groups), len(targets)
        nthreads = str(node.map.omp_num_threads) if node.map.omp_num_threads > 0 else "omp_get_max_threads()"
        parallel_if = node.map.omp_parallel_if
        condition = None if parallel_if is None else sym2cpp(parallel_if)
        if condition is not None:
            nthreads = f"(({condition}) ? {nthreads} : 1)"
        sizes = [cpp.sym2cpp(size) for size in node.map.range.size(for_codegen=True)]
        trips = " * ".join(f"(({size}) > 0 ? (int64_t)({size}) : 0)" for size in sizes)
        stale = node.map.omp_range_privatize_stale
        cached = stale in self.range_private_stale_maps(sdfg)
        flag = self.ptr(stale, sdfg.arrays[stale], sdfg) if cached else None
        cache = f"{flag}_cache" if cached else f"{p}_cache"
        atomics = not cpf_lowering.device() and all(
            any(plan[0] in ops and sdfg.arrays[name].dtype in types for ops, types in self._HOST_ATOMIC_UPDATES)
            for name, plan in targets.items()
        )
        # A map of the same index computation, iteration space and team ahead in the same hoisting loop: once its
        # pre-pass ran for this entry of the loop (its stale flag is clear), this map copies its spans. Every
        # accumulator of this map must have an atomic update, which it takes while those spans are not current.
        donor = None
        if cached:
            prepass = "\n".join(self.range_private_prepass(sdfg, state, node, groups, "P"))
            local = list(node.map.params) + [
                v for sites in groups for site in sites for v in self._range_private_locals(site, {})
            ]
            for i, v in enumerate(dict.fromkeys(local)):
                prepass = re.sub(rf"\b{re.escape(v)}\b", f"P_v{i}", prepass)
            key = (sdfg.cfg_id, id(self.range_private_hoist(sdfg, stale)), prepass, trips, nthreads)
            donor = self.range_private_donors.setdefault(key, (flag, cache))
            donor = None if donor == (flag, cache) or not atomics else donor
        # Block layout (int64_t words): [0] the team that built it, [1] the number of private-row pointers, [2] the
        # word they start at; then per thread and group lo, hi, update count; per accumulator and thread its private
        # span lo, hi; per accumulator and thread the private rows' base pointer (0: none).
        spans, ranges, pointers = "3", f"{p}_r", f"{p}_q"
        lines = [
            f"// range-private scatter reduction into {', '.join(targets)}: the iterations write rows found only at",
            "// run time (an index array), so no thread can be given a fixed slice of the accumulator. Instead of a",
            "// private copy of the WHOLE accumulator per thread (an OpenMP array-section reduction clause, which",
            "// fills and combines every row on every thread), each thread copies only the rows its own iterations",
            "// write:",
            "//   1. every thread takes one contiguous chunk of the iterations, the same static split every time;",
            "//   2. a pre-pass over the chunk evaluates only the index computation of each write and records the",
            "//      lowest and highest row written ([lo, hi]) and the number of updates;",
            f"//   3. a thread whose span is at most {RANGE_PRIVATE_ROWS_PER_UPDATE} rows per update accumulates into a "
            "private copy of",
            "//      rows [lo, hi] only, reset to the operator's identity before each execution; a thread whose span",
            "//      is wider (scattered indices: filling and folding the copy would cost more than the updates it",
            "//      saves) updates the shared rows with omp atomic updates instead, where the element type admits one;",
            "//   4. the loop body runs over the same chunk, writing through the chosen pointer;",
            "//   5. after a barrier, the union of all private spans is cut into one block of rows per thread, and each",
            "//      thread folds every thread's private rows of its block into the shared rows in thread order 0, 1,",
            "//      ...: no two threads write one row, and each row combines its copies in a fixed order.",
        ]
        if cached:
            lines += [
                f"// The spans and the private rows live in the block {cache}, declared and freed with {flag}: the",
                "// index computation reads nothing the enclosing loop writes, so steps 1-3 run only when that loop",
                f"// is entered anew ({flag} set ahead of it) or the team size changed; other executions reuse them.",
            ]
            if donor is not None:
                lines += [
                    f"// An earlier loop of this one's index computation and iteration space keeps its spans in "
                    f"{donor[1]}: while",
                    f"// they are current ({donor[0]} clear, same team) this loop copies them and runs no pre-pass of its",
                    "// own; while they are not (that loop did not run since this one's was entered), every thread updates",
                    "// the shared rows atomically and the spans are copied on a later execution.",
                ]
        else:
            lines.append(f"// The spans and the private rows live in the block {cache} for this execution.")
        lines += [
            *self._bind_reduction_aliases(sdfg, list(targets)).splitlines(),
            f"const int {p}_nt = {nthreads};",
            f"const int64_t {p}_n = {trips};",
            *([] if cached else [f"int64_t* {cache} = NULL;"]),
            f"int {p}_parallel = 0;",
            f"#pragma omp parallel num_threads({p}_nt)" + ("" if condition is None else f" if({condition})"),
            "{",
            f"const int {p}_t = omp_get_thread_num();",
            f"const int {p}_T = omp_get_num_threads();",
            f"// This thread's chunk: iterations [{p}_first, {p}_last) of the linearized range, in index order",
            f"const int64_t {p}_first = {p}_n * {p}_t / {p}_T;",
            f"const int64_t {p}_last = {p}_n * ({p}_t + 1) / {p}_T;",
            f"// Words of the cache block where the private spans ({p}_r) and the private-row pointers ({p}_q) start",
            f"const int64_t {p}_r = 3 + 3 * {g} * {p}_T;",
            f"const int64_t {p}_q = {p}_r + 2 * {a} * {p}_T;",
            f"if ({p}_T > 1) {{",
            f"if ({f'{flag} || ' if cached else ''}!{cache} || {cache}[0] != {p}_T) {{",
            "// range-private rebuild: every thread has read the old block before one thread replaces it",
            "#pragma omp barrier",
            "#pragma omp single",
            "{",
            range_private_free(cache),
            f"{cache} = (int64_t*)malloc(sizeof(int64_t) * (size_t)({pointers} + {a} * {p}_T));",
            f"if (!{cache}) abort();",
            f"{cache}[0] = {p}_T;",
            f"{cache}[1] = {a} * {p}_T;",
            f"{cache}[2] = {pointers};",
            f"for (int64_t {p}_i = 0; {p}_i < {a} * {p}_T; ++{p}_i) {cache}[{pointers} + {p}_i] = 0;",
            "}",
        ]
        span = f"{cache}[{spans} + 3 * ({p}_t * {g} + {{0}}) + {{1}}]"
        note = [
            "// range-private pre-pass: per group of accumulators sharing their write sites, the lowest and highest",
            "// row the chunk writes and how many updates it makes",
        ]
        prepass = [
            f"int64_t {p}_lo[{g}], {p}_hi[{g}], {p}_cnt[{g}];",
            *[f"{p}_lo[{i}] = INT64_MAX; {p}_hi[{i}] = INT64_MIN; {p}_cnt[{i}] = 0;" for i in range(g)],
            *self.range_private_odometer(node, f"{p}_d", f"{p}_first", f"{p}_last")[0],
            f"for (int64_t {p}_j = {p}_first; {p}_j < {p}_last; ++{p}_j) {{",
            *self.range_private_prepass(sdfg, state, node, groups, p),
            "}",
            *[
                f"{span.format(i, 0)} = {p}_lo[{i}]; {span.format(i, 1)} = {p}_hi[{i}]; "
                f"{span.format(i, 2)} = {p}_cnt[{i}];"
                for i in range(g)
            ],
        ]
        if donor is not None:
            other = donor[1]
            lines += [
                "// range-private spans: per group, the lowest and highest row the chunk writes and its update count,",
                f"// copied from {other} while it is current (no pre-pass of its own)",
                f"if (!{donor[0]} && {other} && {other}[0] == {p}_T) {{",
                f"for (int64_t {p}_i = 0; {p}_i < 3 * {g}; ++{p}_i) {cache}[{spans} + 3 * {g} * {p}_t + {p}_i] = "
                f"{other}[{spans} + 3 * {g} * {p}_t + {p}_i];",
                "} else {",
                *[
                    f"{span.format(i, 0)} = INT64_MAX; {span.format(i, 1)} = INT64_MIN; {span.format(i, 2)} = 0;"
                    for i in range(g)
                ],
                "}",
            ]
        else:
            lines += [*note, "{", *prepass, "}"]
        decide, body, entries = [], [], {}
        for i, names_in_group in enumerate(groups.values()):
            for name in names_in_group:
                index = list(targets).index(name)
                desc = sdfg.arrays[name]
                ptr, ctype = self.ptr(name, desc, sdfg), desc.dtype.ctype
                rows, row = cpp.sym2cpp(desc.shape[0]), cpp.sym2cpp(desc.strides[0])
                redtype = targets[name][0]
                atomic = not cpf_lowering.device() and any(
                    redtype in ops and desc.dtype in types for ops, types in self._HOST_ATOMIC_UPDATES
                )
                rflag = f"{p}_atomic_{ptr}" if atomic else None
                types = (desc.dtype.to_string(), desc.dtype.to_string())
                entries[name] = (ptr, redtype, ctype, row, types, index, rflag)
                lo, hi, size, own = f"{p}_lo_{ptr}", f"{p}_hi_{ptr}", f"{p}_size_{ptr}", f"{p}_priv_{ptr}"
                mine_lo = f"{cache}[{ranges} + 2 * ({index} * {p}_T + {p}_t)]"
                mine_hi = f"{cache}[{ranges} + 2 * ({index} * {p}_T + {p}_t) + 1]"
                base = f"{cache}[{pointers} + {index} * {p}_T + {p}_t]"
                wanted = f"{hi} >= {lo}"
                if atomic:
                    wanted += f" && {hi} - {lo} + 1 <= {RANGE_PRIVATE_ROWS_PER_UPDATE} * {span.format(i, 2)}"
                decide += [
                    "{",
                    f"// {name}: the rows [lo, hi] the chunk writes, clipped to the array; private rows only while",
                    "// the span is narrow, or always where no atomic update exists",
                    f"const int64_t {lo} = {span.format(i, 0)} > 0 ? {span.format(i, 0)} : 0;",
                    f"const int64_t {hi} = {span.format(i, 1)} < ({rows}) - 1 ? {span.format(i, 1)} : ({rows}) - 1;",
                    f"{ctype}* const {own} = ({wanted}) ? ({ctype}*)malloc(sizeof({ctype}) * (size_t)(({hi} - {lo} + 1) * "
                    f"({row}))) : NULL;",
                    *([] if atomic else [f"if (({wanted}) && !{own}) abort();"]),
                    f"{mine_lo} = {own} ? {lo} : 1;",
                    f"{mine_hi} = {own} ? {hi} : 0;",
                    f"{base} = (int64_t)(intptr_t){own};",
                    "}",
                ]
                identity = range_private_identity(redtype, desc.dtype)
                body += [
                    f"// {name}: this thread's private rows (NULL: it updates the shared rows), reset to the identity",
                    f"{ctype}* const {p}_shared_{ptr} = {ptr};",
                    f"{ctype}* const {own} = ({p}_T > 1) ? ({ctype}*)(intptr_t){base} : NULL;",
                    f"const int64_t {lo} = ({p}_T > 1) ? {mine_lo} : 0;",
                    f"const int64_t {size} = {own} ? ({mine_hi} - {lo} + 1) * ({row}) : 0;",
                    f"for (int64_t {p}_i = 0; {p}_i < {size}; ++{p}_i) {own}[{p}_i] = {identity};",
                    *([f"const bool {rflag} = {p}_T > 1 && !{own};"] if atomic else []),
                    f"// The body writes {name} through this pointer: the private rows, offset so that row r is at r",
                    f"{ctype}* {ptr} = {own} ? {own} - {lo} * ({row}) : {p}_shared_{ptr};",
                ]
        lines += [*decide, "}", "}", *body]
        plan = {
            "prefix": p,
            "standalone": True,
            "cache": cache,
            "flag": flag,
            "donor": donor,
            "ranges": ranges,
            "pointers": pointers,
            "accumulators": list(entries.values()),
            "flags": {name: entry[-1] for name, entry in entries.items()},
        }
        result.write("\n".join(lines), cfg, state_id, node)
        return plan

    def standalone_range_private_loop(self, sdfg: SDFG, state: SDFGState, node: nodes.MapEntry, plan: dict) -> str:
        """The body loop of a standalone range-privatized map: the same chunk the pre-pass visited."""
        p = plan["prefix"]
        lines = [
            *self.range_private_odometer(node, f"{p}_c", f"{p}_first", f"{p}_last")[0],
            f"for (int64_t {p}_k = {p}_first; {p}_k < {p}_last; ++{p}_k) {{",
            self.range_private_odometer(node, f"{p}_c")[1],
            *self.range_private_params(sdfg, state, node, f"{p}_k", f"{p}_c"),
        ]
        return "\n".join(lines + ["{"] * (len(node.map.params) - 1))

    def close_standalone_range_private(
        self, plan: dict, result: CodeIOStream, cfg: ControlFlowRegion, state_id: int, node: nodes.MapExit
    ) -> None:
        """Fold the private rows by row owner in fixed thread order and close the region; the cache stays for the
        next execution (or is freed here when it is this execution's own)."""
        p, cache, ranges, pointers = plan["prefix"], plan["cache"], plan["ranges"], plan["pointers"]
        lines = [
            f"if ({p}_T > 1) {{",
            f"if ({p}_t == 0) {p}_parallel = 1;",
            "// range-private fold: every body is done; each thread folds into its block of the rows any thread",
            "// holds privately, the copies taken in thread order, so the result does not depend on the schedule",
            "#pragma omp barrier",
        ]
        for ptr, redtype, ctype, row, types, index, rflag in plan["accumulators"]:
            shared = f"{p}_shared_{ptr}"
            slo = f"{cache}[{ranges} + 2 * ({index} * {p}_T + {p}_s)]"
            shi = f"{cache}[{ranges} + 2 * ({index} * {p}_T + {p}_s) + 1]"
            fold = standalone_wcr_expression(redtype, f"{shared}[{p}_e]", f"{p}_src[{p}_e - {p}_off]", types)
            lines += [
                "{",
                f"int64_t {p}_a = INT64_MAX, {p}_b = INT64_MIN;",
                f"for (int {p}_s = 0; {p}_s < {p}_T; ++{p}_s) {{",
                f"if ({slo} <= {shi}) {{",
                f"if ({slo} < {p}_a) {p}_a = {slo};",
                f"if ({shi} > {p}_b) {p}_b = {shi};",
                "}",
                "}",
                f"if ({p}_a <= {p}_b) {{",
                f"// This thread's block of rows [{p}_blo, {p}_bhi) of the union [{p}_a, {p}_b] of the private spans",
                f"const int64_t {p}_blo = {p}_a + ({p}_b - {p}_a + 1) * {p}_t / {p}_T;",
                f"const int64_t {p}_bhi = {p}_a + ({p}_b - {p}_a + 1) * ({p}_t + 1) / {p}_T;",
                f"for (int {p}_s = 0; {p}_s < {p}_T; ++{p}_s) {{",
                f"const {ctype}* const {p}_src = (const {ctype}*)(intptr_t){cache}[{pointers} + {index} * {p}_T + {p}_s];",
                f"const int64_t {p}_off = {slo} * ({row});",
                f"const int64_t {p}_from = {slo} > {p}_blo ? {slo} : {p}_blo;",
                f"const int64_t {p}_to = {shi} + 1 < {p}_bhi ? {shi} + 1 : {p}_bhi;",
                f"for (int64_t {p}_e = {p}_from * ({row}); {p}_e < {p}_to * ({row}); ++{p}_e) {{",
                f"{shared}[{p}_e] = {fold};",
                "}",
                "}",
                "}",
                "}",
            ]
        lines += ["}", "}", f"if ({p}_parallel) {{"]
        donor = plan["donor"]
        if donor is not None:
            current = f"!{donor[0]} && {donor[1]} && {donor[1]}[0] == {cache}[0]"
            lines += [
                f"// The spans in {cache} are current until the loop is entered anew, once copied from {donor[1]}",
                f"{plan['flag']} = !({current});",
            ]
        elif plan["flag"] is not None:
            lines += [f"// The spans in {cache} are current until the loop is entered anew", f"{plan['flag']} = false;"]
        else:
            lines.append(range_private_free(cache))
        lines.append("}")
        result.write("\n".join(lines), cfg, state_id, node)

    def _range_private_flag(self, name: str) -> str | None:
        """The variable telling whether a thread updates the range-privatized ``name`` atomically, if it may."""
        for flags in reversed(self._range_private_flags):
            if name in flags:
                return flags[name]
        return None

    def _range_private_nest(self, state: SDFGState, node: nodes.NestedSDFG) -> dict[str, str | None]:
        """``{connector: flag or None}`` of the outputs of ``node`` that write a range-privatized accumulator."""
        if not self._range_private_flags:
            return {}
        out = {}
        for e in state.out_edges(node):
            if e.src_conn is not None and any(e.data.data in flags for flags in self._range_private_flags):
                out[e.src_conn] = self._range_private_flag(e.data.data)
        return out

    def _accumulates_into_privatized_array(self, sdfg: SDFG, state: SDFGState, map_entry: nodes.MapEntry) -> bool:
        """Whether ``map_entry``'s body, nested SDFGs included, has a WCR write to an accumulator an enclosing
        range-privatized map holds a private span of."""
        privatized = {name for flags in self._range_private_flags for name in flags}
        if not privatized:
            return False
        scope = state.scope_subgraph(map_entry, include_entry=False, include_exit=True)
        edges = list(scope.edges())
        for node in scope.nodes():
            if isinstance(node, nodes.NestedSDFG):
                edges += [e for nested in node.sdfg.all_sdfgs_recursive() for st in nested.states() for e in st.edges()]
        return any(e.data.wcr is not None and e.data.data in privatized for e in edges)

    def renders_simd(self, sdfg: SDFG, state: SDFGState, map_entry: nodes.MapEntry) -> bool:
        """Whether ``map_entry``'s loop carries ``simd``: ``MarkSIMDMaps`` marked it and, in a standalone
        unit, no accumulation in its body falls back to an ``omp atomic`` form.

        A ``simd`` region and the fallback's atomics do not mix well; vexx_k's complex scatter reaches one
        through the nested SDFG its loop calls. A write this map tree-reduces is not a fallback.
        Nor does a loop take ``simd`` that accumulates into an enclosing map's range-privatized span: those
        scatter writes are plain read-modify-writes, so its lanes would race on a repeated index.
        """
        if not map_entry.map.omp_simd or self._accumulates_into_privatized_array(sdfg, state, map_entry):
            return False
        if not cpf_lowering.standalone():
            return True
        if is_devicelevel_gpu(sdfg, state, map_entry):
            return False  # a device compiler ignores the host pragma
        covered = set()
        if map_entry.map.schedule == dtypes.ScheduleType.CPU_Multicore and emits_tree_reductions(
            self.experimental_codegen
        ):
            covered = {dname for op, target, dname, declare in self._collect_omp_reductions(sdfg, state, map_entry)}
        scope = state.scope_subgraph(map_entry, include_entry=False, include_exit=True)
        graphs = [(state, scope.edges())]
        for node in scope.nodes():
            if isinstance(node, nodes.NestedSDFG):
                graphs.extend(
                    (inner, inner.edges()) for nested in node.sdfg.all_sdfgs_recursive() for inner in nested.states()
                )
        for graph, edges in graphs:
            for edge in edges:
                if edge.data.wcr is None or (graph is state and edge.data.data in covered):
                    continue
                if cpp.is_write_conflicted_with_reason(graph, edge, sdfg_schedule=self._toplevel_schedule) is not None:
                    return False
        return True

    def _generate_MapEntry(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: StateSubgraphView,
        state_id: int,
        node: nodes.MapEntry,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ):
        state_dfg = cfg.state(state_id)
        map_params = node.map.params

        result = callsite_stream
        map_header = ""
        range_private = {}
        in_persistent = False
        omp_reductions = []
        held_reductions = []

        # Encapsulate map with a C scope
        needs_brace = self.map_scope_needs_brace(sdfg, state_dfg, node)
        self._map_scope_braced[self.map_scope_key(cfg, state_id, state_dfg, node)] = needs_brace
        if needs_brace:
            callsite_stream.write("{", cfg, state_id, node)

        # Define all input connectors of this map entry
        for e in dynamic_map_inputs(state_dfg, node):
            if self.ptr(e.data.data, sdfg.arrays[e.data.data], sdfg) != e.dst_conn:
                callsite_stream.write(
                    self.memlet_definition(sdfg, e.data, False, e.dst_conn, e.dst.in_connectors[e.dst_conn]),
                    cfg,
                    state_id,
                    node,
                )

        inner_stream = CodeIOStream()
        self.generate_scope_preamble(sdfg, dfg, state_id, function_stream, callsite_stream, inner_stream)

        # Instrumentation: Pre-scope
        instr = self._dispatcher.instrumentation[node.map.instrument]
        if instr is not None:
            instr.on_scope_entry(sdfg, cfg, state_dfg, node, callsite_stream, inner_stream, function_stream)

        # TODO: Refactor to generate_scope_preamble once a general code
        #  generator (that CPU inherits from) is implemented
        if node.map.schedule in (dtypes.ScheduleType.CPU_Multicore, dtypes.ScheduleType.CPU_Persistent):
            # OpenMP header
            if node.map.schedule == dtypes.ScheduleType.CPU_Multicore and emits_tree_reductions(
                self.experimental_codegen
            ):
                omp_reductions = self._collect_omp_reductions(sdfg, state_dfg, node)
            if node.map.schedule == dtypes.ScheduleType.CPU_Multicore:
                in_persistent = is_in_scope(sdfg, state_dfg, node, [dtypes.ScheduleType.CPU_Persistent])
                if not in_persistent:
                    range_private = self._range_private_targets(sdfg, state_dfg, node)
                if in_persistent:
                    # If already in a #pragma omp parallel, no need to use it twice
                    map_header += "#pragma omp for"
                    if node.map.omp_nowait:
                        map_header += " nowait"
                elif not range_private:
                    # A range-privatized map opens its region and partitions its loops in its prelude.
                    map_header += "#pragma omp parallel for"

            elif node.map.schedule == dtypes.ScheduleType.CPU_Persistent:
                map_header += "#pragma omp parallel"
                # A team no larger than the work one trip shares out pays for: every thread joins every barrier
                work, share = node.map.omp_team_work, int(Config.get("compiler", "cpu", "parallel_min_work_per_thread"))
                if share > 0 and node.map.omp_num_threads <= 0 and (symbolic.issymbolic(work) or int(work) > 0):
                    team = f"(({sym2cpp(work)}) / {share})"
                    function_stream.write("#include <omp.h>", cfg, state_id, node)
                    map_header += (
                        f" num_threads({team} < 1 ? 1 : ({team} < omp_get_max_threads() ? (int){team} : "
                        "omp_get_max_threads()))"
                    )

            # OpenMP schedule properties, also on a worksharing loop inside a persistent team
            if not range_private:
                if node.map.omp_schedule != dtypes.OMPScheduleType.Default:
                    schedule = " schedule("
                    if node.map.omp_schedule == dtypes.OMPScheduleType.Static:
                        schedule += "static"
                    elif node.map.omp_schedule == dtypes.OMPScheduleType.Dynamic:
                        schedule += "dynamic"
                    elif node.map.omp_schedule == dtypes.OMPScheduleType.Guided:
                        schedule += "guided"
                    else:
                        raise ValueError("Unknown OpenMP schedule type")
                    # A symbolic chunk has no truth value, so the "is there a chunk" test is
                    # whether it is the literal 0 that means "no chunk clause" -- never ``> 0``,
                    # which raises on an expression. Everything else goes through sym2cpp, which is
                    # what lets a chunk derived from the trip count and the team size reach the
                    # pragma; OpenMP evaluates chunk_size as an integer expression at run time.
                    chunk = node.map.omp_chunk_size
                    if symbolic.issymbolic(chunk) or int(chunk) > 0:
                        schedule += f", {sym2cpp(chunk)}"
                    schedule += ")"
                    map_header += schedule

            if not in_persistent and not range_private:
                if node.map.omp_parallel_if is not None:
                    map_header += f" if({sym2cpp(node.map.omp_parallel_if)})"
                if node.map.omp_num_threads > 0:
                    map_header += f" num_threads({node.map.omp_num_threads})"

            # OpenMP nested loop properties
            if node.map.schedule == dtypes.ScheduleType.CPU_Multicore and node.map.collapse > 1:
                map_header += " collapse(%d)" % node.map.collapse

            # OpenMP reduction clauses for WCR writes to accumulators outside the map. Atomic-add
            # via wcr_fixed::reduce_atomic is correct but contended -- replacing the (implicit)
            # per-iteration atomic with the OMP runtime's per-thread privatization + final tree
            # reduce is what makes reductions in parallel maps fast. The covered targets are pushed
            # onto ``_omp_reduction_scope_stack`` so the downstream ``write_and_resolve_expr`` skips
            # the now-redundant ``reduce_atomic``.
            # Under a team (``omp for``) a held local would be thread-private, which ``reduction`` rejects
            if omp_reductions and not range_private and not in_persistent:
                omp_reductions, held_reductions = self.one_element_reductions(sdfg, state_dfg, node, omp_reductions)
            # Under a team the clause takes only a variable the compiler sees shared: a scalar an outlined body binds
            # by reference (``double& x``) clang refuses ("reduction variable must be shared"), so the clause reduces
            # it through a local pointer as its one element (``p[0:1]``), whose base may be private
            references = ""
            if in_persistent and sdfg.parent_nsdfg_node is not None:
                omp_reductions, references = self.bind_reference_reductions(sdfg, omp_reductions)
            if omp_reductions:
                declares = []
                aliases = references + (
                    "" if range_private else self._bind_reduction_aliases(sdfg, [d for _o, _c, d, _x in omp_reductions])
                )
                for op_str, clause_target, _dname, declare in omp_reductions:
                    if _dname in range_private:
                        continue
                    map_header += f" reduction({op_str}:{clause_target})"
                    if declare is not None and declare not in declares:
                        declares.append(declare)
                # ``declare reduction`` directives must be in scope before the pragma; emit
                # each unique one on its own line ahead of the ``parallel for``.
                for declare in declares:
                    map_header = declare + "\n" + map_header
                if aliases:
                    map_header = aliases + map_header

            # ``MarkSIMDMaps`` decided this map vectorizes -- it owns the analysis (leaf body, no
            # directive-carrying tasklet, no min/max WCR) and expands a multidimensional map so the
            # marked one is the innermost. Stamp its verdict onto the pragma the map already has;
            # a covered reduction composes with it, the clause already sanctions reassociation
            # inside the combining op, so vector partials are legal.
            # A range-privatized scatter accumulates without a per-lane copy, so its loop takes no ``simd``.
            if (
                node.map.schedule == dtypes.ScheduleType.CPU_Multicore
                and not range_private
                and self.renders_simd(sdfg, state_dfg, node)
            ):
                head, sep, rest = map_header.partition(" for")
                map_header = f"{head}{sep} simd{rest}"

            # Push scope frame even if empty -- ``_generate_MapExit`` always pops. Keyed by
            # target data name so the nested WCR write's covered-check (``memlet.data in
            # frame``) skips the now-redundant atomic and accumulates into the private copy.
            # A range-privatized region has no worksharing loop to carry a clause: its other accumulators stay atomic.
            frame = {} if range_private else {dname: op for op, target, dname, declare in omp_reductions}
            frame.update({name: plan[0] for name, plan in range_private.items()})
            self._omp_reduction_scope_stack.append(frame)

        # A sequential map's WCR accumulator lives in a local scalar for the loop's duration --
        # same arithmetic, same order, one load and one store instead of one pair per iteration.
        # The frame is pushed unconditionally so ``_generate_MapExit`` always has one to drain.
        # A one-element ``reduction`` section is held the same way, in the variable its clause names.
        seq_accumulators = held_reductions
        if node.map.schedule == dtypes.ScheduleType.Sequential:
            seq_accumulators = self._collect_sequential_accumulators(sdfg, state_dfg, node)
        for held in seq_accumulators:
            if held[5] != held[4]:
                result.write(f"{held[3]} {held[5]} = {held[4]};", cfg, state_id, node)
        self._seq_accumulator_stack.append(
            {
                dname: {"var": var, "op": op, "subset": subset, "target": target, "ctype": ctype, "sdfg": sdfg}
                for dname, subset, op, ctype, target, var in seq_accumulators
            }
        )

        if node.map.unroll:
            if node.map.schedule in (dtypes.ScheduleType.CPU_Multicore, dtypes.ScheduleType.CPU_Persistent):
                raise ValueError("An OpenMP map cannot be unrolled (" + node.map.label + ")")

        # A symbolic step whose sign is not statically known is guarded by
        # an assert() (a statically-negative step is already rejected by
        # SDFG validation). Placed before the OpenMP pragma, which must be
        # immediately followed by its loop.
        for _, _, _skip in node.map.range:
            if (_skip > 0) != True:
                result.write(
                    f'assert(({cpp.sym2cpp(_skip)}) > 0 && "a map requires a positive step");\n',
                    cfg,
                    state_id,
                    node,
                )

        if range_private:
            plan = self._open_range_private(
                sdfg, state_dfg, node, range_private, function_stream, result, cfg, state_id
            )
            self._range_private_maps[node.map] = plan
            self._range_private_flags.append(plan["flags"])
            result.write(self._range_private_loop(sdfg, state_dfg, node, plan), cfg, state_id, node)
        else:
            if self.one_trip_in_team(node, in_persistent, omp_reductions):
                # A CPF team's one-trip worksharing loop is thread 0's block: a static ``omp for`` gives its one
                # iteration to thread 0 (``single`` would give it to any thread, and the body may read the thread
                # id); the exit keeps the loop's barrier unless it had ``nowait``.
                map_header = "if (omp_get_thread_num() == 0)"
                self.thread_zero_blocks[node.map] = node.map.omp_nowait
            result.write(map_header, cfg, state_id, node)

        if node.map.schedule == dtypes.ScheduleType.CPU_Persistent:
            result.write("{\n", cfg, state_id, node)

            # Find if bounds are used within the scope
            scope = state_dfg.scope_subgraph(node, False, False)
            fsyms = self._frame.free_symbols(scope)
            # Include external edges
            for n in scope.nodes():
                for e in state_dfg.all_edges(n):
                    fsyms |= e.data.used_symbols(False, e)
            fsyms = set(map(str, fsyms))

            ntid_is_used = "__omp_num_threads" in fsyms
            tid_is_used = node.map.params[0] in fsyms
            if tid_is_used or ntid_is_used:
                function_stream.write("#include <omp.h>", cfg, state_id, node)
            if tid_is_used:
                result.write(f"int {node.map.params[0]} = omp_get_thread_num();", cfg, state_id, node)
            if ntid_is_used:
                result.write("int __omp_num_threads = omp_get_num_threads();", cfg, state_id, node)
        elif not range_private:
            loop_ctypes = self.map_loop_ctypes(sdfg, state_dfg, node)
            for i, r in enumerate(node.map.range):
                var = map_params[i]
                begin, end, skip = r

                if node.map.unroll:
                    unroll_pragma = "#pragma unroll"
                    if node.map.unroll_factor:
                        unroll_pragma += f" {node.map.unroll_factor}"
                    result.write(unroll_pragma, cfg, state_id, node)

                # Determine whether this loop will be immediately preceded by an OpenMP directive.
                # CPU_Multicore / CPU_Persistent emit the pragma in map_header above. A Sequential
                # map emits ``#pragma omp simd`` here, before its innermost loop, exactly when
                # ``MarkSIMDMaps`` marked it -- the pass owns the safety analysis, this renders its
                # verdict. One write site, because the pragma must sit immediately before the
                # ``for``, and only once: a second one has no loop after it ("loop nest expected").
                will_have_openmp = node.map.schedule in (
                    dtypes.ScheduleType.CPU_Multicore,
                    dtypes.ScheduleType.CPU_Persistent,
                )
                pragma = None
                if (
                    not will_have_openmp
                    and not node.map.unroll
                    and i == len(node.map.range) - 1
                    and node.map.schedule == dtypes.ScheduleType.Sequential
                    and self.renders_simd(sdfg, state_dfg, node)
                ):
                    # A loop that accumulates carries the clause only with every accumulator in a register
                    clause = self._simd_reduction_clause(state_dfg, node)
                    if clause is not None:
                        pragma = "#pragma omp simd" + clause
                        will_have_openmp = True

                init = "%s %s = %s" % (loop_ctypes[i], var, cpp.sym2cpp(begin))
                if pragma is not None:
                    # ``#pragma omp simd`` must immediately precede the ``for``; ``None`` means
                    # ``MarkSIMDMaps`` did not mark this map.
                    result.write(pragma, cfg, state_id, node)
                bound = cpp.sym2cpp(end + 1)
                # A range is integral: a ``pow`` bound would compare as floating point, which OpenMP rejects
                if symbolic.has_symbolic_power(end):
                    cast = f"({loop_ctypes[i]})" if cpf_lowering.standalone_c() else loop_ctypes[i]
                    bound = f"{cast}({bound})"
                if self.one_trip_in_team(node, in_persistent, omp_reductions):
                    result.write("{\nconst %s;\n" % init, cfg, state_id, node)
                    continue
                result.write(
                    "for (%s; %s < %s; %s += %s) {\n" % (init, var, bound, var, cpp.sym2cpp(skip)),
                    cfg,
                    state_id,
                    node,
                )

        callsite_stream.write(inner_stream.getvalue())

        # Emit internal transient array allocation
        self._frame.allocate_arrays_in_scope(sdfg, cfg, node, function_stream, result)

    @staticmethod
    def one_trip_in_team(node: nodes.MapEntry, in_persistent: bool, omp_reductions: list) -> bool:
        """Whether a CPF unit renders this worksharing map as ``#pragma omp single``: one dimension of one trip, inside
        a team, with no reduction clause to carry."""
        if not (cpf_lowering.standalone() and in_persistent and not omp_reductions):
            return False
        if node.map.schedule != dtypes.ScheduleType.CPU_Multicore or len(node.map.range) != 1:
            return False
        begin, end, step = node.map.range[0]
        return symbolic.simplify(end - begin) == 0

    def _generate_MapExit(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: StateSubgraphView,
        state_id: int,
        node: nodes.MapExit,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ) -> None:
        result = callsite_stream

        # Obtain start of map
        scope_dict = dfg.scope_dict()
        map_node = scope_dict[node]
        state_dfg = cfg.state(state_id)

        if map_node is None:
            raise ValueError("Exit node " + str(node.map.label) + " is not dominated by a scope entry node")

        # Emit internal transient array deallocation
        self._frame.deallocate_arrays_in_scope(sdfg, cfg, map_node, function_stream, result)

        outer_stream = CodeIOStream()

        # Instrumentation: Post-scope
        instr = self._dispatcher.instrumentation[node.map.instrument]
        if instr is not None and not is_devicelevel_gpu(sdfg, state_dfg, node):
            instr.on_scope_exit(sdfg, cfg, state_dfg, node, outer_stream, callsite_stream, function_stream)

        self.generate_scope_postamble(sdfg, dfg, state_id, function_stream, outer_stream, callsite_stream)

        if map_node.map.schedule == dtypes.ScheduleType.CPU_Persistent:
            result.write("}", cfg, state_id, node)
        else:
            for _ in map_node.map.range:
                result.write("}", cfg, state_id, node)
        if self.thread_zero_blocks.pop(map_node.map, True) is False:
            result.write("#pragma omp barrier", cfg, state_id, node)
        range_private = self._range_private_maps.pop(map_node.map, None)
        if range_private:
            self._range_private_flags.pop()
            self._close_range_private(range_private, result, cfg, state_id, node)

        result.write(outer_stream.getvalue())

        # Drain the sequential accumulators the matching MapEntry hoisted: the loop nest is closed,
        # so the register holds the final value and the single store lands here.
        if self._seq_accumulator_stack:
            for acc in self._seq_accumulator_stack.pop().values():
                if acc["var"] != acc["target"]:
                    result.write(f"{acc['target']} = {acc['var']};", cfg, state_id, node)

        # Close the encapsulating C scope only if the matching MapEntry opened one.
        if self._map_scope_braced.pop(self.map_scope_key(cfg, state_id, state_dfg, map_node), True):
            callsite_stream.write("}", cfg, state_id, node)

        # Pop the OMP-reduction scope frame the matching MapEntry pushed -- only a parallel one does: a sequential
        # map inside a range-private nested SDFG would otherwise pop the nest's frame.
        if map_node.map.schedule in (dtypes.ScheduleType.CPU_Multicore, dtypes.ScheduleType.CPU_Persistent):
            for name in self._omp_reduction_scope_stack.pop():
                alias = self._frame.reduction_aliases.pop((sdfg.cfg_id, name), None)
                if alias is not None:
                    self._dispatcher.defined_vars.remove(alias)

    def _generate_ConsumeEntry(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: StateSubgraphView,
        state_id: int,
        node: nodes.ConsumeEntry,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ) -> None:
        result = callsite_stream

        state_dfg: SDFGState = cfg.nodes()[state_id]

        input_sedge = next(e for e in state_dfg.in_edges(node) if e.dst_conn == "IN_stream")
        output_sedge = next(e for e in state_dfg.out_edges(node) if e.src_conn == "OUT_stream")
        input_stream = state_dfg.memlet_path(input_sedge)[0].src
        input_streamdesc = input_stream.desc(sdfg)

        # Take chunks into account
        if node.consume.chunksize == 1:
            ctype = f"const {input_streamdesc.dtype.ctype}"
            chunk = "{}& {}".format(ctype, "__dace_" + node.consume.label + "_element")
            self._dispatcher.defined_vars.add("__dace_" + node.consume.label + "_element", DefinedType.Scalar, ctype)
        else:
            ctype = f"const {input_streamdesc.dtype.ctype} *"
            chunk = "{} {}, size_t {}".format(
                ctype,
                "__dace_" + node.consume.label + "_elements",
                "__dace_" + node.consume.label + "_numelems",
            )
            self._dispatcher.defined_vars.add("__dace_" + node.consume.label + "_elements", DefinedType.Pointer, ctype)
            self._dispatcher.defined_vars.add(
                "__dace_" + node.consume.label + "_numelems", DefinedType.Scalar, "size_t"
            )

        # Take quiescence condition into account
        if node.consume.condition is not None:
            condition_string = f"[&]() {{ return {cppunparse.cppunparse(node.consume.condition.code, False)}; }}, "
        else:
            condition_string = ""

        inner_stream = CodeIOStream()

        self.generate_scope_preamble(sdfg, dfg, state_id, function_stream, callsite_stream, inner_stream)

        # Instrumentation: Post-scope
        instr = self._dispatcher.instrumentation[node.consume.instrument]
        if instr is not None:
            instr.on_scope_entry(sdfg, state_dfg, node, callsite_stream, inner_stream, function_stream)

        pe_type = node.new_symbols(sdfg, state_dfg, self._frame.symbols_defined_at(state_dfg, node)).get(
            node.consume.pe_index
        )

        result.write(
            "dace::Consume<{chunksz}>::template consume{cond}({stream_in}, "
            "{num_pes}, {condition}"
            "[&]({pe_type} {pe_index}, {element_or_chunk}) {{".format(
                chunksz=node.consume.chunksize,
                cond="" if node.consume.condition is None else "_cond",
                condition=condition_string,
                stream_in=input_stream.data,  # TODO: stream arrays
                element_or_chunk=chunk,
                num_pes=cpp.sym2cpp(node.consume.num_pes),
                pe_type=pe_type.ctype if pe_type is not None else "int",
                pe_index=node.consume.pe_index,
            ),
            cfg,
            state_id,
            node,
        )

        # Since consume is an alias node, we create an actual array for the
        # consumed element and modify the outgoing memlet path ("OUT_stream")
        # TODO: do this before getting to the codegen (preprocess)
        if node.consume.chunksize == 1:
            newname, _ = sdfg.add_scalar(
                "__dace_" + node.consume.label + "_element",
                input_streamdesc.dtype,
                transient=True,
                storage=dtypes.StorageType.Register,
                find_new_name=True,
            )
            ce_node = nodes.AccessNode(newname)
        else:
            newname, _ = sdfg.add_array(
                "__dace_" + node.consume.label + "_elements",
                [node.consume.chunksize],
                input_streamdesc.dtype,
                transient=True,
                storage=dtypes.StorageType.Register,
                find_new_name=True,
            )
            ce_node = nodes.AccessNode(newname)
        state_dfg.add_node(ce_node)
        out_memlet_path = state_dfg.memlet_path(output_sedge)
        state_dfg.remove_edge(out_memlet_path[0])
        state_dfg.add_edge(
            out_memlet_path[0].src,
            out_memlet_path[0].src_conn,
            ce_node,
            None,
            mmlt.Memlet.from_array(ce_node.data, ce_node.desc(sdfg)),
        )
        state_dfg.add_edge(
            ce_node,
            None,
            out_memlet_path[0].dst,
            out_memlet_path[0].dst_conn,
            mmlt.Memlet.from_array(ce_node.data, ce_node.desc(sdfg)),
        )
        for e in out_memlet_path[1:]:
            e.data.data = ce_node.data
        # END of SDFG-rewriting code

        result.write(inner_stream.getvalue())

        # Emit internal transient array allocation
        self._frame.allocate_arrays_in_scope(sdfg, cfg, node, function_stream, result)

    def _generate_ConsumeExit(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: StateSubgraphView,
        state_id: int,
        node: nodes.ConsumeExit,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ) -> None:
        result = callsite_stream

        # Obtain start of map
        scope_dict = dfg.scope_dict()
        entry_node = scope_dict[node]
        state_dfg: SDFGState = cfg.node(state_id)

        if entry_node is None:
            raise ValueError("Exit node " + str(node.consume.label) + " is not dominated by a scope entry node")

        # Emit internal transient array deallocation
        self._frame.deallocate_arrays_in_scope(sdfg, cfg, entry_node, function_stream, result)

        outer_stream = CodeIOStream()

        # Instrumentation: Post-scope
        instr = self._dispatcher.instrumentation[node.consume.instrument]
        if instr is not None:
            instr.on_scope_exit(sdfg, state_dfg, node, outer_stream, callsite_stream, function_stream)

        self.generate_scope_postamble(sdfg, dfg, state_id, function_stream, outer_stream, callsite_stream)

        result.write("});", cfg, state_id, node)

        result.write(outer_stream.getvalue())

    def _generate_AccessNode(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: StateSubgraphView,
        state_id: int,
        node: nodes.Node,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ) -> None:
        state_dfg: SDFGState = cfg.nodes()[state_id]

        if node not in state_dfg.sink_nodes():
            # NOTE: sink nodes are synchronized at the end of a state
            cpp.presynchronize_streams(sdfg, cfg, state_dfg, state_id, node, callsite_stream)

        # Instrumentation: Pre-node
        instr = self._dispatcher.instrumentation[node.instrument]
        if instr is not None:
            instr.on_node_begin(sdfg, cfg, state_dfg, node, callsite_stream, callsite_stream, function_stream)

        sdict = state_dfg.scope_dict()
        for edge in state_dfg.in_edges(node):
            predecessor, _, _, _, memlet = edge
            if memlet.data is None:
                continue  # If the edge has to be skipped

            # Determines if this path ends here or has a definite source (array) node
            memlet_path = state_dfg.memlet_path(edge)
            if memlet_path[-1].dst == node:
                src_node = memlet_path[0].src
                # Only generate code in case this is the innermost scope
                # (copies are generated at the inner scope, where both arrays exist)
                if scope_contains_scope(sdict, src_node, node) and sdict[src_node] != sdict[node]:
                    self._dispatcher.dispatch_copy(
                        src_node,
                        node,
                        edge,
                        sdfg,
                        cfg,
                        dfg,
                        state_id,
                        function_stream,
                        callsite_stream,
                    )

        # Process outgoing memlets (array-to-array write should be emitted
        # from the first leading edge out of the array)
        self.process_out_memlets(
            sdfg,
            cfg,
            state_id,
            node,
            dfg,
            self._dispatcher,
            callsite_stream,
            False,
            function_stream,
        )

        # Instrumentation: Post-node
        if instr is not None:
            instr.on_node_end(sdfg, cfg, state_dfg, node, callsite_stream, callsite_stream, function_stream)

    # Methods for subclasses to override

    @staticmethod
    def map_scope_key(cfg: ControlFlowRegion, state_id: int, state_dfg: SDFGState, entry: nodes.MapEntry) -> tuple:
        """Structural identity of a map scope, for pairing a MapExit's brace with its MapEntry's.

        NOT ``id(node.map)``: that assumes ``entry.map is exit.map``, which a transformation can break
        by deep-copying the two nodes against separate memos, and CPython reuses an id once an object
        is freed. Either way the exit would miss the entry's record, fall back to "was braced", and
        emit a ``}`` with no ``{`` -- silently unbalanced C++ rather than an error (LoopPeeling did
        exactly this). The block/node ids are stable for the whole of codegen.
        """
        return (cfg.cfg_id, state_id, state_dfg.node_id(entry))

    def map_scope_needs_brace(self, sdfg: SDFG, state_dfg: SDFGState, node: nodes.MapEntry) -> bool:
        """Whether the map's encapsulating C scope (``{ ... }``) must be emitted. It bounds only what is
        declared ahead of the loop headers (dynamic map inputs, scope preamble, instrumentation locals,
        OpenMP ``declare reduction``), not scope-lifetime transients (scoped by the innermost loop body).
        Always True here; the readable generator overrides it to drop braces that bound nothing."""
        return True

    def generate_scope_preamble(self, sdfg, dfg_scope, state_id, function_stream, outer_stream, inner_stream):
        """
        Generates code for the beginning of an SDFG scope, outputting it to
        the given code streams.

        :param sdfg: The SDFG to generate code from.
        :param dfg_scope: The `ScopeSubgraphView` to generate code from.
        :param state_id: The node ID of the state in the given SDFG.
        :param function_stream: A `CodeIOStream` object that will be
                                generated outside the calling code, for
                                use when generating global functions.
        :param outer_stream: A `CodeIOStream` object that points
                             to the code before the scope generation (e.g.,
                             before for-loops or kernel invocations).
        :param inner_stream: A `CodeIOStream` object that points
                             to the beginning of the scope code (e.g.,
                             inside for-loops or beginning of kernel).
        """
        pass

    def generate_scope_postamble(self, sdfg, dfg_scope, state_id, function_stream, outer_stream, inner_stream):
        """
        Generates code for the end of an SDFG scope, outputting it to
        the given code streams.

        :param sdfg: The SDFG to generate code from.
        :param dfg_scope: The `ScopeSubgraphView` to generate code from.
        :param state_id: The node ID of the state in the given SDFG.
        :param function_stream: A `CodeIOStream` object that will be
                                generated outside the calling code, for
                                use when generating global functions.
        :param outer_stream: A `CodeIOStream` object that points
                             to the code after the scope (e.g., after
                             for-loop closing braces or kernel invocations).
        :param inner_stream: A `CodeIOStream` object that points
                             to the end of the inner scope code (e.g.,
                             before for-loop closing braces or end of
                             kernel).
        """
        pass

    def generate_tasklet_preamble(
        self, sdfg, cfg, dfg_scope, state_id, node, function_stream, before_memlets_stream, after_memlets_stream
    ):
        """
        Generates code for the beginning of a tasklet. This method is
        intended to be overloaded by subclasses.

        :param sdfg: The SDFG to generate code from.
        :param dfg_scope: The `ScopeSubgraphView` to generate code from.
        :param state_id: The node ID of the state in the given SDFG.
        :param node: The tasklet node in the state.
        :param function_stream: A `CodeIOStream` object that will be
                                generated outside the calling code, for
                                use when generating global functions.
        :param before_memlets_stream: A `CodeIOStream` object that will emit
                                      code before input memlets are generated.
        :param after_memlets_stream: A `CodeIOStream` object that will emit code
                                     after input memlets are generated.
        """
        pass

    def generate_tasklet_postamble(
        self, sdfg, cfg, dfg_scope, state_id, node, function_stream, before_memlets_stream, after_memlets_stream
    ):
        """
        Generates code for the end of a tasklet. This method is intended to be
        overloaded by subclasses.

        :param sdfg: The SDFG to generate code from.
        :param dfg_scope: The `ScopeSubgraphView` to generate code from.
        :param state_id: The node ID of the state in the given SDFG.
        :param node: The tasklet node in the state.
        :param function_stream: A `CodeIOStream` object that will be
                                generated outside the calling code, for
                                use when generating global functions.
        :param before_memlets_stream: A `CodeIOStream` object that will emit
                                      code before output memlets are generated.
        :param after_memlets_stream: A `CodeIOStream` object that will emit code
                                     after output memlets are generated.
        """
        pass

    def make_ptr_vector_cast(self, *args, **kwargs):
        return cpp.make_ptr_vector_cast(*args, **kwargs)

    def ptr(
        self,
        name: str,
        desc: data.Data,
        sdfg: SDFG = None,
        subset: subsets.Subset | None = None,
        is_write: bool | None = None,
        ancestor: int = 0,
    ) -> str:
        """
        Returns a string that points to the data based on its name and descriptor.

        :param name: Data name.
        :param desc: Data descriptor.
        :param sdfg: SDFG in which the data resides.
        :param subset: Optional subset associated with the data.
        :param is_write: Whether the access is a write access.
        :param ancestor: Scope ancestor level.
        :return: C-compatible name that can be used to access the data.
        """
        return cpp.ptr(name, desc, sdfg, self._frame)

    def emit_interstate_variable_declaration(
        self, name: str, dtype: dtypes.typeclass, callsite_stream: CodeIOStream, sdfg: SDFG
    ):
        isvar = data.Scalar(dtype)
        callsite_stream.write(f"{isvar.as_arg(with_types=True, name=name)};\n", sdfg)
        self._frame.dispatcher.defined_vars.add(name, DefinedType.Scalar, dtype.ctype)


def is_gpu_stream_access(node: nodes.Node, state: SDFGState) -> bool:
    """An access node of a ``gpuStream_t`` array: it assigns streams to kernels and moves no data."""
    return isinstance(node, nodes.AccessNode) and node.desc(state).dtype == dtypes.gpuStream_t


def writes_no_data(sdfg: SDFG, edge: MultiConnectorEdge[mmlt.Memlet], dst_node: nodes.Node, state: SDFGState) -> bool:
    return isinstance(sdfg.arrays[edge.data.data], data.Stream) or is_gpu_stream_access(dst_node, state)


def moves_no_data_to(node: nodes.Node, dst_node: nodes.Node, state: SDFGState) -> bool:
    """An out memlet of ``node`` ending at ``dst_node`` that writes nothing: an access node feeding a node that
    is neither data nor code, or a GPU stream handle."""
    if is_gpu_stream_access(dst_node, state):
        return True
    return isinstance(node, nodes.AccessNode) and (
        not isinstance(dst_node, nodes.AccessNode) and not isinstance(dst_node, nodes.CodeNode)
    )


def stream_handle_definition(desc: data.Data, defined, allow_shadowing: bool):
    """A GPU stream handle is rebound per kernel launch, so its connector shadows by design."""
    if desc.dtype == dtypes.gpuStream_t:
        return DefinedType.GPUStream, True
    return defined, allow_shadowing


def released_without_free(nodedesc: data.Data, alloc_name: str, callsite_stream: CodeIOStream) -> bool:
    """Data whose deallocation frees nothing; a ``gpuStream_t`` alias of the context's streams is reset."""
    if isinstance(nodedesc, (data.Scalar, data.View, data.Stream, data.Reference)):
        return True
    if nodedesc.dtype == dtypes.gpuStream_t:
        callsite_stream.write(f"{alloc_name} = nullptr;")
        return True
    return False


def tasklet_instrumentation(node: nodes.Tasklet, state: SDFGState) -> dtypes.InstrumentationType:
    """The node's instrumentation, else its state's: library expansions (a copy's ``cudaMemcpyAsync``
    tasklet) carry no instrumentation of their own."""
    if node.instrument == dtypes.InstrumentationType.No_Instrumentation:
        return state.instrument
    return node.instrument


def hands_on_unchanged(
    dfg: StateSubgraphView, src_node: nodes.Node, dst_node: nodes.Node, edge: MultiConnectorEdge[mmlt.Memlet]
) -> bool:
    """Whether ``edge`` hands one container on through scope exits as itself, with a single subset: that moves
    nothing. A copy would take the exit's slice as the source and the whole container as the target."""
    return (
        isinstance(src_node, nodes.AccessNode)
        and isinstance(dst_node, nodes.AccessNode)
        and src_node.data == dst_node.data
        and all(
            e.data.data == src_node.data and (e.data.other_subset is None or e.data.other_subset == e.data.subset)
            for e in dfg.memlet_path(edge)
        )
    )
