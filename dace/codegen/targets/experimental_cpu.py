# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Experimental "readable" CPU code generator (``compiler.cpu.implementation = experimental_readable``).

Changes only how tasklets and array accesses are emitted: accesses go through a generated
``<array>_idx(...)`` index function (a CPF unit writes the flat offset itself unless asked for the helpers),
tasklets whose connectors ``InlineTaskletConnectors`` inlined access arrays directly, and transients that only store literals are ``constexpr`` SDFG constants
(``PromoteConstantTransients``). The GPU
generator emits device tasklets through the shared CPU instance, so this also applies inside kernels.
"""

import ast
import collections
import functools
import itertools
import re
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple, Optional

import numpy
import sympy
from ordered_set import OrderedSet

from dace import cpf_lowering, dtypes, subsets, symbolic
from dace import data as dt
from dace import memlet as mmlt
from dace.codegen import cppunparse
from dace.codegen.common import (
    codeblock_to_cpp,
    sym2cpp,
    unparse_interstate_edge,
    update_persistent_desc,
)
from dace.codegen.dispatcher import DefinedType, TargetDispatcher
from dace.codegen.prettycode import CodeIOStream
from dace.codegen.target import TargetCodeGenerator
from dace.codegen.targets import cpp, cpu
from dace.codegen.targets.cpu import CPUCodeGen, register_array_on_stack
from dace.codegen.targets.experimental_cuda_helpers.block_reductions import (
    REDUCTION_TO_OMP_OP,
    block_private_select,
    gpu_block_reduction_write_slot,
    standalone_gpu_atomic,
    standalone_wcr_expression,
)
from dace.config import Config
from dace.cpf_lowering import LoopClass, Reason
from dace.frontend import operations
from dace.frontend.python import astutils
from dace.frontend.python.astutils import rname
from dace.libraries.standard.environments.mimalloc import MiMalloc
from dace.libraries.standard.nodes.sync import omp_nowait, validate_explicit_barriers
from dace.optionals import required
from dace.properties import CodeBlock
from dace.sdfg import SDFG, is_array_stream_view, nodes, scope_contains_scope, type_inference
from dace.sdfg import scope as sdfg_scope
from dace.sdfg import utils as sdutils
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.scope import is_devicelevel_gpu, is_in_scope
from dace.sdfg.state import ControlFlowRegion, LoopRegion, SDFGState, StateSubgraphView
from dace.sdfg.utils import dynamic_map_inputs
from dace.sdfg.validation import validate_memlet_data
from dace.symbolic import as_basic, as_expr
from dace.transformation.passes.analysis.loop_analysis import counter_used_outside_loop, symbol_use_sites
from dace.transformation.passes.canonicalize.annotate_loop_kinds import MAP_DIMENSIONS, PARALLEL
from dace.transformation.passes.cpu_specialization import range_privatize_scatter_reductions as rpsr
from dace.transformation.passes.cpu_specialization.decide_cpu_parallel_axes import NESTED_REASON
from dace.utils import find_new_name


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


def same_constant(first: tuple[dt.Data, object], second: tuple[dt.Data, object]) -> bool:
    """Whether two constants print the same ``constexpr``: kind, element type, shape and value. Other descriptor
    properties, such as ``transient`` or the storage, do not reach it."""
    (one, one_value), (other, other_value) = first, second
    if type(one) is not type(other) or one.dtype != other.dtype or tuple(one.shape) != tuple(other.shape):
        return False
    return bool(numpy.array_equal(numpy.asarray(one_value), numpy.asarray(other_value)))


def restrict_qualifier(desc: dt.Data, ctype: str) -> str:
    """``__restrict__ `` for a pointer no other name in the same scope reaches, otherwise ``''``.

    ``may_alias`` marks a descriptor deliberately reachable through a second pointer, so qualifying it promises the
    compiler something the SDFG denies. An opaque handle is not a pointer type to qualify: ``MPI_Comm`` is a struct
    pointer under OpenMPI but an int under MPICH, where the qualifier does not compile. A ctype that already carries
    the qualifier must not get a second one.
    """
    if "__restrict__" in ctype or isinstance(desc.dtype, dtypes.opaque):
        return ""
    if isinstance(desc, dt.Array) and desc.may_alias:
        return ""
    return "__restrict__ "


def aligned_new_value(desc: dt.Data) -> int:
    """Alignment an aligned ``operator new[]`` must request for ``desc``. 0 means "unspecified",
    which still gets the 64-byte default the old ``DACE_ALIGN(64)`` attribute asked for."""
    return 64 if desc.alignment == 0 else desc.alignment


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


#: Element types an OpenMP ``reduction`` clause combines without a declared reduction.
SIMD_REDUCTION_TYPES = dtypes.INT_TYPES | {dtypes.bool_, dtypes.float32, dtypes.float64}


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


#: Complex element types an OpenMP array/scalar reduction can target -- only via a
#: ``#pragma omp declare reduction`` (OpenMP has no built-in reduction for complex).
COMPLEX_TYPES = (dtypes.complex64, dtypes.complex128)


def array_reductions_enabled(sdfg: SDFG) -> bool:
    """Whether ``sdfg`` may emit OpenMP array-section and complex ``declare reduction`` clauses: its own
    ``openmp_array_reductions`` or its root's. ``canonicalize`` sets the flag on every SDFG it returns, but a
    nested SDFG made afterwards -- a loop ``finalize_for_target`` outlines, a library node it or codegen
    expands -- starts with the default, and reading only its own flag would send its accumulators to
    atomics."""
    return sdfg.openmp_array_reductions or sdfg.root_sdfg.openmp_array_reductions


def contiguous_element_count(desc):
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
    if type(desc) not in (dt.Array, dt.ArrayView):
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


def written_span(desc: dt.Array, subset: subsets.Subset | None, count):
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
    :meth:`ExperimentalCPUCodeGen.collect_omp_reductions`, none of which depends on the name the accumulator is emitted as.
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
        # lvalue: an array is named by a local pointer bound around the map (:meth:`bind_reduction_aliases`) in
        # the clause and the body. A persistent scalar, and an External accumulator (the caller's), stay atomic.
        if desc.lifetime == dtypes.AllocationLifetime.External or (
            desc.lifetime == dtypes.AllocationLifetime.Persistent and not isinstance(desc, dt.Array)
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
        op_str = REDUCTION_TO_OMP_OP.get(redtype)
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
        viewed = sdutils.get_last_view_node(state, oedge.dst) if isinstance(desc, dt.View) else None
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
    desc: dt.Data,
) -> tuple[symbolic.SymbolicType, symbolic.SymbolicType] | None:
    """``(element count, written span)`` of the OpenMP array section ``A[0:span]`` (``A[0:count]`` when the array
    is reduced through two spans) that reduces the write ``iedge`` of :func:`omp_reduction_writes` into ``desc``;
    ``None`` when the accumulator takes atomics instead."""
    count = contiguous_element_count(desc)
    if count is None:
        return None
    length = written_span(desc, oedge.data.get_dst_subset(oedge, state), count)
    # A section sized by the iteration space costs every thread a copy of it (scatter_accum_dup's
    # ``bins[ip[i]] += src[i]``: 96 copies of ``LEN_1D`` doubles past any memory cap); atomics instead.
    if symbolic.symlist(length).keys() & map_entry.map.range.free_symbols:
        return None
    # A CPF unit's scatter (rows known only at run time) takes per-element atomics, not a whole-array
    # copy per thread; a complex element, which no one host atomic updates, keeps the clause
    if cpf_lowering.standalone() and iedge.data.dynamic and desc.dtype not in COMPLEX_TYPES:
        return None
    return count, length


def one_section_per_array(clauses: list[tuple], whole_targets: dict[str, str]) -> list[tuple]:
    """``clauses`` with one section per array: OpenMP refuses an array in two reduction clauses, so an
    array reduced through two different spans falls back to its whole buffer."""
    targets: dict[str, OrderedSet] = {}
    for unused_op, target, name, unused_declare in clauses:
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


def complex_declare_reduction(op_str: str, ctype: str) -> tuple[str, str] | None:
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


def is_gpu_stream_access(node: nodes.Node, state: SDFGState) -> bool:
    """An access node of a ``gpuStream_t`` array: it assigns streams to kernels and moves no data."""
    return isinstance(node, nodes.AccessNode) and node.desc(state).dtype == dtypes.gpuStream_t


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


#: The pragma of a loop whose iterations run as vector lanes of one thread.
SIMD_PRAGMA = re.compile(r"^\s*#pragma omp simd\b", re.MULTILINE)
#: An array section of a thread pragma's ``reduction`` clause: ``reduction(+:h[0:M])`` -> ``h``, ``0``, ``M``.
REDUCED_SECTION = re.compile(r"#pragma omp parallel\b.*?\breduction\([^:]+:\s*(\w+)\[([^:\]]+):([^\]]+)\]")


#: The class-line note of a standalone range-privatized map (``ExperimentalCPUCodeGen.open_standalone_range_private``).
RANGE_PRIVATE_NOTE = (
    "; each thread holds a private copy of only the rows its chunk writes (range-private, see the lowering above), "
    "or updates the shared rows atomically where those rows are too spread, combined after the loop"
)
#: What a multi-dimensional range-privatized map's loop says in place of :data:`MAP_DIMENSIONS`.
COLLAPSED_DIMENSIONS = "the {count} parallel loops over {params} run as one loop over {counter}, which steps {params}"


def with_private_copies(text: str, header: CodeIOStream) -> str:
    """``text`` with, on its class line, what the thread pragma's array-section reduction costs: OpenMP gives every
    thread a private copy of the section and combines them after the loop, which an agent weighs against atomics."""
    sections = REDUCED_SECTION.findall(header.getvalue())
    if not sections or not text.startswith(LoopClass.PARALLEL.prefix):
        return text
    first, newline, notes = text.partition("\n")
    for name, start, length in sections:
        first += (
            f"; each thread holds a private copy of the {length} elements {name}[{start}:{length}], combined into "
            f"{name} after the loop; alt: omp atomic updates of {name}, where a copy per thread does not fit in memory"
        )
    return f"{first}{newline}{notes}"


# ``<array>_idx`` / symbolic ``<array>_size`` qualifier: host+device callable, inlined, constexpr.
INDEX_FUNCTION_QUALIFIER = "static DACE_HDFI constexpr"
# Constant ``<array>_size`` qualifier: ``consteval`` folds the extent at compile time (C++20).
SIZE_CONSTEVAL_QUALIFIER = "static DACE_HDFI consteval"
# Standalone output has no ``types.h`` defining ``DACE_HDFI``, so its host expansion is written out; nvcc warns
# about an unreferenced internal function, and a unit need not use every helper.
STANDALONE_INDEX_FUNCTION_QUALIFIER = "[[maybe_unused]] static constexpr inline"
STANDALONE_SIZE_CONSTEVAL_QUALIFIER = "[[maybe_unused]] static consteval inline"
# The same in a standalone device unit, where kernels call the helpers: nvcc admits a host ``constexpr`` function in
# device code only under ``--expt-relaxed-constexpr``, which a judge's build need not pass.
STANDALONE_DEVICE_INDEX_FUNCTION_QUALIFIER = "[[maybe_unused]] static __host__ __device__ constexpr inline"
STANDALONE_DEVICE_SIZE_CONSTEVAL_QUALIFIER = "[[maybe_unused]] static __host__ __device__ consteval inline"
# C has no constexpr functions; gcc and clang emit the same code for this and a macro at -O1 and up.
STANDALONE_C_INDEX_FUNCTION_QUALIFIER = "static inline"
# The 64-bit integer spellings a declared variable may carry.
WIDE_INTEGER_CTYPES = frozenset({"int64_t", "uint64_t", "long long", "unsigned long long", "size_t", "long"})
# Identifier tokens of code without an AST here; over-matching only costs a refusal.
IDENTIFIER_TOKENS = re.compile(r"[A-Za-z_]\w*")
# Declarator punctuation _declared_identifiers looks through (``double *p``, ``T &r``, ``vector<T> v``).
DECLARATOR_TOKENS = frozenset({"*", "&", ">"})
# C++ lexemes: string and character literals and comments as one opaque token each, words, punctuation
CPP_TOKENS = re.compile(r'"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'|//[^\n]*|/\*.*?\*/|\w+|[^\w\s]', re.DOTALL)
# A preprocessor line: a C++ body with one keeps its connector copies
NOT_INLINABLE = re.compile(r"(?m)^[ \t]*#")
# Storages of a scalar held by value in a plain brace.
VALUE_SCALAR_STORAGES = (dtypes.StorageType.Register, dtypes.StorageType.Default, dtypes.StorageType.CPU_Heap)


#: A one-trip map in a thread team, which renders as thread 0's block.
THREAD_ZERO = (
    LoopClass.SEQUENTIAL.prefix
    + Reason.NOT_A_LOOP.value
    + ": the map's one iteration runs on thread 0 of the team, and the other threads wait at "
    "the barrier after it"
)
THREAD_ZERO_NOWAIT = (
    LoopClass.SEQUENTIAL.prefix
    + Reason.NOT_A_LOOP.value
    + ": the map's one iteration runs on thread 0 of the team; the other threads do not wait "
    "for it (nowait)"
)


def enclosing_parallel_map(
    sdfg: SDFG, state: SDFGState | None, node: nodes.Node | None
) -> tuple[nodes.MapEntry, str] | None:
    """The nearest map around ``node`` that runs in parallel (a thread team's loop, a GPU kernel or thread-level map),
    looking through the nested SDFGs that hold it (from ``sdfg``'s own holder when ``state`` is ``None``), and the name
    its counter has where ``node`` is: the symbol each nested SDFG on the way maps it to, "" when one maps it to none
    (the helper function of that SDFG has no such name); ``None`` if there is none."""
    parallel = (dtypes.ScheduleType.CPU_Multicore, dtypes.ScheduleType.CPU_Persistent, *dtypes.GPU_SCHEDULES)
    scope = state.entry_node(node) if state is not None else None
    holders: list[nodes.NestedSDFG] = []
    while True:
        while scope is None:
            holder = sdfg.parent_nsdfg_node
            if holder is None:
                return None
            holders.append(holder)
            state, sdfg = sdfg.parent, sdfg.parent_sdfg
            scope = state.entry_node(holder)
        if isinstance(scope, nodes.MapEntry) and scope.map.schedule in parallel:
            name = scope.map.params[0]
            for holder in reversed(holders):
                name = next((inner for inner, outer in holder.symbol_mapping.items() if str(outer) == name), "")
            return scope, name
        scope = state.entry_node(scope)


def nested_reason(outer: nodes.MapEntry, name: str) -> str:
    """Why a loop inside the parallel map ``outer``, whose counter is called ``name`` there
    (:func:`enclosing_parallel_map`), runs in order: a thread team runs its body on every thread, and a map
    counter the loop's function does not have is named as the calling function's."""
    if outer.map.schedule == dtypes.ScheduleType.CPU_Persistent:
        return "inside a thread team: each thread of the team runs these iterations in order"
    where = name or f"{outer.map.params[0]} of the calling function"
    if outer.map.schedule in dtypes.GPU_SCHEDULES:
        return f"inside GPU kernel loop {where}: each thread runs these iterations in order"
    return f"{NESTED_REASON} {where}"


def map_hint(node: nodes.MapEntry) -> str:
    """The comment a map renders with. A map born in codegen (copy lowering) has no label, and a Map is
    data-parallel by definition; a multi-dimensional one renders as one nested ``for`` per dimension under a single
    comment, which names them all."""
    text = node.specialization_hint or PARALLEL
    if len(node.map.params) > 1:
        text += "\n" + MAP_DIMENSIONS.format(count=len(node.map.params), params=", ".join(node.map.params))
    return text


@dataclass(slots=True)
class InstrumentReferences:
    """Instrumentation code of ``sdfg`` that may name a loop counter outside its loop: condition texts and
    the symbols symbol-instrumented states dump."""

    sdfg: SDFG
    condition_texts: list[str]
    dumped_symbols: OrderedSet[str]


@dataclass(slots=True)
class DeclarationRun:
    """Counter-gate indices for one run of interstate declarations, which ``framecode`` emits back to back
    into one SDFG's callsite stream before any state is generated."""

    sdfg: SDFG
    stream: CodeIOStream
    counters: LoopCounterIndex
    instruments: InstrumentReferences | None = None


def experimental_loop_local_counter_ctype(name: str, dtype: dtypes.typeclass, run: DeclarationRun) -> str | None:
    """C++ type to declare a LoopRegion counter inside its ``for``-init clause, or None to keep it hoisted. Gates
    match :func:`loop_local_counter_loop`, plus instrumentation references.
    """
    loop = loop_local_counter_loop(name, run.counters)
    if loop is None:
        return None
    loop_sdfg = loop.sdfg
    if run.instruments is None or run.instruments.sdfg is not loop_sdfg:
        run.instruments = instrument_references(loop_sdfg)
    if loop_variable_in_instrument_conditions(name, run.instruments):
        return None
    return dtype.ctype


def instrument_references(sdfg: SDFG) -> InstrumentReferences:
    """Instrumentation emitted around state boundaries, where a ``for``-init counter is not in scope."""
    condition_texts: list[str] = []
    for node, _ in sdfg.all_nodes_recursive():
        if isinstance(node, nodes.AccessNode):
            cond = node.instrument_condition
            if isinstance(cond, CodeBlock) and cond.as_string:
                condition_texts.append(cond.as_string)
    dumped_symbols: OrderedSet[str] = OrderedSet()
    for state in sdfg.states():
        if state.symbol_instrument != dtypes.DataInstrumentationType.No_Instrumentation:
            dumped_symbols.update(state.defined_symbols())
        sym_cond = state.symbol_instrument_condition
        if isinstance(sym_cond, CodeBlock) and sym_cond.as_string:
            condition_texts.append(sym_cond.as_string)
    return InstrumentReferences(sdfg, condition_texts, dumped_symbols)


def loop_variable_in_instrument_conditions(name: str, refs: InstrumentReferences) -> bool:
    """Whether instrumentation code emitted outside its loop may reference ``name``."""
    if name in refs.dumped_symbols:
        return True
    name_re = re.compile(r"\b" + re.escape(name) + r"\b")
    return any(name_re.search(text) for text in refs.condition_texts)


def code_blocks_of(value) -> tuple[CodeBlock, ...]:
    """The ``CodeBlock`` values of one property value: bare, or inside a list / dict. Walking properties
    finds code of node classes this file does not know, so the deferral gate refuses on them."""
    if isinstance(value, CodeBlock):
        return (value,)
    if isinstance(value, dict):
        return tuple(v for v in value.values() if isinstance(v, CodeBlock))
    if isinstance(value, (list, tuple, set, frozenset)):
        return tuple(v for v in value if isinstance(v, CodeBlock))
    return ()


def identifiers_in(blocks) -> set[str]:
    """Identifier tokens of a sequence of ``CodeBlock``s."""
    names: set[str] = set()
    for block in blocks:
        text = block.as_string
        if text:
            names |= set(IDENTIFIER_TOKENS.findall(text))
    return names


def index_function_qualifier() -> str:
    """Qualifier of the ``<array>_idx`` / ``<array>_size`` helpers: the standalone CPF spelling or the in-tree one."""
    if cpf_lowering.device():
        return STANDALONE_DEVICE_INDEX_FUNCTION_QUALIFIER
    if cpf_lowering.standalone():
        return STANDALONE_INDEX_FUNCTION_QUALIFIER
    return INDEX_FUNCTION_QUALIFIER


def size_qualifier(is_constant: bool) -> str:
    """``consteval`` for a constant ``<array>_size`` extent under C++20+, else ``constexpr``."""
    if not (is_constant and int(str(Config.get("compiler", "cpp_standard")).strip()) >= 20):
        return index_function_qualifier()
    if cpf_lowering.device():
        return STANDALONE_DEVICE_SIZE_CONSTEVAL_QUALIFIER
    return STANDALONE_SIZE_CONSTEVAL_QUALIFIER if cpf_lowering.standalone() else SIZE_CONSTEVAL_QUALIFIER


def c_heap_alloc_stmt(alloc_name: str, ctype: str, count: str, nodedesc: dt.Data | None) -> str:
    """The C allocation of a heap transient, paired with ``free``. ``aligned_alloc`` needs a multiple of
    the alignment, so the byte count is rounded up.

    :param alloc_name: the assignment target: a pointer name or a full declarator.
    :param ctype: the element type.
    :param count: the printed element count.
    :param nodedesc: the descriptor, read for its alignment.
    :returns: the allocation statement.
    """
    # Explicit ``size_t`` cast: an implicit signed-to-size_t conversion is a -Wsign-conversion diagnostic.
    if nodedesc is None or not cpu._use_aligned_operator_new(nodedesc):
        return "%s = malloc(sizeof(%s) * (size_t)(%s));\n" % (alloc_name, ctype, count)
    alignment = aligned_new_value(nodedesc)
    bytes_needed = "((sizeof(%s) * (size_t)(%s) + %d) / %d) * %d" % (ctype, count, alignment - 1, alignment, alignment)
    return "%s = aligned_alloc(%d, %s);\n" % (alloc_name, alignment, bytes_needed)


def format_index_helper(qualifier: str, ctype: str, fnname: str, parameters: list[str], body: str) -> str:
    """The ``<array>_idx`` / ``<array>_size`` helper as a function, scoped and typed unlike a macro. C
    gets ``static inline`` since it has no spelling for the C++ qualifier.

    :param qualifier: the C++ qualifier, ignored in C.
    :param ctype: the integer type the helper computes in.
    :param fnname: the helper's name.
    :param parameters: the parameter names, in order.
    :param body: the printed expression over ``parameters``.
    :returns: the definition to emit once per translation unit.
    """
    declared = ", ".join("%s %s" % (ctype, name) for name in parameters)
    if not cpf_lowering.standalone_c():
        return "%s %s %s(%s) { return %s; }" % (qualifier, ctype, fnname, declared, body)
    return "%s %s %s(%s) { return %s; }" % (
        STANDALONE_C_INDEX_FUNCTION_QUALIFIER,
        ctype,
        fnname,
        declared or "void",
        body,
    )


class IndexAccess(NamedTuple):
    """A registered ``<array>_idx`` helper and how to call it: ``kept`` are the positions of the indices it takes,
    every index unless a CPF helper dropped the ones its body does not read. Without helpers (``fnname`` empty),
    ``strides`` holds ``(position, stride)`` of each kept index, ``offset`` the constant part of the flat offset and
    ``wide`` tells whether a name is declared with a 64-bit integer type, as the helper's ``int64_t`` parameters."""

    ptrname: str
    fnname: str
    ndim: int
    extra: list[str]
    kept: tuple[int, ...]
    strides: tuple[tuple[int, sympy.Basic], ...] = ()
    offset: sympy.Basic = sympy.Integer(0)
    wide: Callable[[str], bool] = lambda name: False
    #: The pointer stands for one value, read and written as ``*ptr`` (:func:`cpf_lowering.dereferenced_out_parameter`).
    deref: bool = False


def wide_index(index: sympy.Basic, wide: Callable[[str], bool]) -> bool:
    """Whether ``index`` computes in 64 bits already: it reads a 64-bit name and multiplies no two narrow ones, so
    every operation has a 64-bit operand."""
    narrow = {str(s) for s in index.free_symbols if not wide(str(s))}
    if len(narrow) == len(index.free_symbols):
        return False
    for term in sympy.Add.make_args(sympy.expand(index)):
        if sum(power for factor, power in term.as_powers_dict().items() if str(factor) in narrow) > 1:
            return False
    return True


def inline_offset(info: IndexAccess, indices: list[str | sympy.Basic]) -> str:
    """The flat offset the ``<array>_idx`` helper would return, written out: ``i * M + j``. The index leads each
    product so the product computes in its 64-bit type; a narrow index is cast to ``int64_t`` first."""
    terms: list[str] = []
    for position, stride in info.strides:
        index = symbolic.pystr_to_symbolic(indices[position])
        if index == 0:
            continue
        printed = sym2cpp(index)
        if stride == 1:
            terms.append(printed)
            continue
        if not wide_index(index, info.wide):
            printed = "(int64_t)" + (printed if index.is_Atom else f"({printed})")
        factors = sorted(sympy.Mul.make_args(stride), key=lambda f: (not f.is_Number, str(f)))
        terms.append(" * ".join([printed] + [sym2cpp(f) for f in factors if f != 1]))
    if info.offset != 0:
        terms.append(sym2cpp(info.offset))
    return " + ".join(terms) or "0"


def format_index_access(info: IndexAccess, indices: list[str | sympy.Basic]) -> str:
    """C++ ``ptr[fn(idx.., extra..)]`` access through a registered ``<array>_idx`` index function, passing the
    indices at ``kept``; without a helper, ``ptr[offset]`` (:func:`inline_offset`)."""
    if not info.fnname:
        offset = inline_offset(info, indices)
        return "*" + info.ptrname if info.deref and offset == "0" else "%s[%s]" % (info.ptrname, offset)
    passed = [indices[position] for position in info.kept]
    call_args = [sym2cpp(symbolic.pystr_to_symbolic(ix)) for ix in passed] + list(info.extra)
    return "%s[%s(%s)]" % (info.ptrname, info.fnname, ", ".join(call_args))


def index_parameter_names(ndim: int, extra_names: list[str]) -> list[str]:
    """The index parameters of an ``<array>_idx`` helper: ``i0, i1, ...`` in a CPF unit, which is read, unless an
    extent symbol already takes one of those names; ``__d0, __d1, ...`` otherwise."""
    readable = ["i%d" % position for position in range(ndim)]
    if cpf_lowering.standalone() and not set(readable) & set(extra_names):
        return readable
    return ["__d%d" % position for position in range(ndim)]


def flat_offset(indices: list, desc: dt.Data):
    """Flat element offset ``index . strides + offset . strides``, as the ``<array>_idx`` helper computes."""
    strides = [symbolic.pystr_to_symbolic(str(s)) for s in desc.strides]
    offset = [symbolic.pystr_to_symbolic(str(o)) for o in desc.offset]
    flat = sum(as_expr(symbolic.pystr_to_symbolic(indices[i])) * as_expr(strides[i]) for i in range(len(strides)))
    return flat + sum(as_expr(offset[i]) * as_expr(strides[i]) for i in range(len(strides)))


def parenthesized_ptr(expr: str) -> str:
    """A base-pointer expression safe to substitute textually for a connector: ``a + 1`` subscripted by
    the body would parse as ``a + (1[_i])``, so a non-identifier is parenthesized."""
    return expr if expr.isidentifier() else f"({expr})"


def index_expr_nodes(slicenode: ast.AST) -> list[ast.AST]:
    """The per-dimension index expressions of a subscript's slice."""
    if isinstance(slicenode, ast.Tuple):
        return list(slicenode.elts)
    return [slicenode]


# Not registered with the target registry: ``dace.codegen.codegen.generate_code`` selects it for
# ``compiler.cpu.implementation = experimental_readable``, and registering would instantiate it twice.
class ExperimentalCPUCodeGen(CPUCodeGen):
    """Human-readable CPU/GPU-kernel code generator (see module docstring)."""

    def __init__(self, frame, sdfg):
        super().__init__(frame, sdfg)
        # Helper name -> C++ definition, for ``<array>_idx`` and ``<array>_size`` helpers.
        self._index_functions: dict[str, str] = {}
        self._size_functions: dict[str, str] = {}
        #: File-scope pointer of a persistent buffer -> its descriptor (_register_persistent_holder)
        self._persistent_holders: dict[str, dt.Data] = {}
        # Output-file key -> helper names already flushed into that file (see _flush_generated_functions).
        self._emitted_functions: dict[int | str, set[str]] = {}
        # Stream -> the output-file key of its first flush (see _flush_generated_functions).
        # Keyed by the stream itself: an ``id`` of a stream already written out is reused by a later unit's stream
        self._stream_file_keys: dict[CodeIOStream, int | str] = {}
        # (base name, signature) -> helper name, so same-named arrays of different shape get distinct helpers.
        self._index_sig_to_name: dict[tuple, str] = {}
        # Index helper name -> the positions of the indices it takes (IndexAccess.kept).
        self._index_kept: dict[str, tuple[int, ...]] = {}
        self._size_sig_to_name: dict[tuple, str] = {}
        # Container, symbol and constant names of the whole program, built on the first helper registration.
        self._program_sdfg = sdfg
        self._program_names: set[str] | None = None
        # id(tasklet) -> identifiers in its body / identifiers its C++ body declares.
        self._body_identifiers: dict[int, set[str]] = {}
        self._body_declarations: dict[int, set[str]] = {}
        # id(C++ tasklet) -> {connector: inlined access}; listed connectors skip their copy-in/out.
        self._cpp_inline: dict[int, dict[str, str]] = {}
        # A mutable scope-lifetime value scalar whose ``T x;`` declaration was deferred by
        # allocate_array is held here until the first tasklet that uses it is emitted
        # (see late_declarable_scalar / emit_pending_late_decls). ptrname -> declaration info.
        self._late_pending: dict[tuple[int, str], dict] = {}
        # Deferral-gate caches keyed by id() of frozen codegen-time objects; None means "not analysable".
        self._eager_alloc_scopes: dict[tuple[int, str], list] | None = None
        self._name_owners: dict[int, dict[str, set[int]] | None] = {}
        self._node_references: dict[int, set[str] | None] = {}
        self._nested_free_names: dict[int, set[str] | None] = {}
        # Origin GUIDs of library-node descriptions already written into this unit (see emit_provenance).
        self._emitted_provenance: set[str] = set()
        self.declaration_run: DeclarationRun | None = None
        #: Per-SDFG "may be written" sets, for :meth:`standalone_readonly`. Keyed by id because a
        #: descriptor set is asked for once per pointer connector and the walk behind it is not free.
        self._standalone_mutated: dict[int, set[str]] = {}
        #: Per-SDFG :meth:`reduction_section_symbols`, keyed by id like the free-symbol cache of the frame.
        self._section_symbols: dict[int, tuple[SDFG, frozenset[str]]] = {}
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
        #: ``emit_map_entry``, read by ``write_and_resolve_expr``, drained by ``_generate_MapExit``.
        self._seq_accumulator_stack = []
        # Map scope key -> whether its MapEntry opened a C scope, which its MapExit closes
        self.map_scope_braced: dict[tuple, bool] = {}
        #: Map parameter -> the bytes of the integer type its loop declares it with (map_loop_ctypes).
        self.loop_variable_bytes: dict[str, int] = {}
        # Accumulator data-names whose map-exit WCR is folded by an enclosing GPU thread-block
        # tree reduction. Maps ``data-name -> {'partial', 'credtype', 'ctype'}``: while a name is
        # present, ``write_and_resolve_expr`` redirects the per-thread atomic into a register
        # accumulate on the named partial (``partial = op(partial, value)``) instead, which the
        # CUDA codegen then folds across the block with ``gpucub::BlockReduce`` (one atomic/block).
        # The CUDA codegen adds/removes the entries around the thread-block body.
        self._gpu_block_reduction_covered = {}

    def _viewed_data_is_const(self, sdfg: SDFG, viewed_dnode: nodes.AccessNode) -> bool:
        # A standalone entry array nothing writes is const too.
        return super()._viewed_data_is_const(sdfg, viewed_dnode) or self.standalone_readonly(sdfg, viewed_dnode.data)

    def copy_memory(self, sdfg, cfg, dfg, state_id, src_node, dst_node, edge, function_stream, callsite_stream):
        if hands_on_unchanged(dfg, src_node, dst_node, edge):
            return
        super().copy_memory(sdfg, cfg, dfg, state_id, src_node, dst_node, edge, function_stream, callsite_stream)

    def emit_interstate_variable_declaration(self, name, dtype, callsite_stream, sdfg):
        """LoopRegion counters are declared in their ``for``-init clause; other interstate symbols stay
        hoisted."""
        run = self.declaration_run
        if run is None or run.sdfg is not sdfg or run.stream is not callsite_stream:
            run = DeclarationRun(sdfg, callsite_stream, loop_counter_index(sdfg))
            self.declaration_run = run
        local_ctype = experimental_loop_local_counter_ctype(name, dtype, run)
        if local_ctype is not None:
            self._frame.loop_local_counters[(sdfg.cfg_id, name)] = local_ctype
            self._frame.dispatcher.defined_vars.add(name, DefinedType.Scalar, local_ctype)
            return
        super().emit_interstate_variable_declaration(name, dtype, callsite_stream, sdfg)

    def map_scope_needs_brace(self, sdfg, state_dfg, node: nodes.MapEntry) -> bool:
        """Whether the map's ``{ }`` scope bounds a declaration; without one the braces only nest."""
        if dynamic_map_inputs(state_dfg, node):
            return True
        if node.map.schedule == dtypes.ScheduleType.CPU_Persistent:
            return True
        if node.map.instrument != dtypes.InstrumentationType.No_Instrumentation:
            return True
        # A complex-type ``#pragma omp declare reduction`` and a persistent array's reduction alias
        # (``T* __rd_<cfg>_<array> = ...;``) are declared ahead of the loop: a sibling map reducing into the same
        # array declares the same name.
        if node.map.schedule == dtypes.ScheduleType.CPU_Multicore and any(
            declare is not None or reduction_alias(sdfg, dname) is not None
            for unused_op, unused_target, dname, declare in self.collect_omp_reductions(sdfg, state_dfg, node)
        ):
            return True
        # So is a sequential map's register accumulator (``T __acc_<depth>_<index>_<array> = ...;``).
        if node.map.schedule == dtypes.ScheduleType.Sequential:
            return any(held[5] != held[4] for held in self.collect_sequential_accumulators(sdfg, state_dfg, node))
        return False

    def emit_provenance(self, node, cfg, state_id, callsite_stream) -> None:
        """Write the ``// <original library node>`` line CPF recorded for an expansion, once per
        description per unit. A no-op outside standalone rendering. Under ``HintDetail.KINDS`` only a description that
        names a class (a scan) writes it, as :func:`cpf_lowering.kind_line`; under ``HintDetail.NONE`` nothing."""
        record = cpf_lowering.describe(node.guid)
        detail = cpf_lowering.hint_detail()
        if record is None or detail is cpf_lowering.HintDetail.NONE:
            return
        origin, description = record
        if origin in self._emitted_provenance:
            return
        lines = str(description).splitlines()
        if detail is cpf_lowering.HintDetail.KINDS:
            kind = cpf_lowering.kind_line(str(description))
            lines = [kind] if kind else []
        if not lines:
            return
        self._emitted_provenance.add(origin)
        for line in lines:
            if line.strip():
                callsite_stream.write("// %s" % line, cfg, state_id, node)

    def _generate_MapEntry(self, sdfg, cfg, dfg, state_id, node, function_stream, callsite_stream):
        self.emit_provenance(node, cfg, state_id, callsite_stream)
        text = map_hint(node)
        if self.thread_zero_block(sdfg, cfg.state(state_id), node):
            # Rendered as thread 0's block, not a loop: the comment says what runs, not what a loop would be.
            text = "\n".join(
                [
                    THREAD_ZERO_NOWAIT if omp_nowait(sdfg, cfg.state(state_id), node) else THREAD_ZERO,
                    *text.split("\n")[1:],
                ]
            )
        # The header first, so the comment can say whether it carries ``omp simd``
        header = CodeIOStream()
        self.emit_map_entry(sdfg, cfg, dfg, state_id, node, function_stream, header)
        simd = SIMD_PRAGMA.search(header.getvalue()) is not None
        text = with_private_copies(self.with_not_parallelized(sdfg, cfg.state(state_id), node, text, simd), header)
        # A standalone range-privatized map's loop is the body loop after its rebuild and pre-pass loops
        plan = self._range_private_maps.get(node.map)
        lead, body = "", header.getvalue()
        if plan is not None and plan["standalone"]:
            first, newline, notes = text.partition("\n")
            text = f"{first}{RANGE_PRIVATE_NOTE}{newline}{notes}"
            # The chunk loop runs the map's dimensions as one linear counter, not as nested loops
            nest = MAP_DIMENSIONS.format(count=len(node.map.params), params=", ".join(node.map.params))
            collapsed = COLLAPSED_DIMENSIONS.format(
                count=len(node.map.params), params=", ".join(node.map.params), counter=f"{plan['prefix']}_k"
            )
            text = text.replace(nest, collapsed)
            head = f"for (int64_t {plan['prefix']}_k = {plan['prefix']}_first;"
            lead, sep, rest = body.partition(head)
            body = sep + rest
        else:
            # Declarations ahead of the loop (a held one-element reduction's local) go above the comment, which
            # belongs on the loop's own pragma or head
            head_lines = body.split("\n")
            first_loop = next(
                (
                    n
                    for n, line in enumerate(head_lines)
                    if line.lstrip().startswith(("#pragma", "for ", "for(", "if ("))
                ),
                0,
            )
            lead, body = "\n".join(head_lines[:first_loop]), "\n".join(head_lines[first_loop:])
        if lead:
            callsite_stream.write(lead, cfg, state_id, node)
        hint = cpf_lowering.hint_comment(text)
        if hint:
            callsite_stream.write(hint.rstrip("\n"), cfg, state_id, node)
        callsite_stream.write(body, cfg, state_id, node)

    def with_not_parallelized(
        self, sdfg: SDFG, state: SDFGState, node: nodes.MapEntry, text: str, simd: bool = False
    ) -> str:
        """``text`` with, on its class line, why a ``parallel`` map that renders as a plain loop (schedule
        ``Sequential``: no thread pragma on CPU, no kernel on GPU) is not run in parallel. The loop stays ``parallel``
        because it is; a pass that made it sequential gave its own reason, and only the enclosing loop's name is
        added here. A loop that carries ``omp simd`` (``simd``) is vectorized, so its note says that instead of
        ``not parallelized``; a loop a GPU pass spread over a kernel's threads keeps its line as the pass wrote it."""
        first, newline, notes = text.partition("\n")
        if (
            not first.startswith(LoopClass.PARALLEL.prefix)
            or node.map.schedule != dtypes.ScheduleType.Sequential
            or cpf_lowering.SPREAD_OVER_THREADS in first
        ):
            return text
        note = cpf_lowering.VECTORIZED_ONLY if simd else cpf_lowering.NOT_PARALLELIZED
        found = enclosing_parallel_map(sdfg, state, node)
        if cpf_lowering.NOT_PARALLELIZED in first:
            if found is not None and first.endswith(NESTED_REASON):
                first = first.removesuffix(NESTED_REASON) + nested_reason(*found)
            return f"{first.replace(cpf_lowering.NOT_PARALLELIZED, note)}{newline}{notes}"
        if found is None:
            if state.entry_node(node) is None and any(
                isinstance(child, nodes.MapEntry) and child.map.schedule == dtypes.ScheduleType.CPU_Multicore
                for child in state.scope_children()[node]
            ):
                reason = "generated as sequential (small dimension): the loop inside it shares out the threads"
            else:
                reason = "generated as sequential: no thread pragma or kernel was chosen for it"
        else:
            reason = nested_reason(*found)
        return f"{first}{note}{reason}{newline}{notes}"

    def thread_zero_block(self, sdfg: SDFG, state: SDFGState, node: nodes.MapEntry) -> bool:
        """Whether :meth:`emit_map_entry` renders ``node`` as ``if (omp_get_thread_num() == 0)``."""
        if node.map.schedule != dtypes.ScheduleType.CPU_Multicore or len(node.map.range) != 1:
            return False
        in_team = sdfg_scope.is_in_scope(sdfg, state, node, [dtypes.ScheduleType.CPU_Persistent])
        return self.one_trip_in_team(node, in_team, self.collect_omp_reductions(sdfg, state, node))

    def make_keyword_remover(self, sdfg, memlets, defined_symbols):
        return ReadableKeywordRemover(sdfg, memlets, sdfg.constants, self, defined_symbols)

    def connector_needs_copy(self, node: nodes.CodeNode, conn: str) -> bool:
        # NestedSDFGs and other code nodes keep their connectors as function arguments.
        if not isinstance(node, nodes.Tasklet):
            return True
        if node.language == dtypes.Language.CPP:
            return conn not in self._cpp_inline.get(id(node), {})
        # Other non-Python bodies (MLIR, OpenCL, ...) are emitted verbatim.
        if node.language != dtypes.Language.Python:
            return True
        # InlineTaskletConnectors rewrote inlined connectors out of the body.
        return conn in self._used_identifiers(node)

    def _used_identifiers(self, node) -> set[str]:
        key = id(node)
        cached = self._body_identifiers.get(key)
        if cached is not None:
            return cached
        code = node.code.as_string if node.code else ""
        if node.language == dtypes.Language.Python:
            ids = {n.id for n in ast.walk(ast.parse(code)) if isinstance(n, ast.Name)}
        else:
            ids = set(IDENTIFIER_TOKENS.findall(code))
        self._body_identifiers[key] = ids
        return ids

    def _generate_Tasklet(self, sdfg, cfg, dfg, state_id, node, function_stream, callsite_stream, codegen=None):
        # Computes the C++ inlines that connector_needs_copy reads
        if isinstance(node, nodes.Tasklet) and node.language == dtypes.Language.CPP:
            state_dfg = cfg.nodes()[state_id]
            self._cpp_inline[id(node)] = self._compute_cpp_inline(sdfg, state_dfg, node)
        self.emit_tasklet(sdfg, cfg, dfg, state_id, node, function_stream, callsite_stream, codegen)
        self._flush_generated_functions(function_stream, cfg, state_id, node)

    def _generate_AITasklet(self, sdfg, cfg, dfg, state_id, node, function_stream, callsite_stream, codegen=None):
        # No connector inlining: the compile check shows the model its own code back.
        self.emit_tasklet(sdfg, cfg, dfg, state_id, node, function_stream, callsite_stream, codegen)
        self._flush_generated_functions(function_stream, cfg, state_id, node)

    def unparse_tasklet(
        self, sdfg, cfg, state_id, dfg, node, function_stream, inner_stream, locals, ldepth, toplevel_schedule
    ):
        # No tasklet banner or separators: outside CPF each tasklet line carries a trailing ``// <label>``.
        cpp.unparse_tasklet(
            sdfg,
            cfg,
            state_id,
            dfg,
            node,
            function_stream,
            inner_stream,
            locals,
            ldepth,
            toplevel_schedule,
            self,
            readable=True,
        )

    def emit_tasklet_body_block(self, callsite_stream, cfg, state_id, node, inner_body, postamble, has_locals) -> None:
        self.emit_provenance(node, cfg, state_id, callsite_stream)
        # The label is a DaCe name, not a verdict: a CPF rendering is read as code and carries none, unless a tool
        # that maps the unit's lines back to tasklets asks for it (``render(tasklet_labels=True)``)
        named = not cpf_lowering.standalone() or cpf_lowering.tasklet_labels()
        label = "  // %s" % node.label if named else ""
        # A connector-free single-statement tasklet collapses onto one brace-free line; anything with
        # locals keeps its own ``{ }`` so a declaration cannot leak into the map body.
        if not has_locals and self._single_statement_body(node):
            # Strip the baked-in ``////__DACE`` tag so ``// <label>`` lands before the stream's fresh one.
            line = re.sub(r"[ \t]*////__(DACE:|CODEGEN;).*", "", inner_body).strip()
            if line:
                # Only here is the line known to be brace-free, the one place a fused declaration is visible.
                line = self.explicit_store_conversion(cfg, state_id, node, line)
                line = self.fuse_pending_decl(node, line)
                self.emit_pending_late_decls(cfg, state_id, node, callsite_stream)
                callsite_stream.write("%s%s\n" % (line, label), cfg, state_id, node)
                return
        self.emit_pending_late_decls(cfg, state_id, node, callsite_stream)
        if cpf_lowering.standalone() and not label:
            from dace.codegen import cpf  # Avoid import loop: cpf drives this generator

            # The connector locals fold into their uses, typed by the tasklet's own connectors and data.
            block = "{\n%s\n%s\n}" % (re.sub(r"[ \t]*////__(DACE:|CODEGEN;).*", "", inner_body), postamble)
            callsite_stream.write(
                cpf.collapse_connector_blocks(block, self.block_types(cfg, state_id, node)), cfg, state_id, node
            )
            return
        callsite_stream.write("{%s" % label, cfg, state_id, node)
        callsite_stream.write(inner_body, cfg, state_id, node)
        callsite_stream.write(postamble)
        callsite_stream.write("}", cfg, state_id, node)

    def memlet_lvalue(self, sdfg, memlet, ptr: str) -> str:
        lvalue = pointee(ptr)
        desc = sdfg.arrays.get(memlet.data)
        # Only the element the memlet itself names: a caller-added offset keeps the pointer form.
        if not cpf_lowering.standalone() or desc is None or str(memlet.subset.num_elements()) != "1":
            return lvalue
        if ptr != cpp.cpp_ptr_expr(sdfg, memlet, DefinedType.Pointer, codegen=self):
            return lvalue
        info = self.array_index_access(sdfg, desc, memlet.data)
        if info is None or info.ndim != len(memlet.subset):
            return lvalue
        starts = [str(start) for start in memlet.subset.min_element()]
        return format_index_access(info, starts)

    def block_types(self, cfg, state_id: int, node) -> dict[str, str]:
        """The C type of each container a tasklet's edges name, and of each sequential accumulator in scope."""
        state = cfg.state(state_id)
        arrays = state.sdfg.arrays
        types = {
            edge.data.data: arrays[edge.data.data].dtype.ctype
            for edge in [*state.in_edges(node), *state.out_edges(node)]
            if edge.data.data in arrays
        }
        types.update((acc["var"], acc["ctype"]) for frame in self._seq_accumulator_stack for acc in frame.values())
        return types

    @staticmethod
    def tasklet_read_types(cfg, state_id: int, node) -> dict[str, dtypes.typeclass]:
        """Types of every name a tasklet body may read: its connectors and its data containers, since an
        inlined body names the data (``expr_times_a[0, 0]``)."""
        reads = {name: dtype for name, dtype in node.in_connectors.items() if isinstance(dtype, dtypes.typeclass)}
        state = cfg.state(state_id)
        arrays = state.sdfg.arrays
        for edge in state.in_edges(node):
            data = edge.data.data
            if data in arrays:
                reads.setdefault(data, arrays[data].dtype)
        return reads

    def explicit_store_conversion(self, cfg, state_id: int, node, line: str) -> str:
        """Cast a fused store's right-hand side when its type differs from the out connector's, which an
        implicit conversion would report as ``-Wfloat-conversion``. Standalone renders only.

        :param cfg: the control-flow graph being emitted.
        :param state_id: index of the state holding the tasklet.
        :param node: the tasklet, whose body is one assignment.
        :param line: the emitted statement.
        :returns: the statement, cast when the types differ.
        """
        if not cpf_lowering.standalone() or node.language != dtypes.Language.Python:
            return line
        if len(node.out_connectors) != 1:
            return line
        dst = next(iter(node.out_connectors.values()))
        if not isinstance(dst, dtypes.typeclass) or isinstance(dst, (dtypes.pointer, dtypes.vector)):
            return line
        value = self.assigned_expression(node)
        if value is None:
            return line
        try:
            src = type_inference.infer_expr_type(value, self.tasklet_read_types(cfg, state_id, node))
        except Exception:  # inference is best-effort: an unknown call is not a reason to fail codegen
            return line
        if src is None or src == dst or isinstance(src, (dtypes.pointer, dtypes.vector)):
            return line
        split = re.search(r"(?<![=!<>+\-*/%&|^])=(?!=)", line)
        if split is None:
            return line
        head, tail = line[: split.start()], line[split.end() :].strip()
        if not tail.endswith(";"):
            return line
        value = tail[:-1].strip()
        if cpf_lowering.standalone_c():
            return f"{head}= ({dst.ctype})({value});"
        return f"{head}= static_cast<{dst.ctype}>({value});"

    @staticmethod
    def assigned_expression(node):
        """The Python source of the single assignment's right-hand side, or ``None``."""
        try:
            body = ast.parse(node.code.as_string).body
        except (SyntaxError, TypeError, ValueError):
            return None
        if len(body) != 1 or not isinstance(body[0], (ast.Assign, ast.AnnAssign)):
            return None
        return astutils.unparse(body[0].value) if body[0].value is not None else None

    def _single_statement_body(self, node) -> bool:
        if not isinstance(node, nodes.Tasklet) or node.language != dtypes.Language.Python:
            return False
        stmts = node.code.code
        if isinstance(stmts, str):
            stmts = ast.parse(stmts).body
        return len(stmts) == 1 and isinstance(stmts[0], (ast.Assign, ast.AugAssign))

    def rewrite_cpp_tasklet_body(self, node, sdfg, state_dfg) -> str:
        """The C++ body of a native tasklet with every inlinable connector replaced by its access. Strings, character
        literals and comments stay unchanged."""
        body = node.code.as_string
        inline = self._cpp_inline.get(id(node)) or {}
        if not inline:
            return body
        # ``decltype(_in)`` names a value type, ``decltype(a[i])`` a reference: ``decltype(_in)(re, im)`` must stay a cast
        body = re.sub(
            r"\bdecltype\(\s*(%s)\s*\)" % "|".join(map(re.escape, inline)), r"std::decay_t<decltype(\1)>", body
        )
        return CPP_TOKENS.sub(lambda match: inline.get(match[0], match[0]), body)

    def _compute_cpp_inline(self, sdfg, state_dfg, node) -> dict[str, str]:
        """``{connector: access}`` for every connector of a native tasklet that can be inlined: a scalar as
        an ``<array>_idx(...)`` access, a pointer / whole subset as a base-pointer expression."""
        if NOT_INLINABLE.search(node.code.as_string):
            return {}
        in_map: dict[str, str] = {}
        out_map: dict[str, str] = {}
        in_edges: dict[str, object] = {}
        out_edges: dict[str, object] = {}
        for edge in state_dfg.in_edges(node):
            access = self._cpp_connector_access(sdfg, state_dfg, node, edge, is_output=False)
            if access is not None:
                in_map[edge.dst_conn] = access
                in_edges[edge.dst_conn] = edge
        for edge in state_dfg.out_edges(node):
            access = self._cpp_connector_access(sdfg, state_dfg, node, edge, is_output=True)
            if access is not None:
                out_map[edge.src_conn] = access
                out_edges[edge.src_conn] = edge

        # An inout connector is inlined only if both sides resolve to the same access.
        inout = set(node.in_connectors) & set(node.out_connectors)
        inline: dict[str, str] = {}
        for name in dict.fromkeys((*in_map, *out_map)):
            if name in inout:
                if name in in_map and name in out_map and in_map[name] == out_map[name]:
                    inline[name] = in_map[name]
            else:
                inline[name] = in_map.get(name, out_map.get(name))

        self._drop_captured_inlines(node, inline)

        # Skipping the copy dispatch also skips registering its target (e.g. the CUDA setup a host-side
        # cudaMemcpy needs), so register it here.
        for name in inline:
            if name in in_edges:
                self._register_inlined_copy_target(sdfg, state_dfg, node, in_edges[name], is_output=False)
            if name in out_edges:
                self._register_inlined_copy_target(sdfg, state_dfg, node, out_edges[name], is_output=True)
        return inline

    def _drop_captured_inlines(self, node, inline: dict[str, str]) -> None:
        # Drop every connector whose access text names an identifier the body declares (``tblis_tensor A``
        # against an array ``A``): spliced in, it would bind to the local. Reads do not shadow. Dropping a
        # connector puts its name back into the body, hence the fixpoint.
        if not inline:
            return
        declared = self._declared_identifiers(node)
        while True:
            occupied = declared - set(inline)
            captured = [c for c, access in inline.items() if not occupied.isdisjoint(IDENTIFIER_TOKENS.findall(access))]
            if not captured:
                return
            for conn in captured:
                del inline[conn]

    def _declared_identifiers(self, node) -> set[str]:
        # Names the C++ body declares: an identifier after another identifier (or keyword) or a declarator comma.
        # Over-approximates: ``a * b`` counts as a declaration of ``b``.
        key = id(node)
        cached = self._body_declarations.get(key)
        if cached is not None:
            return cached
        declared: set[str] = set()
        previous = None
        in_declarator_list = False
        for value in CPP_TOKENS.findall(node.code.as_string):
            if value in DECLARATOR_TOKENS or (len(value) > 1 and value.startswith(("/", '"', "'"))):
                continue
            if value.isidentifier():
                if previous is not None and (previous.isidentifier() or (in_declarator_list and previous == ",")):
                    declared.add(value)
                    in_declarator_list = True
                else:
                    in_declarator_list = False
            elif value != ",":
                in_declarator_list = False
            previous = value
        self._body_declarations[key] = declared
        return declared

    def _register_inlined_copy_target(self, sdfg, state_dfg, node, edge, is_output: bool) -> None:
        if is_output:
            src_node, dst_node = node, state_dfg.memlet_path(edge)[-1].dst
        else:
            src_node, dst_node = state_dfg.memlet_path(edge)[0].src, node
        target = self._dispatcher.get_copy_dispatcher(src_node, dst_node, edge, sdfg, state_dfg)
        if target is not None:
            self._dispatcher.used_targets.add(target)

    def _cpp_connector_access(self, sdfg, state_dfg, node, edge, is_output: bool) -> str | None:
        # C++ access for one native-tasklet connector, or None to keep the classic copy.
        conn = edge.src_conn if is_output else edge.dst_conn
        memlet = edge.data
        if not conn:
            return None
        if memlet.data is None or memlet.data not in sdfg.arrays:
            return None
        # Only data in memory, never a tasklet-to-tasklet connector.
        path = state_dfg.memlet_path(edge)
        far = path[-1].dst if is_output else path[0].src
        if not isinstance(far, nodes.AccessNode):
            return None
        desc = sdfg.arrays[memlet.data]
        # Plain arrays (views included) and scalars with flat addressing only.
        if isinstance(desc, (dt.Stream, dt.Reference, dt.ContainerArray, dt.Structure)):
            return None
        if not isinstance(desc, (dt.Array, dt.Scalar)):
            return None
        if memlet.wcr is not None:
            return None
        subset = memlet.subset
        if subset is None:
            return None
        conntype = node.out_connectors[conn] if is_output else node.in_connectors[conn]

        # Pointer / whole-subset connector (a library-call argument): the base pointer at the subset start.
        if isinstance(conntype, dtypes.pointer) or subset.num_elements() != 1:
            ptrname = self.ptr(memlet.data, desc, sdfg)
            try:
                defined_type, _ = self._dispatcher.defined_vars.get(ptrname)
            except KeyError:
                defined_type = None
            if defined_type is not None:
                return parenthesized_ptr(cpp.cpp_ptr_expr(sdfg, memlet, defined_type, codegen=self))
            offset = cpp.cpp_offset_expr(desc, subset)
            return ptrname if offset == "0" else parenthesized_ptr("%s + %s" % (ptrname, offset))

        # Single element: an ``<array>_idx`` access, as in ReadableKeywordRemover._bare_access.
        indices = [str(rb) for (rb, _re, _rs) in subset.ranges]
        info = self.array_index_access(sdfg, desc, memlet.data)
        if info is None:
            return self.ptr(memlet.data, desc, sdfg)
        if len(indices) != info.ndim:
            return None
        return format_index_access(info, indices)

    def allocate_array(
        self,
        sdfg,
        cfg,
        dfg,
        state_id,
        node,
        nodedesc,
        function_stream,
        declaration_stream,
        allocation_stream,
        allocate_nested_data: bool = True,
    ):
        if self.defer_scalar_declaration(sdfg, dfg, node, nodedesc):
            return
        self.emit_array_allocation(
            sdfg,
            cfg,
            dfg,
            state_id,
            node,
            nodedesc,
            function_stream,
            declaration_stream,
            allocation_stream,
            allocate_nested_data,
        )
        # heap_alloc_stmt may have registered an ``<array>_size`` helper.
        self._flush_generated_functions(function_stream, cfg, state_id, node)

    def fused_heap_declarator(
        self, sdfg, name: str, nodedesc: dt.Data, arrsize, declared: bool, declaration_stream, allocation_stream
    ) -> str | None:
        """Declarator fusing ``T *p;`` and ``p = new T[...];`` into ``T* __restrict__ p = new T[...];``, or
        None to keep the split pair. Sound only when both land in one scope: the pointer was not already
        declared in an enclosing scope (``declared``), and the declaration and allocation share a stream
        (Persistent and External lifetimes allocate into ``__dace_init``, where a local would shadow the
        state-struct member).
        """
        if declared or declaration_stream is not allocation_stream:
            return None
        return self.array_pointer_declarator(name, nodedesc)

    def array_pointer_declarator(self, name: str, nodedesc: dt.Data) -> str:
        """``T* __restrict__ name`` for a heap array pointer; no ``__restrict__`` for a ``may_alias``
        descriptor."""
        emit_restrict = not nodedesc.may_alias
        restrict = "__restrict__ " if emit_restrict else ""
        return "%s* %s%s" % (nodedesc.dtype.ctype, restrict, name)

    def heap_alloc_stmt(
        self,
        alloc_name: str,
        ctype: str,
        arrsize: str,
        alignment: int = 0,
        sdfg: Optional["SDFG"] = None,
        nodedesc: dt.Data | None = None,
        data_name: str | None = None,
    ) -> str:
        # A rendering that places its heap transients in the caller's workspace points into it instead.
        slot = cpf_lowering.workspace_slot(alloc_name, data_name, nodedesc, ctype)
        if slot is not None:
            return slot
        # The aligned ``operator new[]``, with the count through an ``<array>_size`` helper when one
        # is worthwhile (_register_size_function).
        count = arrsize
        if sdfg is not None and nodedesc is not None and data_name is not None and cpf_lowering.index_helpers():
            registered = self._register_size_function(data_name, nodedesc)
            if registered is not None:
                fnname, call_args = registered
                count = "%s(%s)" % (fnname, ", ".join(call_args))
        if not cpf_lowering.standalone():
            if nodedesc is not None and cpu._use_aligned_operator_new(nodedesc):
                if MiMalloc.enabled():
                    self._dispatcher.used_environments.add(MiMalloc.full_class_path())
                return f"{alloc_name} = dace::aligned_new_array<{ctype}>({count}, {aligned_new_value(nodedesc)});\n"
            return f"{alloc_name} = new {ctype}[{count}];\n"
        # A persistent transient without a workspace lives in a file-scope ``static`` pointer: allocated by the first
        # call, reallocated only by a call that needs more -- one buffer across calls, as the state struct of the
        # ordinary generators keeps it -- and freed when the program exits or the library is unloaded.
        holder = cpf_lowering.persistent_static(data_name, nodedesc)
        if holder is not None:
            holder = self._register_persistent_holder(holder, ctype, nodedesc)
            return (
                f"if ({holder}_count < (size_t)({count})) {{\n"
                f"{self.standalone_heap_free_stmt(holder, True, nodedesc)}"
                f"{self.standalone_heap_alloc_stmt(holder, ctype, count, nodedesc)}"
                f"{holder}_count = (size_t)({count});\n"
                f"}}\n"
                f"{alloc_name} = {holder};\n"
            )
        return self.standalone_heap_alloc_stmt(alloc_name, ctype, count, nodedesc)

    def _register_persistent_holder(self, holder: str, ctype: str, nodedesc: dt.Data) -> str:
        """Define the file-scope pointer ``holder`` (and its ``_count``) of a persistent buffer, with its release at exit:
        the destructor of a ``static`` guard in C++, a ``destructor`` function in C. A name another buffer already
        holds in this file gets a suffix."""
        name, suffix = holder, 0
        while name in self._persistent_holders and self._persistent_holders[name] is not nodedesc:
            suffix += 1
            name = f"{holder}_{suffix}"
        if name in self._persistent_holders:
            return name
        self._persistent_holders[name] = nodedesc
        release = self.standalone_heap_free_stmt(name, True, nodedesc)
        # The caller of the unit cannot see from the signature that calls share state.
        contract = (
            f"// {name}: one buffer every call of this unit shares, reallocated without a lock when a call needs "
            "more. Calls running at once corrupt it: serialize them, or render the unit with a workspace argument.\n"
        )
        if cpf_lowering.standalone_c():
            defn = contract + (
                f"static {ctype} *{name} = NULL;\n"
                f"static size_t {name}_count = 0;\n"
                f"__attribute__((destructor)) static void {name}_release(void) {{\n{release}}}"
            )
        else:
            # the guard's TYPE has internal linkage too: a named namespace-scope class makes its destructor a weak
            # symbol, and two units of one library holding a buffer of one name (a GPU kernel's host and device
            # units) would share it, freeing one unit's pointer twice at unload
            defn = contract + (
                f"static {ctype} *{name} = nullptr;\n"
                f"static size_t {name}_count = 0;\n"
                f"namespace {{\n"
                f"struct {name}_release_t {{\n"
                f"~{name}_release_t() {{\n{release}}}\n"
                f"}} {name}_release;\n"
                f"}}"
            )
        self._size_functions[name] = defn
        return name

    @staticmethod
    def standalone_heap_alloc_stmt(alloc_name: str, ctype: str, count: str, nodedesc: dt.Data | None) -> str:
        """A CPF unit's heap allocation: ``aligned_alloc`` in C, the aligned ``new`` in C++ (no DaCe header)."""
        if cpf_lowering.standalone_c():
            return c_heap_alloc_stmt(alloc_name, ctype, count, nodedesc)
        placement = ""
        if nodedesc is not None and cpu._use_aligned_operator_new(nodedesc):
            placement = " (std::align_val_t(%d))" % aligned_new_value(nodedesc)
        return "%s = new%s %s[%s];\n" % (alloc_name, placement, ctype, count)

    def heap_free_stmt(self, alloc_name: str, is_array: bool, nodedesc: dt.Data | None = None) -> str:
        """The matching free: ``free`` for both allocation shapes in C. Nothing for an array in the workspace or
        in a persistent ``static`` pointer."""
        if nodedesc is not None and (
            cpf_lowering.carved_from_workspace(nodedesc) or cpf_lowering.persistent_static_desc(nodedesc)
        ):
            return ""
        if cpf_lowering.standalone():
            return self.standalone_heap_free_stmt(alloc_name, is_array, nodedesc)
        if not is_array:
            return f"delete {alloc_name};\n"
        if nodedesc is not None and cpu._use_aligned_operator_new(nodedesc):
            return f"dace::aligned_delete_array({alloc_name}, {aligned_new_value(nodedesc)});\n"
        return f"delete[] {alloc_name};\n"

    @staticmethod
    def standalone_heap_free_stmt(alloc_name: str, is_array: bool, nodedesc: dt.Data | None) -> str:
        """The free paired with :meth:`standalone_heap_alloc_stmt`."""
        if cpf_lowering.standalone_c():
            return "free(%s);\n" % alloc_name
        # A CPF unit includes no DaCe header, so it spells the aligned delete paired with its aligned ``new``
        # itself. The direct operator call skips destructors and relies on the new-expression emitting no array
        # cookie -- both only hold for trivially destructible element types.
        if is_array and nodedesc is not None and cpu._use_aligned_operator_new(nodedesc):
            return (
                "static_assert(std::is_trivially_destructible<%s>::value, "
                '"aligned heap deallocation skips destructors");\n'
                "::operator delete[](%s, std::align_val_t(%d));\n"
                % (nodedesc.dtype.ctype, alloc_name, aligned_new_value(nodedesc))
            )
        return "delete[] %s;\n" % alloc_name if is_array else "delete %s;\n" % alloc_name

    def _flush_generated_functions(self, function_stream, cfg, state_id, node) -> None:
        # Emit each registered helper once per output file, since many streams feed one unit. Host code
        # keys on this generator (the frame .cpp); device code keys on the delegating GPU codegen, which owns
        # the single .cu.
        file_key = id(self.calling_codegen)
        # A stream belongs to one file: the legacy GPU codegen also hands its device stream to allocations it
        # dispatches without delegating, which would key that same file as host code and emit every helper twice.
        file_key = self._stream_file_keys.setdefault(function_stream, file_key)
        emitted = self._emitted_functions.setdefault(file_key, set())
        for registry in (self._index_functions, self._size_functions):
            for name, defn in registry.items():
                if name in emitted:
                    continue
                function_stream.write(defn + "\n", cfg, state_id, node)
                emitted.add(name)

    def defer_scalar_declaration(self, sdfg, dfg, node, desc) -> bool:
        """Register a mutable scope scalar for a late declaration at its first-use tasklet and return True,
        or return False to keep the eager one. See :meth:`late_declarable_scalar` for the gate."""
        placement = self.late_declarable_scalar(sdfg, dfg, node, desc)
        if placement is None:
            return False
        scope_tasklets, setzero = placement
        ptrname = self.ptr(node.data, desc, sdfg)
        self._dispatcher.defined_vars.add(ptrname, DefinedType.Scalar, desc.dtype.ctype)
        state: SDFGState = dfg
        # Only a writer can carry a fused ``T x = expr;``; a ``setzero`` scalar's ``T x = 0;`` never fuses.
        writers = {id(edge.src) for an in state.data_nodes() if an.data == node.data for edge in state.in_edges(an)}
        # Keyed per SDFG: a nested SDFG generated inside this scope may reuse the name
        self._late_pending[(id(sdfg), ptrname)] = {
            "ctype": desc.dtype.ctype,
            "ptrname": ptrname,
            "setzero": setzero,
            "tasklets": {id(t) for t in scope_tasklets},
            "writers": writers,
            "fusable": not setzero,
        }
        return True

    def late_declarable_scalar(self, sdfg, dfg, node, desc) -> tuple[set[nodes.Tasklet], bool] | None:
        """``(neighbor_tasklets, setzero)`` if the declaration of scalar ``desc`` (allocated at ``node`` in
        state ``dfg``) may move to its first use, else ``None``.

        Sound only for a plain transient value scalar whose every access is a direct-child tasklet of one
        scope. Two refusals cover all remaining uses: the allocation planner's scope for the eager
        declaration must be that scope (:meth:`eager_allocation_scope`), and nothing but those accesses
        and tasklets may mention the name (:meth:`name_owners`)."""
        if not isinstance(desc, dt.Scalar) or isinstance(desc, (dt.View, dt.Reference, dt.Stream)):
            return None
        if not desc.transient or node.data in sdfg.constants_prop:
            return None
        if desc.lifetime != dtypes.AllocationLifetime.Scope:
            return None
        if desc.storage not in VALUE_SCALAR_STORAGES:
            return None
        if not isinstance(dfg, SDFGState):
            return None
        state: SDFGState = dfg
        name = node.data
        access_nodes = [n for n in state.data_nodes() if n.data == name]
        if not access_nodes:
            return None
        scope_dict = state.scope_dict()
        # One scope (state top level or one map body) is the brace the eager declaration occupies too.
        scopes = {scope_dict[n] for n in access_nodes}
        if len(scopes) != 1:
            return None
        scope = scopes.pop()
        neighbor_tasklets: set[nodes.Tasklet] = set()
        has_write = False
        for an in access_nodes:
            # An ordering edge neither reads nor writes
            edges = [e for e in state.all_edges(an) if not e.data.is_empty()]
            if any(e.dst is an for e in edges):
                has_write = True
            elif edges:
                # Read before any write in this state: the value is carried from a previous execution,
                # which a declaration re-entered per execution would lose.
                return None
            for edge in edges:
                other = edge.dst if edge.src is an else edge.src
                if not isinstance(other, nodes.Tasklet) or scope_dict[other] is not scope:
                    return None
                neighbor_tasklets.add(other)
        if not has_write or not neighbor_tasklets:
            return None
        if self.eager_allocation_scope(sdfg, name) is not (state if scope is None else scope):
            return None
        owners = self.name_owners(sdfg)
        if owners is None:
            return None
        permitted = {id(n) for n in access_nodes} | {id(t) for t in neighbor_tasklets}
        if not owners.get(name, frozenset()) <= permitted:
            return None
        return neighbor_tasklets, node.setzero

    def eager_allocation_scope(self, sdfg: SDFG, name: str) -> nodes.EntryNode | SDFGState | SDFG | None:
        """The scope the frame's allocation planner picked for ``name``'s eager declaration, or ``None`` for
        no entry or several. The planner already saw every use, so an unanticipated use shows up as a
        scope mismatch, i.e. a refusal.
        """
        table = self._eager_alloc_scopes
        if table is None:
            table = {}
            for alloc_scope, entries in required(self._frame).to_allocate.items():
                for tsdfg, _, alloc_node, _, _, _ in entries:
                    table.setdefault((id(tsdfg), required(alloc_node).data), []).append(alloc_scope)
            self._eager_alloc_scopes = table
        found = table.get((id(sdfg), name))
        if found is None or len(found) != 1:
            return None
        return found[0]

    def name_mentions(self, sdfg: SDFG) -> list[tuple[set[str], tuple[int, ...]]] | None:
        """Every ``(names, owner ids)`` mention in ``sdfg``, or ``None`` if a node cannot be analysed. A
        memlet's names are charged to both endpoints; interstate edges and loop / branch conditions to
        ``id(sdfg)``, an owner no candidate permits. Names come from a crude tokenizer, since
        ``used_symbols`` cannot see a container named in a C++ body."""
        mentions: list[tuple[set[str], tuple[int, ...]]] = []
        for state in sdfg.states():
            for graph_node in state.nodes():
                references = self.node_name_references(graph_node, sdfg)
                if references is None:
                    return None
                mentions.append((references, (id(graph_node),)))
            for edge in state.edges():
                names = set(edge.data.free_symbols)
                if edge.data.data:
                    names.add(edge.data.data)
                mentions.append((names, (id(edge.src), id(edge.dst))))
        own = (id(sdfg),)
        mentions.extend(
            (edge.data.read_symbols() | set(edge.data.assignments.keys()), own) for edge in sdfg.all_interstate_edges()
        )
        mentions.extend((self.code_property_names(block), own) for block in sdfg.all_control_flow_blocks())
        # ``get_meta_codeblocks``: loop control and branch conditions (ConditionalBlock keeps them
        # outside its properties).
        mentions.extend(
            (identifiers_in(region.get_meta_codeblocks()), own) for region in sdfg.all_control_flow_regions()
        )
        return mentions

    def name_owners(self, sdfg: SDFG) -> dict[str, set[int]] | None:
        """Every name in ``sdfg`` mapped to the ids of the nodes that may mention it, or ``None`` if some
        node cannot be analysed. Built once per SDFG."""
        key = id(sdfg)
        if key in self._name_owners:
            return self._name_owners[key]
        mentions = self.name_mentions(sdfg)
        owners: dict[str, set[int]] | None = None
        if mentions is not None:
            owners = {}
            for names, owner_ids in mentions:
                for used in names:
                    owners.setdefault(used, set()).update(owner_ids)
        self._name_owners[key] = owners
        return owners

    def node_name_references(self, graph_node: nodes.Node, sdfg: SDFG) -> set[str] | None:
        """Every name the C++ lowered from ``graph_node`` may reference, or ``None`` when that cannot be
        decided. Code properties are read generically, so unknown node classes are still covered."""
        key = id(graph_node)
        if key in self._node_references:
            return self._node_references[key]
        if isinstance(graph_node, nodes.AccessNode):
            references: set[str] | None = {graph_node.data, graph_node.root_data}
        elif isinstance(graph_node, nodes.NestedSDFG):
            # Emitted inline, so names it does not define resolve to the enclosing scope.
            nested = self.nested_free_names(graph_node.sdfg) if graph_node.sdfg is not None else None
            references = (
                None if nested is None else set(graph_node.free_symbols) | self.code_property_names(graph_node) | nested
            )
        elif isinstance(graph_node, nodes.Tasklet):
            references = (
                set(graph_node.free_symbols) | self.code_property_names(graph_node) | self._used_identifiers(graph_node)
            )
        elif isinstance(graph_node, nodes.CodeNode):
            # A library node lowers through its own ``generate_code``, which this file cannot read.
            references = None
        else:
            # Scope nodes carry only property symbols (map ranges etc.), reported by ``free_symbols``.
            references = set(graph_node.free_symbols)
        self._node_references[key] = references
        return references

    def nested_free_names(self, nested: SDFG) -> set[str] | None:
        """Names used inside ``nested`` that it does not define itself, or ``None`` if a node cannot be
        analysed."""
        key = id(nested)
        if key in self._nested_free_names:
            return self._nested_free_names[key]
        mentions = self.name_mentions(nested)
        result: set[str] | None = None
        if mentions is not None:
            names: set[str] = set()
            for mentioned, _ in mentions:
                names |= mentioned
            result = names - (nested.arrays.keys() | nested.symbols.keys() | nested.constants_prop.keys())
        self._nested_free_names[key] = result
        return result

    def code_property_names(self, holder) -> set[str]:
        """Identifier tokens of every ``CodeBlock`` property of a node or control-flow block."""
        names: set[str] = set()
        for _, value in holder.properties():
            names |= identifiers_in(code_blocks_of(value))
        return names

    def fuse_pending_decl(self, tasklet, line: str) -> str:
        """Fold a pending declaration into ``line``, the brace-free statement of ``tasklet`` (``x = expr;``
        becomes ``T x = expr;``). Unchanged unless the text itself
        spells the scalar's first write."""
        for key, info in list(self._late_pending.items()):
            if not info["fusable"] or id(tasklet) not in info["writers"]:
                continue
            ptrname = info["ptrname"]
            assignment = re.match(r"%s\s*=([^=].*)" % re.escape(ptrname), line)
            if assignment is None or re.search(r"\b%s\b" % re.escape(ptrname), assignment.group(1)):
                continue
            del self._late_pending[key]
            # The only writer of a scalar no other scope sees: written once, then only read
            const = "const " if len(info["writers"]) == 1 else ""
            return "%s%s %s" % (const, info["ctype"], line)
        return line

    def emit_pending_late_decls(self, cfg, state_id, tasklet, callsite_stream) -> None:
        """Emit before ``tasklet`` the deferred ``T x;`` of every scalar it uses first."""
        if not self._late_pending:
            return
        for key, info in list(self._late_pending.items()):
            if id(tasklet) not in info["tasklets"]:
                continue
            zero = " = 0" if info["setzero"] else ""
            callsite_stream.write("%s %s%s;" % (info["ctype"], info["ptrname"], zero), cfg, state_id, tasklet)
            del self._late_pending[key]

    def array_index_access(self, sdfg, desc, data_name: str):
        """Register the ``<array>_idx`` helper of ``data_name`` and return ``(ptrname, fnname, ndim,
        extra_syms)``, or None for a by-value scalar."""
        ptrname = self.ptr(data_name, desc, sdfg)
        if self._is_value_scalar(ptrname, desc):
            return None
        ndim = len(desc.shape)
        # ``a_idx(i0) { return i0; }`` is text an agent reads at every access for nothing.
        identity = ndim == 1 and str(desc.strides[0]) == "1" and str(desc.offset[0]) == "0"
        if not cpf_lowering.index_helpers() or (cpf_lowering.standalone() and identity):
            strides = tuple(
                (position, symbolic.pystr_to_symbolic(str(stride)))
                for position, stride in enumerate(desc.strides)
                if symbolic.pystr_to_symbolic(str(stride)) != 0
            )
            offset = as_basic(flat_offset([0] * ndim, desc))
            return IndexAccess(
                ptrname,
                "",
                ndim,
                [],
                tuple(p for p, stride in strides),
                strides,
                offset,
                lambda n: self.wide_name(sdfg, n),
                cpf_lowering.dereferenced_out_parameter(sdfg, desc),
            )
        fnname, extra_syms = self._register_index_function(data_name, desc)
        return IndexAccess(ptrname, fnname, ndim, extra_syms, self._index_kept[fnname])

    def wide_name(self, sdfg, name: str) -> bool:
        """Whether ``name`` is declared with a 64-bit integer type: a map parameter (``map_loop_ctypes``), a
        variable the dispatcher declared (a GPU thread index), or an SDFG symbol."""
        if name in self.loop_variable_bytes:
            return self.loop_variable_bytes[name] >= 8
        for registry in (self._dispatcher.defined_vars, self.calling_codegen._dispatcher.defined_vars):
            if registry.has(name):
                return registry.get(name)[1].strip() in WIDE_INTEGER_CTYPES
        return name in sdfg.symbols and sdfg.symbols[name].bytes >= 8

    def _is_value_scalar(self, ptrname: str, desc) -> bool:
        # Plain value (``x``) or pointer (``x[...]``), by the emitted DefinedType; an undeclared name falls
        # back to storage (a GPU-global Scalar is a device pointer).
        for registry in (self._dispatcher.defined_vars, self._dispatcher.declared_arrays):
            if registry.has(ptrname):
                defined_type, _ = registry.get(ptrname)
                return defined_type == DefinedType.Scalar
        return isinstance(desc, dt.Scalar) and desc.storage != dtypes.StorageType.GPU_Global

    def unshadowed_helper_name(self, fnname: str, registry: dict[str, str]) -> str:
        """``fnname``, or a fresh name when a container, symbol or constant of the program is called ``fnname``:
        helpers are file-scope functions, so a parameter or local of the same name shadows them at every call."""
        if self._program_names is None:
            self._program_names = {
                name
                for sd in self._program_sdfg.all_sdfgs_recursive()
                for names in (sd.arrays, sd.symbols, sd.constants)
                for name in names
            }
        if fnname not in self._program_names:
            return fnname
        return find_new_name(fnname, self._program_names | registry.keys())

    def _register_index_function(self, data_name: str, desc):
        # Register the ``<name>_idx`` helper once per signature; return (name, extra symbol names).
        ndim = len(desc.shape)
        # Placeholders first: the readable names are chosen once the extent symbols are known.
        placeholders = [symbolic.symbol("__d%d" % i) for i in range(ndim)]
        free = as_basic(flat_offset(placeholders, desc)).free_symbols
        extra = sorted((free - set(placeholders)), key=lambda s: str(s))
        extra_names = [str(s) for s in extra]

        base = re.sub(r"\W", "_", data_name)
        sig = (ndim, tuple(str(s) for s in desc.strides), tuple(str(o) for o in desc.offset))
        key = (base, sig)
        if key in self._index_sig_to_name:
            return self._index_sig_to_name[key], extra_names

        fnname = base + "_idx"
        if fnname in self._index_functions:  # same name, different signature
            fnname = "%s_%dd_%d_idx" % (base, ndim, len(self._index_sig_to_name))
        fnname = self.unshadowed_helper_name(fnname, self._index_functions)
        self._index_sig_to_name[key] = fnname

        dim_syms = [symbolic.symbol(name) for name in index_parameter_names(ndim, extra_names)]
        flatexpr = flat_offset(dim_syms, desc)
        ctype = "int64_t"
        # A CPF helper takes only the indices its body reads (a dimension of stride 0 reads none).
        kept = tuple(range(ndim))
        if cpf_lowering.standalone():
            kept = tuple(position for position in kept if placeholders[position] in free)
        self._index_kept[fnname] = kept
        parameters = [str(dim_syms[position]) for position in kept] + list(extra_names)
        self._index_functions[fnname] = format_index_helper(
            index_function_qualifier(), ctype, fnname, parameters, sym2cpp(flatexpr)
        )
        return fnname, extra_names

    def _register_size_function(self, data_name: str, desc) -> tuple[str, list[str]] | None:
        # Register the ``<array>_size`` helper of ``desc.total_size``; return (name, call args), or None
        # for a bare symbol (no readability win) or a data-dependent size, whose container would not be in
        # scope in a free-standing helper (spmv's ``A_indptr[i + 1] - A_indptr[i]``).
        total = symbolic.pystr_to_symbolic(str(desc.total_size))
        if total.is_Symbol:
            return None
        if symbolic.arrays(total):
            return None
        free = sorted(total.free_symbols, key=lambda s: str(s))
        call_args = [str(s) for s in free]
        is_constant = len(free) == 0

        base = re.sub(r"\W", "_", data_name)
        sig = (str(total), tuple(call_args))
        key = (base, sig)
        if key in self._size_sig_to_name:
            return self._size_sig_to_name[key], call_args

        fnname = base + "_size"
        if fnname in self._size_functions:  # same name, different signature
            fnname = "%s_%d_size" % (base, len(self._size_sig_to_name))
        fnname = self.unshadowed_helper_name(fnname, self._size_functions)
        self._size_sig_to_name[key] = fnname

        self._size_functions[fnname] = format_index_helper(
            size_qualifier(is_constant), "int64_t", fnname, list(call_args), sym2cpp(total)
        )
        return fnname, call_args

    def emit_array_allocation(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: StateSubgraphView,
        state_id: int,
        node: nodes.AccessNode,
        nodedesc: dt.Data,
        function_stream: CodeIOStream,
        declaration_stream: CodeIOStream,
        allocation_stream: CodeIOStream,
        allocate_nested_data: bool = True,
    ) -> None:
        """Allocates ``node``'s data: the CPU generator's allocation, extended with the CPF and C-dialect forms."""
        if isinstance(nodedesc, dt.NonMaterial):
            return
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

        if isinstance(nodedesc, dt.Structure) and not isinstance(nodedesc, dt.StructureView):
            declaration_stream.write(f"{nodedesc.ctype} {name} = new {nodedesc.dtype.base_type};\n")
            define_var(name, DefinedType.Pointer, nodedesc.ctype)
            if allocate_nested_data:
                for k, v in nodedesc.members.items():
                    if isinstance(v, dt.Data):
                        ctypedef = dtypes.pointer(v.dtype).ctype if isinstance(v, dt.Array) else v.dtype.ctype
                        defined_type = DefinedType.Scalar if isinstance(v, dt.Scalar) else DefinedType.Pointer
                        self._dispatcher.declared_arrays.add(f"{name}->{k}", defined_type, ctypedef)
                        if isinstance(v, dt.Scalar):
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
        if isinstance(nodedesc, dt.View):
            return self.allocate_view(
                sdfg, cfg, dfg, state_id, node, function_stream, declaration_stream, allocation_stream
            )
        if isinstance(nodedesc, dt.Reference):
            return self.allocate_reference(
                sdfg, cfg, dfg, state_id, node, function_stream, declaration_stream, allocation_stream
            )
        if isinstance(nodedesc, dt.Scalar):
            if node.setzero:
                declaration_stream.write(f"{nodedesc.dtype.ctype} {name} = 0;\n", cfg, state_id, node)
            else:
                declaration_stream.write(f"{nodedesc.dtype.ctype} {name};\n", cfg, state_id, node)
            define_var(name, DefinedType.Scalar, nodedesc.dtype.ctype)
            # A CPF unit's range-private cache lives as long as the stale flag that says when to rebuild it
            if cpf_lowering.standalone() and node.data in self.range_private_stale_maps(sdfg):
                declaration_stream.write(f"int64_t* {name}_cache = NULL;\n", cfg, state_id, node)
        elif isinstance(nodedesc, dt.Stream):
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
        elif nodedesc.storage == dtypes.StorageType.Register and nodedesc.dtype == dtypes.gpuStream_t:
            # The stream array aliases the context's streams; a pointer, so nested SDFGs take ``gpuStream_t*``
            ctypedef = dtypes.pointer(dtypes.gpuStream_t).ctype
            allocation_stream.write(f"{ctypedef} {name} = __state->gpu_context->streams;")
            define_var(name, DefinedType.Pointer, ctypedef)
            return
        elif nodedesc.storage == dtypes.StorageType.Register:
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
        nodedesc: dt.Data,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ) -> None:
        if isinstance(nodedesc, dt.NonMaterial):
            return
        arrsize = nodedesc.total_size

        alloc_name = self.ptr(node.data, nodedesc, sdfg)
        if cpf_lowering.standalone() and node.data in self.range_private_stale_maps(sdfg):
            callsite_stream.write(range_private_free(f"{alloc_name}_cache"), cfg, state_id, node)
        if isinstance(nodedesc, dt.Array) and nodedesc.start_offset != 0:
            alloc_name = f"({alloc_name} - {cpp.sym2cpp(nodedesc.start_offset)})"

        declared = self._dispatcher.declared_arrays.has(alloc_name)
        if declared:
            is_global = nodedesc.lifetime in (
                dtypes.AllocationLifetime.Global,
                dtypes.AllocationLifetime.Persistent,
                dtypes.AllocationLifetime.External,
            )
            self._dispatcher.declared_arrays.remove(alloc_name, is_global=is_global)

        if isinstance(nodedesc, (dt.Scalar, dt.View, dt.Stream, dt.Reference)):
            return
        elif nodedesc.dtype == dtypes.gpuStream_t:
            # An alias of the context's streams
            callsite_stream.write(f"{alloc_name} = nullptr;")
            return
        elif nodedesc.storage == dtypes.StorageType.CPU_Heap or (
            nodedesc.storage == dtypes.StorageType.Register
            and not register_array_on_stack(sdfg, nodedesc, arrsize, nodedesc.lifetime, declared)
            and (sdfg, node.data) not in self._frame.frame_allocated
        ):
            free_stmt = self.heap_free_stmt(alloc_name, isinstance(nodedesc, dt.Array), nodedesc)
            # A free a loop repeats past an allocation it skipped must not free the same pointer twice
            if free_stmt:
                free_stmt += f"{self.ptr(node.data, nodedesc, sdfg)} = nullptr;\n"
            callsite_stream.write(free_stmt, cfg, state_id, node)
        elif nodedesc.storage is dtypes.StorageType.CPU_ThreadLocal:
            # Deallocate in each OpenMP thread, through the same statement builder as the allocation.
            delete_stmt = self.heap_free_stmt(alloc_name, isinstance(nodedesc, dt.Array), nodedesc)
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
        edge: tuple[nodes.Node, str | None, nodes.Node, str | None, mmlt.Memlet],
        dfg: StateSubgraphView,
        stream: CodeIOStream,
    ) -> None:
        u, uconn, v, vconn, memlet = edge
        if sdutils.is_nonmaterial_memlet(sdfg, memlet):
            return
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
            if isinstance(dst_nodedesc, dt.Reference) and orig_vconn == "set":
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
            if isinstance(sdfg.arrays[memlet.data], dt.Stream) or (
                isinstance(src_node, nodes.AccessNode) and isinstance(src_nodedesc, dt.Stream)
            ):
                # Identify whether a stream is writing to an array
                if isinstance(dst_nodedesc, (dt.Scalar, dt.Array)) and isinstance(src_nodedesc, dt.Stream):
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
                if isinstance(src_nodedesc, (dt.Scalar, dt.Array)) and isinstance(dst_nodedesc, dt.Stream):
                    if isinstance(src_nodedesc, dt.Scalar):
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
        omp_covered = any(memlet.data in frame for frame in self._omp_reduction_scope_stack)
        # A range-privatized accumulator a thread may instead update in place: atomic under its flag.
        rp_flag = self.range_private_flag(memlet.data) if omp_covered else None
        if rp_flag is not None and isinstance(dtype, dtypes.vector):
            omp_covered, nc = False, False
        atomic = "" if (nc or omp_covered) else "_atomic"
        wcr_desc = sdfg.arrays[memlet.data]
        ptrname = self.ptr(memlet.data, wcr_desc, sdfg)
        # Supports a reduction target that is not on the live defined_vars stack, as process_out_memlets does
        is_global = wcr_desc.lifetime in (
            dtypes.AllocationLifetime.Global,
            dtypes.AllocationLifetime.Persistent,
            dtypes.AllocationLifetime.External,
        )
        try:
            defined_type = self._dispatcher.declared_arrays.get(ptrname, is_global=is_global)[0]
        except KeyError:
            defined_type = self._dispatcher.defined_vars.get(ptrname, is_global=is_global)[0]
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
        if omp_covered:
            omp_op = REDUCTION_TO_OMP_OP.get(redtype)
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
    CPF_ATOMIC_OPS = ("+", "*", "&", "|", "^")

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
        op = REDUCTION_TO_OMP_OP.get(redtype)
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
        if op in self.CPF_ATOMIC_OPS:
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
            if sdutils.is_nonmaterial_memlet(sdfg, memlet):
                continue
            if skip_wcr and memlet.wcr is not None:
                continue
            dst_edge = dfg.memlet_path(edge)[-1]
            dst_node = dst_edge.dst

            # Target is neither a data nor a tasklet node
            if isinstance(node, nodes.AccessNode) and (
                not isinstance(dst_node, nodes.AccessNode) and not isinstance(dst_node, nodes.CodeNode)
            ):
                continue
            # A GPU stream handle moves no data
            if is_gpu_stream_access(dst_node, state):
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
                if uconn and not self.connector_needs_copy(node, uconn):
                    continue
                if not uconn:
                    raise SyntaxError(
                        f"Cannot copy memlet without a local connector: {str(edge.src)} to {str(edge.dst)}"
                    )

                conntype = node.out_connectors[uconn]
                is_scalar = not isinstance(conntype, dtypes.pointer)
                if isinstance(conntype, dtypes.pointer) and sdfg.arrays[memlet.data].dtype == conntype:
                    is_scalar = True  # Pointer to pointer assignment
                is_stream = isinstance(sdfg.arrays[memlet.data], dt.Stream)
                is_refset = isinstance(sdfg.arrays[memlet.data], dt.Reference) and dst_edge.dst_conn == "set"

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

    def defined_type(self, sdfg: SDFG, ptr: str, desc: dt.Data, is_global: bool) -> tuple[DefinedType, str]:
        """The defined type and C type of the container ``ptr`` names. An array sized by a symbol that is not free
        is declared at SDFG scope but allocated where its size is known -- in a state that dominates its
        accesses, whose scope ends before the accesses' states are generated -- so its declaration holds the
        type. A View is looked up the same way: its view edge is not at hand here."""
        dependent_shape = (
            isinstance(desc, dt.Array)
            and not isinstance(desc, dt.View)
            and any(str(s) not in self._frame.symbols_and_constants(sdfg) for s in self._frame.free_symbols(desc))
        )
        if not ((dependent_shape or isinstance(desc, dt.View)) and self._dispatcher.declared_arrays.has(ptr)):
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
        conntype: dt.Data | dtypes.typeclass = None,
        allow_shadowing: bool = False,
        codegen: Optional["CPUCodeGen"] = None,
    ):
        # TODO: Robust rule set
        if conntype is None:
            raise ValueError(f'Cannot define memlet for "{local_name}" without connector type')
        codegen = codegen or self
        # Convert from Data to typeclass
        if isinstance(conntype, dt.Data):
            if isinstance(conntype, dt.Array):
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
                            restrict = restrict_qualifier(desc, ctypedef)
                            # A standalone unit gives its read-only parameters ``const`` pointees, so
                            # an alias of one has to carry it too: gcc rejects the assignment as
                            # ``discarded-qualifiers`` and g++ as an invalid conversion. Only
                            # library nodes that lower to a POINTER connector reach this (ArgReduce's
                            # OpenMP form is the first CPF renders), which is why it went unnoticed
                            # while every other rendering reached its arrays through memlets.
                            # A read-only parameter of an outlined nested body is already registered ``const``.
                            readonly = not output and self.standalone_readonly(sdfg, memlet.data)
                            qualifier = "const " if readonly and not ctypedef.startswith("const ") else ""
                            result += f"{qualifier}{ctypedef} {restrict}{local_name} = {pruned_expr};"
                else:
                    # Variable number of reads: get a const reference that can
                    # be read if necessary.
                    memlet_type = "const %s" % memlet_type
                    if is_pointer:
                        restrict = restrict_qualifier(desc, memlet_type)
                        result += f"{memlet_type} {restrict}{local_name} = {expr};"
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
                    if isinstance(desc, dt.Stream) and desc.is_stream_array():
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

        if desc.dtype == dtypes.gpuStream_t:
            # Rebound per kernel launch
            defined, allow_shadowing = DefinedType.GPUStream, True

        if defined is not None:
            self._dispatcher.defined_vars.add(local_name, defined, memlet_type, allow_shadowing=allow_shadowing)

        return result

    def emit_tasklet(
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
        """Emits a tasklet with the copy-in/out locals of only the connectors that need one."""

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
                if not self.connector_needs_copy(node, edge.dst_conn):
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
        for edge in state_dfg.out_edges(node):
            dst_node = state_dfg.memlet_path(edge)[-1].dst

            if edge.src_conn:
                if not self.connector_needs_copy(node, edge.src_conn):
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
        instr = self._dispatcher.instrumentation[node.instrument]
        if instr is not None:
            instr.on_node_begin(sdfg, cfg, state_dfg, node, outer_stream_begin, inner_stream, function_stream)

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
        has_locals = bool(arrays) or bool(tasklet_out_connectors) or bool(after_memlets_stream.getvalue().strip())
        codegen.emit_tasklet_body_block(
            callsite_stream, cfg, state_id, node, inner_stream.getvalue(), after_memlets_stream.getvalue(), has_locals
        )
        callsite_stream.write(outer_stream_end.getvalue(), cfg, state_id, node)

        self._locals.clear_scope(self._ldepth + 1)
        self._dispatcher.defined_vars.exit_scope(node)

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
        if sdutils.is_nonmaterial_memlet(sdfg, edge.data):
            return
        cdtype = src_node.out_connectors[edge.src_conn]
        if isinstance(sdfg.arrays[edge.data.data], dt.Stream) or is_gpu_stream_access(dst_node, state_dfg):
            pass
        elif isinstance(cdtype, dtypes.pointer):  # If pointer, also point to output
            desc = sdfg.arrays[edge.data.data]

            # If reference set, do not emit initial assignment
            is_refset = isinstance(desc, dt.Reference) and state_dfg.memlet_path(edge)[-1].dst_conn == "set"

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
                restrict = "" if (isinstance(desc, dt.Array) and desc.may_alias) else "__restrict__ "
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
        sections = array_reductions_enabled(sdfg)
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
            if vconn in inout or in_memlet.data is None or sdutils.is_nonmaterial_memlet(sdfg, in_memlet):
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
            if out_memlet.data is not None and not sdutils.is_nonmaterial_memlet(sdfg, out_memlet):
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
        range_private = self.range_private_nest(state_dfg, node)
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
            for ref in memlet_references:
                callsite_stream.write("{} {} = {};".format(*ref), cfg, state_id, node)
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

    def collect_sequential_accumulators(self, sdfg: SDFG, state: SDFGState, map_entry: nodes.MapEntry):
        """WCR accumulators of a SEQUENTIAL map that can live in a local scalar for the loop's
        duration, as ``(data_name, subset, op_str, ctype, target_expr)`` tuples.

        A sequential map has no concurrency, so its WCR write needs no atomic -- but the plain
        ``wcr_fixed`` form still reads and writes memory every iteration for a location that never
        changes. Accumulating in a register and storing once at the exit is the same arithmetic in
        the same order (bit-identical), with one load and one store instead of ``trip`` of each.

        Eligibility mirrors :meth:`collect_omp_reductions`, minus what only privatization needs and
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
            op_str = REDUCTION_TO_OMP_OP.get(operations.detect_reduction_type(iedge.data.wcr))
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
            if self.range_private_flag(iedge.data.data) is not None:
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

    def simd_reduction_clause(self, state: SDFGState, map_entry: nodes.MapEntry) -> str | None:
        """The ``reduction`` clauses of a sequential map's ``simd`` loop: one variable per accumulation its exit takes,
        each held in a register by this map or one around it (:meth:`collect_sequential_accumulators`). ``""``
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

    def bind_reduction_aliases(self, sdfg: SDFG, names: list[str]) -> str:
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
            if "[" in target or not isinstance(desc, dt.Scalar) or desc.transient:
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
                or type(desc) is not dt.Array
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

    def collect_omp_reductions(self, sdfg: SDFG, state: SDFGState, map_entry: nodes.MapEntry):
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
        OpenMP supports (see ``REDUCTION_TO_OMP_OP``); complex element types additionally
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
            is_scalar = isinstance(desc, dt.Scalar)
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
            if desc.dtype in COMPLEX_TYPES:
                named = complex_declare_reduction(op_str, desc.dtype.ctype)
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

    def range_private_targets(self, sdfg: SDFG, state: SDFGState, map_entry: nodes.MapEntry) -> dict[str, tuple]:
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
    HOST_ATOMIC_UPDATES = (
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

    def range_private_site(self, sdfg: SDFG, stmts: tuple, types: dict, row: str) -> list[str]:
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
                lines += [f"if ({expr(stmt.cond)}) {{", *self.range_private_site(sdfg, stmt.body, types, row), "}"]
            elif isinstance(stmt, rpsr.Loop):
                v = stmt.var
                lines.append(
                    f"for ({stmt.dtype.ctype} {v} = {expr(stmt.init)}; {expr(stmt.cond)}; {v} = {expr(stmt.update)}) {{"
                )
                lines += [*self.range_private_site(sdfg, stmt.body, types, row), "}"]
            else:
                for v, dtype, (begin, end, step) in zip(stmt.vars, stmt.dtypes, stmt.ranges):
                    lines.append(
                        f"for ({dtype.ctype} {v} = {expr(begin)}; {v} < {expr(end + 1)}; {v} += {expr(step)}) {{"
                    )
                lines += [*self.range_private_site(sdfg, stmt.body, types, row), *["}"] * len(stmt.vars)]
        return lines

    @staticmethod
    def range_private_locals(stmts: tuple, types: dict) -> dict:
        for stmt in stmts:
            if isinstance(stmt, rpsr.Let):
                types[stmt.name] = stmt.dtype
            elif isinstance(stmt, rpsr.Loop):
                types[stmt.var] = stmt.dtype
            elif isinstance(stmt, rpsr.MapLoop):
                types.update(zip(stmt.vars, stmt.dtypes))
            if isinstance(stmt, (rpsr.Loop, rpsr.MapLoop, rpsr.Guard)):
                ExperimentalCPUCodeGen.range_private_locals(stmt.body, types)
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

    def open_range_private(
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
        each accumulator's private rows shadowing its pointer. Returns the plan :meth:`close_range_private`
        combines and the body loop iterates."""
        if cpf_lowering.standalone():
            return self.open_standalone_range_private(
                sdfg, state, node, targets, function_stream, result, cfg, state_id
            )
        function_stream.write("#include <omp.h>\n#include <dace/range_private.h>", cfg, state_id, node)
        prefix = f"__rp{self._range_private_count}"
        self._range_private_count += 1
        groups: dict[tuple, list[str]] = {}
        for name, (unused_redtype, sources) in targets.items():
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
            *self.bind_reduction_aliases(sdfg, list(targets)).splitlines(),
            f"const int {prefix}_nt = {nthreads};",
        ]
        plan = {"prefix": prefix, "accumulators": [], "flags": {}, "standalone": False}
        for name, (redtype, unused_sources) in targets.items():
            desc = sdfg.arrays[name]
            ptr = self.ptr(name, desc, sdfg)
            atomic = any(redtype in ops and desc.dtype in types for ops, types in self.HOST_ATOMIC_UPDATES)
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
                types = self.range_private_locals(site, {})
                visit += ["{", *self.range_private_site(sdfg, site, types, row), "}"]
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

    def range_private_loop(self, sdfg: SDFG, state: SDFGState, node: nodes.MapEntry, plan: dict) -> str:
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

    def close_range_private(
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
                types = self.range_private_locals(site, {})
                lines += ["{", *self.range_private_site(sdfg, site, types, row), "}"]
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
        """:meth:`open_range_private` in a CPF unit, which has no ``range_private.h``: plain C that is also C++.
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
            any(plan[0] in ops and sdfg.arrays[name].dtype in types for ops, types in self.HOST_ATOMIC_UPDATES)
            for name, plan in targets.items()
        )
        # A map of the same index computation, iteration space and team ahead in the same hoisting loop: once its
        # pre-pass ran for this entry of the loop (its stale flag is clear), this map copies its spans. Every
        # accumulator of this map must have an atomic update, which it takes while those spans are not current.
        donor = None
        if cached:
            prepass = "\n".join(self.range_private_prepass(sdfg, state, node, groups, "P"))
            local = list(node.map.params) + [
                v for sites in groups for site in sites for v in self.range_private_locals(site, {})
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
            *self.bind_reduction_aliases(sdfg, list(targets)).splitlines(),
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
                    redtype in ops and desc.dtype in types for ops, types in self.HOST_ATOMIC_UPDATES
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

    def range_private_flag(self, name: str) -> str | None:
        """The variable telling whether a thread updates the range-privatized ``name`` atomically, if it may."""
        for flags in reversed(self._range_private_flags):
            if name in flags:
                return flags[name]
        return None

    def range_private_nest(self, state: SDFGState, node: nodes.NestedSDFG) -> dict[str, str | None]:
        """``{connector: flag or None}`` of the outputs of ``node`` that write a range-privatized accumulator."""
        if not self._range_private_flags:
            return {}
        out = {}
        for e in state.out_edges(node):
            if e.src_conn is not None and any(e.data.data in flags for flags in self._range_private_flags):
                out[e.src_conn] = self.range_private_flag(e.data.data)
        return out

    def accumulates_into_privatized_array(self, sdfg: SDFG, state: SDFGState, map_entry: nodes.MapEntry) -> bool:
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
        if not map_entry.map.omp_simd or self.accumulates_into_privatized_array(sdfg, state, map_entry):
            return False
        if not cpf_lowering.standalone():
            return True
        if is_devicelevel_gpu(sdfg, state, map_entry):
            return False  # a device compiler ignores the host pragma
        covered = set()
        if map_entry.map.schedule == dtypes.ScheduleType.CPU_Multicore:
            covered = {dname for op, target, dname, declare in self.collect_omp_reductions(sdfg, state, map_entry)}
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

    def emit_map_entry(
        self,
        sdfg: SDFG,
        cfg: ControlFlowRegion,
        dfg: StateSubgraphView,
        state_id: int,
        node: nodes.MapEntry,
        function_stream: CodeIOStream,
        callsite_stream: CodeIOStream,
    ):
        """Opens the map scope: the CPU generator's map header and loops, with OpenMP reductions and privatization."""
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
        self.map_scope_braced[self.map_scope_key(cfg, state_id, state_dfg, node)] = needs_brace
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
            if node.map.schedule == dtypes.ScheduleType.CPU_Multicore:
                omp_reductions = self.collect_omp_reductions(sdfg, state_dfg, node)
            if node.map.schedule == dtypes.ScheduleType.CPU_Multicore:
                in_persistent = is_in_scope(sdfg, state_dfg, node, [dtypes.ScheduleType.CPU_Persistent])
                if not in_persistent:
                    range_private = self.range_private_targets(sdfg, state_dfg, node)
                if in_persistent:
                    # If already in a #pragma omp parallel, no need to use it twice
                    map_header += "#pragma omp for"
                    if omp_nowait(sdfg, state_dfg, node):
                        map_header += " nowait"
                elif not range_private:
                    # A range-privatized map opens its region and partitions its loops in its prelude.
                    map_header += "#pragma omp parallel for"

            elif node.map.schedule == dtypes.ScheduleType.CPU_Persistent:
                map_header += "#pragma omp parallel"
                # Capped at pass time (HoistParallelRegion divides the shared work by
                # hoist_parallel_region.PARALLEL_MIN_WORK_PER_THREAD): the emitter only renders it.
                work = node.map.omp_team_work
                if node.map.omp_num_threads <= 0 and (symbolic.issymbolic(work) or int(work) > 0):
                    team = f"({sym2cpp(work)})"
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
                    ""
                    if range_private
                    else self.bind_reduction_aliases(
                        sdfg, [d for unused_op, unused_target, d, unused_declare in omp_reductions]
                    )
                )
                for op_str, clause_target, dname, declare in omp_reductions:
                    if dname in range_private:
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
            seq_accumulators = self.collect_sequential_accumulators(sdfg, state_dfg, node)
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
        for _, _, step in node.map.range:
            if (step > 0) != True:
                result.write(
                    f'assert(({cpp.sym2cpp(step)}) > 0 && "a map requires a positive step");\n',
                    cfg,
                    state_id,
                    node,
                )

        if range_private:
            plan = self.open_range_private(sdfg, state_dfg, node, range_private, function_stream, result, cfg, state_id)
            self._range_private_maps[node.map] = plan
            self._range_private_flags.append(plan["flags"])
            result.write(self.range_private_loop(sdfg, state_dfg, node, plan), cfg, state_id, node)
        else:
            if self.one_trip_in_team(node, in_persistent, omp_reductions):
                # A CPF team's one-trip worksharing loop is thread 0's block: a static ``omp for`` gives its one
                # iteration to thread 0 (``single`` would give it to any thread, and the body may read the thread
                # id); the exit keeps the loop's barrier unless it had ``nowait``.
                map_header = "if (omp_get_thread_num() == 0)"
                self.thread_zero_blocks[node.map] = omp_nowait(sdfg, state_dfg, node)
            result.write(map_header, cfg, state_id, node)

        if node.map.schedule == dtypes.ScheduleType.CPU_Persistent:
            # Its loops end ``nowait`` when the producer placed explicit barriers: refuse a loop racing later work
            validate_explicit_barriers(state_dfg, node)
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
                    clause = self.simd_reduction_clause(state_dfg, node)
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
        return symbolic.provably_equal(end, begin)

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
            self.close_range_private(range_private, result, cfg, state_id, node)

        result.write(outer_stream.getvalue())

        # Drain the sequential accumulators the matching MapEntry hoisted: the loop nest is closed,
        # so the register holds the final value and the single store lands here.
        if self._seq_accumulator_stack:
            for acc in self._seq_accumulator_stack.pop().values():
                if acc["var"] != acc["target"]:
                    result.write(f"{acc['target']} = {acc['var']};", cfg, state_id, node)

        # Close the encapsulating C scope only if the matching MapEntry opened one.
        if self.map_scope_braced.pop(self.map_scope_key(cfg, state_id, state_dfg, map_node), True):
            callsite_stream.write("}", cfg, state_id, node)

        # Pop the OMP-reduction scope frame the matching MapEntry pushed -- only a parallel one does: a sequential
        # map inside a range-private nested SDFG would otherwise pop the nest's frame.
        if map_node.map.schedule in (dtypes.ScheduleType.CPU_Multicore, dtypes.ScheduleType.CPU_Persistent):
            for name in self._omp_reduction_scope_stack.pop():
                alias = self._frame.reduction_aliases.pop((sdfg.cfg_id, name), None)
                if alias is not None:
                    self._dispatcher.defined_vars.remove(alias)

    @staticmethod
    def map_scope_key(cfg: ControlFlowRegion, state_id: int, state_dfg: SDFGState, entry: nodes.MapEntry) -> tuple:
        """Key pairing a MapExit with its MapEntry. Supports an entry and exit that hold distinct Map copies."""
        return (cfg.cfg_id, state_id, state_dfg.node_id(entry))


class NestedMultiDimSubscriptLowerer(ast.NodeTransformer):
    """Rewrites a nested multi-dim subscript (``idx[i, j]``) inside an index expression to its
    ``<array>_idx`` text. Left as a ``Tuple`` slice it would lower to ``std::make_tuple``; a rank-1 nested
    subscript already round-trips and is left alone."""

    def __init__(self, remover: "ReadableKeywordRemover"):
        self.remover = remover

    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        if isinstance(node.slice, ast.Tuple) and self.remover._is_bare_data(rname(node)):
            access = self.remover._bare_access(node)
            if access is not None:
                return ast.copy_location(ast.Name(id=access), node)
        return self.generic_visit(node)


class ReadableKeywordRemover(cpp.DaCeKeywordRemover):
    """The classic keyword remover that also lowers direct array accesses (``A[i, j]`` for ``A`` in
    ``sdfg.arrays``, left by InlineTaskletConnectors) to ``A[A_idx(i, j, ...)]``."""

    def __init__(self, sdfg, memlets, constants, codegen, defined_symbols=None):
        super().__init__(sdfg, memlets, constants, codegen, defined_symbols)
        #: Operand text -> dtype for the statements rendered here, so the C++ printer can type a bare
        #: literal against a ``dace::float16`` operand. Inlined connectors are keyed by their access text.
        self.operand_dtypes: dict[str, dtypes.typeclass] = {
            conn: entry[3] for conn, entry in memlets.items() if conn is not None
        }

    def _is_bare_data(self, name: str) -> bool:
        return name not in self.memlets and name not in self.constants and name in self.sdfg.arrays

    def _scalar_constant_name(self, name: str) -> str | None:
        # A 0-d SDFG constant (a PromoteConstantTransients-promoted scalar) is a bare ``constexpr T name``; the classic
        # ``_subscript_expr`` would fail on its empty stride list.
        if name in self.constants and numpy.ndim(self.constants[name]) == 0:
            return name
        return None

    def _bare_access(self, node: ast.AST) -> str | None:
        # C++ access for a direct (inlined) access to an SDFG array.
        name = rname(node)
        desc = self.sdfg.arrays[name]
        info = self.codegen.array_index_access(self.sdfg, desc, name)
        if info is None:
            return self.codegen.ptr(name, desc, self.sdfg)
        if not isinstance(node, ast.Subscript):
            return None
        indices = self._index_list(node.slice)
        if len(indices) != info.ndim:
            return None
        # An index that reads a container (``A[i + off[0]]``) names it as the generated code does.
        indices = [cpp.containers_by_pointer(self.sdfg, symbolic.pystr_to_symbolic(ix), self.codegen) for ix in indices]
        return format_index_access(info, indices)

    def visit_Assign(self, node: ast.Assign) -> ast.AST:
        target_node = node.targets[-1]
        target = rname(target_node)
        if not self._is_bare_data(target):
            return super().visit_Assign(node)
        # A bare-data target is never WCR. One statement, so the unparser does not declare the LHS ``auto``.
        value = self.visit(astutils.copy_tree(node.value))
        lhs = self._bare_access(target_node)
        if lhs is None:
            return self.generic_visit(node)
        # ``IT(c, v)`` is no C++ function: ``cpp_assignment`` lowers it to ``if (c) { lhs = v; }``
        plain = cppunparse.cpp_assignment(
            lhs, value, defined_symbols={**self.defined_symbols, **self.operand_dtypes}, data_names=self.operand_dtypes
        )
        return self._replace_assignment(ast.Name(id=plain), node)

    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        target = rname(node)
        bare_const = self._scalar_constant_name(target)
        if bare_const is not None:
            return ast.copy_location(ast.Name(id=bare_const), node)
        if not self._is_bare_data(target):
            return super().visit_Subscript(node)
        access = self._bare_access(node)
        if access is None:
            return self.generic_visit(node)
        self.operand_dtypes[access] = self.sdfg.arrays[target].dtype
        return ast.copy_location(ast.Name(id=access), node)

    def visit_Name(self, node: ast.Name) -> ast.AST:
        name = rname(node)
        if self._is_bare_data(name):
            desc = self.sdfg.arrays[name]
            ptrname = self.codegen.ptr(name, desc, self.sdfg)
            if self.codegen._is_value_scalar(ptrname, desc):
                self.operand_dtypes[ptrname] = desc.dtype
                return ast.copy_location(ast.Name(id=ptrname), node)
        return super().visit_Name(node)

    def _index_list(self, slicenode: ast.AST) -> list[str]:
        lowerer = NestedMultiDimSubscriptLowerer(self)
        return [ast.unparse(lowerer.visit(astutils.copy_tree(e))) for e in index_expr_nodes(slicenode)]
