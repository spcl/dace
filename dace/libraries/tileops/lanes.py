# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""C++ emission shared by the ``pure`` expansions of the tile nodes.

A tile is a K-fold nested loop over per-dim lane indices ``__l0, __l1, ...`` rather than a flattened index with a
decode. Register tiles are contiguous and row-major, so :func:`tile_offset` flattens the lane indices; a node supplies
the per-lane body to :func:`nested_loops`.
"""

import dataclasses
import math
import numbers
from collections.abc import Sequence

import sympy

import dace
from dace.symbolic import has_one_marker

# Legal ``_idx_<d>`` gather/scatter index dtypes: every integer width. CSR/COO index arrays
# are commonly ``uint32`` and a lookup table is indexed by ``uint8``/``uint16`` pixels; ``gather_lane_offset`` casts
# the read to ``long long`` so a narrow or unsigned index cannot wrap the signed address sum.
GATHER_INDEX_DTYPES = (
    dace.int8,
    dace.int16,
    dace.int32,
    dace.int64,
    dace.uint8,
    dace.uint16,
    dace.uint32,
    dace.uint64,
)


@dataclasses.dataclass(slots=True)
class LaneDistribution:
    """The lanes of a tile spread over the ``threads`` threads of a group, thread ``thread`` taking every
    ``threads``-th element in row-major order, so consecutive threads touch consecutive elements."""

    thread: str
    threads: int
    #: How many lane loops were distributed; none means the node computed nothing per lane.
    loops: int = 0


@dataclasses.dataclass(frozen=True, slots=True)
class LaneBounds:
    """The lanes of a tile of ``widths`` in range: lane ``l`` of dim ``d`` when ``l < bounds[d]``."""

    widths: tuple[int, ...]
    bounds: tuple[str, ...]

    def of_element(self, index: str) -> str:
        """Whether the element at the row-major flat ``index`` of the tile is in range."""
        if len(self.widths) == 1:
            return f"{index} < ({self.bounds[0]})"
        return " && ".join(
            f"({index} / {math.prod(self.widths[d + 1 :])}) % {width} < ({bound})"
            for d, (width, bound) in enumerate(zip(self.widths, self.bounds, strict=True))
        )

    def of_lanes(self) -> str:
        """Whether the lane named ``__l<d>`` in each dim is in range."""
        return " && ".join(f"__l{d} < ({bound})" for d, bound in enumerate(self.bounds))


@dataclasses.dataclass(frozen=True, slots=True)
class TileLowering:
    """How the expansion of one tile node emits its lanes, passed down to the lane helpers."""

    #: Spread the lanes over a thread group; ``None`` runs them on one thread.
    distribution: LaneDistribution | None = None
    #: Skip the lanes out of range of a tile of these widths; ``None``: every lane is in range.
    bounds: LaneBounds | None = None
    #: The lanes one ISA call covers, one thread's share of a ``block`` lowering; ``None``: the whole tile.
    chunk: int | None = None


#: One thread, every lane in range, an ISA call per tile.
SEQUENTIAL = TileLowering()


def distributed_element_loop(
    elements: int, decode: Sequence[str], body: str, indent: str = "    ", lowering: TileLowering = SEQUENTIAL
) -> str | None:
    """The thread-strided loop over ``elements`` flat elements under ``lowering``'s distribution, or ``None`` without
    one.

    :param decode: Statements naming the per-element indices from the flat index ``__e``.
    """
    distribution = lowering.distribution
    if distribution is None:
        return None
    distribution.loops += 1
    lines = [f"for (std::size_t __e = {distribution.thread}; __e < {elements}; __e += {distribution.threads}) {{"]
    bounds = lowering.bounds
    if bounds is not None and math.prod(bounds.widths) == elements:
        lines.append(f"{indent}if (!({bounds.of_element('__e')})) continue;")
    lines.extend(f"{indent}{line}" for line in decode)
    lines.extend(f"{indent}{line}" for line in body.splitlines())
    lines.append("}")
    return "\n".join(lines)


def constant_trip_count(width: int | sympy.Basic) -> bool:
    """True iff ``width`` is a compile-time-constant integer loop bound.

    A per-lane tile loop with a constant trip count (the register-tile /
    vector width, e.g. ``2`` for an ``fp16x2`` fill) is safe to force-unroll:
    the bound is known at code-gen time and never a runtime / symbolic value.
    This guard keeps the ``#pragma unroll`` (see :func:`nested_loops`) off any
    hypothetical symbolic-width loop, where an unroll pragma on a runtime bound
    is meaningless. Tile widths are ``ListProperty(element_type=int)`` today, so
    the common path is the plain ``int`` check; the sympy branch is defensive.

    :param width: A per-tile-dim width (``int`` in practice; a sympy expression
        is tolerated and accepted only when it is a concrete integer).
    :returns: ``True`` for a compile-time-constant integer width, else ``False``.
    """
    if isinstance(width, numbers.Integral):
        return True
    return isinstance(width, sympy.Basic) and bool(width.is_Integer)


def half_disambiguated(ref: str, own_ctype: str, meets_ctype: str) -> str:
    """Route a bare ``dace::float16`` (CUDA's ``__half``) operand through one
    explicit ``(float)`` hop before it meets a differently-typed value.

    ``dace/runtime/include/dace/types.h`` aliases the GPU ``dace::float16``
    straight to CUDA's ``__half`` (unlike the CPU-side ``half`` struct, which
    deliberately exposes exactly ONE implicit conversion, ``operator
    float()``, for the documented reason "declaring member binary overloads
    would tie with the built-ins ... and be ambiguous"). ``__half`` itself
    declares SEVERAL simultaneously non-``explicit`` conversions (to
    ``float``, ``short``, ``unsigned short``, ``int``, ``unsigned int``,
    ``long long``, ``unsigned long long``, ``bool`` -- all gated by the one
    ``__CUDA_NO_HALF_CONVERSIONS__`` macro, never individually). A bare half
    value handed directly to a mixed-type infix operator or to an overloaded
    function with no half overload (``std::sqrt``, ``std::fma``, ...) is
    ambiguous ("more than one conversion function ... applies" / "more than
    one operator ... matches" / "more than one instance of overloaded
    function ... matches" -- the same defect, worded differently per call
    shape). ``dace/runtime/include/dace/tile_ops/cuda.h`` already dodges
    this at the ISA/runtime layer (``_cuda_to_compute`` casts every operand
    to ``float`` before doing any arithmetic); this mirrors that at the
    per-kernel Python-codegen layer so the ``pure`` expansion agrees with
    the ISA one instead of handing the C++ compiler an unresolvable half.

    Every fp16 value is exactly representable in ``float32``, so the hop
    picks the one lossless conversion and changes no computed value -- the
    alternative was a compile error, not a different result.

    :param ref: The C++ expression for the operand.
    :param own_ctype: The operand's own element C++ type.
    :param meets_ctype: The C++ type of whatever this operand is about to
        meet (the other operand, or the function it is passed to). No hop is
        inserted when this already equals ``own_ctype`` -- the value never
        leaves ``dace::float16``, so native half arithmetic keeps its own
        precision.
    :returns: ``ref`` unchanged, or ``(float)(ref)`` when disambiguation is
        needed.
    """
    if own_ctype == dace.float16.ctype and meets_ctype != dace.float16.ctype:
        return f"(float)({ref})"
    return ref


def nested_loops(widths: Sequence[int], body: str, indent: str = "    ", lowering: TileLowering = SEQUENTIAL) -> str:
    """Wrap ``body`` in a K-fold nested for-loop iterating per-dim
    lane indices ``__l0, __l1, ...``.

    With a ``lowering`` distribution a tile of constant widths is instead one thread-strided loop over its flat
    elements that decodes the same lane indices, so the body is unchanged. With ``lowering`` bounds a tile of the
    bounded widths skips the lanes out of range.

    Each fixed-width lane loop is preceded by ``#pragma unroll`` (guarded by
    :func:`constant_trip_count`): the trip count is the compile-time
    register-tile width -- the vector width -- so a full unroll strips the loop
    overhead of a broadcast / scalar-fill (e.g. the ``fp16`` constant-multiply
    ``_c[__l] = float16(0.125)``) and lets the backend keep the tile in
    registers. This mirrors the CPU map-unroll pragma (``cpu.py`` ``#pragma
    unroll``) and the per-lane ``#pragma unroll`` the CUDA tile-op header emits;
    the same pure tasklet body is emitted verbatim by both the CPU and CUDA
    targets, so NVCC / Clang honour the pragma and GCC harmlessly ignores the
    unknown pragma.

    :param widths: Per-tile-dim widths, innermost-last.
    :param body: The per-lane C++ body (already trailing-``;`` if
        needed); may contain newlines (each line is indented).
    :param indent: One indent level (default 4 spaces).
    :param lowering: How the expansion emits the lanes.
    :returns: A C++ snippet with the nested loops + indented body.
    """
    K = len(widths)
    if all(constant_trip_count(w) for w in widths):
        decode = [
            f"const std::size_t __l{d} = (__e / {math.prod(int(w) for w in widths[d + 1 :])}) % {int(width)};"
            for d, width in enumerate(widths)
        ]
        distributed = distributed_element_loop(math.prod(int(w) for w in widths), decode, body, indent, lowering)
        if distributed is not None:
            return distributed
    lines = []
    for d, w in enumerate(widths):
        if constant_trip_count(w):
            lines.append(f"{indent * d}#pragma unroll")
        lines.append(f"{indent * d}for (std::size_t __l{d} = 0; __l{d} < {w}; ++__l{d}) {{")
    bounds = lowering.bounds
    if bounds is not None and tuple(widths) == bounds.widths:
        lines.append(f"{indent * K}if (!({bounds.of_lanes()})) continue;")
    lines.extend(f"{indent * K}{line}" for line in body.splitlines())
    lines.extend(f"{indent * d}}}" for d in reversed(range(K)))
    return "\n".join(lines)


def tile_offset(widths: Sequence[int], lanes: Sequence[str] | None = None) -> str:
    """The row-major flat offset of a register tile, ``__l0 * (W_1*W_2) + __l1 * W_2 + __l2`` for three dims.

    Register tiles are contiguous by construction. ``lanes`` names the lane index of each dim, ``__l<d>`` by default.
    """
    names = lanes if lanes is not None else [f"__l{d}" for d in range(len(widths))]
    if not widths:
        return "0"
    stride = 1
    terms = []
    for name, width in zip(reversed(names), reversed(widths), strict=True):
        terms.append(name if stride == 1 else f"({name} * {stride})")
        stride *= width
    return " + ".join(reversed(terms))


def masked_value(mask: str, value: str, ctype: str, fallback: str = "0") -> str:
    """The C++ choice of ``value`` where ``mask`` holds and of ``fallback`` elsewhere, both converted to ``ctype``, the
    type of the output they are assigned to. Arithmetic promotes (a sum of ``dace::float16`` is a ``float``), and ``?:``
    refuses two class types, or a class and an arithmetic type, that convert to each other."""
    return f"{mask} ? {ctype}({value}) : {ctype}({fallback})"


def lane_invariant_assign(
    out_conn: str,
    rhs_expr: str,
    out_dtype: str,
    widths: Sequence[int],
    mask_elements: int | sympy.Basic | None,
    lowering: TileLowering = SEQUENTIAL,
) -> str:
    """Body assigning a lane-invariant ``rhs_expr`` to the one-element output ``out_conn``.

    Every lane computes the same value, so under ``_mask`` it is kept when AT LEAST ONE lane is
    active and takes the masked fill ``out_dtype(0)`` otherwise, like an inactive lane of a tile
    op. ``_mask`` is a pointer read per lane; only a one-element mask is bound by value.

    :param out_conn: The by-value output connector.
    :param rhs_expr: The C++ value.
    :param out_dtype: The output element C++ type.
    :param widths: Per-tile-dim widths of ``_mask``.
    :param mask_elements: Element count of the ``_mask`` memlet; ``None`` when unmasked.
    :param lowering: How the expansion emits the lanes.
    :returns: The C++ body.
    """
    if mask_elements is None:
        return f"{out_conn} = {rhs_expr};"
    if mask_elements == 1:
        return f"{out_conn} = {masked_value('_mask', rhs_expr, out_dtype)};"
    # Every lane is read by the one thread that writes the lane-invariant output
    one_thread = dataclasses.replace(lowering, distribution=None)
    any_lane = nested_loops(widths, f"__any_lane = __any_lane || _mask[{tile_offset(widths)}];", lowering=one_thread)
    return f"bool __any_lane = false;\n{any_lane}\n{out_conn} = {masked_value('__any_lane', rhs_expr, out_dtype)};"


def offset_via_strides(
    coeffs: Sequence[int],
    strides: Sequence[str],
    replicate_factors: Sequence[int] = (),
    lane_index_exprs: Sequence[str] = (),
) -> str:
    """Return the flat offset expression
    ``sum_d coeffs[d] * strides[d] * (__l<d> / replicate_factors[d])``.

    Used by ``TileGather`` / ``TileScatter`` to address the source / dest
    array's flat memory through its own per-dim strides scaled by the
    optional per-tile-dim ``dim_strides`` coefficient. When
    ``replicate_factors[d] > 1``, the per-dim lane index is divided by
    the replicate factor so ``k`` consecutive lanes index the same
    source element -- the within-dim group-broadcast lowering for the
    ``py_floor`` / ``int_ceil`` regime.

    Per-lane override: when ``lane_index_exprs[d]`` is a non-empty string,
    dim ``d`` uses it verbatim as the per-lane element offset *relative to
    the connector base* (the dim contributes ``(lane_index_exprs[d]) *
    strides[d]`` and the dim's ``coeffs`` / ``replicate_factors`` are
    bypassed). The ``TileGather`` pure expansion supplies it for a
    non-dividing ``py_floor(c*iter + c0, D)`` (``W % D != 0`` or symbolic
    ``D``): the contracted-box broadcast ``_src[__l/D]`` is correct only
    when every tile starts on a phase boundary (``W % D == 0``), so the
    expansion instead passes the phase-aware ``(c*iter + c0 + c*__l)/D -
    (c*iter + c0)/D`` (relative to the box base ``&src[(c*iter+c0)/D]``).

    :param coeffs: Per-tile-dim integer coefficient (``1`` for
        contiguous; >1 for strided access).
    :param strides: Per-tile-dim source-array stride as a C++
        expression (typically the symbolic stride rendered with
        :func:`dace.symbolic.symstr`).
    :param replicate_factors: Per-tile-dim replicate factor (``1`` =
        each lane reads a distinct element; ``k > 1`` = ``k`` lanes
        share each element). Defaults to all-1 (no replication) when
        empty or omitted.
    :param lane_index_exprs: Per-tile-dim per-lane element offset C++
        expression (relative to the connector base); an empty / missing
        entry uses the standard ``coeff * stride * (__l / replicate)``
        addressing. Defaults to all-empty.
    :returns: The C++ offset expression, or ``"0"`` if K==0.
    """
    if not coeffs:
        return "0"
    parts = []
    for d, (c, s) in enumerate(zip(coeffs, strides)):
        if d < len(lane_index_exprs) and lane_index_exprs[d]:
            parts.append(f"(({lane_index_exprs[d]}) * ({s}))")
            continue
        lane = f"__l{d}"
        if d < len(replicate_factors):
            r = replicate_factors[d]
            # Symbolic replicate factors (e.g. ``DV`` in ``c[i // DV]``)
            # can't be compared via ``> 1`` (sympy raises TypeError).
            # Coerce to int when possible; symbolic falls through to the
            # runtime divisor emission -- ``__l / DV`` evaluates safely
            # at any DV >= 1.
            try:
                emit_div = int(r) > 1
            except (TypeError, ValueError):
                emit_div = True
            if emit_div:
                lane = f"({lane} / {r})"
        parts.append(f"({c} * ({s}) * {lane})")
    return " + ".join(parts)


def resolve_gather_deps(idx_shape: Sequence[int | sympy.Basic], widths: Sequence[int]) -> tuple[int, ...] | None:
    """Find the sorted subset of tile dims an ``_idx_<d>`` index tile depends on.

    Implements the lane-dependency lookup: given an
    ``_idx_<d>`` connector's descriptor shape and the lib node's tile widths,
    return the sorted tuple of tile dim indices ``deps_d`` the index tile
    varies over, or ``None`` if the shape cannot be reconciled with ``widths``.
    The special ``(1,)`` shape (scalar gather index, no lane dep) returns the
    empty tuple ``()``.

    **Index tiles are full-K-dim and resolve POSITIONALLY — ``ONE`` is NEVER
    collapsed**, because the markers must be preserved. A
    ``K``-dim index tile encodes its per-tile-dim dependencies *by position*:
    tile dim ``d`` is a dependency iff ``idx_shape[d]`` is neither literal ``1``
    nor the :data:`~dace.symbolic.ONE` broadcast marker (and a non-marker extent
    must equal ``widths[d]``). ``(W, ONE)`` (col gather, dep dim 0) and
    ``(ONE, W)`` (row gather, dep dim 1) are DISTINCT — collapsing both to
    ``(W,)`` would make equal-width tiles (``widths=(8, 8)``) ambiguous, the
    exact bug the ``ONE`` marker exists to prevent. The index-tile emitters
    (:meth:`InsertTileLoadStore._stage_array_read_tile`) therefore always emit
    the full-rank ``ONE``-padded form; a shape whose rank is not ``K`` (other
    than the scalar ``(1,)``) is rejected.

    :param idx_shape: The descriptor shape of an ``_idx_<d>`` connector
        (e.g. ``(4, 8)``, ``(4, ONE)``, ``(ONE, 8)``).
    :param widths: The lib node's full tile widths ``(W_0, ..., W_{K-1})``.
    :returns: Sorted tuple of tile dim indices, ``()`` for the scalar case,
        or ``None`` when the shape cannot be reconciled with ``widths``.
    """

    idx_shape = tuple(idx_shape)
    K = len(widths)
    # Scalar gather index (no lane dep): the literal ``(1,)`` shape. A
    # K-dim all-``ONE`` shape is also scalar and falls out of the positional
    # loop below (every dim skipped -> empty deps).
    if idx_shape == (1,):
        return ()
    # Full-K-dim positional resolution. The ONE markers are PRESERVED, never
    # collapsed: dim d is a dep iff its extent is not a 1/ONE broadcast marker.
    if len(idx_shape) != K:
        return None
    deps = []
    for d in range(K):
        if idx_shape[d] == 1 or has_one_marker(idx_shape[d]):
            continue  # broadcast dim -- not a dependency
        if not dace.symbolic.provably_equal(idx_shape[d], widths[d]):
            return None  # non-marker extent disagrees with the tile width
        deps.append(d)
    return tuple(deps)


def index_tile_shape(sdfg: dace.SDFG, memlet: dace.Memlet) -> tuple[int | sympy.Basic, ...]:
    """The shape of the index tile an ``_idx_<d>`` memlet passes, for :func:`resolve_gather_deps`.

    That is the descriptor's shape when the memlet covers the whole container, else the extents of the window it
    reads: a pass may bind the connector to a laid-out window of a larger container (``MinimizeTransients``
    coalesces a copied index tile with its source), and the lanes then read that window.

    :param sdfg: The SDFG that owns the memlet's container.
    :param memlet: The memlet into the ``_idx_<d>`` connector.
    :returns: The index tile's shape.
    """
    desc = sdfg.arrays[memlet.data]
    whole = dace.subsets.Range.from_array(desc)
    # The structural test first: the facts walk runs only for a window
    if memlet.subset is None or memlet.subset == whole or memlet.subset.covers_precise(whole, sdfg.facts()):
        return tuple(desc.shape)
    return tuple(memlet.subset.size())


def gather_lane_offset(deps: Sequence[int], widths: Sequence[int], conn: str) -> str:
    """Build the row-major flat lane offset C expression into an ``_idx_<d>`` tile.

    Given ``deps = (p_0, ..., p_{n-1})`` (the tile dims the gather expression
    depends on) and the lib node's widths, returns the CPP expression
    ``conn[<flat offset>]`` where the flat offset is
    ``__l<p_0> * (W_<p_1> * W_<p_2> * ...) + __l<p_1> * (W_<p_2> * ...) + ... + __l<p_{n-1}>``.

    For the scalar case (``deps == ()``) returns ``conn[0]``.

    The read is cast to ``long long``: callers sum it with affine terms that may
    be negative, and an unsigned index dtype would make the whole sum wrap.

    :param deps: Sorted tuple of tile dim indices from :func:`resolve_gather_deps`.
    :param widths: Lib node's full tile widths.
    :param conn: The connector name (e.g. ``"_idx_0"``).
    :returns: A CPP expression string of the form ``(long long)conn[<offset>]``.
    """
    if not deps:
        return f"(long long)({conn}[0])"
    parts = []
    for i, p in enumerate(deps):
        inner = 1
        for q in deps[i + 1 :]:
            inner *= widths[q]
        parts.append(f"__l{p}" if inner == 1 else f"(__l{p} * {inner})")
    return f"(long long)({conn}[{' + '.join(parts)}])"
