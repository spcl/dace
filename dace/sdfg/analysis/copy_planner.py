# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Static planning of a global-to-local copy for a semi-structured load.

The planner answers three questions with no measurement and no target run:

1. which axis is contiguous in the source (the axis a warp should walk);
2. how wide a vector load can be and how many lines the access touches;
3. whether staging the access in shared/local memory pays, or a direct global load is better.

The input is the SDFG's static knowledge: the memlet's offsets, extents and steps, and the
array's byte strides. The output is a :class:`CopyPlan` a lowering can turn into a vectorized
load, a staged tile, or a refusal. This module only plans; it does not rewrite an SDFG.

The cost model behind the decision is the granularity argument of ``docs/cost_models.md``:
an access whose contiguous run is shorter than a line moves ``line_bytes / run_bytes``
bytes per useful byte, so staging it with a contiguity-preserving tile trades that
amplification for one extra local write and read. Staging is refused when the tile does not
fit ``shared_bytes`` or when the access is already line-granular.
"""

from dataclasses import dataclass
from enum import Enum
from math import ceil, gcd

__all__ = ["CopyImplementation", "CopyPlan", "Pattern", "plan_copy"]

#: Bytes one lane can move in one vectorized instruction (16 B on current NVIDIA/AMD GPUs).
VECTOR_BYTES = 16
#: L1/L2 line or sector a transaction fetches (128 B on NVIDIA/AMD; 64 B on some CPUs).
LINE_BYTES = 128
#: Lanes in a warp.
WARP = 32
#: Shared-memory banks and their width in bytes.
BANKS = 32
BANK_BYTES = 4
#: Shared memory a tile may use (48 KiB is the conservative Hopper/AMD default).
SHARED_BYTES = 48 * 1024
#: Amplification below which staging costs more (its extra write and read) than it saves.
STAGE_AMPLIFICATION = 1.5


class CopyImplementation(str, Enum):
    """The copy lowering a plan selects at compile time; the generated code has no dispatch."""

    LINE = "line"
    COLUMNS = "columns"


@dataclass(frozen=True, slots=True)
class Pattern:
    """One access as the SDFG sees it: extents, byte strides, element width, steps."""

    extents: tuple[int, ...]
    strides: tuple[int, ...]
    dtype_bytes: int
    steps: tuple[int, ...] | None = None
    #: Times one fetched line is used by the enclosing loop (1: fetched once, no reuse).
    reuse: int = 1

    def step(self, axis: int) -> int:
        return 1 if self.steps is None else self.steps[axis]


@dataclass(frozen=True, slots=True)
class CopyPlan:
    """What a lowering should emit for one access."""

    #: The contiguous axis a warp walks, or ``None`` when no axis has unit step and stride.
    axis: int | None
    #: Elements per vector load on that axis.
    vector_elements: int
    #: Bytes of one contiguous run along the axis.
    run_bytes: int
    #: Lines the run touches.
    lines: int
    #: Vector loads the run needs.
    transactions: int
    #: What to emit: a vectorized line copy, a warp gather into a local tile, or a refusal.
    kind: str
    #: Whether the access should be staged in shared/local memory.
    staged: bool
    #: Bytes of the staged tile (0 when not staged).
    stage_bytes: int
    #: Bytes moved per useful byte under the direct access (>= 1).
    amplification: float
    #: Bank-conflict degree of the access pattern (1 is conflict-free).
    bank_conflict: int
    #: The axis a warp walks for the line plan, or ``None`` for the column gather.
    warp_axis: int | None
    #: Lanes of a warp that cooperate on one line (1 means one lane per column).
    lanes_per_line: int
    #: Columns of a gather one warp can take in turn (1: one warp per column).
    columns_per_warp: int
    #: The compile-time implementation a lowering instantiates (never a runtime branch).
    implementation: CopyImplementation
    #: Why the plan chose what it chose.
    reason: str

    @property
    def template_name(self) -> str:
        """The C++ template this implementation maps to; fixed at plan time."""
        return {
            CopyImplementation.LINE: "dace::warp_copy::CopyImplementation<dace::warp_copy::CopyKind::Line, T, VEC>",
            CopyImplementation.COLUMNS: "dace::warp_copy::CopyImplementation<dace::warp_copy::CopyKind::Columns, T, VEC>",
        }[self.implementation]


def plan_copy(
    pattern: Pattern,
    vector_bytes: int = VECTOR_BYTES,
    line_bytes: int = LINE_BYTES,
    warp: int = WARP,
    banks: int = BANKS,
    bank_bytes: int = BANK_BYTES,
    shared_bytes: int = SHARED_BYTES,
) -> CopyPlan:
    """Plan one access; deterministic and total (never raises for a well-formed pattern)."""
    if len(pattern.extents) != len(pattern.strides):
        raise ValueError("extents and strides must have the same length")
    if pattern.dtype_bytes < 1:
        raise ValueError("dtype_bytes must be positive")

    # The contiguous axis is the one with unit step and the smallest byte stride. A unit extent
    # says nothing about contiguity, so it is skipped unless every extent is one.
    candidates = [
        axis
        for axis, (extent, stride) in enumerate(zip(pattern.extents, pattern.strides))
        if extent > 1 and pattern.step(axis) == 1 and stride == pattern.dtype_bytes
    ]
    if not candidates:
        run = pattern.dtype_bytes
        tile_bytes = warp * pattern.dtype_bytes
        return CopyPlan(
            axis=None,
            vector_elements=1,
            run_bytes=run,
            lines=warp,
            transactions=warp,
            kind="gather",
            staged=tile_bytes <= shared_bytes,
            stage_bytes=tile_bytes if tile_bytes <= shared_bytes else 0,
            amplification=float(max(1, ceil(line_bytes / run))),
            bank_conflict=gcd(max(1, abs(pattern.strides[0]) // pattern.dtype_bytes), banks),
            warp_axis=None,
            lanes_per_line=1,
            columns_per_warp=1,
            implementation=CopyImplementation.COLUMNS,
            reason="no unit-stride axis: one warp gathers into a local tile, one element per lane",
        )
    axis = min(candidates, key=lambda a: pattern.strides[a])
    run_elements = pattern.extents[axis]
    run_bytes = run_elements * pattern.dtype_bytes
    per_vector = max(1, vector_bytes // pattern.dtype_bytes)
    vector_elements = min(run_elements, per_vector)
    transactions = ceil(run_bytes / (vector_elements * pattern.dtype_bytes))
    lines = ceil(run_bytes / line_bytes)
    reuse = max(1, pattern.reuse)
    amplification = max(1.0, lines * line_bytes / (reuse * run_bytes)) if run_bytes else float("inf")
    stride_elements = abs(pattern.strides[axis]) // pattern.dtype_bytes
    bank_conflict = gcd(max(1, stride_elements), banks)

    # Staging pays when the direct access fetches more than it uses (run shorter than a line),
    # after accounting for how often the line is reused. It must fit shared memory.
    tile_elements = run_elements * max(1, warp * vector_elements // run_elements)
    tile_bytes = tile_elements * pattern.dtype_bytes
    wants_stage = amplification >= STAGE_AMPLIFICATION
    fits = tile_bytes <= shared_bytes
    staged = wants_stage and fits

    if staged:
        reason = f"run {run_bytes} B is below the {line_bytes} B line; stage {tile_bytes} B"
    elif wants_stage and not fits:
        reason = f"run {run_bytes} B wants staging but the tile is {tile_bytes} B > {shared_bytes} B"
    else:
        reason = f"run {run_bytes} B is line-granular; direct vector load"
    return CopyPlan(
        axis=axis,
        vector_elements=vector_elements,
        run_bytes=run_bytes,
        lines=lines,
        transactions=transactions,
        kind="line",
        staged=staged,
        stage_bytes=tile_bytes if staged else 0,
        amplification=amplification,
        bank_conflict=bank_conflict,
        warp_axis=axis,
        lanes_per_line=min(warp, ceil(run_bytes / (vector_elements * pattern.dtype_bytes))),
        columns_per_warp=max(1, warp // min(warp, ceil(run_bytes / (vector_elements * pattern.dtype_bytes)))),
        implementation=CopyImplementation.LINE,
        reason=reason,
    )
