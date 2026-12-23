# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Which stage settled each loop of a canonicalization, and the time spent in the solvers.

``canonicalize(sdfg, stats=...)`` attaches a :class:`CanonStats` to the root SDFG (``SDFG._canon_stats``) for the run;
every hook here takes the SDFG, state or region it acts on and finds the recorder of that root. With none attached
every hook returns at once, so a run without ``stats`` does the same work as before, and a trial copy (whose
``_canon_stats`` the deep copy clears) records nothing.

- The stage runner snapshots the loops around every stage (:meth:`CanonStats.stage_done`): a loop that disappears
  in a stage was settled by it.
- ``LoopToMap`` reports every loop it lifts, at level 1 (subscript and range tests) or level 3 (a Z3 query proved a
  pair). A loop gone in ``WavefrontSkew`` is level 2 (isl).
- :func:`timed` adds the time of the Z3- and isl-backed analyses, measured where a pass calls them.
"""

import contextlib
import json
import time
from collections import Counter
from typing import Any

from dace.optionals import required
from dace.sdfg import SDFG
from dace.sdfg.state import ConditionalBlock, LoopRegion

#: Stage units whose disappearing loops are guarded loops: a parallel version behind a runtime check, or one whose
#: premise is trapped at entry.
GUARDED = frozenset(
    {
        "ScatterToGuardedMaps",
        "VersionUnderDisjointPremises",
        "VersionUnderColumnPremises",
        "VersionUnderSegmentPremises",
        "VersionUnderTailPremises",
        "VersionUnderLevelPremises",
        "VersionUnderSymmetricPremises",
        "VersionUnderConstraintPremises",
    }
)

#: The detailed outcome of a loop -> its outcome in the paper's vocabulary (parallel, reduction, guarded, wavefront,
#: sequential, unknown). Lifted and restructured loops leave before derivation and have none; a guarded fallback is
#: part of its guarded loop.
OUTCOME_CLASS = {
    "level1": "parallel",
    "level3": "parallel",
    "parallel_unlifted": "parallel",
    "level2": "wavefront",
    "wavefront": "wavefront",
    "guarded": "guarded",
    "sequential_witness": "sequential",
    "sequential_pattern": "sequential",
    "unknown": "unknown",
    "never_examined": "unknown",
    "early_exit": "unknown",
    "pinned": "unknown",
    "small": "unknown",
}


def is_guarded_arm(loop: Any) -> bool:
    """Whether ``loop`` is the parallel arm of a versioned loop: a branch of a conditional whose other branch holds
    the pinned sequential fallback (any versioning pass, ``BreakAntiDependence``'s offset sign included)."""
    branch = loop.parent_graph
    conditional = branch.parent_graph
    if not isinstance(conditional, ConditionalBlock):
        return False
    return any(
        isinstance(node, LoopRegion) and node.pinned_by
        for _, other in conditional.branches
        if other is not branch
        for node in other.nodes()
    )


def of(anchor: Any) -> "CanonStats | None":
    """The recorder of the root SDFG of ``anchor`` (an SDFG, state or control-flow region), or ``None``."""
    sdfg = anchor if isinstance(anchor, SDFG) else anchor.sdfg
    while sdfg is not None and sdfg.parent_sdfg is not None:
        sdfg = sdfg.parent_sdfg
    return None if sdfg is None else sdfg._canon_stats


@contextlib.contextmanager
def timed(kind: str, anchor: Any):
    """Add the time of the enclosed block to ``kind`` (``'z3'`` or ``'isl'``) of ``anchor``'s recorder; nested
    blocks count once."""
    stats = of(anchor)
    if stats is None or stats.depth[kind]:
        yield
        return
    stats.depth[kind] += 1
    start = time.perf_counter()
    try:
        yield
    finally:
        stats.seconds[kind] += time.perf_counter() - start  # type: ignore[assignment]  # seconds are float
        stats.depth[kind] -= 1


@contextlib.contextmanager
def nested_unit(sdfg: SDFG, unit: Any):
    """Attribute the loops the enclosed block settles to ``unit``, a pass that the current stage's unit runs."""
    stats = of(sdfg)
    if stats is None:
        yield
        return
    outer = stats.stage
    stats.stage_done(sdfg)
    stats.stage_start(outer[0], unit)
    try:
        yield
        stats.stage_done(sdfg)
    finally:
        stats.stage = outer
        stats.stage_started = time.perf_counter()


def lifted(loop: Any, used_solver: bool) -> None:
    """``LoopToMap`` lifts ``loop``; ``used_solver`` when a Z3 query proved a pair of its probe."""
    stats = of(loop)
    if stats is not None:
        # The skew's own lift of the exposed axis is level 2: the isl skew is what made it parallel.
        # A guarding pass's lift is the parallel arm of its guard, not a proof.
        unit = stats.stage[1]
        if unit == "WavefrontSkew":
            level = "level2"
        elif unit in GUARDED or is_guarded_arm(loop):
            level = "guarded"
        else:
            level = "level3" if used_solver else "level1"
        stats.record(loop, level)


def settle(loop: Any, outcome: str) -> None:
    """A pass settles ``loop`` whose object it keeps (``LiftScans`` reuses the loop as its fill loop)."""
    stats = of(loop)
    if stats is not None:
        stats.record(loop, outcome)


def loops_of(sdfg: Any) -> dict[int, Any]:
    return {
        id(region): region
        for sd in sdfg.all_sdfgs_recursive()
        for region in sd.all_control_flow_regions()
        if isinstance(region, LoopRegion)
    }


def remaining_outcome(loop: Any) -> str:
    """The class of a loop left after canonicalization, as the CPF rendering labels it."""
    from dace.transformation.interstate import loop_to_map
    from dace.transformation.passes.canonicalize import annotate_loop_kinds as kinds

    note = (loop.specialization_hint or "").splitlines()
    if note and ("wavefront" in note[0]) and note[0].startswith("sequential"):
        return "wavefront"
    hint = kinds.loop_hint(loop).splitlines()[0]
    if hint.startswith(kinds.PROVEN_PREFIX):
        return "sequential_witness" if kinds.witnessed_carrying_access(loop) is not None else "sequential_pattern"
    # The fallback arm of a specialization: pinned, and an arm of the conditional the guard is.
    if loop.pinned_by and isinstance(loop.parent_graph.parent_graph, ConditionalBlock):
        return "guarded_fallback"
    refusal = kinds.refusal_reason(loop)
    if isinstance(refusal, str):
        return "never_examined"
    # Decided, not open: a pass keeps the order on purpose, a canon rule keeps a small loop, an exit needs the order
    if loop.pinned_by:
        return "pinned"
    kind = None if refusal is None else refusal.kind
    if kind is loop_to_map.Refusal.SMALL:
        return "small"
    if kind is loop_to_map.Refusal.UNSUPPORTED_BODY and "StructureView" not in required(refusal).message:
        return "early_exit"
    # An ordered side effect stays counted with the open loops, as before its hint named the order
    if hint.startswith("unknown") or kind is loop_to_map.Refusal.ORDERED_SIDE_EFFECT:
        return "unknown"
    return "parallel_unlifted"


class CanonStats:
    """One canonicalization's record; :meth:`as_dict` is the JSON line."""

    def __init__(self, kernel: str):
        self.kernel = kernel
        self.seconds: Counter[str] = Counter()
        self.loops_in = 0
        #: ``(stage label, unit class, loop label, outcome)`` per settled loop, in order.
        self.settled: list[tuple[str, str, str, str]] = []
        self.remaining: list[tuple[str, str]] = []
        self.stage = ("", "")
        self.stage_started = 0.0
        self.depth: Counter[str] = Counter()
        self.seen: set[int] = set()
        # Keeps every snapshot loop alive, so an ``id`` never names two loops.
        self.loops: dict[int, Any] = {}

    def record(self, loop: Any, outcome: str) -> None:
        """``loop`` settled with ``outcome`` in the current stage; a loop counts once."""
        if id(loop) not in self.seen:
            self.seen.add(id(loop))
            self.settled.append((*self.stage, loop.label, outcome))

    @contextlib.contextmanager
    def recording(self, sdfg: Any):
        """Attach this recorder to ``sdfg`` for the enclosed block."""
        sdfg._canon_stats = self
        start = time.perf_counter()
        self.loops = loops_of(sdfg)
        self.loops_in = len(self.loops)
        try:
            yield self
        finally:
            self.seconds["total"] += time.perf_counter() - start  # type: ignore[assignment]  # seconds are float
            sdfg._canon_stats = None

    def stage_start(self, label: str, unit: Any) -> None:
        self.stage = (label, type(unit).__name__)
        self.stage_started = time.perf_counter()

    def stage_done(self, sdfg: Any) -> None:
        """Attribute the loops gone since the last snapshot to the stage that just ran."""
        self.seconds[f"stage:{self.stage[0]}"] += time.perf_counter() - self.stage_started  # type: ignore[assignment]  # seconds are float
        now = loops_of(sdfg)
        unit = self.stage[1]
        for key, loop in self.loops.items():
            if key in now:
                continue
            if unit == "WavefrontSkew":
                self.record(loop, "level2")
            elif unit in GUARDED:
                self.record(loop, "guarded")
            elif self.stage[0] == "lift_semantics":
                self.record(loop, f"lift:{unit}")
            else:
                self.record(loop, f"restructured:{unit}")
        self.loops = now

    def finish(self, sdfg: Any) -> None:
        """Classify the loops canonicalization left; not timed, it is the CPF rendering's work."""
        self.remaining = [(loop.label, remaining_outcome(loop)) for loop in loops_of(sdfg).values()]
        self.loops = {}

    def as_dict(self) -> dict[str, Any]:
        outcomes = Counter(outcome for *_, outcome in self.settled)
        outcomes.update(outcome for _, outcome in self.remaining)
        classes: Counter[str] = Counter()
        for outcome, count in outcomes.items():
            if outcome in OUTCOME_CLASS:
                classes[OUTCOME_CLASS[outcome]] += count
        return {
            "kernel": self.kernel,
            "seconds": round(self.seconds["total"], 6),
            "z3_seconds": round(self.seconds["z3"], 6),
            "isl_seconds": round(self.seconds["isl"], 6),
            "stage_seconds": {
                key.removeprefix("stage:"): round(value, 6)
                for key, value in sorted(self.seconds.items())
                if key.startswith("stage:")
            },
            "loops_in": self.loops_in,
            "outcomes": dict(sorted(outcomes.items())),
            "classes": dict(sorted(classes.items())),
            "settled": [
                {"stage": stage, "unit": unit, "loop": loop, "outcome": outcome}
                for stage, unit, loop, outcome in self.settled
            ],
            "remaining": [{"loop": loop, "outcome": outcome} for loop, outcome in self.remaining],
        }

    def write(self, path: str) -> None:
        with open(path, "a", encoding="utf-8") as out:
            out.write(json.dumps(self.as_dict(), sort_keys=True) + "\n")
