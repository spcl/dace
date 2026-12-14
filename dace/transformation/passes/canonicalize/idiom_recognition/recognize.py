# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Idiom recognition: every recognizer that lifts a normalized loop nest to the library node or closed form it
computes, as one pass of sub-passes in dependence order.

Each sub-pass recognizes one idiom family; :class:`IdiomRecognition` runs them in the order their matchers need (a
factorization before the contraction that would take its inner product, the reduction preprocessing before the
recurrence lifts). Run it again wherever a later rewrite exposes new candidates: ``only`` restricts the rerun to the
recurrence recognizers on the given loops (the segments of a split).
"""

from typing import Any

from dace import SDFG
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.analysis import canon_stats
from dace.transformation.passes.assignment_and_copy_kernel_to_memset_and_memcpy import (
    AssignmentAndCopyKernelToMemsetAndMemcpy,
)
from dace.transformation.passes.canonicalize.dead_stores import EliminateDeadStores
from dace.transformation.passes.canonicalize.guards import NormalizeGuards
from dace.transformation.passes.canonicalize.idiom_recognition.candidates import index_loops
from dace.transformation.passes.canonicalize.idiom_recognition.carried import LiftReductions, ReductionPhase
from dace.transformation.passes.canonicalize.idiom_recognition.lift_contractions import LiftContractions
from dace.transformation.passes.canonicalize.idiom_recognition.lift_preprocess import LiftPreprocess
from dace.transformation.passes.canonicalize.idiom_recognition.lift_scans import LiftScans
from dace.transformation.passes.canonicalize.idiom_recognition.linear_algebra import LiftLinearAlgebra
from dace.transformation.passes.canonicalize.symmetrize import LiftSymmetrize


def recurrence_recognizers(interchange_carry_with_map: bool, target: str, only: list | None) -> list[ppl.Pass]:
    """The recognizers of a loop-carried recurrence; ``only`` restricts them to those loops.

    One LiftScans call owns the scan family in its general/residual/general order. The second LiftReductions round
    handles array reductions exposed by the first (chained s319), and also follows counter/compaction in the full run.
    """
    return [
        LiftReductions(phase=ReductionPhase.SCALARS, only=only),
        LiftScans(
            interchange_carry_with_map=interchange_carry_with_map,
            target=target,
            lift_counter=False,
            lift_compaction=False,
            lift_residual=True,
            only=only,
        ),
        LiftReductions(phase=ReductionPhase.ARG_REDUCTIONS, only=only),
        LiftReductions(),
        LiftReductions(),
    ]


def recognizers(lift: bool, lift_copy: bool, interchange_carry_with_map: bool, target: str) -> list[ppl.Pass]:
    """Every recognizer of the full run, in dependence order."""
    units: list[ppl.Pass] = []
    # Before LiftContractions, which would take the inner product out of the nest
    if lift:
        units += [LiftLinearAlgebra(target=target)]
    units += [LiftSymmetrize()]
    if lift_copy:
        units += [AssignmentAndCopyKernelToMemsetAndMemcpy()]
    if lift:
        units += [LiftReductions(phase=ReductionPhase.MASK_GUARDS), LiftContractions()]
    # A last-only store the recurrence matchers would read as a carried value is dead before they run
    scalar_reductions, scan_family, arg_reductions, reduce_before_compaction, reduce_after_compaction = (
        recurrence_recognizers(interchange_carry_with_map, target, None)
    )
    # LiftPreprocess prepares the scans below; the first scalar-reduction round does not need it
    units += [
        EliminateDeadStores(peel=False),
        scalar_reductions,
        LiftPreprocess(),
        scan_family,
        arg_reductions,
        reduce_before_compaction,
    ]
    if target == "gpu":
        # One guard per nest, then its gathered products become one batched call the compaction below feeds
        units += [NormalizeGuards(), LiftContractions(gathered=True)]
    # S1/S2/S4 take the seed, combine, and chained-accumulation sites; the family normalizes only its own lifts.
    units += [
        LiftScans(
            interchange_carry_with_map=interchange_carry_with_map, target=target, lift_counter=False, lift_scan=False
        ),
        reduce_after_compaction,
    ]
    return units


class IdiomRecognition(ppl.Pass):
    """Run every idiom recognizer in dependence order; ``only`` reruns the recurrence recognizers on those loops."""

    CATEGORY: str = "Canonicalization"

    def __init__(
        self,
        target: str = "cpu",
        lift: bool = True,
        lift_copy: bool = True,
        interchange_carry_with_map: bool = True,
        only: list | None = None,
    ) -> None:
        super().__init__()
        if only is None:
            self.units = recognizers(lift, lift_copy, interchange_carry_with_map, target)
        else:
            self.units = recurrence_recognizers(interchange_carry_with_map, target, only)

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return modified != ppl.Modifies.Nothing

    def depends_on(self) -> list[type[ppl.Pass] | ppl.Pass]:
        return []

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        # The stage statistics name the recognizer that lifted a loop, as if each ran as its own stage
        recorder = canon_stats.of(sdfg)
        label = recorder.stage[0] if recorder is not None else ""
        results = {index_loops.__name__: index_loops(sdfg)}
        lifted = 0
        for unit in self.units:
            if recorder is not None:
                recorder.stage_start(label, unit)
            changed = unit.apply_pass(sdfg, results) is not None
            if recorder is not None:
                recorder.stage_done(sdfg)
            if changed:
                lifted += 1
                results = {index_loops.__name__: index_loops(sdfg)}
        if recorder is not None:
            # The caller's own stage_done then finds nothing left to attribute
            recorder.stage_start(label, self)
        return lifted or None
