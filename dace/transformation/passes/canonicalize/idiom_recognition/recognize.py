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
from dace.transformation.passes.canonicalize.idiom_recognition.arg_max_lift import ArgMaxLift
from dace.transformation.passes.canonicalize.idiom_recognition.candidates import index_loops
from dace.transformation.passes.canonicalize.idiom_recognition.carried import LiftReductions
from dace.transformation.passes.canonicalize.idiom_recognition.lift_contractions import LiftContractions
from dace.transformation.passes.canonicalize.idiom_recognition.lift_preprocess import LiftPreprocess
from dace.transformation.passes.canonicalize.idiom_recognition.lift_scans import LiftScans
from dace.transformation.passes.canonicalize.idiom_recognition.linear_algebra import LiftLinearAlgebra
from dace.transformation.passes.canonicalize.idiom_recognition.loop_to_einsum import LoopToEinsum
from dace.transformation.passes.canonicalize.idiom_recognition.loop_to_scan import LoopToScan
from dace.transformation.passes.canonicalize.idiom_recognition.mask_guarded_accumulation import (
    MaskGuardedAccumulation,
)
from dace.transformation.passes.canonicalize.symmetrize import LiftSymmetrize
from dace.transformation.passes.loop_to_reduce import LoopToReduce


def recurrence_recognizers(interchange_carry_with_map: bool, target: str, only: list | None) -> list[ppl.Pass]:
    """The recognizers of a loop-carried recurrence; ``only`` restricts them to those loops."""
    return [
        LoopToReduce(only=only),
        # 13-S4a: LiftScans takes LoopToScan's main/affine slot; the residual LoopToScan right after
        # it still owns scalar-carry/composite/interchange until 13-S4b/c.
        LiftScans(
            interchange_carry_with_map=interchange_carry_with_map,
            target=target,
            lift_counter=False,
            lift_compaction=False,
            only=only,
        ),
        LoopToScan(interchange_carry_with_map=interchange_carry_with_map, target=target, only=only),
        LiftScans(
            interchange_carry_with_map=interchange_carry_with_map, target=target, only=only, lift_counter=False, lift_compaction=False
        ),
        ArgMaxLift(only=only),
        LiftReductions(),
        LiftReductions(),
    ]


def recognizers(lift: bool, lift_copy: bool, interchange_carry_with_map: bool, target: str) -> list[ppl.Pass]:
    """Every recognizer of the full run, in dependence order."""
    units: list[ppl.Pass] = []
    # Before LoopToEinsum, which would take the inner product out of the nest
    if lift:
        units += [LiftLinearAlgebra(target=target)]
    units += [LiftSymmetrize()]
    if lift_copy:
        units += [AssignmentAndCopyKernelToMemsetAndMemcpy()]
    if lift:
        units += [MaskGuardedAccumulation(), LiftContractions(), LoopToEinsum()]
    # A last-only store the recurrence matchers would read as a carried value is dead before they run
    recurrences = recurrence_recognizers(interchange_carry_with_map, target, None)
    # LiftPreprocess prepares the scans below; the reductions LoopToReduce lifts do not need it
    units += [EliminateDeadStores(peel=False), recurrences[0], LiftPreprocess(), *recurrences[1:6]]
    if target == "gpu":
        # Its gathered products become one batched call the compaction below feeds
        units += [LoopToEinsum(gathered=True)]
    # S1/S2/S4 take the seed, combine, and chained-accumulation sites; the family normalizes only its own lifts.
    units += [
        LiftScans(
            interchange_carry_with_map=interchange_carry_with_map, target=target, lift_counter=False, lift_scan=False
        ),
        recurrences[6],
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
