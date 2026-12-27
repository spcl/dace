# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Base classes of auto-optimization passes that apply transformations or other passes repeatedly."""

from dataclasses import dataclass
from typing import Any

from dace import SDFG, properties
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.passes.pattern_matching import PatternMatchAndApplyRepeated


@properties.make_properties
@transformation.explicit_cf_compatible
class RepeatedTransformationPass(ppl.Pass):
    """
    Base class of passes that apply one pattern-matching transformation throughout an SDFG until it no longer matches.
    Every use has its own subclass, because a pass type can only appear once in a pipeline.
    """

    CATEGORY: str = "Helper"

    #: The transformation to apply, set by subclasses
    TRANSFORMATION: type[transformation.PatternTransformation]

    permissive = properties.Property(
        dtype=bool,
        default=False,
        category="Applicability",
        desc="Whether to apply in permissive mode, i.e., apply in more cases where it may be unsafe.",
    )
    validate_all = properties.Property(
        dtype=bool, default=False, category="Diagnostics", desc="Whether to validate the SDFG after each application."
    )

    def __init__(self, permissive: bool = False, validate_all: bool = False):
        self.permissive = permissive
        self.validate_all = validate_all

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return modified != ppl.Modifies.Nothing

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """
        Applies the transformation until it no longer matches, including in nested SDFGs.

        :param sdfg: The SDFG to modify.
        :param pipeline_results: The results of previous pipeline steps.
        :return: The number of times the transformation was applied, or None if it did not apply.
        """
        applied = PatternMatchAndApplyRepeated(
            [self.TRANSFORMATION()], permissive=self.permissive, validate=False, validate_all=self.validate_all
        ).apply_pass(sdfg, pipeline_results)
        return sum(map(len, applied.values())) if applied else None


@dataclass(unsafe_hash=True)
@properties.make_properties
@transformation.explicit_cf_compatible
class AlternatingPipeline(ppl.Pipeline):
    """
    Base class of pipelines that apply their passes in succession until the last listed pass no longer applies.

    Unlike in a ``FixedPointPipeline``, the other passes may keep modifying the SDFG. This is necessary for pipelines
    that contain ``SimplifyPass``: it ends by splitting inter-state edges and starts by fusing the resulting states, so
    it may report a modification every time it is applied.
    """

    CATEGORY: str = "Helper"

    def __init__(self, passes: list[ppl.Pass]):
        super().__init__(passes)
        self._last_pass = type(passes[-1]).__name__

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> dict[str, Any] | None:
        """
        Applies the passes until the last one does not modify the SDFG.

        :param sdfg: The SDFG to modify.
        :param pipeline_results: The results of previous pipeline steps.
        :return: A dictionary with the last result of each pass that was applied, or None if nothing changed.
        """
        results: dict[str, Any] = {}
        while True:
            applied = super().apply_pass(sdfg, pipeline_results) or {}
            results.update(applied)
            if self._last_pass not in applied:
                return results or None
