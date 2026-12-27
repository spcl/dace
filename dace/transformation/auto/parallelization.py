# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Auto-optimization passes that find parallelism and restructure maps and loops."""

from dataclasses import dataclass
from typing import Any

from dace import SDFG, properties
from dace.transformation import transformation
from dace.transformation.auto.repetition import AlternatingPipeline, RepeatedTransformationPass
from dace.transformation.dataflow import MapCollapse, TrivialMapElimination
from dace.transformation.interstate import MoveLoopIntoMap
from dace.transformation.interstate.loop_to_map import private_large_fills
from dace.transformation.passes.parallelization.parallelize_loops import ParallelizeLoops
from dace.transformation.passes.simplify import SimplifyPass
from dace.transformation.passes.undefined_stores import DropUndefinedStores


@properties.make_properties
@transformation.explicit_cf_compatible
class EliminateTrivialMaps(RepeatedTransformationPass):
    """Removes maps with a single iteration."""

    CATEGORY: str = "Optimization"
    TRANSFORMATION = TrivialMapElimination


@properties.make_properties
@transformation.explicit_cf_compatible
class CollapseMaps(RepeatedTransformationPass):
    """Collapses directly nested maps to parallelize across all of their dimensions."""

    CATEGORY: str = "Optimization"
    TRANSFORMATION = MapCollapse


@properties.make_properties
@transformation.explicit_cf_compatible
class CollapseOptimizedMaps(CollapseMaps):
    """Collapses the nested maps that later passes, such as fusion and tiling, leave behind."""

    CATEGORY: str = "Optimization"


@properties.make_properties
@transformation.explicit_cf_compatible
class MoveLoopsIntoMaps(RepeatedTransformationPass):
    """Moves loops into the maps they contain, which increases the work that each thread performs."""

    CATEGORY: str = "Optimization"
    TRANSFORMATION = MoveLoopIntoMap


@dataclass(unsafe_hash=True)
@properties.make_properties
@transformation.explicit_cf_compatible
class AutoParallelize(AlternatingPipeline):
    """
    Alternates between simplification and loop parallelization until no more loops can be converted to maps. Then drops
    the stores of undefined contents (``np.empty`` in a loop body), which only the parallelization needs.
    """

    CATEGORY: str = "Optimization"

    private_large_fills = properties.Property(
        dtype=bool,
        default=False,
        category="Parameters",
        desc="Also convert a loop that refills a problem-sized buffer, with a private heap copy per iteration.",
    )

    def __init__(self, validate_all: bool = False, private_large_fills: bool = False):
        super().__init__([SimplifyPass(validate_all=validate_all), ParallelizeLoops()])
        self.validate_subpasses = validate_all
        self.private_large_fills = private_large_fills

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> dict[str, Any] | None:
        with private_large_fills(self.private_large_fills):
            results = super().apply_pass(sdfg, pipeline_results) or {}
        dropped = DropUndefinedStores().apply_pass(sdfg, {})
        if dropped:
            results[DropUndefinedStores.__name__] = dropped
            simplify = next(p for p in self.passes if isinstance(p, SimplifyPass))
            simplify.apply_pass(sdfg, {})
        return results or None
