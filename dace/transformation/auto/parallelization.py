# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Auto-optimization passes that find parallelism and restructure maps and loops."""

from dataclasses import dataclass

from dace import properties
from dace.transformation import transformation
from dace.transformation.auto.repetition import AlternatingPipeline, RepeatedTransformationPass
from dace.transformation.dataflow import MapCollapse, TrivialMapElimination
from dace.transformation.interstate import LoopToMap, MoveLoopIntoMap
from dace.transformation.passes.simplify import SimplifyPass


@properties.make_properties
@transformation.explicit_cf_compatible
class EliminateTrivialMaps(RepeatedTransformationPass):
    """Removes maps with a single iteration."""

    CATEGORY: str = "Optimization"
    TRANSFORMATION = TrivialMapElimination


@properties.make_properties
@transformation.explicit_cf_compatible
class ParallelizeLoops(RepeatedTransformationPass):
    """Converts loops with independent iterations to maps."""

    CATEGORY: str = "Optimization"
    TRANSFORMATION = LoopToMap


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
    """Alternates between simplification and loop parallelization until no more loops can be converted to maps."""

    CATEGORY: str = "Optimization"

    def __init__(self, validate_all: bool = False):
        super().__init__([SimplifyPass(validate_all=validate_all), ParallelizeLoops(validate_all=validate_all)])
