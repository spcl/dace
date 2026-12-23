# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``Parallelize``: lift every loop that parallelizes, then skew the nests refused on a carried dependence."""

from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.analysis import canon_stats
from dace.transformation.passes.parallelization.parallelize_loops import ParallelizeLoops
from dace.transformation.passes.parallelization.wavefront.skew import WavefrontSkew


class Parallelize(ppl.Pipeline):
    """:class:`ParallelizeLoops`, then :class:`~.wavefront.skew.WavefrontSkew` on the loops it refused, which it leaves
    in the pipeline results (:data:`~.parallelize_loops.REFUSALS`).

    :param target: ``"cpu"`` or ``"gpu"``, for the wavefront tiling.
    :param wavefront: Skew the nests refused on a carried dependence. Off, they stay sequential loops.
    """

    CATEGORY: str = "Optimization Preparation"

    def __init__(self, target: str = "cpu", wavefront: bool = True):
        passes: list[ppl.Pass] = [ParallelizeLoops(propagate=False)]
        if wavefront:
            passes.append(WavefrontSkew(target=target))
        super().__init__(passes)

    def apply_pass(self, sdfg, pipeline_results):
        """Run the passes on results of their own: the refusals are of this run's sweep."""
        return super().apply_pass(sdfg, {})

    def apply_subpass(self, sdfg, p, state):
        """Run ``p`` as the stage the canonicalization statistics attribute its loops to."""
        with canon_stats.nested_unit(sdfg, p):
            return super().apply_subpass(sdfg, p, state)
