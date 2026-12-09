# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Loop fusion: the LoopRegion analogue of MapFusion, for the residual sequential loops left after ``LoopToMap``."""

from typing import Any

from dace import SDFG, properties
from dace.sdfg.state import ControlFlowBlock, ControlFlowRegion, LoopRegion, SDFGState
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.interstate.loop_fusion import LoopFusion
from dace.transformation.passes.canonicalize.guarded_fusion import adjacent_identical


@properties.make_properties
@transformation.explicit_cf_compatible
class FuseLoops(ppl.Pass):
    """Fuse consecutive same-range sequential sibling loops into one loop."""

    CATEGORY: str = "Canonicalization"

    adjacent_only = properties.Property(
        dtype=bool,
        default=False,
        desc="Fuse only one loop split over adjacent ranges (and split accumulators), never two same-range loops.",
    )

    def __init__(self, adjacent_only: bool = False) -> None:
        """Before parallelism derivation the pipeline joins split loops only: a same-range fusion there merges two
        scatters the guard planner versions one nest at a time."""
        super().__init__()
        self.adjacent_only = adjacent_only

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.CFG | ppl.Modifies.States | ppl.Modifies.Nodes | ppl.Modifies.Edges

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self) -> list[type[ppl.Pass] | ppl.Pass]:
        return []

    def apply_pass(self, sdfg: SDFG, _pipeline_results: dict[str, Any]) -> int | None:
        """Fuse every qualifying consecutive-loop pair (same range, or adjacent ranges) in ``sdfg`` and its nested SDFGs, repeating until no pair matches
        (a chain collapses one adjacency per sweep)."""
        fused = 0
        for sd in sdfg.all_sdfgs_recursive():
            changed = True
            while changed:
                changed = False
                for cfg in list(sd.all_control_flow_regions()):
                    if isinstance(cfg, ControlFlowRegion) and self._fuse_one(sd, cfg, self.adjacent_only):
                        fused += 1
                        changed = True
                        break
        return fused or None

    @staticmethod
    def _fuse_one(sdfg: SDFG, cfg: ControlFlowRegion, adjacent_only: bool = False) -> bool:
        """Find and fuse one legal consecutive loop pair (or loop, init state, loop, fold state) inside ``cfg`` via
        ``LoopFusion``."""
        for first in cfg.nodes():
            if not isinstance(first, LoopRegion):
                continue
            out_edges = cfg.out_edges(first)
            if len(out_edges) != 1:
                continue
            second = out_edges[0].dst
            if isinstance(second, SDFGState):
                where = FuseLoops.split_accumulator_match(cfg, first, second)
                if where is not None and LoopFusion.can_be_applied_to(sdfg, expr_index=1, **where):
                    LoopFusion.apply_to(sdfg, expr_index=1, verify=False, annotate=False, save=False, **where)
                    return True
                continue
            if not isinstance(second, LoopRegion) or second is first:
                continue
            if adjacent_only and not adjacent_identical(first, second):
                continue
            if LoopFusion.can_be_applied_to(sdfg, first=first, second=second):
                LoopFusion.apply_to(sdfg, first=first, second=second, verify=False, annotate=False, save=False)
                return True
        return False

    @staticmethod
    def split_accumulator_match(
        cfg: ControlFlowRegion, first: LoopRegion, init_state: SDFGState
    ) -> dict[str, ControlFlowBlock] | None:
        """The pattern nodes of ``first -> init_state -> loop -> state``, or ``None`` where the chain is not that."""
        into_second = cfg.out_edges(init_state)
        if len(into_second) != 1 or not isinstance(into_second[0].dst, LoopRegion):
            return None
        out_edges = cfg.out_edges(into_second[0].dst)
        if len(out_edges) != 1 or not isinstance(out_edges[0].dst, SDFGState):
            return None
        return dict(first=first, init_state=init_state, second=into_second[0].dst, post_state=out_edges[0].dst)


__all__ = ["FuseLoops"]
