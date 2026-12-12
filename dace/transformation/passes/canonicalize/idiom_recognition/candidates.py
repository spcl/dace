# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The pre-analysis of idiom recognition: one walk that indexes every loop a recognizer may lift.

:class:`IdiomCandidates` is an analysis pass. Its result sits in ``pipeline_results`` under its class name, where
every recognizer reads it through :func:`candidate_loops` instead of walking the program again;
:class:`~dace.transformation.passes.canonicalize.idiom_recognition.recognize.IdiomRecognition` recomputes it only after
a recognizer changed the graph. A recognizer run on its own (a test, another recipe) indexes the program itself.
"""

from typing import Any, NamedTuple

from dace import SDFG
from dace.sdfg.state import ControlFlowRegion, LoopRegion
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.canonicalize.loop_iteration_value import inner_level


class LoopEntry(NamedTuple):
    """One loop: ``owner`` is the SDFG whose ``arrays`` its memlets name (the inner one for a nested SDFG's loop)."""

    loop: LoopRegion
    parent: ControlFlowRegion
    owner: SDFG


def index_loops(sdfg: SDFG) -> list[LoopEntry]:
    """Every loop of ``sdfg`` and its nested SDFGs, outer before inner."""
    return [
        LoopEntry(region, region.parent_graph, owner)
        for owner in sdfg.all_sdfgs_recursive()
        for region in owner.all_control_flow_regions()
        if isinstance(region, LoopRegion)
    ]


class IdiomCandidates(ppl.Pass):
    """Index every loop once for the recognizers (module docstring)."""

    CATEGORY: str = "Analysis"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nothing

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return modified & ppl.Modifies.CFG != ppl.Modifies.Nothing

    def depends_on(self) -> list[type[ppl.Pass] | ppl.Pass]:
        return []

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> list[LoopEntry]:
        return index_loops(sdfg)


def candidate_loops(sdfg: SDFG, pipeline_results: dict[str, Any]) -> list[LoopEntry]:
    """The loops of :class:`IdiomCandidates` when the caller ran it, else a fresh index of ``sdfg``. A recognizer that
    rewrites and then looks again indexes afresh with :func:`index_loops`: the cached list describes the graph before."""
    cached = pipeline_results.get(IdiomCandidates.__name__)
    return cached if cached is not None else index_loops(sdfg)


def outer_loop_candidates(sdfg: SDFG, pipeline_results: dict[str, Any]) -> list[tuple[ControlFlowRegion, LoopRegion]]:
    """Every ``(parent, loop)`` whose ``loop`` directly contains another loop or a map: the outer loop of a nest,
    nested SDFGs included. A map counts once a copy loop it read through is forwarded away (``ForwardValues``)."""
    return [
        (entry.parent, entry.loop)
        for entry in candidate_loops(sdfg, pipeline_results)
        if any(inner_level(block) for block in entry.loop.nodes())
    ]
