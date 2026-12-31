# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The pre-analysis of idiom recognition: one walk that indexes every loop a recognizer may lift.

:func:`index_loops` is the walk. Its result sits in ``pipeline_results`` under ``index_loops.__name__``, where
every recognizer reads it through :func:`candidate_loops` instead of walking the program again;
:class:`~dace.transformation.passes.canonicalize.idiom_recognition.recognize.IdiomRecognition` recomputes it only after
a recognizer changed the graph. A recognizer run on its own (a test, another recipe) indexes the program itself.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from typing import TYPE_CHECKING, Any, NamedTuple, TypeVar

from dace import SDFG
from dace.sdfg.sdfg import memoize_facts
from dace.sdfg.state import ControlFlowRegion, LoopRegion
from dace.transformation.passes.canonicalize.loop_iteration_value import inner_level

if TYPE_CHECKING:
    from dace.transformation.passes.canonicalize.idiom_recognition.carried import Carried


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


def candidate_loops(sdfg: SDFG, pipeline_results: dict[str, Any]) -> list[LoopEntry]:
    """The loops indexed under ``index_loops.__name__``, else a fresh index; a rewrite re-indexes afresh."""
    cached = pipeline_results.get(index_loops.__name__)
    return cached if cached is not None else index_loops(sdfg)


def selected_loop_candidates(entries: Iterable[LoopEntry], only: list[LoopRegion] | None) -> Iterator[LoopEntry]:
    """The candidate entries with loop variables, restricted to ``only`` by object identity when it is given."""
    selected = None if only is None else {id(loop) for loop in only}
    return (entry for entry in entries if entry.loop.loop_variable and (selected is None or id(entry.loop) in selected))


RowT = TypeVar("RowT")


def plan_rows(
    sdfg: SDFG,
    pipeline_results: dict[str, Any],
    classify: Callable[[Carried, set[str]], RowT | None],
) -> list[tuple[LoopRegion, Carried, RowT]]:
    """Classify each loop's carried values, passing the other carried container names to ``classify``."""
    # Avoid import cycle: carried imports this module's loop index.
    from dace.transformation.passes.canonicalize.idiom_recognition.carried import carried_values

    planned: list[tuple[LoopRegion, Carried, RowT]] = []
    with memoize_facts(sdfg):
        for entry in candidate_loops(sdfg, pipeline_results):
            loop = entry.loop
            if not loop.loop_variable:
                continue
            values = carried_values(loop)
            siblings = {value.container for value in values}
            for value in values:
                row = classify(value, siblings - {value.container})
                if row is not None:
                    planned.append((loop, value, row))
    return planned


def outer_loop_candidates(sdfg: SDFG, pipeline_results: dict[str, Any]) -> list[tuple[ControlFlowRegion, LoopRegion]]:
    """Every ``(parent, loop)`` whose ``loop`` directly contains another loop or a map: the outer loop of a nest,
    nested SDFGs included. A map counts once a copy loop it read through is forwarded away (``ForwardValues``)."""
    return [
        (entry.parent, entry.loop)
        for entry in candidate_loops(sdfg, pipeline_results)
        if any(inner_level(block) for block in entry.loop.nodes())
    ]
