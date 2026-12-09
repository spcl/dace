# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""How much parallelism canonicalization proves per kernel, pinned so that a drop fails.

Wall-clock timings are flaky in CI, so the quality of a canonicalization is pinned as counts that the same SDFG and
``PYTHONHASHSEED`` always reproduce, read from ``canonicalize(stats=...)`` (:mod:`canon_stats`) and the final graph:

* ``parallel``: loops proved parallel (a map, a guarded parallel version, or a wavefront) or lifted into a library
  node.
* ``sequential``: loops left as loops, proved sequential or not decided.
* ``ordering``: ordering constraints left in the graph: empty memlets and token accesses.
* ``seconds``: the canonicalization time, checked only against a loose bound (:func:`time_bound`).

A case fails when ``parallel`` falls below its pin, or ``sequential`` or ``ordering`` rises above it. An improvement
passes; rerun ``python tests/canonicalize/canon_quality_test.py --pin`` to raise the pins. The corpus is the
focus-40 kernels of :mod:`canonicalize_focus40_parallel_form_test`, which pins their final form and numerics.
"""

import json
import pathlib
import sys
import time

import pytest

import dace
from dace import data as dt
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from tests.corpus.tsvc import tsvc
from tests.corpus.tsvc_2_5 import tsvc_2_5

#: The recipe settings of the focus-40 form test.
PEEL_LIMIT = 4
UNROLL_LIMIT = 4
TSVC_SUFFIX = "_d_single"
PINS = pathlib.Path(__file__).with_name("canon_quality_pins.json")
PARALLEL_CLASSES = ("parallel", "guarded", "wavefront")


def canonical_stats(name: str) -> tuple[dace.SDFG, dict, float]:
    """A fresh SDFG for ``name``, canonicalized for the CPU, its stats record, and the seconds it took."""
    stats: dict = {}
    start = time.perf_counter()
    if name.endswith(TSVC_SUFFIX):
        sdfg = tsvc.to_sdfg(tsvc.collect(name=name)[0], "quality", simplify=True)
        canonicalize(sdfg, target="cpu", validate=True, peel_limit=PEEL_LIMIT, stats=stats)
    else:
        program = next(p for p in tsvc_2_5.collect() if p.f.__name__ == name)
        sdfg = program.to_sdfg(simplify=True)
        canonicalize(sdfg, target="cpu", validate=True, peel_limit=PEEL_LIMIT, unroll_limit=UNROLL_LIMIT, stats=stats)
    return sdfg, stats, time.perf_counter() - start


def ordering_constraints(sdfg: dace.SDFG) -> int:
    """Empty memlets and token accesses in every state, nested SDFGs included."""
    count = 0
    for state in (state for sub in sdfg.all_sdfgs_recursive() for state in sub.states()):
        arrays = state.sdfg.arrays
        count += sum(1 for edge in state.edges() if edge.data.is_empty())
        count += sum(1 for node in state.data_nodes() if isinstance(arrays.get(node.data), dt.NonMaterial))
    return count


def quality(name: str) -> dict:
    """The pinned measures of ``name``."""
    sdfg, stats, seconds = canonical_stats(name)
    classes = stats["classes"]
    lifted = sum(count for outcome, count in stats["outcomes"].items() if outcome.startswith("lift:"))
    return {
        "parallel": sum(classes.get(c, 0) for c in PARALLEL_CLASSES) + lifted,
        "sequential": classes.get("sequential", 0) + classes.get("unknown", 0),
        "ordering": ordering_constraints(sdfg),
        "seconds": round(seconds, 2),
    }


def time_bound(pinned_seconds: float) -> float:
    """Loose: catches a pass that turns quadratic, not machine noise."""
    return max(60.0, 5 * pinned_seconds)


def pins() -> dict[str, dict]:
    return json.loads(PINS.read_text())


@pytest.mark.parametrize("name", sorted(pins()))
def test_canonicalization_keeps_its_parallelism(name: str):
    pinned = pins()[name]
    measured = quality(name)
    assert measured["parallel"] >= pinned["parallel"], (name, measured, pinned)
    assert measured["sequential"] <= pinned["sequential"], (name, measured, pinned)
    assert measured["ordering"] <= pinned["ordering"], (name, measured, pinned)
    assert measured["seconds"] <= time_bound(pinned["seconds"]), (name, measured, pinned)


def pin_all(names: list[str]) -> None:
    """Measure ``names`` and write the pins file."""
    PINS.write_text(json.dumps({name: quality(name) for name in sorted(names)}, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--pin"]:
        pin_all(sys.argv[2:])
    else:
        for kernel in sorted(pins()):
            test_canonicalization_keeps_its_parallelism(kernel)
