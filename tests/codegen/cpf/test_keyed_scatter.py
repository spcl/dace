# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Declared sorted or colored keys schedule an accumulating scatter ``y[key[i]] += e(i)`` without atomics: a segmented
reduction over runs of equal sorted keys, or the colors in order with each color's iterations in parallel. With guards
on, an O(n) check of the declared fact versions the loop and the original loop stays the fallback."""

import numpy as np
import pytest

import dace
from dace import symbolic
from dace.codegen.cpf import render
from dace.libraries.sort.nodes.scatter_conflict_check import ScatterConflictCheck
from dace.sdfg.state import ConditionalBlock
from dace.transformation.passes.canonicalize.finalize import finalize_for_target
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from tests.codegen.cpf.conftest import build_standalone, call_standalone
from tests.codegen.cpf.test_launcher_dynamic_range import run_cuda

N = dace.symbol("N", dtype=dace.int64, positive=True)
M = dace.symbol("M", dtype=dace.int64, positive=True)
ZERO, LAST = symbolic.pystr_to_symbolic(0), symbolic.pystr_to_symbolic("N - 1")
FACTS = {
    "sorted": {"key": [symbolic.DataFact(symbolic.DataFactKind.NONDECREASING, ZERO, LAST)]},
    "colored": {"key": [symbolic.DataFact(symbolic.DataFactKind.COLOR_INJECTIVE, segments="color")]},
    "none": {},
}
COLORS = 4


def scatter(y: dace.float64[M], v: dace.float64[N], key: dace.int64[N], color: dace.int64[N]):
    for i in range(N):
        y[key[i]] = y[key[i]] + v[i] * 2.0


def frontend(kind: str) -> dace.SDFG:
    return dace.program(facts=FACTS[kind])(scatter).to_sdfg(simplify=True)


def inputs(kind: str, holds: bool, n: int = 300, m: int = 40) -> dict[str, np.ndarray]:
    """Inputs where ``kind``'s premise holds, or (``holds`` False) where it fails."""
    rng = np.random.default_rng(7)
    key = rng.integers(0, m, n)
    color = rng.integers(0, COLORS, n)
    if kind == "sorted" and holds:
        key = np.sort(key)
    if kind == "colored" and holds:
        # Color c holds positions c * m .. (c + 1) * m - 1 of a shuffle, each with a key of its own
        order = rng.permutation(n)
        color[order] = np.arange(n) // m
        key[order] = np.concatenate([rng.permutation(m) for block in range(-(-n // m))])[:n]
    return {"y": rng.random(m), "v": rng.random(n), "key": key.astype(np.int64), "color": color.astype(np.int64)}


def expected(arrays: dict[str, np.ndarray]) -> np.ndarray:
    result = arrays["y"].copy()
    np.add.at(result, arrays["key"], 2.0 * arrays["v"])
    return result


def canonical(kind: str, guards: bool) -> dace.SDFG:
    sdfg = frontend(kind)
    sdfg.name = f"cpf_keyed_scatter_{kind}_{int(guards)}"
    with dace.config.set_temporary("optimizer", "canonicalization", "guards", value=guards):
        canonicalize(sdfg, validate=True, validate_all=False, target="cpu")
    return sdfg


def lowered(kind: str, guards: bool) -> tuple[dace.SDFG, str]:
    sdfg = canonical(kind, guards)
    finalize_for_target(sdfg, "cpu", validate=True)
    return sdfg, render(sdfg, language="c", check_compiles=False).code


def run_c(sdfg: dace.SDFG, code: str, arrays: dict[str, np.ndarray]) -> np.ndarray:
    library = build_standalone(code, sdfg.name, language="c")
    n, m = arrays["v"].size, arrays["y"].size
    call_standalone(library, sdfg, {**arrays, "N": n, "M": m})
    return arrays["y"]


# Reproducer (new kind COLOR_INJECTIVE): a coloring must name a color container of the index array's shape
def test_a_coloring_needs_a_color_container_of_the_index_shape():
    sdfg = dace.SDFG("coloring_shapes")
    sdfg.add_array("idx", [N], dace.int64)
    sdfg.add_array("color", [N], dace.int64)
    sdfg.add_array("short", [M], dace.int64)
    sdfg.add_data_assumption("idx", symbolic.DataFact(symbolic.DataFactKind.COLOR_INJECTIVE, segments="color"))
    for wrong in ("short", "missing", None):
        with pytest.raises(symbolic.InconsistentAssumptionsError, match="color container"):
            sdfg.add_data_assumption("idx", symbolic.DataFact(symbolic.DataFactKind.COLOR_INJECTIVE, segments=wrong))


def conditionals(sdfg: dace.SDFG) -> list[ConditionalBlock]:
    return [b for b in sdfg.all_control_flow_blocks() if isinstance(b, ConditionalBlock)]


def checks(sdfg: dace.SDFG) -> list[ScatterConflictCheck]:
    return [pair[0] for pair in sdfg.all_nodes_recursive() if isinstance(pair[0], ScatterConflictCheck)]


def uses(region, prefix: str) -> bool:
    """Whether a state of ``region``, nested SDFGs included, accesses a container whose name starts with ``prefix``."""
    return any(
        isinstance(pair[0], dace.nodes.AccessNode) and pair[0].data.startswith(prefix)
        for state in region.states()
        for pair in state.all_nodes_recursive()
    )


# Reproducer (new rule): an accumulating scatter through undeclared keys keeps its atomic schedule
def test_an_undeclared_key_leaves_the_scatter_alone():
    sdfg = canonical("none", guards=True)
    assert not any(name.startswith("y_addends") for name in sdfg.arrays)


# Reproducer (new guard): a declared sorted key is checked once by a parallel descent count that versions the loop
def test_a_declared_sorted_key_is_checked_by_a_descent_count():
    sdfg = canonical("sorted", guards=True)
    versions = [c for c in conditionals(sdfg) if "key_descents" in c.branches[0][0].as_string]
    assert len(versions) == 1, [c.branches[0][0].as_string for c in conditionals(sdfg)]
    (condition, parallel), (fallback_condition, fallback) = versions[0].branches
    assert condition is not None and fallback_condition is None
    assert uses(parallel, "y_addends") and not uses(fallback, "y_addends")


# Reproducer (new guard): a declared coloring is checked by the tag-array conflict check over (color, key) pairs
def test_a_declared_coloring_is_checked_by_a_conflict_check_on_color_keys():
    sdfg = canonical("colored", guards=True)
    assert len(checks(sdfg)) == 1 and any(name.startswith("key_color_keys") for name in sdfg.arrays)
    assert any("scatter_guard_check" in c.branches[0][0].as_string for c in conditionals(sdfg))


# Reproducer (new rule): with guards off the declared fact is trusted: no check, no fallback loop
@pytest.mark.parametrize("kind", ["sorted", "colored"])
def test_without_guards_the_declared_fact_is_trusted(kind: str):
    sdfg = canonical(kind, guards=False)
    assert any(name.startswith("y_addends") for name in sdfg.arrays)
    assert not checks(sdfg) and not any(name.startswith("key_descents") for name in sdfg.symbols)


# Reproducer (new schedule): the CPU CPF adds the scratch array into y without atomics and matches np.add.at, on
# inputs where the premise holds (parallel arm) and where it fails (the fallback)
@pytest.mark.parametrize("kind", ["sorted", "colored"])
def test_the_keyed_schedule_computes_what_numpy_computes(kind: str):
    sdfg, code = lowered(kind, guards=True)
    hint = "segmented reduction" if kind == "sorted" else "parallel per color"
    assert hint in code, code
    for holds in (True, False):
        arrays = inputs(kind, holds)
        assert np.allclose(run_c(sdfg, code, arrays), expected(inputs(kind, holds)))
    # A coloring that is injective per color but uses a negative color fails the guard: the fallback runs
    arrays = inputs(kind, True)
    arrays["color"] -= 1
    reference = expected(arrays)
    assert np.allclose(run_c(sdfg, code, arrays), reference)


# Reproducer (new schedule): the trusted form needs no check and matches np.add.at where the premise holds
@pytest.mark.parametrize("kind", ["sorted", "colored"])
def test_the_trusted_keyed_schedule_computes_what_numpy_computes(kind: str):
    sdfg, code = lowered(kind, guards=False)
    assert "key_descents" not in code and "conflict" not in code, code
    arrays = inputs(kind, True)
    assert np.allclose(run_c(sdfg, code, arrays), expected(inputs(kind, True)))


# Reproducer (new schedule): the CUDA CPF of both kinds matches np.add.at where the premise holds and where it fails
@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["sorted", "colored"])
def test_the_keyed_schedule_on_the_gpu_computes_what_numpy_computes(kind: str):
    for holds in (True, False):
        arrays = inputs(kind, holds)
        got = run_cuda(
            dace.program(facts=FACTS[kind])(scatter),
            f"cpf_cuda_keyed_{kind}_{int(holds)}",
            arrays,
            N=arrays["v"].size,
            M=arrays["y"].size,
        )
        assert np.allclose(got["y"], expected(arrays))


if __name__ == "__main__":
    test_a_coloring_needs_a_color_container_of_the_index_shape()
    test_an_undeclared_key_leaves_the_scatter_alone()
    test_a_declared_sorted_key_is_checked_by_a_descent_count()
    test_a_declared_coloring_is_checked_by_a_conflict_check_on_color_keys()
    test_without_guards_the_declared_fact_is_trusted("sorted")
    test_without_guards_the_declared_fact_is_trusted("colored")
    test_the_keyed_schedule_computes_what_numpy_computes("sorted")
    test_the_keyed_schedule_computes_what_numpy_computes("colored")
    test_the_trusted_keyed_schedule_computes_what_numpy_computes("sorted")
    test_the_trusted_keyed_schedule_computes_what_numpy_computes("colored")
    test_the_keyed_schedule_on_the_gpu_computes_what_numpy_computes("sorted")
    test_the_keyed_schedule_on_the_gpu_computes_what_numpy_computes("colored")
