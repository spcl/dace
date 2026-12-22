# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A guarded scatter through an index array declared ``INJECTIVE`` is owned by the scatter's axis: the guard moves
into that loop, the axis becomes the parallel one, and the other axes sum in each of its iterations without atomics
or a private copy of the target (QE ``addusxx_g``'s ``rhoc[nl[ig]] += ...`` under ``if tvanp[nt]`` and
``if ityp[na] != nt: continue``). Without the fact the index may repeat, and the update keeps its reduction or
atomic."""

import re

import numpy as np

import dace
from dace import symbolic
from dace.codegen.cpf import render
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import finalize_for_target
from tests.codegen.cpf.conftest import build_standalone, call_standalone, render_gpu

N = dace.symbol("N", dtype=dace.int64, positive=True)
M = dace.symbol("M", dtype=dace.int64, positive=True)
K = dace.symbol("K", dtype=dace.int64, positive=True)
T = dace.symbol("T", dtype=dace.int64, positive=True)


def guarded_scatter(
    out: dace.float64[N],
    a: dace.float64[M, K],
    scale: dace.float64[T],
    active: dace.int64[T],
    kind: dace.int64[M],
    row: dace.int64[M],
    perm: dace.int64[K],
):
    for t in range(T):
        if active[t]:
            for j in range(M):
                if kind[j] != t:
                    continue
                r = row[j]
                for i in range(K):
                    out[perm[i]] = out[perm[i]] + a[r, i] * scale[t]


def program(injective: bool):
    facts = {"perm": [symbolic.Premise(symbolic.FactKind.DISTINCT)]} if injective else {}
    return dace.program(facts=facts)(guarded_scatter)


def render_cpu(injective: bool, name: str):
    sdfg = program(injective).to_sdfg(simplify=True)
    sdfg.name = name
    canonicalize(sdfg, validate=True, validate_all=False, target="cpu")
    finalize_for_target(sdfg, "cpu", validate=True)
    return render(sdfg, language="c")


def parallel_loops(code: str) -> list[str]:
    """The loop header under every OpenMP worksharing pragma of ``code``."""
    return re.findall(r"#pragma omp parallel for[^\n]*\n\s*(for \([^\n]*)", code)


def test_an_injective_guarded_scatter_runs_its_scatter_axis_in_parallel_without_reduction():
    rendering = render_cpu(True, "injective_guarded_scatter_cpu")
    code = rendering.code
    assert "atomic" not in code and "reduction(" not in code, code
    (loop,) = parallel_loops(code)
    assert re.search(r"< K\b", loop), "the scatter axis is the parallel one\n" + code
    rng = np.random.default_rng(0)
    n, m, k, t = 50, 7, 40, 3
    a, scale = rng.random((m, k)), rng.random(t)
    active = np.array([1, 0, 1], dtype=np.int64)
    kind = rng.integers(0, t, m).astype(np.int64)
    row = rng.permutation(m).astype(np.int64)
    perm = rng.permutation(n)[:k].astype(np.int64)
    out = rng.random(n)
    expected = out.copy()
    for j in range(m):
        if active[kind[j]]:
            np.add.at(expected, perm, a[row[j]] * scale[kind[j]])
    arguments = {
        "out": out,
        "a": a,
        "scale": scale,
        "active": active,
        "kind": kind,
        "row": row,
        "perm": perm,
        "N": n,
        "M": m,
        "K": k,
        "T": t,
    }
    call_standalone(build_standalone(code, rendering.sdfg.name, language="c"), rendering.sdfg, arguments)
    np.testing.assert_allclose(out, expected, rtol=1e-12)


def sequential_loops_over(code: str, bound: str) -> list[str]:
    """The loops of ``code`` up to ``bound`` that are no dimension of a collapsed ``omp for`` nest."""
    lines = code.splitlines()
    found = []
    for at, line in enumerate(lines):
        if not re.search(rf"for\s*\([^;]*;\s*\w+\s*<\s*{bound}\b", line):
            continue
        above = at - 1
        while above >= 0 and lines[above].strip().startswith("//") and "dimension" not in lines[above]:
            above -= 1
        context = lines[above] if above >= 0 else ""
        if "collapse(" not in context and "nested loops from" not in context:
            found.append(line.strip())
    return found


def test_a_guarded_scatter_through_an_unconstrained_index_keeps_its_reduction():
    rendering = render_cpu(False, "unconstrained_guarded_scatter_cpu")
    code = rendering.code
    assert "atomic" in code or "reduction(" in code, code
    # The scatter axis K joins the perfected parallel nest rather than running sequentially inside M.
    assert not sequential_loops_over(code, "K"), code
    rng = np.random.default_rng(1)
    n, m, k, t = 25, 7, 40, 3
    a, scale = rng.random((m, k)), rng.random(t)
    active = np.array([1, 0, 1], dtype=np.int64)
    kind = rng.integers(0, t, m).astype(np.int64)
    row = rng.permutation(m).astype(np.int64)
    perm = rng.integers(0, n, k, dtype=np.int64)  # duplicates allowed: index is unconstrained
    out = rng.random(n)
    expected = out.copy()
    for j in range(m):
        if active[kind[j]]:
            np.add.at(expected, perm, a[row[j]] * scale[kind[j]])
    arguments = {
        "out": out,
        "a": a,
        "scale": scale,
        "active": active,
        "kind": kind,
        "row": row,
        "perm": perm,
        "N": n,
        "M": m,
        "K": k,
        "T": t,
    }
    call_standalone(build_standalone(code, rendering.sdfg.name, language="c"), rendering.sdfg, arguments)
    np.testing.assert_allclose(out, expected, rtol=1e-12)


def test_an_injective_guarded_scatter_is_owned_by_the_gpu_threads():
    code = render_gpu(program(True), "injective_guarded_scatter_gpu").device_code
    assert "atomic" not in code, code


def test_a_guarded_scatter_through_an_unconstrained_index_keeps_the_gpu_atomic():
    code = render_gpu(program(False), "unconstrained_guarded_scatter_gpu").device_code
    assert "cpf_gpu_atomic" in code, code
    # The scatter axis K must be part of the GPU launch grid, not a sequential loop inside an M-only kernel.
    launches = [line for line in code.splitlines() if "LaunchKernel" in line]
    assert any(re.search(r"\bK\b", line) and re.search(r"\bM\b", line) for line in launches), "\n".join(launches)
    assert not re.search(r"for\s*\([^;]*;\s*\w+\s*<\s*K\b", code), code
