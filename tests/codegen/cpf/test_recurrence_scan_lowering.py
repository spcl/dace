# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Every scan the host lowering can emit renders without the runtime: the second-order and the linear-fractional
recurrence, and a max scan whose integer element type is spelled ``int64_t``. The runtime runs a recurrence in
blocks and CPF renders one sequential loop, which its comments must say."""

import copy
import re

import numpy as np
import pytest

import dace
from dace.codegen import cpf
from dace.libraries.standard.nodes.scan import Scan, ScanOp
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import finalize_for_target
from tests.codegen.cpf.conftest import build_standalone, call_standalone

N = dace.symbol("N", dace.int64)


@dace.program
def second_order(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N]):
    for i in range(2, a.shape[0]):
        a[i] = a[i] + a[i - 1] * b[i] + a[i - 2] * c[i]


@dace.program
def linear_fractional(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N]):
    for i in range(1, a.shape[0]):
        a[i] = c[i] / (b[i] - a[i - 1] * c[i])


@dace.program
def last_written(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N]):
    s = 0.0
    for i in range(a.shape[0]):
        if a[i] > 0.5:
            s = b[i] * b[i]
        c[i] = s * a[i] + 1.0


@pytest.mark.parametrize("language", ["c", "c++"])
@pytest.mark.parametrize(
    "program,op",
    [(second_order, ScanOp.LINEAR2), (linear_fractional, ScanOp.MOEBIUS), (last_written, ScanOp.MAX)],
    ids=["second_order", "linear_fractional", "last_written"],
)
def test_a_scan_renders_without_the_runtime_and_computes_what_the_loop_computes(program, op, language):
    sdfg = program.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    finalize_for_target(sdfg, "cpu")
    assert op in [node.op for node, _ in sdfg.all_nodes_recursive() if isinstance(node, Scan)]
    sdfg.name = f"cpf_scan_{op.name.lower()}_{'c' if language == 'c' else 'cpp'}"
    rendering = cpf.render(sdfg, language=language)
    unit = build_standalone(rendering.code, sdfg.name, language=language)
    runtime = copy.deepcopy(sdfg)
    runtime.name = f"{sdfg.name}_runtime"
    for node, _ in runtime.all_nodes_recursive():
        if isinstance(node, Scan):
            node.implementation = "CPU"
    compiled = runtime.compile()

    rng = np.random.default_rng(5)
    # Scans over none, one and two elements first: element 0 and 1 of a recurrence read the seeds
    seeds = 2 if op is ScanOp.LINEAR2 else 1
    for size in (seeds, seeds + 1, seeds + 2, 700):
        arrays = {"a": rng.random(size), "b": rng.random(size) + 2.0, "c": rng.random(size) * 0.4}
        expected = {name: array.copy() for name, array in arrays.items()}
        entry = {name: array.copy() for name, array in arrays.items()}
        program.f(**expected)
        compiled(**entry, N=size)
        call_standalone(unit, rendering.sdfg, {**arrays, "N": size})
        for name, array in arrays.items():
            np.testing.assert_allclose(array, expected[name], rtol=1e-12, err_msg=f"{name} at N = {size}")
            np.testing.assert_allclose(array, entry[name], rtol=1e-12, err_msg=f"{name}, runtime at N = {size}")


@dace.program
def first_order(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N]):
    for i in range(1, N):
        a[i] = a[i] + a[i - 1] * b[i]


@pytest.mark.parametrize(
    "program", [first_order, second_order, linear_fractional], ids=lambda program: program.f.__name__
)
def test_the_comments_call_a_recurrence_loop_sequential(program):
    sdfg = program.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    finalize_for_target(sdfg, "cpu")

    code = cpf.render(sdfg, language="c").code

    assert "// sequential -- scan" in code
    assert "parallel -- scan" not in code
    assert "the passes are parallel" not in code
    assert re.search(r"^// {3}sequential: scan, scan: ", code, re.MULTILINE), "the summary lists the scan"
