# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Under one OpenMP team, a worksharing loop outlined into a nested function may not put a scalar that function binds
by reference (``double& x``) into a ``reduction`` clause: clang refuses it ("reduction variable must be shared"),
gcc accepts it. TSVC ``s118`` after canonicalize had ``#pragma omp for simd reduction(+:_priv_a_0_0)`` on such a
reference. The clause reduces it as the one element of a local pointer bound to it (``__rr_..[0:1]``), which both
compilers accept, and not by one atomic per iteration (lanczos_reorth's dot products ran 50x slower). The value check
is ``tests/canonicalize/s118_duplicate_block_names_test.py``, which clang now compiles."""

import re

import numpy as np

import dace
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import finalize_for_target
from tests.corpus.tsvc import tsvc as TS

FUNCTION = re.compile(r"^(?:inline |static |DACE_EXPORTED )*void (\w+)\(([^)]*)\)\s*\{", re.MULTILINE)


def reductions_on_references(code: str) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """``(function, name)`` for every ``reduction`` clause naming a by-reference parameter of its function, and for
    every atomic update of one."""
    found, atomics = [], []
    heads = list(FUNCTION.finditer(code))
    for index, head in enumerate(heads):
        body = code[head.end() : heads[index + 1].start() if index + 1 < len(heads) else len(code)]
        references = {m.group(1) for m in re.finditer(r"&\s*(\w+)\s*(?:,|$)", head.group(2))}
        for clause in re.finditer(r"reduction\([^:]+:([^)]*)\)", body):
            found += [(head.group(1), n.strip()) for n in clause.group(1).split(",") if n.strip() in references]
        atomics += [
            (head.group(1), m.group(1))
            for m in re.finditer(r"reduce_atomic\(&(\w+),", body)
            if m.group(1) in references
        ]
    return found, atomics


def s118() -> dace.SDFG:
    kernel = TS.collect(name="s118_d_single")[0]
    sdfg = TS.to_sdfg(kernel, tag="s118_team_reference", simplify=True)
    canonicalize(sdfg, target="cpu", validate=True)
    return finalize_for_target(sdfg, "cpu")


def test_a_team_loop_reduces_no_reference_parameter():
    sdfg = s118()
    code = sdfg.generate_code()[0].clean_code
    assert "#pragma omp for" in code, "s118 no longer outlines a worksharing loop under one team"
    assert reductions_on_references(code) == ([], [])
    assert re.search(r"reduction\(\+:__rr_\w+\[0:1\]\)", code), "the reference is no longer reduced by a clause"


def two_sums_into_one_reference() -> dace.SDFG:
    """``total`` is the sum of ``A``'s two halves, each half a worksharing map of a nested SDFG inside one team."""
    body = dace.SDFG("body")
    sdfg = dace.SDFG("two_sums_into_one_reference")
    for owner in (sdfg, body):
        owner.add_array("A", ["N"], dace.float64)
    body.add_scalar("total", dace.float64)
    sdfg.add_array("out", [1], dace.float64)
    sdfg.add_scalar("total", dace.float64, transient=True)
    state = body.add_state()
    held = None
    for label, begin, end in (("low", "0", "N // 2"), ("high", "N // 2", "N")):
        entry, exit = state.add_map(label, dict(k=f"{begin}:{end}"), schedule=dace.ScheduleType.CPU_Multicore)
        same = state.add_tasklet(label, {"a"}, {"o"}, "o = a")
        state.add_memlet_path(state.add_read("A"), entry, same, dst_conn="a", memlet=dace.Memlet("A[k]"))
        body.add_scalar(f"term_{label}", dace.float64, transient=True)
        term = state.add_access(f"term_{label}")
        state.add_edge(same, "o", term, None, dace.Memlet(f"term_{label}[0]"))
        if held is not None:
            state.add_nedge(held, entry, dace.Memlet())
        held = state.add_access("total")
        into_total = dace.Memlet("total[0]", wcr="lambda a, b: a + b", other_subset="0")
        state.add_memlet_path(term, exit, held, memlet=into_total)
    top = sdfg.add_state()
    team, team_exit = top.add_map("team", dict(t="0:1"), schedule=dace.ScheduleType.CPU_Persistent)
    nest = top.add_nested_sdfg(body, {"A"}, {"total"}, {"N": "N"})
    top.add_memlet_path(top.add_read("A"), team, nest, dst_conn="A", memlet=dace.Memlet("A[0:N]"))
    into_total = dace.Memlet("total[0]")
    nest.no_inline = True
    total = top.add_access("total")
    top.add_memlet_path(nest, team_exit, total, src_conn="total", memlet=into_total)
    top.add_edge(total, None, top.add_write("out"), None, dace.Memlet("total[0]", other_subset="0"))
    sdfg.validate()
    return sdfg


def test_two_team_loops_reducing_one_reference_declare_their_pointers_apart():
    # Reproducer: gmres vectorized, "redeclaration of __rr_17___lq_sum" for the main and remainder maps of one sum
    sdfg = two_sums_into_one_reference()
    A = np.random.default_rng(0).random(4099)
    out = np.zeros(1)
    sdfg(A=A, out=out, N=A.size)
    np.testing.assert_allclose(out[0], A.sum(), rtol=1e-12)


if __name__ == "__main__":
    test_a_team_loop_reduces_no_reference_parameter()
