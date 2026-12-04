# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Under one OpenMP team, a worksharing loop outlined into a nested function may not put a scalar that function binds
by reference (``double& x``) into a ``reduction`` clause: clang refuses it ("reduction variable must be shared"),
gcc accepts it. TSVC ``s118`` after canonicalize had ``#pragma omp for simd reduction(+:_priv_a_0_0)`` on such a
reference; the scalar now keeps the atomic update, which both compilers accept. The value check is
``tests/canonicalize/s118_duplicate_block_names_test.py``, which clang now compiles."""

import re

import dace
from dace.transformation.passes.canonicalize.finalize import finalize_for_target
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from tests.corpus.measure_parallelization import cpu_params
from tests.corpus.tsvc import tsvc as TS

FUNCTION = re.compile(r"^(?:inline |static |DACE_EXPORTED )*void (\w+)\(([^)]*)\)\s*\{", re.MULTILINE)


def reductions_on_references(code: str) -> list[tuple[str, str]]:
    """``(function, name)`` for every ``reduction`` clause naming a by-reference parameter of its function."""
    found = []
    heads = list(FUNCTION.finditer(code))
    for index, head in enumerate(heads):
        body = code[head.end() : heads[index + 1].start() if index + 1 < len(heads) else len(code)]
        references = {m.group(1) for m in re.finditer(r"&\s*(\w+)\s*(?:,|$)", head.group(2))}
        for clause in re.finditer(r"reduction\([^:]+:([^)]*)\)", body):
            found += [(head.group(1), n.strip()) for n in clause.group(1).split(",") if n.strip() in references]
    return found


def s118() -> dace.SDFG:
    kernel = TS.collect(name="s118_d_single")[0]
    sdfg = TS.to_sdfg(kernel, tag="s118_team_reference", simplify=True)
    canonicalize(sdfg, validate=True, validate_all=False, **cpu_params(4))
    return finalize_for_target(sdfg, "cpu")


def test_a_team_loop_reduces_no_reference_parameter():
    sdfg = s118()
    code = sdfg.generate_code()[0].clean_code
    assert "#pragma omp for" in code, "s118 no longer outlines a worksharing loop under one team"
    assert reductions_on_references(code) == []


if __name__ == "__main__":
    test_a_team_loop_reduces_no_reference_parameter()
