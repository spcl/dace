# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The chunk size of an OpenMP schedule reaches the pragma, and the program compiles and computes."""

import numpy as np

import dace
from dace import dtypes
from dace.sdfg import nodes

N = dace.symbol("N", dtype=dace.int64)


@dace.program
def scale(a: dace.float64[N], b: dace.float64[N]):
    for i in dace.map[0:N]:
        b[i] = a[i] * 2.0


def built(chunk, kind=dtypes.OMPScheduleType.Static):
    sdfg = scale.to_sdfg(simplify=True)
    touched = 0
    for state in sdfg.states():
        for node in state.nodes():
            if isinstance(node, nodes.MapEntry):
                node.map.schedule = dtypes.ScheduleType.CPU_Multicore(schedule=kind, chunk_size=chunk)
                touched += 1
    assert touched, "no map to schedule"
    return sdfg


def code_of(sdfg):
    return "\n".join(obj.clean_code for obj in sdfg.generate_code())


def runs_correctly(sdfg, n=257):
    rng = np.random.default_rng(5)
    a = rng.random(n)
    b = np.zeros(n)
    sdfg(a=a, b=b, N=n)
    assert np.allclose(b, a * 2.0), "the scheduled kernel computed the wrong answer"


def test_a_constant_chunk_still_works():
    sdfg = built(4)
    assert "schedule(static, 4)" in code_of(sdfg)
    runs_correctly(sdfg)


def test_zero_emits_no_chunk_clause():
    """0 is the sentinel for "no chunk", not a chunk of size zero -- which OpenMP rejects."""
    code = code_of(built(0))
    assert "schedule(static)" in code
    assert "schedule(static," not in code


if __name__ == "__main__":
    test_a_constant_chunk_still_works()
    test_zero_emits_no_chunk_clause()
