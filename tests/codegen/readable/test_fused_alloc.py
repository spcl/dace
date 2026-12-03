# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Fused heap definitions of the readable CPU generator: ``double* __restrict__ T = dace::aligned_new_array...``
instead of a declaration and an assignment. Not fused when the pointer lives in the state struct (Persistent);
``may_alias`` drops ``__restrict__``; a heap array written at runtime is never pointee-``const``."""

import re

import numpy as np
import pytest

import dace
from dace.transformation.passes.promote_constant_transients import PromoteConstantTransients
from tests.codegen.readable.common import EXPERIMENTAL, LEGACY, code_for, pipeline_sdfg, run_variant

N = dace.symbol("N")
ALIGNED_NEW = r"dace::aligned_new_array<double>\("
SPLIT_DECL = r"double\s*\*\s*T\s*;"
ASSIGNMENT = r"(?<![\w>])T\s*=\s*" + ALIGNED_NEW


def heap_sdfg(name, lifetime=dace.AllocationLifetime.Scope, may_alias=False):
    sdfg = pipeline_sdfg(name, [N], dict(i="0:N"), "i", storage=dace.StorageType.CPU_Heap, lifetime=lifetime)
    sdfg.arrays["T"].may_alias = may_alias
    return sdfg


def write_once_heap_sdfg(name):
    """``s[0] = A[0] * 2`` into a heap array of constant extent, then ``B[i] = A[i] + s[0]``."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    sdfg.add_transient("s", [2], dace.float64, storage=dace.StorageType.CPU_Heap)
    state = sdfg.add_state("main")
    tasklet = state.add_tasklet("setc", {"a"}, {"o"}, "o = a * 2.0")
    s = state.add_access("s")
    state.add_edge(state.add_access("A"), None, tasklet, "a", dace.Memlet("A[0]"))
    state.add_edge(tasklet, "o", s, None, dace.Memlet("s[0]"))
    entry, exit_node = state.add_map("m", dict(i="0:N"))
    add = state.add_tasklet("add", {"a", "sc"}, {"o"}, "o = a + sc")
    state.add_memlet_path(state.add_access("A"), entry, add, dst_conn="a", memlet=dace.Memlet("A[i]"))
    state.add_memlet_path(s, entry, add, dst_conn="sc", memlet=dace.Memlet("s[0]"))
    state.add_memlet_path(add, exit_node, state.add_access("B"), src_conn="o", memlet=dace.Memlet("B[i]"))
    sdfg.validate()
    return sdfg


@pytest.mark.parametrize(
    "case, implementation, kwargs, present, absent",
    [
        ("fused", EXPERIMENTAL, {}, r"double\*\s+__restrict__\s+T\s*=\s*" + ALIGNED_NEW, SPLIT_DECL),
        ("legacy", LEGACY, {}, SPLIT_DECL + r"[\s\S]*" + ASSIGNMENT, r"__restrict__\s+T\b"),
        # A state-struct member is not fused
        (
            "persistent",
            EXPERIMENTAL,
            dict(lifetime=dace.AllocationLifetime.Persistent),
            r"__state->\w*T\s*=\s*" + ALIGNED_NEW,
            r"double\*\s+__restrict__\s+T\s*=",
        ),
        ("may_alias", EXPERIMENTAL, dict(may_alias=True), r"double\*\s+T\s*=\s*" + ALIGNED_NEW, r"__restrict__\s+T\b"),
    ],
)
def test_heap_definition(case, implementation, kwargs, present, absent):
    code = code_for(lambda name: heap_sdfg(name, **kwargs), f"fused_{case}", implementation)
    assert re.search(present, code) and not re.search(absent, code), code


def test_fused_definition_runs():
    code = code_for(heap_sdfg, "fused_single_allocation")
    assert len(re.findall(ASSIGNMENT, code)) == 1, code
    base = dict(A=np.random.rand(64), B=np.zeros(64), N=64)
    out = run_variant(heap_sdfg, "fused_run", EXPERIMENTAL, base)
    assert np.array_equal(out["B"], (base["A"] + 1.0) * 2.0)


def test_write_once_heap_array_is_fused_and_not_const():
    """A heap array of constant extent is fused, and its pointee is not ``const``."""
    assert PromoteConstantTransients().apply_pass(write_once_heap_sdfg("fused_write_once_pass"), {}) is None
    code = code_for(write_once_heap_sdfg, "fused_write_once")
    assert re.search(r"double\*\s+__restrict__\s+s\s*=\s*" + ALIGNED_NEW + r"(?:s_size\(\)|2), 64\)", code), code
    assert "DACE_ALIGN" not in code
    assert not re.search(r"const\s+double\s*\*[^=]*=\s*new", code), code
    assert re.search(r"s\[[^\]]*\]\s*=", code), code
    base = dict(A=np.random.rand(64), B=np.zeros(64), N=64)
    out = run_variant(write_once_heap_sdfg, "fused_write_once_run", EXPERIMENTAL, base)
    assert np.array_equal(out["B"], base["A"] + base["A"][0] * 2.0)


if __name__ == "__main__":
    test_heap_definition("fused", EXPERIMENTAL, {}, r"double\*\s+__restrict__\s+T\s*=\s*" + ALIGNED_NEW, SPLIT_DECL)
    test_heap_definition("legacy", LEGACY, {}, SPLIT_DECL, r"__restrict__\s+T\b")
    test_heap_definition(
        "persistent",
        EXPERIMENTAL,
        dict(lifetime=dace.AllocationLifetime.Persistent),
        r"__state->\w*T\s*=\s*" + ALIGNED_NEW,
        r"double\*\s+__restrict__\s+T\s*=",
    )
    test_heap_definition(
        "may_alias", EXPERIMENTAL, dict(may_alias=True), r"double\*\s+T\s*=\s*" + ALIGNED_NEW, r"__restrict__\s+T\b"
    )
    test_fused_definition_runs()
    test_write_once_heap_array_is_fused_and_not_const()
