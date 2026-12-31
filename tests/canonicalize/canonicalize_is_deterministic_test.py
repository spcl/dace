# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Two runs of one program give the same SDFG, whatever Python hashes strings and objects to.

A plain ``set`` of names iterates in the order of the string hash, which changes with every run, and a set of nodes,
edges or states in the order of their addresses. A pass that adds to the graph in such an order gives another SDFG, and
so other generated code, for the same program. Each run below is a process with its own hash seed and its own object hash.
"""

import os
import subprocess
import sys
import tempfile

import pytest

RUN = """
import hashlib, json, sys
from dace.sdfg import graph, nodes, state
from dace.libraries.tileops.dispatch import ISA
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import finalize_for_target
from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeCPUMultiDim, VectorizeConfig
from tests.corpus import corpus_suite

salt = int(sys.argv[1])

def salted(self):
    return (id(self) >> 4) * salt & 0x3FFFFFFFFFFFFFF

def patch(cls):
    if cls.__hash__ is object.__hash__:
        cls.__hash__ = salted
    for sub in cls.__subclasses__():
        patch(sub)

for cls in (nodes.Node, graph.Edge, state.ControlFlowBlock):
    patch(cls)

def content(value):
    if isinstance(value, dict):
        return {k: content(v) for k, v in value.items() if k not in ("guid", "hash", "debuginfo", "transformation_hist")}
    return [content(v) for v in value] if isinstance(value, (list, tuple)) else value

def digest(sdfg):
    return hashlib.sha256(json.dumps(content(sdfg.to_json()), default=str).encode()).hexdigest()

def transform(sdfg):
    canonicalize(sdfg, target="cpu")
    print("canonicalized", digest(sdfg))
    finalize_for_target(sdfg, "cpu")
    print("finalized", digest(sdfg))
    VectorizeCPUMultiDim(VectorizeConfig(widths=(8,), target_isa=ISA.SCALAR)).apply_pass(sdfg, {})
    print("vectorized", digest(sdfg))

corpus_suite.build(corpus_suite.make(sys.argv[2], sys.argv[3]), transform, "deterministic")
"""


@pytest.mark.parametrize("suite,kernel", [("poly", "jacobi_1d"), ("poly", "durbin")])
def test_the_sdfg_does_not_depend_on_the_hashes(suite: str, kernel: str):
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    # The reference of the kernel is compiled: with one folder, each run removes the files of the other
    with tempfile.TemporaryDirectory() as builds:
        runs = [
            subprocess.Popen(
                [sys.executable, "-W", "ignore", "-c", RUN, salt, suite, kernel],
                env={
                    **os.environ,
                    "PYTHONHASHSEED": seed,
                    "PYTHONPATH": root,
                    "DACE_default_build_folder": os.path.join(builds, seed),
                },
                cwd=root,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            for seed, salt in (("0", "7919"), ("1", "104729"))
        ]
        outputs = [run.communicate(timeout=600) for run in runs]
    assert all(run.returncode == 0 for run in runs), outputs
    stages = [[line for line in out.splitlines() if "ized " in line] for out, _ in outputs]
    assert len(stages[0]) == 3
    assert stages[0] == stages[1]


if __name__ == "__main__":
    test_the_sdfg_does_not_depend_on_the_hashes("poly", "jacobi_1d")
    test_the_sdfg_does_not_depend_on_the_hashes("poly", "durbin")
