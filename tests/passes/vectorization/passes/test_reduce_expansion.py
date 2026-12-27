# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""RV-1b-alpha: the ``"vectorized"`` Reduce implementation + dispatcher.

The vectorization pipeline lifts recognised accumulators into a
standard ``Reduce`` node with ``implementation='vectorized'``.
``ExpandReduceVectorized`` is a schedule-aware dispatcher: Sequential /
Default fold via the (currently delegated) sequential path,
CPU_Multicore via the OpenMP reduction, and any other schedule or a
non-associative / custom reduction operator must raise (loud failure,
no silent fallback). These tests pin the registration, the
numerically-correct expand+compile for the two supported schedules,
and the loud raises.
"""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

import dace

# Importing the pass that emits vectorized Reduce nodes registers their implementation.
import dace.transformation.passes.vectorization.lift_map_reduction  # noqa: F401
from dace import dtypes
from dace.codegen import cpf
from dace.libraries.standard.nodes.reduce import Reduce
from dace.transformation.passes.vectorization.reduce_expansion import (
    ExpandReduceVectorized,
)

N = dace.symbol("N")


def test_vectorized_implementation_is_registered():
    assert Reduce.implementations.get("vectorized") is ExpandReduceVectorized
    assert ExpandReduceVectorized._match_node is Reduce


def test_package_import_registers_vectorized_reduce_without_lift_pass():
    """Fresh interpreter: package import alone registers the expansion; registration is process-global, so only a subprocess proves the import path."""
    script = textwrap.dedent(
        """\
        import sys
        import dace
        import dace.transformation.passes.vectorization
        assert 'dace.transformation.passes.vectorization.lift_map_reduction' not in sys.modules
        from dace import dtypes
        from dace.libraries.standard.nodes.reduce import Reduce
        assert 'vectorized' in Reduce.implementations, sorted(Reduce.implementations)
        N = dace.symbol('N')
        sdfg = dace.SDFG('vecred_package_import')
        sdfg.add_array('A', [N], dace.float64)
        sdfg.add_array('out', [1], dace.float64)
        st = sdfg.add_state()
        rnode = Reduce('reduce_sum', wcr='lambda a, b: a + b', axes=[0], identity=0.0)
        rnode.implementation = 'vectorized'
        rnode.schedule = dtypes.ScheduleType.Sequential
        st.add_node(rnode)
        st.add_edge(st.add_read('A'), None, rnode, '_in', dace.Memlet('A[0:N]'))
        st.add_edge(rnode, '_out', st.add_write('out'), None, dace.Memlet('out[0]'))
        sdfg.expand_library_nodes()
        assert not any(isinstance(n, Reduce) for n, _ in sdfg.all_nodes_recursive())
        codes = [n.code.as_string for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.Tasklet)]
        assert any('horizontal_fold<8>(' in c for c in codes), codes
        """
    )
    repo_root = str(Path(__file__).resolve().parents[4])
    env = dict(os.environ)
    env["PYTHONHASHSEED"] = "0"
    env["PYTHONPATH"] = repo_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    result = subprocess.run([sys.executable, "-c", script], cwd=repo_root, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def _sum_sdfg(schedule):
    """A[N] -> scalar sum via a Reduce node with implementation='vectorized'."""
    sdfg = dace.SDFG(f"vecred_{schedule.name}")
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("out", [1], dace.float64)
    st = sdfg.add_state()
    rnode = Reduce("reduce_sum", wcr="lambda a, b: a + b", axes=[0], identity=0.0)
    rnode.implementation = "vectorized"
    rnode.schedule = schedule
    st.add_node(rnode)
    st.add_edge(st.add_read("A"), None, rnode, "_in", dace.Memlet("A[0:N]"))
    st.add_edge(rnode, "_out", st.add_write("out"), None, dace.Memlet("out[0]"))
    return sdfg


@pytest.mark.parametrize(
    "schedule",
    [
        dtypes.ScheduleType.Sequential,
        dtypes.ScheduleType.Default,
        dtypes.ScheduleType.CPU_Multicore,
    ],
)
def test_vectorized_reduce_expands_and_is_numerically_correct(schedule):
    rng = np.random.default_rng(42)
    sdfg = _sum_sdfg(schedule)
    sdfg.expand_library_nodes()
    assert not any(isinstance(n, Reduce) for n, _ in sdfg.all_nodes_recursive())
    a = rng.random(64).astype(np.float64)
    out = np.zeros(1, dtype=np.float64)
    sdfg(A=a, out=out, N=64)
    assert np.allclose(out[0], a.sum(), atol=1e-12), f"{out[0]} vs {a.sum()}"


def test_unsupported_schedule_raises():
    sdfg = _sum_sdfg(dtypes.ScheduleType.GPU_Device)
    rnode = next(n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, Reduce))
    state = next(s for s in sdfg.states() if rnode in s.nodes())
    with pytest.raises(NotImplementedError, match="not supported in the CPU"):
        ExpandReduceVectorized.expansion(rnode, state, sdfg)


def test_unsupported_reduction_operator_raises():
    sdfg = dace.SDFG("vecred_custom")
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("out", [1], dace.float64)
    st = sdfg.add_state()
    # A non-associative / custom reduction (no horizontal-reduce identity).
    rnode = Reduce("reduce_custom", wcr="lambda a, b: a - b", axes=[0])
    rnode.implementation = "vectorized"
    rnode.schedule = dtypes.ScheduleType.Sequential
    st.add_node(rnode)
    st.add_edge(st.add_read("A"), None, rnode, "_in", dace.Memlet("A[0:N]"))
    st.add_edge(rnode, "_out", st.add_write("out"), None, dace.Memlet("out[0]"))
    with pytest.raises(NotImplementedError, match="no associative"):
        ExpandReduceVectorized.expansion(rnode, st, sdfg)


def _reduce_sdfg(wcr, identity, dtype, schedule=dtypes.ScheduleType.Sequential, tag="", output_dtype=None):
    # A unique SDFG name per parametrization: parallel (xdist) workers
    # compiling different cases must not collide in .dacecache/<name>/.
    # Hash the raw wcr (a regex sanitiser would collapse + * & | ^ all to
    # '_', aliasing distinct operators into the same .dacecache dir).
    import hashlib

    result_dtype = dtype if output_dtype is None else output_dtype
    h = hashlib.md5(f"{tag}|{wcr}|{dtype.ctype}|{result_dtype.ctype}|{schedule.name}".encode()).hexdigest()[:10]
    sdfg = dace.SDFG(f"vr_{tag}_{h}")
    sdfg.add_array("A", [N], dtype)
    sdfg.add_array("out", [1], result_dtype)
    st = sdfg.add_state()
    rnode = Reduce("red", wcr=wcr, axes=[0], identity=identity)
    rnode.implementation = "vectorized"
    rnode.schedule = schedule
    st.add_node(rnode)
    st.add_edge(st.add_read("A"), None, rnode, "_in", dace.Memlet("A[0:N]"))
    st.add_edge(rnode, "_out", st.add_write("out"), None, dace.Memlet("out[0]"))
    return sdfg


FP_OPS = [
    ("lambda a, b: a + b", 0.0, lambda x: np.add.reduce(x)),
    ("lambda a, b: a * b", 1.0, lambda x: np.multiply.reduce(x)),
    ("lambda a, b: max(a, b)", -np.inf, lambda x: np.maximum.reduce(x)),
    ("lambda a, b: min(a, b)", np.inf, lambda x: np.minimum.reduce(x)),
]
INT_OPS = [
    ("lambda a, b: a + b", 0, lambda x: np.add.reduce(x)),
    ("lambda a, b: a & b", -1, lambda x: np.bitwise_and.reduce(x)),
    ("lambda a, b: a | b", 0, lambda x: np.bitwise_or.reduce(x)),
    ("lambda a, b: a ^ b", 0, lambda x: np.bitwise_xor.reduce(x)),
]
SIZES = [7, 8, 9, 16, 17, 64]


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("wcr,identity,ref", FP_OPS)
def test_vectorized_fp_reduction_matrix(wcr, identity, ref, size):
    rng = np.random.default_rng(42)
    sdfg = _reduce_sdfg(wcr, identity, dace.float64, tag=f"fp{size}")
    sdfg.expand_library_nodes()
    a = (rng.random(size) + 0.5).astype(np.float64)
    out = np.zeros(1, dtype=np.float64)
    sdfg(A=a, out=out, N=size)
    assert np.allclose(out[0], ref(a), atol=1e-10), f"size={size} {wcr}: {out[0]} vs {ref(a)}"


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("wcr,identity,ref", INT_OPS)
def test_vectorized_int_reduction_matrix(wcr, identity, ref, size):
    rng = np.random.default_rng(42)
    sdfg = _reduce_sdfg(wcr, identity, dace.int64, tag=f"int{size}")
    sdfg.expand_library_nodes()
    a = rng.integers(1, 9999, size=size, dtype=np.int64)
    out = np.zeros(1, dtype=np.int64)
    sdfg(A=a, out=out, N=size)
    assert out[0] == ref(a), f"size={size} {wcr}: {out[0]} vs {ref(a)}"


def test_symbolic_length_vectorized_reduction():
    rng = np.random.default_rng(42)
    sdfg = _reduce_sdfg("lambda a, b: a + b", 0.0, dace.float64, tag="symlen")
    sdfg.expand_library_nodes()
    for n in (13, 100, 257):
        a = rng.random(n).astype(np.float64)
        out = np.zeros(1, dtype=np.float64)
        sdfg(A=a, out=out, N=n)
        assert np.allclose(out[0], a.sum(), atol=1e-10), f"N={n}"


@pytest.mark.parametrize("wcr,identity,expected", [("lambda a, b: a + b", 5.0, 13.0), ("lambda a, b: a * b", 2.0, 2.0)])
def test_an_explicit_initial_value_is_combined_once(wcr, identity, expected):
    sdfg = _reduce_sdfg(wcr, identity, dace.float64, tag="initial_once")
    sdfg.expand_library_nodes()
    out = np.zeros(1)
    sdfg(A=np.ones(8), out=out, N=8)
    assert out[0] == expected


def test_an_unseeded_reduction_folds_onto_output_even_when_empty():
    sdfg = _reduce_sdfg("lambda a, b: a + b", None, dace.float64, tag="output_seed")
    sdfg.expand_library_nodes()
    for size in (0, 8):
        out = np.array([10.0])
        sdfg(A=np.ones(size), out=out, N=size)
        assert out[0] == 10.0 + size


def test_a_vectorized_sum_accumulates_at_output_width():
    sdfg = _reduce_sdfg("lambda a, b: a + b", 0, dace.int8, output_dtype=dace.int64, tag="widening")
    sdfg.expand_library_nodes()
    out = np.zeros(1, dtype=np.int64)
    sdfg(A=np.ones(256, dtype=np.int8), out=out, N=256)
    assert out[0] == 256


def test_1d_full_reduction_takes_vectorized_path():
    sdfg = _reduce_sdfg("lambda a, b: a + b", 0.0, dace.float64, tag="path1d")
    sdfg.expand_library_nodes()
    codes = [n.code.as_string for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.Tasklet)]
    assert any("horizontal_fold<8>(" in c for c in codes), "1-D full reduction must use the vectorized lane fold"
    assert not any("for (" in c for c in codes), codes


@pytest.mark.parametrize("language", ["c", "c++"])
def test_a_standalone_unit_renders_a_vectorized_reduce_without_the_runtime(language: str):
    """CPF picks its own implementation of the node, so it needs no definition of ``horizontal_fold``."""
    code = cpf.render(_sum_sdfg(dtypes.ScheduleType.Sequential), language=language).code
    assert "horizontal_fold" not in code and "+" in code, code


def test_2d_partial_reduction_raises():
    M = dace.symbol("M")
    sdfg = dace.SDFG("vecred_2d")
    sdfg.add_array("A", [M, N], dace.float64)
    sdfg.add_array("out", [M], dace.float64)
    st = sdfg.add_state()
    rnode = Reduce("red2d", wcr="lambda a, b: a + b", axes=[1], identity=0.0)
    rnode.implementation = "vectorized"
    rnode.schedule = dtypes.ScheduleType.Sequential
    st.add_node(rnode)
    st.add_edge(st.add_read("A"), None, rnode, "_in", dace.Memlet("A[0:M, 0:N]"))
    st.add_edge(rnode, "_out", st.add_write("out"), None, dace.Memlet("out[0:M]"))
    with pytest.raises(NotImplementedError, match="only a contiguous 1-D full reduction"):
        sdfg.expand_library_nodes()


if __name__ == "__main__":
    pytest.main([__file__, "-q"])
