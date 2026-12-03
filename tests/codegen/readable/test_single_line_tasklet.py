# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A connector-free single-assignment tasklet is one brace-free line with a ``// <label>`` comment, on CPU and in GPU
kernels; a tasklet that keeps locals (a WCR output) keeps its block."""

import re

import numpy as np
import pytest

import dace
from tests.codegen.readable.common import EXPERIMENTAL, LEGACY, TARGETS, assert_bit_exact, code_for

# The legacy generator wraps every tasklet body in these separator lines.
LEGACY_SEPARATOR = "///////////////////"


def add_2d_sdfg(name):
    """``C[i, j] = A[i, j] + B[i, j]`` over a map, with three single-element connectors."""
    sdfg = dace.SDFG(name)
    for arr in ("A", "B", "C"):
        sdfg.add_array(arr, [6, 7], dace.float64)
    state = sdfg.add_state("main")
    ra, rb, wc = state.add_read("A"), state.add_read("B"), state.add_write("C")
    entry, exit_node = state.add_map("m", dict(i="0:6", j="0:7"))
    tasklet = state.add_tasklet("add", {"a", "b"}, {"c"}, "c = a + b")
    state.add_memlet_path(ra, entry, tasklet, dst_conn="a", memlet=dace.Memlet("A[i, j]"))
    state.add_memlet_path(rb, entry, tasklet, dst_conn="b", memlet=dace.Memlet("B[i, j]"))
    state.add_memlet_path(tasklet, exit_node, wc, src_conn="c", memlet=dace.Memlet("C[i, j]"))
    sdfg.validate()
    return sdfg


def wcr_reduction_sdfg(name):
    """``s += A[i]`` with a WCR output connector."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [16], dace.float64)
    sdfg.add_array("s", [1], dace.float64)
    state = sdfg.add_state("main")
    ra, ws = state.add_read("A"), state.add_write("s")
    entry, exit_node = state.add_map("m", dict(i="0:16"))
    tasklet = state.add_tasklet("acc", {"a"}, {"o"}, "o = a")
    state.add_memlet_path(ra, entry, tasklet, dst_conn="a", memlet=dace.Memlet("A[i]"))
    state.add_memlet_path(tasklet, exit_node, ws, src_conn="o", memlet=dace.Memlet("s[0]", wcr="lambda x, y: x + y"))
    sdfg.validate()
    return sdfg


def tasklet_body_line(code):
    """The single emitted line that stores into ``C`` through the index functions."""
    # A GPU build names the device copies ``gpu_<name>`` (legacy) or ``<name>_gpu`` (new GPU code generator)
    lines = [ln.strip() for ln in code.splitlines() if all(re.search(rf"\b(gpu_)?{x}(_gpu)?_idx\(", ln) for x in "CAB")]
    assert lines, "no C[C_idx(..)] = A[A_idx(..)] + B[B_idx(..)] line found:\n" + code
    return lines[0]


def test_single_line_no_block():
    """The readable generator emits the connector-free tasklet as one brace-free line with a ``// <label>`` comment;
    the legacy generator emits a ``{ /////// }`` block."""
    experimental = code_for(add_2d_sdfg, "sl_exp", EXPERIMENTAL)
    legacy = code_for(add_2d_sdfg, "sl_leg", LEGACY)

    body = tasklet_body_line(experimental)
    # One statement, one comment, no scope braces on the tasklet line.
    assert body.endswith("// add") or "// add" in body, body
    assert "{" not in body and "}" not in body, body
    assert body.count(";") == 1, body
    # No legacy separators anywhere in the experimental output.
    assert LEGACY_SEPARATOR not in experimental
    # Connectors are gone: no copy-in / copy-out temporaries.
    assert "double a =" not in experimental and "double b =" not in experimental
    assert "double c;" not in experimental

    # Legacy: block and separators
    assert LEGACY_SEPARATOR in legacy


@pytest.mark.parametrize("target", TARGETS)
def test_single_line_bit_exact(target):
    """The single-line add matches the legacy result."""
    base = dict(A=np.random.rand(6, 7), B=np.random.rand(6, 7), C=np.zeros((6, 7)))
    experimental = assert_bit_exact(add_2d_sdfg, f"sl_run_{target}", base, target)[1]
    assert np.allclose(experimental["C"], base["A"] + base["B"])


@pytest.mark.parametrize("target", TARGETS)
def test_wcr_reduction_bit_exact(target):
    """The WCR reduction, which keeps its block, matches the legacy result."""
    # Integer-valued inputs sum to the same bits in any order
    base = dict(A=np.random.randint(0, 1000, 16).astype(np.float64), s=np.zeros(1))
    experimental = assert_bit_exact(wcr_reduction_sdfg, f"wcr_run_{target}", base, target)[1]
    assert np.allclose(experimental["s"][0], base["A"].sum())


@pytest.mark.gpu
def test_single_line_inside_kernel():
    """The connector-free single-line tasklet appears inside the ``__global__`` kernel."""
    code = code_for(add_2d_sdfg, "sl_gpu_inspect", EXPERIMENTAL, gpu=True)
    assert "__global__" in code, "no CUDA kernel emitted"
    body = tasklet_body_line(code)
    assert "{" not in body and "}" not in body, body
    assert LEGACY_SEPARATOR not in code


if __name__ == "__main__":
    test_single_line_no_block()
    test_single_line_bit_exact("cpu")
    test_wcr_reduction_bit_exact("cpu")
    test_single_line_bit_exact("gpu")
    test_wcr_reduction_bit_exact("gpu")
    test_single_line_inside_kernel()
