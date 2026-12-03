# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A strided view is accessed through ``V[V_idx(...)]`` built from the view's own strides, with no connector copy,
on CPU and in GPU kernels."""

import re

import numpy as np
import pytest

import dace
from dace import subsets
from tests.codegen.readable.common import EXPERIMENTAL, TARGETS, assert_bit_exact, code_for


def strided_view_copy_sdfg(name):
    """``C[i, j] = V[i, j]`` where ``V`` is the ArrayView ``A[:, ::2]``: shape ``(8, 8)``, strides ``[16, 2]``."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [8, 16], dace.float64)
    sdfg.add_array("C", [8, 8], dace.float64)
    sdfg.add_view("V", [8, 8], dace.float64, strides=[16, 2])
    state = sdfg.add_state("main")
    a, v, c = state.add_access("A"), state.add_access("V"), state.add_access("C")
    state.add_edge(a, None, v, "views", dace.Memlet(data="A", subset=subsets.Range([(0, 7, 1), (0, 15, 2)])))
    entry, exit_node = state.add_map("m", dict(i="0:8", j="0:8"))
    tasklet = state.add_tasklet("cpy", {"inp"}, {"out"}, "out = inp")
    state.add_memlet_path(v, entry, tasklet, dst_conn="inp", memlet=dace.Memlet(data="V", subset="i, j"))
    state.add_memlet_path(tasklet, exit_node, c, src_conn="out", memlet=dace.Memlet(data="C", subset="i, j"))
    sdfg.validate()
    return sdfg


def reference(A):
    """The value ``strided_view_copy_sdfg`` computes: ``A[:, ::2]``."""
    return A[:, ::2].copy()


def view_index_body(code):
    """Body of the emitted ``V_idx`` index function (the ``return ...;`` line)."""
    # A GPU build names the device copy ``V_gpu``
    lines = [ln.strip() for ln in code.splitlines() if re.search(r"\bV(_gpu)?_idx\(", ln) and "return" in ln]
    assert lines, "experimental codegen emitted no V_idx index function:\n" + code
    return lines[0]


def test_view_idx_uses_view_strides():
    """``V_idx`` linearizes with the view's strides (``16*d0 + 2*d1``); the body accesses ``V[V_idx(...)]``."""
    code = code_for(strided_view_copy_sdfg, "view_inspect", EXPERIMENTAL)
    body = view_index_body(code)
    assert "16 * __d0" in body, body
    assert "2 * __d1" in body, body
    # The view is accessed directly through its index function, no copy-in temp.
    assert any("V[V_idx(" in ln for ln in code.splitlines()), "no V[V_idx(..)] access emitted:\n" + code
    assert "double inp =" not in code and "double inp;" not in code
    assert "///////////////////" not in code


@pytest.mark.parametrize("target", TARGETS)
def test_view_access_bit_exact(target):
    """The strided-view copy matches the legacy result and ``A[:, ::2]``."""
    base = dict(A=np.random.rand(8, 16), C=np.zeros((8, 8)))
    experimental = assert_bit_exact(strided_view_copy_sdfg, f"view_run_{target}", base, target)[1]
    assert np.allclose(experimental["C"], reference(base["A"]))


@pytest.mark.gpu
def test_view_idx_inside_kernel():
    """``V[V_idx(...)]`` (view strides) appears inside the ``__global__`` kernel."""
    code = code_for(strided_view_copy_sdfg, "view_gpu_inspect", EXPERIMENTAL, gpu=True)
    assert "__global__" in code, "no CUDA kernel emitted"
    assert re.search(r"\bV(_gpu)?_idx\(", code), "view index function missing from device code"
    body = view_index_body(code)
    assert "2 * __d1" in body, body


if __name__ == "__main__":
    test_view_idx_uses_view_strides()
    test_view_access_bit_exact("cpu")
    test_view_access_bit_exact("gpu")
    test_view_idx_inside_kernel()
