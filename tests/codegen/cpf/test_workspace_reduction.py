# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A histogram over a clamped bin index reduces into copies per thread, not through atomics on shared bins."""

from unittest import mock

import numpy as np

import dace
from dace.codegen.cpf import EntrySignature, render
from dace.transformation.passes.analysis import scatter_privatization
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import finalize_for_target
from tests.codegen.cpf.conftest import build_standalone, call_standalone

H = dace.symbol("H", dace.int64, positive=True)
W = dace.symbol("W", dace.int64, positive=True)
B = dace.symbol("B", dace.int64, positive=True)
WORKSPACE = ("workspace", "workspace_size")


@dace.program
def cpf_ws_histogram(img: dace.uint16[H, W], out: dace.int64[B]):
    flat = img.reshape((H * W,))
    hist = np.zeros(B, np.int64)
    for i in range(H * W):
        if 0.0 <= flat[i] and flat[i] <= B:
            b = flat[i] - 0
            if b > B - 1:
                b = B - 1
            hist[b] = hist[b] + 1
    out[:] = hist * 2


@dace.program
def cpf_ws_histogram_2d(img: dace.uint16[H, W], out: dace.int64[B]):
    hist = np.zeros(B, np.int64)
    for i, j in dace.map[0:H, 0:W]:
        b = img[i, j] - 0
        if b > B - 1:
            b = B - 1
        hist[b] += 1
    out[:] = hist * 2


def render_histogram(program: dace.frontend.python.parser.DaceProgram):
    sdfg = program.to_sdfg(simplify=True)
    sdfg.name = program.name
    canonicalize(sdfg, target="cpu")
    finalize_for_target(sdfg, "cpu")
    signature = EntrySignature(
        order=("img", "out", "H", "W", "B", *WORKSPACE), workspace=WORKSPACE[0], workspace_size=WORKSPACE[1]
    )
    return sdfg, render(sdfg, language="c", signature=signature)


def run_histogram(sdfg: dace.SDFG, result, h: int, w: int, bins: int) -> None:
    img = np.random.default_rng(9).integers(0, bins, (h, w)).astype(np.uint16)
    out = np.zeros(bins, np.int64)
    needed = max(64, int(eval(result.workspace_bytes, {"H": h, "W": w, "B": bins})))  # noqa: S307 -- the renderer's expression
    workspace = np.zeros(needed + 64, np.uint8)
    workspace = workspace[(-workspace.ctypes.data) % 64 :][:needed]
    call_standalone(
        build_standalone(result.code, sdfg.name, language="c"),
        result.sdfg,
        {"img": img, "out": out, "H": h, "W": w, "B": bins, "workspace": workspace, "workspace_size": needed},
        order=result.arguments,
    )
    np.testing.assert_array_equal(out, 2 * np.bincount(img.ravel(), minlength=bins))


# Reproducer: range privatization refused the clamped bin (two definitions of b) and the pixel copy named by its
# destination, so every pixel took an atomic on shared bins, 0.18x numba (histogram_equalization, L sweep 927096)
def test_a_workspace_histogram_reduces_into_per_thread_copies():
    sdfg, result = render_histogram(cpf_ws_histogram)
    assert "hist_thread_private" in result.code, result.code
    run_histogram(sdfg, result, 150, 130, 64)


# Reproducer: every pixel of a range-private chunk recovered its row and column with two 64-bit divisions, in the
# pre-pass and again in the body, 0.40x numba (histogram_equalization, L recheck 927127). The CPU form keeps a loop
# nest uncollapsed since 21aa5aa378 (a ``for i: for j:`` histogram chunks its rows and walks each row), so the chunk over
# both axes comes from a two-dimensional map
def test_a_range_private_chunk_steps_its_indices_without_dividing():
    with mock.patch.object(scatter_privatization, "THREAD_PRIVATE_BYTES", 0):
        sdfg, result = render_histogram(cpf_ws_histogram_2d)
    assert "hist_range_private" in result.code, result.code
    divisions = [line.strip() for line in result.code.splitlines() if "% (W)" in line or "/ (W)" in line]
    assert not divisions, divisions
    # 37 x 53 pixels: the thread chunks start inside rows, so the carry crosses a row in every chunk
    run_histogram(sdfg, result, 37, 53, 64)


if __name__ == "__main__":
    test_a_workspace_histogram_reduces_into_per_thread_copies()
    test_a_range_private_chunk_steps_its_indices_without_dividing()
