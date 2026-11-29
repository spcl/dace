# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A histogram over a clamped bin index reduces into per-thread rows, not through atomics on shared bins."""

import numpy as np

import dace
from dace.codegen.cpf import EntrySignature, render
from dace.transformation.passes.canonicalize.finalize import finalize_for_target
from dace.transformation.passes.canonicalize.pipeline import canonicalize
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


# Reproducer: range privatization refused the clamped bin (two definitions of b) and the pixel copy named by its
# destination, so every pixel took an atomic on shared bins, 0.18x numba (histogram_equalization, L sweep 927096)
def test_a_workspace_histogram_reduces_into_per_thread_copies():
    sdfg = cpf_ws_histogram.to_sdfg(simplify=True)
    sdfg.name = "cpf_ws_histogram"
    canonicalize(sdfg, target="cpu")
    finalize_for_target(sdfg, "cpu")
    signature = EntrySignature(
        order=("img", "out", "H", "W", "B", *WORKSPACE), workspace=WORKSPACE[0], workspace_size=WORKSPACE[1]
    )
    result = render(sdfg, language="c", signature=signature)

    assert "reduction(+:" in result.code or "range-private" in result.code, result.code

    h, w, bins = 150, 130, 64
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


if __name__ == "__main__":
    test_a_workspace_histogram_reduces_into_per_thread_copies()
