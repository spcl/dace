# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A CPF unit writes each access's flat offset where it reads (``x[i * M + j]``), in 64 bits as the
``<array>_idx`` helper computed it; ``render(index_helpers=True)`` brings the helpers back."""

import re

import numpy as np
import pytest

import dace
from dace.codegen.cpf import render
from tests.codegen.cpf.conftest import build_standalone, call_standalone

N, M = dace.symbol("N"), dace.symbol("M")


def reversed_rows_sdfg(name: str, storage: dace.StorageType = dace.StorageType.Default) -> dace.SDFG:
    """``y[i, j] = 2 * x[i, M - 1 - j]`` over a 2-D map, on the host or in one kernel."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("x", [N, M], dace.float64, storage=storage)
    sdfg.add_array("y", [N, M], dace.float64, storage=storage)
    schedule = dace.ScheduleType.GPU_Device if storage is dace.StorageType.GPU_Global else dace.ScheduleType.Default
    sdfg.add_state().add_mapped_tasklet(
        "flip",
        {"i": "0:N", "j": "0:M"},
        {"a": dace.Memlet("x[i, M - 1 - j]")},
        "b = 2 * a",
        {"b": dace.Memlet("y[i, j]")},
        schedule=schedule,
        external_edges=True,
    )
    return sdfg


@pytest.mark.parametrize("language", ["c++", "c"])
@pytest.mark.parametrize("helpers", [False, True])
def test_an_access_writes_its_offset_inline_unless_helpers_are_asked_for(language: str, helpers: bool):
    name = f"cpf_offsets_{'c' if language == 'c' else 'cxx'}_{'helpers' if helpers else 'inline'}"
    rendering = render(reversed_rows_sdfg(name), language=language, hints="none", index_helpers=helpers)
    assert ("x_idx(" in rendering.code) is helpers, rendering.code
    assert (re.search(r"\by\[i \* M \+ j\]", rendering.code) is not None) is not helpers, rendering.code
    library = build_standalone(rendering.code, name, language=language)
    x = np.random.default_rng(3).random((5, 7))
    y = np.zeros_like(x)
    call_standalone(library, rendering.sdfg, {"x": x, "y": y, "N": 5, "M": 7})
    np.testing.assert_array_equal(y, 2 * x[:, ::-1])


def test_a_kernel_widens_its_32_bit_thread_index_before_the_product():
    """A thread index is an ``int``: ``i * M`` would wrap past 2^31 elements, which the helper's ``int64_t``
    parameters did not."""
    rendering = render(
        reversed_rows_sdfg("cpf_offsets_kernel", dace.StorageType.GPU_Global),
        language="cuda",
        hints="none",
        check_compiles=False,
    )
    kernel = rendering.device_code
    assert re.search(r"\by\[\(int64_t\)\w+ \* M \+ \w+\]", kernel), kernel
    assert "_idx(" not in kernel


if __name__ == "__main__":
    for each_language in ("c++", "c"):
        for each_helpers in (False, True):
            test_an_access_writes_its_offset_inline_unless_helpers_are_asked_for(each_language, each_helpers)
    test_a_kernel_widens_its_32_bit_thread_index_before_the_product()
