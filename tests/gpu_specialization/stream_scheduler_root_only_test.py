# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Only the root SDFG gets the stream."""

import pytest

import dace
from dace.transformation.passes.gpu_specialization.gpu_stream_wiring import GPUStreamWiring


def test_apply_pass_rejects_non_root_sdfg():
    outer = dace.SDFG("outer")
    inner = dace.SDFG("inner")
    inner._parent_sdfg = outer
    with pytest.raises(ValueError, match="root SDFG"):
        GPUStreamWiring().apply_pass(inner, {})


if __name__ == "__main__":
    test_apply_pass_rejects_non_root_sdfg()
