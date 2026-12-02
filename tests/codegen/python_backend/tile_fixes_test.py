# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Reproducers for Triton backend failures of the SC A100 Triton tournament: each program was refused or miscompiled
by the tile pipeline, and runs as NumPy does."""

import contextlib
from collections.abc import Iterator

import numpy as np
import pytest

import dace
from dace.transformation.passes.canonicalize import canonicalize
from dace.transformation.passes.canonicalize.finalize import offload_to_gpu
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.vectorize_gpu import VectorizeGPU

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.tile,
    pytest.mark.triton,
    # Triton's own code generator builds an ast.AnnAssign Python 3.14 deprecates; not this backend's code
    pytest.mark.filterwarnings("ignore:AnnAssign.__init__ missing:DeprecationWarning"),
]

N = dace.symbol("N")


@contextlib.contextmanager
def triton_backend() -> Iterator[None]:
    with (
        dace.config.set_temporary("compiler", "backend", value="python"),
        dace.config.set_temporary("compiler", "python", "tile_dialect", value="triton"),
    ):
        yield


def tile_program_sdfg(program, **canonicalize_args) -> dace.SDFG:
    """``program`` as the tournament builds it: canonical, on the GPU, vectorized into tile programs."""
    sdfg = program.to_sdfg(simplify=True)
    canonicalize(sdfg, target="gpu", **canonicalize_args)
    offload_to_gpu(sdfg, tile_programs=True)
    VectorizeGPU(VectorizeConfig(widths=(4,), tile_programs=True)).apply_pass(sdfg, {})
    return sdfg


@dace.program
def index_where_positive(a: dace.float64[N], out: dace.int32[N]):
    for i in dace.map[0:N]:
        if a[i] > 0.0:
            out[i] = i
        else:
            out[i] = -1


def test_a_lane_index_stored_into_a_narrower_result_is_cast_by_its_tile():
    import cupy

    a = np.random.default_rng(1).standard_normal(1000)
    out = cupy.zeros(1000, np.int32)

    with triton_backend():
        tile_program_sdfg(index_where_positive).compile()(a=cupy.asarray(a), out=out, N=1000)

    assert np.array_equal(out.get(), np.where(a > 0.0, np.arange(1000), -1))


if __name__ == "__main__":
    test_a_lane_index_stored_into_a_narrower_result_is_cast_by_its_tile()
