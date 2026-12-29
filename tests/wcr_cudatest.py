# Copyright 2019-2021 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
import pytest

import dace


def create_zero_initialization(init_state: dace.SDFGState, array_name):
    sdfg = init_state.parent
    array_shape = sdfg.arrays[array_name].shape

    array_access_node = init_state.add_write(array_name)

    indices = ["i" + str(k) for k, _ in enumerate(array_shape)]

    init_state.add_mapped_tasklet(
        output_nodes={array_name: array_access_node},
        name=(array_name + "_init_tasklet"),
        map_ranges={k: "0:" + str(v) for k, v in zip(indices, array_shape)},
        inputs={},
        code="val = 0",
        outputs=dict(val=dace.Memlet.simple(array_access_node.data, ",".join(indices))),
        external_edges=True,
    )


def create_test_sdfg():
    sdfg = dace.SDFG("test_sdfg")

    sdfg.add_array("BETA", shape=[10], dtype=dace.float32)
    sdfg.add_array("BETA_MAX", shape=[1], dtype=dace.float32)

    init_state = sdfg.add_state("init")
    state = sdfg.add_state("compute")

    sdfg.add_edge(init_state, state, dace.InterstateEdge())

    for arr in ["BETA_MAX"]:
        create_zero_initialization(init_state, arr)

    BETA_MAX = state.add_access("BETA_MAX")
    BETA = state.add_access("BETA")

    beta_max_reduce = state.add_reduce(wcr="lambda a, b: max(a, b)", axes=(0,), identity=-999999)
    beta_max_reduce.implementation = "CUDA (device)"
    state.add_edge(BETA, None, beta_max_reduce, "_in", dace.memlet.Memlet.simple(BETA.data, "0:10"))
    state.add_edge(beta_max_reduce, "_out", BETA_MAX, None, dace.memlet.Memlet.simple(BETA_MAX.data, "0:1"))

    return sdfg


@pytest.mark.gpu
def test():
    my_max_sdfg = create_test_sdfg()
    my_max_sdfg.validate()
    my_max_sdfg.apply_gpu_transformations()

    BETA = np.random.rand(10).astype(np.float32)
    BETA_MAX = np.zeros(1).astype(np.float32)

    my_max_sdfg(BETA=BETA, BETA_MAX=BETA_MAX)

    assert np.max(BETA) == BETA_MAX[0]


# Reproducer (never remove): the device's ::max dropped a NaN that the accumulator already held, where the loop
# ``m = max(m, x)`` and the CPU keep it (viterbi's NaN test)
@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [dace.float32, dace.float64])
@pytest.mark.parametrize("op", ["min", "max"])
def test_a_nan_in_the_accumulator_stays(op: str, dtype: dace.typeclass):
    import cupy

    sdfg = dace.SDFG(f"nan_accumulator_{op}_{dtype.to_string()}")
    for name, size in (("A", 64), ("m", 2)):
        sdfg.add_array(name, [size], dtype, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    state.add_mapped_tasklet(
        "fold",
        {"i": "0:64"},
        {"a": dace.Memlet("A[i]")},
        "o = a",
        {"o": dace.Memlet("m[i % 2]", wcr=f"lambda x, y: {op}(x, y)")},
        schedule=dace.ScheduleType.GPU_Device,
        external_edges=True,
    )
    values = np.arange(1, 65, dtype=dtype.type)
    values[7] = np.nan
    m = cupy.array([np.nan, 5], dtype=dtype.type)
    sdfg(A=cupy.asarray(values), m=m)
    assert np.isnan(m.get()[0]), "the NaN in the accumulator is gone"
    assert m.get()[1] == (2 if op == "min" else 64), "a NaN element must not win"


if __name__ == "__main__":
    test()
    for op in ("min", "max"):
        for dtype in (dace.float32, dace.float64):
            test_a_nan_in_the_accumulator_stays(op, dtype)
