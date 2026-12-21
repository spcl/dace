# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Fusion use checks respect SDFG namespaces and reject shared intermediates."""

import pytest

import dace
import dace.libraries.ml as ml


@pytest.fixture(params=["activation", "batch_normalization"])
def fusion(request):
    return request.param


@pytest.fixture(params=["ml", "aten"])
def conv_sdfg(request, fusion):
    sdfg = dace.SDFG("conv_fusion_uses")
    shape = [1, 1, 2, 2]
    sdfg.add_array("x", shape, dace.float32)
    sdfg.add_array("w", [1, 1, 1, 1], dace.float32)
    sdfg.add_transient("t", shape, dace.float32)
    sdfg.add_array("y", shape, dace.float32)
    state = sdfg.add_state()
    if request.param == "aten":
        pytest.importorskip("torch")
        from dace.libraries import torch as aten

        conv = aten.Convolution("conv", target="aten.convolution.default")
        bn = aten.BatchNormalization("bn", target="aten.batch_norm.default")
        conv_inputs, conv_output = {"x": "input", "w": "weight"}, "output"
        bn_params = {"scale": "weight", "bias": "bias", "mean": "running_mean", "var": "running_var"}
        bn_input, bn_output = "input", "output"
    else:
        conv = ml.Convolution("conv", strides=[1, 1], pads=[0, 0], dilations=[1, 1])
        bn = ml.BatchNormalization("bn")
        conv_inputs, conv_output = {"x": "_x", "w": "_w"}, "_y"
        bn_params = {"scale": "_scale", "bias": "_bias", "mean": "_mean", "var": "_var"}
        bn_input, bn_output = "_x", "_y"
    state.add_node(conv)
    for data, conn in conv_inputs.items():
        conv.add_in_connector(conn)
        state.add_edge(state.add_read(data), None, conv, conn, dace.Memlet(data))
    conv.add_out_connector(conv_output)
    access = state.add_access("t")
    state.add_edge(conv, conv_output, access, None, dace.Memlet("t"))
    if fusion == "activation":
        state.add_mapped_tasklet(
            "relu",
            {f"i{k}": f"0:{s}" for k, s in enumerate(shape)},
            {"a": dace.Memlet("t[i0, i1, i2, i3]")},
            "b = max(a, 0)",
            {"b": dace.Memlet("y[i0, i1, i2, i3]")},
            input_nodes={"t": access},
            external_edges=True,
        )
    else:
        state.add_node(bn)
        bn.add_in_connector(bn_input)
        state.add_edge(access, None, bn, bn_input, dace.Memlet("t"))
        for data, conn in bn_params.items():
            sdfg.add_array(data, [1], dace.float32)
            bn.add_in_connector(conn)
            state.add_edge(state.add_read(data), None, bn, conn, dace.Memlet(data))
        bn.add_out_connector(bn_output)
        state.add_edge(bn, bn_output, state.add_write("y"), None, dace.Memlet("y"))
    sdfg.validate()
    return sdfg, state, access


def _fuse(sdfg, fusion):
    return ml.fuse_activations(sdfg) if fusion == "activation" else ml.fuse_batch_normalization(sdfg)


def test_fuses_with_unrelated_nested_arrays(conv_sdfg, fusion):
    sdfg, state, _ = conv_sdfg
    children = []
    for i in range(2):
        child = dace.SDFG(f"independent_{i}")
        child.add_transient("t", [1], dace.float32)
        child_state = child.add_state()
        tasklet = child_state.add_tasklet("init", {}, {"out"}, "out = 0")
        child_state.add_edge(tasklet, "out", child_state.add_write("t"), None, dace.Memlet("t[0]"))
        state.add_nested_sdfg(child, {}, {})
        children.append(child)
    sdfg.validate()

    assert _fuse(sdfg, fusion) == 1
    assert "t" not in sdfg.arrays
    assert all("t" in child.arrays for child in children)
    sdfg.validate()


@pytest.mark.parametrize("other_state", [False, True])
def test_keeps_other_access_in_same_sdfg(conv_sdfg, fusion, other_state):
    sdfg, state, _ = conv_sdfg
    if other_state:
        state = sdfg.add_state_after(state)
    sdfg.add_array("z", sdfg.arrays["t"].shape, dace.float32)
    state.add_nedge(state.add_read("t"), state.add_write("z"), dace.Memlet("t"))
    sdfg.validate()

    assert _fuse(sdfg, fusion) == 0
    assert "t" in sdfg.arrays


@pytest.mark.parametrize("separate_access", [False, True])
def test_keeps_renamed_nested_consumer(conv_sdfg, fusion, separate_access):
    sdfg, state, access = conv_sdfg
    shape = sdfg.arrays["t"].shape
    child = dace.SDFG("nested_consumer")
    child.add_array("renamed_input", shape, dace.float32)
    child.add_array("nested_output", shape, dace.float32)
    child_state = child.add_state()
    child_state.add_nedge(
        child_state.add_read("renamed_input"), child_state.add_write("nested_output"), dace.Memlet("renamed_input")
    )
    nested = state.add_nested_sdfg(child, {"renamed_input"}, {"nested_output"})
    sdfg.add_array("z", shape, dace.float32)
    if separate_access:
        access = state.add_read("t")
    state.add_edge(access, None, nested, "renamed_input", dace.Memlet("t"))
    state.add_edge(nested, "nested_output", state.add_write("z"), None, dace.Memlet("z"))
    nested.integrate_into_parent()
    sdfg.validate()

    assert _fuse(sdfg, fusion) == 0
    assert "t" in sdfg.arrays
