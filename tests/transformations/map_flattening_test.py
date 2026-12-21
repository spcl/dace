import numpy as np
import pytest

import dace
from dace.codegen.common import get_gpu_backend
from dace.transformation.auto.auto_optimize import auto_optimize
from dace.transformation.dataflow import MapFlattening


def test_contiguous_slices_use_flat_views():
    sdfg = dace.SDFG("flat_contiguous_slices")
    state = sdfg.add_state()
    sdfg.add_array("source", [6, 17], dace.float32)
    sdfg.add_array("result", [6, 17], dace.float32)
    _, entry, _ = state.add_mapped_tasklet(
        "copy_slice",
        {"row": "1:4", "col": "0:17"},
        {"value": dace.Memlet("source[row, col]")},
        "out = value + 1",
        {"out": dace.Memlet("result[row + 1, col]")},
        external_edges=True,
    )

    assert sdfg.apply_transformations(MapFlattening, validate_all=True) == 1
    assert entry.map.range.size() == [51]
    assert {name for name, desc in sdfg.arrays.items() if isinstance(desc, dace.data.ArrayView)} == {
        "source_flat",
        "result_flat",
    }

    source = np.arange(6 * 17, dtype=np.float32).reshape(6, 17).copy()
    result = np.full_like(source, -1)
    expected = result.copy()
    expected[2:5] = source[1:4] + 1
    sdfg(source=source, result=result)
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("language", [dace.Language.Python, dace.Language.CPP])
def test_strided_access_and_map_coordinates(language):
    sdfg = dace.SDFG("flat_strided_" + language.name)
    state = sdfg.add_state()
    sdfg.add_array("source", [4, 8], dace.float32, strides=[12, 1])
    sdfg.add_array("bias", [4], dace.float32)
    sdfg.add_array("result", [3, 4], dace.float32)
    _, entry, _ = state.add_mapped_tasklet(
        "strided_copy",
        {"row": "1:4", "col": "0:8:2"},
        {"value": dace.Memlet("source[row, col]"), "addend": dace.Memlet("bias[row]")},
        "out = value + addend + row - col" + (";" if language == dace.Language.CPP else ""),
        {"out": dace.Memlet("result[row - 1, col // 2]")},
        language=language,
        external_edges=True,
    )

    assert sdfg.apply_transformations(MapFlattening, validate_all=True) == 1
    assert entry.map.range.size() == [12]
    assert "source_flat" not in sdfg.arrays
    assert "bias_flat" not in sdfg.arrays

    source = np.arange(4 * 12, dtype=np.float32).reshape(4, 12)[:, :8]
    bias = np.arange(4, dtype=np.float32) + 2
    result = np.zeros((3, 4), dtype=np.float32)
    with dace.config.set_temporary("compiler", "allow_view_arguments", value=True):
        sdfg(source=source, bias=bias, result=result)
    np.testing.assert_array_equal(
        result, source[1:, ::2] + bias[1:, None] + np.arange(1, 4)[:, None] - np.arange(0, 8, 2)
    )


def test_nested_reduction_keeps_one_output_per_thread():
    sdfg = dace.SDFG("flat_nested_reduction")
    state = sdfg.add_state()
    shape = [3, 17]
    for name in ("source", "result"):
        sdfg.add_array(name, shape, dace.float32, storage=dace.StorageType.GPU_Global)
    outer, outer_exit = state.add_map("outer", {"row": "0:3", "col": "0:17"}, schedule=dace.ScheduleType.GPU_Device)
    inner, inner_exit = state.add_map("inner", {"window": "0:Min(3, 17 - col)"}, schedule=dace.ScheduleType.Sequential)
    tasklet = state.add_tasklet("pick", {"value"}, {"out"}, "out = value")
    state.add_memlet_path(
        state.add_read("source"),
        outer,
        inner,
        tasklet,
        dst_conn="value",
        memlet=dace.Memlet("source[row, col + window]"),
    )
    state.add_memlet_path(
        tasklet,
        inner_exit,
        outer_exit,
        state.add_write("result"),
        src_conn="out",
        memlet=dace.Memlet("result[row, col]", wcr="lambda old, new: max(old, new)"),
    )

    assert sdfg.apply_transformations(MapFlattening, validate_all=True) == 1
    assert outer.map.range.size() == [51]
    assert "result_flat" in sdfg.arrays
    assert "source_flat" not in sdfg.arrays
    with dace.config.set_temporary("compiler", "cuda", "backend", value="cuda"):
        get_gpu_backend.cache_clear()
        try:
            code = next(obj.code for obj in sdfg.generate_code() if obj.target.target_name == "cuda")
        finally:
            get_gpu_backend.cache_clear()
    assert "::reduce(result_flat" in code
    assert "reduce_atomic" not in code
    assert "for (int window" in code


def test_explicit_gpu_block_layout_is_preserved():
    sdfg = dace.SDFG("explicit_block_layout")
    state = sdfg.add_state()
    sdfg.add_array("result", [8, 8], dace.float32, storage=dace.StorageType.GPU_Global)
    _, entry, _ = state.add_mapped_tasklet(
        "fill",
        {"row": "0:8", "col": "0:8"},
        {},
        "out = 0",
        {"out": dace.Memlet("result[row, col]")},
        schedule=dace.ScheduleType.GPU_Device,
        external_edges=True,
    )
    entry.map.gpu_block_size = [8, 8, 1]

    assert sdfg.apply_transformations(MapFlattening) == 0
    assert entry.map.range.size() == [8, 8]


@pytest.mark.parametrize(
    "backend, block_config, block_size", [("hip", None, 32), ("cuda", None, 32), ("hip", "64,1,1", 64)]
)
def test_gpu_auto_optimize_flattens_implicit_kernel(backend, block_config, block_size):
    sdfg = dace.SDFG("flat_gpu_kernel")
    state = sdfg.add_state()
    shape = [1, 3, 17, 2]
    sdfg.add_array("source", shape, dace.float32, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("result", shape, dace.float32, storage=dace.StorageType.GPU_Global)
    state.add_mapped_tasklet(
        "pointwise",
        {"batch": "0:1", "channel": "0:3", "row": "0:17", "col": "0:2"},
        {"value": dace.Memlet("source[batch, channel, row, col]")},
        "out = value + 1",
        {"out": dace.Memlet("result[batch, channel, row, col]")},
        external_edges=True,
    )

    if block_config is None:
        block_config = dace.Config.get_default("compiler", "cuda", "default_block_size")
    with (
        dace.config.set_temporary("compiler", "cuda", "backend", value=backend),
        dace.config.set_temporary("compiler", "cuda", "default_block_size", value=block_config),
        dace.config.set_temporary("compiler", "cuda", "chiplet_number", value=1),
    ):
        get_gpu_backend.cache_clear()
        try:
            auto_optimize(sdfg, dace.DeviceType.GPU)
            maps = [node for node in state.nodes() if isinstance(node, dace.nodes.MapEntry)]
            assert len(maps) == 1 and maps[0].map.range.size() == [102]
            code = next(obj.code for obj in sdfg.generate_code() if obj.target.target_name == "cuda")
        finally:
            get_gpu_backend.cache_clear()

    assert f"__launch_bounds__({block_size})" in code
    assert f"dim3({(102 + block_size - 1) // block_size}, 1, 1), dim3({block_size}, 1, 1)" in code
    assert "source_flat[__flat_idx]" in code
    assert "result_flat[__flat_idx]" in code
    assert "blockIdx.y" not in code and "blockIdx.z" not in code
