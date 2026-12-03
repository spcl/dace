# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.

import os
import pathlib
import urllib.parse
import urllib.request

import numpy as np

import dace
from dace.codegen import common
from dace.transformation.pass_pipeline import Pipeline
from dace.transformation.passes.gpu_specialization.gpu_stream_scheduling import (
    AutoGPUStreamScheduler,
    GPUStreamSchedulingStrategy,
)
from dace.transformation.passes.gpu_specialization.gpu_stream_wiring import GPUStreamWiring


def get_data_file(url, directory_name=None) -> str:
    """Get a data file from ``url``, cache it locally and return the local file path to it.

    :param url: the url to download from.
    :param directory_name: an optional relative directory path where the file will be downloaded to.
    :return: the path of the downloaded file.
    """

    data_directory = pathlib.Path(dace.__file__).parent.parent / "tests" / "data"

    if directory_name is not None:
        data_directory /= directory_name

    data_directory.mkdir(exist_ok=True, parents=True)

    file_name = os.path.basename(urllib.parse.urlparse(url).path)
    file_path = str(data_directory / file_name)

    if not os.path.exists(file_path):
        urllib.request.urlretrieve(url, file_path)
    return file_path


def tensors_close(name, expected, result, rtol=1e-5, atol=1e-5):

    def to_numpy(x):
        if hasattr(x, "detach"):
            x = x.detach()
        if hasattr(x, "cpu"):
            x = x.cpu()
        if hasattr(x, "numpy"):
            x = x.numpy()
        return x

    expected = to_numpy(expected)
    result = to_numpy(result)
    np.testing.assert_allclose(result, expected, rtol=rtol, atol=atol, err_msg=f"{name} not close")


def torch_tensors_close(name, torch_v, dace_v, rtol=1e-5, atol=1e-4):
    """
    Assert that the two torch tensors are close. Prints a nice error string if not.
    """
    # check that the device is correct
    assert torch_v.device == dace_v.device, "Tensors are on different devices"

    torch_v = torch_v.detach().cpu().numpy()
    dace_v = dace_v.detach().cpu().numpy()
    np.testing.assert_allclose(dace_v, torch_v, rtol=rtol, atol=atol, err_msg=f"{name} not close")


class GPUStreamPipeline(Pipeline):
    """Schedules, then wires, the GPU streams of an SDFG whose library nodes are expanded."""

    def __init__(self, scheduling_strategy: GPUStreamSchedulingStrategy | None = None):
        strategy = scheduling_strategy or AutoGPUStreamScheduler()
        super().__init__([strategy, GPUStreamWiring(strategy)])


def stream_sync_tasklets(state: dace.SDFGState) -> list[dace.nodes.Tasklet]:
    """The tasklets of ``state`` that synchronize a GPU stream."""
    call = f"{common.get_gpu_backend()}StreamSynchronize("
    return [n for n in state.nodes() if isinstance(n, dace.nodes.Tasklet) and call in n.code.as_string]


def gpu_stream_sdfg(program, strategy: GPUStreamSchedulingStrategy | None = None) -> dace.SDFG:
    """``program`` optimized for the GPU, with its streams scheduled and wired."""
    # Avoid import loop
    from dace.transformation.auto.auto_optimize import auto_optimize

    sdfg = auto_optimize(program.to_sdfg(), dace.dtypes.DeviceType.GPU)
    GPUStreamPipeline(scheduling_strategy=strategy).apply_pass(sdfg, {})
    return sdfg
