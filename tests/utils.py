# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.

import os
import pathlib
import urllib.parse
import urllib.request

import numpy as np

import dace
from dace.libraries.standard.nodes.sync import STREAM_CONNECTOR, Sync, SyncScope
from dace.transformation.auto.auto_optimize import auto_optimize
from dace.transformation.pass_pipeline import Pipeline
from dace.transformation.passes.gpu_specialization.gpu_stream_wiring import GPUStreamWiring
from dace.transformation.passes.gpu_specialization.insert_host_waits import InsertHostWaits
from dace.transformation.passes.gpu_specialization.read_range_elements_on_host import ReadRangeElementsOnHost
from dace.transformation.passes.insert_explicit_copies import InsertExplicitCopies


def generated(sdfg: dace.SDFG, implementation: str) -> tuple[str, str]:
    """The host and the device code that the GPU code generator ``implementation`` emits for ``sdfg``."""
    with dace.config.set_temporary("compiler", "cuda", "implementation", value=implementation):
        code = sdfg.generate_code()
    return tuple("\n".join(obj.clean_code for obj in code if obj.title == title) for title in ("Frame", "CUDA"))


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


def stream_syncs(state: dace.SDFGState) -> list[Sync]:
    """The :class:`Sync` nodes of ``state`` that wait for a GPU stream."""
    return [n for n in state.nodes() if isinstance(n, Sync) and n.scope == SyncScope.STREAM]


def stream_waits(sdfg: dace.SDFG) -> list[tuple[dace.SDFGState, Sync]]:
    """Every wait for a GPU stream in ``sdfg`` and its nested SDFGs, with its state."""
    return [
        (state, sync) for sub in sdfg.all_sdfgs_recursive() for state in sub.states() for sync in stream_syncs(state)
    ]


def synced_streams(state: dace.SDFGState, sync: Sync) -> list[int]:
    """The indices into ``gpu_streams`` of the streams ``sync`` waits for, one per stream connector."""
    return [
        int(edge.data.subset.min_element()[0])
        for edge in state.in_edges(sync)
        if edge.dst_conn is not None and edge.dst_conn.startswith(STREAM_CONNECTOR)
    ]


def wire_gpu_stream(sdfg: dace.SDFG) -> None:
    """The passes of the new GPU code generator that put the GPU work on its stream and let the host wait for it."""
    Pipeline([ReadRangeElementsOnHost(), InsertExplicitCopies(), GPUStreamWiring(), InsertHostWaits()]).apply_pass(
        sdfg, {}
    )


def gpu_stream_sdfg(program) -> dace.SDFG:
    """``program`` optimized for the GPU, with its streams scheduled and wired."""

    sdfg = auto_optimize(program.to_sdfg(), dace.dtypes.DeviceType.GPU)
    wire_gpu_stream(sdfg)
    return sdfg
