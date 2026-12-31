# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A vendor tensor descriptor promises only the alignment its operand pointer has.

The cuTENSOR expansions declared every operand 256-byte aligned. A convolution tap reads its input at an element
offset (``x[:, :, kh:kh + H, kw:kw + W]``), so the pointer sits 8 bytes off: the permutation faulted with
"misaligned address" and the contraction threw from the host, which aborted the process.
"""

import numpy as np
import pytest

import dace
from dace import dtypes
from dace.libraries.linalg import TensorDot, TensorTranspose

# Even inner dimensions so every non-unit stride is a multiple of 16 bytes; with a 256-byte alignment promise,
# cuTENSOR selects vectorized loads that fault on an element-offset (+8 byte) slice pointer.
SHAPE = (2, 16, 16, 34)


def upload_and_download(sdfg: dace.SDFG, names: list[str]) -> tuple[dace.SDFGState, dict[str, dace.nodes.AccessNode]]:
    """A state reading each host array ``n`` into a GPU copy ``n_gpu``; the GPU copies of the result go back."""
    upload = sdfg.add_state("upload", is_start_block=True)
    for name in names:
        host = sdfg.arrays[name]
        sdfg.add_array(f"{name}_gpu", host.shape, host.dtype, storage=dtypes.StorageType.GPU_Global, transient=True)
        upload.add_edge(upload.add_read(name), None, upload.add_write(f"{name}_gpu"), None, dace.Memlet(name))
    state = sdfg.add_state_after(upload, "compute")
    download = sdfg.add_state_after(state, "download")
    download.add_edge(download.add_read("C_gpu"), None, download.add_write("C"), None, dace.Memlet("C_gpu"))
    return state, {name: state.add_read(f"{name}_gpu") for name in names if name != "C"}


@pytest.mark.gpu
@pytest.mark.cutensor
def test_cutensor_permutes_an_operand_at_an_element_offset():
    axes = [1, 0, 2, 3]
    window = (SHAPE[0], SHAPE[1], SHAPE[2], SHAPE[3] - 2)
    sdfg = dace.SDFG("cutensor_permute_offset_operand")
    sdfg.add_array("A", SHAPE, dace.float64)
    sdfg.add_array("C", [window[a] for a in axes], dace.float64)
    state, reads = upload_and_download(sdfg, ["A", "C"])
    node = TensorTranspose("permute", axes=axes)
    node.implementation = "cuTENSOR"
    state.add_edge(
        reads["A"],
        None,
        node,
        "_inp_tensor",
        dace.Memlet(f"A_gpu[0:{SHAPE[0]}, 0:{SHAPE[1]}, 0:{SHAPE[2]}, 1:{SHAPE[3] - 1}]"),
    )
    state.add_edge(node, "_out_tensor", state.add_write("C_gpu"), None, dace.Memlet("C_gpu"))

    a = np.random.default_rng(0).random(SHAPE)
    c = np.zeros([window[a] for a in axes])
    sdfg(A=a, C=c)
    np.testing.assert_allclose(c, np.transpose(a[:, :, :, 1:-1], axes))


@pytest.mark.gpu
@pytest.mark.cutensor
def test_cutensor_contracts_operands_at_an_element_offset():
    sdfg = dace.SDFG("cutensor_contract_offset_operands")
    sdfg.add_array("A", SHAPE, dace.float64)
    sdfg.add_array("B", [18, SHAPE[1]], dace.float64)
    sdfg.add_array("C", [SHAPE[0], SHAPE[2], SHAPE[3] - 2, 16], dace.float64)
    state, reads = upload_and_download(sdfg, ["A", "B", "C"])
    node = TensorDot("contract", left_axes=[1], right_axes=[1])
    node.implementation = "cuTENSOR"
    state.add_edge(
        reads["A"],
        None,
        node,
        "_left_tensor",
        dace.Memlet(f"A_gpu[0:{SHAPE[0]}, 0:{SHAPE[1]}, 0:{SHAPE[2]}, 1:{SHAPE[3] - 1}]"),
    )
    state.add_edge(reads["B"], None, node, "_right_tensor", dace.Memlet(f"B_gpu[1:17, 0:{SHAPE[1]}]"))
    state.add_edge(node, "_out_tensor", state.add_write("C_gpu"), None, dace.Memlet("C_gpu"))

    rng = np.random.default_rng(1)
    a, b = rng.random(SHAPE), rng.random([18, SHAPE[1]])
    c = np.zeros([SHAPE[0], SHAPE[2], SHAPE[3] - 2, 16])
    sdfg(A=a, B=b, C=c)
    np.testing.assert_allclose(c, np.tensordot(a[:, :, :, 1:-1], b[1:17], axes=([1], [1])))


if __name__ == "__main__":
    test_cutensor_permutes_an_operand_at_an_element_offset()
    test_cutensor_contracts_operands_at_an_element_offset()
