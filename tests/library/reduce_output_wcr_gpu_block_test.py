# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A per-thread GPU_Device map's Reduce output WCR must fold the old destination value.

Minimal SDFG: a GPU_Device map over two rows holding ``Reduce("min")`` over each row with a min WCR
on its output edge into ``arr[i]``. The expansions already stage an out-edge WCR through a local
transient (``stage_reduce_output_wcr``), so the destination is ``min(arr_old, row_min)``. For old
``arr = [0.25, 0.5]`` and row minima ``[1.0, 2.5]`` the expected result is ``[0.25, 0.5]``, but the
in-kernel block-strided Reduce expansion bypasses staging and emits ``_out = &arr[i]; ...;
_out[0] = bcast_...`` (the identity-seeded row minimum), overwriting the destination with ``[1.0,
2.5]``. The old value is never read or combined.

The test asserts on generated device code, so it needs no GPU.
"""

import re
import tempfile

import pytest

import dace
from dace import Memlet, dtypes
from dace.libraries.standard.nodes.reduce import Reduce


def nested_min_reduce_sdfg(name: str) -> dace.SDFG:
    """``arr[i] = min(arr[i], min(A[i, :]))`` inside a GPU_Device map without a thread-block map."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", (2, 3), dace.float64, storage=dtypes.StorageType.GPU_Global)
    sdfg.add_array("arr", (2,), dace.float64, storage=dtypes.StorageType.GPU_Global)
    state = sdfg.add_state("s")
    entry, exit_node = state.add_map("kernel", {"i": "0:2"}, schedule=dtypes.ScheduleType.GPU_Device)
    reduce = Reduce("redmin", wcr="lambda a, b: min(a, b)", axes=[1], identity=float("inf"))
    state.add_memlet_path(state.add_access("A"), entry, reduce, dst_conn="_in", memlet=Memlet("A[i, 0:3]"))
    state.add_memlet_path(
        reduce,
        exit_node,
        state.add_access("arr"),
        src_conn="_out",
        memlet=Memlet("arr[i]", wcr="lambda a, b: min(a, b)"),
    )
    sdfg.validate()
    return sdfg


def device_code_without_gpu(implementation: str) -> str:
    """Generated CUDA source for one explicit code generator, with device sizing pinned for no GPU."""
    with tempfile.TemporaryDirectory() as folder:
        with dace.config.temporary_config():
            dace.config.Config.set("compiler", "cuda", "implementation", value=implementation)
            dace.config.Config.set("compiler", "cuda", "backend", value="cuda")
            dace.config.Config.set("compiler", "cuda", "chiplet_number", value=1)
            dace.config.Config.set("compiler", "cuda", "device_multiprocessors", value=132)
            dace.config.Config.set("compiler", "cuda", "device_threads_per_multiprocessor", value=2048)
            dace.config.Config.set("compiler", "cuda", "device_blocks_per_multiprocessor", value=32)
            dace.config.Config.set("default_build_folder", value=folder)
            return "\n".join(obj.clean_code for obj in nested_min_reduce_sdfg("gpu_min_reduce_wcr").generate_code())


@pytest.mark.parametrize("implementation", ["legacy", "experimental"])
def test_per_thread_min_reduce_out_wcr_folds_old_destination(implementation):
    """Expected min(old, row_min); actual generated block-strided Reduce overwrites ``arr[i]``."""
    code = device_code_without_gpu(implementation)
    combines_destination = re.search(
        r"reduce_atomic\s*\([^;]*\barr\b"
        r"|Accum\s*<[^>]*ReductionType::Min[^>]*>\([^;]*\barr\b"
        r"|_wcr_fixed<[^>]*ReductionType::Min[^>]*>::reduce(?:_atomic)?\s*\([^;]*\barr\b"
        r"|\?\s*_out\[0\]\s*:"
        r"|=\s*_out\[0\]\s*;",
        code,
        re.DOTALL,
    )
    relevant = [line.strip() for line in code.splitlines() if any(token in line for token in ("_out", "arr", "bcast_"))]
    assert combines_destination, (
        f"{implementation}: expected the min WCR to combine old arr[i] with the row minimum, but the "
        "generated device code overwrites arr[i] with the identity-seeded fold:\n" + "\n".join(relevant[:30])
    )


if __name__ == "__main__":
    test_per_thread_min_reduce_out_wcr_folds_old_destination("legacy")
    test_per_thread_min_reduce_out_wcr_folds_old_destination("experimental")
