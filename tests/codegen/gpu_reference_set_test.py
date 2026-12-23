# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Setting a flat reference to a non-C-order GPU array must not be treated as a strided copy.

``lower_loop_cursors`` creates a 1D flat reference per array and sets it at SDFG entry with an
``array -> __dace_flat_array:set`` edge whose memlet covers the whole (ND) array. The CUDA code
generator used to treat that edge as a GPU-to-GPU copy; for Fortran-ordered arrays the strides of
the ND source and the 1D reference are neither both C nor both Fortran order, so it raised
``Tried to implicitly convert edge ... into a Map, but this is not allowed``.
"""

import pytest

import dace

N, M = dace.symbol("N"), dace.symbol("M")


def _make_sdfg(fortran_order: bool) -> dace.SDFG:
    sdfg = dace.SDFG(f"gpu_flat_reference_set_{'f' if fortran_order else 'c'}")
    strides = (1, N) if fortran_order else (M, 1)
    desc_a = sdfg.add_array("A", [N, M], dace.float64, storage=dace.StorageType.GPU_Global, strides=strides)[1]
    sdfg.add_array("B", [N * M], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_reference("flat_A", [desc_a.total_size], dace.float64, storage=dace.StorageType.GPU_Global)

    init = sdfg.add_state("init", is_start_block=True)
    init.add_edge(init.add_read("A"), None, init.add_write("flat_A"), "set", dace.Memlet.from_array("A", desc_a))

    body = sdfg.add_state_after(init, "body")
    body.add_mapped_tasklet(
        "copy",
        dict(i=f"0:{N * M}"),
        inputs=dict(inp=dace.Memlet("flat_A[i]")),
        code="out = inp",
        outputs=dict(out=dace.Memlet("B[i]")),
        external_edges=True,
        schedule=dace.ScheduleType.GPU_Device,
    )
    sdfg.validate()
    return sdfg


@pytest.mark.parametrize("fortran_order", [False, True])
def test_gpu_reference_set_is_not_a_copy(fortran_order: bool):
    sdfg = _make_sdfg(fortran_order)
    with dace.config.set_temporary("compiler", "cuda", "allow_implicit_memlet_to_map", value=False):
        # Code generation only: no GPU is required to hit the error.
        code = sdfg.generate_code()
    host_code = "\n".join(obj.clean_code for obj in code if obj.language == "cpp")
    # Setting the reference assigns a pointer ...
    assert "flat_A = (double *)(A);" in host_code.replace("double*", "double *")
    # ... and neither copies into, nor frees, the (unallocated) reference.
    for line in host_code.splitlines():
        if "flat_A" in line:
            assert "Memcpy" not in line, line
            assert "Free" not in line, line


if __name__ == "__main__":
    test_gpu_reference_set_is_not_a_copy(False)
    test_gpu_reference_set_is_not_a_copy(True)
