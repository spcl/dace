# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Split-DECLARE/ALLOCATE path: a Scope-lifetime GPU transient with a
non-free-symbol shape used across two states must stay visible to the
consuming state's kernel codegen.
"""

import pytest

import dace
from dace.sdfg.state import LoopRegion


def build_split_scope_transient_sdfg():
    L = dace.symbol("L", dace.int64)
    length_sym = dace.symbol("length", dace.int64)
    GPU = dace.dtypes.StorageType.GPU_Global

    sdfg = dace.SDFG("split_scope_lifetime_transient")
    sdfg.add_symbol("L", dace.int64)
    sdfg.add_symbol("length", dace.int64)
    sdfg.add_array("Z", (L,), dace.float64, storage=GPU)
    sdfg.add_array("C", (L,), dace.float64, storage=GPU)
    sdfg.add_array("out", (L,), dace.float64, storage=GPU)
    # Shape on the LoopRegion-assigned (non-free) symbol -> split-alloc path.
    sdfg.add_transient("tmp", (length_sym,), dace.float64, storage=GPU, lifetime=dace.dtypes.AllocationLifetime.Scope)

    init = sdfg.add_state("init", is_start_block=True)
    loop = LoopRegion(
        label="lr",
        condition_expr="length > 0",
        loop_var="length",
        initialize_expr="length = L",
        update_expr="length = length - 1",
    )
    sdfg.add_node(loop)
    sdfg.add_edge(init, loop, dace.InterstateEdge())

    write_tmp = loop.add_state("write_tmp", is_start_block=True)
    z_in = write_tmp.add_read("Z")
    tmp_w = write_tmp.add_write("tmp")
    me, mx = write_tmp.add_map("mul_map", dict(i="0:length"), schedule=dace.ScheduleType.GPU_Device)
    t = write_tmp.add_tasklet("mul", {"a": None}, {"b": None}, "b = a * a")
    write_tmp.add_memlet_path(z_in, me, t, dst_conn="a", memlet=dace.Memlet("Z[i]"))
    write_tmp.add_memlet_path(t, mx, tmp_w, src_conn="b", memlet=dace.Memlet("tmp[i]"))

    read_tmp = loop.add_state("read_tmp")
    tmp_r = read_tmp.add_read("tmp")
    c_in = read_tmp.add_read("C")
    o_w = read_tmp.add_write("out")
    me2, mx2 = read_tmp.add_map("add_map", dict(i="0:length"), schedule=dace.ScheduleType.GPU_Device)
    t2 = read_tmp.add_tasklet("add", {"a": None, "c": None}, {"b": None}, "b = a + c")
    read_tmp.add_memlet_path(tmp_r, me2, t2, dst_conn="a", memlet=dace.Memlet("tmp[i]"))
    read_tmp.add_memlet_path(c_in, me2, t2, dst_conn="c", memlet=dace.Memlet("C[i]"))
    read_tmp.add_memlet_path(t2, mx2, o_w, src_conn="b", memlet=dace.Memlet("out[i]"))

    loop.add_edge(write_tmp, read_tmp, dace.InterstateEdge())
    return sdfg


@pytest.mark.gpu
def test_split_scope_lifetime_transient_across_states():
    import cupy as cp  # Only GPU tests use CuPy

    Z, C, out = cp.arange(8.0), cp.full(8, 3.0), cp.zeros(8)
    with dace.config.set_temporary("compiler", "cuda", "implementation", value="new"):
        build_split_scope_transient_sdfg()(Z=Z, C=C, out=out, L=8)
    assert cp.array_equal(out, Z * Z + C)


# Reproducer (never remove): "Variable tmp has not been defined" for an array the loop sizes (GPU job 968467)
def test_kernels_receive_an_array_declared_apart_from_its_allocation():
    with dace.config.set_temporary("compiler", "cuda", "implementation", value="new"):
        code = "".join(c.clean_code for c in build_split_scope_transient_sdfg().generate_code())
    assert code.count("(__state, Z, tmp, length,") == code.count("(__state, C, out, tmp, length,") == 1


if __name__ == "__main__":
    test_kernels_receive_an_array_declared_apart_from_its_allocation()
    test_split_scope_lifetime_transient_across_states()
