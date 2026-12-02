# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""PromoteHostMapsToKernels: a host map that only relaunches device work becomes the kernel."""

import dace
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.gpu_specialization.promote_host_maps_to_kernels import PromoteHostMapsToKernels

N = dace.symbol("N", dtype=dace.int64, positive=True)


def gather_nest() -> dace.SDFG:
    """``o = a[i]``, its result a scalar argument stored in a register, as the frontend leaves a gather helper."""
    gather = dace.SDFG("gather")
    gather.add_array("a", [N], dace.float64, storage=dace.StorageType.GPU_Global)
    gather.add_scalar("o", dace.float64, storage=dace.StorageType.Register)
    gather.add_symbol("i", dace.int64)
    state = gather.add_state()
    tasklet = state.add_tasklet("read", {"x"}, {"y"}, "y = x")
    state.add_edge(state.add_read("a"), None, tasklet, "x", dace.Memlet("a[i]"))
    state.add_edge(tasklet, "y", state.add_write("o"), None, dace.Memlet("o[0]"))
    return gather


def host_map_relaunching_a_gather() -> tuple[dace.SDFG, dace.nodes.MapEntry]:
    """A host map over ``N`` whose body relaunches, per trip of a loop, a one-thread kernel calling the gather."""
    body = dace.SDFG("body")
    body.add_array("a", [N], dace.float64, storage=dace.StorageType.GPU_Global)
    body.add_array("out", [N], dace.float64, storage=dace.StorageType.GPU_Global)
    body.add_symbol("i", dace.int64)
    loop = LoopRegion("levels", "k < 4", "k", "k = 0", "k = k + 1")
    body.add_node(loop, is_start_block=True)
    state = loop.add_state("launch", is_start_block=True)
    body.add_scalar("g", dace.float64, transient=True, storage=dace.StorageType.Register)
    entry, exit_node = state.add_map("one", {"j": "0:1"}, schedule=dace.ScheduleType.GPU_Device)
    nest = state.add_nested_sdfg(gather_nest(), {"a"}, {"o"}, {"i": "i", "N": "N"})
    add = state.add_tasklet("add", {"x"}, {"y"}, "y = x")
    state.add_memlet_path(state.add_read("a"), entry, nest, dst_conn="a", memlet=dace.Memlet("a[0:N]"))
    g = state.add_access("g")
    state.add_edge(nest, "o", g, None, dace.Memlet("g[0]"))
    state.add_edge(g, None, add, "x", dace.Memlet("g[0]"))
    state.add_memlet_path(
        add, exit_node, state.add_write("out"), src_conn="y", memlet=dace.Memlet("out[i]", wcr="lambda p, q: p + q")
    )

    sdfg = dace.SDFG("promote_register_argument")
    sdfg.add_array("a", [N], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("out", [N], dace.float64, storage=dace.StorageType.GPU_Global)
    outer = sdfg.add_state()
    host, host_exit = outer.add_map("rows", {"i": "0:N"}, schedule=dace.ScheduleType.Sequential)
    call = outer.add_nested_sdfg(body, {"a"}, {"out"}, {"i": "i", "N": "N"})
    outer.add_memlet_path(outer.add_read("a"), host, call, dst_conn="a", memlet=dace.Memlet("a[0:N]"))
    outer.add_memlet_path(call, host_exit, outer.add_write("out"), src_conn="out", memlet=dace.Memlet("out[0:N]"))
    return sdfg, host


def test_a_host_map_whose_nest_returns_a_register_scalar_becomes_the_kernel():
    """icon_velocity_tendencies: the gather helper's register result kept the nproma map on the host, a loop of
    nproma x nlev one-block launches."""
    sdfg, host = host_map_relaunching_a_gather()
    assert PromoteHostMapsToKernels().apply_pass(sdfg, {}) == 1
    assert host.map.schedule == dace.ScheduleType.GPU_Device


if __name__ == "__main__":
    test_a_host_map_whose_nest_returns_a_register_scalar_becomes_the_kernel()
