# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests promotion of program-wide-sized transients to Persistent allocation."""

import numpy as np

import dace
from dace.sdfg import dealias
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.persistent_transients import MakeTransientsPersistent

N = dace.symbol("N")


def loop_with_transient(name: str, shape, symbols=(), lifetime=dace.AllocationLifetime.Scope) -> dace.SDFG:
    """``for i in 0:N: buf[0:4] = a[i]; out[i] = buf[0]`` with ``buf`` shaped by ``shape``.

    The buffer is written and read inside the loop body, so a Scope allocation is a malloc and a
    free on every iteration -- the case the promotion exists for.
    """
    sdfg = dace.SDFG(name)
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("out", [N], dace.float64)
    for sym in symbols:
        sdfg.add_symbol(sym, dace.int64)
    sdfg.add_transient("buf", shape, dace.float64, storage=dace.StorageType.CPU_Heap, lifetime=lifetime)

    loop = LoopRegion("loop", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    writer = body.add_tasklet("w", {"x"}, {"y"}, "y = x * 2.0")
    body.add_edge(body.add_read("a"), None, writer, "x", dace.Memlet("a[i]"))
    access = body.add_access("buf")
    body.add_edge(writer, "y", access, None, dace.Memlet("buf[0]"))
    reader = body.add_tasklet("r", {"x"}, {"y"}, "y = x")
    body.add_edge(access, None, reader, "x", dace.Memlet("buf[0]"))
    body.add_edge(reader, "y", body.add_write("out"), None, dace.Memlet("out[i]"))
    sdfg.validate()
    return sdfg


def allocates_in_init(sdfg: dace.SDFG, name: str) -> bool:
    """Whether ``name``'s allocation sits in the generated ``__dace_init_<name>`` function."""
    code = sdfg.generate_code()[0].clean_code
    head = code.index(f"__dace_init_{sdfg.name}(")
    init = code[head : code.index(f"__dace_exit_{sdfg.name}(", head)]
    return any(f"{name} = new " in line or f"{name} = dace::aligned_new_array<" in line for line in init.splitlines())


def test_free_symbol_sized_transient_is_promoted():
    """The shape reads only N, an argument of the SDFG, so one allocation serves the whole run."""
    sdfg = loop_with_transient("persist_free_symbol", [N])
    assert not allocates_in_init(sdfg, "buf"), "the malloc must start out inside the loop"

    assert MakeTransientsPersistent().apply_pass(sdfg, {})[sdfg.cfg_id] == {"buf"}
    assert sdfg.arrays["buf"].lifetime == dace.AllocationLifetime.Persistent
    assert allocates_in_init(sdfg, "buf")

    a = np.arange(8.0)
    out = np.zeros(8)
    sdfg(a=a, out=out, N=8)
    assert np.allclose(out, a * 2.0)


def test_the_auto_optimize_helper_delegates():
    """``make_transients_persistent`` constructs the pass with a keyword, which a Property-only class
    does not accept -- so this is the only caller shape that exercises the explicit ``__init__``."""
    from dace.transformation.auto.auto_optimize import make_transients_persistent

    sdfg = loop_with_transient("persist_helper", [N])
    assert make_transients_persistent(sdfg, dace.DeviceType.CPU)[sdfg.cfg_id] == {"buf"}
    assert sdfg.arrays["buf"].lifetime == dace.AllocationLifetime.Persistent


def test_the_helper_reports_every_cfg_id():
    """Callers index the returned mapping by cfg_id, so it must cover the whole tree even where
    nothing qualified -- the Pass itself omits those, and returns None when none did."""
    from dace.transformation.auto.auto_optimize import make_transients_persistent

    sdfg = loop_with_transient("persist_coverage", ["M"], symbols=("M",))
    loop = next(n for n in sdfg.nodes() if isinstance(n, LoopRegion))
    loop.add_edge(loop.nodes()[0], loop.add_state("bump"), dace.InterstateEdge(assignments={"M": "M + 1"}))

    assert MakeTransientsPersistent().apply_pass(sdfg, {}) is None
    result = make_transients_persistent(sdfg, dace.DeviceType.CPU)
    assert set(result) == {nsdfg.cfg_id for nsdfg in sdfg.all_sdfgs_recursive()}
    assert result[sdfg.cfg_id] == set()


def test_constant_sized_transient_is_promoted():
    """A compile-time constant size qualifies trivially -- it reads no symbol at all."""
    sdfg = loop_with_transient("persist_constant", [4])
    assert MakeTransientsPersistent().apply_pass(sdfg, {})[sdfg.cfg_id] == {"buf"}
    assert sdfg.arrays["buf"].lifetime == dace.AllocationLifetime.Persistent


def test_reassigned_size_symbol_is_not_promoted():
    """``M`` is free at the top level, but the loop's back edge reassigns it every iteration, so the
    init-time size would be whatever it held on entry."""
    sdfg = loop_with_transient("persist_reassigned", ["M"], symbols=("M",))
    loop = next(n for n in sdfg.nodes() if isinstance(n, LoopRegion))
    loop.add_edge(loop.nodes()[0], loop.add_state("bump"), dace.InterstateEdge(assignments={"M": "M + 1"}))

    assert MakeTransientsPersistent().apply_pass(sdfg, {}) is None
    assert sdfg.arrays["buf"].lifetime == dace.AllocationLifetime.Scope
    assert not allocates_in_init(sdfg, "buf")


def test_loop_variable_sized_nested_transient_is_not_promoted():
    """The nested SDFG's ``K`` is free THERE, but symbol_mapping binds it to the enclosing loop
    variable, so the size changes on every execution of the allocation site."""
    sdfg = dace.SDFG("persist_nested_loop_var")
    sdfg.add_array("out", [N], dace.float64)

    nest = dace.SDFG("nest")
    nest.add_symbol("K", dace.int64)
    nest.add_array("o", [1], dace.float64)
    nest.add_transient("buf", ["K"], dace.float64, storage=dace.StorageType.CPU_Heap)
    nstate = nest.add_state("n", is_start_block=True)
    writer = nstate.add_tasklet("w", {}, {"y"}, "y = 1.0")
    access = nstate.add_access("buf")
    nstate.add_edge(writer, "y", access, None, dace.Memlet("buf[0]"))
    reader = nstate.add_tasklet("r", {"x"}, {"y"}, "y = x")
    nstate.add_edge(access, None, reader, "x", dace.Memlet("buf[0]"))
    nstate.add_edge(reader, "y", nstate.add_write("o"), None, dace.Memlet("o[0]"))

    loop = LoopRegion("loop", "i < N", "i", "i = 1", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    node = body.add_nested_sdfg(nest, inputs=set(), outputs={"o"}, symbol_mapping={"K": "i"})
    body.add_edge(node, "o", body.add_write("out"), None, dace.Memlet("out[i]"))
    dealias.integrate_nested_sdfg(nest)
    sdfg.validate()

    assert MakeTransientsPersistent().apply_pass(sdfg, {}) is None
    assert nest.arrays["buf"].lifetime == dace.AllocationLifetime.Scope


def test_stronger_lifetimes_are_not_demoted():
    for lifetime in (dace.AllocationLifetime.Global, dace.AllocationLifetime.External):
        sdfg = loop_with_transient(f"persist_keep_{lifetime.name}", [N], lifetime=lifetime)
        assert MakeTransientsPersistent().apply_pass(sdfg, {}) is None
        assert sdfg.arrays["buf"].lifetime == lifetime


def map_with_transient(name: str, schedule: dace.ScheduleType) -> dace.SDFG:
    """``map i in 0:M: buf[0] = a[i] + 1; out[i] = buf[0]`` with the heap buffer ``buf[N]`` inside the map."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("a", ["M"], dace.float64)
    sdfg.add_array("out", ["M"], dace.float64)
    sdfg.add_transient("buf", [N], dace.float64, storage=dace.StorageType.CPU_Heap)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("rows", {"i": "0:M"}, schedule=schedule)
    put = state.add_tasklet("put", {"v"}, {"b"}, "b = v + 1")
    take = state.add_tasklet("take", {"b"}, {"o"}, "o = b")
    buf = state.add_access("buf")
    state.add_memlet_path(state.add_read("a"), entry, put, dst_conn="v", memlet=dace.Memlet("a[i]"))
    state.add_edge(put, "b", buf, None, dace.Memlet("buf[0]"))
    state.add_edge(buf, None, take, "b", dace.Memlet("buf[0]"))
    state.add_memlet_path(take, exit_node, state.add_write("out"), src_conn="o", memlet=dace.Memlet("out[i]"))
    sdfg.validate()
    return sdfg


def test_a_buffer_under_sequential_maps_only_is_promoted():
    """One iteration at a time: a single buffer serves them all, instead of a malloc and a free per iteration."""
    sdfg = map_with_transient("persist_under_sequential_map", dace.ScheduleType.Sequential)
    assert MakeTransientsPersistent().apply_pass(sdfg, {})[sdfg.cfg_id] == {"buf"}
    assert allocates_in_init(sdfg, "buf")
    a = np.arange(5.0)
    out = np.zeros(5)
    sdfg(a=a, out=out, M=5, N=7)
    assert np.allclose(out, a + 1)


def test_a_buffer_under_a_parallel_map_is_not_promoted():
    """Iterations of a parallel map run at once, each with its own buffer."""
    sdfg = map_with_transient("persist_under_parallel_map", dace.ScheduleType.CPU_Multicore)
    assert MakeTransientsPersistent().apply_pass(sdfg, {}) is None


def unit_buffer(name: str, storage: dace.StorageType, setzero: bool = False) -> dace.SDFG:
    """``buf[0] = a[0] * 2; out[0] = buf[0]`` through the one-element transient ``buf`` in ``storage``."""
    sdfg = loop_with_transient(name, [1])
    sdfg.arrays["buf"].storage = storage
    next(n for s in sdfg.states() for n in s.data_nodes() if n.data == "buf").setzero = setzero
    return sdfg


def test_a_single_device_element_is_promoted():
    """One device element is otherwise a device allocation and free per execution of its scope."""
    sdfg = unit_buffer("persist_unit_device", dace.StorageType.GPU_Global)
    assert MakeTransientsPersistent().apply_pass(sdfg, {})[sdfg.cfg_id] == {"buf"}
    assert sdfg.arrays["buf"].lifetime == dace.AllocationLifetime.Persistent


def test_a_single_host_or_zeroed_device_element_is_not_promoted():
    """A host element is a stack scalar already; a zeroed device element is zeroed per execution of its scope."""
    for name, storage, setzero in (
        ("persist_unit_host", dace.StorageType.CPU_Heap, False),
        ("persist_unit_device_zeroed", dace.StorageType.GPU_Global, True),
    ):
        sdfg = unit_buffer(name, storage, setzero)
        assert MakeTransientsPersistent().apply_pass(sdfg, {}) is None
        assert sdfg.arrays["buf"].lifetime == dace.AllocationLifetime.Scope


def kernel_reading_device_buffer(name: str, host_access: bool) -> dace.SDFG:
    """A loop over ``i`` around a ``GPU_Device`` map whose body reads ``buf[j]`` through an access node inside the
    kernel, copied in from ``a`` there or, with ``host_access``, outside every map."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("a", [N], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("out", [N], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_transient("buf", [N], dace.float64, storage=dace.StorageType.GPU_Global)
    loop = LoopRegion("loop", "i < 3", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    entry, exit_node = body.add_map("kernel", {"j": "0:N"}, schedule=dace.ScheduleType.GPU_Device)
    inside = body.add_access("buf")
    tasklet = body.add_tasklet("t", {"x"}, {"y"}, "y = x + 1.0")
    source = body.add_read("buf") if host_access else body.add_read("a")
    body.add_memlet_path(source, entry, inside, memlet=dace.Memlet(f"{source.data}[j]"))
    body.add_edge(inside, None, tasklet, "x", dace.Memlet("buf[j]"))
    body.add_memlet_path(tasklet, exit_node, body.add_write("out"), src_conn="y", memlet=dace.Memlet("out[j]"))
    if host_access:
        body.add_nedge(body.add_read("a"), source, dace.Memlet("a[0:N]"))
    sdfg.validate()
    return sdfg


# Reproducer: VT's cfl_clipping, a device array a host copy and a kernel share, was allocated once per block
def test_a_device_buffer_a_host_access_shares_with_a_kernel_is_promoted():
    """The host allocates the buffer its access outside the kernel needs; the kernel reads that one buffer."""
    sdfg = kernel_reading_device_buffer("persist_device_shared_with_kernel", host_access=True)
    assert MakeTransientsPersistent().apply_pass(sdfg, {})[sdfg.cfg_id] == {"buf"}


def test_a_device_buffer_only_a_kernel_accesses_is_not_promoted():
    """Every access inside the kernel: the buffer may be each thread's own."""
    sdfg = kernel_reading_device_buffer("persist_device_kernel_only", host_access=False)
    assert MakeTransientsPersistent().apply_pass(sdfg, {}) is None


if __name__ == "__main__":
    test_free_symbol_sized_transient_is_promoted()
    test_the_auto_optimize_helper_delegates()
    test_the_helper_reports_every_cfg_id()
    test_constant_sized_transient_is_promoted()
    test_reassigned_size_symbol_is_not_promoted()
    test_loop_variable_sized_nested_transient_is_not_promoted()
    test_stronger_lifetimes_are_not_demoted()
    test_a_buffer_under_sequential_maps_only_is_promoted()
    test_a_buffer_under_a_parallel_map_is_not_promoted()
    test_a_single_device_element_is_promoted()
    test_a_single_host_or_zeroed_device_element_is_not_promoted()
    test_a_device_buffer_a_host_access_shares_with_a_kernel_is_promoted()
    test_a_device_buffer_only_a_kernel_accesses_is_not_promoted()
