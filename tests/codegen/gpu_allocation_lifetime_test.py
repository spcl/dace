# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests allocation lifetimes of transients that GPU kernels use."""

import itertools
import re
import warnings

import numpy as np
import pytest

import dace
from dace.dtypes import AllocationLifetime, ScheduleType, StorageType
from dace.sdfg.state import LoopRegion

LIFETIMES = {
    "automatic": AllocationLifetime.Automatic,
    "scope": AllocationLifetime.Scope(levels_up=0),
    "state": AllocationLifetime.Scope(levels_up=-1),
    "region": AllocationLifetime.Region(levels_up=0),
    "sdfg": AllocationLifetime.Region(levels_up=-1),
}
STORAGES = (StorageType.Register, StorageType.GPU_Shared, StorageType.GPU_Global)


def _kernel(kind: str, storage: StorageType, lifetime: AllocationLifetime, name: str) -> dace.SDFG:
    """
    Creates a kernel that writes ``A[i] = i + 2`` through the transient ``tmp``.

    :param kind: ``flat`` uses the array directly in the kernel. The others use it in a nested SDFG in the kernel, which
                 becomes a device function: in a loop with one or two states, in a loop that carries the contents, or in
                 a thread block map.
    """
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [16], dace.float64, storage=StorageType.GPU_Global)
    state = sdfg.add_state("main")
    entry, exit_node = state.add_map("kernel", {"i": "0:16"}, schedule=ScheduleType.GPU_Device)

    def add_uses(write_state: dace.SDFGState, read_state: dace.SDFGState, value: str, index: str = "0"):
        """Adds tasklets that write and read ``tmp``."""
        write = write_state.add_tasklet("write", {}, {"out"}, f"out = {value}")
        access = write_state.add_access("tmp")
        write_state.add_edge(write, "out", access, None, dace.Memlet(f"tmp[{index}]"))
        read = read_state.add_tasklet("read", {"inp"}, {"out"}, "out = inp")
        access = access if read_state is write_state else read_state.add_access("tmp")
        read_state.add_edge(access, None, read, "inp", dace.Memlet(f"tmp[{index}]"))
        return write, read

    if kind == "flat":
        sdfg.add_transient("tmp", [4], dace.float64, storage=storage, lifetime=lifetime)
        write, read = add_uses(state, state, "i + 2")
        state.add_nedge(entry, write, dace.Memlet())
        state.add_memlet_path(read, exit_node, state.add_access("A"), src_conn="out", memlet=dace.Memlet("A[i]"))
        return sdfg

    nested = dace.SDFG("nested")
    nested.add_array("A", [16], dace.float64, storage=StorageType.GPU_Global)
    nested.add_symbol("i", dace.int64)
    nested.add_transient("tmp", [4], dace.float64, storage=storage, lifetime=lifetime)
    if kind == "thread block":
        body = nested.add_state("body")
        block_entry, block_exit = body.add_map("block", {"b": "0:1"}, schedule=ScheduleType.GPU_ThreadBlock)
        write, read = add_uses(body, body, "i + 2")
        body.add_nedge(block_entry, write, dace.Memlet())
        body.add_memlet_path(read, block_exit, body.add_access("A"), src_conn="out", memlet=dace.Memlet("A[i]"))
    else:
        nested.add_symbol("t", dace.int64)
        loop = LoopRegion("loop", "t < 3", "t", "t = 0", "t = t + 1")
        nested.add_node(loop, is_start_block=True)
        body = loop.add_state("body", is_start_block=True)
        last = loop.add_state_after(body) if kind == "two states" else body
        if kind == "carried":
            add = body.add_tasklet("add", {"inp"}, {"out"}, "out = (i if t == 0 else inp + 1)")
            body.add_edge(body.add_access("tmp"), None, add, "inp", dace.Memlet("tmp[0]"))
            access = body.add_access("tmp")
            body.add_edge(add, "out", access, None, dace.Memlet("tmp[0]"))
            body.add_nedge(access, body.add_access("A"), dace.Memlet("tmp[0] -> [i]"))
        else:
            _, read = add_uses(body, last, "i + t")
            last.add_edge(read, "out", last.add_access("A"), None, dace.Memlet("A[i]"))
    node = state.add_nested_sdfg(nested, {}, {"A"}, symbol_mapping={"i": "i"})
    state.add_nedge(entry, node, dace.Memlet())
    state.add_memlet_path(node, exit_node, state.add_access("A"), src_conn="A", memlet=dace.Memlet("A[0:16]"))
    return sdfg


def _generate(sdfg: dace.SDFG) -> tuple[str, str, list[str]]:
    """Returns the generated host code, device code, and warnings about lifetimes."""
    with dace.config.set_temporary("compiler", "cuda", "backend", value="cuda"):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            code = sdfg.generate_code()
    messages = [str(message.message) for message in caught if "lifetime" in str(message.message)]
    host = "\n".join(c.clean_code for c in code if c.title == "Frame")
    device = "\n".join(c.clean_code for c in code if c.title == "CUDA")
    return host, device, messages


ARRAY_DECLARATION = r"double tmp\[\d+\]"


@pytest.mark.parametrize("storage", (StorageType.Register, StorageType.GPU_Shared), ids=lambda storage: storage.name)
@pytest.mark.parametrize("lifetime", LIFETIMES)
def test_kernel_memory_stays_in_kernel(lifetime, storage):
    """Host code cannot allocate registers or shared memory for a kernel."""
    host, device, messages = _generate(_kernel("flat", storage, LIFETIMES[lifetime], "kernel_memory"))
    assert not re.search(r"\btmp\b", host)
    assert len(re.findall(ARRAY_DECLARATION, device)) == 1
    assert any("outside of a kernel" in message for message in messages) == (lifetime in ("state", "region", "sdfg"))


@pytest.mark.parametrize("lifetime", LIFETIMES)
def test_global_memory_outside_of_kernel(lifetime):
    """All iterations use the same element, so an allocation outside of the kernel needs memory for every iteration."""
    host, device, messages = _generate(_kernel("flat", StorageType.GPU_Global, LIFETIMES[lifetime], "global_memory"))
    is_outside = lifetime in ("state", "region", "sdfg")
    assert bool(re.search(r"cudaMalloc\(\(void\*\*\)&tmp, 64 \* sizeof\(double\)\)", host + device)) == is_outside
    assert bool(re.search(ARRAY_DECLARATION, device)) != is_outside
    assert not messages


@pytest.mark.parametrize("storage", STORAGES, ids=lambda storage: storage.name)
@pytest.mark.parametrize("lifetime", LIFETIMES)
@pytest.mark.parametrize("kind", ("loop", "two states", "thread block"))
def test_device_function(kind, lifetime, storage):
    """Arrays of nested SDFGs in kernels are declared once, in the device function."""
    host, device, messages = _generate(_kernel(kind, storage, LIFETIMES[lifetime], "device_function"))
    assert not re.search(r"\btmp\b", host)
    ((declaration, function),) = [
        (match.start(), device.rfind("DACE_DFI void", 0, match.start()))
        for match in re.finditer(ARRAY_DECLARATION, device)
    ]
    assert function >= 0
    assert "tmp = nullptr" not in device
    in_loop = "for (t = 0" in device[function:declaration]
    assert in_loop == (kind == "loop" and lifetime in ("scope", "state", "region"))
    if kind == "two states":
        assert any("tmp" in message for message in messages) == (lifetime in ("scope", "state", "region"))


def test_array_that_kernel_cannot_allocate():
    """Arrays of symbolic size move out of the kernel, even if the lifetime chooses a scope in the kernel."""
    sdfg = _kernel("flat", StorageType.Register, LIFETIMES["scope"], "symbolic_size")
    sdfg.add_symbol("N", dace.int64)
    sdfg.arrays["tmp"].set_shape([dace.symbolic.symbol("N", dace.int64)])
    host, device, messages = _generate(sdfg)
    assert "cudaMalloc((void**)&tmp" in host + device
    assert any("allocated outside of a GPU kernel" in message for message in messages)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "kind, storage, lifetime",
    (
        ("flat", StorageType.Register, "state"),
        ("flat", StorageType.GPU_Global, "scope"),
        ("flat", StorageType.GPU_Global, "state"),
        ("flat", StorageType.GPU_Global, "sdfg"),
        ("two states", StorageType.Register, "region"),
        ("two states", StorageType.GPU_Global, "automatic"),
        ("carried", StorageType.Register, "automatic"),
        ("carried", StorageType.GPU_Global, "automatic"),
        ("carried", StorageType.GPU_Global, "sdfg"),
        ("thread block", StorageType.Register, "region"),
    ),
)
def test_run(kind, storage, lifetime):
    sdfg = _kernel(kind, storage, LIFETIMES[lifetime], f"run_{kind}_{storage.name}_{lifetime}".replace(" ", "_"))
    sdfg.add_array("result", [16], dace.float64)
    last = sdfg.add_state_after(sdfg.sink_nodes()[0])
    last.add_nedge(last.add_access("A"), last.add_access("result"), dace.Memlet("A[0:16]"))
    sdfg.arrays["A"].transient = True
    result = np.zeros(16)
    sdfg(result=result)
    assert result.tolist() == [i + 2 for i in range(16)]


# Reproducer (never remove): the kernel parameter of a nested SDFG's global array was named unlike in the kernel body (#2259 review, F12)
@pytest.mark.parametrize("lifetime", (AllocationLifetime.Global, AllocationLifetime.Persistent))
@pytest.mark.parametrize("implementation", ("old", "new"))
def test_kernel_parameter_of_a_nested_program_long_array(implementation, lifetime):
    nested = dace.SDFG("inner")
    nested.add_array("A", [16], dace.float64, storage=StorageType.GPU_Global)
    nested.add_transient("tmp", [16], dace.float64, storage=StorageType.GPU_Global, lifetime=lifetime)
    fill = nested.add_state()
    fill.add_mapped_tasklet(
        "fill",
        {"i": "0:16"},
        {"a": dace.Memlet("A[i]")},
        "t = a + 1",
        {"t": dace.Memlet("tmp[i]")},
        schedule=ScheduleType.GPU_Device,
        external_edges=True,
    )
    # Two states and a host map around the nested SDFG keep it from being inlined
    drain = nested.add_state_after(fill)
    drain.add_nedge(drain.add_read("tmp"), drain.add_write("A"), dace.Memlet("A[0:16]"))
    sdfg = dace.SDFG(f"nested_{lifetime.name.lower()}_parameter")
    sdfg.add_array("A", [16], dace.float64, storage=StorageType.GPU_Global)
    state = sdfg.add_state()
    node = state.add_nested_sdfg(nested, {"A"}, {"A"})
    entry, exit_node = state.add_map("repeat", {"k": "0:2"}, schedule=ScheduleType.Sequential)
    state.add_memlet_path(state.add_read("A"), entry, node, dst_conn="A", memlet=dace.Memlet("A[0:16]"))
    state.add_memlet_path(node, exit_node, state.add_write("A"), src_conn="A", memlet=dace.Memlet("A[0:16]"))
    with dace.config.set_temporary("compiler", "cuda", "implementation", value=implementation):
        _, device, _ = _generate(sdfg)
    ((parameters, body),) = re.findall(r"__global__ void[^\n]*?fill_map\w*\(([^\n]*)\) \{(.*?)\n\}", device, re.DOTALL)
    name = re.search(r"(\w*tmp)\[", body).group(1)
    assert re.search(rf"\* (__restrict__ )?{name}\b", parameters), parameters


# Reproducer (never remove): a zeroed GPU array was zeroed on the default stream, unordered with its kernels (#2259 review, F11)
@pytest.mark.parametrize("implementation", ("old", "new"))
def test_zeroing_is_queued_on_the_stream_of_the_kernels(implementation):
    sdfg = dace.SDFG(f"zeroed_{implementation}")
    sdfg.add_array("A", [16], dace.float64, storage=StorageType.GPU_Global)
    sdfg.add_transient("tmp", [16], dace.float64, storage=StorageType.GPU_Global)
    state = sdfg.add_state()
    state.add_mapped_tasklet(
        "add",
        {"i": "0:16"},
        {"a": dace.Memlet("A[i]")},
        "t = a",
        {"t": dace.Memlet("tmp[i]", wcr="lambda x, y: x + y")},
        schedule=ScheduleType.GPU_Device,
        external_edges=True,
    )
    tmp = next(n for n in state.data_nodes() if n.data == "tmp")
    tmp.setzero = True
    state.add_nedge(tmp, state.add_write("A"), dace.Memlet("A[0:16]"))
    with dace.config.set_temporary("compiler", "cuda", "implementation", value=implementation):
        host, _, _ = _generate(sdfg)
    # The old generator runs the kernels of a single component on the default stream, the new one on stream 0
    stream = "nullptr" if implementation == "old" else r"__state->gpu_context->streams\[0\]"
    assert re.search(rf"cudaMemsetAsync\((__state->__0_)?tmp, 0, [^;]*, {stream}\)\);", host), host


if __name__ == "__main__":
    for lifetime_name in LIFETIMES:
        test_kernel_memory_stays_in_kernel(lifetime_name, StorageType.Register)
        test_kernel_memory_stays_in_kernel(lifetime_name, StorageType.GPU_Shared)
        test_global_memory_outside_of_kernel(lifetime_name)
    for uses, lifetime_name, memory in itertools.product(("loop", "two states", "thread block"), LIFETIMES, STORAGES):
        test_device_function(uses, lifetime_name, memory)
    test_array_that_kernel_cannot_allocate()
    test_run("flat", StorageType.GPU_Global, "sdfg")
    test_run("carried", StorageType.Register, "automatic")
    for generator, lasting in itertools.product(
        ("old", "new"), (AllocationLifetime.Global, AllocationLifetime.Persistent)
    ):
        test_kernel_parameter_of_a_nested_program_long_array(generator, lasting)
    for generator in ("old", "new"):
        test_zeroing_is_queued_on_the_stream_of_the_kernels(generator)
