# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Host synchronization of device-to-host copies: the first host read of the destination blocks on the copy's stream.

The trisolv shape: scalars copied back and handed to a kernel wrapper, which packs them by value on the host.
Host-to-device copies need none: their consumer runs on the same stream. Codegen only.
"""

import re

import pytest

import dace
from dace import dtypes


def _generated_code(sdfg: dace.SDFG) -> str:
    """The host frame file, where copies, synchronizations and launches are emitted, so positions compare."""
    with dace.config.set_temporary("compiler", "cuda", "implementation", value="experimental"):
        frame = [code for code in sdfg.generate_code() if code.title == "Frame"]
    assert len(frame) == 1, "expected exactly one frame code object"
    return frame[0].clean_code


def _add_kernel(state: dace.SDFGState, label: str, scalar, dst: str) -> None:
    """A GPU_Device map multiplying ``gA`` by the host scalar ``scalar``, writing ``dst``."""
    entry, exit_node = state.add_map(label, dict(i="0:16"), schedule=dtypes.ScheduleType.GPU_Device)
    tasklet = state.add_tasklet(f"{label}_mul", {"a": None, "sc": None}, {"o": None}, "o = a * sc")
    state.add_memlet_path(state.add_read("gA"), entry, tasklet, dst_conn="a", memlet=dace.Memlet("gA[i]"))
    state.add_memlet_path(scalar, entry, tasklet, dst_conn="sc", memlet=dace.Memlet("s[0]"))
    state.add_memlet_path(tasklet, exit_node, state.add_write(dst), src_conn="o", memlet=dace.Memlet(f"{dst}[i]"))


def _scalar_readback_sdfg(
    name: str, num_kernels: int = 1, scalar_storage: dtypes.StorageType = dtypes.StorageType.Register
) -> dace.SDFG:
    """``gA[0]`` copied back to a host scalar, which ``num_kernels`` kernels then consume by value."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("gA", [16], dace.float64, storage=dtypes.StorageType.GPU_Global)
    for idx in range(num_kernels):
        sdfg.add_array(f"gB{idx}", [16], dace.float64, storage=dtypes.StorageType.GPU_Global)
    sdfg.add_scalar("s", dace.float64, storage=scalar_storage, transient=True)

    state = sdfg.add_state("readback")
    scalar = state.add_access("s")
    state.add_nedge(state.add_read("gA"), scalar, dace.Memlet("gA[0] -> [0]"))
    for idx in range(num_kernels):
        _add_kernel(state, f"k{idx}", scalar, f"gB{idx}")
    sdfg.validate()
    return sdfg


def _host_upload_sdfg(name: str) -> dace.SDFG:
    """A host array uploaded to ``gA``, consumed by a kernel on the same stream."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("h", [16], dace.float64)
    sdfg.add_array("gA", [16], dace.float64, storage=dtypes.StorageType.GPU_Global, transient=True)
    sdfg.add_array("gB", [16], dace.float64, storage=dtypes.StorageType.GPU_Global)

    state = sdfg.add_state("upload")
    device = state.add_access("gA")
    state.add_nedge(state.add_read("h"), device, dace.Memlet("h[0:16]"))
    entry, exit_node = state.add_map("k", dict(i="0:16"), schedule=dtypes.ScheduleType.GPU_Device)
    tasklet = state.add_tasklet("double", {"a": None}, {"o": None}, "o = a * 2.0")
    state.add_memlet_path(device, entry, tasklet, dst_conn="a", memlet=dace.Memlet("gA[i]"))
    state.add_memlet_path(tasklet, exit_node, state.add_write("gB"), src_conn="o", memlet=dace.Memlet("gB[i]"))
    sdfg.validate()
    return sdfg


def _device_to_device_sdfg(name: str) -> dace.SDFG:
    """A device-to-device copy followed by a kernel on the same stream; no host ever reads it."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("gA", [16], dace.float64, storage=dtypes.StorageType.GPU_Global)
    sdfg.add_array("gC", [16], dace.float64, storage=dtypes.StorageType.GPU_Global, transient=True)
    sdfg.add_array("gB", [16], dace.float64, storage=dtypes.StorageType.GPU_Global)

    state = sdfg.add_state("d2d")
    device = state.add_access("gC")
    state.add_nedge(state.add_read("gA"), device, dace.Memlet("gA[0:16]"))
    entry, exit_node = state.add_map("k", dict(i="0:16"), schedule=dtypes.ScheduleType.GPU_Device)
    tasklet = state.add_tasklet("double", {"a": None}, {"o": None}, "o = a * 2.0")
    state.add_memlet_path(device, entry, tasklet, dst_conn="a", memlet=dace.Memlet("gC[i]"))
    state.add_memlet_path(tasklet, exit_node, state.add_write("gB"), src_conn="o", memlet=dace.Memlet("gB[i]"))
    sdfg.validate()
    return sdfg


def _host_consumer_sdfg(name: str) -> dace.SDFG:
    """``gA[0]`` copied back to a host scalar, scaled by a host tasklet, then fed to a kernel.

    The trailing kernel keeps the state mixed (GPU -> CPU -> GPU), which the state splitting refuses
    to break apart -- so the host read and the copy stay in one state, with no state boundary to
    synchronize them.
    """
    sdfg = dace.SDFG(name)
    sdfg.add_array("gA", [16], dace.float64, storage=dtypes.StorageType.GPU_Global)
    sdfg.add_array("gB0", [16], dace.float64, storage=dtypes.StorageType.GPU_Global)
    sdfg.add_scalar("copied", dace.float64, storage=dtypes.StorageType.Register, transient=True)
    sdfg.add_scalar("s", dace.float64, storage=dtypes.StorageType.Register, transient=True)

    state = sdfg.add_state("host_read")
    copied = state.add_access("copied")
    state.add_nedge(state.add_read("gA"), copied, dace.Memlet("gA[0] -> [0]"))
    tasklet = state.add_tasklet("scale_on_host", {"sc": None}, {"o": None}, "o = sc * 3.0")
    scalar = state.add_access("s")
    state.add_edge(copied, None, tasklet, "sc", dace.Memlet("copied[0]"))
    state.add_edge(tasklet, "o", scalar, None, dace.Memlet("s[0]"))
    _add_kernel(state, "k0", scalar, "gB0")
    sdfg.validate()
    return sdfg


def _launch_call(label: str) -> str:
    """The wrapper's call site. Its forward declaration takes the state struct by type, not ``__state``.

    The experimental target prefixes the wrapper name with the SDFG name, so the label is matched
    after an arbitrary ``\\w*`` prefix; the trailing ``[\\d_]+`` pins it to the id-suffixed wrapper.
    """
    return rf"__dace_runkernel_\w*{label}_[\d_]+\(__state"


def _position(code: str, pattern: str) -> int:
    match = re.search(pattern, code)
    assert match, f"{pattern!r} was not emitted, so this test is anchored on nothing"
    return match.start()


# Reproducer: fix: host-sync D2H copies at first cpu consumer (6d79741e06)
@pytest.mark.parametrize(
    "scalar_storage",
    [dtypes.StorageType.Register, dtypes.StorageType.CPU_Heap, dtypes.StorageType.CPU_Pinned],
    ids=["register", "cpu_heap", "cpu_pinned"],
)
def test_the_synchronization_is_lazy_rather_than_emitted_at_the_copy(scalar_storage):
    """Exactly one sync guards a D2H copy before its host consumer, naming the copy's stream (including pinned memory)."""
    code = _generated_code(_scalar_readback_sdfg(f"d2h_lazy_{scalar_storage.name}", scalar_storage=scalar_storage))
    copy = re.search(r"Memcpy(?:2D)?Async\([^;]*DeviceToHost[^;]*\)", code)
    assert copy, "no device-to-host copy was emitted, so this test is anchored on nothing"
    launch = _position(code, _launch_call("k0"))
    between = code[copy.end() : launch]
    assert between.count("StreamSynchronize") == 1, "more than one synchronization guards a single copy"
    stream = copy.group(0).rsplit(",", 1)[1].strip().rstrip(")")
    assert re.search(r"StreamSynchronize\(" + re.escape(stream) + r"\)", between), (
        f"the synchronization before the kernel launch does not wait on {stream}"
    )


# Reproducer: fix: host-sync D2H copies at first cpu consumer (6d79741e06)
def test_a_second_consumer_reuses_the_first_synchronization():
    """One sync before the first consumer suffices; the host's program order covers the rest."""
    code = _generated_code(_scalar_readback_sdfg("d2h_two_consumers", num_kernels=2))
    first = _position(code, _launch_call("k0"))
    second = _position(code, _launch_call("k1"))
    assert "StreamSynchronize" not in code[first:second], (
        "the second consumer of an already synchronized copy synchronizes again"
    )


# Reproducer: fix: host-sync D2H copies at first cpu consumer (6d79741e06)
def test_a_host_tasklet_consumer_is_synchronized():
    """A plain host tasklet reading the destination is a host consumer like any other."""
    code = _generated_code(_host_consumer_sdfg("d2h_host_tasklet"))
    copy = _position(code, r"MemcpyAsync\([^;]*DeviceToHost")
    # Either spelling of the tasklet's read of the copy's destination. Whether the connector is
    # inlined (``copied * 3.0``) or bound to a local first (``double sc = copied;``) is a codegen
    # style question; what this test is about is that the read lands after the synchronization.
    read = _position(code, r"copied \s*\*\s*3\.0|\bdouble\s+\w+\s*=\s*copied\s*;")
    sync = _position(code, r"StreamSynchronize")
    assert copy < sync < read, "the host tasklet reads the destination of an unsynchronized copy"


# Reproducer: fix: host-sync D2H copies at first cpu consumer (6d79741e06)
def test_a_host_to_device_copy_is_not_synchronized_before_the_kernel():
    """The kernel is issued on the copy's stream, which orders it without blocking the host."""
    code = _generated_code(_host_upload_sdfg("h2d_no_sync"))
    copy = _position(code, r"MemcpyAsync\([^;]*HostToDevice")
    launch = _position(code, _launch_call("k"))
    assert "StreamSynchronize" not in code[copy:launch], (
        "a host-to-device copy blocks the host before a kernel that the stream already orders after it"
    )


def test_a_device_to_device_copy_is_not_synchronized_before_the_kernel():
    """No host reads a device-to-device copy destination, so a host wait would only serialize the stream."""
    code = _generated_code(_device_to_device_sdfg("d2d_no_sync"))
    copy = _position(code, r"Memcpy(?:2D)?Async\([^;]*DeviceToDevice")
    launch = _position(code, _launch_call("k"))
    assert "StreamSynchronize" not in code[copy:launch], (
        "a device-to-device copy blocks the host before a kernel that the stream already orders after it"
    )
    assert "DeviceToHost" not in code, "the device-to-device fixture emitted a host copy after all"


if __name__ == "__main__":
    for storage in (dtypes.StorageType.Register, dtypes.StorageType.CPU_Heap, dtypes.StorageType.CPU_Pinned):
        test_the_synchronization_is_lazy_rather_than_emitted_at_the_copy(storage)
    test_a_second_consumer_reuses_the_first_synchronization()
    test_a_host_tasklet_consumer_is_synchronized()
    test_a_host_to_device_copy_is_not_synchronized_before_the_kernel()
    test_a_device_to_device_copy_is_not_synchronized_before_the_kernel()
