# Copyright 2019-2022 ETH Zurich and the DaCe authors. All rights reserved.
"""
Root pytest configuration file.
"""

import ctypes
import os
import random
import re
import shutil
import subprocess
import sys
import time

import pytest


def parse_worker_index(worker_id: str) -> int:
    """Parse the digits in a worker id or MPI rank string (e.g. 'gw3' -> 3, '12' -> 12).

    Falls back to 0 for text with no digits (e.g. the non-xdist 'master' worker id).
    """
    digits = "".join(char for char in worker_id if char.isdigit())
    return int(digits) if digits else 0


def list_cuda_devices() -> list:
    """Enumerate CUDA device indices via `nvidia-smi -L`, without touching CUDA in this process."""
    try:
        result = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return []
    if result.returncode != 0:
        return []
    device_lines = [line for line in result.stdout.splitlines() if line.startswith("GPU ")]
    return [str(index) for index in range(len(device_lines))]


def pick_gpu_worker_device(worker_id: str, device_pool: list) -> str:
    """Round-robin a worker id (xdist worker or MPI rank) onto one device of device_pool."""
    index = parse_worker_index(worker_id)
    return device_pool[index % len(device_pool)]


def resolve_worker_id() -> str:
    """Id that places this process in a device rotation.

    The pytest-xdist worker id if present, else the first set MPI/job-launcher rank env var
    (dace.sdfg.sdfg.LAUNCHER_RANK_VARS, the same list dace itself reads for per-rank build
    folders), else '' if this process is neither an xdist worker nor an MPI rank.
    """
    xdist_worker = os.environ.get("PYTEST_XDIST_WORKER")
    if xdist_worker is not None:
        return xdist_worker
    from dace.sdfg.sdfg import LAUNCHER_RANK_VARS

    for var in LAUNCHER_RANK_VARS:
        rank = os.environ.get(var)
        if rank:
            return rank
    return ""


def visible_device_pool() -> list:
    """Devices this process may be placed on: its CUDA_VISIBLE_DEVICES, else every node device."""
    preset = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if preset.strip():
        return [entry.strip() for entry in preset.split(",") if entry.strip()]
    return list_cuda_devices()


def is_xdist_controller(config: pytest.Config) -> bool:
    """True in the xdist process that only spawns workers, and therefore runs no test itself."""
    return bool(getattr(config.option, "numprocesses", None)) and "PYTEST_XDIST_WORKER" not in os.environ


def pin_worker_to_gpu(controller: bool = False) -> None:
    """Pin this worker process (pytest-xdist or an MPI-launched rank) to a single GPU.

    Without this, every worker/rank sees all GPUs and piles its CUDA context onto device 0, which
    is the root cause of flaky 'invalid device ordinal' failures under high worker/rank counts.
    """
    device_pool = visible_device_pool()
    if len(device_pool) <= 1:
        return
    if controller:
        # Every worker is spawned with this environment. A launcher rank var makes the controller
        # look pinnable (SLURM_PROCID=0 is set for the CI's single task), and narrowing here would
        # hand each worker a one-device pool -- the whole rotation below would then never happen.
        # Republishing the pool also spares each worker an nvidia-smi of its own.
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(device_pool)
        return
    worker_id = resolve_worker_id()
    if not worker_id:
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = pick_gpu_worker_device(worker_id, device_pool)


# TEMPORARY: diagnoses GPU tests that fail with "named symbol not found" (error 500) in CI. Remove with its commit.
# The log tells apart a library that was built without the kernel from a kernel that the CUDA runtime does not find.

GPU_TEST_LOG: list[str] = []  # Tests, builds, and library loads of this process, in order
LIBRARY_RANGES: list[tuple[int, int, str]] = []  # Addresses of every library that this process loaded so far
CURRENT_LIBRARIES: list[str] = []  # Library files that the current test loaded
FAILED_CALLS: list[str] = []  # State of the CUDA runtime at the failed calls of the current test


def fix_hash_seed() -> None:
    """Chooses the hash seed of all xdist workers, so that the order of sets in a CI run can be reproduced."""
    os.environ.setdefault("PYTHONHASHSEED", str(random.randrange(2**32)))


def mapped_range(filename: str) -> tuple[int, int] | None:
    """The addresses at which a library is mapped into this process, or None if it is not."""
    addresses: list[int] = []
    with open("/proc/self/maps") as maps:
        for line in maps:
            fields = line.split(maxsplit=5)
            if len(fields) == 6 and fields[5].strip().removesuffix(" (deleted)") == filename:
                addresses.extend(int(address, 16) for address in fields[0].split("-"))
    return (min(addresses), max(addresses)) if addresses else None


def log_load(filename: str) -> None:
    CURRENT_LIBRARIES.append(filename)
    addresses = mapped_range(filename)
    if addresses is None:
        GPU_TEST_LOG.append(f"  load   {filename}: not found in /proc/self/maps")
        return
    begin, end = addresses
    GPU_TEST_LOG.append(f"  load   {begin:#x}-{end:#x} inode {os.stat(filename).st_ino} {filename}")
    for other_begin, other_end, other in LIBRARY_RANGES:
        if begin < other_end and other_begin < end:
            GPU_TEST_LOG.append(f"         reuses addresses {other_begin:#x}-{other_end:#x} of {other}")
    LIBRARY_RANGES.append((begin, end, filename))


def log_unload(filename: str) -> None:
    state = "unmapped" if mapped_range(filename) is None else "STILL MAPPED"
    GPU_TEST_LOG.append(f"  unload {filename}: {state}")


def kernel_functions(filename: str) -> dict[str, int]:
    """The offsets of the host functions that a library passes to ``cudaLaunchKernel``, by mangled kernel name."""
    symbols = {
        line.split()[-1]: line.split()[0] for line in list_symbols(["nm", filename], " ") if len(line.split()) == 3
    }
    kernels: dict[str, int] = {}
    for symbol in symbols:
        stub = re.fullmatch(r"_ZL?(\d+)(__device_stub__Z.*)", symbol)
        if stub is not None:
            kernel = stub[2][: int(stub[1])].removeprefix("__device_stub_")
            if kernel in symbols:
                kernels[kernel] = int(symbols[kernel], 16)
    return kernels


def query_cuda_kernel(runtime: ctypes.CDLL, address: int) -> str:
    """Asks the CUDA runtime which kernel it has registered for a host function, and whether it can load it."""
    runtime.cudaGetErrorString.restype = ctypes.c_char_p
    name = ctypes.c_char_p()
    name_error = runtime.cudaFuncGetName(ctypes.byref(name), ctypes.c_void_p(address))
    attributes = ctypes.create_string_buffer(4096)  # Larger than cudaFuncAttributes
    load_error = runtime.cudaFuncGetAttributes(attributes, ctypes.c_void_p(address))
    runtime.cudaGetLastError()  # The queries must not leave an error for the next program
    registered = name.value.decode() if name_error == 0 and name.value else f"error {name_error}"
    return f"registered as {registered}, loading it again: {runtime.cudaGetErrorString(load_error).decode()} ({load_error})"


def log_failed_call(filename: str) -> None:
    """Records what is loaded when a call fails, before DaCe unloads the library."""
    addresses = mapped_range(filename)
    if addresses is None:
        FAILED_CALLS.append(f"{filename}: not found in /proc/self/maps")
        return
    FAILED_CALLS.append(f"{filename} at {addresses[0]:#x}-{addresses[1]:#x}")
    with open("/proc/self/maps") as maps:
        mapped = {line.split(maxsplit=5)[5].strip() for line in maps if len(line.split(maxsplit=5)) == 6}
    runtimes = sorted(path for path in mapped if os.path.basename(path).startswith("libcudart"))
    FAILED_CALLS.append(f"  CUDA runtimes: {', '.join(runtimes) or 'NONE'}")
    for kernel, offset in kernel_functions(filename).items():
        for path in runtimes:
            state = query_cuda_kernel(ctypes.CDLL(path), addresses[0] + offset)
            FAILED_CALLS.append(f"  kernel {kernel}: host function {addresses[0] + offset:#x}, {state}")
    FAILED_CALLS.append("  other loaded programs:")
    for other in dict.fromkeys(other for _, _, other in LIBRARY_RANGES if other != filename):
        other_addresses = mapped_range(other)
        if other_addresses is not None:
            FAILED_CALLS.append(f"    {other_addresses[0]:#x}-{other_addresses[1]:#x} {other}")


def install_gpu_diagnostics() -> None:
    """Records how programs are built, and where their libraries are loaded."""
    # Imported here, as this file is also used by processes that do not run GPU tests
    from dace.codegen import command_db, compiled_sdfg, compiler

    library_class = compiled_sdfg.ReloadableDLL
    original_load, original_unload = library_class.load, library_class.unload
    original_replay, original_run_cmake = command_db.replay, compiler.run_cmake

    def load(self):
        was_loaded = self._lib is not None and self._lib.value is not None
        original_load(self)
        if not was_loaded:
            log_load(self._library_filename)

    def unload(self):
        was_loaded = self._lib is not None and self._lib.value is not None
        if was_loaded and isinstance(sys.exc_info()[1], RuntimeError):  # Called by the error handler of ``fast_call``
            log_failed_call(self._library_filename)
        original_unload(self)
        if was_loaded:
            log_unload(self._library_filename)

    def replay(entries, build_folder, jobs):
        succeeded = original_replay(entries, build_folder, jobs)
        GPU_TEST_LOG.append(f"  build  by replay ({'succeeded' if succeeded else 'FAILED'}) in {build_folder}")
        return succeeded

    def run_cmake(cmake_command, build_folder, configure_key, jobs, output_stream):
        GPU_TEST_LOG.append(f"  build  by CMake in {build_folder}")
        original_run_cmake(cmake_command, build_folder, configure_key, jobs, output_stream)

    library_class.load, library_class.unload = load, unload
    command_db.replay, compiler.run_cmake = replay, run_cmake


def list_symbols(command: list[str], keyword: str) -> list[str]:
    """Runs a binary utility, and returns the lines of its output that contain a keyword."""
    executable = shutil.which(command[0]) or f"/usr/local/cuda/bin/{command[0]}"
    try:
        result = subprocess.run([executable, *command[1:]], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as error:
        return [f"{command[0]} failed: {error}"]
    if result.returncode != 0:
        return [f"{command[0]} failed: {result.stderr.strip()[:500]}"]
    return sorted({line.strip() for line in result.stdout.splitlines() if keyword in line}) or ["NONE"]


def describe_library(filename: str) -> list[str]:
    """Lists the kernels that the device code of a library contains, and those that its host code launches."""
    if not os.path.isfile(filename):
        return [f"{filename}: no such file"]
    status = os.stat(filename)
    modified = time.strftime("%H:%M:%S", time.gmtime(status.st_mtime))
    lines = [f"{filename}: inode {status.st_ino}, {status.st_size} bytes, modified {modified} UTC"]
    lines.append("  images in the device code:")
    lines.extend(f"    {line}" for line in list_symbols(["cuobjdump", "--list-elf", "--list-ptx", filename], "file"))
    lines.append("  kernels in the device code:")
    lines.extend(f"    {line}" for line in list_symbols(["cuobjdump", "-elf", filename], ".nv.info._Z"))
    lines.append("  kernels in the host code (offsets of the functions that are launched):")
    lines.extend(f"    {offset:#x} {kernel}" for kernel, offset in kernel_functions(filename).items())
    return lines


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item: pytest.Item) -> None:
    if item.get_closest_marker("gpu") is None:
        return
    if not GPU_TEST_LOG:
        install_gpu_diagnostics()
    CURRENT_LIBRARIES.clear()
    FAILED_CALLS.clear()
    GPU_TEST_LOG.append(f"{time.strftime('%H:%M:%S', time.gmtime())} {item.nodeid}")


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo):
    outcome = yield
    report = outcome.get_result()
    if report.when != "call" or not report.failed or item.get_closest_marker("gpu") is None:
        return
    lines = [
        f"worker {os.environ.get('PYTEST_XDIST_WORKER', 'none')}, process {os.getpid()}, "
        f"PYTHONHASHSEED={os.environ.get('PYTHONHASHSEED', 'random')}, "
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'unset')}"
    ]
    lines.append("At the failed call:")
    lines.extend(FAILED_CALLS or ["no call failed with an error"])
    for filename in dict.fromkeys(CURRENT_LIBRARIES):
        lines.extend(describe_library(filename))
    lines.append("GPU tests of this process:")
    lines.extend(GPU_TEST_LOG)
    report.sections.append(("GPU diagnostics", "\n".join(lines)))


def pytest_configure(config: pytest.Config) -> None:
    controller = is_xdist_controller(config)
    if controller:
        fix_hash_seed()
    pin_worker_to_gpu(controller)
