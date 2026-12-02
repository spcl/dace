# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""How many thread blocks of a given width the target GPU holds resident at once.

A grid of that many blocks fills the device once: a grid-strided kernel launches no more, and a buffer with one
slot per block is sized by it. The device is the one visible when the SDFG is compiled, asked through the GPU
runtime's attribute query in a child process (a pass asks once per run and hands the limits down); compiling without
one needs the ``compiler.cuda.device_*`` configuration to describe it.
"""

import subprocess
import sys
from dataclasses import dataclass

from dace.config import Config

#: ``(multiprocessors, threads per multiprocessor, blocks per multiprocessor)`` attribute ids of each runtime: the
#: ``cudaDeviceAttr`` values, and the ``hipDeviceAttribute_t`` ones (fixed since ROCm 5).
ATTRIBUTES = {"cuda": (16, 39, 106), "hip": (63, 57, 25)}

#: Prints each attribute of device 0, or nothing on the first failing query: ``argv`` is the runtime library, the
#: backend and the attribute ids.
QUERY = """
import ctypes, sys
get = ctypes.CDLL(sys.argv[1])[sys.argv[2] + "DeviceGetAttribute"]
for attribute in sys.argv[3:]:
    value = ctypes.c_int(0)
    if get(ctypes.byref(value), ctypes.c_int(int(attribute)), ctypes.c_int(0)) != 0:
        break
    print(value.value)
"""


@dataclass(frozen=True, slots=True)
class DeviceLimits:
    """The residency limits of one GPU; a block limit of 0 is none."""

    multiprocessors: int
    threads_per_multiprocessor: int
    blocks_per_multiprocessor: int

    @property
    def resident_threads(self) -> int:
        """Threads resident at once over all multiprocessors: the device is full with this many."""
        return self.multiprocessors * self.threads_per_multiprocessor

    def resident_blocks(self, block_threads: int) -> int:
        """Blocks of ``block_threads`` threads resident at once over all multiprocessors, at least one each."""
        per_multiprocessor = self.threads_per_multiprocessor // block_threads
        if self.blocks_per_multiprocessor > 0:
            per_multiprocessor = min(per_multiprocessor, self.blocks_per_multiprocessor)
        return self.multiprocessors * max(1, per_multiprocessor)


def query_device() -> DeviceLimits | None:
    """The limits of the first visible GPU, from its runtime library; ``None`` without one."""
    from dace.codegen.common import get_gpu_backend, get_gpu_runtime

    try:
        backend = get_gpu_backend()
        runtime = get_gpu_runtime()
    except (RuntimeError, OSError):
        return None
    # The runtime is cached per process: a HIP render on a CUDA machine asks the cudart loaded earlier for HIP's
    # ``hipDeviceGetAttribute``. No visible GPU of the target's backend, so no limits.
    if runtime.backend != backend:
        return None
    # A child process asks: a GPU context in the compiling process breaks every child it forks later (CUDA and HIP do
    # not survive ``fork``), such as a test harness running the compiled program in a forked child
    attributes = [str(attribute) for attribute in ATTRIBUTES[backend]]
    query = subprocess.run(
        [sys.executable, "-I", "-c", QUERY, runtime.path, backend, *attributes], capture_output=True, text=True
    )
    values = [int(value) for value in query.stdout.split()]
    if query.returncode != 0 or len(values) != len(attributes):
        return None
    multiprocessors, threads, blocks = values
    # HIP derives its block limit as resident threads over the WIDEST block (2048 / 1024 = 2 on CDNA), which is no
    # limit on narrower blocks: on HIP the threads bound residency alone.
    if backend == "hip":
        blocks = 0
    return DeviceLimits(multiprocessors, threads, blocks) if multiprocessors > 0 and threads > 0 else None


def device_limits() -> DeviceLimits:
    """The target GPU's limits: the ``compiler.cuda.device_*`` keys when ``device_multiprocessors`` is set, else the
    visible GPU's.

    :raises RuntimeError: No GPU is visible and ``compiler.cuda.device_multiprocessors`` is unset.
    """
    multiprocessors = Config.get("compiler", "cuda", "device_multiprocessors")
    threads = Config.get("compiler", "cuda", "device_threads_per_multiprocessor")
    blocks = Config.get("compiler", "cuda", "device_blocks_per_multiprocessor")
    if multiprocessors > 0:
        return DeviceLimits(multiprocessors, threads, blocks)
    visible = query_device()
    if visible is not None:
        return visible
    raise RuntimeError(
        "No GPU is visible to size grids and per-block buffers by: when compiling without one, set "
        "compiler.cuda.device_multiprocessors to the target's SM / CU count (and "
        "compiler.cuda.device_threads_per_multiprocessor and device_blocks_per_multiprocessor if they differ from "
        "2048 and 32)."
    )


def resident_blocks(block_threads: int) -> int:
    """Blocks of ``block_threads`` threads the target GPU holds resident at once (one device query)."""
    return device_limits().resident_blocks(block_threads)
