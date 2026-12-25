# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""What the host CPU is, and the thresholds of the CPU specialization that depend on it.

A parallel region has to pay for its fork and join, and a map has to give every thread work. The topology these
decisions need comes from the machine that generates the code, through sysfs and ``sysconf``. Two thresholds live
elsewhere: ``libnode_parallelism.PARALLEL_MIN_WORK_PER_REGION``, the iterations that pay for a region, and
``compiler.cpu.parallel_transfer_min_elements``, the elements from which a copy or fill is a parallel loop.
"""

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from dace import symbolic
from dace.sdfg import nodes

#: Cores assumed where the operating system does not tell.
REFERENCE_CORES = 8

#: Iterations per core the collapsed leading axes of a parallel map must provably reach before they stop collapsing
#: more axes (``DecideCpuParallelAxes``).
ITERATIONS_PER_THREAD = 4

#: Bounds of a tile of an innermost axis (``StripMineInterchange``). Powers of two, so every SIMD width up to the
#: lower bound divides a tile and only the last one carries a remainder.
MIN_TILE = 16
MAX_TILE = 256

CPU_ROOT = Path("/sys/devices/system/cpu")
NODE_ROOT = Path("/sys/devices/system/node")


def give_team(shared: nodes.Map, work: Any, least: int, facts: symbolic.Facts) -> bool:
    """Let ``shared`` start its team from ``least`` iterations of ``work`` on. What ``facts`` decide needs no test at
    run time: always, or never.

    :returns: Whether ``shared`` may start a team at all. If not, the caller makes its loop sequential, so that the
              generated code shows a loop of one thread and not a team under ``if(false)``."""
    never = symbolic.provably_le(work, least - 1, facts)
    decided = never or symbolic.provably_le(least, work, facts)
    shared.omp_parallel_if = None if decided else f"({symbolic.symstr(work)}) >= {least}"
    return not never


@dataclass(frozen=True, slots=True)
class CpuTopology:
    """The host's shape, as far as the specialization band needs it.

    :ivar physical_cores: cores that do not share execution resources; the unit a parallel region
                          actually scales on. SMT siblings are NOT counted -- two hyperthreads share
                          one core's memory pipeline, so a bandwidth-bound map gains nothing from
                          the second.
    :ivar logical_cores: what the OS schedules on, SMT siblings included.
    :ivar l1d_bytes: L1 data cache of one core.
    :ivar l2_bytes: L2 of one core (or of the cluster that shares it).
    :ivar llc_bytes: last level cache, usually shared by the whole package.
    :ivar numa_nodes: NUMA domains; more than one means a first-touch policy decides bandwidth.
    """

    physical_cores: int
    logical_cores: int
    l1d_bytes: int
    l2_bytes: int
    llc_bytes: int
    numa_nodes: int


def read_int(path: Path) -> int | None:
    """First integer in ``path``, or ``None`` when it cannot be read."""
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


def read_size(path: Path) -> int | None:
    """A sysfs cache size (``32K``, ``1024K``, ``16M``) in bytes, or ``None``."""
    try:
        raw = path.read_text().strip()
    except OSError:
        return None
    scale = {"K": 1024, "M": 1024**2, "G": 1024**3}.get(raw[-1:].upper())
    try:
        return int(raw[:-1]) * scale if scale else int(raw)
    except ValueError:
        return None


def count_physical_cores() -> int | None:
    """Distinct physical cores, by grouping the SMT siblings sysfs reports for each CPU."""
    groups = set()
    for topo in sorted(CPU_ROOT.glob("cpu[0-9]*/topology")):
        for name in ("core_cpus_list", "thread_siblings_list"):
            try:
                groups.add((topo / name).read_text().strip())
                break
            except OSError:
                continue
    return len(groups) or None


def cache_sizes() -> tuple:
    """``(l1d, l2, llc)`` in bytes from cpu0's cache indices; zeros for levels sysfs does not show."""
    l1d = l2 = llc = 0
    for index in sorted(CPU_ROOT.glob("cpu0/cache/index[0-9]*")):
        level, size = read_int(index / "level"), read_size(index / "size")
        if level is None or not size:
            continue
        try:
            kind = (index / "type").read_text().strip()
        except OSError:
            kind = "Unified"
        if level == 1 and kind in ("Data", "Unified"):
            l1d = max(l1d, size)
        elif level == 2:
            l2 = max(l2, size)
        elif level >= 3:
            llc = max(llc, size)
    return l1d, l2, llc


@lru_cache(maxsize=1, typed=True)
def topology() -> CpuTopology:
    """The host topology, probed once.

    Every field degrades to a usable default rather than raising: this runs inside a compilation
    pipeline, and a machine whose sysfs is absent (a container, a non-Linux host) must still
    compile -- it just gets the reference machine's thresholds.
    """
    logical = os.cpu_count() or REFERENCE_CORES
    physical = count_physical_cores() or logical
    l1d, l2, llc = cache_sizes()
    nodes = len(list(NODE_ROOT.glob("node[0-9]*"))) or 1
    return CpuTopology(
        physical_cores=max(1, physical),
        logical_cores=max(1, logical),
        l1d_bytes=l1d or 32 * 1024,
        l2_bytes=l2 or 1024 * 1024,
        llc_bytes=llc or 16 * 1024**2,
        numa_nodes=nodes,
    )
