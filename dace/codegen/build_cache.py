# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Machine-global build caches shared by both build backends.

Two things are expensive to produce and identical across the SDFGs built on one machine:

* the precompiled ``<dace/dace.h>``. The runtime umbrella header dominates the compile time of a
  small kernel (~1s of parsing and template instantiation), and every generated translation unit
  includes it;
* CMake's configure results -- the ``project()`` compiler/ABI detection plus every
  ``find_package`` -- which a fresh build folder otherwise repeats for every single SDFG.

Both are cached outside the build folder, keyed on everything that can change them, so the Nth
SDFG pays neither cost. Both caches are advisory: a stale or mismatched PCH is ignored by the
compiler, and a stale configure seed is simply re-derived by CMake, so a cache miss or a bad
entry can only cost speed, never correctness.

The cache lives in RAM (``/dev/shm``) by default. On HPC nodes the user cache dir is usually
NFS-backed ``$HOME``, and re-reading a ~100 MB PCH over NFS for every translation unit costs more
than the PCH saves. Override the root with ``DACE_BUILD_CACHE_DIR``.
"""

import hashlib
import os
import shutil

#: The runtime umbrella, force-included as ``-iquote <entry> -include dace/dace.h``. GCC takes
#: ``<entry>/dace/dace.h.gch`` when present and valid, and the runtime's own header otherwise, so a
#: vanished entry costs speed, never the build.
PCH_HEADER = "dace/dace.h"


#: Share of the backing filesystem one cache kind may occupy before its least-recently-used
#: entries are evicted. A fraction rather than a constant because the default root is ``/dev/shm``,
#: whose size tracks the node's RAM: the same constant that is negligible on a 512 GB node would
#: swallow a laptop. Override the resulting budget with ``DACE_BUILD_CACHE_MAX_MB``.
CACHE_FRACTION = 0.25

#: Most bytes one cache kind occupies without an override, about twenty PCH entries: a quarter of a 512 GB
#: node's ``/dev/shm`` would hold 128 GB of RAM per kind.
MAX_BUDGET = 2 * 1024**3

#: Budget when the filesystem cannot be measured. Two PCH entries' worth -- small enough that an
#: unmeasurable root can never be the thing that fills a disk.
FALLBACK_BUDGET = 256 * 1024**2


def signature(*parts: object) -> str:
    """Short stable digest of everything an entry depends on."""
    return hashlib.sha256("\0".join(str(p) for p in parts).encode()).hexdigest()[:16]


def entry_size(path: str) -> int:
    """Bytes ``path`` occupies, whether it is a cache entry directory or a single file."""
    if os.path.isfile(path):
        try:
            return os.path.getsize(path)
        except OSError:
            return 0
    total = 0
    for root, _, filenames in os.walk(path):
        for name in filenames:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total


def budget(root: str) -> int:
    """Bytes the cache under ``root`` may occupy.

    :raises ValueError: ``DACE_BUILD_CACHE_MAX_MB`` is set and not a number."""
    override = os.environ.get("DACE_BUILD_CACHE_MAX_MB")
    if override:
        try:
            return int(float(override) * 1024**2)
        except ValueError as err:
            raise ValueError(f"DACE_BUILD_CACHE_MAX_MB must be a number of megabytes, got {override!r}") from err
    try:
        stat = os.statvfs(root)
        return min(int(stat.f_blocks * stat.f_frsize * CACHE_FRACTION), MAX_BUDGET)
    except OSError:
        return FALLBACK_BUDGET


def prune(root: str) -> None:
    """Evict least-recently-used entries under ``root`` until it fits its budget.

    Without this the cache only ever grows, and its default root is RAM: a long-lived session that
    keeps producing fresh signatures (a corpus sweep, a flag search) fills ``/dev/shm`` and the
    machine runs out of memory. A PCH entry is ~110 MB, so a few dozen signatures is all it takes.

    Takes the directory rather than a cache kind because both build backends keep their caches in
    the same shape but resolve the root separately.

    Eviction is advisory in the same sense as the rest of this module. Deleting an entry another
    process is reading is safe -- it holds the file open and POSIX keeps the inode alive -- and a
    process that had resolved the path but not yet opened it just misses and compiles without the
    cache. Only speed is ever at stake.
    """
    try:
        entries = [os.path.join(root, name) for name in os.listdir(root)]
    except OSError:
        return  # no cache of this kind yet
    sized, total = [], 0
    for path in entries:
        # Access time BEFORE sizing: walking an entry to measure it reads its directory, which
        # refreshes the very atime being sampled and would flatten the LRU order into listdir order.
        # Ordering by last use, not creation, is what keeps a reused entry alive over a newer idle one.
        try:
            used = os.path.getatime(path)
        except OSError:
            continue
        size = entry_size(path)
        total += size
        sized.append((used, size, path))
    limit = budget(root)
    for _, size, path in sorted(sized):
        if total <= limit:
            return
        if os.path.isfile(path):
            try:
                os.unlink(path)
            except OSError:
                continue
        else:
            shutil.rmtree(path, ignore_errors=True)
        total -= size


def touch(path: str) -> None:
    """Mark a cache entry as used, so :func:`prune` sees it as recent.

    A cache HIT does not write anything, and ``/dev/shm`` is commonly mounted ``relatime`` -- the
    kernel would not refresh the access time on a read either. Without this the LRU order decays
    into creation order and the most valuable entries are evicted first.
    """
    try:
        os.utime(path, None)
    except OSError:
        pass


def runtime_digest(directory: str) -> str:
    """Digest of the relative path and bytes of every file under ``directory``.

    Content rather than mtimes: the runtime usually sits on a filesystem with whole-second mtimes
    (capstor) while products sit in ``/dev/shm`` with nanosecond ones, so a header edited in the
    second a product was built compares as older than that product.
    """
    digest = hashlib.blake2b(digest_size=16)
    for root, dirs, filenames in os.walk(directory):
        dirs.sort()
        for name in sorted(filenames):
            path = os.path.join(root, name)
            digest.update(os.path.relpath(path, directory).encode() + b"\0")
            try:
                with open(path, "rb") as f:
                    digest.update(f.read())
            except OSError:
                pass
            digest.update(b"\0")
    return digest.hexdigest()
