# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Per-compiler-family defaults for ``compiler.*.args``.

The shipped flags are GCC/Clang spellings, several of which nvc++ rejects outright. Family names
match CMake's ``CMAKE_<LANG>_COMPILER_ID``, lowercased.
"""

import functools
import os
import subprocess

from dace.config import Config

#: Predefined macro -> family, most specific first: clang and nvc++ also define ``__GNUC__``.
FAMILY_MACROS: tuple[tuple[str, str], ...] = (
    ("__NVCOMPILER", "nvhpc"),
    ("__INTEL_LLVM_COMPILER", "intelllvm"),
    ("__clang__", "clang"),
    ("_MSC_VER", "msvc"),
    ("__GNUC__", "gnu"),
)

#: Used when the compiler cannot be probed; the shipped defaults are the GNU ones.
FALLBACK_FAMILY: str = "gnu"

#: GCC's predictive commoning keeps elements it will store later in registers and writes them back behind the loop,
#: also elements of the next thread's share: a parallel ``A[i] = 1; A[n + i] = 2`` loses writes (GCC 12 to 14 on ARM at
#: -O2, 2% of the runs; GCC 15 and 16 on x86 at -O3 -march=native, rarely). Off for every host build with GCC.
GNU_NO_STORE_RACES: str = "-fno-predictive-commoning"


def host_compiler() -> str:
    """The C++ compiler DaCe pins CMake to."""
    return Config.get("compiler", "cpu", "executable") or os.environ.get("CXX") or "c++"


@functools.lru_cache(maxsize=None, typed=True)
def _predefined_macros(executable: str) -> dict[str, str] | None:
    """``{macro: value}`` for everything ``executable`` predefines, or None if it cannot be probed."""
    try:
        probe = subprocess.run(
            [executable, "-dM", "-E", "-x", "c++", "-"], input="", capture_output=True, text=True, timeout=60
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if probe.returncode != 0:
        return None
    macros: dict[str, str] = {}
    for line in probe.stdout.splitlines():
        parts = line.split(maxsplit=2)
        if len(parts) > 1 and parts[0] == "#define":
            macros[parts[1]] = parts[2] if len(parts) > 2 else ""
    return macros


def detect(executable: str) -> str:
    """Compiler family of ``executable``, from the macros it predefines.

    Asks the compiler rather than reading its filename, which a wrapper or ccache shim can change.
    """
    defined = _predefined_macros(executable)
    if defined is None:
        return FALLBACK_FAMILY
    for macro, family in FAMILY_MACROS:
        if macro in defined:
            return family
    return FALLBACK_FAMILY


def detect_version(executable: str) -> tuple[int, ...] | None:
    """``(major, minor, patch)`` of ``executable``, or None if it cannot be determined.

    From the same predefined macros as :func:`detect`, not from the ``--version`` banner: invoked as
    ``c++`` a GCC banner never names its vendor, and distributions rewrite the rest of the line.
    """
    defined = _predefined_macros(executable)
    if defined is None:
        return None
    # clang defines __GNUC__ too, so its own macros are checked first (as in FAMILY_MACROS).
    triples = {
        "clang": ("__clang_major__", "__clang_minor__", "__clang_patchlevel__"),
        "gnu": ("__GNUC__", "__GNUC_MINOR__", "__GNUC_PATCHLEVEL__"),
    }
    names = triples.get(detect(executable))
    if names is None or names[0] not in defined:
        return None
    try:
        return tuple(int(defined.get(name, "0")) for name in names)
    except ValueError:
        return None


def cpu_args() -> str:
    """``compiler.cpu.args`` with the shipped default swapped for the host family's default.

    Substitutes the default as a prefix rather than the whole string: DaCe appends to these args
    itself, so an appended flag must not drag the GCC defaults back in. A value that does not start
    with the shipped default was hand-written and is returned as it is. GCC gets
    :data:`GNU_NO_STORE_RACES` in both cases, since results depend on it.
    """
    configured = Config.get("compiler", "cpu", "args")
    shipped = Config.get_default("compiler", "cpu", "args")
    host = detect(host_compiler())
    family = Config.get_metadata("compiler", "cpu", "args").get("default_" + host)
    if family is not None and configured.startswith(shipped):
        configured = family + configured[len(shipped) :]
    return f"{configured} {GNU_NO_STORE_RACES}".strip() if host == "gnu" else configured


def cpp_standard() -> str:
    """The C++ standard version to build with, per ``compiler.cpp_standard`` -- clamped to a minimum
    of 20. DaCe assumes C++20 or newer everywhere (aligned ``operator new``, ``consteval``, ...), so a
    lower configured value is raised to 20 rather than passed through to the compiler invocation."""
    try:
        standard = int(str(Config.get("compiler", "cpp_standard")).strip())
    except ValueError:
        standard = 20
    return str(max(standard, 20))
