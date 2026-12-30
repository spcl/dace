# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Acceptance harness for CPF (canonical parallel form) output.

CPF's contract is one sentence: the emitted C++ builds with a bare host compiler -- no DaCe
include directory, no ``libdace``, no BLAS -- and reproduces the SDFG's numbers. Everything in
this directory is checked against that sentence, so the harness has to be able to state it
without the feature existing yet:

* :func:`assert_standalone` is a pure string check for the tokens CPF must never emit.
* :func:`build_standalone` compiles a translation unit in an EMPTY directory with NO ``-I`` flag
  at all. A leaked ``#include <dace/dace.h>`` therefore fails to compile rather than silently
  picking the header up off an inherited include path -- the failure mode a ``-I``-carrying build
  would hide.
* :func:`call_standalone` invokes the emitted entry point through ctypes, so the numeric compare
  needs no generated driver ``main`` and no file round-trip.

There is no ``cpf_available()`` skip gate: a skip that can fire on a healthy box reports green
while verifying nothing. Tests arrive as the phases land, and each one asserts.
"""

import ctypes
import ctypes.util
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

import dace
from dace import data as dt
from dace.codegen import common
from dace.codegen.cpf import EntrySignature, Rendering, render
from dace.libraries.standard.nodes import Scan
from dace.libraries.standard.nodes.scan import ScanOp
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import finalize_for_target, offload_to_gpu
from dace.transformation.passes.gpu_specialization.gpu_specialization_pipeline import GPUSpecializationOptions

#: C++ standard CPF output is emitted against. DaCe is >= C++20 everywhere.
CXX_STANDARD = "c++20"
#: C standard CPF's C output is emitted against.
C_STANDARD = "c23"

#: ``language`` -> ``(standard, source suffix, environment variable naming the compiler, fallback
#: compiler names)``. The two legs are built by DIFFERENT drivers on purpose: ``g++`` would accept
#: much of the C output as C++ and hide exactly the constructs the C dialect exists to avoid.
TOOLCHAINS = {
    "c++": (CXX_STANDARD, ".cpp", "CXX", ("g++", "c++")),
    "c": (C_STANDARD, ".c", "CC", ("gcc", "cc")),
}

#: Flags every CPF translation unit is built with, before the language standard. Deliberately NO
#: ``-I``: see the module docstring.
BASE_FLAGS = ("-O2", "-fopenmp", "-fPIC", "-shared")
#: Warning flags, kept apart from :data:`BASE_FLAGS` so the numeric gate and the zero-warning gate
#: fail independently -- a warning must not be reported as "CPF produced wrong numbers".
#: The conversion flags are in here rather than opt-in per test because an IMPLICIT conversion is
#: what a self-contained render gets wrong silently: an extent reaching a ``size_t``, an int32
#: symbol taken by a nested body, a double stored into an ``int64_t``. ``-Wall -Wextra`` diagnoses
#: none of the three.
WARNING_FLAGS = ("-Wall", "-Wextra", "-Wconversion", "-Wsign-conversion")

#: Tokens CPF output must not contain, and what each one means when it appears. Checked as plain
#: substrings/regexes on the emitted text: the compile in an empty directory catches a leaked
#: header, but a leaked ``dace::`` symbol from a header that happens to be self-contained, or a
#: state-struct dereference, would only surface as a link error much later.
#: Order matters: the first match wins, so a SPECIFIC construct is listed ahead of the general
#: pattern that would also cover it (``dace::CopyND`` before ``dace::``, ``__dace_init_cuda``
#: before ``__state``), and the failure message names the narrower cause.
BANNED_PATTERNS = (
    (re.compile(r'#\s*include\s*[<"][^>"]*dace/'), "DaCe runtime header include"),
    (re.compile(r'#\s*include\s*"'), "quoted (relative) include -- CPF may only use system headers"),
    (re.compile(r"CopyND"), "dace::CopyND copy fallback"),
    (re.compile(r"__dace_(init|exit)\w*"), "DaCe init/exit entry point"),
    (re.compile(r"\bdace\s*::"), "DaCe runtime namespace reference"),
    (re.compile(r"\bDACE_[A-Z]"), "DaCe preprocessor macro"),
    (re.compile(r"^[ \t]*#[ \t]*define\b", re.MULTILINE), "preprocessor macro definition"),
    (re.compile(r"__state\b"), "DaCe state-struct dereference"),
    (
        re.compile(r"^(?!\s*//).*?\b(auto|__auto_type)\b", re.MULTILINE),
        "deduced declaration (auto) instead of the resolved type",
    ),
)

#: DaCe runtime functions the code generators emit UNQUALIFIED, so no ``dace::`` appears and the
#: namespace pattern above cannot see them. They are declared at global scope by ``math.h``,
#: ``pyinterop.h`` and ``ITE.h`` -- which CPF does not include, so each one is a link failure
#: waiting to happen. Only names with NO ``std`` counterpart are listed: a bare ``max``/``abs``/
#: ``round``/``conj`` is ambiguous (``std::max`` is spelled the same after a ``using``), and
#: flagging those would reject correct output. Every name here needs an CPF mapping -- a ``std::``
#: equivalent, a rewritten expression, or an emitted inline definition.
UNQUALIFIED_RUNTIME_FUNCTIONS = frozenset(
    {
        "Abs",
        "Max",
        "Min",
        "ITE",
        "ROUND",
        "iround",
        "ceiling",
        "int_ceil",
        "int_floor",
        "int_floor_ni",
        "reciprocal",
        "sign",
        "sgn",
        "sign_numpy_2",
        "heaviside",
        "Mod",
        "py_mod",
        "c_mod",
        "ftn_mod",
        "ftn_modulo",
        "py_floor",
        "py_divmod",
        "cpp_divmod",
        "deg2rad",
        "rad2deg",
        "np_float_pow",
        "np_frexp",
        "np_modf",
        "bitwise_and",
        "bitwise_or",
        "bitwise_xor",
        "bitwise_invert",
        "left_shift",
        "right_shift",
        "logical_left_shift",
        "logical_right_shift",
    }
)

#: A call to one of the above: the name at a word boundary, not already namespace-qualified, and
#: not a declaration of the same name (CPF is allowed to EMIT an inline ``reciprocal`` of its own,
#: which is exactly the fix -- so a preceding ``inline``/type keyword is not a violation).
_UNQUALIFIED_CALL = re.compile(r"(?<![\w:.])(" + "|".join(sorted(UNQUALIFIED_RUNTIME_FUNCTIONS)) + r")\s*\(")

#: What counts as CPF DEFINING one of those names rather than calling it: a C++ function definition
#: (``static constexpr inline int64_t int_ceil(...)``) or a function-like macro of the same name. The
#: C dialect's typed helpers (``cpf_int_ceil_int64``) carry the runtime name only after a ``_``, which
#: the call pattern's lookbehind already does not match.
_DEFINITION_OF = re.compile(
    r"(?:\b(?:inline|constexpr|static)\b[^;{()\n]*?|#\s*define\s+)"
    r"(?<![\w:.])(\w+)\s*\("
)


def require_gpu_backend(backend: str) -> None:
    """Skip a GPU test that builds ``backend``'s units on a machine whose GPU belongs to another vendor."""
    found = common.get_gpu_backend()
    if found != backend:
        pytest.skip(f"builds {backend} units; this machine's GPU backend is {found}")


def assert_no_unqualified_runtime_calls(code: str, label: str = "cpf") -> None:
    """Assert ``code`` calls no unqualified DaCe runtime function.

    Split out from :func:`assert_standalone` because these names carry no ``dace::`` marker: a leak
    surfaces only as an "undeclared identifier" from the compiler, at which point nothing points at
    the printer that emitted it. Definitions CPF emits itself are excluded -- a line that declares
    the name is the fix, not the defect, and so is a comment, which calls nothing.
    """
    code = re.sub(r"//[^\n]*", "", code)
    defined = {match.group(1) for match in _DEFINITION_OF.finditer(code)}
    for match in _UNQUALIFIED_CALL.finditer(code):
        name = match.group(1)
        if name in defined:
            continue
        raise AssertionError(
            f"{label}: CPF output calls the unqualified DaCe runtime function {name!r} at offset "
            f"{match.start()}; it is declared by the DaCe headers CPF does not include\n"
            f"{_context(code, match.start())}"
        )


#: Tokens the C output must not contain, on top of :data:`BANNED_PATTERNS`. Stated here as well as
#: in ``dace.codegen.cpf.BANNED_C`` on purpose: this file is the acceptance spec, written from
#: outside, and a table that forgot an entry cannot fool both.
BANNED_PATTERNS_C = BANNED_PATTERNS + (
    (re.compile(r"\bstd\s*::"), "C++ standard-library symbol"),
    (re.compile(r"\btemplate\s*<"), "C++ template"),
    (re.compile(r'extern\s*"C"'), "C++ language linkage specifier"),
    (re.compile(r"\bstatic_cast\s*<"), "C++ static_cast"),
    (re.compile(r"\bnew\s"), "C++ new-expression"),
    (re.compile(r"\bdelete\b"), "C++ delete-expression"),
)

#: What a DEVICE rendering must not contain. The state-struct entry is dropped from
#: :data:`BANNED_PATTERNS` because the unit DECLARES that struct, which carries the stream, rather
#: than borrowing it. The ``DACE_*`` spellings are written out where they are used, so a surviving
#: one is still a leak, as are a ``dace/`` header, a ``dace::`` symbol and any ``#define``. Stated
#: here as well as in ``dace.codegen.cpf.BANNED_DEVICE`` for the same reason the other two tables
#: are: this file is the acceptance spec, written from outside.
BANNED_PATTERNS_DEVICE = tuple(entry for entry in BANNED_PATTERNS if entry[1] != "DaCe state-struct dereference")


def assert_standalone_device(code: str, label: str = "cpf") -> None:
    """Assert a DEVICE rendering carries none of the banned tokens.

    Separate from :func:`assert_standalone` rather than another ``language`` value, because the
    unqualified-runtime check does not apply: a device unit legitimately calls ``int_ceil`` and the
    other names in :data:`UNQUALIFIED_RUNTIME_FUNCTIONS` out of CPF's own inline definitions, which
    reach it through the same preamble.
    """
    for pattern, meaning in BANNED_PATTERNS_DEVICE:
        match = pattern.search(code)
        assert match is None, (
            f"{label}: CPF device output contains {meaning} -- {match.group(0)!r} at offset "
            f"{match.start()}\n{_context(code, match.start())}"
        )
    assert_no_unqualified_runtime_calls(code, label)
    assert_device_preamble_covers_its_uses(code, label)
    assert_every_gpu_name_is_declared(code, label)


def assert_standalone_units(rendering: Rendering, label: str = "cpf") -> None:
    """Assert a device rendering is the two units the GPU build contract names, each standalone.

    The host unit holds the ``extern "C"`` entry and only launches; the device unit holds the
    ``__global__`` kernels and DEFINES every launcher the host unit declares, so the two link.
    """
    assert rendering.device_code, f"{label}: a device dialect renders a device unit"
    for unit in (rendering.code, rendering.device_code):
        assert_standalone_device(unit, label)
    assert rendering.code.count('extern "C" void') == 1, f"{label}: the host unit holds the one entry"
    assert "__global__" not in rendering.code, f"{label}: the host unit only launches"
    launchers = set(re.findall(r"\b(__cpf_runkernel_\w+)\(", rendering.code))
    # A unit whose device work is all vendor library calls (hipBLAS, hipSolverDn, hipFFT) launches no kernel.
    assert "__global__" in rendering.device_code or not launchers, f"{label}: the kernels live in the device unit"
    defined = set(re.findall(r"^\S.*\b(__cpf_runkernel_\w+)\([^;]*\)\s*$", rendering.device_code, re.MULTILINE))
    assert launchers <= defined, (
        f"{label}: launchers the host unit calls and the device unit does not define: {launchers - defined}"
    )
    for name, params in re.findall(r"^void (__cpf_runkernel_\w+)\((.*)\);$", rendering.code, re.MULTILINE):
        assert f"void {name}({params})" in rendering.device_code, (
            f"{label}: the host unit declares {name} with parameters the device unit does not define: {params}"
        )


#: Device preamble blocks that only some units carry, and the declaration each one must bring with
#: it. The preamble is selected from the finished text, so a use the selector cannot see ships a
#: unit that fails to compile on an undeclared name -- which is what happened to the scan forms:
#: ``gpucub::DeviceScan`` is called from an INLINE DEFINITION emitted below the block, and gating on
#: the frame text alone dropped the alias out from under it. The tests never noticed because none of
#: them compiled that particular pairing, so the invariant is stated here instead of per test.
DEVICE_PREAMBLE_USES = (
    (re.compile(r"\bgpucub\s*::"), re.compile(r"^namespace gpucub\s*=", re.MULTILINE), "gpucub"),
    (re.compile(r"\bcpf_gpu_atomic\s*\("), re.compile(r"void cpf_gpu_atomic\s*\(", re.MULTILINE), "cpf_gpu_atomic"),
    (
        re.compile(r"\bcpf_kernel_launch_check\s*\("),
        re.compile(r"^static inline void cpf_kernel_launch_check\s*\(", re.MULTILINE),
        "cpf_kernel_launch_check",
    ),
)

#: Every backend-neutral ``gpu*`` name left in the unit is a type or constant the core preamble
#: declares; each ``gpu*`` CALL is written as its HIP function. Anything else is an undeclared
#: identifier, which is what ``tsvc_2_s323`` hit on ``gpuMemcpyDeviceToHost`` while the whole suite
#: stayed green.
GPU_NAME = re.compile(r"\bgpu[A-Z]\w*")


def assert_every_gpu_name_is_declared(code: str, label: str = "cpf") -> None:
    """Assert each ``gpu*`` spelling the unit uses is one the unit also declares.

    :param code: the finished device rendering.
    :param label: what to call the unit in the failure message.
    """
    declared = set()
    for line in code.splitlines():
        text = line.strip()
        for lead in ("using ", "inline constexpr gpuError_t "):
            if text.startswith(lead):
                rest = text[len(lead) :].split("=")[0].split()[0].strip()
                declared.add(rest)
    for hit in GPU_NAME.finditer(code):
        name = hit.group(0)
        assert name in declared, (
            f"{label}: the unit uses {name} but never declares it -- the "
            f"generator emits the backend-neutral spelling and a self-contained "
            f"unit has to alias it\n{_context(code, hit.start())}"
        )


def assert_device_preamble_covers_its_uses(code: str, label: str = "cpf") -> None:
    """Assert every gated device-preamble block the unit USES is one the unit also DECLARES.

    :param code: the finished device rendering.
    :param label: what to call the unit in the failure message.
    """
    for use, declaration, name in DEVICE_PREAMBLE_USES:
        hit = use.search(code)
        if hit is None:
            continue
        assert declaration.search(code) is not None, (
            f"{label}: the unit calls {name} at offset {hit.start()} but never declares it -- the "
            f"device preamble was selected without seeing that use\n{_context(code, hit.start())}"
        )


def canonical_gpu_sdfg(program: Any, name: str) -> dace.SDFG:
    """``program`` canonicalized for the GPU pipeline, before the device move."""
    sdfg = program.to_sdfg(simplify=True)
    sdfg.name = name
    canonicalize(sdfg, validate=True, validate_all=False, target="gpu")
    return sdfg


def render_gpu(
    program: Any,
    name: str,
    language: str = "hip",
    signature: EntrySignature | None = None,
    gpu: GPUSpecializationOptions = GPUSpecializationOptions(),
) -> Rendering:
    """The rendering of a ``@dace.program`` taken through the GPU pipeline, as ``language``.

    The pipeline is the documented order and all three steps matter here: ``canonicalize`` leaves
    every choice parallel, ``offload_to_gpu`` moves the data and the maps onto the device, and
    ``finalize_for_target`` is what SELECTS the device library implementations. Rendering a graph
    that skipped the last step would test the host selection instead.
    """
    sdfg = canonical_gpu_sdfg(program, name)
    offload_to_gpu(sdfg)
    finalize_for_target(sdfg, "gpu", validate=True, gpu=gpu)
    return render(sdfg, language=language, signature=signature)


def device_scan_sdfg(name: str, op: ScanOp, coefficients: bool = False, seed: bool = False) -> dace.SDFG:
    """A ``Scan`` over DEVICE memory at host level, in the shape ``LoopToScan`` leaves on a GPU
    graph. ``seed`` puts the entry value in DEVICE memory, which is the case that used to break: a
    host expansion reads it, and a device-resident scalar cannot be read on the host."""
    extent = dace.symbol("N")
    sdfg = dace.SDFG(name)
    storage = dace.dtypes.StorageType.GPU_Global
    for array in ("a", "b") + (("c",) if coefficients else ()):
        sdfg.add_array(array, [extent], dace.float64, storage=storage)
    state = sdfg.add_state()
    node = Scan("sc", op=op, exclusive=not coefficients and not seed)
    node.schedule = dace.dtypes.ScheduleType.GPU_Device
    state.add_node(node)
    state.add_edge(state.add_read("a"), None, node, "_scan_in", dace.Memlet.from_array("a", sdfg.arrays["a"]))
    state.add_edge(node, "_scan_out", state.add_write("b"), None, dace.Memlet.from_array("b", sdfg.arrays["b"]))
    if coefficients:
        state.add_edge(state.add_read("c"), None, node, "_scan_coef", dace.Memlet.from_array("c", sdfg.arrays["c"]))
    if seed:
        sdfg.add_array("s", [1], dace.float64, storage=storage)
        node.add_in_connector("_scan_init")
        state.add_edge(state.add_read("s"), None, node, "_scan_init", dace.Memlet("s[0]"))
    return sdfg


def host_compiler(language: str = "c++") -> str:
    """The compiler CPF output for ``language`` is built with.

    Taken from ``CXX``/``CC`` when set, else the host compiler DaCe itself configures (C++ only),
    else the toolchain default. Asserts rather than skips: a supported box has both compilers, and
    a missing one is a broken environment that must fail loudly.
    """
    _, _, variable, fallbacks = TOOLCHAINS[language]
    candidate = os.environ.get(variable)
    if not candidate and language == "c++":
        from dace.config import Config

        candidate = Config.get("compiler", "cpu", "executable")
    resolved = shutil.which(candidate) if candidate else None
    for fallback in fallbacks:
        if resolved is not None:
            break
        resolved = shutil.which(fallback)
    assert resolved is not None, (
        f"no {language} compiler found (tried {candidate!r}, {fallbacks}); CPF output is "
        "defined by what a bare host compiler accepts, so this box cannot test it"
    )
    return resolved


def assert_standalone(code: str, label: str = "cpf", language: str = "c++") -> None:
    """Assert ``code`` carries none of the banned tokens for ``language``.

    :param code: the emitted translation unit.
    :param label: prefix for the failure message (usually the kernel name).
    :param language: ``'c++'`` or ``'c'``; the C table bans the C++ constructs as well.
    """
    for pattern, meaning in BANNED_PATTERNS_C if language == "c" else BANNED_PATTERNS:
        match = pattern.search(code)
        assert match is None, (
            f"{label}: CPF output contains {meaning} -- {match.group(0)!r} at offset "
            f"{match.start()}\n{_context(code, match.start())}"
        )
    assert_no_unqualified_runtime_calls(code, label)


def _context(code: str, offset: int, radius: int = 160) -> str:
    """The source line around ``offset``, for a failure message."""
    start = code.rfind("\n", 0, max(0, offset - radius)) + 1
    end = code.find("\n", offset + radius)
    return code[start : end if end != -1 else len(code)]


#: Vendor family -> the DaCe environment that finds its install on this machine.
VENDOR_FAMILY_ENVIRONMENTS = {
    "blas": "OpenBLAS",
    "lapack": "OpenBLAS",
    "fftw": "FFTW3",
    "tblis": "TBLIS",
    "hptt": "HPTT",
    "libxsmm": "LIBXSMM",
}


def vendor_build_flags(code: str) -> tuple[list[str], list[str]]:
    """The flags a unit calling vendor libraries builds with HERE: the ``-I`` of an install off the default paths
    (spack, conda) and the link line the rendering names, with ``-L`` and rpath to the same install. The unit
    itself names only system headers -- providing the library is the environment's job, which this models.
    """
    from dace.cpf_lowering import VENDOR_LIBRARIES, vendor_families

    names = dict.fromkeys(
        VENDOR_FAMILY_ENVIRONMENTS[f] for f in vendor_families(code) if f in VENDOR_FAMILY_ENVIRONMENTS
    )
    includes: list[str] = []
    link: list[str] = []
    for name in names:
        environment = next(e for k, e in dace.library._DACE_REGISTERED_ENVIRONMENTS.items() if k.endswith("." + name))
        includes += [f"-I{path}" for path in environment.cmake_includes()]
        # A CMake-found library (FFTW3's fftw3.cmake) lists no paths here
        libraries = environment.cmake_libraries
        for directory in dict.fromkeys(
            os.path.dirname(p) for p in (libraries() if callable(libraries) else libraries) if os.sep in p
        ):
            link += [f"-L{directory}", f"-Wl,-rpath,{directory}"]
        link += list(VENDOR_LIBRARIES[name].link_tokens(code))
    return includes, link


def compile_standalone(
    code: str, name: str = "cpf_kernel", extra_flags: Any = (), language: str = "c++", link: Any = ()
) -> str:
    """Build ``code`` into a shared object and return its path.

    The translation unit is written into a FRESH temporary directory and compiled from there with
    no include path, so any header it names must be a system header. The directory is left in
    place for the caller's process lifetime -- ctypes needs the ``.so`` to stay on disk.

    :param code: the emitted translation unit.
    :param name: basename for the source/``.so`` pair.
    :param extra_flags: additional compiler flags (e.g. :data:`WARNING_FLAGS`).
    :param language: ``'c++'`` or ``'c'``, choosing the driver and the ``-std=`` flag.
    :param link: link-line tokens placed after the source (``Rendering.link``, and the ``-L`` a test adds).
    :returns: absolute path of the built shared object.
    :raises AssertionError: if the compile fails; the message carries the compiler's own diagnostics.
    """
    standard, suffix, _, _ = TOOLCHAINS[language]
    vendor_compile, vendor_link = vendor_build_flags(code)
    extra_flags, link = (*vendor_compile, *extra_flags), (*link, *vendor_link)
    workdir = tempfile.mkdtemp(prefix=f"cpf_{name}_")
    source = os.path.join(workdir, name + suffix)
    library = os.path.join(workdir, f"lib{name}.so")
    with open(source, "w") as handle:
        handle.write(code)
    command = [host_compiler(language), "-std=" + standard, *BASE_FLAGS, *extra_flags, source, "-o", library, *link]
    proc = subprocess.run(command, cwd=workdir, capture_output=True, text=True)
    assert proc.returncode == 0, (
        f"{name}: CPF output does not build with a bare host compiler\ncommand: {' '.join(command)}\n{proc.stderr}"
    )
    return library


def compile_diagnostics(code: str, name: str = "cpf_kernel", language: str = "c++") -> str:
    """Compiler stderr for ``code`` built with :data:`WARNING_FLAGS`.

    Separate from :func:`compile_standalone` so a zero-warning assertion reads as one, instead of
    riding on the numeric gate. Returns the raw stderr; empty means clean.
    """
    standard, suffix, _, _ = TOOLCHAINS[language]
    workdir = tempfile.mkdtemp(prefix=f"cpf_warn_{name}_")
    source = os.path.join(workdir, name + suffix)
    with open(source, "w") as handle:
        handle.write(code)
    command = [
        host_compiler(language),
        "-std=" + standard,
        *BASE_FLAGS,
        *WARNING_FLAGS,
        source,
        "-o",
        os.path.join(workdir, f"lib{name}.so"),
    ]
    proc = subprocess.run(command, cwd=workdir, capture_output=True, text=True)
    assert proc.returncode == 0, f"{name}: CPF output does not build\ncommand: {' '.join(command)}\n{proc.stderr}"
    shutil.rmtree(workdir, ignore_errors=True)
    return proc.stderr


def build_standalone(
    code: str, name: str = "cpf_kernel", language: str = "c++", extra_flags: Any = (), link: Any = ()
) -> ctypes.CDLL:
    """Compile ``code`` and load the result. See :func:`compile_standalone` for the build rules."""
    return ctypes.CDLL(compile_standalone(code, name, extra_flags=extra_flags, language=language, link=link))


def entry_argtypes(sdfg: dace.SDFG, order: Sequence[str] | None = None) -> list[Any]:
    """ctypes argument types for ``sdfg``'s CPF entry point.

    CPF emits ``void <sdfg.name>(<arglist>)`` with the SAME argument order DaCe's own
    ``__program_<name>`` uses -- :meth:`dace.SDFG.arglist`, arrays first then scalars, each group
    sorted. Arrays are plain pointers; scalars and free symbols are passed by value.

    :param sdfg: the SDFG whose arglist names and types the parameters.
    :param order: the rendered parameter order (``Rendering.arguments``) when the caller asked
                  :func:`~dace.codegen.cpf.render` for one of its own; ``None`` is the arglist's.
    """
    arglist = sdfg.arglist()
    names = list(arglist) if order is None else list(order)
    argtypes: list[Any] = []
    for name in names:
        desc = arglist[name]
        if isinstance(desc, dt.Scalar):
            argtypes.append(desc.dtype.as_ctypes())
        else:
            argtypes.append(ctypes.c_void_p)
    return argtypes


def call_standalone(
    library: ctypes.CDLL, sdfg: dace.SDFG, arguments: dict[str, Any], order: Sequence[str] | None = None
) -> None:
    """Invoke ``sdfg``'s CPF entry point in ``library`` with ``arguments``.

    Array arguments are numpy arrays, passed by data pointer (so the kernel writes in place);
    scalar and symbol arguments are python numbers. Every entry of the SDFG's arglist must be
    supplied -- a missing one is a test bug, not a tolerated default.

    :param library: the loaded shared object from :func:`build_standalone`.
    :param sdfg: the SDFG whose arglist defines the signature.
    :param arguments: name -> value for every arglist entry.
    :param order: the rendered parameter order (``Rendering.arguments``) when the caller asked for
                  one of its own; ``None`` calls in the arglist's order.
    """
    arglist = sdfg.arglist()
    missing = sorted(set(arglist) - set(arguments))
    assert not missing, f"{sdfg.name}: CPF call is missing arguments {missing}"
    # An EXTRA name is the dangerous direction: a symbol the SDFG never used is absent from the
    # arglist, so it would be silently dropped and the kernel would run on an uninitialized extent.
    extra = sorted(set(arguments) - set(arglist))
    assert not extra, (
        f"{sdfg.name}: {extra} are not in the SDFG arglist {list(arglist)} and would be dropped; "
        "a symbol the SDFG does not use never reaches the entry point"
    )
    names = list(arglist) if order is None else list(order)
    assert set(names) == set(arglist), (
        f"{sdfg.name}: the requested order {names} is not the arglist {list(arglist)}; the call would be shifted"
    )
    function = getattr(library, sdfg.name)
    function.argtypes = entry_argtypes(sdfg, order)
    function.restype = None
    values: list[Any] = []
    for name in names:
        desc = arglist[name]
        value = arguments[name]
        if isinstance(desc, dt.Scalar):
            values.append(desc.dtype.as_ctypes()(value))
        else:
            array = np.ascontiguousarray(value)
            assert array is value or array.base is value or np.shares_memory(array, value), (
                f"{sdfg.name}/{name}: argument was copied to make it contiguous, so writes would be lost; "
                "pass a C-contiguous array"
            )
            values.append(ctypes.c_void_p(array.ctypes.data))
    function(*values)


def tolerance_for(dtype: npt.DTypeLike) -> Any:
    """``(rtol, atol)`` matched to precision: fp64 tight, fp32 relaxed, ints exact."""
    dt_ = np.dtype(dtype)
    if dt_.kind in "iub":
        return 0.0, 0.0
    single = (dt_.kind == "f" and dt_.itemsize <= 4) or (dt_.kind == "c" and dt_.itemsize <= 8)
    return (1e-5, 1e-6) if single else (1e-9, 1e-11)


def assert_matches(reference: dict[str, np.ndarray], cpf: dict[str, np.ndarray], label: str = "cpf") -> None:
    """Assert the CPF run reproduced ``reference`` (dtype-aware tolerance; exact for integers)."""
    assert set(reference) == set(cpf), f"{label}: output-key mismatch {sorted(reference)} vs {sorted(cpf)}"
    for name, expected in reference.items():
        got = cpf[name]
        assert expected.shape == got.shape, f"{label}/{name}: shape {expected.shape} vs {got.shape}"
        rtol, atol = tolerance_for(expected.dtype)
        assert np.allclose(expected, got, rtol=rtol, atol=atol, equal_nan=True), (
            f"{label}/{name}: CPF output diverges from the SDFG, "
            f"max|diff|={float(np.nanmax(np.abs(expected.astype(np.float64) - got.astype(np.float64)))):.3e}"
        )


def cast_extent_sdfg(name: str) -> dace.SDFG:
    """An SDFG whose transient extent carries a numeric cast, which is what puts one into the
    generated ``<array>_size`` helper.

    The cast is the construct that does not survive the printers' own round trip: ``_sym2cpp``
    prints C++ and hands the text back to the PYTHON parser, and ``static_cast<T>(x)`` re-parses as
    a comparison chain. A transient is what makes the helper exist -- its extent is an allocation
    count -- and two states keep the copy from being elided.
    """
    extent = dace.symbolic.pystr_to_symbolic("int64(la) + int64(lb) + 1")
    sdfg = dace.SDFG(name)
    sdfg.add_array("a", [extent], dace.float64)
    sdfg.add_array("out", [extent], dace.float64)
    for size in ("la", "lb"):
        sdfg.add_symbol(size, dace.int64)
    sdfg.add_transient("tmp", [extent], dace.float64)
    scale = sdfg.add_state("scale")
    entry, exit_node = scale.add_map("m", {"i": "0:%s" % extent})
    tasklet = scale.add_tasklet("scale", {"x"}, {"y"}, "y = x * 2.0")
    scale.add_memlet_path(scale.add_read("a"), entry, tasklet, dst_conn="x", memlet=dace.Memlet("a[i]"))
    scale.add_memlet_path(tasklet, exit_node, scale.add_write("tmp"), src_conn="y", memlet=dace.Memlet("tmp[i]"))
    move = sdfg.add_state_after(scale, "move")
    entry, exit_node = move.add_map("m2", {"i": "0:%s" % extent})
    tasklet = move.add_tasklet("move", {"x"}, {"y"}, "y = x")
    move.add_memlet_path(move.add_read("tmp"), entry, tasklet, dst_conn="x", memlet=dace.Memlet("tmp[i]"))
    move.add_memlet_path(tasklet, exit_node, move.add_write("out"), src_conn="y", memlet=dace.Memlet("out[i]"))
    return sdfg


def wcr_sdfg(name: str, resolution: str, length: int = 32) -> dace.SDFG:
    """A map whose every iteration resolves into its OWN element through ``resolution``.

    Distinct targets, so the write does not conflict and the WCR reaches the NON-atomic lowering --
    the only conflict resolution CPF admits. Built directly rather than through ``@dace.program``
    because the Python frontend has no syntax that yields a non-conflicting custom resolution: an
    augmented assignment to distinct elements is a plain write, and a shared accumulator conflicts.

    :param name: the SDFG (and entry point) name.
    :param resolution: the WCR, as a lambda source string.
    :param length: the map extent and the array size.
    :returns: the built SDFG, ready to render.
    """
    sdfg = dace.SDFG(name)
    sdfg.add_array("a", [length], dace.float64)
    sdfg.add_array("out", [length], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("m", {"i": f"0:{length}"})
    tasklet = state.add_tasklet("t", {"x": None}, {"y": None}, "y = x")
    state.add_memlet_path(state.add_read("a"), entry, tasklet, dst_conn="x", memlet=dace.Memlet("a[i]"))
    state.add_memlet_path(
        tasklet,
        exit_node,
        state.add_write("out"),
        src_conn="y",
        memlet=dace.Memlet(data="out", subset="i", wcr=resolution),
    )
    return sdfg


@pytest.fixture(scope="session")
def cxx() -> str:
    """The resolved host C++ compiler CPF output is built with."""
    return host_compiler("c++")
