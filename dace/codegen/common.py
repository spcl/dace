# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import ast
import ctypes.util
import os
import re
import shutil
import subprocess
import warnings
from copy import deepcopy
from dataclasses import dataclass
from functools import cache, lru_cache
from io import StringIO

import numpy as np

from dace import config, cpf_lowering, data, dtypes, symbolic
from dace import sdfg as sd
from dace.codegen import compiler_family, cppunparse
from dace.codegen.tools import gpu_runtime
from dace.properties import CodeBlock
from dace.sdfg import SDFG
from dace.sdfg.sdfg import root_sdfg
from dace.sdfg.type_inference import (
    common_minmax_types,
    condition_types,
    has_division,
    is_minmax,
    true_integer_divisions,
)


def find_incoming_edges(node, dfg):
    # If it's an entire SDFG, look in each state
    if isinstance(dfg, SDFG):
        result = []
        for state in dfg.nodes():
            result.extend(list(state.in_edges(node)))
        return result
    else:  # If it's one state
        return list(dfg.in_edges(node))


def find_outgoing_edges(node, dfg):
    # If it's an entire SDFG, look in each state
    if isinstance(dfg, SDFG):
        result = []
        for state in dfg.nodes():
            result.extend(list(state.out_edges(node)))
        return result
    else:  # If it's one state
        return list(dfg.out_edges(node))


@lru_cache(maxsize=16384, typed=True)
def _sym2cpp(s, arrayexprs, dialect, fp_ctype, context):
    # ``context`` (:func:`~dace.symbolic.printing_context`) only keys the cache: ``symstr`` reads it ambiently
    # ``pyexpr2cpp`` parses this text again with the PYTHON parser, which ``static_cast<T>(x)``
    # does not survive: it comes back as ``(static_cast < T) > (x)``. ``reparsed`` says so.
    text = symbolic.symstr(s, arrayexprs, cpp_mode=True, dialect=dialect, fp_ctype=fp_ctype, reparsed=True)
    try:
        ast.parse(text)
    except SyntaxError:
        # Already C++ (a ``dace::math::ipow`` beside the cast, say), so ``pyexpr2cpp`` hands it back
        # untouched and a bare ``int64(x)`` would reach the compiler: spell the cast for it instead.
        return symbolic.symstr(s, arrayexprs, cpp_mode=True, dialect=dialect, fp_ctype=fp_ctype, reparsed=False)
    if dialect is cpf_lowering.Dialect.STANDALONE_C and isinstance(s, symbolic.sympy.Basic):
        # C names a maths function by its argument types (``pow`` against ``powf``); a symbol carries its own.
        types = {str(sym): sym.dtype for sym in s.free_symbols if isinstance(sym, symbolic.symbol)}
        return cppunparse.py2cpp(text, expr_semicolon=False, defined_symbols=types, c_operators=True)
    return cppunparse.pyexpr2cpp(text, c_operators=True)


def readable_cpu() -> bool:
    """Whether the experimental readable CPU code generator is selected."""
    cpu_impl = config.Config.get("compiler", "cpu", "implementation")
    if cpu_impl not in ("legacy", "experimental_readable"):
        raise ValueError(
            f"Invalid compiler.cpu.implementation: {cpu_impl!r}. Please select one of 'legacy' or "
            "'experimental_readable'."
        )
    return cpu_impl == "experimental_readable"


def sym2cpp(
    s,
    arrayexprs: set[str] | None = None,
    dialect: cpf_lowering.Dialect | None = None,
    fp_ctype: str | None = None,
) -> str | list[str]:
    """
    Converts an array of symbolic variables (or one) to C++ strings.

    :param s: Symbolic expression to convert.
    :param arrayexprs: Set of names of arrays, used to convert SymPy
                       user-functions back to array expressions.
    :param dialect: which C++ vocabulary may be emitted. ``None`` (the default) takes the ambient
                    dialect (:func:`~dace.cpf_lowering.active_dialect`), which is ``RUNTIME``
                    unless an CPF rendering is in progress -- so the several hundred call sites in
                    the code generators need no change. Resolved HERE and passed down as an
                    argument, so it still reaches the ``_sym2cpp`` memoization key; nothing inside
                    the cached function reads the ambient value. See
                    :class:`~dace.cpf_lowering.Dialect`.
    :param fp_ctype: C++ floating type the expression evaluates in, so a sympy ``Rational``
                     becomes a division of THAT type instead of a truncating integer division.
                     ``None`` (the default) keeps integer division, which index arithmetic
                     needs. In the memoization key for the same reason ``dialect`` is.
    :return: C++-compilable expression or list thereof.
    """
    if dialect is None:
        dialect = cpf_lowering.active_dialect()
    if isinstance(s, list):
        return [sym2cpp(d, arrayexprs, dialect, fp_ctype) for d in s]
    # Prints a bool as ``true``/``false``, a complex number with its width, and a negative zero
    if isinstance(s, (bool, np.bool_)):
        return "true" if s else "false"
    if isinstance(s, (float, np.floating)) and s == 0 and np.signbit(s):
        return "-0.0"
    if isinstance(s, (complex, np.complexfloating)):
        ctype = str(dtypes.dtype_to_typeclass(type(s)))
        if dialect is cpf_lowering.Dialect.STANDALONE_C:
            # ``a + b*I`` is not the same literal: it evaluates, so a NaN or an infinite component
            # propagates through the multiplication. The builder takes the two components.
            return f"{cpf_lowering.C_COMPLEX_BUILDERS[ctype]}({s.real}, {s.imag})"
        if dialect is cpf_lowering.Dialect.STANDALONE:
            ctype = cpf_lowering.ctype_for(ctype, dialect)
        return f"{ctype}({s.real}, {s.imag})"
    return _sym2cpp(
        s, None if arrayexprs is None else frozenset(arrayexprs), dialect, fp_ctype, symbolic.printing_context()
    )


def codeblock_to_cpp(cb: CodeBlock):
    """
    Converts a CodeBlock object to a C++ string.
    """
    if cb.language == dtypes.Language.CPP:
        return cb.as_string
    elif cb.language == dtypes.Language.Python:
        return cppunparse.py2cpp(cb.code)
    else:
        warnings.warn(f"Unrecognized language {cb.language} in codeblock")
        return cb.as_string


def update_persistent_desc(desc: data.Data, sdfg: SDFG):
    """
    Replaces the symbols used in a persistent data descriptor according to NestedSDFG's symbol mapping.
    The replacement happens recursively up to the top-level SDFG.
    """
    if (
        desc.lifetime.outlives_call
        and sdfg.parent
        and any(str(s) in sdfg.parent_nsdfg_node.symbol_mapping for s in desc.free_symbols)
    ):
        newdesc = deepcopy(desc)
        csdfg = sdfg
        while csdfg.parent_sdfg:
            if any(str(s) not in csdfg.parent_nsdfg_node.symbol_mapping for s in newdesc.free_symbols):
                raise ValueError("Persistent data descriptor depends on symbols defined in NestedSDFG scope.")
            symbolic.safe_replace(
                csdfg.parent_nsdfg_node.symbol_mapping, lambda m: sd.replace_properties_dict(newdesc, m)
            )
            csdfg = csdfg.parent_sdfg
        return newdesc
    return desc


def unparse_interstate_edge(code_ast: ast.AST | str, sdfg: SDFG, symbols=None, codegen=None) -> str:
    from dace.codegen.targets.cpp import InterstateEdgeUnparser  # Avoid import loop

    # Convert from code to AST as necessary
    if isinstance(code_ast, str):
        code_ast = ast.parse(code_ast).body[0]
    if any(is_minmax(node) for node in ast.walk(code_ast)):
        code_ast = common_minmax_types(code_ast, condition_types(sdfg, symbols))

    strio = StringIO()
    InterstateEdgeUnparser(sdfg, code_ast, strio, symbols, codegen)
    return strio.getvalue().strip()


def unparse_condition(code_ast: ast.AST | str, sdfg: SDFG, symbols=None, codegen=None) -> str:
    """The C++ text of the condition of a branch, a loop, or an interstate edge. ``/`` on two integers is a true
    division there, as the passes read it. An assignment divides as C does."""
    if isinstance(code_ast, str):
        code_ast = ast.parse(code_ast).body
    [code_ast] = code_ast if isinstance(code_ast, list) else [code_ast]
    if has_division(code_ast):
        code_ast = true_integer_divisions(code_ast, condition_types(sdfg, symbols))
    return unparse_interstate_edge(code_ast, sdfg, symbols, codegen)


def gpu_stream_expr(stream: int | str) -> str:
    """Renders a ``_cuda_stream`` annotation as the C expression naming that stream.

    The annotation indexes the context's stream array, except for ``'nullptr'``: the legacy default
    stream lives outside it. Going through here keeps that stream an ordinary one, passed to work
    and synchronized like any other.
    """
    # A CPF unit without boilerplate has no context: every stream is the default one.
    if stream == "nullptr" or cpf_lowering.no_boilerplate():
        return "nullptr"
    return f"__state->gpu_context->streams[{stream}]"


def global_code_id(sdfg: SDFG, state: "sd.SDFGState", node) -> str:
    """A name for the free function a library node's expansion appends to the global code.

    Every such wrapper lands in the SAME translation unit, so its name has to be unique across the
    whole program. A state's ``node_id`` is only local to the control-flow region holding it, so
    ``<sdfg>_<state>_<node>`` repeats for two nodes in the same spot of two loop bodies. The id
    therefore spells the region path down from the SDFG (``3r19``: block 19 of region 3); a
    top-level state keeps its old ``<sdfg>_<state>_<node>`` name.

    Two nested SDFGs may share a name (two loop bodies are both called ``loop_body``), and an
    expansion moves the ids of the nodes after it. The spelled id is therefore compared with the
    global code the program holds so far, and a counter is added if it is taken.
    """
    path = []
    block = state
    while True:
        parent = block.parent_graph
        path.append(str(parent.node_id(block)))
        if isinstance(parent, SDFG):
            break
        block = parent
    spelled = f"{sdfg.name}_{'r'.join(reversed(path))}_{state.node_id(node)}"
    program = root_sdfg(sdfg).all_sdfgs_recursive()
    written = "\n".join(code.as_string for part in program for code in part.global_code.values())
    name = spelled
    copies = 0
    while re.search(rf"{name}(?!\d|_v\d)", written):
        copies += 1
        name = f"{spelled}_v{copies}"
    return name


#: GCC releases whose auto-vectorizer mislowers a select whose operands are loaded inline. It builds
#: the lane mask for one operand by sign-extending the low half of an int32 compare and then reuses
#: that same mask for the high-half ``vmaskmovpd``, which zeroes the lanes it believes are masked
#: off. A ``mask[i] ? t[i] : f[i]`` over int32/float64 therefore returns zeros for the upper half of
#: every vector -- a silent wrong answer, not a crash. Reproduced on 13.3.0 at ``-O3`` with any
#: vectorizing ``-march``; ``-fno-tree-vectorize`` avoids it and GCC 14 fixed it.
_MISCOMPILING_GCC_MAJORS = (13,)


def warn_if_cxx_miscompiles_inline_selects() -> None:
    """Warn when the configured host compiler is a release known to miscompile the inlined select
    the readable code generator emits.

    Checked here, at emission time, rather than left to the build: the pattern is emitted for every
    ``a if c else b`` tasklet, the wrong answer is silent, and by the time a test compares numbers
    there is nothing left pointing at the toolchain. The lowering itself is correct C++ and stays as
    it is -- what is reported is the compiler.
    """
    if config.Config.get("compiler", "cpu", "implementation") != "experimental_readable":
        return  # classic codegen keeps the operands in connector locals, so the pattern never forms
    executable = compiler_family.host_compiler()
    if compiler_family.detect(executable) != "gnu":
        return
    version = compiler_family.detect_version(executable)
    if version is None or version[0] not in _MISCOMPILING_GCC_MAJORS:
        return
    warnings.warn(
        f"Host C++ compiler {executable} is GCC {'.'.join(str(v) for v in version)}, whose "
        "auto-vectorizer mislowers a masked select and silently returns zeros for the upper "
        "half of each vector. Build with GCC 14 or newer, or add -fno-tree-vectorize to "
        "compiler.cpu.args."
    )


def cuda_emits_tree_reductions() -> bool:
    """Whether a GPU WCR accumulator folds into a block tree reduction rather than a per-thread atomic.

    The fold redirects each thread's WCR write into its register partial, which only the readable CPU generator
    (the one emitting the kernel tasklets) does: under main's ``CPUCodeGen`` the per-thread write stays an atomic.
    """
    return readable_cpu()


def get_gpu_backend() -> str:
    """Returns the currently-selected GPU backend in ``compiler.cuda.backend``.

    If automatic, will perform a series of checks to see if an NVIDIA device exists,
    then if an AMD device exists, or fail. Note that the automatically detected case
    will never be revisited.

    NOT cached as a whole: that would freeze the first answer, so a later
    ``set_temporary('compiler', 'cuda', 'backend', ...)`` could never take effect. Only the
    probing is expensive, and it carries its own cache.
    """
    backend: str = config.Config.get("compiler", "cuda", "backend")
    if backend and backend != "auto":
        return backend
    return probe_gpu_backend()


@cache
def probe_gpu_backend() -> str:
    """The GPU backend the machine offers, probed once per process: the probes run external tools."""

    def try_execute(cmd: str) -> bool:
        # The output is never read: an unread pipe leaks its file and can block a chatty process.
        completed = subprocess.run(cmd.split(" "), stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, shell=True)
        return completed.returncode == 0

    # Test 1: Test for existence of *-smi
    if try_execute("nvidia-smi"):
        return "cuda"
    if try_execute("rocm-smi"):
        return "hip"

    # Test 2: Attempt to check with CMake
    if try_execute("cmake --find-package -DNAME=CUDA -DCOMPILER_ID=GNU -DLANGUAGE=CXX -DMODE=EXIST"):
        return "cuda"
    if try_execute("cmake --find-package -DNAME=HIP -DCOMPILER_ID=GNU -DLANGUAGE=CXX -DMODE=EXIST"):
        return "hip"

    # Test 3: Environment variables
    if os.getenv("HIP_PLATFORM") == "amd":
        return "hip"
    elif os.getenv("CUDA_HOME"):
        return "cuda"

    # Test 4: Runtime libraries
    if ctypes.util.find_library("amdhip64") and not ctypes.util.find_library("cudart"):
        return "hip"
    elif ctypes.util.find_library("cudart") and not ctypes.util.find_library("amdhip64"):
        return "cuda"

    raise RuntimeError(
        "Cannot autodetect existence of NVIDIA or AMD GPU, please "
        "set the DaCe configuration entry ``compiler.cuda.backend`` "
        "or the ``DACE_compiler_cuda_backend`` environment variable "
        'to either "cuda" or "hip".'
    )


@lru_cache
def get_gpu_runtime() -> gpu_runtime.GPURuntime:
    """
    Returns the GPU runtime library (CUDA / HIP) if exists. The result is cached for performance.
    """
    backend = get_gpu_backend()
    if backend == "cuda":
        libpath = ctypes.util.find_library("cudart")
        if os.name == "nt" and not libpath:  # Windows-based search
            for version in (12, 11, 10, 9):
                libpath = ctypes.util.find_library(f"cudart64_{version}0")
                if libpath:
                    break
    elif backend == "hip":
        libpath = ctypes.util.find_library("amdhip64")
    else:
        raise RuntimeError(f"Cannot obtain GPU runtime library for backend {backend}")

    if not libpath:
        envname = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
        raise RuntimeError(
            f"GPU runtime library for {backend} not found. Please set the {envname} "
            "environment variable to point to the libraries."
        )

    return gpu_runtime.GPURuntime(backend, libpath)


@dataclass(frozen=True)
class GPUDevice:
    """A GPU of this machine."""

    name: str
    #: The compiler target, e.g. ``sm_86`` or ``gfx942``.
    architecture: str


def _run_tool(args: list[str]) -> str:
    """
    :param args: A command line.
    :return: The command's standard output, or an empty string if it is not installed or fails.
    """
    if shutil.which(args[0]) is None:
        return ""
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.SubprocessError):
        return ""
    return result.stdout if result.returncode == 0 else ""


def _nvidia_gpus() -> list[GPUDevice]:
    """
    :return: The NVIDIA GPUs, through ``pynvml`` (from ``nvidia-ml-py``) when it is installed, and
             through ``nvidia-smi`` otherwise.
    """
    try:
        import pynvml  # Optional package (nvidia-ml-py)

        pynvml.nvmlInit()
        try:
            devices = []
            for i in range(pynvml.nvmlDeviceGetCount()):
                handle = pynvml.nvmlDeviceGetHandleByIndex(i)
                name = pynvml.nvmlDeviceGetName(handle)
                major, minor = pynvml.nvmlDeviceGetCudaComputeCapability(handle)
                devices.append(GPUDevice(name.decode() if isinstance(name, bytes) else name, f"sm_{major}{minor}"))
            return devices
        finally:
            pynvml.nvmlShutdown()
    except Exception:  # Not installed, or no driver
        pass
    output = _run_tool(["nvidia-smi", "--query-gpu=name,compute_cap", "--format=csv,noheader"])
    devices = []
    for line in output.splitlines():
        name, _, capability = line.rpartition(",")
        if name:
            devices.append(GPUDevice(name.strip(), "sm_" + capability.strip().replace(".", "")))
    return devices


def _amd_gpus() -> list[GPUDevice]:
    """
    :return: The AMD GPUs, through ``amdsmi`` (shipped with ROCm) when it can be imported, and
             through ``rocm_agent_enumerator`` otherwise, which reports no names.
    """
    try:
        import amdsmi  # Optional package (ROCm)

        amdsmi.amdsmi_init()
        try:
            devices = []
            for handle in amdsmi.amdsmi_get_processor_handles():
                info = amdsmi.amdsmi_get_gpu_asic_info(handle)
                devices.append(GPUDevice(info.get("market_name", ""), info.get("target_graphics_version", "")))
            if all(device.architecture for device in devices):
                return devices
        finally:
            amdsmi.amdsmi_shut_down()
    except Exception:  # Not installed, or no driver
        pass
    output = _run_tool(["rocm_agent_enumerator"])
    return [GPUDevice("", arch) for arch in output.split() if arch.startswith("gfx") and arch != "gfx000"]


@lru_cache
def local_gpus() -> tuple[GPUDevice, ...]:
    """
    Returns the GPUs of the selected backend on this machine. Only the selected vendor's tools are
    queried, and their Python bindings are optional.

    :return: The devices, or an empty tuple if there are none or they cannot be queried.
    """
    try:
        backend = get_gpu_backend()
    except RuntimeError:
        return ()
    return tuple(_nvidia_gpus() if backend == "cuda" else _amd_gpus())


@lru_cache
def get_gpu_chiplet_count() -> int:
    """
    Returns the number of chiplets (XCDs) of the GPU of this machine.

    The result is cached: the device does not change within a process, and ``amdsmi`` has to be
    initialized and shut down around the query, which must happen exactly once.

    :raises RuntimeError: if ``amdsmi`` cannot report it (not installed, or no GPU). Code generated for a
                          machine without ROCm sets ``compiler.cuda.chiplet_number`` instead.

    :note: ``amdsmi`` is not a DaCe dependency, it ships with ROCm. Importing it loads
           ``libamd_smi.so`` through ``ctypes``, which fails on machines without ROCm and not
           necessarily with an ``ImportError``, hence the broad exception handling.
    :note: ``amdsmi`` ignores ``ROCR_VISIBLE_DEVICES`` and ``HIP_VISIBLE_DEVICES`` and enumerates all
           physical GPUs, so the first processor handle is not necessarily the device that HIP uses.
           This is only accurate on nodes where all GPUs are of the same model.
    """
    try:
        import amdsmi

        amdsmi.amdsmi_init()
        try:
            processor_handles = amdsmi.amdsmi_get_processor_handles()
            if not processor_handles:
                raise RuntimeError("`amdsmi` did not report any GPU.")
            chiplets = int(amdsmi.amdsmi_get_gpu_xcd_counter(processor_handles[0]))
            if chiplets < 1:
                raise RuntimeError(f"`amdsmi` reported an invalid number of chiplets ({chiplets}).")
            return chiplets
        finally:
            amdsmi.amdsmi_shut_down()
    except Exception as e:
        raise RuntimeError(
            f"Could not determine the number of GPU chiplets through `amdsmi`: {e}. Set the "
            "`compiler.cuda.chiplet_number` configuration entry to the number of chiplets of the target GPU "
            "(6 on MI300A, 8 on MI300X), or to 1 to turn the distribution of thread-blocks over chiplets off."
        ) from e


def gpu_thread_id_type() -> dtypes.typeclass:
    """
    Returns the configured type of GPU thread and block indices (``compiler.cuda.thread_id_type``).

    :return: The configured index type.
    """
    ttype = config.Config.get("compiler", "cuda", "thread_id_type")
    tidtype = getattr(dtypes, ttype, False)
    if not isinstance(tidtype, dtypes.typeclass):
        raise ValueError(
            f'Configured type "{ttype}" for ``thread_id_type`` does not match any DaCe data type. '
            "See ``dace.dtypes`` for available types (for example ``int32``)."
        )
    return tidtype


def gpu_map_index_types(
    sdfg: SDFG,
    state: "sd.SDFGState",
    map_entry: "sd.nodes.MapEntry",
    defined: dict[str, dtypes.typeclass] | None = None,
) -> dict[str, dtypes.typeclass]:
    """
    Returns the type to declare each parameter of a GPU map with.

    That is the configured ``thread_id_type``, unless the type inferred for the parameter from its range is a wider
    integer. 64-bit integer arithmetic costs several instructions and twice the registers on GPUs, so indices stay as
    narrow as configured unless the range needs more, e.g., when it spans a 64-bit symbol.

    :param sdfg: The SDFG that contains the map.
    :param state: The state that contains the map.
    :param map_entry: The entry node of the map.
    :param defined: The symbols defined at the map, if the caller has them (code generation asks its frame).
    :return: A dictionary mapping each map parameter to its type.
    """
    tidtype = gpu_thread_id_type()
    inferred = map_entry.new_symbols(sdfg, state, state.symbols_defined_at(map_entry) if defined is None else defined)
    result = {}
    for param in map_entry.map.params:
        dtype = inferred.get(param)
        wider = dtype in dtypes.INTEGER_TYPES and dtype.bytes > tidtype.bytes
        result[param] = dtype if wider else tidtype
    return result


def gpu_dynamic_map_index_type(
    sdfg: SDFG, state: "sd.SDFGState", kernel_entry: "sd.nodes.MapEntry"
) -> dtypes.typeclass:
    """
    Returns the index type of the dynamic thread-block maps in a GPU kernel, which ``dace::DynamicMap`` uses both for
    the index of the enclosing map and for its own. The type is the widest over every dynamic map in the kernel, the
    maps that enclose them, and the kernel map.

    :param sdfg: The SDFG that contains the kernel.
    :param state: The state that contains the kernel.
    :param kernel_entry: The entry node of the kernel map.
    :return: The index type of the dynamic maps.
    """
    result = gpu_thread_id_type()

    def widen(types: dict[str, dtypes.typeclass]) -> None:
        nonlocal result
        for dtype in types.values():
            if dtype.bytes > result.bytes:
                result = dtype

    def visit(sdfg: SDFG, state: "sd.SDFGState", graph_nodes: list["sd.nodes.Node"]) -> None:
        for node in graph_nodes:
            if isinstance(node, sd.nodes.NestedSDFG):
                for nstate in node.sdfg.states():
                    visit(node.sdfg, nstate, nstate.nodes())
            elif (
                isinstance(node, sd.nodes.MapEntry) and node.map.schedule == dtypes.ScheduleType.GPU_ThreadBlock_Dynamic
            ):
                widen(gpu_map_index_types(sdfg, state, node))
                outer = state.entry_node(node)
                if outer is not None:
                    widen(gpu_map_index_types(sdfg, state, outer))

    widen(gpu_map_index_types(sdfg, state, kernel_entry))
    visit(sdfg, state, state.scope_subgraph(kernel_entry).nodes())
    return result


def gpu_warp_size() -> int:
    """
    Returns the number of threads in a warp of the GPU backend: 32 on CUDA, and 64 (a wavefront) on HIP.

    :return: The warp size.
    """
    return 64 if get_gpu_backend() == "hip" else 32


def gpu_max_static_shared_memory() -> int:
    """
    Returns the number of bytes of shared memory a GPU thread-block may declare statically: the
    ``compiler.cuda.max_static_shared_memory`` configuration entry, or the limit of the GPU backend if it is 0.

    :return: The limit in bytes.
    """
    limit = config.Config.get("compiler", "cuda", "max_static_shared_memory")
    if limit > 0:
        return limit
    # CUDA caps static shared memory at 48 KiB on every architecture; AMD GPUs have 64 KiB of LDS per work-group
    return 64 * 1024 if get_gpu_backend() == "hip" else 48 * 1024


def gpu_max_shared_memory() -> int:
    """
    Returns the number of bytes of shared memory, static and dynamic, a GPU thread-block may use: the
    ``compiler.cuda.max_shared_memory`` configuration entry, or the smallest limit of the supported GPUs if it is 0.
    The device is not asked, so the generated code does not depend on the machine that compiles it.

    :return: The limit in bytes.
    """
    limit = config.Config.get("compiler", "cuda", "max_shared_memory")
    if limit > 0:
        return limit
    # The RTX 3090 allows 99 KiB per thread-block (101376 bytes); AMD GPUs have 64 KiB of LDS per work-group
    return 64 * 1024 if get_gpu_backend() == "hip" else 99 * 1024


def platform_library_name(libname: str) -> str:
    """Get the filename of a library.

    :param libname: the name of the library.
    :return: the filename of the library.
    """
    prefix = config.Config.get("compiler", "library_prefix")
    suffix = config.Config.get("compiler", "library_extension")
    return f"{prefix}{libname}.{suffix}"
