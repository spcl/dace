# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Loading of SDFGs compiled with the ctypes interface.

The ctypes counterpart of :mod:`dace.codegen.nanobind_bindings`. The ctypes interface generates
no bindings code: the program library exports plain C functions, which are called through
``ctypes``. A small stub library, built next to the program library, loads and unloads it (see
:class:`~dace.codegen.ctypes_compiled_sdfg.ReloadableDLL`).
"""

import pathlib

import dace
from dace.codegen import ctypes_compiled_sdfg as csd
from dace.config import Config


def _get_stub_library_path(sdfg_lib_path: pathlib.Path | str) -> pathlib.Path:
    """Returns the supposed location of the compiled stub library given the path of the compiled library."""
    # Base assumption of the function is that the stub is located right next to the sdfg so file.
    #  This allows us to not figuring out which folder mode is active.
    sdfg_lib_path = pathlib.Path(sdfg_lib_path)
    parent = sdfg_lib_path.parent
    lib_name = sdfg_lib_path.name
    lib_prefix = Config.get("compiler", "library_prefix")
    assert lib_name.startswith(lib_prefix)
    return sdfg_lib_path.parent / (lib_prefix + "dacestub_" + lib_name[len(lib_prefix) :])


def load_ctypes_compiled_sdfg(
    library_path: pathlib.Path | str,
    sdfg: "dace.SDFG",
    stub_library_path: pathlib.Path | str | None = None,
) -> csd.CtypesCompiledSDFG:
    """Construct a  ``CtypesCompiledSDFG`` form a precompiled library directly.

    This function requires that the SDFG was compiled with the `ctypes` interface.
    It is the equivalent to ``load_nanobind_compiled_sdfg()` but for `ctypes`.

    Note that this is a low level function and it is highly recommended to use
    ``load_precompiled_sdfg()`` which handles both interface types.

    :param library_path: Path to the compiled library representing ``sdfg``.
    :param sdfg: The SDFG, will be referenced by the returned ``CompiledSDFG``.
    :param stub_library_path: The path to the stub library.
    """
    library_path = pathlib.Path(library_path)
    if not library_path.is_file():
        raise FileNotFoundError("Compiled SDFG library not found: " + library_path)
    libstub_path = (
        _get_stub_library_path(library_path) if stub_library_path is None else pathlib.Path(stub_library_path).resolve()
    )
    assert libstub_path.is_file()

    lib = csd.ReloadableDLL(library_filename=library_path, libstub_path=libstub_path)
    return csd.CtypesCompiledSDFG(sdfg, lib, sdfg.arg_names)
