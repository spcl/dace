# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Contains functionality to load, use, and invoke compiled SDFG libraries."""

import ctypes
import filecmp
import hashlib
import os
import pathlib
import pickle
import re
import shutil
import subprocess
import sys
import tempfile
import warnings
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from dace import data as dt
from dace import dtypes, hooks, symbolic
from dace.codegen import exceptions as cgx
from dace.config import Config
from dace.sdfg import nodes


class ReloadableDLL:
    """
    A reloadable shared object (or dynamically linked library), which
    bypasses Python's dynamic library reloading issues.
    """

    loaded_contents: dict[str, bytes] = {}

    @staticmethod
    def content_hash(filename: str) -> bytes:
        digest = hashlib.sha256()
        with open(filename, "rb") as library:
            for chunk in iter(lambda: library.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.digest()

    def __init__(self, library_filename, **kwargs):
        """Creates a new reloadable shared object.

        The path to the library must be given. The path of the stub library is inferred
        from it. This means it is expected that it is located in the same folder,
        see `_get_stub_library_path()` for more information.

        :param library_filename: Path to library file.
        :param libstub_path: Optional path to the stub library.
        """
        from dace.codegen.compiler import _get_stub_library_path

        self._library_filename = str(pathlib.Path(library_filename).resolve())

        if "libstub_path" in kwargs:
            self._stub_filename = str(pathlib.Path(kwargs.pop("libstub_path")).resolve())
        else:
            self._stub_filename = str(_get_stub_library_path(self._library_filename))
        assert len(kwargs) == 0

        self._stub = None
        self._lib = None

    def get_symbol(self, name, restype=ctypes.c_int):
        """Returns a symbol (e.g., function name) in the loaded library."""

        if self._lib is None or self._lib.value is None:
            raise ReferenceError(
                "ReloadableDLL can only be used with a " + '"with" statement or with load() and unload()'
            )

        func = self._stub.get_symbol(self._lib, ctypes.c_char_p(name.encode()))
        if func is None:
            raise KeyError(f"Function {name} not found in library {os.path.basename(self._library_filename)}")

        return ctypes.CFUNCTYPE(restype)(func)

    def is_loaded(self) -> bool:
        """Checks if the library is already loaded."""

        # If internal library is already loaded, skip
        if self._lib is not None and self._lib.value is not None:
            return True
        if not os.path.isfile(self._stub_filename):
            return False
        try:
            self._stub = ctypes.CDLL(self._stub_filename)
        except OSError:
            return False

        # Set return types of stub functions
        self._stub.load_library.restype = ctypes.c_void_p
        self._stub.get_symbol.restype = ctypes.c_void_p

        lib_cfilename = None
        # Convert library filename to string according to OS
        if os.name == "nt":
            # As UTF-16
            lib_cfilename = ctypes.c_wchar_p(self._library_filename)
        else:
            # As UTF-8
            tt = self._library_filename.encode("utf-8")
            lib_cfilename = ctypes.c_char_p(tt)

        return self._stub.is_library_loaded(lib_cfilename) == 1

    def load(self):
        """Loads the internal library using the stub."""

        # If internal library is already loaded, skip
        if self._lib is not None and self._lib.value is not None:
            return
        self._stub = ctypes.CDLL(self._stub_filename)

        # Set return types of stub functions
        self._stub.load_library.restype = ctypes.c_void_p
        self._stub.get_symbol.restype = ctypes.c_void_p

        # Check if library is already loaded
        is_loaded = True
        lib_cfilename = None
        lib_filename = self._library_filename
        library_contents = self.content_hash(lib_filename)
        counter = 0
        while is_loaded:
            # Convert library filename to string according to OS
            if os.name == "nt":
                # As UTF-16
                lib_cfilename = ctypes.c_wchar_p(lib_filename)
            else:
                # As UTF-8
                lib_cfilename = ctypes.c_char_p(lib_filename.encode("utf-8"))

            # A library already loaded by this class can be shared if its bytes have not changed.
            is_loaded = self._stub.is_library_loaded(lib_cfilename)
            if is_loaded == 1 and self.loaded_contents.get(lib_filename) == library_contents:
                break

            if is_loaded == 1:
                warnings.warn(f"Library {self._library_filename} already loaded, renaming file")

                # The library is loaded, copy the _original_ library file to a new file
                #  and then try to load that. We only do the copy if the new new name is
                #  free. It seems that at least on LINUX there is some issue if we
                #  overwrite a file that already exists.
                lib_filename = self._library_filename + f"_{counter}"
                counter += 1
                # A leftover copy of an older build is skipped, never loaded in place of the library
                while pathlib.Path(lib_filename).exists() and not filecmp.cmp(
                    self._library_filename, lib_filename, shallow=False
                ):
                    lib_filename = self._library_filename + f"_{counter}"
                    counter += 1
                if pathlib.Path(lib_filename).exists():
                    # A copy of this build is reused unless it is loaded too, so repeated runs add no copies
                    continue

                # The file name is not taken, so make a copy. There might be a race condition
                #  here in the presence of multiple processes.
                # TODO: Investigate if we should switch to hardlinks if they are supported.
                try:
                    assert self._library_filename != lib_filename
                    shutil.copyfile(self._library_filename, lib_filename)
                except shutil.Error:
                    raise cgx.DuplicateDLLError(
                        f"Library {os.path.basename(self._library_filename)}"
                        "is already loaded somewhere else and cannot be unloaded. "
                        "Please use a different name for the SDFG/program."
                    )

        # Actually load the library
        self._lib = ctypes.c_void_p(self._stub.load_library(lib_cfilename))
        self._library_filename = lib_filename

        if self._lib.value is None:
            # Try to understand why the library is not loading, if dynamic
            # linker is used
            reason = ""
            if os.name == "posix":
                result = subprocess.run(["ld", self._library_filename], capture_output=True)
                stderr = result.stderr.decode("utf-8")
                reason = "Reason:\n" + "\n".join([l for l in stderr.split("\n") if "_start" not in l])
            raise RuntimeError(f"Could not load library {os.path.basename(self._library_filename)}. {reason}")
        self.loaded_contents[lib_filename] = library_contents

    def unload(self):
        """Unloads the internal library using the stub."""

        if self._stub is None:
            return

        self._stub.unload_library(self._lib)
        self._lib = None
        del self._stub
        self._stub = None

    def __enter__(self, *args, **kwargs):
        self.load()
        return self

    def __exit__(self, *args, **kwargs):
        self.unload()

    def __copy__(self):
        raise RuntimeError(f"Can not copy ReloadableDLL({self._library_filename})")

    def __deepcopy__(self, memodict={}):
        raise RuntimeError(f"Can not copy ReloadableDLL({self._library_filename})")


def init_argument_values(argtuple: Sequence[Any]) -> tuple[Any, ...]:
    """The plain Python values behind a marshalled ``__dace_init`` argument tuple.

    :param argtuple: Marshalled init arguments, as built by ``CompiledSDFG.construct_arguments``.
    :returns: One comparable value per argument.
    """
    return tuple(arg.value if isinstance(arg, ctypes._SimpleCData) else arg for arg in argtuple)


class CompiledSDFG:
    """
    A compiled SDFG object that can be called through Python.

    This class makes an SDFG binary callable. Normally a user will not create it
    directly, instead, it is generated by utilities such as ``SDFG.compile()``.

    The class performs the following tasks:

    - It ensures that the SDFG object is properly initialized, either by a direct
        call to ``initialize()`` or the first time it is called. Furthermore, it will
        also take care of the finalization if it goes out of scope.
    - It marshalls Python arguments into C arguments.


    There are two ways in which a compiled SDFG can be called. The first is using
    ``__call__()``, i.e. as a normal function. However, this always processes
    the arguments and performs type checks, which introduces overhead (especially with
    many arguments). The second way is the advanced interface, which allows to decompose
    the calling into three steps: ``construct_arguments()``, ``fast_call()``, and
    ``convert_return_values()``. This way, the argument processing is only done once,
    and the user can call ``fast_call()`` multiple times with minimal overhead.

    :note: In previous versions, the arrays used as return values were sometimes reused.
           However, this was changed and every time ``construct_arguments()`` is called
           new arrays are allocated.
    :note: It is not possible to return Python scalars. Instead, NumPy arrays of size
           1 are returned. Note that currently using scalars as return values
           triggers a validation error in ``SDFG.validate``. The only exception are
           Python objects (pyobjects) returned directly.
    """

    def __init__(self, sdfg, lib: ReloadableDLL, argnames: list[str] | None = None):
        from dace.sdfg import SDFG

        self._sdfg: SDFG = sdfg
        self._lib = lib
        self._initialized = False
        self._libhandle = ctypes.c_void_p(0)
        self.do_not_execute = False

        # Contains the pointer arguments that were used to call the SDFG with ``__call__()``.
        # It is also used by ``get_workspace_size()``.
        # NOTE: Using its contents might be dangerous as only the pointers to arrays are
        # stored. It is the user's responsibility to ensure that they are valid.
        self._lastargs = None

        lib.load()  # Explicitly load the library
        self._init = lib.get_symbol(f"__dace_init_{sdfg.name}")
        self._init.restype = ctypes.c_void_p
        self._exit = lib.get_symbol(f"__dace_exit_{sdfg.name}")
        self._exit.restype = ctypes.c_int
        self._cfunc = lib.get_symbol(f"__program_{sdfg.name}")
        # Present exactly when a GPU target emitted its init/exit pair, which is a sharper test than
        # the ``has_gpu_code`` heuristic below.
        self._gpu_last_error = self.get_exported_function("__dace_gpu_last_error", restype=ctypes.c_int)
        from dace.sdfg.symbol_repo import program_assumptions  # Avoid import loop

        # The orders proofs took from symbol scales, checked against the symbol values of every call
        self._assumptions = program_assumptions(sdfg)
        self._check_assumptions = (
            lib.get_symbol(f"__dace_check_assumptions_{sdfg.name}", restype=ctypes.c_int) if self._assumptions else None
        )
        self._initarg_names: tuple[str, ...] = ()

        # Cache SDFG return values
        self._return_syms: dict[str, Any] = None
        # Contains the shape of the array or the name if the return array is passed as argument.
        self._retarray_shapes: list[tuple[str, np.dtype, dtypes.StorageType, tuple[int], tuple[int], int]] = []
        # Is only `True` if the return value is a scalar _and_ a ``pyobject``.
        self._retarray_is_pyobject: list[bool] = []
        self._return_arrays: list[np.ndarray] = []
        self._callback_retval_references: list[Any] = []  # Avoids garbage-collecting callback return values
        self._argument_to_pyobject: dict[Any, Any] = {}  # Maps ctypes arguments back to original Python objects

        # If there are return values, the following is set to ``True`` only if it is a single value. Note that
        #  ``False`` either means that a tuple is returned or there are no return values.
        # NOTE: Necessary to handle the case of a tuple with one element.
        self._is_single_value_ret: bool = False
        self._return_args: tuple[str] = ()
        # A slot in ``returned_arguments`` has no container: it hands back the argument it names.
        return_slots = self._sdfg.arrays.keys() | self._sdfg.returned_arguments.keys()
        if "__return" in return_slots:
            assert not any(aname.startswith("__return_") for aname in return_slots)
            self._is_single_value_ret = True
            self._return_args = ("__return",)
        else:
            # We can not use `sorted` here because it sorts the strings alphabetical order
            #  and thus `__return_30` ends up before `__return_4`.
            return_arguments = {aname for aname in return_slots if aname.startswith("__return_")}
            self._return_args = tuple(f"__return_{i}" for i in range(len(return_arguments)))
            assert return_arguments == set(self._return_args)

        # Cache SDFG argument properties
        self._typedict = self._sdfg.arglist()
        self._sig = self._sdfg.signature_arglist(with_types=False, arglist=self._typedict)
        # The set the init arguments are filtered by BELOW must be the one the generated
        # ``__dace_init_`` signature was built from -- `SDFG.init_signature` takes
        # `used_symbols(all_symbols=False)`, the symbols the code actually needs as arguments. The
        # wider `free_symbols` additionally carries symbols that only appear in descriptor shapes,
        # and passing one of those hands ctypes an extra positional value that shifts every later
        # parameter: pgemv's `GM` sorts ahead of `Px`, so `Cblacs_gridinit` received an array extent
        # as the process-grid width and BLACS aborted the whole job.
        self._init_symbols = self._sdfg.used_symbols(all_symbols=False)
        self._constants = self._sdfg.constants
        self.argnames = argnames

        if self.argnames is None and len(sdfg.arg_names) != 0:
            warnings.warn(
                "You passed `None` as `argnames` to `CompiledSDFG`, but the SDFG you passed has positional"
                " arguments. This is allowed but deprecated."
            )

        if any(aval.storage == dtypes.StorageType.GPU_Global for _, _, aval in self._sdfg.arrays_recursive()):
            self.has_gpu_code = True
        elif any(
            isinstance(node, (nodes.EntryNode, nodes.ExitNode, nodes.LibraryNode))
            and node.schedule in dtypes.GPU_SCHEDULES
            for node, _ in self._sdfg.all_nodes_recursive()
        ):
            self.has_gpu_code = True
        else:
            self.has_gpu_code = False

        self.external_memory_types = {
            aval.storage
            for _, _, aval in self._sdfg.arrays_recursive()
            if aval.lifetime == dtypes.AllocationLifetime.External
        }

        # A persistent transient is allocated in ``__dace_init``, i.e. ONCE, from the first call's
        # symbol values. When its extent names a symbol the caller supplies per call, a later call
        # with a larger value writes past that allocation -- silent out-of-bounds, a segfault on a
        # good day. Detected here so the per-call comparison in ``fast_call`` costs nothing for the
        # SDFGs that cannot hit it.
        self.reinit_on_symbol_change = any(
            aval.lifetime == dtypes.AllocationLifetime.Persistent and symbolic.issymbolic(aval.total_size)
            for _, _, aval in self._sdfg.arrays_recursive()
        )
        self.init_symbol_values: tuple[Any, ...] | None = None

    def get_exported_function(self, name: str, restype=None) -> Callable[..., Any] | None:
        """
        Tries to find a symbol by name in the compiled SDFG, and convert it to a callable function
        with the (optionally) given return type (void by default). If no such function exists, returns None.

        :param name: Name of the function to query.
        :return: Callable to the function, or None if doesn't exist.
        """
        try:
            return self._lib.get_symbol(name, restype=restype)
        except KeyError:  # Function not found
            return None

    def get_state_struct(self) -> ctypes.Structure:
        """Attempt to parse the SDFG source code and extract the state struct. This method will parse the first
        consecutive entries in the struct that are pointers. As soon as a non-pointer or other unparseable field is
        encountered, the method exits early. All fields defined until then will nevertheless be available in the
        structure.

        :return: the ctypes.Structure representation of the state struct.
        """
        if not self._libhandle:
            raise ValueError("Library was not initialized")

        return ctypes.cast(self._libhandle, ctypes.POINTER(self._try_parse_state_struct())).contents

    def _try_parse_state_struct(self) -> type[ctypes.Structure] | None:
        from dace.codegen.targets.cpp import mangle_dace_state_struct_name  # Avoid import cycle

        # the path of the main sdfg file containing the state struct
        main_src_path = os.path.join(
            os.path.dirname(os.path.dirname(self._lib._library_filename)), "src", "cpu", self._sdfg.name + ".cpp"
        )
        code = open(main_src_path).read()

        code_flat = code.replace("\n", " ")

        # try to find the first struct definition that matches the name we are looking for in the sdfg file
        match = re.search(f"struct {mangle_dace_state_struct_name(self._sdfg)} {{(.*?)}};", code_flat)
        if match is None or len(match.groups()) != 1:
            return None

        # get the definitions from the struct
        struct_defn = match[1]

        fields = []
        for field_str in struct_defn.split(";"):
            field_str = field_str.strip()

            match_name = re.match(
                r"(?:const)?\s*(.*)(?:\s+\*\s*|\s*\*\s+\_\_restrict\_\_\s+)([a-zA-Z_][a-zA-Z_0-9]*)$", field_str
            )
            if match_name is None:
                # reached a non-ptr field or something unparsable, we have to abort here
                break

            # we have a ptr field
            name = match_name[2]
            fields.append((name, ctypes.c_void_p))

        class State(ctypes.Structure):
            _fields_ = fields

        return State

    def get_workspace_sizes(self) -> dict[dtypes.StorageType, int]:
        """
        Returns the total external memory size to be allocated for this SDFG.

        Note that the function queries the sizes of the last call that was made by
        ``__call__()`` or ``initialize()``. Calls made by ``fast_call()`` or ``safe_call()``
        will not be considered.

        :return: A dictionary mapping storage types to the number of bytes necessary
                 to allocate for the SDFG to work properly.
        :note: It is the user's responsibility that all arguments, especially the array
               arguments, remain valid between the call to ``__call__()`` or ``initialize()``
               and the call to this function.
        """
        if not self._initialized:
            raise ValueError(
                "Compiled SDFG is uninitialized, please call ``initialize`` prior to querying external memory size."
            )
        if self._lastargs is None:
            raise ValueError(
                "To use ``get_workspace_sizes()``, ``__call__()`` or ``initialize()`` must be called beforehand."
            )

        result: dict[dtypes.StorageType, int] = {}
        for storage in self.external_memory_types:
            func = self._lib.get_symbol(f"__dace_get_external_memory_size_{storage.name}")
            func.restype = ctypes.c_size_t
            result[storage] = func(self._libhandle, *self._lastargs[1])

        return result

    def set_workspace(self, storage: dtypes.StorageType, workspace: Any):
        """
        Sets the workspace for the given storage type to the given buffer.

        Note that the function queries the sizes of the last call that was made by
        ``__call__()`` or ``initialize()``. Calls made by ``fast_call()`` or ``safe_call()``
        will not be considered.

        :param storage: The storage type to fill.
        :param workspace: An array-convertible object (through ``__[cuda_]array_interface__``,
                          see ``array_interface_ptr``) to use for the workspace.
        :note: It is the user's responsibility that all arguments, especially the array
            arguments, remain valid between the call to ``__call__()`` or ``initialize()``
            and the call to this function.
        """
        if not self._initialized:
            raise ValueError(
                "Compiled SDFG is uninitialized, please call ``initialize`` prior to setting external memory."
            )
        if storage not in self.external_memory_types:
            raise ValueError(f"Compiled SDFG does not specify external memory of {storage}")
        if self._lastargs is None:
            raise ValueError(
                "To use ``get_workspace_sizes()``, ``__call__()`` or ``initialize()`` must be called beforehand."
            )

        func = self._lib.get_symbol(f"__dace_set_external_memory_{storage.name}", None)
        ptr = dtypes.array_interface_ptr(workspace, storage)
        func(self._libhandle, ctypes.c_void_p(ptr), *self._lastargs[1])

    @property
    def filename(self):
        return self._lib._library_filename

    @property
    def sdfg(self):
        return self._sdfg

    def _initialize(self, argtuple):
        if self._init is not None:
            res = ctypes.c_void_p(self._init(*argtuple))
            # ctypes pointers compare by identity, so the old ``== c_void_p(0)`` never matched and a
            # failed initializer went on to be called with a null handle.
            if res.value is None:
                raise RuntimeError("DaCe application failed to initialize")
            # A failed device allocation in the initializer is only recorded: the handle comes back valid, and
            # the first kernel then dereferences the null buffer.
            if self._gpu_last_error is not None and (error := self._gpu_last_error(res)) != 0:
                if self._exit is not None:
                    self._exit(res)
                raise RuntimeError(
                    f'DaCe application "{self._sdfg.name}" failed to initialize: {self._get_error_text(error)}'
                )

            self._libhandle = res
            self._initialized = True
            self.init_symbol_values = init_argument_values(argtuple)

    def reinitialize(self, argtuple):
        """Free the init-time allocations and redo them for a new set of symbol values.

        :param argtuple: The marshalled init arguments of the call that changed the symbols.
        """
        if self._exit is not None and self._initialized is True:
            res: int = self._exit(self._libhandle)
            self._initialized = False
            if res != 0:
                raise RuntimeError(
                    f'An error was detected after running "{self._sdfg.name}": {self._get_error_text(res)}'
                )
        self._initialized = False
        self._libhandle = ctypes.c_void_p(0)
        self._initialize(argtuple)

    def initialize(self, *args, **kwargs):
        """
        Initializes the compiled SDFG without invoking it.

        :param args: Arguments to call SDFG with.
        :param kwargs: Keyword arguments to call SDFG with.
        :return: If successful, returns the library handle (as a ctypes pointer).
        :note: This call requires the same arguments as it would when normally calling the program.
        """
        if self._initialized:
            return

        # Construct arguments in the exported C function order
        callargtuple, initargtuple = self.construct_arguments(*args, **kwargs)
        self._initialize(initargtuple)

        # The main reason for setting `_lastargs` here is, to allow calls to `get_workspace_size()`.
        self._lastargs = (callargtuple, initargtuple)

        return self._libhandle

    def finalize(self):
        # ``fast_call`` unloads the library when a call fails, which leaves every cached function
        # pointer dangling, so an uninitialized handle must never be called through.
        if self._exit is not None and self._initialized is True:
            res: int = self._exit(self._libhandle)
            self._initialized = False
            if res != 0:
                raise RuntimeError(
                    f'An error was detected after running "{self._sdfg.name}": {self._get_error_text(res)}'
                )

    def _get_error_text(self, result: str | int) -> str:
        from dace.codegen import common  # Circular import

        if self.has_gpu_code:
            if isinstance(result, int):
                result = common.get_gpu_runtime().get_error_string(result)
            return (
                f"{result}. Consider enabling synchronous debugging mode (environment variable: "
                "DACE_compiler_cuda_syncdebug=1) to see where the issue originates from."
            )
        else:
            return result

    def __call__(self, *args, **kwargs):
        """
        Forwards the Python call to the compiled ``SDFG``.

        The order of the positional arguments is expected to be the same as in the
        ``argnames`` member. The function will perform the following tasks:
        - Calling ``construct_arguments()`` and creating the argument vector and
            allocating the memory for the return values.
        - Performing the actual call via ``fast_call()`` (with enabled error checks).
        - Converting the return value into the expected format via ``convert_return_values()``
          and returning that value.

        :note: The memory for the return values is only allocated the first
               time this function is called. Thus, this function will always
               return the same objects. To force the allocation of new memory
               you can call ``clear_return_values()`` in advance.
        """
        argtuple, initargtuple = self.construct_arguments(*args, **kwargs)  # Missing arguments will be detected here.
        self._lastargs = (argtuple, initargtuple)
        self.fast_call(argtuple, initargtuple, do_gpu_check=True)
        return self.convert_return_values()

    def safe_call(self, *args, **kwargs):
        """
        Forwards the Python call to the compiled ``SDFG`` in a separate process to avoid crashes in the main process. Raises an exception if the SDFG execution fails.

        :note: The current implementation does not handle return values.
               Thus output can only be transmitted through in/out arguments.
        """
        if any(aname == "__return" or aname.startswith("__return_") for aname in self.sdfg.arrays.keys()):
            raise NotImplementedError("`CompiledSDFG.safe_call()` does not support return values.")

        # Pickle the SDFG and arguments
        with tempfile.NamedTemporaryFile(mode="wb", delete=False) as f:
            pickle.dump(
                {
                    "library_path": self._lib._library_filename,
                    "stublibrary_path": self._lib._stub_filename,
                    "sdfg": self.sdfg,
                    "args": args,
                    "kwargs": kwargs,
                },
                f,
            )
            temp_path = f.name

        # Call the SDFG in a separate process
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                f"""
import pickle
from dace.codegen import compiled_sdfg as csd
from dace.config import Config

Config.set('compiler', 'allow_view_arguments', value=True)  # Python 3.14+

with open(r"{temp_path}", "rb") as f:
    data = pickle.load(f)
library_path = data['library_path']
libstub_path = data['stublibrary_path']
sdfg = data['sdfg']

lib = csd.ReloadableDLL(library_filename=library_path, libstub_path=libstub_path)
obj = csd.CompiledSDFG(sdfg, lib, sdfg.arg_names)
obj(*data['args'], **data['kwargs'])

with open(r"{temp_path}", "wb") as f:
    pickle.dump({{
        'args': data['args'],
        'kwargs': data['kwargs']
    }}, f)
             """,
            ]
        )

        # Receive the result
        with open(temp_path, "rb") as f:
            data = pickle.load(f)
            for i in range(len(args)):
                if hasattr(args[i], "__setitem__"):
                    args[i].__setitem__(slice(None), data["args"][i])
            for k in kwargs:
                if hasattr(kwargs[k], "__setitem__"):
                    kwargs[k].__setitem__(slice(None), data["kwargs"][k])

        # Clean up
        os.remove(temp_path)
        if result.returncode != 0:
            raise RuntimeError(f"SDFG execution failed with return code {result.returncode}.")

    def fast_call(
        self,
        callargs: Sequence[Any],
        initargs: Sequence[Any],
        do_gpu_check: bool = False,
    ) -> None:
        """
        Calls the underlying binary functions directly and bypassing argument sanitation.

        This is a faster, but less user friendly version of ``__call__()``. While
        ``__call__()`` will transform its Python arguments such that they can be
        forwarded and allocate memory for the return values, this function assumes
        that this processing was already done by the user.
        To build the argument vectors you should use ``self.construct_arguments()``.

        :param callargs:        Arguments passed to the actual computation.
        :param initargs:        Arguments passed to the initialization function.
        :param do_gpu_check:    Check if errors happened on the GPU.

        :note: This is an advanced interface.
        :note: In previous versions this function also called ``convert_return_values()``.
        """
        try:
            # Call initializer function if necessary, then SDFG
            if self._initialized is False:
                self._lib.load()
            # Checked with the library loaded: a failed call unloads it
            if self._check_assumptions is not None:
                self.raise_on_broken_assumption(initargs)
            if self._initialized is False:
                self._initialize(initargs)
            elif self.reinit_on_symbol_change and init_argument_values(initargs) != self.init_symbol_values:
                # The persistent (init-time) allocations were sized by the previous call's symbols.
                self.reinitialize(initargs)

            with hooks.invoke_compiled_sdfg_call_hooks(self, callargs):
                if self.do_not_execute is False:
                    self._cfunc(self._libhandle, *callargs)

            # Optionally get errors from call. Read what this SDFG's generated code recorded rather than
            # the GPU runtime's last-error slot, which is per-host-thread and shared process-wide.
            if do_gpu_check and self._gpu_last_error is not None:
                lasterror: int = self._gpu_last_error(self._libhandle)
                if lasterror != 0:
                    raise RuntimeError(
                        f'An error was detected when calling "{self._sdfg.name}": {self._get_error_text(lasterror)}'
                    )
            return
        except (RuntimeError, TypeError, UnboundLocalError, KeyError, cgx.DuplicateDLLError, ReferenceError):
            self._lib.unload()
            self._initialized = False
            raise

    def raise_on_broken_assumption(self, initargs: Sequence[Any]) -> None:
        """Raises if the symbol values break a declared assumption or an order a proof took from the symbol scales."""
        broken = self._check_assumptions(*initargs)
        if broken == 0:
            return
        relation = self._assumptions[broken - 1]
        values = ", ".join(
            f"{name}={value.value if isinstance(value, ctypes._SimpleCData) else value}"
            for name, value in zip(self._initarg_names, initargs)
            if name in symbolic.relation_names(relation)
        )
        from dace.sdfg.symbol_repo import relation_text  # Avoid import loop

        raise ValueError(
            f'"{self._sdfg.name}" was optimized assuming {relation_text(relation)} (declared, or SMALL symbols being '
            f"much smaller than the others), which does not hold for {values}"
        )

    def __del__(self):
        if self._initialized is True:
            self.finalize()
            self._initialized = False
            if self._libhandle is not None and ctypes is not None:
                self._libhandle = ctypes.c_void_p(0)
        self._lib.unload()

    def construct_arguments(self, *args: Any, **kwargs: Any) -> tuple[tuple[Any], tuple[Any]]:
        """
        Construct the argument vectors suitable for from its argument.

        The function returns a pair of tuples that are suitable for ``fast_call()``.
        The first element thereof is ``callargs``, i.e., the full set of marshalled arguments.
        The second element is ``initargs``, which are only used/needed the first time
        an SDFG is called.

        It is important that this function will also allocate new return values.
        The array objects are managed by ``self`` and remain valid until this
        function is called again. However, they are also returned by ``self.__call__()``.

        It is also possible to pass return-value arrays directly as arguments.
        In that case, the allocation for that return value will be skipped.

        :note: In case of arrays, the returned argument vectors only contain the
               pointers to the underlying memory. Thus, it is the user's responsibility
               to ensure that the memory remains allocated until the argument vector is used.
        :note: This is an advanced interface.
        """
        if self.argnames is None and len(args) != 0:
            raise KeyError("Passed positional arguments to an SDFG that does not accept them.")
        elif len(args) > 0 and self.argnames is not None:
            positional_arguments = dict(zip(self.argnames, args))
            if not positional_arguments.keys().isdisjoint(kwargs.keys()):
                raise ValueError(
                    f"The arguments were passed as both positional and keyword arguments: {set(positional_arguments.keys()).intersection(kwargs.keys())}"
                )
            kwargs.update(positional_arguments)

        # A shape symbol of a non-transient container is in the signature even when the code does not read it, so a
        # caller passing only the arrays has it inferred from them, as a call through the frontend does.
        missing_symbols = {name for name in self._sig if name not in kwargs and name in self._sdfg.symbols}
        if missing_symbols:
            from dace.frontend.python.parser import infer_symbols_from_datadescriptor

            inferred = infer_symbols_from_datadescriptor(self._sdfg, kwargs, exclude=set(kwargs))
            kwargs.update({name: value for name, value in inferred.items() if name in missing_symbols})

        # NOTE: This might invalidate the elements associated to the return values of
        #   all argument vectors that were created before.
        self._initialize_return_values(kwargs)

        # Add the return values to the arguments, since they are part of the C signature.
        for desc, arr in zip(self._retarray_shapes, self._return_arrays):
            kwargs[desc[0]] = arr

        sig = self._sig
        typedict = self._typedict
        if len(kwargs) > 0:
            # Construct mapping from arguments to signature
            arglist = []
            argtypes = []
            argnames = []
            for a in sig:
                try:
                    arglist.append(kwargs[a])
                    argtypes.append(typedict[a])
                    argnames.append(a)
                except KeyError:
                    raise KeyError(f'Missing program argument "{a}"')

        else:
            if len(sig) > 0:
                raise KeyError(f"Missing program arguments: {', '.join(sig)}")
            arglist = []
            argtypes = []
            argnames = []
            sig = []

        # Conversion to ctypes arguments and some more type checking
        self._argument_to_pyobject.clear()
        no_view_arguments = not Config.get_bool("compiler", "allow_view_arguments")
        cargs = tuple(
            dt.make_ctypes_argument(
                aval,
                atype,
                aname,
                allow_views=not no_view_arguments,
                symbols=kwargs,
                callback_retval_references=self._callback_retval_references,
                argument_to_pyobject=self._argument_to_pyobject,
            )
            for aval, atype, aname in zip(arglist, argtypes, argnames)
        )

        symbols = self._init_symbols
        callparams = tuple(
            (carg, aname)
            for arg, carg, aname in zip(arglist, cargs, argnames)
            if not ((hasattr(arg, "name") and arg.name in self._constants) and symbolic.issymbolic(arg))
        )
        newargs = tuple(carg for carg, _aname in callparams)
        initargs = tuple(carg for carg, aname in callparams if aname in symbols)
        self._initarg_names = tuple(aname for _carg, aname in callparams if aname in symbols)

        return (newargs, initargs)

    def convert_return_values(self) -> Any | tuple[Any, ...]:
        """
        Convert the return arguments.

        Execute the ``return`` statement and return. This function should only be called
        after ``fast_call()`` has been run.
        Keep in mind that it is not possible to return scalars (with the exception of
        ``pyobject``s), they will be always returned as an array with shape ``(1,)``.

        :note: This is an advanced interface.
        :note: After ``fast_call()`` returns it is only allowed to call this function once.
        """
        # TODO: Make sure that the function is called only once by checking it.
        # NOTE: Currently, it is not possible to return a scalar value, see
        #       ``tests/python_frontend/return_value_test.py:test_return_scalar``
        if not self._return_arrays:
            return None
        elif self._is_single_value_ret:
            assert len(self._return_arrays) == 1
            return self._return_arrays[0].item() if self._retarray_is_pyobject[0] else self._return_arrays[0]
        else:
            return tuple(
                r.item() if is_pyobj else r for r, is_pyobj in zip(self._return_arrays, self._retarray_is_pyobject)
            )

    def clear_return_values(self):
        warnings.warn('The "CompiledSDFG.clear_return_values" API is deprecated.', DeprecationWarning)

    def _create_array(
        self,
        _: str,
        dtype: np.dtype,
        storage: dtypes.StorageType,
        shape: tuple[int],
        strides: tuple[int],
        total_size: int,
    ):
        ndarray = np.ndarray
        zeros = np.empty

        if storage is dtypes.StorageType.GPU_Global:
            try:
                import cupy

                # Set allocator to GPU
                def ndarray(*args, buffer=None, **kwargs):
                    if buffer is not None:
                        buffer = buffer.data
                    return cupy.ndarray(*args, memptr=buffer, **kwargs)

                zeros = cupy.empty
            except (ImportError, ModuleNotFoundError):
                raise NotImplementedError("GPU return values are unsupported if cupy is not installed")

        # Create an array with the properties of the SDFG array
        return ndarray(shape, dtype, buffer=zeros(total_size, dtype), strides=strides)

    def _initialize_return_values(self, kwargs):
        # Obtain symbol values from arguments and constants
        syms = dict()
        sdfg_arrays = self.sdfg.arrays
        syms.update({k: v for k, v in kwargs.items() if k not in sdfg_arrays})
        syms.update(self.sdfg.constants)

        # Clear references from last call (allow garbage collection)
        self._callback_retval_references.clear()

        if self._initialized and self._return_syms == syms:
            # Use stored sizes to recreate arrays (fast path)
            self._return_arrays = tuple(
                kwargs[desc[0]] if desc[0] in kwargs else self._create_array(*desc) for desc in self._retarray_shapes
            )
            return

        self._return_syms = syms
        self._return_arrays = []
        self._retarray_shapes = []
        self._retarray_is_pyobject = []
        for arrname in self._return_args:
            argument = self._sdfg.returned_arguments.get(arrname)
            if argument is not None:
                # Stored as an argument-passed return, so the fast path above hands back the argument as well.
                self._return_arrays.append(kwargs[argument])
                self._retarray_shapes.append((argument,))
                self._retarray_is_pyobject.append(False)
                continue
            arr = self._sdfg.arrays[arrname]
            if arr.transient:
                raise ValueError(f'Used the special array name "{arrname}" as transient.')

            elif arrname in kwargs:
                # The return value is passed as an argument, in that case store the name in `self._retarray_shapes`.
                warnings.warn(f'Return value "{arrname}" is passed as a regular argument.', stacklevel=2)
                self._return_arrays.append(kwargs[arrname])
                self._retarray_shapes.append((arrname,))

            elif isinstance(arr, dt.Stream):
                raise NotImplementedError("Return streams are unsupported")

            else:
                shape = tuple(symbolic.evaluate(s, syms) for s in arr.shape)
                dtype = arr.dtype.as_numpy_dtype()
                total_size = int(symbolic.evaluate(arr.total_size, syms))
                strides = tuple(symbolic.evaluate(s, syms) * arr.dtype.bytes for s in arr.strides)
                shape_desc = (arrname, dtype, arr.storage, shape, strides, total_size)
                self._retarray_shapes.append(shape_desc)

                # Create an array with the properties of the SDFG array
                return_array = self._create_array(*shape_desc)
                self._return_arrays.append(return_array)

            # BUG COMPATIBILITY(PR#2206):
            #   In the original version `_retarray_is_pyobject` was named `_retarray_is_scalar`, however
            #   since scalars could not be returned on an [implementation level](https://github.com/spcl/dace/pull/1609)
            #   it was only used for `pyobject`s in _some_ cases. Since `pyobject`s are essentially `void` pointers,
            #   it was possible to return them as scalars.
            #   However, if the return value was passed as argument, i.e., the first `elif`, then it
            #   was ignored if `arr` was a `pyobject`. Only if the return value was managed by `self`,
            #   i.e. the `else` case, then it was considered. The problem is that it was done using the
            #   following check: `isinstance(arr, dt.Scalar) or isinstance(arr.dtype, dtypes.pyobject)`
            #   Because of the `or`, _everything_ whose `dtype` is `pyobject` was classified
            #   as a scalar `pyobject`, i.e., one element.
            #   The correct behavior would be to change the `or` to an `and` but then several unit
            #   tests (`test_pyobject_return`, `test_pyobject_return_tuple` and `test_nested_autoparse[False]`
            #   in `tests/python_frontend/callee_autodetect_test.py`) will fail.
            #   The following code is bug compatible and also allows to pass a `pyobject` directly, i.e.,
            #   through `kwargs`.
            if isinstance(arr.dtype, dtypes.pyobject):
                if isinstance(arr, dt.Scalar):
                    # Proper scalar.
                    self._retarray_is_pyobject.append(True)
                elif isinstance(arr, dt.Array):
                    # An array, let's check if it is just a wrapper for a single value.
                    if not (len(arr.shape) == 1 and arr.shape[0] == 1):
                        warnings.warn(
                            f"Decay an array of `pyobject`s with shape {arr.shape} to a single one.", stacklevel=2
                        )
                    self._retarray_is_pyobject.append(True)
                else:
                    raise ValueError(
                        f'Does not know how to handle "{arrname}", which is a {type(arr).__name__} of `pyobject`.'
                    )
            else:
                self._retarray_is_pyobject.append(False)

        assert (not self._is_single_value_ret) or (len(self._return_arrays) == 1)
        assert len(self._return_arrays) == len(self._retarray_shapes) == len(self._retarray_is_pyobject)
        self._return_arrays = tuple(self._return_arrays)
