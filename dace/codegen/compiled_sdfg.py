# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Contains functionality to load, use, and invoke compiled SDFG libraries."""

import builtins
import ctypes
import dis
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
from functools import partial
from typing import TYPE_CHECKING, Any

import numpy as np

from dace import data as dt
from dace import dtypes, hooks, symbolic
from dace.codegen import exceptions as cgx
from dace.config import Config
from dace.sdfg import nodes

if TYPE_CHECKING:  # Avoid import loop
    from dace.sdfg import SDFG


class ReloadableDLL:
    """
    A reloadable shared object (or dynamically linked library), which
    bypasses Python's dynamic library reloading issues.
    """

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

    def _encoded_filename(self) -> ctypes.c_char_p | ctypes.c_wchar_p:
        """The path to the library as the operating system expects it."""
        if os.name == "nt":  # UTF-16
            return ctypes.c_wchar_p(self._library_filename)
        return ctypes.c_char_p(self._library_filename.encode("utf-8"))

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
        counter = 0
        while is_loaded:
            # Convert library filename to string according to OS
            if os.name == "nt":
                # As UTF-16
                lib_cfilename = ctypes.c_wchar_p(lib_filename)
            else:
                # As UTF-8
                lib_cfilename = ctypes.c_char_p(lib_filename.encode("utf-8"))

            # Test if the library is loaded.
            is_loaded = self._stub.is_library_loaded(lib_cfilename)

            if is_loaded == 1:
                warnings.warn(f"Library {self._library_filename} already loaded, renaming file")

                # The library is loaded, copy the _original_ library file to a new file
                #  and then try to load that. We only do the copy if the new new name is
                #  free. It seems that at least on LINUX there is some issue if we
                #  overwrite a file that already exists.
                lib_filename = self._library_filename + f"_{counter}"
                counter += 1
                if pathlib.Path(lib_filename).exists():
                    assert pathlib.Path(lib_filename).is_file()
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


def _rebuild_callbacks(sdfg: "SDFG", arguments: dict[str, Any]) -> dict[str, Callable]:
    """
    Creates the callbacks of an SDFG that was loaded from a file. The file contains their source code, but not the
    functions in ``SDFG.callback_objects``.

    A callback usually calls a function of the user, which the file cannot contain either. It uses the function with the
    same name in the arguments, so programs must also pass the functions in their closure as arguments. If a name is not
    defined, the callback is left out, since an exception for an undefined name would only occur while the program runs.

    The source code is not executed: ``build_synthesized_callback`` only accepts a single function definition.

    :param sdfg: The SDFG.
    :param arguments: The arguments of the call.
    :return: The callbacks by name.
    """
    from dace.frontend.python.common import interpreter_callable  # Avoid import loops
    from dace.sdfg.analysis.schedule_tree.treenodes import build_synthesized_callback

    # The functions in a closure can have another signature, for programs that pass each argument separately
    functions = {name: interpreter_callable(value) for name, value in arguments.items() if callable(value)}
    result = {}
    for name, source in sdfg.callback_sources.items():
        environment = {"numpy": np, **sdfg.constants, **arguments, **functions}
        try:
            callback = build_synthesized_callback(source, name, environment)
        except Exception:
            callback = None
        if callback is None:
            continue
        names = {each.argval for each in dis.get_instructions(callback) if each.opname == "LOAD_GLOBAL"}
        if all(each in environment or hasattr(builtins, each) for each in names):
            result[name] = callback
    return result


class ProgramException(ctypes.Structure):
    """The exception that a program raised, with the layout of ``dace::ProgramException`` (``exception.h``)."""

    _fields_ = [
        ("name", ctypes.c_char_p),
        ("description", ctypes.c_char_p),
        ("arguments", ctypes.c_void_p),
        ("claimed", ctypes.c_bool),
        ("failed", ctypes.c_bool),
    ]
    ARGUMENT_BYTES = 16


#: The function with which a program gives up its reference to an array (see ``shared_arrays.h``)
_RELEASE_FUNCTION = ctypes.CFUNCTYPE(None, ctypes.c_void_p)


class _CallbackErrors(list):
    """
    The exceptions that callbacks raised during a call, after which no other callbacks run. This is also the case after
    the program itself raised an exception.
    """

    def __init__(self) -> None:
        super().__init__()
        self.program_exception: ProgramException | None = None

    def append(self, error: BaseException) -> None:
        """Records an exception, and tells the program to end once the callback returns."""
        super().append(error)
        if self.program_exception is not None:
            self.program_exception.failed = True

    def __bool__(self) -> bool:
        return len(self) > 0 or (self.program_exception is not None and self.program_exception.name is not None)


class _ArrayDeleter:
    """
    Frees an array of a program with the function ``__dace_free_array`` of its library. The library stays loaded as long as
    the deleter exists, even if the program is deleted.
    """

    def __init__(self, library: ReloadableDLL) -> None:
        self._stub = library._stub  # Every ``load`` creates a new one, which stays loaded
        self._library = ctypes.c_void_p(self._stub.load_library(library._encoded_filename()))
        self._free = library.get_symbol("__dace_free_array", restype=None)

    def __call__(self, address: int, alignment: int) -> None:
        self._free(ctypes.c_void_p(address), ctypes.c_size_t(alignment))

    def __del__(self) -> None:
        self._stub.unload_library(self._library)


def _find_allocation(
    share_array: Callable[..., int], state: ctypes.c_void_p, release: Callable[[int], None], address: int
) -> tuple[int, int] | None:
    """
    Finds the array of a program that contains an address, and informs the program that Python has a view of it.

    :param share_array: The function ``__dace_share_array`` of the program.
    :param state: The state of the program.
    :param release: The function that the program calls instead of freeing the array.
    :param address: The address.
    :return: The address and alignment of the array, or None if the memory does not belong to the program.
    """
    begin, alignment = ctypes.c_void_p(), ctypes.c_size_t()
    found = share_array(state, ctypes.c_void_p(address), release, ctypes.byref(begin), ctypes.byref(alignment))
    return (begin.value, alignment.value) if found else None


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

        # Only programs that raise exceptions or call Python functions export this function
        self._get_exception = self.get_exported_function(
            "__dace_get_exception", restype=ctypes.POINTER(ProgramException)
        )

        # Only programs with arrays that callbacks receive export this function
        self._share_array = self.get_exported_function("__dace_share_array", restype=ctypes.c_int)

        # Cache SDFG return values
        self._return_syms: dict[str, Any] = None
        # Contains the shape of the array or the name if the return array is passed as argument.
        self._retarray_shapes: list[tuple[str, np.dtype, dtypes.StorageType, tuple[int], tuple[int], int]] = []
        # Is only `True` if the return value is a scalar _and_ a ``pyobject``.
        self._retarray_is_pyobject: list[bool] = []
        self._return_arrays: list[np.ndarray] = []
        self._callback_retval_references: list[Any] = []  # Avoids garbage-collecting callback return values
        self._callback_errors = _CallbackErrors()  # Raised by callbacks during the current call
        self._argument_to_pyobject = dtypes.ArgumentObjects()  # Maps ctypes arguments back to original Python objects
        self._release_array = _RELEASE_FUNCTION(self._argument_to_pyobject.release)  # Must outlive the calls

        # If there are return values, the following is set to ``True`` only if it is a single value. Note that
        #  ``False`` either means that a tuple is returned or there are no return values.
        # NOTE: Necessary to handle the case of a tuple with one element.
        self._is_single_value_ret: bool = False
        self._return_args: tuple[str] = ()
        if "__return" in self._sdfg.arrays:
            assert not any(aname.startswith("__return_") for aname in self._sdfg.arrays.keys())
            self._is_single_value_ret = True
            self._return_args = ("__return",)
        else:
            # We can not use `sorted` here because it sorts the strings alphabetical order
            #  and thus `__return_30` ends up before `__return_4`.
            return_arguments = {aname for aname in self._sdfg.arrays.keys() if aname.startswith("__return_")}
            self._return_args = tuple(f"__return_{i}" for i in range(len(return_arguments)))
            assert return_arguments == set(self._return_args)

        # Cache SDFG argument properties
        self._typedict = self._sdfg.arglist()
        self._sig = self._sdfg.signature_arglist(with_types=False, arglist=self._typedict)
        self._free_symbols = self._sdfg.free_symbols
        self._symbol_arguments = self._free_symbols.intersection(self._sig)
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
            if res == ctypes.c_void_p(0):
                raise RuntimeError("DaCe application failed to initialize")

            self._libhandle = res
            self._initialized = True
            if self._share_array is not None:
                self._argument_to_pyobject.find_allocation = partial(
                    _find_allocation, self._share_array, self._libhandle, self._release_array
                )
                self._argument_to_pyobject.create_deleter = partial(_ArrayDeleter, self._lib)
            if self._get_exception is not None:
                self._callback_errors.program_exception = self._get_exception(self._libhandle).contents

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
            self._callback_errors.program_exception = None  # Part of the state that is deleted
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
        :note: If a Python callback raises an exception, the program ends when the callback returns, and the exception is
               raised here. The outputs contain everything that the program wrote before. Iterations of a parallel map
               that run at the same time as the callback are completed.
        """
        self._callback_errors.clear()
        try:
            # Call initializer function if necessary, then SDFG
            if self._initialized is False:
                self._lib.load()
                self._initialize(initargs)

            with hooks.invoke_compiled_sdfg_call_hooks(self, callargs):
                if self.do_not_execute is False:
                    self._cfunc(self._libhandle, *callargs)
                    self._own_returned_objects()

            # Optionally get errors from call. Read what this SDFG's generated code recorded rather than
            # the GPU runtime's last-error slot, which is per-host-thread and shared process-wide.
            if do_gpu_check and self._gpu_last_error is not None:
                lasterror: int = self._gpu_last_error(self._libhandle)
                if lasterror != 0:
                    raise RuntimeError(
                        f'An error was detected when calling "{self._sdfg.name}": {self._get_error_text(lasterror)}'
                    )
        except (RuntimeError, TypeError, UnboundLocalError, KeyError, cgx.DuplicateDLLError, ReferenceError):
            self._callback_errors.program_exception = None
            self._lib.unload()
            self._initialized = False
            raise
        # Callbacks do not run after an exception of the program, so that their exceptions are always the first
        if len(self._callback_errors) > 0:
            raise self._callback_errors[0]
        if self._callback_errors:
            self._raise_program_exception(self._callback_errors.program_exception)

    def _raise_program_exception(self, exception: ProgramException) -> None:
        """
        Raises the exception that the program recorded, by calling the function that creates it.

        :raises RuntimeError: If the function does not exist, for example because the SDFG was loaded from a file and
                              the exception has a class that is not built into Python.
        """
        name = exception.name.decode("utf-8")
        function = self._sdfg.callback_objects.get(name) or _rebuild_callbacks(self._sdfg, {}).get(name)
        types = (each.symbols.get(name) for each in self._sdfg.all_sdfgs_recursive())
        callback_type = next((each for each in types if isinstance(each, dtypes.callback)), None)
        if function is not None and callback_type is not None:
            size = exception.ARGUMENT_BYTES
            values = ctypes.string_at(exception.arguments, len(callback_type.input_types) * size)
            arguments = [
                np.frombuffer(values, each.dtype.type, count=1, offset=i * size).item()
                for i, each in enumerate(callback_type.input_types)
            ]
            callback_type.get_trampoline(function, {}, None, None)(*arguments)
        raise RuntimeError(f'"{self._sdfg.name}" raised an exception:\n{exception.description.decode("utf-8")}')

    def _own_returned_objects(self) -> None:
        """
        Adds a reference to each returned Python object. The program stores pointers to the objects in the return
        arrays, which release their elements when they are deleted.
        """
        for array, is_object in zip(self._return_arrays, self._retarray_is_pyobject):
            if is_object:
                for element in array.flat:
                    ctypes.pythonapi.Py_IncRef(ctypes.py_object(element))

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

        missing_symbols = self._symbol_arguments - kwargs.keys()
        if missing_symbols:
            kwargs.update(self._infer_symbols(missing_symbols, kwargs))

        # NOTE: This might invalidate the elements associated to the return values of
        #   all argument vectors that were created before.
        self._initialize_return_values(kwargs)

        # Add the return values to the arguments, since they are part of the C signature.
        for desc, arr in zip(self._retarray_shapes, self._return_arrays):
            kwargs[desc[0]] = arr

        sig = self._sig
        typedict = self._typedict
        # Callbacks the SDFG carries itself (synthesized by a frontend rather
        # than taken from the caller's closure) default the corresponding
        # argument; an explicitly passed value still wins. Read per call, so
        # assigning them after compilation still takes effect.
        callbacks = self._sdfg.callback_objects
        if (self._sdfg.callback_sources.keys() - callbacks.keys() - kwargs.keys()) & typedict.keys():
            callbacks = {**_rebuild_callbacks(self._sdfg, kwargs), **callbacks}
        if len(kwargs) > 0 or callbacks:
            # Construct mapping from arguments to signature
            arglist = []
            argtypes = []
            argnames = []
            for a in sig:
                try:
                    arglist.append(kwargs[a] if a in kwargs else callbacks[a])
                    argtypes.append(typedict[a])
                    argnames.append(a)
                except KeyError:
                    raise KeyError(self._missing_argument_message(a))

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
                callback_errors=self._callback_errors,
            )
            for aval, atype, aname in zip(arglist, argtypes, argnames)
        )

        symbols = self._free_symbols
        callparams = tuple(
            (carg, aname)
            for arg, carg, aname in zip(arglist, cargs, argnames)
            if not ((hasattr(arg, "name") and arg.name in self._constants) and symbolic.issymbolic(arg))
        )
        newargs = tuple(carg for carg, _aname in callparams)
        initargs = tuple(carg for carg, aname in callparams if aname in symbols)

        return (newargs, initargs)

    def _infer_symbols(self, names: set[str], arguments: dict[str, Any]) -> dict[str, int]:
        """
        Infers symbols that the caller did not supply from the shapes and strides of the given arrays.

        :param names: The names of the symbols.
        :param arguments: The given arguments.
        :return: The values of the symbols that can be inferred.
        """
        # Avoid import loop
        from dace.frontend.python.parser import infer_symbols_from_datadescriptor

        try:
            inferred = infer_symbols_from_datadescriptor(self._sdfg, arguments)
        except ValueError:  # Unknown or ambiguous. The symbol is reported as missing if the program uses it
            return {}
        return {name: int(value) for name, value in inferred.items() if name in names and value.is_Integer}

    def _missing_argument_message(self, name: str) -> str:
        """The error text for an argument the caller did not supply, naming the
        Python-callback case, whose argument is a callable rather than data and
        is normally filled in from the SDFG itself."""
        descriptor = self._typedict.get(name)
        if isinstance(getattr(descriptor, "dtype", descriptor), dtypes.callback):
            return (
                f'Missing program argument "{name}": it is a callback, so its value is a callable. '
                'Frontends record the callables they synthesize in "SDFG.callback_objects", which is filled '
                "in here automatically -- but those are runtime objects and do not survive serialization, "
                "so an SDFG loaded from a file needs them passed explicitly or restored into "
                '"SDFG.callback_objects".'
            )
        return f'Missing program argument "{name}"'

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

        if storage == dtypes.StorageType.GPU_Global:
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
                # The formula is negative for an empty slice with a step
                total_size = max(int(symbolic.evaluate(arr.total_size, syms)), 0)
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
