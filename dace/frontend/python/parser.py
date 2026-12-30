# Copyright 2019-2021 ETH Zurich and the DaCe authors. All rights reserved.
"""DaCe Python parsing functionality and entry point to Python frontend."""

import ast
import copy
import dis
import functools
import inspect
import numbers
import os
import sys
import threading
import types as pytypes
import warnings
from collections.abc import Callable, Hashable, Sequence
from typing import TYPE_CHECKING, Any, ForwardRef, Union, get_args, get_origin

import numpy
import sympy

from dace import data, dtypes, hooks, symbolic
from dace.config import Config
from dace.data import Array, Data, create_datadescriptor
from dace.frontend.python import astutils, cached_program, folding, newast, parse_session, preprocessing, return_hints
from dace.frontend.python import common as pycommon
from dace.frontend.python.call_analysis import ReboundValue
from dace.sdfg import SDFG
from dace.sdfg import utils as sdutils
from dace.sdfg.copying import StoredSDFG
from dace.transformation.passes.prune_symbols import RemoveUnusedSymbols

if TYPE_CHECKING:
    from dace.codegen.compiled_sdfg import CompiledSDFG
    from dace.sdfg.analysis.schedule_tree import treenodes as tn

#: Names in explicit dataflow, which has a different meaning if Python runs it
_EXPLICIT_DATAFLOW = frozenset({"tasklet", "consume", "mapscope", "consumescope", "define_stream", "define_streamarray"})

try:
    import mpi4py

    from dace.sdfg.utils import distributed_compile
except ImportError:
    mpi4py = None

ArgTypes = dict[str, Data]

#: The types of Python numbers, as opposed to NumPy scalars, which are subclasses of some of them
_PYTHON_NUMBERS = frozenset({bool, int, float, complex})

#: The number of closures with which a program looks for a cached version of itself
_MAX_CLOSURES = 8

#: How often a program that cannot be compiled is compiled again because it uses other global variables
_MAX_FAILURES = 4


class _RunningPrograms(threading.local):
    """The programs that the current thread runs. Their callbacks can call them again."""

    def __init__(self) -> None:
        self.programs: list[DaceProgram] = []


_RUNNING = _RunningPrograms()


class _Attempt:
    """Whether a call of a program can still be repeated, since neither the program nor any other user code ran yet."""

    def __init__(self) -> None:
        self.is_repeatable = True


def is_fallback_strict() -> bool:
    """Whether errors in the frontend are raised, instead of running the program in the Python interpreter."""
    return Config.get_bool("frontend", "strict_fallback")


def _names_in(code: pytypes.CodeType) -> set[str]:
    """The names of global and outer variables, and of attributes, that a function and its nested functions use."""
    result = {*code.co_names, *code.co_freevars}
    for constant in code.co_consts:
        if isinstance(constant, pytypes.CodeType):
            result |= _names_in(constant)
    return result


def _has_shift_statement(code: pytypes.CodeType) -> bool:
    """Whether a function has a statement such as ``tmp << A[i]``, which is a memlet between two containers."""
    shifts = ("<<", ">>", "BINARY_LSHIFT", "BINARY_RSHIFT")  # Python 3.10 has one instruction for each operator
    instructions = list(dis.get_instructions(code))
    return any(
        (first.argrepr if first.opname == "BINARY_OP" else first.opname) in shifts and second.opname == "POP_TOP"
        for first, second in zip(instructions, instructions[1:])
    )


def _get_argnames(f) -> list[str]:
    """Returns a Python function's argument names."""
    try:
        return list(inspect.signature(f).parameters.keys())
    except AttributeError:
        return inspect.getargspec(f).args


def _is_empty(val: Any) -> bool:
    """Helper function to deal with inspect._empty."""
    return val is inspect._empty


def _is_compiletime_callable(val: Any) -> bool:
    """
    Whether an argument given for a parameter without a type hint is a Python
    function that has to be resolved when the program is parsed, rather than
    passed to it as data.

    A plain function has no data descriptor worth the name --
    :func:`~dace.data.create_datadescriptor` can only give it
    ``callback(None)``, a callback whose return type is unknown -- and a
    compiled program cannot consume a Python function as a value anyway.
    Treating it as compile-time is what lets the frontend expand it: inline a
    lambda, detect a callback, or lower a ``@dace.program`` callee.

    Restricted to plain functions and bound methods. Callable *objects* are
    left alone: they can carry a ``__descriptor__`` or ``__sdfg__``, and a
    program may well mean to take one as data.
    """
    return inspect.isfunction(val) or inspect.ismethod(val)


def _is_array_of_numbers(value: list | tuple) -> bool:
    """
    Whether an argument without a type hint becomes an array: a (nested) list of numbers, or a tuple of numbers with
    different types. DaCe does not support mixed types, so that the elements of the array have the common type of NumPy.
    """
    types, pending = set(), list(value)
    while pending:
        each = pending.pop()
        if isinstance(each, list):
            pending.extend(each)
        else:
            types.add(type(each))
    if not all(issubclass(each, (numbers.Number, numpy.bool_)) for each in types):
        return False
    return isinstance(value, list) or (type(value) is tuple and len(types) > 1)


def _is_union(hint: Any) -> bool:
    return get_origin(hint) in (Union, pytypes.UnionType)


def _element_types(hint: Any) -> set[Any] | None:
    """The types of the elements in the type hint of a (nested) sequence, or None if it is another type hint."""
    if get_origin(hint) not in (list, tuple, Sequence):
        return None
    types: set[Any] = set()
    for each in get_args(hint):
        if each is not Ellipsis:
            nested = _element_types(each)
            types |= {each} if nested is None else nested
    return types


def _scalar_type(hint: Any) -> dtypes.typeclass | None:
    """The type in the type hint of a number or string, or None if it is another type hint."""
    try:
        descriptor = create_datadescriptor(hint)
    except (TypeError, ValueError, KeyError):
        return None
    if not isinstance(descriptor, data.Scalar) or isinstance(descriptor.dtype, (dtypes.callback, dtypes.pyobject)):
        return None
    return descriptor.dtype


def _type_from_hint(hint: Any, value: Any) -> Any | None:
    """
    Finds out the type of an argument whose type hint is a union or a sequence (``list[float]``).

    :param hint: The type hint.
    :param value: The argument, or ``inspect.Parameter.empty`` if it is not given.
    :return: The data descriptor, or the argument itself if it defines the type. None for all other type hints.
    """
    if _is_union(hint):
        types = [each for each in get_args(hint) if each is not type(None)]
        if len(types) > 1:
            return data.Scalar(dtypes.pyobject())
        if value is None and _element_types(types[0]) is not None:
            return data.Scalar(dtypes.pyobject())
        if _element_types(types[0]) is None:
            scalar_type = _scalar_type(types[0])
            if scalar_type is None or _is_empty(value):
                return None
            if scalar_type == dtypes.string:
                return data.Scalar(dtypes.pyobject())
            return create_datadescriptor(None) if value is None else None  # None is a compile-time value
        hint = types[0]
    elements = _element_types(hint)
    if elements is None or _is_empty(value):
        return None
    if any(map(_is_union, elements)):
        return data.Scalar(dtypes.pyobject())
    element_type = _scalar_type(next(iter(elements))) if len(elements) == 1 else None
    if element_type in (None, dtypes.string) or not isinstance(value, (list, tuple)):
        return value
    try:
        return data.Array(element_type, numpy.shape(value))
    except ValueError:  # Nested sequences of different lengths
        return value


def _get_cell_contents_or_none(cell):
    try:
        return cell.cell_contents
    except ValueError:  # Empty cell
        return None


def _get_locals_and_globals(f):
    """Retrieves a list of local and global variables for the function ``f``.
    This is used to retrieve variables around and defined before  @dace.programs for adding symbols and constants.
    """
    result = {"__dace__": True}
    # Update globals, then locals
    result.update(f.__globals__)

    # Python 3.14+: Also get globals from the annotate function
    if sys.version_info >= (3, 14):
        annotate_func = getattr(f, "__annotate__", None)
        if annotate_func is not None:
            result.update(annotate_func.__globals__)

    # grab the free variables (i.e. locals)
    if f.__closure__ is not None:
        result.update(dict(zip(f.__code__.co_freevars, [_get_cell_contents_or_none(x) for x in f.__closure__])))

    if sys.version_info >= (3, 14):
        # Python 3.14+: Also get locals from the annotate function
        if annotate_func is not None and annotate_func.__closure__ is not None:
            result.update(
                dict(
                    zip(
                        annotate_func.__code__.co_freevars,
                        [_get_cell_contents_or_none(x) for x in annotate_func.__closure__],
                    )
                )
            )

    return result


class InconsistentSymbolsError(pycommon.DaceUsageError, ValueError):
    """Raised if the shapes of arguments do not match the symbols in the type hints of the program."""


def infer_symbols_from_datadescriptor(
    sdfg: SDFG, args: dict[str, Any], exclude: set[str] | None = None
) -> dict[str, Any]:
    """
    Infers the values of SDFG symbols (not given as arguments) from the shapes
    and strides of input arguments (e.g., arrays).

    :param sdfg: The SDFG that is being called.
    :param args: A dictionary mapping from current argument names to their
                 values. This may also include symbols.
    :param exclude: An optional set of symbols to ignore on inference.
    :return: A dictionary mapping from symbol names that are not in ``args``
             to their inferred values.
    :raise ValueError: If symbol values are ambiguous.
    :raise InconsistentSymbolsError: If the shapes of the arguments give one symbol different values.
    """
    exclude = exclude or set()
    exclude = {symbolic.symbol(s) for s in exclude}
    equations = []
    symbols = set()

    # Collect equations and symbols from arguments and shapes
    for arg_name, arg_val in args.items():
        if arg_name in sdfg.arrays:
            desc = sdfg.arrays[arg_name]
            if not hasattr(arg_val, "shape"):
                continue
            symbolic_values = list(desc.shape) + list(desc.strides) + list(desc.offset)
            given_values = list(arg_val.shape)
            given_strides = []
            if hasattr(arg_val, "strides"):
                # NumPy arrays use bytes in strides
                factor = getattr(arg_val, "itemsize", 1)
                given_strides = [s // factor for s in arg_val.strides]
            given_offset = list(arg_val.offset) if hasattr(arg_val, "offset") else []
            given_values += given_strides + given_offset

            for sym_dim, real_dim in zip(symbolic_values, given_values):
                repldict = {}
                for sym in symbolic.symlist(sym_dim).values():
                    newsym = symbolic.symbol("__SOLVE_" + str(sym))
                    if str(sym) in args:
                        exclude.add(newsym)
                    else:
                        symbols.add(newsym)
                        exclude.add(sym)
                    repldict[sym] = newsym

                # ``ipow`` is a codegen-only spelling of ``Pow``; restore ``Pow`` so ``solve`` can
                # invert the shape. A Function-head rewrite can't ride in ``repldict`` (symbol
                # rename), so do it here.
                if isinstance(sym_dim, sympy.Basic):
                    sym_dim = sym_dim.replace(symbolic.ipow, lambda b, e: b**e)

                # Replace symbols with __SOLVE_ symbols so as to allow
                # the same symbol in the called SDFG
                if repldict:
                    sym_dim = sym_dim.subs(repldict)

                if symbolic.issymbolic(sym_dim - real_dim):
                    equations.append(sym_dim - real_dim)

    if len(symbols) == 0:
        return {}

    # Solve for all at once
    results = sympy.solve(equations, *symbols, dict=True, exclude=exclude)
    if len(results) > 1:
        raise ValueError(f"Ambiguous values for symbols in inference. Options: {str(results)}")
    if len(results) == 0:
        raise InconsistentSymbolsError(None, None, "Cannot infer values for symbols in inference.")

    result = results[0]
    if not result:
        raise ValueError("Cannot infer values for symbols in inference.")

    # Remove __SOLVE_ prefix
    return {str(k)[8:]: v for k, v in result.items()}


class DaceProgram(pycommon.SDFGConvertible):
    """A data-centric program object, obtained by decorating a function with
    ``@dace.program``."""

    def __init__(
        self,
        f,
        args,
        kwargs,
        auto_optimize,
        device,
        constant_functions=False,
        recreate_sdfg: bool = True,
        regenerate_code: bool = True,
        recompile: bool = True,
        distributed_compilation: bool = False,
        method: bool = False,
        use_explicit_cf: bool = True,
        ignore_type_hints: bool = False,
        inline: bool = True,
        no_callbacks: bool = False,
    ):

        signature_source = (
            f.__func__ if method and inspect.ismethod(f) and getattr(f, "__self__", None) is not None else f
        )

        self.f = f
        self.dec_args = args
        self.dec_kwargs = kwargs
        self.resolve_functions = constant_functions
        self.argnames = _get_argnames(signature_source)
        if method:
            self.objname = self.argnames[0]
            self.argnames = self.argnames[1:]
        else:
            self.objname = None
        self.autoopt = auto_optimize
        self.device = device
        self._methodobj: Any = None  #: Object whose method this program is
        self._object_arguments: set[str] = set()  #: Arguments with a warning that only callbacks can use them
        #: The locations of statements that became callbacks because of an error after lowering, with the error. None
        #: unless the program is being parsed (see :meth:`_retry_with_callbacks`).
        self._interpreted: dict[tuple[Any, ...], Exception] | None = None
        #: The calls that may keep an array for which there was already a warning, while :attr:`_interpreted` is not None
        self._reported_warnings: set[Any] | None = None
        self._statement_locations: set[tuple[Any, ...]] = set()  #: The statements of the last parsed schedule tree
        #: Parameters that the program modifies (see :meth:`_modified_lists`), or None if this is not known yet
        self._modified_parameters: set[str] | None = None
        self._list_arguments: tuple[str, ...] = ()  #: Sequences of the current call, whose elements are Python numbers
        self.validate: bool = True  #: Whether to validate on code generation
        self.recreate_sdfg = recreate_sdfg
        self.regenerate_code = regenerate_code
        self.recompile = recompile
        self.use_explicit_cf = use_explicit_cf
        self.distributed_compilation = distributed_compilation
        self.ignore_type_hints = ignore_type_hints

        #: Whether a call to this program from another ``@dace.program`` may be
        #: inlined into the caller. ``inline=False`` keeps the call a real
        #: NestedSDFG, which is what transformations and analyses that operate
        #: on nesting (``InlineMultistateSDFG``, ``RefineNestedAccess``, memlet
        #: propagation through a nested SDFG) need in order to have something to
        #: work on. It also makes the callee's declared argument shapes binding
        #: rather than advisory, since the arguments cross a real boundary.
        self.inline = inline

        #: Whether parsing raises an exception instead of creating callbacks to the Python interpreter
        self.no_callbacks = no_callbacks

        self.global_vars = _get_locals_and_globals(f)
        self.signature = inspect.signature(signature_source)
        self.default_args = {
            pname: pval.default for pname, pval in self.signature.parameters.items() if not _is_empty(pval.default)
        }
        self.symbols = {k for k, v in self.global_vars.items() if isinstance(v, symbolic.symbol)}
        self.closure_arg_mapping: dict[str, Callable[[], Any]] = {}
        self.resolver: pycommon.SDFGClosure = None

        # Add type annotations from decorator arguments (DEPRECATED)
        if self.dec_args:
            warnings.warn(
                "Using decorator arguments for types is deprecated. "
                "Please use type hints on function arguments instead."
            )
            for arg, pval in zip(self.dec_args, self.signature.parameters.values()):
                pval._annotation = arg

        # Keep a set of compile-time arguments to ignore
        self.constant_args = {
            pname
            for pname, pval in self.signature.parameters.items()
            if self._evaluate_annotation(pval.annotation) is dtypes.compiletime
        }

        if self.argnames is None:
            self.argnames = []

        #: The current values of compile-time arguments and of the object of a method, while the program is called
        self._current_constants: dict[str, Any] = {}

        # Cache SDFGs with last used arguments
        self._cache = self._new_cache()
        # These sets fill up after the first parsing of the program and stay
        # the same unless the argument types change
        self.closure_array_keys: set[str] = set()
        self.closure_constant_keys: set[str] = set()

        #: The closure of the program that was used last, and the arguments that are not part of it
        self._closure: tuple[pycommon.SDFGClosure, set[str]] | None = None
        #: What was evaluated to parse it, see :mod:`dace.frontend.python.folding`
        self._folded: list[Any] = []

        #: Attributes and global variables that the caller of this program may have changed, so that it has to read them
        #: when it runs (see :mod:`dace.frontend.python.rebound_values`)
        self.rebound_values: frozenset[ReboundValue] = frozenset()
        self._rebound_versions: dict[frozenset[ReboundValue], DaceProgram] = {}

        #: The types of arguments with which the program cannot be compiled, so that Python runs it, and the values that
        #: it used from outside of the function each time
        self._failures: dict[cached_program.ProgramCacheKey, set[Hashable]] = {}
        self._has_warned_about_fallback = False

    def with_rebound_values(self, rebound_values: frozenset[ReboundValue]) -> "DaceProgram":
        """
        Returns the version of this program that reads the given values when it runs, instead of replacing them by their
        values.

        :param rebound_values: The attributes and global variables.
        """
        if rebound_values == self.rebound_values:
            return self
        result = self._rebound_versions.get(rebound_values)
        if result is None:
            result = copy.copy(self)
            result.rebound_values = rebound_values
            result.resolver = None
            result.closure_arg_mapping = {}
            result.closure_array_keys, result.closure_constant_keys = set(), set()
            result._closure, result._folded = None, []
            result._cache = result._new_cache()
            result._failures = {}
            self._rebound_versions[rebound_values] = result
        return result

    def _new_cache(self) -> cached_program.DaceProgramCache:
        return cached_program.DaceProgramCache(self._eval_closure, evaluate_folded=self._folded_values)

    # A modified version of deepcopy that reuses the closure as-is
    def __deepcopy__(self, memo):
        import copy

        cls = self.__class__
        result = cls.__new__(cls)
        memo[id(self)] = result
        for k, v in self.__dict__.items():
            if k in ("f", "_methodobj", "rebound_values"):
                setattr(result, k, v)
            elif k == "_rebound_versions":
                setattr(result, k, {})
            elif k in ("global_vars", "_current_constants"):
                setattr(result, k, copy.copy(v))
            else:
                setattr(result, k, copy.deepcopy(v, memo))
        return result

    @functools.cached_property
    def _used_names(self) -> frozenset[str]:
        """All global names, outer variables and attributes in the program and its nested functions."""
        return frozenset(_names_in(self.f.__code__))

    @property
    def uses_explicit_dataflow(self) -> bool:
        """Whether the program contains tasklets or similar scopes, which have a different meaning if Python runs it."""
        return not _EXPLICIT_DATAFLOW.isdisjoint(self._used_names) or _has_shift_statement(self.f.__code__)

    @property
    def is_valid_python(self) -> bool:
        """
        Whether the Python interpreter can run the original function. This is not the case for explicit dataflow, and if
        the function uses symbols, whose values are only known in the compiled program.
        """
        if self.uses_explicit_dataflow:
            return False
        cells = dict(zip(self.f.__code__.co_freevars, self.f.__closure__ or ()))
        values = (
            _get_cell_contents_or_none(cells[name]) if name in cells else self.f.__globals__.get(name)
            for name in self._used_names
        )
        return not any(isinstance(value, symbolic.symbol) for value in values)

    def _can_run_in_python(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool:
        """
        Whether the Python interpreter can run a call of this program instead of the compiled program.

        This is not the case if the program uses features that only exist in compiled programs, if the user does not
        allow callbacks, or if the arguments do not match the parameters.
        """
        if not Config.get_bool("frontend", "use_nextgen") or self.no_callbacks or not self.is_valid_python:
            return False
        if Config.get_bool("frontend", "typed_callbacks_only"):
            return False
        try:
            self.signature.bind(*((None,) if self.objname is not None else ()), *args, **kwargs)
        except TypeError:
            return False
        return True

    def _call_in_python(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        """
        Runs the original function in the Python interpreter.

        :raises TypeError: If the result does not fit the return type hint.
        """
        hint, function = self.return_hint(), preprocessing.python_function(self)
        if hint is None or not isinstance(function, return_hints.CheckedFunction):
            return function(*args, **kwargs)
        return function.with_sizes(self._sizes_of_arguments(args, kwargs))(*args, **kwargs)

    def return_hint(self) -> return_hints.ReturnHint | None:
        """The type hint of the result, or None if there is none that defines a type that DaCe knows."""
        if self.ignore_type_hints or not Config.get_bool("frontend", "use_nextgen"):
            return None
        hint = self._evaluate_annotation(self.signature.return_annotation)
        return None if _is_empty(hint) else return_hints.ReturnHint.create(hint, self.name)

    def _sizes_of_arguments(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, int]:
        """The values of the symbols that are the size of an argument in its type hint."""
        result: dict[str, int] = {}
        for name, argument in (*zip(self.argnames, args), *kwargs.items()):
            parameter = self.signature.parameters.get(name)
            hint = self._evaluate_annotation(parameter.annotation) if parameter is not None else None
            if isinstance(hint, Array) and len(getattr(argument, "shape", ())) == len(hint.shape):
                for size, value in zip(hint.shape, argument.shape):
                    if isinstance(size, symbolic.symbol):
                        result.setdefault(size.name, value)
        return result

    def _failure_key(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> cached_program.ProgramCacheKey | None:
        """Identifies calls for which compiling the program fails in the same way, or None if this is not known."""
        try:
            argtypes, _, _, specified = self._get_type_annotations(args, kwargs)
            return cached_program.ProgramCacheKey(argtypes, {}, {}, specified)
        except Exception:  # Compiling the program raises the same error
            return None

    def _has_failed(self, key: cached_program.ProgramCacheKey | None) -> bool:
        """
        Whether the program could not be compiled for the given types of arguments. It is only compiled again if a value
        outside of the function is another one, and not for values that change in every call.
        """
        failed = self._failures.get(key, ())
        return len(failed) >= _MAX_FAILURES or bool(failed) and self._outer_values() in failed

    def _outer_values(self) -> Hashable:
        """Identifies the global and outer variables that the program uses, and the attributes of these objects."""
        values = {**_get_locals_and_globals(self.f), self.objname: self.methodobj}
        values = {name: value for name, value in values.items() if name in self._used_names or name == self.objname}
        for name, value in list(values.items()):
            if not isinstance(value, (pytypes.ModuleType, pytypes.FunctionType)):
                attributes = getattr(value, "__dict__", {})
                values.update((f"{name}.{each}", attributes[each]) for each in self._used_names & attributes.keys())
        return frozenset((name, folding.fingerprint(value)) for name, value in values.items())

    def _warn_about_fallback(self, reason: Exception) -> None:
        if self._has_warned_about_fallback:
            return
        self._has_warned_about_fallback = True
        from dace.frontend.python.nextgen.lowering.mechanisms.kept_arrays import responsible_error  # Avoid import loop

        kept = responsible_error(reason)
        for each in kept.kept if kept is not None else ():
            consequence = f"the whole program runs in the Python interpreter, because {kept.detail}"
            warnings.warn(each.message([consequence]), pycommon.KeptArrayWarning, stacklevel=3)
        code = self.f.__code__
        warnings.warn(
            f'Performance warning: The program "{self.name}" cannot be compiled, so the Python interpreter runs the '
            f"entire program\n"
            f'  in File "{code.co_filename}", line {code.co_firstlineno}\n'
            f"  reason: {type(reason).__name__}: {reason}\n"
            "To raise this error instead, set the configuration entry `frontend.strict_fallback` to True.",
            stacklevel=3,
        )

    def _reject_async_program(self) -> None:
        if inspect.iscoroutinefunction(self.f) or inspect.isasyncgenfunction(self.f):
            raise SyntaxError(
                "Async @dace.program functions are unsupported. "
                "Use a synchronous @dace.program and call async helpers as callbacks."
            )

    def auto_optimize(self, sdfg: SDFG, symbols: dict[str, int] = None) -> SDFG:
        """Invoke automatic optimization heuristics on internal program."""
        # Avoid import loop
        from dace.transformation.auto import auto_optimize as autoopt

        return autoopt.auto_optimize(sdfg, self.device, symbols=symbols)

    def to_sdfg(self, *args, simplify=None, save=False, validate=False, use_cache=False, **kwargs) -> SDFG:
        """
        Creates an SDFG from the DaCe function. If no type hints are provided on the function, example arrays/scalars
        (i.e., with the same shape and type) must be given to this method in order to construct a valid SDFG.

        :param args: JIT (i.e., without type hints) argument examples.
        :param kwargs: JIT (i.e., without type hints) keyword argument examples.
        :param simplify: Whether to simplify the SDFG after parsing (default is None, which uses the .dace.conf setting)
        :param save: Whether to save the SDFG to a file after parsing
        :param validate: Whether to validate the parsed SDFG
        :param use_cache: If True, tries to find an already parsed SDFG in the local cache. Otherwise, re-parses SDFG.
        :return: An SDFG object that can be transformed, saved, or called.
        """

        if self.recreate_sdfg == False:
            warnings.warn(
                "You are calling to_sdfg() on a dace program that "
                "has set 'recreate_sdfg' to False. "
                "This may not be what you want."
            )
        if self.recompile == False:
            warnings.warn(
                "You are calling to_sdfg() on a dace program that "
                "has set 'recompile' to False. "
                "This may not be what you want."
            )
        if self.autoopt == True:
            warnings.warn(
                "You are calling to_sdfg() on a dace program that "
                "has set `auto_optimize` to True. Automatic optimization will not be applied."
            )

        if use_cache:
            # Update global variables with current closure
            self.global_vars = _get_locals_and_globals(self.f)

            # Move "self" from an argument into the closure
            if self.methodobj is not None:
                self.global_vars[self.objname] = self.methodobj

            argtypes, arg_mapping, constant_args, specified = self._get_type_annotations(args, kwargs)

            # Add constant arguments to globals for caching
            self.global_vars.update(constant_args)
            self._current_constants = dict(constant_args)
            self._refresh_function_args(constant_args, specified)

            # Check cache for already-parsed SDFG
            _, entry = self._cached_entry(argtypes, specified, constant_args)
            if entry is not None:
                return entry.sdfg

        sdfg = self._parse(args, kwargs, simplify=simplify, save=save, validate=validate)

        if use_cache:
            # Parsing discovers the program's closure on the first call.
            cachekey = self._cache.make_key(
                argtypes, specified, self.closure_array_keys, self.closure_constant_keys, constant_args
            )
            self._cache.add(cachekey, sdfg, None, self._closure)

        return sdfg

    def to_schedule_tree(self, *args, debug: bool = False, **kwargs) -> "tn.ScheduleTreeRoot":
        """
        Creates a schedule tree directly from the DaCe Python frontend.

        :param args: JIT argument examples.
        :param kwargs: JIT keyword argument examples.
        :param debug: If True, runs extra verification between frontend passes.
        :return: A schedule-tree root object.
        """
        self._reject_async_program()
        self.global_vars = _get_locals_and_globals(self.f)

        if self.methodobj is not None:
            self.global_vars[self.objname] = self.methodobj

        with parse_session.parse_session():
            parsed_ast, closure, argtypes, removed_args, _, _ = self._preprocess_program(
                args, kwargs, next_frontend=True
            )
            return self._schedule_tree_from_closure(parsed_ast, closure, argtypes, removed_args, debug=debug)

    def __sdfg__(self, *args, **kwargs) -> SDFG:
        return self._parse(args, kwargs, simplify=None, save=False, validate=False)

    def compile(self, *args, simplify=None, save=False, **kwargs):
        """Convenience function that parses and compiles a DaCe program."""
        sdfg = self._parse(args, kwargs, simplify=simplify, save=save)

        if self.recreate_sdfg:
            # Invoke auto-optimization as necessary
            if Config.get_bool("optimizer", "autooptimize") or self.autoopt:
                sdfg = self.auto_optimize(sdfg)
                sdfg.simplify()

        return sdfg.compile(validate=self.validate)

    @property
    def methodobj(self) -> Any:
        return self._methodobj

    @methodobj.setter
    def methodobj(self, new_obj: Any):
        self._methodobj = new_obj

    @property
    def name(self) -> str:
        """Returns a unique name for this program."""
        result = ""
        if self.f.__module__ is not None and self.f.__module__ != "__main__":
            result += self.f.__module__.replace(".", "_") + "_"
        if self._methodobj is not None:
            result += type(self._methodobj).__name__ + "_"
        if self.f.__name__ == "<lambda>":
            return result + f"lambda_{self.f.__code__.co_firstlineno}"
        return result + self.f.__name__

    def __sdfg_signature__(self) -> tuple[Sequence[str], Sequence[str]]:
        return self.argnames, self.constant_args

    def __sdfg_closure__(self, reevaluate: dict[str, str] | None = None) -> dict[str, Any]:
        """
        Returns the closure arrays of the SDFG represented by the dace
        program as a mapping between array name and the corresponding value.

        :param reevaluate: If given, re-evaluates closure elements based on the
                           input mapping (keys: array names, values: expressions
                           to evaluate). Otherwise, re-evaluates
                           ``self.closure_arg_mapping``.
        :return: A dictionary mapping between a name in the closure and the
                 currently evaluated value.
        """
        # Move "self" from an argument into the closure
        if self.methodobj is not None:
            self.global_vars[self.objname] = self.methodobj

        if reevaluate is None:
            result = {k: v() for k, v in self.closure_arg_mapping.items()}
            if self.resolver is not None:
                result.update({k: v[1] for k, v in self.resolver.callbacks.items()})
            return result
        else:
            return {k: eval(v, self.global_vars) if isinstance(v, str) else v for k, v in reevaluate.items()}

    def closure_resolver(self, constant_args, given_args, parent_closure=None):
        def resolve() -> "pycommon.SDFGClosure":
            return self._preprocess(constant_args, given_args, parent_closure)[1]

        session = parse_session.current_session()
        if session is None or parent_closure is None:
            return resolve()
        return session.resolve_closure(self, constant_args, given_args, parent_closure, resolve)

    def _constants_of_call(self) -> dict[str, Any]:
        """The compile-time arguments and the object of a method in the current call."""
        if self.methodobj is None:
            return self._current_constants
        return {**self._current_constants, self.objname: self.methodobj}

    def _preprocess(self, constant_args, given_args, parent_closure=None):
        # Parse allowed global variables
        # (for inferring types and values in the DaCe program)
        global_vars = self._updated_global_vars()

        # If exist, obtain compile-time constants
        gvars = {}
        if constant_args is not None:
            gvars = {self.argnames[i]: v for i, v in constant_args.items() if isinstance(i, int)}
            gvars.update({k: v for k, v in constant_args.items() if not isinstance(k, int)})
        global_vars = {k: v for k, v in global_vars.items() if k not in self.argnames}

        # Move "self" from an argument into the closure
        if self.methodobj is not None:
            global_vars[self.objname] = self.methodobj

        # Set module aliases to point to their actual names
        modules = {k: v.__name__ for k, v in global_vars.items() if dtypes.ismodule(v)}
        modules["builtins"] = ""

        # Add symbols as globals with their actual names (sym_0 etc.)
        global_vars.update({v.name: v for _, v in global_vars.items() if isinstance(v, symbolic.symbol)})

        # Add default arguments that were not given as parameters
        given_args = given_args or set()
        given_default_args = {k: v for k, v in self.default_args.items() if k not in given_args}
        gvars.update(given_default_args)

        # Add constant arguments to global_vars
        global_vars.update(gvars)

        # Parse AST to create the SDFG
        return preprocessing.preprocess_dace_program(
            self.f,
            {},
            global_vars,
            modules,
            resolve_functions=self.resolve_functions,
            parent_closure=parent_closure,
            default_args=given_default_args.keys(),
            rebound_values=self.rebound_values,
            constant_names=(*gvars, *([] if self.methodobj is None else [self.objname])),
            current_constants=self._constants_of_call if parent_closure is None else None,
            **(preprocessing.next_frontend_options() if Config.get_bool("frontend", "use_nextgen") else {}),
        )

    def _set_closure(self, closure, removed_args):
        self.closure_arg_mapping = {k: get for k, (_, _, get, _) in closure.closure_arrays.items()}
        self.closure_array_keys = self.closure_arg_mapping.keys() - removed_args
        self.closure_constant_keys = closure.closure_constants.keys() - removed_args
        if closure.function_args:
            self.closure_constant_keys.add("<function arguments>")
        self.resolver = closure
        self._closure = closure, removed_args
        # The keys already contain the constants of the program itself
        own = {f"{source}": None for source in self.closure_constant_keys}
        self._folded = [
            *(value for value in closure.folded.values() if getattr(value, "source", None) not in own),
            *closure.nested_folded_values(),
        ]

    def _folded_values(self, constants: dict[str, Any] | None = None) -> tuple[Any, ...]:
        """
        What parsing the program evaluated, apart from the constants of the program itself, and the current values.

        :param constants: The compile-time arguments of the program.
        """
        return self._list_arguments + tuple((value.key, value.fingerprint(constants)) for value in self._folded)

    def _cached_entry(
        self, argtypes: ArgTypes, specified: set[str], constant_args: dict[str, Any]
    ) -> tuple[cached_program.ProgramCacheKey, cached_program.ProgramCacheEntry | None]:
        """
        Finds a parsed program, and uses its closure. The values that a key contains depend on what was evaluated to
        parse the program. For example, the two branches of a condition can use different constants.

        :return: The key, and the entry of the cache if there is one.
        """

        def key() -> cached_program.ProgramCacheKey:
            return self._cache.make_key(
                argtypes, specified, self.closure_array_keys, self.closure_constant_keys, constant_args
            )

        latest = self._closure
        result = key()
        if self._cache.has(result):
            entry = self._cache.get(result)
            # The closures of function arguments were just resolved again (see :meth:`_refresh_function_args`)
            if entry.closure is not None and entry.closure is not latest and not self.resolver.function_args:
                self._set_closure(*entry.closure)
            return result, entry
        tried = {self._evaluated_names()}
        for entry in reversed(list(self._cache.cache.values())):
            if entry.closure is None or len(tried) > _MAX_CLOSURES:
                continue
            self._set_closure(*entry.closure)
            self._refresh_function_args(constant_args, specified)
            names = self._evaluated_names()
            if names in tried:
                continue
            tried.add(names)
            other = key()
            if self._cache.has(other):
                entry = self._cache.get(other)
                if entry.closure is not None and not self.resolver.function_args:
                    self._set_closure(*entry.closure)
                return other, entry
        if latest is not None:
            self._set_closure(*latest)
        return result, None

    def _evaluated_names(self) -> tuple[Any, ...]:
        """The expressions whose values are part of the current cache key."""
        return (
            frozenset(self.closure_array_keys),
            frozenset(self.closure_constant_keys),
            tuple(value.key for value in self._folded),
        )

    def _refresh_function_args(self, constants, specified):
        # The same function object can acquire new nonlocals between calls.
        if self.resolver is not None and self.resolver.function_args:
            closure = self.closure_resolver(constants, specified)
            self._set_closure(closure, self.default_args.keys() - specified)

    def current_global_vars(self) -> dict[str, Any]:
        """Returns the names that the function can use now, which may be defined after the program itself."""
        return {**self.global_vars, **_get_locals_and_globals(self.f)}

    def _updated_global_vars(self) -> dict[str, Any]:
        """
        Returns the current values of the names that were defined when the function became a program. Names that are
        defined later, such as that of the program itself, are only looked up if another program calls this one.
        """
        current = _get_locals_and_globals(self.f)
        result = {}
        for name, value in self.global_vars.items():
            latest = current.get(name, value)
            is_itself = isinstance(latest, DaceProgram) and latest.f is self.f
            result[name] = value if is_itself else latest
        return result

    @staticmethod
    def _as_callback(value):
        if inspect.isfunction(value):
            return DaceProgram(value, [], {}, False, dtypes.DeviceType.CPU, ignore_type_hints=True)
        if isinstance(value, DaceProgram):
            value = copy.copy(value)
            value.global_vars = _get_locals_and_globals(value.f)
            value._cache = value._new_cache()
        return value

    def _eval_closure(self, arg: str, extra_constants: dict[str, Any] | None = None) -> Any:
        extra_constants = extra_constants or {}
        if arg == "<function arguments>":
            return tuple(self.resolver.function_args)
        if arg in self.closure_arg_mapping:
            return self.closure_arg_mapping[arg]()
        if self.resolver is not None and self.resolver.namespace is not None:
            return self.resolver.namespace.evaluate(arg, extra_constants)
        return eval(arg, self.global_vars, extra_constants)

    def _create_sdfg_args(self, sdfg: SDFG, args: tuple[Any], kwargs: dict[str, Any]) -> dict[str, Any]:
        annotated_argtypes, _, _, _ = self._get_type_annotations(args, kwargs)

        # Start with default arguments, then add other arguments
        result = {**self.default_args}
        # Reconstruct keyword arguments. Variable-length arguments (``*args``) are already part of ``kwargs``.
        for aname, arg in zip(self.argnames, args):
            parameter = self.signature.parameters.get(aname)
            if parameter is not None and parameter.kind is inspect.Parameter.VAR_POSITIONAL:
                break
            if aname not in self.constant_args:
                result[aname] = arg
        result.update(kwargs)
        for name, container in pycommon.containers_of_keywords(self.argnames).items():
            if name in result and container in sdfg.arg_names:
                result[container] = result.pop(name)

        # Add closure arguments to the call
        result.update(self.__sdfg_closure__())

        # Update closure with respect to callback mapping. A callback whose
        # original is not in the closure is one the frontend synthesized rather
        # than detected in the program's globals; it carries its own callable in
        # ``sdfg.callback_objects``, which the compiled SDFG fills in.
        result.update({k: result[v] for k, v in sdfg.callback_mapping.items() if v in result})

        def _try_create_datadescriptor(key: str, val: Any) -> data.Data:
            """
            Creates a data descriptor from the given argument, or uses the type annotation of the argument if that is
            not possible, for example if the argument is any Python object.
            """
            try:
                return create_datadescriptor(val)
            except (TypeError, ValueError, KeyError):  # NumPy cannot store the elements of the last two kinds
                if key in annotated_argtypes:
                    return annotated_argtypes[key]
                if Config.get_bool("frontend", "use_nextgen"):
                    return data.Scalar(dtypes.pyobject())
                raise

        # Update arguments with symbols in data shapes
        result.update(
            infer_symbols_from_datadescriptor(
                sdfg, {k: _try_create_datadescriptor(k, v) for k, v in result.items() if k not in self.constant_args}
            )
        )
        return result

    def _specialized_key(
        self,
        cachekey: cached_program.ProgramCacheKey,
        sdfg: SDFG,
        sdfg_args: dict[str, Any],
        argtypes: dict[str, Data],
        specified: set[str],
        constant_args: dict[str, Any],
    ) -> cached_program.ProgramCacheKey:
        """The key of the program auto-optimized for the values ``sdfg_args`` gives the free symbols of ``sdfg``."""
        values = {s: sdfg_args[s] for s in map(str, sdfg.free_symbols) if s in sdfg_args}
        if not values:
            return cachekey
        return self._cache.make_key(
            argtypes,
            specified,
            self.closure_array_keys,
            self.closure_constant_keys | values.keys(),
            {**constant_args, **values},
        )

    def __call__(self, *args, **kwargs):
        """
        Convenience function that parses, compiles, and runs a DaCe program.

        If the program cannot be compiled, the Python interpreter runs the original function, with a warning. The
        configuration entry ``frontend.strict_fallback`` raises the error instead. A program that calls itself also
        continues in the interpreter.

        :raises DaceUsageError: If the program uses a construct of DaCe in the wrong way, regardless of the configuration.
        """
        attempt = _Attempt()
        if not self._can_run_in_python(args, kwargs):
            return self._call_compiled(args, kwargs, attempt)
        if any(running is self for running in _RUNNING.programs):
            return self._call_in_python(args, kwargs)
        if is_fallback_strict():
            return self._call_compiled(args, kwargs, attempt)

        failure_key = self._failure_key(args, kwargs) if self._failures else None
        if not self._has_failed(failure_key):
            try:
                return self._call_compiled(args, dict(kwargs), attempt)
            except (pycommon.DaceUsageError, Warning):
                raise  # The user has to correct the program, or turned a warning into an error
            except Exception as reason:
                if not attempt.is_repeatable:
                    raise
                self._warn_about_fallback(reason)
            failure_key = self._failure_key(args, kwargs)
            if failure_key is not None:
                self._failures.setdefault(failure_key, set()).add(self._outer_values())
        # Not in the handler, so that errors in the function do not refer to the reason of the fallback
        return self._call_in_python(args, kwargs)

    def _run(self, compiled: "CompiledSDFG", sdfg_args: dict[str, Any], attempt: _Attempt) -> Any:
        attempt.is_repeatable = False
        _RUNNING.programs.append(self)
        try:
            return compiled(**sdfg_args)
        finally:
            _RUNNING.programs.pop()

    def _call_compiled(self, args: tuple[Any, ...], kwargs: dict[str, Any], attempt: _Attempt) -> Any:
        """
        Parses and compiles the program for the given arguments, unless this happened before, and runs it.

        :param args: The positional arguments of the call.
        :param kwargs: The keyword arguments of the call, which are modified.
        :param attempt: Receives whether the program started to run, even if an exception is raised.
        :return: The result of the program.
        """
        # Update global variables with current closure
        self.global_vars = _get_locals_and_globals(self.f)

        # Move "self" from an argument into the closure
        if self.methodobj is not None:
            self.global_vars[self.objname] = self.methodobj

        argtypes, arg_mapping, constant_args, specified = self._get_type_annotations(args, kwargs)

        # Add constant arguments to globals for caching
        self.global_vars.update(constant_args)
        self._current_constants = dict(constant_args)
        self._refresh_function_args(constant_args, specified)

        cachekey, entry = self._cached_entry(argtypes, specified, constant_args)
        # Auto-optimization specializes the SDFG for the symbol values of the call, so its compiled program is keyed
        # by them as well, under the parsed SDFG it was optimized from
        autoopt = self.recreate_sdfg and (Config.get_bool("optimizer", "autooptimize") or self.autoopt)

        if entry is not None:
            # If the cache does not just contain a parsed SDFG
            if entry.compiled_sdfg is not None:
                kwargs.update(arg_mapping)
                return self._run(entry.compiled_sdfg, self._create_sdfg_args(entry.sdfg, args, kwargs), attempt)
            if autoopt:
                sdfg_args = self._create_sdfg_args(entry.sdfg, args, {**kwargs, **arg_mapping})
                speckey = self._specialized_key(cachekey, entry.sdfg, sdfg_args, argtypes, specified, constant_args)
                compiled = self._cache.get(speckey).compiled_sdfg if self._cache.has(speckey) else None
                if compiled is not None:
                    return self._run(compiled, sdfg_args, attempt)

        # Clear cache to enforce deletion and closure of compiled program
        # self._cache.pop()

        return self._retry_with_callbacks(
            lambda: self._parse_and_run(
                args, dict(kwargs), arg_mapping, argtypes, constant_args, specified, autoopt, attempt
            ),
            lambda: not attempt.is_repeatable,
        )

    def _retry_with_callbacks(self, function: Callable[[], Any], has_started: Callable[[], bool] = lambda: False) -> Any:
        """
        Runs a function that parses the program. If a statement passes the next-generation frontend, but causes an
        error when its SDFG is converted, validated or compiled, the function runs again, and the statement becomes a
        callback to the interpreter.

        :param function: The function.
        :param has_started: Returns True once the program itself runs. Errors are always raised from then on.
        """
        if not Config.get_bool("frontend", "use_nextgen") or self.no_callbacks or self._interpreted is not None:
            return function()
        from dace.frontend.python.nextgen import late_failures  # Imports this module

        self._interpreted = {}
        self._reported_warnings = set()
        try:
            while True:
                try:
                    return function()
                except Exception as error:
                    if isinstance(error, Warning):  # The user turned a warning into an error
                        raise
                    if has_started() or len(self._interpreted) >= late_failures.MAXIMUM_RETRIES:
                        raise
                    location = late_failures.responsible_statement(error, self._statement_locations)
                    if location is None or location in self._interpreted:
                        raise
                    self._interpreted[location] = error
        finally:
            self._interpreted = self._reported_warnings = None

    def _parse_and_run(
        self,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        arg_mapping: dict[str, Any],
        argtypes: ArgTypes,
        constant_args: dict[str, Any],
        specified: set[str],
        autoopt: bool,
        attempt: _Attempt,
    ) -> Any:
        """
        Parses, compiles, and runs the program, and adds it to the cache. See :meth:`__call__`.

        :param attempt: Receives whether the program started to run, after which it must not run again.
        """
        # Parse SDFG
        sdfg = self._parse(args, kwargs)

        # Add named arguments to the call
        kwargs.update(arg_mapping)
        sdfg_args = self._create_sdfg_args(sdfg, args, kwargs)

        if autoopt:
            # The parsed SDFG stays cached unspecialized: a later call with other symbol values, or a program nesting
            # this one, must not find an SDFG with this call's values baked in. Parsing updates the closure keys.
            cachekey = self._cache.make_key(
                argtypes, specified, self.closure_array_keys, self.closure_constant_keys, constant_args
            )
            self._cache.add(cachekey, copy.deepcopy(sdfg), None, self._closure)
            cachekey = self._specialized_key(cachekey, sdfg, sdfg_args, argtypes, specified, constant_args)
            sdfg = self.auto_optimize(sdfg, symbols=sdfg_args)
            sdfg.simplify()

        attempt.is_repeatable = False  # Hooks are user code as well
        with hooks.invoke_sdfg_call_hooks(sdfg) as sdfg:
            attempt.is_repeatable = True
            if self.distributed_compilation and mpi4py:
                binaryobj = distributed_compile(sdfg, mpi4py.MPI.COMM_WORLD, validate=self.validate)
            else:
                # Compile SDFG (note: this is done after symbol inference due to shape
                # altering transformations such as Vectorization)
                binaryobj = sdfg.compile(validate=self.validate)

            # Recreate key and add to cache
            if not autoopt:
                cachekey = self._cache.make_key(
                    argtypes, specified, self.closure_array_keys, self.closure_constant_keys, constant_args
                )
            self._cache.add(cachekey, sdfg, binaryobj, self._closure)

            # Call SDFG
            result = self._run(binaryobj, sdfg_args, attempt)

        return result

    def _parse(self, args, kwargs, simplify=None, save=False, validate=False) -> SDFG:
        """
        Parses the program, see :meth:`_parse_once`. Statements that fail after they were lowered become callbacks.
        """
        return self._retry_with_callbacks(lambda: self._parse_once(args, dict(kwargs), simplify, save, validate))

    def _parse_once(self, args, kwargs, simplify=None, save=False, validate=False) -> SDFG:
        """
        Try to parse a DaceProgram object and return the `dace.SDFG` object
        that corresponds to it.

        :param function: DaceProgram object (obtained from the ``@dace.program``
                        decorator).
        :param args: The given arguments to the function.
        :param kwargs: The given keyword arguments to the function.
        :param simplify: Whether to apply simplification pass or not (None
                       uses configuration-defined value).
        :param save: If True, saves the generated SDFG to
                    ``_dacegraphs/program.sdfgz`` after parsing.
        :param validate: If True, validates the resulting SDFG after creation.
        :return: The generated SDFG object.
        """

        self._reject_async_program()

        # Obtain DaCe program as SDFG
        sdfg, cached = self._generate_pdp(args, kwargs, simplify=simplify)

        if not self.use_explicit_cf:
            for nsdfg in sdfg.all_sdfgs_recursive():
                sdutils.inline_control_flow_regions(nsdfg)
        sdfg.using_explicit_control_flow = self.use_explicit_cf

        sdfg.reset_cfg_list()

        # Apply simplification pass automatically
        if not cached and (
            simplify == True or (simplify is None and Config.get_bool("optimizer", "automatic_simplification"))
        ):
            sdfg.simplify(validate=False)

        # Save the SDFG. Skip this step if running from a cached SDFG, as
        # it might overwrite the cached SDFG.
        if not cached and not Config.get_bool("compiler", "use_cache") and save:
            sdfg.save(os.path.join("_dacegraphs", "program.sdfgz"), compress=True)

        # Validate SDFG
        if validate:
            sdfg.validate()

        return sdfg

    def _evaluate_annotation(self, ann: Any) -> Any:
        """
        Evaluates a string annotation (e.g., from ``from __future__ import annotations``) or a forward reference
        (e.g., ``Optional["dace.float64[N]"]``) in the program's global scope.

        :param ann: The annotation to evaluate.
        :return: The evaluated annotation, the annotation itself if it is neither a string nor a forward reference,
                 or ``inspect.Parameter.empty`` if evaluation failed.
        """
        if isinstance(ann, str):
            expr = ann
        elif isinstance(ann, ForwardRef):
            expr = ann.__forward_arg__
        else:
            return ann
        try:
            return eval(expr, self.global_vars)
        except:
            # Evaluating arbitrary code - anything can happen. Treat as an unannotated argument.
            return inspect.Parameter.empty

    @staticmethod
    def _split_optional_annotation(ann: Any) -> tuple[Any, bool]:
        """
        Splits a union type hint (``Optional[T]``, ``Union[T, None]``, ``T | None``) into its non-None type.

        :param ann: The type hint.
        :return: A 2-tuple of the type hint without ``None`` and whether ``None`` was part of the union.
        :raises SyntaxError: If the union contains more than one type that is not ``None``.
        """
        if not _is_union(ann):
            return ann, False
        hint_args = get_args(ann)
        non_none_args = [arg for arg in hint_args if arg is not type(None)]
        if len(non_none_args) != 1:
            raise SyntaxError(
                f"Unsupported type hint {ann}. Union type hints may only contain a single data type and None, "
                "e.g., Optional[T], Union[T, None], or T | None."
            )
        return non_none_args[0], len(non_none_args) < len(hint_args)

    def _modified_lists(self) -> set[str]:
        """The parameters whose value the program modifies as a list, which the caller has to see."""
        if not Config.get_bool("frontend", "use_nextgen"):
            return set()
        if self._modified_parameters is None:
            from dace.frontend.python.nextgen.semantics.list_ownership import OwnershipAnalysis  # Avoid import loop

            self._modified_parameters = OwnershipAnalysis().modified_parameters(self.f)
        return self._modified_parameters

    def _describe_argument(self, name: str, value: Any, is_given: bool = True) -> Data:
        """
        Creates a data descriptor for an argument. If its type is unknown to DaCe, the argument becomes a Python object
        that only callbacks can use, with a warning.

        :param name: The name of the parameter.
        :param value: The argument, or the type hint of the parameter.
        :param is_given: False if the value is the default of the parameter, which is part of the program.
        :return: The data descriptor.
        """
        try:
            if Config.get_bool("frontend", "use_nextgen") and isinstance(value, (list, tuple)):
                if not _is_array_of_numbers(value) or name in self._modified_lists():
                    raise TypeError("Tuples and lists of objects, or that the program modifies, cannot be arrays")
            descriptor = create_datadescriptor(value)
            if (value if isinstance(value, type) else type(value)) in _PYTHON_NUMBERS:
                descriptor.is_python_number = True
            is_declared = isinstance(value, (Data, dtypes.typeclass))
            if is_declared or descriptor is None or not isinstance(descriptor.dtype, dtypes.pyobject):
                return descriptor
        except (TypeError, ValueError, OverflowError, KeyError):
            if not Config.get_bool("frontend", "use_nextgen"):
                raise
        if is_given and name not in self._object_arguments:
            self._object_arguments.add(name)
            type_name = value.__name__ if isinstance(value, type) else type(value).__name__
            warnings.warn(
                f'Performance warning: Argument "{name}" of "{self.name}" is a Python object of type "{type_name}", '
                "which DaCe cannot compile. Every statement that uses it will run in the Python interpreter.\n"
                "To compile these statements, use the type hint ``dace.compiletime`` if the object does not change, or "
                "a type that DaCe supports. To hide this warning, use the type hint ``dace.pyobject()``."
            )
        return data.Scalar(dtypes.pyobject())

    def _get_type_annotations(
        self, given_args: tuple[Any], given_kwargs: dict[str, Any]
    ) -> tuple[ArgTypes, dict[str, Any], dict[str, Any], set[str]]:
        """
        Obtains types from decorator and/or from type annotations in a function.

        :param given_args: The call-site arguments to the dace.program.
        :param given_kwargs: The call-site keyword arguments to the program.
        :return: A 4-tuple containing (argument type mapping, extra argument
                 mapping, extra global variable mapping, all given argument names)
        """
        types: ArgTypes = {}
        arg_mapping: dict[str, Any] = {}
        gvar_mapping: dict[str, Any] = {}
        specified_args: set[str] = set()
        given = [*zip(self.argnames, given_args), *sorted(given_kwargs.items())]
        self._list_arguments = tuple(name for name, value in given if isinstance(value, (list, tuple)))

        # Filter symbols out of given keyword arguments
        given_kwargs = {k: v for k, v in given_kwargs.items() if k not in self.symbols}

        specified_args |= given_kwargs.keys()

        # Make argument mapping to either type annotation, given argument,
        # default argument, or ignore (symbols and constants).
        nargs = len(given_args)
        arg_ind = 0
        for i, (aname, sig_arg) in enumerate(self.signature.parameters.items()):
            if self.objname is not None and aname == self.objname:
                # Skip "self" argument
                continue

            ann = self._evaluate_annotation(sig_arg.annotation)
            if self.ignore_type_hints:
                ann = inspect._empty

            # Variable-length arguments: obtain from the remainder of given_*
            if sig_arg.kind is sig_arg.VAR_POSITIONAL:
                vargs = given_args[arg_ind:]

                # If an annotation is given but the argument list is empty, fail
                if not _is_empty(ann) and len(vargs) == 0:
                    raise SyntaxError(
                        "Cannot compile DaCe program with type-annotated "
                        "variable-length (starred) arguments and no given "
                        "parameters. Please compile the program with arguments, "
                        "call it without annotations, or remove the starred "
                        f'arguments (invalid argument name: "{aname}").'
                    )

                types.update({f"__arg{j}": self._describe_argument(aname, varg) for j, varg in enumerate(vargs)})
                arg_mapping.update({f"__arg{j}": varg for j, varg in enumerate(vargs)})
                gvar_mapping[aname] = tuple(ast.Name(id=f"__arg{j}") for j in range(len(vargs)))
                specified_args.update(set(gvar_mapping[aname]))
                # Shift arg_ind to the end
                arg_ind = len(given_args)
            elif sig_arg.kind is sig_arg.VAR_KEYWORD:
                vargs = {k: self._describe_argument(k, v) for k, v in given_kwargs.items() if k not in types}
                # If an annotation is given but the argument list is empty, fail
                if not _is_empty(ann) and len(vargs) == 0:
                    raise SyntaxError(
                        "Cannot compile DaCe program with type-annotated "
                        "variable-length (starred) keyword arguments and no given "
                        "parameters. Please compile the program with arguments, "
                        "call it without annotations, or remove the starred "
                        f'arguments (invalid argument name: "{aname}").'
                    )
                types.update({f"__kwarg_{k}": v for k, v in vargs.items()})
                arg_mapping.update({f"__kwarg_{k}": given_kwargs[k] for k in vargs.keys()})
                gvar_mapping[aname] = {k: ast.Name(id=f"__kwarg_{k}") for k in vargs.keys()}
                specified_args.update({f"__kwarg_{k}" for k in vargs.keys()})
            # END OF VARIABLE-LENGTH ARGUMENTS
            else:
                # Regular arguments (annotations take precedence)
                curarg = None
                is_constant = False
                is_optional = None
                value = given_kwargs.get(aname, inspect.Parameter.empty)
                if sig_arg.kind is not sig_arg.KEYWORD_ONLY and arg_ind < nargs:
                    value = given_args[arg_ind]
                if not _is_empty(ann) and Config.get_bool("frontend", "use_nextgen"):
                    curarg = _type_from_hint(ann, value)
                    if isinstance(curarg, data.Array) and aname in self._modified_lists():
                        curarg = value  # Becomes a Python object
                if curarg is None and not _is_empty(ann):
                    # If constant, use given argument
                    if ann is dtypes.compiletime:
                        curarg = None
                        is_constant = True
                    else:
                        curarg = ann

                    try:
                        # If annotation specifies a union, use the not-None type and make the data descriptor optional
                        ann, is_optional = self._split_optional_annotation(ann)
                        ann = self._evaluate_annotation(ann)
                        if not is_constant:  # Reset curarg
                            curarg = None if _is_empty(ann) else ann

                        # If annotation specifies to skip its data descriptor and favor JIT types
                        if create_datadescriptor(ann) is None:
                            curarg = None
                    except (TypeError, ValueError):
                        # Skip for now
                        pass

                # If no annotation is provided, use given arguments
                if sig_arg.kind is sig_arg.POSITIONAL_ONLY:
                    if arg_ind >= nargs:
                        if curarg is None and not _is_empty(sig_arg.default):
                            curarg = sig_arg.default
                        elif curarg is None:
                            if _is_empty(ann):
                                raise SyntaxError(
                                    "Not enough arguments given to program (missing "
                                    f'argument: "{aname}"). Since no type hint is decorated on the '
                                    "function parameter, an example parameter (e.g., array of the same "
                                    "shape and type) must be given."
                                )
                            else:
                                raise SyntaxError(
                                    f'Not enough arguments given to program (missing argument: "{aname}").'
                                )
                    else:
                        if curarg is None:
                            curarg = given_args[arg_ind]
                        arg_ind += 1
                        specified_args.add(aname)
                elif sig_arg.kind is sig_arg.POSITIONAL_OR_KEYWORD:
                    if arg_ind >= nargs:
                        if aname not in given_kwargs:
                            if curarg is None and not _is_empty(sig_arg.default):
                                curarg = sig_arg.default
                            elif curarg is None:
                                if _is_empty(ann):
                                    raise SyntaxError(
                                        "Not enough arguments given to program (missing "
                                        f'argument: "{aname}"). Since no type hint is decorated on the '
                                        "function parameter, an example parameter (e.g., array of the same "
                                        "shape and type) must be given."
                                    )
                                else:
                                    raise SyntaxError(
                                        f'Not enough arguments given to program (missing argument: "{aname}").'
                                    )
                        elif curarg is None:
                            curarg = given_kwargs[aname]
                    else:
                        if curarg is None:
                            curarg = given_args[arg_ind]
                        arg_ind += 1
                        specified_args.add(aname)
                elif sig_arg.kind is sig_arg.KEYWORD_ONLY:
                    if aname not in given_kwargs:
                        if curarg is None and not _is_empty(sig_arg.default):
                            curarg = sig_arg.default
                        elif curarg is None:
                            if _is_empty(ann):
                                raise SyntaxError(
                                    "Not enough arguments given to program (missing "
                                    f'argument: "{aname}"). Since no type hint is decorated on the '
                                    "function parameter, an example parameter (e.g., array of the same "
                                    "shape and type) must be given."
                                )
                            else:
                                raise SyntaxError(
                                    f'Not enough arguments given to program (missing argument: "{aname}").'
                                )
                    elif curarg is None:
                        curarg = given_kwargs[aname]

                if _is_compiletime_callable(curarg):
                    is_constant = True

                if is_constant:
                    gvar_mapping[aname] = curarg
                    continue  # Skip argument

                # Set type
                types[aname] = self._describe_argument(aname, curarg, curarg is not sig_arg.default)
                if is_optional is True and isinstance(types[aname], data.Array):
                    types[aname].optional = True

        # Set __return* arrays from return type annotations
        rettype = self._evaluate_annotation(self.signature.return_annotation)
        if not self.ignore_type_hints and not _is_empty(rettype):
            is_nextgen = Config.get_bool("frontend", "use_nextgen")
            elements = return_hints.tuple_elements(rettype) if is_nextgen else rettype
            if is_nextgen and (rettype is None or rettype is type(None)):
                pass
            elif isinstance(elements, tuple):
                for i, subrettype in enumerate(elements):
                    types[f"__return_{i}"] = create_datadescriptor(subrettype)
            else:
                types["__return"] = create_datadescriptor(rettype)

        # Too many arguments given
        if nargs > len(specified_args):
            raise TypeError(f"{self.name}() takes {len(specified_args)} arguments but {nargs} were given")

        return types, arg_mapping, gvar_mapping, specified_args

    def _load_sdfg(self, path: str, *args, **kwargs):
        """
        (Internal API)
        Loads an external SDFG that will be used when the function is called.

        :param path: Path to SDFG file.
        :param args: Optional compile-time arguments.
        :param kwargs: Optional compile-time keyword arguments.
        :return: A 2-tuple of (SDFG, program cache key)
        """
        # Read SDFG
        if path is not None:
            try:
                sdfg = SDFG.from_file(path)
            except FileNotFoundError:
                return None, None
        else:
            sdfg = None

        # Move "self" from an argument into the closure
        if self.methodobj is not None:
            self.global_vars[self.objname] = self.methodobj

        # Perform preprocessing to obtain closure
        argtypes, _, constant_args, given_args = self._get_type_annotations(args, kwargs)

        self._current_constants = dict(constant_args)

        # Remove None arguments and make into globals that can be folded
        removed_args = set()
        for k, v in argtypes.items():
            if v.dtype.type is None:
                removed_args.add(k)
        argtypes = {k: v for k, v in argtypes.items() if v.dtype.type is not None}

        closure = self.closure_resolver(constant_args, given_args)

        unspecified_default_args = {k for k in self.default_args if k not in given_args}
        removed_args.update(unspecified_default_args)

        self._set_closure(closure, removed_args)

        if sdfg is not None:
            # Set regenerate and recompile flags
            sdfg.regenerate_code = self.regenerate_code
            sdfg._recompile = self.recompile

        return sdfg, self._cache.make_key(
            argtypes, given_args, self.closure_array_keys, self.closure_constant_keys, constant_args
        )

    def load_sdfg(self, path: str, *args, **kwargs):
        """
        Loads an external SDFG that will be used when the function is called.

        :param path: Path to SDFG file.
        :param args: Optional compile-time arguments.
        :param kwargs: Optional compile-time keyword arguments.
        """
        sdfg, cachekey = self._load_sdfg(path, *args, **kwargs)

        # Update SDFG cache with the SDFG (without a compiled version)
        self._cache.add(cachekey, sdfg, None, self._closure)

        return sdfg, cachekey

    def load_precompiled_sdfg(
        self, path: str, *args, **kwargs
    ) -> tuple["CompiledSDFG", cached_program.ProgramCacheKey]:
        """
        Loads an external compiled SDFG object that will be invoked when the
        function is called.

        :param path: Path to SDFG build folder (e.g., ".dacecache/program").
                     Path has to include ``program.sdfgz`` and the binary shared
                     object under the ``build`` folder.
        :param args: Optional compile-time arguments.
        :param kwargs: Optional compile-time keyword arguments.
        """
        from dace.codegen import compiler as sdfg_compiler  # Avoid import loop

        csdfg = sdfg_compiler.load_precompiled_sdfg(path)
        _, cachekey = self._load_sdfg(None, *args, **kwargs)

        # Update SDFG cache with the SDFG and compiled version
        self._cache.add(cachekey, csdfg.sdfg, csdfg, self._closure)

        return csdfg, cachekey

    def get_program_hash(self, *args, **kwargs) -> cached_program.ProgramCacheKey:
        """
        Returns the program's hash (cache key) given the arguments and the program's closure.

        :param args: Arguments that the SDFG will be called with.
        :param kwargs: Keyword arguments that the SDFG will be called with.
        :return: A hashable program cache key object.
        """
        _, key = self._load_sdfg(None, *args, **kwargs)
        return key

    def _preprocess_program(
        self,
        args: tuple[Any],
        kwargs: dict[str, Any],
        next_frontend: bool,
    ) -> tuple[preprocessing.PreprocessedAST, "pycommon.SDFGClosure", ArgTypes, set[str], dict[str, Any], set[str]]:
        """
        Runs the shared Python preprocessing stage on this program.

        Both frontends consume the same preprocessed AST and closure, so this
        step runs exactly once per parse, before a backend is chosen.

        :param args: The given arguments to the program.
        :param kwargs: The given keyword arguments to the program.
        :param next_frontend: Whether to preprocess the program for the next-generation frontend.
        :return: A 6-tuple of (preprocessed AST, closure, argument types, names
                 of the arguments removed from the signature, extra global
                 variables, names of the specified arguments).
        """
        # If exist, obtain type annotations (for compilation)
        argtypes, _, gvars, specified = self._get_type_annotations(args, kwargs)
        constants = dict(gvars)
        self._current_constants = dict(gvars)

        # Move "self" from an argument into the closure
        if self.methodobj is not None:
            self.global_vars[self.objname] = self.methodobj

        for k, v in argtypes.items():
            if isinstance(v, data.View):  # Arguments to (nested) SDFG cannot be Views
                argtypes[k] = v.as_array()
                argtypes[k].transient = False
            else:
                v_cpy = copy.deepcopy(v)
                if v_cpy.transient:  # Arguments to (nested) SDFGs cannot be transient
                    v_cpy.transient = False
                argtypes[k] = v_cpy

        #############################################

        # Parse allowed global variables
        # (for inferring types and values in the DaCe program)
        global_vars = self._updated_global_vars()
        if self.methodobj is not None:
            global_vars[self.objname] = self.methodobj

        # Remove None arguments and make into globals that can be folded
        removed_args = set()
        for k, v in argtypes.items():
            if v.dtype.type is None:
                global_vars[k] = None
                removed_args.add(k)

        # Set module aliases to point to their actual names
        modules = {k: v.__name__ for k, v in global_vars.items() if dtypes.ismodule(v)}
        modules["builtins"] = ""

        # Add symbols as globals with their actual names (sym_0 etc.)
        global_vars.update({v.name: v for _, v in global_vars.items() if isinstance(v, symbolic.symbol)})

        # Add default arguments to global vars
        unspecified_default_args = {k: v for k, v in self.default_args.items() if k not in specified}
        removed_args.update(unspecified_default_args)
        gvars.update(unspecified_default_args)

        # Add constant arguments to global_vars
        global_vars.update(gvars)

        argtypes = {k: v for k, v in argtypes.items() if k not in removed_args}
        for argtype in argtypes.values():
            global_vars.update({v.name: v for v in argtype.free_symbols})

        # Preprocess the Python AST (shared by both frontends)
        parsed_ast, closure = preprocessing.preprocess_dace_program(
            self.f,
            argtypes,
            global_vars,
            modules,
            resolve_functions=self.resolve_functions,
            default_args=unspecified_default_args.keys(),
            rebound_values=self.rebound_values,
            constant_names=(*gvars, *removed_args, *([] if self.methodobj is None else [self.objname])),
            current_constants=self._constants_of_call,
            **(preprocessing.next_frontend_options() if next_frontend else {}),
        )

        session = parse_session.current_session()
        if session is not None:
            session.share_callbacks(self, constants, specified, closure)

        # The closures of nested programs are shared by all their callers, which can modify the descriptors
        for name, (qualname, descriptor, evaluate, nested) in closure.closure_arrays.items():
            if nested and next_frontend:
                closure.closure_arrays[name] = (qualname, copy.deepcopy(descriptor), evaluate, nested)

        self._set_closure(closure, removed_args)

        return parsed_ast, closure, argtypes, removed_args, gvars, specified

    def _schedule_tree_from_closure(
        self,
        parsed_ast: preprocessing.PreprocessedAST,
        closure: "pycommon.SDFGClosure",
        argtypes: ArgTypes,
        removed_args: set[str],
        debug: bool = False,
    ) -> "tn.ScheduleTreeRoot":
        """
        Lowers an already-preprocessed program to a verified schedule tree.

        :param parsed_ast: The preprocessed program AST.
        :param closure: The resolved program closure.
        :param argtypes: Mapping from argument names to data descriptors.
        :param removed_args: Names of arguments that were folded into globals.
        :param debug: If True, runs extra verification between frontend passes.
        :return: A verified schedule-tree root.
        """
        # Deferred import: the nextgen package pulls in the lowering rule
        # modules, which import this module back.
        from dace.frontend.python import nextgen

        constants: dict[str, tuple[Data, Any]] = {}
        for name, value in closure.closure_constants.items():
            if name in removed_args:
                continue
            descriptor = pycommon.closure_constant_descriptor(value)
            if descriptor is not None:
                constants[name] = (descriptor, value)

        identities = pycommon.closure_array_identities(closure)
        closure_arrays = {
            name: (qualname, desc, identities.get(name))
            for name, (qualname, desc, _, _) in closure.closure_arrays.items()
            if name not in removed_args
        }

        callback_mapping = {name: original for name, (original, _, _) in closure.callbacks.items()}
        callbacks = {name: function for name, (_, function, _) in closure.callbacks.items()}

        return nextgen.build_schedule_tree(
            self.name,
            parsed_ast,
            argtypes,
            constants=constants,
            callback_mapping=callback_mapping,
            callbacks=callbacks,
            arg_names=[name for name in self.argnames if name in argtypes],
            closure_arrays=closure_arrays,
            closure=closure,
            debug=debug,
            no_callbacks=self.no_callbacks,
            interpreted=self._interpreted,
            reported=self._reported_warnings,
            return_hint=self.return_hint(),
            number_lists=self._list_arguments,
        )

    def _generate_pdp(
        self, args: tuple[Any], kwargs: dict[str, Any], simplify: bool | None = None
    ) -> tuple[SDFG, bool]:
        """
        Generates the SDFG of a DaCe program, or copies it if the program that is being parsed already called this
        program with the same argument types and closure. See :meth:`_generate_new_pdp`.
        """
        if not Config.get_bool("frontend", "use_nextgen"):
            return self._generate_new_pdp(args, kwargs, simplify)[:2]
        session = parse_session.current_session()
        if session is None:
            with parse_session.parse_session():
                return self._generate_new_pdp(args, kwargs, simplify)[:2]

        kwargs = self._without_closure(kwargs)
        sdfgs = session.programs.setdefault(self, {})
        if sdfgs:  # The closure is only known after parsing the program once
            existing = sdfgs.get(self._parsed_key(args, kwargs))
            if existing is not None:
                with parse_session.record_parsed_program(self, args, kwargs) as recorded:
                    recorded.append(existing)
                return existing.load(), False
        if session.received:
            received = session.received.pop((id(self), parse_session.arguments_key(args, kwargs)), None)
            if received is not None:
                self._preprocess_program(args, kwargs, next_frontend=True)  # Sets the closure of this program
                sdfgs[self._parsed_key(args, kwargs)] = received
                return received.load(), False
        with parse_session.record_parsed_program(self, args, kwargs) as recorded:
            sdfg, cached, stored = self._generate_new_pdp(args, kwargs, simplify, is_nested=True)
            if not cached:
                stored = stored or StoredSDFG(sdfg)  # The caller can modify the result
                sdfgs[self._parsed_key(args, kwargs)] = stored
                recorded.append(stored)
        return sdfg, cached

    def _without_closure(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        """
        Removes keyword arguments that only repeat the closure of this program. Objects that wrap a program can add
        ``program.__sdfg_closure__()`` to its arguments, which is empty until the program is parsed for the first time.
        """
        if kwargs.keys() <= set(self.argnames):
            return kwargs
        closure = self.__sdfg_closure__()
        return {
            name: value
            for name, value in kwargs.items()
            if name in self.argnames or name not in closure or closure[name] is not value
        }

    def _parsed_key(self, args: tuple[Any], kwargs: dict[str, Any]) -> cached_program.ProgramCacheKey:
        """The key of a parsed program, which contains the current types and values of its closure."""
        argtypes, _, constants, specified = self._get_type_annotations(args, kwargs)
        return self._cache.make_key(argtypes, specified, self.closure_array_keys, self.closure_constant_keys, constants)

    def _generate_new_pdp(
        self, args: tuple[Any], kwargs: dict[str, Any], simplify: bool | None, is_nested: bool = False
    ) -> tuple[SDFG, bool, StoredSDFG | None]:
        """Generates the parsed AST representation of a DaCe program.

        :param args: The given arguments to the program.
        :param kwargs: The given keyword arguments to the program.
        :param simplify: Whether to apply simplification pass when parsing
                       nested dace programs.
        :param is_nested: Whether another program calls this one. Equal
                          nested programs are only parsed once.
        :return: A 3-tuple of (parsed SDFG object, was the SDFG retrieved
                 from cache, a stored copy of the SDFG if equal programs
                 share it).
        """
        parsed_ast, closure, argtypes, removed_args, gvars, specified = self._preprocess_program(
            args, kwargs, next_frontend=Config.get_bool("frontend", "use_nextgen")
        )

        # If recreate flag is False, check and load from cache
        if not self.recreate_sdfg:
            build_folder = SDFG(self.name).build_folder
            sdfg, _ = self.load_sdfg(os.path.join(build_folder, "program.sdfgz"), *args, **kwargs)

            if sdfg is None:
                # attempt to load uncompressed sdfg (backwards compatibility)
                sdfg, _ = self.load_sdfg(os.path.join(build_folder, "program.sdfg"), *args, **kwargs)

            if sdfg is not None:
                return sdfg, True, None

        # If parsed SDFG is already cached, use it
        cachekey = self._cache.make_key(argtypes, specified, self.closure_array_keys, self.closure_constant_keys, gvars)
        if self._cache.has(cachekey) and not self._interpreted:
            # We might be in a parsing context (parsing a nested SDFG), do not reuse existing reference
            return copy.deepcopy(self._cache.get(cachekey).sdfg), True, None

        # Other objects of the same class can have the same attributes
        session = parse_session.current_session() if is_nested else None
        key = None
        if session is not None:
            key = parse_session.preprocessed_program_key(self.name, parsed_ast, closure, argtypes, removed_args)
        if key is None:
            return self._parse_preprocessed(parsed_ast, closure, argtypes, removed_args, simplify), False, None
        with session.lock_of_equal_programs(key):
            stored = session.equal_programs.get(key)
            if stored is not None:
                return stored.load(), False, stored
            sdfg = self._parse_preprocessed(parsed_ast, closure, argtypes, removed_args, simplify)
            # Expressions that run in Python can use any object of the program
            if not sdfg.callback_mapping:
                stored = session.equal_programs[key] = StoredSDFG(sdfg)
            return sdfg, False, stored

    def _parse_preprocessed(
        self,
        parsed_ast: preprocessing.PreprocessedAST,
        closure: pycommon.SDFGClosure,
        argtypes: ArgTypes,
        removed_args: set[str],
        simplify: bool | None,
    ) -> SDFG:
        """
        Creates the SDFG of the preprocessed program.

        :param parsed_ast: The preprocessed program, which parsing modifies.
        :param closure: The closure of the program.
        :param argtypes: The data descriptors of the arguments.
        :param removed_args: The arguments that are constants.
        :param simplify: Whether the classic frontend simplifies nested programs.
        """
        # Parsing modifies the program, so its source code is only available before
        verbose = Config.get_bool("frontend", "verbose_errors")
        source = astutils.unparse(parsed_ast.preprocessed_ast) if verbose else None
        try:
            if Config.get_bool("frontend", "use_nextgen"):
                # The next-generation frontend lowers to a schedule tree, which is
                # then converted back to an SDFG. Simplification and validation are
                # left to the caller (``_parse``), which applies them either way.
                stree = self._schedule_tree_from_closure(parsed_ast, closure, argtypes, removed_args)
                if self._interpreted is not None:
                    from dace.frontend.python.nextgen import late_failures  # Imports this module

                    self._statement_locations = late_failures.statement_locations(stree)
                sdfg = stree.as_sdfg(validate=False, simplify=False)
                # The tree contains all global symbols that the function could use, and the parameters of its maps
                used = RemoveUnusedSymbols().used_symbols(sdfg)
                used.update(*(edge.data.assignments for edge in sdfg.all_interstate_edges()))
                for symbol in sdfg.symbols.keys() - used:
                    sdfg.remove_symbol(symbol)
            else:
                sdfg = newast.parse_dace_program(
                    self.name,
                    parsed_ast,
                    argtypes,
                    self.dec_kwargs,
                    closure,
                    simplify=simplify,
                    no_callbacks=self.no_callbacks,
                )
        except Exception:
            if verbose:
                print("VERBOSE: Failed to parse the following program:")
                print(source)
            raise

        # Set SDFG argument names, filtering out constants
        is_renamed = Config.get_bool("frontend", "use_nextgen")
        containers = pycommon.containers_of_keywords(self.argnames) if is_renamed else {}
        sdfg.arg_names = [containers.get(a, a) for a in self.argnames if a in argtypes]

        # TODO: Add to parsed SDFG cache

        # Set regenerate and recompile flags
        sdfg.regenerate_code = self.regenerate_code
        sdfg._recompile = self.recompile

        return sdfg
