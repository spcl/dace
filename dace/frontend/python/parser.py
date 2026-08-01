# Copyright 2019-2021 ETH Zurich and the DaCe authors. All rights reserved.
"""DaCe Python parsing functionality and entry point to Python frontend."""

import ast
import copy
import inspect
import os
import re
import sys
import types as pytypes
import warnings
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Union, get_args, get_origin

import sympy
from dace.config import Config
from dace.data import Data, create_datadescriptor

from dace import data, dtypes, hooks, symbolic
from dace.frontend.python import cached_program, newast, preprocessing, schedule_tree_frontend
from dace.frontend.python import common as pycommon
from dace.sdfg import SDFG
from dace.sdfg import utils as sdutils

if TYPE_CHECKING:
    from dace.sdfg.analysis.schedule_tree import treenodes as tn

try:
    import mpi4py

    from dace.sdfg.utils import distributed_compile
except ImportError:
    mpi4py = None

ArgTypes = dict[str, Data]


def _get_argnames(f) -> list[str]:
    """Returns a Python function's argument names."""
    try:
        return list(inspect.signature(f).parameters.keys())
    except AttributeError:
        return inspect.getargspec(f).args


def _is_empty(val: Any) -> bool:
    """Helper function to deal with inspect._empty."""
    return val is inspect._empty


def _get_cell_contents_or_none(cell):
    try:
        return cell.cell_contents
    except ValueError:  # Empty cell
        return None


def _collect_annotation_class_globals(annotation: Any) -> dict[str, type]:
    result: dict[str, type] = {}

    origin = get_origin(annotation)
    if origin is not None:
        for arg in get_args(annotation):
            result.update(_collect_annotation_class_globals(arg))
        return result

    if not isinstance(annotation, type):
        return result

    try:
        data.Structure.from_class(annotation)
    except (TypeError, ValueError):
        return result

    result[annotation.__name__] = annotation
    return result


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

    # Python 3.10-3.13 do not expose annotation-only local names through
    # ``__annotate__``. Recover direct class annotations from resolved
    # annotations so schedule-tree lowering can still identify PythonClass
    # promotion candidates.
    for annotation in getattr(f, "__annotations__", {}).values():
        for name, value in _collect_annotation_class_globals(annotation).items():
            result.setdefault(name, value)

    return result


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
        raise ValueError("Cannot infer values for symbols in inference.")

    result = results[0]
    if not result:
        raise ValueError("Cannot infer values for symbols in inference.")

    # Remove __SOLVE_ prefix
    return {str(k)[8:]: v for k, v in result.items()}


class DaceProgram(pycommon.SDFGConvertible, pycommon.ScheduleTreeConvertible):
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
        self.validate: bool = True  #: Whether to validate on code generation
        self.recreate_sdfg = recreate_sdfg
        self.regenerate_code = regenerate_code
        self.recompile = recompile
        self.use_explicit_cf = use_explicit_cf
        self.distributed_compilation = distributed_compilation
        self.ignore_type_hints = ignore_type_hints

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

        # Cache SDFGs with last used arguments
        self._cache = cached_program.DaceProgramCache(self._eval_closure)
        self._schedule_tree_cache: dict[cached_program.ProgramCacheKey, tn.ScheduleTreeRoot] = (
            cached_program.LimitedSizeDict(size_limit=self._cache.size)
        )
        # These sets fill up after the first parsing of the program and stay
        # the same unless the argument types change
        self.closure_array_keys: set[str] = set()
        self.closure_constant_keys: set[str] = set()

    # A modified version of deepcopy that reuses the closure as-is
    def __deepcopy__(self, memo):
        import copy

        cls = self.__class__
        result = cls.__new__(cls)
        memo[id(self)] = result
        for k, v in self.__dict__.items():
            if k == "f" or k == "_methodobj":
                setattr(result, k, v)
            elif k == "global_vars":
                setattr(result, k, copy.copy(v))
            else:
                setattr(result, k, copy.deepcopy(v, memo))
        return result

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
            self._refresh_function_args(constant_args, specified)

            # Check cache for already-parsed SDFG
            cachekey = self._cache.make_key(
                argtypes, specified, self.closure_array_keys, self.closure_constant_keys, constant_args
            )

            if self._cache.has(cachekey):
                entry = self._cache.get(cachekey)
                self._run_parallel_schedule_tree_lowering_checks(args, kwargs, entry.sdfg)
                return entry.sdfg

        sdfg = self._parse(args, kwargs, simplify=simplify, save=save, validate=validate)

        if use_cache:
            # Parsing discovers the program's closure on the first call.
            cachekey = self._cache.make_key(
                argtypes, specified, self.closure_array_keys, self.closure_constant_keys, constant_args
            )
            self._cache.add(cachekey, sdfg, None)

        return sdfg

    def to_schedule_tree(self, *args, use_cache: bool = False, **kwargs) -> "tn.ScheduleTreeRoot":
        """
        Creates a schedule tree directly from the DaCe Python frontend.

        :param args: JIT argument examples.
        :param kwargs: JIT keyword argument examples.
        :param use_cache: If True, reuses a cached schedule tree when possible.
        :return: A schedule-tree root object.
        """
        self._reject_async_program()
        self.global_vars = _get_locals_and_globals(self.f)

        if self.methodobj is not None:
            self.global_vars[self.objname] = self.methodobj

        argtypes, _, constant_args, specified = self._get_type_annotations(args, kwargs)
        self.global_vars.update(constant_args)

        cachekey = None
        if use_cache:
            cachekey = self._cache.make_key(
                argtypes, specified, self.closure_array_keys, self.closure_constant_keys, constant_args
            )
            if cachekey in self._schedule_tree_cache:
                return copy.deepcopy(self._schedule_tree_cache[cachekey])

        stree = self._generate_schedule_tree(args, kwargs)

        if use_cache:
            self._schedule_tree_cache[cachekey] = copy.deepcopy(stree)

        return stree

    def __schedule_tree__(
        self,
        *args,
        lambda_bindings: dict[str, ast.Lambda] | None = None,
        callable_bindings: dict[str, Any] | None = None,
        **kwargs,
    ) -> "tn.ScheduleTreeRoot":
        return self._generate_schedule_tree(
            tuple(args), dict(kwargs), lambda_bindings=lambda_bindings, callable_bindings=callable_bindings
        )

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

    def __schedule_tree_signature__(self) -> tuple[Sequence[str], Sequence[str]]:
        return self.__sdfg_signature__()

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
        _, closure = self._preprocess(constant_args, given_args, parent_closure)
        return closure

    def _preprocess(self, constant_args, given_args, parent_closure=None):
        # Parse allowed global variables
        # (for inferring types and values in the DaCe program)
        global_vars = copy.copy(self.global_vars)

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
        )

    def _set_closure(self, closure, removed_args):
        self.closure_arg_mapping = {k: get for k, (_, _, get, _) in closure.closure_arrays.items()}
        self.closure_array_keys = self.closure_arg_mapping.keys() - removed_args
        self.closure_constant_keys = closure.closure_constants.keys() - removed_args
        if closure.function_args:
            self.closure_constant_keys.add("<function arguments>")
        self.resolver = closure

    def _refresh_function_args(self, constants, specified):
        # The same function object can acquire new nonlocals between calls.
        if self.resolver is not None and self.resolver.function_args:
            closure = self.closure_resolver(constants, specified)
            self._set_closure(closure, self.default_args.keys() - specified)

    @staticmethod
    def _as_callback(value):
        if inspect.isfunction(value):
            return DaceProgram(value, [], {}, False, dtypes.DeviceType.CPU, ignore_type_hints=True)
        if isinstance(value, DaceProgram):
            value = copy.copy(value)
            value.global_vars = _get_locals_and_globals(value.f)
            value._cache = cached_program.DaceProgramCache(value._eval_closure)
        return value

    def _eval_closure(self, arg: str, extra_constants: dict[str, Any] | None = None) -> Any:
        extra_constants = extra_constants or {}
        if arg == "<function arguments>":
            return tuple(self.resolver.function_args)
        if arg in self.closure_arg_mapping:
            return self.closure_arg_mapping[arg]()
        return eval(arg, self.global_vars, extra_constants)

    def _create_sdfg_args(self, sdfg: SDFG, args: tuple[Any], kwargs: dict[str, Any]) -> dict[str, Any]:
        annotated_argtypes, _, _, _ = self._get_type_annotations(args, kwargs)

        # Start with default arguments, then add other arguments
        result = {**self.default_args}
        # Reconstruct keyword arguments
        result.update({aname: arg for aname, arg in zip(self.argnames, args) if aname not in self.constant_args})
        result.update(kwargs)

        # Add closure arguments to the call
        result.update(self.__sdfg_closure__())

        # Update closure with respect to callback mapping. A callback whose
        # original is not in the closure is one the frontend synthesized rather
        # than detected in the program's globals; it carries its own callable in
        # ``sdfg.callback_objects``, which the compiled SDFG fills in.
        result.update({k: result[v] for k, v in sdfg.callback_mapping.items() if v in result})

        def _try_create_datadescriptor(key: str, val: Any) -> data.Data:
            """
            Tries to create a data descriptor from the given argument. If this fails but the argument has a type
            annotation, uses the annotation to create the data descriptor instead. This allows users to pass in
            ``PythonClass`` arguments.
            """
            try:
                return create_datadescriptor(val)
            except TypeError:
                if key in annotated_argtypes:
                    return annotated_argtypes[key]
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
        """Convenience function that parses, compiles, and runs a DaCe
        program."""
        # Update global variables with current closure
        self.global_vars = _get_locals_and_globals(self.f)

        # Move "self" from an argument into the closure
        if self.methodobj is not None:
            self.global_vars[self.objname] = self.methodobj

        argtypes, arg_mapping, constant_args, specified = self._get_type_annotations(args, kwargs)

        # Add constant arguments to globals for caching
        self.global_vars.update(constant_args)
        self._refresh_function_args(constant_args, specified)

        # Cache key
        cachekey = self._cache.make_key(
            argtypes, specified, self.closure_array_keys, self.closure_constant_keys, constant_args
        )
        # Auto-optimization specializes the SDFG for the symbol values of the call, so its compiled program is keyed
        # by them as well, under the parsed SDFG it was optimized from
        autoopt = self.recreate_sdfg and (Config.get_bool("optimizer", "autooptimize") or self.autoopt)

        if self._cache.has(cachekey):
            entry = self._cache.get(cachekey)
            # If the cache does not just contain a parsed SDFG
            if entry.compiled_sdfg is not None:
                kwargs.update(arg_mapping)
                return entry.compiled_sdfg(**self._create_sdfg_args(entry.sdfg, args, kwargs))
            if autoopt:
                sdfg_args = self._create_sdfg_args(entry.sdfg, args, {**kwargs, **arg_mapping})
                speckey = self._specialized_key(cachekey, entry.sdfg, sdfg_args, argtypes, specified, constant_args)
                compiled = self._cache.get(speckey).compiled_sdfg if self._cache.has(speckey) else None
                if compiled is not None:
                    return compiled(**sdfg_args)

        # Clear cache to enforce deletion and closure of compiled program
        # self._cache.pop()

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
            self._cache.add(cachekey, copy.deepcopy(sdfg), None)
            cachekey = self._specialized_key(cachekey, sdfg, sdfg_args, argtypes, specified, constant_args)
            sdfg = self.auto_optimize(sdfg, symbols=sdfg_args)
            sdfg.simplify()

        with hooks.invoke_sdfg_call_hooks(sdfg) as sdfg:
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
            self._cache.add(cachekey, sdfg, binaryobj)

            # Call SDFG
            result = binaryobj(**sdfg_args)

        return result

    def _parse(self, args, kwargs, simplify=None, save=False, validate=False) -> SDFG:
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
        if get_origin(ann) not in (Union, pytypes.UnionType):
            return ann, False
        hint_args = get_args(ann)
        non_none_args = [arg for arg in hint_args if arg is not type(None)]
        if len(non_none_args) != 1:
            raise SyntaxError(
                f"Unsupported type hint {ann}. Union type hints may only contain a single data type and None, "
                "e.g., Optional[T], Union[T, None], or T | None."
            )
        return non_none_args[0], len(non_none_args) < len(hint_args)

    def _resolved_schedule_tree_arg_annotations(self) -> dict[str, Any]:
        result: dict[str, Any] = {}

        for aname, sig_arg in self.signature.parameters.items():
            if self.objname is not None and aname == self.objname:
                continue

            ann = sig_arg.annotation
            if self.ignore_type_hints or _is_empty(ann) or ann is dtypes.compiletime:
                continue

            try:
                if get_origin(ann) is Union:
                    hint_args = get_args(ann)
                    if len(hint_args) == 1:
                        ann = hint_args[0]
                    elif len(hint_args) == 2 and (hint_args[0] is type(None) or hint_args[1] is type(None)):
                        ann = hint_args[1] if hint_args[0] is type(None) else hint_args[0]

                ann = self._evaluate_annotation(ann)
            except (TypeError, ValueError):
                continue

            if ann is dtypes.compiletime:
                continue

            result[aname] = ann

        return result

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

                types.update({f"__arg{j}": create_datadescriptor(varg) for j, varg in enumerate(vargs)})
                arg_mapping.update({f"__arg{j}": varg for j, varg in enumerate(vargs)})
                gvar_mapping[aname] = tuple(ast.Name(id=f"__arg{j}") for j in range(len(vargs)))
                specified_args.update(set(gvar_mapping[aname]))
                # Shift arg_ind to the end
                arg_ind = len(given_args)
            elif sig_arg.kind is sig_arg.VAR_KEYWORD:
                vargs = {k: create_datadescriptor(v) for k, v in given_kwargs.items() if k not in types}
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
                if not _is_empty(ann):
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

                if is_constant:
                    gvar_mapping[aname] = curarg
                    continue  # Skip argument

                # Set type
                types[aname] = create_datadescriptor(curarg)
                if is_optional is True and isinstance(types[aname], data.Array):
                    types[aname].optional = True

        # Set __return* arrays from return type annotations
        rettype = self._evaluate_annotation(self.signature.return_annotation)
        if not self.ignore_type_hints and not _is_empty(rettype):
            if isinstance(rettype, tuple):
                for i, subrettype in enumerate(rettype):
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
        self._cache.add(cachekey, sdfg, None)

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
        self._cache.add(cachekey, csdfg.sdfg, csdfg)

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

    def _generate_schedule_tree(
        self,
        args: tuple[Any],
        kwargs: dict[str, Any],
        *,
        lambda_bindings: dict[str, ast.Lambda] | None = None,
        callable_bindings: dict[str, Any] | None = None,
        update_program_state: bool = True,
    ) -> "tn.ScheduleTreeRoot":
        """Generates a schedule tree directly from the preprocessed frontend AST."""
        dace_func = self.f

        argtypes, _, gvars, specified = self._get_type_annotations(args, kwargs)
        runtime_args = self._bind_schedule_tree_arguments(args, kwargs)

        if self.methodobj is not None:
            self.global_vars[self.objname] = self.methodobj

        for name, descriptor in argtypes.items():
            if isinstance(descriptor, data.View):
                argtypes[name] = descriptor.as_array()
                argtypes[name].transient = False
            else:
                descriptor_copy = copy.deepcopy(descriptor)
                if descriptor_copy.transient:
                    descriptor_copy.transient = False
                argtypes[name] = descriptor_copy

        global_vars = copy.copy(self.global_vars)

        removed_args = set()
        for name, descriptor in argtypes.items():
            if descriptor.dtype.type is None:
                global_vars[name] = None
                removed_args.add(name)

        modules = {k: v.__name__ for k, v in global_vars.items() if dtypes.ismodule(v)}
        modules["builtins"] = ""

        global_vars.update({v.name: v for _, v in global_vars.items() if isinstance(v, symbolic.symbol)})

        unspecified_default_args = {k: v for k, v in self.default_args.items() if k not in specified}
        removed_args.update(unspecified_default_args)
        gvars.update(unspecified_default_args)

        global_vars.update(gvars)

        argtypes = {k: v for k, v in argtypes.items() if k not in removed_args}
        for argtype in argtypes.values():
            global_vars.update({v.name: v for v in argtype.free_symbols})

        parsed_ast, closure = preprocessing.preprocess_dace_program(
            dace_func,
            argtypes,
            global_vars,
            modules,
            resolve_functions=self.resolve_functions,
            default_args=unspecified_default_args.keys(),
            normalize_generic_for_loops=True,
            preserve_object_attributes=True,
            prefer_resolved_object_attributes=(
                {self.objname} if self.methodobj is not None and self.objname is not None else None
            ),
            disallowed_stmts=set(),
            preserve_raises=True,
            preserve_fstrings=True,
            preserve_uninlinable_context_managers=True,
            preserve_call_expansions=True,
        )
        parsed_ast.resolved_arg_annotations = self._resolved_schedule_tree_arg_annotations()

        if update_program_state:
            self.closure_arg_mapping = {k: v for k, (_, _, v, _) in closure.closure_arrays.items()}
            self.closure_array_keys = set(closure.closure_arrays.keys()) - removed_args
            self.closure_constant_keys = set(closure.closure_constants.keys()) - removed_args
            self.resolver = closure

        constants: dict[str, tuple[Data, Any]] = {}
        for name, value in closure.closure_constants.items():
            if name in removed_args:
                continue
            try:
                descriptor = create_datadescriptor(value)
            except (TypeError, ValueError):
                descriptor = None
            if descriptor is not None:
                constants[name] = (descriptor, value)

        callback_mapping = {name: original_name for name, (original_name, _, _) in closure.callbacks.items()}
        arg_names = [name for name in self.argnames if name in argtypes]

        seeded_callable_bindings = dict(callable_bindings or {})
        for name, value in runtime_args.items():
            if name in removed_args or name in seeded_callable_bindings:
                continue
            if callable(value):
                seeded_callable_bindings[name] = value

        seed_bindings = None
        if self.methodobj is not None and self.objname is not None:
            from dace.data.core import infer_structured_object_members
            from dace.data.pydata import PythonClass

            try:
                self_descriptor = PythonClass(
                    infer_structured_object_members(self.methodobj), name=type(self.methodobj).__name__
                )
            except (TypeError, ValueError):
                # Keep bound-method self available to the schedule-tree frontend
                # even when the object has no currently inferable typed members.
                self_descriptor = PythonClass({}, name=type(self.methodobj).__name__)

            if self_descriptor is not None:
                seed_bindings = {
                    self.objname: schedule_tree_frontend._Binding(descriptor=self_descriptor, kind="container")
                }

        stree = schedule_tree_frontend.build_schedule_tree(
            self.name,
            parsed_ast,
            argtypes,
            constants=constants,
            callback_mapping=callback_mapping,
            arg_names=arg_names,
            lambda_bindings=lambda_bindings,
            callable_bindings=seeded_callable_bindings,
            seed_bindings=seed_bindings,
        )

        for name, (_, descriptor, _, _) in closure.closure_arrays.items():
            if name in removed_args or name in stree.containers:
                continue
            stree.containers[name] = copy.deepcopy(descriptor)
            for free_symbol in descriptor.free_symbols:
                stree.symbols.setdefault(free_symbol.name, free_symbol)

        return stree

    def _run_parallel_schedule_tree_lowering_checks(self, args: tuple[Any], kwargs: dict[str, Any], sdfg: SDFG) -> None:
        # Deferred import: the nextgen package pulls in the lowering rule
        # modules, which import this module back.
        from dace.frontend.python import nextgen

        stree = nextgen.parse_program(self, *args, **kwargs)
        self._check_schedule_tree_parallel_lowering(stree, sdfg)

    def _check_schedule_tree_parallel_lowering(self, stree: "tn.ScheduleTreeRoot", sdfg: SDFG) -> None:
        from dace.data.pydata import PythonClass

        from dace.sdfg.analysis.schedule_tree import treenodes as tn

        statement_nodes: list[tn.StatementNode] = []
        refset_nodes: list[tn.RefSetNode] = []
        callback_nodes: list[tn.PythonCallbackNode] = []
        pythonclass_names: list[str] = []

        for node in stree.preorder_traversal():
            if isinstance(node, tn.StatementNode):
                statement_nodes.append(node)
            elif isinstance(node, tn.RefSetNode):
                refset_nodes.append(node)
            elif isinstance(node, tn.PythonCallbackNode):
                callback_nodes.append(node)

        for name, descriptor in stree.containers.items():
            if isinstance(descriptor, PythonClass):
                pythonclass_names.append(name)

        classic_count = self._classic_callback_count(sdfg)
        discrepancy = len(callback_nodes) > classic_count
        self._write_stree_report(
            statement_nodes, refset_nodes, callback_nodes, pythonclass_names, classic_count, discrepancy
        )

        if statement_nodes:
            examples = ", ".join(repr(node.code.as_string) for node in statement_nodes[:3])
            raise RuntimeError(
                f"Schedule-tree parallel lowering failed for {self.name}: "
                f"generated {len(statement_nodes)} StatementNode(s); examples: {examples}"
            )

        self._check_callback_discrepancy(callback_nodes, classic_count, discrepancy)

        if refset_nodes:
            if not self._sdfg_contains_reference_descriptors(sdfg):
                targets = ", ".join(sorted({node.target for node in refset_nodes})[:5])
                warnings.warn(
                    "Schedule-tree parallel lowering failed for "
                    f"{self.name}: generated RefSetNode(s) for {targets}, "
                    "but the SDFG contains no reference descriptors",
                    UserWarning,
                    stacklevel=4,
                )

            for node in refset_nodes:
                source_text = node.source_expr
                if source_text is None and node.memlet is not None:
                    source_text = str(node.memlet)
                if source_text is None:
                    source_text = type(node.src_desc).__name__
                warnings.warn(
                    "Schedule-tree parallel lowering warning for "
                    f'{self.name}: RefSetNode target "{node.target}" from {source_text}',
                    UserWarning,
                    stacklevel=4,
                )

        for name in pythonclass_names:
            warnings.warn(
                f'Schedule-tree parallel lowering warning for {self.name}: PythonClass container "{name}"',
                UserWarning,
                stacklevel=4,
            )

    def _classic_callback_count(self, sdfg: SDFG) -> int:
        """
        The number of Python callback CALL SITES the classic frontend emitted
        into the generated SDFG.

        Sites, not distinct callbacks: the nextgen side is counted in schedule
        tree nodes, and one callback called twice (``call(arr); ...;
        call(arr)``) is two nodes there but a single ``callback_mapping`` entry
        and a single callback-typed symbol here. Counting the invoking tasklets
        puts both sides on the same footing.

        Falls back to the number of distinct callbacks when no invoking tasklet
        is found, so a callback invoked in a form this does not recognize can
        never make the comparison under-count.
        """
        names: set[str] = set()
        for nested in sdfg.all_sdfgs_recursive():
            names.update(name for name, stype in nested.symbols.items() if isinstance(stype, dtypes.callback))
            names.update(nested.callback_mapping)
            names.update(nested.callback_mapping.values())
        if not names:
            return 0
        invocation = re.compile(r"\b(?:%s)\s*\(" % "|".join(re.escape(name) for name in names))
        sites = 0
        for nested in sdfg.all_sdfgs_recursive():
            for state in nested.states():
                for node in state.nodes():
                    code = getattr(getattr(node, "code", None), "as_string", None)
                    if code:
                        sites += len(invocation.findall(code))
        return max(sites, len(names))

    def _check_callback_discrepancy(
        self, callback_nodes: list["tn.PythonCallbackNode"], classic_count: int, discrepancy: bool
    ) -> None:
        """
        Compare the classic frontend's Python callbacks against the nextgen
        schedule tree's callback nodes.

        The classic frontend is the ground truth for *intent*: preprocessing
        (where callbacks are auto-detected) is shared by both frontends, and
        classic records its callbacks in the generated SDFG
        (``sdfg.callback_mapping`` and callback-typed symbols). Nextgen
        batching only merges adjacent callbacks, so a nextgen callback-node
        count exceeding classic's callback-site count proves excess
        interpreter fallbacks — a nextgen lowering gap by definition.

        Behavior is controlled by the ``frontend.stree_callback_check``
        configuration entry: ``error`` (default) raises, ``warn`` warns, and
        ``off`` disables the check.
        """
        mode = Config.get("frontend", "stree_callback_check")
        if mode not in ("error", "warn") or not discrepancy:
            return
        reasons = "\n".join(f"  - {node.reason}" for node in callback_nodes)
        message = (
            f"Schedule-tree parallel lowering discrepancy for {self.name}: nextgen produced "
            f"{len(callback_nodes)} Python callback node(s) but the classic frontend uses "
            f"{classic_count} callback(s). Callback reasons:\n{reasons}"
        )
        if mode == "error":
            raise RuntimeError(message)
        warnings.warn(message, UserWarning, stacklevel=5)

    def _write_stree_report(
        self,
        statement_nodes: list["tn.StatementNode"],
        refset_nodes: list["tn.RefSetNode"],
        callback_nodes: list["tn.PythonCallbackNode"],
        pythonclass_names: list[str],
        classic_count: int,
        discrepancy: bool,
    ) -> None:
        """
        Append one JSON line describing this parsed program to the gap-report
        file configured through ``frontend.stree_report`` (no-op when unset).

        Lines are written with a single ``O_APPEND`` write, so concurrent test
        workers (pytest-xdist) interleave whole records, never partial ones.
        Aggregate with ``python -m dace.frontend.python.nextgen.coverage
        report <file>``.
        """
        path = Config.get("frontend", "stree_report")
        if not path:
            return
        import json

        # Deferred import: the nextgen package imports this module back
        from dace.frontend.python.nextgen import coverage

        category_counts: dict[str, int] = {}
        for node in callback_nodes:
            for category in coverage.reason_categories(node.reason):
                category_counts[category] = category_counts.get(category, 0) + 1
        record = {
            "program": self.name,
            "test": os.environ.get("PYTEST_CURRENT_TEST"),
            "classic_callbacks": classic_count,
            "nextgen_nodes": len(callback_nodes),
            "discrepancy": discrepancy,
            "reasons": [node.reason for node in callback_nodes],
            "category_counts": category_counts,
            "statement_nodes": len(statement_nodes),
            "refset_warnings": len(refset_nodes),
            "pythonclass": pythonclass_names,
        }
        line = json.dumps(record, default=str) + "\n"
        descriptor = os.open(path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o644)
        try:
            os.write(descriptor, line.encode("utf-8"))
        finally:
            os.close(descriptor)

    def _sdfg_contains_reference_descriptors(self, sdfg: SDFG) -> bool:
        return any(
            isinstance(descriptor, data.Reference)
            for _, _, descriptor in sdfg.arrays_recursive(include_nested_data=True)
        )

    def _bind_schedule_tree_arguments(self, args: tuple[Any], kwargs: dict[str, Any]) -> dict[str, Any]:
        """Return a parameter-to-value map for direct schedule-tree specialization."""
        filtered_kwargs = {k: v for k, v in kwargs.items() if k not in self.symbols}
        parameters = [p for p in self.signature.parameters.values() if self.objname is None or p.name != self.objname]
        bound = inspect.Signature(parameters).bind_partial(*args, **filtered_kwargs)
        return dict(bound.arguments)

    def _generate_pdp(
        self, args: tuple[Any], kwargs: dict[str, Any], simplify: bool | None = None
    ) -> tuple[SDFG, bool]:
        """Generates the parsed AST representation of a DaCe program.

        :param args: The given arguments to the program.
        :param kwargs: The given keyword arguments to the program.
        :param simplify: Whether to apply simplification pass when parsing
                       nested dace programs.
        :return: A 2-tuple of (parsed SDFG object, was the SDFG retrieved
                 from cache).
        """
        dace_func = self.f

        # If exist, obtain type annotations (for compilation)
        argtypes, _, gvars, specified = self._get_type_annotations(args, kwargs)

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
        global_vars = copy.copy(self.global_vars)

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

        # Parse AST to create the SDFG
        parsed_ast, closure = preprocessing.preprocess_dace_program(
            dace_func,
            argtypes,
            global_vars,
            modules,
            resolve_functions=self.resolve_functions,
            default_args=unspecified_default_args.keys(),
        )

        self._set_closure(closure, removed_args)

        # If recreate flag is False, check and load from cache
        if not self.recreate_sdfg:
            build_folder = SDFG(self.name).build_folder
            sdfg, _ = self.load_sdfg(os.path.join(build_folder, "program.sdfgz"), *args, **kwargs)

            if sdfg is None:
                # attempt to load uncompressed sdfg (backwards compatibility)
                sdfg, _ = self.load_sdfg(os.path.join(build_folder, "program.sdfg"), *args, **kwargs)

            if sdfg is not None:
                return sdfg, True

        # If parsed SDFG is already cached, use it
        cachekey = self._cache.make_key(argtypes, specified, self.closure_array_keys, self.closure_constant_keys, gvars)
        if self._cache.has(cachekey):
            sdfg = self._cache.get(cachekey).sdfg

            # We might be in a parsing context (parsing a nested SDFG), do not reuse existing reference
            sdfg = copy.deepcopy(sdfg)

            cached = True
        else:
            cached = False

            try:
                sdfg = newast.parse_dace_program(
                    self.name, parsed_ast, argtypes, self.dec_kwargs, closure, simplify=simplify
                )
            except Exception:
                if Config.get_bool("frontend", "verbose_errors"):
                    from dace.frontend.python import astutils

                    print("VERBOSE: Failed to parse the following program:")
                    print(astutils.unparse(parsed_ast.preprocessed_ast))
                raise

            # Set SDFG argument names, filtering out constants
            sdfg.arg_names = [a for a in self.argnames if a in argtypes]

            # TODO: Add to parsed SDFG cache

            # Set regenerate and recompile flags
            sdfg.regenerate_code = self.regenerate_code
            sdfg._recompile = self.recompile

        self._run_parallel_schedule_tree_lowering_checks(args, kwargs, sdfg)

        return sdfg, cached
