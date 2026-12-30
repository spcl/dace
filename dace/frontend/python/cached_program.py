# Copyright 2019-2021 ETH Zurich and the DaCe authors. All rights reserved.
"""Precompiled DaCe program/method cache."""

from collections import OrderedDict
from collections.abc import Callable, Hashable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import dace
from dace import config, hooks
from dace import data as dt
from dace.sdfg.sdfg import SDFG

if TYPE_CHECKING:
    from dace.frontend.python.common import SDFGClosure

# Type hints
ArgTypes = dict[str, dt.Data]
ConstantTypes = dict[str, Any]
EvalCallback = Callable[[str], Any]
SpecifiedArgs = set[str]


# Adapted from https://stackoverflow.com/a/2437645/6489142
class LimitedSizeDict(OrderedDict):
    def __init__(self, *args, **kwds):
        self.size_limit = kwds.pop("size_limit", None)
        OrderedDict.__init__(self, *args, **kwds)
        self._check_size_limit()

    def __setitem__(self, key, value):
        OrderedDict.__setitem__(self, key, value)
        self._check_size_limit()

    def _check_size_limit(self):
        if self.size_limit is not None:
            while len(self) > self.size_limit:
                self.popitem(last=False)


def _identify(value: Any) -> Hashable:
    from dace.frontend.python.folding import fingerprint  # Avoid import loop

    try:
        hash(value)
    except TypeError:
        return repr(value)
    return fingerprint(value)


def _make_sortable(obj):
    try:
        obj < obj
        return obj
    except TypeError:
        return repr(obj)


#: Options of the frontend that only change how fast it is, or what it prints
_OPTIONS_WITHOUT_EFFECT = frozenset({"cache_size", "verbose_errors", "parse_jobs", "parse_workers"})


def frontend_options() -> tuple[tuple[str, Any], ...]:
    """The configuration entries that change the program that the frontend creates."""
    options = config.Config.get("frontend")
    return tuple((name, repr(value)) for name, value in options.items() if name not in _OPTIONS_WITHOUT_EFFECT)


def is_python_number(descriptor: dt.Data) -> bool:
    """
    Whether a descriptor was created for a Python number instead of a NumPy scalar of the same type, whose operators
    differ. Descriptors do not store this, so that only the arguments of a program have the information.
    """
    return getattr(descriptor, "is_python_number", False)


@dataclass
class ProgramCacheKey:
    """A key object representing a single instance of a DaCe program."""

    arg_types: ArgTypes
    closure_types: ArgTypes
    closure_constants: ConstantTypes
    specified_args: SpecifiedArgs
    folded_values: tuple[Hashable, ...] = ()

    def __init__(
        self,
        arg_types: ArgTypes,
        closure_types: ArgTypes,
        closure_constants: ConstantTypes,
        specified_args: SpecifiedArgs,
        folded_values: tuple[Hashable, ...] = (),
    ) -> None:
        """
        :param folded_values: The other expressions that were evaluated to parse the program, and the fingerprints of
                              their values (see :mod:`dace.frontend.python.folding`).
        """
        self.arg_types = arg_types
        self.closure_types = closure_types
        self.closure_constants = closure_constants
        self.specified_args = specified_args
        self.folded_values = folded_values
        # Freeze entry
        self._tuple = (
            tuple((k, str(v.to_json()), is_python_number(v)) for k, v in sorted(arg_types.items())),
            tuple((k, str(v.to_json())) for k, v in sorted(closure_types.items())),
            tuple((k, _identify(v)) for k, v in sorted(closure_constants.items())),
            tuple(sorted(_make_sortable(a) for a in specified_args)),
            tuple(id(hook) for hook in hooks._SDFG_CALL_HOOKS),
            folded_values,
            frontend_options(),
        )

    def __hash__(self) -> int:
        return hash(self._tuple)

    def __eq__(self, o: "ProgramCacheKey") -> bool:
        return self._tuple == o._tuple


@dataclass
class ProgramCacheEntry:
    """
    A value object representing a cache entry of a DaCe program. Contains
    the parsed SDFG and the compiled SDFG object.
    """

    sdfg: SDFG
    compiled_sdfg: "dace.codegen.compiled_sdfg.CompiledSDFG"
    #: The closure with which the program was parsed, and the arguments that are not part of it. It contains the
    #: callbacks of the program, and the names of the closure constants and arrays in its key.
    closure: "tuple[SDFGClosure, set[str]] | None" = None


class DaceProgramCache:
    def __init__(
        self,
        evaluate: EvalCallback,
        size: int | None = None,
        evaluate_folded: "Callable[[ConstantTypes | None], tuple[Hashable, ...]] | None" = None,
    ) -> None:
        """
        Initializes a DaCe program cache.

        :param evaluate: A callback that can evaluate constants at call time.
        :param size: The cache size (if not given, uses the default value from
                     the configuration).
        :param evaluate_folded: Returns the fingerprints of all other values that parsing the program evaluated.
        """
        self.evaluate_folded = evaluate_folded or (lambda constants: ())
        self.eval_callback = evaluate
        self.size = size or config.Config.get("frontend", "cache_size")
        self.cache: OrderedDict[ProgramCacheKey, ProgramCacheEntry] = LimitedSizeDict(size_limit=self.size)

    def clear(self):
        """Clears the program cache."""
        self.cache.clear()

    def _evaluate_constants(self, constants: set[str], extra_constants: dict[str, Any] = None) -> ConstantTypes:
        # Evaluate closure constants at call time
        result = {}
        for name in constants:
            try:
                result[name] = self.eval_callback(name, extra_constants)
            except Exception as error:  # An item or attribute that does not exist anymore, for example
                result[name] = type(error)
        return result

    def _evaluate_descriptors(self, arrays: set[str], extra_constants: dict[str, Any] = None) -> ConstantTypes:
        # Evaluate closure array types at call time
        result = {}
        for name in arrays:
            try:
                result[name] = dt.create_datadescriptor(self.eval_callback(name, extra_constants))
            except Exception:  # Not an array anymore. The key of a program with this array always has a descriptor
                pass
        return result

    def make_key(
        self,
        argtypes: ArgTypes,
        specified_args: set[str],
        closure_types: set[str],
        closure_constants: set[str],
        extra_constants: dict[str, Any] = None,
    ) -> ProgramCacheKey:
        """Creates a program cache key from the given arguments."""
        adescs = self._evaluate_descriptors(closure_types, extra_constants)
        cvals = self._evaluate_constants(closure_constants, extra_constants)
        # Filter out default arguments that were unspecified (for unique cache keys)
        argtypes = {k: v for k, v in argtypes.items() if k in specified_args}
        folded = self.evaluate_folded(extra_constants)
        key = ProgramCacheKey(argtypes, adescs, cvals, specified_args, folded)
        return key

    def add(
        self,
        key: ProgramCacheKey,
        sdfg: SDFG,
        compiled_sdfg: "dace.codegen.compiled_sdfg.CompiledSDFG",
        closure: "tuple[SDFGClosure, set[str]] | None" = None,
    ) -> None:
        """Adds a new entry to the program cache."""
        self.cache[key] = ProgramCacheEntry(sdfg, compiled_sdfg, closure)

    def get(self, key: ProgramCacheKey) -> ProgramCacheEntry:
        """
        Returns an existing entry if in the program cache, or raises KeyError
        otherwise.
        """
        return self.cache[key]

    def has(self, key: ProgramCacheKey) -> bool:
        """Returns True iff the given entry exists in the program cache."""
        if len(self.cache) == 0:
            return False
        return key in self.cache

    def pop(self) -> None:
        """Remove the first entry from the cache."""
        self.cache.popitem(last=False)
