# Copyright 2019-2021 ETH Zurich and the DaCe authors. All rights reserved.
import ast
import collections
import functools
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Optional

from dace import data, utils
from dace.sdfg.sdfg import SDFG

#: Names that Python programs can use, but variables in generated code cannot
CPP_KEYWORDS = frozenset(
    "alignas alignof and_eq asm auto bitand bitor bool case catch char compl const const_cast constexpr decltype "
    "default delete do double dynamic_cast enum explicit export extern float friend goto inline int long mutable "
    "namespace new noexcept not_eq nullptr operator or_eq private protected public register reinterpret_cast "
    "restrict short signed sizeof static static_assert static_cast struct switch template this thread_local throw "
    "typedef typeid typename union unsigned using virtual void volatile wchar_t xor xor_eq".split()
)


def containers_of_keywords(arguments: Iterable[str]) -> dict[str, str]:
    """
    The names of the containers for those arguments of a program whose name is a keyword in C++, such as ``double``.

    :param arguments: The names of all arguments.
    """
    arguments = list(arguments)
    return {name: utils.find_new_name(f"{name}_", arguments) for name in arguments if name in CPP_KEYWORDS}


class DaceSyntaxError(Exception):
    def __init__(self, visitor, node: ast.AST, message: str):
        self.visitor = visitor
        self.node = node
        self.message = message

    def __str__(self):
        # Try to recover line and column
        try:
            line = self.node.lineno
            col = self.node.col_offset
        except AttributeError:
            line = 0
            col = 0

        col_suffix = f", column {col}" if col > 0 else ""

        if self.visitor is not None:
            return self.message + f'\n  encountered in File "{self.visitor.filename}", line {line}{col_suffix}'
        else:
            return self.message + f"\n  encountered in line {line}{col_suffix}"


class DaceUsageError(DaceSyntaxError):
    """
    Raised if a program uses a construct or option of DaCe (such as ``dace.map``, tasklets, memlets, ``dace.compiletime``
    or ``no_callbacks``) in a way that DaCe cannot honor.

    As opposed to errors about Python code that cannot be compiled, this is a mistake in the program that the user has to
    correct. The Python interpreter must not run the program or a part of it instead.
    """

    def __str__(self) -> str:
        return super().__str__() if self.node is not None else self.message


class CallbackNotAllowedError(DaceUsageError):
    """
    Raised if a program that was created with ``no_callbacks=True`` needs the Python interpreter. The caller of the
    program must not replace it by a callback either.
    """

    __noskipcall__ = True  #: The classic frontend raises errors with this attribute in all calling programs

    def __init__(self, message: str):
        super().__init__(None, None, message)


class KeptArrayWarning(UserWarning):
    """
    Reports what it costs that Python functions may keep a reference to an array that DaCe manages, for example that an
    entire loop runs in the Python interpreter. The message contains the ways to avoid it.
    """


class InvalidProgram(Exception):
    """
    Marker base for failures no other lowering path could avoid: the program is
    invalid outright (``numpy.fabs`` of a complex array, which NumPy rejects
    too), or its result cannot be materialized at all (``numpy.split`` into a
    symbolic number of parts, whose containers a compiled program's caller
    could not allocate).

    Distinct from a replacement declining a *form* it does not implement, where
    falling back to another path -- a Python callback -- is the right answer.
    Falling back here only moves the failure to run time, across the C callback
    boundary where an exception cannot propagate and the program carries on
    with an unwritten result.
    """


class InvalidOperandTypes(InvalidProgram, TypeError):
    """
    The operand types of an operation are invalid, and no other spelling of the
    call could make them valid -- NumPy rejects the same call (``np.fabs`` of a
    complex array, ``&`` between floats).
    """


class InvalidArgumentValues(InvalidProgram, ValueError):
    """
    The argument VALUES of a call rule it out, whatever the operand types --
    a ``numpy.split`` whose sections do not divide the array evenly, or whose
    count is not a compile-time number so the result tuple has no size.
    """


def closure_constant_descriptor(value: Any) -> data.Data | None:
    """
    The descriptor a closure constant is registered under, or None when the
    value cannot be described at all.

    A scalar value :attr:`SDFG.constants` could not materialize under the
    descriptor gets an opaque one instead. ``create_datadescriptor`` answers
    what a value DENOTES as a type specification, which for anything that is
    one -- ``a_type = dace.int8`` passed through a parametrized test's closure
    and used only in annotations -- is not what it holds: the pair then makes
    ``SDFG.constants`` cast the typeclass object itself to int8. ``None`` fails
    the same way, through a ``void`` descriptor whose type is not callable.
    Such names are compile-time objects, so they belong with the others that
    have no dataflow representation and never reach generated code. Their
    values stay available to the frontend either way -- the descriptor decides
    only what is code-generatable.

    :param value: The closure constant's value.
    """
    try:
        descriptor = data.create_datadescriptor(value)
    except (TypeError, ValueError):
        return None
    if isinstance(descriptor, data.Scalar):
        from dace import dtypes

        try:
            descriptor.dtype.type(value)
        except Exception:
            return data.Scalar(dtypes.pyobject())
    return descriptor


def inverse_dict_lookup(dict: dict[str, Any], value: Any):
    """Finds the first key in a dictionary with the input value."""
    for k, v in dict.items():
        if v == value:
            return k
    return None


@dataclass(unsafe_hash=True)
class StringLiteral:
    """A string literal found in a parsed DaCe program."""

    value: str | bytes

    def __str__(self) -> str:
        return self.value

    def __lt__(self, other) -> bool:
        return self.value < str(other)

    def __eq__(self, other) -> bool:
        return self.value == str(other)

    def __gt__(self, other) -> bool:
        return self.value > str(other)


@dataclass(frozen=True)
class ListLiteral:
    """A list literal found in a parsed DaCe program."""

    value: tuple[Any, ...]


@dataclass(frozen=True)
class TupleLiteral:
    """A tuple literal found in a parsed DaCe program."""

    value: tuple[Any, ...]


class SDFGConvertible:
    """
    A mixin that defines the interface to annotate SDFG-convertible objects.
    """

    #: Whether :meth:`__sdfg__` can run in another process (see the ``frontend.parse_jobs`` configuration entry). Changes
    #: that it makes to Python objects are then lost, so set this to False if other parts of the program depend on them.
    can_parse_in_worker: bool = True

    #: Whether :meth:`__sdfg__` creates a new SDFG for each call, which nothing else refers to. The caller then uses it
    #: instead of a copy.
    creates_new_sdfg: bool = False

    def __sdfg__(self, *args, **kwargs) -> SDFG:
        """
        Returns an SDFG representation of this object.
        :param args: Arguments or argument types (given as DaCe data
                     descriptors) that can be used for compilation.
        :param kwargs: Keyword arguments or argument types (given as DaCe data
                       descriptors) that can be used for compilation.
        :return: A parsed SDFG object representing this object.
        """
        raise NotImplementedError

    def __sdfg_closure__(self, reevaluate: dict[str, str] | None = None) -> dict[str, Any]:
        """
        Returns the closure arrays of the SDFG represented by this object
        as a mapping between array name and the corresponding value.

        :param reevaluate: If given, re-evaluates closure elements based on the
                           input mapping (keys: array names, values: expressions
                           to evaluate). Otherwise, re-evaluates default
                           argument names.
        :return: A dictionary mapping between a name in the closure and the
                 currently evaluated value.
        """
        raise NotImplementedError

    def __sdfg_signature__(self) -> tuple[Sequence[str], Sequence[str]]:
        """
        Returns the SDFG signature represented by this object, as a sequence
        of all argument names that will be found in a call to this object
        (i.e., including regular and constant arguments, but excluding "self"
        for bound methods) and a sequence of the constant argument names from
        the first sequence.

        :return: A 2-tuple of (all arguments, constant arguments).
        """
        raise NotImplementedError

    def closure_resolver(
        self, constant_args: dict[str, Any], given_args: set[str], parent_closure: Optional["SDFGClosure"] = None
    ) -> "SDFGClosure":
        """
        Returns an SDFGClosure object representing the closure of the
        object to be converted to an SDFG.

        :param constant_args: Arguments whose values are already resolved to
                              compile-time values.
        :param given_args: Arguments that were given at call-time (used for
                           determining which arguments with defaults were provided).
        :param parent_closure: The parent SDFGClosure object (used for, e.g.,
                               recursion detection).
        :return: New SDFG closure object representing the convertible object.
        """
        return SDFGClosure()


@dataclass
class SDFGClosure:
    """
    Represents a reduced closure of a parsed DaCe program.
    A dace.program's closure is composed of its used constants, arrays, and
    other internal SDFG-convertible objects.
    """

    # Constants that are part of the closure (mapping from name to value)
    closure_constants: dict[str, Any]

    # Mutable arrays that are part of the closure, mapping from data descriptor
    # names to a 4-tuple of (python name, descriptor, callable that returns
    # array, does the array belong to a nested SDFG).
    closure_arrays: dict[str, tuple[str, data.Data, Callable[[], Any], bool]]

    # Nested SDFGs and SDFG-convertible objects that are used in the program
    # (mapping from object id to (name, object))
    closure_sdfgs: dict[int, tuple[str, SDFG | SDFGConvertible]]

    # Callbacks to Python callables that are used in the program
    # Mapping from unique names to a 3-tuple of (python name, callable,
    # does the callback belong to a nested SDFG).
    callbacks: dict[str, tuple[str, Callable[..., Any], bool]]

    # List of nested SDFG-convertible closure objects and their names
    nested_closures: list[tuple[str, "SDFGClosure"]]

    # Maps same array objects (checked via python id) to the same name
    array_mapping: dict[int, str]

    # Specializations of function operands in the call tree, in traversal order.
    function_args: list[Any]

    # The called SDFG-convertible objects and their closures, by the `id` of the object
    callee_closures: dict[int, tuple[SDFGConvertible, "SDFGClosure"]]

    # Attributes and global variables that must not change while the program runs, and their descriptions (see
    # `dace.frontend.python.rebound_values`). Only collected if an unknown function runs before a part of the program.
    fixed_values: dict[Any, str]

    # Expressions that were evaluated to parse the program, by a key that identifies them (see
    # `dace.frontend.python.folding`). A parsed program is only valid while they have the same values.
    folded: dict[Any, Any]

    # The current values of the names that the program can use (a `dace.frontend.python.folding.Namespace`)
    namespace: Any

    # Trace of called functions (as their `id`) until this point
    callstack: list[int]

    # Whether another chain of callers could lead to another closure, because a nested function was not parsed due to
    # recursion or the maximum depth of the chain
    depends_on_callers: bool

    def __init__(self):
        self.closure_constants = {}
        self.closure_arrays = {}
        self.closure_sdfgs = collections.OrderedDict()
        self.callbacks = collections.OrderedDict()
        self.nested_closures = []
        self.callee_closures = {}
        self.fixed_values = {}
        self.folded = {}
        self.namespace = None
        self.array_mapping = {}
        self.callstack = []
        self.function_args = []
        self.depends_on_callers = False

    def specialization(self):
        """Constants and callees folded into a function argument, including its nested calls."""
        from dace.frontend.python.parser import DaceProgram  # parser imports SDFGClosure

        return (
            tuple(sorted(self.closure_constants.items())),
            tuple(
                (name, callee.f if isinstance(callee, DaceProgram) else callee)
                for name, callee in self.closure_sdfgs.values()
            ),
            tuple(child.specialization() for _, child in self.nested_closures),
        )

    def nested_folded_values(self) -> list[Any]:
        """The expressions that were evaluated to parse the functions that this program calls, each of them once."""
        result: dict[Any, Any] = {}
        remaining, visited = [child for _, child in self.nested_closures], set()
        while remaining:
            closure = remaining.pop()
            if id(closure) not in visited:  # Programs can share the closure of a function that they call
                visited.add(id(closure))
                result.update(closure.folded)
                remaining += (child for _, child in closure.nested_closures)
        return list(result.values())

    def print_call_tree(self, name, indent=0):
        print("  " * indent + name)
        for cname, child in self.nested_closures:
            child.print_call_tree(cname, indent + 1)

    def call_tree_length(self) -> int:
        value = 1
        for _, child in self.nested_closures:
            value += child.call_tree_length()
        return value

    def combine_nested_closures(self, reserved_names: Iterable[str] = ()) -> None:
        """Merge child array captures, callbacks and function arguments into this closure.

        For example, if the caller reserves ``values`` and a child captures a different
        array as ``values``, the parent records the capture as ``values_0``. Children
        capturing the same array object share its name in the parent.
        """
        array_names = set(self.closure_arrays).union(reserved_names)
        for _, child in self.nested_closures:
            self.function_args.extend(child.function_args)
            for arrname, (_, desc, evaluator, _) in sorted(child.closure_arrays.items()):
                # Check if the same array is already passed as part of a
                # nested closure
                arr = evaluator()
                if id(arr) in self.array_mapping:
                    # The compiled program is only valid as long as both expressions refer to the same array
                    known = self.closure_arrays.get(self.array_mapping[id(arr)])
                    if known is not None and known[2] is not evaluator:
                        same = SameArray(known[2], evaluator)
                        self.folded[same.key] = same
                    continue

                if not desc.transient:
                    new_name = utils.find_new_name(arrname, array_names)
                    array_names.add(new_name)
                    self.closure_arrays[new_name] = (arrname, desc, evaluator, True)
                    self.array_mapping[id(arr)] = new_name

            for cbname, (_, cb, _) in sorted(child.callbacks.items()):
                new_name = utils.find_new_name(cbname, self.callbacks.keys())
                self.callbacks[new_name] = (cbname, cb, True)
                self.array_mapping[id(cb)] = new_name


class SameArray:
    """
    Two expressions that referred to the same array when a program was parsed. An entry of the cache key, see
    :class:`dace.frontend.python.folding.FoldedValue`.
    """

    def __init__(self, first: Callable[[], Any], second: Callable[[], Any]) -> None:
        self.functions = first, second
        self.key = "same array", self._identify(first), self._identify(second)

    @staticmethod
    def _identify(function: Callable[[], Any]) -> Any:
        if not isinstance(function, functools.partial):  # An object that is a fixed part of the program
            return id(function())
        namespace, source = function.args[:2]
        return source, namespace.origin_of(source)

    def __deepcopy__(self, memo: dict) -> "SameArray":
        return self

    def fingerprint(self, constants: dict[str, Any] | None = None) -> Any:
        first, second = self.functions
        try:
            return first() is second()
        except Exception as error:  # An attribute that does not exist anymore, for example
            return "error", type(error)


def closure_array_identities(closure: SDFGClosure) -> dict[str, int]:
    """
    The identity (``id()``) of the array object behind each closure-array
    reference name, inverting the closure's own ``array_mapping``.

    Neither of the names a closure array carries identifies it: the qualified
    name and the mangled reference name are both relative to the program that
    resolved them, so ``self.q`` (and its ``__g_self_q``) names a different
    array in every object it is resolved against. Consumers that merge closures
    from several programs need the object itself to tell references apart.

    :param closure: The resolved closure.
    :return: Mapping from closure-array reference name to object identity.
             Names whose object preprocessing did not record are absent.
    """
    names = set(closure.closure_arrays.keys())
    return {name: identity for identity, name in closure.array_mapping.items() if name in names}


def interpreter_callable(function: Any) -> Any:
    """
    The callable to bind for a preprocessing-detected callback.

    Preprocessing hands frontends a *flattened* wrapper: keyword arguments and
    Python literal structures are unpacked into a flat positional list, because
    the stable frontend marshals callback arguments one at a time across the C
    ABI. The nextgen frontend does not -- it outlines the original call SOURCE
    and runs it in the interpreter, keywords and all -- so the flattened
    wrapper, whose signature is ``(*all_args)``, rejects exactly the calls it is
    handed (``cb_func() got an unexpected keyword argument 'd'``). Worse, that
    ``TypeError`` is raised inside the callback, where it cannot cross back.

    ``__dace_unflattened__`` is the same function without the argument
    repacking, with async wrapping preserved (that is about awaiting the
    result, not about argument shape). It is absent for callbacks that needed
    no flattening, where the wrapper already IS the original.

    :param function: The callable preprocessing recorded for the callback.
    :return: The callable to invoke from interpreter-executed source.
    """
    return getattr(function, "__dace_unflattened__", function)
