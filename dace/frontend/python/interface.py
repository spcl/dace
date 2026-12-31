# Copyright 2019-2021 ETH Zurich and the DaCe authors. All rights reserved.
"""Python interface for DaCe functions."""

import functools
import inspect
from collections import deque
from collections.abc import Callable, Generator, Iterable, Iterator
from typing import (
    Any,
    Generic,
    TypeVar,
    overload,
)

import numpy
from typing_extensions import Self

from dace import dtypes
from dace.dtypes import paramdec
from dace.frontend.python import ndloop, parser, tasklet_runner

#############################################

T = TypeVar("T")

# Type hints specifically written for the @dace.program decorator
F = TypeVar("F", bound=Callable[..., Any])


@overload
def program(f: F) -> parser.DaceProgram: ...


@overload
def program(
    *args,
    auto_optimize=False,
    device=dtypes.DeviceType.CPU,
    recreate_sdfg: bool = True,
    regenerate_code: bool = True,
    recompile: bool = True,
    constant_functions=False,
    inline: bool = True,
    no_callbacks: bool = False,
    **kwargs,
) -> Callable[..., parser.DaceProgram]: ...


@paramdec
def program(
    f: F,
    *args,
    auto_optimize=False,
    device=dtypes.DeviceType.CPU,
    recreate_sdfg: bool = True,
    regenerate_code: bool = True,
    recompile: bool = True,
    distributed_compilation: bool = False,
    constant_functions=False,
    use_explicit_cf=True,
    inline: bool = True,
    no_callbacks: bool = False,
    **kwargs,
) -> Callable[..., parser.DaceProgram]:
    """
    Entry point to a data-centric program. For methods and ``classmethod``s, use
    ``@dace.method``.

    :param f: The function to define as the entry point.
    :param auto_optimize: If True, applies automatic optimization heuristics
                          on the generated DaCe program during compilation.
    :param device: Transform the function to run on the target device.
    :param recreate_sdfg: Whether to recreate the SDFG from the Python code. If False, the SDFG will be loaded from the
                          cache (``<build folder>/<program name>/program.sdfgz``) if it exists.
                          Use this if you want to modify the SDFG after the first call to the function.
    :param regenerate_code: Whether to regenerate the code from the SDFG. If False, the code in the build folder will be
                            used if it exists. Use this if you want to modify the generated code without DaCe overriding
                            it.
    :param recompile: Whether to recompile the code. If False, the library in the build folder will be used if it exists,
                      without recompiling it.
    :param distributed_compilation: Whether to compile the code from rank 0, and broadcast it to all the other ranks.
                                    If False, every rank performs the compilation. In this case, make sure to check the ``cache`` configuration entry
                                    such that no caching or clashes can happen between different MPI processes.
    :param inline: If False, a call to this program from another ``@dace.program`` stays a real
                   NestedSDFG instead of being inlined into the caller. Use it when a
                   transformation or analysis needs the nesting to operate on, or when the
                   callee's declared argument shapes should be enforced at the call boundary.
    :param no_callbacks: If True, parsing raises an exception if any part of the program, including the functions
                         that it calls, would run in the Python interpreter. Otherwise, such code becomes a
                         callback with a warning.
    :param constant_functions: If True, assumes all external functions that do
                               not depend on internal variables are constant.
                               This will hardcode their return values into the
                               resulting program.
    :param use_explicit_cf: If True (the default), control flow is represented with control flow regions (such as
                            ``LoopRegion`` and ``ConditionalBlock``). False is a debugging mode that inlines every
                            region into a plain state machine of states and interstate edges right after parsing;
                            simplification raises it back into regions, so inspect it with ``to_sdfg(simplify=False)``.
    :note: If arguments are defined with type hints, the program can be compiled
           ahead-of-time with ``.compile()``.
    """

    # Parses a python @dace.program function and returns an object that can
    # be translated
    return parser.DaceProgram(
        f,
        args,
        kwargs,
        auto_optimize,
        device,
        constant_functions,
        recreate_sdfg=recreate_sdfg,
        regenerate_code=regenerate_code,
        recompile=recompile,
        distributed_compilation=distributed_compilation,
        use_explicit_cf=use_explicit_cf,
        inline=inline,
        no_callbacks=no_callbacks,
    )


function = program


@overload
def method(f: F) -> parser.DaceProgram: ...


@overload
def method(
    *args,
    auto_optimize=False,
    device=dtypes.DeviceType.CPU,
    constant_functions=False,
    inline: bool = True,
    no_callbacks: bool = False,
    **kwargs,
) -> parser.DaceProgram: ...


@paramdec
def method(
    f: F,
    *args,
    auto_optimize=False,
    device=dtypes.DeviceType.CPU,
    recreate_sdfg: bool = True,
    regenerate_code: bool = True,
    recompile: bool = True,
    constant_functions=False,
    inline: bool = True,
    no_callbacks: bool = False,
    **kwargs,
) -> parser.DaceProgram:
    """
    Entry point to a data-centric program that is a method or  a ``classmethod``.

    :param f: The method to define as the entry point.
    :param auto_optimize: If True, applies automatic optimization heuristics
                          on the generated DaCe program during compilation.
    :param device: Transform the function to run on the target device.
    :param recreate_sdfg: Whether to recreate the SDFG from the Python code. If False, the SDFG will be loaded from the
                          cache (``<build folder>/<program name>/program.sdfgz``) if it exists.
                          Use this if you want to modify the SDFG after the first call to the function.
    :param regenerate_code: Whether to regenerate the code from the SDFG. If False, the code in the build folder will be
                            used if it exists. Use this if you want to modify the generated code without DaCe overriding
                            it.
    :param recompile: Whether to recompile the code. If False, the library in the build folder will be used if it exists,
                      without recompiling it.
    :param inline: If False, a call to this program from another ``@dace.program`` stays a real
                   NestedSDFG instead of being inlined into the caller. Use it when a
                   transformation or analysis needs the nesting to operate on, or when the
                   callee's declared argument shapes should be enforced at the call boundary.
    :param no_callbacks: If True, parsing raises an exception if any part of the program, including the functions
                         that it calls, would run in the Python interpreter. Otherwise, such code becomes a
                         callback with a warning.
    :param constant_functions: If True, assumes all external functions that do
                               not depend on internal variables are constant.
                               This will hardcode their return values into the
                               resulting program.
    :note: If arguments are defined with type hints, the program can be compiled
           ahead-of-time with ``.compile()``.
    """

    # Create a wrapper class that can bind to the object instance
    class MethodWrapper:
        def __init__(self):
            self.wrapped: dict[int, parser.DaceProgram] = {}

        def __get__(self, obj, objtype=None) -> parser.DaceProgram:
            # Modify wrapped instance as necessary, only clearing
            # compiled program cache if needed.
            objid = id(obj)
            if objid in self.wrapped:
                return self.wrapped[objid]
            prog = parser.DaceProgram(
                f,
                args,
                kwargs,
                auto_optimize,
                device,
                constant_functions,
                recreate_sdfg=recreate_sdfg,
                regenerate_code=regenerate_code,
                recompile=recompile,
                method=True,
                inline=inline,
                no_callbacks=no_callbacks,
            )
            prog.methodobj = obj
            self.wrapped[objid] = prog
            return prog

        def __call__(self, *call_args, **call_kwargs):
            # When called as-is, treat as an unbounded function (dace.program)
            if None not in self.wrapped:
                prog = parser.DaceProgram(
                    f,
                    args,
                    kwargs,
                    auto_optimize,
                    device,
                    constant_functions,
                    recreate_sdfg=recreate_sdfg,
                    regenerate_code=regenerate_code,
                    recompile=recompile,
                    method=False,
                    inline=inline,
                    no_callbacks=no_callbacks,
                )
                self.wrapped[None] = prog
            else:
                prog = self.wrapped[None]

            return prog(*call_args, **call_kwargs)

    return MethodWrapper()


# DaCe functions

# Dataflow constructs
_MapT = TypeVar("_MapT")


class MapGenerator(Iterable[_MapT], Generic[_MapT]):
    """
    An SDFG map generator class that allows applying operators on it, used
    for syntactic sugar.
    """

    def __init__(self, rng: slice | tuple[slice, ...], schedule: dtypes.ScheduleType | None = None):
        self.rng = rng
        #: Schedule the map was annotated with, or None for the default schedule.
        self.schedule = schedule

    def __matmul__(self, schedule: dtypes.ScheduleType) -> Self:
        """
        Syntactic sugar for specifying the schedule of the map.
        This enables controlling the hardware scheduling of the map as follows:

        .. code-block:: python

            for i, j in dace.map[0:N, 0:M] @ ScheduleType.GPU_Global:
                b[i, j] = a[i, j] + 1

        :return: A generator over the same range, carrying the given schedule.
                 The schedule has no effect in Python mode; the DaCe frontends
                 read it off this object.
        """
        if not isinstance(schedule, dtypes.ScheduleType):
            raise TypeError(f"Map schedule must be a ScheduleType, got {type(schedule).__name__}")
        return MapGenerator(self.rng, schedule)

    def __iter__(self) -> Iterator[_MapT]:
        return ndloop.ndrange(self.rng)


class MapMetaclass(type):
    """Metaclass for map, to enable ``dace.map[0:N]`` syntax."""

    # fmt: off
    # Type overloads for proper unpacking based on number of slices
    @overload
    def __getitem__(cls, rng: slice) -> MapGenerator[int]: ...
    @overload
    def __getitem__(cls, rng: tuple[slice, slice]) -> MapGenerator[tuple[int, int]]: ...
    @overload
    def __getitem__(cls, rng: tuple[slice, slice, slice]) -> MapGenerator[tuple[int, int, int]]: ...
    @overload
    def __getitem__(cls, rng: tuple[slice, slice, slice, slice]) -> MapGenerator[tuple[int, int, int, int]]: ...
    @overload
    def __getitem__(cls, rng: tuple[slice, slice, slice, slice, slice]) -> MapGenerator[tuple[int, int, int, int, int]]: ...
    @overload
    def __getitem__(cls, rng: tuple[slice, slice, slice, slice, slice, slice]) -> MapGenerator[tuple[int, int, int, int, int, int]]: ...
    @overload
    def __getitem__(cls, rng: tuple[slice, ...]) -> MapGenerator[tuple[int, ...]]: ...
    # fmt: on

    def __getitem__(cls, rng: slice | tuple[slice, ...]) -> MapGenerator[Any]:
        """
        Iterates over an N-dimensional region in parallel.

        :param rng: A slice or a tuple of multiple slices, representing the
                    N-dimensional range to iterate over.
        :return: Generator of N-dimensional tuples of iterates.
        """
        return MapGenerator(rng)


class map(metaclass=MapMetaclass):
    """A Map is representation of parallel execution, containing
    an integer set (Python range) for which its contents are run
    concurrently. Written in Python as a loop with the following
    syntax: `for i, j in dace.map[1:20, 0:N]:`.

    As a decorator, ``@dace.map(_[0:M, 0:N])`` on ``def body(i, j)`` is a map whose body is a tasklet, with memlets as
    in ``with dace.tasklet`` (``@dace.mapscope`` takes statements instead). The ranges are slices: ``_`` is any object
    whose subscript returns them, such as ``numpy.s_`` outside of programs.
    """

    def __init__(self, *ranges: slice | tuple[slice, ...]):
        self.ranges = ranges[0] if len(ranges) == 1 else ranges

    def __call__(self, body: Callable[..., None]) -> None:
        """Runs the tasklet for every point of the ranges, one after the other."""
        tasklet = tasklet_runner.TaskletFunction(body)
        for point in ndloop.ndrange(self.ranges):
            tasklet(*(point if isinstance(point, tuple) else (point,)))


class mapscope(map):
    """A map scope whose body is a program (statements, maps, tasklets): ``@dace.mapscope(_[0:M, 0:N])`` on
    ``def body(i, j)``. Outside of programs, the body runs for every point of the ranges, one after the other."""

    def __call__(self, body: Callable[..., None]) -> None:
        for point in ndloop.ndrange(self.ranges):
            body(*(point if isinstance(point, tuple) else (point,)))


class consume(Generic[T]):
    def __init__(self, stream: deque[T], processing_elements: int = 1, condition: Callable[[], bool] | None = None):
        """
        Consume is a scope, like ``Map``, that creates parallel execution.
        Unlike `Map`, it creates a producer-consumer relationship between an
        input stream and the contents. The contents are run by the given number
        of processing elements, who will try to pop elements from the input
        stream until a given quiescence condition is reached.

        Without a condition, consumption ends when nothing is queued and no
        task is running (a running task may still push). A condition is a stop
        condition: each processing element stops as soon as it holds and keeps
        waiting for elements otherwise. Data the condition reads may be written
        by other processing elements at the same time; that read is relaxed (it
        may see an older value) and only decides when an element stops.

        In a program, ``for element, pe in dace.consume(S, num_pes): body`` is the same consume scope as a function
        decorated with ``@dace.consumescope(S, num_pes)``; ``S.append(value)`` pushes. Outside of programs, the
        elements are processed one after the other, by the processing elements in turn.

        :param stream: The stream to pop from.
        :param processing_elements: The number of processing elements to use.
        :param condition: A custom condition for stopping to consume. If None,
                          consumes until ``stream`` is empty and no task runs.
        """
        self.stream = stream
        self.pes = processing_elements  # Ignored in Python mode
        self.condition = condition

    def __iter__(self) -> Generator[tuple[T, int], None, None]:
        """
        Consume stream (pop elements) until it is empty or the condition holds.
        Nothing else pushes while the loop runs in Python, so an empty stream
        stays empty, with or without a condition.

        :return: Pairs of an element and the index of the processing element
                 that processes it.
        """
        pe = 0
        while len(self.stream) > 0 and (self.condition is None or not self.condition()):
            yield self.stream.popleft(), pe
            pe = (pe + 1) % self.pes

    def __call__(self, body: Callable[[T, int], None]) -> None:
        """
        The decorator form: ``@dace.consume(S, num_pes)`` on ``def body(element, pe)`` is a consume scope whose body
        is a tasklet, with memlets as in ``with dace.tasklet`` (``@dace.consumescope`` takes statements instead).
        Outside of programs, runs the tasklet for every element, as the loop does.
        """
        tasklet = tasklet_runner.TaskletFunction(body)
        for element, pe in self:
            tasklet(element, pe)


class consumescope(consume[T]):
    """A consume scope whose body is a program (statements, maps, tasklets): ``@dace.consumescope(S, num_pes)`` on
    ``def body(element, pe)``, the same scope as ``for element, pe in dace.consume(S, num_pes)``. Outside of programs,
    the body runs for every element, as the loop does."""

    def __call__(self, body: Callable[[T, int], None]) -> None:
        for element, pe in self:
            body(element, pe)


class TaskletMetaclass(type):
    """Metaclass for tasklet, to enable ``with dace.tasklet:`` syntax."""

    def __enter__(self):
        # Parse and run tasklet
        frame = inspect.currentframe().f_back
        filename = inspect.getframeinfo(frame, context=0).filename
        tasklet_ast = tasklet_runner.get_tasklet_ast(frame=frame)
        tasklet_runner.run_tasklet(tasklet_ast, filename, frame.f_globals, frame.f_locals)

    def __exit__(self, exc_type, exc_val, exc_tb):
        # Tasklets always raise exceptions (NameError due to the memlet
        # syntax and undefined connector names, or TypeError due to bad shifts).
        # Thus, their contents are skipped.
        return True


class tasklet(metaclass=TaskletMetaclass):
    """
    A general procedure that cannot access any memory apart from incoming
    and outgoing memlets. Memlets use the shift operator, an example of
    a tasklet is::

        with dace.tasklet:
            a << A[i, j]  # Memlet going from A to a
            b = a + 5
            b >> B[i, j]  # Memlet going out of the tasklet to B


    The DaCe framework cannot analyze these tasklets for optimization.
    """

    def __init__(
        self,
        language: str | dtypes.Language = dtypes.Language.Python,
        side_effects: bool = False,
        code_global: str = "",
        code_init: str = "",
        code_exit: str = "",
    ):
        if isinstance(language, str):
            language = dtypes.Language[language]
        self.language = language
        self.side_effects = side_effects
        #: Global-scope, initialization, and finalization code emitted with
        #: the tasklet (used by parsing frontends; ignored in pure Python).
        self.code_global = code_global
        self.code_init = code_init
        self.code_exit = code_exit

    def __enter__(self):
        if self.language != dtypes.Language.Python:
            raise NotImplementedError("Cannot run non-Python tasklet in Python")

        # Parse and run tasklet
        frame = inspect.currentframe().f_back
        filename = inspect.getframeinfo(frame, context=0).filename
        tasklet_ast = tasklet_runner.get_tasklet_ast(frame=frame)
        tasklet_runner.run_tasklet(tasklet_ast, filename, frame.f_globals, frame.f_locals)

    def __exit__(self, exc_type, exc_val, exc_tb):
        # Tasklets always raise exceptions (NameError due to the memlet
        # syntax and undefined connector names, or TypeError due to bad shifts).
        # Thus, their contents are skipped.
        return True


def unroll(generator):
    """
    Explicitly annotates that a loop should be unrolled during parsing.

    :param generator: The original generator to loop over.
    :note: Only use with stateless and compile-time evaluateable loops!
    """
    yield from generator


def nounroll(generator):
    """
    Explicitly annotates that a loop should not be unrolled during parsing.

    :param generator: The original generator to loop over.
    """
    yield from generator


def inline(expression):
    """
    Explicitly annotates that an expression should be evaluated and inlined during parsing.

    :param expression: The expression to evaluate.
    :note: Only use with stateless and compile-time evaluateable expressions!
    """
    return expression


#: Attribute set by :func:`always_inline` on the callables it marks.
ALWAYS_INLINE_ATTRIBUTE = "__dace_always_inline__"


def always_inline(func: F) -> F:
    """
    Marks a callable as compile-time evaluable, so that every call to it from within a ``@dace.program`` is
    evaluated during parsing and replaced by its result.

    This is the callee-side counterpart of :func:`inline`: instead of annotating every call site with
    ``dace.inline(...)``, the callable itself is annotated once. It is also narrower than the
    ``constant_functions=True`` argument of :func:`program`, which folds *every* external call in a program.

    Example::

        class TracerRegistry:
            @dace.always_inline
            def index(self, name: str) -> int:
                return self._mapping[name]

        tracers = TracerRegistry(...)

        @dace.program
        def prog(A: dace.float64[10]):
            A[tracers.index('liquid')] = 1.0  # Parsed as ``A[1] = 1.0``

    The callable keeps its normal Python behavior outside of ``@dace.program`` parsing.

    :param func: The callable to mark.
    :return: The same callable, marked for compile-time evaluation.
    :note: Only use with stateless functions whose arguments are compile-time evaluable! A call whose arguments
           cannot be evaluated at parse time is a parsing error rather than a fallback to a Python callback.
    """
    setattr(func, ALWAYS_INLINE_ATTRIBUTE, True)
    return func


def is_always_inline(value: Any) -> bool:
    """
    Tests whether a value is a callable marked with :func:`always_inline`.

    :param value: The value to test.
    :return: True if the value (or, for callable objects, its ``__call__`` method) is marked.
    """
    # ``value`` may be an arbitrary object with a custom ``__getattr__``, so attribute access can fail in any
    # way. Compare against True explicitly as well: proxies may return arbitrary truthy values.
    try:
        if getattr(value, ALWAYS_INLINE_ATTRIBUTE, False) is True:
            return True
    except Exception:
        pass
    return getattr(getattr(type(value), "__call__", None), ALWAYS_INLINE_ATTRIBUTE, False) is True


#: Attribute set by :func:`readonly` on the callables it marks.
READONLY_ATTRIBUTE = "__dace_readonly__"


class _ReadonlyFunction:
    """A callable that :func:`readonly` returns for functions that cannot be marked, such as built-in functions."""

    def __init__(self, func: Callable[..., Any]) -> None:
        functools.update_wrapper(self, func, updated=())
        setattr(self, READONLY_ATTRIBUTE, True)

    def __call__(self, *args, **kwargs):
        return self.__wrapped__(*args, **kwargs)

    def __repr__(self) -> str:
        return f"dace.readonly({self.__wrapped__!r})"


def readonly(func: F) -> F:
    """
    Declares that a callable only uses its arguments while it runs: it neither modifies them, nor keeps a reference to
    them after it returned.

    A ``@dace.program`` runs functions that it cannot parse in the Python interpreter. If nothing is known about such a
    function, the program assumes that

    - it modifies every array that it receives, so that the computations before and after the call cannot be optimized
      together, and
    - it keeps every array that it receives, for example in a global list. The program must then not use the memory of the
      array for anything else, so a loop that creates the array again in each iteration runs in the interpreter.

    There are three ways to use this function:

    - As a decorator (``@dace.readonly``), or as a function (``dace.readonly(log)``), it marks the callable itself.
    - ``log = dace.readonly(library.log)`` also supports callables without attributes, such as built-in functions and
      functions in C. It returns an object that calls them.
    - ``dace.readonly(log)(x)`` in a ``@dace.program`` only applies to this call. The compiled program does not mark
      ``log``. If Python runs the program instead, it calls this function, which does.

    The result of the function may refer to an argument (``return array[1:]``), as the program knows where the result is
    used. DaCe does not check the declaration: if the function does modify an array, the program may use the previous
    values, and if it does keep one, the contents of the kept array may change later.

    :param func: The callable to mark.
    :return: The same callable, or an object that calls it if it does not support attributes.
    """
    try:
        setattr(func, READONLY_ATTRIBUTE, True)
    except (AttributeError, TypeError):
        return _ReadonlyFunction(func)
    return func


def is_readonly(value: Any) -> bool:
    """
    Tests whether a value is a callable marked with :func:`readonly`.

    :param value: The value to test.
    :return: True if the value is marked.
    """
    # As in ``is_always_inline``, the value may be an arbitrary object
    try:
        return getattr(value, READONLY_ATTRIBUTE, False) is True
    except Exception:
        return False


def in_program() -> bool:
    """
    Returns True if in a DaCe program parsing context. This function can be used to test whether the current
    code runs inside the ``@dace.program`` parser.

    :return: True if in a DaCe program parsing context, or False otherwise.
    """
    return False


def ai(description: str, *inputs, **kwargs):
    """
    Adds an :class:`~dace.libraries.ai.nodes.ai_node.AINode`, a library node described in natural
    language, whose tasklet a language model writes when the program is compiled::

        @dace.program
        def matmul(A: dace.float32[N, N], B: dace.float32[N, N]):
            return dace.ai('Write _out[i][j] = sum over k of _a[i][k] * _b[k][j] '
                           'using AVX2 FMA intrinsics.', a=A, b=B)

    The connectors are named after the call: ``a=A`` becomes ``_a``, positional inputs become
    ``_in0``, ``_in1``, ..., and the output is ``_out`` (``_out0``, ``_out1``, ... for several).
    Program symbols such as ``N`` are in scope by name. The model is configured by the ``ai``
    configuration entries; see also :func:`dace.libraries.ai.refine`.

    :param description: What the node computes, including any required technique.
    :param inputs: Data containers to read, connected as ``_in0``, ``_in1``, ...
    :param out: Data container to write to, or a sequence of them. If not given, one is allocated
                and returned. To write into part of a container, assign the result instead
                (``C[0:8, 0:8] = dace.ai(...)``).
    :param shape: Shape of the allocated output. Defaults to the shape of the first input.
    :param dtype: Data type of the allocated output. Defaults to the type of the first input.
    :param storage: Storage type of the allocated output. Defaults to that of the first input.
    :param name: Name of the node, which must be unique in the program.
    :param schedule: Schedule of the node, which determines its default device mapping.
    :param kwargs: Any other keyword argument is a data container to read, connected under a
                   connector named after the keyword (``a=A`` is read as ``_a``).
    :return: The container written to, or a tuple of them if ``out`` named several.
    :note: Only available in a ``@dace.program``. In the SDFG API, use
           :class:`~dace.libraries.ai.nodes.ai_node.AINode`.
    """
    raise NotImplementedError(
        "dace.ai can only be called inside a DaCe program. To describe a node in an "
        "SDFG built with the SDFG API, add a dace.libraries.ai.AINode to a state."
    )


class atomic:
    """Atomic updates of one element of an array, which return the element's old value (as ``numba.cuda.atomic``).

    In a program, ``old = dace.atomic.add(array, index, value)`` is a write-conflict resolution whose old value is read:
    its memory ordering is acquire-release, so the processing element that sees a counter reach its last value also
    sees what the others wrote before they updated it. Updates that the target has an atomic instruction for use it;
    others (such as ``prod`` on GPUs) are compare-and-swap loops. ``dace.atomic.custom`` updates with any function of
    the old and the new value. Outside of programs, the updates are plain Python.

    Every function takes the array to update, the index of the element (an integer or a tuple of integers) and the
    value to update it with, and returns the old value of the element.
    """

    @staticmethod
    def add(array: numpy.ndarray, index: Any, value: Any) -> Any:
        """Adds ``value`` to ``array[index]``; returns the old value."""
        return atomic.custom(lambda a, b: a + b, array, index, value)

    @staticmethod
    def sub(array: numpy.ndarray, index: Any, value: Any) -> Any:
        """Subtracts ``value`` from ``array[index]``; returns the old value."""
        return atomic.custom(lambda a, b: a - b, array, index, value)

    @staticmethod
    def prod(array: numpy.ndarray, index: Any, value: Any) -> Any:
        """Multiplies ``array[index]`` by ``value``; returns the old value."""
        return atomic.custom(lambda a, b: a * b, array, index, value)

    @staticmethod
    def min(array: numpy.ndarray, index: Any, value: Any) -> Any:
        """Sets ``array[index]`` to the minimum of it and ``value``; returns the old value."""
        return atomic.custom(lambda a, b: b if b < a else a, array, index, value)

    @staticmethod
    def max(array: numpy.ndarray, index: Any, value: Any) -> Any:
        """Sets ``array[index]`` to the maximum of it and ``value``; returns the old value."""
        return atomic.custom(lambda a, b: b if b > a else a, array, index, value)

    @staticmethod
    def and_(array: numpy.ndarray, index: Any, value: Any) -> Any:
        """Sets ``array[index]`` to its bitwise AND with ``value``; returns the old value."""
        return atomic.custom(lambda a, b: a & b, array, index, value)

    @staticmethod
    def or_(array: numpy.ndarray, index: Any, value: Any) -> Any:
        """Sets ``array[index]`` to its bitwise OR with ``value``; returns the old value."""
        return atomic.custom(lambda a, b: a | b, array, index, value)

    @staticmethod
    def xor(array: numpy.ndarray, index: Any, value: Any) -> Any:
        """Sets ``array[index]`` to its bitwise XOR with ``value``; returns the old value."""
        return atomic.custom(lambda a, b: a ^ b, array, index, value)

    @staticmethod
    def exch(array: numpy.ndarray, index: Any, value: Any) -> Any:
        """Sets ``array[index]`` to ``value``; returns the old value."""
        return atomic.custom(lambda a, b: b, array, index, value)

    @staticmethod
    def custom(op: Callable[[Any, Any], Any], array: numpy.ndarray, index: Any, value: Any) -> Any:
        """Sets ``array[index]`` to ``op(array[index], value)``.

        :param op: The update, a function of the old and the new value (a lambda in programs). It should be
                   associative and commutative, as the order of concurrent updates is arbitrary.
        :param array: The array to update.
        :param index: The index of the element: an integer or a tuple of integers.
        :param value: The value to combine with the element.
        :return: The old value of ``array[index]``.
        """
        old = array[index]
        array[index] = op(old, value)
        return old


class named:
    """
    Creates a `NamedRegion` with the given label.
    """

    def __init__(self, name: str | None = None):
        self.name = name

    def __enter__(self):
        pass

    def __exit__(self, exc_type, exc_val, exc_tb):
        return True
