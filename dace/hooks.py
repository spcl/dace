# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""
Module that provides hooks that can be used to extend DaCe functionality.
"""

import contextlib
import pydoc
import warnings
from collections.abc import Callable, Generator
from contextlib import ExitStack, contextmanager
from types import TracebackType
from typing import TYPE_CHECKING, Any, cast

from dace import config

if TYPE_CHECKING:
    from dace.codegen.compiled_sdfg import CompiledSDFG
    from dace.sdfg import SDFG

CallHookType = Callable[["SDFG"], None]
CompiledCallHookType = Callable[["CompiledSDFG", tuple[Any, ...]], None]
#: A hook: called with the hooked event's arguments, returns the context manager wrapped around the event.
HookContextManager = Callable[..., contextlib.AbstractContextManager[Any]]

# Global list of hooks
_SDFG_CALL_HOOKS: list[HookContextManager | None] = []
_COMPILED_SDFG_CALL_HOOKS: list[HookContextManager | None] = []


def _register_hook(
    hook_list: list[HookContextManager | None],
    before_hook: Callable[..., None] | None,
    after_hook: Callable[..., None] | None,
    context_manager: HookContextManager | None,
) -> int:
    """
    Internal function that registers function or context manager hooks to be called.
    :param hook_list: The list of hooks to register to.
    :param before_hook: An optional hook to call before the event.
    :param after_hook: An optional hook to call after the event.
    :param context_manager: A context manager to use around the event. This field
                            can only be used if both ``before_hook`` and ``after_hook`` are ``None``.
    :return: The unique identifier of the hook (for removal).
    """
    if before_hook is None and after_hook is None and context_manager is None:
        raise ValueError("At least one of before_hook, after_hook, or context_manager must be specified")
    if (before_hook is not None or after_hook is not None) and context_manager is not None:
        raise ValueError("Cannot specify both before_hook/after_hook and context_manager")

    if context_manager is not None:
        hook = context_manager
    else:
        # Wrap the hooks in a context manager
        @contextmanager
        def wrapped_hook(*args: Any, **kwargs: Any) -> Generator[None, None, None]:
            if before_hook is not None:
                before_hook(*args, **kwargs)
            try:
                yield
            finally:
                if after_hook is not None:
                    after_hook(*args, **kwargs)

        hook = wrapped_hook

    hook_id = len(hook_list)
    hook_list.append(hook)
    return hook_id


def register_sdfg_call_hook(
    *,
    before_hook: CallHookType | None = None,
    after_hook: CallHookType | None = None,
    context_manager: HookContextManager | None = None,
) -> int:
    """
    Registers a hook that is called when an SDFG is called.

    :param before_hook: An optional hook to call before the SDFG is compiled and run.
    :param after_hook: An optional hook to call after the SDFG is compiled and run.
    :param context_manager: A context manager to use around the SDFG's compilation and running. This field
                            can only be used if both ``before_hook`` and ``after_hook`` are ``None``.
    :return: The unique identifier of the hook (for removal).
    """
    return _register_hook(_SDFG_CALL_HOOKS, before_hook, after_hook, context_manager)


def register_compiled_sdfg_call_hook(
    *,
    before_hook: CompiledCallHookType | None = None,
    after_hook: CompiledCallHookType | None = None,
    context_manager: HookContextManager | None = None,
) -> int:
    """
    Registers a hook that is called when a compiled SDFG is called.

    :param before_hook: An optional hook to call before the compiled SDFG is called.
    :param after_hook: An optional hook to call after the compiled SDFG is called.
    :param context_manager: A context manager to use around the compiled SDFG's C function. This field
                            can only be used if both ``before_hook`` and ``after_hook`` are ``None``.
    :return: The unique identifier of the hook (for removal).
    """
    return _register_hook(_COMPILED_SDFG_CALL_HOOKS, before_hook, after_hook, context_manager)


def unregister_sdfg_call_hook(hook_id: int) -> None:
    """
    Unregisters an SDFG call hook.

    :param hook_id: The unique identifier of the hook.
    """
    if hook_id >= len(_SDFG_CALL_HOOKS):
        raise ValueError("Invalid hook ID")
    _SDFG_CALL_HOOKS[hook_id] = None


def unregister_compiled_sdfg_call_hook(hook_id: int) -> None:
    """
    Unregisters a compiled SDFG call hook.

    :param hook_id: The unique identifier of the hook.
    """
    if hook_id >= len(_COMPILED_SDFG_CALL_HOOKS):
        raise ValueError("Invalid hook ID")
    _COMPILED_SDFG_CALL_HOOKS[hook_id] = None


@contextmanager
def on_call(
    *,
    before: CallHookType | None = None,
    after: CallHookType | None = None,
    context_manager: HookContextManager | None = None,
) -> Generator[None, None, None]:
    """
    Context manager that registers a function to be called around each SDFG call.
    Use this to modify the SDFG before it is compiled and run.

    For example, to print the SDFG before it is compiled and run:

    .. code-block:: python

        # Will print "some_program was called"
        with dace.hooks.on_call(before=lambda sdfg: print(f'{sdfg.name} was called')):
            some_program(...)

        # Alternatively, using a context manager
        @contextmanager
        def print_sdfg_name(sdfg: dace.SDFG):
            print(f'{sdfg.name} is going to be compiled and run')
            yield
            print(f'{sdfg.name} has finished running')

        with dace.hooks.on_call(context_manager=print_sdfg_name):
            some_program(...)


    :param before: An optional function that is called before the SDFG is compiled and run. This function
                   should take an SDFG as its only argument.
    :param after: An optional function that is called after the SDFG is compiled and run. This function
                  should take an SDFG as its only argument.
    :param context_manager: A context manager to use around the SDFG's compilation and running. This field
                            can only be used if both ``before`` and ``after`` are ``None``.
    """
    hook_id = register_sdfg_call_hook(before_hook=before, after_hook=after, context_manager=context_manager)
    try:
        yield
    finally:
        unregister_sdfg_call_hook(hook_id)


@contextmanager
def on_compiled_sdfg_call(
    *,
    before: CompiledCallHookType | None = None,
    after: CompiledCallHookType | None = None,
    context_manager: HookContextManager | None = None,
) -> Generator[None, None, None]:
    """
    Context manager that registers a function to be called around each compiled SDFG call.
    Use this to wrap the compiled SDFG's C function call.

    For example, to time the execution of the compiled SDFG:

    .. code-block:: python

        @contextmanager
        def time_compiled_sdfg(csdfg: dace.codegen.compiled_sdfg.CompiledSDFG, *args, **kwargs):
            start = time.time()
            yield
            end = time.time()
            print(f'Compiled SDFG {csdfg.sdfg.name} took {end - start} seconds')

        with dace.hooks.on_compiled_sdfg_call(context_manager=time_compiled_sdfg):
            some_program(...)
            other_program(...)

    :param before: An optional function that is called before the compiled SDFG is called. This function
                   should take a compiled SDFG object, its arguments and keyword arguments.
    :param after: An optional function that is called after the compiled SDFG is called. This function
                  should take a compiled SDFG object, its arguments and keyword arguments.
    :param context_manager: A context manager to use around the compiled SDFG's C function. This field
                            can only be used if both ``before`` and ``after`` are ``None``.
    """
    hook_id = register_compiled_sdfg_call_hook(before_hook=before, after_hook=after, context_manager=context_manager)
    try:
        yield
    finally:
        unregister_compiled_sdfg_call_hook(hook_id)


##############################################################################
# Input type


def _as_context_manager(
    begin_func: Callable[..., Any] | contextlib.AbstractContextManager[Any], end_func: Callable[..., Any] | None = None
) -> HookContextManager:
    """
    Returns a context manager from a begin and end functions, if not already given.

    :param begin_func: A context manager, or a callable object: a function to call, or one that returns a context manager.
    :param end_func: An optional callable object.
    :return: Context manager that calls the given functions.
    """
    # Already a context manager: every call of the hook enters this one object
    if isinstance(begin_func, contextlib.AbstractContextManager):
        if end_func is not None:
            raise ValueError("A context manager cannot be given with an end function")
        manager = begin_func

        def enter_manager(*args: Any, **kwargs: Any) -> contextlib.AbstractContextManager[Any]:
            return manager

        return enter_manager

    if end_func is None:

        def begin_ctxmgr(*args: Any, **kwargs: Any) -> contextlib.AbstractContextManager[Any]:
            returned = begin_func(*args, **kwargs)
            # A ``@contextmanager`` function or a context manager class only makes the manager: the event enters it
            return returned if isinstance(returned, contextlib.AbstractContextManager) else contextlib.nullcontext()

        return begin_ctxmgr

    @contextmanager
    def begin_end_ctxmgr(*args: Any, **kwargs: Any) -> Generator[None, None, None]:
        begin_func(*args, **kwargs)
        yield
        end_func(*args, **kwargs)

    return begin_end_ctxmgr


##############################################################################
# Invocation


@contextmanager
def invoke_sdfg_call_hooks(sdfg: "SDFG") -> Generator["SDFG", None, None]:
    """
    Internal context manager that calls all SDFG call hooks in their registered order.
    """
    if not _SDFG_CALL_HOOKS:
        yield sdfg
        return
    with ExitStack() as stack:
        for hook in _SDFG_CALL_HOOKS:
            if hook is None:
                continue
            new_sdfg = stack.enter_context(hook(sdfg))
            if new_sdfg is not None:
                sdfg = new_sdfg
        yield sdfg


class invoke_compiled_sdfg_call_hooks(contextlib.AbstractContextManager):
    """Internal context manager that calls all compiled SDFG call hooks in their registered order.

    Note:
        This context manager is called in the hot path of `CompiledSDFG.fast_call()`,
        using `@contextmanager` adds a non negligible runtime overhead compared to a
        direct implementation.
    """

    __slots__ = ("compiled_sdfg", "args", "exit_stack")

    exit_stack: ExitStack[bool | None] | None

    def __init__(self, compiled_sdfg: "CompiledSDFG", args: tuple[Any, ...]) -> None:
        self.compiled_sdfg: CompiledSDFG = compiled_sdfg
        self.args: tuple[Any, ...] = args

    def __enter__(self) -> "CompiledSDFG":
        if _COMPILED_SDFG_CALL_HOOKS:
            compiled_sdfg = self.compiled_sdfg
            self.exit_stack = stack = ExitStack().__enter__()
            for hook in _COMPILED_SDFG_CALL_HOOKS:
                if hook is None:
                    continue
                new_compiled_sdfg = stack.enter_context(hook(compiled_sdfg, self.args))
                if new_compiled_sdfg is not None:
                    compiled_sdfg = new_compiled_sdfg
            return compiled_sdfg

        else:
            self.exit_stack = None
            return self.compiled_sdfg

    def __exit__(
        self, exc_type: type[BaseException] | None, exc_value: BaseException | None, traceback: TracebackType | None
    ) -> bool | None:
        if self.exit_stack is not None:
            return self.exit_stack.__exit__(exc_type, exc_value, traceback)
        return None


##########################################################################
# Install hooks from configuration upon import


def _install_hooks_helper(config_name: str, register_hook_func: Callable[..., int]) -> None:
    hooklist = config.Config.get(config_name)
    if not hooklist:
        return
    hooklist = hooklist.split(",")
    for hook in hooklist:
        hookfunc = pydoc.locate(hook)
        if hookfunc is None:
            warnings.warn(f'Hook "{hook}" was not found or could not be loaded. Skipping.')
            continue
        register_hook_func(
            context_manager=_as_context_manager(
                cast(Callable[..., Any] | contextlib.AbstractContextManager[Any], hookfunc)
            )
        )


def _install_hooks_from_config() -> None:
    _install_hooks_helper("call_hooks", register_sdfg_call_hook)
    _install_hooks_helper("compiled_sdfg_call_hooks", register_compiled_sdfg_call_hook)

    # Convenience hooks
    if config.Config.get_bool("profiling"):
        from dace.frontend.operations import CompiledSDFGProfiler

        register_compiled_sdfg_call_hook(context_manager=CompiledSDFGProfiler())
